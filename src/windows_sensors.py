"""
Windows CPU temperature sources.

Windows has no equivalent of lm-sensors, so per-core temperatures are read from
a hardware monitoring app that is already running:

1. HWiNFO (Settings -> "Shared Memory Support" enabled), read via its shared
   memory block "Global\\HWiNFO_SENS_SM2". Stdlib only.
2. LibreHardwareMonitor >= 0.9.5 (running as administrator with the PawnIO
   driver), read from its built-in web server (Options -> Remote Web Server,
   default http://127.0.0.1:8085/data.json; override with the LHM_URL
   environment variable). Stdlib only. These versions no longer publish WMI.
3. Older LibreHardwareMonitor / OpenHardwareMonitor (running as administrator),
   read via their WMI namespace. Requires the optional `WMI` package.

`read_core_temps()` returns per-physical-core temperatures in the order the
monitor app lists them, which follows the logical-processor index (on Arrow
Lake HWiNFO lists "P-core 0, P-core 1, E-core 2, ..."). If no per-core values
exist (e.g. most AMD CPUs) the package temperature is returned as a
single-element list.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
import threading
import urllib.request
from ctypes import wintypes
import struct
import time
from typing import List, Optional, Tuple

log = logging.getLogger(__name__)

# Per-core labels: HWiNFO "Core #0", "P-core 0", "E-core 8";
# LHM/OHM "CPU Core #1", "P-Core #1".
_CORE_RE = re.compile(r"^(?:CPU\s+)?(?:[PE]-)?core\s*#?\s*\d+$", re.IGNORECASE)
_PACKAGE_RE = re.compile(
    r"^(?:CPU Package|CPU \(Tctl/Tdie\)|Core \(Tctl/Tdie\)|CPU Die \(average\)|Core Max)$",
    re.IGNORECASE,
)

# ------------------------------ HWiNFO shared memory ------------------------------
_HWINFO_NAME = "Global\\HWiNFO_SENS_SM2"
_HWINFO_SIGNATURE = 0x53695748  # "HWiS"
_HWINFO_HEADER = struct.Struct("<III q IIIIII")  # sig, ver, rev, poll_time, offS, szS, nS, offR, szR, nR
_READING_TEMP = 1


def _cstr(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("cp1252", "replace").strip()


_FILE_MAP_READ = 0x0004
_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
_k32.OpenFileMappingW.restype = wintypes.HANDLE
_k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
_k32.MapViewOfFile.restype = ctypes.c_void_p
_k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
_k32.CloseHandle.argtypes = [wintypes.HANDLE]


def _snapshot_hwinfo() -> Optional[bytes]:
    """Copy HWiNFO's shared memory block. Opened read-only: Python's mmap asks
    for write access, which is denied when HWiNFO runs elevated."""
    handle = _k32.OpenFileMappingW(_FILE_MAP_READ, False, _HWINFO_NAME)
    if not handle:
        return None
    try:
        view = _k32.MapViewOfFile(handle, _FILE_MAP_READ, 0, 0, 0)
        if not view:
            return None
        try:
            header = ctypes.string_at(view, _HWINFO_HEADER.size)
            sig, _v, _r, _p, off_s, sz_s, n_s, off_r, sz_r, n_r = _HWINFO_HEADER.unpack(header)
            if sig != _HWINFO_SIGNATURE:
                return None
            return ctypes.string_at(view, max(off_s + sz_s * n_s, off_r + sz_r * n_r))
        finally:
            _k32.UnmapViewOfFile(view)
    finally:
        _k32.CloseHandle(handle)


def _read_hwinfo() -> Optional[Tuple[List[float], Optional[float]]]:
    data = _snapshot_hwinfo()
    if data is None:
        return None
    _sig, _ver, _rev, _poll, off_s, sz_s, n_s, off_r, sz_r, n_r = _HWINFO_HEADER.unpack_from(data)

    sensor_names = [_cstr(data[off_s + i * sz_s + 8 : off_s + i * sz_s + 136]) for i in range(n_s)]

    cores: List[float] = []
    package: Optional[float] = None
    core_sensor: Optional[int] = None
    for i in range(n_r):
        base = off_r + i * sz_r
        r_type, s_idx = struct.unpack_from("<II", data, base)
        if r_type != _READING_TEMP:
            continue
        label = _cstr(data[base + 12 : base + 140])
        (value,) = struct.unpack_from("<d", data, base + 284)
        s_name = sensor_names[s_idx] if s_idx < len(sensor_names) else ""
        if not s_name.upper().startswith("CPU"):
            continue
        if _CORE_RE.match(label):
            # Only take per-core values from the first CPU sensor that has them
            # (the "DTS" sensor), so other sensors don't duplicate cores.
            if core_sensor is None:
                core_sensor = s_idx
            if s_idx == core_sensor:
                cores.append(float(value))
        elif package is None and _PACKAGE_RE.match(label):
            package = float(value)
    if not cores and package is None:
        return None
    return cores, package


# ------------------------------ LibreHardwareMonitor web server ------------------------------
_LHM_URL = os.environ.get("LHM_URL", "http://127.0.0.1:8085/data.json")
_LHM_TIMEOUT_S = 0.5
_LHM_RETRY_S = 10.0
_CPU_TEMP_ID_RE = re.compile(r"^/(?:intelcpu|amdcpu)/\d+/temperature/(\d+)$")
_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?")


def _lhm_value(text: str) -> Optional[float]:
    """Parse LHM's display string, e.g. '32.0 °C' (or '89.6 °F' if the UI is set to Fahrenheit)."""
    m = _NUM_RE.search(text)
    if not m:
        return None
    v = float(m.group(0).replace(",", "."))
    if text.rstrip().endswith("F"):
        v = (v - 32.0) * 5.0 / 9.0
    return v


def _fetch_lhm_http() -> Optional[Tuple[List[float], Optional[float]]]:
    try:
        # Bypass any system proxy: this is always a local request
        with _lhm_opener.open(_LHM_URL, timeout=_LHM_TIMEOUT_S) as resp:
            tree = json.loads(resp.read().decode("utf-8-sig", "replace"))
    except Exception:
        return None

    rows: List[Tuple[int, str, float]] = []
    stack = [tree]
    while stack:
        node = stack.pop()
        stack.extend(node.get("Children") or [])
        m = _CPU_TEMP_ID_RE.match(str(node.get("SensorId", "")))
        if not m:
            continue
        value = _lhm_value(str(node.get("Value", "")))
        if value is not None:
            rows.append((int(m.group(1)), str(node.get("Text", "")), value))
    rows.sort()

    # LHM lists cores in physical order ("P-Core #1, P-Core #2, E-Core #1, ...");
    # "... Distance to TjMax" entries don't match _CORE_RE.
    cores = [v for _i, name, v in rows if _CORE_RE.match(name)]
    labels = {name.lower(): v for _i, name, v in rows}
    package = next(
        (labels[k] for k in ("cpu package", "core (tctl/tdie)", "cpu (tctl/tdie)", "core max") if k in labels),
        None,
    )
    if not cores and package is None:
        return None
    return cores, package


_lhm_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_lhm_lock = threading.Lock()
_lhm_latest: Tuple[float, Optional[Tuple[List[float], Optional[float]]]] = (0.0, None)
_lhm_thread: Optional[threading.Thread] = None
_LHM_POLL_S = 0.5
_LHM_STALE_S = 3.0


def _lhm_poll_loop() -> None:
    """Fetch in the background: a fetch + parse takes 15-40 ms, too long for the render loop."""
    global _lhm_latest
    while True:
        res = _fetch_lhm_http()
        if res is not None:
            with _lhm_lock:
                _lhm_latest = (time.monotonic(), res)
        time.sleep(_LHM_POLL_S if res is not None else _LHM_RETRY_S)


def _read_lhm_http() -> Optional[Tuple[List[float], Optional[float]]]:
    global _lhm_thread, _lhm_latest
    if _lhm_thread is None:
        # First call fetches synchronously so startup reports the right source
        res = _fetch_lhm_http()
        if res is not None:
            _lhm_latest = (time.monotonic(), res)
        _lhm_thread = threading.Thread(target=_lhm_poll_loop, name="lhm-poll", daemon=True)
        _lhm_thread.start()
    with _lhm_lock:
        ts, res = _lhm_latest
    if res is None or time.monotonic() - ts > _LHM_STALE_S:
        return None  # LHM not running, or stopped answering
    return res


# ------------------------------ LibreHardwareMonitor / OHM via WMI ------------------------------
_wmi_conn = None
_wmi_failed = False
_wmi_next_connect = 0.0
_WMI_RETRY_S = 10.0


def _read_wmi() -> Optional[Tuple[List[float], Optional[float]]]:
    global _wmi_conn, _wmi_failed, _wmi_next_connect
    if _wmi_failed:
        return None
    if _wmi_conn is None:
        now = time.monotonic()
        if now < _wmi_next_connect:
            return None
        # A failed connect costs ~30ms; don't retry it on every poll
        _wmi_next_connect = now + _WMI_RETRY_S
        try:
            import wmi  # type: ignore
        except ImportError:
            _wmi_failed = True
            return None
        for ns in ("root\\LibreHardwareMonitor", "root\\OpenHardwareMonitor"):
            try:
                conn = wmi.WMI(namespace=ns)
                conn.query("SELECT Name FROM Sensor WHERE SensorType='Temperature'")
                _wmi_conn = conn
                break
            except Exception:
                continue
        if _wmi_conn is None:
            return None  # app not running (yet); retry later
    try:
        rows = _wmi_conn.query("SELECT Name, Value, Identifier FROM Sensor WHERE SensorType='Temperature'")
    except Exception:
        _wmi_conn = None  # app was closed; reconnect next time
        return None

    def _order(row) -> int:
        m = re.search(r"/(\d+)$", str(row.Identifier))
        return int(m.group(1)) if m else 0

    cpu_rows = sorted((r for r in rows if "cpu/" in str(r.Identifier).lower()), key=_order)
    cores = [float(r.Value) for r in cpu_rows if _CORE_RE.match(str(r.Name))]
    package = next((float(r.Value) for r in cpu_rows if _PACKAGE_RE.match(str(r.Name))), None)
    if not cores and package is None:
        return None
    return cores, package


# ------------------------------ Public API ------------------------------
_CACHE_TTL = 0.5  # seconds; monitor apps poll at ~1-2 Hz anyway
_cache: Tuple[float, List[float]] = (0.0, [])
_warned = False
_source: Optional[str] = None


def read_core_temps() -> List[float]:
    """Return per-core CPU temperatures (°C), or [] if no source is available."""
    global _cache, _warned, _source
    now = time.monotonic()
    if now - _cache[0] < _CACHE_TTL:
        return list(_cache[1])

    temps: List[float] = []
    for name, reader in (
        ("HWiNFO", _read_hwinfo),
        ("LibreHardwareMonitor web server", _read_lhm_http),
        ("LibreHardwareMonitor WMI", _read_wmi),
    ):
        try:
            res = reader()
        except Exception as exc:  # never let a sensor glitch kill the render loop
            log.debug("%s read failed: %s", name, exc)
            res = None
        if res:
            cores, package = res
            temps = cores or ([package] if package is not None else [])
            if _source != name:
                log.info("CPU temperatures from %s (%d core sensors)", name, len(cores))
                _source = name
            break

    if not temps and not _warned:
        log.warning(
            "No CPU temperature source found. Run HWiNFO with 'Shared Memory Support' enabled, "
            "or LibreHardwareMonitor as administrator with its Remote Web Server on (port 8085)."
        )
        _warned = True
    _cache = (now, temps)
    return list(temps)


def core_temps_to_logical(core_temps: List[float], n_logical: int) -> List[float]:
    """Spread per-core temps across logical CPUs (handles SMT and package-only)."""
    if not core_temps or n_logical <= 0:
        return []
    n = len(core_temps)
    if n == n_logical:
        return list(core_temps)
    if n_logical % n == 0:
        per = n_logical // n
        return [core_temps[i // per] for i in range(n_logical)]
    return [core_temps[min(n - 1, i * n // n_logical)] for i in range(n_logical)]
