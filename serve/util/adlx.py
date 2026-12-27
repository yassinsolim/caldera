"""AMD GPU readings on Windows through ADLX.

ADLX is the Radeon driver's management runtime (amdadlx64.dll in System32). Its interfaces are
COM-style: an object pointer leads to a table of function pointers, called by slot index. This
module binds only what the Hardware tab reads: each GPU's name, total VRAM and PCI address, and
current usage, clocks, temperature, power and VRAM in use. Values ADLX does not expose there
(PCIe throughput, throttle reasons, a watt power limit) stay None, like the Linux sysfs reader.
The methods are ADLX_STD_CALL, which on x64 is the default C calling convention ctypes uses.
"""
from __future__ import annotations

import ctypes
import threading

ADLX_OK = 0
ADLX_ALREADY_ENABLED = 1
ADLX_ALREADY_INITIALIZED = 2
_OK = (ADLX_OK, ADLX_ALREADY_ENABLED, ADLX_ALREADY_INITIALIZED)

# ADLX_MAKE_FULL_VER(2, 0, 0, 125) from ADLXVersion.h of the ADLX 2.0 SDK.
_FULL_VERSION = (2 << 48) | (0 << 32) | (0 << 16) | 125
_DLL = "amdadlx64.dll"
_MIB = 1 << 20
_WORD = ctypes.sizeof(ctypes.c_void_p)

# Vtable slots, in declaration order from the SDK's C headers (SDK/Include). The C structs there
# spell out the order, including the IADLXInterface Acquire (0), Release (1), QueryInterface (2)
# methods where an interface inherits it. IADLXSystem does not inherit IADLXInterface, so its
# slots start at GetHybridGraphicsType (0).
_SYS_GET_GPUS = 1
_SYS_GET_PMS = 9

_LIST_SIZE = 3
_LIST_AT_GPU = 11

_GPU_NAME = 7
_GPU_TOTAL_VRAM = 11
_GPU_DEVICE_ID = 14

_MAP_BDF = 2

_PMS_GET_CURRENT_GPU_METRICS = 18
_PMS_GET_SUPPORTED_GPU_METRICS = 21

_SUPPORT_USAGE = 3
_SUPPORT_CLOCK = 4
_SUPPORT_MEM_CLOCK = 5
_SUPPORT_TEMP = 6
_SUPPORT_POWER = 8
_SUPPORT_BOARD_POWER = 9
_SUPPORT_VRAM = 11

_METRICS_USAGE = 4
_METRICS_CLOCK = 5
_METRICS_MEM_CLOCK = 6
_METRICS_TEMP = 7
_METRICS_POWER = 9
_METRICS_BOARD_POWER = 10
_METRICS_VRAM = 12


def _method(obj, slot, result, *args):
    """The function in `slot` of the ADLX object at address `obj`, typed as (this, *args) -> result."""
    vtbl = ctypes.c_void_p.from_address(obj).value
    addr = ctypes.c_void_p.from_address(vtbl + slot * _WORD).value
    return ctypes.CFUNCTYPE(result, ctypes.c_void_p, *args)(addr)


def _call_str(obj, slot):
    """A method returning a borrowed C string as (this, const char**), or None."""
    p = ctypes.c_char_p()
    rc = _method(obj, slot, ctypes.c_int32, ctypes.POINTER(ctypes.c_char_p))(obj, ctypes.byref(p))
    return p.value.decode("utf-8", "replace") if rc in _OK and p.value else None


def _call_u32(obj, slot):
    """A method returning an adlx_uint out-parameter as (this, adlx_uint*), or None."""
    v = ctypes.c_uint32()
    rc = _method(obj, slot, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint32))(obj, ctypes.byref(v))
    return v.value if rc in _OK else None


def _call_i32(obj, slot):
    """A method returning an adlx_int out-parameter as (this, adlx_int*), or None."""
    v = ctypes.c_int32()
    rc = _method(obj, slot, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32))(obj, ctypes.byref(v))
    return v.value if rc in _OK else None


def _call_double(obj, slot):
    """A method returning an adlx_double out-parameter as (this, adlx_double*), or None."""
    v = ctypes.c_double()
    rc = _method(obj, slot, ctypes.c_int32, ctypes.POINTER(ctypes.c_double))(obj, ctypes.byref(v))
    return v.value if rc in _OK else None


def _release(obj):
    """Drop one reference to an ADLX object (IADLXInterface::Release, slot 1)."""
    if obj:
        _method(obj, 1, ctypes.c_int32)(obj)


class _Card:
    __slots__ = ("gpu", "name", "bus", "vram_total", "supported")

    def __init__(self, gpu, name, bus, vram_total, supported):
        self.gpu = gpu
        self.name = name
        self.bus = bus
        self.vram_total = vram_total
        self.supported = supported


class _Runtime:
    """One initialized ADLX session: its performance service and the AMD GPUs, sorted by PCI address."""

    def __init__(self, system, mapping):
        self.system = system
        self.mapping = mapping
        self.pms = None
        pms = ctypes.c_void_p()
        if _method(system, _SYS_GET_PMS, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p))(system, ctypes.byref(pms)) in _OK:
            self.pms = pms.value or None
        self.cards = []
        gpus = ctypes.c_void_p()
        if _method(system, _SYS_GET_GPUS, ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p))(system, ctypes.byref(gpus)) not in _OK:
            return
        if not gpus.value:
            return
        try:
            count = _method(gpus.value, _LIST_SIZE, ctypes.c_uint32)(gpus.value)
            for i in range(count):
                g = ctypes.c_void_p()
                rc = _method(gpus.value, _LIST_AT_GPU, ctypes.c_int32, ctypes.c_uint32,
                             ctypes.POINTER(ctypes.c_void_p))(gpus.value, i, ctypes.byref(g))
                if rc in _OK and g.value:
                    self.cards.append(self._read_card(g.value))
        finally:
            _release(gpus.value)
        # The engine numbers cards in PCI order; sorting the same way keeps card i's readings on card i.
        self.cards.sort(key=lambda c: (c.bus is None, c.bus or ""))

    def _read_card(self, gpu):
        name = _call_str(gpu, _GPU_NAME)
        if not name:
            dev = _call_str(gpu, _GPU_DEVICE_ID)
            name = f"AMD GPU ({dev})" if dev else "AMD GPU"
        mb = _call_u32(gpu, _GPU_TOTAL_VRAM)
        vram_total = mb * _MIB if mb is not None else None
        bus = None
        if self.mapping:
            b, d, f = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
            rc = _method(self.mapping, _MAP_BDF, ctypes.c_int32, ctypes.c_void_p,
                         ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
                         ctypes.POINTER(ctypes.c_int32))(self.mapping, gpu, ctypes.byref(b), ctypes.byref(d), ctypes.byref(f))
            if rc in _OK:
                bus = f"0000:{b.value:02x}:{d.value:02x}.{f.value}"
        return _Card(gpu, name, bus, vram_total, self._supported(gpu))

    def _supported(self, gpu):
        """Which current-metric calls this GPU backs; all assumed when the support query fails."""
        flags = {"util": True, "clock": True, "mem_clock": True, "temp": True,
                 "power": True, "board_power": True, "vram": True}
        if not self.pms:
            return flags
        sup = ctypes.c_void_p()
        rc = _method(self.pms, _PMS_GET_SUPPORTED_GPU_METRICS, ctypes.c_int32, ctypes.c_void_p,
                     ctypes.POINTER(ctypes.c_void_p))(self.pms, gpu, ctypes.byref(sup))
        if rc not in _OK or not sup.value:
            return flags
        try:
            for key, slot in (("util", _SUPPORT_USAGE), ("clock", _SUPPORT_CLOCK), ("mem_clock", _SUPPORT_MEM_CLOCK),
                              ("temp", _SUPPORT_TEMP), ("power", _SUPPORT_POWER), ("board_power", _SUPPORT_BOARD_POWER),
                              ("vram", _SUPPORT_VRAM)):
                v = ctypes.c_uint8()
                if _method(sup.value, slot, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint8))(sup.value, ctypes.byref(v)) in _OK:
                    flags[key] = v.value != 0
            return flags
        finally:
            _release(sup.value)

    def read(self, card):
        out = {"util": None, "mem_used": None, "mem_total": card.vram_total,
               "temp": None, "power": None, "power_limit": None,
               "pcie_gen": None, "pcie_gen_max": None, "pcie_width": None,
               "pcie_rx_mb": None, "pcie_tx_mb": None,
               "sm_clock": None, "mem_clock": None, "throttle": None}
        if not self.pms:
            return out
        m = ctypes.c_void_p()
        rc = _method(self.pms, _PMS_GET_CURRENT_GPU_METRICS, ctypes.c_int32, ctypes.c_void_p,
                     ctypes.POINTER(ctypes.c_void_p))(self.pms, card.gpu, ctypes.byref(m))
        if rc not in _OK or not m.value:
            return out
        try:
            sup = card.supported
            if sup["util"]:
                out["util"] = _call_double(m.value, _METRICS_USAGE)
            if sup["temp"]:
                out["temp"] = _call_double(m.value, _METRICS_TEMP)
            if sup["power"]:
                out["power"] = _call_double(m.value, _METRICS_POWER)
            if out["power"] is None and sup["board_power"]:
                out["power"] = _call_double(m.value, _METRICS_BOARD_POWER)
            if sup["clock"]:
                out["sm_clock"] = _call_i32(m.value, _METRICS_CLOCK)
            if sup["mem_clock"]:
                out["mem_clock"] = _call_i32(m.value, _METRICS_MEM_CLOCK)
            if sup["vram"]:
                mb = _call_i32(m.value, _METRICS_VRAM)
                if mb is not None:
                    out["mem_used"] = max(0, mb) * _MIB
        finally:
            _release(m.value)
        return out


def _proc(lib, name, result, *args):
    """A DLL export typed for ctypes, or None when the runtime has no such export."""
    fn = getattr(lib, name, None)
    if fn is None:
        return None
    fn.restype = result
    fn.argtypes = list(args)
    return fn


def _init_runtime(lib):
    """Initialize ADLX from a loaded library and enumerate its GPUs; None when unavailable."""
    init2 = _proc(lib, "ADLXInitialize2", ctypes.c_int32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p),
                  ctypes.POINTER(ctypes.c_void_p))
    init1 = _proc(lib, "ADLXInitialize", ctypes.c_int32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p))
    if init2 is None and init1 is None:
        return None
    versions = [_FULL_VERSION]
    full = _proc(lib, "ADLXQueryFullVersion", ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64))
    if full is not None:
        v = ctypes.c_uint64()
        if full(ctypes.byref(v)) in _OK and v.value and v.value not in versions:
            versions.append(v.value)        # a driver runtime older than the SDK may want its own version
    for ver in versions:
        system, mapping = ctypes.c_void_p(), ctypes.c_void_p()
        if init2 is not None:
            rc = init2(ver, ctypes.byref(system), ctypes.byref(mapping))
        else:
            rc = init1(ver, ctypes.byref(system))
        if rc in _OK and system.value:
            return _Runtime(system.value, mapping.value or None)
    return None


_lock = threading.RLock()
_runtime = None
_loaded = False


def _get_runtime():
    """The process's ADLX session, initialized once; None when the DLL is absent or init fails."""
    global _runtime, _loaded
    with _lock:
        if _loaded:
            return _runtime
        _loaded = True
        try:
            _runtime = _init_runtime(ctypes.CDLL(_DLL))
        except Exception:  # noqa: BLE001 - telemetry must never take the server down
            _runtime = None
        return _runtime


_UNSET = object()


class AdlxGpu:
    """One AMD GPU's readings from ADLX. Same surface as telemetry's _Nvml and _AmdSysfs: ok(), read(),
    name(), bus_id(). `index` picks the index-th AMD GPU in PCI-address order."""

    def __init__(self, index=0, runtime=_UNSET):
        self._rt = _get_runtime() if runtime is _UNSET else runtime
        self._card = None
        if self._rt is not None and 0 <= index < len(self._rt.cards):
            self._card = self._rt.cards[index]

    def ok(self):
        return self._card is not None

    def name(self):
        return self._card.name if self._card else None

    def bus_id(self):
        return self._card.bus if self._card else None

    def read(self):
        if self._card is None:
            return {}
        with _lock:
            return self._rt.read(self._card)
