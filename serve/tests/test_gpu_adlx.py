"""Windows AMD GPU readings through ADLX (serve/util/adlx.py): the ctypes/vtable binding is exercised
against an in-memory fake ADLX COM object tree, no Radeon driver or GPU needed."""
import ctypes
import unittest
from ctypes import POINTER, byref, c_char_p, c_double, c_int32, c_uint8, c_uint32, c_void_p
from unittest import mock

from serve.util import adlx, telemetry
from serve.util.adlx import AdlxGpu
from serve.util.telemetry import GPU_KEYS, Telemetry

CFG = ctypes.CFUNCTYPE
NOT_SUPPORTED = 12


class _Com:
    """A COM-style object: memory whose first word points at a table of callable slots."""

    def __init__(self, slots):
        self._keep = []
        size = max(slots, default=0) + 1
        table = (c_void_p * size)()
        for i in range(size):
            fn = slots.get(i) or CFG(c_int32, c_void_p)(lambda this: NOT_SUPPORTED)
            self._keep.append(fn)
            table[i] = ctypes.cast(fn, c_void_p).value
        self._table = table
        self.mem = (c_void_p * 1)(ctypes.addressof(table))
        self.addr = ctypes.addressof(self.mem)


def _release(this):
    return 0


class FakeAdlx:
    """An ADLX runtime with one vtable tree per scenario: system, GPU list, mapping, performance service."""

    SUPPORT = {"util": True, "clock": True, "mem_clock": True, "temp": True,
               "power": True, "board_power": True, "vram": True}

    def __init__(self, cards, support=None):
        self.cards = cards
        self.support = {**self.SUPPORT, **(support or {})}
        self.active = None
        self.buffers = []
        self._coms = []
        self._build()

    def _com(self, slots):
        obj = _Com(slots)
        self._coms.append(obj)
        return obj

    def _cstr_out(self, text):
        if text is None:
            return CFG(c_int32, c_void_p, POINTER(c_char_p))(lambda this, out: NOT_SUPPORTED)
        buf = ctypes.create_string_buffer(text.encode("utf-8"))
        self.buffers.append(buf)

        def impl(this, out):
            out[0] = ctypes.cast(buf, c_char_p)
            return 0
        return CFG(c_int32, c_void_p, POINTER(c_char_p))(impl)

    def _build(self):
        # Support flags object
        sup_slots = {1: CFG(c_int32, c_void_p)(_release)}
        support_slots = {"util": adlx._SUPPORT_USAGE, "clock": adlx._SUPPORT_CLOCK, "mem_clock": adlx._SUPPORT_MEM_CLOCK,
                         "temp": adlx._SUPPORT_TEMP, "power": adlx._SUPPORT_POWER,
                         "board_power": adlx._SUPPORT_BOARD_POWER, "vram": adlx._SUPPORT_VRAM}
        for key, slot in support_slots.items():
            def ask(this, out, key=key):
                out[0] = 1 if self.support.get(key, True) else 0
                return 0
            sup_slots[slot] = CFG(c_int32, c_void_p, POINTER(c_uint8))(ask)
        self.support_obj = self._com(sup_slots)

        # Metrics object reading the active card
        def dbl(key):
            def impl(this, out):
                v = (self.active or {}).get(key)
                if v is None:
                    return NOT_SUPPORTED
                out[0] = v
                return 0
            return CFG(c_int32, c_void_p, POINTER(c_double))(impl)

        def i32(key):
            def impl(this, out):
                v = (self.active or {}).get(key)
                if v is None:
                    return NOT_SUPPORTED
                out[0] = v
                return 0
            return CFG(c_int32, c_void_p, POINTER(c_int32))(impl)

        self.metrics_obj = self._com({
            1: CFG(c_int32, c_void_p)(_release),
            adlx._METRICS_USAGE: dbl("usage"),
            adlx._METRICS_CLOCK: i32("clock"),
            adlx._METRICS_MEM_CLOCK: i32("mem_clock"),
            adlx._METRICS_TEMP: dbl("temp"),
            adlx._METRICS_POWER: dbl("power"),
            adlx._METRICS_BOARD_POWER: dbl("board_power"),
            adlx._METRICS_VRAM: i32("vram_mb"),
        })
        by_addr = {}
        gpu_addrs = []
        for c in self.cards:
            slots = {
                1: CFG(c_int32, c_void_p)(_release),
                adlx._GPU_NAME: self._cstr_out(c.get("name")),
                adlx._GPU_TOTAL_VRAM: self._u32_slot(c.get("total_vram_mb")),
                adlx._GPU_DEVICE_ID: self._cstr_out(c.get("device_id")),
            }
            g = self._com(slots)
            by_addr[g.addr] = c
            gpu_addrs.append(g.addr)
            c["_addr"] = g.addr
        self.gpu_objs = by_addr
        self.gpu_addrs = gpu_addrs

        # GPU list
        def size(this):
            return len(gpu_addrs)

        def at(this, i, out):
            if i >= len(gpu_addrs):
                return 4
            out[0] = gpu_addrs[i]
            return 0

        self.gpu_list = self._com({
            1: CFG(c_int32, c_void_p)(_release),
            adlx._LIST_SIZE: CFG(c_uint32, c_void_p)(size),
            adlx._LIST_AT_GPU: CFG(c_int32, c_void_p, c_uint32, POINTER(c_void_p))(at),
        })

        # BDF mapping
        def bdf(this, gpu, b, d, f):
            c = self.gpu_objs.get(gpu)
            bus = c.get("bus") if c else None
            if bus is None:
                return NOT_SUPPORTED
            b[0], d[0], f[0] = bus
            return 0

        self.mapping = self._com({adlx._MAP_BDF: CFG(c_int32, c_void_p, c_void_p, POINTER(c_int32),
                                                POINTER(c_int32), POINTER(c_int32))(bdf)})

        # Performance service
        def current(this, gpu, out):
            c = self.gpu_objs.get(gpu)
            if c is None:
                return 4
            self.active = c
            out[0] = self.metrics_obj.addr
            return 0

        def supported(this, gpu, out):
            out[0] = self.support_obj.addr
            return 0

        self.pms = self._com({
            1: CFG(c_int32, c_void_p)(_release),
            adlx._PMS_GET_CURRENT_GPU_METRICS: CFG(c_int32, c_void_p, c_void_p, POINTER(c_void_p))(current),
            adlx._PMS_GET_SUPPORTED_GPU_METRICS: CFG(c_int32, c_void_p, c_void_p, POINTER(c_void_p))(supported),
        })

        # System
        def gpus(this, out):
            out[0] = self.gpu_list.addr
            return 0

        def pms(this, out):
            out[0] = self.pms.addr
            return 0

        self.system = self._com({
            adlx._SYS_GET_GPUS: CFG(c_int32, c_void_p, POINTER(c_void_p))(gpus),
            adlx._SYS_GET_PMS: CFG(c_int32, c_void_p, POINTER(c_void_p))(pms),
        })

    def _u32_slot(self, v):
        def impl(this, out):
            if v is None:
                return NOT_SUPPORTED
            out[0] = v
            return 0
        return CFG(c_int32, c_void_p, POINTER(c_uint32))(impl)


class _FakeFn:
    def __init__(self, fn):
        self._fn = fn
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self._fn(*args)


class FakeLib:
    """The amdadlx64.dll exports for a FakeAdlx, with an opt-in init-version policy."""

    def __init__(self, fake, accept=None, runtime_version=None, with_init2=True):
        self.fake = fake
        self.accept = accept if accept is not None else {adlx._FULL_VERSION}
        self.runtime_version = runtime_version
        self.calls = []
        self.fns = {"ADLXQueryFullVersion": _FakeFn(self._query_full)}
        if with_init2:
            self.fns["ADLXInitialize2"] = _FakeFn(self._init2)
        else:
            self.fns["ADLXInitialize"] = _FakeFn(self._init1)

    def __getattr__(self, name):
        try:
            return self.__dict__["fns"][name]
        except KeyError:
            raise AttributeError(name) from None

    def _init2(self, ver, pp_sys, pp_map):
        self.calls.append(ver)
        if ver not in self.accept:
            return 5                                  # ADLX_BAD_VER
        pp_sys._obj.value = self.fake.system.addr
        pp_map._obj.value = self.fake.mapping.addr
        return 0

    def _init1(self, ver, pp_sys):
        self.calls.append(ver)
        if ver not in self.accept:
            return 5
        pp_sys._obj.value = self.fake.system.addr
        return 0

    def _query_full(self, out):
        if self.runtime_version is None:
            return NOT_SUPPORTED
        out._obj.value = self.runtime_version
        return 0


def card(**kw):
    base = {"name": "AMD Radeon RX 7900 XTX", "bus": (3, 0, 0), "total_vram_mb": 24560,
            "device_id": "744C", "usage": 37.5, "clock": 2400, "mem_clock": 1250, "temp": 55.5,
            "power": 280.0, "board_power": 310.0, "vram_mb": 2048}
    base.update(kw)
    return base


def reader(fake, index=0):
    g = AdlxGpu(index, runtime=adlx._init_runtime(FakeLib(fake)))
    g._fake = fake            # keep the fake COM objects (vtables and memory) alive with the reader
    return g


class ReadMetrics(unittest.TestCase):
    def test_reads_values_and_scales_mebibytes_to_bytes(self):
        g = reader(FakeAdlx([card()]))
        self.assertTrue(g.ok())
        self.assertEqual(g.name(), "AMD Radeon RX 7900 XTX")
        self.assertEqual(g.bus_id(), "0000:03:00.0")
        self.assertEqual(g.read(), {
            "util": 37.5, "mem_used": 2048 << 20, "mem_total": 24560 << 20,
            "temp": 55.5, "power": 280.0, "power_limit": None,
            "pcie_gen": None, "pcie_gen_max": None, "pcie_width": None,
            "pcie_rx_mb": None, "pcie_tx_mb": None,
            "sm_clock": 2400, "mem_clock": 1250, "throttle": None})

    def test_board_power_is_the_fallback_when_gpu_power_is_unsupported(self):
        g = reader(FakeAdlx([card(power=None, board_power=310.0)], support={"power": False}))
        r = g.read()
        self.assertEqual(r["power"], 310.0)
        self.assertEqual(g.read()["util"], 37.5)       # other readings stay intact

    def test_unsupported_metrics_stay_none(self):
        none = {"util": False, "clock": False, "mem_clock": False, "temp": False,
                "power": False, "board_power": False, "vram": False}
        g = reader(FakeAdlx([card()], support=none))
        r = g.read()
        for key in ("util", "temp", "power", "sm_clock", "mem_clock", "mem_used"):
            self.assertIsNone(r[key], key)
        self.assertEqual(r["mem_total"], 24560 << 20)   # TotalVRAM is static and still read

    def test_read_keys_match_telemetry_contract(self):
        g = reader(FakeAdlx([card()]))
        self.assertEqual(set(g.read()), set(GPU_KEYS))


class Cards(unittest.TestCase):
    def test_cards_are_sorted_by_pci_address_and_indexed(self):
        a = card(name="Radeon A", bus=(3, 0, 0), usage=10.0, temp=40.0, vram_mb=100)
        b = card(name="Radeon B", bus=(12, 0, 0), usage=99.0, temp=70.0, vram_mb=900)
        fake = FakeAdlx([b, a])                              # ADLX lists B before A
        rt = adlx._init_runtime(FakeLib(fake))
        g0, g1, g2 = AdlxGpu(0, rt), AdlxGpu(1, rt), AdlxGpu(2, rt)
        self.assertEqual((g0.name(), g0.bus_id()), ("Radeon A", "0000:03:00.0"))
        self.assertEqual((g1.name(), g1.bus_id()), ("Radeon B", "0000:0c:00.0"))
        self.assertEqual(g0.read()["util"], 10.0)
        self.assertEqual(g1.read()["util"], 99.0)
        self.assertFalse(g2.ok())
        self.assertIsNone(g2.name())
        self.assertIsNone(g2.bus_id())
        self.assertEqual(g2.read(), {})

    def test_missing_bdf_keeps_order_and_reports_no_bus(self):
        fake = FakeAdlx([card(name="First", bus=None), card(name="Second", bus=None)])
        rt = adlx._init_runtime(FakeLib(fake))
        self.assertEqual(AdlxGpu(0, rt).name(), "First")
        self.assertIsNone(AdlxGpu(0, rt).bus_id())
        self.assertTrue(AdlxGpu(0, rt).ok())

    def test_name_falls_back_to_device_id(self):
        g = reader(FakeAdlx([card(name=None, device_id="744C")]))
        self.assertEqual(g.name(), "AMD GPU (744C)")

    def test_missing_total_vram_stays_none(self):
        g = reader(FakeAdlx([card(total_vram_mb=None)]))
        self.assertIsNone(g.read()["mem_total"])


class Init(unittest.TestCase):
    def test_falls_back_to_the_runtime_version_when_the_sdk_version_is_rejected(self):
        fake = FakeAdlx([card()])
        runtime_version = (1 << 48) | (5 << 32) | (0 << 16) | 124
        lib = FakeLib(fake, accept={runtime_version}, runtime_version=runtime_version)
        rt = adlx._init_runtime(lib)
        self.assertIsNotNone(rt)
        self.assertEqual(lib.calls, [adlx._FULL_VERSION, runtime_version])
        self.assertTrue(AdlxGpu(0, rt).ok())

    def test_adlx_initialize_without_mapping_still_reads_the_card(self):
        fake = FakeAdlx([card()])
        rt = adlx._init_runtime(FakeLib(fake, with_init2=False))
        g = AdlxGpu(0, rt)
        self.assertTrue(g.ok())
        self.assertIsNone(g.bus_id())                 # no IADLMapping without ADLXInitialize2
        self.assertEqual(g.read()["util"], 37.5)

    def test_failed_init_leaves_no_reader(self):
        lib = FakeLib(FakeAdlx([card()]), accept=set())
        rt = adlx._init_runtime(lib)
        self.assertIsNone(rt)
        g = AdlxGpu(0, rt)
        self.assertFalse(g.ok())
        self.assertEqual(g.read(), {})

    def test_missing_dll_leaves_no_reader(self):
        with mock.patch.object(adlx, "_runtime", None), mock.patch.object(adlx, "_loaded", False), \
                mock.patch.object(adlx.ctypes, "CDLL", side_effect=OSError("not found")):
            g = AdlxGpu(0)
            self.assertFalse(g.ok())
            self.assertEqual(g.read(), {})


class Dispatch(unittest.TestCase):
    def test_gpu_reader_picks_adlx_on_windows_when_nvml_is_absent(self):
        class NoNvml:
            def ok(self):
                return False

        made = []

        class FakeAdlxGpu:
            def __init__(self, index=0):
                made.append(index)

        with mock.patch.object(telemetry, "_Nvml", return_value=NoNvml()), \
                mock.patch.object(telemetry, "AdlxGpu", FakeAdlxGpu), \
                mock.patch.object(telemetry.sys, "platform", "win32"):
            r = telemetry.gpu_reader(2)
        self.assertIsInstance(r, FakeAdlxGpu)
        self.assertEqual(made, [2])

    def test_gpu_reader_keeps_nvml_when_it_works(self):
        class Nvml:
            def ok(self):
                return True

        nv = Nvml()
        with mock.patch.object(telemetry, "_Nvml", return_value=nv), \
                mock.patch.object(telemetry, "AdlxGpu", side_effect=AssertionError("must not use ADLX")):
            self.assertIs(telemetry.gpu_reader(0), nv)

    def test_telemetry_samples_the_adlx_card(self):
        fake = FakeAdlx([card()])
        rt = adlx._init_runtime(FakeLib(fake))
        tel = Telemetry(gpu_indices=[0], gpu_factory=lambda i: AdlxGpu(i, runtime=rt))
        self.addCleanup(tel.stop)
        tel.stop()
        s = tel.sample()
        tel.record(s)
        snap = tel.snapshot()
        self.assertEqual(snap["static"]["gpus"], [{"index": 0, "name": "AMD Radeon RX 7900 XTX", "bus": "0000:03:00.0"}])
        self.assertEqual(snap["now"]["gpus"][0]["util"], 37.5)
        self.assertEqual(snap["now"]["gpus"][0]["mem_total"], 24560 << 20)
        self.assertEqual(snap["history"]["gpus"][0]["temp"][-1], 55.5)


if __name__ == "__main__":
    unittest.main()
