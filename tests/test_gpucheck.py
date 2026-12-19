"""The GPU check's verdicts for every kind of PC (NVIDIA old/new driver, AMD, Intel Arc, Apple, CPU only).
A card that PyTorch cannot use must always give a clear 'bad' line with what to do, never a silent CPU fallback."""
import unittest
from _load import load_misa

A = load_misa()

NV = {"name": "NVIDIA GeForce RTX 4070", "vendor": "nvidia", "vram_mb": 12282, "compute_cap": "8.9"}
NV_OLD = {"name": "NVIDIA GeForce GTX 1060 6GB", "vendor": "nvidia", "vram_mb": 6144, "compute_cap": "6.1"}
AMD = {"name": "Radeon RX 7900 XTX", "vendor": "amd", "vram_mb": 24576, "gfx": "gfx1100"}
ARC = {"name": "Intel Arc A770", "vendor": "intel", "vram_mb": 16384}
MAC = {"name": "Apple M3 Pro", "vendor": "apple", "vram_mb": 25000, "unified": True}

GOOD_TESTS = {"matmul_correct": {"ok": True, "max_rel_error": 1e-6}, "matmul_fp16": {"tflops": 80.0, "finite": True},
              "attention_fp16": {"ms": 1.0, "finite": True}, "vram_allocation": {"ok": True, "allocated_mb": 10000, "asked_mb": 10000}}


def hw(*gpus):
    return {"cpu": {"name": "x"}, "ram": {"total_mb": 32768}, "gpus": list(gpus)}


def bench(kind="cuda", name="card", cuda="13.0", hip=None, tests=None, vram=None):
    dev = {"type": kind, "name": name}
    if vram:
        dev["vram_total"] = vram * 2**20
    return {"torch": "2.10.0", "cuda": cuda, "hip": hip, "device": dev, "tests": GOOD_TESTS if tests is None else tests}


class DiagnosisTest(unittest.TestCase):
    def levels(self, out):
        return [lv for lv, _ in out]

    def text(self, out):
        return " ".join(t for _, t in out)

    def test_nvidia_working(self):
        out = A.gpu_diagnosis(hw(NV), "cuda", bench(name=NV["name"], vram=12282), {"nvidia_driver": "580.1", "driver_cuda": "13.0"})
        self.assertEqual(self.levels(out), ["good"])

    def test_nvidia_driver_too_old_for_cuda_build(self):
        out = A.gpu_diagnosis(hw(NV_OLD), "cuda", bench(kind="cpu", cuda="13.0"),
                              {"nvidia_driver": "535.2", "driver_cuda": "12.2"})
        self.assertEqual(self.levels(out), ["bad"])
        self.assertIn("CUDA up to 12.2", self.text(out))
        self.assertIn("PyTorch 2.14 with CUDA 12.6", self.text(out))
        self.assertIn("Update the NVIDIA driver", self.text(out))

    def test_nvidia_no_driver(self):
        out = A.gpu_diagnosis(hw(NV), "cuda", bench(kind="cpu"), {"nvidia_smi": "not found or not working"})
        self.assertIn("driver is missing", self.text(out))
        self.assertEqual(self.levels(out), ["bad"])

    def test_wrong_build_for_vendor(self):
        out = A.gpu_diagnosis(hw(AMD), "rocm", bench(kind="cpu", cuda="13.0", hip=None), {"kfd_access": True})
        self.assertIn("NVIDIA (CUDA) build", self.text(out))
        out = A.gpu_diagnosis(hw(NV), "cuda", bench(kind="cpu", cuda=None, hip="7.2"), {"nvidia_driver": "580", "driver_cuda": "13.0"})
        self.assertIn("AMD (ROCm) build", self.text(out))

    def test_amd_permissions_and_missing_kfd(self):
        out = A.gpu_diagnosis(hw(AMD), "rocm", bench(kind="cpu", cuda=None, hip="7.2"), {"kfd_access": False})
        self.assertIn("usermod -aG render,video", self.text(out))
        out = A.gpu_diagnosis(hw(AMD), "rocm", bench(kind="cpu", cuda=None, hip="7.2"), {"kfd_access": None})
        self.assertIn("/dev/kfd", self.text(out))
        out = A.gpu_diagnosis(hw(AMD), "rocm", bench(kind="cpu", cuda=None, hip="7.2"), {"kfd_access": True})
        self.assertIn("kernel or linux-firmware is too old", self.text(out))


    def test_amd_working(self):
        out = A.gpu_diagnosis(hw(AMD), "rocm", bench(name="AMD Radeon RX 7900 XTX", cuda=None, hip="7.2", vram=24560), {"kfd_access": True})
        self.assertEqual(self.levels(out), ["good"])

    def test_intel_and_apple_not_seen(self):
        self.assertIn("Intel's GPU driver", self.text(A.gpu_diagnosis(hw(ARC), "xpu", bench(kind="cpu", cuda=None), {})))
        self.assertIn("Metal", self.text(A.gpu_diagnosis(hw(MAC), "mps", bench(kind="cpu", cuda=None), {})))
        self.assertEqual(self.levels(A.gpu_diagnosis(hw(MAC), "mps", bench(kind="mps", cuda=None, tests={}), {})), ["good"])
        self.assertEqual(self.levels(A.gpu_diagnosis(hw(ARC), "xpu", bench(kind="xpu", cuda=None, tests={}), {})), ["good"])

    def test_cpu_only_pc(self):
        out = A.gpu_diagnosis(hw(), "cpu", bench(kind="cpu", cuda=None), {})
        self.assertEqual(self.levels(out), ["info"])

    def test_broken_math_and_nan(self):
        t = dict(GOOD_TESTS, matmul_correct={"ok": False, "max_rel_error": 0.9}, attention_fp16={"ms": 1, "finite": False})
        out = A.gpu_diagnosis(hw(AMD), "rocm", bench(cuda=None, hip="7.2", tests=t), {"kfd_access": True})
        self.assertEqual(self.levels(out), ["bad", "bad"])
        self.assertIn("WRONG results", self.text(out))
        self.assertIn("NaN", self.text(out))

    def test_vram_not_usable_and_torch_broken(self):
        t = dict(GOOD_TESTS, vram_allocation={"ok": False, "allocated_mb": 2000, "asked_mb": 10000})
        self.assertEqual(self.levels(A.gpu_diagnosis(hw(NV), "cuda", bench(tests=t), {})), ["warn"])
        out = A.gpu_diagnosis(hw(NV), "cuda", {"error": "ImportError: libcudart.so.13"}, {})
        self.assertIn("Repair engine", self.text(out))

    def test_ver_tuple(self):
        self.assertLess(A._ver_tuple("12.2"), A._ver_tuple("13.0"))
        self.assertEqual(A._ver_tuple("12.8.1"), (12, 8))


class TorchChoiceTest(unittest.TestCase):
    """Which PyTorch build each NVIDIA card/driver gets (no silent install of a build that cannot use the card)."""
    def test_matrix(self):
        new_drv = {"driver_cuda": "13.0"}
        old_drv = {"driver_cuda": "12.4"}
        ancient = {"driver_cuda": "11.4"}
        cases = [  # (card, driver, expected index or None, requirement, words in the reason)
            (NV, new_drv, None, "torch", ""),                                       # Ada + new driver: newest
            ({"compute_cap": "12.0"}, new_drv, None, "torch", ""),                  # RTX 50 + new driver
            (NV_OLD, new_drv, "cu126", "torch<2.15", "older than the newest"),      # Pascal: last build for it
            ({"compute_cap": "7.0"}, new_drv, "cu126", "torch<2.15", "older"),      # Volta
            (NV, old_drv, "cu126", "torch<2.15", "CUDA up to 12.4"),                # Ada + 12.x driver
            ({"compute_cap": "12.0"}, old_drv, None, "torch", "needs a driver for CUDA 13"),
            (NV, ancient, None, "torch", "Update the driver"),
            (NV, {}, None, "torch", ""),                                             # driver unknown: default
            ({}, {}, None, "torch", ""),
        ]
        for gpu, drv, idx, req, why in cases:
            with self.subTest(gpu=gpu.get("compute_cap"), drv=drv):
                got_idx, got_req, got_why = A.torch_choice("cuda", gpu, drv)
                self.assertEqual(bool(got_idx) and got_idx[0].endswith(idx or "-"), bool(idx))
                self.assertEqual(got_req, req)
                self.assertIn(why, got_why)

    def test_other_backends_untouched_and_pypi_fallback(self):
        for b in ("rocm", "xpu", "mps", "cpu"):
            self.assertEqual(A.torch_choice(b, AMD, {})[:2], (None, "torch"))
        self.assertIn(None, A.torch_indexes("cuda"))          # PyPI when download.pytorch.org is blocked
        self.assertIn(None, A.torch_indexes("cpu"))
        self.assertNotIn(None, A.torch_indexes("rocm"))       # PyPI's build is CUDA: never for AMD


class ReviewFixesTest(unittest.TestCase):
    """Round 24 code-review fixes that can be checked without a GPU."""

    def test_memory_test_error_is_a_warning_not_a_crash(self):
        t = dict(GOOD_TESTS, vram_allocation={"error": "CUDA out of memory"})
        out = A.gpu_diagnosis(hw(NV), "cuda", bench(name=NV["name"], vram=12282, tests=t),
                              {"nvidia_driver": "580.1", "driver_cuda": "13.0"})
        self.assertIn("warn", [lv for lv, _ in out])
        self.assertIn("could not be filled", " ".join(x for _, x in out))

    def test_only_cuda_and_rocm_devices_are_steered(self):
        xpu = {"engine_devices": {"devices": [{"type": "xpu", "vram_total": 8}, {"type": "xpu", "vram_total": 16}]}}
        self.assertEqual(A.best_torch_device(xpu), (0, 0))
        mixed = {"engine_devices": {"devices": [{"type": "cuda", "vram_total": 8}, {"type": "xpu", "vram_total": 16}]}}
        self.assertEqual(A.best_torch_device(mixed), (0, 0))
        cuda = {"engine_devices": {"devices": [{"type": "cuda", "vram_total": 8}, {"type": "cuda", "vram_total": 16}]}}
        self.assertEqual(A.best_torch_device(cuda), (1, 2))


class AmdTest(unittest.TestCase):
    """Linux + AMD is the main target: every reason ROCm PyTorch can miss the card, and the HSA override choice."""
    RDNA2 = {"name": "Radeon RX 6700 XT", "vendor": "amd", "vram_mb": 12288, "gfx": "gfx1031"}
    RDNA3_APU = {"name": "Radeon 780M", "vendor": "amd", "vram_mb": 4096, "gfx": "gfx1103"}
    RDNA4 = {"name": "Radeon RX 9070 XT", "vendor": "amd", "vram_mb": 16304, "gfx": "gfx1201"}
    RDNA1 = {"name": "Radeon RX 5700 XT", "vendor": "amd", "vram_mb": 8176, "gfx": "gfx1010"}
    THEROCK = ["gfx1030", "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1200", "gfx1201"]

    def why(self, card, drv, archs=None, hip="10.0"):
        b = bench(kind="cpu", cuda=None, hip=hip)
        if archs:
            b["arch_list"] = archs
        return " ".join(t for _, t in A.gpu_diagnosis(hw(card), "rocm", b, dict({"kfd_access": True}, **drv)))

    def test_driver_not_loaded(self):
        self.assertIn("amdgpu kernel driver is not loaded", self.why(AMD, {"amdgpu_loaded": False}))

    def test_render_node_permission(self):
        self.assertIn("/dev/dri/renderD*", self.why(AMD, {"render_access": False}))

    def test_wrong_override_in_environment(self):
        self.assertIn("HSA_OVERRIDE_GFX_VERSION=9.0.0 is set in your environment", self.why(self.RDNA4, {"hsa_override_env": "9.0.0"}))

    def test_too_old_card_is_named(self):
        t = self.why(self.RDNA1, {}, archs=self.THEROCK)
        self.assertIn("no code for this card (gfx1010)", t)
        self.assertIn("RDNA1", t)

    def test_new_card_on_old_kernel(self):
        self.assertIn("linux-firmware is too old", self.why(self.RDNA4, {}, archs=self.THEROCK))

    def test_each_generation_working(self):
        for card in (self.RDNA2, AMD, self.RDNA4):          # RDNA2 (via override), RDNA3, RDNA4
            b = bench(name=card["name"], cuda=None, hip="10.0", vram=card["vram_mb"])
            out = A.gpu_diagnosis(hw(card), "rocm", b, {"kfd_access": True, "render_access": True})
            self.assertEqual([lv for lv, _ in out], ["good"], card["name"])
        apu = A.finish_gpu_list([dict(self.RDNA3_APU, vram_mb=512, gtt_mb=15800)])[0]
        b = bench(name=apu["name"], cuda=None, hip="10.0", vram=8000)   # PyTorch may report less than carve-out + GTT
        out = A.gpu_diagnosis(hw(apu), "rocm", b, {"kfd_access": True})
        self.assertNotIn("bad", [lv for lv, _ in out])
        self.assertNotIn("warn", [lv for lv, _ in out])

    def test_override_only_when_the_build_lacks_the_card(self):
        self.assertEqual(A.hsa_override(self.RDNA2, self.THEROCK), "10.3.0")      # gfx1031 is not built: run as gfx1030
        self.assertIsNone(A.hsa_override(self.RDNA3_APU, self.THEROCK))          # TheRock builds have gfx1103 code
        self.assertEqual(A.hsa_override(self.RDNA3_APU, ["gfx1030", "gfx1100"]), "11.0.0")   # an older build does not
        self.assertEqual(A.hsa_override(self.RDNA3_APU, []), "11.0.0")           # unknown build: the known table
        self.assertIsNone(A.hsa_override(AMD, self.THEROCK))
        self.assertIsNone(A.hsa_override(NV, self.THEROCK))
        self.assertIsNone(A.hsa_override(self.RDNA2, ["gfx1031:xnack-"]))      # target names may carry features


class RocmMetadataAfterOneCard(unittest.TestCase):
    """The owner's menu 7 -> 1 failed with ResolutionImpossible: after a one-card install torch's metadata still asked
    for rocm[device-all], which PyPI cannot give, so ComfyUI's requirements could not resolve. Real pip, fake wheels."""

    @staticmethod
    def wheel(out, name, ver, reqs=(), extras=None):
        import os, zipfile
        di = f"{name.replace('-', '_')}-{ver}.dist-info"
        meta = f"Metadata-Version: 2.1\nName: {name}\nVersion: {ver}\n"
        meta += "".join(f"Requires-Dist: {r}\n" for r in reqs)
        for e, rs in (extras or {}).items():
            meta += f"Provides-Extra: {e}\n" + "".join(f'Requires-Dist: {r}; extra == "{e}"\n' for r in rs)
        with zipfile.ZipFile(os.path.join(out, f"{name.replace('-', '_')}-{ver}-py3-none-any.whl"), "w") as z:
            z.writestr(f"{di}/METADATA", meta)
            z.writestr(f"{di}/WHEEL", "Wheel-Version: 1.0\nGenerator: t\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
            z.writestr(f"{di}/RECORD", "")

    def setUp(self):
        import os, subprocess, sys, tempfile
        self.tmp = tempfile.mkdtemp()
        self.amd, self.pypi = os.path.join(self.tmp, "amd"), os.path.join(self.tmp, "pypi")
        os.makedirs(self.amd)
        os.makedirs(self.pypi)
        self.wheel(self.amd, "torch", "2.15.0", ["rocm[device-all,libraries]==10.0.*"])
        self.wheel(self.amd, "rocm", "10.0.0", ["rocm-sdk-core==10.0.0"],
                   {"libraries": ["rocm-sdk-libraries==10.0.0"],
                    "device-all": ["rocm-sdk-device-gfx1100==10.0.0", "rocm-sdk-device-gfx942==10.0.0"],
                    "device-gfx1100": ["rocm-sdk-device-gfx1100==10.0.0"],
                    "device-gfx942": ["rocm-sdk-device-gfx942==10.0.0"]})
        for n in ("rocm-sdk-core", "rocm-sdk-libraries", "rocm-sdk-device-gfx1100", "rocm-sdk-device-gfx942"):
            self.wheel(self.amd, n, "10.0.0")
        self.wheel(self.pypi, "torchsde", "0.2.6", ["torch>=1.6"])
        venv = os.path.join(self.tmp, "venv")
        r = subprocess.run([sys.executable, "-m", "venv", venv], capture_output=True)    # ensurepip: offline
        if r.returncode:
            self.skipTest("no venv module")
        self.py = os.path.join(venv, "bin", "python")
        site = subprocess.run([self.py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                              capture_output=True, text=True).stdout.strip()
        self.pip = lambda *a: subprocess.run([self.py, "-m", "pip", "install", "-q", "--no-index",
                                              "--disable-pip-version-check"] + list(a), capture_output=True,
                                             text=True, env=dict(os.environ, PIP_NO_CACHE_DIR="1"))
        self.site = site
        self.saved = {k: getattr(A, k) for k in ("engine_env",)}
        A.engine_env = lambda *a, **k: None

    def tearDown(self):
        import shutil
        for k, v in self.saved.items():
            setattr(A, k, v)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def meta(self):
        import glob
        with open(glob.glob(self.site + "/torch-*.dist-info/METADATA")[0], encoding="utf-8") as f:
            return f.read()

    def resolve(self):
        import os
        req = os.path.join(self.tmp, "req.txt")
        with open(req, "w") as f:
            f.write("torch\ntorchsde\n")
        # the update's pip run: PyPI only, torch already installed
        return self.pip("--dry-run", "-f", self.pypi, "-r", req)

    def test_one_card_install_no_longer_breaks_later_pip_runs(self):
        import glob
        self.assertEqual(self.pip("-f", self.amd, "--no-deps", "torch").returncode, 0)
        self.assertEqual(self.pip("-f", self.amd, "rocm[device-gfx1100,libraries]==10.0.*").returncode, 0)
        before = self.resolve()
        self.assertNotEqual(before.returncode, 0)                                   # the owner's failure
        self.assertIn("rocm-sdk-device-gfx942", before.stdout + before.stderr)
        res = A.fix_rocm_metadata(self.py, A.Settings())
        self.assertEqual((res.get("fixed"), res.get("target")), (["torch"], "gfx1100"))
        after = self.resolve()
        self.assertEqual(after.returncode, 0, after.stdout + after.stderr)
        meta = self.meta()
        self.assertIn("Requires-Dist: rocm[device-gfx1100,libraries]==10.0.*", meta)
        self.assertTrue(glob.glob(self.site + "/torch-*.dist-info/METADATA.misa-orig"))
        self.assertEqual(A.fix_rocm_metadata(self.py, A.Settings()).get("fixed"), [])     # second run: nothing to do

    def test_full_install_is_left_alone(self):
        self.assertEqual(self.pip("-f", self.amd, "torch").returncode, 0)
        res = A.fix_rocm_metadata(self.py, A.Settings())
        self.assertEqual((res.get("fixed"), res.get("why")), ([], "device-all complete"))
        self.assertIn("device-all", self.meta())


class RocmOneCard(unittest.TestCase):
    """PyTorch's ROCm 10 torch requires rocm[device-all] (~6 GB of libraries for every AMD generation); Misa installs
    the libraries for the card's own gfx target only, and falls back to the full install when that does not work."""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp()
        A.PATHS.reset(self.tmp)
        A.ensure_dirs()
        self.saved = {k: getattr(A, k) for k in ("pip_install", "run_quiet", "engine_python", "load_hw_cache")}
        self.calls = []
        self.deps = ["filelock", "rocm[device-all,libraries]==10.0.*", "triton-rocm~=3.9.0; platform_system == \"Linux\"",
                     "numpy", "pillow (!=8.3.*,>=5.3.0)"]
        self.fail_deps = False

        def pip(py, args, settings=None, label="pip"):
            self.calls.append(list(args))
            if self.fail_deps and any(a.startswith("rocm[") for a in args):
                return 1, "ERROR: no matching distribution"
            return 0, ""
        A.pip_install = pip
        A.run_quiet = lambda cmd, **k: "MISA_DEPS " + A.json.dumps(self.deps) if "MISA_DEPS" in " ".join(cmd) else ""

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(A, k, v)

    def test_amd_card_gets_its_own_libraries_only(self):
        self.assertTrue(A.install_torch("py", "rocm", A.Settings(), hw(AMD)))
        self.assertIn("--no-deps", self.calls[0])
        self.assertIn("rocm[device-gfx1100,libraries]==10.0.*", self.calls[1])
        self.assertNotIn("filelock; extra", " ".join(self.calls[1]))
        self.assertEqual(len(self.calls), 2)                     # no full install afterwards

    def test_falls_back_to_the_full_install(self):
        self.fail_deps = True
        self.assertTrue(A.install_torch("py", "rocm", A.Settings(), hw(AMD)))
        self.assertEqual(self.calls[-1][:4], ["--upgrade", "torch", "torchvision", "torchaudio"])
        self.calls, self.fail_deps = [], False
        self.deps = ["filelock", "rocm[libraries]==7.2.*"]       # an index whose torch has no device-all: full install
        self.assertTrue(A.install_torch("py", "rocm", A.Settings(), hw(AMD)))
        self.assertEqual(self.calls[-1][:4], ["--upgrade", "torch", "torchvision", "torchaudio"])

    def test_other_cards_and_nightly_use_the_normal_install(self):
        A.install_torch("py", "cuda", A.Settings(), hw(NV))
        self.assertNotIn("--no-deps", self.calls[0])
        self.calls = []
        A.install_torch("py", "rocm", A.Settings(), hw(dict(AMD, gfx="")))
        self.assertNotIn("--no-deps", self.calls[0])
        self.calls = []
        s = A.Settings()
        s["torch_channel"] = "nightly"
        A.install_torch("py", "rocm", s, hw(AMD))
        self.assertNotIn("--no-deps", self.calls[0])

    def test_free_space_offers_the_other_generations_only(self):
        import os
        site = os.path.join(self.tmp, "site")
        lib = os.path.join(site, "_rocm_sdk_libraries", ".kpack")
        os.makedirs(lib)
        for gfx in ("gfx1100", "gfx1010", "gfx942"):
            di = os.path.join(site, f"rocm_sdk_device_{gfx}-10.0.0.dist-info")
            os.makedirs(di)
            f = os.path.join(lib, f"blas_lib_{gfx}.kpack")
            open(f, "w").write("x" * 100)
            with open(os.path.join(di, "RECORD"), "w") as r:
                r.write(f"_rocm_sdk_libraries/.kpack/blas_lib_{gfx}.kpack,sha256=x,100\n"
                        f"rocm_sdk_device_{gfx}-10.0.0.dist-info/RECORD,,\n../../../outside.txt,sha256=y,1\n")
        A.engine_python = lambda: "py"
        A.load_hw_cache = lambda: hw(AMD)
        A.run_quiet = lambda cmd, **k: site + "\n"
        names, paths, own = A.rocm_other_card_files()
        self.assertEqual((names, own), (["gfx1010", "gfx942"], "gfx1100"))
        self.assertNotIn(os.path.join(lib, "blas_lib_gfx1100.kpack"), paths)
        self.assertIn(os.path.join(lib, "blas_lib_gfx942.kpack"), paths)
        self.assertFalse(any("outside" in p for p in paths))      # nothing outside site-packages
        os.remove(os.path.join(site, "rocm_sdk_device_gfx1100-10.0.0.dist-info", "RECORD"))
        os.rmdir(os.path.join(site, "rocm_sdk_device_gfx1100-10.0.0.dist-info"))
        self.assertIsNone(A.rocm_other_card_files())              # own package missing: offer nothing


if __name__ == "__main__":
    unittest.main()
