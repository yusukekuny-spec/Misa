#!/usr/bin/env python3
"""Misa's test run on the real PC (the graphics card cannot be tested anywhere else). Made to be driven by Claude Code:

    python3 pc_test.py check  [--misa FOLDER]    look only: finds Misa, says what a run would do and download
    python3 pc_test.py start  [--misa FOLDER]    run everything in the background (again = go on where it stopped)
    python3 pc_test.py wait   [--seconds 540]    print news; exit 0 = finished, 10 = still running, 1 = it died
    python3 pc_test.py status                    the state of every step
    python3 pc_test.py stop                      stop the run (Misa closes its ComfyUI itself)
    python3 pc_test.py pack                      make the result zips again (after adding notes.md)

Extra: start --redo STEP[,STEP] runs finished steps again; --no-download never downloads models.
It only uses Misa's own commands, writes new assets named pc_* and bench_*, and leaves settings, models and your assets alone.
Standard library only. Everything it records goes to run/ next to this file (or $MISA_PC_RUN)."""
import argparse, contextlib, glob, hashlib, json, os, re, shutil, signal, struct, subprocess, sys, tempfile, threading, time, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.abspath(os.environ.get("MISA_PC_RUN") or os.path.join(HERE, "run"))
STATE_F, LOGS, PID_F = os.path.join(RUN, "state.json"), os.path.join(RUN, "logs"), os.path.join(RUN, "runner.pid")
PIECE_MB = 25                       # one result zip stays under this where the files allow it
SEED = "7"                          # the same for every model, so the engines and resolutions can be compared
IMAGES = (".png", ".jpg", ".jpeg", ".webp")
MODEL_SETS = ("trellis2", "trellis2_bf16", "pixal3d", "pixal3d_mv", "upscaler")
COMPARE = ["pixal3d:int8", "trellis2:int8", "trellis2:bf16"]


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def load(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".tmp", path)


def say(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def scrub(text):
    """No home folder (user name) and no sign-in inside a URL in anything that is sent."""
    text = re.sub(r"(https?://)[^/@\s\"']+@", r"\1", text)
    home = os.path.expanduser("~")
    return text.replace(home, "~") if len(home) > 3 else text


# ---------------------------------------------------------------- finding Misa
def is_misa(folder):
    return os.path.isfile(os.path.join(folder, "misa.py")) and os.path.isfile(os.path.join(folder, "misa.sh"))


def find_misa():
    """Every installed Misa (with its ComfyUI) in the usual places."""
    home, user = os.path.expanduser("~"), os.path.basename(os.path.expanduser("~"))
    pats = [os.getcwd(), os.path.join(home, "*isa*"), os.path.join(home, "*", "*isa*"), os.path.join(home, "*", "*", "*isa*"),
            f"/run/media/{user}/*/*isa*", f"/media/{user}/*/*isa*", "/mnt/*/*isa*"]
    found = []
    for p in pats:
        for d in sorted(glob.glob(p)):
            real = os.path.realpath(d)
            if is_misa(real) and os.path.isdir(os.path.join(real, "bin", "ComfyUI")) and real not in found:
                found.append(real)
    return found


def misa_python(root):
    own = os.path.join(root, "runtime", "python", "bin", "python3")
    return own if os.access(own, os.X_OK) else (shutil.which("python3") or sys.executable)


def misa_version(root):
    with contextlib.suppress(OSError):
        with open(os.path.join(root, "misa.py"), encoding="utf-8") as f:
            m = re.search(r'^MISA_VERSION\s*=\s*"([^"]+)"', f.read(), re.M)
            return m.group(1) if m else "?"
    return "?"


def vtuple(v):
    return tuple(int(x) for x in re.findall(r"\d+", v or "")[:3])


def misa_open(root):
    """True when another Misa window or job holds this folder."""
    import fcntl
    try:
        with open(os.path.join(root, "config", "misa.lock"), "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        pass
    return False


# ---------------------------------------------------------------- the part that runs inside Misa's own code
def driver(what, root):
    """`_driver models-list|models-get|update|tools ROOT`: calls functions of the installed misa.py. Prints one JSON line last."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("misa_installed", os.path.join(root, "misa.py"))
    A = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(A)
    A.RT.noninteractive = True
    out = {}
    if what == "tools":
        A.RT.read_only = True
        out = {t: A.tool_exe(A.load_settings(), t) for t in ("blender", "godot")}
    elif what == "models-list":
        A.RT.read_only = True
        for s in A.STARTER:
            if s["id"] in MODEL_SETS:
                gone = [(r, p) for r, p, folder in s["files"]
                        if not os.path.isfile(os.path.join(A.PATHS.models, folder, os.path.basename(p)))]
                size = sum((A.HF_PINNED.get(k) or (0, 0, 67_000_000))[2] for k in gone)
                out[s["id"]] = {"missing": [os.path.basename(p) for _, p in gone], "bytes": size}
    else:
        if not A.acquire_instance_lock():
            sys.exit("Misa is open in another window")
        A.ensure_dirs()
        if what == "update":
            out["result"] = A.update_misa(A.load_settings())
        else:
            for s in A.STARTER:
                if s["id"] in MODEL_SETS:
                    out[s["id"]] = bool(A.download_starter(s))
    print("DRIVER " + json.dumps(out), flush=True)


def points(path):
    """Every vertex of a plain GLB as (x, y, z), without NumPy: this has to work with the PC's own Python."""
    with open(path, "rb") as f:
        blob = f.read()
    if blob[:4] != b"glTF":
        raise ValueError("not a GLB")
    n = struct.unpack_from("<I", blob, 12)[0]
    doc = json.loads(blob[20:20 + n])
    if any("compress" in x or "Compress" in x for x in doc.get("extensionsRequired") or []):
        raise ValueError("a compressed GLB")
    out = []
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            acc = doc["accessors"][prim["attributes"]["POSITION"]]
            view = doc["bufferViews"][acc["bufferView"]]
            if acc["componentType"] != 5126:
                raise ValueError("a quantized GLB")
            start = 28 + n + view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            step = view.get("byteStride", 12)
            out += [struct.unpack_from("<3f", blob, start + i * step) for i in range(acc["count"])]
    return out


def behind(path):
    """How far something stands out behind her at the height of the chest, and on which side. In shares of her height;
    she looks along +Z and her left is +X."""
    p = points(path)
    low, high = min(v[1] for v in p), max(v[1] for v in p)
    tall = high - low
    chest = [v for v in p if .62 < (v[1] - low) / tall < .77]
    hips = [v for v in p if .5 < (v[1] - low) / tall < .58]
    if not chest or not hips or tall <= 0:
        raise ValueError("no body in it")
    back = min(v[2] for v in hips)                       # the hips are the same in both kits
    far = [v for v in chest if v[2] < back - .03 * tall]
    return {"stands_out": round(max(0., back - min(v[2] for v in chest)) / tall, 3),
            "side": None if not far else "left" if sum(v[0] for v in far) / len(far) > sum(v[0] for v in hips) / len(hips) else "right"}


# ---------------------------------------------------------------- running one command
class VramWatch(threading.Thread):
    """The card's used memory as the driver reports it (sysfs, AMD), so the peak counts everything on the card."""
    def __init__(self):
        super().__init__(daemon=True)
        best = (0, None)
        for p in glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"):
            with contextlib.suppress(OSError, ValueError):
                best = max(best, (self.read(p), p))
        self.total, src = best
        self.src = src and src.replace("_total", "_used")
        self.start_mb = self.peak_mb = None
        self.over = threading.Event()

    @staticmethod
    def read(p):
        with open(p) as f:
            return int(f.read()) // 2**20

    def run(self):
        while self.src and not self.over.is_set():
            with contextlib.suppress(OSError, ValueError):
                used = self.read(self.src)
                self.start_mb = used if self.start_mb is None else self.start_mb
                self.peak_mb = max(used, self.peak_mb or 0)
            self.over.wait(0.5)

    def result(self):
        self.over.set()
        return {"card_mb": self.total, "before_mb": self.start_mb, "peak_mb": self.peak_mb} if self.peak_mb else None


CHILD = [None]


def end_child(p):
    """Ask first (Misa then stops its own ComfyUI), force only what is left of the group we started."""
    for sig, wait in ((signal.SIGTERM, 45), (signal.SIGKILL, 10)):
        end = time.time() + wait
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, sig)
            while time.time() < end:          # misa.sh ends at once; wait for the misa.py under it too
                p.poll()
                os.killpg(p.pid, 0)
                time.sleep(0.2)
            continue
        return


def run_cmd(cmd, log, cwd, timeout, env=None):
    """Run it with no keyboard, everything into `log`. (exit code or 'timeout', output, seconds, vram)"""
    e = dict(os.environ, NO_COLOR="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", GIT_TERMINAL_PROMPT="0", **(env or {}))
    path = os.path.join(LOGS, log)
    vram, t0 = VramWatch(), time.time()
    vram.start()
    with open(path, "a", encoding="utf-8", errors="replace") as f:
        f.write(f"\n===== {now()} {' '.join(cmd)}\n")
        f.flush()
        start = f.tell()
        p = CHILD[0] = subprocess.Popen(cmd, cwd=cwd, env=e, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        try:
            rc = p.wait(timeout)
        except subprocess.TimeoutExpired:
            end_child(p)
            rc = "timeout"
        CHILD[0] = None
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read().decode("utf-8", "replace")
    return rc, text, round(time.time() - t0, 1), vram.result()


# ---------------------------------------------------------------- settings a forced test must not leave behind
KEEP = os.path.join(RUN, "config-before-test")
CONF = ("settings.json", "state.json")


def keep_config(root):
    os.makedirs(KEEP, exist_ok=True)
    for n in CONF:
        with contextlib.suppress(FileNotFoundError):
            shutil.copy2(os.path.join(root, "config", n), os.path.join(KEEP, n))
    save(os.path.join(KEEP, "complete"), True)


def put_config_back(root):
    """Also after a stop or a power cut in the middle of a forced test: the copy is on the disk."""
    if os.path.isfile(os.path.join(KEEP, "complete")):
        for n in CONF:
            src, dst = os.path.join(KEEP, n), os.path.join(root, "config", n)
            if os.path.isfile(src):
                shutil.copy2(src, dst + ".tmp")
                os.replace(dst + ".tmp", dst)
    shutil.rmtree(KEEP, ignore_errors=True)


# ---------------------------------------------------------------- the run
class Run:
    def __init__(self, st):
        self.st, self.root = st, st["misa"]
        self.sheet = os.path.join(HERE, "pictures", "sana_sheet.png")
        self.front = os.path.join(HERE, "pictures", "sana.png")
        own = os.path.join(HERE, "private", "views.zip")          # only in a kit made with --private, never in the repository
        self.private_views = os.path.isfile(own)
        self.views = own if self.private_views else os.path.join(HERE, "pictures", "marker_plain.zip")
        own = os.path.join(HERE, "private", "character.glb")
        self.character = own if os.path.isfile(own) else None

    def misa(self, args, log, timeout):
        return run_cmd(["bash", os.path.join(self.root, "misa.sh")] + args, log, self.root, timeout)

    def drive(self, what, log, timeout):
        rc, text, secs, _ = run_cmd([misa_python(self.root), os.path.abspath(__file__), "_driver", what, self.root], log,
                                    self.root, timeout)
        got = re.findall(r"^DRIVER (\{.*\})$", text, re.M)
        return rc, (json.loads(got[-1]) if got else None), text, secs

    # ---- update
    def update(self):
        before, want = misa_version(self.root), load(os.path.join(HERE, "kit.json"), {}).get("misa", "0.1.4")
        rc, got, text, secs = self.drive("update", "update.log", 3600)
        res = {"from": before, "self_update": (got or {}).get("result") or f"stopped (exit {rc})", "seconds": secs}
        if vtuple(misa_version(self.root)) < vtuple(want):
            res["self_update_said"] = scrub("\n".join(ln for ln in text.strip().splitlines() if not ln.startswith("DRIVER"))[-700:])
            res["from_kit"] = self.update_from_kit()
        res["to"] = misa_version(self.root)
        good = vtuple(res["to"]) >= vtuple(want)
        res["ok"], res["needs"] = good, None if good else f"Misa is still {res['to']}; the tests need {want}"
        res["note"] = f"{before} -> {res['to']}" + (" with the copy in the test kit, because Misa's own update could not"
                                                    if "from_kit" in res else " by Misa's own update")
        return res

    def update_from_kit(self):
        """Misa's own update did not work (usually: this PC is not signed in to the private repository). The kit has the
        published version: same rules as Misa's update (never over hand edits, its tests must pass, old copy kept)."""
        bundle, src = os.path.join(HERE, "misa.bundle"), os.path.join(HERE, "misa-source.zip")
        kit = load(os.path.join(HERE, "kit.json"), {})
        known = kit.get("published", [])
        if not os.path.isfile(src):
            return "this kit has no copy of Misa"
        live = os.path.join(self.root, "misa.py")
        with open(live, "rb") as f:
            old = f.read()
        if hashlib.sha1(b"blob %d\0" % len(old) + old).hexdigest() not in known:
            return "stopped: this misa.py is not a published version (changed by hand?), so it was left alone"
        tmp = tempfile.mkdtemp(prefix="misa-kit-")
        try:
            with zipfile.ZipFile(src) as z:
                z.extractall(tmp)
                for i in z.infolist():                    # zipfile forgets which files are programs
                    if (i.external_attr >> 16) & 0o111 and not i.is_dir():
                        os.chmod(os.path.join(tmp, i.filename), 0o755)
            rc, text, _, _ = run_cmd([misa_python(self.root), "-I", os.path.join(tmp, "tests", "run_tests.py"),
                                      os.path.join(tmp, "misa.py")], "update-tests.log", tmp, 3600, {"MISA_NO_DEBUG_LOG": "1"})
            if rc != 0:
                return "stopped: the new version's own tests fail on this PC:\n" + scrub(text[-1500:])
            vdir = os.path.join(self.root, "versions")
            os.makedirs(vdir, exist_ok=True)
            shutil.copy2(live, os.path.join(vdir, f"misa-{misa_version(self.root)}-{time.strftime('%Y%m%d-%H%M%S')}.py"))
            if os.path.isdir(os.path.join(self.root, ".git")):
                git = ["git", "-c", f"safe.directory={self.root}", "-C", self.root]
                for args in (["fetch", "-q", bundle, kit.get("ref", "main")], ["merge", "-q", "--ff-only", "FETCH_HEAD"]):
                    rc, text, _, _ = run_cmd(git + args, "update.log", self.root, 300)
                    if rc != 0:
                        return f"stopped: git {args[0]} failed: " + scrub(text[-400:])
                return "installed (git)"
            keep = os.path.join(vdir, "before-kit-" + time.strftime("%Y%m%d-%H%M%S"))
            files = [os.path.relpath(os.path.join(d, n), tmp) for d, _, ns in os.walk(tmp) for n in ns]
            files = [r for r in files if "__pycache__" not in r]
            for rel in sorted(files, key=lambda r: r == "misa.py"):       # misa.py last: until then the old one runs
                dst, new = os.path.join(self.root, rel), os.path.join(tmp, rel)
                if os.path.isfile(dst):
                    os.makedirs(os.path.dirname(os.path.join(keep, rel)), exist_ok=True)
                    shutil.copy2(dst, os.path.join(keep, rel))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copyfile(new, dst + ".tmp")
                if os.access(new, os.X_OK) or rel in ("misa.py", "misa.sh"):
                    os.chmod(dst + ".tmp", 0o755)
                os.replace(dst + ".tmp", dst)
            return "installed (files)"
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    # ---- models
    def models(self):
        rc, lst, text, _ = self.drive("models-list", "models.log", 300)
        if lst is None:
            return {"ok": False, "note": "Misa could not list its model files", "tail": scrub(text[-600:])}
        need = sum(m["bytes"] for m in lst.values())
        res = {"missing_before": {k: m["missing"] for k, m in lst.items() if m["missing"]}, "download_gb": round(need / 1e9, 1)}
        if not need:
            return dict(res, ok=True, note="every model was already there")
        if self.st.get("no_download"):
            return dict(res, ok=False, note="models are missing and --no-download was given")
        free = shutil.disk_usage(self.root).free
        if free < need + 10e9:
            return dict(res, ok=False, note=f"not enough disk space: {need / 1e9:.0f} GB to download plus 10 GB to work in, "
                                            f"{free / 1e9:.0f} GB free")
        rc, got, text, secs = self.drive("models-get", "models.log", 6 * 3600)
        bad = [k for k in lst if not (got or {}).get(k)]
        return dict(res, ok=not bad, seconds=secs, note=f"downloaded {need / 1e9:.1f} GB, checksums verified" if not bad
                    else "not complete: " + ", ".join(bad), tail=scrub(text[-600:]) if bad else None)

    # ---- the GPU check
    def gpu_check(self):
        old = set(glob.glob(os.path.join(self.root, "logs", "misa-gpu-check-*.txt")))
        rc, text, secs, vram = self.misa(["--gpu-check"], "gpu_check.log", 3600)
        new = sorted(set(glob.glob(os.path.join(self.root, "logs", "misa-gpu-check-*.txt"))) - old)
        res = {"ok": rc == 0 and bool(new), "exit": rc, "seconds": secs, "vram": vram, "files": new[-1:]}
        lines = []
        if new:
            with open(new[-1], encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
        res["note"] = next((ln for ln in lines if ln.startswith("RESULT")), f"no log was written (exit {rc})")
        res["lines"] = [ln for ln in lines if re.match(r"\[(GOOD|WARN|BAD )", ln)]
        pix = any("3D test: Pixal3D" in ln for ln in res["lines"])
        if not pix:
            res["note"] += "; Pixal3D was not tested in it"
        return res

    # ---- the computer: what a result has to be read against
    def host(self):
        read = lambda p: open(p, encoding="utf-8", errors="replace").read().strip() if os.path.isfile(p) else None    # noqa: E731
        name = re.search(r'^PRETTY_NAME="?([^"\n]+)', read("/etc/os-release") or "", re.M)
        ram = re.search(r"MemTotal:\s+(\d+)", read("/proc/meminfo") or "")
        cpu = re.search(r"model name\s*:\s*(.+)", read("/proc/cpuinfo") or "")
        res = {"system": name and name.group(1), "kernel": os.uname().release, "cpu": cpu and cpu.group(1), "ram_gb": ram and round(int(ram.group(1)) / 2**20, 1)}
        cards = []
        for d in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
            total = read(os.path.join(d, "mem_info_vram_total"))
            if total:
                cards.append({"vram_gb": round(int(total) / 2**30, 1), "pci_id": (read(os.path.join(d, "vendor")) or "") + ":" + (read(os.path.join(d, "device")) or ""),
                              "driver": os.path.basename(os.path.realpath(os.path.join(d, "driver")))})
        res["cards"] = cards
        code = ("import json,torch;d={'torch':torch.__version__,'rocm':getattr(torch.version,'hip',None),'cuda':torch.version.cuda,'works':torch.cuda.is_available()};"
                "d['devices']=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if d['works'] else [];"
                "d['arch']=[torch.cuda.get_device_properties(i).gcnArchName for i in range(len(d['devices'])) if hasattr(torch.cuda.get_device_properties(i),'gcnArchName')];"
                "print('HOST '+json.dumps(d))")
        rc, text, _, _ = run_cmd([misa_python(self.root), "-c", code], "host.log", self.root, 300)
        got = re.search(r"^HOST (\{.*\})$", text, re.M)
        res["torch"] = json.loads(got.group(1)) if got else None
        t = res["torch"] or {}
        return dict(res, ok=bool(t), note=f"{res['system']}, kernel {res['kernel']}, " + (f"torch {t['torch']}, " + (", ".join(t["devices"]) or "no card usable by torch")
                                                                                         if t else "torch could not be asked"))

    # ---- does the model use the side and back pictures?
    def views_used(self):
        """Two kits with the same front; one has a satchel at the back, on her left."""
        found = {}
        for kind in ("plain", "satchel"):
            aid = self.st["steps"][f"marker_{kind}"]["asset"]
            files = [p for p in sorted(glob.glob(os.path.join(glob.escape(os.path.join(self.root, "assets", aid)), "exports", "*.glb"))) if "_rigged" not in p]
            try:
                found[kind] = behind(files[0])
            except (ValueError, KeyError, IndexError, struct.error) as e:
                return {"ok": False, "note": f"the {kind} mannequin could not be measured: {e or type(e).__name__}"}
        a, b = found["plain"], found["satchel"]
        used = b["stands_out"] > a["stands_out"] + .04
        res = {"measured": found, "views_used": used, "ok": True, "sides_right": b["side"] == "left" if used else None}
        res["note"] = ("the side and back pictures change the shape" + ("" if res["sides_right"] else ", but on the WRONG side: left and right are exchanged")
                       if used else "the side and back pictures did NOT change the shape: this route counts as front-only") + \
            f" (satchel {100 * b['stands_out']:.0f} % of her height behind the back, without it {100 * a['stands_out']:.0f} %)"
        return res

    # ---- engines, precisions and three seeds side by side
    def compare(self):
        tool, out = os.path.join(self.root, "tools", "benchmark_characters.py"), os.path.join(RUN, "compare")
        if not os.path.isfile(tool):
            return {"ok": False, "note": "this Misa folder has no tools folder"}
        cmd = [misa_python(self.root), tool, self.views, out, "--size-m", "1.8", "--res", "1024", "--seeds", "41", "42", "43", "--variants"] + COMPARE + ["--execute"]
        rc, text, secs, vram = run_cmd(cmd, "compare.log", self.root, 5 * 3600)
        data = load(os.path.join(out, "benchmark.json"), {}) or {}
        rows = data.get("results") or {}
        res = {"exit": rc, "seconds": secs, "vram": vram, "runs": {k: {x: r.get(x) for x in ("ok", "error", "asset", "seconds", "wall_seconds", "peak_vram_mb", "memory", "master_triangles", "triangles")}
                                                                   for k, r in rows.items()},
               "summary": data.get("summary"), "files": [os.path.join(out, "benchmark.json")], "compared_with": "your four pictures" if self.private_views else "the mannequin"}
        rc2, text2, _, _ = run_cmd([misa_python(self.root), os.path.join(self.root, "tools", "precision_pairs.py"), os.path.join(out, "benchmark.json"), "--engine", "trellis2"],
                                   "compare-precision.log", self.root, 300)
        if rc2 == 0:
            res["bf16_minus_int8"] = json.loads(text2[text2.index("{"):text2.rindex("}") + 1])["median_paired_delta"]
        good = sum(bool(r.get("ok")) for r in rows.values())
        want = 3 * len(COMPARE)
        d = res.get("bf16_minus_int8") or {}
        return dict(res, ok=good == want, tail=None if good == want else scrub(text[-900:]),
                    note=f"{good} of {want} runs good" + (f"; full precision against INT8: {d['seconds']:+.0f} s, {d['peak_vram_mb']:+.0f} MB" if d.get("seconds") is not None and d.get("peak_vram_mb") is not None else ""))

    # ---- frame times in Godot
    def godot_speed(self):
        rc, tools, text, _ = self.drive("tools", "godot_speed.log", 300)
        godot = (tools or {}).get("godot")
        script = os.path.join(self.root, "tools", "measure_speed.gd")
        if not godot or not os.path.isfile(script):
            return {"ok": False, "note": "no Godot in this Misa" if not godot else "this Misa folder has no tools/measure_speed.gd"}
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return {"ok": False, "note": "no screen: start the kit from a terminal on the desktop, not over SSH"}
        model, own = self.character, bool(self.character)
        if not model:
            aid = self.st["steps"]["sana"]["asset"]
            found = sorted(glob.glob(os.path.join(glob.escape(os.path.join(self.root, "assets", aid)), "exports", "*_rigged.glb")))
            if not found:
                return {"ok": False, "note": "no rigged character to measure"}
            model = found[0]
        out = os.path.join(RUN, "godot_speed.json")
        work = tempfile.mkdtemp(prefix="misa-speed-")
        try:
            env = {k: os.path.join(work, k) for k in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME")}
            with open(os.path.join(work, "project.godot"), "w") as f:
                f.write('config_version=5\n[application]\nconfig/name="speed"\n')
            rc, text, secs, vram = run_cmd([godot, "--path", work, "--resolution", "1920x1080", "--script", script, "--", model, out], "godot_speed.log", work, 900, env)
        finally:
            shutil.rmtree(work, ignore_errors=True)
        data = load(out)
        if not data:
            return {"ok": False, "exit": rc, "note": "Godot made no report", "tail": scrub(text[-900:])}
        best = max(data["rows"], key=lambda r: (r["characters"], r["lighter_copies"]))
        return {"ok": not data["software_renderer"], "seconds": secs, "vram": vram, "files": [out], "measured": data, "delivered_character": own,
                "note": ("drawn without the graphics card, so not usable: " if data["software_renderer"] else "") +
                f"{data['adapter']}: {best['characters']} characters in {best['frame_ms']['middle']:.1f} ms, slowest 1 % {best['frame_ms']['slowest_1_percent']:.1f} ms"}

    # ---- one asset
    def asset(self, step, picture, args, rig=False, probe=False):
        """One --make3d. probe: a forced value; what Misa changes in its settings to cope with it is put back."""
        adir = os.path.join(self.root, "assets")
        name = "pc_" + step
        old = set(os.listdir(adir)) if os.path.isdir(adir) else set()
        if probe:
            keep_config(self.root)
        try:
            rc, text, secs, vram = self.misa(["--make3d", picture, "--name", name, "--seed", SEED] + args
                                             + ([] if rig else ["--no-rig"]), step + ".log", 5400)
        finally:
            if probe:
                put_config_back(self.root)
        fixes = [scrub(x) for x in re.findall(r"Adjusted for (.+)", text)]
        new = sorted(d for d in (set(os.listdir(adir)) if os.path.isdir(adir) else set()) - old if d.startswith(name))
        res = {"exit": rc, "seconds": secs, "vram": vram, "adjusted_by_misa": fixes, "settings_put_back": probe}
        if not new:
            return dict(res, ok=False, note="no model was made", tail=scrub(text[-900:]))
        aid = res["asset"] = new[-1]
        read = lambda n: load(os.path.join(adir, aid, n), {}) or {}     # noqa: E731
        if rig and read("qa.json").get("verdict") in ("pass", "pass with notes") and not read("rig.json"):
            res["not_seen_as_character"] = True             # Misa rigs by itself only what it takes for a character
            self.misa(["--rig", aid], step + ".log", 3600)
        spec, qa, rg = read("spec.json"), read("qa.json"), read("rig.json")
        gen, ex = spec.get("generate") or {}, qa.get("export") or {}
        res.update({"engine": spec.get("engine"), "kind": spec.get("kind"), "generate": gen, "qa": qa.get("verdict"),
                    "qa_notes": (qa.get("fails") or []) + (qa.get("warnings") or []), "triangles": ex.get("triangles"),
                    "size_m": ex.get("size_m")})
        ok = qa.get("verdict") in ("pass", "pass with notes")
        note = (f"QA {qa.get('verdict')}, {gen.get('engine')} at {gen.get('res')} in {gen.get('seconds')} s"
                if gen else f"QA {qa.get('verdict')}, no model from the card")
        if rig:
            q = (rg.get("blender") or {}).get("quads") or {}
            res.update({"rig": rg.get("verdict"), "rig_notes": (rg.get("fails") or []) + (rg.get("warnings") or []),
                        "quads": q.get("faces")})
            ok = ok and rg.get("verdict") in ("pass", "pass with notes")
            note += f"; rig {rg.get('verdict') or 'not made'}" + ("" if q or not rg else " (triangles, no quads)")
        return dict(res, ok=ok, note=note, tail=None if ok else scrub(text[-900:]))

    def steps(self):
        """[(id, what it proves, function, steps that must be ok first)]"""
        P, T = ["--engine3d", "pixal3d"], ["--engine3d", "trellis2"]
        out = [("update", "Misa updates itself on this PC", self.update, []),
               ("host", "which system, driver and card the numbers belong to", self.host, []),
               ("models", "the Pixal3D, multi-view and upscaler files are there", self.models, ["update"]),
               ("gpu_check", "Misa's GPU check, with Pixal3D", self.gpu_check, ["update"]),
               ("sana", "Pixal3D character from one picture, rigged (for the face work)",
                lambda: self.asset("sana", self.front, P, rig=True), ["update", "models"]),
               ("sana_views", "Pixal3D character from the front/side/back sheet, rigged",
                lambda: self.asset("sana_views", self.sheet, P, rig=True), ["update", "models"])]
        for res in ("1024", "1536"):
            out.append((f"sana_{res}", f"Pixal3D at {res}: time, memory and detail",
                        lambda res=res: self.asset(f"sana_{res}", self.front, P + ["--res", res], probe=True), ["update", "models"]))
        out.append(("sana_trellis2", "the same picture with TRELLIS.2, to compare",
                    lambda: self.asset("sana_trellis2", self.front, T, probe=True), ["update", "models"]))
        M = P + ["--kind", "character", "--size-m", "1.75", "--res", "1024"]
        for kind in ("plain", "satchel"):
            out.append((f"marker_{kind}", f"the mannequin, {kind}, from four pictures",
                        lambda kind=kind: self.asset(f"marker_{kind}", os.path.join(HERE, "pictures", f"marker_{kind}.zip"), M, probe=True), ["update", "models"]))
        out += [("views_used", "the model really uses the side and back pictures", self.views_used, ["marker_plain", "marker_satchel"]),
                ("godot_speed", "frame times in Godot with 1, 8 and 24 characters", self.godot_speed, ["update"] if self.character else ["update", "sana"]),
                ("compare", "both engines, TRELLIS.2 in both precisions, three seeds each", self.compare, ["update", "models"])]
        for p in sorted(glob.glob(os.path.join(HERE, "my-pictures", "*"))):
            slug = re.sub(r"[^a-z0-9]+", "_", os.path.splitext(os.path.basename(p))[0].lower()).strip("_")[:24]
            if p.lower().endswith(IMAGES) and slug:
                out.append((f"mine_{slug}", f"your picture {os.path.basename(p)}",
                            lambda p=p, slug=slug: self.asset(f"mine_{slug}", p, P), ["update", "models"]))
        return out

    def go(self):
        st = self.st
        put_config_back(self.root)
        for sid, title, fn, needs in self.steps():
            rec = st["steps"].get(sid) or {}
            if rec.get("status") == "ok":
                continue
            short = [n for n in needs if (st["steps"].get(n) or {}).get("status") != "ok"]
            if short:
                st["steps"][sid] = {"status": "skipped", "title": title, "note": "needs " + ", ".join(short)}
                save(STATE_F, st)
                say(f"SKIP {sid}: needs {', '.join(short)}")
                continue
            st["steps"][sid] = {"status": "running", "title": title, "started": now()}
            save(STATE_F, st)
            say(f"START {sid}: {title}")
            try:
                r = fn()
            except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError, zipfile.BadZipFile) as e:
                r = {"ok": False, "note": f"the test script itself failed: {type(e).__name__}: {e}"}
            r["status"] = "ok" if r.pop("ok") else "failed"
            st["steps"][sid] = dict(st["steps"][sid], **r, ended=now())
            save(STATE_F, st)
            say(f"{'OK  ' if r['status'] == 'ok' else 'FAIL'} {sid}: {scrub(str(r.get('note')))}")
        st["finished"] = now()
        save(STATE_F, st)
        for p in pack(st):
            say(f"RESULT {p}")
        say("FINISHED")


# ---------------------------------------------------------------- results
def summary(st):
    lines = [f"# Misa test run on the PC, {st.get('started')} to {st.get('finished') or 'not finished'}", "",
             f"Misa {misa_version(st['misa'])}, kit made from commit {load(os.path.join(HERE, 'kit.json'), {}).get('commit', '?')}", "",
             "| Step | Result | Seconds | Card memory peak | Notes |", "| --- | --- | --- | --- | --- |"]
    for sid, r in st["steps"].items():
        note = str(r.get("note") or "").replace("|", "/").replace("\n", " ")
        lines.append(f"| {sid} | {r.get('status')} | {r.get('seconds', '')} | "
                     f"{str((r.get('vram') or {}).get('peak_mb') or '-')} MB | {note} |")
    for sid, r in st["steps"].items():
        lines += [f"- {sid}: Misa adjusted itself for {x}" for x in r.get("adjusted_by_misa") or []]
    return scrub("\n".join(lines) + "\n")


def pack(st):
    """Result zips in run/: the first has the summary, logs, pictures, checks and the model for the face work."""
    for p in glob.glob(os.path.join(RUN, "misa-pc-results-*.zip")):
        os.remove(p)
    first, rest = [], []                       # (path on disk or None, name in the zip, text)
    first.append((None, "SUMMARY.md", summary(st)))
    first.append((None, "results.json", scrub(json.dumps(dict(st, misa_version=misa_version(st["misa"])), indent=1))))

    def add(path, name, into=first):
        if not os.path.isfile(path):
            return
        if path.lower().endswith((".json", ".txt", ".log", ".md")):
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
            into.append((None, name, scrub(text[-2_000_000:] if path.endswith(".log") else text)))
        else:
            into.append((path, name, None))
    add(os.path.join(RUN, "notes.md"), "notes.md")
    for p in sorted(glob.glob(os.path.join(LOGS, "*.log"))):
        add(p, "logs/" + os.path.basename(p))
    for n in ("comfyui.log", "misa-debug.log"):
        add(os.path.join(st["misa"], "logs", n), "logs/misa/" + n)
    for r in st["steps"].values():
        for p in r.get("files") or []:
            add(p, "logs/" + os.path.basename(p))
    for aid in [r.get("asset") for r in st["steps"].values()] + [x.get("asset") for r in st["steps"].values() for x in (r.get("runs") or {}).values()]:
        if not aid:
            continue
        adir = os.path.join(st["misa"], "assets", aid)
        for pat in ("*.json", "reference/*", "previews/*.png", "work/*.log", "work/*.json"):
            for p in sorted(glob.glob(os.path.join(glob.escape(adir), pat))):
                add(p, f"assets/{aid}/" + os.path.relpath(p, adir))
        for p in sorted(glob.glob(os.path.join(glob.escape(adir), "exports", "*.glb"))):
            add(p, f"assets/{aid}/exports/" + os.path.basename(p), first if aid.startswith("pc_sana_0") and "_rigged" not in p else rest)
    size = lambda it: os.path.getsize(it[0]) if it[0] else len(it[2]) // 4        # noqa: E731
    pieces = [first]
    room = PIECE_MB * 2**20 - sum(map(size, first))
    for it in rest:
        if size(it) > room:
            pieces.append([])
            room = PIECE_MB * 2**20
        pieces[-1].append(it)
        room -= size(it)
    out = []
    for i, items in enumerate(pieces, 1):
        path = os.path.join(RUN, f"misa-pc-results-{i}of{len(pieces)}.zip")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for src, name, text in items:
                z.write(src, name) if src else z.writestr(name, text)
        out.append(path)
    return out


# ---------------------------------------------------------------- commands
def runner_pid():
    """The pid of the running test run, or None. (The pid file alone could name a reused pid.)"""
    with contextlib.suppress(OSError, ValueError):
        with open(PID_F) as f:
            pid = int(f.read())
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            if b"_run" in f.read().split(b"\0"):
                return pid
    return None


def choose_misa(given):
    st = load(STATE_F, {}) or {}
    if given or st.get("misa"):
        root = os.path.realpath(os.path.expanduser(given or st["misa"]))
        if is_misa(root):
            return root
        sys.exit(f"{root} is not a Misa folder (no misa.py and misa.sh in it).")
    found = find_misa()
    if len(found) == 1:
        return found[0]
    sys.exit("Found no installed Misa. Give its folder: --misa FOLDER" if not found else
             "Found more than one Misa. Ask which one, then give it with --misa:\n" + "\n".join("  " + f for f in found))


def cmd_check(a):
    root = choose_misa(a.misa)
    print(f"Misa folder: {root}\nMisa version: {misa_version(root)}, the tests need "
          f"{load(os.path.join(HERE, 'kit.json'), {}).get('misa', '?')} (the run updates it)")
    if misa_open(root):
        print("PROBLEM: Misa is open. Close its window first.")
    r = subprocess.run([misa_python(root), os.path.abspath(__file__), "_driver", "models-list", root], capture_output=True,
                       text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    got = re.findall(r"^DRIVER (\{.*\})$", r.stdout, re.M)
    if got:
        lst = json.loads(got[-1])
        for k, m in lst.items():
            print(f"Models {k}: " + (f"missing, {m['bytes'] / 1e9:.1f} GB to download" if m["missing"] else "there"))
        print(f"To download: {sum(m['bytes'] for m in lst.values()) / 1e9:.1f} GB")
    else:
        print("Models: this version of Misa cannot list them yet; the run does it after the update.")
    print(f"Free disk space: {shutil.disk_usage(root).free / 1e9:.0f} GB")
    return 1 if misa_open(root) else 0


def cmd_start(a):
    if runner_pid():
        print("The run is already going. Use: wait")
        return 0
    root = choose_misa(a.misa)
    if misa_open(root):
        print("Misa is open. Close its window first, then start again.")
        return 1
    st = load(STATE_F, {}) or {}
    if st.get("misa") != root:
        st = {"misa": root, "started": now(), "steps": {}}
    st["no_download"] = a.no_download
    st.pop("finished", None)
    for sid in filter(None, (a.redo or "").split(",")):
        st["steps"].pop(sid, None)
    os.makedirs(LOGS, exist_ok=True)
    save(STATE_F, st)
    cmd = [sys.executable, os.path.abspath(__file__), "_run"]
    if shutil.which("systemd-inhibit"):       # the PC must not fall asleep halfway; no rights needed, ends with the run
        keep = ["systemd-inhibit", "--what=idle:sleep", "--who=Misa", "--why=Misa test run", "--mode=block"]
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            if subprocess.run(keep + ["true"], capture_output=True, timeout=15, stdin=subprocess.DEVNULL).returncode == 0:
                cmd = keep + cmd
    with open(os.path.join(RUN, "progress.txt"), "a") as f:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, cwd=RUN)
    for _ in range(50):
        if runner_pid() or p.poll() is not None:
            break
        time.sleep(0.2)
    print(f"Started. Progress: {os.path.join(RUN, 'progress.txt')}\nNow use: wait")
    return 0


def cmd_run():
    with open(PID_F, "w") as f:
        f.write(str(os.getpid()))

    def term(signum, frame):
        if CHILD[0]:
            end_child(CHILD[0])
        put_config_back(load(STATE_F)["misa"])
        say("STOPPED")
        with contextlib.suppress(OSError):
            os.remove(PID_F)
        os._exit(3)
    signal.signal(signal.SIGTERM, term)
    try:
        Run(load(STATE_F)).go()
    finally:
        with contextlib.suppress(OSError):
            os.remove(PID_F)


def print_status(st):
    for sid, r in (st.get("steps") or {}).items():
        print(f"  {r['status']:8} {sid}: {r.get('note') or r.get('title')}")


def cmd_wait(a):
    """New progress lines, until something finishes the run or the time is up."""
    mark, log = os.path.join(RUN, "seen"), os.path.join(RUN, "progress.txt")
    seen, end = load(mark, 0), time.time() + a.seconds
    while True:
        alive = runner_pid()
        with contextlib.suppress(OSError):
            with open(log, encoding="utf-8", errors="replace") as f:
                f.seek(seen)
                new = f.read()
                seen = f.tell()
            if new:
                print(new, end="", flush=True)
                save(mark, seen)
        st = load(STATE_F, {}) or {}
        if not alive:
            if st.get("finished"):
                print_status(st)
                print("Result files:\n" + "\n".join("  " + p for p in sorted(glob.glob(os.path.join(RUN, "misa-pc-results-*.zip")))))
                return 0
            print("The run is not going and did not finish. See progress.txt; 'start' goes on where it stopped.")
            return 1
        if time.time() >= end:
            r = next(((k, v) for k, v in (st.get("steps") or {}).items() if v["status"] == "running"), None)
            print(f"Still running{': ' + r[0] + ' since ' + r[1]['started'] if r else ''}. Call wait again.")
            return 10
        time.sleep(1)


def cmd_stop():
    pid = runner_pid()
    if not pid:
        print("Nothing is running.")
        return 0
    os.kill(pid, signal.SIGTERM)
    for _ in range(70):
        if not runner_pid():
            print("Stopped. 'start' goes on where it stopped.")
            return 0
        time.sleep(1)
    print("It did not stop yet; look again in a minute.")
    return 1


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "_driver":
        return driver(sys.argv[2], sys.argv[3])
    if sys.argv[1:] == ["_run"]:
        return cmd_run()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("check", "start", "wait", "status", "stop", "pack"))
    ap.add_argument("--misa")
    ap.add_argument("--redo")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--seconds", type=int, default=540)
    a = ap.parse_args()
    st = load(STATE_F, {}) or {}
    if a.command in ("status", "pack") and not st.get("steps"):
        print("Nothing has run yet.")
        return 1
    if a.command == "status":
        print_status(st)
        return 0
    if a.command == "pack":
        if runner_pid():
            print("The run is still going; it packs by itself at the end.")
            return 1
        print("\n".join(pack(st)))
        return 0
    return {"check": cmd_check, "start": cmd_start, "wait": cmd_wait}[a.command](a) if a.command != "stop" else cmd_stop()


if __name__ == "__main__":
    sys.exit(main())
