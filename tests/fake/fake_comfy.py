"""A fake ComfyUI for Misa's tests: same start options, same HTTP API shape, writes real PNG files.
Behaviour can be changed with mode.json next to this file:
  {"reject_args": ["--foo"]}         exit like argparse does for an unknown option
  {"start_error": "text"}            print the text and exit 1 during start
  {"oom_unless_tiled": true}         jobs fail with an out-of-memory error unless they decode in tiles
  {"dark": true}                     pictures are a valid night sky (almost black, a few stars)
  {"oom_always": true}               every job runs out of memory (nothing Misa changes helps)
  {"black_unless_fp32": true}        pictures are black unless ComfyUI was started with --fp32-vae
  {"slow": 0.5}                      seconds per sampling step
  {"missing_nodes": ["X"]}           /object_info/X answers {}
3D jobs (graphs with SaveGLB) write a small valid textured GLB (glb_tools.py) and answer under "3d". Modes:
  {"oom_3d_upsample": true}          3D jobs with an upsample stage (resolution 1024+) run out of memory
  {"oom_3d_texture_over": 1024}      3D jobs whose texture bake is larger than this run out of memory
  {"hipblas_unless_off": true}       3D jobs fail with HIPBLAS_STATUS_INVALID_VALUE unless TORCH_BLAS_PREFER_HIPBLASLT=0
  {"int8_fails": true}               3D jobs with an INT8 TRELLIS.2 file fail like an unsupported convrot kernel
  {"glb_cut": true}                  the GLB written is cut short (broken)
"""
import json, os, struct, sys, threading, time, uuid, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
argv = sys.argv[1:]
mode = {}
try:
    with open(os.path.join(HERE, "mode.json")) as f:
        mode = json.load(f)
except (OSError, ValueError):
    pass


def opt(name, default=None):
    return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default


for bad in mode.get("reject_args", []):
    if bad in argv:
        print(f"usage: main.py [-h]\nmain.py: error: unrecognized arguments: {bad}", flush=True)
        sys.exit(2)
if mode.get("start_error"):
    print("Traceback (most recent call last):\n  ...\n" + mode["start_error"], flush=True)
    sys.exit(1)

PORT = int(opt("--port", "8188"))
OUT = opt("--output-directory", os.path.join(HERE, "output"))
HISTORY, COUNTER = {}, [0]
LOCK = threading.Lock()
print(f"fake ComfyUI pid {os.getpid()} args {' '.join(argv)}", flush=True)


def png(path, w, h, value):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            v = (x * 7 + y * 3) % 256
            if value == "black":
                row += bytes((0, 0, 0))
            elif value == "dark":                       # a night sky: black with sparse stars
                row += bytes((240, 240, 255)) if (x * 31 + y * 17) % 97 == 0 else bytes((1, 1, 2))
            else:
                row += bytes((v, (v * 2) % 256, 255 - v))
        rows.append(bytes(row))
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(data)


def fail(pid, node_type, msg):
    print(msg, flush=True)
    HISTORY[pid] = {"status": {"status_str": "error", "completed": False, "messages": [
        ["execution_error", {"node_type": node_type, "exception_message": msg}]]}, "outputs": {}}


def run_job_3d(pid, graph):
    import glb_tools
    cls = {n.get("class_type"): n.get("inputs", {}) for n in graph.values()}
    for i in range(1, 5):
        print(f"{i * 25:3d}%|####| {i}/4 [00:01<00:00]", flush=True)
        time.sleep(float(mode.get("slow", 0.02)))
    if mode.get("hipblas_unless_off") and os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT") != "0":
        return fail(pid, "KSampler", "RuntimeError: CUDA error: HIPBLAS_STATUS_INVALID_VALUE when calling hipblasLtMatmul")
    if mode.get("int8_fails") and "int8" in str(cls.get("UNETLoader", {}).get("unet_name", "")):
        return fail(pid, "KSampler", "RuntimeError: convrot int8 matmul not supported on this device")
    if mode.get("oom_3d_upsample") and "Trellis2UpsampleStage" in cls:
        return fail(pid, "KSampler", "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 6.00 GiB")
    bake = cls.get("BakeTextureFromVoxel", {}).get("resolution") or cls.get("UnwrapMesh", {}).get("resolution") or 0
    if mode.get("oom_3d_texture_over") and int(bake or 0) > int(mode["oom_3d_texture_over"]):
        return fail(pid, "BakeTextureFromVoxel", "torch.OutOfMemoryError: HIP out of memory. Tried to allocate 1.50 GiB")
    prefix = graph["40"]["inputs"].get("filename_prefix", "mesh/ComfyUI")
    sub = os.path.dirname(prefix)
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    with LOCK:
        COUNTER[0] += 1
        name = f"{os.path.basename(prefix)}_{COUNTER[0]:05d}_.glb"
    glb_tools.make_glb(os.path.join(OUT, sub, name), size=(0.5, 0.8, 0.3), min_y=-0.4, textured="ApplyTextureToMesh" in cls,
                       truncate=40 if mode.get("glb_cut") else 0)
    with open(os.path.join(HERE, "last_3d_graph.json"), "w") as f:
        json.dump(graph, f)
    outputs = {}
    if "100" in graph and not mode.get("missing_master"):
        master = f"{os.path.basename(prefix)}_master_{COUNTER[0]:05d}_.glb"        # named by its own save node
        glb_tools.make_glb(os.path.join(OUT, sub, master), size=(.5, .8, .3), textured=False)
        outputs["100"] = {"3d": [{"filename": master, "subfolder": sub, "type": "output"}]}
    outputs["40"] = {"3d": [{"filename": name, "subfolder": sub, "type": "output"}]}
    HISTORY[pid] = {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": outputs}


def run_job(pid, graph):
    if any(n.get("class_type") == "SaveGLB" for n in graph.values()):
        return run_job_3d(pid, graph)
    steps, w, h, prefix = 4, 64, 64, "ComfyUI"
    for n in graph.values():
        ins = n.get("inputs", {})
        if n.get("class_type") == "KSampler":
            steps = int(ins.get("steps", 4))
        if n.get("class_type", "").startswith("Empty"):
            w, h = min(int(ins.get("width", 64)), 256), min(int(ins.get("height", 64)), 256)
        if n.get("class_type") == "SaveImage":
            prefix = ins.get("filename_prefix", "ComfyUI")
    for i in range(1, steps + 1):
        print(f"{i * 100 // steps:3d}%|####| {i}/{steps} [00:01<00:00]", flush=True)
        time.sleep(float(mode.get("slow", 0.02)))
    tiled = any(n.get("class_type") == "VAEDecodeTiled" for n in graph.values())
    if (mode.get("oom_unless_tiled") and not tiled) or mode.get("oom_always"):
        print("torch.OutOfMemoryError: HIP out of memory. Tried to allocate 2.00 GiB", flush=True)
        HISTORY[pid] = {"status": {"status_str": "error", "completed": False, "messages": [
            ["execution_error", {"node_type": "VAEDecode", "exception_message": "HIP out of memory. Tried to allocate 2.00 GiB"}]]},
            "outputs": {}}
        return
    sub = os.path.dirname(prefix)
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    with LOCK:
        COUNTER[0] += 1
        name = f"{os.path.basename(prefix)}_{COUNTER[0]:05d}_.png"
    black = mode.get("black_unless_fp32") and "--fp32-vae" not in argv
    png(os.path.join(OUT, sub, name), w, h, "black" if black else ("dark" if mode.get("dark") else "pattern"))
    HISTORY[pid] = {"status": {"status_str": "success", "completed": True, "messages": []},
                    "outputs": {"7": {"images": [{"filename": name, "subfolder": sub, "type": "output"}]}}}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/system_stats":
            return self.send(200, {"system": {"comfyui_version": "0.99.0", "argv": argv},
                                   "devices": [{"name": "cpu", "type": "cpu", "vram_total": 2**34, "vram_free": 2**33}]})
        if self.path.startswith("/object_info/"):
            node = self.path.rsplit("/", 1)[1]
            if node in mode.get("missing_nodes", []):
                return self.send(200, {})
            return self.send(200, {node: {"input": {"required": {"sampler_name": [["euler", "dpmpp_2m"]]}}}})
        if self.path.startswith("/history/"):
            pid = self.path.rsplit("/", 1)[1]
            return self.send(200, {pid: HISTORY[pid]} if pid in HISTORY else {})
        if self.path == "/queue":
            return self.send(200, {"queue_running": [], "queue_pending": []})
        return self.send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/prompt":
            graph = body.get("prompt") or {}
            for nid, node in graph.items():
                for k, v in (node.get("inputs") or {}).items():
                    if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] not in graph:
                        return self.send(400, {"error": {"type": "prompt_outputs_failed_validation",
                                                         "message": "Prompt outputs failed validation"},
                                               "node_errors": {nid: {"class_type": node.get("class_type"),
                                                                     "errors": [{"details": f"{k}: missing link"}]}}})
            pid = str(uuid.uuid4())
            threading.Thread(target=run_job, args=(pid, graph), daemon=True).start()
            return self.send(200, {"prompt_id": pid, "number": 1, "node_errors": {}})
        if self.path in ("/free", "/interrupt"):
            return self.send(200, {})
        return self.send(404, {})


print("Starting server", flush=True)
srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
print(f"To see the GUI go to: http://127.0.0.1:{PORT}", flush=True)
try:
    srv.serve_forever()
except KeyboardInterrupt:
    pass
