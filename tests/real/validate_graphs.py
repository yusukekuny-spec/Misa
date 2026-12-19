"""Build Misa's graph for every family with synthetic model files and ask the REAL ComfyUI to validate it.
Usage: python3 tests/real/validate_graphs.py <empty scratch dir> <an Misa folder with the engine installed>"""
import json, os, sys, subprocess, time, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import _load as L
A = L.load_misa()
root = sys.argv[1]
A.PATHS.reset(root); A.ensure_dirs()
for sub, name, t in (("text_encoders", "clip_l.safetensors", L.CLIP_L), ("text_encoders", "clip_g.safetensors", L.CLIP_G),
                     ("text_encoders", "t5.safetensors", L.T5), ("text_encoders", "q3.safetensors", L.QWEN3_4B),
                     ("text_encoders", "q25.safetensors", L.QWEN25VL), ("text_encoders", "gemma.safetensors", {"model.embed_tokens.weight": ("BF16", [256000, 2304])}),
                     ("vae", "ae.safetensors", L.VAE16), ("vae", "qvae.safetensors", {"decoder.conv1.weight": ("F32", [4, 4])}),
                     ("vae", "f2vae.safetensors", {"decoder.conv_in.weight": ("F32", [512, 32, 3, 3])}),
                     ("text_encoders", "mistral.safetensors", {"model.embed_tokens.weight": ("BF16", [131072, 5120])}),
                     ("loras", "style.safetensors", L.LORA)):
    L.write_st(os.path.join(root, "models", sub, name), t)
fams = {"sd15": ("checkpoints", L.SD15), "sd2": ("checkpoints", L.SD2), "sdxl": ("checkpoints", L.SDXL), "sd3": ("checkpoints", L.SD3),
        "flux_dev": ("diffusion_models", L.FLUX_DEV), "flux_schnell": ("diffusion_models", L.FLUX_SCHNELL), "flux2": ("diffusion_models", L.FLUX2),
        "chroma": ("diffusion_models", L.CHROMA), "zimage": ("diffusion_models", L.ZIMAGE), "lumina2": ("diffusion_models", L.LUMINA2),
        "qwen_image": ("diffusion_models", L.QWEN),
        "flux2-klein-base": ("diffusion_models", L.FLUX2),
        "flux2-dev": ("diffusion_models", dict(L.FLUX2, **{"single_blocks.0.linear1.weight": ("BF16", [200000, 100000])}))}
hw = {"cpu": {"name": "x"}, "ram": {"total_mb": 65536}, "gpus": [{"name": "Radeon RX 7900 XTX", "vendor": "amd", "vram_mb": 24576}]}
graphs = {}
for fam, (sub, t) in fams.items():
    p = L.write_st(os.path.join(root, "models", sub, fam + ".safetensors"), t)
    mi = A.model_info(p)
    for variant in ({}, {"vae_tiled": "on", "lora": "style.safetensors"}):
        s = A.Settings(); s.update(variant)
        comps, missing = A.companions(mi, s, hw)
        assert not missing, (fam, missing)
        g = A.build_graph(mi, A.compute_plan(s, hw, mi), "a cat", "bad", 1, s, comps)
        graphs[fam + ("+tiled+lora" if variant else "")] = g
    s = A.Settings()
    comps, _ = A.companions(mi, s, hw)
    graphs[fam + "+img2img"] = A.build_graph(mi, A.compute_plan(s, hw, mi), "a cat", "", 1, s, comps,
                                             init="misa-init-test.png", denoise=0.5)
    graphs[fam + "+upscale"] = A.build_graph(mi, A.compute_plan(s, hw, mi), "a cat", "", 1, s, comps,
                                             upscale="RealESRGAN_x4plus.safetensors")
# reference edits: Qwen-Image-Edit 2511 with two LoRAs (CFG 1 and CFG 3 negative), FLUX.2 klein and base with references
L.write_st(os.path.join(root, "models", "loras", "angles.safetensors"), L.LORA)
for fam, t, variants in (("qwen_image_edit_2511", L.QWEN, ({"steps": "4", "cfg": "1.0"}, {})),
                         ("flux2-klein-4b-ref", L.FLUX2, ({},)), ("flux2-klein-base-ref", L.FLUX2, ({},))):
    mi = A.model_info(L.write_st(os.path.join(root, "models", "diffusion_models", fam + ".safetensors"), t))
    for ov in variants:
        A.RT.overrides = dict(ov)
        s = A.Settings()
        comps, missing = A.companions(mi, s, hw)
        assert not missing, (fam, missing)
        g = A.build_graph(mi, A.compute_plan(s, hw, mi), "turn to the side", "blurry", 1, s, comps,
                          refs=["misa-init-test.png", "misa-init-test.png"],
                          loras=[("style.safetensors", 1.0), ("angles.safetensors", 0.8)])
        graphs[fam + "+refs" + ("+cfg1" if ov else "")] = g
A.RT.overrides = {}
# the 3D graph (TRELLIS.2): every switch Misa's plan and memory ladder can flip
L.write_3d_set(os.path.join(root, "models"))
m3, miss3 = A.models_3d(A.Settings())
assert not miss3, miss3
for res in (512, 1024, 1536, 2048):
    for tex, bake, rbg in ((True, True, True), (True, False, True), (False, False, True), (True, True, False)):
        p3 = {"res": res, "texture": tex, "texture_size": 1024 if res == 512 else 2048, "faces": 20000, "bake": bake,
              "remove_bg": rbg, "remesh": 768 if res >= 1024 else 512, "notes": []}
        graphs[f"3d-{res}" + ("" if tex else "-notex") + ("" if bake or not tex else "-nobake") + ("" if rbg else "-alpha")] = \
            A.build_graph3d(m3, p3, "misa-init-test.png", 1, prefix="misa-3d/test")
# Pixal3D (single picture with MoGe, and multi-view from a sheet's views)
L.write_3d_set(os.path.join(root, "models"), pixal3d=True, multiview=True)
m3, miss3 = A.models_3d(A.Settings())
assert not miss3 and A.engine_3d(A.Settings()) == "pixal3d", miss3
for res, rbg in ((512, True), (1536, True), (1024, False)):
    p3 = {"res": res, "texture": True, "texture_size": 2048, "faces": 20000, "bake": True, "remove_bg": rbg,
          "remesh": 768 if res >= 1024 else 512, "notes": [], "engine": "pixal3d"}
    graphs[f"3d-pixal3d-{res}" + ("" if rbg else "-alpha")] = A.build_graph3d(m3, p3, "misa-init-test.png", 1)
    if res == 512:                            # a small subject: Real-ESRGAN 4x before the cut-out (file written below)
        graphs["3d-pixal3d-512-upscaled"] = A.build_graph3d(
            m3, dict(p3, upscale="RealESRGAN_x4plus.safetensors"), "misa-init-test.png", 1)
    if res >= 1024:                           # the character preset: 60,000 triangles, remesh 1024
        graphs[f"3d-pixal3d-{res}-character"] = A.build_graph3d(
            m3, dict(p3, faces=60000, remesh=1024), "misa-init-test.png", 1)
    graphs[f"3d-pixal3d-mv-{res}" + ("" if rbg else "-alpha")] = A.build_graph3d(
        m3, p3, "misa-init-test.png", 1, views={"front": "misa-init-test.png", "right": "misa-init-test.png",
                                                "back": "misa-init-test.png"})
L.write_st(os.path.join(root, "models", "upscale_models", "RealESRGAN_x4plus.safetensors"), {"model.0.weight": ("F32", [64, 3, 3, 3])})
os.makedirs(os.path.join(root, "inputs"), exist_ok=True)
A.png_write(os.path.join(root, "inputs", "misa-init-test.png"), 64, 64, bytes(range(192)) * 64)
py = os.path.join(sys.argv[2], "bin", "venv", "bin", "python3")
port = 8299
proc = subprocess.Popen([py, os.path.join(sys.argv[2], "bin", "ComfyUI", "main.py"), "--cpu", "--port", str(port), "--models-directory",
                         os.path.join(root, "models"), "--disable-auto-launch", "--output-directory", os.path.join(root, "out"),
                         "--input-directory", os.path.join(root, "inputs")],
                        stdout=open(os.path.join(root, "comfy.log"), "w"), stderr=subprocess.STDOUT)
for _ in range(240):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/system_stats", timeout=1); break
    except OSError:
        time.sleep(0.5)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
bad = 0
for name, g in graphs.items():
    req = urllib.request.Request(f"http://127.0.0.1:{port}/prompt", data=json.dumps({"prompt": g, "front": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        r = json.load(opener.open(req, timeout=30))
        print("OK  ", name)
        opener.open(urllib.request.Request(f"http://127.0.0.1:{port}/interrupt", data=b"{}", headers={"Content-Type": "application/json"}))
        opener.open(urllib.request.Request(f"http://127.0.0.1:{port}/queue", data=json.dumps({"clear": True}).encode(), headers={"Content-Type": "application/json"}))
    except urllib.error.HTTPError as e:
        bad += 1
        print("FAIL", name, A.explain_comfy_error(json.loads(e.read())))
proc.terminate(); proc.wait()
print("bad", bad)
