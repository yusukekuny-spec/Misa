"""Shared by the test files: loads the misa.py under test (MISA_TARGET, default ../misa.py) as a fresh module,
plus helpers to write synthetic model files and a fake ComfyUI folder."""
import importlib.util, json, os, shutil, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.path.abspath(os.environ.get("MISA_TARGET") or os.path.join(HERE, "..", "misa.py"))
FAKE = os.path.join(HERE, "fake")


def load_misa(name="misa_under_test"):
    spec = importlib.util.spec_from_file_location(name, TARGET)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_st(path, tensors, meta=None, big=None):
    """A .safetensors file with the given {name: (dtype, shape)}; each tensor gets 2 bytes of data unless `big`
    ({name: bytes}) says otherwise, so files stay tiny while shapes look real."""
    hdr, off = {}, 0
    for k, (dt, shape) in tensors.items():
        n = (big or {}).get(k, 2)
        hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + n]}
        off += n
    if meta:
        hdr["__metadata__"] = meta
    raw = json.dumps(hdr).encode()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + b"\0" * off)
    return path


P = "model.diffusion_model."
SD15 = {P + "input_blocks.0.0.weight": ("F16", [320, 4, 3, 3]),
        P + "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight": ("F16", [320, 768]),
        "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight": ("F16", [49408, 768]),
        "first_stage_model.decoder.conv_in.weight": ("F16", [512, 4, 3, 3])}
SD2 = dict(SD15, **{P + "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight": ("F16", [320, 1024])})
SDXL = {P + "input_blocks.0.0.weight": ("F16", [320, 4, 3, 3]), P + "label_emb.0.0.weight": ("F16", [1280, 2816]),
        "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight": ("F16", [49408, 768]),
        "first_stage_model.decoder.conv_in.weight": ("F16", [512, 4, 3, 3])}
SDXL_REF = dict(SDXL, **{P + "label_emb.0.0.weight": ("F16", [1280, 2560])})
SD3 = {P + "joint_blocks.0.context_block.attn.qkv.weight": ("F16", [4608, 1536]),
       "text_encoders.clip_l.transformer.text_model.embeddings.token_embedding.weight": ("F16", [49408, 768]),
       "first_stage_model.decoder.conv_in.weight": ("F16", [512, 16, 3, 3])}
FLUX_DEV = {"double_blocks.0.img_attn.norm.key_norm.scale": ("BF16", [128]), "img_in.weight": ("BF16", [3072, 64]),
            "guidance_in.in_layer.weight": ("BF16", [3072, 256])}
FLUX_SCHNELL = {"double_blocks.0.img_attn.norm.key_norm.scale": ("BF16", [128]), "img_in.weight": ("BF16", [3072, 64])}
FLUX2 = dict(FLUX_SCHNELL, **{"double_stream_modulation_img.lin.weight": ("BF16", [18432, 3072])})
CHROMA = {"double_blocks.0.img_attn.norm.key_norm.scale": ("BF16", [128]), "img_in.weight": ("BF16", [3072, 64]),
          "distilled_guidance_layer.norms.0.scale": ("BF16", [5120])}
ZIMAGE = {"cap_embedder.1.weight": ("BF16", [3840, 2560]), "noise_refiner.0.attention.k_norm.weight": ("BF16", [128])}
LUMINA2 = {"cap_embedder.1.weight": ("BF16", [2304, 2304]), "noise_refiner.0.attention.k_norm.weight": ("BF16", [96])}
QWEN = {"txt_norm.weight": ("BF16", [3584]), "img_in.weight": ("BF16", [3072, 64])}
FLUX3 = {"content_mode_blocks.image.0.attn_out.weight": ("BF16", [4096, 4096])}
CLIP_L = {"text_model.embeddings.token_embedding.weight": ("F16", [49408, 768])}
CLIP_G = {"text_model.embeddings.token_embedding.weight": ("F16", [49408, 1280])}
T5 = {"encoder.block.0.layer.0.SelfAttention.q.weight": ("F16", [4096, 4096]), "shared.weight": ("F16", [32128, 4096])}
QWEN3_4B = {"model.embed_tokens.weight": ("BF16", [151936, 2560])}
QWEN25VL = {"model.embed_tokens.weight": ("BF16", [152064, 3584])}
VAE16 = {"decoder.conv_in.weight": ("F32", [512, 16, 3, 3])}
VAE4 = {"decoder.conv_in.weight": ("F32", [512, 4, 3, 3])}
TRELLIS2 = {"img2shape.t_embedder.mlp.0.weight": ("BF16", [1536, 256]),
            "shape2txt.t_embedder.mlp.0.weight": ("BF16", [1536, 256])}
TRELLIS2_INT8 = dict(TRELLIS2, **{"img2shape.blocks.0.attn.qkv.weight": ("I8", [4608, 1536])})
PIXAL3D = dict(TRELLIS2, **{"img2shape.blocks.0.cross_attn.proj_linear.weight": ("BF16", [1536, 1536])})
SHAPE_VAE = {"shape_dec.blocks.1.16.to_subdiv.weight": ("BF16", [8, 64])}
TEXTURE_VAE = {"txt_dec.blocks.3.4.conv2.weight": ("BF16", [64, 64, 3])}
DINO3 = {"layer.23.attention.o_proj.bias": ("F32", [1024])}
MOGE2 = {"encoder.backbone.blocks.0.attn.qkv.weight": ("F16", [3072, 1024]), "normal_head.0.weight": ("F16", [8, 8])}
SET_PIXAL3D = (("diffusion_models", "pixal3d_int8_convrot.safetensors", dict(PIXAL3D, **{"x.int8": ("I8", [4])})),
               ("geometry_estimation", "moge_2_vitl_normal_fp16.safetensors", MOGE2))
SET_PIXAL3D_MV = (("diffusion_models", "pixal3d_multiview_int8_convrot.safetensors", dict(PIXAL3D, **{"x.int8": ("I8", [4])})),)
BIREFNET = {"bb.layers.1.blocks.0.attn.relative_position_index": ("I64", [144, 144])}
SET_3D = (("diffusion_models", "trellis_2_int8_convrot.safetensors", TRELLIS2_INT8),
          ("vae", "trellis_2_shape_vae_bf16.safetensors", SHAPE_VAE),
          ("vae", "trellis_2_texture_vae_bf16.safetensors", TEXTURE_VAE),
          ("clip_vision", "dino_v3_L_naf_fp32.safetensors", DINO3),
          ("background_removal", "birefnet.safetensors", BIREFNET))


def write_3d_set(models_dir, pixal3d=False, multiview=False):
    """The five TRELLIS.2 files (tiny, with the header keys Misa detects them by); Pixal3D + MoGe and the
    multi-view Pixal3D file on request."""
    sets = SET_3D + (SET_PIXAL3D if pixal3d else ()) + (SET_PIXAL3D_MV if multiview else ())
    return [write_st(os.path.join(models_dir, f, n), t) for f, n, t in sets]


LORA = {"lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight": ("F16", [8, 320])}


def make_root(tmp, misa=None, with_engine=True, flags=None):
    """An Misa folder in tmp: misa.py, a fake ComfyUI (tests/fake) and a 'venv' whose python is this Python."""
    root = os.path.join(tmp, "Misa")
    os.makedirs(root, exist_ok=True)
    shutil.copy2(misa or TARGET, os.path.join(root, "misa.py"))
    if with_engine:
        comfy = os.path.join(root, "bin", "ComfyUI")
        os.makedirs(os.path.join(comfy, "comfy"), exist_ok=True)
        os.makedirs(os.path.join(comfy, "custom_nodes"), exist_ok=True)
        shutil.copy2(os.path.join(FAKE, "fake_comfy.py"), os.path.join(comfy, "main.py"))
        shutil.copy2(os.path.join(FAKE, "glb_tools.py"), os.path.join(comfy, "glb_tools.py"))
        with open(os.path.join(comfy, "comfyui_version.py"), "w") as f:
            f.write('__version__ = "0.99.0"\n')
        open(os.path.join(comfy, "requirements.txt"), "w").close()
        args = flags or ["--listen", "--port", "--output-directory", "--input-directory", "--temp-directory",
                         "--user-directory", "--models-directory", "--disable-auto-launch", "--offline", "--cpu",
                         "--lowvram", "--novram", "--highvram", "--gpu-only", "--reserve-vram", "--preview-method",
                         "--fp32-vae", "--fp16-vae", "--bf16-vae", "--use-pytorch-cross-attention",
                         "--use-split-cross-attention", "--use-quad-cross-attention", "--disable-all-custom-nodes",
                         "--enable-manager", "--disable-product-tips", "--extra-model-paths-config"]
        with open(os.path.join(comfy, "comfy", "cli_args.py"), "w") as f:
            f.write("".join(f'parser.add_argument("{a}")\n' for a in args))
        make_fake_venv(os.path.join(root, "bin", "venv"))
    return root


FAKE_TORCH = """__version__ = "2.99.0+cpu"
class version:
    hip = None
    cuda = None
class cuda:
    @staticmethod
    def is_available():
        return False
class backends:
    pass
"""


def make_fake_venv(path):
    """A real (pip-less) venv of this Python with a stand-in `torch` package, so the engine probe works."""
    import subprocess
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", path], check=True)
    site = subprocess.run([os.path.join(path, "bin", "python3"), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                          capture_output=True, text=True, check=True).stdout.strip()
    os.makedirs(os.path.join(site, "torch"), exist_ok=True)
    with open(os.path.join(site, "torch", "__init__.py"), "w") as f:
        f.write(FAKE_TORCH)


def set_mode(root, **mode):
    with open(os.path.join(root, "bin", "ComfyUI", "mode.json"), "w") as f:
        json.dump(mode, f)


def cpu_engine_command(root):
    """Run the real entry point with an OS inventory matching our CPU-only FAKE_TORCH."""
    launcher = """
import importlib.util, sys
sys.argv.pop(0)
spec = importlib.util.spec_from_file_location("misa", sys.argv[0])
app = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = app
spec.loader.exec_module(app)
app.detect_gpus_os = lambda: []
app.run()
"""
    return [sys.executable, "-I", "-c", launcher, os.path.join(root, "misa.py")]
