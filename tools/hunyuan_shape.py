"""Experimental local Hunyuan3D-2mv geometry comparison. No model installer.
Use a separate environment with trusted hy3dgen, local weights, and matching config.
The right view is held out for evaluation. Run without --execute for input checks.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import tempfile
import time

HERE = Path(__file__).resolve().parent
refs = runpy.run_path(str(HERE / "reference_profile.py"))
app = runpy.run_path(str(HERE.parent / "misa.py"))
INPUTS = ("front", "left", "back")


def prepare(source, seed):
    if not 0 <= seed < 2**31:
        raise ValueError("Seed must be in [0, 2**31)")
    images = refs["pictures"](source)
    if set(images) != set(INPUTS) | {"right"}:
        raise ValueError("Use four named PNG views, including the held-out right view")
    views = {k: refs["inspect_png"](v)["sha256"] for k, v in images.items()}
    if len(set(views.values())) != 4:
        raise ValueError("Duplicate views")
    return images, dict(schema=1, backend="hunyuan3d-2mv", seed=seed, steps=30, octree=380,
                        input_views=list(INPUTS), held_out="right", views=views, product="geometry only")


def cutout(data):
    """Use supplied transparency or the flat border colour. Review pale clothing before comparing."""
    from PIL import Image
    import numpy as np
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGBA")
    a = np.asarray(im, dtype=np.int16)
    edge = np.concatenate([a[0], a[-1], a[:,0], a[:,-1]])
    if np.median(edge[:,3]) > 40:
        rgb = np.median(edge[:,:3], axis=0)
        if np.median(np.abs(edge[:,:3]-rgb).sum(1)) > 30:
            raise ValueError("Use transparent or plain-background references")
        alpha = (np.abs(a[:,:,:3]-rgb).sum(2) > 60) & (a[:,:,3] > 40)
        im.putalpha(Image.fromarray(alpha.astype(np.uint8)*255))
    return im


def reconstruct(pipe, images, plan, generator):
    return pipe(image={k:cutout(images[k]) for k in INPUTS}, num_inference_steps=plan["steps"],
                octree_resolution=plan["octree"], num_chunks=20000, generator=generator,
                output_type="trimesh")[0]


def execute(args, images, plan):
    if args.output.exists():
        raise FileExistsError("Choose a fresh output directory")
    if not args.weights or args.weights.suffix != ".safetensors" or not args.config or not args.config.is_file():
        raise ValueError("Supply trusted local --weights FILE.safetensors and --config FILE.yaml")
    app["read_safetensors_header"](str(args.weights))
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("The selected Python environment needs a working ROCm or CUDA PyTorch build")
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline as Pipeline
    plan.update(weights_sha256=app["file_sha256"](str(args.weights)),
                config_sha256=app["file_sha256"](str(args.config)), torch=str(torch.__version__),
                runtime="hip" if torch.version.hip else "cuda", device=torch.cuda.get_device_name())
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    pipe = Pipeline.from_single_file(str(args.weights.resolve()), str(args.config.resolve()),
                                     use_safetensors=True, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    plan["load_s"] = time.monotonic() - start
    start = time.monotonic()
    with torch.inference_mode():
        mesh = reconstruct(pipe, images, plan, torch.manual_seed(plan["seed"]))
    torch.cuda.synchronize()
    plan.update(generation_s=time.monotonic()-start, allocated_peak_bytes=torch.cuda.max_memory_allocated())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp)/"shape.glb"
        mesh.export(str(path), file_type="glb")
        report = app["glb_info"](str(path))
        if not report["ok"] or not report.get("triangles"):
            raise ValueError("Invalid shape export " + str(report["problems"]))
        plan.update(triangles=report["triangles"], sha256=app["file_sha256"](str(path)))
        (path.parent/"shape.json").write_text(json.dumps(plan, indent=2, allow_nan=False))
        args.output.mkdir()
        for item in (path, path.parent/"shape.json"):
            item.rename(args.output/item.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    images, plan = prepare(args.source, args.seed)
    if args.execute:
        execute(args, images, plan)
    print(json.dumps(plan, indent=2))
