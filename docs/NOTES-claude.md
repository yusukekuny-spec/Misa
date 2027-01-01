# Notes (decisions, verification, open items)

## Misa decisions (2026-12-19)
- **Misa = Aria 1.1.0 + a 3D layer.** The owner asked for a 3D game-asset tool like Nana/Airi/Aria. Misa was started
  as a renamed copy of `aria.py` (the way Nana started from Airi), so the ComfyUI engine, ROCm PyTorch choice,
  planner, Tune, tested updates and rollback come proven. Everything below "Decisions" up to the 3D part is Aria's,
  kept because it still describes the engine. Aria's history: its `REVIEW_LOG.md` and `docs/WORKLOG-claude.md`.
- **Reference PC is AMD** (RX 7900 XTX 24 GB, Ryzen 9 5950X, 128 GB, CachyOS), from the Airi/Aria docs. Microsoft's
  official TRELLIS.2 setup builds CUDA-only extensions (flash-attn, nvdiffrast, CuMesh, O-Voxel, FlexGEMM), so it is
  not used. **TRELLIS.2 runs as ComfyUI's native nodes (ComfyUI 0.34.0+)**, which Comfy says need no compiled CUDA
  extensions (post-processing rewritten in PyTorch/SciPy). Community reports show TRELLIS.2 in ComfyUI working on a
  7900 XTX (custom-node route; `TORCH_BLAS_PREFER_HIPBLASLT=0`, SDPA attention). Native nodes on ROCm: unverified.
- **Second 3D model:** Hunyuan3D 2.1 (AMD documents a ComfyUI template on ROCm). After 0.1.
- **Engine target: Godot only, GLB only.** The owner uses the latest Godot (4.8, released 2026-12-10). Personal use.
- **Self-contained like Aria (owner, 2026-12-19).** Misa downloads its own portable Blender (official linux-x64
  tar.xz + its published SHA256) and portable Godot (official GitHub release zip + SHA512-SUMS.txt) into `bin/`.
  No system install is needed or touched.
- **Cloud LLM layer comes later** (0.3): a Claude/OpenAI tool loop or MCP server over Misa's CLI. 0.1 is local only.
- Planning document: "Misa: what to reuse from Nana, Airi and Aria" (Claude Doc in the owner's project).
- **The 3D graph copies ComfyUI's own template** (`3d_pixal3d_trellis2_image_to_model`, TRELLIS.2 branch, in the
  `comfyui-workflow-templates-json` 0.1.165 package): same samplers, steps, CFG overrides, remesh and bake values.
  Differences on purpose: the triangle budget (template 700,000, Misa 20,000 by default: game props), remesh 512 for
  the 512 resolution, the auto resolution per card (1536 = template's value on 24 GB cards, 1024 from 14 GB, else 512),
  and `InvertMask` when the picture's own transparency is used (the template feeds LoadImage's `1 - alpha` mask).
- **Pixal3D is the default engine when installed (2026-12-19, round 5).** Same template, its other branch: Pixal3D
  UNet (5.6 GB INT8) + MoGe v2 (662 MB) for the horizontal FOV, sharing TRELLIS.2's VAEs and the NAF DINOv3 file
  (identical SHA256 on Hugging Face). Its front matches the picture (pixel-aligned back-projection); the owner's first
  character showed TRELLIS.2's head 11 % off the picture. Multi-view file for turnaround sheets (views: front, left,
  back, right at azimuth 0/90/180/270; "right" = the figure faces image-right). Not verified on a card yet: the
  owner's GPU check runs whichever engine is active. Research and plan: owner's doc "Misa: better faces and detail".
- **INT8 file first** (5.25 GB, the template's choice); bf16 (10.3 GB) is the fallback when INT8 fails. comfy_kitchen
  0.2.44 has a HIP backend and an eager fallback, so INT8 should run on ROCm; unverified until the GPU check.
- **3D self-fixes are per PC**, not per picture model (state `fixes_3d`, shown in Status).
- **Blender is used for clean-up only**, not as an editor: one embedded script, one job JSON, a JSON report. If
  Blender fails the raw model is exported unscaled and QA says so ("pass with notes"); Godot failing is a QA fail.

- **ROCm 10 PyTorch with one card's libraries (2026-12-19).** PyTorch 2.15's ROCm 10 `torch` requires
  `rocm[device-all,libraries]`, i.e. GPU code for 25 AMD targets (6.2 GB of downloads). Misa installs torch without
  dependencies, then the same dependency list with `device-<gfx>` (217 MB for gfx1100). Verified for real here;
  falls back to the full install on any failure. The `rocm` packages are served by stable.repo.amd.com, not PyTorch.

- **One-card ROCm keeps pip working (2026-12-19).** After the one-card install torch's METADATA still said
  `rocm[device-all,libraries]`; every later pip run from PyPI (ComfyUI's requirements on update, node requirements)
  re-checks installed torch, cannot find the other cards' `rocm-sdk-device-*` and backtracks into a misleading
  ResolutionImpossible (the owner's menu 7 -> 1). `fix_rocm_metadata` rewrites that line to `device-<gfx>` when
  exactly one device set is installed and device-all is incomplete (original kept as METADATA.misa-orig); it runs
  after the one-card install and before every constrained pip run, so old installs heal on the next update.
  Reproduced and verified with the real torch 2.15.0+rocm10.0 one-card venv here (dry-run: fail before, resolves after).

- **0.1.1: fail closed (independent review, 2026-12-19).** A game file goes to Godot only when `qa_state` is ok:
  verdict pass/pass with notes AND `export_sha256` equals the file now. Missing/unknown/old QA = refused on the CLI,
  asked (default no) in the menu. Godot's exit codes are errors too (real Godot 4.8 exits 0 on both steps of a good
  import, checked). `glb_info` never raises and reports dangling references. `--engine3d` is strict (no engine
  switch, no remembered fix); the spec records `engine_chosen_by`. Unknown free VRAM plans 1024/1024, never 1536.
  View zips: one set or refuse; limits counted while unpacking. `gate_candidate` needs a test suite. `HF_PINNED`:
  the 3D files' commit + SHA256 (read 2026-12-19); other files are listed and downloaded at one resolved commit.
  Not done (later, see BACKLOG): Khronos validator, immutable asset revisions, cleanup profiles per asset type.

- **Character preset (0.1.2).** FIGURES_SCRIPT also returns each figure's `shape` (aspect, legs = two runs of pixels
  near the bottom in 2 of 3 rows, head = top narrower than the shoulders AND a neck under it; the neck test keeps
  bottles out). `looks_like_character`: aspect 1.4-5 and legs or head. The preset goes into RT.overrides for this
  asset only (make_3d restores them), and only for values at their defaults; `character_3d` makes compute_plan3d use
  remesh 1024 at res >= 1024 (RemeshMesh allows up to 2048). The spec stores kind, size_axis, floater_ratio so a
  re-check uses the same. Real Blender: a 29-part model scaled to 1.80 m height, no part dropped at ratio 0.0005.

- **Upscale before 3D (0.1.3).** FIGURES_SCRIPT's shape has `height_px`. `upscale_for_3d`: subject < 900 px,
  picture side <= 1100 px (4x stays near 4K), upscaler present, single picture with background removal (LoadImage's
  alpha mask keeps the old size, so not without it). Nodes 45 UpscaleModelLoader + 46 ImageUpscaleWithModel feed
  RemoveBackground and ImageCropToMask. Real ComfyUI accepts the graph (validate_graphs `3d-pixal3d-512-upscaled`).

- **Rigging without a new model (0.1.4, owner chose "Game characters": rigging + quads first, 2026-12-23).**
  `RIG_SCRIPT` runs in the portable Blender on the CPU: solid voxel copy -> QuadriFlow -> bake -> joints from the shape
  -> heat weights -> clips. Looked at instead: **UniRig / SkinTokens** (VAST-AI, MIT; SkinTokens is the successor,
  1.13 + 0.49 GB, asks for an NVIDIA card with 14 GB, flash-attn and `cuda` autocast in the code). Its attention calls could be
  replaced by PyTorch's own, but its weights could not be downloaded here (Hugging Face's file host is blocked), so
  nothing could be tested; it stays the next step for creatures. **AutoRemesher** (MIT) not tried:
  another program to download, QuadriFlow is already in Blender.
- **QuadriFlow facts.** It refuses meshes with edges under 0.1 mm ("needs to be manifold"): run it at 100x size. It
  pinches fingers or arms shut in a good part of its runs, and the same seed can differ between runs, so: 6 attempts
  in separate Blenders (1.2 GB each, limited by free memory), scored by the distance from the model, first clean one wins.
- **Heat weights need evenly spread points:** on a decimated solid, flat sides had no points in the middle and the skin
  jumped there. The solid is remeshed to height/180 instead.
- **Arms that touch the body (0.1.5).** Two steps, because each alone failed on test bodies: `split_arms` follows the
  thinnest line between trunk and arm down the slices (several angles), a rough cut that shows how the arm runs; then
  `part_voxels` floods from both sides, thick places first, so the border falls exactly into the crease. The solid is
  cut there (boolean) and remeshed finer than the gap: at height/300 the voxel remesher closed a gap of 1.8 voxels again.
  Near the cut a 1.2 cm voxel can't tell arm from body, so the side of the sheet a point lies on decides (`nearest_voxels`).
- **Hands are remeshed 2.3x and the head 1.5x bigger** (`grow_parts`, `to_real`): QuadriFlow's quads are one size, and on a
  robe they were too coarse for fingers; that, not the robe, was why robes had no quads in 0.1.4. The head grows by level
  (every height gets one factor), so nothing can run into anything else.
- **Why the owner's characters had no quads (0.1.14).** Not mainly the fingers. (1) The check counted hidden pockets
  under hair and collar, which the voxel copy closes: the courier could not pass at all. (2) QuadriFlow collapses tips of
  hair and collars in every attempt; more quads do not help (tried up to 3x). (3) The voxel copy itself glues fingers
  together and makes holes in a cape 3 mm thick. So now `big_copy` gives the remesher the model's own surface (closed,
  each triangle split into three quads), `Solid` measures with sides (a cape's outside must be there, not just its inside)
  and only what can be seen, and `mend_quads` puts lost places back: faces of another attempt, else of the big copy,
  joined by a strip (`zip_rims`). Every patch must leave the mesh closed and the place whole, or it is not used.
- **Needles (0.1.14).** The model's own surface can have triangles without an area. QuadriFlow refuses the whole mesh for one
  edge without length, and a point on one has no direction to measure with. `no_needles` removes them first, `quad_worker`
  moves the few left apart, and if no attempt gives a mesh, the attempts run again on the voxel copy.
- **Smart UV Project overlaps layers (0.1.14).** It goes by direction only, so a cape and the sleeve under it can land on
  one spot. It looked like a geometry or skin fault; `part_overlaps` splits such islands. Check the UVs first next time.
- **Cuts and cloth (0.1.14).** `cloth_over`: share of a cut's border that crosses a flat surface. Creases 0 to 0.09 (test
  figure "close", two real arms), cloth 0.45 to 0.50 (two real arms); limit 0.25.
- **Fingers** (`find_fingers`): peaks of the distance from the wrist along the skin. Joint places use the proportions of a
  hand (`FINGER_SHARES`, taken from the test bodies), since fused fingers show too little of their length.
- **Cloth weights depend on the place only**, not on heat: no tear between the legs. A skirt counts from its hem up.
- **Rig state is separate from QA** (`rig.json`, `rig_state`): tied to the SHA-256 of the rigged file AND of the plain
  model it came from. A failed rig never makes the asset fail.
- **Godot import:** the `.import` written next to a sent rig holds the BoneMap and "fix silhouette" (T-pose rest);
  Godot 4.8 fills in the rest. Checked: one character's run clip played on another gives matching hands and feet.

- **Colours and detail from the pictures (0.1.8).** The owner's first Sana Rill (TRELLIS.2, front only) had a median
  colour error of 0.13 against its picture: hair navy instead of purple, skin orange, vest blue. `do_pictures` fits one
  quadratic colour curve (robust, pulled to "no change") between model and picture as the picture's camera sees them:
  0.04. Picture pixels are painted on only for Pixal3D multi-view, whose cameras are known, and only where coarse colour
  AND local line correlation agree. On the TRELLIS.2 model plain projection gave a second mouth, eyes on the hair and
  hands on the hips. ComfyUI's own `BakeTextureFromViews` was tried: same ghosts, and it cannot recolour the unseen rest.
- **Painting whole views (0.1.10, replaces the patches of 0.1.8).** The owner's first multi-view result: shape within 5 to
  10 % of the outlines, but the texture has thick black eye rings and pale eyes. Painting only where the texture agreed
  kept exactly those. Now `line_up` (coarse-to-fine Lucas-Kanade, at most 2 % of the height) moves each picture onto the
  model and the view is painted whole. Gate per view: `agrees` > 0.87 and `moved` < 0.019 (owner's model 0.91 to 0.96 and
  0.010 to 0.014; a drawing shifted 4 %: 0.84 and 0.020 in three of four views); if half or more fail, nothing is painted.
- **Multi-view needs no MoGe:** `Pixal3DMultiViewConditioning` has fixed cameras (fov 20), so `multiview_3d` asks
  only for its own file.

## 3D: verified on the owner's PC (GPU check 2026-12-18, RESULT: PASS)
- CachyOS, kernel 7.3.9, RX 7900 XTX (gfx1100), Python 3.14.10, PyTorch 2.15.0+rocm10.0 (HIP 7.15), ComfyUI 0.49.3.
  fp16 72.6 / bf16 76.7 TFLOPS, 17.5 GB allocation OK. comfy_kitchen's HIP backend runs the INT8 ConvRot weights natively.
- TRELLIS.2 INT8 at 512 with textures: 42.6 s including model loading, peak 8.7 GB, 20,000 triangles, 2 x 1024 px maps.
  A 1536 run with the upsample stage and 2048 px textures took 60 s (from comfyui.log).
- Blender 5.3.1 clean-up + preview: 2 s, rendered on the CPU (no system HIP runtime). Godot 4.8 imported the result:
  1 mesh, 20,000 triangles, 1.0 m, base at 0, albedo + ORM.

## 3D: verified here (2026-12-19, CPU-only container, no graphics card, no Hugging Face access)
- Real ComfyUI 0.49.3 (installed by Misa, CPU PyTorch) accepts 16 variants of `build_graph3d` (res 512/1024/1536/2048 x
  textured+maps / no maps / no texture / own transparency) with synthetic model files. The validator does not check
  V3 combo values, so that alone is not proof.
- Misa's mesh chain (nodes 30-40, exact parameters) **executed** in that ComfyUI on a dense test mesh: remesh solid 512,
  decimate to 6,000 "midpoint", smooth normals, UV unwrap "pec" 1024, normal + AO bake, texture, SaveGLB: 145 s on CPU,
  GLB with 3 x 1024 px maps. Then `finish_asset` with real Blender 5.3.1 + Godot 4.8: QA pass, 1.2 m tall, base at 0,
  Godot: 1 mesh, 6,000 triangles, albedo/normal/ORM/AO. Previews looked right (checked by eye).
- `install_tool` downloaded Blender 5.3.1 (43 s) and Godot 4.8-stable (5 s) from the official servers, verified the
  published SHA256/SHA512, unpacked into `bin/<tool>/<version>/`, and each started (`--version`). A second call said
  "already newest".
- Not verified: TRELLIS.2 sampling and the VAEs with the real weights (no card, no Hugging Face here), speed and memory
  on the 7900 XTX, INT8 on ROCm, Blender HIP rendering. The owner's `./misa.sh --gpu-check` covers these.

## Decisions (inherited from Aria)
- **Same shape as Airi.** One stdlib file, numbered menu, planner + Tune, tested updates with rollback, versions/ for
  self-rollback, read-only modes, ownership rules. The owner already knows how to use Airi; Misa should feel the same.
- **ComfyUI from release tags with git**, updated in place (`fetch tag` + `checkout`), so custom nodes survive and the
  previous commit stays available for rollback. Release tags are read with `git ls-remote` (no GitHub API, no rate limit).
- **PyTorch per backend from PyTorch's own indexes** (CUDA cu130 first, ROCm 10.0 then 7.14 first, XPU, CPU), newest first with
  fallbacks, because names change over time. `MISA_TORCH_INDEX` overrides it (`pypi` = the plain PyPI wheels).
- **Python for ComfyUI:** the system Python (3.10+) in a venv when there is one, else a portable python-build-standalone
  3.12 (SHA256 from its release's SHA256SUMS). Packages are cached in `bin/pip-cache`.
- **The model file decides the recipe.** The header (tensor names and shapes) tells the family and whether the file is
  an all-in-one checkpoint or diffusion-only; text encoders and VAEs are found by their shapes, not names.
- **Few launch flags.** ComfyUI's README says the commonly recommended performance flags usually make things worse and
  current ComfyUI manages memory dynamically. The planner only adds `--cpu`, `--lowvram`/`--novram` for small cards,
  `--reserve-vram` on the card that drives the screen, and a preview method. fp8 weights are chosen per workflow
  (UNETLoader `weight_dtype`), not globally.
- **Self-adjusting = measured or observed, never guessed twice.** Out-of-memory and black pictures trigger one fix each,
  saved per model; a fix that does not help is undone. Tune measures; an update is checked against Tune's number.
- **Offline first:** `--offline` for ComfyUI, `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE`, telemetry off. Update checks run
  at most once a day, in the background, with short timeouts; `auto_update=off` and `misa_update=off` stop them.
- **Misa self-update from git only.** The repository is private, so a raw download would need a token; a git clone with
  the owner's credentials works. The candidate is tested in a temp folder (compile, `--version`, its own test suite)
  before `git merge --ff-only`; hand-edited files block the update instead of being overwritten.

## What was verified, and how
On a cloud Linux machine without a graphics card (4 cores, 16 GB RAM), with the real ComfyUI:
- `--yes 7` installed ComfyUI v0.47.3 (git), a venv from the system Python 3.12, PyTorch (PyPI wheels: the PyTorch
  index was not reachable from that machine, so `MISA_TORCH_INDEX=pypi` was used) and ComfyUI's packages.
- A tiny SD 1.x-architecture checkpoint with random weights (recipe below) was recognised as SD 1.x; `--generate`
  produced real PNGs through ComfyUI (about 5 s at 256x256, 4 steps, CPU).
- The black-picture path ran for real (a broken VAE gave black pictures; Misa switched to fp32 and, when that did not
  help, the later version undoes it).
- `--workflow`, `--selftest quick/full`, `--selftest tune` (CPU: one layout) worked.
- `--update` from v0.47.2 to v0.47.3 installed, tested (picture + speed check 103-110%) and kept the update; a forced test
  failure rolled ComfyUI back to v0.47.2 and restored the pip packages.
- Later rounds (see Aria's REVIEW_LOG.md), all against the real ComfyUI there: `--gpu-check` (tiny test model built in
  ComfyUI's Python, timed render, log), a fresh first run with install (PyPI fallback found by itself), an install in a
  folder named "Ária test 画像", the v0.47.2 -> v0.47.3 update pinned to its commit, picture to picture, an upscale
  through ComfyUI's ESRGAN loader, a custom node asking for another PyTorch being refused, and 52 graph variants
  accepted by ComfyUI's validator (`tests/real/validate_graphs.py`).
- 148 automated tests pass (see DEVELOPING.md).

Not verified (no graphics card or large models there; Hugging Face and download.pytorch.org were blocked):
- Anything GPU-specific: ROCm/CUDA installs, `HSA_OVERRIDE_GFX_VERSION`, fp8 weights, Tune's GPU candidates, MemSampler
  peaks, the reserve on a display card, the out-of-memory fallback against a real OOM.
- The FLUX.1/FLUX.2/Chroma/Z-Image/Lumina 2/Qwen-Image/SD3 recipes with real weights (graphs follow ComfyUI's own node
  definitions in v0.47.3 and its official example workflows; sampler defaults are from the model cards/templates).
- Starter-model downloads and the portable-Python download.
- First thing to do on the reference PC (RX 7900 XTX): `./misa.sh --gpu-check`, send the log, then Tune (menu 11).

## Tiny test checkpoint (real ComfyUI, random weights)
Built inside ComfyUI's own Python with ComfyUI's classes: `UNetModel` with `model_channels=320`, `channel_mult=[1]`,
`num_res_blocks=[1]`, transformer depth 1, `context_dim=768` (ComfyUI derives everything else from the shapes and matches
it to SD 1.5); a randomly initialised `CLIPTextModel` from `comfy/sd1_clip_config.json`; an `AutoencoderKL` with the
standard SD ddconfig. All weights must be initialised explicitly (ComfyUI's ops skip init, leaving garbage that decodes to
NaN = black). Keys are prefixed `model.diffusion_model.`, `cond_stage_model.transformer.`, `first_stage_model.`.
Result: a 450 MB file that loads like an SD 1.5 checkpoint and makes flat-noise pictures.

## Open items / ideas
- Run the whole thing on the reference PC and calibrate: `act_gb_mp` per family, the 40% activation headroom, Tune's
  candidate list on RDNA3, `TUNE_MIN_PSNR`.
- Pictures in the terminal: progress comes from ComfyUI's log; a websocket client would give exact node progress.
- img2img / inpainting / upscaling recipes in menu 1 (today: through the GUI or a saved workflow).
- GGUF diffusion models are refused with a pointer to ComfyUI's native formats (ComfyUI's own recommendation).

## Normal maps from the reconstruction run the other way up (2026-12-31)
The raw GLB's normal map is only right together with the TANGENT data in the same file: its bitangent runs down the
picture (w is the opposite of the glTF standard on over 99 % of vertices, on four of four raw models looked at). Blender's importer drops
TANGENT, so up to 0.2.0-alpha.6 every cleaned and rigged character had its small relief lit from the wrong side.
`reversed_relief` in `BLENDER_SCRIPT` compares the file's tangents with the texture layout and turns the green channel when
more than nine in ten triangles disagree. It judges the file, not the engine, so a fixed ComfyUI node is left alone.
Characters made earlier keep the fault until they are checked again (menu 6, or `--recheck`) and rigged again; the raw model has all that is needed.

## Optional character tools of 0.2.0-alpha.7 (2026-12-31)
- They read and write GLB bytes themselves (`tools/refine.py`, `Model`), so an untouched part stays identical to the byte of its data.
  Blender would split, renumber and re-bake on every pass.
- The order matters: `face_paint`, `live_eyes`, `compose`, then `hairstyle`, then `hair_sway`, then `hair_locks`, `lod` or `motion`.
- Nothing sets `visual_approval` to true. Only the owner approves how something looks.
- The scalp is a guess, a mouth cannot open (the reconstruction has no inside, lips are one surface), and characters made
  separately are not the same face or skeleton even when they show one person.
- Set `OPENBLAS_NUM_THREADS=1` when running several of them at once; otherwise the threads fight and seconds become minutes.

## Splitting misa.py (handover, section 13): looked at and not done (2026-12-31)
- The owner's rule in `CLAUDE.md` is one file on the standard library. The installer, `--update`, the tested rollback and the packages all
  move that one file as a unit. Several modules would need a new update and rollback format before any of them gains something.
- The handover itself warns against replacing the pipeline that made character 003 in one go, and wants known bad boundaries replaced
  first. The faults found in alpha 7 and 8 were wrong geometry and wrong pictures; none came from code sitting in one file.
- The boundaries it asks for exist where work is still changing: every character tool is its own process in `tools/`, reads a file, writes
  a new one, and never imports the engine.
- Done instead: the job record of that section, as a reader (`tools/lineage.py`). It needs no change to the engine or to old reports.
- Worth another look when a second generation backend is added, or when two people work on the engine at once.

## Characters from pieces instead of repairing one surface (2026-12-31)
- The mouth, clean clothes and a large fringe could not be cut out of a reconstruction: the inside does not exist. Building from pieces with one
  skeleton solved all three. The scripts that build the private character stay private; `assemble.py` holds what any character can use.
- An eye is a ball with a slightly raised front. On a plain ball the iris vanishes from the side, unlike in drawings. The closing lid has to clear
  that front half way down too, because a face shape moves in a straight line.
- Always compare with the pictures from the side as well: the front looked right long before the profile did.
- The training rehearsal lost to the fixed rule on a finished character. Kept as evidence, not used anywhere.
- 2027-01-01, the owner: no model is trained. Objectives 6.4 and 6.5 are dropped; do not propose them again.
- Finding eyes at one picture size was tuned to one person. Looking at eight sizes and asking for white beside the iris works for seven others too.
