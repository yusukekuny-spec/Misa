# Misa

**Misa is dedicated to character creation for Godot.** Development focuses on likeness, editable hair, clothing, rigging and animation. Version 0.1.15 keeps legacy object commands for existing projects.

- [Active checklist and next task](docs/Misa-Checklist.md)
- [Character engine design and research](docs/character-engine-plan.md)
- [Separate prop and environment engine handover](docs/Props-Environments-Handover.md)

- [Offline character replay and migration guide](docs/replay.md)

## Alpha 7 of version 0.2

Faces can be repainted cleanly, eyes move and close, brows and mouth corners lift, hair comes off, swings and changes between
outfits, and characters get lighter copies for the distance and can share clips. All of it is optional and works on a copy. See
[what is new and how to update](CACHYOS.md) and [the instructions](docs/refinement.md).

Every change from Alpha 6 to Alpha 9, down to single functions and tests: [docs/CHANGES-0.2-alpha7-9.md](docs/CHANGES-0.2-alpha7-9.md).

## Character tools in 0.1.15

Run `./misa.sh --resume ASSET_ID` to rebuild from saved raw geometry with fresh Godot checks. See the [resume and reference editor guide](docs/replay.md#production-resume) for recovery, height overrides and offline annotation.

## Stock 0.1.14 release guide (legacy)

The development menu now creates characters from images or prompts and asks for height. The following historical instructions describe the stock release.

**A portable, offline-first local AI for making 3D game assets.** Misa is one numbered menu that turns a picture (or a
prompt) into a game-ready 3D model for Godot, on your own graphics card: [ComfyUI](https://github.com/Comfy-Org/ComfyUI)
runs the image and 3D models (TRELLIS.2, built into ComfyUI), a portable [Blender](https://www.blender.org) cleans the
mesh up and renders previews, and a portable [Godot](https://godotengine.org) checks that the result imports. The whole
folder is self-contained: engine, Blender, Godot, models, assets and settings live in it, so it can sit on an external
drive and move between PCs.

Misa is the sister of [Airi](https://github.com/yusukekuny-spec/Airi), [Nana](https://github.com/yusukekuny-spec/Nana)
and [Aria](https://github.com/yusukekuny-spec/Aria): one file, standard-library Python, a numbered menu, a planner, Tune,
self-updates with rollback. It started as a copy of Aria 1.1.0, whose ComfyUI engine it shares.

Version **0.1.14.** Target: Linux with an AMD Radeon (ROCm), reference PC RX 7900 XTX 24 GB; NVIDIA and CPU-only
second. Godot 4.8 or newer. Windows and macOS are not goals for now.

## What it does
Give Misa a picture of one object (menu 1, or `./misa.sh --make3d chest.png`). It:
1. removes the background (BiRefNet) and crops the object,
2. makes a textured 3D model with **Pixal3D** (when installed: TRELLIS.2's decoders, but every pixel of the picture
   is tied to the model, so the front matches the picture) or **TRELLIS.2** inside ComfyUI (shape, detail
   upsampling, PBR texture). A turnaround sheet (front, side, back side by side) is split into its views: Pixal3D
   multi-view uses them together, otherwise the front view is used. Then it remeshes the model,
   reduces it to your triangle budget, unwraps UVs and bakes base colour, metal/roughness, a normal map and ambient
   occlusion from the dense mesh (the same recipe as ComfyUI's own TRELLIS.2 template),
3. cleans it up in Misa's own **Blender** (one object, loose bits removed, budget enforced, scaled to your size in
   metres, origin at the bottom centre, Y-up for Godot), renders front/right/back/three-quarter previews and saves a
   `.blend`,
4. imports the game file into a scratch project with Misa's own **Godot** (headless) and loads it the way a game does,
5. gives a **standing character** a skeleton: a second game file, `<id>_rigged.glb`, with a clean quad mesh, Godot's
   humanoid bones, skin weights and idle, walk and run clips (also for older assets: `--rig ASSET`, or menu 6),
6. writes `qa.json` with the verdict **pass**, **pass with notes** or **fail**, and copies the GLB into your Godot
   project when you want (`res://assets/misa/<id>.glb`, never overwriting a different file without asking).

On a 24 GB card Misa starts at TRELLIS.2's highest template resolution (1536) with 2048 px textures; on smaller cards
it starts lower. If the card runs out of memory it steps down once per try (resolution, low-memory mode, texture size,
extra maps), and remembers what worked. AMD's hipBLASLt errors and INT8 weights that a card cannot run are fixed the
same way.

Each asset gets its own folder:

```
assets/wooden_chest_001/
  spec.json            what was asked: picture, seed, size, budget, models, how long it took, peak memory
  reference/           the picture you gave
  raw/                 TRELLIS.2's untouched GLB
  work/                the .blend, Blender's report and log
  previews/            4 PNG renders
  exports/             wooden_chest_001.glb  <- the game file (characters: also <id>_rigged.glb)
  rig.json             characters: the rig's own verdict, bones, clips, notes
  qa.json              verdict, triangles, size in metres, textures, what Godot saw
```

## The menu
| # | What it does |
|---|---|
| 1 | **Picture to 3D**: a picture of one object in, a game-ready GLB out, with previews, a .blend and a QA report |
| 2 | **ComfyUI GUI**: ComfyUI's own node editor in your browser (TRELLIS.2 templates included) |
| 3 | **Server**: ComfyUI in the background as an API (`http://127.0.0.1:8188`) |
| 4 | **Pictures**: prompt to 3D (makes reference pictures, you pick one, then 3D), make pictures, run saved workflows |
| 5 | **Models**: the TRELLIS.2 3D set and picture models: pick, check, download (SHA256-checked) |
| 6 | **Godot and Blender**: send an asset to your Godot project, choose the project, open it in Godot, check an asset again, install/update or go back, rig a character |
| 7 | **Update**: ComfyUI (tested, rolled back if it fails), PyTorch, custom nodes, Misa itself |
| 8 | **Manual Settings**: 3D resolution, triangle budget, textures, size in metres, Godot project ... and every engine option; custom nodes |
| 9 | **Help**, and P = the prompt for image AIs (3D-ready pictures, also `--picture-prompt` and `docs/PICTURE-PROMPT.md`) |
| 10 | **Status and health**: 3D models, Blender, Godot, assets and their verdicts, what is wrong and what to do |
| 11 | **Test**: **GPU check** (now with a timed TRELLIS.2 run, Blender's render device and Godot's import of the result), self-tests, Tune |

Command line:

```
./misa.sh --make3d PICTURE [--name NAME] [--seed N] [--res 512|1024|1536|2048] [--faces N]
                   [--texture-size 512|1024|2048|4096] [--no-texture] [--size-m METRES] [--send] [--godot-project PATH]
./misa.sh --prompt3d "a wooden treasure chest" [--count N] [...same options]   (needs a picture model)
./misa.sh --send [ASSET] [--godot-project PATH]     ./misa.sh --recheck ASSET     ./misa.sh --install-tools
./misa.sh --rig ASSET [--send]                      (new characters are rigged by themselves; --no-rig skips it)
```
`--make3d` prints the path of the game GLB and exits 0 when QA did not fail (4 when it did). `./misa.sh --cancel` stops
a running 3D job from another window. For other programs, `--jsonl` turns the output into JSON lines with progress and a
result: [`docs/ADDON.md`](docs/ADDON.md).

## What it needs
- Linux, `git`, Python 3, about 30 GB free: ComfyUI + PyTorch for ROCm (about 15 GB), the TRELLIS.2 set (8.7 GB:
  TRELLIS.2 INT8, its shape and texture VAEs, DINOv3, BiRefNet), Blender (about 400 MB download) and Godot (70 MB).
- A graphics card with 12 GB or more for 512/1024; 24 GB for 1536. CPU-only works for testing but is very slow.
- Nothing is installed into the system: everything goes into the Misa folder, and Blender and Godot keep their
  settings in `data/tool-home/`. Downloads are https and checked against published SHA256/SHA512 sums.

## The engine (from Aria)
- **A launcher.** Menu 4 makes pictures from a prompt in the terminal and runs your own saved workflows, menu 2 opens
  ComfyUI's node editor in the browser, menu 3 runs ComfyUI in the background as an API for other programs.
- **An auto-tuner.** It reads CPU, RAM and the graphics card, and reads the model's own file header (never the weights) to
  know what the model is: SD 1.x, SD 2.x, SDXL, SD 3.x, FLUX.1 dev/schnell, FLUX.2, Chroma, Z-Image, Lumina 2, Qwen-Image.
  From that it plans ComfyUI's memory mode, fp8 weights when a model does not fit, picture size, steps, guidance,
  sampler and tiled decoding. It re-plans when the drive moves to a different PC.
- **Self-adjusting.** When a picture fails because the card ran out of memory, Misa changes the cheapest thing first
  (tiled decode, then fp8 weights, then ComfyUI's low-memory mode, then a smaller picture), tries again and remembers the
  fix for that model. A black picture (the half-precision VAE problem some cards have) gets a full-precision VAE; if that
  does not help, the change is undone and you are told.
- **Tune (menu 11).** Measures real layouts on your card with real pictures (fp8 vs full weights, keeping models on the
  card, attention variants on AMD, sage/flash attention when installed, whole vs tiled decode), keeps the fastest one whose
  picture still matches the full-precision one, and saves it per model and per card.
- **A caretaker.** Installs ComfyUI (a release tag, with git), a Python for it (the system's, or a portable one it
  downloads with a SHA256 check), PyTorch built for your card (CUDA, ROCm, Intel XPU, Apple MPS or CPU), and ComfyUI's
  packages. Updates are tested by starting ComfyUI and making a picture; a failure, or a clear slowdown against what Tune
  measured, rolls ComfyUI and its packages back to exactly what ran before.
- **Self-updating.** Checks once a day for a new ComfyUI release and a new Misa (from Misa's own git origin; a folder
  that came as a ZIP, for example on a USB drive, becomes a git checkout on its first check). A new Misa
  must compile, start and pass its own test suite before it replaces the running one; the last two versions are kept and
  `./misa.sh --rollback` restores one even if `misa.py` no longer starts.
- **Offline first.** After the first install nothing needs the network. ComfyUI is started with `--offline`, Hugging
  Face and telemetry are switched off, and downloads only happen when you ask (or choose automatic updates).

## First thing on a new PC: the GPU check
```
./misa.sh --gpu-check
```
It installs ComfyUI if needed, then prints the graphics card, driver, CUDA/ROCm version, the PyTorch build Misa chose,
the graphics memory PyTorch can really use, whether the card computes correctly (fp32/fp16/bf16 speed, attention), and a
timed test render (a small built-in test model, no download) plus one with your own model if you have picked one. Everything goes into
**one file, `logs/misa-gpu-check-<date>.txt`** (paths, user and host names removed): send that file if anything looks
wrong. If PyTorch cannot use the card, the check says why and what to do instead of quietly running on the CPU. On AMD:
amdgpu not loaded, no permission on `/dev/kfd` or the render node (user not in `render`/`video`), a self-set
`HSA_OVERRIDE_GFX_VERSION`, a card the ROCm build has no code for, or a kernel/firmware too old for the card. On
NVIDIA: a driver too old for the CUDA build. It also catches the wrong PyTorch build for the vendor. The first start offers it
too, and it is menu 11's first entry.

## Quick start
1. Put the Misa folder anywhere (an external drive is fine, but it must not be mounted `noexec`). You need `git` and Python 3.
2. Optional: `bash setup-launcher.sh` once for an application-menu entry and a desktop icon.
3. Start Misa with `./misa.sh`. The first start asks four questions (install ComfyUI? download the TRELLIS.2 3D set?
   download Misa's own Blender and Godot? run the GPU check?), then does all of it without further answers and ends
   in menu 1.
4. Give it a picture of one object: whole object visible, plain background, no cut-off parts. A 3/4 view works best.
5. Menu 6 -> Choose the Godot project folder once; after that each asset is one key away from your project.

More: [`docs/FIRST-RUN.md`](docs/FIRST-RUN.md). Exit codes: 0 done, 1 could not do it (the message says why and what to
do), 2 wrong command line, 3 Misa is already open for this folder, 4 the 3D model was made but failed its check,
130 or 143 cancelled, 70 a bug (send `logs/misa-debug.log`).

## Folders
| Folder | Contents |
|---|---|
| `assets/` | one folder per 3D model (see above) |
| `models/` | ComfyUI's layout: `checkpoints/`, `diffusion_models/`, `text_encoders/`, `vae/`, `loras/`, `upscale_models/`, `background_removal/`, ... |
| `outputs/` | your pictures |
| `inputs/` | pictures for img2img / ControlNet workflows in the GUI |
| `workflows/` | your API-format workflows for menu 4 |
| `bin/` | ComfyUI (a git checkout), its Python environment, the pip cache; `bin/blender/<version>/` and `bin/godot/<version>/` (current and previous) |
| `runtime/` | the portable Python, when Misa brought its own |
| `config/` | settings, per-model profiles (Tune results), hardware scan, state |
| `data/` | ComfyUI's user folder (GUI settings), history, speed records, Blender/Godot settings (`tool-home/`), the scratch Godot project |
| `logs/` | ComfyUI log, install log, debug log, diagnostic report, self-test results |
| `versions/` | the last two saved versions of `misa.py` (for rollback) |

Runtime folders are created on your machine and are not part of this repository.

## Safety
- ComfyUI listens on `127.0.0.1` only (it has no password). A warning is shown if you change that.
- Misa only ever stops a ComfyUI it started itself from this folder. One you started by hand is left alone; Misa then uses the next free port.
- Downloads are https only, checked against published SHA256 sums where they exist; an unverifiable file is kept only if you say so.
- Custom nodes are programs: Misa installs one only from an https git address and only after you confirm.
- Damaged settings files are set aside, never silently overwritten. Reports have paths, user and host names removed.

## Documentation (`docs/`)
- [`FIRST-RUN.md`](docs/FIRST-RUN.md): first start, getting models, what each model type needs, changelog.
- [`TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md): symptom, cause, fix; where the logs are.
- [`ADDON.md`](docs/ADDON.md): running Misa from another program (Fyia): command, events, exit codes, cancelling.
- [`DEVELOPING.md`](docs/DEVELOPING.md): map of `misa.py`, rules, how to test, how to add a model family, pitfalls.
- [`NOTES-claude.md`](docs/NOTES-claude.md): decisions, what is verified and what is not, open items.
- [`WORKLOG-claude.md`](docs/WORKLOG-claude.md): what was built and how it was checked.
- [`DONE_CRITERIA.md`](DONE_CRITERIA.md) and [`BACKLOG.md`](BACKLOG.md): what 0.1 needs, and what comes next.

## Tests
    python3 tests/run_tests.py misa.py      # everything; exit 0 = pass

Standard library only. Whole flows with a real Misa process against a fake ComfyUI that writes real GLB files, a fake
Blender and a fake Godot (`tests/fake/`), every menu row, and updates against real git repositories on disk.
`tests/real/` holds the checks against the real programs (see `docs/DEVELOPING.md`).

## Status and limits
- **Verified here (CPU-only Linux, no graphics card):** the real ComfyUI 0.49.3 accepts every variant of Misa's
  TRELLIS.2 graph (16 combinations of resolution, texture, extra maps and background removal); Misa's mesh chain
  (remesh, budget, UV unwrap, normal + AO bake, texture, GLB) ran for real in that ComfyUI; real Blender 5.3.1 and
  Godot 4.8 were downloaded, checksum-verified and installed by Misa itself, then cleaned, scaled, rendered and
  imported that GLB: QA pass, Godot saw 1 mesh, 6,000 triangles, albedo/normal/ORM/AO maps, 1.2 m tall, base at 0.
- **Pixal3D (0.1.0, 2026-12-19):** the real ComfyUI accepts the Pixal3D graph (single picture with MoGe, and
  multi-view) in 6 more variants; the sheet splitter found front, right and back on the owner's real turnaround
  sheet. Pixal3D's output quality is not verified here (no graphics card); the owner's GPU check runs it when it is
  installed.
- **Not verified yet:** TRELLIS.2 itself with the real weights on a graphics card (this machine has none and cannot
  reach Hugging Face). The first real run is the owner's `./misa.sh --gpu-check`, which now includes a timed TRELLIS.2
  test. Speed, memory use and the INT8 weights on ROCm are estimates from community reports until then.
- The engine part (from Aria) was verified on CPU with real ComfyUI; see Aria's REVIEW_LOG.md.
