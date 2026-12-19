# Misa

**A portable, offline-first local AI for making 3D game assets.** Misa is one numbered menu that turns a picture (or a
prompt) into a game-ready 3D model for Godot, on your own graphics card: [ComfyUI](https://github.com/Comfy-Org/ComfyUI)
runs the image and 3D models (TRELLIS.2, built into ComfyUI), a portable [Blender](https://www.blender.org) cleans the
mesh up and renders previews, and a portable [Godot](https://godotengine.org) checks that the result imports. The whole
folder is self-contained: engine, Blender, Godot, models, assets and settings live in it, so it can sit on an external
drive and move between PCs.

Misa is the sister of [Airi](https://github.com/yusukekuny-spec/Airi), [Nana](https://github.com/yusukekuny-spec/Nana)
and [Aria](https://github.com/yusukekuny-spec/Aria): one file, standard-library Python, a numbered menu, a planner, Tune,
self-updates with rollback. It started as a copy of Aria 1.1.0, whose ComfyUI engine it shares.

Version **0.1.0 (in development).** Target: Linux with an AMD Radeon (ROCm), reference PC RX 7900 XTX 24 GB; NVIDIA and
CPU-only second. Godot 4.8 or newer. Windows and macOS are not goals for now.

## Where Misa is now
- **Works today (from Aria 1.1.0, all tests pass):** installing ComfyUI and PyTorch for your card, the GPU check, the
  planner, Tune, making pictures, workflows, the background API server, tested updates and rollback. Everything below
  this section describes that engine.
- **Being built for 0.1** (see [`DONE_CRITERIA.md`](DONE_CRITERIA.md)): picture to 3D with TRELLIS.2, portable Blender
  for cleanup (scale, pivot, triangle budget) and 4-view previews, a GLB export with a QA report, a portable Godot that
  checks the import, and the 3D menu below.

Planned 3D menu (replaces the picture menu in 0.1):

| # | What it will do |
|---|---|
| 1 | **Picture to 3D**: reference picture in, GLB out, with previews and a QA report |
| 2 | **Prompt to 3D**: makes reference pictures first, you pick one, then 3D (0.2) |
| 3 | **ComfyUI GUI** |
| 4 | **Server**: ComfyUI in the background as an API |
| 5 | **Models**: pick, check, download the starter set (TRELLIS.2) |
| 6 | **Send to Godot**: copy an approved asset into your Godot project |
| 7 | **Update** |
| 8 | **Manual Settings** |
| 9 | **Help** |
| 10 | **Status and health** |
| 11 | **Test**: GPU check, self-tests, Tune |

Each asset gets its own folder: `assets/<id>/` with `spec.json`, `reference/`, `raw/` (TRELLIS.2's untouched output),
`work/`, `previews/`, `exports/<id>.glb` and `qa.json`.

## The engine (from Aria)
- **A launcher.** Menu 1 makes a picture from a prompt in the terminal, menu 2 opens ComfyUI's node editor in the browser,
  menu 3 runs ComfyUI in the background as an API for other programs, menu 4 runs your own saved workflows with a new prompt.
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
- **Self-updating.** Checks once a day for a new ComfyUI release and a new Misa (from Misa's own git origin). A new Misa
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
3. Start Misa with `./misa.sh` (or the icon). The first start asks three questions (install ComfyUI? download the
   starter model that fits your card? run the GPU check?), then installs, downloads and checks on its own and ends at
   the prompt. Your own `.safetensors` files go into `models/checkpoints/` (full checkpoints) or
   `models/diffusion_models/` (diffusion-only files; Misa tells you which text encoder and VAE they need).
4. Type a prompt, press Enter. The picture lands in `outputs/<date>/`.
5. Menu **11 -> Tune** once per model to get the fastest layout for your card.

More: [`docs/FIRST-RUN.md`](docs/FIRST-RUN.md).

## The menu
| # | What it does |
|---|---|
| 1 | **Generate**: prompt in, picture out (`--seed N --count N --neg "..."` at the end of the prompt) |
| 2 | **ComfyUI GUI**: ComfyUI's own node editor in your browser, with your models and outputs |
| 3 | **Server**: ComfyUI in the background at `http://127.0.0.1:8188` (keeps running after Misa closes); choose again to stop or restart it or view the log |
| 4 | **Workflows**: run a workflow you saved with *Export (API)* into `workflows/`; Misa fills in your prompt, negative prompt and seed (and, for programs that call it, input pictures and LoRA strengths) |
| 5 | **Models**: pick, check (damaged, cut-off, missing companions), download starter models (SHA256-checked) |
| 6 | **Custom nodes**: switch node packs on/off, install one from a git address (asks first), update all |
| 7 | **Update**: ComfyUI, ComfyUI + PyTorch, custom nodes, Misa itself, or everything |
| 8 | **Manual Settings**: every option (with what "auto" means right now), repair engine, report, rollback, reset |
| 9 | **Help** |
| 10 | **Status and health**: what runs, what is wrong and what to do |
| 11 | **Test**: **GPU check**, Quick / Full self-test, and **Tune** |

Command line: `./misa.sh <number>`, `--generate "prompt" [--seed N] [--count N] [--steps N] [--size WxH] [--neg "..."]
[--model FILE] [--out PATH] [--upscale] [--init PICTURE [--denoise 0.6]]`, `--generate @prompts.txt`, `--uninstall`, `--workflow FILE.json ["prompt"]`, `--status [--json]`, `--report`, `--scan`, `--update`,
`--gpu-check`, `--selftest gpu|quick|full|tune`, `--yes <number>`, `--rollback [N]`, `--version`, `--help`.
Exit codes: 0 done, 1 could not do it (the message says why and what to do), 2 wrong command line, 3 Misa is already
open for this folder, 70 a bug (send `logs/misa-debug.log`).

## Folders
| Folder | Contents |
|---|---|
| `models/` | ComfyUI's layout: `checkpoints/`, `diffusion_models/`, `text_encoders/`, `vae/`, `loras/`, `upscale_models/`, `background_removal/`, ... |
| `outputs/` | your pictures |
| `inputs/` | pictures for img2img / ControlNet workflows in the GUI |
| `workflows/` | your API-format workflows for menu 4 |
| `bin/` | ComfyUI (a git checkout), its Python environment, the pip cache (so a rebuild works mostly offline) |
| `runtime/` | the portable Python, when Misa brought its own |
| `config/` | settings, per-model profiles (Tune results), hardware scan, state |
| `data/` | ComfyUI's user folder (GUI settings), picture history, speed records |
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
- [`DEVELOPING.md`](docs/DEVELOPING.md): map of `misa.py`, rules, how to test, how to add a model family, pitfalls.
- [`NOTES-claude.md`](docs/NOTES-claude.md): decisions, what is verified and what is not, open items.
- [`WORKLOG-claude.md`](docs/WORKLOG-claude.md): what was built and how it was checked.
- [`DONE_CRITERIA.md`](DONE_CRITERIA.md) and [`BACKLOG.md`](BACKLOG.md): what 0.1 needs, and what comes next.

## Tests
    python3 tests/run_tests.py misa.py      # everything; exit 0 = pass

Standard library only. Includes whole flows with a real Misa process against a fake ComfyUI (`tests/fake/`), every menu
row, and updates against real git repositories on disk.

## Status and limits
- The 3D part is not built yet; nothing 3D has run on a real card. The first 3D check on the reference PC will be
  `./misa.sh --gpu-check` once it includes a TRELLIS.2 test.
- Verified for real (on a CPU-only Linux machine): Misa installed ComfyUI 0.47.3 and PyTorch, generated pictures through
  the real ComfyUI with a real (tiny, random-weight) SD 1.x checkpoint, the black-picture self-fix, workflows, self-test,
  Tune, the GPU check, picture to picture, upscaling, a real ComfyUI update v0.47.2 -> v0.47.3 with its speed check, a
  real rollback, and an install in a folder with spaces and non-English characters. Round-by-round proof: Aria's REVIEW_LOG.md.
- Not verified on a real graphics card or with full-size models yet: the GPU-specific planner rules, Tune's GPU candidates,
  fp8 weights, and the FLUX.2 / Z-Image / Qwen-Image / Chroma recipes are built from ComfyUI's own source and docs. Run
  `./misa.sh --gpu-check` on the reference PC first, then Tune. Details in [`docs/NOTES-claude.md`](docs/NOTES-claude.md).
