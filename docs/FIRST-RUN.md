# Misa: first start

## Before you start
- Linux with Python 3 and `git` (CachyOS/Arch: `sudo pacman -S python git`; Debian/Ubuntu: `sudo apt install python3 python3-venv git`).
- A graphics driver for your card. AMD: the normal amdgpu kernel driver is enough (PyTorch ROCm brings the ROCm
  libraries itself; no ROCm install needed), and your user must be in the `render` and `video` groups
  (`sudo usermod -aG render,video $USER`, then log out and in; the GPU check tells you if this is missing).
  NVIDIA: the NVIDIA driver (580 or newer for the newest PyTorch). No card works too, but pictures take minutes on the CPU.
- Free disk space for ComfyUI + PyTorch: about 25 GB with AMD (ROCm is large), 12 GB with NVIDIA, 4 GB CPU-only,
  plus your models (2 to 30 GB each). Misa checks this before it starts.
- The folder must not be on a drive mounted `noexec` (programs cannot start there).

## First start
1. `./misa.sh` (or double-click the icon after `bash setup-launcher.sh`).
2. Misa shows what it found (CPU, RAM, graphics card) and which PyTorch build fits (CUDA, ROCm, XPU, MPS or CPU).
3. It asks three questions, all answered with Enter for the usual choice: install ComfyUI? download the starter model
   that fits this card (Z-Image Turbo from 12 GB, FLUX.2 klein 4B from 8 GB, otherwise SD 1.5)? run the GPU check?
4. Then it works on its own; the model downloads while ComfyUI installs:
   - the newest ComfyUI release with git into `bin/ComfyUI` (the exact commit the release names),
   - a Python environment for it (your system Python 3.10+ in `bin/venv`, or a portable Python in `runtime/python`
     downloaded with a SHA256 check when the system has none),
   - PyTorch for your card and driver, and ComfyUI's packages (the downloads are kept in `bin/pip-cache`),
   - the GPU check: driver, PyTorch, the card's math and a timed render, saved to one log file.
5. It ends at the prompt of menu 1: type what you want to see. From then on everything works offline.

## Getting a model
Menu 5 -> *Download a starter model* offers well-known files from Hugging Face (checked with the SHA256 Hugging Face lists; a cut
download continues where it stopped when you start it again; gated models need `HF_TOKEN`, see TROUBLESHOOTING):

| Model | Size | Card |
|---|---|---|
| Stable Diffusion 1.5 | 2 GB | 4 GB+ |
| Stable Diffusion XL base | 7 GB | 8 GB+ |
| Z-Image Turbo (+ text encoder + VAE) | about 20 GB | 12 GB+ |
| FLUX.2 [klein] 4B (+ text encoder + VAE; 4 steps) | about 16 GB | 8 GB+ |
| FLUX.1 schnell fp8 (all-in-one) | 17 GB | 12 GB+ |
| Qwen-Image fp8 (+ text encoder + VAE) | about 29 GB | 24 GB |

Or copy your own `.safetensors` files:
- **Full checkpoints** (model + text encoder + VAE in one file: most SD 1.x, SDXL and SD 3.x files, Comfy's FLUX fp8
  all-in-one files) go into `models/checkpoints/`.
- **Diffusion-only files** (most FLUX, Chroma, Z-Image, Qwen-Image downloads) go into `models/diffusion_models/`, and they
  need their companions. Misa finds them by what the files ARE (it reads their headers), so names do not matter:

| Model type | Text encoder(s) in `models/text_encoders/` | VAE in `models/vae/` |
|---|---|---|
| FLUX.1 dev / schnell | CLIP-L + T5-XXL (fp16 or fp8) | FLUX `ae.safetensors` |
| Chroma | T5-XXL | FLUX `ae.safetensors` |
| SD 3.x (diffusion-only) | CLIP-L + CLIP-G + T5-XXL | 16-channel SD3 VAE |
| Z-Image | Qwen3-4B | FLUX `ae.safetensors` |
| Lumina Image 2.0 | Gemma-2-2B | FLUX `ae.safetensors` |
| Qwen-Image | Qwen2.5-VL-7B | Qwen-Image VAE |
| FLUX.2 | Mistral 3 (dev) or Qwen3-4B/8B (klein) | FLUX.2 VAE |

Menu 5 -> *Check every model file* tells you what each file is, whether it is damaged or cut short (an unfinished copy
or download), and what a model still needs. LoRAs go into `models/loras/` and are chosen under Manual Settings.

Models Misa recognises but has no quick recipe for (FLUX.3, HiDream, video models, inpainting models, ...) work in the
ComfyUI GUI (menu 2).

## Making pictures
- Menu 1: type a prompt. At the end you can add `--seed 42`, `--count 4`, `--neg "blurry, text"`.
- Command line: `./misa.sh --generate "a red fox in the snow" --count 2 --size 1024x768`.
- The first picture takes longer (ComfyUI loads the model); the next ones are faster while ComfyUI keeps running.
- Every picture is listed in `data/history.jsonl` with its prompt, seed and settings.
- In the GUI (menu 2) save a workflow with *Export (API)* into `workflows/`; menu 4 runs it again with a new prompt and seed.

## Tune
Menu 11 -> Tune, once per model and card (a few minutes). It makes real pictures with each layout worth trying on your
card and keeps the fastest one whose picture still matches the full-precision one. When you carry the folder to another
PC, Misa offers to tune again.

## Updates
- Menu 7. ComfyUI updates are tested by starting ComfyUI and making a picture (with your chosen model); a failure, or a
  clear slowdown against what Tune measured, puts the old ComfyUI and its packages back.
- Manual Settings -> *Automatic ComfyUI updates*: `notify` (default: a line in the menu header), `apply` (install, test,
  roll back on failure, at start), `off`.
- Misa updates itself when its folder is a git clone (for example `git clone` of the Misa repository): menu 7 -> Misa.
  The new version must pass its own tests first; `./misa.sh --rollback` brings the previous one back.

# Changelog

## New in 0.1.0
- Misa starts as a copy of Aria 1.1.0 (the picture engine: ComfyUI, ROCm/CUDA PyTorch, planner, Tune, tested updates).
  Everything above describes that engine and works today. The 3D part (picture to 3D with TRELLIS.2, Blender cleanup,
  export to Godot) is being built; see `DONE_CRITERIA.md`. Aria's own changelog is in the Aria repository.
