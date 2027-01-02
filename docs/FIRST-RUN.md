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
3. It asks four questions, all answered with Enter for the usual choice: install ComfyUI? download the TRELLIS.2 3D
   set (8.7 GB)? download Misa's own Blender and Godot (about 470 MB; nothing goes into the system)? run the GPU check?
4. Then it works on its own; the 3D models download while ComfyUI installs:
   - the newest ComfyUI release with git into `bin/ComfyUI` (the exact commit the release names; TRELLIS.2 needs 0.34+),
   - a Python environment for it (your system Python 3.10+ in `bin/venv`, or a portable Python in `runtime/python`
     downloaded with a SHA256 check when the system has none),
   - PyTorch for your card and driver, and ComfyUI's packages (the downloads are kept in `bin/pip-cache`),
   - Blender (official linux-x64 build, SHA256 from blender.org) into `bin/blender/<version>/` and Godot (official
     build, SHA512 from its release) into `bin/godot/<version>/`; each must start before Misa switches to it,
   - the GPU check: driver, PyTorch, the card's math, a timed render, a timed TRELLIS.2 run at 512, a Blender
     clean-up + preview render and Godot's import of the result, saved to one log file.
5. It ends in menu 1, Picture to 3D. From then on everything works offline.

## Making a character you can animate
- Best picture: standing, facing you, arms 30-45 degrees away from the body, legs a little apart (the prompt in
  `docs/PICTURE-PROMPT.md` asks for this). Arms pressed against the body cannot be separated afterwards.
- Look at `previews/<id>_rig_walk.png` and `_rig_run.png`: that is the skin in motion.
- In Godot: drag `<id>_rigged.glb` into a scene; its AnimationPlayer has `idle`, `walk` and `run` (they run on the
  spot; your script moves the character). Animations made for another humanoid work too: import them with Godot's
  humanoid bone map and add them as an AnimationLibrary.
- What it does not do: finger bones, face bones, tails, wings, animals, cloth that swings. A robe or long skirt moves
  as one piece with small steps. A weapon in the hand is part of the hand.

## Making your first asset
- **The picture:** one object, all of it in view, on a plain background, nothing cut off at the edges; a three-quarter
  view shows the most. A PNG with a transparent background is perfect (switch *3D: remove the background* off to use
  its transparency instead of BiRefNet). One figure only: a turnaround or reference sheet (front, side and back
  side by side) becomes one wide, flat model; Misa notices that and offers to use the first figure. Bigger is
  better: give the subject at least about 1000 px of height (faces and hands come from those pixels).
- **Pictures from an image AI:** give it the prompt in `docs/PICTURE-PROMPT.md` (also `./misa.sh --picture-prompt`
  or menu 9 -> P). It asks for `name_front.png`, `name_left.png`, `name_back.png`, `name_right.png` (or `name.zip`);
  `./misa.sh --make3d name.zip` (or the folder, or `name_front.png`) uses them together with Pixal3D multi-view.
- **Pixal3D (recommended for characters):** menu 5 -> Download a starter model -> *Pixal3D 3D set* (6.2 GB) and
  *Pixal3D multi-view* (5.6 GB, for turnaround sheets). With them installed Misa uses Pixal3D by itself
  (*3D: engine* = auto); `--engine3d trellis2` compares with TRELLIS.2.
- **The size:** *3D: size in metres* (default 1.0) is the longest side, or the height if *3D: size means* = height.
  A door: `--size-m 2.1`. A sword: `--size-m 1.0`. A crate: `--size-m 0.8`.
- **The triangle budget:** *3D: triangle budget* (default 20,000). Props 5,000-20,000, hero objects up to 50,000,
  characters 40,000-60,000 (`--faces 60000`).
- **What you get:** `assets/<name>_001/exports/<name>_001.glb` plus previews and `qa.json`; menu 6 sends it to your
  Godot project (`res://assets/misa/`). Godot imports it when its editor next has focus.
- **Prompt to 3D:** menu 4 or `--prompt3d "..."` makes reference pictures with a picture model first (pick one in
  menu 5 or put your own into `models/`), you choose one, then it becomes 3D.

## Getting a model
The 3D models are one starter: menu 5 -> *Download a starter model* -> *TRELLIS.2 3D set*. Misa recognises each file by
its header, not its name: TRELLIS.2 (`models/diffusion_models/`, INT8 or bf16; Pixal3D files are a different model
and are not used), its shape and texture VAEs (`models/vae/`), DINOv3 (`models/clip_vision/`) and BiRefNet
(`models/background_removal/`). If the INT8 file does not run on your card, Misa switches to the full-precision file
when it is there (starter *TRELLIS.2 full-precision weights*, 10.3 GB).

Picture models (for prompt to 3D and making pictures) come from the same menu: well-known files from Hugging Face (checked with the SHA256 Hugging Face lists; a cut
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
or download), and what a model still needs. It ends with the 3D sets: complete, or which
files are missing or unfinished. LoRAs go into `models/loras/` and are chosen under Manual Settings.

Models Misa recognises but has no quick recipe for (FLUX.3, HiDream, video models, inpainting models, ...) work in the
ComfyUI GUI (menu 2).

## Making pictures
- Menu 4 -> Make pictures: type a prompt. At the end you can add `--seed 42`, `--count 4`, `--neg "blurry, text"`.
- Command line: `./misa.sh --generate "a red fox in the snow" --count 2 --size 1024x768`.
- The first picture takes longer (ComfyUI loads the model); the next ones are faster while ComfyUI keeps running.
- Every picture is listed in `data/history.jsonl` with its prompt, seed and settings.
- In the GUI (menu 2) save a workflow with *Export (API)* into `workflows/`; menu 4 -> Run a saved workflow runs it again with a new prompt and seed.

## Tune
Menu 11 -> Tune, once per model and card (a few minutes). It makes real pictures with each layout worth trying on your
card and keeps the fastest one whose picture still matches the full-precision one. When you carry the folder to another
PC, Misa offers to tune again.

## Updates
- Menu 7. ComfyUI updates are tested by starting ComfyUI and making a picture (with your chosen model); a failure, or a
  clear slowdown against what Tune measured, puts the old ComfyUI and its packages back.
- Manual Settings -> *Automatic ComfyUI updates*: `notify` (default: a line in the menu header), `apply` (install, test,
  roll back on failure, at start), `off`.
- Misa updates itself (menu 7 -> Misa, or the daily check), also when it came as a ZIP and is carried on a USB drive:
  the first check turns the folder into a git checkout of `misa_origin` (Manual Settings -> Misa update source) at the
  published version whose `misa.py` matches yours; no file is changed, and a hand-edited `misa.py` is left alone.
  A private repository needs a read-only GitHub token once (menu 7 asks); it is kept in `config/git-credentials`
  inside the folder (file mode 600), never in your home folder. Moving the folder to another PC (another user id) is
  fine: Misa tells git to trust its own folders for each command.
  The new version must pass its own tests first; `./misa.sh --rollback` brings the previous one back.

# Changelog

## New in 0.2.0-alpha.13
- Menu 7 no longer refuses the update on a PC whose own Python has NumPy and Pillow but not SciPy.
- Setup no longer saves a helper file (`qwen_image_vae.safetensors`) as the picture model. An earlier wrong choice is corrected at the next start.

## New in 0.2.0-alpha.12
- Setup names every place it downloads from, and lets you choose: Misa downloads everything, or you do it yourself.
- Yourself: Misa writes `downloads/DOWNLOADS.html` with a link, size and checksum for each model, Blender and Godot. Put the files into `downloads/`
  and start Misa again. It checks each file, puts it in its place, and says what is missing, unfinished or damaged.
- ComfyUI and PyTorch are not single files. Let Misa get them, or run the commands shown on that page yourself; Misa finds the result.

## New in 0.2.0-alpha.11
- Setup shows every file it downloads, with its size, progress and the time left. Before, it looked stuck during big models.
- Fixed: an interrupted model that setup continued was thrown away at the end and had to be downloaded again. Now it is kept.
- The summary before you confirm counts all chosen models, the picture model too.
- Answering no to everything in setup no longer forgets an unfinished queue; menu 12 still continues it, also after an update.

## New in 0.2.0-alpha.10
- The optional face point finder (`--suggest-landmarks`) now finds small eyes under heavy brows, and no longer takes ears or a shaded nose for eyes or a
  mouth. Run it again for characters where it found nothing.
- A zip that holds one zip per character now gives a clear message: unpack it and give Misa one of them.

## New in 0.2.0-alpha.9
- New optional tools for characters made of separate pieces: change clothes and hair, fit clothes to another body, and a table of what goes
  together. Also: checks of large movements, a finer camera search, face points from the side, and frame times in Godot.
- The test kit for your PC now also compares both 3D models with three seeds, tests whether every picture is used, and measures Godot.
  See `docs/refinement.md` and `tests/pc/README.md`.

## New in 0.2.0-alpha.8
- Fixed: the optional moving eyes looked worse than your pictures. They now use the picture's own eyes. Make such previews again.
- Hair is no longer mixed up with dark clothes in the character review and the hair tools.
- New optional tools: single strands, face points for you to correct, and a record of what a file was made from.
  See `docs/refinement.md`.

## New in 0.2.0-alpha.7
- Fixed: the small relief of reconstructed characters was lit from the wrong side. For a model you already have: menu 6,
  check it again, then rig it again.
- Misa checks that each picture reaches its place before a 3D job starts, and says when two views are the same picture.
- New optional tools for faces, eyes, hair, distance models and shared clips, all on a copy: see `docs/refinement.md`.

## New in 0.1.14
- Rigged characters get a clean quad mesh where they fell back to triangles before (all three of your Sana Rill
  characters did). The head and the hands get smaller quads, and thin parts the remesher loses, such as the tips of hair
  or a collar, are put back.
- Fixed: a sleeve's or a hand's colours could show up on the cloth above it (two parts shared one place in the texture).
- An arm under a cape is no longer cut free straight through the cape. The cape stays whole and stretches with the arm.
- Rigging takes longer: two to four minutes instead of about one.
- For a model you already have: menu 6 -> *Rig a character*.

## New in 0.1.13
- Pictures now also reach small creases, such as beside the nose, where the 3D model's own marks used to stay.

## New in 0.1.12
- Menu 5 -> *Check every model file* ends with each 3D set (TRELLIS.2, Pixal3D multi-view, Pixal3D): complete, or which
  files are missing, damaged or only partly downloaded, with their sizes.
- Menu 1 takes a folder of views, as it says; before, a folder was answered with "Not found" (a .zip already worked).
- Fixed: menu 5 crashed when Pixal3D was complete but the TRELLIS.2 diffusion model was not there.

## New in 0.1.11
- Fixed: the update of Misa itself stopped with "changed by hand" when only `Misa.desktop`, the launcher, was different
  (the desktop can rewrite it). Your launcher is kept; if a new version brings a new one, yours is copied to `versions/`.

## New in 0.1.10
- With Pixal3D multi-view, your pictures are now painted onto the whole visible model, each nudged into place first.
  0.1.8 painted only small patches, which left the 3D model's own eyes and blotches on hair and clothes. If the pictures
  do not line up with the shape, only the colours are used.
- What no picture shows takes on the colours around it.
- To repair a model made with 0.1.8: menu 6 -> *Check an asset again*, then *Rig a character*.
- Fixed: one bad attempt of the quad remesher ("not enough values to unpack") threw away all the good ones.

## New in 0.1.8
- Also includes everything listed under 0.1.5 and 0.1.6 below, which were never published on their own.
- Views named front/left/back/right are used together as soon as the *Pixal3D multi-view* file is there. Before, a
  missing MoGe or single-picture Pixal3D file made Misa drop three of the four pictures. Without the multi-view file
  the menu now offers the download on the spot.
- The texture gets your pictures' colours (the 3D models return them darker and shifted). With all views and Pixal3D
  multi-view, the pictures' own detail (eyes, trim) is painted on where shape and drawing line up; elsewhere the
  model's texture stays. *Check an asset again* (menu 6) recolours an asset made before.
- Previews are 1024 px, fill the picture and no longer burn out white cloth.

## New in 0.1.7
- Fixed: the Pixal3D 3D set stopped at its second file (MoGe) with "No such file or directory", because its folder
  `models/geometry_estimation` was never created. Misa now creates it at start, and every download creates its folder.
  To finish a set that stopped: menu 5 -> Download a starter model -> Pixal3D 3D set; finished files are kept.

## New in 0.1.6
- Other programs (Fyia's Godot plugin) can run Misa: `--jsonl` gives progress at least every 5 seconds and a last line
  with the model's path or what went wrong. See `docs/ADDON.md`.
- `./misa.sh --cancel` stops a running 3D job from another window. A cancel now also ends Blender and its helpers, and
  leaves no half-made asset behind.
- Exit codes: a 3D model that failed its check ends with 4 (it was 1), and Ctrl+C with 130 (it was 0).

## New in 0.1.5
- Rigged characters can have fingers: when a hand's fingers stand apart, each gets its bones (Godot's names), and the
  hands close a little in the idle, walk and run clips.
- Arms that touch the body are cut free along the crease and move properly. The rig says so; look at the armpits in the
  previews. An arm with no visible crease still needs a picture with the arms held away.
- Robes and skirts get a clean quad mesh and swing smoothly, with no more rough hem.
- Fixed: small dark spots in the baked textures, mostly between fingers.
- For a character made before: `./misa.sh --rig ASSET`, or menu 6 -> Rig a character.

## New in 0.1.4
- Characters are rigged: next to the plain model Misa writes `exports/<id>_rigged.glb` with a clean quad mesh, a
  22-bone skeleton that uses Godot's humanoid bone names, skin weights, and looping idle, walk and run clips. The
  editable file (quads and skeleton) is `work/<id>_rigged.blend`. New characters get it by themselves; for an older
  one use menu 6 -> Rig a character, or `./misa.sh --rig ASSET`. `--no-rig`, or *3D: rig characters* = off in Manual
  Settings (advanced), skips it. Nothing new to download.
- Sending a rigged character to Godot sets up Godot's humanoid bone map, so characters can share animations.
- Fixed: the Blender clean-up could take small texture patches for loose bits and cut tiny holes into a model.
  *Check an asset again* (menu 6) repairs an asset made before.

## New in 0.1.3
- Small pictures get sharper models: when the subject is under 900 px tall, Misa first draws it 4x larger with
  Real-ESRGAN (menu 5 -> Download a starter model -> Real-ESRGAN x4 upscaler, 64 MB), then makes the 3D model.

## New in 0.1.2
- Character preset: a picture of a standing character gets more triangles (60,000), a finer surface, a height of
  1.8 m and a clean-up that keeps thin parts (fingers, straps, a sword in the hand). The menu asks; the command
  line does it by itself and says so. `--kind object` (or *3D: kind of asset* in Manual Settings) switches it off,
  `--kind character` forces it; your own triangle budget, size or size axis always win.

## New in 0.1.1 (stability fixes from an independent review)
- A model goes into your Godot project only with a passing QA result for that exact file: no `qa.json`, an unknown
  verdict, or a game file changed after its check is refused on the command line and asked about (default no) in the
  menu. Older assets: menu 6 -> Check an asset again (or `--recheck <asset>`) once.
- Godot's exit codes count: a Godot crash that printed no ERROR line now fails the import check.
- The GLB check finds references to things that do not exist (textures, images, meshes, child nodes, materials) and
  never crashes on an odd file.
- `--engine3d pixal3d` (or trellis2) is used as chosen: no switch to the other engine and no settings changed behind it.
- The GPU check tests the 3D engine you use (Pixal3D or TRELLIS.2); unknown free graphics memory is no longer read as plenty.
- View zips: one set per zip (two sets are refused with their names instead of guessed), size and file-count limits,
  no links, no two pictures with the same name.
- Misa updates itself only to a version that brings and passes its tests; the 3D model files download from the exact
  Hugging Face commit and checksum Misa was tested with.
- Fixed: menu 7 -> Update ComfyUI failing with "ResolutionImpossible" on AMD after the one-card PyTorch install.

## New in 0.1.0
- Picture to 3D (menu 1, `--make3d`): TRELLIS.2 in ComfyUI, then Misa's own Blender (clean-up, size in metres, origin
  at the base, triangle budget, previews, .blend), then Misa's own Godot checks the import; `qa.json` gives the
  verdict. Menu 6 sends an asset to your Godot project. Prompt to 3D in menu 4 (`--prompt3d`).
- Self-adjusting 3D: out of memory steps down (resolution, low-memory mode, texture size, extra maps), hipBLASLt errors
  switch it off, an INT8 file that fails switches to the full-precision one; each fix is remembered for this PC.
- First start: four questions (ComfyUI, the TRELLIS.2 set, Blender + Godot, GPU check), then unattended.
- GPU check: a timed TRELLIS.2 run at 512, a Blender clean-up + preview (with its render device) and Godot's import of
  the result.
- Misa started as a copy of Aria 1.1.0 (the engine: ComfyUI, ROCm/CUDA PyTorch, planner, Tune, tested updates).
  Aria's own changelog is in the Aria repository.
