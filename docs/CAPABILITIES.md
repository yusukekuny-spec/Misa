# Misa: capabilities and technical details

Misa 0.1.14 as of 2026-12-26. Misa is a portable, offline-first local AI that turns pictures,
view sets or prompts into game-ready 3D models (GLB) for Godot. It runs on your own graphics card.

## At a glance
| Area | What Misa does |
| --- | --- |
| Input | One picture, a turnaround sheet, `name_front/_left/_back/_right.png` files (loose, in a folder or a zip), or a text prompt |
| 3D engines | **Pixal3D** (pixel-aligned, default when installed), **Pixal3D multi-view** (2-4 views), **TRELLIS.2** (fallback/alternative), all native in ComfyUI |
| Clean-up | Portable **Blender 5.3.1**: one object, loose bits removed, triangle budget, real size in metres, origin at the bottom, Y-up, previews, `.blend` |
| Check | Portable **Godot 4.8** headless import check, plus Misa's own GLB reader, gives a QA verdict |
| Output | `assets/<name>_NNN/exports/<name>_NNN.glb` (PBR: base colour, metal/roughness, normal map, AO), optionally copied into your Godot project |
| Platform | Linux first, AMD Radeon with ROCm (reference: RX 7900 XTX 24 GB); NVIDIA and CPU-only second |
| Design | One file (`misa.py`, about 8,600 lines), Python standard library only, a numbered menu, the same CLI style as Airi/Nana/Aria |
| Self-contained | ComfyUI, its Python, PyTorch, Blender, Godot, models and assets all live in the Misa folder; nothing is installed system-wide |

## The pipeline (picture to Godot)
1. **Input check.**
   - A sheet with several figures side by side is detected: border colour or transparency gives the background, filled columns give the figures, small gaps merge, specks are ignored.
   - Each figure's facing is read from its feet (toes point forward), so side views become *left* or *right*.
   - With Pixal3D multi-view, the figures are used together as views. Otherwise only the first figure (the front) is used.
   - View files named `name_front/_left/_back/_right` are read from a folder, a zip (unpacked safely into `inputs/`), or the `_front` file's siblings.
2. **Background removal and crop.** BiRefNet, or the picture's own transparency, then a square 1024 px crop with a 1.1 margin (ComfyUI template values).
3. **3D generation in ComfyUI** (native nodes, no custom nodes, no CUDA-only extensions):
   - *Pixal3D:* MoGe v2 estimates the camera's field of view, and Pixal3DConditioning projects each picture pixel into 3D, so the front matches the picture.
   - *Pixal3D multi-view:* front/left/back/right views at 90 degrees apart (fov 20), one cut-out per view. Needs only its own file and the TRELLIS.2 set, not MoGe or the single-picture model.
   - *TRELLIS.2:* DINOv3 conditioning.
   - All of them run sparse structure, then shape, then upsample (at resolution 1024 and up), then PBR texture. The sampler settings are the template's.
4. **Mesh processing in ComfyUI.** Remesh (768 at 1024+, 512 at 512), decimate to the triangle budget, smooth normals, UV unwrap, then bake base colour, metallic and roughness from the voxels, plus a normal map and ambient occlusion from the dense mesh.
5. **Blender clean-up** (portable Blender, background mode):
   - Joins into one object and removes floaters.
   - Enforces the triangle budget.
   - Matches the texture to the pictures: one colour curve for the whole texture and, with Pixal3D multi-view, the
     pictures' own pixels on everything they see well, when shape and drawing line up. The shape is not changed. Needs a plain or transparent
     background. *3D: colours from the picture* (advanced) switches it off.
   - Scales to the size in metres (longest side or height), puts the origin at the bottom centre, Y-up for Godot.
   - Renders 4 previews (front, right, back, three-quarter) in true colours (Standard view) and saves a `.blend`.
   - Falls back to a CPU render if the GPU render fails. If Blender crashes after exporting, the export is kept.
6. **Godot import check** (portable Godot, headless, scratch project). Godot imports the GLB the way a game does and reports meshes, surfaces, triangles, textures, size and base height.
7. **QA** (`qa.json`):
   - **fail:** a broken raw or exported GLB, or Godot import errors.
   - **pass with notes:** over budget, wrong size, base not at 0, missing texture, oversized textures, Blender problems.
   - **pass:** none of the above.
   - A failed asset is never sent to Godot.
8. **Rig (standing characters, since 0.1.4).** A second Blender step, on the CPU, no new downloads:
   - *Quad mesh:* Blender's QuadriFlow on a copy with bigger hands and a bigger head (fingers, face and hair need finer
     quads), up to 6 attempts side by side. Each is measured against the model; what the best one lost (tips of hair, a
     collar, a finger) is put back from another attempt or from the model itself. If too much is still lost, the original
     triangles are rigged and Misa says so. New UVs without overlaps; colour, normal and
     occlusion/roughness/metallic maps are baked over. (A GLB holds triangles only, so the quads are in the `.blend`.)
   - *Skeleton:* the joints are found from the body's shape (neck, crotch, how far the arms reach), 22 bones with
     Godot's SkeletonProfileHumanoid names, plus 15 per hand when the fingers stand apart (12 with four fingers). A held
     weapon moves with the hand. An arm that touches the body is cut free along the crease, and Misa says so. Where a cape
     hangs over both, nothing is cut.
   - *Skin:* Blender's heat weights, kept from leaking between limbs that only hang next to each other, 4 per vertex.
     A robe or skirt swings as one piece over both legs, with smaller steps.
   - *Clips:* idle, walk and run, looping, in place; hands close a little, and more when running. Previews of each pose.
   - *Check:* Godot must see every required bone, the skin and all clips. The result is in `rig.json`; the plain model
     and its QA are never touched.
9. **Godot hand-off.** The GLB is copied to `res://assets/misa/<id>.glb` in your project (a passed rig goes as `<id>_rigged.glb`, with Godot's humanoid bone map set up). A different file is never overwritten without asking.

Each asset folder:
```
assets/<name>_001/
  spec.json      what was asked: source, views used, engine, seed, size, budget, models, timing, peak memory
  reference/     the original picture plus every view actually used (used-front-..., used-right-...)
  raw/           the untouched ComfyUI GLB
  work/          .blend, Blender report and log
  previews/      4 PNG renders
  exports/       <name>_001.glb  <- the game file (characters: also <name>_001_rigged.glb)
  rig.json       characters: the rig's verdict, bones, clips, notes
  qa.json        verdict, fails, warnings, triangles, size, textures, what Godot saw
```

## Self-adjusting (remembered per PC)
| Problem | What Misa does, cheapest loss first |
| --- | --- |
| Out of graphics memory (3D) | Resolution 1536 to 1024, then ComfyUI low-memory mode, then resolution 512, then 1024 px textures, then no normal/AO bake |
| AMD hipBLASLt error (RDNA3) | Sets `TORCH_BLAS_PREFER_HIPBLASLT=0` |
| INT8 weights not supported | TRELLIS.2 INT8 switches to TRELLIS.2 bf16. Pixal3D INT8 switches to TRELLIS.2 bf16 with *3D: engine* = trellis2 |
| Turnaround sheet given | Uses the views together (Pixal3D multi-view) or the front figure, and says so |
| Out of memory (pictures) | Tiled decode, then fp8 weights, then low-memory mode, then a smaller picture |
| Black picture | Full-precision VAE; undone if it doesn't help |

Every automatic change is printed, saved, listed in Status (menu 10) and can be undone in Manual Settings.

## Automatic 3D settings
- **Resolution:** 1536 with 20 GB or more free (template value, 24 GB cards); 1024 from 14 GB; otherwise 512. The CPU always gets 512.
- **Textures:** 2048 px (1024 below 10 GB or on the CPU), PBR plus normal and AO maps.
- **Triangle budget:** 20,000 by default. Props take 5,000-20,000, hero objects up to 50,000, characters 40,000-60,000 (`--faces`).
- **Engine:** auto picks Pixal3D when its files are present, otherwise TRELLIS.2. `--engine3d` overrides it.
- **Character preset (0.1.2):** a standing figure (legs, or a head over a neck; taller than wide) gets 60,000
  triangles, a 1024 remesh (at resolution 1024 and up), 1.8 m by height and a gentler clean-up that keeps thin
  parts. Only values still at their defaults change; the menu asks first; `--kind character|object` or the
  *3D: kind of asset* setting decides instead of the look. Recorded per asset in `spec.json` (`kind`).
- **Small subjects upscaled (0.1.3):** when the subject is under 900 px tall in a picture of at most 1100 px and the
  Real-ESRGAN upscaler is installed (menu 5, 64 MB), the 3D graph runs it 4x before the cut-out and the 1024 px crop,
  so the model sees drawn detail instead of a stretched blur. Not for view sets or pictures without background
  removal. Recorded as `generate.upscaled_with`.

## Models
| Set (menu 5) | Files | Size |
| --- | --- | --- |
| TRELLIS.2 3D set | TRELLIS.2 INT8, shape VAE, texture VAE, DINOv3 (NAF), BiRefNet | 8.7 GB |
| Pixal3D 3D set | Pixal3D INT8, MoGe v2 (reuses the VAEs and DINOv3 above) | 6.2 GB |
| Pixal3D multi-view | Pixal3D multi-view INT8 | 5.6 GB |
| TRELLIS.2 full precision | bf16 weights, for cards where INT8 fails | 10.3 GB |
| Picture models | SD 1.5, SDXL, Z-Image Turbo, FLUX.2 klein, FLUX.1 schnell, Qwen-Image, Qwen-Image-Edit 2511 (+ Lightning, Multiple Angles LoRAs), Real-ESRGAN x4, BiRefNet v2 | varies |

- Models are recognised from their safetensors header only (the weights are never read), and file names don't matter. The 3D roles are TRELLIS.2, Pixal3D, Pixal3D multi-view, shape VAE, texture VAE, DINOv3, MoGe and BiRefNet.
- Picture families: SD 1.x/2.x, SDXL, SD 3.x, FLUX.1 dev/schnell, FLUX.2, Chroma, Z-Image, Lumina 2, Qwen-Image.
- Downloads come from Hugging Face over https, are checked against the SHA256 in Hugging Face's own file list, and are asked for first.

## Menu
| # | Item |
| --- | --- |
| 1 | Picture to 3D (a picture, sheet, `_front.png`, folder or zip) |
| 2 | ComfyUI GUI (its node editor, templates included) |
| 3 | Server (ComfyUI API in the background, `http://127.0.0.1:8188`) |
| 4 | Pictures: prompt to 3D, make pictures, run saved workflows |
| 5 | Models: pick, check, download |
| 6 | Godot and Blender: send, choose project, open in Godot, check an asset again, install/update tools |
| 7 | Update: ComfyUI (tested, rolled back on failure), PyTorch, custom nodes, Misa |
| 8 | Manual Settings (every option, custom nodes) |
| 9 | Help, then P = the prompt for image AIs |
| 10 | Status and health |
| 11 | Test: GPU check, self-tests, Tune |

## Command line
```
./misa.sh --make3d PICTURE|SHEET|NAME.zip|FOLDER|NAME_front.png [--name NAME] [--seed N]
          [--res 512|1024|1536|2048] [--faces N] [--texture-size 512|1024|2048|4096] [--no-texture]
          [--size-m METRES] [--engine3d pixal3d|trellis2] [--kind auto|character|object] [--send] [--godot-project PATH]
./misa.sh --prompt3d "a wooden treasure chest" [--count N] [...]   prompt -> pictures -> you pick -> 3D
./misa.sh --send [ASSET] [--godot-project PATH]   ./misa.sh --recheck ASSET   ./misa.sh --install-tools
./misa.sh --picture-prompt     the prompt for image AIs (also docs/PICTURE-PROMPT.md)
./misa.sh --generate "prompt" [--seed N] [--count N] [--steps N] [--size WxH] [--neg "..."] [--model FILE]
./misa.sh --generate "prompt" --init picture.png [--denoise 0.6]     ./misa.sh --workflow FILE.json ["prompt"]
./misa.sh --gpu-check   --status [--json]   --report   --scan   --update   --selftest gpu|quick|full|tune
./misa.sh --uninstall   --rollback [N]   --yes <number>   --version   --help
```
`--make3d` prints the GLB's path and exits 0 unless QA failed.

## Settings for 3D (Manual Settings)
| Setting | Values | Default |
| --- | --- | --- |
| 3D: resolution | auto, 512, 1024, 1536, 2048 | auto |
| 3D: triangle budget | 500-2,000,000 | 20,000 |
| 3D: textures | on/off | on |
| 3D: texture size | auto, 512-4096 | auto |
| 3D: normal + AO maps | on/off | on |
| 3D: size in metres | 0.01-1000 | 1.0 |
| 3D: size means | longest, height | longest |
| 3D: remove the background | on/off | on |
| 3D: preview pictures | on/off | on |
| 3D: engine (advanced) | auto, pixal3d, trellis2 | auto |
| 3D: TRELLIS.2 file (advanced) | a file under models/ | INT8 |
| Godot project / folder inside it | path / `assets/misa` | none |
| Blender / Godot program (advanced) | auto (portable) or a path | auto |
| AMD hipBLASLt (advanced) | auto, off | auto |

## The engine underneath (from Aria 1.1.0)
- **Installer:** a ComfyUI release tag (git), Python (the system's or a portable one with SHA256), PyTorch for the card (ROCm, CUDA, XPU, MPS, CPU) and ComfyUI's packages, all inside `bin/`.
- **ROCm:** PyTorch 2.15 for ROCm 10 with only your card's GPU libraries (for example gfx1100, 217 MB instead of 6.2 GB for every card). Extra card libraries from older installs can be removed under Free disk space.
- **Planner:** reads CPU, RAM and the card, then plans the memory mode, fp8, picture size, steps, guidance, sampler and tiled decode. It plans again when the folder moves to another PC.
- **Tune:** measures real layouts on your card and keeps the fastest one whose picture still matches full precision.
- **Updates:** a Misa folder that came as a ZIP (for example on a USB drive) becomes updatable on its first check. A new ComfyUI is tested by making a picture and rolled back exactly on failure or slowdown. A new Misa must compile, start and pass its tests before it replaces the old one. `--rollback` works even when `misa.py` is broken.
- **Offline:** ComfyUI runs with `--offline`, telemetry is off, and the network is only used when you ask.
- **GPU check:** card, driver, ROCm/CUDA, PyTorch, real usable memory, fp16/bf16 speed, a timed 3D run (Pixal3D or TRELLIS.2), Blender's render device and Godot's import of the result, all in one log file with private paths removed.

## Picture advice (built in)
- One object, all of it in view, plain background, front or three-quarter view. The subject should be about 1000 px tall or more.
- For image AIs, use the prompt in `docs/PICTURE-PROMPT.md`. It covers characters, monsters, props, weapons, vehicles and buildings, and its naming lets Misa pick up the views automatically.

## Verification status
- **Tested here** (CPU-only Linux):
  - 275 automated tests pass, including real Misa processes against a fake ComfyUI, Blender and Godot.
  - The real ComfyUI 0.49.3 accepts all 22 3D graph variants (16 TRELLIS.2, 6 Pixal3D).
  - The real mesh chain, Blender 5.3.1 and Godot 4.8 gave a QA pass.
  - A real one-card ROCm install worked.
  - The sheet splitter found front, right and back on your real turnaround sheet.
- **On your PC** (RX 7900 XTX, GPU check 2026-12-18): PASS. TRELLIS.2 INT8 at 512 took 42.6 s with an 8.7 GB peak, and a 1536 run took about 60 s.
- **Not verified yet:** Pixal3D's quality and speed on a real card. Your next GPU check or run will show it.

## Known limits
- One object per model. Rigging is for standing two-legged characters only: no face or tail bones, no animals. A fist, a mitten or a hand that holds something gets no finger bones. An arm can't be cut free when there is no visible crease (sunk into the body, crossed, or a hand on the hip). Faces and fingers are limited by the input's pixels and the voxel texture.
- A side view in a sheet is detected from the feet, so a sheet without visible feet can put the side on the wrong side.
- Pixal3D and Pixal3D multi-view use INT8 weights. If your card can't run them, Misa falls back to TRELLIS.2 full precision.
- Windows and macOS are not supported yet.

## Next (backlog)
1. Face paint-back in Blender using Pixal3D's exact camera (prototyped on TRELLIS.2 output).
2. A character preset: 60,000 triangles, finer remesh, size = height, upscaling small pictures.
3. UltraTex (FLUX.2 Klein 9B) as an optional 2K texture repaint for a finished asset.
4. Tune for 3D, a benchmark set, then Hunyuan3D 2.1, LODs and collision shapes, and an AI tool layer (MCP or Claude/OpenAI).
