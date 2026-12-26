# Troubleshooting

Logs: `logs/comfyui.log` (ComfyUI itself), `logs/install.log` (git and pip), `logs/misa-debug.log` (things Misa
ignored on purpose), `logs/misa-selftest-*.txt`. Menu 10 (Status) lists what is wrong and what to do; Manual Settings
-> Diagnostic report writes `logs/misa-report.txt` (paths, user and host names removed) to share.

| Symptom | Cause | Fix |
|---|---|---|
| "Only the front view is used" | the multi-view model is missing, or TRELLIS.2 is set as the 3D engine | menu 5 -> Download a starter model -> Pixal3D multi-view; or Manual Settings -> 3D engine = auto |
| "Colours left as the 3D model made them" | the picture's background is not plain, or the model's outline is too different from the picture | give pictures on a plain or transparent background, all four views |
| "ComfyUI is not installed" | first start, or `bin/` was deleted | menu 1 or 7 (Update), or say yes on the first start |
| "The 3D models are not all there" | the TRELLIS.2 set is missing a file | menu 1 offers the download; or menu 5 -> Download a starter model -> TRELLIS.2 3D set |
| The PyTorch install downloads `rocm_sdk_device_gfx1010`, `gfx942` ... (all AMD cards) | an install by Misa before this fix, or the one-card install failed and Misa fell back to the full set | works anyway; Manual Settings -> Free disk space -> "PyTorch's GPU libraries for other AMD card generations" removes the extra ~6 GB+ |
| Menu 7 -> Update ComfyUI: "ComfyUI's packages could not be installed: ResolutionImpossible" (AMD) | Misa before 2026-12-19 left PyTorch's metadata asking for every AMD card's libraries (`rocm[device-all]`) after installing only your card's; PyPI cannot provide them, and pip's error then names an unrelated package (pydantic...) | menu 7 -> 4 (update Misa itself), then menu 7 -> 1 again: Misa now points that line at your card's libraries before any pip run |
| "Not sent: <asset> has no QA result" / "its QA result is from before Misa 0.1.1" / "the game file changed after its QA check" | Misa sends only a game file whose QA passed for that exact file | menu 6 -> Check an asset again (or `./misa.sh --recheck <asset>`), then send it |
| "2 sets of views in <file>.zip (...)" | the zip or folder holds views of more than one object | one set per zip or folder, or give the `<name>_front` file of the one you want |
| "the file on Hugging Face ... checksum" mismatch on a 3D model file | Misa downloads its 3D files from the exact commit it was tested with; that file is not what Misa expects | update Misa (menu 7 -> 4); the newer version knows the newer file |
| "ComfyUI ... is too old for TRELLIS.2" | ComfyUI before 0.34 | menu 7 (Update) |
| "Adjusted for 3D on this PC: 3D: resolution ... = 1024" | the card ran out of memory | nothing: Misa stepped down and remembers it; Manual Settings changes it back (menu 10 shows every 3D fix) |
| "AMD hipBLASLt refused an operation" / `HIPBLAS_STATUS_INVALID_VALUE` | a known RDNA3 issue with hipBLASLt | Misa switches it off (`TORCH_BLAS_PREFER_HIPBLASLT=0`) and tries again; Manual Settings -> AMD hipBLASLt |
| "the INT8 TRELLIS.2 weights do not run on this card" | the INT8 (ConvRot) file needs maths this card/PyTorch lacks | download *TRELLIS.2 full-precision weights* (menu 5); Misa then uses it by itself |
| QA "pass with notes": "Blender clean-up failed" | Blender crashed or is missing libraries | `assets/<id>/work/blender.log`; menu 6 -> Install or update (or go back to the previous Blender); the export is the unscaled raw model meanwhile |
| QA "fail": "Godot could not import the model" | the GLB is broken or Godot rejects it | `qa.json` lists Godot's ERROR lines; menu 6 -> Check an asset again after an update; try another seed |
| The model is a flat card or has the background in it | the picture had a busy background, or *remove the background* is off on a picture without transparency | a plain background, whole object in view; keep *3D: remove the background* on |
| "This picture shows 3 separate figures side by side" / one wide, flat model with several figures | a turnaround or reference sheet: TRELLIS.2 makes one object from ONE view | say yes to "use only the first figure" (automatic on the command line), or crop the front view yourself |
| "Adjusted for 3D on this PC: 3D: engine = trellis2" | the INT8 Pixal3D weights do not run on this card | nothing: Misa switched to TRELLIS.2 full precision; or download Pixal3D's bf16 file by hand |
| A turnaround sheet's side view lands on the wrong side | Misa reads the side from where the feet point (toes forward); a sheet without visible feet can fool it | give the views as a sheet with feet in view, or crop the front view |
| Face or fingers blurry on a character (small picture) | the subject is small; without the upscaler Misa can only stretch it | menu 5 -> Real-ESRGAN x4 upscaler: Misa then upscales subjects under 900 px by itself |
| Face or fingers blurry on a character | TRELLIS.2's texture comes from its voxels: a face 50 px tall in the picture stays a smudge | a bigger front picture (subject 1000 px or more tall, face large), `--faces 60000`, *3D: resolution* 1536; Pixal3D (menu 5) |
| A character came out 1.8 m tall / with 60,000 triangles, or an object was treated as a character | the character preset (a standing figure is detected by its legs or a head over a neck) | `--kind object` or `--kind character`, or set *3D: kind of asset*; your own triangle budget and size always win |
| Thin parts (sword blades, chair legs) are missing | the triangle budget or resolution is too low for them | raise *3D: triangle budget*; *3D: resolution* 1536 on a 24 GB card |
| Blender previews render on the CPU on AMD | Blender's HIP needs AMD's HIP runtime on the system | optional; previews are small. Misa never installs it |
| "git is needed" | no git on the PC | install git (`sudo pacman -S git` / `sudo apt install git`) |
| "PyTorch could not be installed" | no network, or no PyTorch build for this card/Python | check the network; Manual Settings -> Python for ComfyUI = portable; see `logs/install.log` |
| "PyTorch does not see a graphics card" | driver missing, or the wrong PyTorch build (CUDA on AMD...) | install/repair the driver, then Manual Settings -> Repair engine |
| "this PyTorch build has no code for this graphics card" (AMD) | the card's gfx target is not in the installed ROCm build | Misa sets `HSA_OVERRIDE_GFX_VERSION` by itself, only for cards the build lacks (e.g. RX 6700/6600 run as gfx1030); RDNA1 and older are not supported by current ROCm builds. Do not export your own override: the GPU check warns about one |
| GPU check: "The amdgpu kernel driver is not loaded" / "/dev/kfd is missing" (AMD) | `nomodeset` or a blacklist on the kernel command line, or an old kernel | remove them, update the kernel and linux-firmware, reboot |
| GPU check: "This user may not use the card (/dev/kfd or /dev/dri/renderD*)" (AMD) | your user is not in the `render`/`video` groups | `sudo usermod -aG render,video $USER`, log out and in |
| GPU check: "does not see the card although the driver looks fine" (AMD) | kernel or linux-firmware too old for a new card (RX 9000) | update both, reboot, then Manual Settings -> Repair engine |
| "the graphics card stopped with a fault" ("Memory access fault by GPU") | on AMD usually a self-set HSA override, an old kernel/firmware, or memory running out | run `./misa.sh --gpu-check`; remove your own `HSA_OVERRIDE_GFX_VERSION`; update kernel + linux-firmware; Tune (menu 11) finds safe sizes |
| Ryzen laptop/desktop graphics (780M, 890M, 8060S) | the GPU shares system RAM | Misa counts the shared memory (BIOS carve-out + GTT) and plans like other shared-memory GPUs; a separate Radeon is always preferred |
| "the graphics card ran out of memory" | picture too big, model too big | Misa retries by itself (tiled decode, fp8 weights, low-memory mode, smaller picture) and remembers what worked; run Tune; close other programs that use the card |
| Black pictures | half-precision VAE on some cards | Misa switches to a full-precision VAE by itself; if it says that did not help, the model file or prompt is the problem |
| "Port 8188 is used by another program" | a ComfyUI you started yourself, or another app | Misa uses the next free port this time; or change Manual Settings -> Port (advanced) |
| A download was interrupted; is everything there? | Ctrl+C, a closed window or a power cut | menu 5 -> Check every model file names missing and unfinished files; choosing the same set again keeps finished files and continues the unfinished one |
| "the model file is damaged" / "cut short" | download or copy not finished | download/copy it again; menu 5 -> Check shows every file |
| "the download stopped at ... run it again to continue" | the connection broke | run the same download again: it continues from the `.part` file instead of starting over |
| "moge_2_vitl_normal_fp16.safetensors: No such file or directory" | Misa 0.1.4 and older did not create `models/geometry_estimation` | update Misa (menu 7), or run `mkdir -p models/geometry_estimation` in the Misa folder; then menu 5 -> Download a starter model -> Pixal3D 3D set (finished files are kept) |
| Download fails with HTTP 401/403 | a gated model (licence to accept on Hugging Face) | accept the licence on the model's page, make a read token, start Misa with `HF_TOKEN=<token> ./misa.sh` |
| "The internet connection failed ... the install continues where it stopped" | the connection (or a proxy) broke during the first install | run `./misa.sh` again when online; ComfyUI is not downloaded again (`bin/.install-incomplete` marks the unfinished install) |
| Rig note: "the ... arm is not separate from the body" | the arm touches the body in the model and there is no crease to cut along | use a picture with the arms 30-45 degrees away from the body and make the model again |
| Rig note: "the ... arm lay against the body; it was cut free" | the arm and the body were one piece in the model | nothing, if the armpits look right in `previews/*_rig_walk.png`; else a picture with the arms held away |
| Rig note: "a cape or a sleeve lies over the ... arm and the body" | the arm and the body are one piece under cloth; a cut would slice the cloth | nothing, if the arm looks right in `previews/*_rig_walk.png`; else a picture without the cape, or with the arms held away |
| A rigged character has no finger bones | a fist, a mitten, fused fingers, or a hand that holds something | a picture with open hands and the fingers apart |
| Rig note: "no clean quad mesh for this model" | too many thin or nested parts were lost in all 6 attempts and could not be put back | the original triangles are rigged instead and work the same in Godot; try `--rig ASSET` once more, results vary |
| Rig note: "the legs are hidden" / "the neck is hidden" | a robe, long hair or a hood covers them | the bones are placed by normal proportions; check the rig previews, adjust in `work/<id>_rigged.blend` if needed |
| "the model is hollow or has large holes" | the generated surface is not closed | make the model again (another seed), then rig it |
| "the disk is full" | a download or copy ran out of space | the unfinished file is removed at once; free space (Manual Settings -> Free disk space) and try again |
| "Misa ... hit an unexpected error (a bug)" (exit code 70) | a bug in Misa | send the text above it and `logs/misa-debug.log`; if it started right after an Misa update, `./misa.sh --rollback` |
| "not enough free disk space for the engine" | a first install needs ~12 GB (NVIDIA) / ~25 GB (AMD ROCm) | free space or move the Misa folder to a bigger drive |
| "also needs ... text encoder" | a diffusion-only model without its companions | put the listed files into `models/text_encoders/` and `models/vae/` (menu 5 can download the usual ones) |
| "ComfyUI does not understand one of its start options" | an old ComfyUI, or Extra ComfyUI options | Misa leaves the unknown option out and retries; update ComfyUI (menu 7) |
| "a Python package ComfyUI needs is missing" | an update or a custom node needs a package | Misa repairs once by itself; else Manual Settings -> Repair engine, or switch the custom node off (menu 6) |
| "a program could not be started (noexec ...)" | the drive is mounted `noexec`, or permissions | remount without `noexec`, or move the folder |
| Engine stopped working after moving the folder to another PC | the Python environment was made for the other system | Misa notices at start and offers Repair (the pip cache makes it quick) |
| "cannot reach Misa's origin ... needs a sign-in" | the Misa repository is private and this folder has no sign-in | menu 7 -> Misa itself: enter your GitHub user name and a read-only fine-grained token (Contents: read); or make the repository public |
| "Misa's own files were changed by hand here" with only `Misa.desktop` (0.1.10 and older) | the desktop rewrote the launcher | in the Misa folder: `cp Misa.desktop Misa.desktop.bak; git checkout -- Misa.desktop`, then update again |
| "this misa.py is not one of the published versions" | a ZIP copy whose misa.py was edited by hand | Misa leaves it alone; download a fresh ZIP, or undo the edit |
| An update made things worse | | it should have been rolled back automatically; if not, `cd bin/ComfyUI && git checkout <old tag>` then Repair engine; for Misa itself `./misa.sh --rollback` |
| "Misa is already open for this folder" | another Misa window or a running job | close it; `--status` and `--report` work alongside |
