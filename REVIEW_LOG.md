# Review log

Each round: the top issues found by a hostile review ("what breaks on a real user's machine that tests miss"), the
fixes, and the proof. Rounds before Misa 0.1 belong to Aria and are in its repository.

## Round 1 (2026-12-19, Misa 0.1.0, the 3D layer)
Method: read every 3D function against ComfyUI 0.49.3's source and its own TRELLIS.2 template, then ran the real
programs (ComfyUI, Blender 5.3.1, Godot 4.8) here.
1. **Transparent pictures were inverted.** With *remove the background* off, the graph fed LoadImage's mask to
   ImageCropToMask; that mask is `1 - alpha` (nodes.py), so the object would have been cut away. Fix: `InvertMask`
   (node 41). Proof: `test_no_background_removal_uses_the_pictures_alpha`; real validator accepts the `-alpha` variants.
2. **Crop margin differed from the template** (pad 1.0 instead of 1.1): objects could touch the crop edge. Fixed.
3. **24 GB cards started at 1024** although the template uses 1536. Auto is now 1536 with 20 GB+ free, 1024 from
   14 GB, else 512; the memory ladder steps 1536 -> 1024 -> 512 and remembers. Proof: `test_plan_follows_the_card...`,
   `test_memory_ladder_remembered` (real Misa process, fake ComfyUI that runs out of memory above 512).
4. **3D self-fixes were saved into the picture model's profile** and announced as "for this model" with internal key
   names. Now `remember_fix(scope="3d")`: per PC (state `fixes_3d`), plain labels, listed in Status.
5. **Menu 1 asked for a picture before saying the models were missing**, and did not offer the engine install or the
   download. Now: engine offer, then the TRELLIS.2 set offer, then the picture. Proof: `test_menus` row.
6. **A Blender crash while rendering lost the finished export** (no report). The script now saves its report right
   after the export; `run_blender` keeps a finished export when Blender dies later, and a GPU that cannot render is
   retried on the CPU. Proof: `test_finish_blender_crash_after_export_keeps_the_clean_model`; real Blender run: pass.
7. **Uninstall and Free disk space did not know Blender/Godot**: labels, `data/tool-home`, the scratch Godot project,
   previous tool copies, unfinished tool downloads and stray `outputs/misa-3d` are now listed; assets are never touched.
8. **`--send -y` took `-y` as the asset name.** Flag values are now anything that is not itself a known flag.
   Proof: `test_cli_parsing`.
9. **ComfyUI's validator does not check V3 combo values** (a bogus `placement_mode` passes), so graph validation alone
   proves less than it seems. Added `tests/real/run_postprocess.py`, which executes Misa's exact mesh chain in the real
   ComfyUI and hands the GLB to the real Blender and Godot.
Proof of the whole round: `python3 tests/run_tests.py misa.py` all pass; `validate_graphs.py` bad 0 (16 3D variants);
`run_postprocess.py` QA PASS (6,000 triangles, 1.2 m, base at 0, Godot sees albedo/normal/ORM/AO); `install_tool`
downloaded, verified and started Blender 5.3.1 and Godot 4.8 from the official servers.

## Round 2 (2026-12-19, Misa 0.1.0)
1. **The GPU check never tried Godot on a real TRELLIS.2 result**: it only printed Godot's version. The owner's one
   check now runs the whole chain: TRELLIS.2 at 512 -> Blender clean-up + a preview (render device) -> Godot import
   of Blender's output. Proof: `test_gpu_check_3d_part` (fake ComfyUI, fake tools, cpu=False path, which had no test
   before); the Blender job of the check (no .blend, one view) ran with the real Blender 5.3.1 and its GLB passed the
   real Godot 4.8 check.
2. **The fake Blender wrote a .blend even when the job asked for none** (hid that the check job uses `"blend": ""`).
   Fixed in the fake; the real script already skipped it.
Proof: `python3 tests/run_tests.py misa.py` all pass (222).

## Round 3 (2026-12-19, owner's first real install: "why all ROCm drivers, not just gfx1100?")
1. **PyTorch 2.15's ROCm 10 `torch` requires `rocm[device-all,libraries]`**: pip downloaded the GPU libraries of all
   25 AMD targets (6,163 MB of `rocm-sdk-device-*` wheels, measured from AMD's server) while a 7900 XTX needs
   `rocm-sdk-device-gfx1100` (217 MB). The `rocm` package has per-target extras (its setup.py: `rocm[device-gfx942]`
   etc.). Fix: `install_torch_one_card` installs torch/torchvision/torchaudio with `--no-deps`, reads their own
   dependency list from the installed metadata, swaps `device-all` for `device-<card gfx>`, installs that; any
   failure falls back to the old full install. Proof: real run here (Python 3.12 venv): torch 2.15.0+rocm10.0 with
   only `rocm-sdk-device-gfx1100`, `pip check` clean, `import torch` works; unit tests `RocmOneCard` (one-card path,
   both fallbacks, CUDA/no-gfx/nightly untouched).
2. **Installs that already have all targets** (like the owner's) get a Free disk space item that removes the other
   generations' files, listed from each package's RECORD, never outside site-packages, never a file the card's own
   package lists, and only when the card's own package is installed. Proof: real venv with gfx1100 + gfx1010: the
   item listed gfx1010 only (68 MB), removal left torch importing and the gfx1100 files in place; unit test with
   three fake targets.
Proof: `python3 tests/run_tests.py misa.py` all pass (226).

## Round 4 (2026-12-19, owner's first real models: "the quality is pretty bad")
1. **A turnaround sheet became one wide, flat model** (owner's sana_001.glb: three figures side by side, 1.0 x 0.51 x
   0.14 m, a third of the detail each). Misa now checks the picture with the engine's Pillow before TRELLIS.2
   (`FIGURES_SCRIPT`, `split_figures`, `one_figure`): background from the border (colour or transparency), filled
   columns, gaps under 1.5 % merged, specks under 6 % dropped. Two or more figures: it says so and uses the first
   figure (asked in the menu, automatic on the command line). The asset keeps the original's name, `reference/` holds
   the original and `used-<crop>`, `spec.source` says "first figure of several". Proof: on the owner's real
   turnaround PNG with the real engine Python: 3 figures `[258,524] [693,808] [1011,1277]`, the crop is the front
   view alone and itself counts 1 figure; tests `Figures` (sheet of 3 + crop, transparent sheet, small gaps are one
   figure, specks ignored, menu yes/no and no-check fallbacks) and `test_turnaround_sheet_uses_the_first_figure`
   (a real Misa process: original name, both references, spec source; a single figure is left alone).
2. **The previews washed the colours out** (owner's sana_test_2_001.glb: navy hair rendered pale grey-blue, teal
   trousers light, beige shirt white, while the GLB's own base colour texture is right). Blender's default AgX view
   plus strong lights. Previews now use the Standard view and about 40 % of the light. Proof: the owner's GLB
   rendered with the real Blender 5.3.1 before and after, compared with the reference picture: hair, shirt and
   trousers now match it.
Proof of the round: `python3 tests/run_tests.py misa.py` all pass (232); `run_postprocess.py` with the real Blender and Godot: no errors, Godot sees albedo/normal/ORM/AO, 6,000 triangles.

## Round 5 (2026-12-19, owner: "try your best, deep dive for options")
Research (papers, community reports, the ComfyUI source) in the owner's doc "Misa: better faces and detail". The
largest gain was a switch Misa had left out: **Pixal3D** (SIGGRAPH 2026, MIT), native in ComfyUI 0.49.3 and the other
branch of the template Misa already copies. It projects picture pixels into 3D, so the front matches the picture.
1. **Pixal3D engine.** Roles `pixal3d`, `pixal3d_mv` (file name says multi-view; same layout) and `moge`
   (geometry_estimation, `backbone.` keys); `engine_3d` auto = Pixal3D when its files are there; `--engine3d`;
   graph = the template's Pixal3D branch (MoGe on the cropped picture -> horizontal FOV in degrees ->
   Pixal3DConditioning; the Pixal3D UNet for shape and texture). Starter sets `pixal3d` (6.2 GB) and `pixal3d_mv`
   (5.6 GB); sizes and SHA256 read from Hugging Face's file list (VAEs and the NAF DINOv3 are the TRELLIS.2 set's own
   files: same SHA256). Offered once in menu 1, default no. INT8 Pixal3D failing -> TRELLIS.2 full precision,
   remembered. Proof: real ComfyUI accepts 6 Pixal3D graphs (512/1536/1024 without background removal, single and
   multi-view), bad 0; tests `test_pixal3d_roles_and_auto_engine`, `test_pixal3d_set_by_hand_without_files_names_them`,
   `test_pixal3d_graph_follows_the_template`, `test_pixal3d_int8_failing_goes_to_trellis2_full_precision`.
2. **Turnaround sheets feed Pixal3D multi-view** instead of losing two views. The figure script now crops every
   figure and reads each one's facing from its feet (toes forward: feet middle vs shins middle, 6 % of its width);
   `sheet_views` maps side views to left/right (facing image-right = the right view, from the node's orbit rig:
   azimuth 270, camera right = -Y) and the others to front, then back. Proof: the owner's real sheet ->
   front = figure 1, right = figure 2, back = figure 3; `test_side_views_are_found_by_their_feet` (4-view sheet),
   `test_turnaround_sheet_with_pixal3d_multiview` (real Misa process: 3 views wired, spec engine, references kept).
3. **Face paint-back prototype** (Blender, on the owner's sana_test_2): works where geometry lines up, ghosting where
   TRELLIS.2's head is 11 % off. Not shipped; planned for Pixal3D (exact camera). See BACKLOG.
Proof of the round: `python3 tests/run_tests.py misa.py` all pass (238); `validate_graphs.py` bad 0 (22 3D graphs).

## Round 6 (2026-12-19, owner: a prompt for the image AI with a delivery convention, kept in Misa's help)
1. **Views delivered as files**: `view_set` reads `<name>_front/_left/_back/_right.png|jpg|webp` from the `_front`
   file's folder, a folder, or a `.zip` (unpacked into `inputs/misa-views-<sha8>/`, pictures only, by base name, at
   most 200 MB each, so `../` names cannot write outside). The asset is named after the set; with Pixal3D
   multi-view all views are used, otherwise the front with a note. Proof: `test_view_sets_from_names_folders_and_zips`
   (siblings, folder, zip with a nested folder, a `../../` entry and junk, no front, a broken zip),
   `test_views_delivered_as_a_zip` (real Misa process: TRELLIS.2 front only; Pixal3D 4 views wired; an empty folder
   is refused with the naming rule).
2. **The prompt lives in Misa**: `PICTURE_PROMPT` (characters, monsters, props, weapons, vehicles, buildings; the
   naming and zip delivery), printed by `--picture-prompt` and menu 9 -> P, the same text in
   `docs/PICTURE-PROMPT.md`. Proof: `test_picture_prompt_in_help` (also checks the doc holds the same text),
   `test_help_menu_shows_the_picture_prompt_on_p`; menu 9's old input ("9, Enter, 0") still works (test_menus).
Proof of the round: `python3 tests/run_tests.py misa.py` all pass (242).

## Round 7 (2026-12-19, owner: "make misa self-update even when using a zip file ... moving misa via usb")
1. **A ZIP copy updates itself.** `adopt_misa_git`: git init, origin = `misa_origin` (new setting, default the Misa
   repository), fetch, then HEAD and index are reset (never the files) to the published commit whose `misa.py` blob
   equals this `misa.py`; the normal tested update follows. No match (hand edit) or no origin: the new `.git` is
   removed again and nothing changes. Runs from menu 7, `--update` and the daily background check (quiet there, and
   it never asks for anything from the background).
2. **Private repository sign-in inside the folder**: menu 7 asks once for a GitHub user name and a read-only token,
   saved to `config/git-credentials` (0600); Misa's git uses only that store (`credential.helper` reset, then
   `store --file=...`), not the user's home.
3. **USB between PCs**: every git command Misa runs passes `-c safe.directory=<its folder>`, so a folder owned by
   another user id (another PC, an ext4 USB drive) is not refused as "dubious ownership"; `core.fileMode=false` for
   FAT/exFAT drives.
Proof: `ZipCopySelfUpdate` (adopt then update; straight to the newest; hand-edited copy left alone and `.git`
removed; unreachable origin leaves no `.git`; the safe.directory option; the sign-in file's content and mode, never
asked without a person); real run here: GitHub's own ZIP of main (commit 862db30) adopted against the real
repository: `(0, 'main')`, a checkout with no changed files. `python3 tests/run_tests.py misa.py` all pass (248).

## Round 8 (2026-12-19, independent review "Misa Technical Review and Development Roadmap", owner chose the 0.1.1 batch)
Review read against the code (it was based on 862db30). Right and fixed now:
1. **MISA-001 QA fails closed** - `qa_state`: no qa.json, unknown verdict, the generate stage's old "failed" word,
   or a game file whose SHA-256 differs from `qa.json`'s `export_sha256` -> not sent (CLI refuses, menu asks, default
   no); CLI exit codes of `--make3d`/`--recheck` follow `qa_state`. Asset ids checked (`valid_asset_id`).
2. **MISA-002 Godot exit codes** - non-zero import or check step = error; the script's own `error` is reported; an
   unreadable result is an error.
3. **MISA-003 GLB references** - `_glb_refs` (scene, nodes, children, meshes, materials, textures, images, samplers,
   accessors, buffer views); `glb_info` wraps everything so a broken file is a problem, never a crash.
4. **MISA-004 strict engine** - `--engine3d` no longer falls back to TRELLIS.2 nor changes settings; says what to use.
5. **MISA-006** - GPU check names and tests the engine in use (no `models["trellis2"]` KeyError on a Pixal3D-only
   install); unknown free memory -> 1024 resolution, 1024 textures, with a note.
6. **MISA-008/009 view zips** - two or more sets refused with their names; entries/pictures/size limits counted while
   unpacking (headers can lie), links and duplicate names refused, folder rebuilt fresh, full-hash folder name.
7. **MISA-010** - an update without `tests/run_tests.py` is refused; 3D model files pinned to commit + SHA-256
   (`HF_PINNED`), other files listed and downloaded at one resolved commit.
Later (BACKLOG): immutable revisions (MISA-005, the spec now records the engine and who chose it), cleanup profiles
(MISA-007, = character preset), Khronos validator (new download, ask first), job/state-machine architecture.
Also this round: the owner's menu 7 -> 1 `ResolutionImpossible` (one-card ROCm metadata), fixed in 58e4bb2.
Proof: `python3 tests/run_tests.py misa.py` all pass (266: test_review011.py 13, test_3d.py +3); real Blender 5.3.1 +
Godot 4.8 `tests/real/run_postprocess.py` -> QA PASS, `exit_codes {import: 0, check: 0}`, `export_sha256` set,
`qa_state` ok; `tests/real/validate_graphs.py` against the real ComfyUI 0.49.3 -> bad 0.

## Round 9 (2026-12-19, owner: "keep working" - backlog Now #2, the character preset)
1. FIGURES_SCRIPT returns each figure's shape; `looks_like_character` (aspect 1.4-5, legs or a head over a neck).
2. `asset_kind`: `--kind` / setting `kind_3d` first, else the look; the menu asks (default yes), the CLI says it.
3. `character_preset`: 60,000 triangles, height axis, 1.8 m, only for values at their defaults; remesh 1024 at
   resolution 1024+; Blender keeps parts down to 0.05 % of the main part. Per asset only; recorded in spec.json.
Proof: `test_character.py` (6) and the real-process flow in `test_3d.py` (character -> 60,000 / height / 1.8 m /
remesh 1024; crate -> object, 20,000, 768; `--kind object --faces 25000` wins); full suite 273 pass; real Blender
5.3.1 + Godot 4.8 `finish_asset` with the character spec: 1.80 m tall, 29 parts, 0 dropped, QA pass;
`tests/real/validate_graphs.py` with the new 1024/1536 character graphs: bad 0.

## Round 10 (2026-12-19, owner: "keep working" - small pictures upscaled before 3D)
1. `upscale_for_3d`: Real-ESRGAN 4x in the 3D graph for subjects under 900 px (picture side <= 1100 px), when the
   upscaler is installed; not for view sets or without background removal. Said in one line; `generate.upscaled_with`.
Proof: `test_character.Upscale` (rule, graph wiring, no node without background removal); the real-process flow
(no upscaler: nothing; with it: nodes 45/46 feed the crop, spec records it); full suite 275 pass;
`tests/real/validate_graphs.py` with `3d-pixal3d-512-upscaled` against the real ComfyUI: bad 0.

## Round 11 (2026-12-23, owner chose "Game characters": rigging and a clean quad mesh first)
1. `RIG_SCRIPT` + `rig_asset`: quad mesh (QuadriFlow, best of 6 measured attempts), textures baked over, joints from the
   shape, Godot humanoid bones, heat weights, idle/walk/run; `rig.json`/`rig_state` fail closed; menu 6, `--rig`,
   `--no-rig`, setting `rig_3d`; `send_to_godot` sends the passed rig with its BoneMap `.import`.
2. **Found on the way, older bug:** `do_clean` split the mesh at UV seams and took small UV patches for floaters. On
   three test bodies the 0.1.3 script removed 574-1,203 patches from one closed body (holes; QA still said pass).
   Pieces are now joined by position: 1 part, 0 removed.
3. Found by the real runs and fixed: QuadriFlow refusing edges under 0.1 mm; pinched limbs; a sword moving the pivot
   44 cm off the feet; skin jumping on flat sides (decimated heat mesh); triangles opening at UV seams.
Proof: `python3 tests/run_tests.py misa.py` all pass (test_rig.py 7 new). `tests/real/run_rig.py` with real Blender 5.3.1 + Godot 4.8:
RIG CHECK PASS for figures t/sword and ten parametric human bodies (T, A, arms down, sword, long hair, robe, child,
heavy, tall), then robe, child and the figures a, t and down again on the final code or after the seam fix. Joints on the
measured figures at most 4.4 cm off; Godot: 22 bones, none missing, 3 looping clips, no lost tracks, bone map applied.
Robe: no quads (all attempts lost parts), rigged as triangles, hem looks rough when running.
Not verified: a real Pixal3D/TRELLIS.2 character (none available here), and how it looks in the Godot editor.

## Round 12 (2026-12-24, owner: "Continue" - the limits left by round 11: robes, arms at the body, fingers)
1. **Robes had no quads.** The cause was the hands, not the cloth: QuadriFlow's quads are one size, too coarse for the
   fingers on a wide robe. Hands are remeshed 1.7x bigger and mapped back. Cloth weights depend on the place only.
2. **An arm that touched the body was a guess** (hand joint about 23 cm off). Now cut free along the crease
   (`split_arms`, `part_voxels`, `cut_solid`), said as a note. If the cut fails, the rig continues as in 0.1.4.
3. **Finger bones**, only on hands whose fingers stand apart; Godot's names, mapped only when they exist.
4. Found by the real runs and fixed: cuts that leaked over the shoulder; the voxel remesh closing the cut again; empty
   boolean results; body skin following the arm next to a cut; spikes from fingers on a robe weighted as cloth; dark
   specks in the baked maps (also in 0.1.4); a hand without fingers because its tip lay just outside the voxels.
Proof: `python3 tests/run_tests.py misa.py` all pass (test_rig.py 3 new). `tests/real/run_rig.py` with real Blender
5.3.1 + Godot 4.8: RIG CHECK PASS for 22 figures (6 generated poses, 16 parametric human bodies). Those runs were on
builds just before the last two edits (the fallback, the fingertip); on the final code t, robe, man_down and man_tight
pass again, and the joints and fingers of 14 bodies were found again. Every result has quads, 3 looping clips, no lost
tracks, humanoid map applied. Joints on the generated figures with visible legs at most 4.1 cm off. The fallback was
run with a cut made to fail: rigged, with the "not separate" note.
Known limits: a hand sunk into the thigh with no crease is not cut free; crossed arms and hands on hips are not handled;
the legs under a robe are placed by proportion (up to about 10 cm off, hidden).
Not verified: a real Pixal3D/TRELLIS.2 character, and how it looks in the Godot editor.

## Round 13 (2026-12-24, owner chose "Build Misa's part now" - Misa as an add-on for Fyia; 0.1.6)
1. `--jsonl`: one JSON object per line on standard output (start, progress at least every 5 s, messages, one result as
   the last line), text for people on standard error. The contract is `docs/ADDON.md`.
2. `--cancel [PID]`: ends a 3D job from outside and waits until ComfyUI, Blender and its helpers are gone; also clears up
   after a hard kill (Godot's `OS.kill` is one). A reader that disappears cancels the job.
3. Exit codes: 4 = made but failed its check (was 1), 130 = Ctrl+C (was 0). The PC test kit only records the code.
4. Found on the way and fixed: with a cancel or a timeout, the Blenders that the rig step starts side by side went on
   running (`run_tool` now ends the whole group); a cancelled job left a half asset and could leave a `.tmp` file in the
   game project; a signal to `misa.sh` never reached Misa (with `--jsonl` Misa now takes its place).
Proof: `tests/run_tests.py misa.py` all pass (289, `test_addon.py` 11 new); the same suite on a trial merge with the open
pull requests 2 and 3 passes. `tests/real/run_addon.py` (new): ADDON CHECK PASS: real Godot 4.8 started Misa like a
plugin with the real ComfyUI 0.50.0 (CPU) and Blender 5.3.1: whole run QA pass and in the project, longest silence
5.0 s, two cancels and a hard kill left nothing running. `tests/real/run_rig.py`: RIG CHECK PASS.
Not verified: a run with the real model weights on a graphics card (the shape came from a test mesh here), Fyia itself,
and a cancel during the real rig step (tested with a fake Blender that starts a helper).

## Round 14 (2026-12-23, owner asked for scripts that automate the tests on the PC with the graphics card)
1. `tests/pc/`: a kit (`make_kit.py`) with a resumable background run (`pc_test.py`) and the prompt for Claude Code there.
   Covers what is unproven on the card: the update, the GPU check with Pixal3D, a Pixal3D character (single picture and
   sheet) with its rig, 1024 against 1536, TRELLIS.2 on the same picture and seed. No change to `misa.py`.
2. Found by rehearsing it and fixed: `zipfile` drops the program bit, so the new version's own tests failed; the list of
   published versions was empty, which would have refused every update from the kit.
Proof: `test_pc.py` (2), full suite pass. Rehearsals with the real 0.1.4 kit, real Blender 5.3.1 + Godot 4.8, the fake ComfyUI
and a human figure as its model: a 0.1.0 ZIP folder and a 0.1.3 git copy, neither able to reach the origin, both reached
0.1.4 with its full test suite passing; both rigs pass; stop in the middle of a model leaves nothing running.
Not verified: the run on the real card (that is what it is for), and the model downloads (the files were there already).

## Round 15 (2026-12-26, owner's first Pixal3D download: MoGe failed with "No such file or directory")
1. `geometry_estimation` was missing from `MODEL_DIRS`, so `models/geometry_estimation` was never created and
   `download` could not open its `.part` file. It was the only starter or 3D-role folder missing. Added (it is now also
   in "Check every model file", the self-test and the older-ComfyUI model paths file), and `download` creates its folder.
2. The Pixal3D offer comes only once, so after a failed download it now says where to finish it (menu 5).
Proof: two new tests in `test_review011.PinnedModels` (every starter/3D folder is known and created; a missing folder is
created and a second run fetches only the missing file) fail on the 0.1.4 code and pass now; full suite passes.
Not verified: the real 631 MB MoGe download (Hugging Face's file server is blocked in the test environment).

## Round 16 (2026-12-26, owner's first character set of four views, "sana_rill": output checked against the pictures; 0.1.8)
1. **Three of four views were dropped although the multi-view model was installed.** `_make_3d` asked for
   `engine_3d == "pixal3d"`, which needs MoGe and the single-picture model; MoGe's download had failed. Multi-view uses
   neither. Now `multiview_3d`; the graph is told `engine: pixal3d` whenever views are staged; the menu offers the missing
   download. Proof: `test_views_need_only_the_multiview_file` (real process), `test_missing_multiview_is_offered...`.
2. **Colours were darker and shifted** (median error 0.131 -> 0.040 on the owner's model) and nothing in QA said so.
   `do_pictures`, reported in `qa.json` (`blender.pictures`) and in one line. Failures never cost the model.
3. **Plain projection of the pictures ghosts** when shape and picture differ (looked at: second mouth, eyes on hair).
   Hence the colour + line agreement test, and painting only with the multi-view cameras.
4. Previews: a 1.8 m figure filled half of a 512 px picture and white cloth burnt out. Now fitted, 1024 px, softer light.
Proof: full suite, then test_menus and test_3d (52) again after the setting moved to the advanced rows (menu numbers must
not shift); `tests/real/run_pictures.py` (new) PICTURES CHECK PASS: texture error 0.146 -> 0.040 with true pictures,
painted share 0.31 against 0.12 when the drawing is moved 4 %; owner's model through real Blender 5.3.1 + Godot 4.8:
QA PASS, rig pass with notes; `validate_graphs.py` against ComfyUI 0.49.3: bad 0.
Not verified: a real Pixal3D multi-view result (no graphics card here). Still open: no clean quads for this model (fingers
pinch, up to 33 mm; 0.1.5's rig script gives the same), rigged as triangles.

## Round 17 (2026-12-26, owner: "do al the merges on your own" - pull requests 2, 3, 4 and 6 brought together as 0.1.8)
1. Conflicts were in the version line, the logs and the numbering of DEVELOPING.md only; `misa.py` merged without any
   other conflict, and `RIG_SCRIPT` is the one from pull request 3, unchanged. The PC test kit's "round 12" became 14.
2. Found: `run_pictures.py` fails with a scaled export (the camera sees only the legs), before the merge as well. It
   needs a raw model; its help and DEVELOPING.md said "any textured .glb".
Proof, all on the merged `misa.py`: `run_tests.py` all 16 files pass; `run_rig.py` RIG CHECK PASS (t, robe);
`run_pictures.py` PICTURES CHECK PASS (0.146 -> 0.040, painted 0.31 against 0.12); `validate_graphs.py` bad 0;
`run_addon.py` ADDON CHECK PASS (longest silence 5.0 s).
Not verified: anything on a real graphics card, above all a real Pixal3D multi-view result.

## Round 18 (2026-12-26, owner's first real Pixal3D multi-view result: "it got a bit worse"; 0.1.10)
All four pictures were used, on 0.1.8. Compared by eye from eight angles with the pictures and the older model.
1. **The shape is better, the texture was worse.** The model's own eyes (thick black rings) stayed and patches of picture
   showed on hair, vest, cape and trousers, because `do_pictures` painted only where the texture already agreed (7 to 15 %).
   Now whole views, nudged into place (NOTES), 50 to 58 % of what each camera sees; unseen parts follow their surroundings.
   Tried and dropped: demanding agreement along every outline (the eyes sit beside hair and were lost again).
2. **One bad remesher attempt ended all of them** (`to_real`: a point that is not a number has no nearest face).
   `mend_points` repairs a few such points or skips that attempt.
Proof: full suite, 16 files, `test_rig.QuadAttempts` new; `run_pictures.py` PICTURES CHECK PASS (texture error
0.146 -> 0.031, was 0.040; a drawing shifted 4 % is not painted); the owner's raw model through Blender 5.3.1 and Godot 4.8.
Still open: no clean quads for this model (fingers pinch, about 31 mm), so triangles are rigged; the measuring-tape ribbon
is broken pieces in the generated shape itself, which painting cannot mend. Not verified: other multi-view characters.

## Round 19 (2026-12-26, owner's first self-update, 0.1.8 to 0.1.10: "changed by hand ... M Misa.desktop"; 0.1.11)
`update_misa` refused because the launcher file differed. Nothing in Misa writes it; most likely the desktop did. A launcher that
differs no longer counts as a hand edit; every other tracked file still does. A newer launcher replaces it after a copy
goes to `versions/`. Proof: `test_a_launcher_changed_by_the_desktop_does_not_block_the_update`, full suite.

## Round 20 (2026-12-26, owner interrupted a download and asked how to check that every file is there; 0.1.12)
1. *Check every model file* listed only finished files, never `.part` files, and its last line "every TRELLIS.2 file is
   there" said nothing about Pixal3D multi-view. `check_sets_3d` now names missing, unfinished and damaged files per set.
2. Menu 1 offered "a folder/.zip of views" but answered a folder with "Not found" (`isfile`); `make_3d` could read it.
3. Found on the way: menu 5 raised KeyError when Pixal3D was complete without the TRELLIS.2 diffusion model.
Proof: `test_review011.ModelCheck` (4) and `MenuTakesAFolder`; they fail on the 0.1.8 `misa.py`; full suite passes, run
again after merging 0.1.10 and pull request 9 (0.1.11) (this was pull request 7, first numbered 0.1.9, which was never published).
No engine, API or graph change, so the real-ComfyUI check was not run.

## Round 21 (2026-12-26, owner's "courier" and "teal" characters, both made with 0.1.8; 0.1.13)
1. Both had the faults of round 18 (own eyes, patches). Their raw models through the current code: all four views painted
   (`agrees` 0.91 to 0.98, `moved` 0.007 to 0.018), faces and clothes follow the pictures. So the fix holds on three characters.
   One back view has `moved` 0.0178, close to the limit of 0.019.
2. Marks beside the nose stayed: the angle to the camera was judged per triangle. Now also by the surface around it
   (`facing`). Tried and dropped: a looser depth limit (0.035), no visible change.
Proof: before/after by eye from eight angles for all three; full suite; `run_pictures.py` PICTURES CHECK PASS.
Still open: none of the three gets clean quads (best attempt 27 to 37 mm off), so triangles are rigged.

## Round 22 (2026-12-26, owner picked "Fix quad meshes", with the three Sana Rill characters as the tests; 0.1.14)
Before: with 0.1.13 every remesher attempt lost parts of all four models tried (sana_rill twice, courier, teal).
1. **The check asked for places nobody can see** (pockets under hair and collar): the courier could not pass at all.
2. **Tips of hair and collars collapse in every attempt**; more quads did not help. `mend_quads` puts them back.
3. **The voxel copy glued fingers and holed the cape.** The remesher now gets the model's own surface (`big_copy`).
4. **An arm under a cape was cut free through the cape.** `cloth_over` leaves such an arm in one piece and says so.
5. **Sleeve colours on the cape:** Smart UV Project had put two layers on one spot (12,052 shared pixels, 676 after `part_overlaps`).
Found in my own work, before publishing: early versions passed with webbed fingers and a damaged cape, seen only by eye, so
the check now knows sides; five of the six test figures got no quads at all (needles, NOTES); and a perfect patch was refused
when other damage lay within 20 cm, which left a notch in the cape and in the collar (points off after mending:
626 to 51, 785 to 90, 187 to 18).
Proof: `run_rig.py` with Blender 5.3.1 and Godot 4.8, RIG CHECK PASS: all six figures and all four models get quads
(29,000 to 31,000 for the models, 98 % quads, 0 to 6 of 15,000 sample points lost), compared by eye with the old
meshes (face, side, back, hand, running); new tests in `test_rig.QuadAttempts` (patches, borders, texture layers); full suite.
Still open: mended tips have smaller quads than the rest; an arm under a cape pulls the cape along. No engine, API or
graph change, so the real-ComfyUI check was not run. Not verified: the time on the owner's PC (two to four minutes on 4 cores here).

## Round 23 (2026-12-31, 0.2.0-alpha.7, milestone 1: the broken outer brow and the face pass)
Asked: where does the break between outer brow, eye and hair start, and does the Alpha 6 pass repair it?
1. **It starts in the clean-up's picture painting**, not in the raw model and not in the rig. Where the brow shelf is steep
   and its texture islands are tiny, picture outlines and shape outlines differ, so hair, skin and brow colours were mixed.
   Alpha 6 blended the picture over that. New `tools/face_paint.py` labels surfaces from the raw model and paints each
   material only from itself.
2. **Alpha 6 kept a slip of the old paint.** It measured where the old paint lay, and nose and mouth had been painted well
   below the modelled ones. The new pass measures nose base, mouth line and chin on the shape.
3. **Normal maps were read upside down.** The reconstruction's bitangent runs down the picture (its tangents say so); the
   clean-up drops the tangents, so Blender and Godot assume the standard and relief is lit from the wrong side.
   Checked against the full-detail mesh: decoded relief correlates +0.18 with the real shape as shipped, -0.18 the other
   way. `tools/normal_rebuild.py` rewrites the map in the standard convention and stores tangents. Fixing the clean-up
   itself is milestone 2.
4. Guards: overlapping texture islands, a shared colour picture, stale inputs, close hair and skin colours, an existing
   output folder.
Proof: `test_face_paint.py` (15) on a made-up head whose picture, shape and old paint disagree by known pixels: features
land within 2 pixels of the shape, the planted hair patch goes, nothing but the pictures changes. Alpha 6's private result was
reproduced byte for byte first, then both were captured in displayed Godot 4.8 with the same cameras (software Vulkan, not
a graphics card). Full suite, `tests/capture_plan.py`.
Dropped: overriding every rim texel by the raw label (made shards at the outer eye worse).
Still open: small shards behind the outer eye corner from 45 degrees, painted eyes, no independent side picture.

## Round 24 (2026-12-31, 0.2.0-alpha.7, milestone 2: relief the right way up, at its source)
1. `BLENDER_SCRIPT` turns a reversed normal map at import (`reversed_relief`, `stand_relief_up`), before pictures, scaling,
   export and the rig's bake. Mixed or unreadable files are left alone and reported.
Proof: `tests/real/run_relief.py` with real Blender 4.5.18 on a real raw character: relief agreement with the raw model 0.013
with the code before this round, 0.998 with it. `test_relief.py` (4): standard, reversed, mixed and no tangents.

## Round 25 (2026-12-31, 0.2.0-alpha.7, milestone 3: is a new head justified, and what may judge the sides)
1. `tools/face_compare.py` measured one private character. Master to raw to static keeps 85 to 99 % of the small face shapes
   (one brow 77 %), and static equals raw. **The rig's quad mesh loses the rest**: lips keep 64 %, the eye regions 70 and
   79 %, nose 87 %; about 70 triangles describe both lips.
   The master does have lids around a sunken eye surface, so an earlier reading ("lids closed") was wrong.
2. Decision: **no replacement head for likeness.** Shape is lost at the rig's remesh, not in the reconstruction, so the
   face needs more quads there. New geometry is needed only for what no stage has: eyes and a mouth that move.
3. `tools/evidence.py` lists what shaped a character. All four views of the tested one were inputs to reconstruction and
   paint: **independent side evidence is missing** and stays missing until the owner supplies an unused picture.
   Its first crop test failed (0.954 against a limit of 0.965) because the scale steps were too coarse; it now searches between them.
Proof: `test_face_compare.py` (3, relief of known height, strand in front, wrong raw model), `test_evidence.py` (4, copies, mirrors, crops,
recoloured, new pictures).

## Round 26 (2026-12-31, 0.2.0-alpha.7, milestone 4: live eyes and lids on one head)
1. `tools/live_eyes.py`: eye bones, balls and lids with two blend shapes, measured from the front picture.
2. Thrown away on the way: joining the lids to the old skin's vertices one by one (generated skin is torn and strands are
   welded to it: no single rim), one fixed ball size (it stuck out of the brow), and plain stretching of the lid (lashes smeared
   over the whole closed lid; now the crease does the stretching).
3. Naming the ball's mesh like its bone made Godot rename the bone. The meshes are `LeftEyeball` and `RightEyeball`.
4. Tried and dropped: a bigger head for the rig's remesher (2.0 instead of 1.5), to keep more of lips and lids. Lips gained
   about 2 % of the master's relief, one eye got worse, and the model needed more triangles. Not worth it; `RIG_SCRIPT` is unchanged.
5. The face pass no longer needs recognisable old paint when the shape itself shows nose and mouth. Found on a remake whose old
   paint was refused.
6. Checking with Blender 4.5 showed dark lines along texture seams that Blender 5.3.1 does not make. Real checks now use 5.3.1,
   the version Misa downloads.
Proof: `test_live_eyes.py` (6) on the made-up head; two builds of one private character in displayed Godot 4.8 (software Vulkan):
12 poses, bones, blend shapes and picture back at neutral, `EYES CHECK PASS`; over the whole blink lids stay at least
0.15 mm off the ball, no ball pixel visible when closed, eye corners do not move, the other eye does not move.
Not proven: likeness and style. Only the owner can approve them.

## Round 27 (2026-12-31, 0.2.0-alpha.7, milestone 5: neck, hair, face and eyes together)
1. `tools/compose.py` builds one candidate from reviewed layers, always from the untouched rig, and measures the joints.
2. Fault found by it: at a 50 degree turn of the head the lids of round 26 went 5 mm into the eyeball. Automatic weights leave a
   few percent of the neck on the skin around the eyes, while the ball turns with the skull. Fix: skin within 34 mm of an eye
   follows the head alone, blending out at 60 mm. The lids now stay at least 0.19 mm off the ball in every sampled pose, and
   less than 0.01 mm of movement remains between rim and skin.
3. Sliding roots at the nape (weights shared by head, neck and upper chest) are reported, not hidden: millimetres
   in the clips and a few centimetres at a 50 degree turn, with a gap of exactly 0. Skin and hair slide together there.
4. Removing the hair opens the skull (hundreds of open edges). A replacement hairstyle needs a scalp first.
5. The rig keeps its one-piece neck, so there is no neck seam to close; the neck tools stay for grafted heads.
6. The tests run with one BLAS thread each; two test files at once used to take minutes instead of half a minute.
Proof: `test_compose.py` (7, including a deliberately loose lid and a changed corner that must be noticed), `test_live_eyes.py`
(8). Private character in displayed Godot 4.8 (software Vulkan): 9 body poses with the face clip on top, all bones equal to the
original's, hair hidden and shown again, original, combined, original gives the same pixels: `COMBINED CHECK PASS`.

## Round 28 (2026-12-31, 0.2.0-alpha.7, milestone 6: other characters)
1. Face paint, eyes and the combination were run on three more private characters, made by earlier versions. They are the same
   person in other clothes, so this proves other meshes, textures and outfits, not another identity. The only other identities
   are the made-up heads in the tests.
2. Every one of them failed at first, each for its own reason: no recorded hashes; a camera with a long lens; an outline that
   agrees less because of loose hair; two dark eye patches that disagree about the spacing; hair of a second shade taken for skin;
   a ribbon painted over with skin. All are fixed, with refusals kept for hashes that differ.
3. One of these fixes brought back a thick outer brow on the first character. It was seen in the side-by-side picture and
   replaced: only what is higher than any brow counts as hair by darkness alone.
4. Two of the three also got moving eyes. The third is refused: its mesh is too coarse around the eyes.
Proof: `test_face_paint.py` (18; the clip test fails when the clip rule is switched off). Repaint of all four characters
rendered in Godot from the front and the side and looked at. `COMBINED CHECK PASS` for the three with eyes; lids at least
0.16 mm off the ball in every pose.

## Round 29 (2026-12-31, 0.2.0-alpha.7, milestone 7: brows and smile)
1. `tools/expressions.py` adds `brows_up`, `smile_L` and `smile_R` to body and lids. One function of place moves both, so a lid's rim
   never leaves the skin.
2. The made-up head found two faults: the last row of triangles beside skin that must stay folded over (the push now fades there),
   and points at the edge of the fringe rose with the brow (skin more than 6 mm in front of the face now stays).
3. Splitting off the hair keeps blend shapes with the part they move (`refine.separate`).
4. Not done: opening the mouth. It needs lips cut apart, an inside and teeth, made by an artist or a head generator.
Proof: `test_live_eyes.py` (10), `test_compose.py` (7). Godot 4.8: each shape alone changes the picture, neutral comes back pixel for
pixel, `COMBINED CHECK PASS`; no folded triangle on three private characters except two at one brow edge.

## Round 30 (2026-12-31, 0.2.0-alpha.7, milestone 8a: swinging ponytail)
1. `tools/hair_sway.py` finds the loose tail and gives it bones; `tools/hair_sway.gd` swings it with the engine's own simulator.
2. First version measured length over the surface. The tail hangs on the skull by one side, so its slices came out slanted. Now they
   are cut straight across its long axis. Dark clothes that a colour selection took for hair were chosen as the tail on one
   character; a tail now has to leave the head above the neck.
3. The first check moved nothing and said so: in manual mode the simulator did not run. It now runs in real frames with a changed
   time scale.
Proof: `test_hair_sway.py` (5). Godot 4.8 on three private characters: `SWAY CHECK PASS` at 30, 60 and 144 frames per second and with a
stall; at rest and after a jump under 1 mm, root drift 0. Looked at in a displayed run.
Limit: capsules stand for the body, so a strand can still touch a shoulder in wild motion.

## Round 31 (2026-12-31, 0.2.0-alpha.7, milestone 9: scalp and hairstyle swap)
1. `tools/hairstyle.py scalp` closes the head under split hair. First version covered an eye (the hole for the moving eye looked like
   hair) and grew spikes from crumbs of skin between strands; both were seen in renders and fixed.
2. `swap` puts one character's hair on another. First version cut the fringe off, left a hole in the ponytail and let the scalp come
   through; all three were seen in renders and fixed.
3. A swap between two private characters worked (faces 4.5 mm apart), and the ponytail then swings (`SWAY CHECK PASS`). A third is
   refused at 14.8 mm: its fringe and ribbon pieces lie in the face, so the two faces cannot be matched.
Proof: `test_hairstyle.py` (5): under the hair, facing out, nothing else changed, swap to another place and back to the same surface,
refusals. Renders from five sides, hair shown and hidden, looked at.
4. The first commit of this round went out with one failing test: the check that guarded the push read the output wrongly. The test was
   right. The scalp lay 2 cm too deep on the made-up head; it now follows close hair, and the skeleton of two bones is handled.
Limit: the scalp is a guess and lumpy where hair is close. It is for hiding holes, not for showing a bald head.

## Round 32 (2026-12-31, 0.2.0-alpha.7, milestone 10: levels, identity, shared clips, fresh import)
1. `tools/lod.py`: a private character of 64,000 triangles gets levels of 7,600 and 4,200, proposed from 4.9 m and 14.1 m. First version
   let small pieces vanish; now no piece may. Its largest error looked like 84 mm and was a triangle without area, now left out.
2. `tools/identity.py`: hair, scalp, swing bones and levels keep the same person; another generated outfit of the same person is
   reported as another face and skeleton, which is true: each was generated on its own.
3. `tools/motion.py`: clips of one private character on another; hands and feet within 0.2 % of limb length, ankles within 2 mm.
   A test found that resampling cut the peak of a swing; the source's own key times are now kept.
4. `tools/fresh_import.py`: a new Godot 4.8 project imports the full file with nothing lost. Its first complaint, larger lids, was
   Godot's box that includes the blend shapes.
Proof: `test_lod.py` (6), `test_identity.py` (4), `test_motion.py` (3), `test_fresh_import.py` (2, one with real Godot). `LOD CHECK PASS` in a
displayed Godot 4.8 (software Vulkan); full and light looked at side by side.
Limit: speed was not measured, because there is no graphics card here.

## Round 33 (2026-12-31, 0.2.0-alpha.7, milestone 11: places, roles, clipping, paired pictures)
1. `misa.py` reads each 3D job back before it starts (`graph_views3d`) and refuses it when a picture would not reach its place. Unknown
   view names, a missing front and a single view in a set are refused. Two equal views were refused at first; existing tests
   showed that this breaks symmetric objects, so it is now a clear warning.
2. `reconstruction_outputs` also notices exchanged results and the game model saved under the master's name.
3. Two people with the same seed and kit name stay apart in the benchmark; a model of the other person is not accepted.
4. `tools/clipping.py` finds crossings with all corners clear and crossings between two frames. On a private character it found the
   ponytail 2 to 7 mm in the back and right shoulder during the run clip, with the tail in its resting shape.
5. `tools/paired_views.py` writes matching colour, depth, normals and masks; read back, depth is at most 0.02 mm off the mesh.
Proof: `test_adapters.py` (6; all 24 orders of four views), `test_benchmark_characters.py` (10), `test_clipping.py` (5), `test_paired_views.py` (5),
`test_3d.py` (54). One private set of pictures looked at.
Limit: names cannot show that left and right pictures were exchanged. No model was run here, so whether Pixal3D really uses each view
is not proven by this.

## Round 34 (2026-12-31, 0.2.0-alpha.7, release checks)
1. `tools/check_combined.gd` failed on a character with ponytail bones: it took the added bones for changed ones. It now compares every
   bone of the original by name; another character's body is still reported (tried).
2. The scalp and the swapped hairstyle pass the combined check and `SWAY CHECK`, and a fresh import into Godot 4.8 loses nothing.
Proof: all 59 test files pass. Real programs: ComfyUI 0.50.0 accepts every graph (`bad 0`), its mesh chain ends with `QA PASS`; Blender 5.3.1 and
Godot 4.8: `PICTURES CHECK PASS`, `RELIEF CHECK PASS`, `RIG CHECK PASS` (six figures).
Not run: the add-on check, because nothing it covers changed; anything on a graphics card.

## Round 35 (2026-12-31, 0.2.0-alpha.8, milestone 1: the eyes look like the picture; hair told from dark clothes)
The owner said that the eyes had lost quality and did not look like the pictures supplied. Looked at side by side at the same scale, that
was right: the step that makes eyes movable replaced the painted eye with a made-up iris (small pupil, two rings) and an opening made of
two plain arcs that cut into the lash line.
1. `tools/live_eyes.py` now puts the picture's own eye on the ball: iris, pupil, highlight, lid shadow and white. Only what the lids hide
   is continued from the colours beside it, iris as iris and white as white.
2. The opening follows the measured edge with five terms per lid instead of two, and finds the white in the shade of the corners.
3. A lid has a thickness now (an edge tucked under the ball), so no pale line shows along the lashes. New skin always lies on top of old
   skin; it used to flicker through.
4. If hair covers an outer corner in the picture, the other eye is mirrored into it, and drawn in where the head has no skin.
5. `tools/hair_regions.py`: hair by colour, connection and place, with accessories and unsure triangles listed. On three outfits with dark
   clothes the old colour rule took capes, vests and tops along; none are taken now, and a ribbon goes with the hair.
6. `tools/face_paint.py` no longer paints skin on strands and ribbons that hang before the face.
Proof: `test_live_eyes.py` (12), `test_hair_regions.py` (6), `test_face_paint.py` (18), `test_compose.py` (7). Private models of three
outfits looked at from the front, 35 and 60 degrees, looking left, right and down, half closed and closed.
Limits: the reconstruction models lashes as thin flaps at the outer corners. They are part of the mesh and still stand out from the side.
Tried and dropped: widening the new skin past those flaps; it left more crumbs than it removed.

## Round 36 (2026-12-31, 0.2.0-alpha.8, milestone 2: single locks of hair)
1. New `tools/hair_locks.py` (`./misa.sh --hair-locks`): sweeps the hair from the tips to the crown and keeps the pieces that are long for
   their thickness. A tail that touches the head further down is cut where it leaves the skull, with the rule of `--hair-sway`.
2. Each lock has a stable name, root, centre line, direction and widths; `--check` tests an edited list, `--without` leaves locks out.
Proof: `test_hair_locks.py` (8): same locks from shuffled triangles, a reversed line found though its points are the same, doubled lock,
moved root, detached clip, one lock left out with every other part unchanged. Private models: three outfits, 3 to 4 locks each, looked at.
Limit: the big fringe sweep is one surface with the head in all three models and cannot be told apart by shape.
Tried and dropped: cutting at the slimmest place (halfway down the tail) and a lower limit (it took the back of the head along).

## Round 37 (2026-12-31, 0.2.0-alpha.8, milestone 3: face points on other characters)
1. `tools/suggest_landmarks.py` proposed pupils only and was tried on one character. It now also proposes eye corners, mouth corners, lips,
   nose and chin, and says for every missing point why. Proposals, confidence, corrections and reasons are stored apart; `--score` compares.
2. Both eyes must resemble each other's mirror image. Before, an ear and a cheek passed as a pair of eyes, and a strand beside an eye hid one.
Proof: `test_suggest_landmarks.py` (8), with drawn faces: front, turned, one eye covered, one mark on a cheek, strong eyeliner, open mouth.
Outside the repository: three anime sample characters by VRoid Project (free to use), each from the front, with an open mouth, turned 20 and
40 degrees, against the true iris centres of the models and marks set by eye. 8 of 12 views found. Median and worst distance in percent of
the eye distance: pupils 3 and 8, mouth corners 1 and 5, upper lip 1 and 1, chin 1 and 1. The four others (all three at 40 degrees, one at
20 with a strand over the eye) give nothing. Eight other figures (dwarf, goblin, old farmer, marble bust, turkey, dragon, hooded woman,
robot): right pupils on two, nothing on six, no wrong point.
Limits: eye corners were compared by eye only. No time was measured for marking by hand against correcting.

## Round 38 (2026-12-31, 0.2.0-alpha.8, milestone 4: section 13 of the handover)
1. New `tools/lineage.py` (`./misa.sh --lineage`): the job record of section 13, built from reports that already exist. It finds steps made
   from an older rig, files changed afterwards and results older than their tool.
2. `misa.py` stays one file. Reasons in `docs/NOTES-claude.md`.
Proof: `test_lineage.py` (6): chain in any order, new rig makes later steps stale, changed file, old reports without guesses, key changes
with every dependency and only then, nothing written but the record. On a private asset with a chain of four steps all checksums fit, and a
step of another character was refused.

## Round 39 (2026-12-31, 0.2.0-alpha.8, release checks)
1. All 62 test files pass.
2. Real Godot 4.8 with private characters: `SWAY CHECK PASS` on three outfits, a swapped hairstyle and three files split into locks;
   `COMBINED CHECK PASS` on three outfits and the swap; `LOD CHECK PASS`; a fresh import of four files loses nothing.
3. Split into locks, 003 looks the same to the pixel as before from five sides.
Not run: the ComfyUI and Blender checks, because `misa.py` changed in its version number only; anything on a graphics card.
Still visible: thin flaps at the outer eye corners from the side, jagged hair at the cheek of 003, and jagged skin around the ears under
the swapped hairstyle. All three come from the generated shape.

## Round 40 (2026-12-31, 0.2.0-alpha.9, milestone 1: characters from separate pieces)
1. New `tools/assemble.py` and `tools/outfits.py`: a character of pieces with roles on one skeleton; swap clothes or hair, fit clothes to another
   body, compatibility table with every clip and moments between frames.
2. `tools/clipping.py` also reads bone poses recorded in Godot (`tools/record_motion.gd`), so clothes are checked against the movement of the game.
Proof: `test_outfits.py`: untouched pieces stay the same to the byte, putting the old piece back gives the old file. Private character: three
outfits by two hairstyles, 0 mm crossing in every pair; run and walk recorded in Godot against vest, cape and shirt: 0 mm.
Limit: a garment fitted to a broader body keeps the small overlaps it had and is a start for an artist, not a finished garment.

## Round 41 (2026-12-31, 0.2.0-alpha.9, milestone 2: movement and speed)
1. `hair_sway.gd` and `check_sway.gd` take several strands. New `tools/deformation.py` measures large turns; `tools/lod.py --levels-mm`, any
   number of levels, face shapes on lighter copies too. New `tools/measure_speed.gd`.
Proof: `test_deformation.py`, `test_lod.py`. Private character: three chains pass at 30, 60, 144 frames a second and with a stall. Wider
shoulder, elbow and knee weights: folded area of a raised arm 8.0 to 0.8 square cm, of the run 8.7 to 3.6; the shoulder joint keeps 74 instead
of 80 percent of its width.
Limit: frame times were taken with a software renderer and say nothing about a graphics card.

## Round 42 (2026-12-31, 0.2.0-alpha.9, milestone 3: cameras, side points, shape)
1. `tools/calibrate_views.py --fine`, `tools/camera_proof.py`, side pictures in `tools/suggest_landmarks.py`, `tools/fit_views.py`.
Proof: 64 known cameras: worst turn error 3 to 0.26 degrees, head in a view never searched 6.4 to 0.63 thousandths of the height. Nose, lips and
chin right in 8 of 8 private side pictures. A head bent by 4 mm on purpose comes back to under 1 mm, also on the side kept back; the right
head is left alone.
Found on the way: the neck pulled the chin along, and a flat face got a nose. Both have tests.
Limit: side points were tried on one person.

## Round 43 (2026-12-31, 0.2.0-alpha.9, milestone 4: PC kit)
1. `tests/pc/`: are all four pictures used (marker test), both 3D models with three seeds, weight formats, AMD stages, frame times in Godot.
   `make_kit.py --private` adds the owner's pictures and character to a kit that never enters the repository.
Proof: `test_pc.py`; a whole run with stand-ins for ComfyUI and the model. Not proven: anything on a real graphics card.

## Round 44 (2026-12-31, 0.2.0-alpha.9, milestone 5: rights and training rehearsal)
1. `tools/pools.py`: a private list of permitted uses. `tools/hair_pilot.py`: plan, drawing, training, judging, cost. Rules in `docs/training.md`.
Proof: `test_pools.py`, `test_hair_pilot.py`. 200 drawn people, 1,400 pictures. People never seen: 0.944 against 0.920 for the fixed rule. Finished
private character: 0.78 to 0.84 against 0.93 to 0.97. Decision: keep the fixed rule.
Found on the way: seven views of one character were counted as seven people.

## Round 45 (2026-12-31, 0.2.0-alpha.9, compared with the owner's pictures again)
1. From the side the iris of the private character could not be seen, unlike in the pictures. The front of the eye is now slightly raised. At first
   the half closed lid cut through it; the lid now clears it on its whole way.
2. The front strand left a gap to the forehead in the side view; its back now reaches the forehead.
Proof: looked at from six sides beside the pictures, and in 15 combinations of five directions of gaze with open, half closed and closed lids.
Limit: the profile iris is still narrower than drawn.

## Round 46 (2026-12-31, 0.2.0-alpha.9, release checks)
1. All 68 test files pass.
2. Real Godot 4.8 with private characters: `LOD CHECK PASS` with three lighter levels, `SWAY CHECK PASS` for the tail and both side locks, clean
   import of five characters.
3. The import check called a body changed whose hidden half has no triangles: Godot drops unused points. It now compares used points only.
4. Whole figures beside the pictures: the waistband of one outfit was too narrow and was cut again after the picture.
Not run: the ComfyUI and Blender checks, because `misa.py` changed in its version number only; anything on a graphics card.
Still visible: narrow iris in exact profile, stiff hands in the resting pose, cloth pulled a little under a fully raised arm.

## Round 47 (2027-01-01, 0.2.0-alpha.9, the owner on the neck)
The owner saw fullness under the chin of the private character from the side. Right: the skin ran down from the chin to the throat and lay about
5 mm lower than drawn. Only the private character changed; no program file did.
1. The underside now runs flat and turns sharply into the throat. The neck was up to 9 mm too narrow on each side under the jaw; the hair at the nape
   ended too low and had a light stripe; the neck strap had a kink.
2. First version left a step at the nape and a jagged throat in the run. The step came from a hard limit of height; the jagged edge from weights
   taken at the moved points instead of the old ones. Both were seen in pictures and fixed.
3. `docs/CHANGES-0.2-alpha7-9.md`: every change since Alpha 6 in one document.
Proof: outlines beside the pictures from the front, left and right; idle, walk, run and open mouth looked at; compatibility table, clean import, lighter
copies and swinging hair checked again on the rebuilt files. The swing check of the left side strand failed once ("depends on the frame rate")
while five jobs ran at the same time, and passed 3 of 3 times afterwards. How far this strand swings in the turn differs between runs (16 to 26 mm at
144 frames a second), so that check is close to its limit for side strands on a busy computer.
Limit: the earlier comparisons looked at the face outline down to the chin only, which is why this was missed.

## Round 48 (2027-01-01, 0.2.0-alpha.9, the owner on the cheeks)
The owner asked whether the cheekbones of the private character are too full. Measured on the front outline: the face was about 6 mm wider than drawn at
mouth level; higher up, hair hides the edge in the picture, so nothing can be measured there. Only the private character changed.
1. Lower cheeks narrowed, and a soft hollow added under the cheekbone. The hollow is a judgement: no picture shows a three-quarter view.
Proof: at mouth level the width is now within about 1 mm of the picture (2.4 mm at the chin, as before); smile, blink, open mouth and both sides looked
at; outfit table 6 of 6, clean import 5 of 5, lighter copies (one outfit) and all three hair chains pass on the rebuilt files.

## Round 49 (2027-01-01, 0.2.0-alpha.10, pictures of seven more characters)
The owner sent twelve new picture sets of seven people (four views each, 1024 x 1536). They stay private. Checked: size, height of the figure in every view,
direction, number of figures, copies of known pictures, then loading, head crops and face points.
1. **Face points.** The finder looked at one picture size. Right on 5 of the 12 new sets, nothing on 6, and on one it gave the **ears** as pupils. Now it looks at
   eight sizes and at two heights, and needs white beside the iris that ends again (a backdrop beside an ear does not). Right on all 12 and the 3 older
   sets: at most 0.043 of the eye distance from marks set by hand.
2. **Mouth.** A shaded nose counted as a second mouth, and a wide smile was not seen, so the shade under the lip was next in line. Both fixed: mouth points on 13 of the
   15 sets, before on 6 of 15. The other two say why not.
3. **Zip of zips.** Misa said the pictures had wrong names. It now says what the zip holds and what to do.
4. One set contradicts itself: a bag hangs on the right hip from the front and back, but on the left side in the side views. Misa cannot see that; told to the owner.
Proof: new tests (three in `tests/test_suggest_landmarks.py`, one case in `tests/test_3d.py`) and points looked at on every picture.
Limits: the rules were tuned on these same pictures. From the side, the chin point sits at the front of some chins and under others; correct it by hand. A line drawn as a mouth has no real lips, so its two lip points are the edges of the line. No 3D model
was made: that needs the owner's graphics card. Real ComfyUI was not run again, because no request or job changed.

## Round 50 (2027-01-01, 0.2.0-alpha.11, setup looked frozen)
The owner's first setup stood at "Setup: qwen_edit" with nothing moving.
1. **No sign of life.** Setup downloaded with `quiet=True`, which hides name, size and bar. It now shows them, with speed and time left, and still asks nothing: a file
   without a published checksum fails as before (`unattended`). In a log file there is a line at every tenth part.
2. **A resumed download was thrown away.** With `quiet`, the part already on disk was left out of the checksum, so a complete and correct file failed the check and was deleted. Shown with a local
   server before the fix (mismatch, file gone) and after it (verified). It concerned setup, its tools, and the model that downloads beside the engine.
3. **Sizes.** The summary counted only the files with a fixed version: 31.13 GB with a 29 GB picture model chosen. Every model is now listed; sizes are looked
   up, or marked "about" without a network.
4. **The queue.** No to every question saved an empty plan over the unfinished one. It now stays, and an update no longer drops it.
Proof: five new tests in `tests/test_alpha4.py`; full suite. Not run: the real 29 GB download, real ComfyUI (no request or job changed).

## Round 51 (2027-01-01, 0.2.0-alpha.12, downloads by hand)
The owner: people should be able to download everything themselves, because the setup does not look trustworthy.
1. Before anything starts, setup names the sites it uses, and asks: Misa downloads everything, or the owner does.
2. By hand: `downloads/DOWNLOADS.html` lists link, size, source and checksum; no scripts, nothing loaded from elsewhere. Files go into `downloads/`. Misa checks each
   against its checksum and moves it into place. Unfinished, damaged and missing files are named and never used; parts that are complete can be installed first.
3. ComfyUI and PyTorch are a program and many packages, so the page shows the commands instead. Setup asks before it fetches these itself.
4. Found while trying it: one busy reply (429) from Hugging Face stopped the whole list. The link is now listed anyway and the checksum looked up later.
Proof: two new tests (right, cut, damaged, missing file, busy site, no network needed once the files are there); the real list made; the printed commands run on a processor and
accepted by Misa; the real Godot zip downloaded by hand, checked and installed.
Limits: the ROCm command was not run (no AMD card here). By hand it fetches the libraries of every AMD generation, several GB more than Misa's own way.

## Round 52 (2027-01-02, 0.2.0-alpha.13, refused update and wrong picture model)
1. Menu 7 in alpha.10 refused the new version on the owner's PC: seven test files failed. Cause: they need SciPy and, unlike the other files, did not
   skip without it. Updates run the tests with the system's Python; only ComfyUI's Python in the Misa folder is sure to have SciPy. Reproduced: a
   Python with NumPy and Pillow only gives the same seven files and the same test names. Fixed in the tests, which the old updater takes from the new version.
   The faults were in the tests only: character making uses ComfyUI's Python, Blender and Godot, none of which changed.
2. Setup saved the last file of a download set as the picture model, for Qwen-Image-Edit its VAE. Now the first, the model. A saved VAE or text
   encoder is replaced by the model of its set when settings are read, or cleared when that model is not there.
3. Found while checking: with such a helper file saved as the model, working out the start options stopped with an error, so the ComfyUI GUI, background
   server and settings menus could stop. 3D work does not use that model and was not affected. Now a file without a model family counts as no model.
4. Found while checking: on a PC whose Python has no NumPy at all, 26 more test files failed, so the update would be refused there too. They now skip.
Proof: two new tests (three sets; repair of saved settings; helper file as model); alpha.10's own updater, on Python 3.14 with NumPy and Pillow only,
tested this version and installed it (311 s); the whole suite passes on three Pythons: complete, NumPy and Pillow only (3.14), and bare.
Not explained: the owner's GPU check shows fp32 matrix speed far below fp16. The 3D models run in fp16/bf16, and the 3D test itself was fast, so nothing was changed.
