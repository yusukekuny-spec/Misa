# Developing Misa

Everything a future maintainer (human or Claude) needs to change Misa safely. Companion files: `TROUBLESHOOTING.md`
(symptom -> cause -> fix), `NOTES-claude.md` (decisions, what is verified and what is not, open items).

`misa.py` is one file (stdlib only, about 4,500 lines, portable on a drive, nothing to install). Version: `MISA_VERSION`.
It is Airi's design with ComfyUI as the engine; where the two match, the same rules apply.

## Map of misa.py (banner comments, top to bottom)
| Section | What lives there |
|---|---|
| Paths | `Paths`/`PATHS` (every folder), `RT` (all mutable runtime state), constants, `DEFAULT_SETTINGS`, `Settings` |
| Small UI helpers | colours, `info`/`warn`/`ask`/`yes`, `dbg` (logs/misa-debug.log), JSON read/write (`*.corrupt-<time>`), profiles |
| Hardware detection | CPU/RAM/GPU/VRAM from the OS (sysfs, lspci, nvidia-smi, KFD gfx target), `pick_gpu` (PyTorch's view wins once known), `auto_backend` |
| Model files | safetensors header reader, `FAMILIES` table, `detect_family`, `classify_component` (text encoders / VAEs by shape), `companions`, `model_problem` |
| Auto-tune (planner) | `compute_plan`: launch flags, weights precision, memory mode, picture size, tiled decode, sampling. Pure function of settings + hardware + model facts |
| Network | `http_open` (the only URL opener; https for remote, `local=True` for our ComfyUI, never through a proxy), `download` (SHA256), `safe_extract`, `git_cmd`, `latest_comfy_tag` (git ls-remote) |
| Engine | Python choice (venv from system Python, or portable python-build-standalone), PyTorch per backend (`TORCH_INDEXES`), requirements, `checkout_comfy` (release tags), `probe_torch`, `install_engine` |
| Server management | `build_server_cmd` (only options this ComfyUI knows: `comfy_has_flag` reads its cli_args.py), start/stop, ownership (`_is_our_server`), `classify_failure`, `start_with_recovery` |
| API client | `api`, `queue_prompt`, `wait_result` (polls /history), `output_files`, `MemSampler` |
| Workflows | `build_graph` (API-format graph per family), `graph_problems`, `load_user_workflow`, `fill_workflow` |
| PNG | `png_read`/`png_write` (stdlib), `image_is_blank`, `psnr` |
| Generating | `prepare_model`, `generate_once` (self-adjusts once per failure kind, remembers fixes), `memory_fallback` |
| 3D layer (before "Menu actions") | `ROLES_3D`/`info_3d`/`scan_3d`/`models_3d` (TRELLIS.2 set by header keys), `compute_plan3d` (pure), `build_graph3d` (mirrors ComfyUI's `3d_pixal3d_trellis2_image_to_model` template, TRELLIS.2 branch; node ids 1-41), `memory_fallback3d`, `ready_3d`, `make_3d` (retry loop: memory ladder, hipBLASLt off, INT8 -> bf16; `remember_fix(scope="3d")`), `glb_info` (stdlib GLB reader), Blender/Godot install (`latest_blender`, `latest_godot`, `install_tool`, `rollback_tool`, `tool_env`), `BLENDER_SCRIPT` / `RIG_SCRIPT` / `GODOT_CHECK_SCRIPT` (embedded, written to `data/`), `run_blender`, `godot_check`, `finish_asset` (QA verdict), `rig_asset`/`rig_state` (characters), `send_to_godot`, `prompt_to_3d`, `act_make3d`/`act_pictures`/`act_godot` |
| Other programs (`Events`, `LogText` after `RT`; `note_job`, `cancel_job` before `parse_cli`; `job_result`, `end_events`, `run` at the end) | `--jsonl`, `--cancel`, exit codes; the contract is `docs/ADDON.md` |
| Menu actions | generate, GUI, server, workflows, models (+ starter downloads, `download_starter`), custom nodes |
| Updates | `update_engine` (test, speed check, rollback), `update_misa` (git origin, `gate_candidate`), versions/rollback, `check_updates_background` |
| Tune | `tune_candidates`, `tune_measure`, `act_tune` |
| Self-test, status, report, settings, main | `act_selftest`, `health_findings`, `build_report`/`redact_report`, `SETTING_ROWS`, `MENU`, `parse_cli`, `main` |

### Tools beside `misa.py`
Optional, started by `misa.sh --<name>`, need NumPy/SciPy/Pillow, work on a copy into a new folder. Instructions: `docs/refinement.md`.

| File | Task | Shares |
|---|---|---|
| `refine.py` | GLB reader and writer (`Model`), splitting parts, weight correction | used by all |
| `face_probe.py`, `calibrate_views.py` | software rasterizer, cameras | `face_paint`, `paired_views` |
| `face_paint.py`, `normal_rebuild.py` | face colour from the front picture; relief from the raw model | |
| `live_eyes.py`, `expressions.py` | eyeballs, lids, brows, smile, clip `face-check` | `add_mesh` |
| `compose.py`, `check_combined.gd` | all layers in one file; check in a displayed Godot | |
| `suggest_landmarks.py` | face points on a front picture, kept apart from corrections | `pupil_pair`, `features`, `score` |
| `lineage.py` | one read-only record of pictures, settings, files and steps | `job`, `step`, `record` |
| `hair_regions.py` | hair, accessories and unsure triangles by colour, connection and place | `regions`, `cut` |
| `hair_locks.py` | free hanging locks with name, root and line, each its own mesh | `find`, `check` |
| `hair_sway.py`, `hair_sway.gd`, `check_sway.gd` | ponytail bones, Godot script, check | `skull`, `tail` |
| `hairstyle.py` | scalp and hairstyle swap | `binds`, `skinning`, `middle` |
| `lod.py`, `lod.gd`, `check_lod.gd` | lighter levels, switching, check | `distance` |
| `identity.py`, `motion.py`, `clipping.py` | same person, shared clips, crossings | `Rig` |
| `fresh_import.py`, `inventory.gd` | import into an empty Godot project | |
| `paired_views.py` | matching colour, depth, normals, masks | |
| `assemble.py`, `outfits.py` | characters from pieces with roles; swap, fit, compatibility table | `Character`, `pieces` |
| `deformation.py` | large turns and clips: folds, stretch, joints, seams | `turned`, `stress` |
| `camera_proof.py`, `fit_views.py` | camera search against known answers; face outline fitted, judged on kept-back pictures | `surface`, `fields` |
| `record_motion.gd`, `measure_speed.gd` | bones as Godot moved them; frame times | |
| `pools.py`, `hair_pilot.py` | what a picture may be used for; rehearsal of training | |

## Rules that keep it maintainable
- **Folders:** only through `PATHS`. Tests call `PATHS.reset(tmp)`.
- **Settings:** a new option needs an entry in `DEFAULT_SETTINGS` (and `SETTING_CHOICES` / `SETTING_AUTO_OR_NUMBER` if it
  has fixed values), a row in `SETTING_ROWS` if the owner should see it, and a test. Unknown names raise `KeyError`.
  Per-model options go into `PROFILE_KEYS`.
- **Network:** only through `http_open()` / `download()` / `git_cmd()`. Remote is https only. Every download is
  SHA256-checked when a sum exists; an unverifiable one asks.
- **ComfyUI options:** pass a new launch option through `plan["launch"]`; `build_server_cmd` drops options the installed
  ComfyUI does not have, and `start_with_recovery` drops any it rejects at start.
- **Mutable state** lives in `RT`, not in module globals. `RT.overrides` is for this run only (never saved).
- **Read-only modes** (`--status`, `--report`, `--scan`) set `RT.read_only` and must write nothing (`save_json` refuses).
  A test guards this.
- **Never touch a ComfyUI Misa did not start.** Ownership = pid in state.json whose cmdline runs THIS folder's
  `bin/ComfyUI/main.py` on the recorded port. Anything else on the port is "foreign": Misa moves to the next free port.
- **Self-adjustments** go through `remember_fix()`: saved, remembered for the model, said once in plain words, and undone
  when they turn out not to help.
- **`docs/ADDON.md` is a promise to other programs.** Adding events, fields, stages or error codes is fine. Changing
  or removing one needs a higher `EVENTS_API`. Print for people as usual (`info`/`err`/`print` go to standard error
  there); give an `err` that ends a 3D job a `code=`, and a new slow step a `stage(...)`.
- **Blender and Godot run through `run_tool`**, so that a cancel ends them too.
- No `except Exception: pass`. Catch what you expect; log the rest with `dbg()`.
- No nagging: a message appears only when it changes what the owner should do.
- Reports must not contain user names, host names or full paths (`redact_report`).

## Tests (stdlib only)
    python3 tests/run_tests.py misa.py          # everything, exit 0 = pass (Misa's self-update runs this on a candidate)
    MISA_TARGET=misa.py python3 -W ignore -m unittest discover -s tests -p "test_planner.py"   # one file
- `test_planner.py`: what the planner SHOULD decide, argued by hand from the hardware. Add a case with every planner change.
- `test_models.py`: family and component detection from synthetic headers (`_load.py` has the header tables).
- `test_graph.py`: graphs per family (no dangling links, right nodes), workflow filling, PNG filters, failure classes.
- `test_flow.py`: a REAL Misa process against the fake ComfyUI: generate, `--out`, memory and black-picture self-fixes,
  unknown options, start failures, a foreign server, read-only modes, the instance lock, workflows, self-test, the
  background server.
- `test_menus.py`: every menu row through stdin.
- `test_update.py`: ComfyUI updates and rollbacks against a local git repository with tags (commit pinning, 48 h wait for
  automatic installs, power loss mid-update); Misa self-update from a local origin (good, broken, failing tests, local
  edits, rollback, the real misa.sh --rollback, update after a rollback).
- `test_tune.py`: Tune's candidates, reference picture, tie rule and saving (measurements replaced by fixed numbers).
- `test_gpucheck.py`: the GPU check's verdicts and the PyTorch choice over a hardware matrix (NVIDIA old/new drivers,
  Pascal..Blackwell, AMD permissions/builds, Intel Arc, Apple, CPU only).
- `test_firstrun.py`: the first start asks four questions, then installs, downloads the 3D set and the tools, ends in menu 1.
- `test_3d.py`: 3D model detection, plan, graph variants (no dangling links), memory ladder, GLB reader (good, cut,
  NaN, bad index, node transforms), asset ids, Godot hand-off, `finish_asset` with the fake tools (pass, Blender crash,
  Godot error, broken GLB), CLI checks; then REAL Misa processes: picture -> Godot project, memory ladder remembered,
  hipBLASLt off, INT8 -> bf16, broken GLB not sent, missing models, prompt to 3D, turnaround sheets (first figure,
  and Pixal3D multi-view), Pixal3D roles/graph/INT8 fallback. `Figures` runs FIGURES_SCRIPT with this Python's
  Pillow (skipped without it); flows that need it put a `.pth` to it into the fake venv.
- `test_rig.py`: the rig script's bones match the Godot bone map, `rig_state` fails closed (changed file, changed model,
  missing result), what is sent and its `.import`, finger bones only where they exist, a failed rig leaves the model alone, `--rig`.
  `QuadAttempts` runs the quad mending and the texture-overlap check of RIG_SCRIPT without Blender.
- `test_character.py`: FIGURES_SCRIPT's shape check on drawn pictures (characters with legs and in a robe, on white
  and transparent; crate, sword, bottle, tree are not), the preset filling only default values, remesh 1024 only at
  resolution 1024+, the upscale rule and its graph (nodes 45/46 feed the cut-out and crop); the real-process flow is `test_3d.Flow3D.test_a_standing_character_gets_the_character_settings`.
- `test_addon.py`: Misa run by another program, started through `misa.sh`: only JSON lines on standard output, progress
  at least every 5 s, the result line and exit code per outcome, `--cancel` during ComfyUI and Blender, a hard kill, a
  reader that disappears, an open menu left alone.
- `test_review011.py`: the 0.1.1 fixes: GLB references (dangling texture/image/mesh/child/material/scene, odd
  structures never raise), Godot exit codes (fake Godot `import_exit`/`check_exit`), unknown free memory, the GPU
  check naming Pixal3D, view zips (two sets refused, size/entry limits counted while unpacking, links, duplicate
  names), an update without tests refused, pinned Hugging Face commits. QA fail-closed and the strict `--engine3d`
  flow are in `test_3d.py`; also the model check's 3D sets and menu 1's folder of views; the one-card ROCm metadata fix with real pip in `test_gpucheck.RocmMetadataAfterOneCard`.
- `test_flow.py` also runs every flow again from a folder with spaces and non-English characters (`OddPathFlow`).
- `tests/fake/fake_comfy.py`: the fake ComfyUI (same options, same HTTP API, real PNGs, and real GLBs from
  `glb_tools.py` for graphs with SaveGLB, answered under "3d" like ComfyUI's SaveGLB). `fake_blender.py` and
  `fake_godot.py` stand in for the tools (`FAKE_BLENDER` / `FAKE_GODOT` environment JSON picks a failure). `mode.json` next to it changes
  what it does (see its docstring). `_load.make_root()` builds an Misa folder with it and a pip-less venv holding a
  stand-in `torch`.

- `test_pc.py`: the PC test kit (`tests/pc/`), a whole run against the fakes: update from the kit, every step, result
  zips without private paths, forced runs that leave the settings alone, refused updates.

### On the owner's PC
`tests/pc/` is a test run for the real card, driven by Claude Code there. `python3 tests/pc/make_kit.py OUT.zip` builds
the kit from `origin/main`; the owner pastes `PROMPT.md` and sends back the result zips. See `tests/pc/README.md`.

### Testing against the real ComfyUI
Unit tests and fakes hide real bugs. After a change to the engine, server, API or graph code, run the real thing:
1. A fresh folder with `misa.py`, then `./misa.sh --yes 7` (installs real ComfyUI + PyTorch).
2. A model: any real checkpoint, or the tiny random-weight SD 1.x checkpoint recipe in `NOTES-claude.md` (450 MB, makes
   flat-noise pictures but exercises the whole real pipeline).
3. `./misa.sh --generate "x" --steps 4 --size 256x256`, `--selftest quick`, `--selftest tune`, `--update` (check out an
   older tag in `bin/ComfyUI` first to see a real update).
4. After graph changes: `python3 tests/real/validate_graphs.py <empty dir> <that folder>` posts every family's graph
   (plain, tiled+LoRA, FLUX.2 klein/klein-base/dev) and 16 variants of the 3D graph to the real ComfyUI's validator
   and must end with `bad 0`. Note: ComfyUI's validator does not check combo values of the newer (V3) nodes (a bogus
   `placement_mode` passes), so it only proves node names, inputs and links.
5. After 3D graph or Blender/Godot changes: `BLENDER=<blender> GODOT=<godot> python3 tests/real/run_postprocess.py
   misa.py <that folder> <scratch dir>` runs Misa's exact mesh chain (nodes 30-40: remesh, decimate, smooth, unwrap,
   normal + AO bake, texture, SaveGLB) for real on the CPU from a dense test mesh (`misa_test_mesh.py`, copied into
   `custom_nodes/` for the run and removed after), then `finish_asset` with the real Blender and Godot. Takes about
   3 minutes; must print `QA PASS`. This proves the combo values the validator cannot.
6. After changes to `RIG_SCRIPT`: `BLENDER=<blender> GODOT=<godot> python3 tests/real/run_rig.py misa.py <scratch dir>`
   makes figures in six poses (one with its arms grown to the body, one in a robe) with known joints, rigs them through `rig_asset`, and measures joints, maps and skin
   stretch; must end with `RIG CHECK PASS` (one to three minutes per pose on 4 cores). Give it `.glb` files to try others, and
   look at `previews/*_rig_*.png`.
7. After changes to `do_pictures` (colours and detail from the pictures, in `BLENDER_SCRIPT`): `BLENDER=<blender>
   GODOT=<godot> python3 tests/real/run_pictures.py misa.py <scratch dir> <a raw .glb from assets/<id>/raw>`; must end with
   `PICTURES CHECK PASS` (about a minute). It needs numpy in the Python that runs it.
   Also after changes to how the clean-up imports or repaints textures: `BLENDER=<blender> GODOT=<godot> python3
   tests/real/run_relief.py misa.py <scratch dir> <the same raw .glb>` compares the relief before and after the clean-up;
   must end with `RELIEF CHECK PASS` (15 seconds; needs numpy, scipy and Pillow).
8. After changes to `--jsonl`, `--cancel` or how programs are started: `python3 tests/real/run_addon.py misa.py
   <that folder> <scratch dir>` lets the real Godot run Misa like an add-on (whole run, two cancels, a hard kill); about
   6 minutes; must end with `ADDON CHECK PASS`.
9. Blender/Godot downloads: `install_tool` in a scratch folder (see WORKLOG 0.1.0 for the exact call) downloads the
   newest of each, checks the published sum, and proves the program starts.

## How to add things
- **A model family:** detection rule in `detect_family` (keys and shapes; ComfyUI's `comfy/model_detection.py` is the
  reference), an entry in `FAMILIES` (native size, sampling, `needs`, `vae`, `loader`), a header table and cases in
  `tests/_load.py` / `test_models.py` / `test_graph.py`, a row in `docs/FIRST-RUN.md`. If its companions are new
  roles, teach `classify_component` and `ROLE_HELP`.
- **A planner rule:** the hand-reasoned case in `test_planner.py` first, then the code.
- **A Tune candidate:** `tune_candidates`, plus a case in `test_tune.py`.
- **A menu row:** `MENU` (keep numbering stable; the owner uses the numbers), a handler `(settings, hw)`, a row in
  `test_menus.py`, the `HELP` text and the README.
- **A failure class:** `FAILURES` (pattern + plain message), a case in `test_graph.py`, and what
  `start_with_recovery` / `generate_once` should do about it.

## Pitfalls
- ComfyUI's own advice is to run without extra flags; recent versions manage memory dynamically. The planner adds a flag
  only on clear evidence (no card, a tiny card, a display card's reserve); Tune decides the rest by measuring.
- `bin/ComfyUI/custom_nodes/` is untracked inside the git checkout: updates use `git fetch tag` + `checkout` in place so it
  survives. Never replace the folder.
- A venv records the absolute path of the Python it came from: moving the folder to another PC can break it. The engine
  check notices and offers Repair; the pip cache keeps that mostly offline.
- `/proc/<pid>/cmdline` can be empty right after a start: `_is_our_server` re-reads a few times.
- The fake ComfyUI is fast; real first pictures include model loading (seconds to minutes). Timeouts are generous.
- `pick_gpu` merges PyTorch's device view with the OS view (display flag, gfx target); keep both.
- ComfyUI's LoadImage MASK is `1 - alpha`; ImageCropToMask wants the object = 1. Hence `InvertMask` (node 41) when the
  picture's own transparency is used (ComfyUI's template feeds the raw mask there; that looks like a template bug).
- DynamicCombo inputs (RemeshMesh `sign_mode`) are sent flat in API format: `"sign_mode": "solid", "sign_mode.fill": 20.0`.
- Blender: `obj.bound_box` is stale after `data.transform()`; measure from vertex coordinates. Blender and Godot run
  with `tool_env()` (XDG_* and BLENDER_USER_RESOURCES inside `data/tool-home/`) so nothing lands in the home folder.
- A 3D self-fix is per PC (state `fixes_3d`), not per picture model: `remember_fix(..., scope="3d")`.

## Releasing
Updates run the tests with the owner's system Python, which may lack NumPy, Pillow or SciPy. Test files that need one must skip without it. Before
each release also run the suite with a `python3 -m venv` Python that has none of them, and one with only NumPy and Pillow.
1. Bump `MISA_VERSION`. 2. `python3 tests/run_tests.py misa.py`, and the real-ComfyUI run above when engine code changed.
3. Update `docs/WORKLOG-claude.md`, the changelog in `docs/FIRST-RUN.md`, and `README.md` if what Misa does changed.
4. Commit (messages end with the session's attribution trailers) and push `main` of `yusukekuny-spec/Misa`. Installed
   copies that are git clones pick it up through menu 7 -> Misa (after their own test run).
