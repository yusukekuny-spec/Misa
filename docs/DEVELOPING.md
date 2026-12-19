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
| Menu actions | generate, GUI, server, workflows, models (+ starter downloads), custom nodes |
| Updates | `update_engine` (test, speed check, rollback), `update_misa` (git origin, `gate_candidate`), versions/rollback, `check_updates_background` |
| Tune | `tune_candidates`, `tune_measure`, `act_tune` |
| Self-test, status, report, settings, main | `act_selftest`, `health_findings`, `build_report`/`redact_report`, `SETTING_ROWS`, `MENU`, `parse_cli`, `main` |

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
- `test_firstrun.py`: the first start asks three questions, then installs and downloads together, ends at the prompt.
- `test_flow.py` also runs every flow again from a folder with spaces and non-English characters (`OddPathFlow`).
- `tests/fake/fake_comfy.py`: the fake ComfyUI (same options, same HTTP API, real PNGs). `mode.json` next to it changes
  what it does (see its docstring). `_load.make_root()` builds an Misa folder with it and a pip-less venv holding a
  stand-in `torch`.

### Testing against the real ComfyUI
Unit tests and fakes hide real bugs. After a change to the engine, server, API or graph code, run the real thing:
1. A fresh folder with `misa.py`, then `./misa.sh --yes 7` (installs real ComfyUI + PyTorch).
2. A model: any real checkpoint, or the tiny random-weight SD 1.x checkpoint recipe in `NOTES-claude.md` (450 MB, makes
   flat-noise pictures but exercises the whole real pipeline).
3. `./misa.sh --generate "x" --steps 4 --size 256x256`, `--selftest quick`, `--selftest tune`, `--update` (check out an
   older tag in `bin/ComfyUI` first to see a real update).
4. After graph changes: `python3 tests/real/validate_graphs.py <empty dir> <that folder>` posts every family's graph
   (plain, tiled+LoRA, FLUX.2 klein/klein-base/dev) to the real ComfyUI's validator and must end with `bad 0`.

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

## Releasing
1. Bump `MISA_VERSION`. 2. `python3 tests/run_tests.py misa.py`, and the real-ComfyUI run above when engine code changed.
3. Update `docs/WORKLOG-claude.md`, the changelog in `docs/FIRST-RUN.md`, and `README.md` if what Misa does changed.
4. Commit (messages end with the session's attribution trailers) and push `main` of `yusukekuny-spec/Misa`. Installed
   copies that are git clones pick it up through menu 7 -> Misa (after their own test run).
