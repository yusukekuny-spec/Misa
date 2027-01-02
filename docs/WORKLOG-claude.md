# Work log
- 2026-12-19: review round 4 from the owner's first real models. Several-figures check (turnaround sheets) with
  the first figure used instead; previews in true colours (Standard view, softer lights); FIRST-RUN and
  TROUBLESHOOTING picture advice (one figure, subject 1000 px or more, characters 40,000-60,000 triangles).
- 2026-12-19: review round 5. Pixal3D engine (single picture + MoGe, multi-view), turnaround sheets as views,
  `--engine3d`, starter sets with Hugging Face checksums; research doc; face paint-back prototyped (backlog).
- 2026-12-19: review round 6. Views as `name_front/_left/_back/_right` files, a folder or a zip; the image-AI prompt
  in Misa (`--picture-prompt`, menu 9 -> P, docs/PICTURE-PROMPT.md).
- 2026-12-19: review round 7. ZIP copies update themselves (git adoption at the matching published commit),
  private-repo sign-in kept in config/, safe.directory for folders moved between PCs; docs/CAPABILITIES.md.
- 2026-12-19: fix for the owner's menu 7 -> 1 ResolutionImpossible on AMD: `fix_rocm_metadata` points the
  one-card PyTorch's `rocm[device-all]` requirement at the installed card set. Checks: the real torch
  2.15.0+rocm10.0 one-card venv here, `pip install --dry-run -r ComfyUI/requirements.txt -c <torch pins>` failed
  exactly like the owner's (backtracking into pydantic) before and resolved after; new real-pip test
  RocmMetadataAfterOneCard; `python3 tests/run_tests.py misa.py` all pass.

## 0.1.14
- 2026-12-26: review round 22. Clean quads for generated characters: lost parts are mended, the head and hands are
  remeshed bigger, texture layers no longer overlap, capes are not cut. Checks: see REVIEW_LOG round 22.

## 0.1.6
- 2026-12-24: review round 13. Misa for other programs (Fyia): `--jsonl`, `--cancel`, exit codes 4 and 130, `docs/ADDON.md`.
  Checks: full suite 289 pass; `tests/real/run_addon.py` with real Godot, ComfyUI and Blender passes; rig check passes.
  (0.1.5 is the rigging work in its own pull request.)

## 0.1.5
- 2026-12-24: review round 12. Rigging: quads and smooth cloth for robes and skirts, arms that touch the body are cut
  free, finger bones (15 per hand, 12 with four fingers), cleaner baked maps. Checks: full suite passes; real Blender
  5.3.1 + Godot 4.8 rig check passes for 22 test figures (details and what ran on which build: REVIEW_LOG round 12).

## 0.1.3
- 2026-12-19: review round 10. Small subjects upscaled 4x (Real-ESRGAN) before 3D. Checks: full suite 275 pass;
  real ComfyUI graph check bad 0.

## 0.1.2
- 2026-12-19: review round 9. Character preset (detected standing figure, `--kind`, setting *3D: kind of asset*).
  Checks: full suite 273 pass; real Blender + Godot QA pass at 1.80 m; real ComfyUI character graphs bad 0.

## 0.1.1
- 2026-12-19: review round 8 (independent review): QA fails closed and is bound to the game file's SHA-256, Godot exit
  codes, GLB reference checks, strict `--engine3d`, engine-aware GPU check, unknown free memory, bounded view zips
  (one set), update needs tests, pinned 3D model commits. Checks: full suite 266 pass; real Blender + Godot QA PASS;
  real ComfyUI graphs bad 0.

## 0.1.0
- 2026-12-19: repository created. Imported Aria 1.1.0 (commit da0e77d) and renamed it to Misa (`misa.py`,
  `misa.sh`, `Misa.desktop`, all names and texts). Version set to 0.1.0. Aria's history files (REVIEW_LOG, WORKLOG,
  BACKLOG, DONE_CRITERIA, changelog) were not carried over; they stay in the Aria repository. New README, CLAUDE.md,
  DONE_CRITERIA.md (0.1 = picture to Godot-ready GLB), BACKLOG.md and the Misa decisions in NOTES-claude.md.
  Check: `python3 tests/run_tests.py misa.py` -> all 193 inherited tests pass.
- 2026-12-19: the 3D layer. Menu 1 Picture to 3D, menu 4 Pictures (prompt to 3D, pictures, workflows), menu 6 Godot
  and Blender; custom nodes moved into Manual Settings. TRELLIS.2 set detected by header keys (5 roles), starter
  download, `build_graph3d` from ComfyUI's template, memory ladder + hipBLASLt + INT8 fallbacks (remembered per PC),
  stdlib GLB reader, portable Blender (blender.org, SHA256) and Godot (GitHub release, SHA512) with update and
  rollback, embedded Blender clean-up/preview script and Godot import-check script, `qa.json` verdicts, Godot project
  hand-off, `--make3d/--prompt3d/--send/--recheck/--install-tools/--godot-project`, 3D status/report/health lines,
  first start with 4 questions, GPU check with a timed TRELLIS.2 run, Blender's clean-up + render device and Godot's import of the result, uninstall and free
  space know about Blender/Godot.
  Checks: `python3 tests/run_tests.py misa.py` -> all pass (222 tests: 193 inherited, some adapted to the new menu, + 29 new in test_3d.py);
  `tests/real/validate_graphs.py` -> bad 0 (16 3D variants); `tests/real/run_postprocess.py` with real Blender 5.3.1 +
  Godot 4.8 -> QA PASS; `install_tool` for both tools from the real servers:
  `A.PATHS.reset("/tmp/toolinst"); A.install_tool(A.Settings(), "blender"); A.install_tool(A.Settings(), "godot")`.
- 2026-12-19: ROCm 10 PyTorch with only the card's GPU libraries (`install_torch_one_card`, saves about 6 GB of
  download on a 7900 XTX), and a Free disk space item for installs that have all of them. Found during the owner's
  first install. Checks: real install of torch 2.15.0+rocm10.0 with `rocm-sdk-device-gfx1100` only (pip check clean);
  real removal of an extra target; `python3 tests/run_tests.py misa.py` all pass (226).
- 2026-12-23: 0.1.4, review round 11. Rigged characters (`RIG_SCRIPT`, `rig_asset`, `--rig`, menu 6), quad mesh, idle/walk/run,
  Godot bone map on send; clean-up no longer drops UV patches as floaters. Checks: `tests/run_tests.py`,
  `tests/real/run_rig.py` (new) with real Blender 5.3.1 + Godot 4.8. The test bodies came from the `anny` package on
  PyPI (Apache 2.0), not kept in the repository; the four built-in figures are made by `tests/real/rig_figure.py`.
- 2026-12-23: review round 14. PC test kit in `tests/pc/` (no version change). Checks: full suite; two rehearsals with real Blender + Godot.
- 2026-12-26: 0.1.7, review round 15. Pixal3D set download fixed (missing `models/geometry_estimation`). 0.1.5 and 0.1.6
  are the rigging and Fyia pull requests, still open then. Checks: full suite passes.
- 2026-12-26: 0.1.8, review round 16. View sets use Pixal3D multi-view without MoGe, the menu offers its download, the
  texture takes the pictures' colours (and detail with multi-view), larger previews. Checks: `tests/run_tests.py`,
  `tests/real/run_pictures.py` (new), `tests/real/validate_graphs.py`, real Blender 5.3.1 + Godot 4.8 on the owner's sana_rill_001.
- 2026-12-26: review round 17. Pull requests 2, 3, 4 and 6 merged together as 0.1.8. Checks: full suite; rig, pictures, graph and
  add-on checks with the real programs (details: REVIEW_LOG round 17).
- 2026-12-26: 0.1.10, review round 18. Multi-view pictures are painted whole after being lined up; a bad quad attempt no longer
  ends the others. (0.1.9 is the model download pull request.) Checks: full suite, `run_pictures.py`, the owner's model.
- 2026-12-26: 0.1.11, review round 19. A changed `Misa.desktop` no longer blocks Misa's own update. Checks: full suite.
- 2026-12-26: 0.1.12, review round 20. Model check names missing/unfinished files per 3D set, menu 1 takes a folder of views,
  menu 5 crash fixed. 0.1.9 was never published. Checks: full suite.
- 2026-12-26: 0.1.13, review round 21. Pictures are painted into small creases; checked on three characters. Checks: full suite,
  `run_pictures.py`, the owner's courier and teal models.
- 2026-12-31: 0.2.0-alpha.7, review rounds 23 to 34. Work through the Alpha 6 handover. In the engine: reversed relief turned upright in the
  clean-up, views and results of a 3D job checked for their place. Optional tools on a copy: face repaint, moving eyes and shapes, composing,
  swinging ponytail, scalp and hairstyle swap, levels, identity records, shared clips, fresh import, clipping, paired pictures.
  Checks: full suite; real ComfyUI 0.50.0, Blender 5.3.1 and Godot 4.8 (see REVIEW_LOG round 34).
- 2026-12-31: 0.2.0-alpha.8, review rounds 35 to 39. The owner said the eyes had lost quality: they now come from the picture. Hair regions, single
  locks, face points on other characters, lineage record. `misa.py` changed in its version only. Checks: full suite; Godot 4.8 (REVIEW_LOG round 39).
- 2026-12-31: 0.2.0-alpha.9, review rounds 40 to 46. The owner asked for every objective of the handover. Characters from separate pieces, garments and
  hairstyles that swap, a second body, compatibility table, large movements, finer cameras with a proof, face points from the side, shape fitting,
  frame times, a wider PC kit, a list of permitted uses and a rehearsal of training. `misa.py` changed in its version only. Checks: full suite;
  Godot 4.8 (REVIEW_LOG round 46).
- 2027-01-02: 0.2.0-alpha.13, review round 52. The update from alpha.10 was refused on the owner's PC: seven test files needed SciPy, which a
  system Python need not have. Also: setup saved the VAE of a set as the picture model.
- 2027-01-01: 0.2.0-alpha.12, review round 51. The owner asked for a way to download everything by hand, because the setup did not look trustworthy.
  Checks: full suite; the printed commands and a hand-downloaded Godot run for real on a processor.
- 2027-01-01: 0.2.0-alpha.11, review round 50. First setup on the owner's PC looked frozen: progress, full sizes, resumed downloads and the unfinished
  queue repaired in `misa.py`. Checks: full suite.
- 2027-01-01: 0.2.0-alpha.10, review round 49. The owner sent pictures of seven more characters. Face point finder repaired, message for a zip of zips,
  training dropped by the owner. In `misa.py`: version and that message. Checks: full suite.
- 2027-01-01: review round 48, no version change. Cheeks of the private character (private files only).
- 2027-01-01: review round 47, no version change. Neck of the private character corrected (private files only). New `docs/CHANGES-0.2-alpha7-9.md` lists every
  change since Alpha 6. Checks: full suite; Godot 4.8 on the rebuilt files.
