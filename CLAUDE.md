# Misa - notes for Claude

Misa is Aria 1.1.0's engine plus a 3D layer (TRELLIS.2 in ComfyUI, portable Blender, portable Godot, GLB for Godot).
Read `docs/DEVELOPING.md` before changing `misa.py` (map, rules, tests, pitfalls), `docs/NOTES-claude.md` for the
decisions and what is verified, and `DONE_CRITERIA.md` for what the current milestone needs.

- Keep the single-file, standard-library design, the numbered menu and the shared CLI flags of Airi/Nana/Aria.
- Self-contained (owner, 2026-12-19): everything Misa needs (ComfyUI, its Python, Blender, Godot, models) lives in the
  folder. Never install into or change the system; downloads are https, checksum-verified, and ask first.
- Linux + AMD (ROCm) first, NVIDIA and CPU-only second. Windows/macOS not without the owner's go-ahead.
- Run `python3 tests/run_tests.py misa.py` before every commit; after engine/server/API/graph changes also run the
  real-ComfyUI check described in DEVELOPING.md.
- Never ask the owner to run tests on their PC; test here, document the rest. The one owner-run check is
  `./misa.sh --gpu-check` (a real GPU cannot be tested here): ask for its log, nothing more.
  Exception: when the owner asks for a PC test run, use the kit in `tests/pc/` (see its README).
- Record every review round with its proof in `REVIEW_LOG.md`, and each version in `docs/WORKLOG-claude.md`.
