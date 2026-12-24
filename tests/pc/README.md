# Test kit for the real PC

What cannot be tested without the owner's graphics card, in one run that Claude Code on that PC drives.
The owner asked for this on 2026-12-23; otherwise the only check asked of the owner stays `./misa.sh --gpu-check`.

- `pc_test.py`: the run. `check`, `start` (background, goes on where it stopped), `wait`, `status`, `stop`, `pack`.
- `PROMPT.md`: what the owner pastes into Claude Code there.
- `pictures/`: the owner's Sana turnaround sheet, and its front figure alone.
- `make_kit.py OUT.zip`: packs all of this with the published Misa (a PC not signed in to the private repository
  can still be updated). Build it again after every change on `main`: `python3 tests/pc/make_kit.py OUT.zip`.

| Step | Proves |
| --- | --- |
| update | Misa's own update on that PC; if it cannot reach the repository, the kit's copy is installed under the same rules |
| models | Pixal3D, multi-view and upscaler files there (downloads what is missing, checksums) |
| gpu_check | `--gpu-check` with Pixal3D |
| sana | Pixal3D from one picture at the automatic resolution, rigged. Its picture, GLB and spec.json feed face paint-back |
| sana_views | Pixal3D multi-view from the turnaround sheet, rigged |
| sana_1024, sana_1536 | time, memory peak and detail per resolution, same seed (for Tune for 3D) |
| sana_trellis2 | the same picture and seed with TRELLIS.2 |
| mine_* | any picture put into `my-pictures/` |

The forced runs (1024, 1536, TRELLIS.2) put Misa's settings back afterwards, so a memory fix they trigger is recorded but
not kept. New assets are named `pc_*`; nothing else in the Misa folder changes. Results: `run/misa-pc-results-*.zip`
(home folder and sign-ins removed from the texts; about 25 MB each), the first one has everything but the other models.
