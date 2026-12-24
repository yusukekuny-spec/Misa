# Running Misa from another program

For an add-on such as Fyia's Godot plugin (Misa 0.1.6 and newer, Linux). The other program starts `misa.sh`, reads one
JSON object per line, and gets a last line that says what was made or what went wrong.
`tests/real/addon_client.gd` is a small working client in GDScript.

## The command
```
<Misa folder>/misa.sh --make3d PICTURE --jsonl --send --godot-project PROJECT [--name NAME] [--size-m METRES]
      [--kind auto|character|object] [--faces N] [--texture-size 512|1024|2048|4096] [--res 512|1024|1536|2048]
      [--no-texture] [--no-rig] [--seed N] [--engine3d pixal3d|trellis2]
```
- Give absolute paths: Misa runs in its own folder. In Godot, `ProjectSettings.globalize_path("res://")` is PROJECT.
- PICTURE is a picture of one object (.png, .jpg, .webp, .bmp), or a folder, a zip or `NAME_front.png` with views.
- `--prompt3d "a wooden chest" [--count N]` instead of `--make3d` starts from words. It needs a picture model in Misa,
  makes N pictures (4 unless told otherwise) and uses the first, so `--count 1` is the quickest.
- `--send` copies the model to `res://assets/misa/` in PROJECT. A different file with the same name is never
  overwritten; the new one gets `_v2`. With `--jsonl`, PROJECT counts for this run only and is not saved in Misa.
- `--jsonl` also works with `--recheck ASSET`, `--rig ASSET [--send]`, `--send ASSET`, `--install-tools` and `--cancel`.
- Misa never asks a question in this mode. If its own Blender or Godot is missing, it downloads it (about 400 and 70 MB).
  It does not install ComfyUI or the 3D models: that is done once in Misa itself.
- One job at a time per Misa folder. An open Misa window counts as one (exit code 3).

## Reading the output
Standard output has only JSON lines. Standard error has the same story as text for people, for a log. **Read both all
the time**, each in its own thread: a full pipe stops Misa. Ignore events and fields you do not know.

Every line has `event`, `seq` (1, 2, 3 ...) and `elapsed_s`.

| event | fields |
|---|---|
| `start` | `api` (1), `misa` (version), `pid` |
| `progress` | `stage`, `message`, and sometimes `step` and `steps`. Comes at least every 5 seconds while a job runs |
| `message` | `level` (`info`, `warning`, `error`), `text`. An `error` here is not the end: Misa may fix it and go on |
| `result` | always the last line, see below |

Stages, in order: `prepare`, `picture` (only with `--prompt3d`), `start_engine`, `generate`, `clean_up`, `godot_check`,
`rig` and `rig_check` (characters), `send`, `finish`. `install_tool` can come before `clean_up` or `godot_check`. After
a problem Misa fixes by itself, `start_engine` and `generate` come again. `step`/`steps` count one part of the work and
start again for the next part, so they are not a percentage of the whole job. For a number that only grows, use `seq`.

## The result
```json
{"event": "result", "seq": 58, "elapsed_s": 191.2, "ok": true, "status": "done", "exit_code": 0,
 "asset": "chest_001", "asset_dir": "/.../assets/chest_001", "glb": "/.../exports/chest_001.glb", "rigged_glb": null,
 "previews": ["/.../previews/chest_001_front.png"], "qa": {"verdict": "pass", "fails": [], "warnings": []}, "rig": null,
 "godot": {"file": "/.../assets/misa/chest_001.glb", "res_path": "res://assets/misa/chest_001.glb"}, "error": null}
```
- Place `godot.res_path` in the scene, after Godot has imported it (`EditorInterface.get_resource_filesystem().scan()`).
  For a character that is the rigged file. If the rig failed, it is the plain model and `rig.verdict` is `fail`.
- `qa.verdict` is `pass`, `pass with notes` or `fail`; the notes are in `qa.warnings`.
- ComfyUI has been stopped when this line arrives, so the graphics card's memory is free again. (If the owner
  keeps ComfyUI running from Misa's menu 3, it stays.)

`error` is `{"code", "message", "help"}`; `help` says what the owner can do and may be empty.

| exit code | `status` | meaning | `error.code` |
|---|---|---|---|
| 0 | `done` | made, checked and sent | |
| 1 | `failed` | could not do it | `not_installed`, `models_missing`, `engine_old`, `engine_start`, `bad_picture`, `memory`, `no_project`, `not_sent`, and others |
| 2 | `usage` | wrong command line | `usage`, `no_project` |
| 3 | `busy` | Misa is open or already working | `busy` |
| 4 | `quality_failed` | a model was made but failed its check; it was not sent | `quality_failed` |
| 70 | `crashed` | a bug in Misa | `crash` |
| 129, 130, 143 | `cancelled` | cancelled | `cancelled` |

Show `message` and `help` for a code you do not know. No `result` line at all means that Misa was killed, or that
`misa.sh` could not start it (standard error says why).

## Cancelling
Run `<Misa folder>/misa.sh --cancel PID` with the `pid` from the `start` event. It stops the job, ComfyUI and Blender,
returns when everything has ended (usually a few seconds, at most about 45), and exits 0. The job itself still sends its
result line. A model that was already generated is kept, and `--recheck ASSET` finishes it; otherwise nothing is left.

- Sending SIGTERM to the process does the same. The started process is Misa itself, not a shell around it.
- **Godot's `OS.kill()` is a hard kill** that gives Misa no chance to stop ComfyUI. Use `--cancel`; it also clears up
  after a hard kill.
- If the other program disappears (Godot closes or crashes), Misa notices within 5 seconds and cancels itself.
- `--cancel` never closes a Misa window or stops an update.

## Time limits
A model takes minutes, and the first one after a start takes longer. Count the time since the last line, not the
whole run: 30 seconds without a line means something is wrong.
