# Every change from Alpha 6 to Alpha 9

Misa 0.2.0-alpha.6 to 0.2.0-alpha.9, 2026-12-31 to 2027-01-01. The starting point is the handed-over Alpha 6 (commit `d8dd111`). Earlier versions
are described in `REVIEW_LOG.md`, rounds 1 to 22, and in `docs/WORKLOG-claude.md`.

Chapters 1 to 10 explain the changes. Appendices A to G list them one by one: every function, Godot script, test, file, commit, command line and
review round. The appendices are made from the source and the Git history, so nothing is left out by hand.

**Contents**

1. In short
2. What you notice as a user
3. The main program, `misa.py`
4. The launcher, `misa.sh`
5. New tools, one by one
6. Changed tools
7. Godot scripts
8. The PC test kit
9. Tests and checks
10. Documents, rules kept, things tried and dropped, known limits
- Appendix A: every new or changed function
- Appendix B: every function of the Godot scripts
- Appendix C: every test
- Appendix D: every file with lines added and removed
- Appendix E: every commit
- Appendix F: command line of every new tool
- Appendix G: the review log, word for word

## 1. In short

| | Alpha 7 | Alpha 8 | Alpha 9 |
|---|---|---|---|
| Theme | repair the face, make a generated character usable in a game | eyes as in the picture, hair told from clothes | characters from separate pieces, proofs, graphics card kit |
| `misa.py` | three changes | version number only | version number only |
| New tools | face_paint, face_probe, face_compare, normal_rebuild, evidence, live_eyes, expressions, compose, hair_sway, hairstyle, lod, identity, motion, fresh_import, clipping, paired_views | hair_regions, hair_locks, lineage | assemble, outfits, deformation, camera_proof, fit_views, pools, hair_pilot |
| Changed tools | capture_character, character_review, refine | suggest_landmarks, live_eyes, face_paint, character_review | calibrate_views, suggest_landmarks, clipping, lod, hair_sway, fresh_import |
| Review rounds | 23 to 34 | 35 to 39 | 40 to 47 |

Two things reach every new character without being asked: the corrected relief and the check that each picture reaches its place. Everything else is
optional, works on a copy, needs a new output folder, and never replaces a character.

## 2. What you notice as a user

- **New characters are lit correctly.** The small relief (normal map) was read upside down. For a character you already have: menu 6, check it again,
  then rig it again, or `./misa.sh --recheck ASSET`.
- **A 3D job with pictures in the wrong place does not start.** You get one clear message. Two identical views give a warning, not a refusal, because
  that is normal for a crate.
- **21 new commands** start with `./misa.sh --`. See chapter 4.
- **The numbered menu, your settings, models, workflows and saved characters are unchanged.** No setting was added, renamed or removed.
- **No new download and no change to your system.** The optional tools need NumPy, SciPy and Pillow in the Python that starts Misa; one step of the
  training rehearsal needs PyTorch, which Misa's own Python has.

## 3. The main program, `misa.py`

134 lines added, 3 removed. It is still one file on the standard library.

### 3.1 Relief the right way up
- **Problem.** ComfyUI's baked normal map has its own tangents, whose second direction runs down the picture. Blender drops these tangents when it
  imports a file and assumes the usual direction. Every bump on nose, lips and cheeks was lit from the wrong side, in Blender and in Godot.
- **Change.** Inside `BLENDER_SCRIPT`, `do_import()` now calls the new `stand_relief_up()` right after the import. It asks the new
  `reversed_relief(path)`, which reads the file's own tangents and lets every triangle vote: does this map run the usual way or the other way?
- **Rule.** A map counts as reversed when more than nine times as many triangles say "reversed" as "usual". Then its green channel is turned
  (`1 - value`), once per picture. If one file has maps of both kinds, or a layout the check cannot read, nothing is changed and the report says so.
- **Report.** The clean-up report has a new number, `relief_turned`.
- **Proof.** On a real raw character the agreement with the raw model rose from 0.013 to 0.998 (`tests/real/run_relief.py`). Four tests in
  `tests/test_relief.py`.

### 3.2 Every picture in its place
- **`graph_views3d(graph)`** is new. It follows the links of a finished ComfyUI job backwards and returns which picture reaches which view.
- **`check_views3d(views)`** is new. It refuses unknown view names, a missing front and a set with one view only, and returns pairs that are one
  picture, compared by checksum.
- **`_make_3d(...)`** uses both: a warning for equal pictures, and a comparison of the job with the wanted pictures before anything starts. If they
  differ it stops with code `bad_picture` and the message "The 3D job would not get every picture in its place. Nothing was started."
- **Limit.** Names cannot show that a left picture was saved as right. The kit for the graphics card tests that.

### 3.3 Detailed and game model cannot change places
- **`reconstruction_outputs(entry, master)`** compared only whether both results are the same file on disk. It now also compares their content, and
  checks that the detailed model carries the game model's name with `_master` added. Exchanged results stop the job with a clear message.

### 3.4 Version
- `MISA_VERSION` went from `0.2.0-alpha.6` to `0.2.0-alpha.9`.

## 4. The launcher, `misa.sh`

84 lines added. Each new command passes everything after it to one tool and uses the Python the launcher already found.

| Command | Tool | Since |
|---|---|---|
| `--face-paint` | `face_paint.py` | Alpha 7 |
| `--live-eyes` | `live_eyes.py` | Alpha 7 |
| `--compose` | `compose.py` | Alpha 7 |
| `--hair-sway` | `hair_sway.py` | Alpha 7 |
| `--hairstyle` | `hairstyle.py` | Alpha 7 |
| `--lod` | `lod.py` | Alpha 7 |
| `--clipping` | `clipping.py` | Alpha 7 |
| `--paired-views` | `paired_views.py` | Alpha 7 |
| `--identity` | `identity.py` | Alpha 7 |
| `--motion` | `motion.py` | Alpha 7 |
| `--fresh-import` | `fresh_import.py` | Alpha 7 |
| `--hair-regions` | `hair_regions.py` | Alpha 8 |
| `--hair-locks` | `hair_locks.py` | Alpha 8 |
| `--suggest-landmarks` | `suggest_landmarks.py` | Alpha 8 |
| `--lineage` | `lineage.py` | Alpha 8 |
| `--outfits` | `outfits.py` | Alpha 9 |
| `--deformation` | `deformation.py` | Alpha 9 |
| `--camera-proof` | `camera_proof.py` | Alpha 9 |
| `--fit-views` | `fit_views.py` | Alpha 9 |
| `--pools` | `pools.py` | Alpha 9 |
| `--hair-pilot` | `hair_pilot.py` | Alpha 9 |

`--face-detail` (the older Alpha 6 pass), `--refine` and `--rollback` are unchanged. `face_probe.py`, `face_compare.py`, `normal_rebuild.py`, `evidence.py`
and `calibrate_views.py` are started with Python directly. `assemble.py` and `expressions.py` are parts used by other tools.

## 5. New tools, one by one

All of them only read their input and refuse an output that already exists. Every function is in Appendix A, every option in Appendix F.

### 5.1 Face

**`face_paint.py`: repaint a face from the front picture**
- Why: the broken brow in old characters came from painting the picture over places where hair, skin and brow lie close together.
- How: it asks the raw model and the picture what each surface is, then paints hair only from hair and skin only from the face. Nose, mouth and chin
  are placed by the shape, not by the old paint. Hidden places are filled from the same material.
- Later: in Alpha 8 it stopped painting skin colour on strands and ribbons that hang before the face.
- Options: `--labels` (a mask you corrected), `--keep-normals`, `--size 2048|4096`.
- Writes: `face-preview.glb` and `detail.json` with every offset.

**`normal_rebuild.py`: relief of characters made earlier**
- Reads each raw pixel in its own directions, finds the same place on the rigged model and writes it in the rig's directions, with tangents. Used by
  `face_paint.py`, and usable alone.

**`face_probe.py`: what does this pixel show?**
- Draws colour, clay, normals, picture layout and a second surface close behind. Holds the software renderer that other tools use.

**`face_compare.py`: where is detail lost?**
- Measures per region how much small shape survives from the detailed model to the game model. Finding: the rig's remeshing loses most; lips keep 64 %.

**`live_eyes.py`: eyes that turn, lids that close**
- Cuts the skin open around each eye, puts a ball behind it and new lids over it. Adds bones `LeftEye` and `RightEye`, and the shapes `blink_L` and `blink_R`.
- Alpha 8 rebuilt the look: iris, pupil, highlight, lid shadow and white now come from the picture. The opening has five measured terms per lid instead
  of two, the lid has thickness, and an eye corner hidden by hair is completed from the other eye.
- Writes `eyes.png` and `eyes.json`, which can be corrected and passed back with `--shapes`.

**`expressions.py`: brows and smile**
- Adds `brows_up`, `smile_L`, `smile_R` by moving existing skin and lids together. Also makes the `face-check` clip.

**`compose.py`: all layers in one file**
- Combines face, eyes and hair, always from the untouched rig, and measures the places where they meet. Skin within 34 mm of an eye now follows the head
  alone; before, lids went 5 mm into the ball at a strong turn of the head.

### 5.2 Hair

**`hair_regions.py`: which part is hair?**
- Colour, connection to the crown and place decide together, so dark capes, vests and tops are no longer taken for hair. Unsure triangles are listed.

**`hair_locks.py`: single strands**
- Finds the ponytail, side strands and fringe tips, gives each a name, root and centre line, and makes each its own mesh. `--check` tests an edited list,
  `--without` leaves strands out.

**`hair_sway.py`: bones for a ponytail**
- Finds the longest loose piece and gives it the chain `Hair_1`, `Hair_2` and so on.

**`hairstyle.py`: scalp and hairstyle swap**
- `scalp` closes the head under the hair. `swap` puts another character's hair on. Faces that do not match are refused.

### 5.3 Characters from separate pieces (Alpha 9)

**`assemble.py`: the workshop**
- `Character` takes skeleton and clips from an existing file. `bones` and `bone` add joints, `swing` adds movement to a clip, `piece` adds a mesh with
  picture, weights, face shapes and a role (body, face, eye, mouth, hair, garment), `encode` writes the file.

**`outfits.py`: change clothes and hair**
- `list` shows the pieces. `wear` takes clothes or hair from another file and leaves everything else the same to the byte. `fit` moves clothes to another
  body and reports ease, stretch and points inside. `table` puts every outfit with every hairstyle, plays the clips and names what crosses.

### 5.4 Movement and game

**`motion.py`: one clip, other body**
- `check` tests a skeleton. `share` plays one character's clips on another; hands and feet stay within 0.2 % of limb length.

**`clipping.py`: what goes through what?**
- Finds crossings with full triangles and between frames. Places that already touch at rest are left out. Alpha 9 added `--poses`, which judges hair
  where the physics in Godot really put it, and became much faster by skipping triangles that are far apart.

**`deformation.py`: how does skin hold up?** (Alpha 9)
- Turns head, arms, legs, elbows and knees far, plays every clip, and reports folds, stretch, thin joints and open seams with triangle numbers.
  `--compare` lists better and worse, `--clip` writes the turns as a clip.

**`lod.py`: lighter copies**
- Makes lighter levels in the same file on the same skeleton. No point moves; points are only left out. Alpha 9 allows any number of levels
  (`--levels-mm`) and keeps the face shapes on them.

**`identity.py`: is it still the same person?**
- Records face, skeleton, eyes and height, notices changes, and keeps and restores a build under its checksum.

**`fresh_import.py`: what arrives in Godot?**
- Imports into an empty project and compares meshes, pictures, bones, clips and shapes. Alpha 9: points that no triangle uses no longer count as lost.

### 5.5 Cameras and pictures

**`camera_proof.py`: how exact is a fitted camera?** (Alpha 9)
- Draws outlines with 64 known cameras and lets the search find them, including one wrong shape and one view it never saw. Worst turn error: 3 degrees
  before, 0.26 with `--fine`.

**`fit_views.py`: bring a head closer to pictures** (Alpha 9)
- Eight smooth movements of a face, fitted to some pictures and judged on others that are kept back. Writes nothing unless the kept-back pictures agree
  better too.

**`paired_views.py`: matching pictures**
- Colour, depth, normals and masks from the same camera, each checked against the mesh.

**`evidence.py`: may this picture judge the model?**
- Says which pictures shaped a character, and finds copies, mirror images, crops and recoloured versions of them.

### 5.6 Records and training

**`lineage.py`: what was this file made from?** (Alpha 8)
- One record of pictures, settings and steps. Says when a step is older than its rig or tool, or when a file changed afterwards.

**`pools.py`: what may a picture be used for?** (Alpha 9)
- A private list with one pool per person. Copies cannot slip into another pool, a picture made from another is never allowed more than its source, and the
  final pool judges one finished model once. `withdraw` lists everything made from a picture.

**`hair_pilot.py`: a rehearsal of training** (Alpha 9)
- `plan`, `render`, `train`, `judge` and `cost`. People drawn from random numbers, a plan that is fixed before the first picture, and a simple rule to beat.
  Result: slightly better on drawn people, clearly worse on a finished character. The simple rule stays in use.

## 6. Changed tools

| File | Change |
|---|---|
| `calibrate_views.py` | `--fine` goes on between the steps of the search, trying turn, distance, size and place together from several starts; a flat camera can be fixed; the "search boundary reached" mark fits the finer search |
| `suggest_landmarks.py` | proposed only pupils. Alpha 8: eye corners, mouth corners, lips, nose, chin, a confidence, a reason for every missing point, `--score` against your corrections; both eyes must look like each other's mirror image. Alpha 9: nose tip, lips and chin from the left and right |
| `character_review.py` | finds hair with `hair_regions.py`; falls back to colour and says so when that refuses; accepts characters from before Alpha 4, which recorded no checksums, and marks them `unrecorded_inputs` |
| `refine.py` | `Model(blob, part)` reads one named mesh of a file with several; face shape clips no longer stop the bone reader; splitting keeps blend shapes with the part they move |
| `capture_character.gd` | `--face X Y Z SIZE`: close-ups of a face from ten cameras under four lights |

## 7. Godot scripts

| File | For | Task |
|---|---|---|
| `hair_sway.gd` | your game | swings `Hair_`, `HairL_` and `HairR_` with Godot's own simulator. Alpha 9 added the two side chains, which are stiffer and have smaller collision sizes |
| `lod.gd` | your game | shows the right level for the distance |
| `check_sway.gd` | checking | turns and moves the character at 30, 60 and 144 frames a second and with a stall; can test one chain |
| `check_lod.gd` | checking | compares full and light in the same pose; any number of levels |
| `check_combined.gd` | checking | body clips with the face clip on top, hair hidden and shown, original and back |
| `capture_eyes.gd` | checking | poses eyes and lids and takes pictures |
| `inventory.gd` | checking | lists what Godot's importer made of a file |
| `record_motion.gd` | checking | writes where every bone was, for `clipping.py --poses` |
| `measure_speed.gd` | checking | frame times with 1, 8 and 24 characters, full and with lighter copies |

## 8. The PC test kit, `tests/pc/`

- **`host`**: system, kernel, driver, card and PyTorch, so results from two computers can be told apart.
- **`marker_plain`, `marker_satchel`, `views_used`**: two mannequins that are the same from the front; one has a satchel behind. If the 3D model shows it, the side
  and back pictures are really used, and the side tells whether left is left. `make_marker.py` draws them.
- **`compare`**: Pixal3D INT8, TRELLIS.2 INT8 and TRELLIS.2 in full precision, seeds 41, 42 and 43, with time and memory.
- **`godot_speed`**: real frame times on your card.
- **`make_kit.py --private FOLDER`**: adds your own pictures and character to your copy of the kit, never to the repository.
- The model list includes the full-precision TRELLIS.2 set; the download limit in `PROMPT.md` went from 21 to 32 GB. The result file now includes the
  compared models.
- Hunyuan3D is not in it, because its licence needs your decision.

## 9. Tests and checks

- 68 test files pass, 24 of them new since Alpha 6. Every test is in Appendix C.
- `tests/fake/face_asset.py` is a made-up head with known faults for the face tools. `tests/fake/fake_comfy.py` now names the detailed model as the real
  program does. `tests/run_tests.py` uses one calculation thread per test, so several files at once take half a minute instead of minutes.
- `tests/real/run_relief.py` is a new check with real Blender.
- Alpha 7 was also checked with real ComfyUI 0.50.0, Blender 5.3.1 and Godot 4.8. Alpha 8 and 9 changed only the version number in `misa.py`, so these
  ComfyUI and Blender checks were not run again. The Godot checks were.
- Nothing was run on a graphics card.

## 10. Documents, rules, dropped ideas and limits

### Documents
`docs/refinement.md` (instructions for every tool), `docs/training.md` (new), `docs/DEVELOPING.md` (map of the tools), `docs/NOTES-claude.md` (decisions), `docs/FIRST-RUN.md`
(short news), `CACHYOS.md`, `README.md`, `STATUS.md`, `REVIEW_LOG.md`, `docs/WORKLOG-claude.md` and this document.

### Rules kept
- One file `misa.py` on the standard library, the same menu and settings.
- Nothing installed into the system, no new download source.
- Private pictures and characters stay out of the repository; tests use made-up figures.
- Nothing marks a look as approved. Only the owner does.

### Tried and dropped
- Splitting `misa.py` into modules: update and rollback depend on one file, and no fault came from it. Reasons in `docs/NOTES-claude.md`.
- A bigger head for the rig's remesher: about 2 % more lip detail, one eye worse, more triangles.
- Joining new lids to old skin point by point, and one fixed size for the eyeball.
- Refusing two equal views: this broke symmetric objects, so it is a warning.
- Widening the skin past the lash flaps, cutting a ponytail at its slimmest place.
- The learned hair finder from the training rehearsal.

### Known limits
- A generated character is one surface: its mouth cannot open. This works only with characters made of separate pieces.
- The scalp under generated hair is a guess. It hides holes and is not meant to be seen.
- Side points were tried on one person. Front points work up to about 20 degrees of turn.
- Clothes fitted to another body are a start, not a finished garment.
- The swing check is close to its limit for side strands: it failed once on a busy computer and then passed three times.
- Hair physics uses capsules for the body, so a strand can touch a shoulder in wild motion.
- Speed on a real card, use of all pictures by the 3D models, and weight precision need the PC test kit.

## Appendix A. Every new or changed function

Made from the source itself. "new" and "changed" compare with Alpha 6. A function without a description has none in the source.

### `misa.py` (changed, +134 −3 lines)

- line 4230, new, `graph_views3d(graph)`: {view: picture} that a 3D graph really gives the shape model, read back from its links. {"front": picture} for a model that takes one picture.
- line 4233, new, `graph_views3d.picture(link)`: The LoadImage behind a link. More than one, or none, is an error.
- line 4258, new, `check_views3d(views)`: Refuse a set of named views that cannot be what it says: {view: file}. Returns pairs that are one picture: fine for a crate, a mistake for a person. Names alone cannot show that left and right are exchanged; feet can (see sheet_views).
- line 4291, changed, `reconstruction_outputs(entry, master)`: Resolve both products by node ID. Never infer roles from completion order.
- line 4739, changed, `_make_3d(settings, hw, picture, name, seed, quiet, source)`: Picture -> TRELLIS.2 in ComfyUI -> raw GLB -> Blender (clean, scale, previews, .blend) -> game GLB -> Godot import check -> qa.json, all in assets/<id>/. Self-adjusts once per failure kind and remembers the fix. Returns the asset id, or None (the message says why and what to do).

### `tools/assemble.py` (new file, +275 −0 lines)

- line 23, `pack(weights)`: The four strongest bones of every point, adding up to 1.
- line 36, `normals(points, faces)`
- line 44, `welded_normals(points, faces, more, digits)`: Normals of several meshes at once: where they share a point they share its normal, so no seam shows.
- line 61, `corners(faces, uv)`: Triangles with a texture position at each corner: one point per distinct pair. Returns point ids, uv, triangles.
- line 68, `class Character`: Collects bones and pieces. `node` is the first mesh, which every other tool takes for the body.
- line 71, `Character.__init__(self, source, joints)`: `source`: an existing character's bytes. `joints`: new rest positions by bone name, in metres.
- line 119, `Character.bones(self, prefix, points, parent, axis)`: A chain of new bones from point to point; each one's Y runs to the next. Returns their names.
- line 136, `Character.bone(self, name, world, parent)`
- line 142, `Character.swing(self, clip, bone, axis, degrees)`: Add a turn of one bone to a clip: `degrees(t)` about a model axis, t from 0 to 1 over the clip.
- line 155, `Character.weights(self, by_name, count)`: A full weight table from {bone: weight of every point, or one number}.
- line 162, `Character.piece(self, name, mesh, picture, weights, rough, targets, both_sides, extras, material, role)`: `mesh`: positions, normals, uv (glTF: v down), triangles. `picture`: RGB(A) array or PNG bytes. `role`: body, face, eye, mouth, hair or garment; tools/outfits.py swaps by it.
- line 172, `Character.encode(self)`
- line 239, `json_first(blob)`
- line 244, `face_clip(model, gaze, blink, pause)`: `face-check`: every face shape once, one after the other, then the gaze. `model` is a refine.Model.
- line 266, `face_clip.add(node, path, x, kind)`

### `tools/calibrate_views.py` (changed, +34 −7 lines)

- line 129, changed, `fit(points, triangles, target, view, original, wide, flat, fine)`: `flat` keeps the camera orthographic. `fine` goes on between the steps of the search.
- line 176, new, `fit.cost(x)`
- line 203, changed, `run(model, source, output, fine)`

### `tools/camera_proof.py` (new file, +141 −0 lines)

- line 29, `surface(blob)`: All parts of a character at rest as one mesh.
- line 42, `truth(points, view, turn, fov, size, dx, dy, grid)`: A camera nobody tells the search about: 3x4 matrix in grid pixels.
- line 52, `error(points, head, a, b)`: Distances on the picture between the same surface points under two cameras, in 1/1000 of the figure's height.
- line 63, `trial(points, faces, head, view, model, fine)`
- line 72, `wide_jaw(points, top, tall)`: The same head with cheeks and jaw 8 % wider.
- line 82, `one(job)`
- line 86, `prove(blob, quick, fine, run)`
- line 121, `main()`

### `tools/character_review.py` (changed, +27 −10 lines)

- line 60, changed, `hair(model, dest, split)`
- line 70, new, `finish(model, dest, split, plan, report)`
- line 80, new, `by_colour(model, dest, split)`
- line 102, changed, `run(folder, dest, split)`

### `tools/clipping.py` (new file, +243 −0 lines)

- line 29, `pierce(p, q, t, slack)`: Segments p-q against triangles t, pairwise: how far the shorter end sticks through, 0 if it does not cross.
- line 44, `crossing(s, t, slack)`: Depth in metres for pairs of triangles, 0 where they do not cross. Works when all corners are clear.
- line 53, `pairs(lo, hi, low, high)`: Overlapping boxes, by a sweep over a grid of cells.
- line 84, `sweep(first, second, faces, others, times, step, allowed, slack)`: first(t) and second(t) give points at a time. Checks every time in `times` and all between. Returns rows (time, on a frame, depth, crossing pairs), one for each moment looked at, and the pairs ever crossed.
- line 91, `sweep.look(at, a, b, cand, frame)`
- line 99, `sweep.boxes(a, f)`
- line 127, `summary(rows, ever, faces, areas)`
- line 146, `skinned(rig, blob, name, clip)`
- line 152, `skinned.at(t)`
- line 159, `recorded(rig, blob, name, poses)`: Like skinned, from bone positions frame by frame; between two frames bones turn the short way.
- line 172, `recorded.pose(t)`
- line 185, `check(blob, part, other, clip_name, fps, step, poses)`
- line 199, `check.near(model, ids)`
- line 218, `main()`

### `tools/compose.py` (new file, +325 −0 lines)

- line 27, `sha(blob)`
- line 31, `body_name(blob)`: The rig's own mesh is always the first one.
- line 38, `corners(model, faces)`: Every attribute at every triangle corner, by name.
- line 49, `keys(faces)`
- line 53, `split(blob, original, plan)`: Hair as its own mesh. The plan counts the original's triangles; the eyes may have cut some of them.
- line 73, `carried_over(original, blob, hair)`: Compare every surviving corner of the original with its copy. Order inside a part is kept, so nothing is matched by eye.
- line 81, `carried_over.rows(c, names)`
- line 90, `add_turns(model)`: A copy of the skeleton with two more clips: the head turning 50 degrees and nodding 25, beyond what the clips do.
- line 114, `class Skinned`
- line 115, `Skinned.__init__(self, blob, name, morph)`
- line 123, `Skinned.at(self, bones, ids, blink)`
- line 129, `crossings(a, b)`: How many triangles of `a` a triangle of `b` cuts (edge against face, both ways).
- line 143, `crossings.cuts(t, e)`
- line 157, `worst(store, name, value, clip, time)`
- line 163, `motion(blob, hair, eyes, radius)`: Worst sample of everything that could open, slide or touch, over all clips plus a turn and a nod of the head.
- line 250, `exposed(model, ids)`: Open edges the body gets when the hair is hidden: what a replacement style would have to cover.
- line 254, `exposed.open_edges(f)`
- line 263, `assemble(original, paint, eyes, plan)`: Bytes of the candidate and the parts of the split. `paint` and `eyes` are finished layer files as bytes.
- line 273, `main()`

### `tools/deformation.py` (new file, +271 −0 lines)

- line 31, `stress(rig)`: {name: [(bone, axis, degrees)]}. She looks along +Z, her left is +X; turns are about her own upright axes.
- line 37, `stress.limb(a, b)`
- line 50, `turned(rig, turns)`: World pose of every bone after turning some about upright axes through their joint, parents first.
- line 68, `class Skin`
- line 69, `Skin.__init__(self, rig, blob, name)`
- line 83, `Skin.move(self, matrices)`
- line 88, `rims(skins)`: Points that two parts share at rest, as pairs of (part, ids, part, ids).
- line 102, `thick(rig, skin)`: Rings of skin around the bending joints: ids and the bones before and after.
- line 121, `width(points)`: Smallest width of a ring of points: it goes to nothing when a joint twists shut.
- line 130, `look(rig, skins, seams, rings, world)`
- line 164, `worst(rows)`: One line per pose or clip.
- line 180, `check(blob, fps)`
- line 199, `range_clip(blob)`: The character with one more clip: rest, first turn, rest, second turn ... one second for each turn.
- line 219, `compare(old, new)`: What changed enough to matter, for the poses and parts both have.
- line 236, `main()`

### `tools/evidence.py` (new file, +169 −0 lines)

- line 23, `sha(path)`
- line 27, `figure(path, tall)`: Grey foreground crop, `tall` pixels high, and its mask.
- line 45, `best_match(piece, whole)`: Highest normalized correlation of `piece` anywhere inside `whole`.
- line 61, `reused(extra, used, limit)`: (similarity, how) of an extra picture against one that was used. Whole figure, mirror image, or a crop of it.
- line 72, `reused.at(share)`
- line 89, `lineage(folder)`: Every reference picture that reached the asset, with the stages it touched.
- line 110, `assess(folder, extra)`
- line 142, `main()`

### `tools/expressions.py` (new file, +112 −0 lines)

- line 17, `lip_corners(rgb, mouth, d)`: Ends of the lips on the picture, from their redness. `mouth` is the middle of the mouth line in pixels.
- line 37, `bell(xy, centre, size)`
- line 41, `push(frame, move, marks, corners, d)`: {name: function of frame points} with shifts in metres. Left and right are the character's own.
- line 48, `push.up(q)`
- line 51, `push.smile(k)`
- line 53, `push.smile.f(q)`
- line 65, `smooth_normals(xyz, faces, weld)`
- line 73, `flips(xyz, moved, faces)`: Triangles that turn over or collapse.
- line 75, `flips.area(p)`
- line 84, `shapes(q, faces, normals, fields, skin)`: (targets, report) for one mesh in frame space. `skin` says which points may move.

### `tools/face_compare.py` (new file, +223 −0 lines)

- line 31, `placement(raw, static)`: Scale and shift from the generator's space to the export: the clean-up only scales evenly and moves.
- line 43, `turned(view, degrees, about)`: The same camera, orbited around a point.
- line 54, `regions(marks)`: Ellipses in front-picture pixels: centre and radii.
- line 65, `surfaces(xyz, faces, view, box, scale)`: Triangle, hit and depth per pixel. Single-pixel pits of a voxel surface are closed.
- line 74, `smooth(depth, ok, sigma)`
- line 80, `slopes(depth, px)`: Surface directions in camera space, from the depth picture: independent of how triangles are wound.
- line 87, `sheet_of(depth, area, reach)`: Pixels on the surface that carries the region: near a plane laid through it, so a strand in front is left out.
- line 102, `compare(models, view, marks, scale)`: `models` maps stage to (xyz, faces) in one space, most detailed first.
- line 164, `verdict(report)`: Where is the detail lost: before the game model, on the way to it, or was it never there?
- line 174, `main()`

### `tools/face_paint.py` (new file, +750 −0 lines)

- line 39, `ramp(x, lo, hi)`
- line 44, `lab(rgb)`
- line 50, `patch(a, x, y, r)`
- line 60, `beside(xy, pupil, d)`: Where an eye, its lashes and its brow can be.
- line 65, `foreign(label, rgb, info, marks, step)`: A ribbon, clip or glasses: a piece of its own whose colour is neither skin nor hair. (mask, colours) or None.
- line 96, `classify(rgb, valid, marks, offset, reviewed, step)`: Label pixels 0 = nothing, 1 = plain skin, 2 = eye, brow or lip, 3 = hair. `marks` are in pixels of `rgb`. `step` marks pixels where the surface jumps in depth. Hair cannot spread across such an edge.
- line 112, `classify.gap(c)`
- line 158, `subject(rgba)`: The figure without its backdrop: the alpha channel, or a flat backdrop joined to the picture's border.
- line 173, `spread(rgb, keep, sigma, mirror)`: Fill every pixel from the kept ones: exact where kept, blurred nearby, nearest beyond.
- line 190, `sharp(rgb, ref, marks, d)`: The painted features themselves: brows, eyes and lips, without the skin around them.
- line 204, `shifts(points, marks, delta, distance, reach)`: Smooth registration: exact near each matched feature, their median elsewhere.
- line 212, `on_surface(crop, ref, big, own, marks, s)`: Match the picture's features to the shape itself: nose base, mouth line and the dark eye patches. The first detail pass measured where the old paint lay. That inherits any slip of the paint: on one character nose and mouth were painted 12 pixels below the modelled ones. Returns (picture point, offset) pairs in picture pixels.
- line 228, `on_surface.darkest(centre, reach)`
- line 235, `on_surface.profile(x)`
- line 277, `on_surface.ends(dark, p, k)`
- line 323, `owners(uv, faces, size)`: Share of texels claimed by the inside of more than one triangle, and a map of them.
- line 336, `raw_colours(raw, size)`: Position and Lab colour of the raw model's own texels.
- line 348, `alone(doc, prim)`: Index of the base colour image. It must have one job, or a repaint would also change something else.
- line 351, `alone.uses(value, path)`
- line 364, `strands(model, landmarks, view)`: Triangles well inside the hair or a ribbon in it, by the shape as well as the colour. None if that is unclear.
- line 382, `paint(model, raw, view, raw_view, source, landmarks, strict, reviewed, size, offset)`
- line 442, `paint.moved(p)`
- line 498, `paint.pick(image, xy, order)`
- line 648, `place(raw, static, height)`: Put the raw reconstruction where the cleaned export has it, and prove it by its own vertices.
- line 661, `checked_view(folder, spec, cam, static)`: The front camera, refitted over a wider range when its only flag is the edge of the first search.
- line 687, `run(folder, dest, labels, size, relight)`
- line 710, `run.calm(pos)`
- line 718, `run.sha(b)`

### `tools/face_probe.py` (new file, +216 −0 lines)

- line 22, `rasterize(xy, depth, faces, size, behind, gap, chunk)`: Nearest triangle at each pixel centre: (triangle or -1, barycentric, depth). Smaller depth is nearer. With `behind` (a depth image) only surfaces more than `gap` behind it count, which gives the second layer.
- line 66, `islands(faces, count)`: UV island of each triangle: the connected component of its UV-split vertices.
- line 75, `camera(view)`: Projection and the direction towards an orthographic Misa camera.
- line 83, `rig_view(rig, view)`: The static export's camera moved into rig space by the recorded translation.
- line 91, `look(xyz, faces, view, box, scale)`: Rasterize a pixel box of the camera at `scale` samples per source pixel.
- line 99, `face_box(marks, margin)`
- line 106, `sample(pixels, uv)`
- line 112, `layers(model, view, box, scale)`
- line 135, `pictures(found)`
- line 137, `pictures.image(a)`
- line 152, `load(asset)`: Read an asset's records and rig. Every file must belong to the same export.
- line 154, `load.text(name)`
- line 165, `face_frame(model, view, marks)`: Centre (on the surface, in model space) and size in metres of a square around the face, for matched renders.
- line 175, `main()`

### `tools/fit_views.py` (new file, +301 −0 lines)

- line 44, `fields(x, left, right)`: Displacement of every point for each movement at strength 1 m, from smooth bumps placed by the eyes.
- line 66, `edges(mask)`: First and last filled pixel border of every row, nan for empty rows.
- line 74, `class View`
- line 75, `View.__init__(self, name, picture, projection, use, head)`
- line 112, `View.choose(self, tone, points, faces, skin, left, right)`: Rows that count: skin on the picture, and skin on the model too.
- line 135, `View.draw(self, points, faces)`
- line 138, `View.gap(self, points, faces)`: Millimetres between both outlines, one number for each counted row.
- line 144, `View.bands(self, points, faces)`
- line 149, `optimise(points, faces, move, views, limit, rounds)`: Gauss-Newton with a robust weight for each row and a pull back to the start. Every accepted step is kept in the log.
- line 155, `optimise.residual(p)`
- line 159, `optimise.cost(e, p)`
- line 189, `broken(old, new, faces)`: Triangles that turned over or nearly vanished.
- line 196, `head_parts(blob)`
- line 202, `run(blob, views, tone, tolerance)`: (new file or None, report). `views`: [(name, picture bytes, projection, "fit" or "judge")].
- line 269, `cheek(picture, camera, eye, d)`
- line 277, `main()`

### `tools/fresh_import.py` (new file, +144 −0 lines)

- line 27, `expected(blob)`
- line 49, `compare(want, got)`
- line 101, `run(blob, out, godot, timeout)`
- line 110, `run.call(args)`
- line 129, `main()`

### `tools/hair_locks.py` (new file, +357 −0 lines)

- line 35, `distance_from_crown(s, centre, tall)`: Way over the hair from the top of the head, per point. Islands start at their point nearest to the skull.
- line 54, `ponytail(s, centre, tall, neck)`: Triangles of the one big tail that --hair-sway finds too, from the hair tie down. None without one.
- line 64, `below(s, big, other, neck)`: The tail with the loose hair under the head that hangs on it: --hair-sway leaves out what lies in front of the ears.
- line 78, `find(s, far)`: Triangles of each lock. far: way from the crown per point.
- line 91, `find.judge(k, lev)`: Longest compared with its thickest place so far?
- line 97, `find.settle(k)`: A piece as one lock, or the locks inside it if it is hardly longer than they are.
- line 147, `line(s, far, ids, parts)`: Centre line from root to tip and half widths.
- line 161, `border(s, inside)`: Middle of the edge where these triangles meet other hair, or None.
- line 172, `region(root, tip, centre, tall)`
- line 181, `describe(model, s, far, sets, centre, tall)`
- line 202, `locate(model)`
- line 210, `locks(model)`
- line 223, `check(model, rows)`: Problems of a (possibly edited) list of locks, as sentences.
- line 259, `split(model, rows, part)`: Every lock its own mesh and node. Points, weights and pictures are copied, not changed.
- line 272, `without(model, names)`: Take these locks out of the scene. Everything else stays byte for byte, and so do the locks' own data.
- line 285, `picture(model, rows, path)`
- line 316, `main()`

### `tools/hair_pilot.py` (new file, +495 −0 lines)

- line 47, `digest(x)`
- line 52, `egg(centre, radius, n, tilt)`
- line 63, `lock(points, width, r, n)`: A tapering strand along points.
- line 81, `person(seed)`: [(part, points, normals, faces, pattern)] and the colours of one made-up person. The same number gives the same person.
- line 127, `curve(pts, n)`
- line 135, `draw(seed, view, hair)`: (picture, part numbers, depth) of one person. `hair=False` is the same picture with the hair taken off.
- line 180, `plan(folder, people, views, epochs, seed)`
- line 194, `read_plan(folder)`
- line 201, `render(folder, run)`
- line 215, `render_one(job)`
- line 225, `gather(folder, p, split)`
- line 240, `network(width)`
- line 243, `network.block(a, b)`
- line 245, `class network.Net`
- line 246, `network.Net.__init__(self)`
- line 252, `network.Net.forward(self, x)`
- line 263, `tensor(x)`
- line 268, `predict(net, x)`
- line 275, `train(folder, minutes)`
- line 319, `overlap(a, b)`
- line 323, `measures(a, b)`: Overlap, distance between the outlines, and how much of the thin hair was found.
- line 336, `fixed_rule(image)`: No learning: the colour at the top of the head, everything near it in colour that hangs together with it.
- line 354, `lab_of(image)`
- line 359, `compare(x, y, who, net)`
- line 375, `outside(folder)`: Pictures with part masks written by tools/paired_views.py, brought to the size used here.
- line 406, `judge(folder, other, name)`
- line 435, `cost(rates)`: Money and hours for one accepted picture or model, from the owner's own numbers. Each value is one number or [low, usual, high].
- line 457, `main()`

### `tools/hair_regions.py` (new file, +303 −0 lines)

- line 29, `lab(rgb)`
- line 36, `tones(model)`: Typical Lab colour of every triangle.
- line 44, `class Surface`: Triangles on welded points: areas, centres, and shared edges.
- line 46, `Surface.__init__(self, model)`
- line 66, `Surface.pieces(self, chosen)`: Number of the connected piece for each chosen triangle, -1 elsewhere.
- line 78, `cut(surface, yes, no, bridge)`: The cheapest border. yes and no: cost per triangle for being hair and for not being hair. True = hair.
- line 99, `density(tone, area, chosen)`: How common each triangle's colour is among the chosen ones (share per bin of a blurred Lab histogram).
- line 109, `above(x, normal, rows, ground, reach)`: How far each row lies in front of the surface through the ground triangles around it. inf without any.
- line 130, `eyeball(x, normal, eyes, slack)`: Triangles in the eye openings and lashes, as deep as the eyes themselves. A strand before an eye lies nearer.
- line 147, `regions(model, eyes)`: (hair, accessory, unsure): three masks over the triangles, and a report. eyes: (3x4 projection, right pupil, left pupil) in pixels, from a review folder. Without it lashes under a fringe may be taken for hair.
- line 201, `regions.select(score)`
- line 244, `propose(model, eyes)`: A plan for tools/compose.py. What sits in the hair moves with it and is also listed on its own.
- line 253, `from_review(folder)`: The eyes as a review folder of the same character has them, or None.
- line 263, `picture(model, plan, path)`: Front, back and both sides. Blue hair, orange accessory, green unsure.
- line 284, `main()`

### `tools/hair_sway.py` (new file, +199 −0 lines)

- line 25, `graph(points, faces)`
- line 34, `tail(points, faces, centre, radius, neck)`: On welded points: mask of the loose tail, distance along its length, distance over the surface from the skull.
- line 71, `chain(points, dist, chosen, bones)`: Joints along the middle of the tail, root first, one more than there are bones.
- line 81, `weights(dist, over, chosen, marks)`: Share of each bone at each point: head at the root, then from bone to bone with a soft change.
- line 106, `skull(points, joint)`: Middle and size of the head from the hair around it and the head joint: (centre, height of the head).
- line 113, `build(model, part, bones)`: Change the GLB in `model` (a view of one mesh of it). Returns a report.
- line 175, `main()`

### `tools/hairstyle.py` (new file, +374 −0 lines)

- line 28, `ball(levels)`: Points and triangles of an even unit sphere, outside facing out.
- line 45, `nearest_along(directions, points, centre, angle, inner)`: Distance from the centre to the surface seen in each direction: the closest or furthest point in a narrow cone.
- line 55, `samples(xyz, faces)`
- line 60, `binds(model)`
- line 68, `skinning(model)`
- line 74, `size_of(links, chosen)`: For every chosen direction, the number of directions in its patch.
- line 85, `largest(links, chosen)`
- line 90, `nearest_filled(v, values, holes)`
- line 96, `middle(skin, joint, tall)`: Middle of the skull, measured from the face: the head joint can sit well in front or behind, and a tail is heavy.
- line 105, `body_of(blob)`
- line 111, `scalp(blob, hair)`: (new bytes, report)
- line 205, `register(source, target, start, trim)`: Lay one face on the other: (scale, turn, shift, error in metres), so that target = scale*source@turn.T+shift.
- line 228, `face_points(blob)`: (points of the face, middle of the skull)
- line 241, `swap(blob, other, hair)`: The hair of `other` on the character of `blob`: (new bytes, report).
- line 289, `swap.bring(value)`
- line 351, `main()`

### `tools/identity.py` (new file, +134 −0 lines)

- line 32, `digest(values)`
- line 36, `describe(blob)`
- line 65, `compare(record, blob)`
- line 79, `snapshot(store, blob, record)`
- line 91, `restore(store, name)`
- line 99, `main()`

### `tools/lineage.py` (new file, +138 −0 lines)

- line 17, `digest(path)`
- line 25, `read(path)`: A report, or {} if there is none. A damaged one is an error, not an absent one.
- line 36, `key()`: One name for a complete set of dependencies. None as soon as one of them is unknown.
- line 38, `key.known(v)`
- line 45, `artifact(role, path, recorded)`: state: same, changed, missing, or unrecorded when no report says what it should be.
- line 52, `job(asset)`: The engine's part of the record.
- line 81, `step(folder)`: One tool's output folder.
- line 99, `record(asset, folders)`
- line 121, `main()`

### `tools/live_eyes.py` (new file, +994 −0 lines)

- line 38, `unit(v)`
- line 44, `measure(rgb, pupil, d)`: Eye opening and iris in picture pixels, from the white, the iris and the dark lashes around `pupil`.
- line 122, `check_shape(s, d)`
- line 133, `edge(s, t, which)`: Points along a lid's edge, t from corner a (picture left) to corner b.
- line 142, `lashes(rgb, s, d)`: Along the upper lid from corner a to b: is there a dark line right above the opening?
- line 153, `whole(rgb, shapes, d, squeeze)`: Hair may hide an outer corner in the picture. The other eye, mirrored, says what is under it. squeeze below 1 draws that corner in, for heads with too little skin under the hair.
- line 169, `whole.draw_in(u)`
- line 200, `iris_colours(rgb, s)`: Pupil size and the iris's colour by distance from its centre, without the highlight; and the white.
- line 236, `own_picture(rgb, s, skin)`: The eye as the picture shows it, eight times finer: (pixels, inside the opening 0..1, function from picture to these pixels). Colours of the eye are continued under the lids, those of the lashes are left out.
- line 261, `eye_picture(c, iris_angle, size, own, s, back)`: The ball's skin. Distance from the middle is the angle from the gaze direction, 90 degrees at the rim.
- line 304, `class Frame`: Picture-aligned space in metres: x to the picture's right, y up, z towards the camera.
- line 306, `Frame.__init__(self, view, box)`
- line 313, `Frame.into(self, xyz)`
- line 315, `Frame.back(self, q)`
- line 317, `Frame.pixel(self, xy)`: Crop pixel (centres at whole numbers) of a frame point.
- line 320, `Frame.metres(self, px)`
- line 324, `inside_polygon(points, polygon)`
- line 334, `skin_around(model, q, collar, labels)`: Triangles of the face near an eye: (is skin, height above the smooth face). Hair in front of it is not skin.
- line 350, `skin_around.terms(xy)`
- line 362, `drop(q, faces, normals, xy)`: Nearest skin seen from the front at each point: height, normal and corner to copy weights from; NaN off the skin.
- line 388, `eye(model, frame, q, normals, shape, move, d, labels, lid_gap)`: All geometry of one eye in frame space.
- line 442, `eye.misfit(p)`
- line 452, `eye.over(xy, r)`: Front of a ball of radius r, continued downwards beyond its outline.
- line 464, `eye.lids(edge_xy, gap)`
- line 479, `eye.clear(opened, closed)`: Smallest distance between lids and ball over the whole movement, also inside the triangles.
- line 538, `vertex_normals(v, faces)`
- line 546, `ball_mesh(e, rings, spokes, turn)`: A cap around the gaze direction, relative to the ball's centre; its texture coordinates are angles.
- line 566, `lids_picture(rgb, shapes, k)`: The face without its eyes: the opening is filled from the lashes around it, so nothing white follows a lid.
- line 595, `png(a)`
- line 601, `add_image(model, data)`
- line 614, `add_material(model, name, texture, rough)`
- line 620, `globals_of(doc)`: Rest transforms of all nodes. Misa's rigs use translation, rotation and scale only.
- line 625, `globals_of.world(i)`
- line 637, `settle(model, points, centres, full, none)`: Skin close to an eye follows the head alone. Automatic weights leave a few percent of the neck there, which nobody sees on a painted eye but pushes the lids millimetres into a ball that turns with the skull.
- line 670, `add_eye_bones(model, centres)`: Two bones under Head, axes along the model's, so that a turn around local Y looks sideways and X up or down.
- line 703, `add_mesh(model, name, mesh, material, joints, weights, targets)`: One skinned mesh beside the body. `mesh` is positions, normals, uv, faces in model space.
- line 732, `add_face_clip(model)`: `face-check`: both blinks, gaze and back to neutral. It moves nothing the body clips move.
- line 746, `add_face_clip.sampler(values, kind)`
- line 761, `seen(parts, about, reach, turn, pixel)`: Which part each pixel of a square around `about` shows. `parts` is a list of (points in frame space, faces).
- line 777, `build(model, view, align, rgb, marks, labels, shapes)`: Change `model` in place. Returns (report, measured shapes).
- line 781, `build.slip(p)`
- line 783, `build.move(p)`: Picture pixel to where that feature sits on the model, in crop pixels.
- line 800, `build.both()`
- line 902, `build.from_ball(e)`: From places on the ball's skin to pixels of the picture, eyes at rest.
- line 906, `build.from_ball.back(x, y, angle)`
- line 950, `main()`

### `tools/lod.py` (new file, +320 −0 lines)

- line 31, `simplify(points, faces, wedge, limit, care, fixed)`: Collapse edges onto existing points, cheapest first. points: welded positions. faces: triangles of welded points. wedge: the same corners as original vertices, which may differ across a texture seam. limit: allowed distance in metres. care: factor per point. Returns the wedges left.
- line 49, `simplify.add(ids, nrm, at, w)`
- line 81, `simplify.cost(u, v)`: Distance in metres that the surface around u would move, as the quadric estimates it.
- line 88, `simplify.offer(u, v)`
- line 158, `near(at, spots, radius)`
- line 165, `distance(a, fa, b, fb)`: How far each sample of surface a is from surface b.
- line 178, `to_triangle(p, t)`
- line 194, `sensitive(model, parts, names, bind)`: Points that matter most: around the eyes and the mouth.
- line 207, `build(blob, levels)`: (new bytes, report)
- line 294, `json_name(blob, mesh)`
- line 299, `main()`

### `tools/motion.py` (new file, +303 −0 lines)

- line 39, `matrix(q)`
- line 45, `quaternion(m)`
- line 54, `swing(a, b)`: Shortest turn from direction a to direction b.
- line 64, `class Rig`
- line 65, `Rig.__init__(self, blob)`
- line 88, `Rig.problems(self)`
- line 117, `Rig.influences(self)`
- line 126, `Rig.clip(self, name)`
- line 129, `Rig.play(self, clip, times)`: World poses {bone: (times, 4, 4)}.
- line 161, `Rig.leg(self)`
- line 165, `sample(at, values, how, times, turn)`
- line 185, `transfer(source, target, clip, rate)`: (times, local turns {bone: matrices}, places of the hips, world poses of the target)
- line 224, `limbs(rig, pose)`: Positions of hands and feet from their own roots, in leg and arm lengths.
- line 234, `share(source_blob, target_blob)`
- line 275, `main()`

### `tools/normal_rebuild.py` (new file, +192 −0 lines)

- line 28, `unit(v)`
- line 32, `tangents(xyz, normal, uv, faces)`: Corner-angle weighted tangents per UV vertex, with the handedness of its triangles (glTF convention).
- line 57, `normal_image(model)`: The normal texture's pixels as directions, its image index and strength.
- line 71, `texels(model, size, tangent)`: Every covered texel: row, column, position, and its normal, tangent and bitangent as a shader sees them.
- line 78, `texels.mix(a)`
- line 86, `surface_normals(raw, limit)`: World-space directions of the raw normal map, using the tangents it was baked with.
- line 98, `rebuild(model, raw, offset, reach, calm)`: `offset` moves rig space onto the placed raw model. Changes only the normal image and adds TANGENT. `calm(position)` returns 0..1 for spots whose fine relief contradicts the paint, such as closed lids under painted open eyes. The relief fades out there and the mesh's own smooth shading stays.
- line 155, `main()`

### `tools/outfits.py` (new file, +484 −0 lines)

- line 37, `pieces(blob)`: Name -> role of every mesh, in file order.
- line 50, `raw(model, index)`
- line 59, `material_images(material)`: Every texture reference of a material, as the small dict that holds its index.
- line 62, `material_images.walk(x)`
- line 72, `fingerprint(blob)`: A digest for each piece: shape, weights, face shapes, material and pictures. Independent of the file's order.
- line 95, `skeleton(blob)`: Bone names in skin order, parents, rest transforms and bind matrices.
- line 106, `same_skeleton(a, b, tolerance)`
- line 118, `compact(model)`: Drop data that nothing refers to, and write the rest in one order.
- line 122, `compact.keep(index)`
- line 139, `compact.take(kind, index)`
- line 157, `compact.store(view)`
- line 179, `wear(character, other, take)`: The character with the pieces of these roles from another one. Returns the new file.
- line 188, `wear.bring(index)`
- line 199, `wear.material(index)`
- line 268, `untouched(before, after, take)`: What a swap changed although it should not have. Empty is good.
- line 277, `one_check(job)`
- line 289, `hair_check(blob, clips, limit, step, fps, run)`: Hair through clothes, each garment against each hair piece, also between frames. `run` may be a pool's map.
- line 297, `table(outfits, hair, clips, limit, step, fps, run)`: Every outfit with every hairstyle. `outfits` and `hair` are {label: file bytes}.
- line 320, `attach(points, body, faces, near)`: For each cloth point the closest place on the body: triangle, position in it, and the offset in its own frame.
- line 344, `frames(body, faces)`: A smooth turning frame at every triangle corner: the averaged normal and two directions fixed to the triangle.
- line 353, `carry(points, body, faces, other)`: Cloth points from one body to another one with the same points and triangles. Offsets keep their length.
- line 357, `carry.frame(v)`
- line 370, `fit_report(points, faces, moved, body, body_faces)`: Ease (room between cloth and skin), points inside the skin, and how much the cloth was stretched.
- line 383, `fit(target, source)`: The source's clothes on the target's body. Both bodies need the same points; the target must be complete.
- line 400, `fit.swap(ref, array)`
- line 435, `main()`

### `tools/paired_views.py` (new file, +199 −0 lines)

- line 31, `view(yaw, pitch, centre, span, size)`: Orthographic camera: rows right, down and away in model space, and the scale.
- line 41, `to_camera(xyz, cam)`
- line 47, `to_model(xy, depth, cam)`
- line 53, `render(models, cam)`: {kind: array} plus the exact depth, nearest part first.
- line 77, `save(folder, name, data, first, step)`
- line 88, `replay(folder, name, cam, models, first, step, samples)`: Read the files back and compare them with the mesh. Returns the worst distances.
- line 117, `run(blob, out, label, size, yaws, pitch, without)`
- line 165, `verify(out)`: Is a finished set still whole? Partial sets have no index and are refused.
- line 180, `main()`

### `tools/pools.py` (new file, +206 −0 lines)

- line 36, `sha(path)`
- line 40, `fresh()`
- line 44, `load(path)`
- line 52, `save(path, doc)`
- line 58, `below(doc, name)`: Everything made from an entry, however far down.
- line 70, `add(doc, root, picture, name, family, pool, creator, uses, parents, note)`
- line 100, `check(doc, root)`
- line 120, `eligible(doc, use, pool)`
- line 126, `open_final(doc, root, candidate, by)`
- line 139, `changed(doc, candidate)`
- line 150, `withdraw(doc, name)`
- line 158, `main()`

### `tools/refine.py` (changed, +22 −8 lines)

- line 16, changed, `class Model`: Read the single-primitive GLB layout produced by the Misa Blender jobs. `part` names one mesh of a preview that has several (hair, lids, eyeballs) and may carry blend shapes.
- line 20, changed, `Model.__init__(self, blob, part)`
- line 84, changed, `frames(model)`: Evaluate authored LINEAR and STEP keys using glTF column-vector conventions.
- line 468, changed, `separate(model, plan)`: Split reviewed indexed triangles. Duplicate boundary data exactly.

### `tools/suggest_landmarks.py` (changed, +442 −30 lines)

- line 20, changed, `pupil_pair(image)`: Return normalized pupil points in anatomical order, or an empty dict if uncertain.
- line 63, new, `pupil_pair.alike(x, y, X, Y)`: How well one eye matches the mirrored other, -1 to 1. A strand or an ear beside an eye does not.
- line 113, new, `features(image, pair)`: The other points of a face whose pupils are known: ({name: (normalized point, confidence 0..1)}, {name: why it is missing}).
- line 231, new, `skin_tone(image, pair)`: Lab colour of the face below the eyes in the front picture.
- line 247, new, `lab(image)`: CIE Lab of an sRGB picture.
- line 257, new, `side_features(image, view, tone)`: Points on the outline of a face seen exactly from her left or right: ({name: (normalized point, confidence)}, {name: why not}). Nose tip and lips are where the outline stands out furthest. That spot belongs to this direction of view: turned a little, another place of the skin takes its part, so do not treat it as one fixed point of the mesh. The chin is where the outline turns under the jaw, as in the front view.
- line 370, new, `head_picture(directory, profile, view)`: The front crop of a checked head pack: (picture, source_box_xywh, source_pixels, sha256 of the crop).
- line 412, changed, `propose(directory, profile)`: Return a fresh full-frame profile and the names added. Existing points take priority.
- line 437, new, `from_the_side(directory, profile, view)`: Like suggest() for the pictures of her left and right. The skin colour comes from the front view.
- line 454, new, `suggest(directory, profile)`: Everything found and everything missing, in the frame of the whole picture. Marked pupils are used, not proposed again.
- line 487, new, `score(plan, profile)`: Proposals against the reviewed marks. Distances are shares of the distance between the pupils.
- line 508, changed, `main()`

### `tests/pc/make_kit.py` (changed, +11 −2 lines)

- line 19, changed, `main()`

### `tests/pc/make_marker.py` (new file, +99 −0 lines)

- line 20, `egg(centre, radius, colour, n, turn)`
- line 31, `box(low, high, colour)`
- line 45, `mannequin(satchel)`
- line 59, `picture(shape, yaw)`
- line 77, `main()`

### `tests/pc/pc_test.py` (changed, +161 −6 lines)

- line 106, changed, `driver(what, root)`: `_driver models-list|models-get|update|tools ROOT`: calls functions of the installed misa.py. Prints one JSON line last.
- line 138, new, `points(path)`: Every vertex of a plain GLB as (x, y, z), without NumPy: this has to work with the PC's own Python.
- line 161, new, `behind(path)`: How far something stands out behind her at the height of the chest, and on which side. In shares of her height; she looks along +Z and her left is +X.
- line 275, changed, `class Run`
- line 276, changed, `Run.__init__(self, st)`
- line 399, new, `Run.host(self)`
- line 424, new, `Run.views_used(self)`: Two kits with the same front; one has a satchel at the back, on her left.
- line 443, new, `Run.compare(self)`
- line 465, new, `Run.godot_speed(self)`
- line 537, changed, `Run.steps(self)`: [(id, what it proves, function, steps that must be ok first)]
- line 612, changed, `pack(st)`: Result zips in run/: the first has the summary, logs, pictures, checks and the model for the face work.

The functions `reversed_relief` and `stand_relief_up` and the call in `do_import` are inside the text `BLENDER_SCRIPT` of `misa.py`, which Blender runs; they are described in chapter 3.

## Appendix B. Every function of the Godot scripts

### `tools/capture_character.gd` (changed, +31 −5 lines)

Godot 4.8. Run in a clean project. -- GLB NEW_DIRECTORY FRONT_YAW [--plan] [--face X Y Z SIZE] --face frames a square of SIZE metres around a point in the model's own space (tools/face_probe.py prints it), from nine directions, and adds the lit material under light from the left, the right and behind. FRONT_YAW is camera azimuth in degrees, measured from +Z towards +X.

- `func fail(message)`
- `func _initialize()`
- `func run()`

### `tools/capture_eyes.gd` (new, +102 −0 lines)

Godot 4.8. Run in a clean project with a display. -- GLB NEW_DIRECTORY FRONT_YAW X Y Z SIZE Poses the eyes and lids of a tools/live_eyes.py model, checks the import and the way back to neutral, and saves a picture of every pose. X Y Z SIZE frame the face, as tools/face_probe.py prints them.

- `func fail(message)`
- `func _initialize()`
- `func run()`

### `tools/check_combined.gd` (new, +177 −0 lines)

Godot 4.8 with a display, in a clean project. -- ORIGINAL.glb COMBINED.glb NEW_DIRECTORY FRONT_YAW X Y Z SIZE Plays every body clip together with the face clip, and checks that neither disturbs the other, that hiding the hair and showing it again changes nothing, and that original, combined, original gives the first picture back. X Y Z SIZE frame the face, as tools/face_probe.py prints them. Nothing here judges how it looks.

- `func _initialize()`
- `func shot(path = "")`
- `func open(path)`
- `func pose(skeleton, skip = [])`
- `func same(a, b)`
- `func run()`

### `tools/check_lod.gd` (new, +118 −0 lines)

Godot 4.8 with a display, 1080 lines. -- LOD.glb NEW_DIRECTORY At each switching distance: the full model against the lighter one in the same pose, in three clips, from two sides. Reports how many pixels differ, and by how much the outline moves. It also checks that lod.gd switches where it says.

- `func _initialize()`
- `func shot()`
- `func run()`

### `tools/check_sway.gd` (new, +124 −0 lines)

Godot 4.8, no display needed: godot --headless --fixed-fps 60 --script check_sway.gd -- SWAY.glb REPORT.json [HairL_] Turns the head and the whole character sharply, at several frame rates and with a stall, and measures the tail.

- `func _initialize()`
- `func bone(skeleton, name)`
- `func tip(skeleton, last)`
- `func run()`

### `tools/hair_sway.gd` (new, +80 −0 lines)

Lets the bones of tools/hair_sway.py swing. Godot 4.4 or later. Put this script on a Node anywhere in the character's scene, or call HairSway.add(skeleton) from your own code. After moving the character to another place in one go, call reset() so that the tail does not whip.

- `@export var prefixes = PackedStringArray(["Hair_","HairL_","HairR_"])`: the tail, then the locks beside the face
- `@export_range(0,10) var stiffness = 3.0`
- `@export_range(0,1) var drag = .4`
- `@export_range(0,2) var gravity = .0`: 0 keeps the sculpted shape at rest
- `@export var radius = .03`: of the tail, for collisions; side locks use a third of it
- `func _ready()`
- `func reset()`
- `static func add(skeleton, prefix = "Hair_", stiffness = 3.0, drag = .4, gravity = .0, radius = .03)`

### `tools/inventory.gd` (new, +55 −0 lines)

Run by tools/fresh_import.py inside a new project. -- res://character.glb OUT.json Lists what Godot's importer made of the file.

- `func _initialize()`

### `tools/lod.gd` (new, +37 −0 lines)

Shows the lighter copies made by tools/lod.py in the distance. Put this on a node above the character, or call add(). Godot switches by the distance to the camera; every level hangs on the same skeleton, so a clip never jumps. Larger keeps the full model longer. 1 suits 1080 lines and a camera of 50 degrees. Use 2 for 2160 lines. Returns how many meshes got a range.

- `@export var stretch := 1.0`
- `func _ready()`
- `static func add(root: Node, stretch_by := 1.0) -> int`

### `tools/measure_speed.gd` (new, +118 −0 lines)

Godot 4.4 or later with a display. -- CHARACTER.glb REPORT.json [HOW_MANY ...] How long a frame takes with 1, 8 and 24 characters that walk, swing their hair and stand at growing distances: the full models, and the same with the lighter copies from tools/lod.py if the file has them. Times are for this computer and driver; the report names both. Middle, slowest 5 % and slowest 1 % of the frames.

- `func _initialize()`
- `func part(values, share)`
- `func run()`

### `tools/record_motion.gd` (new, +59 −0 lines)

Godot 4.4 or later, no display needed: godot --headless --fixed-fps 60 --script record_motion.gd -- CHARACTER.glb POSES.json CLIP [SECONDS] Plays a clip with swinging hair and writes where every bone was, frame by frame, for tools/clipping.py --poses.

- `func _initialize()`
- `func run()`

## Appendix C. Every test, by file

All test files that are new or changed since Alpha 6. The name says what is tested.

### `tests/test_adapters.py` (new, 6 tests)

- all orders reach the same inputs
- a missing view moves no other
- models for one picture say so
- wrong wiring is seen
- sets of views
- roles of the results

### `tests/test_benchmark_characters.py` (changed, 10 tests)

- two people with the same seed stay apart

### `tests/test_camera_proof.py` (new, 3 tests)

- truth is no error
- fine search is closer
- wrong shape only changes the head

### `tests/test_clipping.py` (new, 5 tests)

- edge through with all ends clear
- touching is not crossing
- a fast lock between two frames (A lock turns half round in one frame: outside at both ends, through the cylinder in between.)
- designed crossings are left out
- pairs match the slow way

### `tests/test_compose.py` (new, 7 tests)

- every triangle keeps its corners
- a changed corner is noticed
- each layer can be taken back
- motion numbers
- a loose lid and a sliding root are noticed (Give the lids half of the neck: rim, ball and head no longer move together.)
- crossings
- refusals

### `tests/test_deformation.py` (new, 4 tests)

- rest and axes
- sharp bend folds and wide bend does not
- open seam
- clip plays the turns

### `tests/test_evidence.py` (new, 4 tests)

- inputs are not evidence
- copies are caught
- new pictures need the owner
- changed input is reported

### `tests/test_face_compare.py` (new, 3 tests)

- lost relief is measured
- a strand in front is not the face
- wrong raw model is refused

### `tests/test_face_paint.py` (new, 18 tests)

- clip stays and missing hashes are told
- a wrong hash is still refused
- flat camera fit stays flat
- features land on the shape
- hair patch beside the brow is gone
- no face paint on the fringe
- only the pictures change
- record
- stale or unready inputs
- other appearances
- close colours need a reviewed mask
- backdrop is not the figure
- overlapping atlas is found
- a shared picture is refused
- second layer
- tangent convention
- relief survives other islands
- raw without directions is refused

### `tests/test_fit_views.py` (new, 4 tests)

- wrong head is repaired and unseen side agrees
- good head stays
- eyes and neck are held
- refusals

### `tests/test_fresh_import.py` (new, 2 tests)

- every loss is noticed
- real import

### `tests/test_hair_locks.py` (new, 8 tests)

- finds the tail and both strands and names them by place
- a head without loose hair has no locks
- names and places survive another triangle order
- check sees a reversed line though its points are the same
- check sees doubles a moved root and a lock that hangs on nothing
- split keeps every triangle and says what each lock is
- leaving one lock out changes nothing else
- command line round trip and wrong file

### `tests/test_hair_pilot.py` (new, 5 tests)

- drawing is repeatable and pairs match
- plan is frozen and people do not mix
- measures
- fixed rule finds plain hair
- cost

### `tests/test_hair_regions.py` (new, 6 tests)

- hair is found and a cape of the same colour is left alone
- a ribbon is listed and moves with the hair
- dark eyes on the face are not hair
- hair like skin is refused
- the cut takes the cheapest border
- command writes plan and picture once

### `tests/test_hair_sway.py` (new, 5 tests)

- chain runs down the tail
- only the tail changes and nothing moves at rest
- weights have no jump
- refusals
- command

### `tests/test_hairstyle.py` (new, 5 tests)

- scalp continues the head and stays under the hair
- nothing else changes
- swap fits the other head and can be taken back
- refusals
- command line keeps the input

### `tests/test_identity.py` (new, 4 tests)

- hair and clothes do not change the person
- order of points does not matter
- changes are named with what follows
- snapshots

### `tests/test_lineage.py` (new, 6 tests)

- a chain fits in any order
- a new rig makes every later step stale
- changed files are seen
- old reports are not guessed
- the dependency key changes with every part and only then
- command line reads only

### `tests/test_live_eyes.py` (new, 12 tests)

- opening is measured on the picture
- lids close and never touch the ball
- the ball shows the picture itself
- an eye half under hair is completed from the other
- sides are independent
- body only loses the cut triangles
- the face clip blinks each eye alone and ends neutral
- brows and smile push skin only
- a fold is noticed
- skin near an eye follows the head alone
- eye bones follow the head
- refusals

### `tests/test_lod.py` (new, 7 tests)

- a flat plate becomes few triangles and keeps its shape
- texture seam stays closed and on its side
- a bump larger than the limit stays
- fixed points stay
- distance is measured to the surface
- character keeps rig and cut edge
- shapes keep moving in the distance

### `tests/test_motion.py` (new, 3 tests)

- same steps on other proportions other arms and other axes
- the skeleton itself does not change
- wrong skeletons are named

### `tests/test_outfits.py` (new, 13 tests)

- file
- clips follow new joints
- swing
- reject
- shared normals
- there and back
- hair only
- other skeleton
- table names the clash
- between frames
- other skeleton
- same ease on a wider body
- carry follows a turned body

### `tests/test_paired_views.py` (new, 5 tests)

- complete exact and repeatable
- pictures show the right side
- there and back
- wrong files are noticed
- a finished set is guarded

### `tests/test_pc.py` (changed, 3 tests)

- whole run
- satchel and its side are measured

### `tests/test_pools.py` (new, 4 tests)

- a copy cannot change pools
- rights follow the parents
- final pool judges one model
- changed file and command line

### `tests/test_relief.py` (new, 4 tests)

- standard is left alone
- reversed is found
- mostly reversed is not enough
- nothing to judge

### `tests/test_suggest_landmarks.py` (changed, 12 tests)

- faces
- a covered eye gives no points at all
- missing points say why
- proposals stay apart from corrections
- faces
- a covered eye gives no points at all (Here: a strand over the whole outline.)
- missing points say why
- proposals stay apart from corrections

## Appendix D. Every file, with lines added and removed

| File | State | Added | Removed |
|---|---|---|---|
| `CACHYOS.md` | changed | 32 | 12 |
| `README.md` | changed | 8 | 0 |
| `REVIEW_LOG.md` | changed | 275 | 0 |
| `STATUS.md` | changed | 36 | 0 |
| `docs/CHANGES-0.2-alpha7-9.md` | new | 1926 | 0 |
| `docs/DEVELOPING.md` | changed | 29 | 0 |
| `docs/FIRST-RUN.md` | changed | 18 | 0 |
| `docs/NOTES-claude.md` | changed | 35 | 0 |
| `docs/WORKLOG-claude.md` | changed | 12 | 0 |
| `docs/refinement.md` | changed | 223 | 0 |
| `docs/training.md` | new | 44 | 0 |
| `misa.py` | changed | 134 | 3 |
| `misa.sh` | changed | 84 | 0 |
| `tests/fake/face_asset.py` | new | 210 | 0 |
| `tests/fake/fake_comfy.py` | changed | 1 | 1 |
| `tests/pc/PROMPT.md` | changed | 4 | 2 |
| `tests/pc/README.md` | changed | 10 | 1 |
| `tests/pc/make_kit.py` | changed | 11 | 2 |
| `tests/pc/make_marker.py` | new | 99 | 0 |
| `tests/pc/pc_test.py` | changed | 161 | 6 |
| `tests/pc/pictures/marker_plain.zip` | new | - | - |
| `tests/pc/pictures/marker_satchel.zip` | new | - | - |
| `tests/real/run_relief.py` | new | 46 | 0 |
| `tests/run_tests.py` | changed | 1 | 0 |
| `tests/test_adapters.py` | new | 112 | 0 |
| `tests/test_benchmark_characters.py` | changed | 26 | 0 |
| `tests/test_camera_proof.py` | new | 43 | 0 |
| `tests/test_clipping.py` | new | 79 | 0 |
| `tests/test_compose.py` | new | 112 | 0 |
| `tests/test_deformation.py` | new | 75 | 0 |
| `tests/test_evidence.py` | new | 87 | 0 |
| `tests/test_face_compare.py` | new | 61 | 0 |
| `tests/test_face_paint.py` | new | 269 | 0 |
| `tests/test_fit_views.py` | new | 104 | 0 |
| `tests/test_fresh_import.py` | new | 47 | 0 |
| `tests/test_hair_locks.py` | new | 135 | 0 |
| `tests/test_hair_pilot.py` | new | 81 | 0 |
| `tests/test_hair_regions.py` | new | 124 | 0 |
| `tests/test_hair_sway.py` | new | 121 | 0 |
| `tests/test_hairstyle.py` | new | 127 | 0 |
| `tests/test_identity.py` | new | 90 | 0 |
| `tests/test_lineage.py` | new | 109 | 0 |
| `tests/test_live_eyes.py` | new | 231 | 0 |
| `tests/test_lod.py` | new | 118 | 0 |
| `tests/test_motion.py` | new | 114 | 0 |
| `tests/test_outfits.py` | new | 194 | 0 |
| `tests/test_paired_views.py` | new | 83 | 0 |
| `tests/test_pc.py` | changed | 35 | 2 |
| `tests/test_pools.py` | new | 97 | 0 |
| `tests/test_relief.py` | new | 53 | 0 |
| `tests/test_suggest_landmarks.py` | changed | 183 | 0 |
| `tools/assemble.py` | new | 275 | 0 |
| `tools/calibrate_views.py` | changed | 34 | 7 |
| `tools/camera_proof.py` | new | 141 | 0 |
| `tools/capture_character.gd` | changed | 31 | 5 |
| `tools/capture_eyes.gd` | new | 102 | 0 |
| `tools/character_review.py` | changed | 27 | 10 |
| `tools/check_combined.gd` | new | 177 | 0 |
| `tools/check_lod.gd` | new | 118 | 0 |
| `tools/check_sway.gd` | new | 124 | 0 |
| `tools/clipping.py` | new | 243 | 0 |
| `tools/compose.py` | new | 325 | 0 |
| `tools/deformation.py` | new | 271 | 0 |
| `tools/evidence.py` | new | 169 | 0 |
| `tools/expressions.py` | new | 112 | 0 |
| `tools/face_compare.py` | new | 223 | 0 |
| `tools/face_paint.py` | new | 750 | 0 |
| `tools/face_probe.py` | new | 216 | 0 |
| `tools/fit_views.py` | new | 301 | 0 |
| `tools/fresh_import.py` | new | 144 | 0 |
| `tools/hair_locks.py` | new | 357 | 0 |
| `tools/hair_pilot.py` | new | 495 | 0 |
| `tools/hair_regions.py` | new | 303 | 0 |
| `tools/hair_sway.gd` | new | 80 | 0 |
| `tools/hair_sway.py` | new | 199 | 0 |
| `tools/hairstyle.py` | new | 374 | 0 |
| `tools/identity.py` | new | 134 | 0 |
| `tools/inventory.gd` | new | 55 | 0 |
| `tools/lineage.py` | new | 138 | 0 |
| `tools/live_eyes.py` | new | 994 | 0 |
| `tools/lod.gd` | new | 37 | 0 |
| `tools/lod.py` | new | 320 | 0 |
| `tools/measure_speed.gd` | new | 118 | 0 |
| `tools/motion.py` | new | 303 | 0 |
| `tools/normal_rebuild.py` | new | 192 | 0 |
| `tools/outfits.py` | new | 484 | 0 |
| `tools/paired_views.py` | new | 199 | 0 |
| `tools/pools.py` | new | 206 | 0 |
| `tools/record_motion.gd` | new | 59 | 0 |
| `tools/refine.py` | changed | 22 | 8 |
| `tools/suggest_landmarks.py` | changed | 442 | 30 |

## Appendix E. Every saved step (commit)

| Commit | Time (UTC) | What |
|---|---|---|
| c9c03da | 2026-12-31 09:52 | Repaint faces from surface labels and rebuild normal maps, both opt-in on a copy |
| e892b73 | 2026-12-31 09:54 | Turn the reconstruction's reversed normal maps upright during the clean-up |
| 6e5e38e | 2026-12-31 10:01 | Measure what each stage keeps of a face, and trace which pictures may judge it |
| c0bc784 | 2026-12-31 10:20 | Add moving eyes and closing lids as an opt-in preview |
| b15738a | 2026-12-31 10:30 | Combine face, eyes and hair with measured joints and clean rollback |
| b3b195a | 2026-12-31 10:51 | Repaint faces of characters made by earlier versions |
| b18962e | 2026-12-31 10:58 | Add raised brows and smile shapes with a facial test clip |
| 41a70f0 | 2026-12-31 11:02 | Let a ponytail swing in Godot |
| 12f81b6 | 2026-12-31 11:02 | Fix the bound in the ponytail weight test |
| 56d5421 | 2026-12-31 11:11 | Close the head under the hair and swap hairstyles |
| c03b6cc | 2026-12-31 11:12 | Keep the scalp close under the hair; fix the failing scalp test |
| 52e328e | 2026-12-31 11:21 | Add lighter levels, identity records, shared clips and a fresh-import check |
| 0715f53 | 2026-12-31 11:25 | Check that every view and every 3D result is in its place |
| 019d913 | 2026-12-31 11:27 | Find clipping between frames and write matching pictures |
| 81593cf | 2026-12-31 11:55 | Misa 0.2.0-alpha.7: version, instructions and release checks |
| 780773c | 2026-12-31 17:58 | Eyes show the picture's own iris and lash line; hair told from dark clothes; no skin paint on strands |
| 7fb1a39 | 2026-12-31 18:03 | Hair locks: tail, side strands and fringe tips as their own meshes, with a check |
| 90c1586 | 2026-12-31 18:09 | Face points on other characters: corners, mouth, chin, with reasons and a score against review |
| ae52b95 | 2026-12-31 18:11 | Lineage record from existing reports; why misa.py stays one file |
| 9196e5e | 2026-12-31 18:15 | 0.2.0-alpha.8: picture-true eyes, hair regions, locks, face points, lineage |
| 097bf48 | 2026-12-31 19:49 | Characters from separate pieces: assemble, swap outfits and hairstyles, fit clothes to another body |
| 69e4fd7 | 2026-12-31 19:52 | Hair physics for several strands, recorded game motion and clipping against it |
| 6dbca69 | 2026-12-31 22:35 | Large-pose check, finer camera search with proof, side landmarks, shape fitting judged on an unseen picture, speed measurement |
| 4f3f3bf | 2026-12-31 22:40 | PC test kit: does the model use every picture, three seeds and both precisions, Godot frame times, driver details |
| fbc15c4 | 2026-12-31 23:07 | 0.2.0-alpha.9: list of permitted uses, training rehearsal, commands, instructions |
| 2665b86 | 2027-01-01 00:32 | Every change since Alpha 6 in one document; review round 47 |

## Appendix F. Command line of every new tool

The exact help texts.

### `tools/camera_proof.py`

```text
usage: camera_proof.py [-h] [--quick] [--fine] character report

positional arguments:
  character
  report

options:
  -h, --help  show this help message and exit
  --quick
  --fine      Try the search that goes on between its steps
```

### `tools/clipping.py`

```text
usage: clipping.py [-h] [--clip CLIP] [--step-mm STEP_MM] [--poses POSES] character part other report

positional arguments:
  character
  part
  other
  report

options:
  -h, --help         show this help message and exit
  --clip CLIP
  --step-mm STEP_MM
  --poses POSES      Recorded bone positions from tools/record_motion.gd
```

### `tools/compose.py`

```text
usage: compose.py [-h] [--paint PAINT] [--eyes EYES] [--hair HAIR] asset output

positional arguments:
  asset
  output

options:
  -h, --help     show this help message and exit
  --paint PAINT
  --eyes EYES
  --hair HAIR
```

### `tools/deformation.py`

```text
usage: deformation.py [-h] [--fps FPS] [--compare COMPARE] [--clip CLIP] character report

positional arguments:
  character
  report

options:
  -h, --help         show this help message and exit
  --fps FPS
  --compare COMPARE
  --clip CLIP
```

### `tools/evidence.py`

```text
usage: evidence.py [-h] [--view NAME=PICTURE] [--out OUT] asset

positional arguments:
  asset

options:
  -h, --help           show this help message and exit
  --view NAME=PICTURE
  --out OUT
```

### `tools/face_compare.py`

```text
usage: face_compare.py [-h] [--scale SCALE] asset output

positional arguments:
  asset
  output

options:
  -h, --help     show this help message and exit
  --scale SCALE
```

### `tools/face_paint.py`

```text
usage: face_paint.py [-h] [--labels LABELS] [--keep-normals] [--size {2048,4096}] asset output

positional arguments:
  asset
  output

options:
  -h, --help          show this help message and exit
  --labels LABELS
  --keep-normals      Leave the normal map as it is
  --size {2048,4096}
```

### `tools/face_probe.py`

```text
usage: face_probe.py [-h] [--candidate CANDIDATE] [--scale SCALE] asset output

positional arguments:
  asset
  output

options:
  -h, --help            show this help message and exit
  --candidate CANDIDATE
  --scale SCALE
```

### `tools/fit_views.py`

```text
usage: fit_views.py [-h] character job output

positional arguments:
  character
  job
  output

options:
  -h, --help  show this help message and exit
```

### `tools/fresh_import.py`

```text
usage: fresh_import.py [-h] --godot GODOT character output

positional arguments:
  character
  output

options:
  -h, --help     show this help message and exit
  --godot GODOT
```

### `tools/hair_locks.py`

```text
usage: hair_locks.py [-h] [--part PART] [--locks LOCKS] [--without NAME [NAME ...]] [--check CHECK] source [output]

positional arguments:
  source
  output

options:
  -h, --help            show this help message and exit
  --part PART
  --locks LOCKS         Reviewed locks.json to split by
  --without NAME [NAME ...]
                        Leave these locks out, such as HairSideL1
  --check CHECK         Only check this locks.json
```

### `tools/hair_pilot.py`

```text
usage: hair_pilot.py [-h] {plan,render,train,judge,cost} ...

positional arguments:
  {plan,render,train,judge,cost}

options:
  -h, --help            show this help message and exit
```

### `tools/hair_regions.py`

```text
usage: hair_regions.py [-h] [--review REVIEW] source output

positional arguments:
  source
  output

options:
  -h, --help       show this help message and exit
  --review REVIEW  Review folder of this character with marks.json and camera.json
```

### `tools/hair_sway.py`

```text
usage: hair_sway.py [-h] [--part PART] [--bones BONES] source output

positional arguments:
  source
  output

options:
  -h, --help     show this help message and exit
  --part PART
  --bones BONES
```

### `tools/hairstyle.py`

```text
usage: hairstyle.py [-h] {scalp,swap} ...

positional arguments:
  {scalp,swap}

options:
  -h, --help    show this help message and exit
```

### `tools/identity.py`

```text
usage: identity.py [-h] {record,check,snapshot,restore} ...

positional arguments:
  {record,check,snapshot,restore}

options:
  -h, --help            show this help message and exit
```

### `tools/lineage.py`

```text
usage: lineage.py [-h] asset output [steps ...]

positional arguments:
  asset
  output
  steps

options:
  -h, --help  show this help message and exit
```

### `tools/live_eyes.py`

```text
usage: live_eyes.py [-h] [--shapes SHAPES] asset paint output

positional arguments:
  asset
  paint
  output

options:
  -h, --help       show this help message and exit
  --shapes SHAPES
```

### `tools/lod.py`

```text
usage: lod.py [-h] [--levels-mm LEVELS_MM [LEVELS_MM ...]] source output

positional arguments:
  source
  output

options:
  -h, --help            show this help message and exit
  --levels-mm LEVELS_MM [LEVELS_MM ...]
                        Allowed average error of each level; smooth characters made of separate pieces want about 0.5
                        1.5 5
```

### `tools/motion.py`

```text
usage: motion.py [-h] {check,share} ...

positional arguments:
  {check,share}

options:
  -h, --help     show this help message and exit
```

### `tools/normal_rebuild.py`

```text
usage: normal_rebuild.py [-h] [--source SOURCE] asset output

positional arguments:
  asset
  output

options:
  -h, --help       show this help message and exit
  --source SOURCE  A preview of the same rig, such as face-preview.glb
```

### `tools/outfits.py`

```text
usage: outfits.py [-h] {list,wear,table,fit} ...

positional arguments:
  {list,wear,table,fit}

options:
  -h, --help            show this help message and exit
```

### `tools/paired_views.py`

```text
usage: paired_views.py [-h] --id ID [--size SIZE] [--yaws YAWS [YAWS ...]] [--pitch PITCH] [--without WITHOUT]
                       character output

positional arguments:
  character
  output

options:
  -h, --help            show this help message and exit
  --id ID
  --size SIZE
  --yaws YAWS [YAWS ...]
  --pitch PITCH
  --without WITHOUT
```

### `tools/pools.py`

```text
usage: pools.py [-h] ledger {add,check,open,changed,withdraw,eligible} ...

positional arguments:
  ledger
  {add,check,open,changed,withdraw,eligible}

options:
  -h, --help            show this help message and exit
```


## Appendix G. The review log, word for word

Every round with what was asked, done, proven, tried and dropped.

### Round 23 (2026-12-31, 0.2.0-alpha.7, milestone 1: the broken outer brow and the face pass)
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

### Round 24 (2026-12-31, 0.2.0-alpha.7, milestone 2: relief the right way up, at its source)
1. `BLENDER_SCRIPT` turns a reversed normal map at import (`reversed_relief`, `stand_relief_up`), before pictures, scaling,
   export and the rig's bake. Mixed or unreadable files are left alone and reported.
Proof: `tests/real/run_relief.py` with real Blender 4.5.18 on a real raw character: relief agreement with the raw model 0.013
with the code before this round, 0.998 with it. `test_relief.py` (4): standard, reversed, mixed and no tangents.

### Round 25 (2026-12-31, 0.2.0-alpha.7, milestone 3: is a new head justified, and what may judge the sides)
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

### Round 26 (2026-12-31, 0.2.0-alpha.7, milestone 4: live eyes and lids on one head)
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

### Round 27 (2026-12-31, 0.2.0-alpha.7, milestone 5: neck, hair, face and eyes together)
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

### Round 28 (2026-12-31, 0.2.0-alpha.7, milestone 6: other characters)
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

### Round 29 (2026-12-31, 0.2.0-alpha.7, milestone 7: brows and smile)
1. `tools/expressions.py` adds `brows_up`, `smile_L` and `smile_R` to body and lids. One function of place moves both, so a lid's rim
   never leaves the skin.
2. The made-up head found two faults: the last row of triangles beside skin that must stay folded over (the push now fades there),
   and points at the edge of the fringe rose with the brow (skin more than 6 mm in front of the face now stays).
3. Splitting off the hair keeps blend shapes with the part they move (`refine.separate`).
4. Not done: opening the mouth. It needs lips cut apart, an inside and teeth, made by an artist or a head generator.
Proof: `test_live_eyes.py` (10), `test_compose.py` (7). Godot 4.8: each shape alone changes the picture, neutral comes back pixel for
pixel, `COMBINED CHECK PASS`; no folded triangle on three private characters except two at one brow edge.

### Round 30 (2026-12-31, 0.2.0-alpha.7, milestone 8a: swinging ponytail)
1. `tools/hair_sway.py` finds the loose tail and gives it bones; `tools/hair_sway.gd` swings it with the engine's own simulator.
2. First version measured length over the surface. The tail hangs on the skull by one side, so its slices came out slanted. Now they
   are cut straight across its long axis. Dark clothes that a colour selection took for hair were chosen as the tail on one
   character; a tail now has to leave the head above the neck.
3. The first check moved nothing and said so: in manual mode the simulator did not run. It now runs in real frames with a changed
   time scale.
Proof: `test_hair_sway.py` (5). Godot 4.8 on three private characters: `SWAY CHECK PASS` at 30, 60 and 144 frames per second and with a
stall; at rest and after a jump under 1 mm, root drift 0. Looked at in a displayed run.
Limit: capsules stand for the body, so a strand can still touch a shoulder in wild motion.

### Round 31 (2026-12-31, 0.2.0-alpha.7, milestone 9: scalp and hairstyle swap)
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

### Round 32 (2026-12-31, 0.2.0-alpha.7, milestone 10: levels, identity, shared clips, fresh import)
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

### Round 33 (2026-12-31, 0.2.0-alpha.7, milestone 11: places, roles, clipping, paired pictures)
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

### Round 34 (2026-12-31, 0.2.0-alpha.7, release checks)
1. `tools/check_combined.gd` failed on a character with ponytail bones: it took the added bones for changed ones. It now compares every
   bone of the original by name; another character's body is still reported (tried).
2. The scalp and the swapped hairstyle pass the combined check and `SWAY CHECK`, and a fresh import into Godot 4.8 loses nothing.
Proof: all 59 test files pass. Real programs: ComfyUI 0.50.0 accepts every graph (`bad 0`), its mesh chain ends with `QA PASS`; Blender 5.3.1 and
Godot 4.8: `PICTURES CHECK PASS`, `RELIEF CHECK PASS`, `RIG CHECK PASS` (six figures).
Not run: the add-on check, because nothing it covers changed; anything on a graphics card.

### Round 35 (2026-12-31, 0.2.0-alpha.8, milestone 1: the eyes look like the picture; hair told from dark clothes)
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

### Round 36 (2026-12-31, 0.2.0-alpha.8, milestone 2: single locks of hair)
1. New `tools/hair_locks.py` (`./misa.sh --hair-locks`): sweeps the hair from the tips to the crown and keeps the pieces that are long for
   their thickness. A tail that touches the head further down is cut where it leaves the skull, with the rule of `--hair-sway`.
2. Each lock has a stable name, root, centre line, direction and widths; `--check` tests an edited list, `--without` leaves locks out.
Proof: `test_hair_locks.py` (8): same locks from shuffled triangles, a reversed line found though its points are the same, doubled lock,
moved root, detached clip, one lock left out with every other part unchanged. Private models: three outfits, 3 to 4 locks each, looked at.
Limit: the big fringe sweep is one surface with the head in all three models and cannot be told apart by shape.
Tried and dropped: cutting at the slimmest place (halfway down the tail) and a lower limit (it took the back of the head along).

### Round 37 (2026-12-31, 0.2.0-alpha.8, milestone 3: face points on other characters)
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

### Round 38 (2026-12-31, 0.2.0-alpha.8, milestone 4: section 13 of the handover)
1. New `tools/lineage.py` (`./misa.sh --lineage`): the job record of section 13, built from reports that already exist. It finds steps made
   from an older rig, files changed afterwards and results older than their tool.
2. `misa.py` stays one file. Reasons in `docs/NOTES-claude.md`.
Proof: `test_lineage.py` (6): chain in any order, new rig makes later steps stale, changed file, old reports without guesses, key changes
with every dependency and only then, nothing written but the record. On a private asset with a chain of four steps all checksums fit, and a
step of another character was refused.

### Round 39 (2026-12-31, 0.2.0-alpha.8, release checks)
1. All 62 test files pass.
2. Real Godot 4.8 with private characters: `SWAY CHECK PASS` on three outfits, a swapped hairstyle and three files split into locks;
   `COMBINED CHECK PASS` on three outfits and the swap; `LOD CHECK PASS`; a fresh import of four files loses nothing.
3. Split into locks, 003 looks the same to the pixel as before from five sides.
Not run: the ComfyUI and Blender checks, because `misa.py` changed in its version number only; anything on a graphics card.
Still visible: thin flaps at the outer eye corners from the side, jagged hair at the cheek of 003, and jagged skin around the ears under
the swapped hairstyle. All three come from the generated shape.

### Round 40 (2026-12-31, 0.2.0-alpha.9, milestone 1: characters from separate pieces)
1. New `tools/assemble.py` and `tools/outfits.py`: a character of pieces with roles on one skeleton; swap clothes or hair, fit clothes to another
   body, compatibility table with every clip and moments between frames.
2. `tools/clipping.py` also reads bone poses recorded in Godot (`tools/record_motion.gd`), so clothes are checked against the movement of the game.
Proof: `test_outfits.py`: untouched pieces stay the same to the byte, putting the old piece back gives the old file. Private character: three
outfits by two hairstyles, 0 mm crossing in every pair; run and walk recorded in Godot against vest, cape and shirt: 0 mm.
Limit: a garment fitted to a broader body keeps the small overlaps it had and is a start for an artist, not a finished garment.

### Round 41 (2026-12-31, 0.2.0-alpha.9, milestone 2: movement and speed)
1. `hair_sway.gd` and `check_sway.gd` take several strands. New `tools/deformation.py` measures large turns; `tools/lod.py --levels-mm`, any
   number of levels, face shapes on lighter copies too. New `tools/measure_speed.gd`.
Proof: `test_deformation.py`, `test_lod.py`. Private character: three chains pass at 30, 60, 144 frames a second and with a stall. Wider
shoulder, elbow and knee weights: folded area of a raised arm 8.0 to 0.8 square cm, of the run 8.7 to 3.6; the shoulder joint keeps 74 instead
of 80 percent of its width.
Limit: frame times were taken with a software renderer and say nothing about a graphics card.

### Round 42 (2026-12-31, 0.2.0-alpha.9, milestone 3: cameras, side points, shape)
1. `tools/calibrate_views.py --fine`, `tools/camera_proof.py`, side pictures in `tools/suggest_landmarks.py`, `tools/fit_views.py`.
Proof: 64 known cameras: worst turn error 3 to 0.26 degrees, head in a view never searched 6.4 to 0.63 thousandths of the height. Nose, lips and
chin right in 8 of 8 private side pictures. A head bent by 4 mm on purpose comes back to under 1 mm, also on the side kept back; the right
head is left alone.
Found on the way: the neck pulled the chin along, and a flat face got a nose. Both have tests.
Limit: side points were tried on one person.

### Round 43 (2026-12-31, 0.2.0-alpha.9, milestone 4: PC kit)
1. `tests/pc/`: are all four pictures used (marker test), both 3D models with three seeds, weight formats, AMD stages, frame times in Godot.
   `make_kit.py --private` adds the owner's pictures and character to a kit that never enters the repository.
Proof: `test_pc.py`; a whole run with stand-ins for ComfyUI and the model. Not proven: anything on a real graphics card.

### Round 44 (2026-12-31, 0.2.0-alpha.9, milestone 5: rights and training rehearsal)
1. `tools/pools.py`: a private list of permitted uses. `tools/hair_pilot.py`: plan, drawing, training, judging, cost. Rules in `docs/training.md`.
Proof: `test_pools.py`, `test_hair_pilot.py`. 200 drawn people, 1,400 pictures. People never seen: 0.944 against 0.920 for the fixed rule. Finished
private character: 0.78 to 0.84 against 0.93 to 0.97. Decision: keep the fixed rule.
Found on the way: seven views of one character were counted as seven people.

### Round 45 (2026-12-31, 0.2.0-alpha.9, compared with the owner's pictures again)
1. From the side the iris of the private character could not be seen, unlike in the pictures. The front of the eye is now slightly raised. At first
   the half closed lid cut through it; the lid now clears it on its whole way.
2. The front strand left a gap to the forehead in the side view; its back now reaches the forehead.
Proof: looked at from six sides beside the pictures, and in 15 combinations of five directions of gaze with open, half closed and closed lids.
Limit: the profile iris is still narrower than drawn.

### Round 46 (2026-12-31, 0.2.0-alpha.9, release checks)
1. All 68 test files pass.
2. Real Godot 4.8 with private characters: `LOD CHECK PASS` with three lighter levels, `SWAY CHECK PASS` for the tail and both side locks, clean
   import of five characters.
3. The import check called a body changed whose hidden half has no triangles: Godot drops unused points. It now compares used points only.
4. Whole figures beside the pictures: the waistband of one outfit was too narrow and was cut again after the picture.
Not run: the ComfyUI and Blender checks, because `misa.py` changed in its version number only; anything on a graphics card.
Still visible: narrow iris in exact profile, stiff hands in the resting pose, cloth pulled a little under a fully raised arm.

### Round 47 (2027-01-01, 0.2.0-alpha.9, the owner on the neck)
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
