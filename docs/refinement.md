# Offline character refinement

From the Misa folder, use Python 3.11+ with NumPy and SciPy for motion analysis. If the launcher uses a different environment, invoke python tools/refine.py directly with the same arguments after --refine. Use private paths outside the checkout and a new output folder for each run.

## Skin weights

```bash
./misa.sh --refine rig /absolute/path/rigged.glb /absolute/path/audit
./misa.sh --refine rig /absolute/path/rigged.glb /absolute/path/experiment --repair
```

The report compares linear blend skinning on the exported GLB at the union of authored key times. Each ratio divides deformed length by the larger of rest length and median welded edge length. Exported triangles include diagonals and split vertices. Do not compare this number directly with pre-export quad QA. over_two counts indexed edge and time pairs above 2.0, including split edges.

With --repair the tool trials up to four local corrections. It blends influences across the worst edge only when the two endpoints share influences. Coincident copies must agree. It preserves four normalized weights and accepts a lower worst peak only if no clip peak increases and affected over-limit counts do not increase. It produces candidate.glb only on improvement. This is a local alternative to learned skinning inspired by the UniRig review. No model code or weights are loaded.

Review the silhouette, armpits and neck during playback before use. Authored samples cannot rule out between-key problems. Keep the original and its QA. Candidate files are never installed automatically. Use only single-mesh Misa exports with embedded buffers, packed attributes and standard TRS animation.

## Editable hair components

HairDeck motivates keeping authored shapes and future chain dynamics separate. This implementation partitions an existing textured surface into editable objects without a neural model. Use NumPy and Pillow. Sample colours from the actual base-colour texture. Supply a tight box in the GLB coordinate system, measured in metres for Misa character exports. These numbers are illustrative.

```bash
./misa.sh --refine hair /private/model.glb /private/select --colours 352945 675579 --bounds -.2 1.2 -.3 .2 1.9 .2 --tolerance 35 --island-limit 12
./misa.sh --refine hair /private/model.glb /private/split --parts /private/select/proposal.json
```

Review selection.png before the second command. Purple marks proposed triangles in four approximate projections. The depth sort is approximate and cannot prove attachment. Check brows, eyes, neck, back and similarly coloured clothes. The proposal uses a two-of-three interior vote in RGB space. Optional topology cleanup drops small islands and fills small enclosed holes within the box. The limit is measured in triangles.

Edit the parts object to assign disjoint zero-based triangle IDs to names like Fringe and Ponytail. Use the same input bytes for both commands. Each mesh has its own compact attributes. Rigged parts retain identical joint weights and share the same skeleton. All parts share the original material. No holes are capped, so hiding or swapping parts may expose open surfaces. No spring motion is generated. Run weight repair before partitioning. Do not feed these multi-object candidates back to single-object tools.

## Facial alignment

Measure a baked static export using the same PNG and calibration that produced its view. Mark reference features in a JSON object, for example {"left pupil":[120,90],"right pupil":[182,90],"mouth":[151,143]}. Use zero-based pixel indices from the upper left of the original PNG. Mark visible features only.

```bash
python tools/calibrate_views.py /private/body.glb /private/kit /private/cameras
./misa.sh --refine face /private/body.glb /private/face --camera /private/cameras/calibration.json --view front --reference /private/kit/hero_front.png --marks /private/marks.json --search 16
```

Inspired by AssetFurnace's local alignment approach, this diagnostic rasterizes the model's base colour and compares contrast-normalized reference patches against nearby painted features. The sheet shows reference, projected albedo and, when supported, a translated preview. Offsets are painted position minus reference position. A positive vertical offset points down. Matches at the search limit, flat patches, missing coverage and ambiguous peaks yield no displacement. A flagged camera suppresses matched offsets. A common offset requires three or more matches with 75% within four pixels of the median vector. Residuals subtract that vector.

A coherent shift can come from framing, pose, projection, geometry or paint. The translated preview changes no asset. A z-buffer resolves the nearest surface but cannot verify that a visible patch belongs to a particular anatomical feature. Inspect the comparison and keep independent holdouts separate. These comparisons on input images are exploratory.

## Repainting a face from its front picture

```bash
./misa.sh --face-paint assets/character_001 /private/face_paint_001
```

Works on a copy. It needs the asset folder with its raw model, static export, passing rig, front picture, camera and four estimated face marks, all from the same run, and NumPy, Pillow and SciPy. `--face-detail` is the earlier Alpha 6 pass and stays for comparison.

1. The raw reconstruction names each surface as skin, feature or hair, because its own colours follow its own shape. The front picture is labelled the same way. Hair is painted only from hair and skin only from the face. If hair and skin colours are too close the tool stops and asks for `--labels MASK.png`, a reviewed picture the size of the front reference (red hair, green skin, blue eyes, brows and lips, black automatic).
2. Features are placed on the shape, not on the old paint: nose base, mouth line, chin and the dark eye patches. `detail.json` lists each offset. When the shape gives no clear nose and mouth it uses the old paint's offsets and says so (`placed_on`).
3. Texels are traced from the atlas to the camera. Texels claimed by two triangles are skipped, hidden texels are filled only from the same material, and a colour picture shared with another material channel is refused.
4. The normal map is rebuilt from the raw model (`tools/normal_rebuild.py`, `--keep-normals` to skip). The reconstruction's own normal map runs the other way up; read without its tangents it lights the nose, lips and cheeks as if turned inside out.

Mesh, weights, skeleton, clips and size never change. The picture is the paint source, so a close front match proves nothing about likeness. Look at `face-preview.glb` from the side and under moving light. Known limits: the outer two picture pixels of a fringe may still blend, surfaces no picture shows keep an estimated colour, painted eyes cannot move, and lighting painted into the front picture stays in the texture.

`tools/face_probe.py ASSET NEW_DIR [--candidate PREVIEW.glb]` draws what each face pixel shows: colour, clay, normals, UV layout, UV islands and a second surface close behind. Its `probe.json` prints the numbers for `capture_character.gd -- MODEL NEW_DIR YAW --face X Y Z SIZE`, which takes matched close-ups from ten cameras under four lights.

## How much face does each stage keep?

`python3 tools/face_compare.py ASSET NEW_DIR` lays the generator's full-detail master, the raw model, the static export and the rigged game model over each other by their recorded transforms and measures eyes, brows, nose, lips and cheeks from the front and 45 degrees to each side: distance, surface angle and `relief_kept`, the share of small shapes that survive. Pictures show clay above distance (red stands out further than the master, blue lies deeper, full colour at 3 mm). It needs the opt-in master (`spec.json` names it); without one the raw model is the reference.

Read it this way. Relief lost between master and raw: ask the generator step for more faces. Lost between static and game: the rig's new quad mesh is too coarse there. Kept everywhere but still wrong: the generator made the wrong shape, and more triangles will not help.

## Which pictures may judge a character?

`python3 tools/evidence.py ASSET [--view oblique_left=PICTURE.png ...]` lists the pictures that reached reconstruction, painting or face fitting and compares extra ones with them. Copies, mirror images, crops and recoloured versions count as reused. A picture that was not used is reported as `unused`; whether it is truly independent is for the owner to say. A character made from front, left, back and right pictures has no independent side view until someone supplies one that no step has seen.

## Eyes that move and lids that close (prototype)

```bash
./misa.sh --face-paint assets/character_001 /private/face_paint_001
./misa.sh --live-eyes assets/character_001 /private/face_paint_001 /private/eyes_001
```

Works on a copy of the repainted model. The eye opening, the iris and the colours are measured on the front picture, the skin is cut open around each eye, a ball goes behind it and new lids lie on the old skin with their rim. Check `eyes.png` first: green is the opening, pink the iris. If they are off, correct the numbers in `eyes.json` and pass the file with `--shapes`.

In Godot turn the bones `LeftEye` and `RightEye` (children of `Head`; local Y looks sideways, local X up and down, about 22 and 15 degrees each way) and set the blend shapes `blink_L` and `blink_R` of the mesh `Lids` from 0 to 1. L and R are the character's own sides. The clips do not touch eyes or lids, so walking and blinking run together.

`report.json` gives, per eye, the smallest distance between lids and ball over the whole movement, how far the eye corners travel, and how many pixels of the ball stay visible at five steps of a blink. `tools/capture_eyes.gd` poses the model in a displayed Godot and checks that it returns to neutral.

The ball carries the eye exactly as the picture has it, with its iris, highlight, shadow and white. Only what the lids hide is made up, from the colours next to it, so an eye that looks far down or aside shows invented parts. If hair covers an outer corner in the picture, that corner is taken from the other eye, mirrored (`partly_hidden_in_the_picture`), and drawn in if the head has no skin there (`outer_corner_drawn_in`).

Limits: one front picture decides both eyes, a very large eye makes a thick lid (up to a millimetre of air so that a straight-line blink clears a round ball), there is no wet line, no lashes as geometry and no mouth. Lids carry the painted lashes with them.

The body and the lids also share three shapes that push the existing skin: `brows_up`, `smile_L` and `smile_R`. Set a shape on both meshes at once. If one would fold the skin over, none is made and `report.json` says why. The mouth cannot open: a generated face has nothing behind the lips.

The file also carries a clip, `face-check`: left blink, right blink, both, gaze, back to neutral, then each other shape and all of them together. Play it in a second `AnimationPlayer` beside idle, walk or run.

## Face points without clicking them all

```bash
./misa.sh --suggest-landmarks /private/head_001 profile.json new_profile.json --all
./misa.sh --suggest-landmarks --score new_profile.suggestions.json reviewed_profile.json
```

Looks for both pupils on the front head picture, then for eye corners, mouth corners, lips, nose and chin. Without `--all` only the pupils go into the new profile. Load it in the reference editor and correct it: a proposal is no measurement, and nothing is fitted to it on its own.

`new_profile.suggestions.json` keeps every proposed point with how sure it is, and for every missing point the reason. It is never rewritten. `--score` compares it with your reviewed profile and writes `new_profile.corrections.json`: distances as shares of the eye distance, points that were missed, points you did not mark, and an empty `reason` per point for your notes.

Works for drawn, painted and rendered faces from the front and turned up to about 20 degrees. It needs white on both sides of a dark iris. Turned further, with one eye covered or closed, it proposes nothing. Faces without a drawn nose get no nose tip, and very pale skin gives no eye corners.

## Which part is hair?

```bash
./misa.sh --hair-regions character_rigged.glb /private/regions_001 --review assets/character_001/review
```

Colour alone takes a dark cape for hair. This also looks at how things hang together and where they are: hair has to be joined to the top of the head, a thin or folded join is where one thing merely touches another, and below the neck the colours of the hair are compared with those of the clothes. Eyes, brows and lashes lie flat on the face, strands stand off it. A ribbon in the hair moves with it and is listed on its own (`accessory`), and what looks like a mixture of hair and skin is listed as `unsure` and stays on the body. Look at `regions.png`: blue hair, orange accessory, green unsure. `proposal.json` goes to `--compose --hair`. The character review uses the same method and falls back to colour alone if it finds no head bone or no clear hair colour.

Limits: hair of nearly the colour of the skin is refused. A cape of exactly the hair's colour that is welded to it over a wide area can still be taken along. The border follows triangles, so on a coarse mesh it is jagged.

## Does this file still belong to this character?

```bash
./misa.sh --lineage assets/character_001 record.json /private/paint_001 /private/eyes_001 /private/combined_001 /private/sway_001
```

Reads the reports that Misa and the tools write and puts them into one record: the pictures, what was asked for and what was really used, every file with its checksum, and the chain of later steps. It says which step was made from an older rig, which file was changed afterwards and which tool is newer than its result. It changes nothing. What an old report does not say stays `null` or `missing`; it is never filled in. The record holds file names but no folders.

## Single locks of hair

```bash
./misa.sh --hair-locks combined_or_sway_preview.glb /private/locks_001
./misa.sh --hair-locks --check /private/locks_001/locks.json combined_or_sway_preview.glb
```

Do this last, on a file whose hair is already a part of its own. Every lock that hangs free and is long for its thickness becomes its own mesh: the ponytail, side strands, long fringe tips. The names go by place and length (`HairTail1`, `HairSideL1`, `HairFringe1`; L is the character's left) and stay the same when the triangles are written in another order. Each node carries its root, the line from root to tip, direction, length and widths under `extras.hair_lock`; material, weights and bones are those of the hair.

Look at `locks.png`. To change a border or a name, edit `locks.json`, run `--check` on it (it finds lines that run from tip to root, wrong roots, triangles used twice and locks that hang on nothing) and split again with `--locks locks.json`. `--without HairSideL1` leaves a lock out; nothing else changes.

Limits: hair that lies on the head or is melted into its neighbours is one surface in a generated model and stays with `Hair`. A ribbon tied into a strand goes with that strand. Borders follow triangles. Cutting a lock out leaves the hole where it grew.

## Face, eyes and hair on one character

```bash
./misa.sh --compose assets/character_001 /private/combined_001 \
    --paint /private/face_paint_001 --eyes /private/eyes_001 --hair assets/character_001/review/proposal.json
```

Every layer is optional (eyes need their paint). To take one back, run it again without that layer: a candidate is always built from the untouched rig, and the tool checks that leaving everything out gives the original bytes.

`report.json` holds what happens where the layers meet, over all keys of all clips and, separately, a 50 degree turn and a 25 degree nod of the head:

- *gap at the cut*: distance between body and hair along the cut;
- *roots sliding on the head*: a closed gap says nothing about this, because skin and hair can slide together;
- *neck*: the most stretched edge;
- *lids*: whether they stay on the skin and off the ball while the head turns, at three steps of a blink;
- *carried_over*: every surviving triangle corner compared with the original (`changed` must be 0; `other_weights` counts the corners near the eyes that were given to the head bone);
- *under_the_hair*: open edges once the hair is hidden. A generated character has no scalp under its hair until you add one (see *Another hairstyle*).

`tools/check_combined.gd` plays all clips together with `face-check` in a displayed Godot and compares every bone with the original at the same moment.

## Characters made by earlier versions

The face repaint also takes characters from before Alpha 4, whose records hold no hashes of the input pictures: `python3 tools/character_review.py ASSET ASSET/review` first, then `--face-paint`. The report then says `unrecorded_inputs`. A hash that exists and differs is still refused.

- A fitted camera with a long lens is fitted again without one, and used if the outline agrees as well.
- If the outline of the head agrees less (0.8 to 0.9, usually loose hair), nose, mouth and eyes must be found on the shape itself.
- Ribbons, clips and glasses, pieces whose colour is neither skin nor hair, are left as they are (`accessory_left_alone`).
- Very coarse meshes around the eyes are refused by `--live-eyes`. The repaint still works there.

## A ponytail that swings

```bash
./misa.sh --hair-sway /private/combined_001/combined-preview.glb /private/sway_001
```

Needs a combined model with the hair split off. The longest piece of hair that leaves the back of the skull gets a chain of bones `Hair_1`, `Hair_2` and so on under `Head`. At rest nothing changes. Copy `tools/hair_sway.gd` into the Godot project (4.4 or later) and put it on a node in the character's scene: it sets up Godot's own `SpringBoneSimulator3D`, with neck, chest and spine as obstacles. Its settings are stiffness, drag, gravity and thickness. Call `reset()` after moving the character to another place in one go.

`tools/check_sway.gd` turns the head and dashes sideways at 30, 60 and 144 frames per second and once with a stall of half a second, and checks shape at rest, swing, settling, jump with reset and the root staying on the head.

## Another hairstyle

```bash
./misa.sh --hairstyle scalp /private/combined_001/combined-preview.glb /private/scalp_001
./misa.sh --hairstyle swap /private/scalp_001/scalp-preview.glb /private/combined_002/combined-preview.glb /private/swap_001
```

`scalp` closes the head under the hair. It continues the visible head smoothly, stays under the hair, and is one plain colour near the hair's. It is a guess, because no picture shows the scalp.

`swap` takes the hair of another combined character of the same person. It lays one face on the other, moves the hair along, copies its own texture, and draws the scalp in where the new hair lies closer. The rest of the character is compared corner by corner and must be unchanged. Dark clothes that a colour selection took for hair stay behind. It refuses heads that differ by more than 6 mm after fitting, and skeletons that lack a bone the hair hangs on. Going back means using the file you started from. Run `--hair-sway` after the swap, not before.

## Lighter copies for the distance

```bash
./misa.sh --lod /private/combined_001/combined-preview.glb /private/lod_001
```

Adds two lighter levels beside each mesh, on the same skeleton and in the same file. Points are left out, never moved, so weights, blend shapes and pictures stay exact. Eyes and mouth, texture seams and the cut between hair and head are protected. `from_metres` in the report is the distance from which 99 % of the surface is less than a pixel off (half a pixel at eyes and mouth), for 1080 lines and a camera of 50 degrees. It is a proposal: decide with your own game camera.

Copy `tools/lod.gd` into the project and put it on a node above the character; it sets Godot's visibility ranges. Without it all levels show at once. `tools/check_lod.gd` renders full and light side by side at each switching distance.

## The same person in every build

```bash
./misa.sh --identity record NAME /private/combined_001/combined-preview.glb /private/name.json
./misa.sh --identity check /private/name.json /private/swap_001/swap-preview.glb
./misa.sh --identity snapshot /private/name.json /private/swap_001/swap-preview.glb /private/builds
```

The record holds signatures of the neutral face, the resting skeleton, the eyes and the height. Hair, clothes and colours may change; a changed face or skeleton is named together with the work that is out of date. `snapshot` keeps a build byte for byte under its hash and `restore` gives it back. The record contains measurements of a character, so keep it private.

## Shared clips

`./misa.sh --motion check CHARACTER.glb` compares a skeleton with the table of roles in `tools/motion.py`. `./misa.sh --motion share SOURCE.glb TARGET.glb NEW_DIRECTORY` plays the clips of one character on another, as `shared-...` beside the target's own. Turns are relative to rest, so bones may be rolled differently; arms and legs point as the source's do. It does not know about ground contact on slopes or objects held in both hands.

## Import into an empty project

`./misa.sh --fresh-import CHARACTER.glb NEW_DIRECTORY --godot /path/to/godot` imports the file into a new Godot project without any cache and compares meshes, pictures, bones, clips and blend shapes with what the file holds.

## Parts that go through each other

`./misa.sh --clipping CHARACTER.glb Hair BODY_NAME REPORT.json --clip run-loop` finds where one part goes through another while a clip plays, also between two frames. It reports the first moment, the deepest crossing, the longest unbroken time and whether it happens only between frames. What already crosses at rest is taken as the design. It reads the clips in the file, so a ponytail moved by Godot's simulator is judged in its resting shape.

## Matching pictures with depth and masks

`./misa.sh --paired-views CHARACTER.glb NEW_DIRECTORY --id LABEL --without Hair` renders colour, depth, normals and part masks from the same cameras, with and without one part. Every file is read back: depth has to land on the mesh, and leaving a part out may change only the pixels where it was seen. A set that is not finished has no `index.json`. The plan says `training_allowed: false`; rights and approval are decided by people.

## Characters from separate pieces

A reconstructed character is one melted surface: the mouth cannot open and clothes cannot come off. The other way is to build a character from pieces that share one skeleton. `tools/assemble.py` is the workshop for that: `Character(SOURCE)` takes bones and clips from a rigged file, `bones`, `bone` and `swing` add chains and baked movement, `piece` adds a mesh with its picture, weights, face shapes and a role (body, face, eye, mouth, hair, garment), `encode` gives the file. The shapes themselves have to come from somebody: an artist, a licensed model or your own script. Any file with those roles works with the rest:

```bash
./misa.sh --outfits list CHARACTER.glb
./misa.sh --outfits wear CHARACTER.glb OTHER.glb NEW.glb                 # the other one's clothes, or --take hair
./misa.sh --outfits fit BODY.glb CHARACTER.glb NEW.glb                   # clothes made for one body on another
./misa.sh --outfits table NEW.json --outfits A.glb B.glb --hair C.glb D.glb --limit-mm 3
```

A swap needs the same skeleton. Everything not swapped stays the same to the byte, and putting the old piece back gives the old file. `fit` moves each garment point with the skin below it and reports ease, stretch and points inside the body. `table` puts every hairstyle on every outfit, plays every clip, looks between frames too and says which pairs clash.

## Large movements

`./misa.sh --deformation CHARACTER.glb REPORT.json --clip range.glb` turns the head, lifts arms and legs, bends elbows and knees, and plays every clip. For each it reports folded triangles, stretch, how thin the joints get and how far seams open, with the bone and triangle numbers. `range.glb` plays the same turns for looking at. `--compare OLD_REPORT.json` lists what a change made better and worse. Wider weights round off a fold but make the joint thinner: compare both.

## Hair in a running game

`tools/hair_sway.gd` swings the chains `Hair_`, `HairL_` and `HairR_`. `tools/check_sway.gd -- FILE REPORT.json HairL_` tests one chain at 30, 60 and 144 frames a second, with a stall, a jump and a dash. `tools/record_motion.gd` writes what the bones did in Godot, and `--clipping ... --poses POSES.json` checks clothes against exactly that.

## How long does a frame take?

`godot --path EMPTY_PROJECT --script tools/measure_speed.gd -- CHARACTER.glb REPORT.json` draws 1, 8 and 24 walking characters, full and with lighter copies. The report names the graphics card; numbers from a software renderer are marked and mean nothing for a game. Smooth characters made of pieces want finer levels: `./misa.sh --lod FILE NEW --levels-mm 0.4 1.2 4`.

## How exact is a fitted camera?

`python3 tools/calibrate_views.py ... --fine` goes on between the steps of the search. `./misa.sh --camera-proof CHARACTER.glb REPORT.json --fine` draws outlines with 64 known cameras and measures the answer. On one private character the worst error in the turn fell from 3 to 0.3 degrees, and a view the search never saw fell from 6 to under 1 thousandth of the figure's height. Without `--fine` a camera may be off by more than the change you want to judge. Use one camera for both sides of a comparison.

## Face points from the side

`./misa.sh --suggest-landmarks HEAD PROFILE NEW --all` now also looks at the left and right picture: nose tip, lips and chin, where bare skin makes the outline. These places belong to the direction of view and are not fixed points of the mesh. Covered or unclear outlines give a reason and no point.

## Bringing a head closer to pictures

`./misa.sh --fit-views CHARACTER.glb JOB.json NEW_DIRECTORY` changes eight smooth measures of a face until its outline agrees with the pictures marked `fit`. Pictures marked `judge` are kept back: unless the head gets better there too, and no part of the face gets worse anywhere, nothing is written. Cameras are given and never moved. Eyes, mouth line and neck are held. It needs a character made of pieces.

## Which picture may be used for what?

`./misa.sh --pools ledger.json add PICTURE --id NAME --family PERSON --pool development --creator WHO --uses fitting,evaluation` keeps a private list. One person is in one pool, copies and crops of a picture cannot slip into another, nothing made from a picture is allowed more than the picture, and the final pool judges one finished model once. The list holds what the owner says; it does not know the law.

## A rehearsal of training

`./misa.sh --hair-pilot plan | render | train | judge` runs a small training from start to end with people drawn from random numbers: a frozen plan, people kept apart between training and test, matching pictures with masks and depth, a fixed rule to beat, and a decision that also needs pictures made elsewhere. `cost RATES.json` turns your own prices into the cost of one accepted result. It is a rehearsal: real training needs pictures with training rights and approval. See `docs/training.md`.
