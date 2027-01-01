# Misa 0.2.0-alpha.12 for CachyOS

## New in Alpha 8

* Moving eyes keep the look of your picture: its own iris, highlight, lash line and lid shape. In Alpha 7 they were drawn anew and looked worse.
* Hair is told from dark clothes, and skin colour no longer lands on strands and ribbons.
* `--hair-regions GLB OUT` shows which part is hair, `--hair-locks GLB OUT` makes the ponytail, side strands and fringe tips separate pieces.
* `--suggest-landmarks` proposes the points of a face for you to correct; tried on other characters too.
* `--lineage ASSET RECORD.json STEPS` tells whether a preview still belongs to the current character.

Previews made with Alpha 7's `--live-eyes` should be made again: `--face-paint`, `--live-eyes`, `--compose`, in that order.

## New in Alpha 7

Two repairs reach every new character by themselves:

* The small relief (normal map) of reconstructed characters was lit from the wrong side. New characters are right; for one you already have, choose menu 6 to check and rig it again, or `./misa.sh --recheck ASSET`.
* Misa checks that every picture reaches its own place in the 3D model's job before it starts, and that the detailed master and the game model did not change places.

The rest is optional, works on a copy and never replaces your character. Each command needs a new output folder.

| Command | What you get |
|---|---|
| `--face-paint ASSET OUT` | face repainted from the front picture, without hair or brow colour on the skin |
| `--live-eyes ASSET PAINT OUT` | eyeballs that move, lids that close, raised brows, smile |
| `--compose ASSET OUT --paint ... --eyes ... --hair ...` | the above and separate hair in one file |
| `--hair-sway GLB OUT` | a ponytail that swings in Godot |
| `--hairstyle scalp` / `swap` | a closed head under the hair, and another outfit's hairstyle |
| `--lod GLB OUT` | lighter copies for the distance |
| `--motion share FROM TO OUT` | one character's clips on another |
| `--identity`, `--fresh-import`, `--clipping`, `--paired-views` | checks: same person, clean Godot import, parts going through each other, matching pictures |

They need NumPy, SciPy and Pillow in the Python that starts Misa. Start with [the instructions](docs/refinement.md). A mouth that opens is not included. All previews still need your eye: nothing here judges beauty.

## Update or install

* On a Git installation, choose 7 → 4 and restart. Check with `./misa.sh --version`.
* For the original Alpha 1 and 2 archives, first use the [Alpha 3 migration helper and checksum](https://github.com/yusukekuny-spec/Misa/releases/tag/v0.2.0-alpha.3-cachyos). Download both helper files to Downloads and run these commands from the existing Misa directory in Fish. Stop if verification fails.

```fish
pushd ~/Downloads
sha256sum -c upgrade-cachyos.py.sha256
and popd
and python3 -I ~/Downloads/upgrade-cachyos.py .
and ./misa.sh --version
```

After the helper succeeds, run Misa and use 7 → 4 if still on Alpha 3. The helper refuses conflicting local edits. Keep the original installation and private assets until verification succeeds.

* For a fresh installation, download the tar.gz and corresponding .sha256 into the same folder. In Fish run

```fish
sha256sum -c Misa-0.2.0-alpha.12-CachyOS.tar.gz.sha256
and tar -xzf Misa-0.2.0-alpha.12-CachyOS.tar.gz
and cd Misa-0.2.0-alpha.12-CachyOS
and ./misa.sh
```

## First run and menu 12

Choose engine, reconstruction weights, optional picture model, portable tools and GPU check before confirming. At the end choose whether Misa downloads everything, or you do: then Misa writes `downloads/DOWNLOADS.html` with every link and checksum, and checks and installs the files you put into `downloads/`. The summary lists the size of every chosen model. Setup shows each file with progress and time left. Leave the terminal open until setup exits. Run again for the normal menu. Menu 12 resumes unfinished work. See logs/setup-report.json. Checksum or download failures require review. No weights are bundled.

## Character creation in menu 1

* Reuse an identity across outfits to recall its height. Confirm the height including shoes and hair. Keep the dense master for later edits if disk permits.
* Start with one seed. Enter up to nine distinct comma-separated seeds for sequential reconstructions. Each attempt keeps its own asset folder. comparison.json ranks comparable verified outputs by motion and warnings. Inspect likeness separately.
* Rigging retries poor heat weights, protects upper geometry during budget reduction and checks local weight changes against idle, walk and run. See rig.json for motion_before, weight_trials and stretch under blender. A warning above 2.5× merits inspection in motion.
* The review directory contains estimates from the front input and a colour-based hair proposal when supported. Inspect alignment.png and selection.png. The optional hair-preview.glb separates existing faces without rebuilding the scalp. Check for missing strands and included skin or clothes. It never replaces the main export. A failed estimate does not invalidate a good mesh.
* Front estimates do not establish independent profile quality. Experimental face fitting stays opt-in. See docs/refinement.md for offline tools. Review needs NumPy and Pillow. Some offline operations also need SciPy.

## Validation scope

Checked on a computer without a graphics card: the full test suite; ComfyUI 0.50.0 accepting every 3D job; mesh clean-up, rigging and picture transfer with real Blender 5.3.1 and Godot 4.8; the optional tools on four existing characters of one person, looked at in Godot with a software renderer. Not checked: a new reconstruction on a real card, speed in a game, and a second real person.
