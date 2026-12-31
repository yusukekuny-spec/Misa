# Misa 0.2.0-alpha.5 for CachyOS

Fixes Alpha 4 self-update failures. Failed first-run downloads prompt for a retry on restart. The installer collects choices before executing the queue. Menu 1 accepts either a folder or a ZIP and passes each selected seed to reconstruction. Use menu 7 → 4 directly from Alpha 3 or Alpha 4.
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
sha256sum -c Misa-0.2.0-alpha.5-CachyOS.tar.gz.sha256
and tar -xzf Misa-0.2.0-alpha.5-CachyOS.tar.gz
and cd Misa-0.2.0-alpha.5-CachyOS
and ./misa.sh
```

## First run and menu 12

Choose engine, reconstruction weights, optional picture model, portable tools and GPU check before confirming. Disk estimates cover known model sizes only. Leave the terminal open until setup exits. Run again for the normal menu. Menu 12 resumes unfinished work. See logs/setup-report.json. Checksum or download failures require review. No weights are bundled.

## Character creation in menu 1

* Reuse an identity across outfits to recall its height. Confirm the height including shoes and hair. Keep the dense master for later edits if disk permits.
* Start with one seed. Enter up to nine distinct comma-separated seeds for sequential reconstructions. Each attempt keeps its own asset folder. comparison.json ranks comparable verified outputs by motion and warnings. Inspect likeness separately.
* Rigging retries poor heat weights, protects upper geometry during budget reduction and checks local weight changes against idle, walk and run. See rig.json for motion_before, weight_trials and stretch under blender. A warning above 2.5× merits inspection in motion.
* The review directory contains estimates from the front input and a colour-based hair proposal when supported. Inspect alignment.png and selection.png. The optional hair-preview.glb separates existing faces without rebuilding the scalp. Check for missing strands and included skin or clothes. It never replaces the main export. A failed estimate does not invalidate a good mesh.
* Front estimates do not establish independent profile quality. Experimental face fitting stays opt-in. See docs/refinement.md for offline tools. Review needs NumPy and Pillow. Some offline operations also need SciPy.

## Validation scope

Two existing animated exports were replayed in Blender and imported in Godot 4.8 with intact idle, walk and run tracks. Peak running edge ratios fell from 2.24 to 1.98 and from 3.42 to 2.55. The heavier export went from 82,986 to 59,997 triangles. These are replay results. Fresh GPU reconstruction, heat retry on a new character, independent side views, neck attachment under wider motion and hair selection quality still require validation.
