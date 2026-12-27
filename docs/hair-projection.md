# Hairline colour correction in Misa 0.1.18

For standing characters generated with Pixal3D multi-view, Misa checks the sides of the head after colour projection. It needs two aligned views and picture matching enabled. It estimates colour changes from nearby points on the model with similar original colours. If the transferred colour differs sharply from that estimate, Misa blends it toward the local estimate. Sparse areas and the forward facial plane are excluded. It uses Blender's NumPy and requires no new model.

The correction assumes an upright, centred figure with ordinary humanoid proportions. Check the ear edges, jewellery, narrow locks, face paint and intentional highlights. This changes the base colour texture only. It cannot separate fused geometry or add moving hair.

## Reuse existing raw geometry

Run from the installation folder, replacing ASSET_ID with a saved character's folder name.

```bash
./misa.sh --resume ASSET_ID
```

The first run after updating rebuilds affected stages. Allow room for a backup. Resume runs Godot checks and restores prior files on failure. The count under blender.pictures.temple_repaired in qa.json includes texels corrected at more than half strength. Treat it as activity, never as a quality score.

## Limit correction to selected hair

1. Follow the [reference editor guide](replay.md#reference-editor) using the exact PNG views used by the asset. If needed, use a fresh folder containing copies of only the used-* PNGs from its reference directory, renamed with a common prefix and direction suffix.
2. Select Region. Trace Front hair, Back hair or Ponytail with at least three points. A small outline can restrict the correction to a single lock. Mark visible views only. Save profile.
3. Run the command below. View names, dimensions and image hashes must match. Misa saves the validated profile inside the asset spec. Editing the external file has no effect until you apply it again.

```bash
./misa.sh --resume ASSET_ID --profile /path/to/profile.json
```

A texel is eligible if a marked hair polygon covers its sampling footprint in at least one contributing view. Overlapping skin or facial features exclude that sample in that view. Every marked hair view must align and contribute samples. The correction still requires local evidence. A polygon cannot force a repaint.

Landmarks are retained for later fitting. The asset keeps its existing height unless you explicitly pass --size-m. To remove the saved restriction and return to automatic correction, run

```bash
./misa.sh --resume ASSET_ID --profile off
```
