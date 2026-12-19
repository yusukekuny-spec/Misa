# Prompt for image AIs

Give this to the AI that makes your reference pictures (fill in the [ ] parts). Misa prints the same
text with `./misa.sh --picture-prompt` or menu 9 (Help) -> P.

```
Create 3D-modeling reference images of: [ASSET NAME] - [DESCRIPTION]
Asset type: [character | monster/creature | prop | weapon | vehicle | building/structure]

DELIVERY
- 4 separate PNG files, one view each (never several views in one image):
    [asset-name]_front.png
    [asset-name]_left.png
    [asset-name]_back.png
    [asset-name]_right.png
  asset-name: lowercase letters, digits and underscores only (e.g. sana, cave_troll, oak_chest).
- If you can send files as a bundle, put the 4 PNGs in [asset-name].zip with no folders inside.
- If you can only make one image, make [asset-name]_front.png alone.

THE FOUR VIEWS (all four show the same moment, same pose, same scale, same position)
- front: the asset faces the camera.
- left: the asset turned so its OWN LEFT side faces the camera (it looks toward the image's left edge).
- back: the asset seen from directly behind.
- right: its OWN RIGHT side faces the camera (it looks toward the image's right edge).
- For an object with no clear front (a barrel, a rock), pick its most interesting side as the front
  and turn it 90 degrees for each next view.

EVERY IMAGE
- Square, 2048 x 2048 px (at least 1024), PNG.
- Exactly one asset, the whole of it in view, nothing cut off, centred, filling about 85-90% of the
  image in its largest direction, at the same size in every view.
- Camera at the asset's mid-height, perfectly level, straight on, long lens (no perspective distortion,
  no tilt, no three-quarter angle, no close-ups).
- Plain flat light-grey background (or fully transparent). No floor, ground, cast shadow, text,
  labels, arrows, frame, watermark or second object.
- Soft, even studio lighting from the front. No strong highlights, dark shadows, rim light, fog,
  glow, motion blur, particles or depth-of-field blur.
- Crisp detail in the face, eyes, hands, claws, edges, trims and small parts.
- Identical design, colours, materials and proportions in all four views.

BY ASSET TYPE
- Character / humanoid: A-pose, arms 30-45 degrees from the body, hands open with fingers slightly
  apart, legs slightly apart, feet flat and fully visible. Neutral face, mouth closed, eyes open,
  looking straight ahead. Hair, capes and loose cloth close to the body.
- Monster / creature: neutral standing pose on all its legs, limbs slightly apart so none overlap
  in the front view, mouth closed, tail, wings and tentacles relaxed and visible (wings half-open),
  feet or paws fully visible. For a four-legged creature the left and right views are the most important.
- Prop / weapon / tool: the object alone, upright in its natural resting orientation (a sword
  point-down or lying flat, a chest closed), no hands holding it, no stand.
- Vehicle: wheels or legs on the same level, doors and hatches closed, nothing moving.
- Building / structure: the whole thing in view, no terrain around it, no people.

DO NOT
- Do not put several views, a turnaround sheet, a colour palette or notes in one image.
- Do not add a pedestal, a base, a ground plane or a scene.
```

Then: `./misa.sh --make3d NAME.zip` (or the folder, or `NAME_front.png`). The four views are used together with
Pixal3D multi-view (menu 5 downloads it); with TRELLIS.2 only the front is used. A single picture or a turnaround
sheet still works.
