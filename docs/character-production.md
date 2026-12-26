# Image-based character production

## What runs today

For a matched set of front, left, back and right images, check spec.json for pixal3d_mv. Only this path enables detail projection with known cameras when picture matching is on. Without the multi-view weights a view set can fall back to a single picture. Auto selects Pixal3D with MoGe when both are installed, otherwise TRELLIS.2. Explicit TRELLIS.2 bypasses multi-view. A colour correction alone cannot restore a missing iris or move a fringe.

| Role | Bundled download choices or recognized families |
| --- | --- |
| Shape and texture | TRELLIS.2 INT8 ConvRot or BF16, Pixal3D INT8 ConvRot, Pixal3D multi-view INT8 ConvRot |
| Shared components | TRELLIS.2 shape and texture VAEs, DINOv3-L, MoGe 2 ViT-L for single-view Pixal3D |
| Preparation | BiRefNet, BiRefNet v2 DIS5K, Real-ESRGAN x4 |
| Image downloads | SD 1.5, SDXL Base, Z-Image Turbo, FLUX.2 klein 4B, FLUX.1 schnell FP8, Qwen-Image FP8 |
| Editing | Qwen-Image-Edit 2511 FP8, Lightning and Multiple Angles LoRAs |
| Additional image families recognized | SD 1.x and 2.x, SDXL Refiner, SD 3.x, FLUX.1 dev, Chroma, FLUX.2, Z-Image, Lumina 2 |

Recognition does not certify every checkpoint. These image generators are optional for supplied images.

## Next experiments, in order

1. Compare the existing weighted blend with selecting a single consistent source for each high-contrast facial patch. Use [texrecon](https://github.com/nmoehrle/mvs-texturing) as a reference for view selection and seam leveling. Keep the current blend on low-contrast patches. Reject a change that sharpens the front but introduces a seam in profile.
2. Test [xatlas](https://github.com/jpcy/xatlas) as an optional UV layout alongside Blender Smart Project. Compare overlapping faces, seams crossing eyelids and pixels per square centimetre on the face at identical texture size. Preserve original UVs on failure.
3. Compare [Hunyuan3D-2mv](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) shape against Pixal3D multi-view on the same four inputs. Validate camera order, scale and mesh export independently before transferring colour. Compare [CharacterGen](https://github.com/zjp-shadow/CharacterGen) for single images. Treat [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) as a separate PBR experiment. [InstantMesh](https://github.com/TencentARC/InstantMesh) and [TripoSR](https://github.com/VAST-AI-Research/TripoSR) are secondary baselines.
4. Fit an artist-owned head with eyelid and mouth loops to a generated surface. Preserve vertex order for blink and smile shapes. Evaluate [NICP](https://github.com/riccardomarin/NICP) as registration research only, given its separate body model requirement. [UniRig](https://github.com/VAST-AI-Research/UniRig) is a skeleton and skinning candidate with CUDA dependencies.

No new dependency is installed. Check each code, weight and asset license separately before distribution. Require a clean Linux AMD run before offering a new backend. Record versions, peak VRAM, elapsed time and any CPU fallback.

## Repeatable comparison

Keep source views, seed, detail, atlas size, triangle budget, camera, lighting and pose fixed. Use a copy of the asset directory. Compare the raw GLB, matched GLB and quad result in unlit base colour and lit normal-map previews at front, both 45-degree views and profile. Check each eye, hairline, ear, collar, fingers and accessory boundaries. Inspect the Blender report for per-view outline match, agreement, motion, blocked_by_depth_or_frame and painted coverage. The rig report's bake_pass_pixels counts atlas pixels. Far includes padding and unfilled includes empty background, so neither count measures visible defects alone. Record blink, jaw and shoulder deformation separately from neutral appearance.
