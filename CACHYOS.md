# Misa 0.2.0-alpha.2 for CachyOS

Portable Linux x86-64 preview. Use a fresh writable directory in your home folder. Keep your existing installation and private assets separate. With both downloads in the same directory, run

```bash
sha256sum -c Misa-0.2.0-alpha.2-CachyOS.tar.gz.sha256 &&
tar -xzf Misa-0.2.0-alpha.2-CachyOS.tar.gz &&
cd Misa-0.2.0-alpha.2-CachyOS &&
./misa.sh --version
./misa.sh --help
```

Launch with `./misa.sh`. Use Bash, Python 3.12 and Git. Additional analysis tools need NumPy and Pillow. GPU setup, ComfyUI, model weights, Blender and Godot are separate. Keep working AMD drivers and ROCm environments intact. Review setup prompts and model terms before downloading anything.

## New in Alpha 2

The three offline refinement tools are opt-in. Open docs/refinement.md for inputs and examples. No GPU or model downloads are needed for these commands.

On CachyOS, use a Python environment with NumPy, Pillow and SciPy. If missing, the system packages are python-numpy, python-pillow and python-scipy. Run from the extracted directory.

```bash
./misa.sh --refine --help
./misa.sh --refine rig "/absolute/path/to/character_rigged.glb" "$HOME/misa-rig-test" --repair
```

Use an existing single-mesh Misa rigged export and a new output folder. The rig tool writes report.json and creates candidate.glb only if its sampled stretch checks improve. Hair mode proposes and separates editable mesh parts. Face mode measures local texture offsets and generates a comparison image. Review results before adopting a candidate. The original model stays unchanged.

This is a portable prerelease. Testing on the target CachyOS GPU is still pending for this build.
