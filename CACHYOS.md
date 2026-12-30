# Misa 0.2.0-alpha.1 for CachyOS

Portable Linux x86-64 preview. Use a fresh writable directory in your home folder. Keep your existing installation and private assets separate. With both downloads in the same directory, run

```bash
sha256sum -c Misa-0.2.0-alpha.1-CachyOS.tar.gz.sha256 &&
tar -xzf Misa-0.2.0-alpha.1-CachyOS.tar.gz &&
cd Misa-0.2.0-alpha.1-CachyOS &&
./misa.sh --version
./misa.sh --help
```

Launch with `./misa.sh`. Use Bash, Python 3.12 and Git. Additional analysis tools need NumPy and Pillow. GPU setup, ComfyUI, model weights, Blender and Godot are separate. Keep working AMD drivers and ROCm environments intact. Review setup prompts and model terms before downloading anything.

Includes profile diagnostics, attachment checks, import retry and Godot camera planning. Experimental fitting stays opt-in. See STATUS.md for limitations. Linux launcher smoke-tested. Native CachyOS reconstruction and displayed captures remain unverified for this package.
