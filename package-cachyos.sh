#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
name=Misa-0.2.0-alpha.2-CachyOS
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/$name/tools"
cp misa.py misa.sh STATUS.md CACHYOS.md "$tmp/$name/"
mkdir -p "$tmp/$name/docs"
cp docs/refinement.md "$tmp/$name/docs/"
cp tools/*.py tools/*.gd "$tmp/$name/tools/"
chmod +x "$tmp/$name/misa.sh"
sed -i 's/^MISA_VERSION = "0.2.0-dev"$/MISA_VERSION = "0.2.0-alpha.2"/' "$tmp/$name/misa.py"
tar --sort=name --mtime=@0 --mode=u+rwX,go+rX,go-w --owner=0 --group=0 --numeric-owner -C "$tmp" -cf - "$name" | gzip -n > "$name.tar.gz"
sha256sum "$name.tar.gz" > "$name.tar.gz.sha256"
mkdir "$tmp/check"
tar -xzf "$name.tar.gz" -C "$tmp/check"
cd "$tmp/check/$name"
./misa.sh --version | grep -Fx 'Misa 0.2.0-alpha.2'
./misa.sh --help >/dev/null
python3 -m compileall -q misa.py tools
