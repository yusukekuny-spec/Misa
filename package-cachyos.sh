#!/usr/bin/env bash
# Run in a clean release checkout. Never rewrite a tracked version at packaging time.
set -euo pipefail
cd "$(dirname "$0")"
version=$(python3 -I misa.py --version)
[[ $version =~ ^Misa\ ([0-9]+\.[0-9]+\.[0-9]+(-[a-z]+\.[0-9]+)?)$ ]] || exit 1
name=Misa-${BASH_REMATCH[1]}-CachyOS
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git diff --exit-code HEAD --quiet
git archive --format=tar --prefix="$name/" HEAD | gzip -n > "$name.tar.gz"
tar -xzf "$name.tar.gz" -C "$tmp"
# Verify the exact set of tracked file contents before shipping the archive.
git ls-files -z | while IFS= read -r -d '' file; do
    cmp -- "$file" "$tmp/$name/$file"
done
test -x "$tmp/$name/misa.sh"
(
    cd "$tmp/$name"
    ./misa.sh --version | grep -Fx "$version"
    ./misa.sh --help >/dev/null
    test -s tools/refine.py
    test -s docs/refinement.md
    python3 -m compileall -q misa.py tools
)
sha256sum "$name.tar.gz" > "$name.tar.gz.sha256"
