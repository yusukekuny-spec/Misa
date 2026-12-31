#!/usr/bin/env bash
# Misa launcher for Linux / macOS. Run from anywhere, or double-click Misa.desktop.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR" || exit 1
export PYTHONUTF8=1 PYTHONUNBUFFERED=1
# --jsonl (another program runs Misa): standard output is only for Misa's events, so this script talks on standard error
JSONL=""
for a in "$@"; do [ "$a" = "--jsonl" ] && JSONL=1; done
[ -n "$JSONL" ] && exec 3>&1 1>&2
# Only wait for a keypress when a person is at the keyboard (not in scripts or pipes)
pause() { if [ -t 0 ] && [ -t 1 ]; then read -r -p "Press Enter to close..." _; fi; }
if [ -x "$DIR/runtime/python/bin/python3" ]; then
    PY="$DIR/runtime/python/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
    PY=python3
else
    echo "Python 3 not found. Install it (CachyOS/Arch: sudo pacman -S python; Debian/Ubuntu: sudo apt install python3) and retry."
    pause
    exit 1
fi
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)' 2>/dev/null; then
    echo "Misa needs Python 3.8 or newer; found: $("$PY" --version 2>&1)."
    pause
    exit 1
fi
if [ "$1" = "--face-detail" ]; then
    shift
    exec "$PY" "$DIR/tools/face_detail.py" "$@"
fi
if [ "$1" = "--face-paint" ]; then
    shift
    exec "$PY" "$DIR/tools/face_paint.py" "$@"
fi
if [ "$1" = "--live-eyes" ]; then
    shift
    exec "$PY" "$DIR/tools/live_eyes.py" "$@"
fi
if [ "$1" = "--compose" ]; then
    shift
    exec "$PY" "$DIR/tools/compose.py" "$@"
fi
if [ "$1" = "--hair-regions" ]; then
    shift
    exec "$PY" "$DIR/tools/hair_regions.py" "$@"
fi
if [ "$1" = "--hair-locks" ]; then
    shift
    exec "$PY" "$DIR/tools/hair_locks.py" "$@"
fi
if [ "$1" = "--outfits" ]; then
    shift
    exec "$PY" "$DIR/tools/outfits.py" "$@"
fi
if [ "$1" = "--deformation" ]; then
    shift
    exec "$PY" "$DIR/tools/deformation.py" "$@"
fi
if [ "$1" = "--camera-proof" ]; then
    shift
    exec "$PY" "$DIR/tools/camera_proof.py" "$@"
fi
if [ "$1" = "--fit-views" ]; then
    shift
    exec "$PY" "$DIR/tools/fit_views.py" "$@"
fi
if [ "$1" = "--pools" ]; then
    shift
    exec "$PY" "$DIR/tools/pools.py" "$@"
fi
if [ "$1" = "--hair-pilot" ]; then
    shift
    exec "$PY" "$DIR/tools/hair_pilot.py" "$@"
fi
if [ "$1" = "--lineage" ]; then
    shift
    exec "$PY" "$DIR/tools/lineage.py" "$@"
fi
if [ "$1" = "--suggest-landmarks" ]; then
    shift
    exec "$PY" "$DIR/tools/suggest_landmarks.py" "$@"
fi
if [ "$1" = "--hair-sway" ]; then
    shift
    exec "$PY" "$DIR/tools/hair_sway.py" "$@"
fi
if [ "$1" = "--hairstyle" ]; then
    shift
    exec "$PY" "$DIR/tools/hairstyle.py" "$@"
fi
if [ "$1" = "--lod" ]; then
    shift
    exec "$PY" "$DIR/tools/lod.py" "$@"
fi
if [ "$1" = "--clipping" ]; then
    shift
    exec "$PY" "$DIR/tools/clipping.py" "$@"
fi
if [ "$1" = "--paired-views" ]; then
    shift
    exec "$PY" "$DIR/tools/paired_views.py" "$@"
fi
if [ "$1" = "--identity" ]; then
    shift
    exec "$PY" "$DIR/tools/identity.py" "$@"
fi
if [ "$1" = "--motion" ]; then
    shift
    exec "$PY" "$DIR/tools/motion.py" "$@"
fi
if [ "$1" = "--fresh-import" ]; then
    shift
    exec "$PY" "$DIR/tools/fresh_import.py" "$@"
fi
if [ "$1" = "--refine" ]; then
    shift
    exec "$PY" "$DIR/tools/refine.py" "$@"
fi
# misa.py cut short (power loss during an update or a copy): put back a complete copy before starting
complete() { [ -s "$1" ] && tail -c 4000 "$1" 2>/dev/null | grep -q '__name__ == "__main__"' \
    && "$PY" -c 'import ast, sys; ast.parse(open(sys.argv[1], encoding="utf-8").read())' "$1" 2>/dev/null; }
if [ "$1" != "--rollback" ] && ! complete "$DIR/misa.py"; then
    echo "misa.py is incomplete or damaged (an update or a copy was cut off?). Repairing it ..."
    mkdir -p "$DIR/versions"
    [ -f "$DIR/misa.py" ] && cp "$DIR/misa.py" "$DIR/versions/failed-$(date +%Y%m%d-%H%M%S).py" 2>/dev/null
    fixed=""
    # 1) Misa's own git copy (the version that was being installed had passed its tests already)
    if [ -d "$DIR/.git" ] && command -v git >/dev/null 2>&1 && git -C "$DIR" show HEAD:misa.py > "$DIR/misa.py.tmp" 2>/dev/null \
        && complete "$DIR/misa.py.tmp"; then
        git -C "$DIR" ls-files -s misa.py | grep -q '^100755' && chmod +x "$DIR/misa.py.tmp"   # same mode: git sees no change
        mv "$DIR/misa.py.tmp" "$DIR/misa.py" && fixed="Misa's git copy"
    fi
    # 2) the newest saved version
    if [ -z "$fixed" ]; then
        V="$(ls -1 "$DIR"/versions/misa-*.py 2>/dev/null | sed -E 's/^(.*-([0-9]{8}-[0-9]{6})\.py)$/\2\t\1/' | sort -r | cut -f2- | while IFS= read -r f; do complete "$f" && printf '%s\n' "$f"; done | sed -n 1p)"
        if [ -n "$V" ] && cp "$V" "$DIR/misa.py.tmp" && mv "$DIR/misa.py.tmp" "$DIR/misa.py"; then
            printf '%s\n' "$(basename "$V")" > "$DIR/versions/restored.txt"
            fixed="$(basename "$V")"
        fi
    fi
    rm -f "$DIR/misa.py.tmp"
    if [ -z "$fixed" ]; then
        echo "No complete copy found. Put a fresh misa.py (from where you got Misa) into $DIR;"
        echo "your models, settings and pictures are not touched."
        pause
        exit 1
    fi
    echo "Repaired from $fixed."
fi
# ./misa.sh --rollback [N]  works even if misa.py is broken: restore the Nth newest saved version
if [ "$1" = "--rollback" ]; then
    N="${2:-1}"
    V="$(ls -1 "$DIR"/versions/misa-*.py 2>/dev/null | sed -E 's/^(.*-([0-9]{8}-[0-9]{6})\.py)$/\2\t\1/' | sort -r | cut -f2- | while IFS= read -r f; do cmp -s "$f" "$DIR/misa.py" || printf '%s\n' "$f"; done | sed -n "${N}p")"
    if [ -z "$V" ]; then echo "No saved version number $N in versions/."; pause; exit 1; fi
    mkdir -p "$DIR/versions"
    cp "$DIR/misa.py" "$DIR/versions/failed-$(date +%Y%m%d-%H%M%S).py" 2>/dev/null
    cp "$V" "$DIR/misa.py.tmp" && mv "$DIR/misa.py.tmp" "$DIR/misa.py" && printf '%s\n' "$(basename "$V")" > "$DIR/versions/restored.txt" && echo "Restored $(basename "$V")."
    pause
    exit 0
fi
# ... and Misa takes this script's place, so that a signal to the process that was started reaches Misa itself
[ -n "$JSONL" ] && exec "$PY" "$DIR/misa.py" "$@" 1>&3 3>&-
"$PY" "$DIR/misa.py" "$@"
status=$?
# keep a double-click window open if Misa stopped with an error (130/143 = Ctrl+C or window closed)
if [ "$status" -ne 0 ] && [ "$status" -ne 130 ] && [ "$status" -ne 143 ]; then
    echo; echo "Misa exited with code $status."
    # the rollback hint: only for a crash (70) or an misa.py that does not even parse, and only after an update
    # (some saved version differs from the running misa.py); a normal "could not do it" (1) says what to do itself
    broken=0
    [ "$status" -eq 70 ] && broken=1
    [ "$status" -eq 1 ] && ! "$PY" -c 'import ast, sys; ast.parse(open(sys.argv[1], encoding="utf-8").read())' "$DIR/misa.py" 2>/dev/null && broken=1
    [ "$broken" -eq 1 ] && for f in "$DIR"/versions/misa-*.py; do
        if [ -f "$f" ] && ! cmp -s "$f" "$DIR/misa.py"; then echo "If this started after an Misa update, run: ./misa.sh --rollback"; break; fi
    done
    pause
fi
exit "$status"
