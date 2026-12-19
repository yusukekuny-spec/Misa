#!/usr/bin/env bash
# Misa one-time launcher setup (Linux).  Run once:   bash setup-launcher.sh
# Makes the Misa files executable, adds Misa to your application menu and puts a double-clickable
# "Misa" icon on your Desktop.  Undo with:   bash setup-launcher.sh --remove
set -u
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
DESK="$(xdg-user-dir DESKTOP 2>/dev/null || true)"; [ -d "${DESK:-}" ] || DESK="$HOME/Desktop"

if [ "${1:-}" = "--remove" ]; then
    rm -f "$APPS/misa.desktop" "$DESK/Misa.desktop"
    echo "Removed the Misa menu entry and desktop icon (the Misa folder is untouched)."
    exit 0
fi

[ -f "$DIR/misa.py" ] || { echo "misa.py not found next to this script ($DIR)."; exit 1; }
chmod +x "$DIR/misa.sh" "$DIR/misa.py" "$DIR/setup-launcher.sh" 2>/dev/null

write_entry() {   # $1 = target file
    cat > "$1" <<DESKTOP
[Desktop Entry]
Type=Application
Name=Misa
Comment=Local AI pictures (ComfyUI), offline and self-adjusting
Exec=bash ./misa.sh
Path=$DIR
Terminal=true
Categories=Graphics;
DESKTOP
    chmod +x "$1"
}

mkdir -p "$APPS" && write_entry "$APPS/misa.desktop" && echo "Added Misa to the application menu."
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS" 2>/dev/null
if [ -d "$DESK" ]; then
    write_entry "$DESK/Misa.desktop"
    command -v gio >/dev/null 2>&1 && gio set "$DESK/Misa.desktop" metadata::trusted true 2>/dev/null
    echo "Put an Misa icon on the Desktop ($DESK). If it shows greyed out, right-click it and choose"
    echo "'Allow Launching' (GNOME) - KDE needs nothing more."
fi
echo "Done. Double-click Misa on the Desktop, or search for 'Misa' in the menu."
echo "If you move the Misa folder, run this script again from its new location."
