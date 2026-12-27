"""Build an offline, editable reference profile. Requires Pillow and NumPy. Reads PNG files only."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

VIEWS = ("front", "left", "back", "right")
MAX = 32 << 20


def pictures(source):
    """Never unpack a ZIP or choose between duplicate directions."""
    stack = {}
    def add(name, size, read):
        m = re.fullmatch(r"(.+)_(front|left|back|right)\.png", Path(name).name, re.I)
        if not m:
            return
        base, view = m[1].casefold(), m[2].lower()
        if view in stack or any(k != base for k, _ in stack.values()):
            raise ValueError("Use one character and exactly one PNG per direction")
        if size > MAX:
            raise ValueError("PNG exceeds 32 MiB")
        stack[view] = base, read()
    if source.is_dir():
        for p in source.iterdir():
            if p.is_file() and not p.is_symlink():
                add(p.name, p.stat().st_size, p.read_bytes)
    elif source.suffix.lower() == ".png":
        if source.stat().st_size > MAX:
            raise ValueError("PNG exceeds 32 MiB")
        stack["front"] = (source.stem, source.read_bytes())
    else:
        with zipfile.ZipFile(source) as archive:
            for item in archive.infolist():
                if "__MACOSX" not in item.filename and not Path(item.filename).name.startswith("."):
                    add(item.filename, item.file_size, lambda: archive.read(item))
    if "front" not in stack:
        raise ValueError("Missing *_front.png")
    return {v: stack[v][1] for v in VIEWS if v in stack}


def inspect_png(data):
    import numpy as np
    from PIL import Image
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        w, h = image.size
        if min(w,h) < 64 or max(w,h) > 8192 or w*h > 24000000 or image.is_animated:
            raise ValueError("Expected a still PNG, 64–8192 px per side and at most 24 megapixels")
        image.thumbnail((768, 1024))
        a = np.asarray(image.convert("RGBA"), dtype=np.int16)
    border = np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])
    mask = a[:,:,3] > 40
    if np.median(border[:,3]) >= 40:
        mask &= np.abs(a[:,:,:3] - np.median(border[:,:3],axis=0)).sum(2) > 60
    y,x = np.nonzero(mask)
    if len(x) < .005*mask.size:
        raise ValueError("No clear foreground. Use a flat contrasting or transparent background")
    mh,mw = mask.shape
    left,right = (np.percentile(x,[.1,99.9])+.5)/mw
    top,bottom = (np.percentile(y,[.1,99.9])+.5)/mh
    if bottom-top < .1 or right-left < .02:
        raise ValueError("Foreground is too narrow for stable registration")
    # One common vertical axis for a standing figure. The side profile often has trailing hair.
    waist = x[(y/mh>top+.43*(bottom-top)) & (y/mh<top+.55*(bottom-top))]
    axis = (float(np.median(waist))+.5)/mw if len(waist) else float((left+right)/2)
    silhouette = []
    for z in np.linspace(.02,.98,49):
        xs = np.flatnonzero(mask[int((top+z*(bottom-top))*mh)])
        silhouette.append([round(float((u+.5)/mw),5) for u in (xs[0],xs[-1])] if len(xs) else None)
    height = float(bottom-top)
    return dict(sha256=hashlib.sha256(data).hexdigest(), pixels=[w,h],
                box=[round(float(k),6) for k in (left,top,right,bottom)],
                center=round(axis,6), span=round(height,6), silhouette=silhouette,
                landmarks={}, masks={}, flags=["possible crop or background contamination"]
                if min(left,top,1-right,1-bottom)<.007 else [])


def build(images, identity, height):
    if not re.fullmatch("[a-z][a-z0-9_]{0,47}",identity) or not .01 <= height <= 1000:
        raise ValueError("Use a lowercase identity and positive height in metres")
    views = {k:inspect_png(v) for k,v in images.items()}
    front = views["front"]
    seen = {}
    for name,v in views.items():
        if v["sha256"] in seen:
            raise ValueError("Duplicate reference: "+seen[v["sha256"]]+" and "+name)
        seen[v["sha256"]]=name
        if abs(v["span"]/front["span"]-1) > .03:
            v["flags"].append("subject height differs from front by over 3%")
        if abs(v["box"][3]-front["box"][3]) > .02:
            v["flags"].append("feet differ from front by over 2% of frame")
        if v["span"]*v["pixels"][1] < 900:
            v["flags"].append("limited face detail")
        # Map normalized image coordinates to a vertical unit-height reference plane.
        xscale = v["pixels"][0]/v["pixels"][1]/v["span"]
        v["plane"] = [xscale,-v["center"]*xscale,-1/v["span"],v["box"][3]/v["span"]]
    return dict(schema=1, identity=identity, total_height_m=height, views=views,
                missing=[v for v in VIEWS if v not in views], coordinates="normalized image xy, origin top left")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--identity",required=True)
    parser.add_argument("--height",type=float,required=True)
    args=parser.parse_args()
    images=pictures(args.source)
    profile=build(images,args.identity,args.height)
    data={k:base64.b64encode(v).decode("ascii") for k,v in images.items()}
    page=Path(__file__).with_name("reference_editor.html").read_text(encoding="utf-8")
    page=page.replace("PROFILE_DATA",json.dumps(profile)).replace("IMAGE_DATA",json.dumps(data))
    args.destination.mkdir(parents=True,exist_ok=False)
    (args.destination/"profile.json").write_text(json.dumps(profile,indent=2),encoding="utf-8")
    (args.destination/"review.html").write_text(page,encoding="utf-8")
    for name,v in profile["views"].items():
        print(name, "%.1f%% of frame" % (100*v["span"]), ", ".join(v["flags"]) or "framing OK")


if __name__ == "__main__":
    main()
