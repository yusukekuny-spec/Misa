"""Rebuild a rig's normal map from the raw reconstruction, with the directions it was baked in. Works on a copy.

python3 tools/normal_rebuild.py ASSET NEW_DIRECTORY [--source PREVIEW.glb]

A normal map only means something together with its tangents. The reconstruction ships its own, with the bitangent
running down the picture instead of up. The clean-up dropped them, so Blender and Godot made standard ones and read
the relief upside down. Under a light that shows as hard-edged blotches on the nose, lips and cheeks. This reads each raw texel in its own directions, finds the same
spot on the rig, writes it in the rig's directions and stores those directions with the mesh.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from . import refine, face_probe as probe
else:
    import refine
    import face_probe as probe

require = refine.require


def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True).clip(1e-12)


def tangents(xyz, normal, uv, faces):
    """Corner-angle weighted tangents per UV vertex, with the handedness of its triangles (glTF convention)."""
    p,t = xyz[faces],uv[faces]
    e1,e2 = p[:,1]-p[:,0],p[:,2]-p[:,0]
    d1,d2 = t[:,1]-t[:,0],t[:,2]-t[:,0]
    # glTF: u to the right and v down the image; bitangent = cross(normal, tangent) * w points up the image.
    det = d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0]
    flat = (e1*d2[:,1:]-e2*d1[:,1:])*np.sign(det)[:,None]
    side = -np.sign(det)
    total = np.zeros((len(xyz),3))
    hand = np.zeros(len(xyz))
    for k in range(3):
        a,b,c = p[:,k],p[:,(k+1)%3],p[:,(k+2)%3]
        angle = np.arccos(np.clip((unit(b-a)*unit(c-a)).sum(1),-1,1))
        n = normal[faces[:,k]]
        along = unit(flat-(flat*n).sum(1)[:,None]*n)
        np.add.at(total,faces[:,k],along*angle[:,None])
        np.add.at(hand,faces[:,k],side*angle)
    total -= (total*normal).sum(1)[:,None]*normal
    weak = np.linalg.norm(total,axis=1)<1e-6
    axis = np.where(np.abs(normal[:,:1])<.9,[[1.,0,0]],[[0,1.,0]])
    total[weak] = np.cross(normal,axis)[weak]
    return np.column_stack((unit(total),np.where(hand<0,-1.,1.)))


def normal_image(model):
    """The normal texture's pixels as directions, its image index and strength."""
    d = model.doc
    mat = d["materials"][model.prim["material"]]
    slot = mat.get("normalTexture")
    require(slot is not None and slot.get("texCoord",0)==0,"The model has no normal map on its first UV set")
    index = d["textures"][slot["index"]]["source"]
    view = d["bufferViews"][d["images"][index]["bufferView"]]
    start = view.get("byteOffset",0)
    with Image.open(io.BytesIO(model.bin[start:start+view["byteLength"]])) as im:
        pixels = np.asarray(im.convert("RGB"))
    return pixels,index,float(slot.get("scale",1))


def texels(model, size, tangent):
    """Every covered texel: row, column, position, and its normal, tangent and bitangent as a shader sees them."""
    uv = model.read(model.attrs["TEXCOORD_0"],"VEC2").astype(float)
    n = model.read(model.attrs["NORMAL"],"VEC3").astype(float)
    tri,bary,_ = probe.rasterize(uv*size-.5,np.zeros(len(uv)),model.faces,(size,size))
    y,x = np.nonzero(tri>=0)
    idx,b = model.faces[tri[y,x]],bary[y,x][:,:,None]
    def mix(a):
        return (a[idx]*b).sum(1)
    pos,n0,t0 = mix(model.xyz.astype(float)),unit(mix(n)),mix(tangent[:,:3])
    hand = np.sign(mix(tangent[:,3:]))
    t0 = unit(t0-(t0*n0).sum(1)[:,None]*n0)
    return y,x,pos,n0,t0,np.cross(n0,t0)*hand


def surface_normals(raw, limit=2048):
    """World-space directions of the raw normal map, using the tangents it was baked with."""
    pixels,_,strength = normal_image(raw)
    require("TANGENT" in raw.attrs,"The raw model carries no tangents")
    size = min(limit,len(pixels))
    y,x,pos,n,t,b = texels(raw,size,raw.read(raw.attrs["TANGENT"],"VEC4").astype(float))
    step = len(pixels)//size
    v = pixels[y*step,x*step]/127.5-1
    v[:,:2] *= strength
    return pos,n,unit(t*v[:,:1]+b*v[:,1:2]+n*v[:,2:])


def rebuild(model, raw, offset, reach=.004, calm=None):
    """`offset` moves rig space onto the placed raw model. Changes only the normal image and adds TANGENT.

    `calm(position)` returns 0..1 for spots whose fine relief contradicts the paint, such as closed lids under
    painted open eyes. The relief fades out there and the mesh's own smooth shading stays.
    """
    from scipy.spatial import cKDTree
    from scipy import ndimage as nd
    d = model.doc
    pixels,index,_ = normal_image(model)
    mats = [m for m in d["materials"] if "normalTexture" in m]
    require(len(mats)==1 and sum(t.get("source")==index for t in d["textures"])==1,"The normal map is shared")
    size = len(pixels)
    xyz = model.xyz.astype(float)
    normal = unit(model.read(model.attrs["NORMAL"],"VEC3").astype(float))
    uv = model.read(model.attrs["TEXCOORD_0"],"VEC2").astype(float)
    mine = tangents(xyz,normal,uv,model.faces)
    y,x,pos,n,t,b = texels(model,size,mine)
    spot,flat,world = surface_normals(raw)
    # Nearest raw texel that faces the same way: thin strands have another surface close behind.
    want = pos+offset
    away,link = cKDTree(spot).query(want,k=4,distance_upper_bound=reach,workers=-1)
    good = np.isfinite(away)
    link[~good] = 0
    same = good&((flat[link]*n[:,None]).sum(2)>.35)
    pick = same.argmax(1)
    row = np.arange(len(y))
    found = same[row,pick]
    # Average the matching neighbours, which also hides the raw map's own texel grid.
    weight = same/np.maximum(np.where(good,away,1),2e-4)
    out = (world[link]*weight[:,:,None]).sum(1)
    out = np.where(found[:,None],out,n)
    out = unit(out)
    # A direction that points into the surface cannot be lit sensibly.
    low = (out*n).sum(1)<.15
    out[low] = n[low]
    if calm is not None:
        soft = calm(pos)[:,None]
        out = unit(out*(1-soft)+n*soft)
    local = np.column_stack([(out*a).sum(1) for a in (t,b,n)])
    image = np.full((size,size,3),(128,128,255),np.uint8)
    image[y,x] = np.rint((unit(local)+1)*127.5).clip(0,255)
    owned = np.zeros((size,size),bool)
    owned[y,x] = True
    gap,near = nd.distance_transform_edt(~owned,return_indices=True)
    rim = ~owned&(gap<=8)
    image[rim] = image[near[0][rim],near[1][rim]]
    buf = io.BytesIO()
    Image.fromarray(image).save(buf,format="PNG",compress_level=2)
    model.attrs["TANGENT"] = model.append_array(mine.astype("<f4"),"VEC4",5126,34962)
    model.bin = model.bin+bytes(-len(model.bin)%4)
    d["images"][index] = dict(mimeType="image/png",bufferView=len(d["bufferViews"]))
    d["bufferViews"].append(dict(buffer=0,byteOffset=len(model.bin),byteLength=buf.tell()))
    model.bin.extend(buf.getvalue())
    return dict(texels=int(len(y)),matched=float(found.mean()),turned_flat=float(low.mean()),size=size,reach_m=reach)


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("asset",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--source",type=Path,help="A preview of the same rig, such as face-preview.glb")
    args = parser.parse_args()
    if __package__:
        from . import face_paint
    else:
        import face_paint
    try:
        require(not args.output.exists(),"Use a new output folder")
        folder = args.asset
        spec,rig = (json.loads((folder/n).read_bytes()) for n in ("spec.json","rig.json"))
        aid = spec["id"]
        original = refine.Model((folder/"exports"/(aid+"_rigged.glb")).read_bytes())
        static = refine.Model((folder/"exports"/(aid+".glb")).read_bytes())
        raw = refine.Model((folder/"raw"/(aid+"_raw.glb")).read_bytes())
        require(original.digest==rig["export_sha256"] and static.digest==rig["source_sha256"]
                and raw.digest==spec["raw_sha256"],"Stale inputs")
        model = refine.Model(args.source.read_bytes()) if args.source else original
        require(np.array_equal(model.xyz,original.xyz) and np.array_equal(model.faces,original.faces),"Not a preview of this rig")
        face_paint.place(raw,static,float(np.ptp(static.xyz[:,1])))
        dx,dy,dz = rig["blender"]["moved_m"]
        source = model.digest
        report = rebuild(model,raw,-np.array([dx,dz,-dy]))
        out = model.encode()
        args.output.mkdir(mode=0o700)
        (args.output/"normal-preview.glb").write_bytes(out)
        report.update(source_sha256=source,candidate_sha256=hashlib.sha256(out).hexdigest(),visual_approval=False)
        (args.output/"normal.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
