"""A private ledger of pictures and models: what each may be used for, and which ones may still judge a result.

python3 tools/pools.py LEDGER.json add PICTURE --id NAME --family FAMILY --pool development|validation|final
                                   --creator WHO --uses evaluation[,training,...] [--parents ID ...] [--note TEXT]
python3 tools/pools.py LEDGER.json check
python3 tools/pools.py LEDGER.json open CANDIDATE --by REVIEWER      judge one finished model with the final pool
python3 tools/pools.py LEDGER.json changed CANDIDATE                 the model was changed because of what was seen
python3 tools/pools.py LEDGER.json withdraw ID                       permission is gone: lists everything made from it
python3 tools/pools.py LEDGER.json eligible USE [--pool POOL]        what may be used for this

Development pictures may shape the model, validation pictures choose settings, the final pool is looked at once, for one
finished model. If the model is changed afterwards, those pictures become development history and new ones are needed.
A family is one person or source: crops, mirror images, renders and other outfits belong to it, and it is in one pool only.
`uses` are the words of whoever owns the picture. The tool records them; it cannot know rights, and an empty or unknown
entry allows nothing. Keep the ledger beside the pictures, not in a public place.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path

if __package__:
    from .refine import require
else:
    from refine import require

POOLS = ("development","validation","final")
USES = ("evaluation","fitting","training","redistribution")
PICTURES = (".png",".jpg",".jpeg",".webp")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fresh():
    return dict(schema=1,entries={},opened=[],visual_approval=False)


def load(path):
    if not path.exists():
        return fresh()
    doc = json.loads(path.read_text(encoding="utf8"))
    require(doc.get("schema")==1 and isinstance(doc.get("entries"),dict) and isinstance(doc.get("opened"),list),"This is not a ledger")
    return doc


def save(path, doc):
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(doc,indent=1),encoding="utf8")
    os.replace(tmp,path)


def below(doc, name):
    """Everything made from an entry, however far down."""
    out,todo = [],[name]
    while todo:
        now = todo.pop()
        for k,e in doc["entries"].items():
            if now in e["parents"] and k not in out:
                out.append(k)
                todo.append(k)
    return sorted(out)


def add(doc, root, picture, name, family, pool, creator, uses, parents=(), note=""):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}",name) and name not in doc["entries"],"Use a new, simple id")
    require(pool in POOLS and family and creator,"Name the family, the pool and who made it")
    uses = sorted(set(uses))
    require(set(uses)<=set(USES),"Uses are: "+", ".join(USES))
    require(all(p in doc["entries"] for p in parents),"A parent is not in the ledger")
    rows = doc["entries"]
    others = {e["family"] for e in rows.values() if e["pool"]!=pool}
    require(family not in others,f"The family {family} already belongs to another pool")
    for p in parents:
        require(rows[p]["family"]==family,"Something made from a picture stays in its family")
        require(set(uses)<=set(rows[p]["uses"]),"Something made from a picture cannot be allowed more than the picture")
    digest = sha(picture)
    require(digest not in {e["sha256"] for e in rows.values()},"This file is already in the ledger")
    # The same picture under another name, cropped or mirrored, would let a pool leak into another.
    if Path(picture).suffix.lower() in PICTURES:
        if __package__:
            from .evidence import reused
        else:
            from evidence import reused
        for k,e in rows.items():
            old = root/e["file"]
            if e["family"]!=family and old.suffix.lower() in PICTURES and old.is_file():
                same = reused(picture,old)
                require(same["relation"]=="different",f"This looks like {k} ({same['relation']}, {same['similarity']}): same family, same pool")
    rows[name] = dict(file=os.path.relpath(Path(picture).resolve(),root),sha256=digest,family=family,pool=pool,creator=creator,uses=uses,parents=list(parents),
                      note=note,state="active")
    return rows[name]


def check(doc, root):
    out = []
    pools = {}
    for k,e in doc["entries"].items():
        pools.setdefault(e["family"],set()).add(e["pool"])
        file = root/e["file"]
        if not file.is_file():
            out.append(k+": the file is gone")
        elif sha(file)!=e["sha256"]:
            out.append(k+": the file was changed")
        if not e["uses"]:
            out.append(k+": no use is allowed yet")
        for p in e["parents"]:
            if doc["entries"].get(p,{}).get("state")=="withdrawn" and e["state"]=="active":
                out.append(k+": made from withdrawn "+p)
    out += [f"family {f} is in more than one pool" for f,p in pools.items() if len(p)>1]
    count = {p:len({e["family"] for e in doc["entries"].values() if e["pool"]==p and e["state"]=="active"}) for p in POOLS}
    return dict(problems=out,families=count,can_judge=[k for k,e in doc["entries"].items() if e["pool"]=="final" and e["state"]=="active" and "evaluation" in e["uses"]])


def eligible(doc, use, pool=None):
    require(use in USES,"Uses are: "+", ".join(USES))
    return {k:e["file"] for k,e in doc["entries"].items() if e["state"]=="active" and use in e["uses"] and (pool is None or e["pool"]==pool)
            and not (use in ("training","fitting") and e["pool"]!="development")}


def open_final(doc, root, candidate, by):
    state = check(doc,root)
    require(not state["problems"],"Put this in order first: "+"; ".join(state["problems"]))
    require(state["can_judge"],"There is no unused picture in the final pool")
    digest = sha(candidate)
    last = doc["opened"][-1] if doc["opened"] else None
    if last and last["candidate"]==digest:
        return last
    require(not last or last["changed"] or not set(last["pictures"])&set(state["can_judge"]),"The final pool has already judged another model. Say `changed` for it, and add new pictures")
    doc["opened"].append(dict(candidate=digest,by=by,when=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),pictures=state["can_judge"],changed=False))
    return doc["opened"][-1]


def changed(doc, candidate):
    row = next((r for r in doc["opened"] if r["candidate"]==sha(candidate)),None)
    require(row,"The final pool never judged this model")
    row["changed"] = True
    families = {doc["entries"][k]["family"] for k in row["pictures"]}
    moved = [k for k,e in doc["entries"].items() if e["family"] in families]
    for k in moved:
        doc["entries"][k].update(pool="development",note=(doc["entries"][k]["note"]+" was final, seen before a change").strip())
    return moved


def withdraw(doc, name):
    require(name in doc["entries"],"No such entry")
    gone = [name]+below(doc,name)
    for k in gone:
        doc["entries"][k]["state"] = "withdrawn"
    return gone


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ledger",type=Path)
    todo = parser.add_subparsers(dest="what",required=True)
    a = todo.add_parser("add")
    a.add_argument("picture",type=Path)
    for k in ("id","family","creator"):
        a.add_argument("--"+k,required=True)
    a.add_argument("--pool",choices=POOLS,required=True)
    a.add_argument("--uses",default="",help="comma between them: "+", ".join(USES))
    a.add_argument("--parents",nargs="*",default=[])
    a.add_argument("--note",default="")
    todo.add_parser("check")
    a = todo.add_parser("open")
    a.add_argument("candidate",type=Path)
    a.add_argument("--by",required=True)
    todo.add_parser("changed").add_argument("candidate",type=Path)
    todo.add_parser("withdraw").add_argument("id")
    a = todo.add_parser("eligible")
    a.add_argument("use",choices=USES)
    a.add_argument("--pool",choices=POOLS)
    args = parser.parse_args()
    try:
        root = args.ledger.resolve().parent
        with (root/(args.ledger.name+".lock")).open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            doc = load(args.ledger)
            if args.what=="add":
                out = add(doc,root,args.picture,args.id,args.family,args.pool,args.creator,[u for u in args.uses.split(",") if u],args.parents,args.note)
            elif args.what=="check":
                out = check(doc,root)
            elif args.what=="open":
                out = open_final(doc,root,args.candidate,args.by)
            elif args.what=="changed":
                out = changed(doc,args.candidate)
            elif args.what=="withdraw":
                out = withdraw(doc,args.id)
            else:
                out = eligible(doc,args.use,args.pool)
            if args.what in ("add","open","changed","withdraw"):
                save(args.ledger,doc)
        print(json.dumps(out,indent=2))
        return 1 if args.what=="check" and out["problems"] else 0
    except (ValueError, KeyError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    raise SystemExit(main())
