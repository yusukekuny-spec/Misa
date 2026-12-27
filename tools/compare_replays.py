"""Build a self-contained comparison from two trusted local Misa replay directories."""
import base64
from html import escape
import json
from pathlib import Path
import sys

VIEWS = ["face", "profile", "hair", "front", "idle", "walk", "run", "heat"]


def card(folder):
    report = json.loads((folder/"audit.json").read_text())
    rows = list(report["stretch"].values())
    warning = report.get("attachment_error")
    status = "Lost arm separation" if warning else "No lost-cut flag"
    lines = [f'<article><h2>{escape(report["asset"])}</h2>',
             f'<p>{escape(status)} · {int(report["triangles"]):,} triangles · {sum(r["samples"] for r in rows)} samples</p>']
    for view in VIEWS:
        data = base64.b64encode((folder/(view+".png")).read_bytes()).decode()
        lines.append(f'<img class="{view}" alt="{view}" src="data:image/png;base64,{data}">')
    lines.append('<table><tr><th>Clip</th><th>Peak stretch</th><th>Frame</th><th>Edges over 2.5×¹</th></tr>')
    for name, row in report["stretch"].items():
        lines.append(f'<tr><td>{escape(name.split("-")[0])}</td><td>{row["worst"]:.2f}×</td>'
                     f'<td>{row["frame"]:.2f}</td><td>{row["max_count"]}</td></tr>')
    return "".join(lines) + "</table></article>"


def compare(left, right):
    tabs = "".join(f'<button onclick="show(this)" data-view="{v}">{v.title()}</button>' for v in VIEWS)
    return """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Misa | Character replay</title><style>
body{margin:3% auto;padding:0 3%;max-width:1120px;background:#101923;color:#eff5fa;font:16px/1.45 system-ui}
h1{margin-bottom:0;font-size:32px}p,small{color:#bfccda}main{display:grid;grid-template-columns:1fr 1fr;gap:2%}
h2{font-size:17px;overflow-wrap:anywhere}article{min-width:0}article p{font-size:14px}
img{display:none;width:100%;border-radius:8px}img.face{display:block}
button{border:1px solid #586e80;border-radius:6px;background:#1b2936;color:white;padding:9px 14px;margin:3px;cursor:pointer}
button[aria-pressed=true]{background:#80e1ce;color:#102831}table{width:100%;font-size:clamp(10px,1.3vw,15px);margin:12px 0}
td,th{padding:5px 1px;text-align:right;border-bottom:1px solid #304355}td:first-child,th:first-child{text-align:left}
@media(max-width:660px){main{grid-template-columns:1fr;gap:0}table{font-size:14px}}
</style><h1>Misa / Character replay</h1><p>Orthographic views · Unlit base colour · Matching 25% cycle poses</p>
<nav>""" + tabs + """</nav><p id="caption"></p><main>""" + card(left) + card(right) + """</main>
<small>¹ Maximum count in any sample. Stretch uses bind edge length with a median-length floor.
Frame numbers use the Blender replay timeline. A missed cut can escape the stretch threshold.
Different source seeds prevent attributing differences to software changes alone.</small>
<script>
function show(b){
 const view=b.dataset.view;
 document.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',x===b));
 document.querySelectorAll('img').forEach(x=>x.style.display=x.classList.contains(view)?'block':'none');
 document.getElementById('caption').textContent=view==='heat'?
 'Worst pose per model. Blue ≤1× · pale yellow 1.75× · red ≥2.5×. Each vertex shows its most stretched incident edge.':'';
}
show(document.querySelector('button'));
</script></html>"""


if __name__ == "__main__":
    left, right, output = map(Path, sys.argv[1:])
    with output.open("x", encoding="utf-8") as f:
        f.write(compare(left, right))
