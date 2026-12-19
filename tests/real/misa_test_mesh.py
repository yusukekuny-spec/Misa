"""Scratch-only custom node for Misa's real post-process check: a dense, slightly lumpy closed mesh (like a decoded
TRELLIS.2 shape) as MESH, so Misa's exact remesh/decimate/unwrap/bake/save chain runs for real on the CPU."""
import math, torch
from comfy_api.latest import IO, ComfyExtension, Types


class MisaTestMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(node_id="MisaTestMesh", category="testing", inputs=[IO.Int.Input("segments", default=160)],
                         outputs=[IO.Mesh.Output(display_name="mesh")])

    @classmethod
    def execute(cls, segments):
        nu, nv = segments, segments // 2
        verts, faces = [], []
        for j in range(nv + 1):
            th = j / nv * math.pi
            for i in range(nu):
                ph = i / nu * 2 * math.pi
                r = 0.45 * (1 + 0.08 * math.sin(5 * ph) * math.sin(3 * th))
                verts.append([r * math.sin(th) * math.cos(ph), r * math.cos(th) * 1.4, r * math.sin(th) * math.sin(ph)])
        for j in range(nv):
            for i in range(nu):
                a, b = j * nu + i, j * nu + (i + 1) % nu
                c, d = a + nu, b + nu
                if j > 0:
                    faces.append([a, c, b])
                if j < nv - 1:
                    faces.append([b, c, d])
        return IO.NodeOutput(Types.MESH(torch.tensor([verts], dtype=torch.float32), torch.tensor([faces], dtype=torch.int64)))


class Ext(ComfyExtension):
    async def get_node_list(self):
        return [MisaTestMesh]


async def comfy_entrypoint():
    return Ext()
