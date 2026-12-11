"""Assemble the assets of a scene kit into one scene (separate objects, shared meshes for copies).

args: items [{glb, name, count, placement}], output_glb, thumb_png, seed
Layout: the main piece in the centre, big pieces behind it (+Y), medium pieces around, small props
scattered; copies of the same asset are placed together. Simple circle packing, no overlaps.
"""
import math
import os
import random
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bl_common as C  # noqa: E402

args = C.read_args()
C.reset_scene()
rng = random.Random(int(args.get("seed") or 0))

# ------------------------------------------------------------------ import
entries = []
for i, it in enumerate(args["items"]):
    objs = C.import_glb(it["glb"])
    meshes = C.mesh_objects(objs)
    if not meshes:
        print(f"Warning: aucun maillage dans {it['glb']}")
        continue
    obj = C.join_meshes(objs, name=(it.get("name") or f"item_{i}")[:50])
    C.ground_and_center(obj)
    mn, mx = C.world_bbox(obj)
    radius = 0.5 * math.hypot(mx.x - mn.x, mx.y - mn.y)
    entries.append({"obj": obj, "r": max(radius, 0.01), "count": max(1, int(it.get("count") or 1)),
                    "placement": it.get("placement") or "around", "name": obj.name, "index": i})

if not entries:
    raise SystemExit("Aucun objet à assembler")

placed = []  # (x, y, r)


def free(x, y, r, gap):
    return all(math.hypot(x - px, y - py) >= r + pr + gap for px, py, pr in placed)


def face_angle(x, y, mode):
    """Rotation around Z so the asset's front (-Y) looks at the centre (around) or forward (back)."""
    if mode == "back":
        return rng.uniform(-0.15, 0.15)
    if mode == "scatter":
        return rng.uniform(-math.pi, math.pi)
    d = Vector((-x, -y))
    if d.length < 1e-6:
        return 0.0
    return math.atan2(d.y, d.x) + math.pi / 2


PREF = {  # preferred directions in degrees (0 = +X, 90 = back/+Y, -90 = front/-Y, towards the camera)
    "back": [90, 60, 120, 35, 145, 10, 170],
    "around": [0, 180, 30, 150, -30, -150, 60, 120, 90],
    "scatter": [-45, -135, 0, 180, -20, -160, 20, 160, -65, -115, 45, 135],
}


def place(r, mode, anchor=(0.0, 0.0), r0=None):
    gap = max(0.05, 0.25 * r)
    if not placed and mode == "center":
        return 0.0, 0.0
    if mode == "center":
        mode = "around"
    base = r0 if r0 is not None else (placed[0][2] if placed else 0.0)
    angles = PREF.get(mode, PREF["around"])
    radius = base + r + gap
    for _ in range(60):
        jit = [a + rng.uniform(-12, 12) for a in angles]
        for a in jit:
            x = anchor[0] + radius * math.cos(math.radians(a))
            y = anchor[1] + radius * math.sin(math.radians(a))
            if free(x, y, r, gap):
                return x, y
        radius += max(r * 0.5, 0.05)
    return anchor[0] + radius, anchor[1]


order = sorted(entries, key=lambda e: ({"center": 0, "back": 1, "around": 2, "scatter": 3}.get(e["placement"], 2),
                                       -e["r"]))
if order[0]["placement"] != "center":
    order[0]["placement"] = "center"

objects = []
layout = []
for e in order:
    obj = e["obj"]
    x, y = place(e["r"], e["placement"])
    rot = face_angle(x, y, e["placement"])
    obj.location = (x, y, 0)
    obj.rotation_euler = (0, 0, rot)
    placed.append((x, y, e["r"]))
    objects.append(obj)
    layout.append({"name": e["name"], "x": round(x, 3), "y": round(y, 3), "rot_deg": round(math.degrees(rot), 1)})
    for k in range(1, e["count"]):  # copies next to the first one, sharing the mesh
        cp = obj.copy()
        cp.name = f"{e['name']}_{k + 1}"
        bpy.context.scene.collection.objects.link(cp)
        cx, cy = place(e["r"], "scatter", anchor=(x, y), r0=e["r"])
        cp.location = (cx, cy, 0)
        cp.rotation_euler = (0, 0, rng.uniform(-math.pi, math.pi))
        placed.append((cx, cy, e["r"]))
        objects.append(cp)
        layout.append({"name": cp.name, "x": round(cx, 3), "y": round(cy, 3)})

# centre the whole scene on the origin (ground stays at z = 0)
bpy.context.view_layer.update()
boxes = [C.world_bbox(o) for o in objects]
mn = Vector((min(b[0].x for b in boxes), min(b[0].y for b in boxes), min(b[0].z for b in boxes)))
mx = Vector((max(b[1].x for b in boxes), max(b[1].y for b in boxes), max(b[1].z for b in boxes)))
shift = Vector((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, 0))
for o in objects:
    o.location += shift
bpy.context.view_layer.update()

C.export_glb(args["output_glb"], objects)

engine = None
if args.get("thumb_png"):
    engine = C.render_thumbnail(objects, args["thumb_png"], elevation_deg=32)

tris = 0
for o in objects:
    me = o.data
    me.calc_loop_triangles()
    tris += len(me.loop_triangles)
d = mx - mn
C.write_result(args, {"objects": len(objects), "layout": layout, "triangles": tris,
                      "dimensions_m": [round(d.x, 3), round(d.y, 3), round(d.z, 3)], "render_engine": engine})
print("ASSEMBLE OK", len(objects), "objects")
