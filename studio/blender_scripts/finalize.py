"""Raw TRELLIS GLB -> clean master GLB: one object, real-world size, standing on the ground, facing -Y
(+Z in glTF), plus a thumbnail.

args: input_glb, output_glb, thumb_png, size_m, rotate_z_deg, name, result_path
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402
from mathutils import Matrix  # noqa: E402

import bl_common as C  # noqa: E402

args = C.read_args()
C.reset_scene()
objs = C.import_glb(args["input_glb"])
obj = C.join_meshes(objs, args.get("name") or "Model")

rz = float(args.get("rotate_z_deg") or 0)
if rz:
    obj.data.transform(Matrix.Rotation(math.radians(rz), 4, "Z"))
    obj.data.update()

scale = C.scale_to_size(obj, args.get("size_m"))
C.ground_and_center(obj)

# Smooth shading without losing hard edges (the mesh carries custom normals from the glTF when present)
for poly in obj.data.polygons:
    poly.use_smooth = True

C.export_glb(args["output_glb"], [obj])
engine = None
if args.get("thumb_png"):
    try:
        engine = C.render_thumbnail(obj, args["thumb_png"], size=int(args.get("thumb_size", 512)))
    except Exception as e:  # thumbnails must never break a generation
        print("THUMBNAIL FAILED:", e)

result = C.stats(obj)
result.update(scale_applied=scale, render_engine=engine)
C.write_result(args, result)
print("FINALIZE OK", result)
