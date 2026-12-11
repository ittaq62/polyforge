"""Helpers shared by the Blender scripts (run inside Blender's own Python)."""
import json
import math
import os
import sys

import bpy
from mathutils import Vector


def read_args():
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("usage: blender -b -P script.py -- args.json")
    path = argv[argv.index("--") + 1]
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_result(args, data):
    out = args.get("result_path")
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    return scene


def import_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    # The glTF importer adds display-only helpers (bone shapes) in a hidden "glTF_not_exported"
    # collection: they are not part of the model, drop them so they are never joined or exported.
    helpers = bpy.data.collections.get("glTF_not_exported")
    if helpers is not None:
        for o in list(helpers.objects):
            if o not in before:
                for b in (ob for ob in bpy.data.objects if ob.type == "ARMATURE" and ob.pose):
                    for pb in b.pose.bones:
                        if pb.custom_shape == o:
                            pb.custom_shape = None
                bpy.data.objects.remove(o, do_unlink=True)
        if not helpers.objects:
            bpy.data.collections.remove(helpers)
    return [o for o in bpy.data.objects if o not in before]


def mesh_objects(objs=None):
    objs = objs if objs is not None else bpy.data.objects
    return [o for o in objs if o.type == "MESH"]


def select_only(objs, active=None):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    if objs:
        bpy.context.view_layer.objects.active = active or objs[0]


def join_meshes(objs, name="Model"):
    meshes = mesh_objects(objs)
    if not meshes:
        raise RuntimeError("Aucun maillage dans le fichier")
    # un-parent while keeping transforms, then apply them
    for o in meshes:
        if o.parent is not None:
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
    select_only(meshes)
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # remove empties left by the importer
    for o in list(bpy.data.objects):
        if o.type == "EMPTY" and not o.children:
            bpy.data.objects.remove(o, do_unlink=True)
    obj.name = name
    obj.data.name = name
    return obj


def world_bbox(obj):
    """World-space bounds. For a mesh they come from the vertices: Blender refreshes obj.bound_box only on the
    next depsgraph update, so right after obj.data.transform() it still holds the old box."""
    if obj.type == "MESH" and len(obj.data.vertices):
        import numpy as np
        co = np.empty(len(obj.data.vertices) * 3, np.float64)
        obj.data.vertices.foreach_get("co", co)
        mw = np.array(obj.matrix_world)
        co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
        return Vector(co.min(axis=0).tolist()), Vector(co.max(axis=0).tolist())
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return mn, mx


def ground_and_center(obj):
    """Origin at the bottom centre of the object, object standing on z=0."""
    mn, mx = world_bbox(obj)
    offset = Vector((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z))
    obj.data.transform(__import__("mathutils").Matrix.Translation(offset))
    obj.location = (0, 0, 0)
    obj.data.update()


def scale_to_size(obj, size_m):
    mn, mx = world_bbox(obj)
    longest = max(mx - mn)
    if longest <= 0 or not size_m:
        return 1.0
    s = float(size_m) / longest
    obj.data.transform(__import__("mathutils").Matrix.Scale(s, 4))
    obj.data.update()
    return s


def stats(obj):
    me = obj.data
    me.calc_loop_triangles()
    mn, mx = world_bbox(obj)
    d = mx - mn
    return {
        "vertices": len(me.vertices),
        "triangles": len(me.loop_triangles),
        "dimensions_m": [round(d.x, 4), round(d.y, 4), round(d.z, 4)],
        "materials": len(me.materials),
    }


def set_engine(scene, prefer="EEVEE"):
    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    if prefer == "EEVEE":
        for name in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
            if name in engines:
                scene.render.engine = name
                return name
    scene.render.engine = "CYCLES"
    return "CYCLES"


def setup_world(scene, hdri_name="studio", strength=1.0):
    world = bpy.data.worlds.new("World") if scene.world is None else scene.world
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    path = os.path.join(os.path.dirname(bpy.app.binary_path), f"{bpy.app.version[0]}.{bpy.app.version[1]}",
                        "datafiles", "studiolights", "world", f"{hdri_name}.exr")
    if os.path.exists(path):
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(path, check_existing=True)
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    else:
        bg.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1)
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _frame_points(objs, limit=200_000):
    """World-space vertices of the meshes to frame (a sample of them for big scenes)."""
    import numpy as np
    objs = objs if isinstance(objs, (list, tuple)) else [objs]
    chunks = []
    for o in objs:
        if o.type == "MESH" and len(o.data.vertices):
            co = np.empty(len(o.data.vertices) * 3, np.float64)
            o.data.vertices.foreach_get("co", co)
            mw = np.array(o.matrix_world)
            chunks.append(co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3])
        else:
            mn, mx = world_bbox(o)
            chunks.append(np.array([[x, y, z] for x in (mn.x, mx.x) for y in (mn.y, mx.y) for z in (mn.z, mx.z)]))
    pts = np.concatenate(chunks)
    if len(pts) > limit:
        pts = pts[np.random.default_rng(0).choice(len(pts), limit, replace=False)]
    return pts


def render_thumbnail(obj, path, size=512, azimuth_deg=35, elevation_deg=20, hdri="interior"):
    scene = bpy.context.scene
    engine = set_engine(scene, "EEVEE")
    setup_world(scene, hdri, 1.0)  # "interior": bright and neutral, metals look like metal
    # key light from the upper front right: metals only reflect their surroundings and look black without it.
    # A sun does not depend on the size of the asset (a coin or a house get the same light).
    key_data = bpy.data.lights.new("ThumbKey", "SUN")
    key_data.energy = 3.0
    key_data.angle = math.radians(15)
    key = bpy.data.objects.new("ThumbKey", key_data)
    scene.collection.objects.link(key)
    ka, ke = math.radians(azimuth_deg + 40), math.radians(45)
    key_dir = Vector((math.sin(ka) * math.cos(ke), -math.cos(ka) * math.cos(ke), math.sin(ke)))
    key.rotation_euler = (-key_dir).to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x = size
    scene.render.resolution_y = size
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    try:
        scene.view_settings.view_transform = "AgX"
    except TypeError:
        pass
    if engine == "CYCLES":
        scene.cycles.samples = 32
    else:
        try:
            scene.eevee.taa_render_samples = 32
        except AttributeError:
            pass
    cam_data = bpy.data.cameras.new("ThumbCam")
    cam_data.lens = 50
    cam = bpy.data.objects.new("ThumbCam", cam_data)
    scene.collection.objects.link(cam)
    fov = cam_data.angle
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    # front of the asset looks towards -Y
    direction = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    right = (-direction).cross(Vector((0, 0, 1)))
    right = right.normalized() if right.length > 1e-6 else Vector((1, 0, 0))
    up = right.cross(-direction).normalized()
    # Frame the surface itself, not its bounding box: the empty corners of a box (a tall object in a scene,
    # a thin diagonal sword) would push the asset off-centre.
    import numpy as np
    pts = _frame_points(obj)
    R, U, D = (np.array(v[:]) for v in (right, up, direction))
    a, b, c = pts @ R, pts @ U, pts @ D
    center = Vector(((a.min() + a.max()) / 2 * R + (b.min() + b.max()) / 2 * U + (c.min() + c.max()) / 2 * D).tolist())
    radius = max(float(np.linalg.norm(pts - np.array(center[:]), axis=1).max()), 1e-4)
    # distance at which every point fits in the frame (with a small margin)
    tan_half = math.tan(fov / 2) * 0.9
    rel = pts - np.array(center[:])
    lateral = np.maximum(np.abs(rel @ R), np.abs(rel @ U))
    dist = float((lateral / tan_half + rel @ D).max())
    dist = max(dist, radius * 0.5, 1e-3)
    cam.location = center + direction * dist
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam_data.clip_start = dist / 100
    cam_data.clip_end = dist * 10
    scene.camera = cam
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam, do_unlink=True)
    bpy.data.objects.remove(key, do_unlink=True)
    return engine


def export_glb(path, objs=None, draco=False, image_format="AUTO", animations=False, yup=True):
    if objs is not None:
        select_only(objs)
    kwargs = dict(
        filepath=path,
        export_format="GLB",
        use_selection=objs is not None,
        export_yup=yup,
        export_apply=True,
        export_image_format=image_format,
        export_animations=animations,
    )
    if draco:
        kwargs.update(export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=6,
                      export_draco_position_quantization=14, export_draco_normal_quantization=10,
                      export_draco_texcoord_quantization=12)
    bpy.ops.export_scene.gltf(**kwargs)
