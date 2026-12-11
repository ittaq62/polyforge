"""Export a master GLB for a given target.

args: input_glb, target, out_dir, base_name, options{...}, result_path
targets: glb, unity, unreal, godot, threejs, print, obj, fbx, usdz
"""
import math
import os
import shutil
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

import bl_common as C  # noqa: E402

args = C.read_args()
target = args["target"]
out_dir = args["out_dir"]
base = args.get("base_name") or "model"
opts = args.get("options") or {}
os.makedirs(out_dir, exist_ok=True)
files = []
notes = []


def out(name):
    p = os.path.join(out_dir, name)
    files.append(p)
    return p


# ------------------------------------------------------------------ scene
C.reset_scene()
imported = C.import_glb(args["input_glb"])
rig_objs = [o for o in imported if o.type == "ARMATURE"]
meshes = C.mesh_objects(imported)
has_anim = bool(bpy.data.actions)
if rig_objs and target == "print":
    # a print is a static solid: drop the skeleton, keep the mesh in its rest pose (A- or T-pose)
    for o in meshes:
        for m in [m for m in o.modifiers if m.type == "ARMATURE"]:
            o.modifiers.remove(m)
    for o in meshes:
        if o.parent is not None:
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
    for a in rig_objs:
        bpy.data.objects.remove(a, do_unlink=True)
    rig_objs = []
    imported = list(meshes)
    has_anim = False
if rig_objs:
    obj = meshes[0] if len(meshes) == 1 else None
    export_objs = rig_objs + meshes
elif len(meshes) > 1 and target != "print":
    # a scene (kit): the objects stay separate, copies keep sharing their mesh
    for o in meshes:
        if o.parent is not None:
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
    for o in list(bpy.data.objects):
        if o.type == "EMPTY" and not o.children:
            bpy.data.objects.remove(o, do_unlink=True)
    obj = None
    export_objs = meshes
else:
    obj = C.join_meshes(imported, base)
    export_objs = [obj]


# ------------------------------------------------------------------ texture helpers
def principled_of(mat):
    if not mat or not mat.use_nodes:
        return None
    for n in mat.node_tree.nodes:
        if n.type == "BSDF_PRINCIPLED":
            return n
    return None


def upstream_image(socket):
    """Image node feeding a socket, directly or through a Separate Color/RGB node. Returns (image, channel)."""
    if not socket.is_linked:
        return None, None
    node = socket.links[0].from_node
    out_name = socket.links[0].from_socket.name
    if node.type == "TEX_IMAGE":
        return node.image, None
    if node.type in ("SEPARATE_COLOR", "SEPRGB", "SEPARATE_RGB"):
        ch = {"Red": 0, "R": 0, "Green": 1, "G": 1, "Blue": 2, "B": 2}.get(out_name)
        inp = node.inputs[0]
        if inp.is_linked and inp.links[0].from_node.type == "TEX_IMAGE":
            return inp.links[0].from_node.image, ch
    if node.type in ("NORMAL_MAP",):
        return upstream_image(node.inputs["Color"])
    return None, None


def pixels(img):
    w, h = img.size
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    return arr.reshape(h, w, 4), w, h


def save_array(arr, w, h, path, colorspace="Non-Color"):
    img = bpy.data.images.new(os.path.basename(path), width=w, height=h, alpha=True)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(arr.astype(np.float32).ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    return img


def resize_images(max_size):
    if not max_size:
        return
    for img in bpy.data.images:
        if img.size[0] > max_size or img.size[1] > max_size:
            img.scale(max_size, max_size)


def split_pbr_textures(mode):
    """Write separate texture files next to the export and relink them so that FBX/OBJ exporters see them.
    mode: 'unity' (MetallicSmoothness), 'unreal' (ORM) or 'generic' (Metallic + Roughness)."""
    written = []
    for mat in bpy.data.materials:
        bsdf = principled_of(mat)
        if bsdf is None:
            continue
        nt = mat.node_tree
        tag = base if len(bpy.data.materials) == 1 else f"{base}_{mat.name}"
        # base color
        bc_img, _ = upstream_image(bsdf.inputs["Base Color"])
        if bc_img is not None:
            arr, w, h = pixels(bc_img)
            p = os.path.join(out_dir, f"{tag}_BaseColor.png")
            new = save_array(arr, w, h, p, colorspace="sRGB")
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = new
            nt.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
            written.append(p)
        mr_img, _ = upstream_image(bsdf.inputs["Roughness"])
        met_img, _ = upstream_image(bsdf.inputs["Metallic"])
        src = mr_img or met_img
        if src is None:
            continue
        arr, w, h = pixels(src)
        rough = arr[:, :, 1]
        metal = arr[:, :, 2]
        if mode == "unity":
            ms = np.zeros_like(arr)
            ms[:, :, 0] = metal
            ms[:, :, 1] = metal
            ms[:, :, 2] = metal
            ms[:, :, 3] = 1.0 - rough
            p = os.path.join(out_dir, f"{tag}_MetallicSmoothness.png")
            save_array(ms, w, h, p)
            written.append(p)
        if mode == "unreal":
            orm = np.ones_like(arr)
            orm[:, :, 1] = rough
            orm[:, :, 2] = metal
            p = os.path.join(out_dir, f"{tag}_ORM.png")
            save_array(orm, w, h, p)
            written.append(p)
        # plain grayscale maps, linked directly so the exporters can reference them
        for name, chan, sock in (("Roughness", rough, "Roughness"), ("Metallic", metal, "Metallic")):
            g = np.ones_like(arr)
            g[:, :, 0] = chan
            g[:, :, 1] = chan
            g[:, :, 2] = chan
            p = os.path.join(out_dir, f"{tag}_{name}.png")
            new = save_array(g, w, h, p)
            node = nt.nodes.new("ShaderNodeTexImage")
            node.image = new
            nt.links.new(node.outputs["Color"], bsdf.inputs[sock])
            written.append(p)
    files.extend(written)
    return written


def export_fbx(path, objs, anim=False):
    C.select_only(objs)
    if anim:
        # one FBX take per NLA strip, named like the clip ("Walk_Loop", not "Armature|Walk_Loop")
        for o in objs:
            ad = o.animation_data if o.type == "ARMATURE" else None
            if ad and ad.nla_tracks:
                ad.action = None
                for t in ad.nla_tracks:
                    t.mute = False
                    for s in t.strips:
                        s.mute = False
    bpy.ops.export_scene.fbx(
        filepath=path,
        use_selection=True,
        apply_scale_options="FBX_SCALE_ALL",
        axis_forward="-Z",
        axis_up="Y",
        path_mode="COPY",
        embed_textures=True,
        mesh_smooth_type="FACE",
        add_leaf_bones=False,
        bake_anim=anim,
        bake_anim_use_all_actions=False,
        bake_anim_use_nla_strips=anim,
        bake_anim_simplify_factor=0.0,
        use_armature_deform_only=True,
    )


def write_3mf(path, ob, scale_to_mm=1000.0):
    """Minimal 3MF (core spec): one mesh object, millimetres."""
    dg = bpy.context.evaluated_depsgraph_get()
    eo = ob.evaluated_get(dg)
    me = eo.to_mesh()
    me.calc_loop_triangles()
    mw = ob.matrix_world
    verts = [(mw @ v.co) * scale_to_mm for v in me.vertices]
    vs = "".join(f'<vertex x="{v.x:.4f}" y="{v.y:.4f}" z="{v.z:.4f}"/>' for v in verts)
    ts = "".join(f'<triangle v1="{t.vertices[0]}" v2="{t.vertices[1]}" v3="{t.vertices[2]}"/>' for t in me.loop_triangles)
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
             f'<metadata name="Title">{base}</metadata><metadata name="Application">Polyforge</metadata>'
             f'<resources><object id="1" type="model" name="{base}"><mesh><vertices>{vs}</vertices>'
             f'<triangles>{ts}</triangles></mesh></object></resources>'
             '<build><item objectid="1"/></build></model>')
    content_types = ('<?xml version="1.0" encoding="UTF-8"?>\n'
                     '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                     '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                     '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                     '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", model)
    eo.to_mesh_clear()
    files.append(path)


# ------------------------------------------------------------------ targets
tex_max = int(opts.get("texture_max") or 0)

if target == "glb":
    resize_images(tex_max)
    C.export_glb(out(f"{base}.glb"), export_objs, animations=has_anim)

elif target == "godot":
    resize_images(tex_max)
    C.export_glb(out(f"{base}.glb"), export_objs, animations=has_anim)
    notes.append("Glisse le .glb dans le dossier de ton projet Godot 4 : il est importé avec ses matériaux PBR.")

elif target == "threejs":
    resize_images(tex_max or 1024)
    C.export_glb(out(f"{base}.glb"), export_objs, draco=True, image_format="WEBP", animations=has_anim)
    notes.append("GLB compressé (Draco + textures WebP). Dans Three.js, utilise GLTFLoader avec DRACOLoader.")

elif target in ("unity", "fbx", "unreal"):
    resize_images(tex_max)
    C.export_glb(out(f"{base}.glb"), export_objs, animations=has_anim)
    split_pbr_textures({"unity": "unity", "unreal": "unreal"}.get(target, "generic"))
    export_fbx(out(f"{base}.fbx"), export_objs, anim=has_anim)
    if target == "unity":
        notes.append("Le plus fidèle : installe le paquet glTFast (com.unity.cloud.gltfast) et importe le .glb, "
                     "les matériaux PBR sont créés automatiquement. Le .fbx est fourni avec ses textures ; "
                     "pour l'URP/Standard, mets *_MetallicSmoothness.png dans Metallic Map.")
    elif target == "unreal":
        notes.append("Unreal Engine 5 importe le .glb directement (matériaux PBR inclus). Pour le .fbx, "
                     "*_ORM.png suit la convention Occlusion/Roughness/Metallic d'Unreal.")

elif target == "obj":
    resize_images(tex_max)
    split_pbr_textures("generic")
    C.select_only(export_objs)
    bpy.ops.wm.obj_export(filepath=out(f"{base}.obj"), export_selected_objects=True, export_materials=True,
                          path_mode="COPY", forward_axis="NEGATIVE_Z", up_axis="Y", export_pbr_extensions=True)
    files.append(os.path.join(out_dir, f"{base}.mtl"))

elif target == "usdz":
    resize_images(tex_max or 2048)
    C.select_only(export_objs)
    bpy.ops.wm.usd_export(filepath=out(f"{base}.usdz"), selected_objects_only=True, export_materials=True,
                          export_textures_mode="NEW", generate_preview_surface=True, export_uvmaps=True,
                          export_normals=True, export_armatures=bool(rig_objs), only_deform_bones=True,
                          export_animation=has_anim, convert_orientation=True,
                          export_global_forward_selection="NEGATIVE_Z", export_global_up_selection="Y")

elif target == "print":
    # watertight solid: voxel remesh, then a reasonable triangle count
    if obj is None:
        obj = C.join_meshes(meshes, base)
    C.select_only([obj])
    size_mm = float(opts.get("size_mm") or 100.0)
    mn, mx = C.world_bbox(obj)
    longest = max(mx - mn)
    detail = int(opts.get("voxel_detail") or 350)
    rem = obj.modifiers.new("Remesh", "REMESH")
    rem.mode = "VOXEL"
    rem.voxel_size = max(longest / detail, 1e-5)
    rem.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier=rem.name)
    tri_max = int(opts.get("max_triangles") or 400_000)
    obj.data.calc_loop_triangles()
    ntri = len(obj.data.loop_triangles)
    if ntri > tri_max:
        dec = obj.modifiers.new("Decimate", "DECIMATE")
        dec.ratio = tri_max / ntri
        bpy.ops.object.modifier_apply(modifier=dec.name)
    # scale so that the longest side is size_mm (Blender units = metres -> exporters write metres*1000 = mm)
    s = (size_mm / 1000.0) / longest
    obj.scale = (s, s, s)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    C.ground_and_center(obj)
    bpy.ops.wm.stl_export(filepath=out(f"{base}.stl"), export_selected_objects=True, global_scale=1000.0,
                          ascii_format=False, apply_modifiers=True)
    write_3mf(os.path.join(out_dir, f"{base}.3mf"), obj, 1000.0)
    bpy.ops.wm.obj_export(filepath=out(f"{base}_print.obj"), export_selected_objects=True, export_materials=False,
                          global_scale=1000.0, forward_axis="Y", up_axis="Z")
    st = C.stats(obj)
    notes.append(f"Maillage fermé (étanche) de {st['triangles']} triangles, plus grand côté {size_mm:.0f} mm, "
                 "en millimètres, posé à plat sur Z=0.")
else:
    raise SystemExit(f"Cible d'export inconnue : {target}")

result = {"files": [f for f in files if os.path.exists(f)], "notes": notes}
if obj is not None:
    result["stats"] = C.stats(obj)
C.write_result(args, result)
print("EXPORT OK", result)
