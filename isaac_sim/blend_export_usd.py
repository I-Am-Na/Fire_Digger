"""Blender(5.x) 헤드리스용: .blend 에서 물체 1개만(또는 .fbx 전체 메시를 1개로 합쳐) 꺼내 탄 질감 텍스처로 바꾼 뒤 USD 로 내보냄 (Z-up, m, 삼각형).
연동: convert_debris_assets.py 가 `blender -b --factory-startup --python blend_export_usd.py -- <인자>` 로 호출 → 결과 *_raw.usd 를 정규화 래퍼로 감쌈.
인자: <src.blend|src.fbx> <물체 이름 (.fbx 는 무시)> <out.usd> <텍스처 폴더> <fix: none|top_cut> <desaturate> <brightness> <tint r,g,b>
fix=top_cut: 재질이 사라진 옛 파일(Blender 2.63 texface)용 — 윗면(법선 z>0.75)은 tree_cut.jpg, 나머지는 wooden.png (src 와 같은 폴더).
"""

import sys
from pathlib import Path

import bpy
import numpy as np

args = sys.argv[sys.argv.index("--") + 1:]
SRC, OBJ, OUT, TEX_DIR, FIX = args[0], args[1], Path(args[2]), Path(args[3]), args[4]
DESAT, BRIGHT, TINT = float(args[5]), float(args[6]), np.array([float(v) for v in args[7].split(",")])

bpy.ops.wm.read_factory_settings(use_empty=True)
if SRC.lower().endswith(".fbx"):                                   # FBX: 메시 전부 합쳐 1개, 재질 제거 (재질은 convert_debris_assets.py 가 직접 만듦)
    bpy.ops.import_scene.fbx(filepath=SRC)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit(f"[blend_export] {SRC} 에 메시 없음")
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)   # FBX 단위·축 보정을 메시에 굽기
    for o in [o for o in bpy.context.scene.objects if o is not obj]:
        bpy.data.objects.remove(o, do_unlink=True)
    obj.data.materials.clear()
else:
    with bpy.data.libraries.load(SRC, link=False) as (src_data, dst_data):
        if OBJ not in src_data.objects:
            raise SystemExit(f"[blend_export] {SRC} 에 물체 {OBJ} 없음: {list(src_data.objects)[:20]}")
        dst_data.objects = [OBJ]
    obj = dst_data.objects[0]
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = None
obj.constraints.clear()
obj.animation_data_clear()
mesh = obj.data


def _image_mat(name, path):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(path))
    mat.node_tree.links.new(tex.outputs["Color"], mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    return mat


if FIX == "top_cut":
    d = Path(SRC).parent
    mesh.materials.clear()
    mesh.materials.append(_image_mat("bark", d / "wooden.png"))
    mesh.materials.append(_image_mat("cut", d / "tree_cut.jpg"))
    ztop = max(v.co.z for v in mesh.vertices)
    for p in mesh.polygons:
        p.material_index = 1 if (p.normal.z > 0.75 and p.center.z > 0.5 * ztop) else 0
for p in mesh.polygons:
    p.use_smooth = True
for slot in obj.material_slots:                                    # 탄 나무: 광택 없게 (Blender 기본 roughness 0.5 는 번들거림)
    bsdf = slot.material.node_tree.nodes.get("Principled BSDF") if slot.material and slot.material.use_nodes else None
    if bsdf is not None:
        bsdf.inputs["Roughness"].default_value = 0.92
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.15

TEX_DIR.mkdir(parents=True, exist_ok=True)
done = {}
for slot in obj.material_slots:
    mat = slot.material
    if mat is None or not mat.use_nodes:
        continue
    for node in mat.node_tree.nodes:
        if node.type != "TEX_IMAGE" or node.image is None:
            continue
        img = node.image
        if img.name not in done:                                  # 탄 질감: 채도 빼고 어둡게 (패킹된 이미지도 처리)
            w, h = img.size
            px = np.array(img.pixels[:], np.float32).reshape(h, w, 4)
            gray = px[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
            rgb = px[..., :3] * (1 - DESAT) + gray[..., None] * DESAT
            px[..., :3] = np.clip(rgb * BRIGHT * TINT, 0, 1)
            new = bpy.data.images.new(f"{OUT.stem}_{len(done)}", w, h, alpha=True)
            new.pixels = px.ravel().tolist()
            new.filepath_raw = str(TEX_DIR / f"{OUT.stem}_{len(done)}.png")
            new.file_format = "PNG"
            new.save()
            done[img.name] = new
        node.image = done[img.name]

bpy.ops.object.select_all(action="DESELECT")
obj.select_set(True)
bpy.context.view_layer.objects.active = obj
bpy.ops.wm.usd_export(filepath=str(OUT), selected_objects_only=True, export_materials=True,
                      generate_preview_surface=True, export_textures_mode="KEEP", relative_paths=True,
                      triangulate_meshes=True, export_mesh_colors=False, convert_world_material=False,
                      root_prim_path="/root")
print(f"[blend_export] {OBJ} → {OUT} (텍스처 {len(done)}장, 재질 {len(obj.material_slots)})")
