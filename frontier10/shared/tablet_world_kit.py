"""Shared 3D Tabletop Flat-Tablet World Toolkit (matching Douyin 一页枝鸥 / rari reference aesthetic!):
- Dark velvet plum-obsidian tabletop (#13111A)
- Flat-lying rounded 3D glass tablets with TRUE glossy coat reflections of Xiaoke!
- Dynamic Idle <-> Active screen state shader-mix (buttons light up, drop-zones flash, 100% progress!)
- Floating translucent dark-glass step header pills hovering cleanly above each tablet
- Agile palm-sized terracotta-coral 3D Xiaoke with bottom-pivoted squash/stretch + head-carry file chip
- Proper keyframe_all() + linearize() so TRUE Blender EEVEE Motion Blur works on fast leaps & spinning cards!
"""
from __future__ import annotations

import math
from pathlib import Path
import bpy
from mathutils import Euler, Vector

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
import world_kit as wk


def setup_tabletop_world(sc, res=(1920, 1080), samples=20, motion_blur=True):
    wk.setup_eevee(
        sc,
        res=res,
        samples=samples,
        motion_blur=motion_blur,
        bg_color=(*wk.hex_lin("#110E17"), 1.0),
        bg_strength=0.55,
        exposure=0.14,
        bloom=True,
        bloom_threshold=1.65,
        bloom_mix=-0.84,
    )
    sc.render.motion_blur_shutter = 0.42
    # Deep velvet plum-obsidian tabletop plane (matches Douyin reference rich plum-slate sheen!)
    m_table = wk.make_mat("DT_Table", wk.hex_lin("#241E32"), rough=0.44, metal=0.08, coat=0.18)
    wk.add_rbox("DT_Tabletop", size=(46.0, 20.0, 0.20), bevel=0.02, loc=(0.0, 0.2, -0.10), mat=m_table)

    # Studio lighting: big soft overhead key (glossy=False so tablet screens never wash out!) + warm/cool edge rims
    wk.add_area_light("DT_KeyMain", (0.0, -4.5, 11.5), (0.0, 0.0, 0.2), energy=2400, color=(1.0, 0.96, 0.92), size=24.0, size_y=8.0, glossy=False)
    wk.add_area_light("DT_WarmRim", (-10.0, 6.5, 7.5), (0.0, 0.0, 0.3), energy=1150, color=wk.hex_lin("#FFD4B0"), size=14.0, glossy=False)
    wk.add_area_light("DT_CoolRim", (10.0, 6.5, 7.5), (0.0, 0.0, 0.3), energy=1050, color=wk.hex_lin("#A6C4FF"), size=14.0, glossy=False)
    return sc


def make_glossy_screen_mat(name: str, idle_png: Path, active_png: Path, emit_strength: float = 1.02):
    """Principled BSDF glossy glass screen that shows razor-sharp UI AND reflects Xiaoke in the glass!"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")

    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.image = bpy.data.images.load(str(idle_png))
    tex_a.extension = "CLIP"

    tex_b = nt.nodes.new("ShaderNodeTexImage")
    tex_b.image = bpy.data.images.load(str(active_png))
    tex_b.extension = "CLIP"

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["Factor"].default_value = 0.0
    nt.links.new(tex_a.outputs["Color"], mix.inputs["A"])
    nt.links.new(tex_b.outputs["Color"], mix.inputs["B"])

    # Dark base color + glossy clearcoat gives realistic iPad screen reflection of 3D Xiaoke right on top of crisp UI!
    bsdf.inputs["Base Color"].default_value = (0.015, 0.016, 0.022, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.09
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.65
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 1.0
        bsdf.inputs["Coat Roughness"].default_value = 0.045
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = emit_strength

    return m, mix.inputs["Factor"]


def add_flat_tablet(name: str, x: float, idle_png: Path, active_png: Path, w: float = 5.2, h: float = 3.38):
    """Build a sleek flat-lying rounded 3D tablet resting on the tabletop at z = 0..0.14."""
    root = bpy.data.objects.new(f"{name}_Root", None)
    bpy.context.collection.objects.link(root)
    root.location = Vector((x, -0.15, 0.0))

    m_bezel = wk.make_mat(f"{name}_Bezel", wk.hex_lin("#14151D"), rough=0.16, metal=0.45, coat=0.82)
    m_rim = wk.make_mat(f"{name}_Rim", wk.hex_lin("#6A7088"), rough=0.20, metal=0.90, coat=0.35)

    # Rounded space-grey aluminum outer chassis + sleek black iPad bezel
    wk.add_rbox(f"{name}_RimBody", size=(w + 0.42, h + 0.42, 0.11), bevel=0.055, loc=(0, 0, 0.055), mat=m_rim, parent=root)
    wk.add_rbox(f"{name}_Chassis", size=(w + 0.36, h + 0.36, 0.125), bevel=0.050, loc=(0, 0, 0.068), mat=m_bezel, parent=root)

    # Flat screen plane on top (+Z face) with glossy glass reflection + Idle/Active shader mix!
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, 0.134))
    scr = bpy.context.active_object
    scr.name = f"{name}_Screen"
    scr.scale = (w, h, 1.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    scr_mat, mix_sock = make_glossy_screen_mat(f"{name}_ScrMat", idle_png, active_png, emit_strength=1.02)
    scr.data.materials.append(scr_mat)
    scr.parent = root

    return {"root": root, "screen": scr, "mix": mix_sock, "x": x, "top_z": 0.135}


def add_step_pill(name: str, x: float, png_path: Path, y: float = 2.28):
    """Floating dark-glass step header pill laid cleanly above each tablet (matching 00:10 & 00:18!)."""
    root = bpy.data.objects.new(f"{name}_Root", None)
    bpy.context.collection.objects.link(root)
    root.location = Vector((x, y, 0.14))
    # Tilted slightly toward the overhead camera so typography reads razor-sharp!
    root.rotation_euler = Euler((math.radians(16.0), 0.0, 0.0), "XYZ")
    wk.add_img_plane(f"{name}_Img", png_path, w=3.25, h=0.69, strength=1.12, alpha=0.98, loc=(0, 0, 0.01), parent=root)
    return root


def add_file_chip(name: str, png_path: Path):
    """Tactile 3D glowing file card (SRT / JSON / 32-BIT / PROMPT style) that Xiaoke carries & tosses!"""
    root = bpy.data.objects.new(f"{name}_Root", None)
    bpy.context.collection.objects.link(root)
    m_edge = wk.make_mat(f"{name}_Edge", wk.hex_lin("#242A3E"), rough=0.25, metal=0.4, coat=0.5)
    wk.add_rbox(f"{name}_Body", size=(0.92, 0.44, 0.055), bevel=0.02, loc=(0, 0, -0.028), mat=m_edge, parent=root)
    wk.add_img_plane(f"{name}_Face", png_path, w=0.88, h=0.41, strength=1.32, loc=(0, 0, 0.004), parent=root)
    root.scale = Vector((0.001, 0.001, 0.001))
    return root


def keyframe_state(objs_list, socks_list, frame: float):
    """Keyframe all animated transforms & shader sockets at exact frame (enables true EEVEE Motion Blur!)."""
    for o in objs_list:
        o.keyframe_insert("location", frame=frame)
        if o.rotation_mode == "QUATERNION":
            o.keyframe_insert("rotation_quaternion", frame=frame)
        else:
            o.keyframe_insert("rotation_euler", frame=frame)
        o.keyframe_insert("scale", frame=frame)
    for s in socks_list:
        s.keyframe_insert("default_value", frame=frame)


def linearize_all_fcurves():
    """Set all F-curves to LINEAR interpolation so sampled per-frame Python motion has zero Bezier wobble."""
    for act in bpy.data.actions:
        if hasattr(act, "fcurves"):
            for fc in act.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
        elif hasattr(act, "layers"):
            # Blender 5.x slotted actions!
            for layer in act.layers:
                for strip in layer.strips:
                    for cb in getattr(strip, "channelbags", []):
                        for fc in cb.fcurves:
                            for kp in fc.keyframe_points:
                                kp.interpolation = "LINEAR"
