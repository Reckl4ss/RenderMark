"""Shared Blender (bpy) 3D World, Material, Camera, Geometry, and Xiaoke Mascot Rig Toolkit.
Strictly follows Rick's rick-3d-code-anim engineering rules:
- Pure per-frame Python apply(t) animation (zero manual keyframes)
- BLENDER_EEVEE (Blender 5.3.1 Metal) + AgX - Punchy + Raytracing + Soft Shadows
- Proper sRGB -> Linear color conversion so terracotta coral & Klein blue pop cleanly under AgX
- visible_glossy = False on key lights to prevent grey glare slabs on emissive screens
- no_light() on emissive image planes so cards/screens don't cast ugly shadows
- Cute terracotta-coral 3D Voxel Xiaoke mascot with bottom-pivoted squash/stretch rig
"""
from __future__ import annotations

import math
from pathlib import Path
import bpy
from mathutils import Euler, Vector


def clamp(x: float, a: float = 0.0, b: float = 1.0) -> float:
    return max(a, min(b, x))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def vlerp(a, b, t: float):
    return tuple(lerp(x, y, t) for x, y in zip(a, b))


def seg(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    return clamp((t - t0) / (t1 - t0), 0.0, 1.0)


def eout(u: float) -> float:
    u = clamp(u)
    return 1.0 - (1.0 - u) ** 3


def eio(u: float) -> float:
    u = clamp(u)
    return 3.0 * u * u - 2.0 * u * u * u


def back_out(u: float, s: float = 1.70158) -> float:
    u = clamp(u) - 1.0
    return u * u * ((s + 1.0) * u + s) + 1.0


def srgb(r: float, g: float, b: float):
    """Convert intuitive 0..1 sRGB color to Blender linear RGB."""
    def _c(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    return (_c(r), _c(g), _c(b))


def hex_lin(hex_str: str):
    h = hex_str.lstrip("#")
    return srgb(int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def look_quat(frm, to):
    direction = Vector(to) - Vector(frm)
    if direction.length < 1e-6:
        return Vector((0, 0, -1)).to_track_quat("-Z", "Y")
    return direction.to_track_quat("-Z", "Y")


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = 30
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    return sc


def setup_eevee(
    sc,
    res=(1920, 1080),
    samples=32,
    motion_blur=False,
    bg_color=(0.014, 0.018, 0.035, 1.0),
    bg_strength=0.65,
    exposure=0.0,
    bloom=True,
    bloom_threshold=1.55,
    bloom_mix=-0.80,
):
    r = sc.render
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            r.engine = eng
            break
        except Exception:
            pass
    r.resolution_x = res[0]
    r.resolution_y = res[1]
    r.resolution_percentage = 100
    r.use_motion_blur = motion_blur
    r.motion_blur_shutter = 0.45

    if hasattr(sc, "eevee"):
        ee = sc.eevee
        if hasattr(ee, "taa_render_samples"):
            ee.taa_render_samples = samples
        for k, v in (
            ("use_raytracing", True),
            ("use_shadows", True),
            ("shadow_ray_count", 2),
            ("shadow_step_count", 6),
        ):
            if hasattr(ee, k):
                try:
                    setattr(ee, k, v)
                except Exception:
                    pass

    try:
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.look = "AgX - Punchy"
    except Exception:
        sc.view_settings.view_transform = "Filmic"
    sc.view_settings.exposure = exposure

    world = bpy.data.worlds.new("StudioWorld")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = bg_color
        bg.inputs[1].default_value = bg_strength

    # Subtle selective Fog Glow bloom in Compositor (Blender 5.3 compatible!)
    if bloom:
        try:
            sc.use_nodes = True
            nt = sc.node_tree
            if nt is None and hasattr(bpy.data, "node_groups"):
                nt = bpy.data.node_groups.new("StudioComp", "CompositorNodeTree")
                sc.compositing_node_group = nt
            if nt is not None:
                nt.nodes.clear()
                rl = nt.nodes.new("CompositorNodeRLayers")
                gl = nt.nodes.new("CompositorNodeGlare")
                gl.glare_type = "FOG_GLOW"
                if hasattr(gl, "quality"):
                    gl.quality = "HIGH"
                if hasattr(gl, "threshold"):
                    gl.threshold = bloom_threshold
                elif "Threshold" in gl.inputs:
                    gl.inputs["Threshold"].default_value = bloom_threshold
                if hasattr(gl, "mix"):
                    gl.mix = bloom_mix
                elif "Strength" in gl.inputs:
                    gl.inputs["Strength"].default_value = 0.22
                comp = None
                for cls in ("CompositorNodeComposite", "NodeGroupOutput"):
                    try:
                        comp = nt.nodes.new(cls)
                        break
                    except Exception:
                        pass
                if comp is not None:
                    nt.links.new(rl.outputs["Image"], gl.inputs["Image"])
                    nt.links.new(gl.outputs["Image"], comp.inputs[0])
        except Exception:
            pass


def make_mat(name: str, color, rough=0.35, metal=0.0, coat=0.0, subsurf=0.0, emit=None, emit_strength=0.0, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color[:3], 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    elif "Clearcoat" in bsdf.inputs:
        bsdf.inputs["Clearcoat"].default_value = coat
    if subsurf > 0:
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = subsurf
        elif "Subsurface" in bsdf.inputs:
            bsdf.inputs["Subsurface"].default_value = subsurf
    if emit is not None and emit_strength > 0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (*emit[:3], 1.0)
            bsdf.inputs["Emission Strength"].default_value = emit_strength
        elif "Emission" in bsdf.inputs:
            bsdf.inputs["Emission"].default_value = (*emit[:3], 1.0)
            bsdf.inputs["Emission Strength"].default_value = emit_strength
    if alpha < 0.999:
        bsdf.inputs["Alpha"].default_value = alpha
        if hasattr(m, "blend_method"):
            m.blend_method = "BLEND"
    return m


def make_glass_mat(name: str, color=(0.55, 0.72, 1.0), rough=0.08, alpha=0.34, emit=None, emit_strength=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color[:3], 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["IOR"].default_value = 1.48
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.85
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.65
    if emit is not None and emit_strength > 0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*emit[:3], 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit_strength
    bsdf.inputs["Alpha"].default_value = alpha
    if hasattr(m, "blend_method"):
        m.blend_method = "BLEND"
    return m


def make_img_mat(name: str, png_path: Path, strength: float = 1.35, alpha: float = 1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(png_path))
    tex.extension = "CLIP"
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Strength"].default_value = strength

    if alpha < 0.999:
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix = nt.nodes.new("ShaderNodeMixShader")
        math_mul = nt.nodes.new("ShaderNodeMath")
        math_mul.operation = "MULTIPLY"
        math_mul.inputs[1].default_value = alpha
        nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
        nt.links.new(tex.outputs["Alpha"], math_mul.inputs[0])
        nt.links.new(math_mul.outputs["Value"], mix.inputs["Fac"])
        nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
        nt.links.new(emit.outputs["Emission"], mix.inputs[2])
        nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
        if hasattr(m, "blend_method"):
            m.blend_method = "BLEND"
    else:
        nt.links.new(tex.outputs["Color"], emit.inputs["Color"])
        nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return m


def no_light(obj):
    """Prevent emissive screens/cards from casting ugly shadows or blocking key lights."""
    for attr in ("visible_shadow", "visible_diffuse", "visible_glossy"):
        if hasattr(obj, attr):
            try:
                setattr(obj, attr, False)
            except Exception:
                pass


def add_rbox(name: str, size=(1.0, 1.0, 1.0), bevel=0.05, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, parent=None, segs=4):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = segs
        bpy.ops.object.modifier_apply(modifier="Bevel")
    bpy.ops.object.shade_smooth()
    if mat:
        obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def add_cyl(name: str, radius=0.5, depth=1.0, verts=36, bevel=0.02, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, parent=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    if bevel > 0:
        mod = obj.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        bpy.ops.object.modifier_apply(modifier="Bevel")
    bpy.ops.object.shade_smooth()
    if mat:
        obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def add_cone(name: str, r1=0.6, r2=0.25, depth=0.8, verts=36, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, parent=None):
    bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r1, radius2=r2, depth=depth, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    bpy.ops.object.shade_smooth()
    if mat:
        obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def add_torus(name: str, major=0.5, minor=0.05, loc=(0, 0, 0), rot=(0, 0, 0), mat=None, parent=None):
    bpy.ops.mesh.primitive_torus_add(major_radius=major, minor_radius=minor, major_segments=48, minor_segments=16, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    bpy.ops.object.shade_smooth()
    if mat:
        obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def add_tube_curve(name: str, points, radius=0.04, mat=None, parent=None):
    curve_data = bpy.data.curves.new(name, type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = radius
    curve_data.bevel_resolution = 6
    spline = curve_data.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for i, pt in enumerate(points):
        spline.points[i].co = (pt[0], pt[1], pt[2], 1.0)
    obj = bpy.data.objects.new(name, curve_data)
    bpy.context.collection.objects.link(obj)
    if mat:
        obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def add_img_plane(name: str, png_path: Path, w: float, h: float, strength: float = 1.35, alpha: float = 1.0, loc=(0, 0, 0), rot=(0, 0, 0), parent=None):
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (w, h, 1.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(make_img_mat(f"{name}_mat", png_path, strength=strength, alpha=alpha))
    no_light(obj)
    if parent:
        obj.parent = parent
    return obj


def add_area_light(name: str, loc, target, energy: float, color=(1, 1, 1), size=4.0, size_y=None, glossy=True):
    ld = bpy.data.lights.new(name, type="AREA")
    ld.energy = energy
    ld.color = color
    if size_y is not None:
        ld.shape = "RECTANGLE"
        ld.size = size
        ld.size_y = size_y
    else:
        ld.size = size
    obj = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(obj)
    obj.location = loc
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = look_quat(loc, target)
    if not glossy and hasattr(obj, "visible_glossy"):
        obj.visible_glossy = False
    return obj


def build_camera(name="MainCam", lens=42.0, fstop=2.8):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.dof.use_dof = True
    cd.dof.aperture_fstop = fstop
    cam = bpy.data.objects.new(name, cd)
    bpy.context.collection.objects.link(cam)
    cam.rotation_mode = "QUATERNION"
    bpy.context.scene.camera = cam
    return cam, cd


def set_cam(cam, cd, loc, target, lens=42.0, fstop=3.2):
    cam.location = Vector(loc)
    cam.rotation_quaternion = look_quat(loc, target)
    cd.lens = lens
    cd.dof.focus_distance = (Vector(target) - Vector(loc)).length
    cd.dof.aperture_fstop = fstop


def build_xiaoke(name="Xiaoke", scale=1.0):
    """Build ultra-cute 3D voxel terracotta-coral Xiaoke mascot (calibrated linear sRGB #E46F4E!)."""
    mat_body = make_mat(f"{name}_Coral", hex_lin("#E46D4B"), rough=0.34, coat=0.22, subsurf=0.14)
    mat_dark = make_mat(f"{name}_Eye", (0.008, 0.010, 0.018), rough=0.06, coat=0.9)
    mat_glint = make_mat(f"{name}_Glint", (1.0, 1.0, 1.0), rough=0.08, emit=(1.0, 1.0, 1.0), emit_strength=2.4)
    mat_blush = make_mat(f"{name}_Blush", hex_lin("#FF7478"), rough=0.45, emit=hex_lin("#FF6A6E"), emit_strength=0.18)

    root = bpy.data.objects.new(f"{name}_Root", None)
    bpy.context.collection.objects.link(root)
    root.scale = (scale, scale, scale)

    rig = bpy.data.objects.new(f"{name}_Rig", None)
    bpy.context.collection.objects.link(rig)
    rig.parent = root

    # Main chunky pixel body (legs z=0..0.28, torso z=0.24..0.92)
    add_rbox(f"{name}_Body", size=(0.94, 0.56, 0.68), bevel=0.055, loc=(0, 0, 0.58), mat=mat_body, parent=rig)

    # Iconic side pixel arms
    arm_l = add_rbox(f"{name}_ArmL", size=(0.20, 0.28, 0.24), bevel=0.035, loc=(-0.54, 0, 0.56), mat=mat_body, parent=rig)
    arm_r = add_rbox(f"{name}_ArmR", size=(0.20, 0.28, 0.24), bevel=0.035, loc=(0.54, 0, 0.56), mat=mat_body, parent=rig)

    # Four cute stubby pixel legs
    legs = []
    for idx, lx in enumerate((-0.34, -0.12, 0.12, 0.34)):
        leg = add_rbox(f"{name}_Leg{idx}", size=(0.15, 0.26, 0.28), bevel=0.03, loc=(lx, 0, 0.14), mat=mat_body, parent=rig)
        legs.append(leg)

    # Glossy pixel eyes on front (-Y face)
    eye_l = add_rbox(f"{name}_EyeL", size=(0.105, 0.05, 0.215), bevel=0.016, loc=(-0.205, -0.275, 0.635), mat=mat_dark, parent=rig)
    eye_r = add_rbox(f"{name}_EyeR", size=(0.105, 0.05, 0.215), bevel=0.016, loc=(0.205, -0.275, 0.635), mat=mat_dark, parent=rig)

    # Catchlights
    add_rbox(f"{name}_GlintL", size=(0.038, 0.02, 0.038), bevel=0.008, loc=(-0.018, -0.024, 0.058), mat=mat_glint, parent=eye_l)
    add_rbox(f"{name}_GlintR", size=(0.038, 0.02, 0.038), bevel=0.008, loc=(-0.018, -0.024, 0.058), mat=mat_glint, parent=eye_r)

    # Flush inlaid warm rosy cheeks
    add_rbox(f"{name}_BlushL", size=(0.125, 0.024, 0.055), bevel=0.012, loc=(-0.31, -0.276, 0.485), mat=mat_blush, parent=rig)
    add_rbox(f"{name}_BlushR", size=(0.125, 0.024, 0.055), bevel=0.012, loc=(0.31, -0.276, 0.485), mat=mat_blush, parent=rig)

    return {
        "root": root,
        "rig": rig,
        "arm_l": arm_l,
        "arm_r": arm_r,
        "legs": legs,
        "eye_l": eye_l,
        "eye_r": eye_r,
    }


def pose_xiaoke(
    X,
    loc=(0, 0, 0),
    yaw=0.0,
    squash=1.0,
    tilt=0.0,
    pitch=0.0,
    arm_l_lift=0.0,
    arm_r_lift=0.0,
    run_phase=0.0,
    blink=0.0,
    scale=None,
):
    """Deterministically set Xiaoke's pose from scratch every frame (zero cumulative drift)."""
    X["root"].location = Vector(loc)
    X["root"].rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
    if scale is not None:
        X["root"].scale = Vector((scale, scale, scale))

    sy = 1.0 / math.sqrt(max(squash, 0.35))
    X["rig"].scale = Vector((sy, sy, squash))
    X["rig"].rotation_euler = Euler((pitch, tilt, 0.0), "XYZ")

    X["arm_l"].location = Vector((-0.54, 0.0, 0.56 + arm_l_lift * 0.14))
    X["arm_r"].location = Vector((0.54, 0.0, 0.56 + arm_r_lift * 0.14))
    X["arm_l"].rotation_euler = Euler((0.0, -arm_l_lift * 0.62, 0.0), "XYZ")
    X["arm_r"].rotation_euler = Euler((0.0, arm_r_lift * 0.62, 0.0), "XYZ")

    for idx, leg in enumerate(X["legs"]):
        lx = (-0.34, -0.12, 0.12, 0.34)[idx]
        s = math.sin(run_phase + idx * 1.55)
        leg.location = Vector((lx, s * 0.065, 0.14 + max(0.0, s) * 0.055))
        leg.rotation_euler = Euler((s * 0.38, 0.0, 0.0), "XYZ")

    ey_sc = max(0.12, 1.0 - blink * 0.88)
    X["eye_l"].scale = Vector((1.0, 1.0, ey_sc))
    X["eye_r"].scale = Vector((1.0, 1.0, ey_sc))
