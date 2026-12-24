"""Demo 08 v2 (Swiss Daylight Industrial Optical Lab!): 《LUMINA PRISM // Daylight Optical Bench 32》
High-key Leica / Braun / Apple Industrial Photography in Blender EEVEE!
Duration: 10.67 s = 320 frames @ 30 fps (exact RenderMark 2P window!)

v2 Upgrades:
  - True bright Swiss alabaster gallery lighting (#EEF1F5 backdrop, exposure +0.38)
  - Dark-field refractive LayerWeight flint-glass prism shader so crystal edges read like luxury photography
  - 6 crisp vertically-fanned cylindrical spectral laser beams (Indigo -> Cobalt -> Cyan -> Emerald -> Gold -> Coral)
    passing cleanly through the biconvex lens and landing on the matching 6 horizontal wavelength slots of the
    angled matte porcelain spectrometer screen!
  - Exact world-space spectrometer & telemetry plinth placement (zero parenting drift!)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
TEX_DIR = ROOT / "tex"
PREVIEW_DIR = ROOT / "previews"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector
import world_kit as wk

CHECK_FRAMES = [
    ("s1", 40),   # t=1.33s: Beat 1 — wide 3/4 Swiss bright studio hero
    ("s2", 120),  # t=4.00s: Beat 2 — macro crystal prism & brass goniometer + rainbow fan
    ("s3", 198),  # t=6.60s: Beat 3 — sliding lens carriage focal alignment & porcelain spectrometer
    ("s4", 284),  # t=9.47s: Beat 4 — elevated pure alabaster hero showcase + verified plinth
]


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", type=str, default=str(PREVIEW_DIR))
    ap.add_argument("--samples", type=int, default=28)
    ap.add_argument("--res", type=str, default="1920x1080")
    ap.add_argument("--schedule", type=str, default="")
    return ap.parse_args(argv)


def link_parent(obj, parent, local_loc=(0, 0, 0), local_rot=(0, 0, 0)):
    """Attach obj to parent with exact clean local transform (zero inverse drift)."""
    obj.parent = parent
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.location = Vector(local_loc)
    obj.rotation_euler = Euler(local_rot, "XYZ")


def add_box(name, size, loc, mat, rot=(0, 0, 0), bevel=0.012, parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0))
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    o.data.materials.append(mat)
    if bevel > 0:
        mod = o.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 3
        bpy.ops.object.shade_smooth()
    if parent:
        link_parent(o, parent, loc, rot)
    else:
        o.location = Vector(loc)
        o.rotation_euler = Euler(rot, "XYZ")
    return o


def add_cyl(name, r, h, loc, mat, rot=(0, 0, 0), segs=48, bevel=0.008, parent=None):
    bpy.ops.mesh.primitive_cylinder_add(vertices=segs, radius=r, depth=h, location=(0, 0, 0))
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    if bevel > 0:
        mod = o.modifiers.new("Bevel", "BEVEL")
        mod.width = bevel
        mod.segments = 2
    if parent:
        link_parent(o, parent, loc, rot)
    else:
        o.location = Vector(loc)
        o.rotation_euler = Euler(rot, "XYZ")
    return o


def add_knurled_knob(name, r, h, loc, mat, rot=(0, 0, 0), parent=None):
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    if parent:
        link_parent(root, parent, loc, rot)
    else:
        root.location = Vector(loc)
        root.rotation_euler = Euler(rot, "XYZ")
    add_cyl(f"{name}_body", r, h, (0, 0, 0), mat, segs=36, bevel=0.006, parent=root)
    for i in range(18):
        ang = (i / 18.0) * math.tau
        add_box(
            f"{name}_rib_{i}",
            (r * 0.11, r * 0.13, h * 0.80),
            (math.cos(ang) * r * 0.98, math.sin(ang) * r * 0.98, 0),
            mat,
            rot=(0, 0, ang),
            bevel=0.002,
            parent=root,
        )
    return root


def add_equilateral_prism(name, side=1.18, height=1.34, loc=(0, 0, 0), mat=None, parent=None):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    R = side / math.sqrt(3.0)
    angles = [math.radians(90), math.radians(210), math.radians(330)]
    bot = [bm.verts.new((math.cos(a) * R, math.sin(a) * R, -height * 0.5)) for a in angles]
    top = [bm.verts.new((math.cos(a) * R, math.sin(a) * R, height * 0.5)) for a in angles]
    bm.faces.new(bot[::-1])
    bm.faces.new(top)
    for i in range(3):
        j = (i + 1) % 3
        bm.faces.new([bot[i], bot[j], top[j], top[i]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if mat:
        obj.data.materials.append(mat)
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = 0.024
    mod.segments = 4
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.shade_smooth()
    obj.select_set(False)
    if parent:
        link_parent(obj, parent, loc)
    else:
        obj.location = Vector(loc)
    return obj


def add_uv_plane(name, w, h, loc, rot, mat, parent=None, no_shadow=False):
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, 0))
    o = bpy.context.active_object
    o.name = name
    o.scale = (w, h, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    o.data.materials.append(mat)
    if no_shadow:
        wk.no_light(o)
    if parent:
        link_parent(o, parent, loc, rot)
    else:
        o.location = Vector(loc)
        o.rotation_euler = Euler(rot, "XYZ")
    return o


def add_light(name, ltype, energy, loc, rot=(0, 0, 0), size=2.0, color=(1, 1, 1), glossy=True):
    ld = bpy.data.lights.new(name, ltype)
    ld.energy = energy
    ld.color = color
    if ltype == "AREA":
        ld.size = size
    obj = bpy.data.objects.new(name, ld)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(loc)
    obj.rotation_euler = Euler(rot, "XYZ")
    if not glossy and hasattr(obj, "visible_glossy"):
        obj.visible_glossy = False
    return obj


def make_textured_pbr(name, png_path: Path, rough=0.30, metal=0.45):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(png_path))
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    return m


def make_darkfield_prism_glass(name="OpticalFlintPrism"):
    """Luxury dark-field optical glass shader: crystal-clear center + rich slate-sapphire grazing edges!"""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.34

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.08
    ramp.color_ramp.elements[0].color = (0.86, 0.94, 1.0, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (0.04, 0.09, 0.18, 1.0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.03
    bsdf.inputs["IOR"].default_value = 1.62
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 1.0
        bsdf.inputs["Coat Roughness"].default_value = 0.01
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.9

    alpha_ramp = nt.nodes.new("ShaderNodeValToRGB")
    alpha_ramp.color_ramp.elements[0].position = 0.05
    alpha_ramp.color_ramp.elements[0].color = (0.24, 0.24, 0.24, 1.0)
    alpha_ramp.color_ramp.elements[1].position = 0.72
    alpha_ramp.color_ramp.elements[1].color = (0.86, 0.86, 0.86, 1.0)

    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(lw.outputs["Facing"], alpha_ramp.inputs["Fac"])
    nt.links.new(alpha_ramp.outputs["Color"], bsdf.inputs["Alpha"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    if hasattr(m, "blend_method"):
        m.blend_method = "BLEND"
    return m


def make_laser_mat(name, col_hex, strength=7.5):
    col = wk.hex_lin(col_hex)
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*col, 1.0)
    emit.inputs["Strength"].default_value = strength
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return m


def make_soft_beam_mat(name, col_hex, strength=3.2, alpha=0.40):
    col = wk.hex_lin(col_hex)
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (*col, 1.0)
    emit.inputs["Strength"].default_value = strength
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = alpha
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    if hasattr(m, "blend_method"):
        m.blend_method = "BLEND"
    return m


def build_scene(res=(1920, 1080), samples=28):
    sc = wk.reset_scene()
    # High-key bright Swiss white alabaster gallery world!
    alabaster_lin = wk.hex_lin("#F6F7FA")
    wk.setup_eevee(
        sc,
        res=res,
        samples=samples,
        motion_blur=False,
        bg_color=(*alabaster_lin, 1.0),
        bg_strength=1.85,
        exposure=0.32,
        bloom=True,
        bloom_threshold=1.85,
        bloom_mix=-0.84,
    )

    # ---- Materials ----
    m_alabaster = wk.make_mat("AlabasterWall", wk.hex_lin("#F8F9FB"), rough=0.88, metal=0.0)
    m_table = wk.make_mat("CeramicTable", wk.hex_lin("#F2F4F7"), rough=0.45, metal=0.0, coat=0.12)
    m_silver = wk.make_mat("AnodizedSilver", wk.hex_lin("#D4DAE3"), rough=0.20, metal=0.88)
    m_titanium = wk.make_mat("SatinTitanium", wk.hex_lin("#8F9AAB"), rough=0.26, metal=0.86)
    m_charcoal = wk.make_mat("AnodizedCharcoal", wk.hex_lin("#1C222D"), rough=0.28, metal=0.75)
    m_brass = wk.make_mat("PrecisionBrass", wk.hex_lin("#D6A954"), rough=0.18, metal=0.95)
    m_ceramic_w = wk.make_mat("PorcelainPad", wk.hex_lin("#FCFDFF"), rough=0.28, metal=0.0, coat=0.35)
    m_emerald = wk.make_mat("EmeraldLock", wk.hex_lin("#10B981"), rough=0.16, metal=0.1, emit=wk.hex_lin("#10B981"), emit_strength=4.5)
    m_cobalt = wk.make_mat("CobaltAccent", wk.hex_lin("#2563EB"), rough=0.20, metal=0.2, emit=wk.hex_lin("#3B82F6"), emit_strength=3.2)
    m_emitter = wk.make_mat("WhiteLaserCore", wk.hex_lin("#FFFFFF"), rough=0.05, emit=wk.hex_lin("#EAF6FF"), emit_strength=12.0)
    m_prism_glass = make_darkfield_prism_glass("FlintPrismGlass")
    m_lens_glass = make_darkfield_prism_glass("LensCrystalGlass")

    m_vernier = make_textured_pbr("VernierRailTex", TEX_DIR / "vernier_rail.png", rough=0.28, metal=0.42)
    m_spec_screen = wk.make_img_mat("SpectrometerScreenMat", TEX_DIR / "spectrometer_screen.png", strength=1.18)
    m_plaque = wk.make_img_mat("LuminaPlaqueMat", TEX_DIR / "lumina_plaque.png", strength=1.18)

    # ---- High-Key Alabaster Studio Floor & Cyclorama ----
    add_box("StudioTable", (36.0, 24.0, 0.4), (0, 0, -0.2), m_table, bevel=0.0)
    add_box("StudioBackWall", (38.0, 0.4, 20.0), (0, 7.6, 9.6), m_alabaster, bevel=0.0)
    add_box("BenchMat", (9.6, 3.8, 0.03), (0.0, -0.1, 0.015), m_ceramic_w, bevel=0.014)

    # ---- Precision CNC Optical Bench Rail (X = -4.1 to +4.1) ----
    add_box("OpticalRailBase", (8.4, 0.92, 0.24), (0.0, 0.0, 0.14), m_charcoal, bevel=0.018)
    add_box("OpticalRailSilver", (8.2, 0.68, 0.14), (0.0, 0.0, 0.30), m_silver, bevel=0.012)
    add_uv_plane("VernierScaleTop", 7.9, 0.54, (0.0, 0.0, 0.376), (0, 0, 0), m_vernier)
    add_cyl("GuideRodF", 0.052, 8.3, (0.0, -0.36, 0.34), m_titanium, rot=(0, math.pi / 2, 0), segs=32, bevel=0.004)
    add_cyl("GuideRodB", 0.052, 8.3, (0.0, 0.36, 0.34), m_titanium, rot=(0, math.pi / 2, 0), segs=32, bevel=0.004)
    for sx in (-4.22, 4.22):
        add_box(f"RailCap_{sx}", (0.24, 1.04, 0.46), (sx, 0.0, 0.25), m_charcoal, bevel=0.018)
        add_knurled_knob(f"RailKnob_{sx}", 0.13, 0.16, (sx + (0.17 if sx > 0 else -0.17), 0.0, 0.27), m_brass, rot=(0, math.pi / 2, 0))

    # ---- Left Module: Collimated White-Light Emitter Barrel (X = -3.10) ----
    col_root = bpy.data.objects.new("CollimatorRoot", None)
    bpy.context.collection.objects.link(col_root)
    col_root.location = Vector((-3.10, 0.0, 0.36))

    add_box("ColSaddle", (0.94, 1.04, 0.28), (0, 0, 0.14), m_charcoal, bevel=0.016, parent=col_root)
    add_cyl("ColPost", 0.14, 0.76, (0, 0, 0.62), m_titanium, bevel=0.008, parent=col_root)
    add_box("ColClamp", (0.48, 0.60, 0.50), (0, 0, 1.04), m_silver, bevel=0.016, parent=col_root)
    add_cyl("ColBarrelMain", 0.31, 1.34, (0.05, 0, 1.08), m_charcoal, rot=(0, math.pi / 2, 0), bevel=0.012, parent=col_root)
    add_cyl("ColRingSilver", 0.34, 0.20, (0.36, 0, 1.08), m_silver, rot=(0, math.pi / 2, 0), bevel=0.008, parent=col_root)
    add_knurled_knob("ColFocusBrass", 0.355, 0.20, (0.06, 0, 1.08), m_brass, rot=(0, math.pi / 2, 0), parent=col_root)
    add_cyl("ColNozzle", 0.23, 0.28, (0.78, 0, 1.08), m_titanium, rot=(0, math.pi / 2, 0), bevel=0.006, parent=col_root)
    add_cyl("ColEmitterCore", 0.14, 0.06, (0.92, 0, 1.08), m_emitter, rot=(0, math.pi / 2, 0), bevel=0.0, parent=col_root)
    add_cyl("ColPowerRing", 0.325, 0.04, (-0.36, 0, 1.08), m_cobalt, rot=(0, math.pi / 2, 0), bevel=0.0, parent=col_root)
    add_knurled_knob("ColMicrometer", 0.12, 0.22, (0, -0.60, 0.16), m_brass, rot=(math.pi / 2, 0, 0), parent=col_root)

    # ---- Center Hero: Precision Brass Goniometer + Dark-Field Flint-Glass Equilateral Prism (X = -0.55) ----
    stage_root = bpy.data.objects.new("PrismStageRoot", None)
    bpy.context.collection.objects.link(stage_root)
    stage_root.location = Vector((-0.55, 0.0, 0.36))

    add_box("StageSaddle", (1.28, 1.16, 0.26), (0, 0, 0.13), m_charcoal, bevel=0.018, parent=stage_root)
    add_cyl("StageBaseRing", 0.72, 0.16, (0, 0, 0.34), m_silver, segs=64, bevel=0.010, parent=stage_root)
    add_cyl("StageBrassDial", 0.64, 0.12, (0, 0, 0.46), m_brass, segs=64, bevel=0.008, parent=stage_root)
    for k in range(3):
        ang = math.radians(k * 120 + 30)
        add_knurled_knob(f"LevelKnob_{k}", 0.10, 0.22, (math.cos(ang) * 0.68, math.sin(ang) * 0.68, 0.36), m_brass, parent=stage_root)

    prism_turntable = bpy.data.objects.new("PrismTurntable", None)
    bpy.context.collection.objects.link(prism_turntable)
    link_parent(prism_turntable, stage_root, (0, 0, 0.54))

    add_cyl("TurntableDisc", 0.56, 0.10, (0, 0, 0.05), m_charcoal, segs=64, bevel=0.008, parent=prism_turntable)
    add_cyl("TurntableTrim", 0.58, 0.03, (0, 0, 0.10), m_silver, segs=64, bevel=0.004, parent=prism_turntable)
    # Hero beveled flint-glass prism + sleek top brass alignment cap emblem
    add_equilateral_prism("HeroGlassPrism", side=1.18, height=1.34, loc=(0, 0, 0.79), mat=m_prism_glass, parent=prism_turntable)
    # Subtle thin chamfered titanium corner guard pillars at base for precision optical-instrument silhouette
    for k in range(3):
        ang = math.radians(k * 120 + 90)
        r_clip = 0.69
        add_box(f"PrismClip_{k}", (0.10, 0.07, 0.18), (math.cos(ang) * r_clip, math.sin(ang) * r_clip, 0.18), m_brass, rot=(0, 0, ang), bevel=0.005, parent=prism_turntable)

    # ---- Gliding Precision Focusing Lens Carriage (X = 1.45 -> 1.05 in Beat 3) ----
    lens_root = bpy.data.objects.new("LensCarriageRoot", None)
    bpy.context.collection.objects.link(lens_root)
    lens_root.location = Vector((1.45, 0.0, 0.36))

    add_box("LensSaddle", (0.58, 1.04, 0.26), (0, 0, 0.13), m_charcoal, bevel=0.015, parent=lens_root)
    add_knurled_knob("LensSlideKnob", 0.12, 0.24, (0, -0.60, 0.15), m_brass, rot=(math.pi / 2, 0, 0), parent=lens_root)
    add_cyl("LensPillar", 0.10, 0.42, (0, 0, 0.44), m_titanium, bevel=0.006, parent=lens_root)

    bpy.ops.mesh.primitive_torus_add(major_radius=0.62, minor_radius=0.062, major_segments=64, minor_segments=20, location=(0, 0, 0))
    lens_ring = bpy.context.active_object
    lens_ring.name = "LensApertureRing"
    lens_ring.data.materials.append(m_charcoal)
    bpy.ops.object.shade_smooth()
    link_parent(lens_ring, lens_root, (0, 0, 1.08), (0, math.pi / 2, 0))

    bpy.ops.mesh.primitive_torus_add(major_radius=0.65, minor_radius=0.022, major_segments=64, minor_segments=14, location=(0, 0, 0))
    lens_emerald_ring = bpy.context.active_object
    lens_emerald_ring.name = "LensLockRing"
    lens_emerald_ring.data.materials.append(m_emerald)
    bpy.ops.object.shade_smooth()
    link_parent(lens_emerald_ring, lens_root, (0, 0, 1.08), (0, math.pi / 2, 0))

    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=20, radius=0.56, location=(0, 0, 0))
    lens_glass = bpy.context.active_object
    lens_glass.name = "BiconvexLensGlass"
    lens_glass.scale = (0.12, 1.0, 1.0)
    bpy.ops.object.transform_apply(scale=True)
    lens_glass.data.materials.append(m_lens_glass)
    bpy.ops.object.shade_smooth()
    link_parent(lens_glass, lens_root, (0, 0, 1.08))

    # ---- Incident Collimated White Beam + 6 Crisp Vertically-Fanned Cylindrical Spectral Beams! ----
    beam_z = 1.44  # Exact emitter Z = 0.36 + 1.08
    m_white_core = make_laser_mat("WhiteLaserBeam", "#38BDF8", strength=3.4)  # Crisp cyan-white beam visible on alabaster!
    m_white_halo = make_soft_beam_mat("WhiteBeamHalo", "#0EA5E9", strength=2.4, alpha=0.22)
    inc_core = add_cyl("IncidentBeamCore", 0.036, 1.38, (-1.52, 0.0, beam_z), m_white_core, rot=(0, math.pi / 2, 0), segs=24, bevel=0.0)
    inc_halo = add_cyl("IncidentBeamHalo", 0.072, 1.38, (-1.52, 0.0, beam_z), m_white_halo, rot=(0, math.pi / 2, 0), segs=24, bevel=0.0)
    wk.no_light(inc_core)
    wk.no_light(inc_halo)

    # Inner prism white refraction core
    inner_core = add_cyl("InnerPrismCore", 0.042, 0.68, (-0.54, 0.0, beam_z), make_laser_mat("InnerCoreMat", "#7DD3FC", strength=4.2), rot=(0, math.pi / 2, 0), segs=20, bevel=0.0)
    wk.no_light(inner_core)

    # 6 Spectral Dispersion Cylindrical Laser Beams fanning VERTICALLY (pitch around Y) from prism exit (-0.22, 0, 1.44)
    # straight into the 6 horizontal slots of the porcelain spectrometer at X = 3.22!
    # Vertical fan spans Z = 1.94 (Indigo top) down to Z = 0.94 (Coral bottom) -> 100% separated, zero overlap!
    spectrum_specs = [
        ("Indigo",  "#4F46E5", -0.145),
        ("Cobalt",  "#2563EB", -0.087),
        ("Cyan",    "#06B6D4", -0.029),
        ("Emerald", "#10B981",  0.029),
        ("Gold",    "#F59E0B",  0.087),
        ("Coral",   "#EF4444",  0.145),
    ]
    fan_beams = []
    beam_len = 3.44
    for idx, (sname, shex, pitch) in enumerate(spectrum_specs):
        core_mat = make_laser_mat(f"SpecCore_{sname}", shex, strength=5.4)
        halo_mat = make_soft_beam_mat(f"SpecHalo_{sname}", shex, strength=2.6, alpha=0.26)
        piv = bpy.data.objects.new(f"FanPiv_{sname}", None)
        bpy.context.collection.objects.link(piv)
        piv.location = Vector((-0.22, 0.0, beam_z))
        piv.rotation_euler = Euler((0, pitch, 0), "XYZ")

        # Crisp cylindrical beam along +X
        c_beam = add_cyl(f"LaserCore_{sname}", 0.024, beam_len, (beam_len * 0.5, 0.0, 0.0), core_mat, rot=(0, math.pi / 2, 0), segs=20, bevel=0.0, parent=piv)
        h_beam = add_cyl(f"LaserHalo_{sname}", 0.052, beam_len, (beam_len * 0.5, 0.0, 0.0), halo_mat, rot=(0, math.pi / 2, 0), segs=20, bevel=0.0, parent=piv)
        wk.no_light(c_beam)
        wk.no_light(h_beam)
        fan_beams.append((piv, pitch))

    # ---- Right Module: Angled Porcelain Spectrometer Screen (X = 3.28, yawed +20 deg toward camera!) ----
    spec_root = bpy.data.objects.new("SpectrometerRoot", None)
    bpy.context.collection.objects.link(spec_root)
    spec_root.location = Vector((3.28, 0.0, 0.36))
    spec_root.rotation_euler = Euler((0, 0, math.radians(20.0)), "XYZ")

    add_box("SpecSaddle", (0.54, 1.08, 0.28), (0, 0, 0.14), m_charcoal, bevel=0.015, parent=spec_root)
    add_box("SpecFrame", (0.14, 2.26, 1.44), (0.06, 0.0, 1.08), m_charcoal, bevel=0.020, parent=spec_root)
    add_box("SpecTrimTop", (0.17, 2.32, 0.05), (0.06, 0.0, 1.81), m_silver, bevel=0.008, parent=spec_root)
    add_box("SpecTrimBot", (0.17, 2.32, 0.05), (0.06, 0.0, 0.35), m_silver, bevel=0.008, parent=spec_root)
    # Screen face sits cleanly on -X face of SpecFrame (local X = -0.018), facing -X toward prism & camera!
    add_uv_plane(
        "SpectrometerFace",
        2.10,
        1.31,
        (-0.018, 0.0, 1.08),
        (math.pi / 2, 0.0, -math.pi / 2),
        m_spec_screen,
        parent=spec_root,
        no_shadow=True,
    )

    # ---- Foreground Swiss Ceramic Telemetry Plinth (raised cleanly above BenchMat, zero clipping!) ----
    plinth_root = bpy.data.objects.new("PlinthRoot", None)
    bpy.context.collection.objects.link(plinth_root)
    plinth_root.location = Vector((-0.55, -1.78, 0.24))
    plinth_root.rotation_euler = Euler((math.radians(32.0), 0.0, math.radians(-4.0)), "XYZ")

    add_box("PlinthBasePedestal", (2.56, 0.34, 0.14), (-0.55, -1.66, 0.09), m_charcoal, rot=(0, 0, math.radians(-4.0)), bevel=0.012)
    add_box("PlinthBody", (2.78, 0.64, 0.09), (0, 0, 0.045), m_charcoal, bevel=0.016, parent=plinth_root)
    add_uv_plane("PlinthFace", 2.66, 0.56, (0, 0, 0.096), (0, 0, 0), m_plaque, parent=plinth_root, no_shadow=True)

    # ---- Crisp High-Key Swiss Studio Lighting ----
    add_light("KeySoftbox", "AREA", 920.0, (-3.8, -6.2, 6.6), rot=(math.radians(46), math.radians(-10), math.radians(-26)), size=7.0, color=(1.0, 0.99, 0.98), glossy=True)
    add_light("FillSoftbox", "AREA", 540.0, (5.5, -4.8, 5.2), rot=(math.radians(50), math.radians(12), math.radians(38)), size=7.5, color=(0.96, 0.98, 1.0), glossy=False)
    add_light("OverheadStrip", "AREA", 640.0, (0.0, 0.2, 7.6), rot=(math.radians(4), 0, 0), size=9.0, color=(1.0, 1.0, 1.0), glossy=True)
    add_light("CycloramaWash", "AREA", 680.0, (0.0, 4.2, 4.4), rot=(math.radians(-70), 0, 0), size=11.0, color=(1.0, 1.0, 1.0), glossy=False)

    # ---- Camera ----
    cam_d = bpy.data.cameras.new("StudioCam")
    cam_d.lens = 46.0
    cam_d.clip_start = 0.05
    cam_d.clip_end = 100.0
    cam = bpy.data.objects.new("StudioCam", cam_d)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam

    def apply(t: float):
        # 1. Precision prism micro-rotation + subtle dispersion breathing
        p_rot = math.sin(t * 0.72) * math.radians(5.0) + wk.eio(wk.seg(t, 2.7, 5.4)) * math.radians(4.0)
        prism_turntable.rotation_euler = Euler((0, 0, p_rot), "XYZ")
        spread = 1.0 + 0.08 * math.sin(t * 1.15)
        for piv, base_pitch in fan_beams:
            piv.rotation_euler = Euler((0, base_pitch * spread, 0), "XYZ")

        # 2. Gliding Precision Lens Carriage along optical rail (Beat 3 smooth focal lock!)
        u_slide = wk.eio(wk.seg(t, 5.2, 7.8))
        lens_root.location = Vector((wk.lerp(1.58, 0.98, u_slide), 0.0, 0.36))

        # 3. 4 Magazine-Grade Camera Beats
        if t < 2.70:
            # Beat 1: Wide 3/4 Swiss studio hero framing ALL modules (Collimator -> Prism -> Lens -> Spectrometer -> Plinth!)
            u = wk.eio(wk.seg(t, 0.0, 2.70))
            pos = wk.vlerp((-2.6, -8.8, 3.25), (-1.7, -8.3, 2.95), u)
            tgt = wk.vlerp((0.05, -0.15, 1.12), (0.15, -0.15, 1.14), u)
            cam_d.lens = wk.lerp(42.0, 45.0, u)
        elif t < 5.40:
            # Beat 2: Dramatic Leica macro framing full crystal prism + brass goniometer + 6-color laser fan!
            u = wk.eio(wk.seg(t, 2.70, 5.40))
            pos = wk.vlerp((-1.75, -5.25, 2.25), (0.35, -5.05, 2.08), u)
            tgt = wk.vlerp((-0.25, 0.0, 1.32), (0.08, 0.0, 1.32), u)
            cam_d.lens = 54.0
        elif t < 8.00:
            # Beat 3: Clean rail-tracking shot of sliding anodized lens carriage + emerald lock + 6-beam spectrometer target!
            u = wk.eio(wk.seg(t, 5.40, 8.00))
            pos = wk.vlerp((-0.10, -5.65, 2.05), (0.95, -5.35, 2.10), u)
            tgt = wk.vlerp((1.85, 0.0, 1.32), (2.25, 0.0, 1.34), u)
            cam_d.lens = 50.0
        else:
            # Beat 4: Elevated Swiss product-catalog showcase (bright alabaster space + full optical bench + legible plinth!)
            u = wk.eio(wk.seg(t, 8.00, 10.67))
            pos = wk.vlerp((-1.9, -8.9, 3.85), (-1.1, -8.6, 3.65), u)
            tgt = wk.vlerp((0.05, -0.35, 1.00), (0.05, -0.35, 1.00), u)
            cam_d.lens = 44.0

        cam.location = Vector(pos)
        cam.rotation_euler = wk.look_quat(pos, tgt).to_euler()

    return sc, apply


def main():
    args = parse_args()
    w, h = map(int, args.res.split("x"))
    sc, apply = build_scene(res=(w, h), samples=args.samples)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.check:
        for name, frame in CHECK_FRAMES:
            t = frame / 30.0
            apply(t)
            sc.frame_set(frame)
            sc.render.filepath = str(out_dir / f"{name}.png")
            bpy.ops.render.render(write_still=True)
            print(f"[Demo 08 v2] Rendered {name}.png (f={frame}, t={t:.2f}s)")
    elif args.render:
        ts_ms = None
        if args.schedule:
            ts_ms = json.loads(Path(args.schedule).read_text(encoding="utf-8"))["timestamps_wm_ms"]
        for f in range(320):
            t_sec = (float(ts_ms[f]) / 1000.0) if ts_ms is not None else (f / 30.0)
            apply(t_sec)
            sc.frame_set(f)
            sc.render.filepath = str(out_dir / f"frame_{f:04d}.png")
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
