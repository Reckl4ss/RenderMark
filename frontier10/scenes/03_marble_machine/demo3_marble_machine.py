"""Demo 3 (Polished Studio Craft): 《Xiaoke Marble Machine》
Warm Scandinavian / Monument-Valley Kinetic Rube-Goldberg Marble Machine in Blender EEVEE!
Duration: 10.67 s = 320 frames @ 30 fps (exact RenderMark 2P window, 120 BPM!)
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
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))

import bpy
from mathutils import Euler, Vector
import world_kit as wk
import tablet_world_kit as tk

CHECK_FRAMES = [
    ("mm_s1", 32),   # t=1.07s: Beat 1 — brushed-brass dispenser + RENDERMARK 32-BIT DROP badge + curved birch chute!
    ("mm_s2", 122),  # t=4.07s: Beat 2 — marble bouncing cleanly off grounded musical xylophone keys & brass tubes!
    ("mm_s3", 198),  # t=6.60s: Beat 3 — physically-timed ceramic domino cascade striking brass seesaw catapult!
    ("mm_s4", 282),  # t=9.40s: Beat 4 — FULL pedestal with 32/32 LOCKED plaque + Xiaoke hoisting glowing marble + halo!
]

# Chute spline points (Beat 1: t = 0.24 .. 2.70s)
CHUTE_PTS = [
    Vector((-9.2, -1.5, 5.35)),
    Vector((-8.4, -1.0, 4.88)),
    Vector((-7.4, -0.2, 4.40)),
    Vector((-6.3,  0.5, 3.92)),
    Vector((-5.2,  0.7, 3.50)),
    Vector((-4.2,  0.3, 3.16)),
    Vector((-3.3,  0.0, 2.90)),
]

# 5 Musical Xylophone Bars along X = -2.25 .. +1.35, Y = 0.0 (Beat 2: t = 2.70 .. 5.20s)
# Exact slope: dz/dx = -0.28 / 0.90 = -0.3111 -> angle = atan(0.3111) = 17.28 deg!
XYLO_BARS = [
    (-2.25, 2.52, 2.95),
    (-1.35, 2.24, 3.45),
    (-0.45, 1.96, 3.95),
    ( 0.45, 1.68, 4.45),
    ( 1.35, 1.40, 4.95),
]

# 8 Physically-Timed Ceramic Dominoes (spacing 0.42m, height 0.88m -> contact at ~28° -> exact 0.095s cascade step!)
DOMINO_Z = 1.05
DOMINO_XS = [2.52 + i * 0.42 for i in range(8)]  # 2.52 .. 5.46
DOMINO_T_HITS = [5.55 + i * 0.095 for i in range(8)]  # 5.55 .. 6.215

# Brass Seesaw Catapult placed cleanly at X = 6.52 (left pad at 5.86 receives Domino #8 cleanly without clipping!)
SEESAW_X = 6.52
SEESAW_T = 6.46

# Pedestal & Xiaoke Catch at X = 9.75, Y = 0.0, Z = 0.96 (catch at t = 8.15s!)
PED_X = 9.75
PED_Z = 0.96
CATCH_T = 8.15
MARBLE_R = 0.24


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", type=str, default=str(PREVIEW_DIR))
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--res", type=str, default="1920x1080")
    ap.add_argument("--schedule", type=str, default="")
    return ap.parse_args(argv)


def catmull_rom(pts: list[Vector], u: float) -> tuple[Vector, Vector]:
    u = wk.clamp(u)
    n = len(pts) - 1
    s = u * n
    i = min(n - 1, int(s))
    t = s - i
    p0 = pts[max(0, i - 1)]
    p1 = pts[i]
    p2 = pts[min(n, i + 1)]
    p3 = pts[min(n, i + 2)]
    t2, t3 = t * t, t * t * t
    pos = 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )
    tan = 0.5 * (
        (-p0 + p2)
        + (4.0 * p0 - 10.0 * p1 + 8.0 * p2 - 2.0 * p3) * t
        + (-3.0 * p0 + 9.0 * p1 - 9.0 * p2 + 3.0 * p3) * t2
    )
    return pos, tan.normalized() if tan.length > 1e-6 else Vector((1, 0, 0))


def setup_scandi_studio(sc):
    world = bpy.data.worlds.new("MarbleStudioWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.15
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (*wk.hex_lin("#ECE3D5"), 1.0)
    ramp.color_ramp.elements[1].position = 0.65
    ramp.color_ramp.elements[1].color = (*wk.hex_lin("#F8F3EA"), 1.0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    texc = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(texc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Warm crisp architectural window sun
    sun_d = bpy.data.lights.new("WindowSun", type="SUN")
    sun_d.energy = 3.4
    sun_d.color = (1.0, 0.96, 0.89)
    sun_d.angle = math.radians(3.8)
    sun = bpy.data.objects.new("WindowSun", sun_d)
    bpy.context.collection.objects.link(sun)
    sun.rotation_euler = Euler((math.radians(44), math.radians(18), math.radians(-28)), "XYZ")

    wk.add_area_light("SoftFront", (1.5, -14.0, 9.5), (1.0, 0.0, 2.0), energy=1500, color=wk.hex_lin("#FFF9F0"), size=18.0, glossy=False)
    wk.add_area_light("CoolRim", (-4.0, 12.0, 11.0), (1.0, 0.0, 2.0), energy=1100, color=wk.hex_lin("#DCEBFF"), size=16.0, glossy=False)


def add_bg_arch(name: str, loc, span=1.5, h=3.2, depth=0.9, mat_body=None, mat_trim=None):
    """Sculpted Bauhaus / Monument-Valley studio archway relief for refined architectural depth!"""
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    root.location = Vector(loc)
    for sx in (-span, span):
        wk.add_rbox(f"{name}_P_{sx}", size=(0.62, depth, h), bevel=0.05, loc=(sx, 0, h * 0.5), mat=mat_body, parent=root)
        wk.add_rbox(f"{name}_C_{sx}", size=(0.72, depth + 0.08, 0.16), bevel=0.03, loc=(sx, 0, h), mat=mat_trim, parent=root)
    # 9 sculpted arch stones curving smoothly overhead
    for i in range(9):
        ang = math.pi * (i + 0.5) / 9.0
        ax = -math.cos(ang) * span
        az = h + 0.05 + math.sin(ang) * (span * 0.78)
        wk.add_rbox(f"{name}_A{i}", size=(0.56, depth * 0.96, 0.44), bevel=0.04, loc=(ax, 0, az), rot=(0, ang - math.pi * 0.5, 0), mat=mat_body if i % 2 == 0 else mat_trim, parent=root)
    return root


def add_semi_arch(name: str, x_pos: float, z_spring: float, radius: float, mat_post, mat_arch):
    """Clean upright semi-circular brushed-brass & glowing chime arch (zero awkward dangling bottom loop!)."""
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    root.location = Vector((x_pos, 0.0, 0.0))
    for py in (-radius, radius):
        wk.add_cyl(f"{name}_Post_{py}", radius=0.075, depth=z_spring, verts=16, bevel=0.015, loc=(0, py, z_spring * 0.5), mat=mat_post, parent=root)
        wk.add_cyl(f"{name}_Base_{py}", radius=0.18, depth=0.14, verts=16, bevel=0.02, loc=(0, py, 0.07), mat=mat_post, parent=root)
    pts = []
    for i in range(25):
        ang = math.pi * i / 24.0
        pts.append((0.0, -math.cos(ang) * radius, z_spring + math.sin(ang) * radius))
    wk.add_tube_curve(f"{name}_Arc", pts, radius=0.068, mat=mat_arch, parent=root)
    return root


def build_world(samples=20, motion_blur=True):
    sc = wk.reset_scene()
    wk.setup_eevee(
        sc,
        res=(1920, 1080),
        samples=samples,
        motion_blur=motion_blur,
        bg_color=(0.94, 0.91, 0.86, 1.0),
        bg_strength=1.0,
        exposure=-0.04,
        bloom=True,
        bloom_threshold=1.85,
        bloom_mix=-0.84,
    )
    sc.render.motion_blur_shutter = 0.42
    setup_scandi_studio(sc)

    # Scandinavian / Monument-Valley Tactile PBR Materials
    m_floor = wk.make_mat("MM_Floor", wk.hex_lin("#E8DFD0"), rough=0.68)
    m_wall = wk.make_mat("MM_Wall", wk.hex_lin("#F3EDE2"), rough=0.76)
    m_birch = wk.make_mat("MM_Birch", wk.hex_lin("#E4BE8B"), rough=0.36, coat=0.18)
    m_walnut = wk.make_mat("MM_Walnut", wk.hex_lin("#7F4F34"), rough=0.34, coat=0.22)
    m_brass = wk.make_mat("MM_Brass", wk.hex_lin("#DFB15A"), rough=0.20, metal=0.92, coat=0.25)
    m_ivory = wk.make_mat("MM_Ivory", wk.hex_lin("#FAF6EE"), rough=0.32, coat=0.22)
    m_sand = wk.make_mat("MM_Sand", wk.hex_lin("#DFD3C0"), rough=0.48)
    m_sage = wk.make_mat("MM_Sage", wk.hex_lin("#6BB38E"), rough=0.42, coat=0.14)
    m_terracotta = wk.make_mat("MM_Terra", wk.hex_lin("#E57958"), rough=0.40, coat=0.14)
    m_obsidian = wk.make_mat("MM_Obsidian", wk.hex_lin("#191D29"), rough=0.24, metal=0.32, coat=0.45)

    m_marble = wk.make_mat("MM_Marble", wk.hex_lin("#1E56FF"), rough=0.05, metal=0.30, coat=1.0, emit=wk.hex_lin("#2666FF"), emit_strength=1.05)
    m_blue_emit = wk.make_mat("MM_BlueEmit", wk.hex_lin("#2868FF"), rough=0.12, emit=wk.hex_lin("#3378FF"), emit_strength=3.6)
    m_gold_emit = wk.make_mat("MM_GoldEmit", wk.hex_lin("#FFC04D"), rough=0.14, metal=0.3, emit=wk.hex_lin("#FFB838"), emit_strength=3.2)
    m_mint_emit = wk.make_mat("MM_MintEmit", wk.hex_lin("#26D98B"), rough=0.14, emit=wk.hex_lin("#2AE494"), emit_strength=3.8)
    m_coral_emit = wk.make_mat("MM_CoralEmit", wk.hex_lin("#FF7456"), rough=0.14, emit=wk.hex_lin("#FF6A48"), emit_strength=3.0)

    # =========================================================================
    # STUDIO TABLETOP & SCULPTED MONUMENT-VALLEY ARCHITECTURAL BACKDROP
    # =========================================================================
    wk.add_rbox("TableFloor", size=(46.0, 28.0, 0.4), bevel=0.05, loc=(0.5, 2.0, -0.2), mat=m_floor)
    wk.add_rbox("BackWall", size=(48.0, 0.4, 20.0), bevel=0.0, loc=(0.5, 9.2, 9.5), mat=m_wall)
    # Recessed decorative plinth strip along the wall base
    wk.add_rbox("WallSkirt", size=(46.0, 0.5, 0.45), bevel=0.04, loc=(0.5, 8.9, 0.225), mat=m_sand)

    # Sculpted Monument-Valley arches, stepped stairs & brass-ringed columns in background!
    add_bg_arch("BgArchL", (-6.4, 5.4, 0.0), span=1.65, h=3.4, depth=0.85, mat_body=m_ivory, mat_trim=m_sage)
    # Cute miniature Monument-Valley staircase beside left arch
    for si in range(5):
        wk.add_rbox(f"BgStairL_{si}", size=(0.42, 1.35, 0.34 + si * 0.34), bevel=0.03, loc=(-3.8 + si * 0.42, 5.6, (0.34 + si * 0.34) * 0.5), mat=m_sand)
    add_bg_arch("BgArchM", (-0.4, 5.8, 0.0), span=1.95, h=3.1, depth=0.90, mat_body=m_ivory, mat_trim=m_terracotta)
    # Fluted terracotta tower with brass collar rings behind domino bridge!
    wk.add_cyl("BgCylM", radius=0.92, depth=4.6, verts=28, bevel=0.05, loc=(3.8, 5.6, 2.3), mat=m_terracotta)
    wk.add_torus("BgCylRing1", major=0.95, minor=0.055, loc=(3.8, 5.6, 3.6), mat=m_brass)
    wk.add_torus("BgCylRing2", major=0.95, minor=0.055, loc=(3.8, 5.6, 1.4), mat=m_brass)
    add_bg_arch("BgArchR", (9.75, 5.4, 0.0), span=1.95, h=2.95, depth=0.88, mat_body=m_ivory, mat_trim=m_sage)

    # =========================================================================
    # STAGE 1: BRUSHED-BRASS DISPENSER & CURVED BIRCH DUAL-RAIL MARBLE CHUTE!
    # =========================================================================
    disp_x, disp_y, disp_z = CHUTE_PTS[0].x, CHUTE_PTS[0].y, CHUTE_PTS[0].z
    wk.add_rbox("DispTower", size=(1.55, 1.55, disp_z + 1.3), bevel=0.07, loc=(disp_x - 0.62, disp_y + 0.32, (disp_z + 1.3) * 0.5), mat=m_walnut)
    wk.add_cyl("DispNozzle", radius=0.38, depth=1.15, verts=24, bevel=0.03, loc=(disp_x, disp_y, disp_z + 0.72), mat=m_brass)
    wk.add_torus("DispRing", major=0.41, minor=0.048, loc=(disp_x, disp_y, disp_z + 0.22), mat=m_blue_emit)
    wk.add_rbox("DispSignBox", size=(2.65, 0.22, 0.74), bevel=0.04, loc=(disp_x + 1.35, disp_y - 0.50, disp_z + 0.72), mat=m_obsidian)
    wk.add_img_plane("DispBadge", TEX_DIR / "badge_dispenser.png", w=2.50, h=0.66, strength=1.20, loc=(disp_x + 1.35, disp_y - 0.62, disp_z + 0.72), rot=(math.radians(90), 0, 0))

    rail_l_pts, rail_r_pts = [], []
    N_CHUTE = 48
    rail_sep = 0.19
    for i in range(N_CHUTE + 1):
        u = i / N_CHUTE
        p, tan = catmull_rom(CHUTE_PTS, u)
        side = Vector((-tan.y, tan.x, 0.0)).normalized()
        rail_l_pts.append(p + side * rail_sep - Vector((0, 0, MARBLE_R * 0.68)))
        rail_r_pts.append(p - side * rail_sep - Vector((0, 0, MARBLE_R * 0.68)))
    wk.add_tube_curve("ChuteRailL", rail_l_pts, radius=0.068, mat=m_birch)
    wk.add_tube_curve("ChuteRailR", rail_r_pts, radius=0.068, mat=m_birch)

    for i in range(0, N_CHUTE + 1, 6):
        u = i / N_CHUTE
        p, tan = catmull_rom(CHUTE_PTS, u)
        ang_z = math.atan2(tan.y, tan.x)
        tie_z = p.z - MARBLE_R * 0.68 - 0.055
        wk.add_rbox(f"ChuteTie_{i}", size=(0.14, rail_sep * 2.55, 0.07), bevel=0.015, loc=(p.x, p.y, tie_z), rot=(0, 0, ang_z), mat=m_brass)
        if i % 12 == 0 and i > 0:
            wk.add_cyl(f"ChutePost_{i}", radius=0.095, depth=tie_z, verts=16, bevel=0.015, loc=(p.x, p.y, tie_z * 0.5), mat=m_walnut)
            wk.add_cyl(f"ChuteFoot_{i}", radius=0.22, depth=0.14, verts=18, bevel=0.02, loc=(p.x, p.y, 0.07), mat=m_brass)

    # =========================================================================
    # STAGE 2: GROUNDED HANDCRAFTED DANISH MARIMBA / XYLOPHONE INSTRUMENT!
    # =========================================================================
    xylo_palette = [
        wk.hex_lin("#F27852"),
        wk.hex_lin("#F6B646"),
        wk.hex_lin("#4AC988"),
        wk.hex_lin("#4A92FF"),
        wk.hex_lin("#8C6EFF"),
    ]
    xylo_objs = []
    xylo_rings = []
    # Exact sloped walnut cradle rails seated RIGHT UNDER the 5 xylophone bars!
    # Line through (-2.25, 2.34) and (+1.35, 1.22): center = (-0.45, 1.78), slope = 17.28 deg!
    slope_rad = math.atan2(2.52 - 1.40, 1.35 - (-2.25))
    for py in (-0.52, 0.52):
        wk.add_rbox(f"XyloFrame_{py}", size=(4.55, 0.14, 0.18), bevel=0.03, loc=(-0.45, py, 1.74), rot=(0, slope_rad, 0), mat=m_walnut)
    # Sturdy tapered walnut A-frame legs with brass feet anchored to the floor!
    for px, top_z in ((-2.38, 2.32), (1.48, 1.12)):
        for py in (-0.52, 0.52):
            wk.add_cyl(f"XyloLeg_{px}_{py}", radius=0.08, depth=top_z, verts=16, bevel=0.015, loc=(px, py, top_z * 0.5), mat=m_walnut)
            wk.add_cyl(f"XyloFoot_{px}_{py}", radius=0.16, depth=0.10, verts=16, bevel=0.02, loc=(px, py, 0.05), mat=m_brass)
        wk.add_cyl(f"XyloCross_{px}", radius=0.055, depth=1.04, verts=12, loc=(px, 0.0, top_z * 0.42), rot=(math.pi * 0.5, 0, 0), mat=m_brass)

    for idx, (bx, bz, t_hit) in enumerate(XYLO_BARS):
        key_root = bpy.data.objects.new(f"XyloKey_{idx}", None)
        bpy.context.collection.objects.link(key_root)
        key_root.location = Vector((bx, 0.0, bz))
        m_key = wk.make_mat(f"MM_XyloKey_{idx}", xylo_palette[idx], rough=0.20, metal=0.45, coat=0.65, emit=xylo_palette[idx], emit_strength=0.10)
        bar_len = 1.54 - idx * 0.04
        wk.add_rbox(f"XyloPlate_{idx}", size=(0.58, bar_len, 0.11), bevel=0.028, loc=(0, 0, -0.055), mat=m_key, parent=key_root)
        # Brass mounting pins seated directly into the walnut cradle rails at py = ±0.52!
        for py in (-0.52, 0.52):
            wk.add_cyl(f"XyloPin_{idx}_{py}", radius=0.048, depth=0.20, verts=12, loc=(0, py, -0.05), mat=m_brass, parent=key_root)
        # Hanging acoustic brass resonator tubes suspended cleanly between the walnut rails!
        tube_h = 0.88 - idx * 0.09
        wk.add_cyl(f"XyloTube_{idx}", radius=0.14, depth=tube_h, verts=20, bevel=0.018, loc=(bx, 0.0, bz - 0.14 - tube_h * 0.5), mat=m_brass)
        wk.add_torus(f"XyloTubeLip_{idx}", major=0.145, minor=0.022, loc=(bx, 0.0, bz - 0.14 - tube_h), mat=m_brass)
        ring = wk.add_torus(f"XyloRing_{idx}", major=0.36, minor=0.028, loc=(bx, 0.0, bz + 0.03), mat=m_gold_emit if idx % 2 == 0 else m_blue_emit)
        ring.scale = Vector((0.001, 0.001, 0.001))
        xylo_objs.append((key_root, m_key, bx, bz, t_hit))
        xylo_rings.append((ring, bx, bz, t_hit))

    # =========================================================================
    # STAGE 3: WALNUT DOMINO BRIDGE + 8 CERAMIC DOMINOES + BRASS SEESAW CATAPULT!
    # =========================================================================
    wk.add_rbox("DomBridgeTop", size=(5.35, 1.42, 0.24), bevel=0.045, loc=(4.65, 0.0, DOMINO_Z - 0.12), mat=m_walnut)
    for px in (2.30, 6.95):
        wk.add_rbox(f"DomPier_{px}", size=(0.52, 1.18, DOMINO_Z - 0.24), bevel=0.04, loc=(px, 0.0, (DOMINO_Z - 0.24) * 0.5), mat=m_ivory)
    for py in (-0.64, 0.64):
        wk.add_rbox(f"DomRail_{py}", size=(5.15, 0.06, 0.08), bevel=0.015, loc=(4.65, py, DOMINO_Z + 0.04), mat=m_brass)

    dominoes = []
    dom_mats = (m_ivory, m_terracotta, m_ivory, m_sage, m_ivory, m_terracotta, m_ivory, m_brass)
    for i, dx in enumerate(DOMINO_XS):
        d_root = bpy.data.objects.new(f"Domino_{i}", None)
        bpy.context.collection.objects.link(d_root)
        d_root.location = Vector((dx, 0.0, DOMINO_Z))
        wk.add_rbox(f"DomBody_{i}", size=(0.12, 0.54, 0.88), bevel=0.022, loc=(0.0, 0.0, 0.44), mat=dom_mats[i], parent=d_root)
        wk.add_rbox(f"DomBand_{i}", size=(0.135, 0.40, 0.065), bevel=0.01, loc=(0.0, 0.0, 0.62), mat=m_brass if i < 7 else m_blue_emit, parent=d_root)
        dominoes.append((d_root, dx, DOMINO_T_HITS[i]))

    # Brass Seesaw Catapult cleanly spaced at SEESAW_X = 6.52!
    wk.add_cone("SeesawFulcrum", r1=0.22, r2=0.05, depth=0.34, verts=4, loc=(SEESAW_X, 0.0, DOMINO_Z + 0.17), rot=(0, 0, math.pi * 0.25), mat=m_brass)
    seesaw_pivot = bpy.data.objects.new("SeesawPivot", None)
    bpy.context.collection.objects.link(seesaw_pivot)
    seesaw_pivot.location = Vector((SEESAW_X, 0.0, DOMINO_Z + 0.34))
    wk.add_rbox("SeesawArm", size=(1.62, 0.44, 0.09), bevel=0.02, loc=(0, 0, 0), mat=m_birch, parent=seesaw_pivot)
    wk.add_rbox("SeesawPadL", size=(0.36, 0.48, 0.06), bevel=0.015, loc=(-0.64, 0, 0.06), mat=m_terracotta, parent=seesaw_pivot)
    wk.add_torus("SeesawCup", major=0.22, minor=0.042, loc=(0.64, 0, 0.08), mat=m_brass, parent=seesaw_pivot)

    # Clean Semi-Circular Upright Chime Arch over final gap (X = 8.18)!
    add_semi_arch("ChimeArch", x_pos=8.18, z_spring=2.35, radius=0.92, mat_post=m_brass, mat_arch=m_gold_emit)

    # =========================================================================
    # STAGE 4: OBSIDIAN & BRASS VERIFICATION PEDESTAL + HERO XIAOKE + FLOATING HALO!
    # =========================================================================
    wk.add_rbox("PedBase", size=(2.95, 2.55, PED_Z), bevel=0.06, loc=(PED_X, 0.0, PED_Z * 0.5), mat=m_obsidian)
    wk.add_rbox("PedTop", size=(2.75, 2.35, 0.10), bevel=0.025, loc=(PED_X, 0.0, PED_Z + 0.05), mat=m_birch)
    wk.add_rbox("PedRim", size=(3.02, 2.62, 0.08), bevel=0.02, loc=(PED_X, 0.0, PED_Z - 0.06), mat=m_brass)
    wk.add_img_plane("PedPlaque", TEX_DIR / "plaque_pedestal.png", w=2.55, h=0.72, strength=1.22, loc=(PED_X, -1.29, PED_Z * 0.46), rot=(math.radians(90), 0, 0))

    # Elevated Emerald Verification Halo floating cleanly ABOVE the pedestal top!
    verify_halo = wk.add_torus("VerifyHalo", major=1.12, minor=0.052, loc=(PED_X, 0.55, PED_Z + 1.56), rot=(math.radians(90), 0, 0), mat=m_mint_emit)
    verify_halo.scale = Vector((0.001, 0.001, 0.001))

    spark_mats = (m_gold_emit, m_blue_emit, m_mint_emit, m_coral_emit)
    sparks = [wk.add_rbox(f"Spark_{k}", size=(0.15, 0.15, 0.15), bevel=0.03, loc=(PED_X, 0, -10), mat=spark_mats[k % 4]) for k in range(16)]

    # =========================================================================
    # HERO KLEIN-BLUE MARBLES + TRAIL + VIBRANT CORAL XIAOKE
    # =========================================================================
    bpy.ops.mesh.primitive_uv_sphere_add(segments=36, ring_count=24, radius=MARBLE_R, location=CHUTE_PTS[0])
    marble = bpy.context.active_object
    marble.name = "HeroMarble"
    bpy.ops.object.shade_smooth()
    marble.data.materials.append(m_marble)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=36, ring_count=24, radius=MARBLE_R, location=(SEESAW_X + 0.64, 0.0, DOMINO_Z + 0.42))
    marble2 = bpy.context.active_object
    marble2.name = "LaunchMarble"
    bpy.ops.object.shade_smooth()
    marble2.data.materials.append(m_marble)

    trail = []
    for i in range(5):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.085, location=(0, 0, -10))
        tr = bpy.context.active_object
        tr.name = f"Trail_{i}"
        tr.data.materials.append(m_blue_emit if i % 2 == 0 else m_gold_emit)
        tr.scale = Vector((0.001, 0.001, 0.001))
        trail.append(tr)

    xiaoke = wk.build_xiaoke("Xiaoke", scale=0.94)
    m_xk = bpy.data.materials.get("Xiaoke_Coral")
    if m_xk and m_xk.use_nodes:
        bsdf = m_xk.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (*wk.hex_lin("#F27852"), 1.0)
            bsdf.inputs["Roughness"].default_value = 0.28
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = (*wk.hex_lin("#FF7D54"), 1.0)
                bsdf.inputs["Emission Strength"].default_value = 0.06

    cam, cd = wk.build_camera("MainCam", lens=38.0, fstop=4.0)

    anim_objs = [
        cam,
        marble,
        marble2,
        seesaw_pivot,
        verify_halo,
        xiaoke["root"],
        xiaoke["rig"],
        xiaoke["arm_l"],
        xiaoke["arm_r"],
        xiaoke["eye_l"],
        xiaoke["eye_r"],
        *xiaoke["legs"],
        *[x[0] for x in xylo_objs],
        *[r[0] for r in xylo_rings],
        *[d[0] for d in dominoes],
        *sparks,
        *trail,
    ]
    anim_mats = [x[1].node_tree.nodes["Principled BSDF"].inputs["Emission Strength"] for x in xylo_objs]

    return sc, {
        "cam": cam,
        "cd": cd,
        "marble": marble,
        "marble2": marble2,
        "seesaw_pivot": seesaw_pivot,
        "verify_halo": verify_halo,
        "xiaoke": xiaoke,
        "xylo_objs": xylo_objs,
        "xylo_rings": xylo_rings,
        "dominoes": dominoes,
        "sparks": sparks,
        "trail": trail,
        "anim_objs": anim_objs,
        "anim_mats": anim_mats,
    }


def eval_marble1_pos(t: float) -> Vector:
    if t < 0.26:
        u = wk.seg(t, 0.0, 0.26)
        p0 = CHUTE_PTS[0]
        return Vector((p0.x, p0.y, p0.z + 0.65 * (1.0 - u * u)))
    elif t < 2.68:
        u = wk.seg(t, 0.26, 2.68)
        u_acc = 0.72 * u + 0.28 * (u * u)
        p, _ = catmull_rom(CHUTE_PTS, u_acc)
        return p
    elif t < 5.38:
        nodes = [
            (2.68, CHUTE_PTS[-1].x, CHUTE_PTS[-1].z, 0.22),
            (2.95, XYLO_BARS[0][0], XYLO_BARS[0][1] + MARBLE_R, 0.68),
            (3.45, XYLO_BARS[1][0], XYLO_BARS[1][1] + MARBLE_R, 0.68),
            (3.95, XYLO_BARS[2][0], XYLO_BARS[2][1] + MARBLE_R, 0.68),
            (4.45, XYLO_BARS[3][0], XYLO_BARS[3][1] + MARBLE_R, 0.68),
            (4.95, XYLO_BARS[4][0], XYLO_BARS[4][1] + MARBLE_R, 0.62),
            (5.38, 2.20, DOMINO_Z + MARBLE_R, 0.0),
        ]
        for i in range(len(nodes) - 1):
            t0, x0, z0, h_arc = nodes[i]
            t1, x1, z1, _ = nodes[i + 1]
            if t <= t1:
                u = wk.seg(t, t0, t1)
                x = wk.lerp(x0, x1, u)
                z = wk.lerp(z0, z1, u) + 4.0 * u * (1.0 - u) * h_arc
                return Vector((x, 0.0, z))
    u = wk.eout(wk.seg(t, 5.38, 5.95))
    return Vector((wk.lerp(2.20, 2.52, u), 0.0, DOMINO_Z + MARBLE_R))


def seesaw_angle(t: float) -> float:
    if t < SEESAW_T - 0.08:
        return math.radians(13.0)
    elif t < SEESAW_T + 0.10:
        u = wk.eout(wk.seg(t, SEESAW_T - 0.08, SEESAW_T + 0.06))
        return wk.lerp(math.radians(13.0), math.radians(-17.0), u)
    dt = t - (SEESAW_T + 0.10)
    return math.radians(-14.5) + math.radians(3.5) * math.cos(dt * 18.0) * math.exp(-dt * 7.0)


def eval_marble2_pos(t: float, xk_catch_z: float) -> Vector:
    # Exact cup world position before launch (seated snugly inside the brass cup!)
    ang = seesaw_angle(t)
    cup_x = SEESAW_X + math.cos(ang) * 0.64 + math.sin(ang) * 0.24
    cup_z = DOMINO_Z + 0.34 - math.sin(ang) * 0.64 + math.cos(ang) * 0.24
    if t < SEESAW_T:
        return Vector((cup_x, 0.0, cup_z))
    elif t < CATCH_T:
        ang0 = seesaw_angle(SEESAW_T)
        x0 = SEESAW_X + math.cos(ang0) * 0.64 + math.sin(ang0) * 0.24
        z0 = DOMINO_Z + 0.34 - math.sin(ang0) * 0.64 + math.cos(ang0) * 0.24
        u = wk.seg(t, SEESAW_T, CATCH_T)
        uw = u - 0.22 * math.sin(math.tau * u) / math.tau
        x = wk.lerp(x0, PED_X, u)
        z = wk.lerp(z0, PED_Z + 1.02, u) + 4.0 * uw * (1.0 - uw) * 1.95
        return Vector((x, 0.0, z))
    else:
        dt = t - CATCH_T
        lift = wk.eout(wk.seg(dt, 0.16, 0.56))
        return Vector((PED_X, -0.08 * (1.0 - lift), PED_Z + 0.10 + xk_catch_z + wk.lerp(0.88, 1.38, lift)))


def apply_t(t: float, o: dict):
    cam, cd = o["cam"], o["cd"]
    X = o["xiaoke"]

    p1 = eval_marble1_pos(t)
    o["marble"].location = p1
    o["marble"].rotation_euler = Euler((0.0, t * 8.5, 0.0), "XYZ")

    for key_root, m_key, bx, bz, t_hit in o["xylo_objs"]:
        dt = t - t_hit
        if 0.0 <= dt < 0.48:
            dip = -0.13 * math.sin(min(1.0, dt / 0.16) * math.pi) * math.exp(-dt * 6.5)
            key_root.location = Vector((bx, 0.0, bz + dip))
            glow = 0.10 + 3.4 * math.exp(-dt * 9.0)
        else:
            key_root.location = Vector((bx, 0.0, bz))
            glow = 0.10
        bsdf = m_key.node_tree.nodes.get("Principled BSDF")
        if bsdf and "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = glow

    for ring, bx, bz, t_hit in o["xylo_rings"]:
        dt = t - t_hit
        if 0.0 <= dt < 0.42:
            u = dt / 0.42
            sr = 0.65 + 1.85 * wk.eout(u)
            ring.scale = Vector((sr, sr, max(0.001, 1.0 - u)))
            ring.location = Vector((bx, 0.0, bz + 0.04 + u * 0.25))
        else:
            ring.scale = Vector((0.001, 0.001, 0.001))

    # Physically-timed zero-clipping domino wave (64° resting stack, 72° final strike onto seesaw pad!)
    for idx, (d_root, dx, t_h) in enumerate(o["dominoes"]):
        dt = t - t_h
        if dt <= 0.0:
            ang = 0.0
        else:
            target_ang = math.radians(64.0 if idx < 7 else 72.0)
            u = wk.clamp(dt / 0.26)
            ang = target_ang * (u * u * (2.0 - u))
        d_root.rotation_euler = Euler((0.0, ang, 0.0), "XYZ")

    o["seesaw_pivot"].rotation_euler = Euler((0.0, seesaw_angle(t), 0.0), "XYZ")

    # Hero Xiaoke Anticipation -> Elastic Catch Squash -> Celebratory Overhead Trophy Lift!
    xk_z = 0.0
    sq, pitch, tilt = 1.0, 0.0, 0.0
    yaw = math.radians(-58.0)
    arm_l, arm_r, blink = 0.35, 0.35, 0.0
    if t < CATCH_T - 0.30:
        bob = abs(math.sin(t * 4.5))
        xk_z = bob * 0.05
        sq = 0.96 + bob * 0.06
        arm_l = arm_r = 0.45 + 0.15 * bob
    elif t < CATCH_T:
        u = wk.eio(wk.seg(t, CATCH_T - 0.30, CATCH_T))
        yaw = wk.lerp(math.radians(-58.0), math.radians(-16.0), u)
        sq = wk.lerp(1.0, 1.12, u)
        pitch = -0.14 * u
        arm_l = arm_r = wk.lerp(0.50, 1.08, u)
    else:
        dt = t - CATCH_T
        yaw = wk.lerp(math.radians(-16.0), 0.0, wk.eout(wk.seg(dt, 0.0, 0.35)))
        if dt < 0.32:
            imp = math.sin(min(1.0, dt / 0.055) * math.pi * 0.5)
            sq = 1.0 - 0.34 * imp * math.cos(max(0.0, dt - 0.055) * 20.0) * math.exp(-max(0.0, dt - 0.055) * 8.0)
            arm_l = arm_r = 1.05
        elif dt < 1.15:
            hu = wk.seg(dt, 0.32, 0.96)
            h = 4.0 * hu * (1.0 - hu)
            xk_z = h * 0.48
            sq = 0.92 + 0.24 * abs(1.0 - 2.0 * hu)
            tilt = 0.09 * math.sin(hu * math.tau)
            arm_l = arm_r = 1.18
        else:
            sd = dt - 1.15
            sq = 1.0 - 0.22 * math.cos(sd * 18.0) * math.exp(-sd * 8.0)
            tilt = 0.05 * math.sin(sd * 5.0)
            arm_l = arm_r = 1.12 + 0.08 * math.sin(sd * 8.0)
            blink = 1.0 if ((9.78 < t < 9.88) or (10.18 < t < 10.28)) else 0.0

    wk.pose_xiaoke(
        X,
        loc=(PED_X, 0.0, PED_Z + 0.10 + xk_z),
        yaw=yaw,
        squash=max(0.60, sq),
        tilt=tilt,
        pitch=pitch,
        arm_l_lift=arm_l,
        arm_r_lift=arm_r,
        run_phase=0.0,
        blink=blink,
        scale=0.94,
    )

    p2 = eval_marble2_pos(t, xk_z)
    o["marble2"].location = p2
    o["marble2"].rotation_euler = Euler((0.0, t * 7.5, t * 2.0), "XYZ")

    for i, tr in enumerate(o["trail"]):
        t_lag = max(0.0, t - (i + 1) * 0.045)
        if 0.30 <= t < 5.45:
            tp = eval_marble1_pos(t_lag)
            tr.location = tp + Vector((0, math.sin(t * 9 + i) * 0.06, math.cos(t * 8 + i) * 0.06))
            ss = max(0.001, (1.0 - i / 5.5) * 0.85)
            tr.scale = Vector((ss, ss, ss))
        elif SEESAW_T <= t < CATCH_T:
            tp = eval_marble2_pos(t_lag, 0.0)
            tr.location = tp + Vector((0, math.sin(t * 10 + i) * 0.08, math.cos(t * 9 + i) * 0.08))
            ss = max(0.001, (1.0 - i / 5.5) * 1.05)
            tr.scale = Vector((ss, ss, ss))
        else:
            tr.scale = Vector((0.001, 0.001, 0.001))

    if t >= CATCH_T:
        u_h = wk.eout(wk.seg(t, CATCH_T, CATCH_T + 0.55))
        s_h = 0.001 + 1.02 * u_h
        o["verify_halo"].scale = Vector((s_h, s_h, s_h))
        o["verify_halo"].rotation_euler = Euler((math.radians(90), 0.0, (t - CATCH_T) * 0.6), "XYZ")
        for k, sp in enumerate(o["sparks"]):
            u_s = wk.seg(t, CATCH_T, 10.67)
            ang = k * (math.tau / 16.0) + 0.2
            rad = 0.45 + (1.45 + (k % 4) * 0.42) * wk.eout(u_s)
            z_arc = (1.1 + (k % 3) * 0.42) * math.sin(min(1.0, u_s * 1.2) * math.pi * 0.85)
            sp.location = Vector((PED_X + math.cos(ang) * rad, math.sin(ang) * rad * 0.45, PED_Z + 1.25 + z_arc))
            sp.rotation_euler = Euler((u_s * 10 + k, u_s * 8, k), "XYZ")
            sc_s = max(0.001, 1.0 - max(0.0, (u_s - 0.72) / 0.28))
            sp.scale = Vector((sc_s, sc_s, sc_s))
    else:
        o["verify_halo"].scale = Vector((0.001, 0.001, 0.001))
        for sp in o["sparks"]:
            sp.scale = Vector((0.001, 0.001, 0.001))

    # =========================================================================
    # 4 CINEMATIC STUDIO CAMERAS
    # =========================================================================
    if t < 2.70:
        # Beat 1: Wider tracking macro showing FULL brass dispenser + RENDERMARK 32-BIT DROP badge + birch dual-rail chute!
        u = wk.eio(wk.seg(t, 0.0, 2.70))
        c_loc = Vector((wk.lerp(-8.2, -3.2, u), wk.lerp(-9.4, -7.2, u), wk.lerp(6.4, 4.9, u)))
        c_tgt = Vector((wk.lerp(-7.1, -4.6, u), 0.0, wk.lerp(5.0, 3.4, u)))
        wk.set_cam(cam, cd, c_loc, c_tgt, lens=34.0, fstop=4.5)
    elif t < 5.35:
        # Beat 2: Grounded Danish marimba 3/4 shot!
        u = wk.eio(wk.seg(t, 2.70, 5.35))
        c_loc = Vector((wk.lerp(-2.6, 1.4, u), -6.8, wk.lerp(3.55, 2.85, u)))
        c_tgt = Vector((wk.lerp(-1.2, 0.4, u), 0.0, wk.lerp(2.05, 1.45, u)))
        wk.set_cam(cam, cd, c_loc, c_tgt, lens=37.0, fstop=4.5)
    elif t < 7.80:
        # Beat 3: Clean domino cascade -> brass seesaw launch -> semi-circular golden chime arch!
        u = wk.eio(wk.seg(t, 5.35, 7.80))
        c_loc = Vector((wk.lerp(2.6, 6.6, u), wk.lerp(-6.8, -7.6, u), wk.lerp(3.05, 3.55, u)))
        c_tgt = Vector((wk.lerp(4.6, 7.2, u), 0.0, wk.lerp(1.45, 2.05, u)))
        wk.set_cam(cam, cd, c_loc, c_tgt, lens=35.0, fstop=4.5)
    else:
        # Beat 4: FULL hero museum framing — complete pedestal + 32/32 LOCKED plaque + Xiaoke hoisting glowing marble + floating halo!
        u = wk.eout(wk.seg(t, 7.80, 9.60))
        c_loc = Vector((wk.lerp(8.4, PED_X + 0.15, u), wk.lerp(-8.4, -7.4, u), wk.lerp(2.45, 2.05, u)))
        c_tgt = Vector((PED_X, 0.0, PED_Z + 0.62))
        wk.set_cam(cam, cd, c_loc, c_tgt, lens=36.0, fstop=4.5)


def main():
    args = parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rw, rh = (int(x) for x in args.res.lower().split("x"))
    sc, objs = build_world(samples=args.samples, motion_blur=True)
    sc.render.resolution_x = rw
    sc.render.resolution_y = rh

    if args.schedule:
        sched = json.loads(Path(args.schedule).read_text(encoding="utf-8"))
        ts_ms = sched["timestamps_wm_ms"]
    else:
        ts_ms = [f * 1000.0 / 30.0 for f in range(320)]

    sc.frame_start = 1
    sc.frame_end = len(ts_ms)
    for f, t_ms in enumerate(ts_ms):
        apply_t(t_ms / 1000.0, objs)
        tk.keyframe_state(objs["anim_objs"], objs["anim_mats"], frame=f + 1)

    for cut_t in (2.70, 5.35, 7.80):
        fc = int(math.ceil(cut_t * 30.0 - 1e-6)) + 1
        apply_t((fc - 2) / 30.0, objs)
        tk.keyframe_state(objs["anim_objs"], objs["anim_mats"], frame=fc - 0.55)
        apply_t((fc - 1) / 30.0, objs)
        tk.keyframe_state(objs["anim_objs"], objs["anim_mats"], frame=fc - 0.45)

    tk.linearize_all_fcurves()

    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.compression = 1

    if args.check:
        for name, f_idx in CHECK_FRAMES:
            sc.frame_set(f_idx + 1)
            sc.render.filepath = str(out_dir / f"{name}.png")
            bpy.ops.render.render(write_still=True)
            print("SAVED CHECK:", sc.render.filepath)
    elif args.render:
        total = len(ts_ms)
        for f in range(total):
            sc.frame_set(f + 1)
            sc.render.filepath = str(out_dir / f"frame_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
            if (f + 1) % 40 == 0 or f == total - 1:
                print(f"[MARBLE-3D] rendered {f + 1}/{total}", flush=True)


if __name__ == "__main__":
    main()
