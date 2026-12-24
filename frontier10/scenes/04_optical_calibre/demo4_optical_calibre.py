"""Demo 4 (Luxury Industrial Macro World!): 《Optical Calibre 32》
Apple / Swiss Haute Horlogerie Macro Exploded-View Assembly in Blender EEVEE!
Duration: 10.67 s = 320 frames @ 30 fps (exact RenderMark 2P window, 120 BPM!)

Zero overlap with Demo 1 (dark tablets), Demo 2 (azure sky run), OR Demo 3 (warm Scandinavian marble machine):
  - Pitch-obsidian luxury watchmaker studio (#05070C) with sweeping brushed-titanium specular rim lights,
    true bmesh-toothed meshing brass & steel gear train, crimson ruby jewel bearings in gold chatons,
    breathing Klein-blue Archimedean spiral hairspring, transparent-aperture Swiss skeleton chapter ring,
    luminous chronometer hands, and sapphire crystal bezel assembly!
  - 4 Luxury Macro Beats:
      Beat 1 (0.00-2.70s): Dramatic 3/4 low-angle exploded floating view — all 6 horological tiers hovering
                           in space with meshing brass gears & pulsing Klein-blue balance spiral!
      Beat 2 (2.70-5.35s): Intimate macro sweep across the meshing gear teeth, ruby jewel bearings & glowing
                           hairspring as the gear train smoothly descends into the CNC titanium mainplate!
      Beat 3 (5.35-7.95s): Precision top-3/4 magnetic lock-in — skeleton chapter ring, luminous sweep hands,
                           and chamfered titanium bezel glide down sequentially with cobalt/emerald lock pulses!
      Beat 4 (7.95-10.67s): Hero showcase — completed Calibre 32 timepiece tilts proudly under sweeping studio
                           highlights as the sapphire crystal flashes and the emerald verification arc locks!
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

import bmesh
import bpy
from mathutils import Euler, Vector
import world_kit as wk
import tablet_world_kit as tk

CHECK_FRAMES = [
    ("cal_s1", 40),   # t=1.33s: Beat 1 — dramatic 3/4 exploded floating horological stack!
    ("cal_s2", 120),  # t=4.00s: Beat 2 — intimate macro close-up of meshing brass gear teeth, rubies & glowing hairspring!
    ("cal_s3", 198),  # t=6.60s: Beat 3 — precision magnetic lock-in of Swiss chapter ring, hands & titanium bezel!
    ("cal_s4", 284),  # t=9.47s: Beat 4 — hero tilted luxury Calibre 32 chronometer + glowing verification ring!
]


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", type=str, default=str(PREVIEW_DIR))
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--res", type=str, default="1920x1080")
    ap.add_argument("--schedule", type=str, default="")
    return ap.parse_args(argv)


def add_spur_gear(name: str, teeth=24, pitch_r=1.0, thickness=0.14, hole_r=0.22, spokes=5, mat_gear=None, mat_hub=None, parent=None, loc=(0, 0, 0)):
    """Build a genuine CNC-machined 3D toothed horological spur gear with spokes & beveled hub!"""
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    root.location = Vector(loc)
    if parent:
        root.parent = parent

    addendum = (pitch_r * math.tau / teeth) * 0.28
    dedendum = addendum * 1.15
    r_out = pitch_r + addendum
    r_in = max(0.15, pitch_r - dedendum)
    r_rim = max(hole_r + 0.08, r_in - 0.14)

    # Outer toothed ring mesh built via bmesh
    bm = bmesh.new()
    n_seg = teeth * 4
    top_out, bot_out = [], []
    top_in, bot_in = [], []
    hz = thickness * 0.5
    for i in range(n_seg):
        ang = math.tau * i / n_seg
        ph = i % 4
        r = r_out if ph in (1, 2) else r_in
        # Slight trapezoidal tooth taper
        if ph == 1:
            ang += (math.tau / n_seg) * 0.14
        elif ph == 2:
            ang -= (math.tau / n_seg) * 0.14
        cx, cy = math.cos(ang), math.sin(ang)
        top_out.append(bm.verts.new((cx * r, cy * r, hz)))
        bot_out.append(bm.verts.new((cx * r, cy * r, -hz)))
        top_in.append(bm.verts.new((cx * r_rim, cy * r_rim, hz)))
        bot_in.append(bm.verts.new((cx * r_rim, cy * r_rim, -hz)))

    for i in range(n_seg):
        j = (i + 1) % n_seg
        bm.faces.new((top_in[i], top_out[i], top_out[j], top_in[j]))
        bm.faces.new((bot_out[i], bot_in[i], bot_in[j], bot_out[j]))
        bm.faces.new((bot_out[i], bot_out[j], top_out[j], top_out[i]))
        bm.faces.new((top_in[i], top_in[j], bot_in[j], bot_in[i]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(f"{name}_Rim", me)
    bpy.context.collection.objects.link(obj)
    obj.parent = root
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = 0.012
    mod.segments = 2
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier="Bevel")
    if mat_gear:
        obj.data.materials.append(mat_gear)

    # Machined spokes connecting hub to toothed rim!
    spoke_len = max(0.05, r_rim - hole_r + 0.06)
    for si in range(spokes):
        ang = math.tau * si / spokes
        mx = math.cos(ang) * (hole_r + spoke_len * 0.5 - 0.02)
        my = math.sin(ang) * (hole_r + spoke_len * 0.5 - 0.02)
        wk.add_rbox(
            f"{name}_Spoke{si}",
            size=(spoke_len, 0.085, thickness * 0.72),
            bevel=0.012,
            loc=(mx, my, 0.0),
            rot=(0.0, 0.0, ang),
            mat=mat_gear,
            parent=root,
        )

    # Central jewel chaton & steel pinion hub!
    wk.add_cyl(f"{name}_Hub", radius=hole_r + 0.06, depth=thickness * 1.35, verts=24, bevel=0.015, loc=(0, 0, 0), mat=mat_hub or mat_gear, parent=root)
    return root


def add_hairspring(name: str, turns=4.5, r0=0.16, r1=0.72, radius=0.016, mat=None, parent=None, loc=(0, 0, 0)):
    """Genuine glowing Klein-blue Archimedean watchmaker balance hairspring spiral!"""
    pts = []
    n = 140
    for i in range(n + 1):
        u = i / n
        ang = u * turns * math.tau
        r = wk.lerp(r0, r1, u)
        pts.append((math.cos(ang) * r, math.sin(ang) * r, 0.0))
    sp = wk.add_tube_curve(name, pts, radius=radius, mat=mat, parent=parent)
    sp.location = Vector(loc)
    return sp


def add_hollow_ring(name: str, r_outer: float, r_inner: float, height: float, verts=64, mat=None, parent=None, loc=(0, 0, 0)):
    """Crisp chamfered metallic watch bezel / case ring built cleanly with bmesh."""
    bm = bmesh.new()
    hz = height * 0.5
    to, bo, ti, bi = [], [], [], []
    for i in range(verts):
        ang = math.tau * i / verts
        cx, cy = math.cos(ang), math.sin(ang)
        to.append(bm.verts.new((cx * r_outer, cy * r_outer, hz)))
        bo.append(bm.verts.new((cx * r_outer, cy * r_outer, -hz)))
        ti.append(bm.verts.new((cx * r_inner, cy * r_inner, hz)))
        bi.append(bm.verts.new((cx * r_inner, cy * r_inner, -hz)))
    for i in range(verts):
        j = (i + 1) % verts
        bm.faces.new((ti[i], to[i], to[j], ti[j]))
        bm.faces.new((bo[i], bi[i], bi[j], bo[j]))
        bm.faces.new((bo[i], bo[j], to[j], to[i]))
        bm.faces.new((ti[i], ti[j], bi[j], bi[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(loc)
    if parent:
        obj.parent = parent
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new("Bevel", "BEVEL")
    mod.width = min(0.035, (r_outer - r_inner) * 0.16)
    mod.segments = 3
    bpy.ops.object.modifier_apply(modifier="Bevel")
    bpy.ops.object.shade_smooth()
    if mat:
        obj.data.materials.append(mat)
    return obj


def setup_luxury_studio(sc):
    """Pitch-obsidian watchmaker photography studio with crisp sweeping rim & overhead strip lights!"""
    world = bpy.data.worlds.new("CalibreWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*wk.hex_lin("#060912"), 1.0)
    bg.inputs["Strength"].default_value = 0.55
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Sweeping photographic strip softboxes (creates gorgeous metallic highlights on titanium & brass!)
    wk.add_area_light("StripKey", (-6.5, -7.5, 9.5), (0, 0, 0.5), energy=2200, color=wk.hex_lin("#FFF7EC"), size=8.0, size_y=1.6, glossy=True)
    wk.add_area_light("StripRimBlue", (7.5, 6.8, 7.2), (0, 0, 0.5), energy=1900, color=wk.hex_lin("#6EA8FF"), size=9.0, size_y=1.8, glossy=True)
    wk.add_area_light("WarmFill", (6.0, -7.0, 3.8), (0, 0, 0.5), energy=850, color=wk.hex_lin("#FFD9A8"), size=6.0, glossy=False)
    wk.add_area_light("UnderGlow", (0.0, 0.0, -4.5), (0, 0, 0.5), energy=520, color=wk.hex_lin("#2D6AFF"), size=7.0, glossy=False)


def build_world(samples=24, motion_blur=True):
    sc = wk.reset_scene()
    wk.setup_eevee(
        sc,
        res=(1920, 1080),
        samples=samples,
        motion_blur=motion_blur,
        bg_color=(0.012, 0.016, 0.028, 1.0),
        bg_strength=0.45,
        exposure=0.10,
        bloom=True,
        bloom_threshold=1.50,
        bloom_mix=-0.80,
    )
    sc.render.motion_blur_shutter = 0.42
    setup_luxury_studio(sc)

    # Haute Horlogerie PBR Materials
    m_titanium = wk.make_mat("CAL_Titanium", wk.hex_lin("#B8C2D2"), rough=0.22, metal=0.92, coat=0.25)
    m_gunmetal = wk.make_mat("CAL_Gunmetal", wk.hex_lin("#283042"), rough=0.28, metal=0.88, coat=0.20)
    m_brass = wk.make_mat("CAL_Brass", wk.hex_lin("#E8B962"), rough=0.18, metal=0.96, coat=0.30)
    m_rosegold = wk.make_mat("CAL_RoseGold", wk.hex_lin("#E49B72"), rough=0.19, metal=0.95, coat=0.28)
    m_steel = wk.make_mat("CAL_Steel", wk.hex_lin("#DCE3EE"), rough=0.14, metal=0.96, coat=0.35)
    m_ruby = wk.make_mat("CAL_Ruby", wk.hex_lin("#D81E4C"), rough=0.06, metal=0.05, coat=1.0, emit=wk.hex_lin("#FF285C"), emit_strength=1.4)
    m_obsidian_floor = wk.make_mat("CAL_Floor", wk.hex_lin("#0A0D16"), rough=0.24, metal=0.20, coat=0.65)
    m_sapphire = wk.make_glass_mat("CAL_Sapphire", color=wk.hex_lin("#B8D4FF"), rough=0.02, alpha=0.055)

    m_klein_emit = wk.make_mat("CAL_KleinEmit", wk.hex_lin("#286EFF"), rough=0.10, emit=wk.hex_lin("#3880FF"), emit_strength=5.2)
    m_mint_emit = wk.make_mat("CAL_MintEmit", wk.hex_lin("#26E098"), rough=0.10, emit=wk.hex_lin("#32F0A6"), emit_strength=4.6)
    m_lume = wk.make_mat("CAL_Lume", wk.hex_lin("#E6F5FF"), rough=0.10, emit=wk.hex_lin("#86C8FF"), emit_strength=2.8)

    # Dark Reflective Watchmaker Studio Stage Floor (with subtle recessed calibration ring)
    wk.add_cyl("StudioPed", radius=16.0, depth=0.3, verts=64, bevel=0.02, loc=(0, 0, -2.55), mat=m_obsidian_floor)
    wk.add_torus("StageHalo", major=4.65, minor=0.018, loc=(0, 0, -2.38), mat=m_klein_emit)

    # Master Watch Assembly Root (tilts gracefully in Beat 4!)
    watch_root = bpy.data.objects.new("WatchMaster", None)
    bpy.context.collection.objects.link(watch_root)
    watch_root.location = Vector((0.0, 0.0, 0.35))

    # =========================================================================
    # LAYER 0: BRUSHED TITANIUM CASEBACK + FLUTED LUGS & WINDING CROWN
    # =========================================================================
    layer_case = bpy.data.objects.new("Layer0_Case", None)
    bpy.context.collection.objects.link(layer_case)
    layer_case.parent = watch_root
    add_hollow_ring("CaseBarrel", r_outer=3.18, r_inner=2.76, height=0.62, verts=72, mat=m_titanium, parent=layer_case, loc=(0, 0, 0.0))
    wk.add_cyl("CaseBackPlate", radius=2.86, depth=0.14, verts=64, bevel=0.03, loc=(0, 0, -0.26), mat=m_gunmetal, parent=layer_case)
    # Sculpted titanium watch lugs (4 corners) + knurled brass-accented crown at 3 o'clock!
    for sx in (-1.35, 1.35):
        for sy in (-3.28, 3.28):
            wk.add_rbox(f"Lug_{sx}_{sy}", size=(0.56, 0.92, 0.42), bevel=0.06, loc=(sx, sy, -0.05), rot=(0, 0, 0.14 * (-1 if sx * sy > 0 else 1)), mat=m_titanium, parent=layer_case)
    crown = wk.add_cyl("Crown", radius=0.34, depth=0.36, verts=20, bevel=0.03, loc=(3.34, 0, 0.0), rot=(0, math.pi * 0.5, 0), mat=m_titanium, parent=layer_case)
    wk.add_torus("CrownAccent", major=0.345, minor=0.032, loc=(3.36, 0, 0.0), rot=(0, math.pi * 0.5, 0), mat=m_klein_emit, parent=layer_case)

    # =========================================================================
    # LAYER 1: CNC GUNMETAL MAINPLATE + CRIMSON RUBY JEWELS IN GOLD CHATONS
    # =========================================================================
    layer_plate = bpy.data.objects.new("Layer1_Mainplate", None)
    bpy.context.collection.objects.link(layer_plate)
    layer_plate.parent = watch_root
    wk.add_cyl("MainplateDisc", radius=2.72, depth=0.18, verts=64, bevel=0.03, loc=(0, 0, 0.0), mat=m_gunmetal, parent=layer_plate)
    add_hollow_ring("PlateRim", r_outer=2.74, r_inner=2.52, height=0.22, verts=64, mat=m_brass, parent=layer_plate, loc=(0, 0, 0.03))
    # 6 blued-steel / brass case screws around the mainplate perimeter
    for k in range(6):
        ang = math.tau * k / 6.0 + 0.25
        wk.add_cyl(f"Screw_{k}", radius=0.11, depth=0.24, verts=16, bevel=0.015, loc=(math.cos(ang) * 2.34, math.sin(ang) * 2.34, 0.04), mat=m_steel, parent=layer_plate)

    # =========================================================================
    # LAYER 2: MESHING 3D BRASS & STEEL GEAR TRAIN + RUBY JEWELS!
    # Exact center-to-center pitch spacing so gear teeth physically interlock!
    # =========================================================================
    layer_gears = bpy.data.objects.new("Layer2_GearTrain", None)
    bpy.context.collection.objects.link(layer_gears)
    layer_gears.parent = watch_root

    # Gear 1 (Center Wheel): 24T, pitch_r = 0.76 at (0, 0) — all 4 gears fit cleanly inside r < 2.48!
    g1 = add_spur_gear("Gear_Center", teeth=24, pitch_r=0.76, thickness=0.14, hole_r=0.18, spokes=5, mat_gear=m_brass, mat_hub=m_steel, parent=layer_gears, loc=(0.0, 0.0, 0.0))
    # Gear 2 (Barrel Wheel): 28T, pitch_r = 0.887, distance = 1.647 at 136 deg (outer r = 2.53? -> at 0.86, dist=1.62 -> max=2.48!)
    ang2 = math.radians(136.0)
    p2 = (math.cos(ang2) * 1.62, math.sin(ang2) * 1.62)
    g2 = add_spur_gear("Gear_Barrel", teeth=28, pitch_r=0.86, thickness=0.16, hole_r=0.20, spokes=6, mat_gear=m_rosegold, mat_hub=m_steel, parent=layer_gears, loc=(p2[0], p2[1], 0.0))
    # Gear 3 (Third Wheel): 18T, pitch_r = 0.57, distance = 1.33 at 28 deg (outer r = 1.90!)
    ang3 = math.radians(28.0)
    p3 = (math.cos(ang3) * 1.33, math.sin(ang3) * 1.33)
    g3 = add_spur_gear("Gear_Third", teeth=18, pitch_r=0.57, thickness=0.13, hole_r=0.15, spokes=4, mat_gear=m_steel, mat_hub=m_brass, parent=layer_gears, loc=(p3[0], p3[1], 0.0))
    # Gear 4 (Escape Wheel): 16T, pitch_r = 0.51, meshing cleanly with Gear 3 at -88 deg (sits tucked inside r = 1.92!)
    ang4 = math.radians(-88.0)
    p4 = (p3[0] + math.cos(ang4) * 1.08, p3[1] + math.sin(ang4) * 1.08)
    g4 = add_spur_gear("Gear_Escape", teeth=16, pitch_r=0.51, thickness=0.12, hole_r=0.13, spokes=4, mat_gear=m_brass, mat_hub=m_steel, parent=layer_gears, loc=(p4[0], p4[1], 0.0))

    # Glowing Crimson Ruby Jewel Bearings seated in Gold Chatons at each gear pivot!
    for idx, (jx, jy) in enumerate(((0.0, 0.0), p2, p3, p4)):
        wk.add_torus(f"Chaton_{idx}", major=0.15, minor=0.032, loc=(jx, jy, 0.09), mat=m_brass, parent=layer_gears)
        wk.add_cyl(f"Ruby_{idx}", radius=0.12, depth=0.12, verts=20, bevel=0.025, loc=(jx, jy, 0.10), mat=m_ruby, parent=layer_gears)

    # =========================================================================
    # LAYER 3: GLOWING KLEIN-BLUE BALANCE WHEEL, HAIRSPRING & SKELETON BRIDGE!
    # =========================================================================
    layer_balance = bpy.data.objects.new("Layer3_Balance", None)
    bpy.context.collection.objects.link(layer_balance)
    layer_balance.parent = watch_root
    bal_pos = (-0.95, -1.18, 0.0)
    # Sculpted curved titanium balance bridge spanning cleanly across the lower aperture!
    wk.add_rbox("BalanceBridge", size=(2.65, 0.34, 0.14), bevel=0.035, loc=(bal_pos[0] + 0.35, bal_pos[1] - 0.12, 0.16), rot=(0, 0, math.radians(-16)), mat=m_titanium, parent=layer_balance)
    wk.add_cyl("BalanceRuby", radius=0.14, depth=0.16, verts=20, bevel=0.03, loc=(bal_pos[0], bal_pos[1], 0.22), mat=m_ruby, parent=layer_balance)
    wk.add_torus("BalanceChaton", major=0.17, minor=0.035, loc=(bal_pos[0], bal_pos[1], 0.22), mat=m_brass, parent=layer_balance)

    balance_wheel = bpy.data.objects.new("BalanceWheel", None)
    bpy.context.collection.objects.link(balance_wheel)
    balance_wheel.parent = layer_balance
    balance_wheel.location = Vector(bal_pos)
    add_hollow_ring("BalRim", r_outer=0.98, r_inner=0.84, height=0.12, verts=48, mat=m_rosegold, parent=balance_wheel)
    for si in range(3):
        ang = math.tau * si / 3.0
        wk.add_rbox(f"BalSpoke_{si}", size=(1.68, 0.065, 0.07), bevel=0.01, loc=(0, 0, 0), rot=(0, 0, ang), mat=m_rosegold, parent=balance_wheel)
    # 12 micro timing screws around the balance wheel rim!
    for ti in range(12):
        ang = math.tau * ti / 12.0
        wk.add_cyl(f"BalWt_{ti}", radius=0.045, depth=0.09, verts=10, loc=(math.cos(ang) * 1.01, math.sin(ang) * 1.01, 0.0), rot=(0, math.pi * 0.5, ang), mat=m_brass, parent=balance_wheel)

    hairspring = add_hairspring("KleinHairspring", turns=4.5, r0=0.16, r1=0.72, radius=0.022, mat=m_klein_emit, parent=layer_balance, loc=(bal_pos[0], bal_pos[1], 0.06))

    # =========================================================================
    # LAYER 4: SWISS SKELETON CHAPTER RING + LUMINOUS SWEEP CHRONOMETER HANDS!
    # =========================================================================
    layer_dial = bpy.data.objects.new("Layer4_DialHands", None)
    bpy.context.collection.objects.link(layer_dial)
    layer_dial.parent = watch_root
    # Transparent-aperture Swiss chapter ring PNG plane!
    wk.add_img_plane("SwissChapterRing", TEX_DIR / "dial_chapter_ring.png", w=5.60, h=5.60, strength=1.22, alpha=0.99, loc=(0, 0, 0.0), parent=layer_dial)

    # Hour, Minute & Luminous Cobalt Sweep Second Hands!
    hand_hr = bpy.data.objects.new("HandHour", None)
    bpy.context.collection.objects.link(hand_hr)
    hand_hr.parent = layer_dial
    hand_hr.location = Vector((0, 0, 0.10))
    wk.add_rbox("HandHrBar", size=(0.16, 1.55, 0.045), bevel=0.012, loc=(0, 0.62, 0), mat=m_steel, parent=hand_hr)
    wk.add_rbox("HandHrLume", size=(0.065, 1.15, 0.052), bevel=0.008, loc=(0, 0.72, 0.006), mat=m_lume, parent=hand_hr)

    hand_min = bpy.data.objects.new("HandMinute", None)
    bpy.context.collection.objects.link(hand_min)
    hand_min.parent = layer_dial
    hand_min.location = Vector((0, 0, 0.16))
    wk.add_rbox("HandMinBar", size=(0.12, 2.25, 0.040), bevel=0.010, loc=(0, 0.92, 0), mat=m_steel, parent=hand_min)
    wk.add_rbox("HandMinLume", size=(0.052, 1.85, 0.048), bevel=0.008, loc=(0, 1.02, 0.006), mat=m_lume, parent=hand_min)

    hand_sec = bpy.data.objects.new("HandSecond", None)
    bpy.context.collection.objects.link(hand_sec)
    hand_sec.parent = layer_dial
    hand_sec.location = Vector((0, 0, 0.22))
    wk.add_rbox("HandSecBar", size=(0.045, 2.65, 0.030), bevel=0.006, loc=(0, 0.95, 0), mat=m_klein_emit, parent=hand_sec)
    wk.add_cyl("CenterCap", radius=0.16, depth=0.14, verts=24, bevel=0.02, loc=(0, 0, 0.02), mat=m_brass, parent=hand_sec)

    # =========================================================================
    # LAYER 5: CHAMFERED TITANIUM BEZEL + SAPPHIRE CRYSTAL + LOCK PULSE RING!
    # =========================================================================
    layer_bezel = bpy.data.objects.new("Layer5_BezelSapphire", None)
    bpy.context.collection.objects.link(layer_bezel)
    layer_bezel.parent = watch_root
    add_hollow_ring("TopBezel", r_outer=3.24, r_inner=2.66, height=0.28, verts=72, mat=m_titanium, parent=layer_bezel, loc=(0, 0, 0.0))
    wk.add_torus("BezelGoldTrim", major=2.68, minor=0.032, loc=(0, 0, 0.13), mat=m_brass, parent=layer_bezel)
    # Subtle beveled sapphire glass lens
    sapph = wk.add_cyl("SapphireGlass", radius=2.66, depth=0.06, verts=64, bevel=0.015, loc=(0, 0, 0.10), mat=m_sapphire, parent=layer_bezel)
    if hasattr(sapph, "visible_shadow"):
        sapph.visible_shadow = False

    # Luminous Lock-In Pulse Ring & Studio Status Plaque (appears smoothly in Beat 4!)
    lock_ring = wk.add_torus("LockPulseRing", major=3.48, minor=0.045, loc=(0, 0, 0.0), mat=m_mint_emit, parent=watch_root)
    lock_ring.scale = Vector((0.001, 0.001, 0.001))

    plaque_root = bpy.data.objects.new("PlaqueRoot", None)
    bpy.context.collection.objects.link(plaque_root)
    plaque_root.location = Vector((0.0, -3.55, -1.65))
    wk.add_rbox("PlaqueFrame", size=(4.40, 0.14, 1.12), bevel=0.03, loc=(0, 0, 0), mat=m_gunmetal, parent=plaque_root)
    wk.add_img_plane("PlaqueFace", TEX_DIR / "calibre_plaque.png", w=4.22, h=1.04, strength=1.18, loc=(0, -0.08, 0), rot=(math.radians(90), 0, 0), parent=plaque_root)

    cam, cd = wk.build_camera("MainCam", lens=44.0, fstop=2.8)

    anim_objs = [
        cam,
        watch_root,
        layer_case,
        layer_plate,
        layer_gears,
        layer_balance,
        layer_dial,
        layer_bezel,
        g1,
        g2,
        g3,
        g4,
        balance_wheel,
        hairspring,
        hand_hr,
        hand_min,
        hand_sec,
        lock_ring,
        plaque_root,
    ]

    return sc, {
        "cam": cam,
        "cd": cd,
        "watch_root": watch_root,
        "layers": (layer_case, layer_plate, layer_gears, layer_balance, layer_dial, layer_bezel),
        "gears": (g1, g2, g3, g4),
        "balance_wheel": balance_wheel,
        "hairspring": hairspring,
        "hands": (hand_hr, hand_min, hand_sec),
        "lock_ring": lock_ring,
        "plaque_root": plaque_root,
        "anim_objs": anim_objs,
    }


def apply_t(t: float, o: dict):
    cam, cd = o["cam"], o["cd"]
    l_case, l_plate, l_gears, l_bal, l_dial, l_bez = o["layers"]
    g1, g2, g3, g4 = o["gears"]
    h_hr, h_min, h_sec = o["hands"]

    # 1. Exact mechanically interlocking gear train ratios!
    w1 = t * 1.15
    g1.rotation_euler = Euler((0, 0, w1), "XYZ")
    g2.rotation_euler = Euler((0, 0, -w1 * (24.0 / 28.0) + 0.11), "XYZ")
    g3.rotation_euler = Euler((0, 0, -w1 * (24.0 / 18.0) + 0.175), "XYZ")
    g4.rotation_euler = Euler((0, 0,  w1 * (24.0 / 16.0) + 0.08), "XYZ")

    # 2. High-beat 4 Hz mechanical balance wheel oscillation + breathing Klein-blue hairspring!
    osc = math.sin(t * math.tau * 3.0)
    o["balance_wheel"].rotation_euler = Euler((0, 0, osc * 0.95), "XYZ")
    hs_sc = 1.0 + 0.075 * osc
    o["hairspring"].scale = Vector((hs_sc, hs_sc, 1.0))

    # 3. Sleek chronometer sweep hands (classic 10:10 aesthetic start + brisk mechanical sweep!)
    h_hr.rotation_euler = Euler((0, 0, math.radians(58.0) - t * 0.06), "XYZ")
    h_min.rotation_euler = Euler((0, 0, math.radians(-58.0) - t * 0.28), "XYZ")
    h_sec.rotation_euler = Euler((0, 0, math.radians(-12.0) - t * 1.65), "XYZ")

    # 4. Sequential Exploded-View -> Precision Magnetic Layer-by-Layer Lock-In!
    # Assembled target Z offsets inside watch_root:
    #   case=-0.10, plate=0.05, gears=0.22, balance=0.38, dial=0.52, bezel=0.58
    u_gears = wk.eio(wk.seg(t, 3.30, 4.95))
    u_bal = wk.eio(wk.seg(t, 4.40, 5.75))
    u_dial = wk.eio(wk.seg(t, 5.65, 6.85))
    u_bez = wk.eio(wk.seg(t, 6.45, 7.65))

    l_case.location.z = wk.lerp(-1.15, -0.10, wk.eio(wk.seg(t, 2.80, 4.40)))
    l_plate.location.z = wk.lerp(-0.45, 0.05, wk.eio(wk.seg(t, 2.80, 4.40)))
    l_gears.location.z = wk.lerp(0.62, 0.22, u_gears)
    l_bal.location.z = wk.lerp(1.48, 0.38, u_bal)
    l_dial.location.z = wk.lerp(2.45, 0.52, u_dial)
    l_bez.location.z = wk.lerp(3.38, 0.58, u_bez)

    # Slight axial precision twist as bezel locks into place!
    l_bez.rotation_euler = Euler((0, 0, wk.lerp(math.radians(32), 0.0, u_bez)), "XYZ")

    # 5. Master Chronometer Hero Tilt in Beat 4 (proudly facing studio camera!)
    u_hero = wk.eio(wk.seg(t, 7.80, 9.20))
    o["watch_root"].rotation_euler = Euler((wk.lerp(0.0, math.radians(52.0), u_hero), 0.0, wk.lerp(0.0, math.radians(-12.0), u_hero) + 0.08 * math.sin(max(0.0, t - 7.80) * 1.4)), "XYZ")
    o["watch_root"].location = Vector((0.0, 0.0, wk.lerp(0.15, 0.85, u_hero)))

    # 6. Luminous Lock-In Pulse Ring (flashes at bezel snap t=7.65s AND glows gently in Beat 4!)
    if 7.55 <= t < 8.40:
        pu = wk.seg(t, 7.55, 8.40)
        sr = 0.96 + 0.55 * wk.eout(pu)
        o["lock_ring"].scale = Vector((sr, sr, max(0.001, 1.0 - pu)))
        o["lock_ring"].location.z = 0.58
    elif t >= 8.40:
        u_l = wk.eout(wk.seg(t, 8.40, 9.10))
        o["lock_ring"].scale = Vector((1.03 * u_l, 1.03 * u_l, 0.65 * u_l))
        o["lock_ring"].location.z = 0.35
    else:
        o["lock_ring"].scale = Vector((0.001, 0.001, 0.001))

    # Studio Plaque rests cleanly ON TOP of the reflective obsidian floor (z=-2.40) so its reflection kisses the base!
    u_pl = wk.eout(wk.seg(t, 8.10, 8.90))
    o["plaque_root"].location = Vector((0.0, -3.95, wk.lerp(-4.2, -1.76, u_pl)))
    o["plaque_root"].rotation_euler = Euler((math.radians(-6.0), 0.0, 0.0), "XYZ")
    o["plaque_root"].scale = Vector((u_pl * 0.96, u_pl * 0.96, u_pl * 0.96)) if u_pl > 0.005 else Vector((0.001, 0.001, 0.001))

    # =========================================================================
    # 4 LUXURY HOROLOGY MACRO CAMERAS (Half-frame cut guards at 2.70, 5.35, 7.90s!)
    # =========================================================================
    if t < 2.70:
        # Beat 1: Sweeping 3/4 exploded hero orbit framing ALL 6 floating horological tiers cleanly!
        u = wk.eio(wk.seg(t, 0.0, 2.70))
        ang = wk.lerp(math.radians(-38), math.radians(16), u)
        rad = wk.lerp(13.8, 12.8, u)
        c_loc = Vector((math.sin(ang) * rad, -math.cos(ang) * rad, wk.lerp(3.6, 4.4, u)))
        c_tgt = Vector((0.0, 0.0, 1.30))
        wk.set_cam(cam, cd, c_loc, c_tgt, lens=39.0, fstop=3.8)
    elif t < 5.35:
        # Beat 2: Intimate macro close-up gliding across meshing brass gears, ruby jewels & glowing hairspring!
        u = wk.eio(wk.seg(t, 2.70, 5.35))
        c_loc = Vector((wk.lerp(-2.2, 2.2, u), wk.lerp(-5.4, -4.7, u), wk.lerp(3.1, 2.7, u)))
        c_tgt = Vector((wk.lerp(-0.35, 0.15, u), -0.30, wk.lerp(0.90, 0.55, u)))
        wk.set_cam(cam, cd, c_loc, c_tgt, lens=54.0, fstop=3.0)
    elif t < 7.90:
        # Beat 3: High 3/4 precision magnetic lock-in watching chapter ring, hands & titanium bezel seat cleanly!
        u = wk.eio(wk.seg(t, 5.35, 7.90))
        c_loc = Vector((wk.lerp(3.8, -1.6, u), wk.lerp(-7.6, -8.2, u), wk.lerp(6.8, 5.6, u)))
        c_tgt = Vector((0.0, 0.0, wk.lerp(1.45, 0.65, u)))
        wk.set_cam(cam, cd, c_loc, c_tgt, lens=40.0, fstop=3.8)
    else:
        # Beat 4: FULL poster hero framing tilted Calibre 32 chronometer + FULL emerald lock ring + FULL bottom plaque!
        u = wk.eout(wk.seg(t, 7.90, 9.65))
        c_loc = Vector((wk.lerp(1.45, 0.25, u), wk.lerp(-16.2, -15.0, u), wk.lerp(2.4, 1.45, u)))
        c_tgt = Vector((0.0, -0.35, wk.lerp(0.25, -0.35, u)))
        wk.set_cam(cam, cd, c_loc, c_tgt, lens=36.0, fstop=4.2)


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
        tk.keyframe_state(objs["anim_objs"], [], frame=f + 1)

    for cut_t in (2.70, 5.35, 7.90):
        fc = int(math.ceil(cut_t * 30.0 - 1e-6)) + 1
        apply_t((fc - 2) / 30.0, objs)
        tk.keyframe_state(objs["anim_objs"], [], frame=fc - 0.55)
        apply_t((fc - 1) / 30.0, objs)
        tk.keyframe_state(objs["anim_objs"], [], frame=fc - 0.45)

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
                print(f"[CALIBRE-3D] rendered {f + 1}/{total}", flush=True)


if __name__ == "__main__":
    main()
