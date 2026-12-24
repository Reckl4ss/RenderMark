"""Demo 2 (Upgraded v2 — Handcrafted Nintendo/Monument-Valley Level + Disney-Physics Jump!):
《Xiaoke Sky Run》 — Sunlit 3D Platformer Gameplay Showcase
Duration: 10.67 s = 320 frames @ 30 fps (exact RenderMark 2P window, 120 BPM!)

Major Upgrades over v1:
  1. Handcrafted Stylized Trees & Lush Sky-Island Level:
     - Multi-cluster sculpted broadleaf trees (curved tapered trunks, side branches, 3-tone sunlit emerald
       foliage puffs, warm coral/gold fruit accents, root grass tufts & mossy pebbles).
     - Multi-tiered scalloped stylized pines (4 fluted organic tiers via bmesh modulation — zero bare cones!).
     - Lush overhanging grass-capped floating islands with inlaid warm cream-limestone stepping pavers,
       layered terracotta-sandstone tapered rock undersides, hanging rocky stalactites, glowing garden bollards,
       wooden side rails, bushes & 3D wildflower clusters.
     - Sculpted curved stone voussoir archway with festive pennant flags + satellite floating mini-islands
       with a smoothly spinning stylized windmill for rich 3D parallax!
  2. Organic Disney-12-Principles Jump & Run Animation (Zero Procedural Stiffness!):
     - Velocity-driven squash & stretch (stretch on launch & dive, compact cute tuck at apex — never stretched at apex!).
     - Non-linear ballistic hang-time arc + center-of-mass pivot compensation for clean mid-air flips!
     - True anticipation crouch before every jump, expressive leg modes (run / crouch / launch / Yoshi flutter / tuck / skid),
       secondary arm drag, juicy damped-spring landing squash + radial dust-ring bursts + sparkling flight trail!
"""
from __future__ import annotations

import argparse
import json
import math
import random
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
    ("sr2_s1", 46),   # t=1.53s: Beat 1 — lush grass sky-bridge, sculpted arch & broadleaf trees, mid hop-step!
    ("sr2_s2", 112),  # t=3.73s: Beat 2 — hero 3/4 front-side high mid-air hang-time flutter + crystal arc + windmill island!
    ("sr2_s3", 195),  # t=6.50s: Beat 3 — dynamic tucked 360° flip-twist soaring over spinning crimson Attack Gate laser!
    ("sr2_s4", 287),  # t=9.57s: Beat 4 — triumphant front-3/4 hero star-jump under 32/32 VERIFIED portal + confetti!
]

SHAKE_HITS = [
    (2.90, 0.16, 0.26),  # Mega Spring Pad blast-off!
    (4.65, 0.13, 0.22),  # Heavy hero landing on Upper Sky Island!
    (6.92, 0.10, 0.20),  # Crisp landing after 360° Laser Flip!
    (8.65, 0.18, 0.28),  # Breakthrough through Finish Portal!
]


def cam_shake(t: float) -> Vector:
    sx = sz = 0.0
    for t0, amp, dur in SHAKE_HITS:
        if t0 <= t < t0 + dur:
            u = (t - t0) / dur
            env = math.exp(-u * 5.5)
            sx += math.sin(u * 46.0) * amp * env
            sz += math.cos(u * 38.0) * amp * 0.75 * env
    return Vector((sx, 0.0, sz))


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", type=str, default=str(PREVIEW_DIR))
    ap.add_argument("--samples", type=int, default=18)
    ap.add_argument("--res", type=str, default="1920x1080")
    ap.add_argument("--schedule", type=str, default="")
    return ap.parse_args(argv)


# =============================================================================
# DISNEY / NINTENDO JUMP PHYSICS HELPERS
# =============================================================================
def ballistic_hang(u: float, hang: float = 0.24) -> tuple[float, float]:
    """Ballistic parabolic jump arc (0->1->0) with playful apex hang-time!
    Returns (height_01, normalized_vertical_vel in [-1, 1]).
    - Fast upward launch at u=0 (vel ~ +1.0)
    - Lingers smoothly around apex u=0.5 (vel ~ 0.0)
    - Accelerates crisply downward toward landing u=1 (vel ~ -1.0)
    """
    u = wk.clamp(u)
    uw = u - hang * math.sin(2.0 * math.pi * u) / (2.0 * math.pi)
    duw = 1.0 - hang * math.cos(2.0 * math.pi * u)
    h = 4.0 * uw * (1.0 - uw)
    dh = 4.0 * (1.0 - 2.0 * uw) * duw
    v_norm = wk.clamp(dh / (4.0 * (1.0 - hang + 1e-6)), -1.15, 1.15)
    return h, v_norm


def jump_squash_from_vel(u: float, v_norm: float, launch_stretch: float = 0.30, fall_stretch: float = 0.22, apex_tuck: float = 0.93) -> float:
    """Velocity-driven squash & stretch (continuous, zero pops!):
    - Stretches during high upward/downward speed
    - Relaxes into a cute compact tucked ball at apex (v_norm ~ 0)!
    """
    sp = abs(v_norm)
    if v_norm >= 0.0:
        return wk.lerp(apex_tuck, 1.0 + launch_stretch, sp ** 1.15)
    return wk.lerp(apex_tuck, 1.0 + fall_stretch, sp ** 1.15)


def damped_land_squash(dt: float, depth: float = 0.38, freq: float = 22.0, decay: float = 9.5) -> float:
    """Juicy elastic impact squash -> upward overshoot rebound -> calm settle at 1.0!"""
    if dt < 0.0:
        return 1.0
    # Starts at 1.0 at dt=0 (smooth transition!), plunges rapidly to (1 - depth) around dt=0.055s, then rebounds!
    impact = math.sin(min(1.0, dt / 0.045) * math.pi * 0.5)
    return 1.0 - depth * impact * math.cos(max(0.0, dt - 0.045) * freq) * math.exp(-max(0.0, dt - 0.045) * decay)


def pose_xiaoke_expressive(
    X: dict,
    loc=(0.0, 0.0, 0.0),
    yaw: float = 0.0,
    squash: float = 1.0,
    tilt: float = 0.0,
    pitch: float = 0.0,
    arm_l_lift: float = 0.0,
    arm_r_lift: float = 0.0,
    arm_l_fwd: float = 0.0,
    arm_r_fwd: float = 0.0,
    leg_mode: str = "run",
    leg_phase: float = 0.0,
    airborne: float = 0.0,
    blink: float = 0.0,
    scale: float = 0.90,
):
    """Expressive Xiaoke pose with center-of-mass mid-air flip pivot + rich leg & arm acting!"""
    X["root"].location = Vector(loc)
    X["root"].rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
    X["root"].scale = Vector((scale, scale, scale))

    sq = max(0.54, min(1.42, squash))
    sy = 1.0 / math.sqrt(sq)
    X["rig"].scale = Vector((sy, sy, sq))

    rot_e = Euler((pitch, tilt, 0.0), "XYZ")
    X["rig"].rotation_euler = rot_e
    # Pivot smoothly around feet (z=0) when grounded, and around tummy center (z=0.52) when airborne so flips stay crisp!
    pivot_h = 0.52 * wk.clamp(airborne)
    if pivot_h > 1e-4:
        piv = Vector((0.0, 0.0, pivot_h))
        X["rig"].location = piv - (rot_e.to_matrix() @ piv)
    else:
        X["rig"].location = Vector((0.0, 0.0, 0.0))

    # Expressive arms with both lift (abduction) and forward/back swing!
    X["arm_l"].location = Vector((-0.54 - abs(arm_l_lift) * 0.03, -arm_l_fwd * 0.08, 0.56 + arm_l_lift * 0.14))
    X["arm_r"].location = Vector((0.54 + abs(arm_r_lift) * 0.03, -arm_r_fwd * 0.08, 0.56 + arm_r_lift * 0.14))
    X["arm_l"].rotation_euler = Euler((arm_l_fwd * 0.55, -arm_l_lift * 0.68, 0.0), "XYZ")
    X["arm_r"].rotation_euler = Euler((arm_r_fwd * 0.55, arm_r_lift * 0.68, 0.0), "XYZ")

    # Expressive legs per physical action state!
    xs = (-0.34, -0.12, 0.12, 0.34)
    for idx, leg in enumerate(X["legs"]):
        lx = xs[idx]
        side = -1.0 if idx < 2 else 1.0
        if leg_mode == "run":
            # Asymmetric snappy sprint cycle: quick front reach, strong trailing rear kick!
            ph = leg_phase + idx * 1.57
            s = math.sin(ph)
            c = math.cos(ph)
            leg.location = Vector((lx, s * 0.085, 0.14 + max(0.0, c) * 0.075))
            leg.rotation_euler = Euler((s * 0.52, 0.0, 0.0), "XYZ")
        elif leg_mode == "crouch":
            # Splayed coiled stance ready to explode upward!
            leg.location = Vector((lx + side * 0.035, 0.02, 0.15))
            leg.rotation_euler = Euler((-0.18, side * 0.24, 0.0), "XYZ")
        elif leg_mode == "launch":
            # Legs trailing downward & backward behind explosive upward thrust!
            leg.location = Vector((lx * 0.92, 0.08, 0.10))
            leg.rotation_euler = Euler((0.48, -side * 0.10, 0.0), "XYZ")
        elif leg_mode == "flutter":
            # Joyful Yoshi-style playful rapid mid-air foot kicks!
            ph = leg_phase + idx * 1.65
            s = math.sin(ph)
            leg.location = Vector((lx + side * 0.02, s * 0.09, 0.17 + abs(s) * 0.06))
            leg.rotation_euler = Euler((s * 0.68 - 0.15, side * 0.14, 0.0), "XYZ")
        elif leg_mode == "tuck":
            # Compact cannonball tuck for sleek 360° somersault!
            leg.location = Vector((lx * 0.90, -0.07, 0.23))
            leg.rotation_euler = Euler((-0.78, side * 0.08, 0.0), "XYZ")
        elif leg_mode == "skid":
            # Feet planted forward digging into ground while leaning back!
            leg.location = Vector((lx + side * 0.02, -0.09, 0.14))
            leg.rotation_euler = Euler((-0.45, side * 0.12, 0.0), "XYZ")
        elif leg_mode == "star":
            # Exuberant star-jump legs kicked wide & joyful!
            ph = leg_phase + idx * 1.4
            leg.location = Vector((lx + side * 0.06, math.sin(ph) * 0.05, 0.16))
            leg.rotation_euler = Euler((math.sin(ph) * 0.35, side * 0.38, 0.0), "XYZ")
        else:
            leg.location = Vector((lx, 0.0, 0.14))
            leg.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")

    ey_sc = max(0.12, 1.0 - blink * 0.88)
    X["eye_l"].scale = Vector((1.0, 1.0, ey_sc))
    X["eye_r"].scale = Vector((1.0, 1.0, ey_sc))


# =============================================================================
# HANDCRAFTED SKY-ISLAND WORLD & STYLIZED VEGETATION BUILDERS
# =============================================================================
def setup_sunlit_sky(sc):
    """Vibrant Nintendo / Mediterranean sunlit sky gradient + warm golden sun + cheerful bounce fill!"""
    world = bpy.data.worlds.new("SkyRunWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.32
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (*wk.hex_lin("#E4F4FF"), 1.0)  # Soft luminous horizon mist
    e1 = ramp.color_ramp.elements.new(0.16)
    e1.color = (*wk.hex_lin("#86C8FF"), 1.0)                            # Cheerful sky blue
    e2 = ramp.color_ramp.elements.new(0.40)
    e2.color = (*wk.hex_lin("#3E8BF5"), 1.0)                            # Rich Nintendo azure
    ramp.color_ramp.elements[-1].position = 0.72
    ramp.color_ramp.elements[-1].color = (*wk.hex_lin("#1E5EDB"), 1.0)  # Deep sunlit zenith

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    texc = nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(texc.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Warm crisp golden directional SUN light (angled to light BOTH front & sides warmly!)
    sun_d = bpy.data.lights.new("SunKey", type="SUN")
    sun_d.energy = 4.1
    sun_d.color = (1.0, 0.96, 0.87)
    sun_d.angle = math.radians(2.0)
    sun = bpy.data.objects.new("SunKey", sun_d)
    bpy.context.collection.objects.link(sun)
    sun.rotation_euler = Euler((math.radians(38), math.radians(-22), math.radians(36)), "XYZ")

    # Cool sky top-side fill + warm sunny front-horizon bounce so Xiaoke & foliage NEVER look muddy!
    wk.add_area_light("SkyFill", (-16, 18, 18), (0, 22, 2), energy=2600, color=wk.hex_lin("#C4E2FF"), size=28.0, glossy=False)
    wk.add_area_light("WarmBounce", (14, 58, 12), (0, 34, 3), energy=3200, color=wk.hex_lin("#FFF0D8"), size=24.0, glossy=False)


def add_sculpted_puff(name: str, loc, radii=(0.6, 0.6, 0.5), seed=0, amp=0.08, mat=None, parent=None, subdiv=3):
    """Organic slightly sculpted smooth foliage/cloud puff (zero sterile primitive sphere look!)."""
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=subdiv, radius=1.0, location=loc)
    o = bpy.context.active_object
    o.name = name
    me = o.data
    bm = bmesh.new()
    bm.from_mesh(me)
    for v in bm.verts:
        p = v.co
        n1 = math.sin(p.x * 3.7 + seed * 1.9) * math.cos(p.y * 3.3 - seed * 1.1)
        n2 = math.sin(p.z * 4.5 + p.x * 2.1 + seed) * 0.5
        s = 1.0 + amp * (n1 + n2)
        v.co.x *= radii[0] * s
        v.co.y *= radii[1] * s
        v.co.z *= radii[2] * s
    bm.to_mesh(me)
    bm.free()
    me.update()
    bpy.ops.object.shade_smooth()
    if mat:
        o.data.materials.append(mat)
    if parent:
        o.parent = parent
    return o


def add_cloud(name: str, loc, sc_v=1.0, mat=None, seed=0):
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    root.location = Vector(loc)
    root.scale = Vector((sc_v, sc_v, sc_v))
    puffs = [
        ((0.0, 0.0, 0.0), (1.35, 1.05, 0.85)),
        ((-1.15, 0.15, -0.18), (0.95, 0.82, 0.65)),
        ((1.18, -0.10, -0.14), (1.02, 0.85, 0.68)),
        ((0.35, 0.28, 0.45), (0.82, 0.72, 0.66)),
        ((-0.48, -0.22, 0.34), (0.76, 0.68, 0.58)),
    ]
    for i, (p, rad) in enumerate(puffs):
        add_sculpted_puff(f"{name}_p{i}", p, radii=rad, seed=seed * 7 + i, amp=0.05, mat=mat, parent=root, subdiv=3)
    return root


def add_broadleaf_tree(name: str, loc, scale=1.0, seed=1, mats=None):
    """Handcrafted Nintendo / Mario 3D World sculpted broadleaf tree:
    - Gently curved, tapered organic trunk with root flare + 2 angled side branches
    - 10-puff multi-layered sunlit canopy in 3 distinct green tones
    - Warm coral/gold fruit berries + root grass tufts & smooth pebbles!
    """
    rng = random.Random(seed)
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    root.location = Vector(loc)
    root.rotation_euler = Euler((0.0, 0.0, rng.uniform(0.0, math.tau)), "XYZ")
    root.scale = Vector((scale, scale, scale))

    # Curved tapered trunk built from smooth NURBS/POLY beveled curve with radius taper!
    lean_x = rng.uniform(-0.14, 0.14)
    lean_y = rng.uniform(-0.14, 0.14)
    curve_data = bpy.data.curves.new(f"{name}_TrunkCurve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.20
    curve_data.bevel_resolution = 5
    curve_data.use_fill_caps = True
    sp = curve_data.splines.new("POLY")
    pts = [
        (0.0, 0.0, -0.05, 1.32),
        (lean_x * 0.25, lean_y * 0.25, 0.42, 0.92),
        (lean_x * 0.65, lean_y * 0.65, 0.92, 0.74),
        (lean_x * 1.05, lean_y * 1.05, 1.48, 0.56),
        (lean_x * 1.15, lean_y * 1.15, 1.82, 0.36),
    ]
    sp.points.add(len(pts) - 1)
    for i, (px, py, pz, r_fac) in enumerate(pts):
        sp.points[i].co = (px, py, pz, 1.0)
        sp.points[i].radius = r_fac
    trunk_obj = bpy.data.objects.new(f"{name}_Trunk", curve_data)
    bpy.context.collection.objects.link(trunk_obj)
    trunk_obj.data.materials.append(mats["trunk"])
    trunk_obj.parent = root

    # Two cute angled woody side branches reaching into the canopy!
    for bi, (bx, by, bz) in enumerate(((0.46, 0.18, 1.55), (-0.42, -0.24, 1.64))):
        b_cd = bpy.data.curves.new(f"{name}_Br{bi}", type="CURVE")
        b_cd.dimensions = "3D"
        b_cd.bevel_depth = 0.09
        b_cd.bevel_resolution = 4
        b_cd.use_fill_caps = True
        bsp = b_cd.splines.new("POLY")
        bsp.points.add(1)
        bsp.points[0].co = (lean_x * 0.85, lean_y * 0.85, bz - 0.38, 1.0)
        bsp.points[0].radius = 1.05
        bsp.points[1].co = (lean_x + bx, lean_y + by, bz, 1.0)
        bsp.points[1].radius = 0.50
        bo = bpy.data.objects.new(f"{name}_Branch{bi}", b_cd)
        bpy.context.collection.objects.link(bo)
        bo.data.materials.append(mats["trunk"])
        bo.parent = root

    # Multi-layered 3-tone sunlit foliage cluster crown!
    cx, cy = lean_x * 1.08, lean_y * 1.08
    canopy_specs = [
        # Lower shaded emerald puffs
        ((cx - 0.52, cy - 0.32, 1.68), (0.62, 0.58, 0.44), mats["leaf_dark"]),
        ((cx + 0.54, cy - 0.25, 1.65), (0.60, 0.56, 0.44), mats["leaf_dark"]),
        ((cx - 0.18, cy + 0.52, 1.70), (0.62, 0.58, 0.44), mats["leaf_dark"]),
        ((cx + 0.38, cy + 0.44, 1.72), (0.56, 0.54, 0.42), mats["leaf_dark"]),
        # Mid vibrant emerald puffs
        ((cx - 0.44, cy + 0.16, 2.02), (0.66, 0.62, 0.50), mats["leaf_mid"]),
        ((cx + 0.48, cy + 0.10, 2.00), (0.64, 0.60, 0.48), mats["leaf_mid"]),
        ((cx + 0.02, cy - 0.44, 2.04), (0.64, 0.58, 0.50), mats["leaf_mid"]),
        ((cx + 0.05, cy + 0.38, 2.12), (0.60, 0.58, 0.48), mats["leaf_mid"]),
        # Top sunlit bright lime-emerald crowns
        ((cx - 0.18, cy - 0.08, 2.42), (0.64, 0.60, 0.48), mats["leaf_light"]),
        ((cx + 0.26, cy + 0.12, 2.36), (0.54, 0.52, 0.44), mats["leaf_light"]),
    ]
    for i, (p, rad, m_l) in enumerate(canopy_specs):
        jx = rng.uniform(-0.06, 0.06)
        jy = rng.uniform(-0.06, 0.06)
        jz = rng.uniform(-0.04, 0.05)
        add_sculpted_puff(
            f"{name}_Can{i}",
            (p[0] + jx, p[1] + jy, p[2] + jz),
            radii=rad,
            seed=seed * 19 + i,
            amp=0.09,
            mat=m_l,
            parent=root,
            subdiv=2,
        )

    # 4 cute warm coral/gold fruit/blossom berries peeking from outer canopy!
    berry_pos = [
        (cx - 0.72, cy - 0.38, 1.98),
        (cx + 0.76, cy + 0.06, 2.04),
        (cx + 0.05, cy - 0.72, 2.12),
        (cx - 0.22, cy + 0.72, 2.16),
    ]
    for bi, bp in enumerate(berry_pos):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.095, location=bp)
        bo = bpy.context.active_object
        bo.name = f"{name}_Berry{bi}"
        bpy.ops.object.shade_smooth()
        bo.data.materials.append(mats["berry_coral"] if bi % 2 == 0 else mats["berry_gold"])
        bo.parent = root

    # Small root pebbles & grass tufts hugging the trunk base!
    for pi in range(3):
        ang = pi * 2.1 + rng.uniform(-0.3, 0.3)
        add_sculpted_puff(
            f"{name}_Peb{pi}",
            (math.cos(ang) * 0.32, math.sin(ang) * 0.32, 0.04),
            radii=(0.14, 0.11, 0.08),
            seed=seed * 11 + pi,
            amp=0.12,
            mat=mats["pebble"] if pi == 0 else mats["leaf_mid"],
            parent=root,
            subdiv=2,
        )
    return root


def add_tiered_pine(name: str, loc, scale=1.0, seed=1, mats=None):
    """Handcrafted multi-tiered scalloped Nintendo stylized pine (4 organic undulating tiers — ZERO bare cone!)."""
    rng = random.Random(seed)
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    root.location = Vector(loc)
    root.rotation_euler = Euler((rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), rng.uniform(0.0, math.tau)), "XYZ")
    root.scale = Vector((scale, scale, scale))

    # Tapered warm bark trunk
    wk.add_cone(f"{name}_Tr", r1=0.20, r2=0.11, depth=0.72, verts=12, loc=(0, 0, 0.34), mat=mats["trunk"], parent=root)

    # 4 scalloped overlapping foliage bough tiers (bmesh fluted waves!)
    tiers = [
        (0.76, 0.74, 0.28, 0.68, mats["leaf_dark"]),
        (1.26, 0.62, 0.22, 0.62, mats["leaf_mid"]),
        (1.72, 0.48, 0.16, 0.56, mats["leaf_mid"]),
        (2.12, 0.34, 0.04, 0.48, mats["leaf_light"]),
    ]
    for ti, (tz, r1, r2, h, mat_t) in enumerate(tiers):
        bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=r1, radius2=r2, depth=h, location=(0, 0, tz))
        o = bpy.context.active_object
        o.name = f"{name}_Tier{ti}"
        me = o.data
        bm = bmesh.new()
        bm.from_mesh(me)
        lobes = 7 if ti < 3 else 6
        phase = ti * 0.75 + seed
        for v in bm.verts:
            if v.co.z < 0.0:
                ang = math.atan2(v.co.y, v.co.x)
                scallop = 1.0 + 0.16 * math.sin(ang * lobes + phase)
                v.co.x *= scallop
                v.co.y *= scallop
                v.co.z -= 0.06 * math.sin(ang * lobes + phase)
        bm.to_mesh(me)
        bm.free()
        me.update()
        bpy.ops.object.shade_smooth()
        o.data.materials.append(mat_t)
        o.parent = root

    # Soft tapered tip bud blended smoothly into top tier!
    add_sculpted_puff(f"{name}_Tip", (0, 0, 2.26), radii=(0.11, 0.11, 0.15), seed=seed + 5, amp=0.05, mat=mats["leaf_light"], parent=root, subdiv=2)
    return root


def add_bush_and_flowers(name: str, loc, scale=1.0, seed=1, mats=None):
    """Low lush multi-puff bush with tiny colorful 3D flowers along the island grass border!"""
    rng = random.Random(seed)
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    root.location = Vector(loc)
    root.scale = Vector((scale, scale, scale))
    add_sculpted_puff(f"{name}_B0", (0.0, 0.0, 0.22), (0.38, 0.34, 0.26), seed=seed, amp=0.10, mat=mats["leaf_mid"], parent=root, subdiv=2)
    add_sculpted_puff(f"{name}_B1", (0.26, 0.10, 0.16), (0.26, 0.24, 0.20), seed=seed + 1, amp=0.10, mat=mats["leaf_light"], parent=root, subdiv=2)
    add_sculpted_puff(f"{name}_B2", (-0.24, -0.08, 0.15), (0.25, 0.24, 0.18), seed=seed + 2, amp=0.10, mat=mats["leaf_dark"], parent=root, subdiv=2)
    # 3 cheerful tiny 3D flowers beside the bush
    for fi in range(3):
        fx = rng.uniform(-0.42, 0.45)
        fy = rng.uniform(-0.35, 0.35)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.065, location=(fx, fy, 0.34 if abs(fx) < 0.25 else 0.10))
        fo = bpy.context.active_object
        fo.name = f"{name}_Fl{fi}"
        fo.data.materials.append((mats["berry_gold"], mats["berry_coral"], mats["flower_white"])[(seed + fi) % 3])
        fo.parent = root
    return root


def add_faceted_rock(name: str, loc, radii=(1.0, 1.0, 1.2), seed=1, mat=None, parent=None):
    """Organic chiseled low-poly cliff rock chunk (replaces smooth ice-cream cones under floating islands!)."""
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.0, location=loc)
    o = bpy.context.active_object
    o.name = name
    me = o.data
    bm = bmesh.new()
    bm.from_mesh(me)
    for v in bm.verts:
        p = v.co
        # Taper cleanly downward while preserving organic chiseled cliff facets!
        taper = 1.0 if p.z > 0.0 else max(0.24, 1.0 + p.z * 0.62)
        n = 1.0 + 0.17 * math.sin(p.x * 4.1 + seed * 1.7) * math.cos(p.y * 3.9 - seed) + 0.10 * math.sin(p.z * 5.2 + seed)
        v.co.x *= radii[0] * taper * n
        v.co.y *= radii[1] * taper * n
        v.co.z *= radii[2] * (1.0 + 0.08 * math.cos(p.x * 3.0 + seed))
    bm.to_mesh(me)
    bm.free()
    me.update()
    # Flat-shaded faceted rock look contrasts gorgeously against smooth lush grass & foliage!
    for poly in me.polygons:
        poly.use_smooth = False
    if mat:
        o.data.materials.append(mat)
    if parent:
        o.parent = parent
    return o


def add_sculpted_island(name: str, y0: float, y1: float, z_top: float, w: float = 5.4, depth: float = 2.6, mats=None, seed: int = 1, runway: bool = True):
    """Lush overhanging emerald grass floating island with inlaid warm limestone pavers,
    tapered multi-strata terracotta rocky underside, and sculpted faceted cliff chunks!
    """
    rng = random.Random(seed)
    cy = (y0 + y1) * 0.5
    ly = y1 - y0
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)

    # 1. Lush overhanging beveled emerald grass turf cap!
    wk.add_rbox(f"{name}_GrassTop", size=(w, ly, 0.38), bevel=0.11, loc=(0, cy, z_top - 0.19), mat=mats["grass_top"], parent=root)
    wk.add_rbox(f"{name}_GrassRim", size=(w + 0.12, ly + 0.10, 0.16), bevel=0.06, loc=(0, cy, z_top - 0.10), mat=mats["grass_rim"], parent=root)

    # 2. Tapered multi-strata warm sandstone/terracotta floating cliff underside!
    strata = [
        (0.92, 0.94, 0.55, 0.38, mats["rock_top"]),
        (0.76, 0.82, 0.72, 0.93, mats["rock_mid"]),
        (0.54, 0.66, 0.82, 1.65, mats["rock_deep"]),
    ]
    for si, (sw, sl, sh, z_off, mat_r) in enumerate(strata):
        wk.add_rbox(
            f"{name}_Strata{si}",
            size=(w * sw, ly * sl, sh),
            bevel=0.14,
            loc=(0, cy, z_top - z_off - sh * 0.5),
            mat=mat_r,
            parent=root,
            segs=3,
        )

    # 3. Sculpted faceted rocky cliff underside chunks (NO sharp primitive cones!)
    n_spires = max(4, int(ly / 3.0))
    for k in range(n_spires):
        sy = wk.lerp(y0 + 1.5, y1 - 1.5, k / max(1, n_spires - 1))
        sx = rng.uniform(-w * 0.24, w * 0.24)
        rx = rng.uniform(0.85, 1.35)
        ry = rng.uniform(0.95, 1.55)
        rz = rng.uniform(0.95, depth * 0.65)
        add_faceted_rock(
            f"{name}_Cliff{k}",
            loc=(sx, sy, z_top - 2.15),
            radii=(rx, ry, rz),
            seed=seed * 31 + k,
            mat=mats["rock_deep"] if k % 2 == 0 else mats["rock_mid"],
            parent=root,
        )

    # 4. Handcrafted inlaid warm cream-limestone stepping pavers down the center + subtle glowing bollards!
    if runway:
        n_tiles = max(4, int(ly / 1.55))
        tile_l = (ly - 0.9) / n_tiles
        for ti in range(n_tiles):
            ty = y0 + 0.45 + (ti + 0.5) * tile_l
            mat_t = mats["stone_a"] if ti % 2 == 0 else mats["stone_b"]
            wk.add_rbox(f"{name}_Paver{ti}", size=(2.62, tile_l - 0.09, 0.09), bevel=0.025, loc=(0, ty, z_top + 0.02), mat=mat_t, parent=root)
        # Subtle warm stone curb edges flanking the limestone runway
        for sx in (-1.42, 1.42):
            wk.add_rbox(f"{name}_Trim_{sx}", size=(0.16, ly - 0.7, 0.11), bevel=0.03, loc=(sx, cy, z_top + 0.04), mat=mats["stone_b"], parent=root)
        # Cute stone garden bollards with glowing warm caps along the outer grass verge
        n_bol = max(2, int(ly / 4.2))
        for bi in range(n_bol):
            by = wk.lerp(y0 + 1.5, y1 - 1.5, bi / max(1, n_bol - 1))
            for sx in (-w * 0.5 + 0.28, w * 0.5 - 0.28):
                wk.add_rbox(f"{name}_Bol_{bi}_{sx}", size=(0.24, 0.24, 0.46), bevel=0.04, loc=(sx, by, z_top + 0.23), mat=mats["stone_a"], parent=root)
                wk.add_rbox(f"{name}_BolCap_{bi}_{sx}", size=(0.18, 0.18, 0.10), bevel=0.02, loc=(sx, by, z_top + 0.50), mat=mats["gold_emit"], parent=root)

    return root


def add_satellite_islet(name: str, loc, radius=2.6, depth=3.6, mats=None, seed=1):
    """Cute round floating sky islet with overhanging emerald grass cap + chiseled multi-chunk cliff rock underside!"""
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    root.location = Vector(loc)
    wk.add_cyl(f"{name}_Grass", radius=radius, depth=0.44, verts=20, bevel=0.11, loc=(0, 0, -0.22), mat=mats["grass_top"], parent=root)
    wk.add_cyl(f"{name}_GrassRim", radius=radius + 0.08, depth=0.18, verts=20, bevel=0.06, loc=(0, 0, -0.10), mat=mats["grass_rim"], parent=root)
    # Sculpted chiseled multi-chunk floating cliff rock underside (zero ice-cream cone look!)
    add_faceted_rock(f"{name}_RockMain", (0.0, 0.0, -0.55 - depth * 0.22), radii=(radius * 0.86, radius * 0.84, depth * 0.46), seed=seed * 5, mat=mats["rock_top"], parent=root)
    add_faceted_rock(f"{name}_RockDeep", (0.14, -0.10, -0.85 - depth * 0.44), radii=(radius * 0.56, radius * 0.52, depth * 0.44), seed=seed * 7 + 2, mat=mats["rock_deep"], parent=root)
    add_faceted_rock(f"{name}_RockSide", (-radius * 0.34, radius * 0.26, -0.68 - depth * 0.28), radii=(radius * 0.44, radius * 0.40, depth * 0.34), seed=seed * 9 + 3, mat=mats["rock_mid"], parent=root)
    return root


def add_sculpted_archway(name: str, y_pos: float, z_base: float, mats=None):
    """Mediterranean curved stone voussoir archway with fluted pillars & strung festive bunting pennants!"""
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    root.location = Vector((0.0, y_pos, z_base))

    span = 2.65
    pillar_h = 2.65
    for sx in (-span, span):
        wk.add_rbox(f"{name}_Plinth_{sx}", size=(0.64, 0.64, 0.34), bevel=0.05, loc=(sx, 0, 0.17), mat=mats["stone_b"], parent=root)
        wk.add_cyl(f"{name}_Col_{sx}", radius=0.22, depth=pillar_h, verts=14, bevel=0.02, loc=(sx, 0, 0.34 + pillar_h * 0.5), mat=mats["stone_a"], parent=root)
        wk.add_rbox(f"{name}_Cap_{sx}", size=(0.62, 0.62, 0.24), bevel=0.04, loc=(sx, 0, 0.34 + pillar_h + 0.10), mat=mats["pastel_coral"], parent=root)

    # 13 tightly joined sculpted stone voussoir arch blocks curving gracefully overhead!
    arch_z0 = 0.34 + pillar_h + 0.14
    n_v = 13
    for i in range(n_v):
        ang = math.pi * (i + 0.5) / n_v
        ax = -math.cos(ang) * span
        az = arch_z0 + math.sin(ang) * 1.95
        is_key = (i == n_v // 2)
        m_v = mats["pastel_coral"] if (i % 2 == 0 or is_key) else mats["stone_a"]
        wk.add_rbox(
            f"{name}_Vous{i}",
            size=(0.68 if is_key else 0.58, 0.52 if is_key else 0.45, 0.58 if is_key else 0.48),
            bevel=0.045,
            loc=(ax, 0.0, az),
            rot=(0.0, ang - math.pi * 0.5, 0.0),
            mat=m_v,
            parent=root,
        )

    # Festive bunting cord + 7 triangular pennant flags attached directly along the rope!
    rope_pts = []
    for ri in range(17):
        u = ri / 16.0
        rx = wk.lerp(-span + 0.12, span - 0.12, u)
        rz = arch_z0 + 0.06 - 0.50 * math.sin(u * math.pi)
        rope_pts.append((rx, 0.0, rz))
    wk.add_tube_curve(f"{name}_Rope", rope_pts, radius=0.022, mat=mats["trunk"], parent=root)

    flag_mats = (mats["pastel_coral"], mats["gold_emit"], mats["pastel_blue"], mats["mint_emit"])
    for fi in range(7):
        u = (fi + 1) / 8.0
        fx = wk.lerp(-span + 0.12, span - 0.12, u)
        fz = arch_z0 + 0.06 - 0.50 * math.sin(u * math.pi)
        wk.add_cone(
            f"{name}_Flag{fi}",
            r1=0.17,
            r2=0.01,
            depth=0.34,
            verts=3,
            loc=(fx, 0.0, fz - 0.17),
            rot=(math.pi, 0.0, 0.0),
            mat=flag_mats[fi % 4],
            parent=root,
        )
    return root


def add_windmill(name: str, loc, mats=None):
    """Charming stylized Mediterranean windmill on the hero satellite island — sails spin continuously!"""
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)
    root.location = Vector(loc)

    wk.add_cone(f"{name}_Tower", r1=1.18, r2=0.82, depth=3.6, verts=14, loc=(0, 0, 1.8), mat=mats["stone_a"], parent=root)
    wk.add_cone(f"{name}_Roof", r1=1.02, r2=0.08, depth=1.25, verts=14, loc=(0, 0, 4.18), mat=mats["pastel_coral"], parent=root)
    wk.add_rbox(f"{name}_Door", size=(0.56, 0.26, 0.96), bevel=0.04, loc=(0.95, 0.20, 0.48), rot=(0, 0, -0.35), mat=mats["trunk"], parent=root)

    hub = bpy.data.objects.new(f"{name}_Hub", None)
    bpy.context.collection.objects.link(hub)
    hub.parent = root
    hub.location = Vector((0.88, 0.45, 3.15))
    hub.rotation_euler = Euler((0.0, 0.0, math.radians(-26)), "XYZ")

    rotor = bpy.data.objects.new(f"{name}_Rotor", None)
    bpy.context.collection.objects.link(rotor)
    rotor.parent = hub
    wk.add_cyl(f"{name}_Axle", radius=0.18, depth=0.45, verts=12, rot=(0, math.pi * 0.5, 0), mat=mats["trunk"], parent=rotor)
    for si in range(4):
        ang = si * math.pi * 0.5
        arm = bpy.data.objects.new(f"{name}_Arm{si}", None)
        bpy.context.collection.objects.link(arm)
        arm.parent = rotor
        arm.rotation_euler = Euler((ang, 0.0, 0.0), "XYZ")
        wk.add_rbox(f"{name}_Spar{si}", size=(0.08, 0.10, 2.35), bevel=0.015, loc=(0.18, 0.0, 1.15), mat=mats["trunk"], parent=arm)
        wk.add_rbox(f"{name}_Sail{si}", size=(0.04, 0.54, 1.65), bevel=0.01, loc=(0.21, 0.24, 1.38), mat=mats["flower_white"], parent=arm)
    return root, rotor


def add_crystal(name: str, loc, mat):
    """Faceted jewel-like 32-BIT diamond octahedron crystal!"""
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.34, location=loc)
    o = bpy.context.active_object
    o.name = name
    o.scale = (0.78, 0.78, 1.25)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    return o


def build_world(samples=18, motion_blur=True):
    sc = wk.reset_scene()
    wk.setup_eevee(
        sc,
        res=(1920, 1080),
        samples=samples,
        motion_blur=motion_blur,
        bg_color=(0.45, 0.72, 0.98, 1.0),
        bg_strength=1.0,
        exposure=0.04,
        bloom=True,
        bloom_threshold=1.95,
        bloom_mix=-0.86,
    )
    sc.render.motion_blur_shutter = 0.42
    setup_sunlit_sky(sc)

    mats = {
        "grass_top": wk.make_mat("SR2_GrassTop", wk.hex_lin("#46C96C"), rough=0.52, subsurf=0.08),
        "grass_rim": wk.make_mat("SR2_GrassRim", wk.hex_lin("#32AF5C"), rough=0.56),
        "stone_a": wk.make_mat("SR2_StoneA", wk.hex_lin("#FAF4E8"), rough=0.40, coat=0.10),
        "stone_b": wk.make_mat("SR2_StoneB", wk.hex_lin("#EDE2CF"), rough=0.44, coat=0.08),
        "rock_top": wk.make_mat("SR2_RockTop", wk.hex_lin("#D8B38E"), rough=0.62),
        "rock_mid": wk.make_mat("SR2_RockMid", wk.hex_lin("#BA8963"), rough=0.66),
        "rock_deep": wk.make_mat("SR2_RockDeep", wk.hex_lin("#8F6248"), rough=0.70),
        "pebble": wk.make_mat("SR2_Pebble", wk.hex_lin("#B7B2A8"), rough=0.58),
        "charcoal": wk.make_mat("SR2_Charcoal", wk.hex_lin("#1F2536"), rough=0.28, metal=0.32, coat=0.30),
        "alu": wk.make_mat("SR2_Alu", wk.hex_lin("#CDD7E6"), rough=0.20, metal=0.86),
        "cloud": wk.make_mat("SR2_Cloud", wk.hex_lin("#FFFFFF"), rough=0.74, subsurf=0.28),
        "leaf_dark": wk.make_mat("SR2_LeafDark", wk.hex_lin("#1F8B5F"), rough=0.48, subsurf=0.10),
        "leaf_mid": wk.make_mat("SR2_LeafMid", wk.hex_lin("#36BD66"), rough=0.44, subsurf=0.14),
        "leaf_light": wk.make_mat("SR2_LeafLight", wk.hex_lin("#72DF64"), rough=0.40, subsurf=0.18),
        "trunk": wk.make_mat("SR2_Trunk", wk.hex_lin("#8E5A3C"), rough=0.68),
        "pastel_coral": wk.make_mat("SR2_PCoral", wk.hex_lin("#F28868"), rough=0.38, coat=0.12),
        "pastel_blue": wk.make_mat("SR2_PBlue", wk.hex_lin("#5596FF"), rough=0.34, coat=0.12),
        "berry_coral": wk.make_mat("SR2_BerryC", wk.hex_lin("#FF7D59"), rough=0.25, coat=0.4),
        "berry_gold": wk.make_mat("SR2_BerryG", wk.hex_lin("#FFD856"), rough=0.22, coat=0.4),
        "flower_white": wk.make_mat("SR2_FlowerW", wk.hex_lin("#FFFDF6"), rough=0.42),
        "blue_emit": wk.make_mat("SR2_BlueEmit", wk.hex_lin("#2D76FF"), rough=0.15, coat=0.8, emit=wk.hex_lin("#3682FF"), emit_strength=3.0),
        "gold_emit": wk.make_mat("SR2_GoldEmit", wk.hex_lin("#FFB844"), rough=0.14, metal=0.25, coat=0.8, emit=wk.hex_lin("#FFB038"), emit_strength=2.6),
        "red_emit": wk.make_mat("SR2_RedEmit", wk.hex_lin("#FF2F44"), rough=0.10, emit=wk.hex_lin("#FF283E"), emit_strength=6.2),
        "mint_emit": wk.make_mat("SR2_MintEmit", wk.hex_lin("#24D484"), rough=0.15, emit=wk.hex_lin("#24E08C"), emit_strength=3.6),
    }

    # =========================================================================
    # ISLAND 1: LUSH SUNLIT SKY-GARDEN BRIDGE (Y = -2.2 .. 15.8, Z = 0.0)
    # =========================================================================
    add_sculpted_island("Isl1", -2.2, 15.8, 0.0, w=5.6, depth=2.8, mats=mats, seed=11, runway=True)
    for ry in (2.2, 5.4, 8.6, 11.8):
        wk.add_rbox(f"Chev1_{ry}", size=(1.05, 0.20, 0.03), bevel=0.008, loc=(0, ry, 0.068), mat=mats["blue_emit"])

    # Sculpted curved stone archway + festive pennants!
    add_sculpted_archway("GardenArch1", 8.8, 0.0, mats=mats)

    # Handcrafted Broadleaf & Tiered Pine Trees + Bushes & Wildflowers along Island 1!
    add_broadleaf_tree("Tree1L", (-2.05, 3.0, 0.0), scale=0.86, seed=101, mats=mats)
    add_tiered_pine("Pine1R", (2.10, 4.8, 0.0), scale=0.88, seed=102, mats=mats)
    add_tiered_pine("Pine1L2", (-2.12, 11.4, 0.0), scale=0.92, seed=103, mats=mats)
    add_broadleaf_tree("Tree1R2", (2.10, 12.2, 0.0), scale=0.84, seed=104, mats=mats)
    add_bush_and_flowers("Bush1A", (-2.10, 6.2, 0.0), scale=0.95, seed=201, mats=mats)
    add_bush_and_flowers("Bush1B", (2.05, 1.5, 0.0), scale=0.90, seed=202, mats=mats)
    add_bush_and_flowers("Bush1C", (-2.05, 13.8, 0.0), scale=0.85, seed=203, mats=mats)

    # Mega Spring Boost Pad at end of Island 1 (Y = 14.3, Z = 0.0)
    spring_root = bpy.data.objects.new("SpringPad", None)
    bpy.context.collection.objects.link(spring_root)
    spring_root.location = Vector((0.0, 14.3, 0.04))
    wk.add_rbox("SprBase", size=(2.05, 2.05, 0.22), bevel=0.05, loc=(0, 0, 0.11), mat=mats["charcoal"], parent=spring_root)
    spring_top = bpy.data.objects.new("SprTop", None)
    bpy.context.collection.objects.link(spring_top)
    spring_top.parent = spring_root
    spring_top.location = Vector((0, 0, 0.36))
    wk.add_rbox("SprPlate", size=(1.72, 1.72, 0.18), bevel=0.045, loc=(0, 0, 0), mat=mats["pastel_coral"], parent=spring_top)
    wk.add_img_plane("SprDecal", TEX_DIR / "pad_boost.png", w=1.48, h=1.48, strength=1.18, loc=(0, 0, 0.095), parent=spring_top)
    spr_ring = wk.add_torus("SprRing", major=1.15, minor=0.045, loc=(0, 0, 0.22), mat=mats["gold_emit"], parent=spring_root)

    # =========================================================================
    # LIVING SATELLITE FLOATING MINI-ISLANDS + SPINNING WINDMILL FOR 3D DEPTH!
    # =========================================================================
    # Hero Left Windmill Islet (cleanly framed inside Beat 2 right-third & visible in Beat 1/3!)
    add_satellite_islet("SatWindmill", (-8.4, 17.6, 1.5), radius=3.0, depth=4.0, mats=mats, seed=301)
    _, windmill_rotor = add_windmill("SkyWindmill", (-8.8, 17.8, 1.5), mats=mats)
    add_broadleaf_tree("SatWTree", (-6.7, 16.4, 1.5), scale=0.84, seed=302, mats=mats)
    add_bush_and_flowers("SatWBush", (-7.1, 19.1, 1.5), scale=1.0, seed=303, mats=mats)

    # Right & Far Parallax Floating Islets with lush sculpted trees!
    add_satellite_islet("SatR1", (10.2, 9.8, -0.4), radius=2.3, depth=3.4, mats=mats, seed=310)
    add_broadleaf_tree("SatR1Tree", (10.1, 9.8, -0.4), scale=0.95, seed=311, mats=mats)

    add_satellite_islet("SatL0", (-9.8, 6.2, 0.5), radius=2.1, depth=3.0, mats=mats, seed=312)
    add_tiered_pine("SatL0Pine", (-9.8, 6.2, 0.5), scale=1.05, seed=313, mats=mats)

    add_satellite_islet("SatR2", (11.8, 25.5, 2.2), radius=2.6, depth=3.8, mats=mats, seed=314)
    add_broadleaf_tree("SatR2Tree", (11.6, 25.4, 2.2), scale=1.02, seed=315, mats=mats)
    add_tiered_pine("SatR2Pine", (12.8, 26.5, 2.2), scale=0.82, seed=316, mats=mats)

    add_satellite_islet("SatL3", (-9.6, 36.8, 3.2), radius=2.5, depth=3.6, mats=mats, seed=317)
    add_broadleaf_tree("SatL3Tree", (-9.5, 36.8, 3.2), scale=0.98, seed=318, mats=mats)

    add_satellite_islet("SatR3", (10.0, 39.5, 2.9), radius=2.4, depth=3.5, mats=mats, seed=319)
    add_tiered_pine("SatR3Pine", (9.9, 39.5, 2.9), scale=1.05, seed=320, mats=mats)

    # Distant horizon scenic islets behind Island 1 & behind Finish for rich depth!
    add_satellite_islet("SatFar1", (-11.0, -7.5, 1.5), radius=2.8, depth=4.0, mats=mats, seed=321)
    add_broadleaf_tree("SatFar1Tree", (-11.0, -7.5, 1.5), scale=1.10, seed=322, mats=mats)
    add_satellite_islet("SatFar2", (10.5, -9.0, 0.8), radius=2.5, depth=3.6, mats=mats, seed=323)
    add_tiered_pine("SatFar2Pine", (10.5, -9.0, 0.8), scale=1.12, seed=324, mats=mats)

    # =========================================================================
    # ISLAND 2: ELEVATED UPPER SKY-GARDEN TRACK (Y = 21.6 .. 47.8, Z = 2.6)
    # =========================================================================
    Z2 = 2.6
    add_sculpted_island("Isl2", 21.6, 47.8, Z2, w=5.8, depth=3.2, mats=mats, seed=22, runway=True)
    for ry in (24.5, 28.0, 35.5, 39.0):
        wk.add_rbox(f"Chev2_{ry}", size=(1.05, 0.20, 0.03), bevel=0.008, loc=(0, ry, Z2 + 0.068), mat=mats["blue_emit"])

    # Lush sculpted trees & flower bushes flanking Island 2 (carefully placed outside camera sightlines!)
    add_broadleaf_tree("Tree2L", (-2.18, 25.6, Z2), scale=0.88, seed=401, mats=mats)
    add_tiered_pine("Pine2R", (2.20, 27.6, Z2), scale=0.86, seed=402, mats=mats)
    add_tiered_pine("Pine2L2", (-2.20, 36.2, Z2), scale=0.88, seed=403, mats=mats)
    add_broadleaf_tree("Tree2R2", (2.18, 37.8, Z2), scale=0.90, seed=404, mats=mats)
    add_broadleaf_tree("Tree3L", (-2.25, 40.6, Z2), scale=0.84, seed=405, mats=mats)
    add_tiered_pine("Pine3R", (2.28, 40.5, Z2), scale=0.82, seed=406, mats=mats)
    add_bush_and_flowers("Bush2A", (2.18, 23.4, Z2), scale=0.95, seed=501, mats=mats)
    add_bush_and_flowers("Bush2B", (-2.15, 29.0, Z2), scale=0.90, seed=502, mats=mats)
    add_bush_and_flowers("Bush2C", (2.22, 34.4, Z2), scale=0.90, seed=503, mats=mats)
    add_bush_and_flowers("Bush2D", (-2.18, 45.6, Z2), scale=0.95, seed=504, mats=mats)
    add_bush_and_flowers("Bush2E", (2.18, 45.8, Z2), scale=0.95, seed=505, mats=mats)

    # =========================================================================
    # ATTACK GATE WITH SPINNING CRIMSON LASER BLADES (Y = 31.8, Z = 2.6)
    # =========================================================================
    GY = 31.8
    for gx in (-2.25, 2.25):
        wk.add_rbox(f"GateP_{gx}", size=(0.48, 0.56, 3.46), bevel=0.05, loc=(gx, GY, Z2 + 1.73), mat=mats["charcoal"])
        wk.add_rbox(f"GateGlow_{gx}", size=(0.10, 0.60, 3.20), bevel=0.02, loc=(gx * 0.88, GY, Z2 + 1.65), mat=mats["red_emit"])
    wk.add_rbox("GateHeader", size=(5.2, 0.48, 1.18), bevel=0.06, loc=(0, GY, Z2 + 4.05), mat=mats["charcoal"])
    wk.add_img_plane("GateSignF", TEX_DIR / "sign_attack.png", w=4.75, h=1.08, strength=1.22, loc=(0, GY - 0.25, Z2 + 4.05), rot=(math.radians(90), 0, 0))

    laser_rotor = bpy.data.objects.new("LaserRotor", None)
    bpy.context.collection.objects.link(laser_rotor)
    laser_rotor.location = Vector((0.0, GY, Z2 + 0.58))
    wk.add_cyl("LaserHub", radius=0.22, depth=0.28, loc=(0, 0, 0), mat=mats["alu"], parent=laser_rotor)
    wk.add_rbox("LaserBlade", size=(3.95, 0.14, 0.14), bevel=0.04, loc=(0, 0, 0), mat=mats["red_emit"], parent=laser_rotor)

    # =========================================================================
    # STADIUM FINISH PORTAL (Y = 43.2, Z = 2.6) + EMERALD RIBBON + CONFETTI!
    # =========================================================================
    FY = 43.2
    for fx in (-2.35, 2.35):
        wk.add_rbox(f"FinP_{fx}", size=(0.50, 0.55, 4.1), bevel=0.06, loc=(fx, FY, Z2 + 2.05), mat=mats["stone_a"])
        wk.add_rbox(f"FinTrim_{fx}", size=(0.12, 0.58, 3.6), bevel=0.02, loc=(fx * 0.88, FY, Z2 + 1.95), mat=mats["mint_emit"])
    wk.add_rbox("FinHeader", size=(5.45, 0.45, 1.38), bevel=0.07, loc=(0, FY, Z2 + 4.35), mat=mats["charcoal"])
    wk.add_img_plane("FinSignBack", TEX_DIR / "sign_finish.png", w=5.05, h=1.28, strength=1.24, loc=(0, FY - 0.24, Z2 + 4.35), rot=(math.radians(90), 0, 0))
    wk.add_img_plane("FinSignFront", TEX_DIR / "sign_finish.png", w=5.05, h=1.28, strength=1.24, loc=(0, FY + 0.24, Z2 + 4.35), rot=(math.radians(90), 0, math.radians(180)))

    finish_ribbon = wk.add_rbox("FinRibbon", size=(4.35, 0.05, 0.34), bevel=0.01, loc=(0, FY, Z2 + 0.72), mat=mats["mint_emit"])

    conf_mats = (mats["gold_emit"], mats["blue_emit"], mats["mint_emit"], mats["pastel_coral"])
    confetti = [wk.add_rbox(f"Conf_{k}", size=(0.24, 0.24, 0.08), bevel=0.015, loc=(0, FY, -10), mat=conf_mats[k % 4]) for k in range(24)]

    # =========================================================================
    # 15 COLLECTIBLE SPINNING 32-BIT SAPPHIRE & GOLD CRYSTALS ALONG THE COURSE!
    # =========================================================================
    crystal_specs = [
        # Island 1 runway (with crystal #3 slightly higher for Xiaoke's playful hop-step!)
        (0.0, 4.0, 0.90, 0.85), (0.0, 6.2, 0.90, 1.28), (0.0, 8.4, 1.38, 1.70), (0.0, 10.6, 0.90, 2.12),
        # High Parabolic Sky-Arc over the Gap! (Beat 2 hero visual!)
        (0.0, 15.8, 3.05, 3.22), (0.0, 17.4, 4.65, 3.50), (0.0, 19.0, 5.25, 3.78),
        (0.0, 20.6, 4.80, 4.06), (0.0, 22.1, 3.75, 4.34),
        # Island 2 approaching & leaping over Attack Gate
        (0.0, 26.5, Z2 + 0.90, 5.42), (0.0, 28.8, Z2 + 0.90, 5.85),
        (0.0, 31.8, Z2 + 2.65, 6.50),  # Right above spinning crimson laser!
        # Final Dash Crystals
        (0.0, 35.8, Z2 + 0.90, 7.25), (0.0, 38.2, Z2 + 0.90, 7.70), (0.0, 40.6, Z2 + 0.90, 8.15),
    ]
    crystals = []
    for i, (cx, cy, cz, t_collect) in enumerate(crystal_specs):
        c_obj = add_crystal(f"Crys_{i}", (cx, cy, cz), mats["gold_emit"] if i % 2 == 0 else mats["blue_emit"])
        crystals.append((c_obj, cx, cy, cz, t_collect))

    # =========================================================================
    # FLUFFY SCULPTED SUNLIT CLOUDS FLOATING IN PARALLAX
    # =========================================================================
    cloud_locs = [
        (-8.8, 4.8, 4.4, 1.45), (9.8, 12.2, 3.4, 1.55),
        (-11.2, 20.5, 6.2, 1.85), (11.5, 22.8, 5.5, 1.70),
        (-9.4, 32.0, 6.8, 1.80), (10.4, 35.5, 6.0, 1.65),
        (-8.2, 49.0, 7.2, 1.95), (8.8, 50.5, 6.6, 1.85), (0.8, 58.0, 9.2, 2.35),
    ]
    for i, (x, y, z, sc_v) in enumerate(cloud_locs):
        add_cloud(f"Cloud_{i}", (x, y, z), sc_v, mats["cloud"], seed=700 + i)

    # Sprint heel dust puffs (4) + Radial landing dust ring bursts (6) + Mid-air sparkle trail orbs (5)!
    puffs = [add_sculpted_puff(f"Dust_{i}", (0, -10, -10), (0.16, 0.16, 0.14), seed=800 + i, amp=0.10, mat=mats["cloud"], subdiv=2) for i in range(4)]
    land_ring = [add_sculpted_puff(f"LandDust_{i}", (0, -10, -10), (0.20, 0.20, 0.16), seed=820 + i, amp=0.12, mat=mats["cloud"], subdiv=2) for i in range(6)]
    sparkles = []
    for i in range(5):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.11, location=(0, -10, -10))
        sp = bpy.context.active_object
        sp.name = f"Spark_{i}"
        sp.data.materials.append(mats["gold_emit"] if i % 2 == 0 else mats["blue_emit"])
        sp.scale = Vector((0.001, 0.001, 0.001))
        sparkles.append(sp)

    # HERO MASCOT (Xiaoke) — brighter vibrant terracotta-coral material so shadows stay warm & lively!
    xiaoke = wk.build_xiaoke("Xiaoke", scale=0.90)
    m_xk = bpy.data.materials.get("Xiaoke_Coral")
    if m_xk and m_xk.use_nodes:
        bsdf = m_xk.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (*wk.hex_lin("#F27852"), 1.0)
            bsdf.inputs["Roughness"].default_value = 0.30
            if "Subsurface Weight" in bsdf.inputs:
                bsdf.inputs["Subsurface Weight"].default_value = 0.20
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = (*wk.hex_lin("#FF7D54"), 1.0)
                bsdf.inputs["Emission Strength"].default_value = 0.07

    cam, cd = wk.build_camera("MainCam", lens=34.0, fstop=4.0)

    anim_objs = [
        cam,
        xiaoke["root"],
        xiaoke["rig"],
        xiaoke["arm_l"],
        xiaoke["arm_r"],
        xiaoke["eye_l"],
        xiaoke["eye_r"],
        *xiaoke["legs"],
        spring_top,
        spr_ring,
        windmill_rotor,
        laser_rotor,
        finish_ribbon,
        *confetti,
        *puffs,
        *land_ring,
        *sparkles,
        *[c[0] for c in crystals],
    ]

    return sc, {
        "xiaoke": xiaoke,
        "cam": cam,
        "cd": cd,
        "spring_top": spring_top,
        "spr_ring": spr_ring,
        "windmill_rotor": windmill_rotor,
        "laser_rotor": laser_rotor,
        "finish_ribbon": finish_ribbon,
        "confetti": confetti,
        "puffs": puffs,
        "land_ring": land_ring,
        "sparkles": sparkles,
        "crystals": crystals,
        "anim_objs": anim_objs,
    }


def eval_xiaoke_pos(t: float) -> tuple[float, float, float]:
    """Pure position evaluator (used both for Xiaoke & for crisp lagging sparkle trail behind jumps!)."""
    Z2 = 2.6 + 0.055
    Z1 = 0.055
    if t < 2.74:
        # Beat 1 sprint with organic slight weave + playful hop-step at 1.48..1.90s!
        u = wk.seg(t, 0.0, 2.74)
        y = wk.lerp(0.2, 14.3, u)
        x = 0.18 * math.sin(t * 2.8) * (1.0 - wk.seg(t, 2.2, 2.74))
        if 1.48 <= t <= 1.90:
            hu = wk.seg(t, 1.48, 1.90)
            h, _ = ballistic_hang(hu, hang=0.22)
            z = Z1 + h * 0.92
        else:
            ph = (t * 4.2) % 1.0
            # Snappy ground-contact bounce (brief foot contact, crisp push!)
            stride = math.sin(max(0.0, (ph - 0.14) / 0.86) * math.pi) if ph > 0.14 else 0.0
            z = Z1 + stride * 0.22
        return x, y, z
    elif t < 2.90:
        # Anticipation coil on the Spring Pad!
        u = wk.seg(t, 2.74, 2.90)
        return 0.0, 14.3, Z1 + 0.34 - 0.18 * wk.eout(u)
    elif t < 4.65:
        # Beat 2: Mega Spring ballistic hang-time arc!
        u = wk.seg(t, 2.90, 4.65)
        y = wk.lerp(14.3, 23.2, u)
        h, _ = ballistic_hang(u, hang=0.28)
        z = wk.lerp(Z1 + 0.25, Z2, u) + h * 4.15
        return 0.0, y, z
    elif t < 5.94:
        # Beat 2->3 landing slide + sprint toward Attack Gate!
        dt = t - 4.65
        if dt < 0.24:
            u_s = wk.eout(dt / 0.24)
            return 0.0, wk.lerp(23.2, 24.0, u_s), Z2
        u = wk.seg(t, 4.89, 5.94)
        y = wk.lerp(24.0, 29.6, u)
        ph = (t * 4.6) % 1.0
        stride = math.sin(max(0.0, (ph - 0.14) / 0.86) * math.pi) if ph > 0.14 else 0.0
        return 0.12 * math.sin(t * 3.5) * (1.0 - wk.seg(t, 5.65, 5.94)), y, Z2 + stride * 0.22
    elif t < 6.08:
        # Crisp anticipation crouch right before Attack Gate!
        u = wk.seg(t, 5.94, 6.08)
        return 0.0, wk.lerp(29.6, 29.9, u), Z2
    elif t < 6.92:
        # Beat 3: High acrobatic ballistic leap over spinning crimson laser!
        u = wk.seg(t, 6.08, 6.92)
        h, _ = ballistic_hang(u, hang=0.26)
        return 0.0, wk.lerp(29.9, 34.5, u), Z2 + h * 2.45
    elif t < 8.65:
        # Final explosive dash into Finish Portal!
        dt = t - 6.92
        if dt < 0.18:
            return 0.0, wk.lerp(34.5, 35.1, wk.eout(dt / 0.18)), Z2
        u = wk.seg(t, 7.10, 8.65)
        y = wk.lerp(35.1, 43.4, u)
        ph = (t * 5.0) % 1.0
        stride = math.sin(max(0.0, (ph - 0.14) / 0.86) * math.pi) if ph > 0.14 else 0.0
        return 0.0, y, Z2 + stride * 0.24
    else:
        # Beat 4: Skid-stop (8.65..9.02) -> Crouch (9.02..9.22) -> ONE Big Hero Star-Jump (9.22..9.95) -> Happy Cushion Settle!
        y = wk.lerp(43.4, 44.55, wk.eout(wk.seg(t, 8.65, 9.02)))
        if t < 9.22:
            z = Z2
        elif t < 9.95:
            h, _ = ballistic_hang(wk.seg(t, 9.22, 9.95), hang=0.24)
            z = Z2 + h * 1.18
        elif t < 10.42:
            # Cute tiny celebratory bounce after landing!
            h2, _ = ballistic_hang(wk.seg(t, 10.12, 10.42), hang=0.12) if t >= 10.12 else (0.0, 0.0)
            z = Z2 + h2 * 0.26
        else:
            z = Z2
        return 0.0, y, z


def apply_t(t: float, o: dict):
    X = o["xiaoke"]
    cam, cd = o["cam"], o["cd"]
    Z2 = 2.6 + 0.055

    # Gentle living windmill rotation + brisk Attack Gate laser rotation!
    o["windmill_rotor"].rotation_euler = Euler((t * 1.35, 0.0, 0.0), "XYZ")
    o["laser_rotor"].rotation_euler = Euler((0.0, 0.0, t * 3.8 + 0.6), "XYZ")

    # Spin & collect 32-BIT diamond crystals with juicy pop!
    for c_obj, cx, cy, cz, t_col in o["crystals"]:
        c_obj.rotation_euler = Euler((0.15 * math.sin(t * 3.0 + cy), 0.0, t * 3.6 + cy), "XYZ")
        if t < t_col:
            c_obj.location = Vector((cx, cy, cz + 0.13 * math.sin(t * 4.5 + cy)))
            c_obj.scale = Vector((1.0, 1.0, 1.0))
        elif t < t_col + 0.20:
            u = (t - t_col) / 0.20
            sc_c = max(0.001, (1.0 + 0.55 * math.sin(u * math.pi)) * (1.0 - u))
            c_obj.location = Vector((cx, cy, cz + u * 1.15))
            c_obj.scale = Vector((sc_c, sc_c, sc_c))
        else:
            c_obj.scale = Vector((0.001, 0.001, 0.001))

    # Spring Pad coil down (2.74..2.90) -> explosive rebound (2.90..3.35) + golden shockwave ring!
    if 2.74 <= t < 2.90:
        u = wk.eout(wk.seg(t, 2.74, 2.90))
        o["spring_top"].location.z = 0.36 - 0.18 * u
        o["spr_ring"].scale = Vector((1.0, 1.0, 1.0))
        o["spr_ring"].location.z = 0.22
    elif 2.90 <= t <= 3.38:
        dt = t - 2.90
        o["spring_top"].location.z = 0.36 + 0.28 * math.sin(min(1.0, dt / 0.22) * math.pi) * math.exp(-dt * 4.5)
        ru = wk.seg(t, 2.90, 3.32)
        sr = 1.0 + 1.45 * wk.eout(ru)
        sz = max(0.001, 1.0 - ru)
        o["spr_ring"].scale = Vector((sr, sr, sz))
        o["spr_ring"].location.z = 0.22 + ru * 0.65
    else:
        o["spring_top"].location.z = 0.36
        o["spr_ring"].scale = Vector((1.0, 1.0, 1.0))
        o["spr_ring"].location.z = 0.22

    # Finish Ribbon burst + clean vanish!
    if t < 8.65:
        o["finish_ribbon"].location = Vector((0, 43.2, 2.6 + 0.72))
        o["finish_ribbon"].scale = Vector((1.0, 1.0, 1.0))
    elif t < 8.85:
        ru = wk.seg(t, 8.65, 8.85)
        o["finish_ribbon"].location = Vector((0, 43.2, 2.6 + 0.72))
        o["finish_ribbon"].scale = Vector((1.0 + ru * 0.45, 1.0, max(0.001, 1.0 - ru)))
    else:
        o["finish_ribbon"].location = Vector((0, 43.2, -20.0))
        o["finish_ribbon"].scale = Vector((0.001, 0.001, 0.001))

    # Celebratory Confetti Explosion!
    for k, cf in enumerate(o["confetti"]):
        if t >= 8.65:
            u = wk.seg(t, 8.65, 10.67)
            ang = k * (math.tau / 24.0) + (k % 3) * 0.22
            rad = 0.35 + (1.9 + (k % 5) * 0.70) * wk.eout(u)
            h_arc = (1.8 + (k % 5) * 0.55) * math.sin(min(1.0, u * 1.12) * math.pi * 0.85) + 0.65
            cf.location = Vector((math.cos(ang) * rad, 43.4 + math.sin(ang) * rad * 0.68, 2.6 + 0.85 + h_arc))
            cf.rotation_euler = Euler((u * 12.0 + k, u * 9.0, k * 1.3), "XYZ")
            sc_f = max(0.001, 1.0 - max(0.0, (u - 0.74) / 0.26))
            cf.scale = Vector((sc_f, sc_f, sc_f))
        else:
            cf.scale = Vector((0.001, 0.001, 0.001))

    # =========================================================================
    # XIAOKE ORGANIC DISNEY-PHYSICS ACTING (Anticipation -> Launch -> Hang -> Dive -> Impact!)
    # =========================================================================
    xk_x, xk_y, xk_z = eval_xiaoke_pos(t)
    yaw = math.pi
    sq, tilt, pitch = 1.0, 0.0, 0.0
    arm_l, arm_r, arm_lf, arm_rf = 0.35, 0.35, 0.0, 0.0
    leg_mode, leg_phase, airborne, blink = "run", 0.0, 0.0, 0.0
    sprinting = False
    sparkle_on = False

    if t < 2.74:
        # BEAT 1: Lively sprint + playful hop-step at 1.48..1.90s!
        if 1.36 <= t < 1.48:
            # Tiny anticipation dip before hop-step!
            u = wk.seg(t, 1.36, 1.48)
            sq = wk.lerp(1.0, 0.76, wk.eout(u))
            pitch = 0.14 * u
            arm_l = arm_r = -0.15
            arm_lf = arm_rf = -0.55 * u
            leg_mode = "crouch"
        elif 1.48 <= t <= 1.90:
            hu = wk.seg(t, 1.48, 1.90)
            _, vn = ballistic_hang(hu, hang=0.22)
            sq = jump_squash_from_vel(hu, vn, launch_stretch=0.26, fall_stretch=0.18, apex_tuck=0.94)
            pitch = -0.22 * vn
            tilt = 0.14 * math.sin(hu * math.pi)
            arm_l = 0.85
            arm_r = 0.70
            leg_mode = "launch" if hu < 0.35 else "flutter"
            leg_phase = t * 32.0
            airborne = math.sin(hu * math.pi)
        elif 1.90 < t < 2.08:
            dt = t - 1.90
            sq = damped_land_squash(dt, depth=0.24, freq=26.0, decay=11.0)
            pitch = -0.10
            leg_mode = "run"
            leg_phase = t * 24.0
            sprinting = True
        else:
            ph = (t * 4.2) % 1.0
            sq = 0.88 if ph < 0.14 else (0.94 + 0.16 * math.sin(((ph - 0.14) / 0.86) * math.pi))
            pitch = -0.16
            tilt = 0.10 * math.sin(t * 13.0)
            arm_l = 0.30 + 0.35 * math.sin(t * 13.0)
            arm_r = 0.30 - 0.35 * math.sin(t * 13.0)
            arm_lf = 0.55 * math.sin(t * 13.0)
            arm_rf = -0.55 * math.sin(t * 13.0)
            leg_mode = "run"
            leg_phase = t * 26.0
            sprinting = True

    elif t < 2.90:
        # ANTICIPATION: Deep elastic coil on the Mega Spring Pad!
        u = wk.eout(wk.seg(t, 2.74, 2.90))
        sq = wk.lerp(0.95, 0.58, u)
        pitch = 0.24 * u
        arm_l = arm_r = -0.25 * u
        arm_lf = arm_rf = -0.70 * u
        leg_mode = "crouch"

    elif t < 4.65:
        # BEAT 2: MEGA SPRING LAUNCH -> HANG-TIME FLUTTER & GLANCE -> ACCELERATING DIVE!
        u = wk.seg(t, 2.90, 4.65)
        _, vn = ballistic_hang(u, hang=0.28)
        sq = jump_squash_from_vel(u, vn, launch_stretch=0.34, fall_stretch=0.24, apex_tuck=0.93)
        # Smooth nose pitch following real trajectory tangent!
        pitch = -0.34 * vn
        # Joyful front-3/4 glance & slight airborne bank toward camera at apex!
        apex_env = math.sin(u * math.pi) ** 1.2
        yaw = math.pi - 0.54 * apex_env
        tilt = -0.18 * math.sin(u * math.tau) * apex_env
        # Secondary arm drag: rocket up on launch, float wide/joyful at apex, flare out on descent!
        arm_l = 0.95 + 0.18 * math.sin(t * 14.0) * apex_env
        arm_r = 0.95 - 0.18 * math.sin(t * 14.0) * apex_env
        arm_lf = -0.35 * vn
        arm_rf = -0.35 * vn
        leg_mode = "launch" if u < 0.24 else ("flutter" if u < 0.76 else "launch")
        leg_phase = t * 34.0
        airborne = min(1.0, math.sin(u * math.pi) * 2.2)
        sparkle_on = True

    elif t < 5.94:
        # HERO LANDING IMPACT SQUASH + REBOUND -> SPRINT TO ATTACK GATE!
        dt = t - 4.65
        if dt < 0.28:
            sq = damped_land_squash(dt, depth=0.40, freq=22.0, decay=8.8)
            pitch = 0.22 * math.exp(-dt * 9.0) - 0.14 * (1.0 - math.exp(-dt * 9.0))
            arm_l = arm_r = 0.65 * math.exp(-dt * 8.0) + 0.25
            leg_mode = "crouch" if dt < 0.14 else "run"
            leg_phase = t * 24.0
        else:
            ph = (t * 4.6) % 1.0
            sq = 0.88 if ph < 0.14 else (0.94 + 0.16 * math.sin(((ph - 0.14) / 0.86) * math.pi))
            pitch = -0.17
            tilt = 0.10 * math.sin(t * 14.5)
            arm_l = 0.35 + 0.40 * math.sin(t * 14.5)
            arm_r = 0.35 - 0.40 * math.sin(t * 14.5)
            arm_lf = 0.60 * math.sin(t * 14.5)
            arm_rf = -0.60 * math.sin(t * 14.5)
            leg_mode = "run"
            leg_phase = t * 28.0
            sprinting = True

    elif t < 6.08:
        # CRISP ANTICIPATION CROUCH BEFORE LASER LEAP!
        u = wk.eout(wk.seg(t, 5.94, 6.08))
        sq = wk.lerp(0.95, 0.62, u)
        pitch = 0.26 * u
        arm_l = arm_r = -0.20 * u
        arm_lf = arm_rf = -0.75 * u
        leg_mode = "crouch"

    elif t < 6.92:
        # BEAT 3: ACROBATIC TUCKED 360° FRONT-FLIP + 360° TWIST OVER CRIMSON LASER!
        u = wk.seg(t, 6.08, 6.92)
        _, vn = ballistic_hang(u, hang=0.26)
        sq = jump_squash_from_vel(u, vn, launch_stretch=0.32, fall_stretch=0.24, apex_tuck=0.90)
        # Smooth eased 360° somersault pitch + 360° yaw twist right around Xiaoke's tummy center!
        flip_u = wk.eio(wk.seg(u, 0.12, 0.86))
        pitch = -0.25 * vn - flip_u * math.tau
        yaw = math.pi + wk.eio(u) * math.tau
        arm_l = arm_r = 0.95 if (u < 0.18 or u > 0.82) else 0.35
        arm_lf = arm_rf = 0.45 if (0.18 <= u <= 0.82) else -0.35 * vn
        leg_mode = "launch" if u < 0.16 else ("tuck" if u < 0.82 else "launch")
        airborne = min(1.0, math.sin(u * math.pi) * 2.6)
        sparkle_on = True

    elif t < 8.65:
        # SNAPPY LANDING REBOUND -> EXPLOSIVE FINAL DASH!
        dt = t - 6.92
        if dt < 0.22:
            sq = damped_land_squash(dt, depth=0.36, freq=25.0, decay=10.0)
            pitch = 0.18 * math.exp(-dt * 11.0) - 0.16
            arm_l = arm_r = 0.55
            leg_mode = "crouch" if dt < 0.10 else "run"
            leg_phase = t * 28.0
        else:
            ph = (t * 5.0) % 1.0
            sq = 0.88 if ph < 0.14 else (0.94 + 0.18 * math.sin(((ph - 0.14) / 0.86) * math.pi))
            pitch = -0.18
            tilt = 0.11 * math.sin(t * 16.0)
            arm_l = 0.45 + 0.42 * math.sin(t * 16.0)
            arm_r = 0.45 - 0.42 * math.sin(t * 16.0)
            arm_lf = 0.65 * math.sin(t * 16.0)
            arm_rf = -0.65 * math.sin(t * 16.0)
            leg_mode = "run"
            leg_phase = t * 30.0
            sprinting = True

    else:
        # BEAT 4: RIBBON BURST SKID-STOP -> CROUCH -> ONE EXUBERANT STAR-JUMP -> CUSHIONED SETTLE & DOUBLE BLINK!
        if t < 9.02:
            # Playful skid-stop leaning back!
            u = wk.seg(t, 8.65, 9.02)
            sq = wk.lerp(0.92, 0.86, math.sin(u * math.pi))
            pitch = -0.26 * math.sin(u * math.pi)
            arm_l = arm_r = 0.85
            leg_mode = "skid"
            sprinting = True
        elif t < 9.22:
            # Quick joyful anticipation crouch before star-jump!
            u = wk.eout(wk.seg(t, 9.02, 9.22))
            sq = wk.lerp(1.0, 0.64, u)
            pitch = 0.20 * u
            arm_l = arm_r = -0.22 * u
            arm_lf = arm_rf = -0.60 * u
            leg_mode = "crouch"
        elif t < 9.95:
            # BIG EXUBERANT HERO STAR-JUMP!
            u = wk.seg(t, 9.22, 9.95)
            _, vn = ballistic_hang(u, hang=0.24)
            sq = jump_squash_from_vel(u, vn, launch_stretch=0.30, fall_stretch=0.22, apex_tuck=0.95)
            yaw = math.pi + 0.14 * math.sin(u * math.tau)
            tilt = 0.12 * math.sin(u * math.pi)
            pitch = -0.14 * vn
            arm_l = 1.05 + 0.18 * math.sin(t * 18.0)
            arm_r = 1.05 - 0.18 * math.sin(t * 18.0)
            leg_mode = "launch" if u < 0.20 else "star"
            leg_phase = t * 24.0
            airborne = min(1.0, math.sin(u * math.pi) * 2.4)
        else:
            # Cushioned elastic landing + happy tiny bounce + adorable double blink!
            dt = t - 9.95
            sq = damped_land_squash(dt, depth=0.34, freq=22.0, decay=9.0)
            yaw = math.pi + 0.08 * math.sin(dt * 6.0)
            tilt = 0.06 * math.sin(dt * 8.0)
            arm_l = 0.78 + 0.25 * math.sin(dt * 12.0)
            arm_r = 0.95 + 0.28 * math.cos(dt * 14.0)
            leg_mode = "crouch" if dt < 0.10 else "idle"
            blink = 1.0 if ((10.16 < t < 10.26) or (10.42 < t < 10.52)) else 0.0

    pose_xiaoke_expressive(
        X,
        loc=(xk_x, xk_y, xk_z),
        yaw=yaw,
        squash=sq,
        tilt=tilt,
        pitch=pitch,
        arm_l_lift=arm_l,
        arm_r_lift=arm_r,
        arm_l_fwd=arm_lf,
        arm_r_fwd=arm_rf,
        leg_mode=leg_mode,
        leg_phase=leg_phase,
        airborne=airborne,
        blink=blink,
        scale=0.90,
    )

    # Sprint/skid dust puffs behind heels
    for i, pf in enumerate(o["puffs"]):
        if sprinting:
            ph = (t * 4.4 + i * 0.25) % 1.0
            pf.location = Vector((xk_x + (i % 2 - 0.5) * 0.45, xk_y - 0.55 - ph * 1.15, (2.65 if xk_y > 20 else 0.14) + ph * 0.36))
            s_p = max(0.001, (1.0 - ph) * 1.05)
            pf.scale = Vector((s_p, s_p, s_p))
        else:
            pf.scale = Vector((0.001, 0.001, 0.001))

    # Radial landing dust-ring burst at EVERY big landing (4.65s, 6.92s, 9.95s)!
    land_events = [
        (4.65, 23.2, Z2),
        (6.92, 34.5, Z2),
        (9.95, 44.55, Z2),
    ]
    active_land = None
    for lt0, ly0, lz0 in land_events:
        if lt0 <= t < lt0 + 0.36:
            active_land = ((t - lt0) / 0.36, ly0, lz0)
            break
    for i, dp in enumerate(o["land_ring"]):
        if active_land is not None:
            lu, ly0, lz0 = active_land
            ang = i * (math.tau / 6.0) + 0.3
            rad = 0.28 + 1.15 * wk.eout(lu)
            dp.location = Vector((math.cos(ang) * rad, ly0 + math.sin(ang) * rad, lz0 + 0.10 + lu * 0.34))
            sd = max(0.001, (1.0 - lu) * 1.25)
            dp.scale = Vector((sd, sd, sd))
        else:
            dp.scale = Vector((0.001, 0.001, 0.001))

    # Sparkling mid-air energy trail orbs behind Xiaoke during big jumps!
    for i, sp in enumerate(o["sparkles"]):
        if sparkle_on:
            t_lag = max(0.0, t - (i + 1) * 0.055)
            sx, sy, sz = eval_xiaoke_pos(t_lag)
            sp.location = Vector((sx + math.sin(t * 9.0 + i * 1.7) * 0.20, sy, sz + 0.42 + math.cos(t * 8.0 + i) * 0.14))
            ss = max(0.001, (1.0 - i / 5.5) * 0.95)
            sp.scale = Vector((ss, ss, ss))
            sp.rotation_euler = Euler((t * 5.0 + i, t * 4.0, i), "XYZ")
        else:
            sp.scale = Vector((0.001, 0.001, 0.001))

    # =========================================================================
    # DYNAMIC 3D GAME CAMERA (With Spring-Lag Elevation So Jumps Feel Weighty!)
    # =========================================================================
    shk = cam_shake(t)
    if t < 2.85:
        # Beat 1: Crisp 3rd-person follow-cam — steady horizon height so hop-step visibly pops!
        c_loc = Vector((1.15, xk_y - 5.75, 2.85 + xk_z * 0.25)) + shk
        c_tgt = Vector((0.0, xk_y + 5.2, 1.18)) + shk * 0.3
        wk.set_cam(cam, cd, c_loc, c_tgt, lens=31.0, fstop=4.8)
    elif t < 5.05:
        # Beat 2: Hero Front-3/4 Sky-Arc Camera framing Xiaoke + crystals + lush Island 1/2 + FULL spinning Windmill Islet!
        u = wk.eio(wk.seg(t, 2.85, 5.05))
        c_loc = Vector((wk.lerp(5.85, 4.85, u), wk.lerp(24.9, 27.6, u), wk.lerp(5.65, 6.20, u))) + shk
        c_tgt = Vector((-1.15, xk_y - 0.8, 1.95 + xk_z * 0.52)) + shk * 0.3
        wk.set_cam(cam, cd, c_loc, c_tgt, lens=26.5, fstop=4.8)
    elif t < 7.90:
        # Beat 3: Action Chase framing FULL Attack Gate + spinning crimson laser + 360° tucked flip + lush trees!
        u = wk.eio(wk.seg(t, 5.05, 7.90))
        c_loc = Vector((wk.lerp(1.25, 0.88, u), xk_y - 9.35, 2.6 + 3.05 + (xk_z - Z2) * 0.25)) + shk
        c_tgt = Vector((0.0, max(xk_y + 1.8, 31.8), 2.6 + 2.42)) + shk * 0.35
        wk.set_cam(cam, cd, c_loc, c_tgt, lens=30.0, fstop=4.8)
    else:
        # Beat 4: Exhilarating Front-3/4 Victory Camera framing FULL Finish Portal + lush island + confetti + Star-Jump!
        u = wk.eout(wk.seg(t, 7.90, 9.65))
        c_loc = Vector((wk.lerp(2.25, 1.45, u), wk.lerp(52.8, 54.6, u), 2.6 + wk.lerp(2.95, 3.30, u))) + shk
        c_tgt = Vector((0.0, 43.4, 2.6 + 2.38)) + shk * 0.3
        wk.set_cam(cam, cd, c_loc, c_tgt, lens=34.0, fstop=4.8)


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

    # Half-frame cut guards at exact camera cuts (2.85, 5.05, 7.90s) so EEVEE Motion Blur never smears cuts!
    for cut_t in (2.85, 5.05, 7.90):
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
                print(f"[SKYRUN-3D] rendered {f + 1}/{total}", flush=True)


if __name__ == "__main__":
    main()
