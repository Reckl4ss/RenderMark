"""Demo 09 v2 (Pixar/Nintendo Ballistic Physics Edition!): 《XIAOKE ATELIER 3D》
Upgraded to Demo 02 (Xiaoke Sky Run v2) kinetic animation standard:
  - True EEVEE Motion Blur (shutter 0.42)
  - Non-linear ballistic_hang jump arcs (crisp 0.38-0.68s real-gravity hops — ZERO slow-motion!)
  - Velocity-driven squash & stretch (jump_squash_from_vel) + juicy elastic damped_land_squash
  - Center-of-mass mid-air 360° tucked somersaults (pose_xiaoke_expressive) + 7 leg acting modes
  - Camera impact shake (cam_shake), radial 3D dust-puff rings on every landing, & sparkling flight trail
  - 9 tightly choreographed 120 BPM kinetic actions across 10.67 s (320 frames @ 30 fps)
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

import bpy
from mathutils import Euler, Matrix, Vector
import world_kit as wk

CHECK_FRAMES = [
    ("s1", 26),   # t=0.87s: Mid-air tucked 360° spring launch over C-O-D-E!
    ("s2", 118),  # t=3.93s: High-speed sprint & compass whip with fanning Bauhaus blades!
    ("s3", 169),  # t=5.63s: Exact heavy 32-BIT brass seal stamp SLAM + shockwave + confetti!
    ("s4", 272),  # t=9.07s: Hero sweeping diorama showcase + joyful star-wave!
]

# Exact micro-shake impulses synced to every physical impact!
SHAKE_HITS = [
    (0.50, 0.06, 0.16),  # Explosive brass spring launch
    (1.02, 0.09, 0.18),  # Block C snap slam
    (1.56, 0.08, 0.16),  # Block O snap slam
    (2.08, 0.08, 0.16),  # Block D snap slam
    (2.62, 0.10, 0.20),  # Block E final alignment slam
    (5.52, 0.24, 0.42),  # HERO 32-BIT brass seal press SLAM!
    (6.62, 0.07, 0.16),  # Celebratory dismount landing
]

# Radial dust-puff burst triggers (time, x, y, z)
DUST_HITS = [
    (1.02, -2.10, -0.55, 1.48),
    (1.56, -0.80, -0.55, 1.48),
    (2.08,  0.50, -0.55, 1.48),
    (2.62,  1.80, -0.55, 1.48),
    (5.60,  4.00, -0.30, 0.34),
    (6.62,  2.58, -2.02, 0.10),
]


def cam_shake(t: float) -> Vector:
    sx = sz = 0.0
    for t0, amp, dur in SHAKE_HITS:
        if t0 <= t < t0 + dur:
            u = (t - t0) / dur
            env = math.exp(-u * 6.0)
            sx += math.sin(u * 48.0) * amp * env
            sz += math.cos(u * 40.0) * amp * 0.78 * env
    return Vector((sx, 0.0, sz))


def ballistic_hang(u: float, hang: float = 0.22) -> tuple[float, float]:
    """Crisp real-gravity ballistic parabola (0->1->0) with expressive apex hang-time."""
    u = wk.clamp(u)
    uw = u - hang * math.sin(2.0 * math.pi * u) / (2.0 * math.pi)
    duw = 1.0 - hang * math.cos(2.0 * math.pi * u)
    h = 4.0 * uw * (1.0 - uw)
    dh = 4.0 * (1.0 - 2.0 * uw) * duw
    v_norm = wk.clamp(dh / (4.0 * (1.0 - hang + 1e-6)), -1.15, 1.15)
    return h, v_norm


def jump_squash_from_vel(u: float, v_norm: float, launch_stretch: float = 0.30, fall_stretch: float = 0.24, apex_tuck: float = 0.91) -> float:
    sp = abs(v_norm)
    if v_norm >= 0.0:
        return wk.lerp(apex_tuck, 1.0 + launch_stretch, sp ** 1.15)
    return wk.lerp(apex_tuck, 1.0 + fall_stretch, sp ** 1.15)


def damped_land_squash(dt: float, depth: float = 0.36, freq: float = 24.0, decay: float = 10.0) -> float:
    if dt < 0.0:
        return 1.0
    impact = math.sin(min(1.0, dt / 0.042) * math.pi * 0.5)
    return 1.0 - depth * impact * math.cos(max(0.0, dt - 0.042) * freq) * math.exp(-max(0.0, dt - 0.042) * decay)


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
    scale: float = 1.04,
):
    X["root"].location = Vector(loc)
    X["root"].rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
    X["root"].scale = Vector((scale, scale, scale))

    sq = max(0.54, min(1.40, squash))
    sy = 1.0 / math.sqrt(sq)
    X["rig"].scale = Vector((sy, sy, sq))

    rot_e = Euler((pitch, tilt, 0.0), "XYZ")
    X["rig"].rotation_euler = rot_e
    pivot_h = 0.52 * wk.clamp(airborne)
    if pivot_h > 1e-4:
        piv = Vector((0.0, 0.0, pivot_h))
        X["rig"].location = piv - (rot_e.to_matrix() @ piv)
    else:
        X["rig"].location = Vector((0.0, 0.0, 0.0))

    X["arm_l"].location = Vector((-0.54 - abs(arm_l_lift) * 0.03, -arm_l_fwd * 0.08, 0.56 + arm_l_lift * 0.14))
    X["arm_r"].location = Vector((0.54 + abs(arm_r_lift) * 0.03, -arm_r_fwd * 0.08, 0.56 + arm_r_lift * 0.14))
    X["arm_l"].rotation_euler = Euler((arm_l_fwd * 0.58, -arm_l_lift * 0.70, 0.0), "XYZ")
    X["arm_r"].rotation_euler = Euler((arm_r_fwd * 0.58, arm_r_lift * 0.70, 0.0), "XYZ")

    xs = (-0.34, -0.12, 0.12, 0.34)
    for idx, leg in enumerate(X["legs"]):
        lx = xs[idx]
        side = -1.0 if idx < 2 else 1.0
        if leg_mode == "run":
            ph = leg_phase + idx * 1.57
            s, c = math.sin(ph), math.cos(ph)
            leg.location = Vector((lx, s * 0.09, 0.14 + max(0.0, c) * 0.08))
            leg.rotation_euler = Euler((s * 0.58, 0.0, 0.0), "XYZ")
        elif leg_mode == "crouch":
            leg.location = Vector((lx + side * 0.04, 0.02, 0.15))
            leg.rotation_euler = Euler((-0.20, side * 0.26, 0.0), "XYZ")
        elif leg_mode == "launch":
            leg.location = Vector((lx * 0.92, 0.08, 0.10))
            leg.rotation_euler = Euler((0.52, -side * 0.10, 0.0), "XYZ")
        elif leg_mode == "flutter":
            ph = leg_phase + idx * 1.65
            s = math.sin(ph)
            leg.location = Vector((lx + side * 0.02, s * 0.09, 0.17 + abs(s) * 0.06))
            leg.rotation_euler = Euler((s * 0.72 - 0.15, side * 0.14, 0.0), "XYZ")
        elif leg_mode == "tuck":
            leg.location = Vector((lx * 0.90, -0.07, 0.23))
            leg.rotation_euler = Euler((-0.82, side * 0.08, 0.0), "XYZ")
        elif leg_mode == "skid":
            leg.location = Vector((lx + side * 0.02, -0.09, 0.14))
            leg.rotation_euler = Euler((-0.48, side * 0.14, 0.0), "XYZ")
        elif leg_mode == "star":
            ph = leg_phase + idx * 1.4
            leg.location = Vector((lx + side * 0.06, math.sin(ph) * 0.05, 0.16))
            leg.rotation_euler = Euler((math.sin(ph) * 0.35, side * 0.42, 0.0), "XYZ")
        else:
            leg.location = Vector((lx, 0.0, 0.14))
            leg.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")

    ey_sc = max(0.12, 1.0 - blink * 0.88)
    X["eye_l"].scale = Vector((1.0, 1.0, ey_sc))
    X["eye_r"].scale = Vector((1.0, 1.0, ey_sc))


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", type=str, default=str(PREVIEW_DIR))
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--res", type=str, default="1920x1080")
    ap.add_argument("--schedule", type=str, default="")
    return ap.parse_args(argv)


def link_parent(obj, parent, local_loc=(0, 0, 0), local_rot=(0, 0, 0)):
    obj.parent = parent
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.location = Vector(local_loc)
    obj.rotation_euler = Euler(local_rot, "XYZ")


def make_tex_pbr(name, png_path: Path, rough=0.35, metal=0.0, coat=0.18):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(png_path))
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    return m


def add_uv_plane(name, w, h, loc, rot, mat, parent=None, no_shadow=False):
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, 0))
    o = bpy.context.active_object
    o.name = name
    o.scale = (w, h, 1.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    if no_shadow:
        wk.no_light(o)
    if parent:
        link_parent(o, parent, loc, rot)
    else:
        o.location = Vector(loc)
        o.rotation_euler = Euler(rot, "XYZ")
    return o


def eval_xiaoke_state(t: float, spring_x: float, spring_y: float, press_x: float, press_y: float, st_z: float):
    """Pure deterministic Pixar/Nintendo state machine for 3D Xiaoke (returns pos, yaw, squash, tilt, pitch, arms, leg_mode, leg_phase, airborne)."""
    # Block top Z = 1.46
    top_z = 1.46
    px_s, py_s = press_x + 0.35, press_y - 0.15

    # 1) 0.00-0.32s: Energetic run-in onto helical brass spring!
    if t < 0.32:
        u = wk.eout(t / 0.32)
        x = wk.lerp(spring_x - 1.55, spring_x, u)
        z = wk.lerp(0.06, 0.88, u) + math.sin(u * math.pi) * 0.42
        return (x, spring_y, z), math.radians(78), 1.06, -0.14, 0.15, 0.5, 0.5, 0.6 * math.sin(t * 24), -0.6 * math.sin(t * 24), "run", t * 24.0, 0.4

    # 2) 0.32-0.50s: Deep coiled anticipation crouch on brass spring!
    if t < 0.50:
        u = wk.seg(t, 0.32, 0.50)
        sq = wk.lerp(1.0, 0.62, math.sin(u * math.pi * 0.65))
        spr_z = 0.20 + 0.62 * (1.0 - 0.48 * math.sin(u * math.pi * 0.85)) + 0.08
        return (spring_x, spring_y, spr_z), math.radians(65), sq, 0.0, 0.22 * u, -0.35, -0.35, -0.75, -0.75, "crouch", 0.0, 0.0

    # 3) 0.50-1.02s: EXPLOSIVE 0.52s BALLISTIC LAUNCH + TUCKED 360° FRONT-FLIP onto Block C (-2.10)!
    if t < 1.02:
        u = wk.seg(t, 0.50, 1.02)
        h, vn = ballistic_hang(u, hang=0.22)
        x = wk.lerp(spring_x, -2.10, u)
        z = wk.lerp(0.75, top_z, u) + h * 1.48
        sq = jump_squash_from_vel(u, vn, launch_stretch=0.32, fall_stretch=0.24, apex_tuck=0.88)
        flip_u = wk.eio(wk.seg(u, 0.10, 0.88))
        tilt = flip_u * math.tau  # Crisp 360° cartwheel/front-flip along +X!
        lmode = "tuck" if (0.14 < u < 0.84) else "launch"
        return (x, -0.55, z), math.radians(48), sq, tilt, 0.0, 0.9, 0.9, 0.3, 0.3, lmode, t * 22.0, 1.0

    # 4) 1.02-1.18s: Juicy landing squash on Block C -> quick push-off!
    if t < 1.18:
        dt = t - 1.02
        sq = damped_land_squash(dt, depth=0.38, freq=28.0, decay=11.0)
        return (-2.10, -0.55, top_z), math.radians(52), sq, 0.0, 0.14, 0.2, 0.2, -0.5, -0.5, "crouch", 0.0, 0.0

    # 5) 1.18-1.56s: Snappy 0.38s hop C -> O (-0.80) with flutter kicks!
    if t < 1.56:
        u = wk.seg(t, 1.18, 1.56)
        h, vn = ballistic_hang(u, hang=0.18)
        x = wk.lerp(-2.10, -0.80, u)
        z = top_z + h * 0.95
        sq = jump_squash_from_vel(u, vn, launch_stretch=0.28, fall_stretch=0.22, apex_tuck=0.92)
        return (x, -0.55, z), math.radians(46), sq, -0.22 * vn, 0.0, 0.82, 0.82, 0.3, -0.3, "flutter", t * 28.0, 1.0

    # 6) 1.56-1.70s: Snappy rebound squash on Block O!
    if t < 1.70:
        sq = damped_land_squash(t - 1.56, depth=0.34, freq=30.0, decay=12.0)
        return (-0.80, -0.55, top_z), math.radians(44), sq, 0.0, 0.12, 0.15, 0.15, -0.45, -0.45, "crouch", 0.0, 0.0

    # 7) 1.70-2.08s: Snappy 0.38s hop O -> D (+0.50)!
    if t < 2.08:
        u = wk.seg(t, 1.70, 2.08)
        h, vn = ballistic_hang(u, hang=0.18)
        x = wk.lerp(-0.80, 0.50, u)
        z = top_z + h * 0.95
        sq = jump_squash_from_vel(u, vn, launch_stretch=0.28, fall_stretch=0.22, apex_tuck=0.92)
        return (x, -0.55, z), math.radians(38), sq, -0.22 * vn, 0.0, 0.85, 0.85, -0.3, 0.3, "flutter", t * 28.0, 1.0

    # 8) 2.08-2.22s: Snappy rebound squash on Block D!
    if t < 2.22:
        sq = damped_land_squash(t - 2.08, depth=0.34, freq=30.0, decay=12.0)
        return (0.50, -0.55, top_z), math.radians(34), sq, 0.0, 0.12, 0.15, 0.15, -0.45, -0.45, "crouch", 0.0, 0.0

    # 9) 2.22-2.62s: Snappy 0.40s hop D -> E (+1.80) with celebratory half-twist!
    if t < 2.62:
        u = wk.seg(t, 2.22, 2.62)
        h, vn = ballistic_hang(u, hang=0.20)
        x = wk.lerp(0.50, 1.80, u)
        z = top_z + h * 1.05
        sq = jump_squash_from_vel(u, vn, launch_stretch=0.30, fall_stretch=0.22, apex_tuck=0.91)
        return (x, -0.55, z), math.radians(24), sq, -0.24 * vn, 0.0, 0.92, 0.92, 0.4, 0.4, "star", t * 24.0, 1.0

    # 10) 2.62-3.15s: Crisp landing skid & surprised joyful glance back as Bauhaus blades whip open!
    if t < 3.15:
        dt = t - 2.62
        sq = damped_land_squash(dt, depth=0.36, freq=24.0, decay=9.5)
        yaw = wk.lerp(math.radians(24), math.radians(-58), wk.eio(wk.seg(dt, 0.14, 0.46)))
        return (1.80, -0.55, top_z), yaw, sq, 0.08 * math.exp(-dt * 5.0), -0.10 * math.exp(-dt * 4.0), 0.55, 0.20, 0.2, -0.2, "skid" if dt < 0.22 else "idle", 0.0, 0.0

    # 11) 3.15-3.62s: Agile reverse parkour hop E -> O (-0.80) to trigger brass compass whip!
    if t < 3.62:
        u = wk.seg(t, 3.15, 3.62)
        h, vn = ballistic_hang(u, hang=0.22)
        x = wk.lerp(1.80, -0.80, u)
        z = top_z + h * 1.18
        sq = jump_squash_from_vel(u, vn, launch_stretch=0.30, fall_stretch=0.22, apex_tuck=0.90)
        return (x, -0.55, z), math.radians(-68), sq, 0.22 * vn, 0.0, 0.85, 0.85, 0.4, -0.4, "flutter", t * 28.0, 1.0

    # 12) 3.62-4.55s: High-speed energetic sprint O -> D -> E (snappy asymmetric run + quick hop!)
    if t < 4.55:
        u = wk.seg(t, 3.62, 4.55)
        x = wk.lerp(-0.80, 1.85, wk.eio(u))
        # Subtle energetic stride bounce on every step
        step_b = abs(math.sin(u * math.pi * 6.0)) * 0.14
        sq = damped_land_squash(t - 3.62, depth=0.32, freq=26.0, decay=11.0) if (t - 3.62) < 0.16 else (1.0 + step_b * 0.45)
        swing = math.sin(t * 24.0)
        return (x, -0.55, top_z + step_b), math.radians(62), sq, -0.14, 0.16, 0.35 + 0.35 * swing, 0.35 - 0.35 * swing, 0.75 * swing, -0.75 * swing, "run", t * 24.0, 0.15

    # 13) 4.55-4.82s: Dramatic deep coiled anticipation crouch on edge of Block E targeting 32-BIT seal press!
    if t < 4.82:
        u = wk.seg(t, 4.55, 4.82)
        sq = wk.lerp(1.0, 0.60, math.sin(u * math.pi * 0.65))
        return (1.85, -0.55, top_z), math.radians(52), sq, 0.0, 0.26 * u, -0.45, -0.45, -0.85, -0.85, "crouch", 0.0, 0.0

    # 14) 4.82-5.52s: HERO 0.70s HIGH-ARC 360° TUCKED AERIAL SOMERSAULT + DIVE SLAM onto brass seal plunger!
    if t < 5.52:
        u = wk.seg(t, 4.82, 5.52)
        h, vn = ballistic_hang(u, hang=0.24)
        x = wk.lerp(1.85, px_s, u)
        y = wk.lerp(-0.55, py_s, u)
        z = wk.lerp(top_z, 3.00, u) + h * 1.35
        sq = jump_squash_from_vel(u, vn, launch_stretch=0.34, fall_stretch=0.28, apex_tuck=0.86)
        flip_u = wk.eio(wk.seg(u, 0.10, 0.86))
        tilt = flip_u * math.tau
        lmode = "tuck" if (0.12 < u < 0.84) else "launch"
        return (x, y, z), math.radians(12), sq, tilt, 0.0, 0.95, 0.95, 0.4, 0.4, lmode, t * 24.0, 1.0

    # 15) 5.52-5.98s: HEAVY IMPACT SQUASH-FREEZE riding the brass seal plunger straight down onto poster!
    if t < 5.98:
        dt = t - 5.52
        sq = damped_land_squash(dt, depth=0.44, freq=20.0, decay=7.5)
        return (px_s, py_s, st_z + 1.44), math.radians(-12), sq, 0.0, 0.14 * math.exp(-dt * 6.0), 0.75, 0.75, -0.3, -0.3, "crouch", 0.0, 0.0

    # 16) 5.98-6.62s: Exuberant 0.64s STAR-JUMP dismount off rising plunger down to front cutting mat!
    if t < 6.62:
        u = wk.seg(t, 5.98, 6.62)
        h, vn = ballistic_hang(u, hang=0.22)
        x = wk.lerp(px_s, 2.58, u)
        y = wk.lerp(py_s, -2.02, u)
        z = wk.lerp(st_z + 1.44, 0.06, u) + h * 1.15
        sq = jump_squash_from_vel(u, vn, launch_stretch=0.28, fall_stretch=0.22, apex_tuck=0.92)
        yaw = wk.lerp(math.radians(-12), math.radians(-20), u)
        return (x, y, z), yaw, sq, -0.14 * vn, 0.0, 1.05, 1.05, 0.25, 0.25, "star", t * 20.0, 1.0

    # 17) 6.62-10.67s: Juicy landing squash -> joyful spin-hop -> expressive celebratory wave + mini star-jump!
    dt = t - 6.62
    if dt < 0.26:
        sq = damped_land_squash(dt, depth=0.38, freq=24.0, decay=9.5)
        return (2.58, -2.02, 0.06), math.radians(-20), sq, 0.0, 0.08, 0.4, 0.4, 0.0, 0.0, "crouch", 0.0, 0.0

    # Joyful celebratory star-hop at t = 7.95-8.45s so ending is super lively!
    if 7.95 <= t < 8.45:
        u = wk.seg(t, 7.95, 8.45)
        h, vn = ballistic_hang(u, hang=0.20)
        sq = jump_squash_from_vel(u, vn, launch_stretch=0.26, fall_stretch=0.20, apex_tuck=0.93)
        yaw = math.radians(-18) + wk.eio(u) * math.tau
        return (2.58, -2.02, 0.06 + h * 0.78), yaw, sq, 0.0, 0.0, 1.1, 1.1, 0.2, 0.2, "star", t * 22.0, 1.0

    land2 = damped_land_squash(t - 8.45, depth=0.30, freq=24.0, decay=10.0) if (8.45 <= t < 8.85) else (1.0 + 0.04 * math.sin(t * 7.5))
    wave = math.sin(t * 14.0)
    return (2.58, -2.02, 0.06), math.radians(-18 + math.sin(t * 2.8) * 6.0), land2, 0.05 * math.sin(t * 3.5), 0.0, 0.22, 1.05 + 0.35 * wave, 0.15, 0.35, "idle", 0.0, 0.0


def build_scene(res=(1920, 1080), samples=16, motion_blur=True):
    sc = wk.reset_scene()
    bg_lin = wk.hex_lin("#EFECE4")
    wk.setup_eevee(
        sc,
        res=res,
        samples=samples,
        motion_blur=motion_blur,
        bg_color=(*bg_lin, 1.0),
        bg_strength=1.45,
        exposure=0.18,
        bloom=True,
        bloom_threshold=1.75,
        bloom_mix=-0.82,
    )
    sc.render.motion_blur_shutter = 0.42

    # ---- Tactile Bauhaus PBR Materials ----
    m_wall = wk.make_mat("WarmPlaster", wk.hex_lin("#F3EFE6"), rough=0.86)
    m_desk = wk.make_mat("BirchCreamDesk", wk.hex_lin("#EAE3D3"), rough=0.48, coat=0.12)
    m_slate = wk.make_mat("MatteSlate", wk.hex_lin("#262D3B"), rough=0.34, metal=0.45)
    m_silver = wk.make_mat("BrushedAlu", wk.hex_lin("#D2D8E0"), rough=0.22, metal=0.88)
    m_brass = wk.make_mat("TurnedBrass", wk.hex_lin("#D8A84E"), rough=0.18, metal=0.95)
    m_cobalt = wk.make_mat("BauhausCobalt", wk.hex_lin("#2457D6"), rough=0.26, coat=0.45)
    m_ochre = wk.make_mat("BauhausOchre", wk.hex_lin("#EEAA24"), rough=0.26, coat=0.45)
    m_vermil = wk.make_mat("BauhausVermilion", wk.hex_lin("#E04A38"), rough=0.26, coat=0.45)
    m_emerald = wk.make_mat("BauhausEmerald", wk.hex_lin("#10A372"), rough=0.24, coat=0.45)
    m_em_glow = wk.make_mat("EmeraldPulse", wk.hex_lin("#10D98E"), rough=0.15, emit=wk.hex_lin("#10D98E"), emit_strength=5.2)
    m_spark = wk.make_mat("GoldSpark", wk.hex_lin("#FFE07D"), rough=0.10, emit=wk.hex_lin("#FFD054"), emit_strength=6.5)
    m_dust = wk.make_mat("DustPuff", wk.hex_lin("#FFFFFF"), rough=0.85, alpha=0.82)
    m_white = wk.make_mat("PorcelainFrame", wk.hex_lin("#FAF8F2"), rough=0.30, coat=0.35)

    m_mat_tex = make_tex_pbr("CuttingMatTex", TEX_DIR / "cutting_mat.png", rough=0.58, coat=0.05)
    m_poster_stamped = wk.make_img_mat("PosterStampedMat", TEX_DIR / "poster_stamped.png", strength=1.08)
    m_poster_blank = wk.make_img_mat("PosterBlankMat", TEX_DIR / "poster_blank.png", strength=1.08)
    m_seal_cap = wk.make_img_mat("SealCapMat", TEX_DIR / "seal_cap.png", strength=1.06)

    # ---- Studio Backdrop & Architectural Cutting-Mat Desk ----
    wk.add_rbox("DeskSurface", size=(28.0, 20.0, 0.5), bevel=0.0, loc=(0, 0, -0.25), mat=m_desk)
    wk.add_rbox("BackWall", size=(30.0, 0.4, 16.0), bevel=0.0, loc=(0, 6.8, 7.6), mat=m_wall)
    wk.add_rbox("CuttingMatPad", size=(11.6, 6.8, 0.06), bevel=0.02, loc=(0.2, 0.2, 0.03), mat=m_slate)
    add_uv_plane("CuttingMatTop", 11.4, 6.6, (0.2, 0.2, 0.063), (0, 0, 0), m_mat_tex)

    # ---- Left Module: Helical Brass Launch Spring ----
    spring_x, spring_y = -3.65, -0.55
    wk.add_cyl("SpringBase", radius=0.62, depth=0.14, loc=(spring_x, spring_y, 0.13), mat=m_slate)
    coil_root = bpy.data.objects.new("BrassCoilRoot", None)
    bpy.context.collection.objects.link(coil_root)
    coil_root.location = Vector((spring_x, spring_y, 0.20))
    pts = [(math.cos(u * math.tau * 4.0) * 0.38, math.sin(u * math.tau * 4.0) * 0.38, u * 0.62) for u in [i / 95.0 for i in range(96)]]
    wk.add_tube_curve("BrassSpringHelix", pts, radius=0.048, mat=m_brass, parent=coil_root)
    spring_pad = wk.add_cyl("SpringPad", radius=0.58, depth=0.14, loc=(spring_x, spring_y, 0.86), mat=m_emerald)

    # ---- Center-Front: Type-Composing Rail + 4 Tactile 3D C-O-D-E Blocks ----
    wk.add_rbox("TypeRail", size=(5.65, 1.32, 0.16), bevel=0.025, loc=(-0.15, -0.55, 0.14), mat=m_silver)
    wk.add_rbox("TypeRailLipF", size=(5.65, 0.12, 0.26), bevel=0.02, loc=(-0.15, -1.16, 0.19), mat=m_slate)
    wk.add_rbox("TypeRailLipB", size=(5.65, 0.12, 0.26), bevel=0.02, loc=(-0.15, 0.06, 0.19), mat=m_slate)

    block_specs = [
        ("C", -2.10, m_cobalt,  -0.24,  0.15, 1.02),
        ("O", -0.80, m_ochre,    0.22, -0.14, 1.56),
        ("D",  0.50, m_vermil,  -0.26,  0.16, 2.08),
        ("E",  1.80, m_emerald,  0.24, -0.15, 2.62),
    ]
    blocks = []
    for ch, bx, bmat, ry0, rz0, hit_t in block_specs:
        piv = bpy.data.objects.new(f"BlockPiv_{ch}", None)
        bpy.context.collection.objects.link(piv)
        piv.location = Vector((bx, -0.55, 0.22))
        blk = wk.add_rbox(f"BlockBody_{ch}", size=(1.08, 0.92, 1.24), bevel=0.065, loc=(0, 0, 0.62), mat=bmat)
        link_parent(blk, piv, (0, 0, 0.62))
        m_face = wk.make_img_mat(f"BlockFaceMat_{ch}", TEX_DIR / f"block_{ch}.png", strength=1.08)
        add_uv_plane(f"BlockFront_{ch}", 0.94, 1.08, (0, -0.465, 0.62), (math.pi / 2, 0, 0), m_face, parent=piv, no_shadow=True)
        for sx in (-0.36, 0.36):
            st = wk.add_cyl(f"BlockStud_{ch}_{sx}", radius=0.055, depth=0.04, loc=(0, 0, 0), mat=m_brass)
            link_parent(st, piv, (sx, 0.0, 1.26))
        blocks.append((piv, bx, ry0, rz0, hit_t))

    # ---- Background Hero Sculpture: Giant 3D Brass Drafting Hub + 4 Fanning Bauhaus Color Blades ----
    fan_hub = bpy.data.objects.new("BauhausFanHub", None)
    bpy.context.collection.objects.link(fan_hub)
    fan_hub.location = Vector((-0.65, 1.85, 0.06))
    b0 = wk.add_rbox("FanBase", size=(3.2, 1.05, 0.42), bevel=0.04, loc=(0, 0, 0), mat=m_white)
    link_parent(b0, fan_hub, (0, 0, 0.21))
    b1 = wk.add_cyl("FanHubDrum", radius=0.46, depth=0.48, loc=(0, 0, 0), rot=(math.pi / 2, 0, 0), mat=m_brass)
    link_parent(b1, fan_hub, (0, -0.18, 0.68), (math.pi / 2, 0, 0))
    b2 = wk.add_cyl("FanHubCap", radius=0.20, depth=0.58, loc=(0, 0, 0), rot=(math.pi / 2, 0, 0), mat=m_slate)
    link_parent(b2, fan_hub, (0, -0.18, 0.68), (math.pi / 2, 0, 0))

    blades = []
    for bname, bmat, target_ang, y_off in [
        ("Vermilion", m_vermil,  math.radians(48),  -0.14),
        ("Cobalt",    m_cobalt,  math.radians(16),  -0.04),
        ("Ochre",     m_ochre,   math.radians(-16),  0.06),
        ("Emerald",   m_emerald, math.radians(-48),  0.16),
    ]:
        bpiv = bpy.data.objects.new(f"BladePiv_{bname}", None)
        bpy.context.collection.objects.link(bpiv)
        link_parent(bpiv, fan_hub, (0, y_off, 0.68))
        bl = wk.add_rbox(f"Blade_{bname}", size=(0.98, 0.11, 2.75), bevel=0.04, loc=(0, 0, 0), mat=bmat)
        link_parent(bl, bpiv, (0, 0, 1.38))
        trim = wk.add_rbox(f"BladeTrim_{bname}", size=(0.76, 0.125, 0.14), bevel=0.02, loc=(0, 0, 0), mat=m_white)
        link_parent(trim, bpiv, (0, 0, 2.42))
        blades.append((bpiv, target_ang))

    compass_arm = bpy.data.objects.new("BrassCompassArm", None)
    bpy.context.collection.objects.link(compass_arm)
    link_parent(compass_arm, fan_hub, (0, -0.34, 0.68))
    arm_bar = wk.add_rbox("CompassLeg", size=(0.18, 0.12, 3.05), bevel=0.025, loc=(0, 0, 0), mat=m_brass)
    link_parent(arm_bar, compass_arm, (0, 0, 1.48))
    arm_tip = wk.add_cyl("CompassNeedle", radius=0.14, depth=0.18, loc=(0, 0, 0), rot=(math.pi / 2, 0, 0), mat=m_slate)
    link_parent(arm_tip, compass_arm, (0, 0, 2.95), (math.pi / 2, 0, 0))

    # ---- Right Module: Unobstructed Twin-Column 32-BIT Brass Seal Press ----
    press_x, press_y = 3.65, -0.15
    wk.add_rbox("PosterBed", size=(2.68, 2.10, 0.18), bevel=0.03, loc=(press_x, press_y, 0.15), mat=m_slate)
    poster_blank_pl = add_uv_plane("PosterBlank", 2.48, 1.88, (press_x, press_y, 0.246), (0, 0, 0), m_poster_blank, no_shadow=True)
    poster_stamped_pl = add_uv_plane("PosterStamped", 2.48, 1.88, (press_x, press_y, 0.248), (0, 0, 0), m_poster_stamped, no_shadow=True)

    for sx in (-0.82, 0.82):
        wk.add_cyl(f"PressCol_{sx}", radius=0.072, depth=2.76, loc=(press_x + 0.35 + sx, press_y - 0.15, 1.58), mat=m_silver)
        wk.add_cyl(f"PressColCap_{sx}", radius=0.11, depth=0.12, loc=(press_x + 0.35 + sx, press_y - 0.15, 2.98), mat=m_brass)

    stamp_root = bpy.data.objects.new("StampPlungerRoot", None)
    bpy.context.collection.objects.link(stamp_root)
    stamp_root.location = Vector((press_x + 0.35, press_y - 0.15, 1.56))
    # Sliding two-post carriage crossbar + guide bushings ride cleanly down the chrome rods with Xiaoke!
    s_arch = wk.add_rbox("PressArch", size=(1.88, 0.22, 0.18), bevel=0.03, loc=(0, 0, 0), mat=m_slate)
    link_parent(s_arch, stamp_root, (0, 0, 1.12))
    for sx in (-0.82, 0.82):
        sb = wk.add_cyl(f"PressBushing_{sx}", radius=0.125, depth=0.26, loc=(0, 0, 0), mat=m_brass)
        link_parent(sb, stamp_root, (sx, 0, 1.12))
    s_rod = wk.add_cyl("StampRod", radius=0.11, depth=1.22, loc=(0, 0, 0), mat=m_silver)
    link_parent(s_rod, stamp_root, (0, 0, 0.58))
    s_knob = wk.add_cyl("StampBrassKnob", radius=0.38, depth=0.24, loc=(0, 0, 0), mat=m_brass)
    link_parent(s_knob, stamp_root, (0, 0, 1.32))
    s_disc = wk.add_cyl("StampEmeraldDisc", radius=0.56, depth=0.22, loc=(0, 0, 0), mat=m_emerald)
    link_parent(s_disc, stamp_root, (0, 0, 0.0))
    s_ring = wk.add_torus("StampBrassTrim", major=0.56, minor=0.045, loc=(0, 0, 0), mat=m_brass)
    link_parent(s_ring, stamp_root, (0, 0, 0.06))
    add_uv_plane("StampTopLabel", 0.62, 0.62, (0, 0, 1.445), (0, 0, 0), m_seal_cap, parent=stamp_root, no_shadow=True)

    pulse_ring1 = wk.add_torus("StampPulseRing1", major=0.65, minor=0.045, loc=(press_x + 0.35, press_y - 0.15, 0.28), mat=m_em_glow)
    pulse_ring2 = wk.add_torus("StampPulseRing2", major=0.65, minor=0.030, loc=(press_x + 0.35, press_y - 0.15, 0.32), mat=m_spark)

    # 24 Crisp 3D Bauhaus Geometric Confetti Pieces!
    confetti = []
    conf_mats = [m_vermil, m_cobalt, m_ochre, m_emerald]
    for i in range(24):
        ang = (i / 24.0) * math.tau + 0.15
        dist = 1.05 + (i % 4) * 0.42
        h_peak = 1.45 + (i % 4) * 0.40
        c_obj = wk.add_rbox(f"Confetti_{i}", size=(0.16, 0.16, 0.055), bevel=0.015, loc=(press_x + 0.35, press_y - 0.15, -5.0), mat=conf_mats[i % 4])
        confetti.append((c_obj, ang, dist, h_peak, i))

    # Radial 3D Dust-Puff Burst Orbs (8 puffs recycled cleanly for every landing impact!)
    dust_puffs = []
    for i in range(8):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.14, location=(0, 0, -6.0))
        dp = bpy.context.active_object
        dp.name = f"DustPuff_{i}"
        dp.data.materials.append(m_dust)
        bpy.ops.object.shade_smooth()
        dust_puffs.append(dp)

    # 8 Sparkling Golden Flight Trail Orbs following Xiaoke during aerial flips!
    trail_orbs = []
    for i in range(8):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.08, location=(0, 0, -6.0))
        tr = bpy.context.active_object
        tr.name = f"TrailSpark_{i}"
        tr.data.materials.append(m_spark if i % 2 == 0 else m_em_glow)
        bpy.ops.object.shade_smooth()
        trail_orbs.append(tr)

    # Upright Framed Swiss Exhibition Poster in Right-Rear
    easel_root = bpy.data.objects.new("HeroPosterEasel", None)
    bpy.context.collection.objects.link(easel_root)
    easel_root.location = Vector((3.25, 2.25, 0.06))
    easel_root.rotation_euler = Euler((0, 0, math.radians(-16)), "XYZ")
    ef = wk.add_rbox("EaselFrame", size=(3.15, 0.18, 2.42), bevel=0.035, loc=(0, 0, 0), mat=m_slate)
    link_parent(ef, easel_root, (0, 0, 1.32))
    add_uv_plane("EaselPosterFace", 2.94, 2.20, (0, -0.098, 1.32), (math.pi / 2, 0, 0), m_poster_stamped, parent=easel_root, no_shadow=True)
    for sx in (-1.05, 1.05):
        ft = wk.add_rbox(f"EaselFoot_{sx}", size=(0.18, 0.88, 0.12), bevel=0.02, loc=(0, 0, 0), mat=m_brass)
        link_parent(ft, easel_root, (sx, 0.12, 0.06))

    # Hero 3D Voxel Xiaoke Mascot
    xiaoke = wk.build_xiaoke("XiaokeAtelier", scale=1.04)

    # Warm Sunlit Tactile Studio Lighting
    wk.add_area_light("SunKey", (-6.5, -7.5, 8.2), (0.0, 0.0, 0.8), energy=1250.0, color=(1.0, 0.96, 0.90), size=5.5, glossy=True)
    wk.add_area_light("SkyFill", (7.2, -5.2, 6.4), (0.0, 0.2, 1.0), energy=620.0, color=(0.90, 0.96, 1.0), size=7.5, glossy=False)
    wk.add_area_light("RimWarm", (1.2, 5.8, 5.8), (0.0, 0.0, 1.2), energy=520.0, color=(1.0, 0.94, 0.84), size=6.0, glossy=True)
    wk.add_area_light("TopSoft", (0.0, -0.5, 8.8), (0.0, 0.0, 0.5), energy=420.0, color=(1.0, 1.0, 1.0), size=8.5, glossy=False)

    cam, cd = wk.build_camera("StudioCam", lens=40.0, fstop=4.2)

    def apply(t: float):
        # 1. Helical Brass Launch Spring (compresses tightly 0.32..0.50, boings rapidly after 0.50!)
        if t < 0.32:
            sc_z = 1.0
        elif t < 0.50:
            u = wk.seg(t, 0.32, 0.50)
            sc_z = 1.0 - 0.50 * math.sin(u * math.pi * 0.85)
        else:
            dt = t - 0.50
            sc_z = 1.0 + 0.36 * math.sin(dt * 24.0) * math.exp(-dt * 5.2)
        coil_root.scale = Vector((1.0, 1.0, max(0.35, sc_z)))
        spring_pad.location = Vector((spring_x, spring_y, 0.20 + 0.62 * max(0.35, sc_z) + 0.05))

        # 2. Four 3D C-O-D-E Blocks punch down & snap crisply into alignment on exact landing impact!
        for piv, bx, ry0, rz0, hit_t in blocks:
            if t < hit_t:
                piv.location = Vector((bx, -0.55, 0.22))
                piv.rotation_euler = Euler((0.0, ry0, rz0), "XYZ")
            else:
                dt = t - hit_t
                u = wk.back_out(wk.seg(dt, 0.0, 0.34))
                # Juicy downward impact recoil then bounce flush!
                punch = -0.16 * math.sin(min(1.0, dt / 0.14) * math.pi) * math.exp(-dt * 8.0)
                piv.location = Vector((bx, -0.55, 0.22 + punch))
                piv.rotation_euler = Euler((0.0, wk.lerp(ry0, 0.0, u), wk.lerp(rz0, 0.0, u)), "XYZ")

        # 3. Giant 3D Bauhaus Color Blades WHIP OPEN crisply in Beat 2 (2.70..3.60s) with spring overshoot!
        u_fan = wk.back_out(wk.seg(t, 2.70, 3.60))
        for bpiv, tgt_ang in blades:
            bpiv.rotation_euler = Euler((0.0, wk.lerp(math.radians(52), tgt_ang, u_fan), 0.0), "XYZ")
        # Brass drafting compass swings dramatically right when Xiaoke hops back at t=3.55s!
        comp_ang = wk.lerp(math.radians(58), math.radians(-56), wk.back_out(wk.seg(t, 3.45, 4.45))) + math.sin(t * 2.2) * 0.03
        compass_arm.rotation_euler = Euler((0.0, comp_ang, 0.0), "XYZ")

        # 4. Giant Turned-Brass 32-BIT Seal Plunger slams down FAST at t = 5.52s!
        stamp_hit = 5.52
        if t < stamp_hit:
            st_z = 1.56
        elif t < 5.98:
            dt = t - stamp_hit
            # Lightning-fast plunge 1.56 -> 0.36 in 0.08s!
            st_z = wk.lerp(1.56, 0.36, wk.eout(min(1.0, dt / 0.08)))
        else:
            u_rec = wk.eout(wk.seg(t, 5.98, 6.65))
            st_z = wk.lerp(0.36, 1.38, u_rec)
        stamp_root.location = Vector((press_x + 0.35, press_y - 0.15, st_z))

        is_stamped = (t >= stamp_hit + 0.04)
        poster_blank_pl.scale = (0.001, 0.001, 0.001) if is_stamped else (1.0, 1.0, 1.0)
        poster_stamped_pl.scale = (1.0, 1.0, 1.0) if is_stamped else (0.001, 0.001, 0.001)

        # Double expanding shockwave verification rings!
        if t < stamp_hit + 0.03:
            pulse_ring1.scale = Vector((0.001, 0.001, 0.001))
            pulse_ring2.scale = Vector((0.001, 0.001, 0.001))
        else:
            rp1 = wk.eout(wk.seg(t, stamp_hit + 0.03, stamp_hit + 0.85))
            rp2 = wk.eout(wk.seg(t, stamp_hit + 0.12, stamp_hit + 1.05))
            if t < 6.85:
                pulse_ring1.scale = Vector((0.75 + rp1 * 2.35, 0.75 + rp1 * 2.35, max(0.01, 1.0 - rp1)))
                pulse_ring2.scale = Vector((0.55 + rp2 * 2.65, 0.55 + rp2 * 2.65, max(0.01, 1.0 - rp2)))
            else:
                pulse_ring1.scale = Vector((1.22, 1.22, 0.55))
                pulse_ring2.scale = Vector((0.001, 0.001, 0.001))

        # 24 Flying 3D Bauhaus Confetti Pieces!
        for c_obj, ang, dist, h_peak, idx in confetti:
            if t < stamp_hit + 0.04:
                c_obj.location = Vector((press_x + 0.35, press_y - 0.15, -5.0))
            else:
                uc = wk.seg(t, stamp_hit + 0.04, stamp_hit + 1.45)
                r_c = dist * wk.eout(uc)
                z_c = max(0.09, 0.42 + h_peak * math.sin(uc * math.pi * 0.90) - 0.42 * uc * uc)
                c_obj.location = Vector((press_x + 0.35 + math.cos(ang) * r_c, press_y - 0.15 + math.sin(ang) * r_c, z_c))
                c_obj.rotation_euler = Euler((uc * 9.0 + idx, uc * 6.5, ang), "XYZ")

        # Radial Dust-Puff Bursts on EVERY landing impact!
        active_hit = None
        for ht, hx, hy, hz in DUST_HITS:
            if ht <= t < ht + 0.34:
                active_hit = (t - ht, hx, hy, hz)
        if active_hit is None:
            for dp in dust_puffs:
                dp.location = Vector((0, 0, -6.0))
        else:
            dt_h, hx, hy, hz = active_hit
            u_d = dt_h / 0.34
            for idx, dp in enumerate(dust_puffs):
                ang = (idx / 8.0) * math.tau + 0.3
                rad = 0.20 + wk.eout(u_d) * 0.72
                sc_d = max(0.01, (1.0 - u_d) * 1.15)
                dp.location = Vector((hx + math.cos(ang) * rad, hy + math.sin(ang) * rad, hz + 0.16 * math.sin(u_d * math.pi)))
                dp.scale = Vector((sc_d, sc_d, sc_d * 0.75))

        # 5. Expressive Pixar/Nintendo 3D Xiaoke Pose!
        blink = 1.0 if (abs((t % 2.9) - 1.45) < 0.065) else 0.0
        pos, yaw, sq, tilt, pitch, al, ar, alf, arf, lmode, lph, air = eval_xiaoke_state(t, spring_x, spring_y, press_x, press_y, st_z)
        pose_xiaoke_expressive(
            xiaoke, loc=pos, yaw=yaw, squash=sq, tilt=tilt, pitch=pitch,
            arm_l_lift=al, arm_r_lift=ar, arm_l_fwd=alf, arm_r_fwd=arf,
            leg_mode=lmode, leg_phase=lph, airborne=air, blink=blink, scale=1.04,
        )

        # Sparkling Flight Trail Orbs behind Xiaoke during big aerial flips!
        in_flip = (0.50 <= t <= 1.05) or (4.82 <= t <= 5.56) or (5.98 <= t <= 6.62)
        for idx, tr in enumerate(trail_orbs):
            if not in_flip:
                tr.location = Vector((0, 0, -6.0))
            else:
                t_prev = max(0.0, t - (idx + 1) * 0.032)
                p_prev = eval_xiaoke_state(t_prev, spring_x, spring_y, press_x, press_y, st_z)[0]
                sc_t = max(0.01, 1.0 - idx * 0.11)
                tr.location = Vector((p_prev[0], p_prev[1], p_prev[2] + 0.45))
                tr.scale = Vector((sc_t, sc_t, sc_t))

        # 6. Dynamic Punchy Camera Cuts + Impact Shake!
        shk = cam_shake(t)
        if t < 2.85:
            # Beat 1: Energetic tracking pan following Xiaoke's spring flip & 4 snappy C-O-D-E block hops!
            u = wk.eio(wk.seg(t, 0.0, 2.85))
            cpos = Vector(wk.vlerp((-3.6, -8.8, 3.15), (-0.8, -8.3, 2.90), u)) + shk
            ctgt = Vector(wk.vlerp((-1.2, -0.35, 1.55), (0.35, -0.35, 1.55), u)) + shk * 0.4
            wk.set_cam(cam, cd, cpos, ctgt, lens=39.0, fstop=4.5)
        elif t < 4.75:
            # Beat 2: Tight dynamic action framing Xiaoke's parkour hop, compass whip & high-speed block sprint!
            u = wk.eio(wk.seg(t, 2.85, 4.75))
            cpos = Vector(wk.vlerp((-1.0, -7.6, 2.80), (1.3, -7.2, 2.85), u)) + shk
            ctgt = Vector(wk.vlerp((0.0, 0.30, 1.80), (0.65, 0.35, 1.85), u)) + shk * 0.4
            wk.set_cam(cam, cd, cpos, ctgt, lens=43.0, fstop=4.2)
        elif t < 6.85:
            # Beat 3: Dramatic hero action shot on the 360° dive-flip SLAM onto brass 32-BIT press + confetti!
            u = wk.eio(wk.seg(t, 4.75, 6.85))
            cpos = Vector(wk.vlerp((1.9, -7.8, 3.55), (2.7, -7.2, 3.05), u)) + shk
            ctgt = Vector(wk.vlerp((3.40, -0.15, 1.95), (3.45, -0.45, 1.25), u)) + shk * 0.5
            wk.set_cam(cam, cd, cpos, ctgt, lens=42.0, fstop=4.2)
        else:
            # Beat 4: Sweeping sunlit Pixar diorama pullback framing all 4 C-O-D-E blocks, Pantone blades, poster & lively waving Xiaoke!
            u = wk.eio(wk.seg(t, 6.85, 10.67))
            cpos = Vector(wk.vlerp((-0.2, -10.5, 4.25), (0.75, -10.3, 3.95), u)) + shk
            ctgt = Vector(wk.vlerp((0.65, 0.20, 1.45), (0.80, 0.15, 1.40), u)) + shk * 0.3
            wk.set_cam(cam, cd, cpos, ctgt, lens=39.0, fstop=5.0)

    return sc, apply


def main():
    args = parse_args()
    w, h = map(int, args.res.split("x"))
    # Enable true EEVEE Motion Blur for silky Pixar kinetic feel!
    sc, apply = build_scene(res=(w, h), samples=args.samples, motion_blur=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.check:
        for name, frame in CHECK_FRAMES:
            t = frame / 30.0
            apply(t)
            sc.frame_set(frame)
            sc.render.filepath = str(out_dir / f"{name}.png")
            bpy.ops.render.render(write_still=True)
            print(f"[Demo 09 3D v2] Rendered {name}.png (f={frame}, t={t:.2f}s)")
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
