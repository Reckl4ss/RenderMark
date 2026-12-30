"""Video 1 (Studio Reference 3D Flat-Tablet One-Take Style): 《mascot · 概念宣传片：隐形之印》
Duration: 10.67 s = 320 frames @ 30 fps (exact RenderMark 2P window, 120 BPM!)
4 flat-lying rounded glossy glass tablets on dark velvet plum-obsidian tabletop (X = -9.6, -3.2, +3.2, +9.6):
  T1 (Dark IDE) -> T2 (Bright Alabaster Carrier) -> T3 (Dark Attack Defense) -> T4 (Obsidian Keynote Verify)
Features:
  - Continuous 46° overhead 3D cinema camera gliding smoothly tablet-to-tablet with shallow DOF
  - REAL Blender EEVEE Motion Blur (keyframed per-frame + linearized F-curves!)
  - Real glossy glass reflections of palm-sized 3D Xiaoke directly on the tablet screens
  - Xiaoke scampers, slams RUN, carries glowing 3D KEY/OK chips on head, leaps across tablet gaps,
    tosses spinning chips into dashed drop-zones, leaps over a 3D red scan laser bar, and waves!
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
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))

import bpy
from mathutils import Euler, Vector
import world_kit as wk
import tablet_world_kit as tk

TAB_XS = (-9.6, -3.2, 3.2, 9.6)
CHECK_FRAMES = [
    ("d1_s1", 39),   # t=1.30s: Xiaoke slams RUN on T1, 32-BIT chip popping!
    ("d1_s2", 104),  # t=3.47s: Xiaoke mid-toss of spinning 32-BIT chip into bright T2 drop-zone!
    ("d1_s3", 183),  # t=6.10s: Xiaoke leaping over 3D crimson scan laser on T3!
    ("d1_s4", 276),  # t=9.20s: Xiaoke waving on glowing T4 RENDERMARK 32/32 Verified!
]

SHAKE_HITS = [
    (0.45, 0.05, 0.16),
    (1.25, 0.11, 0.22),  # RUN slam
    (2.68, 0.09, 0.20),  # Land on T2
    (3.62, 0.10, 0.20),  # Chip snaps into drop-zone
    (5.38, 0.09, 0.20),  # Land on T3
    (6.28, 0.12, 0.22),  # Laser dodge slam -> all PASS
    (8.08, 0.09, 0.20),  # Land on T4
    (8.68, 0.14, 0.24),  # Final verify slam!
]


def cam_shake(t: float) -> Vector:
    sx = sz = 0.0
    for t0, amp, dur in SHAKE_HITS:
        if t0 <= t < t0 + dur:
            u = (t - t0) / dur
            env = math.exp(-u * 5.8)
            sx += math.sin(u * 46.0) * amp * env
            sz += math.cos(u * 38.0) * amp * 0.7 * env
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
    ap.add_argument("--tex-dir", type=str, default=str(TEX_DIR))
    return ap.parse_args(argv)


def build_world(samples=18, motion_blur=True, tex_dir=TEX_DIR):
    tex_dir = Path(tex_dir)
    sc = wk.reset_scene()
    tk.setup_tabletop_world(sc, res=(1920, 1080), samples=samples, motion_blur=motion_blur)

    tabs = []
    steps = []
    for i, tx in enumerate(TAB_XS):
        idx = i + 1
        t_obj = tk.add_flat_tablet(
            f"V1_Tab{idx}",
            tx,
            tex_dir / f"v1_t{idx}_idle.png",
            tex_dir / f"v1_t{idx}_active.png",
        )
        s_obj = tk.add_step_pill(f"V1_Step{idx}", tx, tex_dir / f"v1_step_{idx}.png")
        tabs.append(t_obj)
        steps.append(s_obj)

    chip_key = tk.add_file_chip("V1_ChipKey", tex_dir / "chip_32bit.png")
    chip_ok = tk.add_file_chip("V1_ChipOK", tex_dir / "chip_pass.png")

    # 3D Red Laser Scan Bar sweeping across Tablet 3 (5.72 - 6.32s)
    m_red = wk.make_mat("V1_LaserRed", wk.hex_lin("#FF3545"), rough=0.1, emit=wk.hex_lin("#FF3042"), emit_strength=6.5)
    laser = wk.add_rbox("V1_LaserBar", size=(0.08, 3.32, 0.14), bevel=0.02, loc=(3.2, -0.15, 0.28), mat=m_red)
    laser.scale = Vector((0.001, 0.001, 0.001))

    # Expanding delicate emerald verification pulse ring on Tablet 4 (stays neatly inside tablet glass!)
    m_mint = wk.make_mat("V1_PulseMint", wk.hex_lin("#28D88A"), rough=0.15, emit=wk.hex_lin("#28DF8C"), emit_strength=4.2)
    ring = wk.add_torus("V1_VerifyRing", major=0.55, minor=0.016, loc=(9.6, -0.15, 0.16), mat=m_mint)
    ring.scale = Vector((0.001, 0.001, 0.001))

    # Palm-sized agile 3D Xiaoke!
    xiaoke = wk.build_xiaoke("Xiaoke", scale=0.68)
    cam, cd = wk.build_camera("MainCam", lens=50.0, fstop=2.8)

    anim_objs = [
        cam,
        xiaoke["root"],
        xiaoke["rig"],
        xiaoke["arm_l"],
        xiaoke["arm_r"],
        xiaoke["eye_l"],
        xiaoke["eye_r"],
        *xiaoke["legs"],
        *steps,
        chip_key,
        chip_ok,
        laser,
        ring,
    ]
    anim_socks = [t["mix"] for t in tabs]

    return sc, {
        "tabs": tabs,
        "steps": steps,
        "chip_key": chip_key,
        "chip_ok": chip_ok,
        "laser": laser,
        "ring": ring,
        "xiaoke": xiaoke,
        "cam": cam,
        "cd": cd,
        "anim_objs": anim_objs,
        "anim_socks": anim_socks,
    }


def apply_t(t: float, o: dict):
    X = o["xiaoke"]
    cam, cd = o["cam"], o["cd"]
    Z0 = 0.135  # Tablet top glass surface

    # Tablet Idle -> Active screen switches (crisp 0.12s transition!)
    o["tabs"][0]["mix"].default_value = wk.eout(wk.seg(t, 1.24, 1.36))
    o["tabs"][1]["mix"].default_value = wk.eout(wk.seg(t, 3.60, 3.74))
    o["tabs"][2]["mix"].default_value = wk.eout(wk.seg(t, 6.26, 6.40))
    o["tabs"][3]["mix"].default_value = wk.eout(wk.seg(t, 8.66, 8.80))

    # Step Header Pills pop in cleanly right as each tablet enters view!
    pill_starts = (0.05, 2.38, 5.08, 7.78)
    for idx, (sp, t0) in enumerate(zip(o["steps"], pill_starts)):
        u = wk.back_out(wk.seg(t, t0, t0 + 0.28), 2.0)
        sc_p = max(0.001, u)
        sp.scale = Vector((sc_p, sc_p, sc_p))
        sp.location = Vector((TAB_XS[idx], 2.28 + (1.0 - min(1.0, u)) * 0.45, 0.14))

    # 3D Red Laser Bar on Tablet 3 (5.68 -> 6.34s)
    if 5.66 <= t <= 6.38:
        lu = wk.eio(wk.seg(t, 5.68, 6.34))
        o["laser"].location = Vector((wk.lerp(0.75, 5.65, lu), -0.15, 0.25))
        o["laser"].scale = Vector((1.0, 1.0, 1.0))
    else:
        o["laser"].scale = Vector((0.001, 0.001, 0.001))

    # Tablet 4 Delicate Emerald Shockwave Ring (8.66 -> 9.08s, fades cleanly before finale hold!)
    if 8.66 <= t <= 9.08:
        ru = wk.seg(t, 8.66, 9.08)
        rs = 0.35 + 1.35 * wk.eout(ru)
        o["ring"].scale = Vector((rs, rs, max(0.001, 1.0 - ru)))
    else:
        o["ring"].scale = Vector((0.001, 0.001, 0.001))

    # =========================================================================
    # AGILE PALM-SIZED 3D XIAOKE CHOREOGRAPHY + HEAD-CARRIED 3D FILE CHIPS
    # =========================================================================
    xk_x, xk_y, xk_z = -10.8, -0.25, Z0
    yaw = math.radians(30)
    sq, tilt, pitch = 1.0, 0.0, 0.0
    arm_l, arm_r, run_ph, blink = 0.2, 0.2, 0.0, 0.0

    # Default hidden chips
    ck_pos, ck_rot, ck_sc = Vector((-9.6, 0, -2)), Euler((0, 0, 0)), 0.001
    co_pos, co_rot, co_sc = Vector((3.2, 0, -2)), Euler((0, 0, 0)), 0.001

    if t < 0.45:
        # Brisk drop onto Tablet 1
        u = wk.seg(t, 0.05, 0.45)
        xk_x, xk_y, xk_z = -10.85, -0.30, wk.lerp(2.4, Z0, u * u)
        sq, arm_l, arm_r = 1.32, 0.9, 0.9
    elif t < 1.02:
        # Quick landing bounce + energetic scamper across glass toward RUN button!
        u = wk.eio(wk.seg(t, 0.52, 1.02))
        b = math.cos((t - 0.45) * 26) * math.exp(-(t - 0.45) * 10) if t < 0.65 else 0.0
        xk_x = wk.lerp(-10.85, -7.85, u)
        xk_y = wk.lerp(-0.30, -0.82, u)
        xk_z = Z0 + abs(math.sin(t * 14.0)) * 0.14
        yaw = math.radians(34)
        sq = (1.0 - 0.36 * b) if t < 0.60 else (0.94 + abs(math.sin(t * 14.0)) * 0.16)
        run_ph = t * 22.0
        arm_l = arm_r = 0.45
    elif t < 1.25:
        # Squat -> hop -> SLAM RUN button!
        u = wk.seg(t, 1.02, 1.25)
        arc = math.sin(u * math.pi)
        xk_x, xk_y, xk_z = -7.85, -0.82, Z0 + arc * 0.65
        yaw = math.radians(22)
        sq = 0.68 if u < 0.25 else (1.0 + arc * 0.30)
        arm_l = arm_r = 0.95
    elif t < 2.20:
        # Impact squash -> 32-BIT Chip pops onto Xiaoke's head -> trots to right edge -> deep squat!
        dt = t - 1.25
        u_move = wk.eio(wk.seg(t, 1.52, 2.02))
        xk_x = wk.lerp(-7.85, -7.15, u_move)
        xk_y = wk.lerp(-0.82, -0.20, u_move)
        xk_z = Z0 + (abs(math.sin(t * 16.0)) * 0.10 if 1.52 < t < 2.02 else 0.0)
        yaw = math.radians(32)
        if dt < 0.25:
            sq = 1.0 - 0.40 * math.cos(dt * 24) * math.exp(-dt * 9)
        elif t >= 2.02:
            # Deep anticipation squat before gap leap!
            sq = wk.lerp(1.0, 0.62, wk.eout(wk.seg(t, 2.02, 2.18)))
            tilt = -0.18 * wk.seg(t, 2.02, 2.18)
        else:
            sq = 0.96
        run_ph = t * 20.0 if 1.52 < t < 2.02 else 0.0
        arm_l = arm_r = 0.95  # Holding chip up!
        # Chip pops out of button onto head!
        c_pop = wk.back_out(wk.seg(t, 1.28, 1.56), 2.0)
        ck_sc = max(0.001, c_pop)
        ck_pos = Vector((xk_x, xk_y, xk_z + 0.72 * sq + (1.0 - min(1.0, c_pop)) * -0.45))
        ck_rot = Euler((math.radians(22), 0.0, math.radians(-12)), "XYZ")
    elif t < 2.68:
        # HIGH-ARC ATHLETIC LEAP ACROSS GAP T1 -> T2 (WITH REAL MOTION BLUR!)
        u = wk.seg(t, 2.20, 2.68)
        arc = math.sin(u * math.pi)
        xk_x = wk.lerp(-7.15, -4.75, u)
        xk_y = wk.lerp(-0.20, -0.15, u)
        xk_z = Z0 + arc * 1.45
        yaw = math.radians(36)
        sq = 1.0 + arc * 0.34
        tilt = wk.lerp(0.24, -0.18, u)
        arm_l = arm_r = 1.0
        ck_sc = 1.0
        ck_pos = Vector((xk_x, xk_y, xk_z + 0.80))
        ck_rot = Euler((math.radians(26), tilt * 0.7, math.radians(-8)), "XYZ")
    elif t < 3.65:
        # Land on bright T2 -> scamper to drop zone -> TOSS spinning 32-BIT chip into dashed drop zone!
        dt = t - 2.68
        if dt < 0.24:
            xk_x, xk_y, xk_z = -4.75, -0.15, Z0
            sq = 1.0 - 0.38 * math.cos(dt * 26) * math.exp(-dt * 9)
            yaw = math.radians(35)
        elif t < 3.22:
            u = wk.eio(wk.seg(t, 2.92, 3.22))
            xk_x = wk.lerp(-4.75, -4.15, u)
            xk_y = wk.lerp(-0.15, -0.35, u)
            xk_z = Z0 + abs(math.sin(t * 16)) * 0.12
            yaw = math.radians(-20)
            run_ph = t * 20
        else:
            # Toss gesture!
            u_t = wk.seg(t, 3.22, 3.62)
            xk_x, xk_y, xk_z = -4.15, -0.35, Z0 + math.sin(u_t * math.pi) * 0.25
            yaw = math.radians(-25)
            sq = 1.0 + 0.22 * math.sin(u_t * math.pi)
            arm_l = arm_r = 1.0
        if t < 3.22:
            ck_sc = 1.0
            ck_pos = Vector((xk_x, xk_y, xk_z + 0.76))
            ck_rot = Euler((math.radians(20), 0, 0), "XYZ")
        else:
            # Spinning 3D chip flies into T2 drop-zone (-4.35, -0.15, Z0) with silky motion blur!
            ut = wk.seg(t, 3.22, 3.62)
            ck_sc = max(0.001, 1.0 - wk.seg(t, 3.55, 3.64))
            ck_pos = Vector((wk.lerp(xk_x, -4.25, ut), wk.lerp(xk_y, 0.10, ut), wk.lerp(xk_z + 0.75, Z0 + 0.04, ut) + math.sin(ut * math.pi) * 0.85))
            ck_rot = Euler((ut * 6.5, ut * 8.0, ut * 4.0), "XYZ")
    elif t < 4.90:
        # Happy bounce after T2 activates -> dash to right edge -> squat!
        u = wk.eio(wk.seg(t, 3.95, 4.72))
        xk_x = wk.lerp(-4.15, -0.80, u)
        xk_y = wk.lerp(-0.35, -0.20, u)
        xk_z = Z0 + abs(math.sin(t * 16)) * 0.14
        yaw = math.radians(36)
        if t >= 4.72:
            sq = wk.lerp(1.0, 0.62, wk.eout(wk.seg(t, 4.72, 4.88)))
            xk_z = Z0
        else:
            sq = 0.94 + abs(math.sin(t * 16)) * 0.14
        run_ph = t * 22.0 if t < 4.72 else 0.0
        arm_l = arm_r = 0.55
    elif t < 5.38:
        # HIGH-ARC LEAP T2 -> T3!
        u = wk.seg(t, 4.90, 5.38)
        arc = math.sin(u * math.pi)
        xk_x = wk.lerp(-0.80, 1.85, u)
        xk_y = -0.20
        xk_z = Z0 + arc * 1.48
        yaw = math.radians(36)
        sq = 1.0 + arc * 0.34
        tilt = wk.lerp(0.22, -0.16, u)
        arm_l = arm_r = 1.0
    elif t < 7.60:
        # Land on T3 -> JUMP OVER THE SWEEPING 3D RED LASER (5.84-6.28s) WITH 360° SPIN -> carry OK chip -> dash & squat!
        dt = t - 5.38
        if dt < 0.25:
            xk_x, xk_y, xk_z = 1.85, -0.20, Z0
            sq = 1.0 - 0.36 * math.cos(dt * 26) * math.exp(-dt * 9)
            yaw = math.radians(25)
        elif t < 5.84:
            u = wk.eio(wk.seg(t, 5.63, 5.84))
            xk_x, xk_y, xk_z = wk.lerp(1.85, 2.85, u), -0.20, Z0
            sq = wk.lerp(1.0, 0.64, wk.seg(t, 5.72, 5.84))
            yaw = math.radians(20)
        elif t < 6.28:
            # ATHLETIC 360° MID-AIR JUMP OVER RED LASER BAR (stays cleanly inside headroom!)
            u = wk.seg(t, 5.84, 6.28)
            arc = math.sin(u * math.pi)
            xk_x, xk_y, xk_z = wk.lerp(2.85, 3.25, u), -0.20, Z0 + arc * 1.05
            yaw = math.radians(20) + u * math.pi * 2.0
            sq = 1.0 + arc * 0.34
            arm_l = arm_r = 1.0
        else:
            # Slam -> OK chip pops onto head -> dash to right edge & squat!
            dt2 = t - 6.28
            u_m = wk.eio(wk.seg(t, 6.62, 7.42))
            xk_x = wk.lerp(3.25, 5.60, u_m)
            xk_y = -0.20
            xk_z = Z0 + (abs(math.sin(t * 16)) * 0.12 if 6.62 < t < 7.42 else 0.0)
            yaw = math.radians(36)
            if dt2 < 0.26:
                sq = 1.0 - 0.42 * math.cos(dt2 * 26) * math.exp(-dt2 * 9)
            elif t >= 7.42:
                sq = wk.lerp(1.0, 0.62, wk.eout(wk.seg(t, 7.42, 7.58)))
            run_ph = t * 22.0 if 6.62 < t < 7.42 else 0.0
            arm_l = arm_r = 0.95
            c_pop = wk.back_out(wk.seg(t, 6.32, 6.60), 2.0)
            co_sc = max(0.001, c_pop)
            co_pos = Vector((xk_x, xk_y, xk_z + 0.76))
            co_rot = Euler((math.radians(22), 0.0, math.radians(-10)), "XYZ")
    elif t < 8.08:
        # FINAL HIGH-ARC LEAP T3 -> T4 carrying OK 32/32 chip!
        u = wk.seg(t, 7.60, 8.08)
        arc = math.sin(u * math.pi)
        xk_x = wk.lerp(5.60, 8.45, u)
        xk_y = wk.lerp(-0.20, -0.35, u)
        xk_z = Z0 + arc * 1.48
        yaw = math.radians(32)
        sq = 1.0 + arc * 0.34
        arm_l = arm_r = 1.0
        co_sc = 1.0
        co_pos = Vector((xk_x, xk_y, xk_z + 0.80))
        co_rot = Euler((math.radians(24), 0.0, 0.0), "XYZ")
    else:
        # Land on T4 -> toss OK chip into center at 8.68s -> hop to front-right corner & wave joyfully!
        if t < 8.68:
            u = wk.seg(t, 8.28, 8.68)
            xk_x, xk_y = wk.lerp(8.45, 10.65, wk.eio(wk.seg(t, 8.15, 8.68))), wk.lerp(-0.35, -0.95, wk.eio(wk.seg(t, 8.15, 8.68)))
            xk_z = Z0 + math.sin(u * math.pi) * 0.35
            yaw = math.radians(-22)
            sq = 1.0 + 0.22 * math.sin(u * math.pi)
            arm_l = arm_r = 1.0
            co_sc = max(0.001, 1.0 - wk.seg(t, 8.60, 8.68))
            co_pos = Vector((wk.lerp(8.6, 9.6, u), wk.lerp(-0.35, -0.15, u), wk.lerp(Z0 + 0.78, Z0 + 0.05, u) + math.sin(u * math.pi) * 0.75))
            co_rot = Euler((u * 6.0, u * 7.0, 0), "XYZ")
        else:
            dt = t - 8.68
            beat_hop = abs(math.sin(dt * math.pi * 2.0))
            xk_x, xk_y = 10.85, -1.02
            xk_z = Z0 + beat_hop * 0.28
            yaw = math.radians(-24)
            sq = 0.90 + beat_hop * 0.22
            tilt = 0.09 * math.sin(dt * math.pi * 2.0)
            arm_l = 0.30
            arm_r = 0.85 + 0.45 * math.sin(dt * 16.0)
            blink = 1.0 if ((9.45 < t < 9.56) or (10.15 < t < 10.26)) else 0.0

    wk.pose_xiaoke(X, loc=(xk_x, xk_y, xk_z), yaw=yaw, squash=max(0.55, sq), tilt=tilt, pitch=pitch, arm_l_lift=arm_l, arm_r_lift=arm_r, run_phase=run_ph, blink=blink, scale=0.68)

    o["chip_key"].location = ck_pos
    o["chip_key"].rotation_euler = ck_rot
    o["chip_key"].scale = Vector((ck_sc, ck_sc, ck_sc))
    o["chip_ok"].location = co_pos
    o["chip_ok"].rotation_euler = co_rot
    o["chip_ok"].scale = Vector((co_sc, co_sc, co_sc))

    # =========================================================================
    # SILKY 46° OVERHEAD ONE-TAKE CAMERA GLIDE FOLLOWING XIAOKE TABLET-TO-TABLET
    # =========================================================================
    if t < 2.15:
        cx = TAB_XS[0] + wk.lerp(-0.35, 0.25, wk.eio(wk.seg(t, 0.0, 2.15)))
    elif t < 2.75:
        cx = wk.lerp(TAB_XS[0] + 0.25, TAB_XS[1] - 0.15, wk.eio(wk.seg(t, 2.15, 2.75)))
    elif t < 4.85:
        cx = wk.lerp(TAB_XS[1] - 0.15, TAB_XS[1] + 0.25, wk.eio(wk.seg(t, 2.75, 4.85)))
    elif t < 5.45:
        cx = wk.lerp(TAB_XS[1] + 0.25, TAB_XS[2] - 0.15, wk.eio(wk.seg(t, 4.85, 5.45)))
    elif t < 7.55:
        cx = wk.lerp(TAB_XS[2] - 0.15, TAB_XS[2] + 0.25, wk.eio(wk.seg(t, 5.45, 7.55)))
    elif t < 8.15:
        cx = wk.lerp(TAB_XS[2] + 0.25, TAB_XS[3] - 0.10, wk.eio(wk.seg(t, 7.55, 8.15)))
    else:
        cx = wk.lerp(TAB_XS[3] - 0.10, TAB_XS[3] - 0.25, wk.eio(wk.seg(t, 8.15, 10.67)))

    # Subtle cinematic pull-back on finale (9.0 -> 10.67s) — wider 43mm shows rounded iPad bezels + neighboring tablet edge!
    pull = wk.eout(wk.seg(t, 9.00, 10.45))
    shk = cam_shake(t)
    c_loc = Vector((cx, wk.lerp(-5.30, -6.25, pull), wk.lerp(5.40, 6.15, pull))) + shk
    c_tgt = Vector((cx, 0.25, 0.24)) + shk * 0.35
    wk.set_cam(cam, cd, c_loc, c_tgt, lens=wk.lerp(43.0, 39.0, pull), fstop=2.8)


def main():
    args = parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rw, rh = (int(x) for x in args.res.lower().split("x"))
    sc, objs = build_world(samples=args.samples, motion_blur=True, tex_dir=args.tex_dir)
    sc.render.resolution_x = rw
    sc.render.resolution_y = rh

    if args.schedule:
        sched = json.loads(Path(args.schedule).read_text(encoding="utf-8"))
        ts_ms = sched["timestamps_wm_ms"]
    else:
        ts_ms = [f * 1000.0 / 30.0 for f in range(320)]

    # Keyframe all 320 frames + linearize F-curves so TRUE Blender EEVEE Motion Blur works natively!
    sc.frame_start = 1
    sc.frame_end = len(ts_ms)
    for f, t_ms in enumerate(ts_ms):
        apply_t(t_ms / 1000.0, objs)
        tk.keyframe_state(objs["anim_objs"], objs["anim_socks"], frame=f + 1)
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
                print(f"[D1-3D] rendered {f + 1}/{total}", flush=True)


if __name__ == "__main__":
    main()
