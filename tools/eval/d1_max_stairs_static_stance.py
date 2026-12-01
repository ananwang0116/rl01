"""Hold the D1 Max with front wheels on tread 3, right rear on 2, left rear on 1.

Run from the repository root:
    .venv/bin/python tools/eval/d1_max_stairs_static_stance.py --seconds 30
    .venv/bin/python tools/eval/d1_max_stairs_static_stance.py --front-plus-ten --view
"""
import argparse
import csv
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from d1_max_stairs_up_open_loop import LegModel
from rl01.d1_06_stairs_env import STAIR_TREAD, STAIR_X0, build_model
from rl01.d1_01_flat_pilot_env import STATE
from rl01.d1_10_stair_stance_env import StanceStairConfig, StanceStairsEnv

STAIR_HEIGHT = 0.15
LEVELS = np.array([3, 3, 1, 2])
LEG_LABELS = ("FL", "FR", "RL", "RR")
MIN_LOAD_N = 5.0
REAR_STANCE = Path("runs/d1_stairs_static_stance_rear/summary.json")
ADJUSTED_STANCE = Path("runs/d1_stairs_static_stance_front_plus10")


def support_loads(robot, data, tread_ids):
    loads = np.zeros(4)
    other_contact = False
    force = np.empty(6)
    for i, contact in enumerate(data.contact):
        g1, g2 = contact.geom
        leg = np.flatnonzero((robot.wheels == g1) | (robot.wheels == g2))
        mujoco.mj_contactForce(robot.model, data, i, force)
        if len(leg) == 1:
            wheel = robot.wheels[leg[0]]
            ground = g2 if g1 == wheel else g1
            normal_z = abs(contact.frame[2])
            if ground == tread_ids[leg[0]] and normal_z >= 0.9:
                loads[leg[0]] += force[0] * normal_z
                continue
        other_contact |= force[0] > 1.0
    return loads, other_contact


def hold_stance(robot, seconds, *, initial=None, tread_depth=STAIR_TREAD):
    model = robot.model
    if initial is None:
        feet = np.column_stack((
            STAIR_X0 + (LEVELS - 1) * tread_depth + [.125, .125, .120, .085],
            [.218, -.218, .218, -.218],
            LEVELS * STAIR_HEIGHT,
        ))
        initial = robot.pose(feet, np.array((1.235, 0.0, .835)), np.radians(20.0))
    # Keep the two front position targets mirrored about the sagittal plane.
    mirror = np.array([-1, 1, 1])
    front = initial[robot.qadr[:2, :3]]
    common = 0.5 * (front[0] + mirror * front[1])
    initial[robot.qadr[:2, :3]] = [common, mirror * common]

    data = mujoco.MjData(model)
    wheel_act = robot.actuators[:, 3]
    model.actuator_gainprm[wheel_act, 0] = 95.0
    model.actuator_biasprm[wheel_act, 1:3] = (-95.0, -9.0)
    data.qpos[:] = initial
    data.ctrl[robot.actuators] = initial[robot.qadr]
    mujoco.mj_forward(model, data)
    tread_ids = np.array([model.geom(f"stair{i - 1}").id for i in LEVELS])
    pose, rows = [], []
    count = round(seconds / model.opt.timestep)
    for step in range(count + 1):
        loads, other_contact = support_loads(robot, data, tread_ids)
        rot = data.xmat[robot.base_id].reshape(3, 3)
        pitch = np.degrees(np.arcsin(rot[2, 0]))
        roll = np.degrees(np.arctan2(rot[2, 1], rot[2, 2]))
        stable = bool((loads >= MIN_LOAD_N).all() and not other_contact and abs(roll) < 30 and abs(pitch) < 50)
        front = data.qpos[robot.qadr[:2, :3]]
        front_error = np.max(np.abs(np.degrees(front[0] - mirror * front[1])))
        wheel_turn = np.degrees(data.qpos[robot.qadr[:, 3]] - initial[robot.qadr[:, 3]])
        row = {
            "seconds": step * model.opt.timestep,
            "four_treads_loaded": stable,
            "unexpected_loaded_contact": other_contact,
            "pitch_deg": pitch,
            "roll_deg": roll,
            "base_travel_mm": 1000 * np.linalg.norm(data.qpos[:3] - initial[:3]),
            "front_mirror_error_deg": front_error,
        }
        for i, leg in enumerate(LEG_LABELS):
            row[f"{leg}_tread_load_N"] = loads[i]
            row[f"{leg}_wheel_turn_deg"] = wheel_turn[i]
        rows.append(row)
        pose.append(data.qpos.copy())
        if step < count:
            mujoco.mj_step(model, data)
    # Report the continuous four-wheel hold ending at the final measured instant.
    interruptions = [i for i, row in enumerate(rows) if not row["four_treads_loaded"]]
    first_held = interruptions[-1] + 1 if interruptions else 0
    tail = rows[first_held:]
    final_knees, _, _ = robot.measurements(data)
    rear_wheel = data.geom_xpos[robot.wheels[2:]]
    rear_knee = data.xpos[robot.knees[2:]]
    shank = rear_knee - rear_wheel
    forward_shank_deg = np.degrees(np.arctan2(shank[:, 0], shank[:, 2]))
    first_tread_riser_top = np.array((STAIR_X0 + tread_depth, 2 * STAIR_HEIGHT))
    summary = {
        "step_height_m": STAIR_HEIGHT,
        "tread_depth_m": tread_depth,
        "wheel_diameter_m": float(2 * model.geom_size[robot.wheels[0], 0]),
        "tread_levels": dict(zip(LEG_LABELS, LEVELS.tolist())),
        "simulated_s": rows[-1]["seconds"],
        "support_threshold_N": MIN_LOAD_N,
        "continuous_supported_s": (len(tail) - 1) * model.opt.timestep if tail else 0.0,
        "support_start_s": rows[first_held]["seconds"] if tail else None,
        "final_pitch_deg": rows[-1]["pitch_deg"],
        "final_roll_deg": rows[-1]["roll_deg"],
        "peak_base_travel_mm": max(row["base_travel_mm"] for row in rows),
        "peak_front_mirror_error_deg": max(row["front_mirror_error_deg"] for row in rows),
        "final_knee_inner_sagittal_deg": dict(zip(LEG_LABELS, final_knees.tolist())),
        "final_rear_hip_mean_z_m": data.xpos[robot.shoulders[2:], 2].mean(),
        "final_rear_wheel_x_m": dict(zip(LEG_LABELS[2:], rear_wheel[:, 0].tolist())),
        "final_rear_shank_forward_deg": dict(zip(LEG_LABELS[2:], forward_shank_deg.tolist())),
        "final_left_rear_knee_xz_m": rear_knee[0, [0, 2]].tolist(),
        "final_left_rear_knee_to_riser_top_m": np.linalg.norm(rear_knee[0, [0, 2]] - first_tread_riser_top),
        "final_tread_load_N": {leg: rows[-1][f"{leg}_tread_load_N"] for leg in LEG_LABELS},
        "min_continuous_tread_load_N": {leg: min(row[f"{leg}_tread_load_N"] for row in tail) for leg in LEG_LABELS}
        if tail else {},
        "peak_wheel_turn_deg": max(abs(row[f"{leg}_wheel_turn_deg"]) for row in rows for leg in LEG_LABELS),
        "initial_qpos": initial.tolist(),
        "control": data.ctrl.tolist(),
    }
    return pose, rows, summary


def adjust_front_knees(cfg, visual, seconds):
    env = StanceStairsEnv(1, REAR_STANCE, cfg, visual=visual, training=False)
    try:
        model = env.model
        robot = LegModel(model)
        data = mujoco.MjData(model)
        mujoco.mj_setState(model, data, env.start, STATE)
        mujoco.mj_forward(model, data)
        old_angles, _, _ = robot.measurements(data)
        old_pitch = np.arcsin(data.xmat[robot.base_id, 6])
        rear_hip = data.xpos[robot.shoulders[2:]].mean(axis=0)
        torso = data.xmat[robot.base_id].reshape(3, 3)
        pivot = (rear_hip - data.qpos[:3]) @ torso
        centers = data.geom_xpos[robot.wheels].copy()
        old_centers = centers.copy()
        centers[:2, 0] = centers[:2, 0].mean()
        centers[:2, 1] = np.array((1., -1.)) * np.abs(centers[:2, 1]).mean()
        centers[:2, 2] = centers[:2, 2].mean()
        # Rotate about the rear hip, then solve all four joints for the preserved wheel locations.
        pitch = old_pitch + np.radians(3.5)
        c, s = np.cos(pitch), np.sin(pitch)
        rotation = np.array(((c, 0, -s), (0, 1, 0), (s, 0, c)))
        base = rear_hip - rotation @ pivot
        base[1] = 0.
        leg_q, _ = robot.leg_pose(centers, base, np.asarray(pitch))
        initial = data.qpos.copy()
        initial[:3] = base
        initial[3:7] = (np.cos(pitch / 2), 0., -np.sin(pitch / 2), 0.)
        initial[robot.qadr[:, :3]] = leg_q
        poses, rows, summary = hold_stance(robot, seconds, initial=initial, tread_depth=cfg.tread_depth)
        summary["baseline_knee_inner_sagittal_deg"] = dict(zip(LEG_LABELS, old_angles.tolist()))
        data.qpos[:] = poses[-1]
        mujoco.mj_forward(model, data)
        summary["wheel_center_travel_from_baseline_mm"] = dict(zip(
            LEG_LABELS, (1000 * np.linalg.norm(data.geom_xpos[robot.wheels] - old_centers, axis=1)).tolist(),
        ))
        return model, poses, rows, summary
    finally:
        env.close()


def render_stance(model, poses, rows, output):
    data = mujoco.MjData(model)
    width, height = 480, 340
    camera = mujoco.MjvCamera()
    camera.distance = 1.94
    dt = model.opt.timestep
    picks = sorted({0, len(poses) - 1}
                   | set(range(0, min(round(2 / dt), len(poses)), round(0.10 / dt)))
                   | set(range(round(2 / dt), len(poses), round(1 / dt))))
    frames = []
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for index in picks:
            data.qpos[:] = poses[index]
            mujoco.mj_forward(model, data)
            camera.lookat[:] = (data.qpos[0] + 0.02, data.qpos[1], 0.59)
            frame = Image.new("RGB", (2 * width, height))
            for side, (name, azimuth, elevation) in enumerate((
                ("View from below the stairs", -25, -34), ("Left side", -90, -14),
            )):
                camera.azimuth, camera.elevation = azimuth, elevation
                renderer.update_scene(data, camera=camera)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                picture = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(picture)
                draw.rectangle((0, 0, width, 42), fill="#17212a")
                draw.text((9, 6), f'{name}  |  {rows[index]["seconds"]:05.2f} s  |  15 cm rise', fill="#ffffff")
                label = "FL / FR on 3  |  RR on 2  |  RL on 1"
                draw.text((9, 23), label, fill="#cbdce7")
                frame.paste(picture, (width * side, 0))
            frames.append(frame.quantize(colors=128))
            if index == picks[-1]:
                frame.save(output / "stance.png")
    durations = [round(1000 * dt * (b - a)) for a, b in zip(picks, picks[1:])]
    frames[0].save(output / "hold.gif", save_all=True, append_images=frames[1:], duration=durations + [1000], loop=0)


def view_stance(model, pose, seconds):
    from mujoco import viewer

    data = mujoco.MjData(model)
    data.qpos[:] = pose
    data.time = seconds
    mujoco.mj_forward(model, data)
    with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = (pose[0] + 0.02, pose[1], 0.59)
            window.cam.distance = 1.94
            window.cam.azimuth = -25
            window.cam.elevation = -34
        # Hold the measured frame still while the viewer's camera remains interactive.
        while window.is_running():
            window.sync()
            time.sleep(1 / 30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--front-plus-ten", action="store_true", help="Use the 19 cm wheels and open both front knees by 10 degrees")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--no-render", action="store_true")
    display.add_argument("--view", action="store_true", help="Open the final measured pose in the interactive viewer")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 0.002:
        parser.error("--seconds must be at least one 2 ms physics step")
    if args.front_plus_ten:
        cfg = StanceStairConfig(tread_depth=.265, wheel_diameter=.19)
        model, poses, rows, summary = adjust_front_knees(cfg, not args.no_render, args.seconds)
        output = args.out or ADJUSTED_STANCE
    else:
        model = build_model(not args.no_render, stair_stage=4, exclude_hip_base=True)
        poses, rows, summary = hold_stance(LegModel(model), args.seconds)
        output = args.out or REAR_STANCE.parent
    if args.view:
        view_stance(model, poses[-1], summary["simulated_s"])
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / "contacts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = json.dumps(summary, indent=2)
    (output / "summary.json").write_text(report + "\n")
    if not args.no_render:
        render_stance(model, poses, rows, output)
    print(report)


if __name__ == "__main__":
    main()
