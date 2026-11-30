"""Replay the current D1 Max stair controller with zero policy residuals."""

import argparse
from collections import Counter
import csv
from dataclasses import replace
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from rl01.d1_01_flat_pilot_env import LEGS, N_ACT, STATE
from rl01.d1_06_stairs_env import (
    STAIR_X0,
    OmniConfig,
    OmniEnv,
    build_model,
)

CASES = {"10cm_20": (2, (0.10, 20)), "15cm_5": (4, (0.15, 5))}
FRONT = LEGS[:2]
VIEWS = (("Side", 90, -13), ("Front 3/4", 145, -23))
FRAME_SIZE = (384, 256)


def replay(cfg, stage, shape, vx, seconds, seed):
    cfg = replace(cfg, robustness=0.0, episode_s=seconds + 1, stair_all_stages=False)
    env = OmniEnv(1, cfg, seed=seed, training=False, stair_stage=stage, stair_shape=shape)
    try:
        env.command[0] = (vx, 0.0, 0.0)
        zero_action = np.zeros((1, N_ACT), dtype=np.float32)
        poses = [env.state[0].copy()]
        rows = []
        first_rise = dict.fromkeys(FRONT)
        first_landing = dict.fromkeys(FRONT)
        tread_frames = np.zeros(2, dtype=int)
        gaps = Counter()
        outcome = "time_limit"
        height, count = shape

        for step in range(1, math.ceil(seconds / env.dt) + 1):
            _, _, info = env.step(zero_action)
            time = round(step * env.dt, 6)
            poses.append(env.state[0].copy())
            _, _, gravity = env.body_state()
            pitch = np.degrees(np.arcsin(np.clip(-gravity[0, 0], -1, 1)))  # Nose up is positive.
            knee = np.abs(np.degrees(env.state[0, env.q_idx].reshape(4, 3)[:, 2]))
            sensors = env.sensors[0, -1]
            wheels = sensors[env.wheel_sensor:env.wheel_sensor + 28].reshape(1, 4, 7)
            qx, qy = wheels[0, :, 4], wheels[0, :, 5]
            axis_z = np.clip(np.abs(1 - 2 * (qx**2 + qy**2)), 0, 1)
            bottom = wheels[0, :, 2] - (env.radius * np.sqrt(1 - axis_z**2) + env.half_width * axis_z)
            terrain = env.terrain_height(wheels[:, :, 0], wheels[:, :, 1])[0]
            touch = sensors[env.touch_sensor:env.touch_sensor + 4] > 1.0
            supported = touch & (np.abs(bottom - terrain) < 0.025)
            level = np.where(supported, np.rint(terrain / height).astype(int), -1)
            x = env.state[0, env.root]
            climbing = bool(info["climb_active"][0])

            for i, leg in enumerate(FRONT):
                near_stairs = wheels[0, i, 0] >= STAIR_X0 - 2 * env.radius
                if near_stairs and bottom[i] > 0.025 and first_rise[leg] is None:
                    first_rise[leg] = time
                tread_frames[i] = tread_frames[i] + 1 if level[i] == 1 else 0
                if tread_frames[i] == 3 and first_landing[leg] is None:
                    first_landing[leg] = round(time - 2 * env.dt, 6)

            gap = None
            if (level >= 0).all() and 0 < min(level[:2]) < count:
                gap = max(0, int(min(level[:2]) - max(level[2:]) - 1))
                gaps[gap] += 1
            rows.append(dict(
                time_s=time, x_m=float(x), y_m=float(env.state[0, env.root + 1]), vx_m_s=float(info["vx"][0]),
                climbing=climbing, mounting=bool(info["mount_active"][0]),
                phase=float(env.phase[0]), pitch_deg=float(pitch), roll_deg=float(np.degrees(info["roll"][0])),
                tilt_deg=float(np.degrees(info["tilt"][0])),
                rel_height_m=float(info["rel_height"][0]),
                wheelbase_m=float(wheels[0, :2, 0].mean() - wheels[0, 2:, 0].mean()),
                empty_steps=gap,
                **{f"{leg}_knee_flex_deg": float(knee[i]) for i, leg in enumerate(LEGS)},
                **{f"{leg}_wheel_bottom_m": float(bottom[i]) for i, leg in enumerate(LEGS)},
                **{f"{leg}_support_level": int(level[i]) for i, leg in enumerate(LEGS)},
            ))
            if info["fall"][0] or info["success"][0]:
                outcome = "fall" if info["fall"][0] else "success"
                break

        climb_rows = [row for row in rows if row["climbing"]]

        def limits(key, samples):
            return [round(fn(row[key] for row in samples), 3) for fn in (min, max)] if samples else None

        report = dict(
            outcome=outcome, elapsed_s=rows[-1]["time_s"], final_x_m=round(rows[-1]["x_m"], 3),
            climb_start_s=climb_rows[0]["time_s"] if climb_rows else None,
            first_wheel_rise_s=first_rise, first_step_landing_s=first_landing,
            pitch_range_deg=limits("pitch_deg", rows),
            roll_range_deg=limits("roll_deg", rows), terminal_tilt_deg=round(rows[-1]["tilt_deg"], 3),
            climb_rel_height_range_m=limits("rel_height_m", climb_rows),
            climb_wheelbase_range_m=limits("wheelbase_m", climb_rows),
            climb_rear_knee_flex_range_deg={leg: limits(f"{leg}_knee_flex_deg", climb_rows) for leg in LEGS[2:]},
            empty_steps_four_wheel_support_frames=dict(sorted(gaps.items())),
            max_support_level={leg: max(row[f"{leg}_support_level"] for row in rows) for leg in LEGS},
        )
        return np.array(poses), rows, report, env.dt
    finally:
        env.close()


def render_replay(model, poses, rows, dt, out, label, report):
    width, height = FRAME_SIZE
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    root = 1 + model.joint("root").qposadr.item()
    sheet = Image.new("RGB", (width * 3, height * 2))
    start = round((report["climb_start_s"] or 0.0) / dt)
    last = len(poses) - 1
    landmarks = [0, start, start + round(0.24 / dt), last]
    landings = [round(t / dt) for t in report["first_step_landing_s"].values() if t is not None]
    landmarks.extend(landings)
    for offset in (0.48, 0.72, 1.0):
        if len(landmarks) >= 6:
            break
        landmarks.append(start + round(offset / dt))
    contact_steps = sorted(min(step, last) for step in landmarks)
    stride = max(1, round(0.04 / dt))
    video_steps = list(range(0, last, stride)) + [last]
    video_step_set = set(video_steps)
    frames = []

    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for step in sorted(video_step_set.union(contact_steps)):
            mujoco.mj_setState(model, data, poses[step], STATE)
            mujoco.mj_forward(model, data)
            x, y, z = poses[step, root:root + 3]
            camera.lookat[:] = (x + 0.08, y, max(0.25, z - 0.13))
            camera.distance = 1.9
            frame = Image.new("RGB", (width * len(VIEWS), height))
            row = rows[step - 1] if step else None
            levels = [row[f"{leg}_support_level"] for leg in LEGS] if row else []
            for i, (view, azimuth, elevation) in enumerate(VIEWS):
                camera.azimuth, camera.elevation = azimuth, elevation
                renderer.update_scene(data, camera=camera)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                image = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, width, 34), fill="#192029")
                draw.text((8, 3), f"{label} | {view} | {step * dt:5.2f}s", fill="white")
                if row:
                    phase = "mount" if row["mounting"] else ("climb" if row["climbing"] else "drive")
                    draw.text((8, 18), f"{phase}  pitch {row['pitch_deg']:+.1f} deg  support {levels}", fill="white")
                if i == 0:
                    for tile, index in enumerate(contact_steps):
                        if index == step:
                            sheet.paste(image, (tile % 3 * width, tile // 3 * height))
                frame.paste(image, (i * width, 0))
            if step in video_step_set:
                frames.append(frame.quantize(colors=128))

    durations = [round((b - a) * dt * 1000) for a, b in zip(video_steps, video_steps[1:])]
    frames[0].save(out / "replay.gif", save_all=True, append_images=frames[1:],
                   duration=durations + [800], loop=0)
    sheet.save(out / "filmstrip.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument("--out", type=Path, default=Path("runs/d1_stairs_zero_replay"))
    parser.add_argument("--config", type=Path, help="Optional stair training config.json")
    parser.add_argument("--vx", type=float, default=0.50)
    parser.add_argument("--seconds", type=float, default=28.0)
    parser.add_argument("--seed", type=int, default=719)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    if any(not math.isfinite(v) or v <= 0 for v in (args.vx, args.seconds)):
        parser.error("--vx and --seconds must be finite and positive")

    cfg = OmniConfig(stairs=True, free_gait=True, twist_turn=True, omni_brake=True, stair_max_vx=0.50)
    if args.config:
        cfg = OmniConfig(**json.loads(args.config.read_text())["env"])
    if not (cfg.stairs and cfg.free_gait):
        parser.error("configuration must enable stairs and free_gait")

    cases = CASES if args.case == "all" else {args.case: CASES[args.case]}
    for name, (stage, shape) in cases.items():
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        poses, rows, report, dt = replay(cfg, stage, shape, args.vx, args.seconds, args.seed)
        report.update(case=name, command_vx_m_s=args.vx, action_dimensions=N_ACT, action_value=0,
                      seed=args.seed, config=str(args.config) if args.config else None)
        (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        with (out / "trace.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}: {report['outcome']} at {report['elapsed_s']:.2f}s; "
              f"first step {report['first_step_landing_s']}; {out}", flush=True)
        if not args.no_render:
            visual_model = build_model(visual=True, exclude_hip_base=cfg.twist_turn,
                                       stair_stage=stage, stair_shape=shape, stair_top=cfg.stair_top)
            render_replay(visual_model, poses, rows, dt, out, name, report)


if __name__ == "__main__":
    main()
