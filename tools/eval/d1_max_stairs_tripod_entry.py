"""Replay the right-front lead through the first three stairs without a policy."""

import argparse
import csv
import json
from pathlib import Path

from d1_max_stairs_up_open_loop import (
    DT, LEGS, STAIR_TREAD, STAIR_X0, LegModel, build_model, render, simulate,
    smooth_start_and_stop,
)
import numpy as np
from PIL import Image

FBL, FAR, RBL, RAR = range(4)
FIRST_LIFT = 0.48
FOLLOW_LAG = 0.10
FOLLOW_PREP_S = 0.25
FIRST_RIGHT_PLANT = FIRST_LIFT + 0.15
THIRD_LIFT = 2.78
THIRD_REAR_PLANT = 3.22
THIRD_FRONT_PLANT = 3.94
REAR_UNLOAD_M = 0.007
END = 4.35

# Leg, lift time, plant time, intended tread, floor-only endpoint (when any).
PLACEMENTS = (
    (FAR, FIRST_LIFT, FIRST_RIGHT_PLANT, 1, None),
    (FBL, FIRST_LIFT + FOLLOW_LAG + FOLLOW_PREP_S, 1.30, 1, None),
    (RAR, 0.98, 1.30, 0, 0.40),
    (RBL, 1.32, 1.78, 0, 0.48),
    (FAR, 1.32, 1.96, 2, None),
    (FBL, 2.08, 2.78, 2, None),
    (RAR, 2.08, 2.82, 1, None),
    (RBL, THIRD_LIFT, THIRD_REAR_PLANT, 1, None),
    (FAR, THIRD_LIFT, THIRD_FRONT_PLANT, 3, None),
)
# Torso waypoints. The fourth component scales with the riser height.
TORSO = np.array((
    (0.00, 0.369, 0.507, 0.00, 0.0),
    (0.48, 0.490, 0.504, 0.00, 0.0),
    (0.98, 0.597, 0.467, 0.22, 9.0),
    (1.30, 0.685, 0.458, 0.39, 12.0),
    (1.96, 0.780, 0.463, 0.69, 20.0),
    (2.08, 0.796, 0.463, 0.73, 20.0),
    (2.82, 0.927, 0.461, 1.19, 25.0),
    (3.22, 0.994, 0.471, 1.36, 23.0),
    (3.94, 1.088, 0.478, 1.70, 26.0),
    (END, 1.088, 0.478, 1.70, 26.0),
))


def reference(robot, height):
    _, wheels = robot.flat_start()
    wheels[:, 0] += STAIR_X0 - robot.radius - wheels[FAR, 0]
    rear_roll_m = 0.095
    rolled = wheels.copy()
    rolled[2:, 0] += rear_roll_m
    feet0 = rolled.copy()
    paths = []
    for leg, lift, land, tread, floor_x in PLACEMENTS:
        start = feet0[leg].copy()
        if leg == RBL and lift == THIRD_LIFT:
            start[2] += REAR_UNLOAD_M
        target = start.copy()
        target[0] = floor_x if tread == 0 else STAIR_X0 + (tread - 0.5) * STAIR_TREAD
        target[2] = tread * height
        paths.append((leg, lift, land, tread, start, target))
        feet0[leg] = target

    poses, labels, rows = [], [], []
    times = TORSO[:, 0]
    for index in range(round(END / DT) + 1):
        t = round(index * DT, 3)
        roll = rear_roll_m * smooth_start_and_stop(t / FIRST_LIFT)
        feet = wheels.copy()
        feet[2:, 0] += roll
        levels = np.zeros(4, dtype=int)
        support = np.ones(4)
        active = []
        for leg, lift, land, tread, start, target in paths:
            unloading = smooth_start_and_stop((t - lift + 0.08) / 0.10)
            reloading = smooth_start_and_stop((t - land + 0.02) / 0.10)
            support[leg] -= unloading - reloading
            if t < lift:
                continue
            if t >= land:
                feet[leg], levels[leg] = target, tread
                continue
            u = (t - lift) / (land - lift)
            advance = smooth_start_and_stop((u - 0.23) / 0.53)
            feet[leg] = start + advance * (target - start)
            peak = max(start[2], target[2]) + (0.040 if tread else 0.018)
            feet[leg, 2] = start[2] + (peak - start[2]) * smooth_start_and_stop(u / 0.34)
            feet[leg, 2] += (target[2] - peak) * smooth_start_and_stop((u - 0.72) / 0.28)
            levels[leg] = -1
            active.append(LEGS[leg])

        # Briefly unload FBL on its existing tread. Keep RBL unloaded into the shared swing.
        if 1.68 < t < 1.96:
            feet[FBL, 2] += 0.008 * np.sin(np.pi * (t - 1.68) / 0.28) ** 2
            levels[FBL] = -1
            active.append("FBL unload")
        if 2.46 < t < THIRD_LIFT:
            feet[RBL, 2] += REAR_UNLOAD_M * smooth_start_and_stop((t - 2.46) / (THIRD_LIFT - 2.46))
            levels[RBL] = -1
            active.append("RBL unload")

        slot = min(np.searchsorted(times, t, side="right") - 1, len(times) - 2)
        progress = smooth_start_and_stop((t - times[slot]) / (times[slot + 1] - times[slot]))
        x, z, height_scale, pitch = TORSO[slot, 1:] + progress * (TORSO[slot + 1, 1:] - TORSO[slot, 1:])
        shift = 0.045 * np.average(feet[:, 1], weights=support) / 0.215
        qpos = robot.pose(feet, np.array((x, shift, z + height_scale * height)), np.radians(pitch * height / 0.15))
        qpos[robot.qadr[2:, 3]] += roll / robot.radius
        poses.append(qpos)
        if FIRST_LIFT + FOLLOW_LAG <= t < FIRST_LIFT + FOLLOW_LAG + FOLLOW_PREP_S:
            active.append("FBL+RAR prepare")
        phase = "+".join(active) if active else ("rear roll" if t < FIRST_LIFT else "support")
        labels.append((int(max(0, levels[FAR])), phase))
        error = robot.data.geom_xpos[robot.wheels] - (feet + (0, 0, robot.radius - 0.001))
        rows.append(dict(time_s=t, phase=phase, **dict(zip(LEGS, map(int, levels))),
                         knee_above_back_mm=round(robot.knee_above_back_mm(robot.data), 3),
                         max_wheel_target_error_mm=round(float(1000 * np.linalg.norm(error, axis=1).max()), 3)))
    return poses, labels, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--height", type=float, choices=(0.10, 0.15), default=0.15)
    parser.add_argument("--out", type=Path, default=Path("runs/d1_stairs_tripod_entry"))
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shape = (args.height, 5)
    robot = LegModel(build_model(False, exclude_hip_base=True, stair_stage=4, stair_shape=shape))
    poses, labels, plan = reference(robot, args.height)
    actual, measured = simulate(robot, poses, shape[1])
    tripod = {"FBL": 2, "RBL": 1, "RAR": 1}
    window = [row for row in measured if THIRD_LIFT <= row["time_s"] <= THIRD_FRONT_PLANT]
    supported = [all(row[leg] == level for leg, level in tripod.items()) and row["FAR"] == -1 for row in window]
    first_tread = {
        leg: next((a["time_s"] for a, b, c in zip(measured, measured[1:], measured[2:])
                   if a[leg] == b[leg] == c[leg] == 1), None)
        for leg in LEGS
    }
    report = dict(
        stair_height_m=args.height, follow_pair_start_s=FIRST_LIFT + FOLLOW_LAG, follow_lag_s=FOLLOW_LAG,
        planned_shared_lift_s=THIRD_LIFT, planned_left_rear_plant_s=THIRD_REAR_PLANT,
        plan_landings=[dict(leg=LEGS[i], lift_s=round(lift, 2), plant_s=land, tread=tread) for i, lift, land, tread, _ in PLACEMENTS],
        planned_tripod_during_right_front_third_lift=tripod,
        measured_tripod_stable_during_right_front_third_lift=any(a and b and c for a, b, c in zip(supported, supported[1:], supported[2:])),
        measured_frames_in_third_lift_window=len(window),
        planned_max_knee_above_back_mm=max(row["knee_above_back_mm"] for row in plan),
        planned_max_wheel_target_error_mm=max(row["max_wheel_target_error_mm"] for row in plan),
        measured_max_knee_above_back_mm=max(row["max_knee_above_back_mm"] for row in measured),
        measured_first_stable_tread_s=first_tread,
        measured_peak_tread={leg: max(row[leg] for row in measured) for leg in LEGS},
        measured_end=measured[-1],
    )
    for name, rows in (("plan", plan), ("physics", measured)):
        with (args.out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if not args.no_render:
        visual = build_model(True, exclude_hip_base=True, stair_stage=4, stair_shape=shape)
        picks = [round(t / DT) for t in (0.48, 0.62, 1.96, 2.96, 3.22, 3.55)]
        stills = render(visual, poses, labels, args.out / "reference.gif", "REFERENCE", picks)
        render(visual, actual, labels, args.out / "physics.gif", "FREE BODY", ())
        sheet = Image.new("RGB", (360*3, 260*2))
        for i, pick in enumerate(picks):
            sheet.paste(stills[pick].crop((360, 0, 720, 260)), (i % 3 * 360, i // 3 * 260))
        sheet.save(args.out / "sequence.png")
    print(json.dumps({key: value for key, value in report.items() if key != "plan_landings"}, indent=2))


if __name__ == "__main__":
    main()
