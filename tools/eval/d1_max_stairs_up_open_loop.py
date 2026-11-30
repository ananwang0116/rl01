"""D1 Max stair-up reference and free-body MuJoCo replay, with no policy.

Run from the repository root:
    MUJOCO_GL=egl .venv/bin/python tools/eval/d1_max_stairs_up_open_loop.py
"""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from rl01.d1_01_flat_pilot_env import JOINT_NAMES, LEGS
from rl01.d1_02_champ_ik import WheelLegIK
from rl01.d1_06_stairs_env import STAIR_MAX_STEPS, STAIR_TREAD, STAIR_X0, build_model

VX = 0.50
DT = 0.01
# Two alternating diagonal beats advance a full tread. The first two get extra time.
BEAT_S = STAIR_TREAD / (2 * VX)
PAIRS = ((1, 2), (0, 3))
CLEARANCE = 0.045
STAIR_START_X = STAIR_X0 - 0.135
CAMERAS = ((-66, -36, "high 3/4"), (-90, -11, "side"))
LOAD_SHIFT_M = 0.020
BODY_FORWARD_M = 0.045
BODY_HEIGHT_M = 0.438
FLAT_KNEE_DEG = 100.0
STAIR_PREP_KNEE_DEG = 135.0
STARTUP_PREP_S = 0.38
STARTUP_SWING_S = 0.38
FIRST_LIFT_S = 2.50
FIRST_SETTLE_S = 0.12
FIRST_REAR_ADVANCE_M = 0.22
# Leave room for the torque-limited servos to overshoot the reference.
KNEE_BACK_MARGIN_M = 0.052


def ease(value):
    u = np.clip(value, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def smooth_start_and_stop(value):
    u = np.clip(value, 0.0, 1.0)
    return u**3 * (10 + u * (-15 + 6 * u))


def plan_steps(height, count, miss_beat, initial_feet):
    """Generate timed contacts from a scripted initial state and optional failed placements."""
    levels = np.zeros(4, dtype=int)
    feet = initial_feet
    steps = []
    for beat in range(1, 4 * count + 5):
        if min(levels) == count:
            break
        front, rear = PAIRS[(beat - 1) % 2]
        partner = 1 - front
        other_rear = 5 - rear
        target = levels.copy()
        target[front] = min(count, max(levels[front] + 1, levels[partner]))
        rear_cap = max(0, max(target[:2]) - 2)
        if min(levels[:2]) == count:
            rear_cap = count
        target[rear] = min(rear_cap, max(levels[rear] + 1, levels[other_rear]))
        end = feet.copy()
        planned = target.copy()
        if beat == miss_beat:
            # Replay one explicit missed diagonal beat. Both wheels settle on their old support.
            target[[front, rear]] = levels[[front, rear]]
        for leg in (front, rear):
            if beat == miss_beat:
                continue
            if target[leg] > levels[leg]:
                end[leg, 0] = STAIR_X0 + (target[leg] - 0.5) * STAIR_TREAD
                end[leg, 2] = target[leg] * height
            elif leg == rear and target[leg] == 0:
                end[leg, 0] = min(STAIR_START_X, max(feet[leg, 0], end[front, 0] - 0.50))
                if beat <= 2:
                    end[leg, 0] = min(end[leg, 0], feet[leg, 0] + FIRST_REAR_ADVANCE_M)
            elif leg == front and target[leg] == count and levels[rear] < count:
                # Make room for the rears on the long landing at the top.
                end[leg, 0] = max(feet[leg, 0], STAIR_X0 + (count - 0.5) * STAIR_TREAD
                                 + (0.27 if levels[rear] < count - 1 else 0.50))
        steps.append(dict(beat=beat, pair=(front, rear), start=feet, end=end, before=levels,
                          planned=planned, after=target))
        feet, levels = end, target
    return steps


class LegModel:
    def __init__(self, model):
        self.model = model
        self.data = data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        mujoco.mj_forward(model, data)
        self.wheels = np.array([model.geom(f"{leg}_FOOT_LINK_collision").id for leg in LEGS])
        self.knees = np.array([model.body(f"{leg}_KNEE_LINK").id for leg in LEGS])
        self.shoulders = np.array([model.body(f"{leg}_HIP_LINK").id for leg in LEGS])
        self.hips = np.array([model.body(f"{leg}_ABAD_LINK").pos for leg in LEGS])
        self.base_id = model.body("BASE_LINK").id
        back = model.geom("BASE_LINK_collision")
        self.back_height = float(back.pos[2] + back.size[2])
        shoulder_local = model.body_pos[self.shoulders]
        knee_local = model.body_pos[self.knees]
        self.knee_y = shoulder_local[:, 1] + knee_local[:, 1]
        self.shoulder_z = shoulder_local[:, 2]
        dz, dx, dp = np.meshgrid(np.linspace(0, 0.20, 11), np.linspace(0, -0.12, 7),
                                np.radians([0, 4, 8, 12]), indexing="ij")
        self.pose_offsets = np.column_stack((dx.ravel(), np.zeros(dx.size), dz.ravel()))
        self.pitch_offsets = dp.ravel()
        joints = [model.joint(name) for name in JOINT_NAMES]
        self.qadr = np.array([joint.qposadr.item() for joint in joints]).reshape(4, 4)
        self.dadr = np.array([joint.dofadr.item() for joint in joints]).reshape(4, 4)
        self.actuators = np.array([model.actuator(name).id for name in JOINT_NAMES]).reshape(4, 4)
        self.leg_limits = model.jnt_range[1:].reshape(4, 4, 2)[:, :3]
        self.radius = model.geom_size[self.wheels[0], 0]
        home = data.qpos[self.qadr[:, :3]].ravel()
        self.ik = WheelLegIK(model, data, LEGS, home, self.wheels)
        self.shoulder_x = self.hips[:, 0] + self.ik.thigh_x

    def flat_start(self):
        thigh, shin = self.ik.thigh_len[0], self.ik.shin_len[0]
        reach = np.sqrt(thigh**2 + shin**2 - 2 * thigh * shin * np.cos(np.radians(FLAT_KNEE_DEG)))
        base = np.array((STAIR_START_X - self.shoulder_x[0], 0.0, self.radius - 0.001 + reach - self.hips[0, 2]))
        feet = np.column_stack((base[0] + self.shoulder_x, [0.215, -0.215, 0.215, -0.215], np.zeros(4)))
        return base, feet

    def leg_pose(self, centers, base, pitch):
        sine, cosine = np.sin(pitch), np.cos(pitch)
        x, y, z = np.moveaxis(centers - base[..., None, :], -1, 0)
        relative = np.stack((x * cosine[..., None] + z * sine[..., None], y,
                             -x * sine[..., None] + z * cosine[..., None]), axis=-1) - self.hips
        return self.ik.solve(relative) + self.ik.home_correction, relative

    def knee_z(self, joints):
        abd, hip = joints[..., 0], joints[..., 1]
        return self.hips[:, 2] + np.sin(abd) * self.knee_y + np.cos(abd) * (
            self.shoulder_z - self.ik.thigh_len * np.cos(hip)
        )

    def pose(self, feet, base, pitch):
        data = self.data
        centers = feet + (0, 0, self.radius - 0.001)
        joints, _ = self.leg_pose(centers, base, pitch)
        ceiling = self.back_height - KNEE_BACK_MARGIN_M
        if self.knee_z(joints).max() > ceiling:
            # Look for a nearby torso pose that keeps the intended footholds and
            # lowers the knee relative to the back, without extending a leg past reach.
            bases = base + self.pose_offsets
            pitches = pitch + self.pitch_offsets
            solutions, relative = self.leg_pose(centers, bases, pitches)
            dx = relative[..., 0] - self.ik.thigh_x
            reach = np.sqrt(np.maximum(0, np.sum(relative[..., 1:] ** 2, axis=-1) - self.ik.side_y**2) + dx**2)
            overreach = np.maximum(0, reach - self.ik.thigh_len - self.ik.shin_len).max(axis=1)
            overheight = np.maximum(0, self.knee_z(solutions).max(axis=1) - ceiling)
            score = np.linalg.norm(self.pose_offsets, axis=1) + 0.35 * self.pitch_offsets
            score += 20 * (overheight + overreach)
            best = int(score.argmin())
            base, pitch, joints = bases[best], pitches[best], solutions[best]

        joints = np.clip(joints, self.leg_limits[:, :, 0], self.leg_limits[:, :, 1])
        # Guarantee the back limit in the reference if a requested foothold is infeasible.
        abd = joints[:, 0]
        cosine = np.cos(abd)
        limit = (self.hips[:, 2] + np.sin(abd) * self.knee_y + cosine * self.shoulder_z - ceiling)
        max_hip = np.arccos(np.clip(limit / (cosine * self.ik.thigh_len), -1.0, 1.0))
        joints[:, 1] = np.clip(joints[:, 1], -max_hip, max_hip)
        data.qpos[:3] = base
        data.qpos[3:7] = (np.cos(pitch / 2), 0, -np.sin(pitch / 2), 0)
        data.qpos[self.qadr[:, :3]] = joints
        # Cancel the sagittal rotation of the knee with wheel joint position.
        # This holds the tire's world angle in the reference during leg swings.
        data.qpos[self.qadr[:, 3]] = pitch - data.qpos[self.qadr[:, 1:3]].sum(axis=1)
        mujoco.mj_forward(self.model, data)
        return data.qpos.copy()

    def knee_above_back_mm(self, data):
        """Signed distance of the highest knee from the back plane, in torso coordinates."""
        up = data.xmat[self.base_id].reshape(3, 3)[:, 2]
        relative = data.xpos[self.knees] - data.xpos[self.base_id]
        return float(1000 * ((relative @ up).max() - self.back_height))

    def measurements(self, data):
        wheel = data.geom_xpos[self.wheels]
        knee = data.xpos[self.knees]
        shoulder = data.xpos[self.shoulders]
        thigh = (shoulder - knee)[:, [0, 2]]
        shin = (wheel - knee)[:, [0, 2]]
        cosine = (thigh * shin).sum(axis=1) / (np.linalg.norm(thigh, axis=1) * np.linalg.norm(shin, axis=1))
        knee_deg = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        shin_deg = np.degrees(np.arctan2(np.abs(shin[:, 0]), -shin[:, 1]))
        return knee_deg, shin_deg, 1000 * (wheel[:, 0] - shoulder[:, 0])


def neutral(feet):
    span = feet[:2, 0].mean() - feet[2:, 0].mean()
    rise = feet[:2, 2].mean() - feet[2:, 2].mean()
    pitch = np.clip(0.78 * np.arctan2(rise, max(span, 0.30)), 0.0, np.radians(25))
    body = np.array((feet[:, 0].mean() + BODY_FORWARD_M, 0.0, feet[:, 2].mean() + BODY_HEIGHT_M))
    return body, pitch


def reference(robot, steps, flat_base):
    poses, labels, events = [], [], []
    max_foot_error_mm = 0.0
    for step in steps:
        beat, (front, rear) = step["beat"], step["pair"]
        start, end = step["start"], step["end"]
        base0, pitch0 = neutral(start)
        base1, pitch1 = neutral(end)
        if beat == 1:
            base0 = flat_base
        if beat <= 2:
            prep_pitch = pitch0
            # In the sagittal plane, put the wheel beneath the knee with an
            # open knee on the stepping front leg. On beat 2 it is still on
            # the lower tread, so the other leg can hold the higher support.
            hip_x = robot.shoulder_x[front]
            hip_z = robot.hips[front, 2]
            thigh = robot.ik.thigh_len[front]
            knee = np.radians(STAIR_PREP_KNEE_DEG)
            prep_base = base0.copy()
            prep_base[0] = start[front, 0] - hip_x * np.cos(prep_pitch) + hip_z * np.sin(prep_pitch) + thigh * np.sin(knee)
            prep_base[2] = start[front, 2] + robot.radius - 0.001 + robot.ik.shin_len[front] - thigh * np.cos(knee)
            prep_base[2] -= hip_x * np.sin(prep_pitch) + hip_z * np.cos(prep_pitch)
        else:
            # Follow the stair slope without rearing up or dipping the torso
            # before each diagonal exchange.
            prep_base = base0.copy()
            prep_pitch = pitch0
        prep_base[1] = LOAD_SHIFT_M * np.sign(start[1 - front, 1])
        prep_s = FIRST_LIFT_S if beat == 1 else STARTUP_PREP_S if beat == 2 else 0.04
        n_prep = round(prep_s / DT)
        n_swing = round((STARTUP_SWING_S if beat <= 2 else BEAT_S - 0.04) / DT)

        prep_frame = len(poses) + n_prep - 1
        transition_frames = n_prep - 1 - (round(FIRST_SETTLE_S / DT) if beat == 1 else 0)
        for i in range(n_prep):
            progress = i / transition_frames
            w = smooth_start_and_stop(progress) if beat == 1 else ease(progress)
            poses.append(robot.pose(start, (1 - w) * base0 + w * prep_base,
                                    (1 - w) * pitch0 + w * prep_pitch))
            labels.append((beat, "settle" if beat == 1 and i >= transition_frames else "lean"))
        lift_frame = len(poses)
        for i in range(1, n_swing + 1):
            u = i / n_swing
            feet = start.copy()
            for leg in (front, rear):
                if np.allclose(start[leg], end[leg]) and step["planned"][leg] == step["before"][leg]:
                    continue
                delayed = u if leg == front or beat > 2 else np.clip((u - 0.10) / 0.90, 0.0, 1.0)
                progress = ease((delayed - 0.29) / 0.46)
                feet[leg, :2] = (1 - progress) * start[leg, :2] + progress * end[leg, :2]
                peak = max(start[leg, 2], end[leg, 2]) + CLEARANCE
                if np.allclose(start[leg], end[leg]) and step["planned"][leg] > step["before"][leg]:
                    peak += CLEARANCE
                rise = ease(delayed / 0.29)
                lower = ease((delayed - 0.75) / 0.25)
                feet[leg, 2] = start[leg, 2] + rise * (peak - start[leg, 2]) + lower * (end[leg, 2] - peak)
            if beat == 1:
                # The other front leg follows slightly while FAR takes the lead.
                feet[0, 2] += 0.006 * np.sin(np.pi * np.clip((u - 0.12) / 0.88, 0, 1)) ** 2
            # Lift the right wheel before moving the torso toward its next support.
            w = smooth_start_and_stop((u - 0.29) / 0.71) if beat == 1 else ease(u)
            base = (1 - w) * prep_base + w * base1
            pitch = (1 - w) * prep_pitch + w * pitch1
            poses.append(robot.pose(feet, base, pitch))
            centers = feet + (0, 0, robot.radius - 0.001)
            error = np.linalg.norm(robot.data.geom_xpos[robot.wheels] - centers, axis=1).max()
            max_foot_error_mm = max(max_foot_error_mm, 1000 * float(error))
            labels.append((beat, "swing" if i < n_swing else "plant"))
        events.append(dict(
            beat=beat, pair=[LEGS[i] for i in (front, rear)],
            before=step["before"].tolist(), target=step["planned"].tolist(), after=step["after"].tolist(),
            prep_frame=prep_frame, lift_frame=lift_frame, prep_measured_leg=LEGS[front], landing_frame=len(poses) - 1,
        ))
    return poses, labels, events, max_foot_error_mm


def tread_contacts(robot, data, count):
    """Read stair IDs from load-bearing, upward-facing MuJoCo contacts."""
    result = np.full(4, -1, dtype=int)
    level_by_geom = {robot.model.geom("floor").id: 0}
    level_by_geom.update({robot.model.geom(f"stair{i}").id: i + 1 for i in range(count)})
    force = np.zeros(6)
    for i in range(data.ncon):
        contact = data.contact[i]
        if abs(contact.frame.reshape(3, 3)[0, 2]) < 0.7:
            continue
        for leg, wheel in enumerate(robot.wheels):
            if wheel in contact.geom:
                ground = contact.geom[1] if contact.geom[0] == wheel else contact.geom[0]
                if ground in level_by_geom:
                    mujoco.mj_contactForce(robot.model, data, i, force)
                    if force[0] > 1.0:
                        result[leg] = max(result[leg], level_by_geom[ground])
    return result


def simulate(robot, poses, count):
    model = robot.model
    data = mujoco.MjData(model)
    wheel_act = robot.actuators[:, 3]
    # Use the same 50 N m motor limit as the MJCF. Turn the velocity servos
    # into position brakes so a support wheel is not driven up a riser.
    model.actuator_gainprm[wheel_act, 0] = 95.0
    model.actuator_biasprm[wheel_act, 1:3] = (-95.0, -9.0)
    data.qpos[:] = poses[0]
    data.ctrl[robot.actuators] = poses[0][robot.qadr]
    mujoco.mj_forward(model, data)
    substeps = round(DT / model.opt.timestep)
    physics, rows = [], []
    velocity = np.zeros(6)
    for index, target in enumerate(poses):
        previous = poses[max(0, index - 1)]
        knee_above_back_mm = -np.inf
        for j in range(substeps):
            q = previous + ((j + 1) / substeps) * (target - previous)
            data.ctrl[robot.actuators] = q[robot.qadr]
            mujoco.mj_step(model, data)
            mujoco.mj_kinematics(model, data)
            knee_above_back_mm = max(knee_above_back_mm, robot.knee_above_back_mm(data))
        mujoco.mj_forward(model, data)
        body_z = data.xmat[model.body("BASE_LINK").id, 8]
        levels = tread_contacts(robot, data, count)
        spin = {}
        for leg, wheel in zip(LEGS, robot.wheels):
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, wheel, velocity, 0)
            axle = data.geom_xmat[wheel].reshape(3, 3)[:, 2]
            spin[f"{leg}_wheel_rad_s"] = float(velocity[:3] @ axle)
        rows.append(dict(frame=index, time_s=round((index + 1) * DT, 3), x_m=float(data.qpos[0]),
                         y_m=float(data.qpos[1]), vx_m_s=float(data.qvel[0]),
                         tilt_deg=float(np.degrees(np.arccos(np.clip(body_z, -1, 1)))),
                         max_knee_above_back_mm=round(knee_above_back_mm, 3),
                         **{leg: int(levels[i]) for i, leg in enumerate(LEGS)}, **spin))
        physics.append(data.qpos.copy())
        if body_z < 0.50 or abs(data.qpos[1]) > 0.50:
            break
    return physics, rows


def render(model, poses, labels, out, name, picks):
    width, height = 360, 260
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    frames, stills = [], {}
    last = len(poses) - 1
    stride = round(0.04 / DT)
    video = set(range(0, last, stride)) | {last}
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        for i in sorted(video | set(picks)):
            data.qpos[:] = poses[i]
            mujoco.mj_forward(model, data)
            camera.lookat[:] = (data.qpos[0] + 0.08, data.qpos[1], max(0.23, data.qpos[2] - 0.14))
            camera.distance = 1.60
            frame = Image.new("RGB", (2 * width, height))
            for j, (azimuth, elevation, view) in enumerate(CAMERAS):
                camera.azimuth, camera.elevation = azimuth, elevation
                renderer.update_scene(data, camera=camera)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                picture = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(picture)
                draw.rectangle((0, 0, width, 25), fill="#15202b")
                beat, phase = labels[i]
                draw.text((7, 5), f"{name} | {view} | {i*DT:.2f}s | {beat}: {phase}", fill="white")
                frame.paste(picture, (width * j, 0))
            if i in video:
                frames.append(frame.quantize(colors=128))
            if i in picks:
                stills[i] = frame
    durations = [round((b - a) * DT * 1000) for a, b in zip(sorted(video), sorted(video)[1:])]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations + [700], loop=0)
    return stills


def comparison_frames(events):
    first, second = events[:2]
    pre0, pre1 = first["prep_frame"], second["prep_frame"]
    end0, end1 = first["landing_frame"], second["landing_frame"]
    swing = end1 - pre1
    return (0, pre0, pre0 + (end0 - pre0) // 3, end0, pre1,
            *(pre1 + swing * k // 5 for k in range(1, 5)), end1 - 2, end1)


def comparison(stills, picks, path):
    """Pair simulated startup and swing landmarks with the user's stills from up.mp4."""
    ref_dir = Path(__file__).resolve().parents[2] / "jpeg" / "111"
    cell_w, cell_h = 410, 225
    sheet = Image.new("RGB", (cell_w * 3, cell_h * 4), "#192028")
    draw = ImageDraw.Draw(sheet)
    for i, frame in enumerate(picks):
        x, y = (i % 3) * cell_w, (i // 3) * cell_h
        src = Image.open(ref_dir / f"{i + 1:04d}.jpeg")
        w, h = src.size
        photo = src.crop((round(w * 0.22), round(h * 0.18), round(w * 0.78), round(h * 0.63)))
        photo.thumbnail((126, 192))
        sim = stills[frame].crop((0, 25, 360, 260))
        sim.thumbnail((276, 192))
        draw.text((x + 8, y + 6), f"{i + 1:04d}   up.mp4  /  MuJoCo reference {frame * DT:.2f}s", fill="white")
        sheet.paste(photo, (x + 8, y + 27))
        sheet.paste(sim, (x + 132, y + 27))
    sheet.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--height", type=float, choices=(0.10, 0.15), default=0.15)
    parser.add_argument("--steps", type=int, choices=range(3, STAIR_MAX_STEPS + 1), default=5)
    parser.add_argument("--miss-beat", type=int, default=0, help="Script a missed diagonal landing on this beat, or 0")
    parser.add_argument("--out", type=Path, default=Path("runs/d1_stairs_up_open_loop"))
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    if not (0 <= args.miss_beat <= 2 * args.steps):
        parser.error("--miss-beat must be between 0 and twice --steps")
    args.out.mkdir(parents=True, exist_ok=True)
    shape = (args.height, args.steps)
    model = build_model(False, exclude_hip_base=True, stair_stage=4, stair_shape=shape)
    robot = LegModel(model)
    flat_base, initial_feet = robot.flat_start()
    steps = plan_steps(*shape, args.miss_beat, initial_feet)
    poses, labels, events, max_foot_error_mm = reference(robot, steps, flat_base)
    physics, rows = simulate(robot, poses, args.steps)
    reference_knee_heights = []
    for pose in poses:
        robot.data.qpos[:] = pose
        mujoco.mj_kinematics(model, robot.data)
        reference_knee_heights.append(robot.knee_above_back_mm(robot.data))

    first_landings = {}
    for leg in LEGS:
        for a, b, c in zip(rows, rows[1:], rows[2:]):
            if a[leg] == b[leg] == c[leg] == 1:
                first_landings[leg] = a["time_s"]
                break
    robot.data.qpos[:] = poses[0]
    mujoco.mj_forward(model, robot.data)
    flat_knee, _, flat_offset = robot.measurements(robot.data)
    for event, step in zip(events, steps):
        pose = poses[event["prep_frame"]]
        robot.data.qpos[:] = pose
        mujoco.mj_forward(model, robot.data)
        front = LEGS.index(event["prep_measured_leg"])
        knee_deg, shin_deg, _ = robot.measurements(robot.data)
        event["prep_front_shin_from_vertical_deg"] = round(float(shin_deg[front]), 2)
        event["prep_front_knee_interior_deg"] = round(float(knee_deg[front]), 2)
        event["prep_rear_knee_interior_deg"] = np.round(knee_deg[2:], 2).tolist()
        frame = event["landing_frame"]
        event["physics_support_at_plant"] = [rows[frame][leg] for leg in LEGS] if frame < len(rows) else None
        landed = rows[max(event["prep_frame"], frame - 8):frame + 13]
        pair = event["pair"]
        expected = [event["target"][LEGS.index(leg)] for leg in pair]
        matches = [all(row[leg] == level for leg, level in zip(pair, expected)) for row in landed]
        event["physics_pair_confirmed"] = any(a and b and c for a, b, c in zip(matches, matches[1:], matches[2:]))
        robot.data.qpos[:] = poses[frame]
        mujoco.mj_forward(model, robot.data)
        centers = step["end"] + (0, 0, robot.radius - 0.001)
        error = np.linalg.norm(robot.data.geom_xpos[robot.wheels] - centers, axis=1)
        event["reference_plant_error_mm"] = np.round(1000 * error, 2).tolist()
        if min(event["after"][:2]) > 0 and max(event["after"][:2]) < args.steps:
            event["reference_gap_between_front_and_rear"] = max(0, min(event["after"][:2]) - max(event["after"][2:]) - 1)
            event["reference_empty_treads_by_side"] = [
                max(0, event["after"][front] - event["after"][rear] - 1) for front, rear in ((0, 2), (1, 3))
            ]
    for row, (beat, phase) in zip(rows, labels):
        row.update(beat=beat, phase=phase)
    support_spin = [abs(row[f"{leg}_wheel_rad_s"]) for row in rows for leg in LEGS if row[leg] >= 0]
    gap_samples = sum(
        row["FBL"] == row["FAR"] == row["RBL"] + 2 == row["RAR"] + 2 and row["RBL"] > 0
        for row in rows
    )
    both_advance = [event for event in events if all(
        event["target"][i] > event["before"][i] for i in (LEGS.index(leg) for leg in event["pair"])
    )]
    first_lift = events[0]["lift_frame"]
    startup_x = np.array(poses)[:first_lift, 0]
    climb_pitch = [np.degrees(2 * np.arctan2(-pose[5], pose[3])) for pose, (beat, _) in zip(poses, labels)
                   if 4 <= beat <= 2 * args.steps]
    summary = dict(
        stair_height_m=args.height, stairs=args.steps, nominal_vx_m_s=VX, miss_beat=args.miss_beat,
        reference_first_lift_s=round(first_lift * DT, 3),
        reference_startup_settle_s=FIRST_SETTLE_S,
        reference_startup_peak_vx_m_s=round(float(np.diff(startup_x).max() / DT), 3),
        reference_climb_pitch_range_deg=[round(float(min(climb_pitch)), 2), round(float(max(climb_pitch)), 2)],
        flat_reference_knee_interior_deg=np.round(flat_knee, 2).tolist(),
        flat_reference_wheel_forward_of_shoulder_mm=np.round(flat_offset, 2).tolist(),
        reference_max_knee_above_back_mm=round(max(reference_knee_heights), 3),
        reference_frames_with_knee_above_back=sum(height > 0 for height in reference_knee_heights),
        reference_max_swing_frame_wheel_target_error_mm=round(max_foot_error_mm, 3),
        physical_max_knee_above_back_mm=max(row["max_knee_above_back_mm"] for row in rows),
        physical_frames_with_knee_above_back=sum(row["max_knee_above_back_mm"] > 0 for row in rows),
        leg_order=list(LEGS), reference_beats=events, physical_first_stage_contacts_s=first_landings,
        physical_peak_level={leg: max(row[leg] for row in rows) for leg in LEGS},
        physical_both_advance_beats=[event["beat"] for event in both_advance if event["physics_pair_confirmed"]],
        target_both_advance_beats=[event["beat"] for event in both_advance],
        physical_four_support_one_empty_tread_frames=gap_samples,
        physical_stance_wheel_spin_rms_rad_s=round(float(np.sqrt(np.mean(np.square(support_spin)))), 3) if support_spin else None,
        physical_net_vx_m_s=round((rows[-1]["x_m"] - float(poses[0][0])) / rows[-1]["time_s"], 3),
        physical_reached_top=any(all(row[leg] == args.steps for leg in LEGS) for row in rows),
        physical_end=rows[-1],
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out / "physics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not args.no_render:
        visual = build_model(True, exclude_hip_base=True, stair_stage=4, stair_shape=shape)
        picks = comparison_frames(events)
        stills = render(visual, poses, labels, args.out / "reference.gif", "KINEMATIC", picks)
        render(visual, physics, labels, args.out / "physics.gif", "FREE BODY", ())
        comparison(stills, picks, args.out / "up_comparison.jpg")
    print(json.dumps({key: value for key, value in summary.items() if key != "reference_beats"}, indent=2))
    print(f"Output: {args.out}")


if __name__ == "__main__":
    main()
