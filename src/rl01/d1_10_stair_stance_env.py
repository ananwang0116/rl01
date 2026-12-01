"""D1 Max stair PPO environment starting from a loaded stair stance."""
from dataclasses import dataclass
from pathlib import Path
import copy
import json

import mujoco
from mujoco import rollout
import numpy as np

from rl01.d1_01_flat_pilot_env import DECIMATION, JOINT_NAMES, LEGS, STATE
from rl01.d1_06_stairs_env import STAIR_HALF_WIDTH, STAIR_TREAD, STAIR_X0, build_model
from rl01.go2_02_env import quat_to_R

PAIRS = np.array([[False, True, True, False], [True, False, False, True]])
START_LEVELS = np.array([3, 3, 1, 2])
N_ACT = 12
N_OBS = 57
N_CRITIC = N_OBS + 10


@dataclass(frozen=True)
class StanceStairConfig:
    episode_s: float = 12.0
    speed: float = 0.25
    steps: int = 5
    height: float = 0.15
    friction_range: tuple[float, float] = (0.82, 1.02)
    tread_depth: float = STAIR_TREAD
    wheel_width: float | None = None
    wheel_diameter: float | None = None
    front_clearance_reward: float = 0.0
    heading_tracking: bool = False
    right_front_refine: bool = False
    right_knee_flex_reward: float = 0.0


class StanceStairsEnv:
    def __init__(self, n, stance, cfg=None, *, seed=0, nthread=0, visual=False, training=True):
        self.n = n
        self.cfg = cfg or StanceStairConfig()
        self.training = training
        self.rng = np.random.default_rng(seed)
        if isinstance(stance, (str, Path)):
            stance = json.loads(Path(stance).read_text())
        self.model = model = build_model(visual, stair_stage=4, stair_shape=(self.cfg.height, self.cfg.steps),
                                         exclude_hip_base=True, add_stair_sensors=True,
                                         tread_depth=self.cfg.tread_depth, wheel_width=self.cfg.wheel_width,
                                         wheel_diameter=self.cfg.wheel_diameter)
        if self.cfg.steps < 4 or not np.isclose(self.cfg.height, stance["step_height_m"]):
            raise ValueError("stance requires matching risers and at least four stairs")
        self.dt = model.opt.timestep * DECIMATION
        self.max_steps = round(self.cfg.episode_s / self.dt)
        joint_names = np.array(JOINT_NAMES).reshape(4, 4)
        leg_names = joint_names[:, :3].ravel()
        wheel_names = joint_names[:, 3]
        self.leg_q = np.array([model.joint(name).qposadr.item() for name in leg_names])
        self.leg_v = np.array([model.joint(name).dofadr.item() for name in leg_names])
        self.leg_act = np.array([model.actuator(name).id for name in leg_names])
        self.wheel_act = np.array([model.actuator(name).id for name in wheel_names])
        self.limits = model.actuator_ctrlrange[self.leg_act]
        self.wheels = np.array([model.geom(f"{leg}_FOOT_LINK_collision").id for leg in LEGS])
        self.wheel_frame = np.array([model.sensor(f"{leg}_center").adr.item() for leg in LEGS])
        self.wheel_force = np.array([model.sensor(f"{leg}_touch").adr.item() for leg in LEGS])
        self.radius, self.half_width = model.geom_size[self.wheels[0], :2]
        self.stair_geom = np.array([model.geom(f"stair{i}").id for i in range(self.cfg.steps)])
        model.actuator_gainprm[self.wheel_act, 0] = 95.0
        model.actuator_biasprm[self.wheel_act, 1:3] = (-95.0, -9.0)
        data = mujoco.MjData(model)
        data.qpos[:] = stance["initial_qpos"]
        data.ctrl[:] = stance["control"]
        mujoco.mj_forward(model, data)
        mujoco.mj_step(model, data, nstep=round(stance["simulated_s"] / model.opt.timestep))
        data.time = 0.0
        mujoco.mj_forward(model, data)
        self.start = np.empty(mujoco.mj_stateSize(model, STATE))
        mujoco.mj_getState(model, data, self.start, STATE)
        self.hold_ctrl = data.ctrl.copy()
        self.hold_q = data.qpos[self.leg_q].copy()
        self.right_knee_q = self.leg_q[5]
        thigh = model.body("FAR_KNEE_LINK").pos
        shank = model.body("FAR_FOOT_LINK").pos
        lengths = np.linalg.norm(thigh) * np.linalg.norm(shank)
        self.right_knee_geometry = (thigh[2] * shank[2] / lengths, thigh[1] * shank[1] / lengths)
        self.initial_right_knee_angle = self.right_knee_angle(self.hold_q[5])
        self.start_sensors = data.sensordata.copy()
        self.datas = [mujoco.MjData(model) for _ in range(max(1, nthread))]
        self.roller = rollout.Rollout(nthread=nthread)
        self.models = [copy.copy(model) for _ in range(n)] if training else model
        self.state = np.empty((n, self.start.size))
        self.trajectory = np.empty((n, DECIMATION, self.start.size))
        self.sensors = np.empty((n, DECIMATION, model.nsensordata))
        self.control = np.empty((n, model.nu))
        self.action = np.zeros((n, N_ACT))
        self.age = np.zeros(n, dtype=int)
        self.pair = np.zeros(n, dtype=int)
        self.airborne = np.zeros((n, 4), dtype=bool)
        self.placed = np.zeros(n, dtype=int)
        self.pair_origin_x = np.empty((n, 4))
        self.peak_level = np.empty((n, 4), dtype=int)
        self.top_hold = np.zeros(n, dtype=int)
        self.right_front_hold = np.zeros(n, dtype=int)
        self.right_knee_lift_best = np.zeros(n)
        self.reset(np.arange(n))

    def reset(self, ids):
        self.state[ids] = self.start
        self.sensors[ids] = self.start_sensors
        self.control[ids] = self.hold_ctrl
        self.action[ids] = 0
        self.age[ids] = 0
        self.pair[ids] = 0
        self.airborne[ids] = False
        self.placed[ids] = 0
        self.pair_origin_x[ids] = self.start_sensors[self.wheel_frame]
        self.peak_level[ids] = START_LEVELS
        self.top_hold[ids] = 0
        self.right_front_hold[ids] = 0
        self.right_knee_lift_best[ids] = 0.
        if self.training:
            frictions = self.rng.uniform(*self.cfg.friction_range, len(ids))
            for idx, friction in zip(ids, frictions):
                self.models[idx].geom_friction[self.wheels, 0] = friction

    def wheel_state(self):
        sensors = self.sensors[:, -1]
        pos = sensors[:, self.wheel_frame[:, None] + np.arange(3)]
        quat = sensors[:, self.wheel_frame[:, None] + np.arange(3, 7)]
        axis_z = np.clip(np.abs(1 - 2 * (quat[..., 1]**2 + quat[..., 2]**2)), 0.0, 1.0)
        bottom = pos[..., 2] - self.radius * np.sqrt(1 - axis_z**2) - self.half_width * axis_z
        x = pos[..., 0]
        regions = np.clip(np.floor((x - STAIR_X0) / self.cfg.tread_depth).astype(int) + 1, 0, self.cfg.steps)
        touch = (sensors[:, self.wheel_force] > 5.0) & (np.abs(bottom - regions * self.cfg.height) < 0.035)
        return pos, bottom, regions, touch

    def observations(self):
        q = self.state[:, 1:1 + self.model.nq]
        v = self.state[:, 1 + self.model.nq:]
        rotation = quat_to_R(q[:, 3:7])
        body_v = np.einsum("nji,nj->ni", rotation, v[:, :3])
        feet, bottom, levels, touch = self.wheel_state()
        obs = np.column_stack((
            -rotation[:, 2], v[:, 3:6] * .25, body_v, q[:, self.leg_q] - self.hold_q,
            v[:, self.leg_v] * .12, self.control[:, self.leg_act] - self.hold_ctrl[self.leg_act],
            touch, PAIRS[self.pair], self.airborne,
        )).astype(np.float32)
        critic = np.column_stack((
            obs, q[:, 0] - STAIR_X0, q[:, 2], levels / self.cfg.steps,
            (bottom - levels * self.cfg.height) * 4,
        )).astype(np.float32)
        if self.cfg.heading_tracking:
            yaw = np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])
            heading = np.column_stack((yaw, q[:, 1] * 2)).astype(np.float32)
            obs = np.column_stack((obs, heading))
            critic = np.column_stack((critic, heading))
        if self.cfg.right_front_refine:
            # Fade the local correction after the right wheel is supported
            # on a higher tread. The diagonal scheduler uses its original rules.
            blend = (1. - np.clip((self.right_front_hold - 12) / 15, 0., 1.)).astype(np.float32)
            obs = np.column_stack((obs, blend))
            critic = np.column_stack((critic, blend))
        return obs, critic

    def front_clearance(self, feet, bottom, current):
        # Give progress near the riser, up to passing the edge at tread height.
        # A potential difference prevents collecting the bonus by hovering.
        edge = STAIR_X0 + current * self.cfg.tread_depth
        next_z = (current + 1) * self.cfg.height
        x = feet[:, :2, 0]
        near = np.clip((x - edge + .24) / .16, 0, 1)
        lift = np.clip((bottom[:, :2] - current * self.cfg.height) / (self.cfg.height + .015), 0, 1)
        across = np.clip((x - edge + .02) / .09, 0, 1)
        clear = np.clip((bottom[:, :2] - next_z + .015) / .03, 0, 1)
        return near * (.60 * lift + .40 * across * clear) * (current < self.cfg.steps)

    def right_knee_angle(self, q):
        """Anatomical inner angle between the thigh and shank, in radians."""
        planar, lateral = self.right_knee_geometry
        return np.arccos(np.clip(-(planar * np.cos(q) + lateral), -1., 1.))

    def right_knee_lift_score(self, q, wheel_x, wheel_bottom, touch):
        flex = np.clip((self.initial_right_knee_angle - self.right_knee_angle(q)) / np.radians(27), 0., 1.)
        # Only the normal bending direction counts. Give partial credit for
        # initiating flexion, then more when it actually picks up the wheel.
        flex *= q * np.sign(self.hold_q[5]) > 0
        edge = STAIR_X0 + START_LEVELS[1] * self.cfg.tread_depth
        near = np.clip((wheel_x - edge + .29) / .20, 0., 1.)
        lift = np.clip((wheel_bottom - START_LEVELS[1] * self.cfg.height) / self.cfg.height, 0., 1.)
        return near * flex * (.25 + .75 * lift * np.logical_not(touch))

    def step(self, action):
        feet_before, bottom_before, _, touch_before = self.wheel_state()
        root_x = self.state[:, 1].copy()
        time_before = self.state[:, 0].copy()
        command = np.clip(action, -1.0, 1.0)
        position = self.hold_ctrl[self.leg_act] + command * np.tile([.40, 1.45, 1.65], 4)
        previous = self.control[:, self.leg_act]
        limit = np.tile([4., 7., 8.], 4) * self.dt
        self.control[:, self.leg_act] = np.clip(previous + np.clip(position - previous, -limit, limit),
                                               self.limits[:, 0], self.limits[:, 1])
        self.roller.rollout(self.models, self.datas, self.state, self.control[:, None],
                            nstep=DECIMATION, state=self.trajectory, sensordata=self.sensors)
        self.state[:] = self.trajectory[:, -1]
        valid = np.isfinite(self.state).all(axis=1) & (np.abs(self.state[:, 0] - time_before - self.dt) < .001)
        self.state[~valid] = self.start
        self.sensors[~valid] = self.start_sensors
        feet, bottom, levels, touch = self.wheel_state()
        swing = PAIRS[self.pair]
        self.airborne |= ~touch & swing & (bottom > levels * self.cfg.height + 0.012)
        moved_forward = (swing & (feet[..., 0] - self.pair_origin_x > .045)).any(axis=1)
        advance_pair = moved_forward & (touch | ~swing).all(axis=1) & (self.airborne | ~swing).all(axis=1)
        self.placed[:] = np.where(advance_pair, self.placed + 1, 0)
        switched = self.placed >= 2
        self.pair[switched] ^= 1
        self.airborne[switched] = False
        self.placed[switched] = 0
        self.pair_origin_x[switched] = feet[switched, :, 0]

        landed = touch & (levels > self.peak_level)
        knee_reward = np.zeros(self.n)
        pair_bonus = .18 * switched
        if self.cfg.right_knee_flex_reward:
            need_step = self.peak_level[:, 1] == START_LEVELS[1]
            flex = self.right_knee_lift_score(self.state[:, 1 + self.right_knee_q], feet[:, 1, 0],
                                              bottom[:, 1], touch[:, 1])
            # A repeated small lift on the same tread cannot earn this bonus again.
            improvement = np.maximum(flex - self.right_knee_lift_best, 0.) * need_step
            self.right_knee_lift_best += improvement
            knee_reward = self.cfg.right_knee_flex_reward * improvement
            pair_bonus *= ~need_step
        clearance_reward = np.zeros(self.n)
        if self.cfg.front_clearance_reward:
            current = self.peak_level[:, :2]
            previous_clearance = self.front_clearance(feet_before, bottom_before, current)
            clearance = self.front_clearance(feet, bottom, current)
            clearance = np.where(landed[:, :2], 1.0, clearance)
            clearance_reward = self.cfg.front_clearance_reward * (
                (clearance - previous_clearance).sum(axis=1) + 3.0 * landed[:, :2].sum(axis=1)
            )
        self.peak_level[:] = np.where(landed, levels, self.peak_level)
        if self.cfg.right_front_refine:
            right_supported = touch[:, 1] & (levels[:, 1] > START_LEVELS[1])
            held = self.right_front_hold >= 12
            self.right_front_hold[:] = np.where(
                held | right_supported, np.minimum(27, self.right_front_hold + 1), 0,
            )
        q = self.state[:, 1:1 + self.model.nq]
        rotation = quat_to_R(q[:, 3:7])
        roll = np.arctan2(rotation[:, 2, 1], rotation[:, 2, 2])
        pitch = np.arcsin(np.clip(rotation[:, 2, 0], -1, 1))
        yaw = np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])
        dx = q[:, 0] - root_x
        supported = np.where(touch, levels, 0).sum(axis=1) / np.maximum(touch.sum(axis=1), 1)
        fall = (~valid | (np.abs(roll) > .85) | (np.abs(pitch) > 1.05)
                | (q[:, 2] - supported * self.cfg.height < .24) | (np.abs(q[:, 1]) > STAIR_HALF_WIDTH - .14)
                | (q[:, 0] < STAIR_X0))
        on_top = (touch & (levels == self.cfg.steps)).all(axis=1)
        self.top_hold[:] = np.where(on_top & ~fall, self.top_hold + 1, 0)
        success = self.top_hold >= round(.25 / self.dt)
        self.age += 1
        timeout = (self.age >= self.max_steps) & ~fall & ~success
        done = fall | success | timeout

        forward_wheel = np.clip(feet[..., 0] - feet_before[..., 0], -0.03, 0.03)
        moving_pair = (forward_wheel * (swing & ~touch)).sum(axis=1)
        off_pair_lift = ((touch_before & ~touch) & ~swing).sum(axis=1)
        reward = (
            16.0 * np.clip(dx, -.03, .03) + .16 * np.exp(-((dx / self.dt - self.cfg.speed) / .19)**2)
            + 2.0 * landed.sum(axis=1) + .45 * (landed & swing).sum(axis=1)
            + 5.0 * moving_pair + pair_bonus - .10 * off_pair_lift
            - .15 * np.square(roll) - .12 * np.square(yaw) - .06 * np.square(q[:, 1] / .25)
            - .035 * np.square(command - self.action).mean(axis=1)
            - 5.0 * fall + 18.0 * success + clearance_reward + knee_reward
        )
        if self.cfg.heading_tracking:
            v = self.state[:, 1 + self.model.nq:]
            heading_cost = (
                .07 * np.square(yaw / .25) + .025 * np.square(v[:, 5] / .8)
                + .04 * np.square(v[:, 1] / .18)
            )
            reward -= np.minimum(heading_cost, 1.0)
        self.action[:] = command
        info = dict(success=success, fall=fall, timeout=timeout, switched=switched, landed=landed,
                    touch=touch, levels=levels.copy(), peak_level=self.peak_level.copy(), dx=dx,
                    front_clearance_reward=clearance_reward, right_knee_flex_reward=knee_reward)
        if self.training and done.any():
            _, terminal_critic = self.observations()
            info["terminal_critic"] = terminal_critic[timeout]
            self.reset(np.flatnonzero(done))
        return reward.astype(np.float32), done, info

    def close(self):
        self.roller.close()
