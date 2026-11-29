"""D1 Max 平地全向控制。轮毂负责纵向滚动，低摆腿轨迹提供横移和点按转向的支撑切换。"""
import copy
from dataclasses import dataclass

import mujoco
from mujoco import rollout
import numpy as np

from rl01.d1_01_flat_pilot_env import DECIMATION, JOINT_NAMES, LEGS, LEG_MIRROR, N_ACT, STATE, mirror_action
from rl01.d1_02_champ_ik import DiagonalGait, SUPPORT_S, SWING_S, WheelLegIK, angle_delta
from rl01.go2_02_env import quat_to_R
from rl01.base_00_sim import D1_MAX_SCENE

N_OBS, N_CRITIC_OBS = 60, 64


@dataclass(frozen=True)
class OmniConfig:
    max_speed: float = 0.65
    max_reverse: float | None = None
    wheel_speed_limit: float = 15.0
    max_lateral: float = 0.23
    max_yaw: float = 0.55
    episode_s: float = 8.0
    robustness: float = 0.25
    push_xy: float = 0.45
    push_z: float = 0.10
    push_angular: float = 0.27
    lift_m: float = 0.018
    lateral_lift_m: float = 0.038
    lateral_gait_hz: float = 1.8
    tap_step_s: float = 0.38
    corrective_gait: bool = False
    champ_gait: bool = False
    champ_ik: bool = False
    champ_refine: bool = False
    vy_turn_only: bool = False
    free_gait: bool = False
    twist_turn: bool = False
    twist_limit_deg: float = 6.5
    omni_brake: bool = False
    auto_curriculum: bool = False
    vx_max: float = 3.5
    robustness_init: float = 0.50


def mirror_obs(obs):
    mapped = obs.clone()
    mapped[..., :9] *= obs.new_tensor((-1, 1, -1, 1, -1, 1, 1, -1, -1))
    mapped[..., 9:21] = obs[..., 9:21][..., LEG_MIRROR] * obs.new_tensor((-1, 1, 1) * 4)
    mapped[..., 21:37] = mirror_action(obs[..., 21:37])
    mapped[..., 37:53] = mirror_action(obs[..., 37:53])
    mapped[..., 53:55] = -obs[..., 53:55]  # 左右对换，交替支撑相位平移半周期
    mapped[..., 55:59] = obs[..., [56, 55, 58, 57]]
    mapped[..., 59] = -obs[..., 59]
    return mapped


ROT180_LEG3 = (9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2)
ROT180_ACT = (12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3)


def rot180_action(action):
    return -action[..., ROT180_ACT]


def rot180_obs(obs):
    mapped = obs.clone()
    mapped[..., :9] *= obs.new_tensor((-1, -1, 1, -1, -1, 1, -1, -1, 1))
    mapped[..., 9:21] = -obs[..., 9:21][..., ROT180_LEG3]
    mapped[..., 21:37] = rot180_action(obs[..., 21:37])
    mapped[..., 37:53] = rot180_action(obs[..., 37:53])
    mapped[..., 55:59] = obs[..., [58, 57, 56, 55]]
    return mapped


def build_model(visual, *, world_boxes=(), exclude_hip_base=False):
    spec = mujoco.MjSpec.from_file(str(D1_MAX_SCENE))
    if not visual:
        for geom in list(spec.geoms):
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
                spec.delete(geom)
        for mesh in list(spec.meshes):
            spec.delete(mesh)
    if exclude_hip_base:
        # Exclude BASE_LINK box vs adjacent HIP capsules (19 mm overlap at ABAD=0) only for twist_turn checkpoints
        # so legacy r9/v11 checkpoints retain exact physics while twist_turn can adduct legs inward like the real robot.
        for leg in LEGS:
            spec.add_exclude(bodyname1="BASE_LINK", bodyname2=f"{leg}_HIP_LINK")
    for i, box in enumerate(world_boxes):
        spec.worldbody.add_geom(name=f"stair{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=box["pos"], size=box["size"], rgba=box["rgba"])
    for leg in LEGS:
        geom = f"{leg}_FOOT_LINK_collision"
        spec.add_sensor(name=f"{leg}_center", type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
                        objtype=mujoco.mjtObj.mjOBJ_GEOM, objname=geom)
        spec.add_sensor(name=f"{leg}_orientation", type=mujoco.mjtSensor.mjSENS_FRAMEQUAT,
                        objtype=mujoco.mjtObj.mjOBJ_GEOM, objname=geom)
    return spec.compile()


class OmniEnv:
    def __init__(self, num_envs, cfg=None, *, seed=0, nthread=0, visual=False, training=True, world_boxes=()):
        self.cfg = cfg or OmniConfig()
        self.training = training
        self.n = num_envs
        self.rng = np.random.default_rng(seed)
        self.model = model = build_model(visual, world_boxes=world_boxes, exclude_hip_base=self.cfg.twist_turn)
        self.dt = model.opt.timestep * DECIMATION
        self.max_steps = max(1, round(self.cfg.episode_s / self.dt))
        self.base = model.body("BASE_LINK").id
        self.act_ids = np.array([model.actuator(name).id for name in JOINT_NAMES])
        joints = np.array([model.joint(name).id for name in JOINT_NAMES])
        if not np.array_equal(model.actuator_trnid[self.act_ids, 0], joints):
            raise ValueError("D1 Max actuator transmission mismatch")
        self.wheel_ids = self.act_ids[3::4]
        self.leg_ids = np.delete(self.act_ids, [3, 7, 11, 15])
        self.leg_actions = np.delete(np.arange(N_ACT), [3, 7, 11, 15])
        self.leg_dofs = model.jnt_dofadr[joints[self.leg_actions]].reshape(4, 3)
        self.q_idx = 1 + model.jnt_qposadr[joints[self.leg_actions]]
        self.dq_idx = 1 + model.nq + model.jnt_dofadr[joints]
        self.dq_scale = np.tile([0.15, 0.15, 0.15, 0.08], 4)
        self.root = 1 + int(model.joint("root").qposadr[0])
        self.root_dof = 1 + model.nq + int(model.joint("root").dofadr[0])
        wheel_geoms = [model.geom(f"{leg}_FOOT_LINK_collision").id for leg in LEGS]
        self.radius, self.half_width = model.geom_size[wheel_geoms[0], :2].copy()
        self.friction_geoms = [model.geom("floor").id, *wheel_geoms]
        self.wheel_sensor = model.sensor(f"{LEGS[0]}_center").adr.item()

        self.home_ctrl = model.key("home").ctrl.copy()
        self.home_leg_q = model.key("home").qpos[self.q_idx - 1].copy()
        self.const_data = data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        mujoco.mj_forward(model, data)
        jac = np.empty((3, model.nv))
        inverse_jac = []
        for k, geom in enumerate(wheel_geoms):
            mujoco.mj_jacGeom(model, data, jac, None, geom)
            j = jac[:, self.leg_dofs[k]]
            inverse_jac.append(j.T @ np.linalg.inv(j @ j.T + 0.015**2 * np.eye(3)))
        self.inverse_jac = np.array(inverse_jac)
        self.foot_xy = data.geom_xpos[wheel_geoms, :2].copy()
        self.home_foot_body = data.geom_xpos[wheel_geoms] - data.qpos[:3]
        self.home_state = np.empty(mujoco.mj_stateSize(model, STATE))
        mujoco.mj_getState(model, data, self.home_state, STATE)
        self.models = [copy.copy(model) for _ in range(num_envs)]
        self.datas = [mujoco.MjData(model) for _ in range(max(nthread, 1))]
        self.roller = rollout.Rollout(nthread=nthread)
        self.state = np.empty((num_envs, self.home_state.size))
        self.trajectory = np.empty((num_envs, DECIMATION, self.home_state.size))
        self.sensors = np.empty((num_envs, DECIMATION, model.nsensordata))
        self.ctrl = np.empty((num_envs, model.nu))
        self.command = np.zeros((num_envs, 3))
        self.action = np.zeros((num_envs, N_ACT), dtype=np.float32)
        self.age = np.zeros(num_envs, dtype=int)
        self.command_left = np.zeros(num_envs, dtype=int)
        self.command_age = np.zeros(num_envs, dtype=int)
        self.push_left = np.zeros(num_envs, dtype=int)
        self.tap_remaining = np.zeros(num_envs)
        self.tap_side = np.zeros(num_envs)
        self.tap_heading_error = np.zeros(num_envs)
        self.previous_yaw = np.zeros(num_envs)
        self.phase = np.zeros(num_envs)
        self.lateral = np.zeros(num_envs)
        self.drive_vx = np.zeros(num_envs)
        self.heading_target = np.zeros(num_envs)
        self.turn_anchor_xy = np.zeros((num_envs, 2))
        self.was_in_place_turn = np.zeros(num_envs, dtype=bool)
        self.was_moving = np.zeros(num_envs, dtype=bool)
        self.pending_stop = np.zeros(num_envs, dtype=bool)
        self.pending_straight = np.zeros(num_envs, dtype=bool)
        self.yaw_twist = np.zeros(num_envs)
        self.turn_stepping = np.zeros(num_envs, dtype=bool)
        self.turn_step_dir = np.zeros(num_envs)
        self.step_blend = np.zeros(num_envs)
        self.diagonal = (DiagonalGait(num_envs, self.dt, self.foot_xy, self.cfg.champ_refine)
                         if self.cfg.champ_gait and not self.cfg.free_gait else None)
        self.champ_ik = (WheelLegIK(model, data, LEGS, self.home_leg_q, wheel_geoms)
                         if (self.cfg.champ_ik and not self.cfg.free_gait) or self.cfg.free_gait else None)
        self._twist_grid, self._twist_q_lut, self._twist_foot_lut = (
            self._build_twist_table(model, wheel_geoms) if self.cfg.twist_turn else (None, None, None)
        )
        self.reset(np.arange(num_envs))

    def _build_twist_table(self, model, wheel_geoms):
        """Precompute exact 3D closed-chain leg joint & foot-body tables for pure torso yaw over grounded wheels."""
        half = 40
        grid = np.linspace(-.20, .20, 2 * half + 1)
        q_lut = np.empty((len(grid), 4, 3))
        foot_lut = np.empty((len(grid), 4, 3))
        q_adrs = (self.q_idx - 1).tolist()
        dof_adrs = self.leg_dofs.reshape(-1).tolist()
        d = mujoco.MjData(model)

        def solve_one(rad):
            c_r, s_r = np.cos(-rad), np.sin(-rad)
            fb = self.home_foot_body.copy()
            fb_tgt = fb.copy()
            fb_tgt[:, 0] = c_r * fb[:, 0] - s_r * fb[:, 1]
            fb_tgt[:, 1] = s_r * fb[:, 0] + c_r * fb[:, 1]
            # Two passes: solve 3D IK, then compensate wheel cylinder roll height offset on z.
            for _pass in range(2):
                mujoco.mj_resetDataKeyframe(model, d, model.key("home").id)
                d.qpos[q_adrs] = self.home_leg_q
                bp = d.qpos[:3].copy()
                for _ in range(15):
                    mujoco.mj_forward(model, d)
                    err = fb_tgt - (d.geom_xpos[wheel_geoms] - bp)
                    if np.abs(err).max() < 1e-6:
                        break
                    for leg_i in range(4):
                        jacp = np.zeros((3, model.nv))
                        mujoco.mj_jacGeom(model, d, jacp, None, wheel_geoms[leg_i])
                        j = jacp[:, dof_adrs[3 * leg_i:3 * leg_i + 3]]
                        d.qpos[q_adrs[3 * leg_i:3 * leg_i + 3]] += np.linalg.solve(j.T @ j + 1e-4 * np.eye(3), j.T @ err[leg_i])
                if _pass == 0:
                    alpha = d.qpos[q_adrs][0::3]
                    dz_w = (self.radius * np.cos(alpha) + self.half_width * np.abs(np.sin(alpha))) - self.radius
                    fb_tgt[:, 2] = self.home_foot_body[:, 2] + dz_w
            return d.qpos[q_adrs].reshape(4, 3).copy(), fb_tgt

        q_lut[half] = self.home_leg_q.reshape(4, 3)
        foot_lut[half] = self.home_foot_body.copy()
        for k in range(1, half + 1):
            qp, fp = solve_one(float(grid[half + k]))
            q_lut[half + k] = qp
            foot_lut[half + k] = fp
            # Mirror exactly for -theta so left/right symmetry is preserved to machine precision.
            qm = qp[[1, 0, 3, 2]].copy()
            qm[:, 0] *= -1.0
            fm = fp[[1, 0, 3, 2]].copy()
            fm[:, 1] *= -1.0
            q_lut[half - k] = qm
            foot_lut[half - k] = fm
        return grid, q_lut, foot_lut

    def _twist_ref(self, theta):
        if self._twist_grid is None:
            return (
                np.broadcast_to(self.home_leg_q.reshape(1, 4, 3), (len(theta), 4, 3)).copy(),
                np.broadcast_to(self.home_foot_body[None], (len(theta), 4, 3)).copy(),
            )
        t = np.clip(theta, self._twist_grid[0], self._twist_grid[-1])
        u = (t - self._twist_grid[0]) / (self._twist_grid[1] - self._twist_grid[0])
        lo = np.clip(np.floor(u).astype(int), 0, len(self._twist_grid) - 2)
        w = (u - lo)[:, None, None]
        q_ref = (1.0 - w) * self._twist_q_lut[lo] + w * self._twist_q_lut[lo + 1]
        f_ref = (1.0 - w) * self._twist_foot_lut[lo] + w * self._twist_foot_lut[lo + 1]
        return q_ref, f_ref

    def close(self):
        self.roller.close()

    def randomize_models(self, indices, scale=1.0):
        model, base = self.model, self.base
        for i in np.atleast_1d(indices):
            target = self.models[i]
            mass = 1 + scale * self.rng.uniform(-0.12, 0.16)
            target.body_mass[base] = model.body_mass[base] * mass
            target.body_inertia[base] = model.body_inertia[base] * mass
            target.body_ipos[base] = model.body_ipos[base] + scale * self.rng.uniform(-0.025, 0.025, 3)
            target.geom_friction[self.friction_geoms, 0] = 0.9 + scale * self.rng.uniform(-0.45, 0.35)
            kp = 1 + scale * self.rng.uniform(-0.18, 0.18, model.nu)
            kd = 1 + scale * self.rng.uniform(-0.20, 0.20, model.nu)
            target.actuator_gainprm[:, 0] = model.actuator_gainprm[:, 0] * kp
            target.actuator_biasprm[:, 1] = model.actuator_biasprm[:, 1] * kp
            target.actuator_biasprm[:, 2] = model.actuator_biasprm[:, 2] * kd
            target.dof_damping[self.leg_dofs] = scale * self.rng.uniform(0.04, 0.28, (4, 3))
            mujoco.mj_setConst(target, self.const_data)

    def push(self, indices, scale=1.0, azimuth=None):
        ids = np.atleast_1d(indices)
        if azimuth is None:
            azimuth = self.rng.uniform(-np.pi, np.pi, len(ids))
        azimuth = np.broadcast_to(azimuth, (len(ids),))
        speed = scale * self.cfg.push_xy
        dof = self.root_dof
        self.state[ids, dof:dof + 2] += speed * np.column_stack((np.cos(azimuth), np.sin(azimuth)))
        self.state[ids, dof + 2] += scale * self.cfg.push_z * self.rng.choice([-1, 1], len(ids))
        direction = self.rng.normal(size=(len(ids), 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        self.state[ids, dof + 3:dof + 6] += scale * self.cfg.push_angular * direction

    def sample_commands(self, ids):
        stopping = self.pending_stop[ids]
        n = len(ids)
        if self.cfg.vy_turn_only:
            if self.cfg.twist_turn:
                # 0:stand, 1:lat, 2:slow_turn, 3:fast_turn, 4:short_tap
                kind = self.rng.choice(5, n, p=[.10, .32, .16, .18, .24])
                commands = np.zeros((n, 3))
                lat = kind == 1
                commands[lat, 1] = self.rng.uniform(.08, self.cfg.max_lateral, lat.sum()) * self.rng.choice([-1, 1], lat.sum())
                slow_turn = kind == 2
                commands[slow_turn, 2] = self.rng.uniform(.14, .32, slow_turn.sum()) * self.rng.choice([-1, 1], slow_turn.sum())
                fast_turn = kind == 3
                commands[fast_turn, 2] = self.rng.uniform(.32, self.cfg.max_yaw, fast_turn.sum()) * self.rng.choice([-1, 1], fast_turn.sum())
                short_tap = kind == 4
                commands[short_tap, 2] = self.rng.uniform(.25, self.cfg.max_yaw, short_tap.sum()) * self.rng.choice([-1, 1], short_tap.sum())
                duration = self.rng.uniform(1.5, 2.8, n)
                duration[kind == 0] = self.rng.uniform(.8, 1.6, (kind == 0).sum())
                duration[slow_turn] = self.rng.uniform(.8, 2.2, slow_turn.sum())
                duration[short_tap] = self.rng.uniform(.10, .24, short_tap.sum())
                # When finishing a twisted stand, frequently chain either another tap or a long-hold turn in the same direction
                # so the policy learns cumulative tapping -> step threshold and tap-hold -> smooth long-press transition.
                twisted = ~stopping & (np.abs(self.yaw_twist[ids]) > .02)
                chain_same = twisted & (self.rng.random(n) < .55)
                if chain_same.any():
                    s_dir = np.sign(self.yaw_twist[ids][chain_same])
                    is_long = self.rng.random(chain_same.sum()) < .50
                    commands[chain_same] = 0.0
                    commands[chain_same, 2] = s_dir * np.where(
                        is_long,
                        self.rng.uniform(.28, self.cfg.max_yaw, chain_same.sum()),
                        self.rng.uniform(.25, self.cfg.max_yaw, chain_same.sum()),
                    )
                    duration[chain_same] = np.where(
                        is_long,
                        self.rng.uniform(1.2, 2.4, chain_same.sum()),
                        self.rng.uniform(.10, .22, chain_same.sum()),
                    )
                    short_tap = short_tap | (chain_same & ~np.isin(np.arange(n), np.flatnonzero(chain_same)[is_long]))
                commands[stopping] = 0
                duration[stopping] = self.rng.uniform(.8, 1.6, stopping.sum())
                self.pending_stop[ids] = (
                    short_tap | slow_turn | ((lat | fast_turn) & (self.rng.random(n) < .55))
                ) & ~stopping
                self.command[ids] = commands
                self.command_left[ids] = np.maximum(1, np.rint(duration / self.dt)).astype(int)
                self.command_age[ids] = 0
                return
            kind = self.rng.choice(4, n, p=[.15, .42, .22, .21])
            commands = np.zeros((n, 3))
            lat = kind == 1
            commands[lat, 1] = self.rng.uniform(.08, self.cfg.max_lateral, lat.sum()) * self.rng.choice([-1, 1], lat.sum())
            slow_turn = kind == 2
            commands[slow_turn, 2] = self.rng.uniform(.14, .32, slow_turn.sum()) * self.rng.choice([-1, 1], slow_turn.sum())
            fast_turn = kind == 3
            commands[fast_turn, 2] = self.rng.uniform(.32, self.cfg.max_yaw, fast_turn.sum()) * self.rng.choice([-1, 1], fast_turn.sum())
            duration = self.rng.uniform(1.5, 2.8, n)
            duration[kind == 0] = self.rng.uniform(1.0, 2.0, (kind == 0).sum())
            duration[slow_turn] = self.rng.uniform(.6, 2.0, slow_turn.sum())
            commands[stopping] = 0
            self.pending_stop[ids] = (slow_turn | ((lat | fast_turn) & (self.rng.random(n) < .55))) & ~stopping
            self.command[ids] = commands
            self.command_left[ids] = np.maximum(1, np.rint(duration / self.dt)).astype(int)
            self.command_age[ids] = 0
            return
        if self.cfg.free_gait and self.cfg.omni_brake:
            keep_straight = self.pending_straight[ids]
            prev_vx = self.command[ids, 0].copy()
            # 0:stand, 1:fwd, 2:rev, 3:lat, 4:turn, 5:tap, 6:arc, 7:diag
            if self.cfg.twist_turn:
                kind = self.rng.choice(8, n, p=[.06, .15, .15, .11, .09, .10, .26, .08])
            else:
                kind = self.rng.choice(8, n, p=[.08, .20, .08, .13, .11, .08, .22, .10])
            commands = np.zeros((n, 3))
            max_rev = self.cfg.max_reverse if self.cfg.max_reverse is not None else self.cfg.max_speed
            fwd = kind == 1
            if fwd.any():
                hi = self.cfg.max_speed
                high_share = fwd & (self.rng.random(n) < .60)
                lo_f = fwd & ~high_share
                commands[high_share, 0] = self.rng.uniform(max(.25, .65 * hi), hi, high_share.sum())
                commands[lo_f, 0] = self.rng.uniform(.20, hi, lo_f.sum())
            rev = kind == 2
            if self.cfg.twist_turn:
                if rev.any():
                    hi_r = max(.20, max_rev)
                    high_r = rev & (self.rng.random(n) < .60)
                    lo_r = rev & ~high_r
                    commands[high_r, 0] = -self.rng.uniform(max(.25, .65 * hi_r), hi_r, high_r.sum())
                    commands[lo_r, 0] = -self.rng.uniform(.20, hi_r, lo_r.sum())
            else:
                commands[rev, 0] = -self.rng.uniform(.15, max(.15, max_rev), rev.sum())
            lat = kind == 3
            commands[lat, 1] = self.rng.uniform(.08, self.cfg.max_lateral, lat.sum()) * self.rng.choice([-1, 1], lat.sum())
            turn = kind == 4
            slow_t = turn & (self.rng.random(n) < .50)
            fast_t = turn & ~slow_t
            commands[slow_t, 2] = self.rng.uniform(.14, .32, slow_t.sum()) * self.rng.choice([-1, 1], slow_t.sum())
            commands[fast_t, 2] = self.rng.uniform(.32, self.cfg.max_yaw, fast_t.sum()) * self.rng.choice([-1, 1], fast_t.sum())
            tap = kind == 5
            commands[tap, 2] = self.rng.uniform(.25 if self.cfg.twist_turn else .23, self.cfg.max_yaw, tap.sum()) * self.rng.choice([-1, 1], tap.sum())
            arc = kind == 6
            if arc.any():
                arc_fwd = arc & (self.rng.random(n) < (.50 if self.cfg.twist_turn else .84))
                arc_rev = arc & ~arc_fwd
                if self.cfg.twist_turn:
                    arc_high_f = arc_fwd & (self.rng.random(n) < .55) & (self.cfg.max_speed > 1.0)
                    arc_low_f = arc_fwd & ~arc_high_f
                    commands[arc_high_f, 0] = self.rng.uniform(max(.65, .58 * self.cfg.max_speed), self.cfg.max_speed, arc_high_f.sum())
                    commands[arc_low_f, 0] = self.rng.uniform(.35, min(1.8, max(.40, self.cfg.max_speed)), arc_low_f.sum())
                    arc_high_r = arc_rev & (self.rng.random(n) < .55) & (max_rev > 1.0)
                    arc_low_r = arc_rev & ~arc_high_r
                    commands[arc_high_r, 0] = -self.rng.uniform(max(.65, .58 * max_rev), max_rev, arc_high_r.sum())
                    commands[arc_low_r, 0] = -self.rng.uniform(.35, min(1.8, max(.40, max_rev)), arc_low_r.sum())
                else:
                    arc_high = arc_fwd & (self.rng.random(n) < .55) & (self.cfg.max_speed > 1.0)
                    arc_low = arc_fwd & ~arc_high
                    commands[arc_high, 0] = self.rng.uniform(max(.65, .58 * self.cfg.max_speed), self.cfg.max_speed, arc_high.sum())
                    commands[arc_low, 0] = self.rng.uniform(.35, min(1.8, max(.40, self.cfg.max_speed)), arc_low.sum())
                    commands[arc_rev, 0] = -self.rng.uniform(.25, max(.25, max_rev), arc_rev.sum())
                # Keep lateral centripetal acceleration bounded at high speed while covering >=0.28 rad/s up to 3.5 m/s.
                yaw_cap = np.maximum(.28, np.minimum(self.cfg.max_yaw, 1.35 / np.maximum(np.abs(commands[arc, 0]), .5)))
                commands[arc, 2] = self.rng.uniform(.12, yaw_cap) * self.rng.choice([-1, 1], arc.sum())
            diag = kind == 7
            if diag.any():
                diag_sign = self.rng.choice([-1, 1], diag.sum())
                commands[diag, 0] = diag_sign * self.rng.uniform(.15, min(.90, self.cfg.max_speed), diag.sum())
                commands[diag, 1] = self.rng.uniform(.08, self.cfg.max_lateral, diag.sum()) * self.rng.choice([-1, 1], diag.sum())
                commands[diag, 2] = self.rng.uniform(.12, self.cfg.max_yaw, diag.sum()) * self.rng.choice([-1, 1], diag.sum())
            duration = self.rng.uniform(1.6, 3.0, n)
            duration[fwd] = self.rng.uniform(1.8, 3.8, fwd.sum())
            if self.cfg.twist_turn:
                duration[rev] = self.rng.uniform(1.8, 3.8, rev.sum())
            duration[kind == 0] = self.rng.uniform(1.0, 2.0, (kind == 0).sum())
            duration[slow_t] = self.rng.uniform(.7, 2.0, slow_t.sum())
            duration[tap] = self.rng.uniform(.10, .24, tap.sum()) if self.cfg.twist_turn else self.rng.uniform(.16, .32, tap.sum())
            # Include brief heading-change pulses while moving forward/reverse (arc -> straight transition).
            fresh = ~stopping & ~keep_straight
            brief_arc = arc & fresh & (self.rng.random(n) < (.45 if self.cfg.twist_turn else .40))
            if self.cfg.twist_turn and brief_arc.any():
                yaw_cap_b = np.maximum(.28, np.minimum(self.cfg.max_yaw, 1.35 / np.maximum(np.abs(commands[brief_arc, 0]), .5)))
                commands[brief_arc, 2] = self.rng.uniform(.25, yaw_cap_b) * self.rng.choice([-1, 1], brief_arc.sum())
                duration[brief_arc] = self.rng.uniform(.10, .24, brief_arc.sum())
            else:
                duration[brief_arc] = self.rng.uniform(.25, .65, brief_arc.sum())
            if keep_straight.any():
                commands[keep_straight, 0] = prev_vx[keep_straight]
                commands[keep_straight, 1:] = 0.0
                duration[keep_straight] = self.rng.uniform(1.4, 2.4, keep_straight.sum()) if self.cfg.twist_turn else self.rng.uniform(1.2, 2.2, keep_straight.sum())
            if self.cfg.twist_turn:
                twisted = fresh & (np.abs(self.yaw_twist[ids]) > .02)
                chain = twisted & (self.rng.random(n) < .45)
                if chain.any():
                    ch_ids = np.flatnonzero(chain)
                    s_dir = np.sign(self.yaw_twist[ids[ch_ids]])
                    moving_ch = np.abs(prev_vx[ch_ids]) > .15
                    for k_idx, ei in enumerate(ch_ids):
                        sd = s_dir[k_idx]
                        if moving_ch[k_idx]:
                            vx_c = prev_vx[ei]
                            yc = max(.28, min(self.cfg.max_yaw, 1.35 / max(abs(vx_c), .5)))
                            if self.rng.random() < .50:
                                commands[ei] = [vx_c, 0.0, sd * self.rng.uniform(.25, yc)]
                                duration[ei] = self.rng.uniform(.10, .22)
                                brief_arc[ei] = True
                            else:
                                commands[ei] = [vx_c, 0.0, sd * self.rng.uniform(.28, yc)]
                                duration[ei] = self.rng.uniform(1.2, 2.4)
                                brief_arc[ei] = False
                        else:
                            r = self.rng.random()
                            if r < .35:
                                commands[ei] = [0.0, 0.0, sd * self.rng.uniform(.25, self.cfg.max_yaw)]
                                duration[ei] = self.rng.uniform(.10, .22)
                                tap[ei] = True
                            elif r < .70:
                                commands[ei] = [0.0, 0.0, sd * self.rng.uniform(.28, self.cfg.max_yaw)]
                                duration[ei] = self.rng.uniform(1.2, 2.4)
                                tap[ei] = False
                            else:
                                drive_v = self.rng.uniform(.35, max(.40, self.cfg.max_speed)) * self.rng.choice([-1, 1])
                                commands[ei] = [drive_v, 0.0, 0.0]
                                duration[ei] = self.rng.uniform(1.4, 2.4)
                                tap[ei] = False
            commands[stopping] = 0
            duration[stopping] = self.rng.uniform(1.2, 2.2, stopping.sum())
            # Frequent transitions directly to 0 train active braking & clean symmetric stop from 3.5 m/s.
            stop_prob = np.where(slow_t | tap, 1.0, np.where(lat | fast_t, .55, np.where(brief_arc, .0, .42)))
            self.pending_straight[ids] = brief_arc
            self.pending_stop[ids] = (
                ((kind != 0) & fresh & (self.rng.random(n) < stop_prob))
                | (keep_straight & (self.rng.random(n) < .35))
            )
            self.command[ids] = commands
            self.command_left[ids] = np.maximum(1, np.rint(duration / self.dt)).astype(int)
            self.command_age[ids] = 0
            return
        mixture = ([.09, .10, .36, .12, .15, .10, .08] if self.cfg.corrective_gait
                   else [.12, .16, .23, .16, .12, .12, .09])
        mode = self.rng.choice(7, n, p=mixture)
        commands = self.rng.uniform(-1, 1, (n, 3)) * [self.cfg.max_speed, self.cfg.max_lateral, self.cfg.max_yaw]
        if self.cfg.max_reverse is not None:
            reverse = commands[:, 0] < 0
            commands[reverse, 0] *= self.cfg.max_reverse / self.cfg.max_speed
        commands[mode == 0] = 0
        commands[mode == 1, 1:] = 0
        commands[mode == 2, [0]] = 0
        commands[mode == 2, [2]] = 0
        if self.cfg.corrective_gait:
            lateral_only = mode == 2
            commands[lateral_only, 1] = (self.rng.uniform(.08, self.cfg.max_lateral, lateral_only.sum())
                                         * self.rng.choice([-1, 1], lateral_only.sum()))
        commands[mode == 3, :2] = 0
        commands[mode == 4, :2] = 0
        if self.cfg.max_speed > .65:
            fast = ((mode == 1) | (mode == 5)) & (self.rng.random(n) < .62)
            commands[fast, 0] = self.cfg.max_speed * self.rng.uniform(.65, 1., fast.sum())
            commands[fast, 1] = 0.
            fast_arc = fast & (mode == 5)
            commands[fast_arc, 2] = self.rng.uniform(.16, .36, fast_arc.sum()) * self.rng.choice([-1, 1], fast_arc.sum())
        duration = self.rng.uniform(1.25, 2.8, n)
        tap = mode == 4
        commands[tap, 2] = self.rng.uniform(.23, self.cfg.max_yaw, tap.sum()) * self.rng.choice([-1, 1], tap.sum())
        duration[tap] = self.rng.uniform(.16, .32, tap.sum())
        commands[stopping] = 0
        fast_stop = (self.cfg.max_speed > .65) & (mode == 1) & (self.rng.random(n) < .25)
        self.pending_stop[ids] = (tap | fast_stop) & ~stopping
        self.command[ids] = commands
        self.command_left[ids] = np.maximum(1, np.rint(duration / self.dt)).astype(int)
        self.command_age[ids] = 0

    def reset(self, ids):
        self.state[ids] = self.home_state
        self.age[ids] = 0
        self.command_age[ids] = 0
        self.action[ids] = 0
        self.tap_remaining[ids] = self.tap_side[ids] = self.previous_yaw[ids] = self.lateral[ids] = 0
        self.tap_heading_error[ids] = 0
        self.drive_vx[ids] = 0
        self.heading_target[ids] = 0
        self.turn_anchor_xy[ids] = self.home_state[self.root:self.root + 2]
        self.was_in_place_turn[ids] = False
        self.was_moving[ids] = False
        self.phase[ids] = self.rng.choice([0.0, 0.5], len(ids)) if (self.training and not self.cfg.free_gait) else (
            self.rng.random(len(ids)) if self.training else 0
        )
        self.pending_stop[ids] = False
        self.pending_straight[ids] = False
        self.yaw_twist[ids] = 0.0
        self.turn_stepping[ids] = False
        self.turn_step_dir[ids] = 0.0
        self.step_blend[ids] = 0.0
        if self.diagonal is not None:
            self.reset_gait(ids)
        if self.training:
            self.randomize_models(ids, self.cfg.robustness)
            self.state[np.ix_(ids, self.q_idx)] += self.rng.uniform(-.018, .018, (len(ids), 12))
            self.push_left[ids] = np.rint(self.rng.uniform(2.0, 5.0, len(ids)) / self.dt)
            self.sample_commands(ids)

    def body_state(self):
        root, dof = self.root, self.root_dof
        rotation = quat_to_R(self.state[:, root + 3:root + 7])
        v = np.einsum("nji,nj->ni", rotation, self.state[:, dof:dof + 3])
        return v, self.state[:, dof + 3:dof + 6], -rotation[:, 2, :]

    def measured_yaw(self):
        w, x, y, z = self.state[:, self.root + 3:self.root + 7].T
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y*y + z*z))

    def _sync_free_phase(self):
        vx, vy, wz = self.command.T
        if self.cfg.twist_turn:
            turning_cmd = (np.abs(wz) > .03) & (np.abs(vy) < .03)
            limit = np.radians(self.cfg.twist_limit_deg)
            keep_step = self.turn_stepping & turning_cmd & (self.turn_step_dir * wz > 0)
            enter_step = turning_cmd & (self.yaw_twist * wz >= -1e-6) & (np.abs(self.yaw_twist) >= limit - 1e-4)
            self.turn_stepping[:] = keep_step | enter_step
            self.turn_step_dir[:] = np.where(self.turn_stepping, np.sign(wz), 0.0)
            moving = (np.abs(vy) > .03) | self.turn_stepping
        elif self.cfg.omni_brake:
            # Diagonal leg stepping is for lateral / in-place & very-low-speed turns; rolling turns stay planted on 4 wheels.
            moving = (np.abs(vy) > .03) | ((np.abs(wz) > .03) & (np.abs(vx) < .20))
        else:
            moving = (np.abs(vx) > .03) | (np.abs(vy) > .03) | (np.abs(wz) > .03)
        onset = moving & ~self.was_moving
        if onset.any():
            lat_dom = np.abs(vy[onset]) >= np.abs(wz[onset]) * .25
            # Left lateral (vy > 0) -> FAR+RBL (0.59) first; left turn (wz > 0) -> FBL+RAR (0.09) first.
            first_pair1 = np.where(lat_dom, vy[onset] > 0, wz[onset] < 0)
            self.phase[onset] = np.where(first_pair1, .59, .09)
        self.phase[~moving] = 0.0
        self.was_moving[:] = moving
        return moving

    def _free_gait_cue(self):
        if self.cfg.twist_turn:
            moving = (np.abs(self.command[:, 1]) > .03) | self.turn_stepping
        elif self.cfg.omni_brake:
            moving = (np.abs(self.command[:, 1]) > .03) | (
                (np.abs(self.command[:, 2]) > .03) & (np.abs(self.command[:, 0]) < .20)
            )
        else:
            moving = (
                (np.abs(self.command[:, 0]) > .03)
                | (np.abs(self.command[:, 1]) > .03)
                | (np.abs(self.command[:, 2]) > .03)
            )
        phase = self.phase
        sw0 = (phase >= .09) & (phase < .50) & moving
        sw1 = (phase >= .59) & (phase < 1.00) & moving
        u0 = np.clip((phase - .09) / .41, 0., 1.)
        u1 = np.clip((phase - .59) / .41, 0., 1.)
        s0 = 16 * u0**2 * (1 - u0)**2 * sw0
        s1 = 16 * u1**2 * (1 - u1)**2 * sw1
        swing = np.stack((sw0, sw1, sw1, sw0), axis=1)
        shape = np.stack((s0, s1, s1, s0), axis=1)
        return moving, swing, shape

    def reset_gait(self, ids):
        if self.diagonal is not None:
            self.diagonal.reset(ids, self.state[ids, self.root:self.root + 2], self.measured_yaw()[ids])
        if self.cfg.free_gait:
            self.heading_target[ids] = self.measured_yaw()[ids]
            self.turn_anchor_xy[ids] = self.state[ids, self.root:self.root + 2]
            self.was_in_place_turn[ids] = False
            self.was_moving[ids] = False
            self.turn_stepping[ids] = False
            self.turn_step_dir[ids] = 0.0
            self.step_blend[ids] = 0.0

    def observations(self, noise=True):
        v, ang, gravity = self.body_state()
        tap = np.zeros((self.n, 4))
        tap[:, 2] = self.tap_remaining * (self.tap_side > 0) / self.cfg.tap_step_s
        tap[:, 3] = self.tap_remaining * (self.tap_side < 0) / self.cfg.tap_step_s
        phase_mask = np.ones((self.n, 1))
        if self.diagonal is not None:
            tap = self.diagonal.swing * (self.diagonal.remaining[:, None] / (SUPPORT_S + SWING_S))
        elif self.cfg.free_gait:
            moving = self._sync_free_phase()
            phase_mask = moving[:, None]
            _, _, tap = self._free_gait_cue()
            self.tap_heading_error[:] = np.clip(angle_delta(self.heading_target, self.measured_yaw()), -.5, .5)
        phase = 2 * np.pi * self.phase
        phase_feats = np.column_stack((np.sin(phase), np.cos(phase))) * phase_mask
        obs = np.column_stack((ang * .3, gravity, self.command, self.state[:, self.q_idx] - self.home_leg_q,
                               self.state[:, self.dq_idx] * self.dq_scale, self.action, phase_feats,
                               tap, self.tap_heading_error)).astype(np.float32)
        critic = np.column_stack((obs, v, self.state[:, self.root + 2])).astype(np.float32)
        if self.training and noise:
            scale = self.cfg.robustness
            obs[:, :6] += self.rng.normal(0, .009 * scale, (self.n, 6)).astype(np.float32)
            obs[:, 9:37] += self.rng.normal(0, .011 * scale, (self.n, 28)).astype(np.float32)
        return obs, critic

    def controls(self, action):
        if self.cfg.free_gait:
            return self.free_controls(action)
        if self.diagonal is not None:
            return self.champ_controls(action)
        vx, vy, yaw = self.command.T
        tap = (np.abs(yaw) > .11) & ((np.abs(self.previous_yaw) <= .11) | (yaw * self.previous_yaw < 0))
        tap &= (np.abs(vy) < .045) & (np.abs(vx) < .15)
        self.tap_remaining[tap] = self.cfg.tap_step_s
        self.tap_side[tap] = np.sign(yaw[tap])
        self.tap_heading_error[tap] = 0
        self.previous_yaw[:] = yaw
        self.phase[:] = (self.phase + self.dt * self.cfg.lateral_gait_hz) % 1
        self.lateral += np.clip(vy - self.lateral, -.018, .018)
        phase = (self.phase[:, None] + [0, .5, .5, 0]) % 1
        duty = .66
        swing = np.clip((phase - duty) / (1 - duty), 0, 1)
        s_curve = swing**2 * (3 - 2 * swing)
        stride = 1.85 * self.lateral[:, None] * duty / self.cfg.lateral_gait_hz
        offsets = np.zeros((self.n, 4, 3))
        offsets[:, :, 1] = stride * np.where(phase < duty, .5 - phase / duty, -.5 + s_curve)
        activity = np.clip(np.abs(self.lateral) / .10, 0, 1)
        offsets[:, :, 2] = self.cfg.lateral_lift_m * activity[:, None] * np.sin(np.pi * swing)**2
        if self.cfg.corrective_gait:
            partner_lift = np.sin(np.pi * swing[:, [1, 0, 3, 2]])**2
            offsets[:, :, 2] -= .008 * activity[:, None] * partner_lift

        tap_progress = 1 - self.tap_remaining / self.cfg.tap_step_s
        tap_shape = np.sin(np.pi * tap_progress)**2 * (self.tap_remaining > 0)
        rear = np.column_stack((self.tap_side > 0, self.tap_side < 0))
        tap_lift = self.cfg.lift_m * (1.25 if self.cfg.corrective_gait else 1.65)
        offsets[:, 2:, 2] += tap_lift * tap_shape[:, None] * rear
        offsets[:, 2:, 1] += .023 * (tap_shape * self.tap_side)[:, None] * rear
        self.tap_remaining[:] = np.maximum(0, self.tap_remaining - self.dt)

        position_scale = .17
        wheel_residual = 5 * action[:, 3::4]
        if self.cfg.corrective_gait:
            position_scale = .09 + .13 * activity[:, None]
            wheel_residual = .65 * (wheel_residual - wheel_residual.mean(axis=1, keepdims=True))
        position_residual = position_scale * action[:, self.leg_actions]
        target = self.home_leg_q + np.einsum("kij,nkj->nki", self.inverse_jac, offsets).reshape(-1, 12)
        self.ctrl[:, self.leg_ids] = target + position_residual
        assist = np.clip(4.5 * self.tap_heading_error, -.35, .35)
        if self.cfg.corrective_gait:
            assist += .18 * self.tap_side * tap_shape
        turn = yaw + assist
        wheel = (vx[:, None] + turn[:, None] * [-1.05, 1.05, -1.05, 1.05]) / self.radius
        self.ctrl[:, self.wheel_ids] = np.clip(wheel + wheel_residual, -self.cfg.wheel_speed_limit, self.cfg.wheel_speed_limit)
        return offsets

    def champ_controls(self, action):
        gait = self.diagonal
        _, _, gravity = self.body_state()
        offsets, wheel_turn, error = gait.plan(
            self.command, self.state[:, self.root:self.root + 2], self.measured_yaw(), gravity[:, 1],
            self.state[:, self.q_idx[::3]] - self.home_leg_q[::3],
            (self.cfg.max_lateral, self.cfg.max_yaw),
        )
        # Smooth acceleration/braking ramp prevents wheelies on launch and forward flips on stop.
        delta_vx = self.command[:, 0] - self.drive_vx
        accelerating = (self.command[:, 0] * self.drive_vx >= 0) & (np.abs(self.command[:, 0]) > np.abs(self.drive_vx))
        step_limit = np.where(accelerating, 3.2 * self.dt, 4.2 * self.dt)
        self.drive_vx += np.clip(delta_vx, -step_limit, step_limit)
        self.tap_heading_error[:] = error
        self.tap_remaining[:] = gait.remaining
        self.phase[:] = (gait.pair * .5 + .5 * (1 - gait.remaining / (SUPPORT_S + SWING_S))) % 1
        lift_scale = np.where((gait.remaining > 0) | (np.abs(self.command[:, 1]) > .04) | (np.abs(self.command[:, 2]) > .04), 1., .65)
        target = (self.champ_ik.targets(offsets) if self.champ_ik is not None else
                  self.home_leg_q + np.einsum("kij,nkj->nki", self.inverse_jac, offsets).reshape(-1, 12))
        # Bound learned correction so the reference support sequence remains visible.
        self.ctrl[:, self.leg_ids] = target + .14 * lift_scale[:, None] * action[:, self.leg_actions]
        wheel_action = action[:, 3::4]
        wheel_residual = 1.8 * (wheel_action - wheel_action.mean(axis=1, keepdims=True))
        track = np.where(gait.remaining > 0, .55, .28)[:, None] * [-1., 1., -1., 1.]
        wheel = (self.drive_vx[:, None] + wheel_turn[:, None] * track) / self.radius
        self.ctrl[:, self.wheel_ids] = np.clip(wheel + wheel_residual, -self.cfg.wheel_speed_limit, self.cfg.wheel_speed_limit)
        return offsets

    def free_controls(self, action):
        vx, vy, wz = self.command.T
        v_body, _, _ = self.body_state()
        self._sync_free_phase()
        moving, swing, shape = self._free_gait_cue()
        phase = self.phase
        u0 = np.clip((phase - .09) / .41, 0., 1.)
        u1 = np.clip((phase - .59) / .41, 0., 1.)
        st0 = np.clip(((phase - .50) % 1.0) / .59, 0., 1.)
        st1 = np.clip((phase % 1.0) / .59, 0., 1.)
        u = np.stack((u0, u1, u1, u0), axis=1)
        st_u = np.stack((st0, st1, st1, st0), axis=1)
        prog = np.where(swing, 2 * u - 1, 1 - 2 * st_u) * moving[:, None]
        if self.cfg.omni_brake and not self.cfg.twist_turn:
            # Diagonal stepping takes over when moving laterally (`|vy| > 0.03`) or in-place & very-low-speed turning.
            turn_w = np.where(np.abs(vy) > .03, np.clip(1. - (np.abs(vx) - .25) / .35, 0., 1.), np.clip(1. - (np.abs(vx) - .05) / .15, 0., 1.))
        else:
            turn_w = 1.
        activity = np.clip(np.maximum(np.abs(vy) / .08, (np.abs(wz) / .12) * turn_w), 0., 1.)
        lat_dom = np.abs(vy) >= np.abs(wz) * .25
        foot_vy = 2.5 * vy[:, None] + 1.25 * wz[:, None] * self.foot_xy[None, :, 0]
        dy = np.clip(foot_vy * .20, -.085, .085) * prog * activity[:, None]
        if self.cfg.omni_brake and not self.cfg.twist_turn:
            tap_phase = self.command_age <= 20
            turn_lift = np.where(
                tap_phase,
                np.interp(np.abs(wz), [.05, .20, .35, .52], [.009, .012, .015, .017]),
                np.interp(np.abs(wz), [.05, .20, .35, .52], [.012, .016, .021, .024]),
            )
        elif self.cfg.twist_turn and self.cfg.omni_brake:
            turn_lift = np.interp(np.abs(wz), [.05, .20, .35, .52], [.015, .022, .030, .036])
        else:
            turn_lift = np.interp(np.abs(wz), [.05, .20, .35, .52], [.015, .022, .034, .042])
        lift = np.where(lat_dom, .032, turn_lift) * activity
        partner_sin = np.sin(np.pi * u[:, [1, 0, 3, 2]]) * swing[:, [1, 0, 3, 2]]
        dz = lift[:, None] * shape - .005 * activity[:, None] * partner_sin
        # Decouple ABAD (lateral y) from planar z IK so lateral/turn steps never bend knees asymmetrically.
        if self.cfg.twist_turn:
            turning_cmd = (np.abs(wz) > .03) & (np.abs(vy) < .03)
            limit = np.radians(self.cfg.twist_limit_deg)
            twist_active = turning_cmd & ~self.turn_stepping
            # Only unwind yaw_twist once diagonal stepping has ramped in (swing unloading) or lateral stepping,
            # so a short tap (stationary OR while driving!) keeps holding the twisted torso during straight drive.
            unwind = (self.turn_stepping & (self.step_blend >= .50)) | (np.abs(vy) > .03)
            # Closed-chain torso yaw yields ~1.25x the nominal LUT angle; scale integration by 0.80 so actual yaw tracks wz 1:1.
            self.yaw_twist[:] = np.where(
                twist_active,
                np.clip(self.yaw_twist + .80 * wz * self.dt, -limit, limit),
                np.where(unwind, self.yaw_twist * np.exp(-self.dt / .14), self.yaw_twist),
            )
            self.yaw_twist[np.abs(self.yaw_twist) < 1e-4] = 0.0
            self.step_blend[:] = np.where(
                np.abs(vy) > .03,
                1.0,
                np.where(self.turn_stepping, np.minimum(1.0, self.step_blend + self.dt / .10), 0.0),
            )
            q_twist, _ = self._twist_ref(self.yaw_twist)
            c = np.broadcast_to(self.champ_ik.home_center, (self.n, 4, 3)).copy()
            c[:, :, 2] += dz * self.step_blend[:, None]
            dq_step = (self.champ_ik.solve(c) + self.champ_ik.home_correction) - self.home_leg_q.reshape(1, 4, 3)
            dq_step[:, :, 0] += (dy * self.step_blend[:, None]) / (-self.champ_ik.home_center[None, :, 2])
            q_base = q_twist + dq_step
        else:
            c = np.broadcast_to(self.champ_ik.home_center, (self.n, 4, 3)).copy()
            c[:, :, 2] += dz
            q_base = self.champ_ik.solve(c) + self.champ_ik.home_correction
            q_base[:, :, 0] += dy / (-self.champ_ik.home_center[None, :, 2])
        self.phase[:] = np.where(moving, (self.phase + self.dt * 2.2727) % 1.0, 0.0)
        yaw_now = self.measured_yaw()
        next_heading = angle_delta(self.heading_target + self.command[:, 2] * self.dt, 0.0)
        if self.cfg.omni_brake:
            # While moving and steering (vx != 0, wz != 0), follow yaw-rate cleanly without integral windup;
            # when steering stops (wz == 0), lock and hold the new heading.
            rolling_turn = ((np.abs(vx) >= .15) | (np.abs(v_body[:, 0]) >= .25)) & (np.abs(wz) > .03)
            self.heading_target[:] = angle_delta(np.where(rolling_turn, yaw_now, next_heading), 0.0)
        else:
            self.heading_target[:] = next_heading
        delta_vx = self.command[:, 0] - self.drive_vx
        if self.cfg.omni_brake:
            accelerating = (vx * self.drive_vx >= 0) & (np.abs(vx) > np.abs(self.drive_vx))
            ramp = np.where(accelerating, 4.0 * self.dt, 5.5 * self.dt)
            self.drive_vx += np.clip(delta_vx, -ramp, ramp)
            speed_mag = np.maximum(np.abs(self.drive_vx), np.abs(v_body[:, 0]))
            stop_cmd = (np.abs(vx) < .03) & (np.abs(vy) < .03) & (np.abs(wz) < .03)
            rolling_only = (np.abs(vx) > .03) & (np.abs(vy) < .03)
            reversing_cmd = (vx * v_body[:, 0] < -.05) & (np.abs(v_body[:, 0]) > .20)
            braking_now = (stop_cmd & (np.abs(v_body[:, 0]) > .15)) | reversing_cmd
            if self.cfg.twist_turn:
                straight_rolling = (np.abs(vx) > .03) & (np.abs(vy) < .03) & (np.abs(wz) < .03)
                moving_turn = (np.abs(vx) > .03) & (np.abs(vy) < .03) & (np.abs(wz) > .03)
                abad_s = np.where((np.abs(vy) > .03) | braking_now, .24, np.where(straight_rolling, .12, np.where(moving_turn, .13, .16)))
            else:
                # Keep driving legs compact & symmetric like Go2; open full leg/wheel authority during braking/stepping.
                abad_s = np.where(rolling_only & ~braking_now, .10, .24)
            hk_s = .14
            leg_scale = np.stack([abad_s, np.full_like(abad_s, hk_s), np.full_like(abad_s, hk_s)] * 4, axis=1)
        else:
            self.drive_vx += np.clip(delta_vx, -3.5 * self.dt, 3.5 * self.dt)
            speed_mag = np.zeros(self.n)
            stop_cmd = np.zeros(self.n, dtype=bool)
            braking_now = np.zeros(self.n, dtype=bool)
            if self.cfg.twist_turn:
                # Keep ABAD compact during stand/in-place turn (matching r9's <=0.15 rad and preventing spider splay)
                # while keeping full 0.24 authority for lateral vy.
                abad_s = np.where(np.abs(vy) > .03, .24, .16)
                leg_scale = np.stack([abad_s, np.full_like(abad_s, .14), np.full_like(abad_s, .14)] * 4, axis=1)
            else:
                leg_scale = np.tile([.24, .14, .14], 4)
        self.ctrl[:, self.leg_ids] = q_base.reshape(-1, 12) + leg_scale * action[:, self.leg_actions]
        # In-place / low-vx turns use diagonal stepping only (no forced differential wheel spin).
        pure_turn = (np.abs(wz) > .03) & (np.abs(vx) < .05) & (np.abs(vy) < .05)
        if self.cfg.omni_brake and self.cfg.twist_turn:
            drive_arc = np.clip(np.abs(vx) / .30, 0., 1.)
            step_track = .215 + .72 * np.clip(np.abs(self.drive_vx) / 3.5, 0., 1.)
            eff_track = np.where(self.turn_stepping, step_track, .215)[:, None]
        elif self.cfg.omni_brake:
            drive_arc = np.where(
                np.abs(vy) > .03,
                np.clip((np.abs(vx) - .40) / .30, 0., 1.),
                np.clip((np.abs(vx) - .10) / .18, 0., 1.),
            )
            eff_track = (1.58 + .52 * np.clip((np.abs(self.drive_vx) - 1.50) / 2.00, 0., 1.))[:, None]
        else:
            drive_arc = np.clip(np.abs(vx) / .30, 0., 1.)
            eff_track = .215
        wheel_ff = (self.drive_vx[:, None] + drive_arc[:, None] * self.command[:, 2:3] * eff_track * np.array([-1., 1., -1., 1.])) / self.radius
        if self.cfg.omni_brake:
            brake_fwd = stop_cmd & (v_body[:, 0] > .12)
            brake_bwd = stop_cmd & (v_body[:, 0] < -.12)
            if brake_fwd.any():
                blend = np.clip((v_body[brake_fwd, 0] - .12) / .25, 0., 1.)[:, None]
                front_w = .65 * v_body[brake_fwd, 0] / self.radius
                rear_w = -np.clip(2.0 + 6.0 * (v_body[brake_fwd, 0] / 3.5), 2.0, 8.0)
                brake_ff = np.column_stack((front_w, front_w, rear_w, rear_w))
                wheel_ff[brake_fwd] = (1. - blend) * wheel_ff[brake_fwd] + blend * brake_ff
            if brake_bwd.any():
                blend = np.clip((-v_body[brake_bwd, 0] - .12) / .25, 0., 1.)[:, None]
                rear_w = .65 * v_body[brake_bwd, 0] / self.radius
                front_w = np.clip(2.0 + 6.0 * (-v_body[brake_bwd, 0] / 3.5), 2.0, 8.0)
                brake_ff = np.column_stack((front_w, front_w, rear_w, rear_w))
                wheel_ff[brake_bwd] = (1. - blend) * wheel_ff[brake_bwd] + blend * brake_ff
            cruise_scale = 2.4 + 2.4 * np.clip((speed_mag - .30) / 2.50, 0., 1.)
            brake_scale = 2.4 + 12.6 * np.clip((speed_mag - .15) / 2.20, 0., 1.)
            wheel_scale = np.where(pure_turn, .9, np.where(braking_now, brake_scale, cruise_scale))[:, None]
        else:
            wheel_scale = np.where(pure_turn, .9, 2.4)[:, None]
        wheel_res = wheel_scale * action[:, 3::4]
        self.ctrl[:, self.wheel_ids] = np.clip(wheel_ff + wheel_res, -self.cfg.wheel_speed_limit, self.cfg.wheel_speed_limit)
        return np.stack((np.zeros_like(dy), dy, dz), axis=-1)

    def step(self, action, *, control_targets=None, external_wrench=None):
        raw_action = np.asarray(action, dtype=np.float32)
        action = np.clip(raw_action, -1, 1)
        if control_targets is None:
            offsets = self.controls(action)
        else:
            self.ctrl[:] = control_targets
            offsets = np.zeros((self.n, 4, 3))
        if self.training and self.cfg.robustness > 0:
            self.push_left -= 1
            ids = np.flatnonzero(self.push_left <= 0)
            if len(ids):
                self.push(ids, self.cfg.robustness)
                self.push_left[ids] = np.rint(self.rng.uniform(2.5, 5.5, len(ids)) / self.dt)
        then = self.state[:, 0].copy()
        control = self.ctrl
        control_spec = mujoco.mjtState.mjSTATE_CTRL
        if external_wrench is not None:
            control_spec |= mujoco.mjtState.mjSTATE_XFRC_APPLIED
            control = np.concatenate((control, external_wrench.reshape(self.n, -1)), axis=1)
        self.roller.rollout(self.models, self.datas, self.state, control[:, None, :],
                            control_spec=control_spec, nstep=DECIMATION,
                            state=self.trajectory, sensordata=self.sensors)
        self.state[:] = self.trajectory[:, -1]
        invalid = ~np.isfinite(self.state).all(axis=1) | (np.abs(self.state[:, 0] - then - self.dt) > .001)
        self.state[invalid] = self.home_state
        v, ang, gravity = self.body_state()
        height = self.state[:, self.root + 2]
        tilt = np.arccos(np.clip(-gravity[:, 2], -1, 1))
        wheel_frames = self.sensors[:, -1, self.wheel_sensor:].reshape(self.n, 4, 7)
        qx, qy = wheel_frames[:, :, 4], wheel_frames[:, :, 5]
        axis_z = np.clip(np.abs(1 - 2 * (qx**2 + qy**2)), 0, 1)
        support = self.radius * np.sqrt(1 - axis_z**2) + self.half_width * axis_z
        clearance = np.maximum(0, np.nan_to_num(wheel_frames[:, :, 2] - support))
        target_vx = self.drive_vx if (self.diagonal is not None or self.cfg.free_gait) else self.command[:, 0]
        error = np.column_stack((v[:, 0] - target_vx, v[:, 1] - self.command[:, 1]))
        yaw_error = ang[:, 2] - self.command[:, 2]
        if self.cfg.free_gait:
            heading_error = angle_delta(self.heading_target, self.measured_yaw())
            self.tap_heading_error[:] = np.clip(heading_error, -.5, .5)
            step_moving, swing_mask, cue = self._free_gait_cue()
            cmd_moving = (np.abs(self.command[:, 0]) > .03) | (np.abs(self.command[:, 1]) > .03) | (np.abs(self.command[:, 2]) > .03)
            in_place_turn = (np.abs(self.command[:, 2]) > .03) & (np.abs(self.command[:, 0]) < .02) & (np.abs(self.command[:, 1]) < .02)
            entering_turn = in_place_turn & ~self.was_in_place_turn
            self.turn_anchor_xy[entering_turn] = self.state[entering_turn, self.root:self.root + 2]
            self.was_in_place_turn[:] = in_place_turn
            vy_mode = (np.abs(self.command[:, 1]) > .03) & (np.abs(self.command[:, 0]) < .02) & (np.abs(self.command[:, 2]) < .02)
            stand_cmd = ~cmd_moving
            planar_now = np.hypot(v[:, 0], v[:, 1])
            is_braking = self.cfg.omni_brake & stand_cmd & (planar_now > .20)
            settled_stand = stand_cmd & ~is_braking
            braking_fwd = self.cfg.omni_brake & stand_cmd & (v[:, 0] > .20)
            braking_bwd = self.cfg.omni_brake & stand_cmd & (v[:, 0] < -.20)
            drive_mode = self.cfg.omni_brake & (np.abs(self.command[:, 0]) > .03)
            vy_frac = np.clip(np.abs(self.command[:, 1]) / max(self.cfg.max_lateral, 1e-4), 0., 1.)
            vy_peak = .021 + .010 * vy_frac
            # Slow turns skim 1.3-1.9 cm; short taps stay <= 2.3 cm; sustained fast spins hop ~2.8 cm.
            if self.cfg.omni_brake and not self.cfg.twist_turn:
                tap_phase = self.command_age <= 20
                turn_peak = np.where(
                    tap_phase,
                    np.interp(np.abs(self.command[:, 2]), [.05, .20, .35, .52], [.009, .012, .014, .016]),
                    np.interp(np.abs(self.command[:, 2]), [.05, .20, .35, .52], [.011, .015, .019, .023]),
                )
            elif self.cfg.twist_turn and self.cfg.omni_brake:
                turn_peak = np.interp(np.abs(self.command[:, 2]), [.05, .20, .35, .52], [.014, .020, .028, .034])
            else:
                turn_peak = np.interp(np.abs(self.command[:, 2]), [.05, .20, .35, .52], [.014, .020, .030, .038])
            swing_peak = np.where(vy_mode, vy_peak, turn_peak)
            target_clr = swing_peak[:, None] * cue * (self.step_blend[:, None] if self.cfg.twist_turn else 1.0)
            swing_active = swing_mask & step_moving[:, None]
            has_swing = swing_active.any(axis=1)
            swing_score = np.where(
                has_swing,
                (np.exp(-np.square((clearance - target_clr) / .015)) * swing_active).sum(axis=1) / np.maximum(swing_active.sum(axis=1), 1),
                1.0,
            )
            stance_score = (np.exp(-np.square(clearance / .012)) * (~swing_active)).sum(axis=1) / np.maximum((~swing_active).sum(axis=1), 1)
            over_cap = (
                np.where(vy_mode, np.maximum(.036, swing_peak + .012), swing_peak + .003)
                if (self.cfg.omni_brake and not self.cfg.twist_turn)
                else np.maximum(.038, swing_peak + .016)
            )
            if self.cfg.twist_turn:
                over_cap = np.where(step_moving, over_cap, .006)
            over_lift = np.maximum(0., clearance - over_cap[:, None])
            q_ref, foot_ref = self._twist_ref(self.yaw_twist) if self.cfg.twist_turn else (
                self.home_leg_q.reshape(1, 4, 3), self.home_foot_body[None]
            )
            q_dev = self.state[:, self.q_idx].reshape(self.n, 4, 3) - q_ref
            wheel_dq = self.state[:, self.dq_idx[3::4]]
            rotation = quat_to_R(self.state[:, self.root + 3:self.root + 7])
            base_pos = self.state[:, self.root:self.root + 3]
            foot_body = np.einsum("nji,nkj->nki", rotation, wheel_frames[:, :, :3] - base_pos[:, None, :])
            foot_dx = foot_body[:, :, 0] - foot_ref[:, :, 0]
            foot_dy = foot_body[:, :, 1] - foot_ref[:, :, 1]
            pair_dx_asym = np.square((foot_dx[:, 0] - foot_dx[:, 1]) / .03) + np.square((foot_dx[:, 2] - foot_dx[:, 3]) / .03)
            pair_dy_asym = np.square((foot_dy[:, 0] + foot_dy[:, 1]) / .025) + np.square((foot_dy[:, 2] + foot_dy[:, 3]) / .025)
            w_f_diff = foot_dy[:, 0] - foot_dy[:, 1]
            w_r_diff = foot_dy[:, 2] - foot_dy[:, 3]
            w_err_rms = np.sqrt(.5 * (np.square(w_f_diff) + np.square(w_r_diff)))
            w_max_err = np.maximum(np.abs(w_f_diff), np.abs(w_r_diff))
            w_fr_asym = np.abs(w_f_diff - w_r_diff)
            abad_sym = np.square((q_dev[:, 0, 0] + q_dev[:, 1, 0]) / .030) + np.square((q_dev[:, 2, 0] + q_dev[:, 3, 0]) / .030)
            turn_disp_sq = np.sum(np.square(base_pos[:, :2] - self.turn_anchor_xy), axis=1) * in_place_turn
            lat_prog = np.clip(np.sign(self.command[:, 1]) * v[:, 1] / max(self.cfg.max_lateral, 1e-4), -.5, 1.0) * (np.abs(self.command[:, 1]) > .03)
            yaw_scale = np.maximum(np.abs(self.command[:, 2]), .25) if self.cfg.omni_brake else .45
            yaw_prog = np.clip(np.sign(self.command[:, 2]) * ang[:, 2] / yaw_scale, -.5, 1.0) * (np.abs(self.command[:, 2]) > .03)
            sigma_vx = (.10 + .06 * np.clip(np.abs(target_vx) / 3.5, 0., 1.)) if self.cfg.omni_brake else .12
            vx_term = (
                1.20 * np.exp(-(error[:, 0] / sigma_vx)**2)
                - 3.00 * np.square(v[:, 0]) * (vy_mode | settled_stand)
                - 4.00 * np.square(v[:, 0]) * in_place_turn
            )
            if self.cfg.omni_brake:
                vx_term += .80 * np.exp(-(error[:, 0] / .35)**2) * drive_mode
                vx_term += .60 * np.exp(-(v[:, 0] / .40)**2) * is_braking
                rear_rev = np.clip(-wheel_dq[:, 2:].mean(axis=1) / 5.0, 0., 1.)
                pitch_down = np.maximum(0., -gravity[:, 0])
                vx_term += (.80 * rear_rev - 2.00 * np.square(pitch_down)) * braking_fwd
                front_rev = np.clip(wheel_dq[:, :2].mean(axis=1) / 5.0, 0., 1.)
                pitch_up = np.maximum(0., gravity[:, 0])
                vx_term += (.80 * front_rev - 2.00 * np.square(pitch_up)) * braking_bwd
            swing_w = 2.50 if (self.cfg.twist_turn and self.cfg.omni_brake) else 2.00
            lift_term = (
                (swing_w * swing_score * step_moving + (1.00 + 1.00 * (~step_moving)) * stance_score - 1.50 * np.square(over_lift / .012).mean(axis=1))
                if (self.cfg.omni_brake or self.cfg.twist_turn) else (2.00 * swing_score * step_moving + 1.00 * stance_score - .40 * np.square(over_lift / .020).mean(axis=1))
            )
            foot_dx_w = np.where(in_place_turn | settled_stand, .90, np.where(drive_mode, .50, np.where(is_braking, .25, .40)))
            yaw_sigma = np.where(drive_mode, .14, .12)
            rolling_drive = drive_mode & (np.abs(self.command[:, 1]) < .03) & ~is_braking & (~step_moving if self.cfg.twist_turn else True)
            turn_active = (in_place_turn | (drive_mode & self.turn_stepping)) if self.cfg.twist_turn else False
            tilt_pen = (2.00 + 6.00 * settled_stand + 3.00 * rolling_drive + 2.00 * is_braking + 4.00 * turn_active) * tilt**2
            # Hold compact upright legs when rolling straight or turning at speed (just like Go2),
            # using bounded Gaussian shaping + capped penalties so turning torque never clips total reward to zero.
            drive_q_norm = np.square(q_dev[:, :, 0] / .045).mean(axis=1) + np.square(q_dev[:, :, 1:] / .11).mean(axis=(1, 2))
            drive_leg_reg = np.minimum(.55 * drive_q_norm, 2.0) * rolling_drive
            posture_bonus = (
                1.00 * np.exp(-(tilt / .028)**2) * (settled_stand | rolling_drive)
                + .80 * np.exp(-pair_dx_asym / 2.5)
                + .60 * np.exp(-(pair_dy_asym + abad_sym) / 3.0)
                + .80 * np.exp(-np.square(foot_dx / .045).mean(axis=1))
                + .80 * np.exp(-drive_q_norm) * rolling_drive
            )
            twist_posture_extra = 0.0
            if self.cfg.twist_turn:
                w_turn_excess = np.maximum(0., w_max_err - .015)
                w_fr_excess = np.maximum(0., w_fr_asym - .015)
                turn_abad_excess = np.maximum(0., np.abs(q_dev[:, :, 0]) - .085)
                w_roll_excess = np.maximum(0., w_max_err - .020)
                twist_posture_extra = (
                    (
                        1.00 * np.exp(-np.square(w_err_rms / .090))
                        + 1.00 * np.exp(-np.square(w_err_rms / .025))
                        + .60 * np.exp(-np.square(q_dev[:, :, 0] / .120).mean(axis=1))
                        + .60 * np.exp(-np.square(q_dev[:, :, 0] / .035).mean(axis=1))
                        + .80 * np.exp(-(tilt / .08)**2)
                        - np.minimum(8.0 * w_err_rms, 2.0)
                        - np.minimum(1.00 * np.square(q_dev[:, :, 1:] / .10).mean(axis=(1, 2)), 2.0)
                        - np.minimum(.60 * np.square(wheel_dq / 1.0).mean(axis=1), 1.5)
                    ) * settled_stand
                    + (
                        1.20 * np.exp(-np.square(w_max_err / .050))
                        + .60 * np.exp(-np.square(w_fr_asym / .045))
                        + .60 * np.exp(-(tilt / .045)**2)
                        - np.minimum(28.0 * w_turn_excess, 3.5)
                        - np.minimum(20.0 * w_fr_excess, 2.5)
                        - np.minimum(20.0 * (turn_abad_excess.mean(axis=1) + .5 * turn_abad_excess.max(axis=1)), 2.5)
                    ) * turn_active
                    + (
                        .80 * np.exp(-np.square(w_max_err / .045))
                        - np.minimum(14.0 * w_roll_excess, 2.0)
                    ) * rolling_drive
                )
            terms = {
                "vx": vx_term,
                "vy": (
                    2.20 * np.exp(-(error[:, 1] / .07)**2)
                    + 1.60 * np.exp(-(error[:, 1] / .16)**2)
                    + 2.00 * lat_prog
                    - 4.00 * np.square(v[:, 1]) * in_place_turn
                    - 2.00 * np.square(v[:, 1]) * settled_stand
                ),
                "yaw": (
                    2.00 * np.exp(-(yaw_error / yaw_sigma)**2)
                    + 1.50 * np.exp(-(yaw_error / .30)**2)
                    + 1.60 * yaw_prog
                    + np.where(drive_mode & (np.abs(self.command[:, 2]) < .02), 1.60, 1.20) * np.exp(-(heading_error / np.where(drive_mode & (np.abs(self.command[:, 2]) < .02), .020, .08))**2)
                    - np.minimum(np.where(drive_mode & (np.abs(self.command[:, 2]) < .02), 20.0, 3.50) * np.square(heading_error), 2.5)
                    - 1.50 * np.square(yaw_error) * (np.abs(self.command[:, 2]) < .02)
                ),
                "lift": lift_term,
                "posture": (
                    posture_bonus
                    + twist_posture_extra
                    - tilt_pen - 10.0 * (height - .553)**2
                    - np.minimum(15.0 * turn_disp_sq, 4.0) + 1.00 * np.exp(-turn_disp_sq / (.06**2)) * in_place_turn
                    - .40 * np.square(q_dev[:, :, 2]).mean(axis=1)
                    - np.minimum(foot_dx_w * np.square(foot_dx / .045).mean(axis=1), 2.5)
                    - np.minimum((.40 * (in_place_turn | settled_stand) + .20 * vy_mode + .35 * (drive_mode | is_braking)) * pair_dx_asym, 2.5)
                    - np.minimum((.60 * pair_dy_asym + .50 * abad_sym + .40 * np.square(q_dev[:, :, 0] / .060).mean(axis=1)) * settled_stand, 2.0)
                    - np.minimum(.35 * (pair_dy_asym + abad_sym) * ((rolling_drive if self.cfg.twist_turn else drive_mode) | is_braking), 2.0)
                    - drive_leg_reg
                    - .40 * np.square(wheel_dq / 2.0).mean(axis=1) * (in_place_turn | settled_stand)
                    - .80 * np.abs(q_dev).mean(axis=(1, 2)) * settled_stand
                ),
                "smooth": (
                    -.06 * np.square(action - self.action).mean(axis=1)
                    - .015 * np.square(action).mean(axis=1)
                    - (.60 if self.cfg.twist_turn else .15) * np.square(np.maximum(0., np.abs(raw_action) - 1.)).mean(axis=1)
                ),
            }
        else:
            if self.diagonal is None:
                tap_active = (self.tap_remaining > 0) & ~invalid
                self.tap_heading_error[:] = np.where(
                    tap_active, np.clip(self.tap_heading_error - self.dt * yaw_error, -.14, .14),
                    .86 * self.tap_heading_error,
                )
            terms = {
                "vx": 1.25 * np.exp(-(error[:, 0] / .21)**2),
                "vy": 1.55 * np.exp(-(error[:, 1] / .13)**2)
                      + .70 * np.clip(np.sign(self.command[:, 1]) * v[:, 1] / .23, -.5, 1.0),
                "yaw": 1.15 * np.exp(-(yaw_error / .25)**2),
                "lift": -.25 * np.square((clearance - offsets[:, :, 2]) / .025).mean(axis=1),
                "posture": -2.5 * tilt**2 - 13 * (height - .553)**2,
                "smooth": -.15 * np.square(action - self.action).mean(axis=1) - .09 * np.square(action).mean(axis=1),
            }
            if self.cfg.corrective_gait:
                terms["vy"] += 1.10 * np.clip(np.sign(self.command[:, 1]) * v[:, 1] / .23, -.5, 1.0)
                terms["vx"] -= .6 * np.square(error[:, 0] / .30)
            if self.diagonal is not None:
                swing = self.diagonal.swing if control_targets is None else np.zeros((self.n, 4), dtype=bool)
                rotation = quat_to_R(self.state[:, self.root + 3:self.root + 7])
                base_pos = self.state[:, self.root:self.root + 3]
                foot_body = np.einsum("nji,nkj->nki", rotation, wheel_frames[:, :, :3] - base_pos[:, None, :])
                target_foot_body = self.home_foot_body[None, :, :] + offsets
                foot_err_sq = np.square(foot_body - target_foot_body).sum(axis=2)
                desired_clearance = np.maximum(offsets[:, :, 2], 0.)
                missed_lift = np.maximum(0., desired_clearance * .65 - clearance) * swing
                stance_lift = clearance * (~swing)
                terms["lift"] += (
                    1.20 * np.exp(-foot_err_sq.mean(axis=1) / (.035**2))
                    - .60 * np.square(missed_lift / .020).sum(axis=1)
                    - .80 * np.square(stance_lift / .015).sum(axis=1)
                )
                terms["vy"] = (
                    2.00 * np.exp(-(error[:, 1] / .10)**2)
                    + 1.20 * np.clip(np.sign(self.command[:, 1]) * v[:, 1] / .23, -.5, 1.0)
                )
                terms["yaw"] += .80 * np.exp(-(self.tap_heading_error / .08)**2)
                zero_vx = np.abs(self.command[:, 0]) < .01
                terms["vx"] -= 1.50 * np.square(v[:, 0]) * zero_vx
                terms["posture"] = -4.0 * tilt**2 - 14.0 * (height - .553)**2 - .50 * np.square(self.tap_heading_error)
        fall = invalid | (height < .37) | (tilt > .68)
        self.age += 1
        self.command_age += 1
        timeout = ~fall & (self.age >= self.max_steps)
        done = fall | timeout
        reward = np.clip(sum(terms.values()), 0, None) - fall * 4
        self.action[:] = action
        settled_drive = np.abs(self.drive_vx - self.command[:, 0]) < .10
        long_active = (np.abs(self.command[:, 0]) > .30) & (self.command_age >= 25) & settled_drive
        long_rel_err = np.abs(v[:, 0] - self.command[:, 0]) / np.maximum(np.abs(self.command[:, 0]), .30)
        info = dict(vx=v[:, 0], vy=v[:, 1], yaw=ang[:, 2].copy(), clearance=clearance, tilt=tilt,
                    height=height.copy(), fall=fall, timeout=timeout, vx_error=error[:, 0],
                    vy_error=error[:, 1], yaw_error=yaw_error, terms=terms,
                    long_active=long_active, long_rel_err=long_rel_err)
        if self.diagonal is not None:
            info["swing_ref"] = swing.copy()
            info["step_trigger"] = self.diagonal.trigger.copy() if control_targets is None else np.zeros(self.n, dtype=bool)
        if self.training:
            if timeout.any():
                info["terminal_critic"] = self.observations(noise=False)[1][timeout]
            if done.any():
                self.reset(np.flatnonzero(done))
            self.command_left -= 1
            resample = ~done & (self.command_left <= 0)
            if resample.any():
                self.sample_commands(np.flatnonzero(resample))
        return reward.astype(np.float32), done, info
