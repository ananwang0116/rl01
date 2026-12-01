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
STAIR_X0, STAIR_TREAD, STAIR_HALF_WIDTH = 0.80, 0.25, 0.70
STAIR_MAX_STEPS = 20
STAIR_PAIRS = np.array(((0, 3), (1, 2)))
ENTRY_PAIR_SECONDS = 1.00
ENTRY_TRANSFER_FRACTION = 0.36
# The simulator consumes tread contacts from the previous control step.
SECOND_STEP_FOLLOW_DELAY = 0.10
TRIPOD_FOLLOW_PREP_SECONDS = 0.10
TRIPOD_LEAD_SWING_SECONDS = 0.15
# FBL, FAR, RBL, RAR. -1 holds position; 0 advances along the approach floor.
TRIPOD_ENTRY_LEVELS = np.array(((-1, 2, 0, -1), (2, -1, -1, 1), (-1, 3, 1, -1)))
TRIPOD_ENTRY_PAIR = np.array((1, 0, 1))
TRIPOD_ENTRY_SECONDS = np.array((0.82, 0.84, 0.76))
TRIPOD_RBL_SWING_FRACTION = 0.52
TRIPOD_FLOOR_STEP_CLEARANCE = 0.008
TRIPOD_FLOOR_STEP_FRACTION = 0.72
TRIPOD_REAR_ALIGN_TOLERANCE = 0.06
TRIPOD_MAX_PITCH_TRIM = 0.026
TRIPOD_SWING_REFERENCE_WEIGHT = 0.82
STAIR_PITCH_RATE = 0.48  # rad/s
REAR_RECOVERY_SECONDS = 0.65
REAR_RECOVERY_FLEX = np.radians(12.0)
REAR_RECOVERY_RATE = 6.0  # rad/s
REAR_STANCE_RATE = 7.0  # rad/s
REAR_STANCE_FLEX_ALLOWANCE = np.radians(22.0)
REAR_ENTRY_MIN_FLEX = np.radians(12.0)
STAIR_REAR_KNEE_MIN = np.radians(90.0)
STAIR_REAR_KNEE_MAX = np.radians(160.0)
STAIR_FRONT_THIGH_MIN = np.radians(30.0)
STAIR_JOINT_LIMIT_MARGIN = np.radians(3.0)
STAIR_REAR_HIP_DROP = 0.03
N_STAIR_CRITIC_EXTRA = 19  # 15 terrain heights + climb_blend + mount_active + last_push_xy(2)
# Monotonic stair curriculum (never drops riser height when increasing step count).
D1_STAIR_STAGES = (
    (0.05, 5), (0.08, 5), (0.10, 5), (0.12, 5),
    (0.15, 5), (0.15, 10), (0.15, 15), (0.15, 20),
)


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
    stairs: bool = False
    flat_frac: float = 0.35
    stair_all_stages: bool = False
    stair_sample_stages: tuple[int, ...] = ()
    stair_follow_bonus: float = 0.0
    stair_rear_prep_weight: float = 0.0
    stair_pitch_reward_weight: float = 0.0
    stair_mix_prev: float = 0.30
    stair_top: float = 4.0
    stair_top_steps: int = 50
    stair_max_vx: float = 1.25
    stair_lateral_limit: float = 0.52
    stair_gait_hz: float = 1.75
    stair_mount_s: float = 0.80
    stair_lift_m: float = 0.175
    stair_crouch_f: float = 0.115
    stair_crouch_r: float = 0.145
    stair_dx_f: float = -0.175
    stair_dx_r: float = -0.075
    stair_lock_wheels: bool = True
    stair_contact_entry: bool = False
    stair_diagonal_entry: bool = False
    stair_tripod_entry: bool = False
    stair_policy_front_after_first: bool = False
    stair_policy_rear_after_first: bool = False
    stair_fixed_vx: float | None = None
    stair_stop_prob: float = 0.0
    flat_episode_s: float = 10.0
    obs_taps: tuple[int, ...] = (0,)


def _mirror_single(obs):
    mapped = obs.clone()
    mapped[..., :9] *= obs.new_tensor((-1, 1, -1, 1, -1, 1, 1, -1, -1))
    mapped[..., 9:21] = obs[..., 9:21][..., LEG_MIRROR] * obs.new_tensor((-1, 1, 1) * 4)
    mapped[..., 21:37] = mirror_action(obs[..., 21:37])
    mapped[..., 37:53] = mirror_action(obs[..., 37:53])
    mapped[..., 53:55] = -obs[..., 53:55]  # 左右对换，交替支撑相位平移半周期
    mapped[..., 55:59] = obs[..., [56, 55, 58, 57]]
    mapped[..., 59] = -obs[..., 59]
    return mapped


def mirror_obs(obs):
    if obs.shape[-1] == N_OBS:
        return _mirror_single(obs)
    return _mirror_single(obs.reshape(*obs.shape[:-1], -1, N_OBS)).reshape_as(obs)


ROT180_LEG3 = (9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2)
ROT180_ACT = (12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3)


def rot180_action(action):
    return -action[..., ROT180_ACT]


def _rot180_single(obs):
    mapped = obs.clone()
    mapped[..., :9] *= obs.new_tensor((-1, -1, 1, -1, -1, 1, -1, -1, 1))
    mapped[..., 9:21] = -obs[..., 9:21][..., ROT180_LEG3]
    mapped[..., 21:37] = rot180_action(obs[..., 21:37])
    mapped[..., 37:53] = rot180_action(obs[..., 37:53])
    mapped[..., 55:59] = obs[..., [58, 57, 56, 55]]
    return mapped


def rot180_obs(obs):
    if obs.shape[-1] == N_OBS:
        return _rot180_single(obs)
    return _rot180_single(obs.reshape(*obs.shape[:-1], -1, N_OBS)).reshape_as(obs)


def build_model(visual, *, world_boxes=(), exclude_hip_base=False,
                stair_stage=None, stair_top=3.0, add_stair_sensors=False,
                stair_shape=None, tread_depth=STAIR_TREAD, wheel_width=None, wheel_diameter=None):
    spec = mujoco.MjSpec.from_file(str(D1_MAX_SCENE))
    if wheel_width is not None:
        for leg in LEGS:
            wheel = spec.geom(f"{leg}_FOOT_LINK_collision")
            half_width = wheel_width / 2
            if visual:
                spec.mesh(f"{leg}_FOOT_LINK").scale[1] *= half_width / wheel.size[1]
            wheel.size[1] = half_width
    if wheel_diameter is not None:
        for leg in LEGS:
            wheel = spec.geom(f"{leg}_FOOT_LINK_collision")
            radius = wheel_diameter / 2
            if visual:
                spec.mesh(f"{leg}_FOOT_LINK").scale[::2] *= radius / wheel.size[0]
            wheel.size[0] = radius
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
    if stair_stage is not None:
        h, n = stair_shape or ((0.05, 0) if stair_stage == -1 else D1_STAIR_STAGES[stair_stage])
        for i in range(STAIR_MAX_STEPS):
            active = i < n
            depth = tread_depth + (stair_top if i == n - 1 else 0.0) if active else 0.10
            height = (i + 1) * h if active else 0.05
            x = STAIR_X0 + i * tread_depth + depth / 2 if active else 100.0 + i
            spec.worldbody.add_geom(
                name=f"stair{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[x, 0.0, height / 2], size=[depth / 2, STAIR_HALF_WIDTH, height / 2],
                rgba=[0.76, 0.63, 0.45, 1.0],
            )
    else:
        for i, box in enumerate(world_boxes):
            spec.worldbody.add_geom(name=f"stair{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                    pos=box["pos"], size=box["size"], rgba=box["rgba"])
    for leg in LEGS:
        geom = f"{leg}_FOOT_LINK_collision"
        spec.add_sensor(name=f"{leg}_center", type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
                        objtype=mujoco.mjtObj.mjOBJ_GEOM, objname=geom)
        spec.add_sensor(name=f"{leg}_orientation", type=mujoco.mjtSensor.mjSENS_FRAMEQUAT,
                        objtype=mujoco.mjtObj.mjOBJ_GEOM, objname=geom)
    if add_stair_sensors:
        for leg in LEGS:
            side_y = 0.0073 if leg in ("FBL", "RBL") else -0.0073
            spec.body(f"{leg}_FOOT_LINK").add_site(
                name=f"{leg}_touch_site", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[0.0, side_y, 0.0], quat=[0.7071067811865475, -0.7071067811865475, 0.0, 0.0],
                size=[0.104 if wheel_diameter is None else wheel_diameter / 2 + 0.008,
                      0.030 if wheel_width is None else wheel_width / 2 + 0.007, 0.0],
            )
            spec.add_sensor(name=f"{leg}_touch", type=mujoco.mjtSensor.mjSENS_TOUCH,
                            objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"{leg}_touch_site")
        for leg in LEGS:
            spec.add_sensor(name=f"{leg}_knee_pos", type=mujoco.mjtSensor.mjSENS_FRAMEPOS,
                            objtype=mujoco.mjtObj.mjOBJ_BODY, objname=f"{leg}_KNEE_LINK")
    return spec.compile()


class OmniEnv:
    def __init__(self, num_envs, cfg=None, *, seed=0, nthread=0, visual=False, training=True, world_boxes=(),
                 stair_stage=None, stair_shape=None):
        self.cfg = cfg or OmniConfig()
        if self.cfg.stair_diagonal_entry and not (self.cfg.stairs and self.cfg.stair_contact_entry and self.cfg.stair_lock_wheels):
            raise ValueError("stair_diagonal_entry requires contact-driven stair entry and wheel braking")
        if self.cfg.stair_tripod_entry and not self.cfg.stair_diagonal_entry:
            raise ValueError("stair_tripod_entry requires stair_diagonal_entry")
        if self.cfg.stair_policy_front_after_first and not self.cfg.stair_tripod_entry:
            raise ValueError("stair_policy_front_after_first requires stair_tripod_entry")
        if self.cfg.stair_policy_rear_after_first and not self.cfg.stair_policy_front_after_first:
            raise ValueError("stair_policy_rear_after_first requires stair_policy_front_after_first")
        self.training = training
        self.n = num_envs
        self.rng = np.random.default_rng(seed)
        self.has_stair_sensors = bool(self.cfg.stairs and (training or stair_stage is not None))
        preview_touch = self.cfg.stair_tripod_entry and bool(world_boxes)
        self.stair_stages = D1_STAIR_STAGES
        if stair_shape is not None:
            if not self.has_stair_sensors or stair_stage is None or not 0 <= stair_stage < len(D1_STAIR_STAGES):
                raise ValueError("stair_shape requires a nonnegative stair_stage and stair mode")
            height, count = stair_shape
            if not np.isfinite(height) or height <= 0 or not 1 <= count <= STAIR_MAX_STEPS:
                raise ValueError("invalid stair height or step count")
            self.stair_stages = tuple(stair_shape if i == stair_stage else shape
                                      for i, shape in enumerate(D1_STAIR_STAGES))
        if self.has_stair_sensors:
            self.stage_models = [
                build_model(visual, exclude_hip_base=self.cfg.twist_turn, stair_stage=i,
                            stair_top=self.cfg.stair_top, add_stair_sensors=True,
                            stair_shape=shape)
                for i, shape in enumerate(self.stair_stages)
            ]
            self.flat_model = build_model(
                visual, exclude_hip_base=self.cfg.twist_turn, stair_stage=-1,
                stair_top=self.cfg.stair_top, add_stair_sensors=True,
            )
            init_stage = 0 if stair_stage is None else int(stair_stage)
            self.model = model = self.stage_models[init_stage]
            self.stage = init_stage
            self.is_flat = np.zeros(num_envs, dtype=bool)
            if training and self.cfg.flat_frac > 0:
                self.is_flat[:round(num_envs * self.cfg.flat_frac)] = True
        else:
            self.stage_models = []
            self.flat_model = None
            self.model = model = build_model(visual, world_boxes=world_boxes, exclude_hip_base=self.cfg.twist_turn,
                                             add_stair_sensors=preview_touch)
            self.stage = 0
            self.is_flat = np.full(num_envs, len(world_boxes) == 0, dtype=bool)
        self.dt = model.opt.timestep * DECIMATION
        self.max_steps = max(1, round(self.cfg.episode_s / self.dt))
        self.flat_max_steps = max(1, round(self.cfg.flat_episode_s / self.dt)) if self.cfg.stairs else self.max_steps
        self.base = model.body("BASE_LINK").id
        if self.cfg.stair_contact_entry:
            abad = np.array([model.body(f"{leg}_ABAD_LINK").pos for leg in LEGS])
            hip = np.array([model.body(f"{leg}_HIP_LINK").pos for leg in LEGS])
            knee = np.array([model.body(f"{leg}_KNEE_LINK").pos for leg in LEGS])
            self.knee_base_z = abad[:, 2]
            self.knee_side_y = hip[:, 1] + knee[:, 1]
            self.knee_hip_z = hip[:, 2]
            self.knee_thigh_length = -knee[:, 2]
            back = model.geom("BASE_LINK_collision")
            self.stair_back_z = back.pos[2] + back.size[2]
            if self.cfg.stair_policy_rear_after_first:
                shank = np.array([model.body(f"{leg}_FOOT_LINK").pos for leg in LEGS[2:]])
                thigh = knee[2:]
                self.rear_knee_planar = thigh[:, 2] * shank[:, 2]
                self.rear_knee_lateral = thigh[:, 1] * shank[:, 1]
                self.rear_knee_norm = np.linalg.norm(thigh, axis=1) * np.linalg.norm(shank, axis=1)
                self.front_thigh_x_scale = -knee[:2, 2] / np.linalg.norm(knee[:2], axis=1)
                self.rear_hip_base_point = (abad[2:] + hip[2:]).mean(axis=0)
                self.rear_knee_min_flex = self._rear_flex_for_angle(STAIR_REAR_KNEE_MAX - STAIR_JOINT_LIMIT_MARGIN)
                self.rear_knee_max_flex = self._rear_flex_for_angle(STAIR_REAR_KNEE_MIN + STAIR_JOINT_LIMIT_MARGIN)
                self.front_hip_max = np.arcsin(np.cos(STAIR_FRONT_THIGH_MIN + STAIR_JOINT_LIMIT_MARGIN)
                                               / self.front_thigh_x_scale)
        self.act_ids = np.array([model.actuator(name).id for name in JOINT_NAMES])
        joints = np.array([model.joint(name).id for name in JOINT_NAMES])
        if not np.array_equal(model.actuator_trnid[self.act_ids, 0], joints):
            raise ValueError("D1 Max actuator transmission mismatch")
        self.wheel_ids = self.act_ids[3::4]
        self.leg_ids = np.delete(self.act_ids, [3, 7, 11, 15])
        self.leg_actions = np.delete(np.arange(N_ACT), [3, 7, 11, 15])
        self.leg_dofs = model.jnt_dofadr[joints[self.leg_actions]].reshape(4, 3)
        self.q_idx = 1 + model.jnt_qposadr[joints[self.leg_actions]]
        self.wheel_q_idx = 1 + model.jnt_qposadr[joints[3::4]]
        self.dq_idx = 1 + model.nq + model.jnt_dofadr[joints]
        self.dq_scale = np.tile([0.15, 0.15, 0.15, 0.08], 4)
        self.root = 1 + int(model.joint("root").qposadr[0])
        self.root_dof = 1 + model.nq + int(model.joint("root").dofadr[0])
        wheel_geoms = [model.geom(f"{leg}_FOOT_LINK_collision").id for leg in LEGS]
        self.radius, self.half_width = model.geom_size[wheel_geoms[0], :2].copy()
        stair_geoms = [model.geom(f"stair{i}").id for i in range(STAIR_MAX_STEPS)] if self.has_stair_sensors else []
        self.friction_geoms = [model.geom("floor").id, *wheel_geoms, *stair_geoms]
        self.wheel_sensor = model.sensor(f"{LEGS[0]}_center").adr.item()
        self.touch_sensor = model.sensor(f"{LEGS[0]}_touch").adr.item() if self.has_stair_sensors or preview_touch else -1
        self.knee_sensor = model.sensor(f"{LEGS[0]}_knee_pos").adr.item() if self.has_stair_sensors else -1

        self.home_ctrl = model.key("home").ctrl.copy()
        self.home_leg_q = model.key("home").qpos[self.q_idx - 1].copy()
        if self.cfg.stair_policy_rear_after_first:
            legs = joints[self.leg_actions].reshape(4, 3)
            self.stair_limited_joints = np.r_[legs[:2, 1], legs[2:, 2]]
            self.stair_limited_q_idx = 1 + model.jnt_qposadr[self.stair_limited_joints]
            original = model.jnt_range[self.stair_limited_joints]
            early = original.copy()
            late = original.copy()
            early[:2, 0] = late[:2, 0] = -self.front_hip_max
            early[:2, 1] = late[:2, 1] = self.front_hip_max
            rear_sign = np.sign(self.home_leg_q.reshape(4, 3)[2:, 2])
            rear_negative = rear_sign < 0
            for row, negative in enumerate(rear_negative, start=2):
                inner = row - 2
                extension_side = int(negative)
                early[row, extension_side] = late[row, extension_side] = rear_sign[inner] * self.rear_knee_min_flex[inner]
                early[row, 1 - extension_side] = rear_sign[inner] * self.rear_knee_max_flex[inner]
            self.stair_joint_ranges = np.stack((original, early, late))
            self.stair_joint_solref = model.jnt_solref[self.stair_limited_joints].copy()
            self.stair_limit_mode = np.zeros(num_envs, dtype=np.int8)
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
        self.last_push_xy = np.zeros((num_envs, 2))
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
        self.env_stage = np.full(num_envs, self.stage, dtype=int)
        self.climb_active = np.zeros(num_envs, dtype=bool)
        self.climb_blend = np.zeros(num_envs)
        self.stair_pitch_treads = np.zeros((num_envs, 2), dtype=bool)
        self.stair_pitch_rise = np.zeros(num_envs)
        self.stair_pitch_reference = np.zeros(num_envs)
        self.stair_pitch_blend = np.zeros(num_envs)
        self.front_policy_age = np.full(num_envs, -1.0)
        self.stair_policy_anchor = np.zeros((num_envs, 12))
        self.stair_filtered_action = np.zeros((num_envs, 12))
        self.stair_hold_target = np.zeros((num_envs, 12))
        self.stair_hold_blend = np.zeros(num_envs)
        self.stair_was_moving = np.ones(num_envs, dtype=bool)
        self.wheel_air_steps = np.zeros((num_envs, 4), dtype=int)
        self.first_tread_rear_hip_z = np.zeros(num_envs)
        self.front_third_contact_steps = np.zeros((num_envs, 2), dtype=int)
        self.mount_timer = np.zeros(num_envs)
        self.post_mount_t = np.zeros(num_envs)
        self.mount_end_dx = np.zeros((num_envs, 4))
        self.mount_end_dz = np.zeros((num_envs, 4))
        self.mount_step1_h = np.full(num_envs, 0.10)
        self.mount_loaded_offsets = np.zeros((num_envs, 4, 2))
        self.mount_impact_dz = np.zeros((num_envs, 4))
        self.mount_far_wait = np.zeros(num_envs)
        self.mount_far_settled = np.zeros(num_envs, dtype=int)
        self.mount_far_prev_z = np.zeros(num_envs)
        self.mount_retry = np.zeros(num_envs, dtype=bool)
        self.mount_lead = np.ones(num_envs, dtype=int)
        self.entry_half = np.zeros(num_envs, dtype=int)
        self.entry_age = np.zeros(num_envs)
        self.entry_stable = np.zeros(num_envs, dtype=int)
        self.entry_follow_at = np.full(num_envs, np.inf)
        self.rear_recovery_t = np.zeros(num_envs)
        self.rear_recovery_knee = np.zeros((num_envs, 2))
        self.rear_entry_knee = np.zeros((num_envs, 2))
        self.rear_entry_hip = np.zeros(num_envs)
        self.entry_forward = np.zeros((num_envs, 2))
        self.entry_edge = np.zeros(num_envs)
        self.entry_ground = np.zeros(num_envs)
        self.entry_body_x = np.zeros(num_envs)
        self.entry_body_z = np.zeros(num_envs)
        self.entry_origin = np.zeros((num_envs, 4, 3))
        self.entry_goal = np.zeros((num_envs, 4, 3))
        self.entry_target_level = np.zeros((num_envs, 4), dtype=int)
        self.entry_swing = np.zeros((num_envs, 4), dtype=bool)
        self.entry_seconds = np.full(num_envs, ENTRY_PAIR_SECONDS)
        self.entry_tripod_done = np.zeros(num_envs, dtype=bool)
        self.entry_tripod_steps = np.zeros(num_envs, dtype=int)
        self.post_mount_rar = np.zeros(num_envs, dtype=bool)
        self.wheel_lock_q = np.zeros((num_envs, 4))
        self.mount_next_pair = np.ones(num_envs, dtype=int)
        self.pend_legs = np.zeros((num_envs, 2), dtype=bool)
        self.pend_age = np.zeros(num_envs, dtype=int)
        self.decel_cd = np.zeros(num_envs)
        self.flat_settle_t = np.zeros(num_envs)
        self.prev_leg_ctrl = np.tile(self.home_leg_q, (num_envs, 1))
        self.landed_level = np.zeros((num_envs, 4), dtype=int)
        self.landing_cand = np.zeros((num_envs, 4), dtype=int)
        self.landing_steps = np.zeros((num_envs, 4), dtype=int)
        self.half_step_hit = np.zeros((num_envs, 4), dtype=bool)
        self.prev_pair_sw = np.zeros((num_envs, 2), dtype=bool)
        self.swing_start_h = np.zeros((num_envs, 4))
        self.prev_stair_sw = np.zeros((num_envs, 4), dtype=bool)
        self.top_steps = np.zeros(num_envs, dtype=int)
        self.top_touched = np.zeros((num_envs, 4), dtype=bool)
        self.obs_taps = tuple(self.cfg.obs_taps)
        self.hist_len = max(self.obs_taps) + 1
        self.obs_hist = np.zeros((num_envs, self.hist_len, N_OBS), dtype=np.float32)
        self._hist_dirty = np.ones(num_envs, dtype=bool)
        self.diagonal = (DiagonalGait(num_envs, self.dt, self.foot_xy, self.cfg.champ_refine)
                         if self.cfg.champ_gait and not self.cfg.free_gait else None)
        self.champ_ik = (WheelLegIK(model, data, LEGS, self.home_leg_q, wheel_geoms)
                         if (self.cfg.champ_ik and not self.cfg.free_gait) or self.cfg.free_gait else None)
        self._twist_grid, self._twist_q_lut, self._twist_foot_lut = (
            self._build_twist_table(model, wheel_geoms) if self.cfg.twist_turn else (None, None, None)
        )
        if self.cfg.stair_policy_rear_after_first:
            c_neutral = self.champ_ik.home_center.copy()
            c_neutral[:2, 0] += -0.03
            c_neutral[2:, 0] += -0.03
            c_neutral[:2, 2] += 0.05
            c_neutral[2:, 2] += 0.05
            self.stair_policy_neutral = (self.champ_ik.solve(c_neutral[None])[0] + self.champ_ik.home_correction).reshape(12)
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
        dv_xy = speed * np.column_stack((np.cos(azimuth), np.sin(azimuth)))
        self.state[ids, dof:dof + 2] += dv_xy
        self.last_push_xy[ids] = dv_xy
        self.state[ids, dof + 2] += scale * self.cfg.push_z * self.rng.choice([-1, 1], len(ids))
        direction = self.rng.normal(size=(len(ids), 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        self.state[ids, dof + 3:dof + 6] += scale * self.cfg.push_angular * direction

    def _sample_stair_commands(self, ids):
        n = len(ids)
        if self.cfg.stair_fixed_vx is not None:
            is_init = self.age[ids] == 0
            was_stopped = (np.linalg.norm(self.command[ids], axis=1) < 0.03) & ~is_init
            can_stop = (
                (~is_init)
                & (~was_stopped)
                & (self.front_policy_age[ids] >= 0.0)
                & (self.rng.random(n) < self.cfg.stair_stop_prob)
            )
            commands = np.zeros((n, 3))
            commands[~can_stop, 0] = float(self.cfg.stair_fixed_vx)
            duration = np.where(can_stop, self.rng.uniform(1.0, 1.8, n), self.rng.uniform(2.2, 3.5, n))
            self.pending_stop[ids] = False
            self.pending_straight[ids] = False
            self.command[ids] = commands
            self.command_left[ids] = np.maximum(1, np.rint(duration / self.dt)).astype(int)
            self.command_age[ids] = 0
            return
        commands = np.zeros((n, 3))
        max_vx = self.cfg.stair_max_vx
        rungs = np.minimum(np.array([0.30, 0.50, 0.75, 1.00, 1.25]), max_vx)
        is_init = self.age[ids] == 0
        was_stopped = (np.linalg.norm(self.command[ids], axis=1) < 0.03) & ~is_init
        # 0: climb_fwd, 1: mid_stop, 2: wasd_maneuver, 3: brief_back
        kind = self.rng.choice(4, n, p=[0.58, 0.22, 0.10, 0.10])
        kind[is_init | was_stopped] = 0
        kind[(kind == 3) & (~self.climb_active[ids])] = 0

        fwd = (kind == 0) | (kind == 2)
        if fwd.any():
            use_rung = self.rng.random(fwd.sum()) < 0.65
            v_f = self.rng.uniform(0.25, max(0.30, max_vx), fwd.sum())
            v_r = self.rng.choice(rungs, size=fwd.sum())
            commands[fwd, 0] = np.where(use_rung, v_r, v_f)
            # 20% of initial approaches start at brisk flat speed (1.25..2.2 m/s) -> cap to stair_max_vx on stairs.
            fast_init = is_init & fwd & (self.rng.random(n) < 0.20)
            if fast_init.any():
                commands[fast_init, 0] = self.rng.uniform(max_vx, 2.2, fast_init.sum())

        man = kind == 2
        if man.any():
            man_ids = ids[man]
            commands[man, 0] = np.minimum(commands[man, 0], min(0.80, max_vx))
            use_lat = self.rng.random(man.sum()) < 0.50
            y_pos = self.state[man_ids, self.root + 1]
            yaw_pos = self.measured_yaw()[man_ids]
            lat_dir = np.where(np.abs(y_pos) > 0.24, -np.sign(y_pos), self.rng.choice([-1.0, 1.0], man.sum()))
            yaw_dir = np.where(np.abs(yaw_pos) > 0.15, -np.sign(yaw_pos), self.rng.choice([-1.0, 1.0], man.sum()))
            commands[man, 1] = np.where(use_lat, lat_dir * self.rng.uniform(0.08, 0.16, man.sum()), 0.0)
            commands[man, 2] = np.where(~use_lat, yaw_dir * self.rng.uniform(0.12, 0.28, man.sum()), 0.0)

        back = kind == 3
        if back.any():
            commands[back, 0] = -self.rng.uniform(0.15, 0.35, back.sum())

        duration = self.rng.uniform(2.0, 3.8, n)
        duration[kind == 1] = self.rng.uniform(1.0, 2.5, (kind == 1).sum())
        duration[kind == 2] = self.rng.uniform(0.8, 1.6, (kind == 2).sum())
        duration[kind == 3] = self.rng.uniform(0.6, 1.0, (kind == 3).sum())
        self.pending_stop[ids] = False
        self.pending_straight[ids] = False
        self.command[ids] = commands
        self.command_left[ids] = np.maximum(1, np.rint(duration / self.dt)).astype(int)
        self.command_age[ids] = 0

    def sample_commands(self, ids):
        ids = np.atleast_1d(ids)
        n = len(ids)
        if n == 0:
            return
        if self.cfg.stairs:
            flat_mask = self.is_flat[ids]
            if flat_mask.any() and not flat_mask.all():
                self.sample_commands(ids[flat_mask])
                self.sample_commands(ids[~flat_mask])
                return
            if not flat_mask.any():
                self._sample_stair_commands(ids)
                return
        stopping = self.pending_stop[ids]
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

    def terrain_height(self, x, y):
        """Analytic top surface for stair curriculum envs (privileged critic & rewards only)."""
        if not self.has_stair_sensors:
            return np.zeros_like(x, dtype=np.float64)
        h = np.array([self.stair_stages[i][0] for i in self.env_stage])[:, None]
        n = np.array([self.stair_stages[i][1] for i in self.env_stage])[:, None]
        level = np.clip(np.floor((x - STAIR_X0) / STAIR_TREAD) + 1, 0, n)
        inside = (~self.is_flat[:, None]) & (np.abs(y) <= STAIR_HALF_WIDTH) & (
            x < STAIR_X0 + (n - 1) * STAIR_TREAD + STAIR_TREAD + self.cfg.stair_top
        )
        return np.where(inside, level * h, 0.0)

    def _update_climb_state(self, gravity, wheel_frames):
        """100% blind proprioceptive stair entry/exit state machine (no terrain sensors)."""
        if not self.cfg.stairs:
            return
        cmd_vx = self.command[:, 0]
        drive_vx = self.drive_vx
        decel = drive_vx > cmd_vx + 0.05
        self.decel_cd[:] = np.where(decel, 0.50, np.maximum(0.0, self.decel_cd - self.dt))

        q_leg = self.state[:, self.q_idx].reshape(self.n, 4, 3)
        q_ctrl = self.prev_leg_ctrl.reshape(self.n, 4, 3)
        err_h = q_leg[:, :2, 1] - q_ctrl[:, :2, 1]
        wdq = self.state[:, self.dq_idx[3::4]]
        v_rear = 0.5 * (wdq[:, 2] + wdq[:, 3]) * self.radius
        v_front = wdq[:, :2] * self.radius
        pitch_up = -gravity[:, 0]

        can_detect = (~self.climb_active) & (cmd_vx > 0.08) & (self.decel_cd <= 0.0) & (drive_vx > 0.12)
        resisted = (v_rear < 0.90 * drive_vx) | (v_front.min(axis=1) < 0.80 * drive_vx)
        hit = (err_h > 0.036) & (can_detect & resisted)[:, None]

        has_hit = hit.any(axis=1)
        self.pend_legs[has_hit] |= hit[has_hit]
        self.pend_age[has_hit] += 1
        self.pend_legs[~has_hit] = False
        self.pend_age[~has_hit] = 0

        straight_hit = self.pend_legs.all(axis=1) | (
            (self.pend_age >= 2) & (np.abs(err_h[:, 0] - err_h[:, 1]) < 0.055)
        )
        trig_both = has_hit & straight_hit
        trig_single = has_hit & (~trig_both) & (self.pend_age >= 3)
        trig_pitch = can_detect & (~has_hit) & (pitch_up > 0.12)

        if self.cfg.stair_contact_entry:
            trig_both = trig_both | trig_single | trig_pitch
            trig_single &= False
            trig_pitch &= False

        if trig_both.any():
            tb = np.flatnonzero(trig_both)
            if self.cfg.stair_diagonal_entry:
                # Prefer the front leg that met the riser first. Randomize
                # near ties in training so both mirrored entries are seen.
                hit_diff = self.pend_legs[tb, 1].astype(int) - self.pend_legs[tb, 0]
                score = err_h[tb, 1] - err_h[tb, 0] + 0.06 * hit_diff
                tie = self.rng.integers(2, size=len(tb)) if self.training else np.zeros(len(tb), dtype=int)
                lead = np.where(np.abs(score) > 0.012, score > 0, tie).astype(int)
                if self.cfg.stair_tripod_entry:
                    lead[:] = 1
                self.mount_lead[tb] = lead
                yaw = self.measured_yaw()[tb]
                self.entry_forward[tb] = np.column_stack((np.cos(yaw), np.sin(yaw)))
                impact = wheel_frames[tb, lead, :2]
                self.entry_edge[tb] = np.sum(impact * self.entry_forward[tb], axis=1) + self.radius
                self.entry_ground[tb] = wheel_frames[tb, 2:, 2].mean(axis=1)
            self.climb_active[tb] = True
            self.climb_blend[tb] = 1.0
            self.wheel_lock_q[tb] = self.state[np.ix_(tb, self.wheel_q_idx)]
            self.mount_timer[tb] = self.cfg.stair_mount_s
            self.mount_step1_h[tb] = 0.11
            self.mount_far_wait[tb] = 0.0
            self.mount_far_settled[tb] = 0
            self.mount_far_prev_z[tb] = wheel_frames[tb, self.mount_lead[tb], 2]
            self.mount_retry[tb] = False
            self.post_mount_rar[tb] = False
            self.mount_next_pair[tb] = 1 - self.mount_lead[tb] if self.cfg.stair_diagonal_entry else 1
            self.phase[tb] = 0.0
            self.was_moving[tb] = True
            self.pend_legs[tb] = False
            self.pend_age[tb] = 0
            self.flat_settle_t[tb] = 0.0

        if trig_single.any():
            ts = np.flatnonzero(trig_single)
            self.climb_active[ts] = True
            self.climb_blend[ts] = 1.0
            self.wheel_lock_q[ts] = self.state[np.ix_(ts, self.wheel_q_idx)]
            self.mount_timer[ts] = 0.0
            # FAR blocked -> lift FAR+RBL first (0.59); FBL blocked -> lift FBL+RAR first (0.09).
            far_hit = self.pend_legs[ts, 1] & ~self.pend_legs[ts, 0]
            self.phase[ts] = np.where(far_hit, 0.59, 0.09)
            self.was_moving[ts] = True
            self.pend_legs[ts] = False
            self.pend_age[ts] = 0
            self.flat_settle_t[ts] = 0.0

        if trig_pitch.any():
            tp = np.flatnonzero(trig_pitch)
            self.climb_active[tp] = True
            self.climb_blend[tp] = 1.0
            self.wheel_lock_q[tp] = self.state[np.ix_(tp, self.wheel_q_idx)]
            self.mount_timer[tp] = 0.0
            fbl_more = err_h[tp, 0] > err_h[tp, 1] + 0.015
            self.phase[tp] = np.where(fbl_more, 0.09, 0.59)
            self.was_moving[tp] = True
            self.flat_settle_t[tp] = 0.0

        self.post_mount_t[:] = np.maximum(0.0, self.post_mount_t - self.dt)
        self.rear_recovery_t[:] = np.maximum(0.0, self.rear_recovery_t - self.dt)
        if self.cfg.stair_policy_front_after_first:
            np.add(self.front_policy_age, self.dt, out=self.front_policy_age, where=self.front_policy_age >= 0.0)
        if self.cfg.stair_diagonal_entry:
            self._update_entry_pairs(wheel_frames)
        was_mounting = self.mount_timer > 0.0
        if was_mounting.any():
            tp_m, t_far_m, _ = self._mount_splits()
            ms = max(self.cfg.stair_mount_s, 1e-4)
            el_m = np.clip(ms - self.mount_timer, 0.0, ms)
            # Keep the first swing on the short timing target. On a miss,
            # allow one higher, slower retry before rearming the approach.
            slow_retry = self.mount_retry & (el_m >= tp_m) & (el_m < tp_m + t_far_m)
            mount_dt = np.where(slow_retry, 0.45 * self.dt, self.dt)
            u_far_m = np.clip((el_m - tp_m) / max(t_far_m, 1e-4), 0.0, 1.0)
            meas_m = was_mounting & (el_m >= tp_m) & (el_m < tp_m + t_far_m) & (u_far_m >= 0.78)
            if self.cfg.stair_contact_entry:
                prep = was_mounting & (el_m < tp_m)
                if prep.any():
                    root_pose = self.state[prep, self.root:self.root + 7]
                    rotation = quat_to_R(root_pose[:, 3:])
                    relative = wheel_frames[prep, :, :3] - root_pose[:, None, :3]
                    body_feet = np.einsum("nki,nij->nkj", relative, rotation)
                    measured = (body_feet - self.home_foot_body)[:, :, (0, 2)]
                    self.mount_impact_dz[trig_both] = measured[trig_both[prep], :, 1]
                    # Yield along the approach direction while keeping vertical support under load.
                    measured[:, :, 1] = 0.25 * measured[:, :, 1] + 0.75 * self.mount_impact_dz[prep]
                    self.mount_loaded_offsets[prep] = measured
                if meas_m.any():
                    lead, other = self.mount_lead, 1 - self.mount_lead
                    ids = np.arange(self.n)
                    far_z = wheel_frames[ids, lead, 2]
                    rise = far_z - wheel_frames[ids, other, 2]
                    settled = (rise > 0.035) & (np.abs(far_z - self.mount_far_prev_z) < 0.10 * self.dt)
                    if self.cfg.stair_diagonal_entry:
                        x_lead = (wheel_frames[ids, lead, :2] * self.entry_forward).sum(axis=1)
                        settled &= x_lead >= self.entry_edge - 0.012
                    if self.has_stair_sensors:
                        settled &= self.sensors[ids, -1, self.touch_sensor + lead] > 1.0
                    self.mount_far_settled[meas_m] = np.where(
                        settled[meas_m], self.mount_far_settled[meas_m] + 1, 0,
                    )
                    planted = meas_m & (self.mount_far_settled >= 2)
                    self.mount_step1_h[planted] = np.clip(rise[planted], 0.05, 0.165)
                    end_of_swing = el_m + mount_dt >= tp_m + t_far_m
                    wait_limit = 0.30 if self.cfg.stair_diagonal_entry else 0.20
                    waiting = meas_m & ~planted & end_of_swing & (self.mount_far_wait < wait_limit)
                    self.mount_far_wait[waiting] += self.dt
                    self.mount_timer[waiting] += mount_dt[waiting]
                    if self.cfg.stair_diagonal_entry:
                        handoff = planted & end_of_swing if not self.cfg.stair_tripod_entry else np.zeros(self.n, dtype=bool)
                        if handoff.any():
                            start = np.flatnonzero(handoff)
                            self.mount_timer[start] = 0.0
                            was_mounting[start] = False
                            self.entry_half[start] = 1
                            self._start_entry_pair(start, wheel_frames)
                        missed = meas_m & ~planted & end_of_swing & ~waiting
                        if missed.any():
                            if self.cfg.stair_tripod_entry:
                                abort = missed & self.mount_retry
                                self.mount_timer[abort] = 0.0
                                self.climb_active[abort] = False
                                self.rear_recovery_t[abort] = REAR_RECOVERY_SECONDS
                                knees = self.q_idx.reshape(4, 3)[2:, 2]
                                self.rear_recovery_knee[abort] = np.abs(self.state[np.ix_(np.flatnonzero(abort), knees)])
                                was_mounting[abort] = False
                                missed &= ~abort
                            retry = np.flatnonzero(missed)
                            if not self.cfg.stair_tripod_entry:
                                self.mount_lead[retry] ^= 1
                            else:
                                self.mount_retry[retry] = True
                                self.mount_step1_h[retry] = 0.15
                            self.mount_next_pair[retry] = 1 - self.mount_lead[retry]
                            self.mount_timer[retry] = ms - max(0.0, tp_m - 0.16)
                            self.mount_far_wait[retry] = 0.0
                            self.mount_far_settled[retry] = 0
                self.mount_far_prev_z[was_mounting] = wheel_frames[was_mounting, self.mount_lead[was_mounting], 2]
            elif meas_m.any():
                # Blind proprioceptive Step-1 height from FK difference between grounded FBL and resting FAR.
                qh_f = q_leg[meas_m, :2, 1]
                qk_f = q_leg[meas_m, :2, 2]
                z_fk = -0.26 * np.cos(qh_f) - 0.28 * np.cos(qh_f + qk_f)
                self.mount_step1_h[meas_m] = np.clip(z_fk[:, 1] - z_fk[:, 0], 0.05, 0.165)
            self.mount_timer[was_mounting] = np.maximum(0.0, self.mount_timer[was_mounting] - mount_dt[was_mounting])
            mount_done = was_mounting & (self.mount_timer <= 0.0)
            if mount_done.any():
                md = np.flatnonzero(mount_done)
                dz_f_e, dx_f_e, dz_r_e, dx_r_e, _, _, _ = self._mount_profile(
                    np.zeros(len(md)), h1=self.mount_step1_h[md], loaded=self.mount_loaded_offsets[md],
                )
                self.mount_end_dx[md, :2] = dx_f_e
                self.mount_end_dx[md, 2:] = dx_r_e
                self.mount_end_dz[md, :2] = dz_f_e
                self.mount_end_dz[md, 2:] = dz_r_e
                self.wheel_lock_q[md] = self.state[np.ix_(md, self.wheel_q_idx)]
                self.post_mount_t[md] = 0.28 if self.cfg.stair_lock_wheels else 0.0
                self.post_mount_rar[md] = self.cfg.stair_lock_wheels and not self.cfg.stair_contact_entry
                self.phase[md] = np.where(self.mount_next_pair[md] == 1, 0.51, 0.01)
                self.was_moving[md] = True
                if self.cfg.stair_policy_front_after_first:
                    self.stair_policy_anchor[md] = self.ctrl[np.ix_(md, self.leg_ids)]
                    self.front_policy_age[md] = 0.0
                    if self.cfg.stair_policy_rear_after_first:
                        self.first_tread_rear_hip_z[md] = self._rear_hip_height(md)
                        self.stair_filtered_action[md] = 0.0
                        self.stair_hold_target[md] = self.stair_policy_anchor[md]
                        self.stair_hold_blend[md] = 0.0
                        self.stair_was_moving[md] = True
                        self.wheel_air_steps[md] = 0
                if self.cfg.stair_tripod_entry:
                    self.post_mount_t[md] = 0.0
                    if self.cfg.stair_policy_rear_after_first:
                        self.entry_half[md] = 0
                    else:
                        self.entry_half[md] = 1
                        self._start_entry_pair(md, wheel_frames)

        # Exit climbing mode ONLY while moving forward on level landing for 0.35 s (never exits when stopped mid-stair).
        climbing_post_mount = self.climb_active & (self.mount_timer <= 0.0) & (self.entry_half == 0)
        q_fr_sum = 0.5 * (q_leg[:, 0, 1] + q_leg[:, 1, 1]) + 0.5 * (q_leg[:, 2, 1] + q_leg[:, 3, 1])
        sw_f0 = (self.phase >= 0.09) & (self.phase < 0.50)
        sw_f1 = (self.phase >= 0.59) & (self.phase < 1.00)
        stance_front = np.column_stack((~sw_f0, ~sw_f1))
        re_hit = (
            stance_front & (err_h > 0.065) & (v_front < 0.50 * np.maximum(drive_vx, 0.15)[:, None])
        ).any(axis=1) & (cmd_vx > 0.08)
        still_stair = (np.abs(pitch_up) > 0.09) | (np.abs(q_fr_sum) > 0.22) | re_hit
        settle_inc = climbing_post_mount & (~still_stair) & (cmd_vx > 0.05)
        self.flat_settle_t[:] = np.where(settle_inc, self.flat_settle_t + self.dt, 0.0)
        exit_climb = climbing_post_mount & (self.flat_settle_t >= 0.35)
        if exit_climb.any():
            self.climb_active[exit_climb] = False
            self.flat_settle_t[exit_climb] = 0.0

        self.climb_blend[:] = np.where(
            self.climb_active,
            np.minimum(1.0, self.climb_blend + self.dt / 0.10),
            np.maximum(0.0, self.climb_blend - self.dt / 0.35),
        )
        self.front_policy_age[self.climb_blend <= 0.0] = -1.0
        if self.cfg.stair_tripod_entry and self.touch_sensor >= 0:
            front = wheel_frames[:, :2, :3]
            forward_x = np.einsum("nki,ni->nk", front[:, :, :2], self.entry_forward)
            touch = self.sensors[:, -1, self.touch_sensor:self.touch_sensor + 2] > 1.0
            if self.cfg.stair_policy_rear_after_first:
                # Use the same tread contact in training and on custom WebLab stairs.
                third_z = self.entry_ground + 3 * self.mount_step1_h
                third = (touch & (forward_x >= self.entry_edge[:, None] + 2 * STAIR_TREAD)
                         & (forward_x < self.entry_edge[:, None] + 3 * STAIR_TREAD)
                         & (np.abs(front[:, :, 2] - third_z[:, None]) < 0.035)
                         & (self.front_policy_age >= 0.0)[:, None])
                steps = self.front_third_contact_steps
                steps[:] = np.where(steps >= 3, 3, np.where(third, steps + 1, 0))
                steps[self.front_policy_age < 0.0] = 0
            on_tread = touch & (forward_x >= self.entry_edge[:, None]) & (front[:, :, 2] > self.entry_ground[:, None] + 0.035)
            self.stair_pitch_treads[:] = self.climb_active[:, None] & (self.stair_pitch_treads | on_tread)
            rise = np.where(on_tread, front[:, :, 2] - self.entry_ground[:, None], 0.0).max(axis=1)
            self.stair_pitch_rise[:] = np.where(self.climb_active, np.maximum(self.stair_pitch_rise, rise), 0.0)
            slope_pitch = np.arctan2(self.mount_step1_h, STAIR_TREAD)
            supported_pitch = np.arctan2(self.stair_pitch_rise, 0.50)
            pitch_goal = np.minimum(slope_pitch, supported_pitch)
            self.stair_pitch_reference += np.clip(pitch_goal - self.stair_pitch_reference,
                                                 -STAIR_PITCH_RATE * self.dt, STAIR_PITCH_RATE * self.dt)
            first_complete = self.stair_pitch_treads.all(axis=1) & (self.mount_timer <= 0.0)
            self.stair_pitch_blend[:] = np.clip(self.stair_pitch_blend + self.dt * np.where(
                first_complete, 1.0 / 0.55, -1.0 / 0.35,
            ), 0.0, 1.0)

    def _start_entry_pair(self, ids, wheel_frames):
        first = self.entry_half[ids] == 1
        if self.cfg.stair_tripod_entry:
            step = self.entry_half[ids] - 1
            target = TRIPOD_ENTRY_LEVELS[step]
            pair = TRIPOD_ENTRY_PAIR[step]
            swing = target >= 0
            self.entry_seconds[ids] = TRIPOD_ENTRY_SECONDS[step]
        else:
            pair = np.where(first, 1 - self.mount_lead[ids], self.mount_lead[ids])
            legs = STAIR_PAIRS[pair]
            swing = np.zeros((len(ids), 4), dtype=bool)
            swing[np.arange(len(ids))[:, None], legs] = True
            self.entry_seconds[ids] = ENTRY_PAIR_SECONDS
        self.entry_age[ids] = 0.0
        if self.cfg.stair_tripod_entry:
            follow_ids = ids[self.entry_half[ids] == 2]
            knees = self.q_idx.reshape(4, 3)[2:, 2]
            self.rear_entry_knee[follow_ids] = np.abs(self.state[np.ix_(follow_ids, knees)])
            self.rear_entry_hip[follow_ids] = self.state[follow_ids, self.q_idx.reshape(4, 3)[2, 1]]
        self.entry_stable[ids] = 0
        self.entry_follow_at[ids[first]] = np.inf
        self.entry_tripod_steps[ids] = 0
        self.phase[ids] = 0.5 * pair
        follow = (self.entry_half[ids] == 2) & np.isfinite(self.entry_follow_at[ids])
        self.phase[ids[follow]] += 0.09
        self.entry_seconds[ids[follow]] = 0.95
        self.mount_next_pair[ids] = pair
        self.was_moving[ids] = True
        origin = wheel_frames[ids, :, :3]
        self.entry_origin[ids] = origin
        direction = self.entry_forward[ids]
        self.entry_body_x[ids] = np.sum(self.state[ids, self.root:self.root + 2] * direction, axis=1)
        self.entry_body_z[ids] = self.state[ids, self.root + 2]
        height = self.mount_step1_h[ids, None]
        ground = self.entry_ground[ids, None]
        feet_x = np.einsum("nki,ni->nk", origin[:, :, :2], direction)
        edge = self.entry_edge[ids, None]
        if not self.cfg.stair_tripod_entry:
            level_x = np.floor((feet_x - edge + 0.015) / STAIR_TREAD) + 1
            level_z = np.rint((origin[:, :, 2] - ground) / height)
            target = np.clip(np.minimum(level_x, level_z), 0, 1).astype(int) + 1
            target[first, :2] = 2
            target[first, 2:] = 1
        goal = origin.copy()
        tread_x = edge + (target - 0.5) * STAIR_TREAD
        advance = np.where(target == 0, np.clip(edge - 0.19 - feet_x, 0.0, 0.24), np.maximum(tread_x - feet_x, 0.06))
        if self.cfg.stair_tripod_entry:
            # On the first beat after mounting, RBL catches up to the RAR
            # floor footprint while FAR steps up to the second tread.
            advance[first, 2] = np.clip(feet_x[first, 3] - feet_x[first, 2], 0.0, 0.18)
        goal[:, :, :2] += (advance * swing)[:, :, None] * direction[:, None, :]
        goal[:, :, 2] = np.where(swing, ground + target * height, origin[:, :, 2])
        if self.cfg.stair_tripod_entry:
            goal[first, 3, 2] = ground[first, 0]
            second = self.entry_half[ids] == 2
            goal[second, 2, 2] = ground[second, 0] - 0.004
        self.entry_goal[ids] = goal
        self.entry_swing[ids] = swing
        self.entry_target_level[ids] = np.where(swing, target, 0)

    def _update_entry_pairs(self, wheel_frames):
        active = self.climb_active & (self.entry_half > 0) & (self.command[:, 0] > 0.03)
        ids = np.flatnonzero(active)
        if not len(ids):
            return
        self.entry_age[ids] += self.dt
        u = self.entry_age[ids] / self.entry_seconds[ids]
        phase = self.entry_half[ids]
        follow_at = self.entry_follow_at[ids]
        first_pair = phase == 1
        fast_follow = (phase == 2) & np.isfinite(follow_at)
        transfer = np.where(fast_follow, 0.0, ENTRY_TRANSFER_FRACTION)
        swing_u = np.clip((u - transfer) / (1.0 - transfer), 0.0, 0.999)
        swing_phase = np.where(u < transfer, 0.089 * u / ENTRY_TRANSFER_FRACTION, 0.09 + 0.41 * swing_u)
        self.phase[ids] = 0.5 * self.mount_next_pair[ids] + swing_phase
        feet = wheel_frames[ids, :, :3]
        x = np.einsum("nki,ni->nk", feet[:, :, :2], self.entry_forward[ids])
        if self.cfg.stair_tripod_entry:
            floor_contact = np.abs(feet[:, 2:, 2] - self.entry_ground[ids, None]) < 0.025
            if self.touch_sensor >= 0:
                floor_contact &= self.sensors[ids, -1, self.touch_sensor + 2:self.touch_sensor + 4] > 1.0
            # Track the right rear's supported footprint during the low catch-up,
            # then hold the left rear target as it comes back down.
            update_floor_goal = first_pair & (swing_u <= 0.75 * TRIPOD_FLOOR_STEP_FRACTION) & floor_contact[:, 1]
            pick = ids[update_floor_goal]
            origin = self.entry_origin[pick, 2, :2]
            direction = self.entry_forward[pick]
            distance = np.sum((wheel_frames[pick, 3, :2] - origin) * direction, axis=1)
            self.entry_goal[pick, 2, :2] = origin + np.clip(distance + 0.02, 0.0, 0.24)[:, None] * direction
            rear_aligned = floor_contact.all(axis=1) & (np.abs(x[:, 2] - x[:, 3]) <= TRIPOD_REAR_ALIGN_TOLERANCE)
        level = self.entry_target_level[ids]
        goal_x = np.einsum("nki,ni->nk", self.entry_goal[ids, :, :2], self.entry_forward[ids])
        min_x = np.where(level > 0, self.entry_edge[ids, None] + (level - 1) * STAIR_TREAD - 0.015, goal_x - 0.14)
        landed = ((x > min_x)
                  & (np.abs(feet[:, :, 2] - self.entry_goal[ids, :, 2]) < 0.030))
        tripod = np.tile((2, 0, 1, 1), (len(ids), 1))
        tripod_z = self.entry_ground[ids, None] + tripod * self.mount_step1_h[ids, None]
        support = ((x > self.entry_edge[ids, None] + (tripod - 1) * STAIR_TREAD - 0.015)
                   & (np.abs(feet[:, :, 2] - tripod_z) < 0.030))
        right_in_air = feet[:, 1, 2] > self.entry_origin[ids, 1, 2] + 0.012
        if self.has_stair_sensors:
            touch = self.sensors[ids, -1, self.touch_sensor:self.touch_sensor + 4] > 1.0
            landed &= touch
            support &= touch
            right_in_air &= ~touch[:, 1]
        elif self.touch_sensor >= 0:
            # Keep the existing first-step preview. For the following diagonal,
            # require contact on the target tread before lifting its support pair.
            touch = self.sensors[ids, -1, self.touch_sensor:self.touch_sensor + 4] > 1.0
            landed[~first_pair] &= (touch & (x >= min_x + 0.015))[~first_pair]
            support &= touch
            right_in_air &= ~touch[:, 1]
        pair_down = (landed | ~self.entry_swing[ids]).all(axis=1) & (u >= 0.90)
        if self.cfg.stair_tripod_entry:
            if not self.has_stair_sensors:
                # Custom preview stairs use the same pose-based landing fallback.
                edge = self.entry_edge[ids]
                left_first_x = (x[:, 0] >= edge - 0.015) & (x[:, 0] < edge + STAIR_TREAD)
                left_first_z = self.entry_ground[ids] + self.mount_step1_h[ids]
                first_treads = landed[:, 1] & left_first_x & (np.abs(feet[:, 0, 2] - left_first_z) < 0.035)
                pair_down[first_pair] = first_treads[first_pair] & rear_aligned[first_pair]
            overlap = (phase == 3) & right_in_air & (support | (tripod == 0)).all(axis=1)
            self.entry_tripod_steps[ids] = np.where(overlap, self.entry_tripod_steps[ids] + 1, 0)
            self.entry_tripod_done[ids] |= self.entry_tripod_steps[ids] >= 2
            pair_down &= (phase != 3) | self.entry_tripod_done[ids]
        self.entry_stable[ids] = np.where(pair_down, self.entry_stable[ids] + 1, 0)
        # If a wheel misses, the next pair starts from measured wheel positions.
        settled = self.entry_stable[ids] >= 3
        landing_wait = np.full(len(ids), 0.24)
        if self.cfg.stair_tripod_entry and not self.has_stair_sensors and self.touch_sensor >= 0:
            rear_near_tread = (x[:, 3] >= min_x[:, 3] - 0.12) & (np.abs(feet[:, 3, 2] - self.entry_goal[ids, 3, 2]) < 0.06)
            landing_wait[(phase == 2) & landed[:, 0] & rear_near_tread] += 0.24
        done = settled | (self.entry_age[ids] >= self.entry_seconds[ids] + landing_wait)
        if self.cfg.stair_tripod_entry:
            # The overlapping diagonal swing needs the opposite front/rear
            # pair to have planted before it lifts, leaving only RBL to catch up.
            if self.has_stair_sensors:
                ready = (first_pair & rear_aligned & landed[:, 1] & (self.landed_level[ids, 1] >= 2)
                         & (self.landed_level[ids, 0] >= 1))
            else:
                ready = first_pair & settled
            schedule = ready & ~np.isfinite(follow_at)
            follow_at[schedule] = self.entry_age[ids[schedule]] + SECOND_STEP_FOLLOW_DELAY
            self.entry_follow_at[ids[schedule]] = follow_at[schedule]
            scheduled = first_pair & np.isfinite(follow_at)
            done[scheduled] = (self.entry_age[ids[scheduled]] >= follow_at[scheduled] - 1e-9)
            next_step = done & (first_pair | ((phase == 2) & settled))
        else:
            next_step = done & (phase == 1)
        advance = ids[next_step]
        finish = ids[done & ~next_step]
        if len(advance):
            self.entry_half[advance] += 1
            self._start_entry_pair(advance, wheel_frames)
        if len(finish):
            self.entry_half[finish] = 0
            self.entry_swing[finish] = False
            self.mount_next_pair[finish] ^= 1
            self.phase[finish] = 0.5 * self.mount_next_pair[finish] + 0.01
            self.wheel_lock_q[finish] = self.state[np.ix_(finish, self.wheel_q_idx)]
            root_pose = self.state[finish, self.root:self.root + 7]
            body_feet = np.einsum("nki,nij->nkj", wheel_frames[finish, :, :3] - root_pose[:, None, :3],
                                  quat_to_R(root_pose[:, 3:]))
            offset = body_feet - self.home_foot_body
            self.mount_end_dx[finish] = offset[:, :, 0]
            self.mount_end_dz[finish] = offset[:, :, 2]
            self.post_mount_t[finish] = 0.28

    def _entry_pair_offsets(self, ids):
        def smooth(x):
            x = np.clip(x, 0.0, 1.0)
            return x**3 * (10.0 + x * (-15.0 + 6.0 * x))

        elapsed = self.entry_age[ids] / self.entry_seconds[ids]
        u = (elapsed - ENTRY_TRANSFER_FRACTION) / (1 - ENTRY_TRANSFER_FRACTION)
        fast_follow = (self.entry_half[ids] == 2) & np.isfinite(self.entry_follow_at[ids])
        u[fast_follow] = elapsed[fast_follow]
        start, end = self.entry_origin[ids], self.entry_goal[ids]
        swing = self.entry_swing[ids]
        progress = np.repeat(u[:, None], 4, axis=1)
        # The pair starts together. The rear wheel unloads gradually while
        # the front wheel clears the riser, then finishes its shorter step.
        rear = u[fast_follow]
        progress[fast_follow, 3] = 0.18 * rear + 0.82 * np.maximum(0.0, (rear - 0.28) / 0.72)
        if self.cfg.stair_tripod_entry:
            floor_step = self.entry_half[ids] == 1
            progress[floor_step, 2] /= TRIPOD_FLOOR_STEP_FRACTION
            overlap = self.entry_half[ids] == 3
            progress[overlap, 2] /= TRIPOD_RBL_SWING_FRACTION
            wait_for_rear = overlap & ~self.entry_tripod_done[ids]
            progress[wait_for_rear, 1] = np.minimum(progress[wait_for_rear, 1], 0.63)
        reach = smooth((progress - 0.20) / 0.62)[:, :, None]
        reach[fast_follow, 0, 0] = smooth((u[fast_follow] - 0.30) / 0.48)
        root_pose = self.state[ids, self.root:self.root + 7]
        direction = self.entry_forward[ids]
        body_x = np.sum(root_pose[:, :2] * direction, axis=1)
        current_reach = np.einsum("nki,ni->nk", end[:, :, :2], direction) - body_x[:, None]
        # Cap the forward reach from the live torso. This lets a leg settle
        # short of the intended tread if the body did not transfer far enough.
        excess = np.maximum(0.0, current_reach - np.array([0.51, 0.51, 0.18, 0.18])) * swing
        reachable = end.copy()
        reachable[:, :, :2] -= excess[:, :, None] * direction[:, None, :]
        feet = start + reach * (reachable - start)
        clearance = np.where(self.entry_target_level[ids] == 0, 0.018, 0.037)
        clearance[fast_follow, 0] = 0.057
        peak = np.maximum(start[:, :, 2], end[:, :, 2]) + clearance * swing
        if self.cfg.stair_tripod_entry:
            peak[floor_step, 2] = np.maximum(start[floor_step, 2, 2],
                                               end[floor_step, 2, 2] + TRIPOD_FLOOR_STEP_CLEARANCE)
        rise = smooth(progress / 0.39)
        lower = smooth((progress - 0.70) / 0.30)
        rise[fast_follow, 0] = smooth(u[fast_follow] / 0.30)
        lower[fast_follow, 0] = smooth((u[fast_follow] - 0.79) / 0.21)
        feet[:, :, 2] = start[:, :, 2] + rise * (peak - start[:, :, 2]) + lower * (end[:, :, 2] - peak)
        if self.cfg.stair_tripod_entry:
            settle_right_rear = smooth(elapsed[floor_step] / ENTRY_TRANSFER_FRACTION)
            feet[floor_step, 3, 2] = start[floor_step, 3, 2] + settle_right_rear * (end[floor_step, 3, 2] - start[floor_step, 3, 2])
            feet[floor_step, 2, 2] -= 0.006 * smooth((progress[floor_step, 2] - 0.9) / 0.1)
            support_left_rear = self.entry_half[ids] == 2
            settle_left_rear = smooth(elapsed[support_left_rear] / 0.28)
            feet[support_left_rear, 2, 2] = (start[support_left_rear, 2, 2]
                                            + settle_left_rear * (end[support_left_rear, 2, 2] - start[support_left_rear, 2, 2]))
        transfer = smooth(elapsed / 0.68)
        stride = np.where(self.entry_half[ids] == 3, 0.09, 0.18) if self.cfg.stair_tripod_entry else 0.21
        stride = np.where(fast_follow, 0.26, stride)
        lead_x = self.entry_body_x[ids] + stride * transfer
        advance = np.clip(lead_x - body_x, -0.025, 0.095)
        body_goal = root_pose[:, :3].copy()
        body_goal[:, :2] += direction * advance[:, None]
        body_lift = np.clip(self.entry_body_z[ids] + 0.04 * transfer - body_goal[:, 2], -0.02, 0.06)
        if self.cfg.stair_tripod_entry:
            body_lift[self.entry_half[ids] == 3] = 0.0
        body_goal[:, 2] += body_lift
        body_feet = np.einsum("nki,nij->nkj", feet - body_goal[:, None, :], quat_to_R(root_pose[:, 3:]))
        return body_feet - self.home_foot_body

    def stair_landing_reward(self, wx, wy, wz_bot, touch):
        """Per-leg 3-step-touch tread bonus plus diagonal-pair next-step completion reward."""
        if not self.has_stair_sensors:
            return np.zeros(self.n), 0, 0, np.zeros(self.n, dtype=bool)
        hs = np.array([self.stair_stages[i][0] for i in self.env_stage])[:, None]
        ns = np.array([self.stair_stages[i][1] for i in self.env_stage])[:, None]
        level = np.clip(np.floor((wx - STAIR_X0) / STAIR_TREAD).astype(int) + 1, 0, ns)
        valid = ((~self.is_flat[:, None]) & touch & (level > 0) & (np.abs(wy) < STAIR_HALF_WIDTH)
                 & (np.abs(wz_bot - level * hs) < 0.040))
        level = np.where(valid, level, 0)
        self.landing_steps[:] = np.where(level > 0, np.where(level == self.landing_cand, self.landing_steps + 1, 1), 0)
        self.landing_cand[:] = level
        new = (level > self.landed_level) & (self.landing_steps >= 3)
        front = new[:, :2]
        self.landed_level[:, :2] = np.where(front, level[:, :2], self.landed_level[:, :2])
        rear = new[:, 2:] & (level[:, 2:] <= self.landed_level[:, :2].max(axis=1, keepdims=True))
        self.landed_level[:, 2:] = np.where(rear, level[:, 2:], self.landed_level[:, 2:])
        leg_new = np.column_stack((front, rear))
        # Reset incoming pair progress on swing entry so missed legs don't block the opposing pair next half-cycle.
        post_mount = self.climb_active & (self.mount_timer <= 0.0)
        sw0 = post_mount & (self.phase >= 0.09) & (self.phase < 0.50)
        sw1 = post_mount & (self.phase >= 0.59) & (self.phase < 1.00)
        ent0 = sw0 & ~self.prev_pair_sw[:, 0]
        ent1 = sw1 & ~self.prev_pair_sw[:, 1]
        if ent0.any():
            self.half_step_hit[ent0, 0] = False
            self.half_step_hit[ent0, 3] = False
        if ent1.any():
            self.half_step_hit[ent1, 1] = False
            self.half_step_hit[ent1, 2] = False
        self.prev_pair_sw[:, 0] = sw0
        self.prev_pair_sw[:, 1] = sw1
        self.half_step_hit |= leg_new
        p0_done = self.half_step_hit[:, 0] & self.half_step_hit[:, 3] & (leg_new[:, 0] | leg_new[:, 3])
        p1_done = self.half_step_hit[:, 1] & self.half_step_hit[:, 2] & (leg_new[:, 1] | leg_new[:, 2])
        if p0_done.any():
            self.half_step_hit[p0_done, 0] = False
            self.half_step_hit[p0_done, 3] = False
        if p1_done.any():
            self.half_step_hit[p1_done, 1] = False
            self.half_step_hit[p1_done, 2] = False
        diag_bonus = 1.2 * (p0_done.astype(float) + p1_done.astype(float))
        if self.cfg.stair_diagonal_entry:
            entry_landing = leg_new & (self.entry_half > 0)[:, None] & (level == self.entry_target_level)
            diag_bonus += 2.0 * entry_landing.sum(axis=1)
        follow_pair = (p0_done & (self.entry_half == 2) & (self.landed_level[:, 1] >= 2)
                       & (self.landed_level[:, 0] == 2) & (self.landed_level[:, 3] == 1))
        diag_bonus += self.cfg.stair_follow_bonus * follow_pair
        return (1.5 * front.sum(axis=1) + 1.5 * rear.sum(axis=1) + diag_bonus,
                int(front.sum()), int(rear.sum()), follow_pair)

    def stair_top_success(self, wx, wy, wz_bot, touch, fall):
        if not self.has_stair_sensors:
            return np.zeros(self.n, dtype=bool)
        ns = np.array([self.stair_stages[i][1] for i in self.env_stage])
        hs = np.array([self.stair_stages[i][0] for i in self.env_stage])
        edge = STAIR_X0 + (ns - 1) * STAIR_TREAD
        far_edge = edge + STAIR_TREAD + self.cfg.stair_top
        on_top = ((~self.is_flat)
                  & (wx > edge[:, None] + 0.06).all(1)
                  & (wx < far_edge[:, None] - 0.04).all(1)
                  & (wz_bot > (ns * hs - 0.05)[:, None]).all(1)
                  & (np.abs(wy) < STAIR_HALF_WIDTH).all(1)
                  & (self.state[:, self.root] > edge + 0.10)
                  & ~fall)
        top_contact = touch & (np.abs(wz_bot - (ns * hs)[:, None]) < 0.045)
        self.top_touched[:] = np.where(on_top[:, None], self.top_touched | top_contact, False)
        self.top_steps[:] = np.where(on_top, self.top_steps + 1, 0)
        return (self.top_steps >= self.cfg.stair_top_steps) & self.top_touched.all(axis=1)

    def reset(self, ids):
        ids = np.atleast_1d(ids)
        if len(ids) == 0:
            return
        self.state[ids] = self.home_state
        if self.has_stair_sensors:
            stair_mask = ~self.is_flat[ids]
            if stair_mask.any():
                s_ids = ids[stair_mask]
                ns_n = len(s_ids)
                if self.training and self.cfg.stair_sample_stages:
                    stages = self.rng.choice(self.cfg.stair_sample_stages, size=ns_n)
                elif self.cfg.stair_all_stages:
                    p_st = np.array([0.05, 0.05, 0.08, 0.08, 0.14, 0.18, 0.20, 0.22])
                    stages = self.rng.choice(len(self.stair_stages), size=ns_n, p=p_st)
                else:
                    stages = np.full(ns_n, self.stage, dtype=int)
                    if self.stage > 0 and self.cfg.stair_mix_prev > 0 and self.training:
                        mix = self.rng.random(ns_n) < self.cfg.stair_mix_prev
                        stages[mix] = self.rng.integers(0, self.stage, int(mix.sum()))
                self.env_stage[s_ids] = stages
                if self.training:
                    self.state[s_ids, self.root] += self.rng.uniform(-0.35, 0.15, ns_n)
                    if not self.cfg.stair_tripod_entry:
                        self.state[s_ids, self.root + 1] += self.rng.uniform(-0.12, 0.12, ns_n)
                        is_angled = self.rng.random(ns_n) < 0.45
                        yaw = np.where(
                            is_angled,
                            self.rng.choice([-1.0, 1.0], ns_n) * self.rng.uniform(0.08, 0.26, ns_n),
                            self.rng.uniform(-0.04, 0.04, ns_n),
                        )
                        self.state[s_ids, self.root + 3] = np.cos(0.5 * yaw)
                        self.state[s_ids, self.root + 4] = 0.0
                        self.state[s_ids, self.root + 5] = 0.0
                        self.state[s_ids, self.root + 6] = np.sin(0.5 * yaw)
            for i in ids:
                self.models[i] = copy.copy(self.flat_model if self.is_flat[i] else self.stage_models[self.env_stage[i]])
        self.age[ids] = 0
        self.command_age[ids] = 0
        self.action[ids] = 0
        self.tap_remaining[ids] = self.tap_side[ids] = self.previous_yaw[ids] = self.lateral[ids] = 0
        self.tap_heading_error[ids] = 0
        self.drive_vx[ids] = 0
        self.heading_target[ids] = 0
        self.turn_anchor_xy[ids] = self.state[ids, self.root:self.root + 2]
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
        self.climb_active[ids] = False
        self.climb_blend[ids] = 0.0
        self.stair_pitch_treads[ids] = False
        self.stair_pitch_rise[ids] = 0.0
        self.stair_pitch_reference[ids] = 0.0
        self.stair_pitch_blend[ids] = 0.0
        self.front_policy_age[ids] = -1.0
        self.stair_filtered_action[ids] = 0.0
        self.stair_hold_target[ids] = self.home_leg_q
        self.stair_hold_blend[ids] = 0.0
        self.stair_was_moving[ids] = True
        self.wheel_air_steps[ids] = 0
        self.front_third_contact_steps[ids] = 0
        self.mount_timer[ids] = 0.0
        self.post_mount_t[ids] = 0.0
        self.mount_end_dx[ids] = 0.0
        self.mount_end_dz[ids] = 0.0
        self.mount_step1_h[ids] = 0.11
        self.mount_loaded_offsets[ids] = 0.0
        self.mount_impact_dz[ids] = 0.0
        self.mount_far_wait[ids] = 0.0
        self.mount_far_settled[ids] = 0
        self.mount_far_prev_z[ids] = 0.0
        self.mount_retry[ids] = False
        self.mount_lead[ids] = 1
        self.entry_half[ids] = 0
        self.entry_follow_at[ids] = np.inf
        self.rear_recovery_t[ids] = 0.0
        self.entry_age[ids] = 0.0
        self.entry_target_level[ids] = 0
        self.entry_swing[ids] = False
        self.entry_tripod_done[ids] = False
        self.entry_tripod_steps[ids] = 0
        self.post_mount_rar[ids] = False
        self.wheel_lock_q[ids] = self.state[np.ix_(ids, self.wheel_q_idx)]
        self.mount_next_pair[ids] = 1
        self.pend_legs[ids] = False
        self.pend_age[ids] = 0
        self.decel_cd[ids] = 0.0
        self.flat_settle_t[ids] = 0.0
        self.prev_leg_ctrl[ids] = self.home_leg_q
        self.landed_level[ids] = 0
        self.landing_cand[ids] = 0
        self.landing_steps[ids] = 0
        self.half_step_hit[ids] = False
        self.prev_pair_sw[ids] = False
        self.swing_start_h[ids] = 0.0
        self.prev_stair_sw[ids] = False
        self.top_steps[ids] = 0
        self.top_touched[ids] = False
        self.last_push_xy[ids] = 0.0
        self._hist_dirty[ids] = True
        if self.diagonal is not None:
            self.reset_gait(ids)
        if self.has_stair_sensors:
            # Straight stair approach targets stair axis (+x = 0.0 rad), flat tracks initial heading.
            flat_ids = ids[self.is_flat[ids]]
            if len(flat_ids):
                self.heading_target[flat_ids] = self.measured_yaw()[flat_ids]
            stair_ids = ids[~self.is_flat[ids]]
            if len(stair_ids):
                self.heading_target[stair_ids] = 0.0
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

    def _effective_command(self):
        eff = self.command.copy()
        if self.cfg.stairs and self.climb_active.any():
            eff[self.climb_active, 0] = np.clip(eff[self.climb_active, 0], -0.60, self.cfg.stair_max_vx)
        return eff

    def _sync_free_phase(self):
        vx, vy, wz = self._effective_command().T
        if self.cfg.twist_turn:
            turning_cmd = (np.abs(wz) > .03) & (np.abs(vy) < .03)
            limit = np.radians(self.cfg.twist_limit_deg)
            keep_step = self.turn_stepping & turning_cmd & (self.turn_step_dir * wz > 0)
            enter_step = turning_cmd & (self.yaw_twist * wz >= -1e-6) & (np.abs(self.yaw_twist) >= limit - 1e-4)
            self.turn_stepping[:] = keep_step | enter_step
            self.turn_step_dir[:] = np.where(self.turn_stepping, np.sign(wz), 0.0)
            flat_moving = (np.abs(vy) > .03) | self.turn_stepping
        elif self.cfg.omni_brake:
            # Diagonal leg stepping is for lateral / in-place & very-low-speed turns; rolling turns stay planted on 4 wheels.
            flat_moving = (np.abs(vy) > .03) | ((np.abs(wz) > .03) & (np.abs(vx) < .20))
        else:
            flat_moving = (np.abs(vx) > .03) | (np.abs(vy) > .03) | (np.abs(wz) > .03)
        if self.cfg.stairs:
            mounting = self.climb_active & (self.mount_timer > 0.0)
            climb_diag = self.climb_active & (self.mount_timer <= 0.0)
            climb_moving = (np.abs(vx) > .03) | (np.abs(vy) > .03) | (np.abs(wz) > .03)
            moving = np.where(mounting, False, np.where(climb_diag, climb_moving, flat_moving))
        else:
            moving = flat_moving
        onset = moving & ~self.was_moving
        if onset.any():
            lat_dom = np.abs(vy[onset]) >= np.abs(wz[onset]) * .25
            # Left lateral (vy > 0) -> FAR+RBL (0.59) first; left turn (wz > 0) -> FBL+RAR (0.09) first.
            first_pair1 = np.where(lat_dom, vy[onset] > 0, wz[onset] < 0)
            if self.cfg.stairs:
                on_stair = self.climb_active[onset]
                q_leg = self.state[:, self.q_idx].reshape(self.n, 4, 3)
                fbl_back = q_leg[onset, 0, 1] > q_leg[onset, 1, 1] + 0.04
                far_back = q_leg[onset, 1, 1] > q_leg[onset, 0, 1] + 0.04
                stair_p1 = np.where(far_back, True, np.where(fbl_back, False, self.mount_next_pair[onset] == 1))
                first_pair1 = np.where(on_stair, stair_p1, first_pair1)
            self.phase[onset] = np.where(first_pair1, .59, .09)
        self.phase[~moving] = 0.0
        self.was_moving[:] = moving
        return moving

    def _free_gait_cue(self):
        if self.cfg.twist_turn:
            flat_moving = (np.abs(self.command[:, 1]) > .03) | self.turn_stepping
        elif self.cfg.omni_brake:
            flat_moving = (np.abs(self.command[:, 1]) > .03) | (
                (np.abs(self.command[:, 2]) > .03) & (np.abs(self.command[:, 0]) < .20)
            )
        else:
            flat_moving = (
                (np.abs(self.command[:, 0]) > .03)
                | (np.abs(self.command[:, 1]) > .03)
                | (np.abs(self.command[:, 2]) > .03)
            )
        if self.cfg.stairs:
            mounting = self.climb_active & (self.mount_timer > 0.0)
            climb_diag = self.climb_active & (self.mount_timer <= 0.0)
            climb_moving = (
                (np.abs(self.command[:, 0]) > .03)
                | (np.abs(self.command[:, 1]) > .03)
                | (np.abs(self.command[:, 2]) > .03)
            )
            moving = np.where(mounting, False, np.where(climb_diag, climb_moving, flat_moving))
        else:
            moving = flat_moving
        phase = self.phase
        sw0 = (phase >= .09) & (phase < .50) & moving
        sw1 = (phase >= .59) & (phase < 1.00) & moving
        u0 = np.clip((phase - .09) / .41, 0., 1.)
        u1 = np.clip((phase - .59) / .41, 0., 1.)
        s0 = 16 * u0**2 * (1 - u0)**2 * sw0
        s1 = 16 * u1**2 * (1 - u1)**2 * sw1
        swing = np.stack((sw0, sw1, sw1, sw0), axis=1)
        shape = np.stack((s0, s1, s1, s0), axis=1)
        if self.cfg.stair_tripod_entry:
            entry = self.entry_half > 0
            swing[entry] &= self.entry_swing[entry]
            rear_plant = ENTRY_TRANSFER_FRACTION + (1.0 - ENTRY_TRANSFER_FRACTION) * TRIPOD_RBL_SWING_FRACTION
            early_rear_down = (self.entry_half == 3) & (self.entry_age >= self.entry_seconds * rear_plant)
            floor_plant = ENTRY_TRANSFER_FRACTION + (1.0 - ENTRY_TRANSFER_FRACTION) * TRIPOD_FLOOR_STEP_FRACTION
            early_rear_down |= (self.entry_half == 1) & (self.entry_age >= self.entry_seconds * floor_plant)
            swing[early_rear_down, 2] = False
            shape[entry] *= self.entry_swing[entry]
            shape[early_rear_down, 2] = 0.0
        return moving, swing, shape

    def _stair_swing_profile(self, swing, moving):
        """Swing matching 0006..0011: lift vertically (0006), peak low over riser (0007), clear tread (0008), forward (0009), plant (0010-0011)."""
        phase = self.phase
        u0 = np.clip((phase - 0.09) / 0.41, 0.0, 1.0)
        u1 = np.clip((phase - 0.59) / 0.41, 0.0, 1.0)
        u = np.stack((u0, u1, u1, u0), axis=1)
        shape_z = np.where(
            u < 0.24,
            np.sin(0.5 * np.pi * np.clip(u / 0.24, 0.0, 1.0)) ** 0.85,
            np.where(
                u < 0.44,
                1.0,
                np.where(
                    u < 0.64,
                    1.0 - 0.18 * ((u - 0.44) / 0.20),
                    np.where(
                        u < 0.82,
                        0.82 - 0.47 * ((u - 0.64) / 0.18),
                        0.35 * np.cos(0.5 * np.pi * np.clip((u - 0.82) / 0.18, 0.0, 1.0)),
                    ),
                ),
            ),
        ) * swing * moving[:, None]
        prog_sw = np.where(
            u < 0.24,
            -1.0 + 0.20 * (u / 0.24),
            np.where(
                u < 0.44,
                -0.80 + 0.70 * ((u - 0.24) / 0.20),
                np.where(
                    u < 0.64,
                    -0.10 + 0.65 * ((u - 0.44) / 0.20),
                    np.where(
                        u < 0.82,
                        0.55 + 0.33 * ((u - 0.64) / 0.18),
                        0.88 + 0.12 * ((u - 0.82) / 0.18),
                    ),
                ),
            ),
        )
        return shape_z, prog_sw

    def reset_gait(self, ids):
        if self.diagonal is not None:
            self.diagonal.reset(ids, self.state[ids, self.root:self.root + 2], self.measured_yaw()[ids])
        if self.cfg.free_gait:
            self.heading_target[ids] = 0.0 if (self.has_stair_sensors and not self.is_flat[ids].all()) else self.measured_yaw()[ids]
            if self.has_stair_sensors:
                flat_m = self.is_flat[ids]
                self.heading_target[ids[flat_m]] = self.measured_yaw()[ids[flat_m]]
                self.heading_target[ids[~flat_m]] = 0.0
            self.turn_anchor_xy[ids] = self.state[ids, self.root:self.root + 2]
            self.was_in_place_turn[ids] = False
            self.was_moving[ids] = False
            self.turn_stepping[ids] = False
            self.turn_step_dir[ids] = 0.0
            self.step_blend[ids] = 0.0

    def _mount_splits(self):
        ms = max(self.cfg.stair_mount_s, 1e-4)
        if self.cfg.stair_tripod_entry:
            prep = 0.40 * ms
            lead = min(TRIPOD_LEAD_SWING_SECONDS, 0.40 * ms)
            return prep, lead, ms - prep - lead
        if self.cfg.stair_contact_entry:
            prep = 0.40 * ms
            swing = 0.30 * ms
            return prep, swing, swing
        tp = min(0.20, 0.25 * ms)
        rem_l = max(ms - tp, 2e-4)
        t_far = 0.45 * rem_l
        t_fbl = 0.55 * rem_l
        return tp, t_far, t_fbl

    def _mount_profile(self, t_rem, h1=None, loaded=None, lead=None):
        """3-stage Step-1 mount matching 0001..0005:
        1) low crouch + torso glide fwd (vertical front shins, rear rolls compact),
        2) FAR ONLY lifts & plants onto Step 1 while FBL+RBL+RAR hold tripod + measure h1,
        3) FBL follows onto Step 1 while torso glides forward onto Step 1 (0005)."""
        ms = max(self.cfg.stair_mount_s, 1e-4)
        tp, t_far, t_fbl = self._mount_splits()
        rem_l = t_far + t_fbl
        el = np.clip(ms - t_rem, 0.0, ms)
        in_prep = el < tp
        in_far = (el >= tp) & (el < tp + t_far)
        in_fbl = el >= tp + t_far
        u_p = np.clip(el / max(tp, 1e-4), 0.0, 1.0)
        s_p = u_p * u_p * (3.0 - 2.0 * u_p)
        u_far = np.clip((el - tp) / max(t_far, 1e-4), 0.0, 1.0)
        u_fbl = np.clip((el - tp - t_far) / max(t_fbl, 1e-4), 0.0, 1.0)

        if self.cfg.stair_contact_entry:
            def ease(u):
                u = np.clip(u, 0.0, 1.0)
                return u**3 * (10.0 + u * (-15.0 + 6.0 * u))

            if self.cfg.stair_diagonal_entry and not self.cfg.stair_tripod_entry:
                left = np.zeros(len(el), dtype=bool) if lead is None else lead == 0
                u = np.column_stack((u_far * left, u_far * ~left))
                u_fbl = np.zeros_like(u_fbl)
            else:
                u = np.column_stack((u_fbl, u_far))
            rise = ease(u / 0.34)
            plant = ease((u - 0.65) / 0.35)
            reach = ease((u - 0.24) / 0.52)
            lift = rise - plant
            h = np.full(len(el), 0.11) if h1 is None else h1
            floor_high = np.column_stack((h, 0.11 + ease(u_fbl / 0.45) * (h - 0.11)))
            offsets = np.zeros((len(el), 4, 2)) if loaded is None else loaded
            dx = offsets[:, :, 0].copy()
            dz = offsets[:, :, 1].copy()
            dx[:, :2] += 0.155 * reach - (0.040 * ease(u_fbl))[:, None]
            peak = max(self.cfg.stair_lift_m, 0.18)
            if self.cfg.stair_tripod_entry:
                early = ease((el - tp - TRIPOD_FOLLOW_PREP_SECONDS) / max(t_far - TRIPOD_FOLLOW_PREP_SECONDS, 1e-4))
                taper = early * (1 - ease(u_fbl / 0.30))
                dx[:, (0, 3)] -= 0.009 * taper[:, None]
                rear_move = ease((u_fbl - 0.20) / 0.70)
                dx[:, 3] += 0.11 * rear_move
                dz[:, 3] += TRIPOD_FLOOR_STEP_CLEARANCE * (ease((u_fbl - 0.15) / 0.25) - ease((u_fbl - 0.67) / 0.30))
                peaks = np.column_stack((np.full(len(el), peak), np.maximum(0.137, h + 0.031)))
            else:
                peaks = peak
            dz[:, :2] += peaks * rise + (floor_high - peaks) * plant
            dx[:, 2:] -= (0.036 * ease(u_fbl))[:, None]
            cue = np.column_stack((lift, np.zeros_like(lift)))
            return dz[:, :2], dx[:, :2], dz[:, 2:], dx[:, 2:], cue, ~in_prep, (el - tp).clip(0, rem_l) / rem_l

        def _leg_traj(u):
            s_z = np.where(
                u < 0.30,
                np.sin(0.5 * np.pi * np.clip(u / 0.30, 0.0, 1.0)),
                np.where(u < 0.72, 1.0, np.cos(0.5 * np.pi * np.clip((u - 0.72) / 0.28, 0.0, 1.0))),
            )
            w_x = np.clip((u - 0.20) / 0.55, 0.0, 1.0)
            s_x = w_x * w_x * (3.0 - 2.0 * w_x)
            return s_z, s_x

        sz_far, sx_far = _leg_traj(u_far)
        sz_fbl, sx_fbl = _leg_traj(u_fbl)
        cf = getattr(self.cfg, "stair_crouch_f", 0.115)
        cr = getattr(self.cfg, "stair_crouch_r", 0.145)
        dxf = getattr(self.cfg, "stair_dx_f", -0.175)
        dxr = getattr(self.cfg, "stair_dx_r", -0.075)
        dx_prep_f, dx_prep_r = -0.215, 0.015
        dx_far_hold = -0.175
        dx_step1_far = -0.055
        dx_step1_fbl = dxf + 0.0725
        h1_arr = np.full(len(el), 0.130) if h1 is None else np.asarray(h1, dtype=np.float64)
        dz_clear_far = cf + max(self.cfg.stair_lift_m + 0.050, 0.225)
        dz_clear_fbl = cf + np.maximum(self.cfg.stair_lift_m + 0.050, h1_arr + 0.075)
        land_far_nom = 0.130
        h1_eff = land_far_nom + np.clip(u_fbl / 0.30, 0.0, 1.0) * (h1_arr - 0.008 - land_far_nom)
        gl = np.clip(u_fbl / 0.80, 0.0, 1.0)
        gl = gl * gl * (3.0 - 2.0 * gl)
        tail_fbl = np.clip((u_fbl - 0.75) / 0.25, 0.0, 1.0)
        tail_ease = 0.025 * (tail_fbl * tail_fbl * (3.0 - 2.0 * tail_fbl))

        dz_s1_far = cf + land_far_nom * np.clip((u_far - 0.68) / 0.32, 0.0, 1.0)
        dz_far_sw = dz_s1_far + (dz_clear_far - dz_s1_far) * sz_far
        dz_far = np.where(in_prep, cf * s_p, np.where(in_far, dz_far_sw, cf + h1_eff - tail_ease))
        dx_far = np.where(
            in_prep,
            dx_prep_f * s_p,
            np.where(in_far, dx_prep_f + (dx_step1_far - dx_prep_f) * sx_far, dx_step1_far + (-0.145 - dx_step1_far) * gl),
        )

        dz_fbl_base = cf + (h1_arr - 0.008) * np.clip((u_fbl - 0.68) / 0.32, 0.0, 1.0) - tail_ease
        dz_fbl_sw = dz_fbl_base + (dz_clear_fbl - dz_fbl_base) * sz_fbl
        dz_fbl = np.where(in_fbl, dz_fbl_sw, cf * np.where(in_prep, s_p, 1.0))
        dx_fbl_prep_end = dx_prep_f + (dx_far_hold - dx_prep_f) * np.clip(u_far, 0.0, 1.0)
        dx_fbl = np.where(
            in_fbl,
            dx_far_hold + (dx_step1_fbl - dx_far_hold) * sx_fbl,
            np.where(in_prep, dx_prep_f * s_p, dx_fbl_prep_end),
        )

        dz_front = np.column_stack((dz_fbl, dz_far))
        dx_front = np.column_stack((dx_fbl, dx_far))
        dz_rear_val = np.where(in_prep, cr * s_p, cr)
        dx_rear_far = dx_prep_r + (-0.025 - dx_prep_r) * np.clip(u_far, 0.0, 1.0)
        dx_rear_val = np.where(
            in_prep,
            dx_prep_r * s_p,
            np.where(in_far, dx_rear_far, -0.025 + (-0.085 - (-0.025)) * gl),
        )
        dz_rear = np.column_stack((dz_rear_val, dz_rear_val))
        dx_rear = np.column_stack((dx_rear_val, dx_rear_val))
        s_far_bell = sz_far * in_far
        s_fbl_bell = sz_fbl * in_fbl
        s_zeros = np.zeros_like(s_fbl_bell)
        in_lift = ~in_prep
        u_l = np.clip((el - tp) / rem_l, 0.0, 1.0)
        return dz_front, dx_front, dz_rear, dx_rear, np.column_stack((s_fbl_bell, s_far_bell, s_zeros, s_zeros)), in_lift, u_l

    def observations(self, noise=True, _update_hist=True):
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
            _, swing_f, tap = self._free_gait_cue()
            if self.cfg.stairs:
                climb_diag = self.climb_active & (self.mount_timer <= 0.0)
                if climb_diag.any():
                    shape_z, _ = self._stair_swing_profile(swing_f, moving)
                    tap[climb_diag] = shape_z[climb_diag]
                mounting = self.climb_active & (self.mount_timer > 0.0)
                if mounting.any():
                    _, _, _, _, s_mount, _, _ = self._mount_profile(
                        self.mount_timer[mounting], lead=self.mount_lead[mounting],
                    )
                    tap[mounting] = s_mount
                    phase_mask[mounting] = 0.0
            self.tap_heading_error[:] = np.clip(angle_delta(self.heading_target, self.measured_yaw()), -.5, .5)
        phase = 2 * np.pi * self.phase
        phase_feats = np.column_stack((np.sin(phase), np.cos(phase))) * phase_mask
        eff_cmd = self._effective_command()
        obs_clean = np.column_stack((ang * .3, gravity, eff_cmd, self.state[:, self.q_idx] - self.home_leg_q,
                                     self.state[:, self.dq_idx] * self.dq_scale, self.action, phase_feats,
                                     tap, self.tap_heading_error)).astype(np.float32)
        critic = np.column_stack((obs_clean, v, self.state[:, self.root + 2])).astype(np.float32)
        if self.cfg.stairs:
            if self.has_stair_sensors:
                R = quat_to_R(self.state[:, self.root + 3:self.root + 7])
                dx = np.repeat(np.array([-0.45, 0.0, 0.45, 0.85, 1.25]), 3)
                dy = np.tile(np.array([-0.25, 0.0, 0.25]), 5)
                wx = self.state[:, self.root:self.root + 1] + R[:, 0, 0:1] * dx + R[:, 0, 1:2] * dy
                wy = self.state[:, self.root + 1:self.root + 2] + R[:, 1, 0:1] * dx + R[:, 1, 1:2] * dy
                scan = (self.terrain_height(wx, wy) - self.state[:, self.root + 2:self.root + 3]).astype(np.float32)
            else:
                scan = np.zeros((self.n, 15), dtype=np.float32)
            mount_f = (self.mount_timer > 0.0).astype(np.float32)[:, None]
            critic = np.column_stack((
                critic, scan, self.climb_blend.astype(np.float32)[:, None], mount_f, self.last_push_xy.astype(np.float32)
            )).astype(np.float32)
        obs = obs_clean.copy()
        if self.training and noise:
            scale = self.cfg.robustness
            obs[:, :6] += self.rng.normal(0, .009 * scale, (self.n, 6)).astype(np.float32)
            obs[:, 9:37] += self.rng.normal(0, .011 * scale, (self.n, 28)).astype(np.float32)
        if _update_hist:
            self.obs_hist[:, 0] = obs
            if self._hist_dirty.any():
                self.obs_hist[self._hist_dirty] = obs[self._hist_dirty, None, :]
                self._hist_dirty[:] = False
        if len(self.obs_taps) == 1 and self.obs_taps[0] == 0:
            return obs, critic
        if _update_hist:
            actor_obs = self.obs_hist[:, self.obs_taps, :].reshape(self.n, -1).astype(np.float32)
        else:
            # For terminal critic calls without shifting history, reuse existing taps 1.. with clean frame 0.
            hist_tmp = self.obs_hist.copy()
            hist_tmp[:, 0] = obs
            actor_obs = hist_tmp[:, self.obs_taps, :].reshape(self.n, -1).astype(np.float32)
        return actor_obs, critic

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
        vx, vy, wz = self._effective_command().T
        v_body, _, gravity = self.body_state()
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
        dx_c = np.zeros_like(dz)
        dy_c = dy
        dz_c = dz
        if self.cfg.stairs:
            vx_c = np.clip(vx, -0.60, self.cfg.stair_max_vx)
            climb_moving = (np.abs(vx) > 0.03) | (np.abs(vy) > 0.03) | (np.abs(wz) > 0.03)
            tan_p = np.clip(-gravity[:, 0] / np.maximum(-gravity[:, 2], 0.50), 0.0, 0.72)
            shape_stair, prog_sw_stair = self._stair_swing_profile(swing, moving)
            prog_stair = np.where(swing, prog_sw_stair, 1.0 - 2.0 * st_u) * moving[:, None]
            partner_z_st = shape_stair[:, [1, 0, 3, 2]]
            stance_down = 0.008 if self.cfg.stair_lock_wheels else 0.015
            cf = getattr(self.cfg, "stair_crouch_f", 0.115)
            cr = getattr(self.cfg, "stair_crouch_r", 0.145)
            dxf = getattr(self.cfg, "stair_dx_f", -0.175)
            dxr = getattr(self.cfg, "stair_dx_r", -0.075)
            base_dz_st = np.array([[cf, cf, cr, cr]])
            base_dx_st = np.array([[dxf, dxf, dxr, dxr]])
            swing_dz = self.cfg.stair_lift_m * shape_stair
            stair_dz = base_dz_st + swing_dz - stance_down * climb_moving[:, None] * partner_z_st
            dx_amp = (
                np.clip(np.abs(vx_c) * 0.145, 0.0, 0.105) * np.sign(vx_c)
                if self.cfg.stair_lock_wheels else np.clip(vx_c * 0.14, -0.08, 0.12)
            )
            if self.cfg.stair_contact_entry:
                dx_amp = (0.055 + np.minimum(0.15 * np.abs(vx_c), 0.05)) * np.sign(vx_c)
            stair_dx = (
                base_dx_st
                + dx_amp[:, None] * prog_stair
                + 0.85 * swing_dz * tan_p[:, None]
            )
            stair_dy = np.clip((2.0 * vy[:, None] + 0.9 * wz[:, None] * self.foot_xy[None, :, 0]) * 0.16, -0.07, 0.07) * prog
            mounting = self.climb_active & (self.mount_timer > 0.0)
            if mounting.any():
                dz_f_m, dx_f_m, dz_r_m, dx_r_m, _, _, _ = self._mount_profile(
                    self.mount_timer[mounting], h1=self.mount_step1_h[mounting],
                    loaded=self.mount_loaded_offsets[mounting],
                    lead=self.mount_lead[mounting],
                )
                stair_dz[mounting, :2] = dz_f_m
                stair_dz[mounting, 2:] = dz_r_m
                stair_dx[mounting, :2] = dx_f_m
                stair_dx[mounting, 2:] = dx_r_m
                stair_dy[mounting] = 0.0
                if self.cfg.stair_tripod_entry:
                    prep, lead, follow = self._mount_splits()
                    t = self.cfg.stair_mount_s - self.mount_timer - prep - lead
                    rar_step = mounting & (t > 0.0)
                    # Guide a low floor step in world height; using a body-z
                    # offset alone can pick the planted wheel back up as the torso rises.
                    u = np.clip(t[rar_step] / max(follow, self.dt), 0.0, 1.0)
                    rotation = quat_to_R(self.state[rar_step, self.root + 3:self.root + 7])
                    floor_z = self.entry_ground[rar_step] + TRIPOD_FLOOR_STEP_CLEARANCE * np.sin(np.pi * u)**2
                    base_z = self.state[rar_step, self.root + 2]
                    aim_x = self.home_foot_body[3, 0] + stair_dx[rar_step, 3]
                    z_body = (floor_z - base_z - rotation[:, 2, 0] * aim_x
                              - rotation[:, 2, 1] * self.home_foot_body[3, 1]) / np.maximum(rotation[:, 2, 2], 0.5)
                    blend = np.clip(u / 0.20, 0.0, 1.0) * 0.80
                    stair_dz[rar_step, 3] += blend * (z_body - self.home_foot_body[3, 2] - stair_dz[rar_step, 3])
            pm = self.climb_active & (~mounting) & (self.post_mount_t > 0.0)
            if pm.any():
                w_pm = np.clip(self.post_mount_t[pm] / 0.28, 0.0, 1.0)[:, None]
                stair_dz[pm] = w_pm * self.mount_end_dz[pm] + (1.0 - w_pm) * stair_dz[pm]
                if self.cfg.stair_contact_entry:
                    stair_dx[pm] = w_pm * self.mount_end_dx[pm] + (1.0 - w_pm) * stair_dx[pm]
            clear_rar = self.post_mount_rar & ((~self.climb_active) | ((~mounting) & swing[:, 3]))
            if clear_rar.any():
                self.post_mount_rar[clear_rar] = False
            pr = self.climb_active & (~mounting) & self.post_mount_rar
            if pr.any():
                # Avoid jumping locked stance RAR forward at mount_done; only sweep monotonically backward.
                stair_dx[pr, 3] = np.minimum(stair_dx[pr, 3], self.mount_end_dx[pr, 3])
            # Stance-only blind IMU roll stabilization during diagonal climb (disabled during Step-1 mount).
            _, ang_b, _ = self.body_state()
            roll_rad = np.arctan2(gravity[:, 1], -gravity[:, 2])
            roll_corr = np.clip(0.08 * roll_rad + 0.015 * ang_b[:, 0], -0.025, 0.025)
            diag_stance = self.climb_active & (~mounting)
            stair_dz = stair_dz + (roll_corr[:, None] * np.array([[-1.0, 1.0, -1.0, 1.0]])) * diag_stance[:, None] * (~swing)
            if self.cfg.stair_diagonal_entry:
                entry = self.climb_active & (self.entry_half > 0)
                if self.cfg.stair_policy_rear_after_first:
                    entry &= self.front_policy_age < 0.0
                if entry.any():
                    offset = self._entry_pair_offsets(np.flatnonzero(entry))
                    if self.cfg.stair_tripod_entry:
                        ref_swing = (self.entry_half[entry] >= 2)[:, None] & self.entry_swing[entry]
                        nominal = np.stack((stair_dx[entry], stair_dy[entry], stair_dz[entry]), axis=-1)
                        offset[ref_swing] = (TRIPOD_SWING_REFERENCE_WEIGHT * offset[ref_swing]
                                             + (1.0 - TRIPOD_SWING_REFERENCE_WEIGHT) * nominal[ref_swing])
                    stair_dx[entry], stair_dy[entry], stair_dz[entry] = np.moveaxis(offset, -1, 0)
            cb = self.climb_blend[:, None]
            dx_c = cb * stair_dx
            dy_c = (1.0 - cb) * dy + cb * stair_dy
            dz_c = (1.0 - cb) * dz + cb * stair_dz
            if self.cfg.stair_tripod_entry:
                # One torso reference across the approach and both diagonal beats.
                # Apply it through support legs without changing the swing paths.
                pitch = np.arcsin(np.clip(-gravity[:, 0], -1.0, 1.0))
                trim = np.clip(0.22 * (self.stair_pitch_reference - pitch), 0.0, TRIPOD_MAX_PITCH_TRIM)
                trim *= self.stair_pitch_blend * ~mounting
                if self.cfg.stair_policy_rear_after_first:
                    trim *= self.front_policy_age < 0.0
                floor_support = (self.entry_half == 1) | (self.entry_half == 2)
                rear_trim = np.where(floor_support, np.minimum(trim, 0.006), trim)
                dz_c[:, 2:] += rear_trim[:, None] * ~swing[:, 2:]
                dz_c[:, :2] -= (0.55 * trim)[:, None] * ~swing[:, :2]

        # Decouple ABAD (lateral y) from planar z IK so lateral/turn steps never bend knees asymmetrically.
        if self.cfg.twist_turn:
            turning_cmd = (np.abs(wz) > .03) & (np.abs(vy) < .03)
            if self.cfg.stairs:
                turning_cmd = turning_cmd & (~self.climb_active)
            limit = np.radians(self.cfg.twist_limit_deg)
            twist_active = turning_cmd & ~self.turn_stepping
            # Only unwind yaw_twist once diagonal stepping has ramped in (swing unloading) or lateral stepping,
            # so a short tap (stationary OR while driving!) keeps holding the twisted torso during straight drive.
            unwind = (self.turn_stepping & (self.step_blend >= .50)) | (np.abs(vy) > .03)
            if self.cfg.stairs:
                unwind = unwind | self.climb_active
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
            step_w = np.where(self.climb_blend[:, None] > 0.01, 1.0, self.step_blend[:, None]) if self.cfg.stairs else self.step_blend[:, None]
            dx_lo, dx_hi = (-0.30, 0.24) if self.cfg.stairs else (-0.18, 0.18)
            dz_lo, dz_hi = (-0.08, 0.34) if self.cfg.stairs else (-0.08, 0.26)
            c[:, :, 0] += np.clip(dx_c, dx_lo, dx_hi)
            c[:, :, 2] += np.clip(dz_c * step_w, dz_lo, dz_hi)
            dq_step = (self.champ_ik.solve(c) + self.champ_ik.home_correction) - self.home_leg_q.reshape(1, 4, 3)
            dq_step[:, :, 0] += (dy_c * step_w) / (-self.champ_ik.home_center[None, :, 2])
            q_base = q_twist + dq_step
        else:
            c = np.broadcast_to(self.champ_ik.home_center, (self.n, 4, 3)).copy()
            c[:, :, 0] += np.clip(dx_c, -0.18, 0.18)
            c[:, :, 2] += np.clip(dz_c, -0.08, 0.26)
            q_base = self.champ_ik.solve(c) + self.champ_ik.home_correction
            q_base[:, :, 0] += dy_c / (-self.champ_ik.home_center[None, :, 2])
        if self.cfg.stairs:
            stair_hz = self.cfg.stair_gait_hz + 0.30 * np.clip(np.abs(vx_c), 0.0, self.cfg.stair_max_vx)
            hz = np.where(self.climb_active & (self.mount_timer <= 0.0), stair_hz, 2.2727)
        else:
            hz = 2.2727
        advance_phase = moving & (self.entry_half == 0)
        self.phase[:] = np.where(advance_phase, (self.phase + self.dt * hz) % 1.0, np.where(moving, self.phase, 0.0))
        yaw_now = self.measured_yaw()
        next_heading = angle_delta(self.heading_target + self.command[:, 2] * self.dt, 0.0)
        if self.cfg.omni_brake:
            # While moving and steering (vx != 0, wz != 0), follow yaw-rate cleanly without integral windup;
            # when steering stops (wz == 0), lock and hold the new heading.
            rolling_turn = ((np.abs(vx) >= .15) | (np.abs(v_body[:, 0]) >= .25)) & (np.abs(wz) > .03)
            self.heading_target[:] = angle_delta(np.where(rolling_turn, yaw_now, next_heading), 0.0)
        else:
            self.heading_target[:] = next_heading
        vx_tgt = np.where(self.climb_active, np.clip(vx, -0.60, self.cfg.stair_max_vx), vx) if self.cfg.stairs else vx
        delta_vx = vx_tgt - self.drive_vx
        if self.cfg.omni_brake:
            accelerating = (vx_tgt * self.drive_vx >= 0) & (np.abs(vx_tgt) > np.abs(self.drive_vx))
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
            hk_s = .14 + (0.06 * self.climb_blend if self.cfg.stairs else 0.0)
            if self.cfg.stairs:
                hk_s = np.where(self.climb_active & (self.mount_timer > 0.0), 0.14, hk_s)
                abad_s = abad_s * (1.0 - self.climb_blend) + 0.18 * self.climb_blend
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
                hk_s = .14 + (0.06 * self.climb_blend if self.cfg.stairs else 0.0)
                if self.cfg.stairs:
                    hk_s = np.where(self.climb_active & (self.mount_timer > 0.0), 0.14, hk_s)
                    abad_s = abad_s * (1.0 - self.climb_blend) + 0.18 * self.climb_blend
                leg_scale = np.stack([abad_s, np.full_like(abad_s, hk_s), np.full_like(abad_s, hk_s)] * 4, axis=1)
            else:
                leg_scale = np.tile([.24, .14, .14], 4)
        self.ctrl[:, self.leg_ids] = q_base.reshape(-1, 12) + leg_scale * action[:, self.leg_actions]
        if self.cfg.stair_policy_front_after_first:
            direct = np.flatnonzero(self.front_policy_age >= 0.0)
            blend_s = 0.45 if self.cfg.stair_policy_rear_after_first else 0.28
            u = np.clip(self.front_policy_age[direct, None] / blend_s, 0.0, 1.0)
            blend = u * u * (3.0 - 2.0 * u) * self.climb_blend[direct, None]
            # Static posture plus learned joint offsets without phase-dependent motor targets.
            count = 12 if self.cfg.stair_policy_rear_after_first else 6
            leg_ids = self.leg_ids[:count]
            anchor = self.stair_policy_anchor[direct, :count]
            if self.cfg.stair_policy_rear_after_first:
                cmd_moving = (
                    (np.abs(vx[direct]) > 0.03)
                    | (np.abs(vy[direct]) > 0.03)
                    | (np.abs(wz[direct]) > 0.03)
                )
                stop_onset = (~cmd_moving) & self.stair_was_moving[direct]
                if stop_onset.any():
                    stop_ids = direct[stop_onset]
                    self.stair_hold_target[stop_ids] = self.prev_leg_ctrl[stop_ids]
                self.stair_was_moving[direct] = cmd_moving
                self.stair_hold_blend[direct] = np.clip(
                    self.stair_hold_blend[direct] + np.where(cmd_moving, -self.dt / 0.25, self.dt / 0.25),
                    0.0, 1.0,
                )
                hb = self.stair_hold_blend[direct, None]
                alpha = 0.28 * (1.0 - hb) + 0.08 * hb
                raw_leg_act = action[np.ix_(direct, self.leg_actions)]
                self.stair_filtered_action[direct] += alpha * (raw_leg_act - self.stair_filtered_action[direct])
                move_gain = np.array((0.25, 0.65, 0.85) * 4)
                hold_gain = np.array((0.10, 0.24, 0.28) * 4)
                move_target = self.stair_policy_neutral + move_gain * self.stair_filtered_action[direct]
                hold_target = self.stair_hold_target[direct] + hold_gain * self.stair_filtered_action[direct]
                policy_target = (1.0 - hb) * move_target + hb * hold_target
            else:
                neutral = self.home_leg_q[:count]
                gain = np.array((0.25, 0.90, 0.90) * (count // 3))
                policy_target = neutral + gain * action[np.ix_(direct, self.leg_actions[:count])]
            release_target = anchor + blend * (policy_target - anchor)
            ordinary_target = self.ctrl[np.ix_(direct, leg_ids)]
            self.ctrl[np.ix_(direct, leg_ids)] = np.where(
                (self.climb_blend[direct] >= 1.0)[:, None], release_target,
                ordinary_target + blend * (policy_target - ordinary_target),
            )
        if self.cfg.stairs and self.cfg.stair_contact_entry and self.climb_active.any():
            ids = np.flatnonzero(self.climb_active)
            target = self.ctrl[np.ix_(ids, self.leg_ids)].reshape(-1, 4, 3)
            abd = np.clip(target[:, :, 0], -0.70, 0.70)
            cosine = np.cos(abd)
            knee_z = self.knee_base_z + np.sin(abd) * self.knee_side_y + cosine * self.knee_hip_z
            knee_limit = (knee_z - (self.stair_back_z - 0.020)) / (cosine * self.knee_thigh_length)
            hip_limit = np.arccos(np.clip(knee_limit, -1.0, 1.0))
            target[:, :, 1] = np.clip(target[:, :, 1], -hip_limit, hip_limit)
            self.ctrl[np.ix_(ids, self.leg_ids)] = target.reshape(-1, 12)
        if self.cfg.stair_tripod_entry:
            self._smooth_rear_support_targets()
        if self.cfg.stair_policy_rear_after_first:
            self._limit_stair_joint_targets(direct)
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
            brake_fwd = stop_cmd & (v_body[:, 0] > .12) & (~self.climb_active if self.cfg.stairs else True)
            brake_bwd = stop_cmd & (v_body[:, 0] < -.12) & (~self.climb_active if self.cfg.stairs else True)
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
        if self.cfg.stairs:
            if self.cfg.stair_lock_wheels:
                q_w = self.state[:, self.wheel_q_idx]
                mounting_w = self.climb_active & (self.mount_timer > 0.0)
                tp_w, t_far_w, _ = self._mount_splits()
                el_w = np.clip(self.cfg.stair_mount_s - self.mount_timer, 0.0, self.cfg.stair_mount_s)
                in_prep_w = mounting_w & (el_w < tp_w)
                in_far_w = mounting_w & (el_w >= tp_w) & (el_w < tp_w + t_far_w)
                in_fbl_w = mounting_w & (el_w >= tp_w + t_far_w)
                if self.cfg.stair_diagonal_entry and not self.cfg.stair_tripod_entry:
                    lifting = in_far_w
                    in_fbl_w = lifting & (self.mount_lead == 0)
                    in_far_w = lifting & (self.mount_lead == 1)
                air_w = ((self.climb_active & ~mounting_w)[:, None] & swing) | np.column_stack((
                    in_fbl_w, in_far_w, np.zeros(self.n, dtype=bool), np.zeros(self.n, dtype=bool)
                ))
                if self.cfg.stair_policy_rear_after_first and self.touch_sensor >= 0:
                    direct_w = self.climb_active & (~mounting_w) & (self.front_policy_age >= 0.0)
                    if direct_w.any():
                        air_w[direct_w] = self.wheel_air_steps[direct_w] >= 3
                if self.cfg.stair_tripod_entry:
                    u_follow = (el_w - tp_w - t_far_w) / max(self._mount_splits()[2], self.dt)
                    air_w[:, 3] |= in_fbl_w & (u_follow > 0.15) & (u_follow < 0.97)
                # Update lock angle while wheel is in air or rolling compact during 0002 crouch prep, then lock hard in stance.
                relock = air_w | in_prep_w[:, None] * np.array([[False, False, True, True]])
                self.wheel_lock_q[relock] = q_w[relock]
                lock_ctrl = np.clip(-16.0 * (q_w - self.wheel_lock_q), -15.0, 15.0)
                lock_ctrl = np.where(air_w, 0.0, lock_ctrl)
                if in_prep_w.any():
                    if self.cfg.stair_contact_entry:
                        u = el_w[in_prep_w] / tp_w
                        ramp = np.clip((1.0 - u) / 0.30, 0.0, 1.0)
                        rear_vx = np.clip(vx[in_prep_w], 0.0, 0.16) * ramp
                        lock_ctrl[in_prep_w, 2:] = rear_vx[:, None] / self.radius
                    else:
                        lock_ctrl[in_prep_w, 2:] = (0.21 / max(tp_w, 1e-4)) / self.radius
                wheel_ff = wheel_ff * (1.0 - self.climb_blend[:, None]) + lock_ctrl * self.climb_blend[:, None]
                wheel_scale = wheel_scale * (1.0 - self.climb_blend[:, None])
            else:
                pitch_up = -gravity[:, 0]
                hold_w = 0.16 * np.clip(pitch_up, 0.0, 0.60) / self.radius
                moving_stair = (np.abs(vx) > 0.03) | (np.abs(vy) > 0.03) | (np.abs(wz) > 0.03)
                stance_w = np.where(moving_stair, 0.70 * vx_c / self.radius, 0.0)[:, None] + hold_w[:, None]
                yaw_diff = 0.215 * wz[:, None] * np.array([-1.0, 1.0, -1.0, 1.0]) / self.radius
                swing_w = np.where(moving_stair & (vx_c > 0.05), 0.30 * vx_c / self.radius, 0.0)[:, None]
                w_diag = np.where(swing, swing_w, stance_w + yaw_diff)
                _, _, _, _, _, m_in_lift, _ = self._mount_profile(self.mount_timer)
                f_mount = np.where(m_in_lift & (vx_c > 0.03), np.minimum(vx_c, 0.65) / self.radius, 0.0)
                r_mount = np.where(
                    vx_c > 0.03,
                    np.where(m_in_lift, np.clip(vx_c + 0.25, 0.70, 1.05) / self.radius, 0.25 / self.radius),
                    hold_w,
                )
                w_mount = np.column_stack((f_mount, f_mount, r_mount, r_mount))
                stair_wheel_ff = np.where((self.mount_timer > 0.0)[:, None], w_mount, w_diag)
                wheel_ff = wheel_ff * (1.0 - self.climb_blend[:, None]) + stair_wheel_ff * self.climb_blend[:, None]
                wheel_scale = wheel_scale * (1.0 - self.climb_blend[:, None]) + 5.5 * self.climb_blend[:, None]
        wheel_res = wheel_scale * action[:, 3::4]
        self.ctrl[:, self.wheel_ids] = np.clip(wheel_ff + wheel_res, -self.cfg.wheel_speed_limit, self.cfg.wheel_speed_limit)
        return np.stack((dx_c, dy_c, dz_c), axis=-1)

    def _rear_hip_height(self, ids):
        pose = self.state[ids, self.root:self.root + 7]
        return pose[:, 2] + quat_to_R(pose[:, 3:])[:, 2, :] @ self.rear_hip_base_point

    def _rear_flex_for_angle(self, angle):
        cosine = (-np.cos(angle) * self.rear_knee_norm - self.rear_knee_lateral) / self.rear_knee_planar
        return np.arccos(np.clip(cosine, -1.0, 1.0))

    def _stair_segment_angles(self, leg_q):
        # The knee interior uses knee-to-hip and knee-to-wheel rays. Straight is 180°.
        rear_dot = -(self.rear_knee_planar * np.cos(leg_q[:, 2:, 2]) + self.rear_knee_lateral)
        rear_knee = np.arccos(np.clip(rear_dot / self.rear_knee_norm, -1.0, 1.0))
        # Angle between the front thigh and the torso axis (both forward and backward).
        front_dot = self.front_thigh_x_scale * np.abs(np.sin(leg_q[:, :2, 1]))
        front_thigh = np.arccos(np.clip(front_dot, -1.0, 1.0))
        return rear_knee, front_thigh

    def _limit_stair_joint_targets(self, ids):
        if not len(ids):
            return
        target = self.ctrl[np.ix_(ids, self.leg_ids)].reshape(-1, 4, 3)
        bend_direction = np.sign(self.home_leg_q.reshape(4, 3)[2:, 2])
        reached_third = (self.front_third_contact_steps[ids] >= 3).any(axis=1)
        max_flex = np.where(reached_third[:, None], np.inf, self.rear_knee_max_flex)
        target[:, 2:, 2] = bend_direction * np.clip(target[:, 2:, 2] * bend_direction,
                                                    self.rear_knee_min_flex, max_flex)
        target[:, :2, 1] = np.clip(target[:, :2, 1], -self.front_hip_max, self.front_hip_max)
        self.ctrl[np.ix_(ids, self.leg_ids)] = target.reshape(-1, 12)

    def _update_stair_joint_ranges(self):
        active = (self.front_policy_age >= 0.0) & self.climb_active
        reached_third = (self.front_third_contact_steps >= 3).any(axis=1)
        mode = np.where(active, np.where(reached_third, 2, 1), 0)
        joints = self.stair_limited_joints
        for i in range(self.n):
            m_i = int(mode[i])
            if m_i == 0:
                if self.stair_limit_mode[i] != 0:
                    model = self.models[i]
                    model.jnt_range[joints] = self.stair_joint_ranges[0]
                    model.jnt_solref[joints] = self.stair_joint_solref
            else:
                model = self.models[i]
                desired = self.stair_joint_ranges[m_i]
                q_now = self.state[i, self.stair_limited_q_idx]
                applied = desired.copy()
                applied[:, 0] = np.where(q_now < desired[:, 0], q_now - 0.005, desired[:, 0])
                applied[:, 1] = np.where(q_now > desired[:, 1], q_now + 0.005, desired[:, 1])
                if self.stair_limit_mode[i] != m_i or not np.array_equal(model.jnt_range[joints], applied):
                    model.jnt_range[joints] = applied
                    model.jnt_solref[joints] = (2.0 * model.opt.timestep, 1.0)
        self.stair_limit_mode[:] = mode

    def _smooth_rear_support_targets(self):
        follow = self.entry_half == 2
        extension_guard = follow | (self.entry_half == 3)
        ids = np.flatnonzero(extension_guard | (self.rear_recovery_t > 0))
        if self.cfg.stair_policy_rear_after_first:
            ids = ids[self.front_policy_age[ids] < 0.0]
        if not len(ids):
            return
        rear_ids = self.leg_ids[6:]
        target = self.ctrl[np.ix_(ids, rear_ids)].reshape(-1, 2, 3)
        stance = follow[ids, None] & ~self.entry_swing[ids, 2:]
        knee = target[:, :, 2]
        flex_limit = self.rear_entry_knee[ids] + REAR_STANCE_FLEX_ALLOWANCE
        limited_knee = np.clip(knee, -flex_limit, flex_limit)
        correction = np.where(stance, limited_knee - knee, 0.0)
        target[:, :, 1] -= 0.5 * correction
        target[:, :, 2] += correction
        time_left = self.rear_recovery_t[ids, None]
        recovery = time_left > 0
        ramp = np.clip((REAR_RECOVERY_SECONDS - time_left) / 0.15, 0, 1)
        floor = self.rear_recovery_knee[ids] + REAR_RECOVERY_FLEX * ramp
        target[:, :, 2] = np.where(recovery, np.copysign(np.maximum(np.abs(knee), floor), knee), knee)
        # Keep the knee on its normal bending side even when the policy
        # residual would drive it past straight. Split the correction with the thigh.
        bend_direction = np.sign(self.home_leg_q.reshape(4, 3)[2:, 2])
        flex = np.maximum(REAR_ENTRY_MIN_FLEX - knee * bend_direction, 0.0)
        extension_correction = np.where(extension_guard[ids, None], flex * bend_direction, 0.0)
        target[:, :, 1] -= 0.5 * extension_correction
        target[:, :, 2] += extension_correction
        previous = self.prev_leg_ctrl[ids, 6:].reshape(-1, 2, 3)
        max_step = np.where(recovery, REAR_RECOVERY_RATE, REAR_STANCE_RATE)[:, :, None] * self.dt
        limited = previous + np.clip(target - previous, -max_step, max_step)
        self.ctrl[np.ix_(ids, rear_ids)] = np.where((stance | recovery)[:, :, None], limited, target).reshape(-1, 6)

    def step(self, action, *, control_targets=None, external_wrench=None):
        follow_pair = np.zeros(self.n, dtype=bool)
        rear_prep = np.zeros(self.n, dtype=bool)
        rear_prep_near90 = np.zeros(self.n, dtype=bool)
        tripod_before = self.entry_tripod_done.copy()
        raw_action = np.asarray(action, dtype=np.float32)
        action = np.clip(raw_action, -1, 1)
        if control_targets is None:
            offsets = self.controls(action)
        else:
            self.ctrl[:] = control_targets
            offsets = np.zeros((self.n, 4, 3))
        self.last_push_xy[:] = 0.0
        if self.training and self.cfg.robustness > 0:
            self.push_left -= 1
            ids = np.flatnonzero(self.push_left <= 0)
            if len(ids):
                self.push(ids, self.cfg.robustness)
                self.push_left[ids] = np.rint(self.rng.uniform(2.5, 5.5, len(ids)) / self.dt)
        then = self.state[:, 0].copy()
        control = self.ctrl
        if self.cfg.stair_policy_rear_after_first:
            self._update_stair_joint_ranges()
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
        wheel_frames = self.sensors[:, -1, self.wheel_sensor:self.wheel_sensor + 28].reshape(self.n, 4, 7)
        qx, qy = wheel_frames[:, :, 4], wheel_frames[:, :, 5]
        axis_z = np.clip(np.abs(1 - 2 * (qx**2 + qy**2)), 0, 1)
        support = self.radius * np.sqrt(1 - axis_z**2) + self.half_width * axis_z
        wheel_bottom_z = np.nan_to_num(wheel_frames[:, :, 2] - support)
        if self.cfg.stairs:
            self._update_climb_state(gravity, wheel_frames)
            if self.cfg.stair_policy_rear_after_first:
                if self.touch_sensor >= 0:
                    touch4 = self.sensors[:, -1, self.touch_sensor:self.touch_sensor + 4] > 1.0
                    self.wheel_air_steps[:] = np.where(touch4, 0, np.minimum(self.wheel_air_steps + 1, 10))
                exited = self.front_policy_age < 0.0
                if exited.any():
                    self.stair_filtered_action[exited] = 0.0
                    self.stair_hold_blend[exited] = 0.0
                    self.stair_was_moving[exited] = True
                    self.wheel_air_steps[exited] = 0
        self.prev_leg_ctrl[:] = self.ctrl[:, self.leg_ids]
        if self.has_stair_sensors:
            wx, wy = wheel_frames[:, :, 0], wheel_frames[:, :, 1]
            hs = np.array([self.stair_stages[i][0] for i in self.env_stage])[:, None]
            ns = np.array([self.stair_stages[i][1] for i in self.env_stage])
            fground = np.where(
                self.is_flat[:, None],
                0.0,
                np.minimum(self.terrain_height(wx, wy), np.maximum(0.0, np.floor((wheel_bottom_z + 0.025) / hs) * hs)),
            )
            clearance = np.maximum(0.0, wheel_bottom_z - fground)
            rel_height = height - fground.mean(axis=1)
        else:
            clearance = np.maximum(0.0, wheel_bottom_z)
            rel_height = height
        target_vx = self.drive_vx if (self.diagonal is not None or self.cfg.free_gait) else self.command[:, 0]
        if self.cfg.stairs and self.has_stair_sensors:
            stair_vx_tgt = np.where(self.climb_active, np.clip(self.command[:, 0], -0.60, self.cfg.stair_max_vx), self.drive_vx)
            target_vx = np.where(self.is_flat, target_vx, stair_vx_tgt)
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
            n_front_land, n_rear_land = 0, 0
            stair_mask = (~self.is_flat) & self.has_stair_sensors
            if self.cfg.stairs and self.has_stair_sensors and stair_mask.any():
                edge_s = STAIR_X0 + (ns - 1) * STAIR_TREAD
                smooth = lambda val: np.clip(val, 0.0, 1.0) ** 2 * (3.0 - 2.0 * np.clip(val, 0.0, 1.0))
                entry_w = smooth((wx - (STAIR_X0 - 0.30)) / 0.30)
                exit_x = smooth((wx - edge_s[:, None] - 0.08) / 0.35)
                exit_z = smooth((wheel_bottom_z - (ns[:, None] * hs - 0.08)) / 0.08)
                foot_climb_w = entry_w * (1.0 - exit_x * exit_z) * stair_mask[:, None]
                body_climb_w = foot_climb_w.max(axis=1)
                touch = self.sensors[:, -1, self.touch_sensor:self.touch_sensor + 4] > 1.0
                land_rew, n_front_land, n_rear_land, follow_pair = self.stair_landing_reward(wx, wy, wheel_bottom_z, touch)
                knee_pos = self.sensors[:, -1, self.knee_sensor:self.knee_sensor + 12].reshape(self.n, 4, 3)
                kground = np.where(
                    self.is_flat[:, None], 0.0,
                    np.minimum(self.terrain_height(knee_pos[:, :, 0], knee_pos[:, :, 1]),
                               np.maximum(0.0, np.floor((knee_pos[:, :, 2] + 0.02) / hs) * hs)),
                )
                knee_clr = knee_pos[:, :, 2] - kground
                h_ahead = np.maximum(self.terrain_height(wx + 0.06, wy), self.terrain_height(wx + 0.18, wy))
                rise = np.clip(h_ahead - fground, 0.0, hs)

                riser_x = STAIR_X0 + np.arange(STAIR_MAX_STEPS) * STAIR_TREAD
                dx_riser = riser_x[None, None, :] - wx[:, :, None]
                active_r = np.arange(STAIR_MAX_STEPS)[None, None, :] < ns[:, None, None]
                r_top = (np.arange(STAIR_MAX_STEPS)[None, None, :] + 1) * hs[:, None]
                r_bot = r_top - hs[:, None]
                riser_hit = (
                    active_r & (dx_riser > 0.03) & (dx_riser < 0.14)
                    & (wheel_bottom_z[:, :, None] > r_bot + 0.015)
                    & (wheel_bottom_z[:, :, None] < r_top - 0.015)
                    & touch[:, :, None] & (self.command[:, 0:1, None] > 0.08)
                )
                riser_deficit = np.clip((r_top + 0.03 - wheel_bottom_z[:, :, None]) / (hs[:, None] + 0.03), 0.0, 1.0) ** 2 * riser_hit
                riser_stall_pen = 2.5 * riser_deficit.max(axis=2).mean(axis=1)

                mounting = self.climb_active & (self.mount_timer > 0.0)
                _, _, _, _, s_mount_all, in_lift_all, u_l_all = self._mount_profile(self.mount_timer, lead=self.mount_lead)
                mount_h_peak = hs[:, 0] + 0.042
                tgt_mount_w = np.column_stack((
                    mount_h_peak * s_mount_all[:, 0],
                    mount_h_peak * s_mount_all[:, 1],
                    0.065 * s_mount_all[:, 2],
                    0.065 * s_mount_all[:, 3],
                ))
                sw_mount = np.zeros((self.n, 4), dtype=bool)
                sw_mount[:, :2] = in_lift_all[:, None] & (s_mount_all[:, :2] > 0.12)
                sw_mount[:, 2:] = in_lift_all[:, None] & (s_mount_all[:, 2:] > 0.20)

                climb_cmd_mv = (np.abs(self.command[:, 0]) > 0.03) | (np.abs(self.command[:, 1]) > 0.03) | (np.abs(self.command[:, 2]) > 0.03)
                sw_diag = swing_mask & (self.climb_active & climb_cmd_mv)[:, None]
                ent_sw = sw_diag & (~self.prev_stair_sw)
                if ent_sw.any():
                    h_foot_cur = self.terrain_height(wx, wy)
                    self.swing_start_h[ent_sw] = h_foot_cur[ent_sw]
                self.prev_stair_sw[:] = sw_diag

                u0_s = np.clip((self.phase - 0.09) / 0.41, 0.0, 1.0)
                u1_s = np.clip((self.phase - 0.59) / 0.41, 0.0, 1.0)
                u_sw = np.stack((u0_s, u1_s, u1_s, u0_s), axis=1)
                h_next_st = np.minimum(ns[:, None] * hs, self.swing_start_h + hs)
                if self.cfg.stair_diagonal_entry:
                    entry_swing = (self.entry_half > 0)[:, None] & (self.entry_target_level > 0)
                    entry_origin_h = self.entry_origin[:, :, 2] - self.radius
                    h_next_st = np.where(entry_swing, self.entry_goal[:, :, 2] - self.radius, h_next_st)
                    origin_h = np.where(entry_swing, entry_origin_h, self.swing_start_h)
                else:
                    origin_h = self.swing_start_h
                h_peak_w = h_next_st + 0.042
                tgt_diag_w = np.where(
                    u_sw < 0.24,
                    origin_h + (h_peak_w - origin_h) * np.sin(0.5 * np.pi * u_sw / 0.24),
                    np.where(
                        u_sw < 0.56,
                        h_peak_w - 0.008 * ((u_sw - 0.24) / 0.32),
                        h_next_st + 0.034 * np.cos(0.5 * np.pi * np.clip((u_sw - 0.56) / 0.44, 0.0, 1.0)),
                    ),
                )
                stair_swing = np.where(mounting[:, None], sw_mount, sw_diag)
                tgt_world_z = np.where(mounting[:, None], tgt_mount_w, np.where(self.climb_active[:, None], tgt_diag_w, fground + rise + 0.040 * cue))
                if self.cfg.stair_policy_front_after_first:
                    direct = (self.front_policy_age >= 0.0) & self.climb_active
                    stop = 4 if self.cfg.stair_policy_rear_after_first else 2
                    stair_swing[direct, :stop] = ~touch[direct, :stop] & climb_cmd_mv[direct, None]
                    tgt_world_z[direct, :stop] = fground[direct, :stop] + rise[direct, :stop] + 0.035
                    if self.cfg.stair_policy_rear_after_first:
                        catch_up = direct & (self.entry_half == 1)
                        tgt_world_z[catch_up, 2] = self.entry_ground[catch_up] - self.radius + 0.012
                st_has_sw = stair_swing.any(axis=1)
                sw_shortfall = np.maximum(0.0, tgt_world_z - wheel_bottom_z)
                sw_excess_hi = np.maximum(0.0, wheel_bottom_z - (tgt_world_z + 0.030))
                st_sw_score = np.where(
                    st_has_sw,
                    (np.exp(-np.square(sw_shortfall / 0.030) - np.square(sw_excess_hi / 0.025)) * stair_swing).sum(axis=1)
                    / np.maximum(stair_swing.sum(axis=1), 1),
                    1.0,
                )
                st_st_score = (np.exp(-np.square(clearance / 0.025)) * (~stair_swing)).sum(axis=1) / np.maximum((~stair_swing).sum(axis=1), 1)
                vx_st = np.where(self.climb_active, np.clip(self.command[:, 0], -0.60, self.cfg.stair_max_vx), self.drive_vx)
                climb_prog = np.where(vx_st > 0.08, np.clip(v[:, 0] / np.maximum(vx_st, 0.25), 0.0, 1.0), 1.0)
                prog_gate = np.where(mounting | (vx_st <= 0.08), 1.0, 0.30 + 0.70 * climb_prog)
                diag_fwd_gate = np.where(vx_st > 0.08, np.clip(v[:, 0] / 0.15, 0.0, 1.0), 1.0)
                diag_sup = (
                    ((touch[:, 0] & touch[:, 3] & ~touch[:, 1] & ~touch[:, 2])
                     | (touch[:, 1] & touch[:, 2] & ~touch[:, 0] & ~touch[:, 3])).astype(float)
                    * self.climb_active * (~mounting) * (self.command[:, 0] > 0.08) * diag_fwd_gate
                )
                lead = self.mount_lead
                lead_z = np.take_along_axis(wheel_bottom_z, lead[:, None], axis=1)[:, 0]
                other_z = np.take_along_axis(wheel_bottom_z, (1 - lead)[:, None], axis=1)[:, 0]
                lead_touch = np.take_along_axis(touch, lead[:, None], axis=1)[:, 0]
                lead_lift = (lead_z > other_z + 0.025) * mounting * in_lift_all * (u_l_all < 0.50)
                lead_plant = (lead_touch & (lead_z > hs[:, 0] - 0.04) & (other_z < 0.04)) * mounting * in_lift_all * ((u_l_all >= 0.35) & (u_l_all < 0.65))
                stair_lift_raw = (
                    (2.4 * st_sw_score * (st_has_sw | (~mounting)) + 1.0 * st_st_score + 0.7 * lead_lift + 1.0 * lead_plant) * prog_gate
                    + 1.2 * diag_sup - riser_stall_pen
                )
                if self.cfg.stair_policy_rear_after_first:
                    # Reward contact timing while allowing the two swing legs
                    # to lift or land at different instants within the same beat.
                    pair_support = touch[:, [0, 1]] & touch[:, [3, 2]]
                    opposite_air = ~touch[:, [1, 0]] | ~touch[:, [2, 3]]
                    diagonal_overlap = (pair_support & opposite_air).any(axis=1)
                    other_two_support = (touch.sum(axis=1) == 2) & ~pair_support.any(axis=1)
                    stair_lift_raw += 0.9 * (diagonal_overlap.astype(float) - other_two_support) * direct * prog_gate * (self.command[:, 0] > 0.08)
                    land_rew += 3.6 * (self.entry_tripod_done & ~tripod_before)
                if self.cfg.stair_rear_prep_weight > 0:
                    # Teach the planted left rear to approach a vertical thigh
                    # over the follow beat, then reward the measured overlap.
                    rear_prep = ((self.entry_half == 2) & stair_mask & touch[:, 2]
                                 & (np.abs(wheel_bottom_z[:, 2]) < 0.025) & (self.command[:, 0] > 0.08))
                    t_prep = np.clip(self.entry_age / self.entry_seconds, 0.0, 1.0)
                    q_hip = self.state[:, self.q_idx.reshape(4, 3)[2, 1]]
                    hip_ref = (1.0 - smooth(t_prep)) * self.rear_entry_hip
                    slip = np.linalg.norm(wheel_frames[:, 2, :2] - self.entry_origin[:, 2, :2], axis=1)
                    support_score = np.exp(-np.square((q_hip - hip_ref) / 0.44) - np.square(slip / 0.09))
                    stair_lift_raw += self.cfg.stair_rear_prep_weight * rear_prep * t_prep * support_score * prog_gate
                    rear_prep_near90 = rear_prep & (t_prep >= 0.75) & (np.abs(q_hip) <= np.radians(20.0))
                    land_rew += 3.0 * self.cfg.stair_rear_prep_weight * (self.entry_tripod_done & ~tripod_before)
                blend_lift_w = np.maximum(body_climb_w, self.climb_active.astype(float))
                stair_lift = (1.0 - blend_lift_w) * terms["lift"] + blend_lift_w * stair_lift_raw

                stair_stand = (np.abs(self.command[:, 0]) < 0.03) & (np.abs(self.command[:, 1]) < 0.03) & (np.abs(self.command[:, 2]) < 0.03)
                hold_bonus = 4.5 * np.exp(-np.square(v[:, 0] / 0.06)) * np.exp(-np.square(v[:, 1] / 0.06)) - 4.0 * (np.square(v[:, 0]) + np.square(v[:, 1]))
                stair_vx = (
                    np.where(
                        stair_stand,
                        hold_bonus,
                        4.0 * np.exp(-np.square((v[:, 0] - vx_st) / 0.20))
                        + 2.5 * np.exp(-np.square((v[:, 0] - vx_st) / 0.45))
                        + 2.5 * np.clip(v[:, 0] / np.maximum(vx_st, 0.25), -0.5, 1.0) * (vx_st > 0.08),
                    )
                    + land_rew
                )
                stair_vy = (
                    1.2 * np.exp(-np.square((v[:, 1] - self.command[:, 1]) / 0.10)) * prog_gate
                    - 1.5 * np.square(self.state[:, self.root + 1]) * (np.abs(self.command[:, 1]) < 0.03) * (self.state[:, self.root] > STAIR_X0 - 0.25)
                )
                stair_yaw = (
                    (1.2 * np.exp(-np.square(yaw_error / 0.14)) + 1.2 * np.exp(-np.square(heading_error / 0.08))) * prog_gate
                    - np.minimum(4.0 * np.square(heading_error), 2.0)
                )
                pitch_now = np.arcsin(np.clip(-gravity[:, 0], -1.0, 1.0))
                fground_f = 0.5 * (fground[:, 0] + fground[:, 1])
                fground_r = 0.5 * (fground[:, 2] + fground[:, 3])
                stair_span = max(0.50, 0.6557 + getattr(self.cfg, "stair_dx_f", -0.145) - getattr(self.cfg, "stair_dx_r", -0.025))
                chord_pitch = np.arctan2(fground_f - fground_r, stair_span)
                target_pitch_up = np.maximum(chord_pitch, mounting * in_lift_all * 0.45 * np.arctan2(hs[:, 0], stair_span))
                roll_now = np.arctan2(gravity[:, 1], -gravity[:, 2])
                pitch_err = pitch_now - target_pitch_up
                nose_dive = np.maximum(0.0, -0.04 - pitch_now)
                back_over = np.maximum(0.0, pitch_now - (target_pitch_up + 0.07))
                if self.cfg.stair_policy_rear_after_first:
                    # A shallow torso pitch lets the rear of the chassis ride higher.
                    lower = np.maximum(-0.04, self.stair_pitch_reference - np.radians(15.0))
                    upper = self.stair_pitch_reference + np.radians(8.0)
                    band_err = pitch_now - np.clip(pitch_now, lower, upper)
                    pitch_err = np.where(direct, band_err, pitch_err)
                    back_over = np.where(direct, np.maximum(0.0, pitch_now - upper), back_over)
                rp_rate_sq = np.sum(np.square(ang[:, :2]), axis=1)
                crouch_avg = 0.5 * (getattr(self.cfg, "stair_crouch_f", 0.110) + getattr(self.cfg, "stair_crouch_r", 0.120))
                h_ref_climb = 0.553 - crouch_avg * self.climb_blend
                height_err = rel_height - h_ref_climb
                if self.cfg.stair_policy_rear_after_first:
                    height_err = np.where(direct, rel_height - np.clip(rel_height, 0.42, 0.56), height_err)
                stair_posture = (
                    0.8 * np.exp(-np.square(roll_now / 0.07))
                    + 0.7 * np.exp(-np.square(pitch_err / 0.08))
                    + 0.6 * np.exp(-rp_rate_sq / 0.35) * prog_gate
                    + 0.5 * np.exp(-np.square(w_max_err / 0.05))
                    - 8.0 * np.square(roll_now)
                    - 5.0 * np.square(pitch_err)
                    - 16.0 * np.square(nose_dive)
                    - 16.0 * np.square(back_over)
                    - 0.55 * rp_rate_sq
                    - 6.0 * np.square(height_err)
                    - 10.0 * np.sum(np.maximum(0.0, 0.04 - knee_clr) ** 2, axis=1)
                    - np.minimum(10.0 * np.maximum(0.0, w_max_err - 0.025), 2.5)
                    - np.minimum(12.0 * np.maximum(0.0, np.abs(q_dev[:, :, 0]) - 0.11).mean(axis=1), 2.0)
                )
                if self.cfg.stair_pitch_reward_weight > 0:
                    reference_error = pitch_now - self.stair_pitch_reference
                    if self.cfg.stair_policy_rear_after_first:
                        reference_error = np.where(direct, band_err, reference_error)
                    pitch_score = np.exp(-np.square(reference_error / 0.18))
                    stair_posture += (self.cfg.stair_pitch_reward_weight * self.stair_pitch_blend
                                      * (pitch_score - 1.0))
                if self.cfg.stair_policy_rear_after_first:
                    ids = np.flatnonzero(direct)
                    before_third = ~(self.front_third_contact_steps[ids] >= 3).any(axis=1)
                    at_second = (self.landed_level[ids, :2] >= 2).any(axis=1) & before_third
                    drop = self.first_tread_rear_hip_z[ids] - self._rear_hip_height(ids)
                    excess_drop = np.maximum(0.0, drop - STAIR_REAR_HIP_DROP)
                    stair_posture[ids] -= at_second * 2.0 * (1.0 - np.exp(-np.square(excess_drop / 0.035)))
                    rear_angle, front_angle = self._stair_segment_angles(self.state[ids][:, self.q_idx].reshape(-1, 4, 3))
                    rear_excess = np.maximum(0.0, rear_angle - STAIR_REAR_KNEE_MAX)
                    rear_short = np.maximum(0.0, STAIR_REAR_KNEE_MIN - rear_angle) * before_third[:, None]
                    front_short = np.maximum(0.0, STAIR_FRONT_THIGH_MIN - front_angle)
                    violation = np.square(rear_excess) + np.square(rear_short) + np.square(front_short)
                    stair_posture[ids] -= np.minimum(18.0 * violation.sum(axis=1), 5.0)
                    if len(ids):
                        dq_leg = self.state[ids][:, self.dq_idx].reshape(-1, 4, 4)[:, :, :3]
                        stand_d = stair_stand[ids]
                        stair_posture[ids] += stand_d * (
                            0.8 * (touch[ids].sum(axis=1) == 4)
                            + 0.8 * np.exp(-np.square(dq_leg / 0.35).mean(axis=(1, 2)))
                            - np.minimum(0.40 * np.square(dq_leg).mean(axis=(1, 2)), 2.5)
                            - np.minimum(0.60 * np.sum(np.square(ang[ids]), axis=1), 1.5)
                        )
                        excess_dq = np.maximum(0.0, np.abs(dq_leg) - 3.5)
                        stair_posture[ids] -= np.minimum(0.12 * np.square(excess_dq).mean(axis=(1, 2)), 2.0)
                        act_diff = action[ids][:, self.leg_actions] - self.action[ids][:, self.leg_actions]
                        stair_posture[ids] -= np.minimum(0.80 * np.square(act_diff).mean(axis=1), 2.0)
                if self.cfg.stair_contact_entry:
                    down = self.state[:, self.root:self.root + 3, None] - knee_pos.transpose(0, 2, 1)
                    knee_body_z = np.einsum("ni,nik->nk", gravity, down)
                    knee_above_back = np.maximum(0.0, knee_body_z - self.stair_back_z)
                    stair_posture -= 80.0 * np.square(knee_above_back).sum(axis=1) * self.climb_blend
                terms["vx"] = np.where(stair_mask, stair_vx, terms["vx"])
                terms["vy"] = np.where(stair_mask, stair_vy, terms["vy"])
                terms["yaw"] = np.where(stair_mask, stair_yaw, terms["yaw"])
                terms["lift"] = np.where(stair_mask, stair_lift, terms["lift"])
                terms["posture"] = np.where(stair_mask, stair_posture, terms["posture"])
        else:
            n_front_land, n_rear_land = 0, 0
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
        if self.cfg.stairs and self.has_stair_sensors:
            fall_stair = (
                invalid | (rel_height < 0.32) | (tilt > 1.05)
                | ((self.state[:, self.root] > STAIR_X0 - 0.20) & (np.abs(self.state[:, self.root + 1]) > self.cfg.stair_lateral_limit))
            )
            fall = np.where(self.is_flat, fall, fall_stair)
            success = self.stair_top_success(wx, wy, wheel_bottom_z, touch, fall) if (~self.is_flat).any() else np.zeros(self.n, dtype=bool)
        else:
            success = np.zeros(self.n, dtype=bool)
        self.age += 1
        self.command_age += 1
        env_max_steps = np.where(self.is_flat, self.flat_max_steps, self.max_steps) if self.cfg.stairs else self.max_steps
        timeout = (~fall) & (~success) & (self.age >= env_max_steps)
        done = fall | timeout | success
        raw_sum = sum(terms.values())
        self.term_means = {k: float(val.mean()) for k, val in terms.items()}
        self.last_zero_clip_frac = float((raw_sum <= 0.0).mean())
        reward = np.clip(raw_sum, 0, None) - fall * 4 + success.astype(float) * 25.0
        self.action[:] = action
        settled_drive = np.abs(self.drive_vx - self.command[:, 0]) < .10
        long_active = (np.abs(self.command[:, 0]) > .30) & (self.command_age >= 25) & settled_drive
        long_rel_err = np.abs(v[:, 0] - self.command[:, 0]) / np.maximum(np.abs(self.command[:, 0]), .30)
        cur_mask = (~self.is_flat) & (self.env_stage == self.stage)
        roll_rad = np.arctan2(gravity[:, 1], -gravity[:, 2])
        boot = timeout | success
        info = dict(vx=v[:, 0], vy=v[:, 1], yaw=ang[:, 2].copy(), clearance=clearance, tilt=tilt,
                    roll=roll_rad, height=height.copy(), rel_height=rel_height.copy(),
                    fall=fall, timeout=timeout, success=success, bootstrap=boot, is_flat=self.is_flat.copy(),
                    vx_error=error[:, 0], vy_error=error[:, 1], yaw_error=yaw_error, terms=terms,
                    long_active=long_active, long_rel_err=long_rel_err,
                    climb_active=self.climb_active.copy(), mount_active=(self.mount_timer > 0.0),
                    front_land=n_front_land, rear_land=n_rear_land,
                    cur_stage_done=int((done & cur_mask).sum()),
                    cur_stage_succ=int((success & cur_mask).sum()))
        high_stairs = (~self.is_flat) & (self.env_stage >= 4)
        info.update(stair15_samples=int(high_stairs.sum()), stair15_done=int((done & high_stairs).sum()),
                    stair15_success=int((success & high_stairs).sum()),
                    follow_pair=int(follow_pair.sum()), follow_pair15=int((follow_pair & high_stairs).sum()),
                    rear_prep_steps=int(rear_prep.sum()), rear_prep_near90=int(rear_prep_near90.sum()),
                    rear_tripod_events=int((self.entry_tripod_done & ~tripod_before).sum()))
        if self.diagonal is not None:
            info["swing_ref"] = swing.copy()
            info["step_trigger"] = self.diagonal.trigger.copy() if control_targets is None else np.zeros(self.n, dtype=bool)
        if self.training and boot.any():
            info["terminal_critic"] = self.observations(noise=False, _update_hist=False)[1][boot]
        cont = ~done
        if cont.any():
            self.obs_hist[cont, 1:] = self.obs_hist[cont, :-1]
        if self.training:
            if done.any():
                self.reset(np.flatnonzero(done))
            self.command_left -= 1
            resample = ~done & (self.command_left <= 0)
            if resample.any():
                self.sample_commands(np.flatnonzero(resample))
        else:
            if done.any():
                self._hist_dirty[done] = True
        return reward.astype(np.float32), done, info
