"""D1 Max 两阶盲爬楼梯环境：保留第一层入口步态，随后右前执行橙色抬腿轨迹、左后执行紫色跟步轨迹上第二层。"""
from dataclasses import dataclass

import mujoco
import numpy as np

from rl01.d1_01_flat_pilot_env import DECIMATION, N_ACT
from rl01.d1_06_stairs_env import (  # noqa: F401 - re-export shared constants & helpers
    D1_STAIR_STAGES, N_CRITIC_OBS, N_OBS, N_STAIR_CRITIC_EXTRA,
    OmniConfig, OmniEnv, STAIR_HALF_WIDTH, STAIR_MAX_STEPS, STAIR_PITCH_RATE,
    STAIR_TREAD, STAIR_X0, TRIPOD_FLOOR_STEP_CLEARANCE, TRIPOD_MAX_PITCH_TRIM,
    build_model, mirror_obs, quat_to_R, rot180_action, rot180_obs,
)
from rl01.d1_02_champ_ik import angle_delta


@dataclass(frozen=True)
class Step2Config(OmniConfig):
    stair_step2_s: float = 0.60
    stair_step2_settle_s: float = 0.22
    stair_step2_hold_steps: int = 25


def _ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10.0 + u * (-15.0 + 6.0 * u))


class Step2StairsEnv(OmniEnv):
    """仅保留首阶与“右前重走橙色轨迹 + 左后重走紫色轨迹”第二阶上梯步态的楼梯环境。"""

    def __init__(self, num_envs, cfg=None, *, seed=0, nthread=0, visual=False, training=True,
                 world_boxes=(), stair_stage=None, stair_shape=None):
        cfg = cfg or Step2Config()
        self.step2_settle_timer = np.zeros(num_envs)
        self.step2_timer = np.zeros(num_envs)
        self.step2_done = np.zeros(num_envs, dtype=bool)
        self.step2_offsets = np.zeros((num_envs, 4, 2))
        self.step2_end_dx = np.zeros((num_envs, 4))
        self.step2_end_dz = np.zeros((num_envs, 4))
        self.step2_hold_steps = np.zeros(num_envs, dtype=int)
        super().__init__(
            num_envs, cfg, seed=seed, nthread=nthread, visual=visual,
            training=training, world_boxes=world_boxes, stair_stage=stair_stage, stair_shape=stair_shape,
        )

    def reset(self, ids):
        ids = np.atleast_1d(ids)
        super().reset(ids)
        if len(ids):
            self.step2_settle_timer[ids] = 0.0
            self.step2_timer[ids] = 0.0
            self.step2_done[ids] = False
            self.step2_offsets[ids] = 0.0
            self.step2_end_dx[ids] = 0.0
            self.step2_end_dz[ids] = 0.0
            self.step2_hold_steps[ids] = 0

    def _capture_loaded_offsets(self, ids, wheel_frames):
        root_pose = self.state[ids, self.root:self.root + 7]
        rotation = quat_to_R(root_pose[:, 3:])
        relative = wheel_frames[ids, :, :3] - root_pose[:, None, :3]
        body_feet = np.einsum("nki,nij->nkj", relative, rotation)
        return (body_feet - self.home_foot_body)[:, :, (0, 2)]

    def _step2_profile(self, t_rem, h1=None, loaded=None):
        """第二层步态：右前(FAR)重走首阶橙色轨迹，左后(RBL)重走首阶右后(RAR)紫色轨迹，左前与右后持撑。"""
        s2_s = max(float(getattr(self.cfg, "stair_step2_s", 0.60)), 1e-4)
        el = np.clip(s2_s - t_rem, 0.0, s2_s)
        u = el / s2_s
        h = np.full(len(el), 0.11) if h1 is None else h1
        offsets = np.zeros((len(el), 4, 2)) if loaded is None else loaded
        dx = offsets[:, :, 0].copy()
        dz = offsets[:, :, 1].copy()

        # 右前 (FAR, leg 1)：直接复用首阶橙色抬腿轨迹参数，从当前第1层支撑偏移继续上迈第2层(+h)
        rise_far = _ease(u / 0.34)
        plant_far = _ease((u - 0.65) / 0.35)
        reach_far = _ease((u - 0.24) / 0.52)
        peak_far = np.maximum(0.137, h + 0.031)
        dx[:, 1] += 0.155 * reach_far
        dz[:, 1] += peak_far * rise_far + (h - peak_far) * plant_far

        # 左后 (RBL, leg 2)：直接复用首阶右后(RAR)紫色地面小步轨迹参数
        rear_move = _ease((u - 0.20) / 0.70)
        dx[:, 2] += 0.11 * rear_move
        dz[:, 2] += TRIPOD_FLOOR_STEP_CLEARANCE * (_ease((u - 0.15) / 0.25) - _ease((u - 0.67) / 0.30))

        # 支撑对角左前(FBL, leg 0) + 右后(RAR, leg 3)：随步态温和前移重心
        glide = _ease(u)
        dx[:, 0] -= 0.040 * glide
        dx[:, 3] -= 0.036 * glide

        lift_far = np.clip(rise_far - plant_far, 0.0, 1.0)
        lift_rbl = np.clip(_ease((u - 0.15) / 0.25) - _ease((u - 0.67) / 0.30), 0.0, 1.0)
        cue = np.column_stack((np.zeros_like(u), lift_far, lift_rbl, np.zeros_like(u)))
        return dz[:, :2], dx[:, :2], dz[:, 2:], dx[:, 2:], cue, u

    def _update_climb_state(self, gravity, wheel_frames):
        """仅保留第一层触发与上阶流程，并在稳脚后衔接第二层“右前橙色 + 左后紫色”轨迹。"""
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
        trig_both = trig_both | trig_single | trig_pitch

        if trig_both.any():
            tb = np.flatnonzero(trig_both)
            lead = np.ones(len(tb), dtype=int)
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
            self.mount_far_prev_z[tb] = wheel_frames[tb, lead, 2]
            self.mount_retry[tb] = False
            self.post_mount_rar[tb] = False
            self.mount_next_pair[tb] = 0
            self.step2_settle_timer[tb] = 0.0
            self.step2_timer[tb] = 0.0
            self.step2_done[tb] = False
            self.step2_hold_steps[tb] = 0
            self.phase[tb] = 0.0
            self.was_moving[tb] = True
            self.pend_legs[tb] = False
            self.pend_age[tb] = 0
            self.flat_settle_t[tb] = 0.0

        self.post_mount_t[:] = 0.0
        was_mounting = self.mount_timer > 0.0
        if was_mounting.any():
            tp_m, t_far_m, _ = self._mount_splits()
            ms = max(self.cfg.stair_mount_s, 1e-4)
            el_m = np.clip(ms - self.mount_timer, 0.0, ms)
            slow_retry = self.mount_retry & (el_m >= tp_m) & (el_m < tp_m + t_far_m)
            mount_dt = np.where(slow_retry, 0.45 * self.dt, self.dt)
            u_far_m = np.clip((el_m - tp_m) / max(t_far_m, 1e-4), 0.0, 1.0)
            meas_m = was_mounting & (el_m >= tp_m) & (el_m < tp_m + t_far_m) & (u_far_m >= 0.78)
            prep = was_mounting & (el_m < tp_m)
            if prep.any():
                measured = self._capture_loaded_offsets(np.flatnonzero(prep), wheel_frames)
                self.mount_impact_dz[trig_both] = measured[trig_both[prep], :, 1]
                measured[:, :, 1] = 0.25 * measured[:, :, 1] + 0.75 * self.mount_impact_dz[prep]
                self.mount_loaded_offsets[prep] = measured
            if meas_m.any():
                lead, other = self.mount_lead, 1 - self.mount_lead
                ids = np.arange(self.n)
                far_z = wheel_frames[ids, lead, 2]
                rise = far_z - wheel_frames[ids, other, 2]
                settled = (rise > 0.035) & (np.abs(far_z - self.mount_far_prev_z) < 0.10 * self.dt)
                x_lead = (wheel_frames[ids, lead, :2] * self.entry_forward).sum(axis=1)
                settled &= x_lead >= self.entry_edge - 0.012
                if self.touch_sensor >= 0:
                    settled &= self.sensors[ids, -1, self.touch_sensor + lead] > 1.0
                self.mount_far_settled[meas_m] = np.where(settled[meas_m], self.mount_far_settled[meas_m] + 1, 0)
                planted = meas_m & (self.mount_far_settled >= 2)
                self.mount_step1_h[planted] = np.clip(rise[planted], 0.05, 0.165)
                end_of_swing = el_m + mount_dt >= tp_m + t_far_m
                waiting = meas_m & ~planted & end_of_swing & (self.mount_far_wait < 0.30)
                self.mount_far_wait[waiting] += self.dt
                self.mount_timer[waiting] += mount_dt[waiting]
                missed = meas_m & ~planted & end_of_swing & ~waiting
                if missed.any():
                    abort = missed & self.mount_retry
                    self.mount_timer[abort] = 0.0
                    self.climb_active[abort] = False
                    was_mounting[abort] = False
                    missed &= ~abort
                    retry = np.flatnonzero(missed)
                    self.mount_retry[retry] = True
                    self.mount_step1_h[retry] = 0.15
                    self.mount_timer[retry] = ms - max(0.0, tp_m - 0.16)
                    self.mount_far_wait[retry] = 0.0
                    self.mount_far_settled[retry] = 0
            self.mount_far_prev_z[was_mounting] = wheel_frames[was_mounting, self.mount_lead[was_mounting], 2]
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
                self.step2_settle_timer[md] = float(getattr(self.cfg, "stair_step2_settle_s", 0.22))
                self.phase[md] = 0.0
                self.was_moving[md] = True

        # 第一层完成后先等右后(RAR)稳稳踏地，再进入第二层“右前橙色 + 左后紫色”
        settling = self.climb_active & (self.mount_timer <= 0.0) & (self.step2_settle_timer > 0.0)
        if settling.any():
            self.step2_settle_timer[settling] = np.maximum(0.0, self.step2_settle_timer[settling] - self.dt)
            rar_grounded = np.abs(wheel_frames[:, 3, 2] - self.entry_ground) < 0.025
            if self.touch_sensor >= 0:
                rar_grounded &= (self.sensors[:, -1, self.touch_sensor] > 1.0) & (self.sensors[:, -1, self.touch_sensor + 3] > 1.0)
            elapsed_settle = float(getattr(self.cfg, "stair_step2_settle_s", 0.22)) - self.step2_settle_timer
            settle_done = settling & ((self.step2_settle_timer <= 0.0) | ((elapsed_settle >= 0.12) & rar_grounded))
            if settle_done.any():
                go = np.flatnonzero(settle_done)
                self.step2_settle_timer[go] = 0.0
                self.step2_offsets[go] = self._capture_loaded_offsets(go, wheel_frames)
                self.step2_timer[go] = float(getattr(self.cfg, "stair_step2_s", 0.60))
                self.wheel_lock_q[go] = self.state[np.ix_(go, self.wheel_q_idx)]
                self.phase[go] = 0.59
                self.was_moving[go] = True

        was_step2 = self.climb_active & (self.step2_timer > 0.0)
        if was_step2.any():
            s2_s = max(float(getattr(self.cfg, "stair_step2_s", 0.60)), 1e-4)
            self.step2_timer[was_step2] = np.maximum(0.0, self.step2_timer[was_step2] - self.dt)
            u_s2 = np.clip((s2_s - self.step2_timer[was_step2]) / s2_s, 0.0, 0.999)
            self.phase[was_step2] = 0.59 + 0.41 * u_s2
            step2_finish = was_step2 & (self.step2_timer <= 0.0)
            if step2_finish.any():
                s2d = np.flatnonzero(step2_finish)
                dz_f2, dx_f2, dz_r2, dx_r2, _, _ = self._step2_profile(
                    np.zeros(len(s2d)), h1=self.mount_step1_h[s2d], loaded=self.step2_offsets[s2d],
                )
                self.step2_end_dx[s2d, :2] = dx_f2
                self.step2_end_dx[s2d, 2:] = dx_r2
                self.step2_end_dz[s2d, :2] = dz_f2
                self.step2_end_dz[s2d, 2:] = dz_r2
                self.step2_done[s2d] = True
                self.wheel_lock_q[s2d] = self.state[np.ix_(s2d, self.wheel_q_idx)]
                self.phase[s2d] = 0.0

        self.climb_blend[:] = np.where(self.climb_active, np.minimum(1.0, self.climb_blend + self.dt / 0.10), 0.0)
        if self.touch_sensor >= 0:
            front = wheel_frames[:, :2, :3]
            forward_x = np.einsum("nki,ni->nk", front[:, :, :2], self.entry_forward)
            touch = self.sensors[:, -1, self.touch_sensor:self.touch_sensor + 2] > 1.0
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

    def observations(self, noise=True, _update_hist=True):
        v, ang, gravity = self.body_state()
        tap = np.zeros((self.n, 4))
        phase_mask = np.ones((self.n, 1))
        moving = self._sync_free_phase()
        phase_mask = moving[:, None]
        _, _, tap = self._free_gait_cue()
        mounting = self.climb_active & (self.mount_timer > 0.0)
        if mounting.any():
            _, _, _, _, s_mount, _, _ = self._mount_profile(self.mount_timer[mounting], lead=self.mount_lead[mounting])
            tap[mounting] = s_mount
            phase_mask[mounting] = 0.0
        post_mount = self.climb_active & (self.mount_timer <= 0.0)
        if post_mount.any():
            tap[post_mount] = 0.0
            phase_mask[post_mount] = 0.0
            step2ing = post_mount & (self.step2_timer > 0.0)
            if step2ing.any():
                _, _, _, _, s_step2, _ = self._step2_profile(
                    self.step2_timer[step2ing], h1=self.mount_step1_h[step2ing], loaded=self.step2_offsets[step2ing],
                )
                tap[step2ing] = s_step2
        self.tap_heading_error[:] = np.clip(angle_delta(self.heading_target, self.measured_yaw()), -.5, .5)
        phase = 2 * np.pi * self.phase
        phase_feats = np.column_stack((np.sin(phase), np.cos(phase))) * phase_mask
        eff_cmd = self._effective_command()
        obs_clean = np.column_stack((ang * .3, gravity, eff_cmd, self.state[:, self.q_idx] - self.home_leg_q,
                                     self.state[:, self.dq_idx] * self.dq_scale, self.action, phase_feats,
                                     tap, self.tap_heading_error)).astype(np.float32)
        critic = np.column_stack((obs_clean, v, self.state[:, self.root + 2])).astype(np.float32)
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
            critic, scan, self.climb_blend.astype(np.float32)[:, None], mount_f, self.last_push_xy.astype(np.float32),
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
            hist_tmp = self.obs_hist.copy()
            hist_tmp[:, 0] = obs
            actor_obs = hist_tmp[:, self.obs_taps, :].reshape(self.n, -1).astype(np.float32)
        return actor_obs, critic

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
        turn_w = 1.0
        activity = np.clip(np.maximum(np.abs(vy) / .08, (np.abs(wz) / .12) * turn_w), 0., 1.)
        lat_dom = np.abs(vy) >= np.abs(wz) * .25
        foot_vy = 2.5 * vy[:, None] + 1.25 * wz[:, None] * self.foot_xy[None, :, 0]
        dy = np.clip(foot_vy * .20, -.085, .085) * prog * activity[:, None]
        turn_lift = np.interp(np.abs(wz), [.05, .20, .35, .52], [.015, .022, .030, .036])
        lift = np.where(lat_dom, .032, turn_lift) * activity
        partner_sin = np.sin(np.pi * u[:, [1, 0, 3, 2]]) * swing[:, [1, 0, 3, 2]]
        dz = lift[:, None] * shape - .005 * activity[:, None] * partner_sin
        dx_c = np.zeros_like(dz)
        dy_c = dy
        dz_c = dz

        # 仅保留：1) 第一层(mount_timer) 2) 短暂稳脚(step2_settle_timer) 3) 第二层右前橙色+左后紫色(step2_timer) 4) 到位保持(step2_done)
        mounting = self.climb_active & (self.mount_timer > 0.0)
        settling = self.climb_active & (~mounting) & (self.step2_settle_timer > 0.0)
        step2ing = self.climb_active & (~mounting) & (~settling) & (self.step2_timer > 0.0)
        holding2 = self.climb_active & (~mounting) & (~settling) & (~step2ing)
        if self.climb_active.any():
            stair_dx = np.zeros_like(dz)
            stair_dz = np.zeros_like(dz)
            stair_dy = np.zeros_like(dy)
            if mounting.any():
                dz_f_m, dx_f_m, dz_r_m, dx_r_m, _, _, _ = self._mount_profile(
                    self.mount_timer[mounting], h1=self.mount_step1_h[mounting],
                    loaded=self.mount_loaded_offsets[mounting], lead=self.mount_lead[mounting],
                )
                stair_dz[mounting, :2] = dz_f_m
                stair_dz[mounting, 2:] = dz_r_m
                stair_dx[mounting, :2] = dx_f_m
                stair_dx[mounting, 2:] = dx_r_m
                prep, lead_s, follow = self._mount_splits()
                t_rar = self.cfg.stair_mount_s - self.mount_timer - prep - lead_s
                rar_step = mounting & (t_rar > 0.0)
                if rar_step.any():
                    u_rar = np.clip(t_rar[rar_step] / max(follow, self.dt), 0.0, 1.0)
                    rotation = quat_to_R(self.state[rar_step, self.root + 3:self.root + 7])
                    floor_z = self.entry_ground[rar_step] + TRIPOD_FLOOR_STEP_CLEARANCE * np.sin(np.pi * u_rar)**2
                    base_z = self.state[rar_step, self.root + 2]
                    aim_x = self.home_foot_body[3, 0] + stair_dx[rar_step, 3]
                    z_body = (floor_z - base_z - rotation[:, 2, 0] * aim_x
                              - rotation[:, 2, 1] * self.home_foot_body[3, 1]) / np.maximum(rotation[:, 2, 2], 0.5)
                    blend = np.clip(u_rar / 0.20, 0.0, 1.0) * 0.80
                    stair_dz[rar_step, 3] += blend * (z_body - self.home_foot_body[3, 2] - stair_dz[rar_step, 3])
            if settling.any():
                stair_dx[settling] = self.mount_end_dx[settling]
                stair_dz[settling] = self.mount_end_dz[settling]
                rotation = quat_to_R(self.state[settling, self.root + 3:self.root + 7])
                floor_z = self.entry_ground[settling]
                base_z = self.state[settling, self.root + 2]
                aim_x = self.home_foot_body[3, 0] + stair_dx[settling, 3]
                z_body = (floor_z - base_z - rotation[:, 2, 0] * aim_x
                          - rotation[:, 2, 1] * self.home_foot_body[3, 1]) / np.maximum(rotation[:, 2, 2], 0.5)
                stair_dz[settling, 3] += 0.80 * (z_body - self.home_foot_body[3, 2] - stair_dz[settling, 3])
            if step2ing.any():
                dz_f2, dx_f2, dz_r2, dx_r2, _, u_s2 = self._step2_profile(
                    self.step2_timer[step2ing], h1=self.mount_step1_h[step2ing], loaded=self.step2_offsets[step2ing],
                )
                stair_dz[step2ing, :2] = dz_f2
                stair_dz[step2ing, 2:] = dz_r2
                stair_dx[step2ing, :2] = dx_f2
                stair_dx[step2ing, 2:] = dx_r2
                # 左后(RBL, leg 2)同步沿世界地面高度执行紫色弧线（同首阶右后RAR公式）
                rotation = quat_to_R(self.state[step2ing, self.root + 3:self.root + 7])
                floor_z = self.entry_ground[step2ing] + TRIPOD_FLOOR_STEP_CLEARANCE * np.sin(np.pi * u_s2)**2
                base_z = self.state[step2ing, self.root + 2]
                aim_x = self.home_foot_body[2, 0] + stair_dx[step2ing, 2]
                z_body = (floor_z - base_z - rotation[:, 2, 0] * aim_x
                          - rotation[:, 2, 1] * self.home_foot_body[2, 1]) / np.maximum(rotation[:, 2, 2], 0.5)
                blend = np.clip(u_s2 / 0.20, 0.0, 1.0) * 0.80
                stair_dz[step2ing, 2] += blend * (z_body - self.home_foot_body[2, 2] - stair_dz[step2ing, 2])
            if holding2.any():
                stair_dx[holding2] = self.step2_end_dx[holding2]
                stair_dz[holding2] = self.step2_end_dz[holding2]
                rotation = quat_to_R(self.state[holding2, self.root + 3:self.root + 7])
                floor_z = self.entry_ground[holding2]
                base_z = self.state[holding2, self.root + 2]
                aim_x = self.home_foot_body[2, 0] + stair_dx[holding2, 2]
                z_body = (floor_z - base_z - rotation[:, 2, 0] * aim_x
                          - rotation[:, 2, 1] * self.home_foot_body[2, 1]) / np.maximum(rotation[:, 2, 2], 0.5)
                stair_dz[holding2, 2] += 0.80 * (z_body - self.home_foot_body[2, 2] - stair_dz[holding2, 2])

            cb = self.climb_blend[:, None]
            dx_c = cb * stair_dx
            dy_c = (1.0 - cb) * dy + cb * stair_dy
            dz_c = (1.0 - cb) * dz + cb * stair_dz
            pitch = np.arcsin(np.clip(-gravity[:, 0], -1.0, 1.0))
            trim = np.clip(0.22 * (self.stair_pitch_reference - pitch), 0.0, TRIPOD_MAX_PITCH_TRIM) * self.stair_pitch_blend * ~mounting
            swing_pitch = np.zeros((self.n, 4), dtype=bool)
            swing_pitch[step2ing, 1] = True
            swing_pitch[step2ing, 2] = True
            rear_trim = np.where(settling | step2ing, np.minimum(trim, 0.006), trim)
            dz_c[:, 2:] += rear_trim[:, None] * ~swing_pitch[:, 2:]
            dz_c[:, :2] -= (0.55 * trim)[:, None] * ~swing_pitch[:, :2]

        turning_cmd = (np.abs(wz) > .03) & (np.abs(vy) < .03) & (~self.climb_active)
        limit = np.radians(self.cfg.twist_limit_deg)
        twist_active = turning_cmd & ~self.turn_stepping
        unwind = (self.turn_stepping & (self.step_blend >= .50)) | (np.abs(vy) > .03) | self.climb_active
        self.yaw_twist[:] = np.where(
            twist_active,
            np.clip(self.yaw_twist + .80 * wz * self.dt, -limit, limit),
            np.where(unwind, self.yaw_twist * np.exp(-self.dt / .14), self.yaw_twist),
        )
        self.yaw_twist[np.abs(self.yaw_twist) < 1e-4] = 0.0
        self.step_blend[:] = np.where(
            np.abs(vy) > .03, 1.0, np.where(self.turn_stepping, np.minimum(1.0, self.step_blend + self.dt / .10), 0.0),
        )
        q_twist, _ = self._twist_ref(self.yaw_twist)
        c = np.broadcast_to(self.champ_ik.home_center, (self.n, 4, 3)).copy()
        step_w = np.where(self.climb_blend[:, None] > 0.01, 1.0, self.step_blend[:, None])
        c[:, :, 0] += np.clip(dx_c, -0.30, 0.24)
        c[:, :, 2] += np.clip(dz_c * step_w, -0.08, 0.34)
        dq_step = (self.champ_ik.solve(c) + self.champ_ik.home_correction) - self.home_leg_q.reshape(1, 4, 3)
        dq_step[:, :, 0] += (dy_c * step_w) / (-self.champ_ik.home_center[None, :, 2])
        q_base = q_twist + dq_step

        self.phase[:] = np.where(moving & (~self.climb_active), (self.phase + self.dt * 2.2727) % 1.0,
                                 np.where(self.climb_active, self.phase, 0.0))
        yaw_now = self.measured_yaw()
        next_heading = angle_delta(self.heading_target + self.command[:, 2] * self.dt, 0.0)
        rolling_turn = ((np.abs(vx) >= .15) | (np.abs(v_body[:, 0]) >= .25)) & (np.abs(wz) > .03)
        self.heading_target[:] = angle_delta(np.where(rolling_turn, yaw_now, next_heading), 0.0)
        vx_tgt = np.where(self.climb_active, np.clip(vx, -0.60, self.cfg.stair_max_vx), vx)
        delta_vx = vx_tgt - self.drive_vx
        accelerating = (vx_tgt * self.drive_vx >= 0) & (np.abs(vx_tgt) > np.abs(self.drive_vx))
        ramp = np.where(accelerating, 4.0 * self.dt, 5.5 * self.dt)
        self.drive_vx += np.clip(delta_vx, -ramp, ramp)
        speed_mag = np.maximum(np.abs(self.drive_vx), np.abs(v_body[:, 0]))
        stop_cmd = (np.abs(vx) < .03) & (np.abs(vy) < .03) & (np.abs(wz) < .03)
        reversing_cmd = (vx * v_body[:, 0] < -.05) & (np.abs(v_body[:, 0]) > .20)
        braking_now = (stop_cmd & (np.abs(v_body[:, 0]) > .15)) | reversing_cmd
        straight_rolling = (np.abs(vx) > .03) & (np.abs(vy) < .03) & (np.abs(wz) < .03)
        moving_turn = (np.abs(vx) > .03) & (np.abs(vy) < .03) & (np.abs(wz) > .03)
        abad_s = np.where((np.abs(vy) > .03) | braking_now, .24, np.where(straight_rolling, .12, np.where(moving_turn, .13, .16)))
        hk_s = .14 + 0.06 * self.climb_blend
        hk_s = np.where(mounting, 0.14, hk_s)
        abad_s = abad_s * (1.0 - self.climb_blend) + 0.18 * self.climb_blend
        leg_scale = np.stack([abad_s, np.full_like(abad_s, hk_s), np.full_like(abad_s, hk_s)] * 4, axis=1)
        self.ctrl[:, self.leg_ids] = q_base.reshape(-1, 12) + leg_scale * action[:, self.leg_actions]
        if self.climb_active.any():
            ids = np.flatnonzero(self.climb_active)
            target = self.ctrl[np.ix_(ids, self.leg_ids)].reshape(-1, 4, 3)
            abd = np.clip(target[:, :, 0], -0.70, 0.70)
            cosine = np.cos(abd)
            knee_z = self.knee_base_z + np.sin(abd) * self.knee_side_y + cosine * self.knee_hip_z
            knee_limit = (knee_z - (self.stair_back_z - 0.020)) / (cosine * self.knee_thigh_length)
            hip_limit = np.arccos(np.clip(knee_limit, -1.0, 1.0))
            target[:, :, 1] = np.clip(target[:, :, 1], -hip_limit, hip_limit)
            self.ctrl[np.ix_(ids, self.leg_ids)] = target.reshape(-1, 12)

        pure_turn = (np.abs(wz) > .03) & (np.abs(vx) < .05) & (np.abs(vy) < .05)
        drive_arc = np.clip(np.abs(vx) / .30, 0., 1.)
        step_track = .215 + .72 * np.clip(np.abs(self.drive_vx) / 3.5, 0., 1.)
        eff_track = np.where(self.turn_stepping, step_track, .215)[:, None]
        wheel_ff = (self.drive_vx[:, None] + drive_arc[:, None] * self.command[:, 2:3] * eff_track * np.array([-1., 1., -1., 1.])) / self.radius
        cruise_scale = 2.4 + 2.4 * np.clip((speed_mag - .30) / 2.50, 0., 1.)
        brake_scale = 2.4 + 12.6 * np.clip((speed_mag - .15) / 2.20, 0., 1.)
        wheel_scale = np.where(pure_turn, .9, np.where(braking_now, brake_scale, cruise_scale))[:, None]

        # 轮刹控制：首阶(FAR, FBL, RAR)与第二层(FAR, RBL)摆腿解锁，其余支撑轮锁死
        q_w = self.state[:, self.wheel_q_idx]
        tp_w, t_far_w, _ = self._mount_splits()
        el_w = np.clip(self.cfg.stair_mount_s - self.mount_timer, 0.0, self.cfg.stair_mount_s)
        in_prep_w = mounting & (el_w < tp_w)
        in_far_w = mounting & (el_w >= tp_w) & (el_w < tp_w + t_far_w)
        in_fbl_w = mounting & (el_w >= tp_w + t_far_w)
        u_follow = (el_w - tp_w - t_far_w) / max(self._mount_splits()[2], self.dt)
        air_w = np.column_stack((in_fbl_w, in_far_w, np.zeros(self.n, dtype=bool), np.zeros(self.n, dtype=bool)))
        air_w[:, 3] |= in_fbl_w & (u_follow > 0.15) & (u_follow < 0.97)
        if step2ing.any():
            s2_s = max(float(getattr(self.cfg, "stair_step2_s", 0.60)), 1e-4)
            u_s2 = np.clip((s2_s - self.step2_timer[step2ing]) / s2_s, 0.0, 1.0)
            air_w[step2ing, 1] = u_s2 < 0.90
            air_w[step2ing, 2] = (u_s2 > 0.15) & (u_s2 < 0.97)
        relock = air_w | in_prep_w[:, None] * np.array([[False, False, True, True]])
        self.wheel_lock_q[relock] = q_w[relock]
        lock_ctrl = np.clip(-16.0 * (q_w - self.wheel_lock_q), -15.0, 15.0)
        lock_ctrl = np.where(air_w, 0.0, lock_ctrl)
        if in_prep_w.any():
            u_p = el_w[in_prep_w] / tp_w
            ramp_p = np.clip((1.0 - u_p) / 0.30, 0.0, 1.0)
            rear_vx = np.clip(vx[in_prep_w], 0.0, 0.16) * ramp_p
            lock_ctrl[in_prep_w, 2:] = rear_vx[:, None] / self.radius
        wheel_ff = wheel_ff * (1.0 - self.climb_blend[:, None]) + lock_ctrl * self.climb_blend[:, None]
        wheel_scale = wheel_scale * (1.0 - self.climb_blend[:, None])
        self.ctrl[:, self.wheel_ids] = np.clip(
            wheel_ff + wheel_scale * action[:, 3::4], -self.cfg.wheel_speed_limit, self.cfg.wheel_speed_limit,
        )
        return np.stack((dx_c, dy_c, dz_c), axis=-1)

    def stair_top_success(self, wx, wy, wz_bot, touch, fall):
        """只训练到第二层：右前(FAR)稳踩第2层，左前(FBL)在第1层，两后轮落地。"""
        if not self.has_stair_sensors:
            return np.zeros(self.n, dtype=bool)
        hs = np.array([self.stair_stages[i][0] for i in self.env_stage])
        far_on_2 = (
            touch[:, 1]
            & (wx[:, 1] >= STAIR_X0 + STAIR_TREAD - 0.015)
            & (wx[:, 1] < STAIR_X0 + 2.0 * STAIR_TREAD + 0.04)
            & (np.abs(wz_bot[:, 1] - 2.0 * hs) < 0.040)
        )
        fbl_on_1p = touch[:, 0] & (wx[:, 0] >= STAIR_X0 - 0.015) & (wz_bot[:, 0] >= hs - 0.040)
        rear_on_floor = touch[:, 2] & touch[:, 3] & (np.abs(wz_bot[:, 2]) < 0.040) & (np.abs(wz_bot[:, 3]) < 0.040)
        good = (~self.is_flat) & self.step2_done & (~fall) & far_on_2 & fbl_on_1p & rear_on_floor & (np.abs(wy) < STAIR_HALF_WIDTH).all(axis=1)
        self.step2_hold_steps[:] = np.where(good, self.step2_hold_steps + 1, 0)
        return self.step2_hold_steps >= int(getattr(self.cfg, "stair_step2_hold_steps", 25))

    def step(self, action, *, control_targets=None, external_wrench=None):
        before_far2 = self.landed_level[:, 1] >= 2
        raw_action = np.asarray(action, dtype=np.float32)
        action = np.clip(raw_action, -1, 1)
        if control_targets is None:
            self.free_controls(action)
        else:
            self.ctrl[:] = control_targets
        self.last_push_xy[:] = 0.0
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
        wheel_frames = self.sensors[:, -1, self.wheel_sensor:self.wheel_sensor + 28].reshape(self.n, 4, 7)
        qx, qy = wheel_frames[:, :, 4], wheel_frames[:, :, 5]
        axis_z = np.clip(np.abs(1 - 2 * (qx**2 + qy**2)), 0, 1)
        support = self.radius * np.sqrt(1 - axis_z**2) + self.half_width * axis_z
        wheel_bottom_z = np.nan_to_num(wheel_frames[:, :, 2] - support)
        self._update_climb_state(gravity, wheel_frames)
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

        heading_error = angle_delta(self.heading_target, self.measured_yaw())
        self.tap_heading_error[:] = np.clip(heading_error, -.5, .5)
        cmd_vx = np.where(self.climb_active, np.clip(self.command[:, 0], -0.60, self.cfg.stair_max_vx), self.drive_vx)
        target_vx = np.where(self.step2_done, 0.0, cmd_vx)
        error = np.column_stack((v[:, 0] - target_vx, v[:, 1] - self.command[:, 1]))
        yaw_error = ang[:, 2] - self.command[:, 2]

        q_ref = self.home_leg_q.reshape(1, 4, 3)
        q_dev = self.state[:, self.q_idx].reshape(self.n, 4, 3) - q_ref
        rotation = quat_to_R(self.state[:, self.root + 3:self.root + 7])
        base_pos = self.state[:, self.root:self.root + 3]
        foot_body = np.einsum("nji,nkj->nki", rotation, wheel_frames[:, :, :3] - base_pos[:, None, :])
        foot_dy = foot_body[:, :, 1] - self.home_foot_body[None, :, 1]
        w_f_diff = foot_dy[:, 0] - foot_dy[:, 1]
        w_r_diff = foot_dy[:, 2] - foot_dy[:, 3]
        w_max_err = np.maximum(np.abs(w_f_diff), np.abs(w_r_diff))

        terms = {
            "vx": 4.0 * np.exp(-np.square(error[:, 0] / 0.20)),
            "vy": 1.2 * np.exp(-np.square(error[:, 1] / 0.10)),
            "yaw": 1.2 * np.exp(-np.square(yaw_error / 0.14)) + 1.2 * np.exp(-np.square(heading_error / 0.08)),
            "lift": np.exp(-np.square(clearance / 0.015)).mean(axis=1),
            "posture": -4.0 * tilt**2,
            "smooth": (
                -.06 * np.square(action - self.action).mean(axis=1)
                - .015 * np.square(action).mean(axis=1)
                - .60 * np.square(np.maximum(0., np.abs(raw_action) - 1.)).mean(axis=1)
            ),
        }
        n_front_land, n_rear_land = 0, 0
        if self.has_stair_sensors:
            touch = self.sensors[:, -1, self.touch_sensor:self.touch_sensor + 4] > 1.0
            land_rew, n_front_land, n_rear_land, _ = self.stair_landing_reward(wx, wy, wheel_bottom_z, touch)
            far2_bonus = 3.0 * ((self.landed_level[:, 1] >= 2) & ~before_far2)
            knee_pos = self.sensors[:, -1, self.knee_sensor:self.knee_sensor + 12].reshape(self.n, 4, 3)
            kground = np.minimum(
                self.terrain_height(knee_pos[:, :, 0], knee_pos[:, :, 1]),
                np.maximum(0.0, np.floor((knee_pos[:, :, 2] + 0.02) / hs) * hs),
            )
            knee_clr = knee_pos[:, :, 2] - kground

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
            settling = self.climb_active & (~mounting) & (self.step2_settle_timer > 0.0)
            step2ing = self.climb_active & (~mounting) & (~settling) & (self.step2_timer > 0.0)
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

            s2_s = max(float(getattr(self.cfg, "stair_step2_s", 0.60)), 1e-4)
            u_s2 = np.clip((s2_s - self.step2_timer) / s2_s, 0.0, 1.0)
            sw_step2 = np.zeros((self.n, 4), dtype=bool)
            sw_step2[:, 1] = step2ing & (u_s2 < 0.90)
            sw_step2[:, 2] = step2ing & (u_s2 > 0.15) & (u_s2 < 0.97)
            h_next_2 = np.minimum(ns * hs[:, 0], 2.0 * hs[:, 0])
            h_orig_1 = hs[:, 0]
            h_peak_2 = h_next_2 + 0.042
            tgt_far2 = np.where(
                u_s2 < 0.24,
                h_orig_1 + (h_peak_2 - h_orig_1) * np.sin(0.5 * np.pi * u_s2 / 0.24),
                np.where(
                    u_s2 < 0.56,
                    h_peak_2 - 0.008 * ((u_s2 - 0.24) / 0.32),
                    h_next_2 + 0.034 * np.cos(0.5 * np.pi * np.clip((u_s2 - 0.56) / 0.44, 0.0, 1.0)),
                ),
            )
            tgt_rbl2 = self.entry_ground - self.radius + TRIPOD_FLOOR_STEP_CLEARANCE * np.sin(np.pi * u_s2)**2

            stair_swing = np.where(mounting[:, None], sw_mount, sw_step2)
            tgt_world_z = fground.copy()
            tgt_world_z[mounting] = tgt_mount_w[mounting]
            tgt_world_z[step2ing, 1] = tgt_far2[step2ing]
            tgt_world_z[step2ing, 2] = tgt_rbl2[step2ing]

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
            lead_z = wheel_bottom_z[:, 1]
            other_z = wheel_bottom_z[:, 0]
            lead_lift = (lead_z > other_z + 0.025) * mounting * in_lift_all * (u_l_all < 0.50)
            lead_plant = (touch[:, 1] & (lead_z > hs[:, 0] - 0.04) & (other_z < 0.04)) * mounting * in_lift_all * ((u_l_all >= 0.35) & (u_l_all < 0.65))
            far2_progress = step2ing * (wx[:, 1] >= STAIR_X0 + STAIR_TREAD - 0.015) * (wheel_bottom_z[:, 1] > 2.0 * hs[:, 0] - 0.04)
            far2_hold = self.step2_done * (touch[:, 1] & (wx[:, 1] >= STAIR_X0 + STAIR_TREAD - 0.015) & (np.abs(wheel_bottom_z[:, 1] - 2.0 * hs[:, 0]) < 0.04))
            terms["lift"] = (
                2.4 * st_sw_score * (st_has_sw | (~mounting)) + 1.0 * st_st_score
                + 0.7 * lead_lift + 1.0 * lead_plant + 1.2 * far2_progress + 1.6 * far2_hold - riser_stall_pen
            )
            hold_bonus = (
                4.5 * np.exp(-np.square(v[:, 0] / 0.06)) * np.exp(-np.square(v[:, 1] / 0.06))
                - 4.0 * (np.square(v[:, 0]) + np.square(v[:, 1]))
            )
            move_vx = (
                4.0 * np.exp(-np.square((v[:, 0] - target_vx) / 0.20))
                + 2.5 * np.exp(-np.square((v[:, 0] - target_vx) / 0.45))
                + 2.5 * np.clip(v[:, 0] / np.maximum(target_vx, 0.25), -0.5, 1.0) * (target_vx > 0.08)
            )
            terms["vx"] = np.where(self.step2_done, hold_bonus, move_vx) + land_rew + far2_bonus
            terms["vy"] = (
                1.2 * np.exp(-np.square((v[:, 1] - self.command[:, 1]) / 0.10))
                - 1.5 * np.square(self.state[:, self.root + 1]) * (self.state[:, self.root] > STAIR_X0 - 0.25)
            )
            terms["yaw"] = (
                1.2 * np.exp(-np.square(yaw_error / 0.14)) + 1.2 * np.exp(-np.square(heading_error / 0.08))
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
            rp_rate_sq = np.sum(np.square(ang[:, :2]), axis=1)
            crouch_avg = 0.5 * (getattr(self.cfg, "stair_crouch_f", 0.110) + getattr(self.cfg, "stair_crouch_r", 0.120))
            height_err = rel_height - (0.553 - crouch_avg * self.climb_blend)
            stair_posture = (
                0.8 * np.exp(-np.square(roll_now / 0.07))
                + 0.7 * np.exp(-np.square(pitch_err / 0.08))
                + 0.6 * np.exp(-rp_rate_sq / 0.35)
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
                pitch_score = np.exp(-np.square((pitch_now - self.stair_pitch_reference) / 0.18))
                stair_posture += self.cfg.stair_pitch_reward_weight * self.stair_pitch_blend * (pitch_score - 1.0)
            down = self.state[:, self.root:self.root + 3, None] - knee_pos.transpose(0, 2, 1)
            knee_body_z = np.einsum("ni,nik->nk", gravity, down)
            knee_above_back = np.maximum(0.0, knee_body_z - self.stair_back_z)
            stair_posture -= 80.0 * np.square(knee_above_back).sum(axis=1) * self.climb_blend
            terms["posture"] = stair_posture
            fall = (
                invalid | (rel_height < 0.32) | (tilt > 1.05)
                | ((self.state[:, self.root] > STAIR_X0 - 0.20) & (np.abs(self.state[:, self.root + 1]) > self.cfg.stair_lateral_limit))
            )
            success = self.stair_top_success(wx, wy, wheel_bottom_z, touch, fall)
        else:
            fall = invalid | (height < .37) | (tilt > .68)
            success = np.zeros(self.n, dtype=bool)

        self.age += 1
        self.command_age += 1
        timeout = (~fall) & (~success) & (self.age >= self.max_steps)
        done = fall | timeout | success
        raw_sum = sum(terms.values())
        self.term_means = {k: float(val.mean()) for k, val in terms.items()}
        self.last_zero_clip_frac = float((raw_sum <= 0.0).mean())
        reward = np.clip(raw_sum, 0, None) - fall * 4 + success.astype(float) * 25.0
        self.action[:] = action
        roll_rad = np.arctan2(gravity[:, 1], -gravity[:, 2])
        boot = timeout | success
        info = dict(
            vx=v[:, 0], vy=v[:, 1], yaw=ang[:, 2].copy(), clearance=clearance, tilt=tilt,
            roll=roll_rad, height=height.copy(), rel_height=rel_height.copy(),
            fall=fall, timeout=timeout, success=success, bootstrap=boot, is_flat=self.is_flat.copy(),
            vx_error=error[:, 0], vy_error=error[:, 1], yaw_error=yaw_error, terms=terms,
            climb_active=self.climb_active.copy(), mount_active=(self.mount_timer > 0.0),
            front_land=n_front_land, rear_land=n_rear_land,
        )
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
