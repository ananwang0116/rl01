"""D1 Max 盲爬楼梯 + 平地全向 PPO 训练（独立于 d1_03/d1_04 平地全向主干）。"""
import argparse
from collections import deque
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch

from rl01.d1_01_flat_pilot_env import JOINT_NAMES, N_ACT, mirror_action
from rl01.d1_06_stairs_env import (
    D1_STAIR_STAGES, N_CRITIC_OBS, N_OBS, N_STAIR_CRITIC_EXTRA,
    OmniConfig, OmniEnv, mirror_obs, rot180_action, rot180_obs,
)
from rl01.base_02_ppo import ActorCritic, PPO

TASK = "d1-max-omni-v2"
CHAMP_TASK = "d1-max-omni-champ-v1"
FREE_TASK = "d1-max-omni-free-v1"
STAIR_TASK = "d1-max-stairs-omni-v1"
HIDDEN = (192, 128, 64)
SPEED_LADDER = (.65, 1., 1.5, 2., 2.6, 3., 3.5)


class MirroredActor(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, obs):
        return .5 * (self.network(obs) + mirror_action(self.network(mirror_obs(obs))))


def task_name(cfg):
    if getattr(cfg, "stairs", False):
        return STAIR_TASK
    if getattr(cfg, "free_gait", False):
        return FREE_TASK
    return CHAMP_TASK if getattr(cfg, "champ_gait", False) else TASK


def obs_dim_for(cfg):
    return N_OBS * len(getattr(cfg, "obs_taps", (0,)))


def critic_dim_for(cfg):
    return N_CRITIC_OBS + (N_STAIR_CRITIC_EXTRA if getattr(cfg, "stairs", False) else 0)


def make_policy(init_std=.23, obs_dim=N_OBS, critic_dim=N_CRITIC_OBS):
    actor_critic = ActorCritic(obs_dim, critic_dim, N_ACT, hidden=HIDDEN, init_std=init_std)
    actor_critic.actor = MirroredActor(actor_critic.actor)
    return actor_critic


def read_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    env_dict = dict(ckpt["env"])
    if "obs_taps" in env_dict and isinstance(env_dict["obs_taps"], list):
        env_dict["obs_taps"] = tuple(env_dict["obs_taps"])
    ckpt["env"] = env_dict
    cfg = OmniConfig(**env_dict)
    if ckpt["task"] != task_name(cfg) or ckpt["joint_names"] != JOINT_NAMES:
        raise ValueError(f"checkpoint task or joint mapping mismatch: {path}")
    return ckpt


def load_policy(path):
    ckpt = read_checkpoint(path)
    cfg = OmniConfig(**ckpt["env"])
    model = make_policy(obs_dim=obs_dim_for(cfg), critic_dim=critic_dim_for(cfg))
    model.load_state_dict(ckpt["model"])
    return model.actor.eval(), cfg


def remap_v12_weights(ckpt, ac, cfg):
    """Copy existing tap weights at matching offsets and zero-pad newly added stair/history inputs."""
    old_sd = ckpt["model"]
    new_sd = ac.state_dict()
    old_actor_w = old_sd["actor.network.0.weight"]
    new_actor_w = torch.zeros_like(new_sd["actor.network.0.weight"])
    old_taps = tuple(ckpt["env"].get("obs_taps", (0,)))
    new_taps = tuple(cfg.obs_taps)
    for old_i, tap in enumerate(old_taps):
        if tap in new_taps:
            new_i = new_taps.index(tap)
            new_actor_w[:, new_i * N_OBS:(new_i + 1) * N_OBS] = old_actor_w[:, old_i * N_OBS:(old_i + 1) * N_OBS]
    old_critic_w = old_sd["critic.0.weight"]
    new_critic_w = torch.zeros_like(new_sd["critic.0.weight"])
    keep_c = min(old_critic_w.shape[1], new_critic_w.shape[1])
    new_critic_w[:, :keep_c] = old_critic_w[:, :keep_c]
    remapped = {}
    for k, v in new_sd.items():
        if k == "actor.network.0.weight":
            remapped[k] = new_actor_w
        elif k == "critic.0.weight":
            remapped[k] = new_critic_w
        elif k in old_sd and old_sd[k].shape == v.shape:
            remapped[k] = old_sd[k]
        else:
            remapped[k] = v
    ac.load_state_dict(remapped)


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        free, _ = torch.cuda.mem_get_info(0)
        if args.gpu_memory_gib is not None:
            allowed = int(args.gpu_memory_gib * 1024**3)
            if free < allowed:
                raise RuntimeError(f"CUDA free memory {free / 1024**3:.2f} GiB is below the requested cap")
            torch.cuda.set_per_process_memory_fraction(min(1., allowed / total), device=0)
        print(f"cuda_device={torch.cuda.get_device_name(0)} free_gib={free / 1024**3:.2f} "
              f"allocator_limit_gib={args.gpu_memory_gib}", flush=True)
    ckpt_path = args.resume or args.init_from
    ckpt = read_checkpoint(ckpt_path, device) if ckpt_path else None
    cfg = OmniConfig(**ckpt["env"]) if ckpt else OmniConfig()
    if not args.resume:
        cfg = replace(cfg, robustness=args.robustness)
    if args.corrective_gait:
        cfg = replace(cfg, corrective_gait=True, lateral_lift_m=.062, lateral_gait_hz=1.35)
    if args.champ_gait:
        if ckpt and not cfg.champ_gait:
            raise ValueError("CHAMP changes the gait observations; train from scratch or resume a CHAMP checkpoint")
        cfg = replace(cfg, champ_gait=True, corrective_gait=True)
    if args.champ_ik:
        if not cfg.champ_gait:
            raise ValueError("--champ-ik requires the CHAMP gait")
        cfg = replace(cfg, champ_ik=True)
    if args.champ_refine:
        if not cfg.champ_gait:
            raise ValueError("--champ-refine requires the CHAMP gait")
        cfg = replace(cfg, champ_refine=True)
    if args.free_gait:
        cfg = replace(cfg, free_gait=True, champ_gait=False, champ_ik=False, champ_refine=False)
    if args.omni_brake:
        if not cfg.free_gait:
            raise ValueError("--omni-brake requires --free-gait")
        cfg = replace(cfg, omni_brake=True, vy_turn_only=False, max_reverse=args.max_reverse,
                      wheel_speed_limit=max(cfg.wheel_speed_limit, (cfg.max_speed + 1.6) / .096))
    if args.vy_turn_only:
        if not (cfg.champ_gait or cfg.free_gait):
            raise ValueError("--vy-turn-only requires --champ-gait or --free-gait")
        cfg = replace(cfg, vy_turn_only=True, omni_brake=False)
    if args.twist_turn:
        if not cfg.free_gait:
            raise ValueError("--twist-turn requires --free-gait")
        cfg = replace(cfg, twist_turn=True, twist_limit_deg=args.twist_limit_deg)
    if args.auto_curriculum:
        if not (cfg.free_gait and cfg.omni_brake):
            raise ValueError("--auto-curriculum requires --free-gait --omni-brake")
        if not args.resume:
            start_rob = min(args.robustness, args.robustness_init)
            rev_init = None if args.max_reverse is None else min(args.init_vmax, args.max_reverse)
            cfg = replace(cfg, auto_curriculum=True, vx_max=args.vx_max, max_speed=args.init_vmax,
                          max_reverse=rev_init, robustness=start_rob,
                          robustness_init=args.robustness_init,
                          wheel_speed_limit=max(15., (args.init_vmax + 1.6) / .096))
        else:
            cfg = replace(cfg, auto_curriculum=True, vx_max=args.vx_max)
    if args.speed_stage is not None:
        if not (cfg.champ_gait or cfg.free_gait):
            raise ValueError("--speed-stage requires --champ-gait or --free-gait")
        speed = SPEED_LADDER[args.speed_stage]
        # Keep wheel-speed headroom for the outer wheel during a moving turn.
        cfg = replace(cfg, max_speed=speed, max_reverse=args.max_reverse,
                      wheel_speed_limit=max(15., (speed + 1.6) / .096))
    if args.stairs:
        if not cfg.free_gait:
            raise ValueError("--stairs requires --free-gait")
        taps = tuple(args.obs_taps) if args.obs_taps is not None else (
            cfg.obs_taps if (ckpt and len(cfg.obs_taps) > 1) else (0, 1, 2, 4, 8, 14)
        )
        start_rob = cfg.robustness if args.resume else (
            min(args.robustness, args.robustness_init) if args.stair_curriculum else args.robustness
        )
        cfg = replace(
            cfg,
            stairs=True,
            flat_frac=args.flat_frac,
            stair_all_stages=args.stair_all_stages,
            stair_sample_stages=tuple(args.stair_sample_stages or ()),
            stair_follow_bonus=args.stair_follow_bonus,
            stair_rear_prep_weight=args.stair_rear_prep_weight,
            stair_pitch_reward_weight=args.stair_pitch_reward_weight,
            stair_mix_prev=args.stair_mix_prev,
            stair_max_vx=args.stair_max_vx,
            stair_top=args.stair_top,
            stair_top_steps=args.stair_top_steps,
            stair_gait_hz=args.stair_gait_hz,
            stair_lock_wheels=args.stair_lock_wheels,
            stair_contact_entry=cfg.stair_contact_entry if args.stair_contact_entry is None else args.stair_contact_entry,
            stair_diagonal_entry=cfg.stair_diagonal_entry if args.stair_diagonal_entry is None else args.stair_diagonal_entry,
            stair_tripod_entry=cfg.stair_tripod_entry if args.stair_tripod_entry is None else args.stair_tripod_entry,
            stair_policy_front_after_first=(cfg.stair_policy_front_after_first if args.stair_policy_front_after_first is None
                                            else args.stair_policy_front_after_first),
            stair_policy_rear_after_first=(cfg.stair_policy_rear_after_first if args.stair_policy_rear_after_first is None
                                           else args.stair_policy_rear_after_first),
            stair_mount_s=args.stair_mount_s if args.stair_mount_s is not None else cfg.stair_mount_s,
            stair_fixed_vx=args.stair_fixed_vx,
            stair_stop_prob=args.stair_stop_prob,
            episode_s=max(cfg.episode_s, 28.0),
            obs_taps=taps,
            robustness=start_rob,
            robustness_init=args.robustness_init,
        )
    init_stage = (
        ckpt.get("stair_stage", 0) if (args.resume and ckpt)
        else (args.stair_stage if args.stair_stage is not None else (len(D1_STAIR_STAGES) - 1 if args.stair_all_stages else 0))
    )
    env = OmniEnv(args.num_envs, cfg,
                 seed=args.seed, nthread=args.nthread, stair_stage=init_stage if cfg.stairs else None)
    obs_dim = obs_dim_for(cfg)
    critic_dim = critic_dim_for(cfg)
    init_std = args.init_std if args.init_std is not None else (.35 if cfg.free_gait else .23)
    ac = make_policy(init_std=init_std, obs_dim=obs_dim, critic_dim=critic_dim).to(device)
    teacher_actor = None
    if args.flat_teacher is not None:
        teacher_actor, t_cfg = load_policy(args.flat_teacher)
        if getattr(t_cfg, "stairs", False):
            raise ValueError("--flat-teacher must be a flat-ground checkpoint")
        teacher_actor = teacher_actor.to(device).eval()
        teacher_actor.requires_grad_(False)
    if args.stair_entry_teacher is not None:
        teacher_actor, teacher_cfg = load_policy(args.stair_entry_teacher)
        if not teacher_cfg.stairs or obs_dim_for(teacher_cfg) != obs_dim or teacher_cfg.obs_taps != cfg.obs_taps:
            raise ValueError("--stair-entry-teacher requires matching stair observations")
        teacher_actor = teacher_actor.to(device).eval().requires_grad_(False)
    teacher_coef = args.stair_entry_teacher_coef if args.stair_entry_teacher else args.flat_teacher_coef
    sym_pair = (rot180_obs, rot180_action) if (args.rot180_sym > 0 and not cfg.stairs) else None
    ppo = PPO(ac, lr=args.lr, epochs=4, desired_kl=args.desired_kl, entropy_coef=args.entropy_coef,
              mirror=sym_pair, sym_coef=0.0 if cfg.stairs else args.rot180_sym,
              flat_teacher_coef=teacher_coef if teacher_actor is not None else 0.0)
    start = 0
    if ckpt:
        if args.resume:
            ac.load_state_dict(ckpt["model"])
            ppo.opt.load_state_dict(ckpt["optimizer"])
            start = ckpt["iteration"]
            for group in ppo.opt.param_groups:
                group["lr"] = args.lr
        else:
            remap_v12_weights(ckpt, ac, cfg)
            if args.init_std is not None:
                ac.std.data.fill_(args.init_std)
    else:
        torch.nn.init.zeros_(ac.actor.network[-1].weight)
        torch.nn.init.zeros_(ac.actor.network[-1].bias)

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = vars(args) | {"output": str(out), "resume": str(args.resume) if args.resume else None,
                            "init_from": str(args.init_from) if args.init_from else None,
                            "flat_teacher": str(args.flat_teacher) if args.flat_teacher else None,
                            "stair_entry_teacher": str(args.stair_entry_teacher) if args.stair_entry_teacher else None,
                            "env": asdict(env.cfg), "start_iteration": start, "joint_names": JOINT_NAMES}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    stopped = False

    def request_stop(_sig, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    begin = time.monotonic()
    shape = (args.steps, args.num_envs)
    widths = {"obs": obs_dim, "cobs": critic_dim, "act": N_ACT, "mu": N_ACT, "sigma": N_ACT}
    storage = {key: torch.empty((*shape, width), device=device) for key, width in widths.items()}
    storage.update({key: torch.empty(shape, device=device) for key in ("logp", "val", "rew", "done")})
    if teacher_actor is not None:
        storage["teacher_target"] = torch.empty((*shape, N_ACT), device=device)
        storage["teacher_mask"] = torch.empty(shape, device=device, dtype=torch.bool)
    fields = ("iteration", "elapsed_s", "reward", "vx_mae", "vy_mae", "yaw_mae", "tilt_deg",
              "lift_mm", "falls", "timeouts", "fps", "kl", "vmax", "robustness",
              "stage", "stair_succ", "flat_surv", "front_land", "rear_land", "climb_pct",
              "teacher_loss", "flat_tilt_deg", "stair_roll_deg",
              "follow_pair", "follow_pair15", "stair15_samples", "stair15_done", "stair15_success",
              "rear_prep_steps", "rear_prep_near90", "rear_tripod_events",
              "reward_vx", "reward_vy", "reward_yaw", "reward_lift", "reward_posture", "reward_smooth")
    display_tick = check_tick = save_tick = 0
    curr_win = deque(maxlen=20)
    stair_win = deque(maxlen=25)

    def tensor(values):
        return torch.as_tensor(values, device=device, dtype=torch.float32)

    print(f"stage_started run={out.name} start={start} vmax={env.cfg.max_speed:g} scale={env.cfg.robustness:g} "
          f"stairs={env.cfg.stairs} stage={env.stage} wall_budget_s={args.max_seconds:g} nenv={args.num_envs} device={args.device}", flush=True)
    try:
        obs, critic = map(tensor, env.observations())
        with (out / "metrics.csv").open("w", newline="") as log:
            writer = csv.DictWriter(log, fieldnames=fields)
            writer.writeheader()
            for it in range(start + 1, start + args.iterations + 1):
                t = time.monotonic()
                accum = dict.fromkeys(fields, 0.0)
                long_err_sum = 0.0
                long_n = 0
                cur_done_sum = cur_succ_sum = 0
                stair_falls_sum = stair_done_sum = 0
                flat_done_sum = flat_to_sum = flat_falls_sum = 0
                flat_tilt_sum = flat_tilt_n = stair_roll_sum = stair_roll_n = 0.0
                for k in range(args.steps):
                    action, logp, value, mean, std = ac.act(obs, critic)
                    if teacher_actor is not None:
                        with torch.no_grad():
                            if args.stair_entry_teacher is not None:
                                storage["teacher_target"][k] = teacher_actor(obs)
                                teacher_terrain = args.stair_entry_teacher_all_heights | (env.env_stage == 2)
                                mask = (~env.is_flat) & teacher_terrain & (env.landed_level[:, :2] < 1).any(axis=1)
                                if cfg.stair_policy_front_after_first:
                                    mask &= env.front_policy_age < 0.0
                            else:
                                storage["teacher_target"][k] = teacher_actor(obs[:, :N_OBS])
                                mask = env.is_flat
                        storage["teacher_mask"][k] = torch.as_tensor(mask, device=device, dtype=torch.bool)
                    reward, done, info = env.step(action.cpu().numpy())
                    rew = tensor(reward).clone()
                    boot = info.get("bootstrap", info["timeout"])
                    if boot.any():
                        ids = torch.as_tensor(np.flatnonzero(boot), device=device)
                        with torch.no_grad():
                            terminal = ac.value(tensor(info["terminal_critic"]))
                        rew[ids] += ppo.gamma * terminal
                    samples = dict(obs=obs, cobs=critic, act=action, logp=logp, val=value,
                                   mu=mean, sigma=std, rew=rew, done=tensor(done))
                    for key, sample in samples.items():
                        storage[key][k] = sample
                    obs, critic = map(tensor, env.observations())
                    accum["reward"] += float(reward.mean())
                    for axis in ("vx", "vy", "yaw"):
                        accum[f"{axis}_mae"] += float(np.abs(info[f"{axis}_error"]).mean())
                    accum["tilt_deg"] += float(np.degrees(info["tilt"]).mean())
                    accum["lift_mm"] += float(info["clearance"].max(axis=1).mean() * 1000)
                    accum["falls"] += int(info["fall"].sum())
                    accum["timeouts"] += int(info["timeout"].sum())
                    accum["front_land"] += int(info["front_land"])
                    accum["rear_land"] += int(info["rear_land"])
                    for key in ("follow_pair", "follow_pair15", "stair15_samples", "stair15_done", "stair15_success"):
                        accum[key] += info[key]
                    for key in ("rear_prep_steps", "rear_prep_near90", "rear_tripod_events"):
                        accum[key] += info[key]
                    accum["climb_pct"] += float(info["climb_active"].mean() * 100.0)
                    cur_done_sum += int(info["cur_stage_done"])
                    cur_succ_sum += int(info["cur_stage_succ"])
                    is_f = info["is_flat"]
                    is_s = ~is_f
                    if is_s.any():
                        stair_falls_sum += int((info["fall"] & is_s).sum())
                        stair_done_sum += int((done & is_s).sum())
                        stair_roll_sum += float(np.abs(np.degrees(info["roll"][is_s])).sum())
                        stair_roll_n += int(is_s.sum())
                    if is_f.any():
                        flat_falls_sum += int((info["fall"] & is_f).sum())
                        flat_to_sum += int((info["timeout"] & is_f).sum())
                        flat_done_sum += int((done & is_f).sum())
                        flat_tilt_sum += float(np.degrees(info["tilt"][is_f]).sum())
                        flat_tilt_n += int(is_f.sum())
                    la = info["long_active"]
                    if la.any():
                        long_err_sum += float(info["long_rel_err"][la].sum())
                        long_n += int(la.sum())
                    for key, values in info["terms"].items():
                        accum[f"reward_{key}"] += float(values.mean())

                with torch.no_grad():
                    last = ac.value(critic)
                loss = ppo.update(storage, last)
                if not np.isfinite([accum["reward"], loss["value"], loss["kl"]]).all():
                    raise RuntimeError(f"non-finite optimization result at {it}")
                for key in ("reward", "vx_mae", "vy_mae", "yaw_mae", "tilt_deg", "lift_mm", "climb_pct",
                            "reward_vx", "reward_vy", "reward_yaw", "reward_lift", "reward_posture", "reward_smooth"):
                    accum[key] /= args.steps
                elapsed = time.monotonic() - begin
                flat_tilt_deg = flat_tilt_sum / max(flat_tilt_n, 1.0)
                stair_roll_deg = stair_roll_sum / max(stair_roll_n, 1.0)
                if cfg.stairs:
                    stair_win.append((cur_done_sum, cur_succ_sum, stair_falls_sum, stair_done_sum,
                                      flat_done_sum, flat_to_sum, flat_falls_sum))
                    w_cd = sum(x[0] for x in stair_win)
                    w_cs = sum(x[1] for x in stair_win)
                    w_sf = sum(x[2] for x in stair_win)
                    w_fd = sum(x[4] for x in stair_win)
                    w_ft = sum(x[5] for x in stair_win)
                    stair_succ = w_cs / max(w_cd, 1)
                    flat_surv = w_ft / max(w_fd, 1) if w_fd > 0 else 1.0
                else:
                    stair_succ = 0.0
                    flat_surv = 1.0
                accum.update(iteration=it, elapsed_s=round(elapsed, 2), kl=loss["kl"],
                             vmax=env.cfg.max_speed, robustness=env.cfg.robustness,
                             stage=env.stage, stair_succ=round(stair_succ, 4), flat_surv=round(flat_surv, 4),
                             teacher_loss=round(loss["teacher_loss"], 6),
                             flat_tilt_deg=round(flat_tilt_deg, 2), stair_roll_deg=round(stair_roll_deg, 2),
                             fps=round(args.steps * args.num_envs / (time.monotonic() - t)))
                writer.writerow(accum)
                log.flush()
                if cfg.stairs and args.stair_curriculum:
                    n_stair_envs = max(1, int((~env.is_flat).sum()))
                    w_stair_fall_rate = w_sf / (len(stair_win) * args.steps * n_stair_envs)
                    if (env.stage < len(D1_STAIR_STAGES) - 1
                            and w_cd >= 48 and stair_succ >= 0.70
                            and w_stair_fall_rate <= 0.015 and flat_surv >= 0.88):
                        env.stage += 1
                        next_rob = min(args.robustness, round(env.cfg.robustness + 0.10, 2))
                        env.cfg = replace(env.cfg, robustness=next_rob)
                        stair_win.clear()
                        h_s, n_s = D1_STAIR_STAGES[env.stage]
                        print(f"stair_curriculum_advance iteration={it} stage={env.stage} ({int(h_s*100)}cm/{n_s}) "
                              f"rob={next_rob:g} succ={stair_succ:.3f} flat_surv={flat_surv:.3f}", flush=True)
                    elif (env.stage == len(D1_STAIR_STAGES) - 1
                          and env.cfg.robustness < args.robustness
                          and w_cd >= 48 and stair_succ >= 0.65 and w_stair_fall_rate <= 0.015):
                        next_rob = min(args.robustness, round(env.cfg.robustness + 0.15, 2))
                        env.cfg = replace(env.cfg, robustness=next_rob)
                        stair_win.clear()
                        print(f"stair_robustness_advance iteration={it} stage={env.stage} rob={next_rob:g} "
                              f"succ={stair_succ:.3f} flat_surv={flat_surv:.3f}", flush=True)
                if env.cfg.auto_curriculum:
                    curr_win.append((accum["falls"], accum["timeouts"], long_err_sum, long_n,
                                     accum["vy_mae"], accum["yaw_mae"]))
                    ep_done = sum(x[0] + x[1] for x in curr_win)
                    ep_to = sum(x[1] for x in curr_win)
                    w_long_n = sum(x[3] for x in curr_win)
                    w_long_err = sum(x[2] for x in curr_win) / max(w_long_n, 1)
                    w_vy = float(np.mean([x[4] for x in curr_win]))
                    w_yaw = float(np.mean([x[5] for x in curr_win]))
                    w_fall_rate = sum(x[0] for x in curr_win) / (len(curr_win) * args.steps * args.num_envs)
                    can_advance = (env.cfg.max_speed < env.cfg.vx_max or env.cfg.robustness < args.robustness)
                    if (can_advance and len(curr_win) >= 20 and ep_done >= 128 and w_long_n >= 1500
                            and ep_to / max(ep_done, 1) >= .90 and w_fall_rate <= .002
                            and w_long_err < .14 and w_vy < .09 and w_yaw < .18):
                        rungs = [v for v in SPEED_LADDER if v > env.cfg.max_speed + 1e-6 and v <= env.cfg.vx_max + 1e-6]
                        next_v = min(rungs[0], env.cfg.vx_max) if rungs else env.cfg.max_speed
                        next_rob = min(args.robustness, round(env.cfg.robustness + .15, 2))
                        next_rev = None if args.max_reverse is None else min(args.max_reverse, next_v)
                        env.cfg = replace(env.cfg, max_speed=next_v, max_reverse=next_rev, robustness=next_rob,
                                          wheel_speed_limit=max(15., (next_v + 1.6) / .096))
                        env.randomize_models(np.arange(env.n), scale=next_rob)
                        curr_win.clear()
                        print(f"curriculum_advance iteration={it} vmax={next_v:g} robustness={next_rob:g} "
                              f"long_rel_err={w_long_err:.3f} surv={ep_to / max(ep_done, 1):.3f}", flush=True)
                progress = min(1., max((it - start) / args.iterations, elapsed / args.max_seconds))
                next_display = int(40 * progress + 1e-9)
                next_check = int(20 * progress + 1e-9)
                next_save = int(10 * progress + 1e-9)
                reason = ("signal" if stopped else "wall-timer" if elapsed >= args.max_seconds else
                          "iterations" if it == start + args.iterations else None)
                if next_check > check_tick:
                    check_tick = next_check
                    fall_rate = accum["falls"] / (args.steps * args.num_envs)
                    if cfg.stairs:
                        healthy = fall_rate <= .03 and flat_tilt_deg <= 15.0 and stair_roll_deg <= 25.0
                    else:
                        healthy = fall_rate <= .02 and accum["tilt_deg"] <= 15
                    print(f"checkpoint_health progress={5 * check_tick}% iteration={it} vmax={env.cfg.max_speed:g} "
                          f"stage={env.stage} succ={stair_succ:.3f} flat_surv={flat_surv:.3f} "
                          f"rob={env.cfg.robustness:g} fall_rate={fall_rate:.4f} tilt_deg={accum['tilt_deg']:.2f} "
                          f"flat_tilt={flat_tilt_deg:.2f} stair_roll={stair_roll_deg:.2f} "
                          f"vx_mae={accum['vx_mae']:.3f} vy_mae={accum['vy_mae']:.3f} yaw_mae={accum['yaw_mae']:.3f} "
                          f"healthy={healthy}", flush=True)
                    if not healthy:
                        reason = "health-check"
                if it == start + 1 or next_display > display_tick or reason:
                    display_tick = next_display
                    if cfg.stairs:
                        print(f"iteration={it} progress={100 * progress:.1f}% wall_s={elapsed:.1f} stage={env.stage} "
                              f"succ={stair_succ:.3f} flat_surv={flat_surv:.3f} rob={env.cfg.robustness:g} "
                              f"reward={accum['reward']:.3f} vx={accum['vx_mae']:.3f} yaw={accum['yaw_mae']:.3f} "
                              f"land=({int(accum['front_land'])}/{int(accum['rear_land'])}) climb={accum['climb_pct']:.1f}% "
                              f"tloss={accum['teacher_loss']:.4f} falls={int(accum['falls'])} fps={accum['fps']}", flush=True)
                    else:
                        print(f"iteration={it} progress={100 * progress:.1f}% wall_s={elapsed:.1f} vmax={env.cfg.max_speed:g} "
                              f"rob={env.cfg.robustness:g} reward={accum['reward']:.3f} "
                              f"vx={accum['vx_mae']:.3f} vy={accum['vy_mae']:.3f} yaw={accum['yaw_mae']:.3f} "
                              f"lift_mm={accum['lift_mm']:.1f} falls={int(accum['falls'])} "
                              f"timeouts={int(accum['timeouts'])} fps={accum['fps']}", flush=True)
                extra_save = args.save_every and (it - start) % args.save_every == 0
                if reason or next_save > save_tick or extra_save:
                    save_tick = next_save
                    path = out / f"model_{it}.pt"
                    tmp = path.with_suffix(".tmp")
                    torch.save({"task": task_name(env.cfg),
                                "iteration": it, "joint_names": JOINT_NAMES,
                                "env": asdict(env.cfg), "stair_stage": int(env.stage),
                                "model": ac.state_dict(),
                                "optimizer": ppo.opt.state_dict(), "lr": ppo.lr, "stop_reason": reason}, tmp)
                    tmp.replace(path)
                    print(f"checkpoint={path}", flush=True)
                if reason:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                        print(f"cuda_peak_allocated_mib={torch.cuda.max_memory_allocated() / 1024**2:.1f} "
                              f"cuda_peak_reserved_mib={torch.cuda.max_memory_reserved() / 1024**2:.1f}", flush=True)
                    print(f"stage_complete iteration={it} wall_s={elapsed:.1f} reason={reason}", flush=True)
                    break
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--init-from", type=Path)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--num-envs", type=int, default=96)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--nthread", type=int, default=16)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--gpu-memory-gib", type=float, help="CUDA caching allocator cap in GiB")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--robustness", type=float, default=.25)
    p.add_argument("--corrective-gait", action="store_true", help="Use the lateral-focused corrective gait")
    p.add_argument("--champ-gait", action="store_true", help="Train body-triggered alternating diagonal placement")
    p.add_argument("--champ-ik", action="store_true", help="Use model-based wheel-center inverse kinematics")
    p.add_argument("--champ-refine", action="store_true", help="Keep short yaw taps low and smooth the wheel command")
    p.add_argument("--vy-turn-only", action="store_true", help="Train only lateral (vy) and in-place turn (wz) behaviors")
    p.add_argument("--free-gait", action="store_true", help="Train free RL leg gait with light diagonal phase and posture rewards")
    p.add_argument("--twist-turn", action="store_true", help="Enable grounded closed-chain torso twist for short taps with smooth blend into stepping")
    p.add_argument("--twist-limit-deg", type=float, default=6.5, help="Closed-chain LUT twist angle threshold (deg) before stepping engages")
    p.add_argument("--omni-brake", action="store_true", help="Enable full omni 3.5 m/s rolling + rear-wheel reverse braking")
    p.add_argument("--auto-curriculum", action="store_true", help="Auto-advance speed curriculum up to --vx-max and --robustness")
    p.add_argument("--init-vmax", type=float, default=.65, help="Starting forward speed limit for auto curriculum")
    p.add_argument("--vx-max", type=float, default=3.5, help="Target forward speed limit for auto curriculum")
    p.add_argument("--max-reverse", type=float, default=None, help="Optional reverse speed cap in omni mode; omit to match max_speed symmetrically")
    p.add_argument("--robustness-init", type=float, default=.50, help="Starting DR/push scale for auto curriculum")
    p.add_argument("--stairs", action="store_true", help="Enable D1 Max blind stair climbing curriculum + flat mixed training")
    p.add_argument("--stair-curriculum", action="store_true", help="Auto-advance stair stages (0..7) and robustness")
    p.add_argument("--stair-all-stages", action="store_true", help="Sample across all 8 stair stages with emphasis on 15cm/20-step")
    p.add_argument("--stair-sample-stages", type=int, nargs="+", choices=range(len(D1_STAIR_STAGES)),
                   help="Train a fixed mix of stage indices. Repeat an index to increase its share.")
    p.add_argument("--stair-follow-bonus", type=float, default=0.0,
                   help="One-off bonus when the left front and right rear land on treads two and one during the follow step")
    p.add_argument("--stair-rear-prep-weight", type=float, default=0.0,
                   help="Reward supported left-rear thigh preparation and the subsequent measured tripod overlap")
    p.add_argument("--stair-pitch-reward-weight", type=float, default=0.0,
                   help="Weight the gradual torso pitch reference after the first tread")
    p.add_argument("--stair-stage", type=int, choices=range(len(D1_STAIR_STAGES)), help="Start stair curriculum at a fixed stage")
    p.add_argument("--flat-frac", type=float, default=.35, help="Fraction of envs kept on flat ground during stair training")
    p.add_argument("--stair-mix-prev", type=float, default=.30, help="Fraction of stair envs sampling earlier unlocked stages")
    p.add_argument("--stair-max-vx", type=float, default=1.25, help="Max forward speed on stairs (m/s)")
    p.add_argument("--stair-top", type=float, default=4.0, help="Top landing platform length (m)")
    p.add_argument("--stair-top-steps", type=int, default=50, help="Control steps on top landing required for success")
    p.add_argument("--stair-gait-hz", type=float, default=1.55, help="Base diagonal gait frequency on stairs (Hz)")
    p.add_argument("--stair-lock-wheels", action=argparse.BooleanOptionalAction, default=True,
                   help="Lock wheels at 0 rad/s while climbing stairs")
    p.add_argument("--stair-contact-entry", action=argparse.BooleanOptionalAction, default=None,
                   help="Roll the rear wheels at low speed against the riser, then lift the right front wheel")
    p.add_argument("--stair-diagonal-entry", action=argparse.BooleanOptionalAction, default=None,
                   help="Select either leading front leg and use two diagonal steps after the first confirmed landing")
    p.add_argument("--stair-tripod-entry", action=argparse.BooleanOptionalAction, default=None,
                   help="Train a straight, right-first entry with a verified three-leg support before stair three")
    p.add_argument("--stair-policy-front-after-first", action=argparse.BooleanOptionalAction, default=None,
                   help="Keep the first mounting trajectory and give the actor direct front-leg control afterwards")
    p.add_argument("--stair-policy-rear-after-first", action=argparse.BooleanOptionalAction, default=None,
                   help="Give the actor direct rear-leg control after the first tread, with joint-angle limits")
    p.add_argument("--stair-mount-s", type=float, help="Nominal first-step approach and mounting time")
    p.add_argument("--stair-fixed-vx", type=float, default=None, help="Fixed forward speed command on stairs (m/s)")
    p.add_argument("--stair-stop-prob", type=float, default=0.0,
                   help="Probability of sampling zero-velocity stop segments after Step 1 when --stair-fixed-vx is set")
    p.add_argument("--obs-taps", type=int, nargs="+", default=None, help="Frame taps for actor history")
    p.add_argument("--flat-teacher", type=Path, default=None, help="Frozen flat omni checkpoint guiding flat rows")
    p.add_argument("--flat-teacher-coef", type=float, default=.15, help="Flat teacher imitation loss weight")
    p.add_argument("--stair-entry-teacher", type=Path, help="Keep the original first-step actions on 10 cm training samples")
    p.add_argument("--stair-entry-teacher-coef", type=float, default=.30)
    p.add_argument("--stair-entry-teacher-all-heights", action="store_true")
    p.add_argument("--init-std", type=float, help="Optional initial policy std")
    p.add_argument("--entropy-coef", type=float, default=.002, help="PPO entropy coefficient")
    p.add_argument("--desired-kl", type=float, default=0.0, help="Adaptive KL target (0 disables)")
    p.add_argument("--rot180-sym", type=float, default=0.0, help="180-deg front-back equivariance loss weight in PPO (0 disables)")
    p.add_argument("--speed-stage", type=int, choices=range(len(SPEED_LADDER)),
                   help="Index into the 0.65 to 3.5 m/s forward-speed curriculum")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--save-every", type=int, help="Optional additional checkpoint interval in PPO iterations")
    p.add_argument("--max-seconds", type=float, required=True)
    a = p.parse_args()
    if (min(a.iterations, a.num_envs, a.steps, a.init_vmax, a.vx_max, a.stair_max_vx, a.stair_top, a.stair_top_steps, a.stair_gait_hz) <= 0
            or (a.stair_mount_s is not None and (not np.isfinite(a.stair_mount_s) or a.stair_mount_s <= 0))
            or (a.stair_contact_entry and (not a.stairs or not a.stair_lock_wheels))
            or (a.stair_sample_stages and (not a.stairs or a.stair_all_stages or a.stair_curriculum))
            or (a.stair_entry_teacher and (not a.stairs or a.flat_teacher))
            or not np.isfinite([a.stair_follow_bonus, a.stair_entry_teacher_coef, a.stair_rear_prep_weight, a.stair_pitch_reward_weight]).all()
            or min(a.stair_follow_bonus, a.stair_entry_teacher_coef, a.stair_rear_prep_weight, a.stair_pitch_reward_weight) < 0
            or (a.stair_fixed_vx is not None and (not np.isfinite(a.stair_fixed_vx) or a.stair_fixed_vx <= 0))
            or not np.isfinite(a.stair_stop_prob) or not 0.0 <= a.stair_stop_prob <= 1.0
            or (a.max_reverse is not None and a.max_reverse <= 0)
            or a.vx_max < a.init_vmax or not 0 <= a.robustness <= 1 or not 0 <= a.robustness_init <= 1
            or not 0 <= a.flat_frac < 1 or not 0 <= a.stair_mix_prev <= 1
            or a.rot180_sym < 0 or a.flat_teacher_coef < 0
            or a.nthread < 0 or (a.save_every is not None and a.save_every <= 0)):
        p.error("invalid training, thread or robustness range")
    if a.obs_taps is not None and (a.obs_taps[0] != 0 or min(a.obs_taps) < 0 or len(set(a.obs_taps)) != len(a.obs_taps)):
        p.error("obs-taps must start at 0 with unique non-negative integers")
    if not np.isfinite(a.max_seconds) or a.max_seconds <= 0 or a.num_envs * a.steps % 4:
        p.error("need a positive finite wall budget and minibatch-divisible rollout")
    if a.gpu_memory_gib is not None and (
        a.device != "cuda" or not np.isfinite(a.gpu_memory_gib) or a.gpu_memory_gib <= 0
    ):
        p.error("gpu-memory-gib is a positive CUDA-only limit")
    run(a)


if __name__ == "__main__":
    main()
