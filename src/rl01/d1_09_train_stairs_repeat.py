"""D1 Max 仅到第二层重复步态训练脚本（保留首阶轨迹，第二拍右前橙色 + 左后紫色）。"""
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

from rl01.base_02_ppo import ActorCritic, PPO
from rl01.d1_01_flat_pilot_env import JOINT_NAMES, N_ACT
from rl01.d1_08_stairs_step2_env import (
    D1_STAIR_STAGES, N_CRITIC_OBS, N_OBS, N_STAIR_CRITIC_EXTRA,
    Step2Config, Step2StairsEnv,
)
from rl01.d1_07_train_stairs import HIDDEN, MirroredActor, critic_dim_for, make_policy, obs_dim_for, remap_v12_weights

STEP2_TASK = "d1-max-stairs-step2-v1"


def read_step2_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    env_dict = dict(ckpt["env"])
    if "obs_taps" in env_dict and isinstance(env_dict["obs_taps"], list):
        env_dict["obs_taps"] = tuple(env_dict["obs_taps"])
    if "stair_sample_stages" in env_dict and isinstance(env_dict["stair_sample_stages"], list):
        env_dict["stair_sample_stages"] = tuple(env_dict["stair_sample_stages"])
    ckpt["env"] = env_dict
    cfg = Step2Config(**env_dict)
    if ckpt["joint_names"] != JOINT_NAMES:
        raise ValueError(f"checkpoint joint mapping mismatch: {path}")
    return ckpt, cfg


def load_step2_policy(path):
    ckpt, cfg = read_step2_checkpoint(path)
    model = make_policy(obs_dim=obs_dim_for(cfg), critic_dim=critic_dim_for(cfg))
    model.load_state_dict(ckpt["model"])
    return model.actor.eval(), cfg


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
    ckpt, base_cfg = read_step2_checkpoint(ckpt_path, device) if ckpt_path else (None, Step2Config())
    cfg = replace(
        base_cfg,
        stairs=True,
        free_gait=True,
        twist_turn=True,
        omni_brake=True,
        flat_frac=0.0,
        robustness=args.robustness,
        stair_sample_stages=tuple(args.stair_sample_stages or ()),
        stair_follow_bonus=args.stair_follow_bonus,
        stair_rear_prep_weight=0.0,
        stair_pitch_reward_weight=args.stair_pitch_reward_weight,
        stair_mix_prev=args.stair_mix_prev,
        stair_max_vx=args.stair_max_vx,
        stair_top=args.stair_top,
        stair_top_steps=args.stair_top_steps,
        stair_gait_hz=args.stair_gait_hz,
        stair_lock_wheels=True,
        stair_contact_entry=True,
        stair_diagonal_entry=True,
        stair_tripod_entry=True,
        stair_policy_front_after_first=False,
        stair_policy_rear_after_first=False,
        stair_mount_s=args.stair_mount_s if args.stair_mount_s is not None else base_cfg.stair_mount_s,
        stair_step2_s=args.stair_step2_s,
        stair_step2_settle_s=args.stair_step2_settle_s,
        stair_step2_hold_steps=args.stair_step2_hold_steps,
        stair_fixed_vx=args.stair_fixed_vx,
        stair_stop_prob=0.0,
        episode_s=args.episode_s,
        obs_taps=tuple(args.obs_taps) if args.obs_taps is not None else (
            base_cfg.obs_taps if (ckpt and len(base_cfg.obs_taps) > 1) else (0, 1, 2, 4, 8, 14)
        ),
    )

    init_stage = args.stair_stage if args.stair_stage is not None else 4
    env = Step2StairsEnv(args.num_envs, cfg, seed=args.seed, nthread=args.nthread, stair_stage=init_stage)
    obs_dim = obs_dim_for(cfg)
    critic_dim = critic_dim_for(cfg)
    init_std = args.init_std if args.init_std is not None else 0.14
    ac = make_policy(init_std=init_std, obs_dim=obs_dim, critic_dim=critic_dim).to(device)
    teacher_actor = None
    if args.stair_entry_teacher is not None:
        teacher_actor, t_cfg = load_step2_policy(args.stair_entry_teacher)
        if not t_cfg.stairs or obs_dim_for(t_cfg) != obs_dim or t_cfg.obs_taps != cfg.obs_taps:
            raise ValueError("--stair-entry-teacher requires matching stair observations")
        teacher_actor = teacher_actor.to(device).eval().requires_grad_(False)

    ppo = PPO(ac, lr=args.lr, epochs=4, desired_kl=args.desired_kl, entropy_coef=args.entropy_coef,
              flat_teacher_coef=args.stair_entry_teacher_coef if teacher_actor is not None else 0.0)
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
              "stage", "stair_succ", "flat_surv", "front_land", "rear_land", "far_step2",
              "climb_pct", "teacher_loss", "stair_roll_deg",
              "reward_vx", "reward_vy", "reward_yaw", "reward_lift", "reward_posture", "reward_smooth")
    display_tick = check_tick = save_tick = 0
    stair_win = deque(maxlen=25)

    def tensor(values):
        return torch.as_tensor(values, device=device, dtype=torch.float32)

    print(f"stage_started run={out.name} start={start} scale={env.cfg.robustness:g} "
          f"step2_s={env.cfg.stair_step2_s:g} settle_s={env.cfg.stair_step2_settle_s:g} "
          f"wall_budget_s={args.max_seconds:g} nenv={args.num_envs} device={args.device}", flush=True)
    try:
        obs, critic = map(tensor, env.observations())
        with (out / "metrics.csv").open("w", newline="") as log:
            writer = csv.DictWriter(log, fieldnames=fields)
            writer.writeheader()
            for it in range(start + 1, start + args.iterations + 1):
                t = time.monotonic()
                accum = dict.fromkeys(fields, 0.0)
                done_sum = succ_sum = 0
                stair_roll_sum = stair_roll_n = 0.0
                for k in range(args.steps):
                    action, logp, value, mean, std = ac.act(obs, critic)
                    if teacher_actor is not None:
                        with torch.no_grad():
                            storage["teacher_target"][k] = teacher_actor(obs)
                            mask = (env.landed_level[:, :2] < 1).any(axis=1) & (env.step2_timer <= 0.0) & (~env.step2_done)
                        storage["teacher_mask"][k] = torch.as_tensor(mask, device=device, dtype=torch.bool)
                    reward, done, info = env.step(action.cpu().numpy())
                    rew = tensor(reward).clone()
                    boot = info.get("bootstrap", info["timeout"])
                    if boot.any():
                        ids = torch.as_tensor(np.flatnonzero(boot), device=device)
                        with torch.no_grad():
                            terminal = ac.value(tensor(info["terminal_critic"]))
                        rew[ids] += ppo.gamma * terminal
                    for key, sample in dict(obs=obs, cobs=critic, act=action, logp=logp, val=value,
                                            mu=mean, sigma=std, rew=rew, done=tensor(done)).items():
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
                    accum["far_step2"] += int((env.landed_level[:, 1] >= 2).sum())
                    accum["climb_pct"] += float(info["climb_active"].mean() * 100.0)
                    done_sum += int(done.sum())
                    succ_sum += int(info["success"].sum())
                    stair_roll_sum += float(np.abs(np.degrees(info["roll"])).sum())
                    stair_roll_n += env.n
                    for key, values in info["terms"].items():
                        accum[f"reward_{key}"] += float(values.mean())
                with torch.no_grad():
                    last = ac.value(critic)
                loss = ppo.update(storage, last)
                if not np.isfinite([accum["reward"], loss["value"], loss["kl"]]).all():
                    raise RuntimeError(f"non-finite optimization result at {it}")
                for key in ("reward", "vx_mae", "vy_mae", "yaw_mae", "tilt_deg", "lift_mm", "far_step2", "climb_pct",
                            "reward_vx", "reward_vy", "reward_yaw", "reward_lift", "reward_posture", "reward_smooth"):
                    accum[key] /= args.steps
                elapsed = time.monotonic() - begin
                stair_roll_deg = stair_roll_sum / max(stair_roll_n, 1.0)
                stair_win.append((done_sum, succ_sum))
                stair_succ = sum(x[1] for x in stair_win) / max(sum(x[0] for x in stair_win), 1)
                accum.update(iteration=it, elapsed_s=round(elapsed, 2), kl=loss["kl"],
                             vmax=env.cfg.max_speed, robustness=env.cfg.robustness,
                             stage=env.stage, stair_succ=round(stair_succ, 4), flat_surv=1.0,
                             teacher_loss=round(loss["teacher_loss"], 6), stair_roll_deg=round(stair_roll_deg, 2),
                             fps=round(args.steps * args.num_envs / (time.monotonic() - t)))
                writer.writerow(accum)
                log.flush()

                progress = min(1., max((it - start) / args.iterations, elapsed / args.max_seconds))
                next_display = int(40 * progress + 1e-9)
                next_check = int(20 * progress + 1e-9)
                next_save = int(10 * progress + 1e-9)
                reason = ("signal" if stopped else "wall-timer" if elapsed >= args.max_seconds else
                          "iterations" if it == start + args.iterations else None)
                if next_check > check_tick:
                    check_tick = next_check
                    fall_rate = accum["falls"] / (args.steps * args.num_envs)
                    healthy = fall_rate <= .03 and stair_roll_deg <= 25.0
                    print(f"checkpoint_health progress={5 * check_tick}% iteration={it} stage={env.stage} "
                          f"succ={stair_succ:.3f} fall_rate={fall_rate:.4f} tilt_deg={accum['tilt_deg']:.2f} "
                          f"stair_roll={stair_roll_deg:.2f} far_step2={accum['far_step2']:.1f} healthy={healthy}", flush=True)
                    if not healthy:
                        reason = "health-check"
                if it == start + 1 or next_display > display_tick or reason:
                    display_tick = next_display
                    print(f"iteration={it} progress={100 * progress:.1f}% wall_s={elapsed:.1f} "
                          f"succ={stair_succ:.3f} reward={accum['reward']:.3f} vx={accum['vx_mae']:.3f} "
                          f"yaw={accum['yaw_mae']:.3f} far2={accum['far_step2']:.1f} land=({int(accum['front_land'])}/{int(accum['rear_land'])}) "
                          f"tloss={accum['teacher_loss']:.4f} falls={int(accum['falls'])} fps={accum['fps']}", flush=True)
                extra_save = args.save_every and (it - start) % args.save_every == 0
                if reason or next_save > save_tick or extra_save:
                    save_tick = next_save
                    path = out / f"model_{it}.pt"
                    tmp = path.with_suffix(".tmp")
                    torch.save({"task": STEP2_TASK, "step2_repeat": True,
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
    p.add_argument("--stair-entry-teacher", type=Path)
    p.add_argument("--stair-entry-teacher-coef", type=float, default=0.6)
    p.add_argument("--iterations", type=int, default=400)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--nthread", type=int, default=16)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--gpu-memory-gib", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--robustness", type=float, default=0.04)
    p.add_argument("--stair-sample-stages", type=int, nargs="+", choices=range(len(D1_STAIR_STAGES)), default=[2, 4])
    p.add_argument("--stair-stage", type=int, choices=range(len(D1_STAIR_STAGES)), default=4)
    p.add_argument("--stair-mix-prev", type=float, default=0.3)
    p.add_argument("--stair-follow-bonus", type=float, default=3.0)
    p.add_argument("--stair-pitch-reward-weight", type=float, default=1.8)
    p.add_argument("--stair-max-vx", type=float, default=0.25)
    p.add_argument("--stair-top", type=float, default=4.0)
    p.add_argument("--stair-top-steps", type=int, default=50)
    p.add_argument("--stair-gait-hz", type=float, default=1.1)
    p.add_argument("--stair-mount-s", type=float, default=1.16)
    p.add_argument("--stair-step2-s", type=float, default=0.60)
    p.add_argument("--stair-step2-settle-s", type=float, default=0.22)
    p.add_argument("--stair-step2-hold-steps", type=int, default=25)
    p.add_argument("--stair-fixed-vx", type=float, default=0.25)
    p.add_argument("--episode-s", type=float, default=10.0)
    p.add_argument("--obs-taps", type=int, nargs="+", default=None)
    p.add_argument("--init-std", type=float, default=0.14)
    p.add_argument("--entropy-coef", type=float, default=0.002)
    p.add_argument("--desired-kl", type=float, default=0.006)
    p.add_argument("--lr", type=float, default=7e-5)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--max-seconds", type=float, default=1200.0)
    a = p.parse_args()
    run(a)


if __name__ == "__main__":
    main()
