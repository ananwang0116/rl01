"""Fit a right-front correction from successful first-step simulations."""
import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from rl01.d1_01_flat_pilot_env import LEGS
from rl01.d1_02_champ_ik import WheelLegIK
from rl01.d1_06_stairs_env import STAIR_X0
from rl01.d1_10_stair_stance_env import START_LEVELS, StanceStairsEnv
from rl01.d1_11_train_stair_stance import TASK, load_checkpoint, policy
from rl01.go2_02_env import quat_to_R

RIGHT = slice(3, 6)


class LiftDemonstration:
    """Generate training labels. The loaded policy never calls this controller."""
    def __init__(self, env):
        self.env = env
        model = env.model
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        mujoco.mj_forward(model, data)
        self.ik = WheelLegIK(model, data, LEGS, data.qpos[env.leg_q], env.wheels)
        self.hips = np.array([model.body(f"{leg}_ABAD_LINK").pos for leg in LEGS])
        shoulder = model.body("FAR_HIP_LINK").pos
        knee = model.body("FAR_KNEE_LINK").pos
        self.knee_y = shoulder[1] + knee[1]
        self.shoulder_z = shoulder[2]
        back = model.geom("BASE_LINK_collision")
        self.ceiling = back.pos[2] + back.size[2] - .012
        self.start = env.start_sensors[env.wheel_frame[1]:env.wheel_frame[1] + 3].copy()
        self.end_x = STAIR_X0 + START_LEVELS[1] * env.cfg.tread_depth + .096

    def targets(self):
        env = self.env
        t = (env.age + 1) * env.dt
        u = np.clip(np.column_stack((t / .24, (t - .24) / .40, (t - .64) / .25)), 0, 1)
        lift, move, plant = (u * u * (3 - 2 * u)).T
        centers = env.wheel_state()[0].copy()
        centers[:, 1, 0] = self.start[0] + .095 * lift + (self.end_x - self.start[0] - .095) * move
        centers[:, 1, 1] = self.start[1]
        centers[:, 1, 2] = self.start[2] + .175 * lift + (env.cfg.height - .175) * plant
        root = env.state[:, 1:8]
        local = np.einsum("nki,nij->nkj", centers - root[:, None, :3], quat_to_R(root[:, 3:])) - self.hips
        q = (self.ik.solve(local) + self.ik.home_correction)[:, 1]
        abd = q[:, 0]
        constant = self.hips[1, 2] + np.sin(abd) * self.knee_y + np.cos(abd) * self.shoulder_z
        hip_max = np.arccos(np.clip((constant - self.ceiling) /
                                   (np.cos(abd) * self.ik.thigh_len[1]), -1, 1))
        q[:, 1] = np.minimum(q[:, 1], hip_max)
        return np.clip((q - env.hold_ctrl[env.leg_act[RIGHT]]) / [.40, 1.45, 1.65], -1, 1)


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    base, stance, original_cfg = load_checkpoint(args.init_from)
    if original_cfg.right_front_refine:
        raise ValueError("Use an unrefined base policy")
    cfg = replace(original_cfg, right_front_refine=True)
    device = torch.device(args.device)
    model = policy(cfg)
    actor = model.actor
    actor.base.load_state_dict(base.state_dict())
    model.to(device)
    optimizer = torch.optim.Adam(actor.correction.parameters(), lr=.001)
    env = StanceStairsEnv(args.num_envs, stance, cfg, seed=args.seed, nthread=args.nthread, training=False)
    teacher = LiftDemonstration(env)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps({
        "base": str(args.init_from), "rounds": args.iterations, "env": asdict(cfg),
        "method": "right-front-only imitation with learner-state corrections",
    }, indent=2) + "\n")
    ids = np.arange(args.num_envs)
    start = time.monotonic()
    fields = ("iteration", "elapsed_s", "loss", "landed_fourth", "fell", "teacher_mix")
    try:
        with (args.output / "metrics.csv").open("w", newline="") as log:
            writer = csv.DictWriter(log, fieldnames=fields)
            writer.writeheader()
            for iteration in range(1, args.iterations + 1):
                env.reset(ids)
                obs_batch, target_batch = [], []
                landed = np.zeros(env.n, dtype=bool)
                fell = np.zeros(env.n, dtype=bool)
                teacher_mix = max(.05, 1. - (iteration - 1) / 35)
                mix = np.full((env.n, 1), teacher_mix)
                mix[::5] = 1.
                mix[1::5] = 0. if iteration > 30 else teacher_mix
                with torch.no_grad():
                    for _ in range(round(1.42 / env.dt)):
                        obs, _ = env.observations()
                        inp = torch.from_numpy(obs).to(device)
                        action = actor(inp).cpu().numpy()
                        original = actor.base(inp[:, :-1]).cpu().numpy()
                        blend = obs[:, -1:]
                        target = original[:, RIGHT] + blend * (teacher.targets() - original[:, RIGHT])
                        valid = (blend[:, 0] > .08) & ~fell & ~landed
                        if valid.any():
                            obs_batch.append(obs[valid])
                            target_batch.append(target[valid])
                        action[:, RIGHT] += mix * (target - action[:, RIGHT])
                        _, _, info = env.step(action)
                        landed |= (env.right_front_hold >= 12) & ~fell
                        fell |= info["fall"]
                x = torch.as_tensor(np.concatenate(obs_batch), device=device)
                y = torch.as_tensor(np.concatenate(target_batch), device=device, dtype=torch.float32)
                loss_sum = 0.
                updates = 0
                for indices in torch.randperm(len(x), device=device).split(512):
                    pred = actor(x[indices])[:, RIGHT]
                    loss = (pred - y[indices]).square().mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    loss_sum += loss.item()
                    updates += 1
                row = dict(iteration=iteration, elapsed_s=round(time.monotonic() - start, 1),
                           loss=loss_sum / updates, landed_fourth=int(landed.sum()),
                           fell=int(fell.sum()), teacher_mix=teacher_mix)
                writer.writerow(row)
                log.flush()
                if iteration == 1 or iteration % 10 == 0:
                    print(row, flush=True)
                if iteration % args.save_every == 0 or iteration == args.iterations:
                    out = args.output / f"model_{iteration}.pt"
                    pending = out.with_suffix(".tmp")
                    torch.save(dict(task=TASK, iteration=iteration, model=model.state_dict(),
                                    env=asdict(cfg), stance=stance), pending)
                    pending.replace(out)
    finally:
        env.close()
    print(f"stage_complete iteration={args.iterations}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-from", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--num-envs", type=int, default=40)
    parser.add_argument("--nthread", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.iterations, args.save_every, args.num_envs) < 1:
        parser.error("iterations, save interval, and environment count must be positive")
    run(args)


if __name__ == "__main__":
    main()
