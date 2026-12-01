"""Train and evaluate D1 Max from the loaded third-tread pose."""
import argparse
from collections import deque
import csv
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from rl01.base_02_ppo import ActorCritic, PPO
from rl01.d1_10_stair_stance_env import N_ACT, N_CRITIC, N_OBS, StanceStairConfig, StanceStairsEnv

TASK = "d1-max-stair-stance-v1"
DEFAULT_STANCE = Path("runs/d1_stairs_static_stance_front_plus10/summary.json")


class RightFrontActor(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.requires_grad_(False)
        n_obs = base[0].in_features
        self.correction = torch.nn.Sequential(
            torch.nn.Linear(n_obs, 96), torch.nn.ELU(),
            torch.nn.Linear(96, 64), torch.nn.ELU(), torch.nn.Linear(64, 3),
        )
        torch.nn.init.zeros_(self.correction[-1].weight)
        torch.nn.init.zeros_(self.correction[-1].bias)

    def forward(self, obs):
        common = obs[..., :-1]
        original = self.base(common)
        right = original[..., 3:6] + obs[..., -1:] * self.correction(common)
        return torch.cat((original[..., :3], right, original[..., 6:]), dim=-1)


def policy(cfg):
    heading_dims = 2 * cfg.heading_tracking
    model = ActorCritic(N_OBS + heading_dims, N_CRITIC + heading_dims, N_ACT,
                        hidden=(192, 128, 64), init_std=.32)
    if cfg.right_front_refine:
        model.actor = RightFrontActor(model.actor)
    return model


def load_checkpoint(checkpoint):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["task"] != TASK:
        raise ValueError(f"Unexpected checkpoint task in {checkpoint}")
    cfg = StanceStairConfig(**payload["env"])
    model = policy(cfg)
    model.load_state_dict(payload["model"])
    return model.actor.eval(), payload["stance"], cfg


def train(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    stance = json.loads(args.stance.read_text())
    cfg = StanceStairConfig(tread_depth=args.tread_depth, wheel_width=args.wheel_width,
                           wheel_diameter=args.wheel_diameter,
                           front_clearance_reward=args.front_clearance_reward,
                           heading_tracking=args.heading_tracking, right_knee_flex_reward=args.right_knee_flex_reward)
    args.output.mkdir(parents=True, exist_ok=False)
    run_config = {**vars(args), "env": asdict(cfg)}
    run_config = {key: str(val) if isinstance(val, Path) else val for key, val in run_config.items()}
    (args.output / "config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    ac = policy(cfg).to(device)
    if args.init_from:
        checkpoint = torch.load(args.init_from, map_location=device, weights_only=True)
        if checkpoint["task"] != TASK:
            raise ValueError(f"Unexpected checkpoint task in {args.init_from}")
        weights = checkpoint["model"]
        for key in ("actor.0.weight", "critic.0.weight"):
            old = weights[key]
            current = ac.state_dict()[key]
            if old.shape != current.shape:
                keep = min(old.shape[1], current.shape[1])
                current.zero_()
                current[:, :keep] = old[:, :keep]
                weights[key] = current
        ac.load_state_dict(weights)
        with torch.no_grad():
            ac.std.fill_(.28)
    else:
        torch.nn.init.zeros_(ac.actor[-1].weight)
        torch.nn.init.zeros_(ac.actor[-1].bias)
    ppo = PPO(ac, lr=3e-4, gamma=.995, epochs=4, desired_kl=.012, entropy_coef=.003)
    env = StanceStairsEnv(args.num_envs, stance, cfg, seed=args.seed, nthread=args.nthread)
    shape = (args.steps, args.num_envs)
    obs, cobs = env.observations()
    widths = {"obs": obs.shape[1], "cobs": cobs.shape[1], "act": N_ACT, "mu": N_ACT, "sigma": N_ACT}
    storage = {key: torch.empty((*shape, width), device=device) for key, width in widths.items()}
    storage.update({key: torch.empty(shape, device=device) for key in ("logp", "val", "rew", "done")})
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    obs, cobs = map(tensor, (obs, cobs))
    recent = deque(maxlen=200)
    start = time.monotonic()
    fields = ("iteration", "elapsed_s", "reward", "success", "falls", "timeouts", "stair_succ",
              "front_land", "rear_land", "pair_switch", "vx", "kl", "front_clearance_reward", "right_knee_flex_reward")
    try:
        with (args.output / "metrics.csv").open("w", newline="") as log:
            writer = csv.DictWriter(log, fieldnames=fields)
            writer.writeheader()
            for iteration in range(1, args.iterations + 1):
                row = dict.fromkeys(fields, 0)
                for k in range(args.steps):
                    action, logp, value, mu, sigma = ac.act(obs, cobs)
                    reward, done, info = env.step(action.cpu().numpy())
                    rew = tensor(reward)
                    terminal = info["timeout"]
                    if terminal.any():
                        with torch.no_grad():
                            rew[torch.as_tensor(terminal, device=device)] += ppo.gamma * ac.value(tensor(info["terminal_critic"]))
                    sample = dict(obs=obs, cobs=cobs, act=action, mu=mu, sigma=sigma, logp=logp,
                                  val=value, rew=rew, done=tensor(done))
                    for key, values in sample.items():
                        storage[key][k] = values
                    obs, cobs = map(tensor, env.observations())
                    recent.extend(info["success"][done].tolist())
                    row["reward"] += reward.mean() / args.steps
                    row["vx"] += info["dx"].mean() / (args.steps * env.dt)
                    row["front_clearance_reward"] += info["front_clearance_reward"].mean() / args.steps
                    row["right_knee_flex_reward"] += info["right_knee_flex_reward"].mean() / args.steps
                    for key, signal in (("success", "success"), ("falls", "fall"),
                                        ("timeouts", "timeout"), ("pair_switch", "switched")):
                        row[key] += int(info[signal].sum())
                    row["front_land"] += int(info["landed"][:, :2].sum())
                    row["rear_land"] += int(info["landed"][:, 2:].sum())
                with torch.no_grad():
                    next_value = ac.value(cobs)
                stats = ppo.update(storage, next_value)
                row.update(iteration=iteration, elapsed_s=round(time.monotonic() - start, 1),
                           stair_succ=sum(recent) / max(1, len(recent)), kl=stats["kl"])
                writer.writerow(row)
                log.flush()
                if iteration == 1 or iteration % 10 == 0:
                    print(f'iter={iteration} time={row["elapsed_s"]:.1f}s reward={row["reward"]:.3f} '
                          f'vx={row["vx"]:.3f} top={row["success"]} rolling_top={row["stair_succ"]:.2%} '
                          f'fall={row["falls"]} land={row["front_land"]}/{row["rear_land"]} '
                          f'pairs={row["pair_switch"]}', flush=True)
                if iteration % args.save_every == 0 or iteration == args.iterations:
                    checkpoint = args.output / f"model_{iteration}.pt"
                    pending = checkpoint.with_suffix(".tmp")
                    torch.save(dict(task=TASK, iteration=iteration, model=ac.state_dict(),
                                    env=asdict(cfg), stance=stance), pending)
                    pending.replace(checkpoint)
    finally:
        env.close()
    print(f"stage_complete iteration={args.iterations} wall_s={time.monotonic() - start:.1f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stance", type=Path, default=DEFAULT_STANCE)
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--tread-depth", type=float, default=.265)
    parser.add_argument("--wheel-diameter", type=float, default=.19, help="Wheel diameter in meters")
    parser.add_argument("--wheel-width", type=float, help="Optional override of the MJCF axial width in meters")
    parser.add_argument("--front-clearance-reward", type=float, default=1.0)
    parser.add_argument("--right-knee-flex-reward", type=float, default=0.0,
                        help="Weight right-front knee flexion that lifts the wheel before tread four")
    parser.add_argument("--heading-tracking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--nthread", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.steps, args.num_envs, args.iterations, args.save_every) < 1 or args.steps * args.num_envs < 4:
        parser.error("training needs positive dimensions and at least four rollout samples")
    if (args.tread_depth <= 0 or args.wheel_diameter <= 0
            or (args.wheel_width is not None and args.wheel_width <= 0)
            or min(args.front_clearance_reward, args.right_knee_flex_reward) < 0):
        parser.error("geometry dimensions must be positive and reward weights nonnegative")
    train(args)


if __name__ == "__main__":
    main()
