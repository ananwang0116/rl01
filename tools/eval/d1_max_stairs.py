"""Independent evaluator and multi-view renderer for D1 Max stair-climbing + flat omni policies.

Usage:
    MUJOCO_GL=egl uv run python tools/eval/d1_max_stairs.py runs/d1_stairs_v1_s2/model_1000.pt --out runs/d1_stairs_v1_s2/eval
"""
import argparse
import csv
from dataclasses import replace
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch

from rl01.d1_01_flat_pilot_env import LEGS
from rl01.d1_06_stairs_env import D1_STAIR_STAGES, OmniEnv, STAIR_TREAD, STAIR_X0, build_model
from rl01.d1_07_train_stairs import load_policy
from rl01.go2_02_env import quat_to_R

STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS


def _run_batch(actor, cfg, stage, n, cmd_fn, *, yaw_deg=0.0, seconds=24.0, seed=719,
               stress=False, push_steps=(), sampled=False, action_std=0.0):
    run_cfg = replace(cfg, episode_s=max(cfg.episode_s, seconds + 2.0),
                      robustness=1.0 if stress else 0.0)
    env = OmniEnv(n, run_cfg, seed=seed, nthread=min(n, 8), training=False, stair_stage=stage)
    try:
        if stress:
            env.randomize_models(np.arange(n), scale=1.0)
        if yaw_deg != 0.0:
            yaw = np.full(n, np.radians(yaw_deg))
            env.state[:, env.root + 3] = np.cos(0.5 * yaw)
            env.state[:, env.root + 4] = 0.0
            env.state[:, env.root + 5] = 0.0
            env.state[:, env.root + 6] = np.sin(0.5 * yaw)
            env.heading_target[:] = 0.0

        steps = int(round(seconds / env.dt))
        poses = np.empty((steps + 1, n, env.state.shape[1]))
        poses[0] = env.state
        active = np.ones(n, dtype=bool)
        succeeded = np.zeros(n, dtype=bool)
        fell = np.zeros(n, dtype=bool)
        exited_to_flat = np.zeros(n, dtype=bool)

        mount_started = np.zeros(n, dtype=bool)
        first_trigger_who = [None] * n
        first_diag_pair = [None] * n
        mount_z_diffs = []
        diag_samples = []
        climb_rolls = []
        climb_pitch_errs = []
        max_abs_y = np.zeros(n)
        vx_hist = np.full((steps, n), np.nan)
        vy_hist = np.full((steps, n), np.nan)
        yaw_hist = np.full((steps, n), np.nan)
        x_hist = np.full((steps, n), np.nan)
        climb_hist = np.zeros((steps, n), dtype=bool)

        hs, ns = D1_STAIR_STAGES[stage]
        slope_rad = np.arctan2(hs, STAIR_TREAD)
        edge_x = STAIR_X0 + (ns - 1) * STAIR_TREAD
        rng_act = torch.Generator().manual_seed(seed + 17)
        rng_push = np.random.default_rng(seed + 99)

        with torch.inference_mode():
            for s in range(steps):
                if not active.any():
                    break
                if stress and s in push_steps:
                    ids = np.flatnonzero(active)
                    az = rng_push.uniform(-np.pi, np.pi, len(ids))
                    env.push(ids, scale=1.0, azimuth=az)
                cmds = cmd_fn(s, env)
                env.command[:] = cmds
                obs, _ = env.observations(noise=stress)
                act = actor(torch.as_tensor(obs, dtype=torch.float32))
                if sampled and action_std > 0:
                    act = act + torch.randn(act.shape, generator=rng_act) * action_std
                act_np = act.cpu().numpy()

                prev_climb = env.climb_active.copy()
                prev_mount = (env.mount_timer > 0.0).copy()
                _, _, info = env.step(act_np)

                poses[s + 1] = env.state
                wf = env.sensors[:, -1, env.wheel_sensor:env.wheel_sensor + 28].reshape(n, 4, 7)
                qx, qy = wf[:, :, 4], wf[:, :, 5]
                az_w = np.clip(np.abs(1 - 2 * (qx**2 + qy**2)), 0, 1)
                sup = env.radius * np.sqrt(1 - az_w**2) + env.half_width * az_w
                wbot = np.nan_to_num(wf[:, :, 2] - sup)
                touch = env.sensors[:, -1, env.touch_sensor:env.touch_sensor + 4] > 1.0
                _, _, g = env.body_state()
                pitch_up = np.arcsin(np.clip(-g[:, 0], -1.0, 1.0))

                for i in np.flatnonzero(active):
                    x_hist[s, i] = env.state[i, env.root]
                    vx_hist[s, i] = info["vx"][i]
                    vy_hist[s, i] = info["vy"][i]
                    yaw_hist[s, i] = env.measured_yaw()[i]
                    climb_hist[s, i] = bool(env.climb_active[i])
                    max_abs_y[i] = max(max_abs_y[i], abs(float(env.state[i, env.root + 1])))
                    if not prev_climb[i] and env.climb_active[i] and first_trigger_who[i] is None:
                        if env.mount_timer[i] > 0.0:
                            first_trigger_who[i] = "BOTH"
                            mount_started[i] = True
                        elif env.phase[i] >= 0.50:
                            first_trigger_who[i] = "FAR"
                        else:
                            first_trigger_who[i] = "FBL"
                    if env.mount_timer[i] > 0.0:
                        mount_z_diffs.append(abs(float(wbot[i, 0] - wbot[i, 1])))
                    if prev_mount[i] and env.mount_timer[i] <= 0.0 and first_diag_pair[i] is None:
                        first_diag_pair[i] = "FAR+RBL" if env.phase[i] >= 0.50 else "FBL+RAR"
                    if env.climb_active[i] and env.mount_timer[i] <= 0.0 and env.state[i, env.root] < edge_x:
                        climb_rolls.append(abs(float(np.degrees(info["roll"][i]))))
                        climb_pitch_errs.append(float(np.degrees(pitch_up[i] - slope_rad)))
                        if np.linalg.norm(env.command[i]) > 0.05:
                            diag = ((touch[i, 0] and touch[i, 3] and not touch[i, 1] and not touch[i, 2])
                                    or (touch[i, 1] and touch[i, 2] and not touch[i, 0] and not touch[i, 3]))
                            diag_samples.append(float(diag))
                    if prev_climb[i] and not env.climb_active[i] and env.state[i, env.root] > edge_x:
                        exited_to_flat[i] = True

                fell[active] |= info["fall"][active]
                succeeded[active] |= info["success"][active]
                active &= (~info["fall"]) & (~info["success"])

        n_trig = sum(x is not None for x in first_trigger_who)
        n_both = sum(x == "BOTH" for x in first_trigger_who)
        n_far = sum(x == "FAR" for x in first_trigger_who)
        n_fbl = sum(x == "FBL" for x in first_trigger_who)
        n_post = sum(x is not None for x in first_diag_pair)
        n_far_rbl = sum(x == "FAR+RBL" for x in first_diag_pair)
        summary = dict(
            stage=stage, stair=f"{int(hs*100)}cm/{ns}", n=n,
            success=int(succeeded.sum()), falls=int(fell.sum()),
            mount_both_pct=round(100.0 * n_both / max(n, 1), 1),
            far_first_pct=round(100.0 * n_far / max(n, 1), 1),
            fbl_first_pct=round(100.0 * n_fbl / max(n, 1), 1),
            triggered_pct=round(100.0 * n_trig / max(n, 1), 1),
            post_mount_far_rbl_pct=round(100.0 * n_far_rbl / max(n_post, 1), 1) if n_post else None,
            mount_sym_mm=round(1000.0 * float(np.mean(mount_z_diffs)), 1) if mount_z_diffs else None,
            diag_support_pct=round(100.0 * float(np.mean(diag_samples)), 1) if diag_samples else None,
            roll_rms_deg=round(float(np.sqrt(np.mean(np.square(climb_rolls)))), 2) if climb_rolls else None,
            pitch_err_mean_deg=round(float(np.mean(climb_pitch_errs)), 2) if climb_pitch_errs else None,
            max_abs_y_m=round(float(max_abs_y.max()), 3),
            exited_to_flat=int(exited_to_flat.sum()),
        )
        traces = dict(poses=poses, vx=vx_hist, vy=vy_hist, yaw=yaw_hist, x=x_hist, climb=climb_hist, dt=env.dt)
        return summary, traces
    finally:
        env.close()


def _render_strip(visual_model, poses, trial, step_indices, out_path, title, dt, views):
    renderer = mujoco.Renderer(visual_model, height=240, width=360)
    data = mujoco.MjData(visual_model)
    cam = mujoco.MjvCamera()
    root_adr = 1 + int(visual_model.joint("root").qposadr[0])
    try:
        cols = []
        for s in step_indices:
            if s >= poses.shape[0] or not np.isfinite(poses[s, trial]).all():
                continue
            mujoco.mj_setState(visual_model, data, poses[s, trial], STATE)
            mujoco.mj_forward(visual_model, data)
            pos = poses[s, trial, root_adr:root_adr + 3]
            row_imgs = []
            for v_name, az, el, dist in views:
                cam.lookat[:] = (pos[0] + 0.08, pos[1], max(0.25, pos[2] - 0.12))
                cam.azimuth, cam.elevation, cam.distance = az, el, dist
                renderer.update_scene(data, camera=cam)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                img = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(img)
                draw.text((6, 4), f"{v_name} t={s*dt:.2f}s", fill="#111111")
                row_imgs.append(img)
            col = Image.new("RGB", (360, 240 * len(row_imgs)), "#ffffff")
            for ri, im in enumerate(row_imgs):
                col.paste(im, (0, ri * 240))
            cols.append(col)
        if not cols:
            return
        sheet = Image.new("RGB", (360 * len(cols), cols[0].height + 24), "#ffffff")
        ImageDraw.Draw(sheet).text((8, 5), title, fill="#111111")
        for ci, col in enumerate(cols):
            sheet.paste(col, (ci * 360, 24))
        sheet.save(out_path)
    finally:
        renderer.close()


def _plot_curves(metrics_csv: Path, out_png: Path):
    if not metrics_csv.is_file():
        return
    with metrics_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    it = [float(r["iteration"]) for r in rows]
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True, constrained_layout=True)
    panels = [
        ("reward", "Mean Reward"),
        ("stair_succ", "Cur Stage Success"),
        ("stage", "Curriculum Stage"),
        ("robustness", "Robustness Scale"),
        ("falls", "Falls / Iter"),
        ("stair_roll_deg", "Stair Roll Abs Deg"),
    ]
    for ax, (col, label) in zip(axes.flat, panels):
        if col in rows[0]:
            ax.plot(it, [float(r[col]) for r in rows], lw=1.4)
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[2, 0].set_xlabel("Iteration")
    axes[2, 1].set_xlabel("Iteration")
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def evaluate(checkpoint: Path, output: Path, *, seed=719, n_envs=8, render=True, sampled=False):
    actor, cfg = load_policy(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    report = {"checkpoint": str(checkpoint), "seed": seed, "straight": {}, "angled": {}, "wasd": {}, "stress": {}}

    # 1. Straight approach suite
    straight_cases = [
        ("5cm_5_0.45", 0, 0.45, 10.0),
        ("10cm_5_0.45", 2, 0.45, 12.0),
        ("15cm_5_0.45", 4, 0.45, 14.0),
        ("15cm_10_0.50", 5, 0.50, 18.0),
        ("15cm_15_0.50", 6, 0.50, 22.0),
        ("15cm_20_0.35", 7, 0.35, 28.0),
        ("15cm_20_0.60", 7, 0.60, 22.0),
        ("15cm_20_1.00", 7, 1.00, 18.0),
        ("15cm_20_1.25", 7, 1.25, 16.0),
        ("15cm_20_2.00_free", 7, 2.00, 16.0),
    ]
    traces_20 = None
    for name, stg, vx, secs in straight_cases:
        res, tr = _run_batch(actor, cfg, stg, n_envs, lambda _s, _e, v=vx: np.array([v, 0.0, 0.0]),
                             seconds=secs, seed=seed)
        if name == "15cm_20_2.00_free":
            cl = tr["climb"]
            vx_m = tr["vx"]
            app_vx = float(np.nanmax(vx_m[:30]))
            cl_vx = float(np.nanpercentile(vx_m[cl], 95)) if cl.any() else float("nan")
            exit_mask = (~cl) & (tr["x"] > 5.8)
            ex_vx = float(np.nanmax(vx_m[exit_mask])) if exit_mask.any() else float("nan")
            res["approach_max_vx"] = round(app_vx, 3)
            res["climb_vx_p95"] = round(cl_vx, 3)
            res["top_exit_max_vx"] = round(ex_vx, 3)
        report["straight"][name] = res
        print(f"[straight] {name:17s}: succ={res['success']}/{n_envs} falls={res['falls']} "
              f"both={res['mount_both_pct']}% far_rbl={res['post_mount_far_rbl_pct']}% "
              f"diag={res['diag_support_pct']}% roll_rms={res['roll_rms_deg']} exit={res['exited_to_flat']}", flush=True)
        if name == "15cm_20_0.60":
            traces_20 = tr

    # 2. Angled approach suite (+10 deg -> FAR first, -10 deg -> FBL first)
    traces_far = None
    for name, stg, ydeg, secs in [
        ("15cm_10_yaw+10", 5, 10.0, 18.0),
        ("15cm_10_yaw-10", 5, -10.0, 18.0),
        ("15cm_20_yaw+10", 7, 10.0, 24.0),
        ("15cm_20_yaw-10", 7, -10.0, 24.0),
    ]:
        res, tr = _run_batch(actor, cfg, stg, n_envs, lambda _s, _e: np.array([0.45, 0.0, 0.0]),
                             yaw_deg=ydeg, seconds=secs, seed=seed + 100)
        report["angled"][name] = res
        print(f"[angled]   {name:17s}: succ={res['success']}/{n_envs} falls={res['falls']} "
              f"FAR1st={res['far_first_pct']}% FBL1st={res['fbl_first_pct']}% BOTH={res['mount_both_pct']}%", flush=True)
        if name == "15cm_20_yaw+10":
            traces_far = tr

    # 3. WASD interactive checks on 15cm/20-step (double dynamic stop-and-restart)
    def double_stop_restart_cmd(s, _e):
        if 240 <= s < 340:
            return np.array([0.0, 0.0, 0.0])  # Stop #1 (2.0 s around Step 6)
        if 520 <= s < 620:
            return np.array([0.0, 0.0, 0.0])  # Stop #2 (2.0 s around Step 13)
        if s >= 620:
            return np.array([1.00, 0.0, 0.0])  # Restart at 1.00 m/s!
        return np.array([0.55, 0.0, 0.0])

    res_stop, tr_stop = _run_batch(actor, cfg, 7, n_envs, double_stop_restart_cmd, seconds=28.0, seed=seed + 200)
    s1 = float(np.nanmax(tr_stop["x"][240, :] - np.nanmin(tr_stop["x"][245:340, :], axis=0)))
    s2 = float(np.nanmax(tr_stop["x"][520, :] - np.nanmin(tr_stop["x"][525:620, :], axis=0)))
    res_stop["max_back_slide_mm"] = round(1000.0 * max(s1, s2), 1)
    res_stop["climb_held_stop1_pct"] = round(100.0 * float(tr_stop["climb"][245:340].mean()), 1)
    res_stop["climb_held_stop2_pct"] = round(100.0 * float(tr_stop["climb"][525:620].mean()), 1)
    report["wasd"]["double_stop_restart"] = res_stop
    print(f"[wasd]     double_stop_re: succ={res_stop['success']}/{n_envs} falls={res_stop['falls']} "
          f"slide={res_stop['max_back_slide_mm']}mm held=({res_stop['climb_held_stop1_pct']}%/{res_stop['climb_held_stop2_pct']}%)", flush=True)

    def wasd_adj_cmd(s, _e):
        if 200 <= s < 250:
            return np.array([0.40, 0.14, 0.0])   # W+A
        if 280 <= s < 330:
            return np.array([0.40, -0.14, 0.0])  # W+D
        if 360 <= s < 400:
            return np.array([0.40, 0.0, 0.22])   # W+Q
        if 420 <= s < 460:
            return np.array([0.40, 0.0, -0.22])  # W+E
        if 490 <= s < 520:
            return np.array([-0.22, 0.0, 0.0])   # brief S
        return np.array([0.55, 0.0, 0.0])

    res_wasd, tr_wasd = _run_batch(actor, cfg, 7, n_envs, wasd_adj_cmd, seconds=28.0, seed=seed + 300)
    res_wasd["back_vx_min"] = round(float(np.nanmin(tr_wasd["vx"][505:520])), 3)
    report["wasd"]["wasd_maneuver_sequence"] = res_wasd
    print(f"[wasd]     W+ADQE+S      : succ={res_wasd['success']}/{n_envs} falls={res_wasd['falls']} "
          f"back_vx_min={res_wasd['back_vx_min']} exit={res_wasd['exited_to_flat']}", flush=True)

    # 4. Full Stress suite (rob=1.0 DR + 360 deg pushes mid-stair)
    push_steps = (160, 320, 480, 640, 800)
    for name, stg, secs in [("15cm_10_stress_det", 5, 20.0), ("15cm_20_stress_det", 7, 26.0)]:
        res, _ = _run_batch(actor, cfg, stg, n_envs, lambda _s, _e: np.array([0.55, 0.0, 0.0]),
                            seconds=secs, seed=seed + 400, stress=True, push_steps=push_steps)
        report["stress"][name] = res
        print(f"[stress]   {name:18s}: succ={res['success']}/{n_envs} falls={res['falls']}", flush=True)
    if sampled:
        res_s, _ = _run_batch(actor, cfg, 7, n_envs, lambda _s, _e: np.array([0.55, 0.0, 0.0]),
                              seconds=26.0, seed=seed + 500, stress=True, push_steps=push_steps,
                              sampled=True, action_std=0.18)
        report["stress"]["15cm_20_stress_sampled"] = res_s
        print(f"[stress]   15cm_20_sampled   : succ={res_s['success']}/{n_envs} falls={res_s['falls']}", flush=True)

    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    _plot_curves(checkpoint.with_name("metrics.csv"), output / "training_curves.png")

    if render:
        vis_m = build_model(visual=True, exclude_hip_base=cfg.twist_turn, stair_stage=7, stair_top=cfg.stair_top)
        try:
            if traces_20 is not None:
                # Entry mount + first diagonal step
                _render_strip(vis_m, traces_20["poses"], 0, range(35, 90, 4),
                              output / "straight_entry_both.png",
                              "Straight Entry: Both Front Legs Bend -> Lift -> FAR+RBL First",
                              traces_20["dt"], [("Side", 90, -10, 1.8), ("Front3/4", 145, -20, 1.9)])
                # Mid-stair diagonal climbing (side + rear 3/4 matching jpeg/up.mp4)
                _render_strip(vis_m, traces_20["poses"], 0, range(230, 320, 6),
                              output / "mid_stair_diagonal.png",
                              "Mid-Stair Diagonal Climbing (15cm x 25cm, 20 Steps)",
                              traces_20["dt"], [("Side", 90, -10, 1.9), ("Rear3/4", 215, -22, 1.9), ("Overhead", 90, -88, 1.6)])
                # Top landing exit to flat
                last_valid = int(np.sum(np.isfinite(traces_20["x"][:, 0])))
                exit_start = max(10, last_valid - 120)
                _render_strip(vis_m, traces_20["poses"], 0, range(exit_start, last_valid, 10),
                              output / "top_exit_wasd.png",
                              "Top Landing Arrival & Exit Back to Flat Rolling",
                              traces_20["dt"], [("Side", 90, -10, 1.9), ("Front3/4", 145, -20, 1.9)])
            if traces_far is not None:
                _render_strip(vis_m, traces_far["poses"], 0, range(35, 90, 4),
                              output / "angled_entry_far.png",
                              "Angled Entry (+10 deg): FAR Bends & Lifts First",
                              traces_far["dt"], [("Front3/4", 150, -20, 1.9), ("Overhead", 90, -88, 1.6)])
            if tr_stop is not None:
                _render_strip(vis_m, tr_stop["poses"], 0, range(230, 385, 12),
                              output / "mid_stop_restart.png",
                              "Dynamic Mid-Stair Stop (2.0s Hold) & Restart Climbing",
                              tr_stop["dt"], [("Side", 90, -10, 1.9), ("Front3/4", 145, -20, 1.9)])
        finally:
            pass
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=719)
    p.add_argument("--num-envs", type=int, default=8)
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--sampled", action="store_true")
    a = p.parse_args()
    evaluate(a.checkpoint, a.out, seed=a.seed, n_envs=a.num_envs, render=not a.no_render, sampled=a.sampled)


if __name__ == "__main__":
    main()
