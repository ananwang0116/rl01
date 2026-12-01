"""Replay the trained D1 Max stair policy from the loaded stance."""
import argparse
import copy
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch

from rl01.d1_01_flat_pilot_env import STATE
from rl01.d1_10_stair_stance_env import PAIRS, START_LEVELS, StanceStairsEnv
from rl01.d1_11_train_stair_stance import load_checkpoint

LABELS = ("FL", "FR", "RL", "RR")
TREAD_EDGE_MARGIN_M = .005


def real_support(env, data):
    result = np.full(4, -1)
    force = np.zeros(6)
    levels = {geom: index for index, geom in enumerate(env.stair_geom, 1)}
    levels[env.model.geom("floor").id] = 0
    wheel_ids = {geom: index for index, geom in enumerate(env.wheels)}
    for i, contact in enumerate(data.contact):
        if abs(contact.frame[2]) < .8:
            continue
        a, b = contact.geom
        if b in wheel_ids:
            a, b = b, a
        if a in wheel_ids and b in levels:
            if levels[b] > 0:
                edge = env.model.geom_pos[b, 0] - env.model.geom_size[b, 0]
                # A stair box's front corner can carry a vertical load even
                # while the wheel center is still downhill of the tread.
                if data.geom_xpos[a, 0] < edge or contact.pos[0] < edge + TREAD_EDGE_MARGIN_M:
                    continue
            mujoco.mj_contactForce(env.model, data, i, force)
            if force[0] > 5:
                idx = wheel_ids[a]
                result[idx] = max(result[idx], levels[b])
    return result


@torch.inference_mode()
def evaluate(actor, stance, cfg, trials):
    env = StanceStairsEnv(trials, stance, cfg, training=False, nthread=6)
    frictions = np.r_[.9, np.linspace(*cfg.friction_range, trials - 1)]
    env.models = [copy.copy(env.model) for _ in frictions]
    for model, friction in zip(env.models, frictions):
        model.geom_friction[env.wheels, 0] = friction
    d = [mujoco.MjData(model) for model in env.models]
    live = np.ones(trials, dtype=bool)
    real_level = np.tile(START_LEVELS, (trials, 1))
    first_lift = np.full((trials, 4), np.nan)
    first_landing = np.full((trials, 4), np.nan)
    _, bottom, _, _ = env.wheel_state()
    start_bottom = bottom.copy()
    peak_front_lift = np.zeros((trials, 2))
    initial_knee_deg = float(np.degrees(env.initial_right_knee_angle))
    minimum_right_knee = np.full(trials, initial_knee_deg)
    knee_at_right_lift = np.full(trials, initial_knee_deg)
    hip_delta_at_right_lift = np.zeros(trials)
    right_hip_q = env.leg_q[4]
    right_lift_before_fourth = np.zeros(trials)
    for i, model in enumerate(env.models):
        mujoco.mj_setState(model, d[i], env.state[i], STATE)
        d[i].ctrl[:] = env.control[i]
        mujoco.mj_forward(model, d[i])
        if not np.array_equal(real_support(env, d[i]), START_LEVELS):
            raise RuntimeError(f"Trial {i} does not begin in the intended stance")
    rows = [dict(friction=float(friction), falls=False, reached_top=False, pair_switches=0,
                 final_s=None, max_x_m=float(env.state[i, 1]), max_abs_yaw_deg=0.0,
                 max_abs_lateral_m=0.0, both_front_on_fourth_s=None,
                 first_pair_switch_s=None, right_fourth_support_s=0.0,
                 max_right_fourth_contiguous_s=0.0) for i, friction in enumerate(frictions)]
    top_hold = np.zeros(trials, dtype=int)
    fourth_hold = np.zeros(trials, dtype=int)
    right_fourth_hold = np.zeros(trials, dtype=int)
    base = env.model.body("BASE_LINK").id
    for tick in range(env.max_steps):
        _, _, info = env.step(actor(torch.from_numpy(env.observations()[0])).numpy())
        _, bottom, _, _ = env.wheel_state()
        for i in np.flatnonzero(live):
            mujoco.mj_setState(env.models[i], d[i], env.state[i], STATE)
            d[i].ctrl[:] = env.control[i]
            mujoco.mj_forward(env.models[i], d[i])
            support = real_support(env, d[i])
            now = (tick + 1) * env.dt
            real_level[i] = np.maximum(real_level[i], support)
            peak_front_lift[i] = np.maximum(peak_front_lift[i], bottom[i, :2] - start_bottom[i, :2])
            if np.isnan(first_landing[i, 1]):
                angle = float(np.degrees(env.right_knee_angle(d[i].qpos[env.right_knee_q])))
                minimum_right_knee[i] = min(minimum_right_knee[i], angle)
                lift = bottom[i, 1] - start_bottom[i, 1]
                if lift > right_lift_before_fourth[i]:
                    right_lift_before_fourth[i] = lift
                    knee_at_right_lift[i] = angle
                    hip_delta_at_right_lift[i] = np.degrees(d[i].qpos[right_hip_q] - env.hold_q[4])
            lifted = (support < 0) & (bottom[i] > start_bottom[i] + .015) & np.isnan(first_lift[i])
            first_lift[i, lifted] = now
            advanced = (support > START_LEVELS) & np.isnan(first_landing[i])
            first_landing[i, advanced] = now
            if info["switched"][i] and rows[i]["first_pair_switch_s"] is None:
                rows[i]["first_pair_switch_s"] = round(now, 2)
            if support[1] == 4:
                rows[i]["right_fourth_support_s"] += env.dt
                right_fourth_hold[i] += 1
                rows[i]["max_right_fourth_contiguous_s"] = max(
                    rows[i]["max_right_fourth_contiguous_s"], right_fourth_hold[i] * env.dt,
                )
            else:
                right_fourth_hold[i] = 0
            fourth_hold[i] = fourth_hold[i] + 1 if np.all(support[:2] == 4) else 0
            if fourth_hold[i] >= np.ceil(.10 / env.dt) and rows[i]["both_front_on_fourth_s"] is None:
                rows[i]["both_front_on_fourth_s"] = round(now, 2)
            top_hold[i] = top_hold[i] + 1 if np.all(support == cfg.steps) else 0
            reached = top_hold[i] >= np.ceil(.25 / env.dt) and not info["fall"][i]
            yaw = np.degrees(np.arctan2(d[i].xmat[base, 3], d[i].xmat[base, 0]))
            rows[i].update(pair_switches=rows[i]["pair_switches"] + int(info["switched"][i]),
                           max_x_m=max(rows[i]["max_x_m"], float(env.state[i, 1])),
                           max_abs_yaw_deg=max(rows[i]["max_abs_yaw_deg"], abs(float(yaw))),
                           max_abs_lateral_m=max(rows[i]["max_abs_lateral_m"], abs(float(d[i].qpos[1]))),
                           falls=bool(info["fall"][i]), reached_top=bool(reached))
            if reached or info["fall"][i] or info["timeout"][i]:
                live[i] = False
                rows[i]["final_s"] = round(now, 2)
        if not live.any():
            break
    env.close()
    for i, row in enumerate(rows):
        row["right_fourth_support_s"] = round(row["right_fourth_support_s"], 3)
        time_by_leg = first_lift[i]
        row["first_lift_s"] = {leg: round(float(t), 3) if np.isfinite(t) else None
                               for leg, t in zip(LABELS, time_by_leg)}
        row["first_higher_tread_s"] = {leg: round(float(t), 3) if np.isfinite(t) else None
                                       for leg, t in zip(LABELS, first_landing[i])}
        pair = PAIRS[0]
        row["right_front_left_rear_first"] = bool(
            np.isfinite(time_by_leg[pair]).all()
            and time_by_leg[pair].max() <= np.nan_to_num(time_by_leg[~pair], nan=np.inf).min()
        )
        row["max_tread"] = dict(zip(LABELS, real_level[i].tolist()))
        row["peak_front_wheel_bottom_lift_m"] = dict(zip(LABELS[:2], peak_front_lift[i].tolist()))
        row["initial_right_knee_deg"] = round(initial_knee_deg, 2)
        row["min_right_knee_before_fourth_deg"] = round(float(minimum_right_knee[i]), 2)
        row["right_knee_at_peak_lift_before_fourth_deg"] = round(float(knee_at_right_lift[i]), 2)
        row["right_hip_delta_at_peak_lift_before_fourth_deg"] = round(float(hip_delta_at_right_lift[i]), 2)
    return rows, 2 * env.radius, 2 * env.half_width


def replay_action(actor, env, policy_batch):
    obs = torch.from_numpy(env.observations()[0])
    return actor(obs.expand(policy_batch, -1).contiguous())[:1].numpy()


@torch.inference_mode()
def replay(actor, stance, cfg, friction, policy_batch=1):
    env = StanceStairsEnv(1, stance, cfg, visual=True, training=False)
    env.model.geom_friction[env.wheels, 0] = friction
    data = mujoco.MjData(env.model)
    poses, labels = [], []
    for tick in range(env.max_steps + 1):
        poses.append(env.state[0].copy())
        mujoco.mj_setState(env.model, data, env.state[0], STATE)
        data.ctrl[:] = env.control[0]
        mujoco.mj_forward(env.model, data)
        support = real_support(env, data)
        pair = "FR + RL" if env.pair[0] == 0 else "FL + RR"
        labels.append(f'{tick * env.dt:05.2f}s  |  Cue {pair}  |  Treads ' +
                      " / ".join(str(level) if level >= 0 else "air" for level in support))
        if tick == env.max_steps:
            break
        _, done, _ = env.step(replay_action(actor, env, policy_batch))
        if done[0]:
            poses.append(env.state[0].copy())
            mujoco.mj_setState(env.model, data, env.state[0], STATE)
            data.ctrl[:] = env.control[0]
            mujoco.mj_forward(env.model, data)
            labels.append(f'{(tick + 1) * env.dt:05.2f}s  |  Final  |  Treads ' +
                          " / ".join(str(level) if level >= 0 else "air" for level in real_support(env, data)))
            break
    env.close()
    return env.model, env.dt, poses, labels


def render(model, dt, poses, labels, path):
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    width, height = 480, 330
    camera.distance = 2.10
    stride = round(.08 / dt)
    picks = sorted(set(range(0, len(poses), stride)) | {len(poses) - 1})
    frames = []
    with mujoco.Renderer(model, width=width, height=height) as renderer:
        for i in picks:
            mujoco.mj_setState(model, data, poses[i], STATE)
            mujoco.mj_forward(model, data)
            camera.lookat[:] = (data.qpos[0] + .045, data.qpos[1], data.qpos[2] - .19)
            frame = Image.new("RGB", (2 * width, height))
            for col, (az, el) in enumerate(((-25, -34), (-90, -15))):
                camera.azimuth, camera.elevation = az, el
                renderer.update_scene(data, camera=camera)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                panel = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(panel)
                draw.rectangle((0, 0, width, 26), fill="#16212a")
                draw.text((8, 7), labels[i], fill="white")
                frame.paste(panel, (col * width, 0))
            frames.append(frame.quantize(colors=128))
    duration = [round((b - a) * dt * 1000) for a, b in zip(picks, picks[1:])]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration + [800], loop=0)


def view(model, dt, poses):
    from mujoco import viewer

    frame = 0
    paused = True

    def keyboard(key):
        nonlocal paused, frame
        if key == 32:
            paused = not paused
        if key in (ord("R"), ord("r")):
            frame = 0
            paused = True

    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, poses[0], STATE)
    mujoco.mj_forward(model, data)
    with viewer.launch_passive(model, data, key_callback=keyboard, show_left_ui=False, show_right_ui=False) as window:
        with window.lock():
            window.cam.lookat[:] = (poses[0][1] + .25, 0, poses[0][3] - .12)
            window.cam.distance = 2.35
            window.cam.azimuth = -25
            window.cam.elevation = -30
        while window.is_running():
            with window.lock():
                mujoco.mj_setState(model, data, poses[frame], STATE)
                mujoco.mj_forward(model, data)
            window.sync()
            if not paused:
                frame = min(frame + 1, len(poses) - 1)
            time.sleep(dt)


@torch.inference_mode()
def drive(actor, stance, cfg, friction, policy_batch=1):
    import glfw

    if not glfw.init():
        raise RuntimeError("Could not initialize the MuJoCo display")
    window = glfw.create_window(1280, 800, "MuJoCo - D1 Max | W to climb", None, None)
    if window is None:
        glfw.terminate()
        raise RuntimeError("Could not open the MuJoCo window")
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    env = StanceStairsEnv(1, stance, cfg, visual=True, training=False)
    model = env.model
    base = model.body("BASE_LINK").id
    model.geom_friction[env.wheels, 0] = friction
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (env.start[1] + .25, 0, env.start[3] - .12)
    camera.distance, camera.azimuth, camera.elevation = 2.35, -25, -30
    scene = mujoco.MjvScene(model, maxgeom=2000)
    context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
    options = mujoco.MjvOption()
    drag = glfw.get_cursor_pos(window)
    terminal = ""

    def cursor(_, x, y):
        nonlocal drag
        dx, dy = x - drag[0], y - drag[1]
        drag = (x, y)
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            action = mujoco.mjtMouse.mjMOUSE_MOVE_V
        elif glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            action = mujoco.mjtMouse.mjMOUSE_ROTATE_V
        else:
            return
        height = max(1, glfw.get_window_size(window)[1])
        mujoco.mjv_moveCamera(model, action, dx / height, dy / height, camera)

    def scroll(_, __, y):
        mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0, -.05 * y, camera)

    def keyboard(_, key, __, action, ___):
        nonlocal terminal
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_R:
            env.reset(np.array([0]))
            terminal = ""
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)

    glfw.set_cursor_pos_callback(window, cursor)
    glfw.set_scroll_callback(window, scroll)
    glfw.set_key_callback(window, keyboard)
    next_step = time.monotonic()
    last_running = False
    try:
        while not glfw.window_should_close(window):
            glfw.poll_events()
            now = time.monotonic()
            running = bool(glfw.get_window_attrib(window, glfw.FOCUSED)
                           and glfw.get_key(window, glfw.KEY_W) == glfw.PRESS and not terminal)
            if running != last_running:
                print(f"{'W pressed' if running else 'Hold'} at t={env.state[0, 0]:.2f}s", flush=True)
                last_running = running
                next_step = now
            if running and now >= next_step:
                action = replay_action(actor, env, policy_batch)
                _, done, info = env.step(action)
                if done[0]:
                    terminal = "Top reached" if info["success"][0] else "Fell" if info["fall"][0] else "Time limit"
                next_step = max(next_step + env.dt, now)
            mujoco.mj_setState(model, data, env.state[0], STATE)
            data.ctrl[:] = env.control[0]
            mujoco.mj_forward(model, data)
            mujoco.mjv_updateScene(model, data, options, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
            w, h = glfw.get_framebuffer_size(window)
            viewport = mujoco.MjrRect(0, 0, w, h)
            mujoco.mjr_render(viewport, scene, context)
            status = terminal or ("Climbing" if running else "Holding")
            treads = " / ".join(str(level) if level >= 0 else "air" for level in real_support(env, data))
            yaw = np.degrees(np.arctan2(data.xmat[base, 3], data.xmat[base, 0]))
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, viewport,
                               "W  Climb   R  Reset\nTreads FL / FR / RL / RR\nYaw",
                               f"{status}  |  {data.time:.2f} s\n{treads}\n{yaw:+.1f} deg", context)
            glfw.swap_buffers(window)
    finally:
        env.close()
        context.free()
        glfw.destroy_window(window)
        glfw.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--no-render", action="store_true")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--view", action="store_true")
    display.add_argument("--drive", action="store_true", help="Hold W to run the policy live in MuJoCo")
    parser.add_argument("--friction", type=float, default=.9, help="Wheel friction for the interactive replay")
    parser.add_argument("--policy-batch", type=int, default=1, help="Match batched policy arithmetic during single-robot replay")
    args = parser.parse_args()
    if min(args.trials, args.policy_batch) < 1:
        parser.error("trial count and policy batch must be positive")
    torch.set_num_threads(2)
    actor, stance, cfg = load_checkpoint(args.checkpoint)
    if args.drive:
        drive(actor, stance, cfg, args.friction, args.policy_batch)
        return
    if args.view:
        model, dt, poses, _ = replay(actor, stance, cfg, args.friction, args.policy_batch)
        view(model, dt, poses)
        return
    rows, wheel_diameter, wheel_width = evaluate(actor, stance, cfg, args.trials)
    result = {
        "checkpoint": str(args.checkpoint),
        "tread_depth_m": cfg.tread_depth,
        "riser_height_m": cfg.height,
        "wheel_diameter_m": float(wheel_diameter),
        "wheel_axial_width_m": float(wheel_width),
        "tread_edge_margin_m": TREAD_EDGE_MARGIN_M,
        "reached_top": sum(row["reached_top"] for row in rows),
        "falls": sum(row["falls"] for row in rows),
        "right_front_left_rear_first": sum(row["right_front_left_rear_first"] for row in rows),
        "both_front_on_fourth": sum(row["both_front_on_fourth_s"] is not None for row in rows),
        "right_front_on_fourth": sum(row["max_tread"]["FR"] >= 4 for row in rows),
        "trials": rows,
    }
    stem = args.checkpoint.with_suffix("")
    report = json.dumps(result, indent=2) + "\n"
    stem.with_suffix(".eval.json").write_text(report)
    if not args.no_render:
        best = max(rows, key=lambda row: (
            row["reached_top"], row["both_front_on_fourth_s"] is not None,
            row["max_tread"]["FR"], sum(row["max_tread"].values()), not row["falls"], -abs(row["friction"] - .9),
        ))
        model, dt, poses, labels = replay(actor, stance, cfg, best["friction"], args.policy_batch)
        render(model, dt, poses, labels, stem.with_suffix(".gif"))
    print(report, end="")


if __name__ == "__main__":
    main()
