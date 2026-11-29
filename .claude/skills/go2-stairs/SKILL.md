---
name: go2-stairs
description: Project skill for the Unitree Go2 stair-climbing and D1 Max RL work in /home/an/rl01 - uv environment, MuJoCo models, numbered stand/walk/stairs/omni scripts in src/rl01/ (`base_00..02`, `d1_01..05`, `go2_01..13`), the local MuJoCo + PyTorch PPO training pipeline, sim2sim contracts (joint order, PD gains, observation and action conventions), safe supervision (`proc.sh` + `supervise.py`), evaluations, WebLab preview, and records. Always read the work-discipline skill with it, and cautious.md for the layer you are touching.
---

# go2-stairs

Remember to do a smoke test before starting training; after finishing each training segment, remember to check the PNGs of consecutive frames, poses, and training curves for verification.

Guided by a goal-oriented approach, the training process should be promptly paused and corrected upon detection of genuine issues during each inspection, and then retraining.

Pay attention to curriculum learning, domain randomization, and the application of external forces in different directions.

Follow the [training milestones in work-discipline](../work-discipline/SKILL.md#33-event-driven-monitoring) for every Go2 or D1 Max training stage. **2.5% terminal display, 5% inspect and correct if needed, 10% save a resumable checkpoint.** Verify the cadence before launch and use the scheduled 5% review to decide whether the current run should continue or be corrected and restarted.

Project `/home/an/rl01` (git repository, nothing committed; commit only when the user asks).
Read the `work-discipline` skill with this one: supervision, ownership, concurrency, debugging, records and cleanup rules live there. `cautious.md` in the project root is the pitfall list; read the section for the layer you change.

Goal: a Go2 policy that climbs stairs. Hardware: 16-core CPU, 46 GiB RAM, RTX 5070 12 GB. Local MuJoCo + PyTorch training runs at ~50k samples/s; large Isaac Lab runs belong on a VPS (an RT-core GPU such as 4090 / L40S / A6000, run with `--headless`; check the current Isaac Sim requirements before renting).

## Ground rules
- **uv only**: `uv run python ...`, `uv add <pkg>`, commit-worthy files are `pyproject.toml` and `uv.lock`. No `pip install` into the venv; keep conda's base environment deactivated. The agent's shell may lack `uv` on PATH: use `~/.local/bin/uv`.
- Scripts import the package as `from rl01.x import ...` and run as `uv run python src/rl01/<script>.py`.
- `models/unitree_go2/` is MuJoCo Menagerie (MJCF, `.obj` meshes). `go2_description/` is a ROS URDF with `.dae` meshes that MuJoCo cannot read: never use it for simulation.
- Real dog: nothing is sent to hardware unless the user asks in this conversation. First hung up, remote in hand, area clear, low gains and small action scale. Never run the vendor motion service and our low-level commands together. Credentials never go into files or chat.
- Do not invent versions, task names, paths or flags (Isaac Sim / Isaac Lab change quickly). Check the installed version or `ls` the repo; say "not checked" otherwise.

## Layout and commands
Scripts in `src/rl01/` are flat (no subfolders) and prefixed by robot and order (`base_00..02`, `d1_01..05`, `go2_01..13`):

| File | Purpose |
|---|---|
| `src/rl01/base_00_sim.py` | `build_model(step_h=...)` (optional stairs), `simulate(view=True)` |
| `src/rl01/base_01_stand.py`, `go2_01_walk_openloop.py` | PD stand test (go2 / d1-max); open-loop trot (`--stairs <h>`, `--view`) |
| `src/rl01/base_02_ppo.py` | Shared asymmetric actor-critic and PPO (`GAE`, adaptive KL LR, clipped value loss) |
| `src/rl01/go2_02_env.py` | `Go2Env`: vectorized MuJoCo env on `mujoco.rollout.Rollout`, per-env model copies, `EnvCfg` |
| `src/rl01/go2_03_symmetry.py` | Left-right mirror maps for Go2 observations, actions and states |
| `src/rl01/go2_04_train_base.py` | Go2 base/stair training loop; prints every 2.5%, health every 5%, checkpoints every 10%, `metrics.csv` |
| `src/rl01/go2_05_play.py`, `go2_06_plot.py` | `--eval` / viewer with `--vx` or `--sweep`; `curves.png` from `metrics.csv` |
| `src/rl01/go2_07_posture.py`, `go2_08_blend.py` | Per-leg posture + wobble report; `BlendedPolicy` / `save_blend` |
| `src/rl01/go2_09_train_maneuver.py`, `go2_10_teacher.py` | Go2 reverse/curve/in-place maneuver trainer; teacher weight remapping |
| `src/rl01/go2_11_train_stairs_omni.py`, `go2_12_stairs_play.py`, `go2_13_stairs_eval.py` | Unified stair + flat maneuver trainer; interactive viewer; 45-obs stair evaluator |
| `src/rl01/d1_01_flat_pilot_env.py`, `d1_02_champ_ik.py` | D1 Max flat pilot config/constants; decoupled diagonal gait & `WheelLegIK` |
| `src/rl01/d1_03_omni_env.py`, `d1_04_train_omni.py` | D1 Max 60/64-dim omni + `3.5 m/s` curriculum + rear-wheel braking env & PPO trainer |
| `src/rl01/d1_05_web_preview.py` | D1 Max WebLab live session backend (default checkpoint `runs/d1_omni_v11_s4/model_400.pt`) |
| `tools/proc.sh`, `tools/supervise.py` | Registered background job manager (`pgid + start time + cmd`) and supervised launcher |

```bash
# long-lived jobs always go through tools/proc.sh (registers identity, own session, clean stop)
bash tools/proc.sh start train_<run> runs/train_<run>.log -- ~/.local/bin/uv run python -u src/rl01/go2_04_train_base.py --iterations 5000 --name <run>
bash tools/proc.sh start train_<run> runs/train_<run>.log -- ~/.local/bin/uv run python -u src/rl01/go2_04_train_base.py --resume runs/<run>/model_<n>.pt --iterations 5000
# fine-tune after a reward change: weights only, iteration restarts at 0, optimizer reset
bash tools/proc.sh start train_<run> runs/train_<run>.log -- ~/.local/bin/uv run python -u src/rl01/go2_04_train_base.py --iterations 2000 --name <run> --init-from runs/<old>/model_<n>.pt --sym-coef 1.0 --lr 3e-4 --w-foot-clear -150
bash tools/proc.sh list
bash tools/proc.sh stop train_<run>        # or: stop-all
# short, bounded commands run directly
uv run python src/rl01/go2_06_plot.py runs/<run>
uv run python src/rl01/go2_05_play.py runs/<run>/model_<n>.pt --eval
uv run python src/rl01/go2_05_play.py runs/<run>/model_<n>.pt --sweep
MUJOCO_GL=egl uv run python src/rl01/go2_07_posture.py runs/<run>/model_<n>.pt --png out.png
```
Smoke-test any change to `go2_02_env.py`, `base_02_ppo.py`, `go2_04_train_base.py`, `d1_03_omni_env.py`, or `d1_04_train_omni.py` first: small `--iterations 8..10 --num-envs 64..128` into a temp directory, then delete that smoke directory.

## Contract that sim2sim and deployment must match (from `go2_02_env.py`)
- Control 50 Hz (physics 0.002 s, 10 substeps). PD through MuJoCo position actuators: `tau = KP*(target - q) - KD*dq`, KP=20, KD=0.5, clipped to torque limits 23.7 (hip, thigh) / 45.43 (calf).
- Action `a` (12): `target = DEFAULT_Q + 0.25 * clip(a, -10, 10)`. Joint order **FL, FR, RL, RR**, each hip, thigh, calf. Unitree SDK order is FR, FL, RR, RL; Isaac Lab orders by type (all hips, then thighs, then calves). Map by joint name, never by index.
- `DEFAULT_Q` = hip +0.1/-0.1 (left/right), thigh 0.8 front / 1.0 rear, calf -1.5.
- Actor observation (45 per frame; optionally stacked over `--obs-taps` e.g. `0 1 2 3 4 6 9 13 18 24` -> 450 dims): base angular velocity x0.25 (body frame), projected gravity, command x(2, 2, 0.25), `q - DEFAULT_Q`, `dq` x0.05, last action. No linear velocity (the real dog does not measure it). Flat-ground critic adds 6 privileged values (body-frame linear velocity x2, base height, last push); stair critic additionally receives 15 terrain-height samples.
- Commands in the body frame; `vx` sampled in `[0, vmax]`, 10% of environments get 0. `vy` and yaw ranges default to 0 (forward only).
- Training model uses faster contact settings (pyramidal cone, impratio 1, foot condim 3, 30 solver iterations) and keeps Menagerie's joint damping 2 / frictionloss 0.2. Differences from Isaac Lab and from the original scene must be aligned or randomized before trusting sim2sim.
- Randomization and disturbances: random horizontal velocity pushes up to 0.6 m/s about every 5 s, observation noise, per-env foot friction 0.4 to 1.2 and base mass -1 to +1.5 kg.

## Current status (2026-11-20, updated after `v9`)
- Added 20-step staircases (`STAIR_STAGES` now 12 stages: `5/10/15 cm × 5/10/15/20 steps`; `STAIR_MAX_STEPS=20`), shared flat/stair speed ladder (`flat`: `[0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0]` via `--stair-speed-ladder`; `stairs`: strictly capped by `--stair-vx-max 1.0`), continuous stair lateral/heading penalties (`--w-stair-y`, `--w-stair-yaw`, `--ang-sigma`), and 360° XY + Z + 3-axis angular pushes (`--push-ang`, `--push-z`, `--push-interval`).
- Current `v9` checkpoints kept in `runs/go2_stairs_v9/` for next session's continuation (trained 1000 iters from `v7/model_800.pt`, 35% flat + 65% 12-stage stairs, heavy DR `kp/kd 0.82–1.18, damp 0.45–1.25, com ±0.035, fric 0.35–1.25, mass -1.2–2.0`, 4.5s multi-dir pushes):
  - **`v9/model_800.pt`** (best slow/mid 15–20 step stair + top platform): `stairs_eval` `15cm/15`: **`16/16`** (`max_y mean=0.187 max=0.295`, top tilt `0.92°`), `15cm/20`: **`16/16`** (`max_y mean=0.205 max=0.336`, top tilt `0.88°`); sweep `s11@0.3/0.5`: `16/16` & `16/16` (`0.8/1.0`: `7/16`, `6/16`); flat pushes `0/0/0/2/19%`.
  - **`v9/model_400.pt`** (strongest DR + 15–20 step `1.0 m/s` stairs): sweep `s5`: `16/16/13/14`, `s8`: `16/16/7/14`, `s10`: `16/15/15/11`, `s11`: `16/14/4/13`; heavy DR+noise+multi-dir push `s5`: `22/32` (`19/32` w/ push), `s8`: `16/32` (`14/32`), `s11`: `12/32` (`10/32`); flat pushes `0/0/0/2/25%`.
  - **`v9/model_1000.pt`** (cleanest `v9` flat `2.0 m/s` posture): flat pushes `0/0/0/0/14%` (`vx=2.02`, `posture` 2.0 m/s pitch RMS `3.52°`, `foot_out=-23.0 mm`), `stairs_eval` `15/16` on `s8/s11`, but `s11@0.8` dropped to `1/16`.
- Known issue identified by user live replay & confirmed quantitatively: blind climb stumbles at Step 1 (`|wz|` jumps `0.037 -> 0.164 rad/s`, 4.4×) and Step N transition because `on_approach_walk` (`fw_x < 0.68 m`) enforces low `foot_cap` until 12 cm from Step 1; any resulting yaw twist persists along the blind 20-step climb. Smoothing entry/exit `foot_cap`/`climb_tgt` transitions is the next priority.
- Prior baselines retained: `runs/go2_stairs_v8/` (diagnostic evidence for `stair_init_vmax=0.5` curriculum lock), `runs/go2_stairs_v7/model_800.pt`, `runs/go2_stairs_v6/model_1000.pt`, `runs/go2_stairs_v5/model_100.pt`.
- `go2_04_train_base.py` flags: `v7` flags plus `--stair-vx-max`, `--stair-init-vmax`, `--stair-speed-ladder`, `--stair-lateral-limit`, `--w-stair-y`, `--w-stair-yaw`, `--ang-sigma`, `--friction-range`, `--mass-range`, `--push-ang`, `--push-z`, `--push-interval`, `--cmd-resample-s`. `go2_12_stairs_play.py --steps` now supports `5/10/15/20`.
- No sim2sim or real-robot verification has been run yet.

## Order of work
1. Stand and open-loop checks in MuJoCo (done).
2. Flat velocity and low-speed gait training were completed previously; their checkpoints were deleted at the user’s request.
3. Continue the paused stair curriculum from the retained checkpoint when the user asks, checking gait, curves, and independent evaluations between training intervals. Explore a blind estimator or teacher-student if taller steps require it.
4. VPS Isaac Lab run if needed (built-in Go2 rough-terrain task first, untouched).
5. sim2sim: export the policy, run it in an original-settings MuJoCo scene with the contract above.
6. Real dog: hung up, standing, short tap, then stairs.

## Flat maneuver work (2026-11-23, training/evaluation in progress)
- `src/rl01/go2_09_train_maneuver.py` is a separate training entry for reverse posture, curved walking and in-place stepping, using the same PPO/policy as `go2_04_train_base.py`. Start from retained `runs/go2_vel2_v6b/model_300.pt` unless a later evaluated checkpoint is explicitly selected. A speed-tracking result alone is not posture acceptance.
- Observe the user's gait requirement: faster movement must retain increasing foot clearance. The CHAMP 4 cm swing is an in-place/low-speed reference, never a uniform cap for all walking speeds. `go2_v4` currently defaults to `reference_trot_controller.cpp`, with `.04 s all support / .18 s FL+RR swing / .04 s all support / .18 s FR+RL swing`; do not confuse it with retained legacy crawl or the original vendor phase generator. Read-only reference does not authorize running another project.
- Optional observation contracts: legacy 45 per frame; heading 46 (`wrap(target_yaw-yaw)*.5` appended); maneuver 48 (heading plus sine/cosine gait phase). Frame layout is explicit in checkpoints. Mirroring 48 shifts phase by pi (both phase features negate). `web/server.py` and training share phase helpers and preserve phase/history across stopping.
- `tools/eval/omni.py` covers signed directions, in-place and curved turning, repeated stop/restart, drift, fast-forward regression, per-leg lift and conservative support-drag proxies, trajectory plots and consecutive PNG frames. Use `--speed`/`--yaw-rate` for the current unlocked range, then evaluate intended UI speeds separately. `--profile clean/training/stress` and `--sampled` are separate conditions; do not compare differing durations or speeds as a controlled improvement.
- `tools/eval/web_controls.py` uses the real WebLab original contact settings and shared keyboard mapping. A fast-contact training evaluation does not prove the webpage posture is correct. Web turning uses fixed radius (`yaw_rate = input * min(1.2, ||vxy||/radius)`), with an independent in-place rate.
- Long work remains supervised: `bash tools/proc.sh start <job> runs/<job>.log -- ~/.local/bin/uv run python -u tools/supervise.py --deadline <seconds> --silence 150 -- ~/.local/bin/uv run python -u src/rl01/go2_09_train_maneuver.py ...`. Resume saved flags with `uv run python tools/resume.py runs/<run>/model_<n>.pt --iterations <total>` under the same supervisor. Direction curricula and optimizer restore; source snapshots and resume history stay with the run. No checkpoint from this in-progress work should be called successful before behavior and PNG checks.

## Unified stair + flat maneuver training (2026-11-23, MuJoCo candidate trained)
- Server training runs in `/home/qinshihao/rl01` on192.168.88.119. The user requires the Chinese session record to stay on the original workstation at `/home/an/rl01/docs/record.md`; do not upload/copy that record onto the training server. Training configs, checkpoints and technical logs remain with each remote run and are mirrored locally.
- Recommended candidate: `runs/go2_stairs_omni_v12/model_600.pt` (not last model800). On seed719 nominal checks it passed18 flat scenarios8/8 and15/20-step stairs at.3/.5/.8/1.0m/s, continuous/stop-restart128/128. High-speed foot-centre p95 is~6–7cm and above slow walking. Full DR/noise/360-degree impulses still cause failures; not sim2sim/hardware acceptance. See local `docs/record.md` session19 and run `recommended_policy.json` for evidence and limits.
- New entry `src/rl01/go2_11_train_stairs_omni.py`: stairs initialize from `runs/go2_stairs_v9/model_800.pt`, while `--flat-teacher runs/go2_maneuver_server_v2/model_4000.pt` guides dedicated flat samples. One student actor is deployed; the teacher is training-only, not a runtime controller switch.
- Contract: 48 features per frame, taps `0 1 2 3 4 6 9 10 13 18 24` -> actor528, stair critic69. `go2_10_teacher.remap_initial_state` maps exact historical offsets; teacher adapter extracts its own48×5 input. Never merge first-layer columns by ordinal frame index.
- `--stair-heading` fixes the stair target to world+x (matching this simulated stair axis); flat heading integrates intentional yaw as before. `--stair-transition` blends per-foot entry/exit clearance/caps and body constraints, including rear-foot completion. Reward preview remains privileged; the actor is not given a terrain sensor. Cap predicted rise to one riser, not two treads at high speed.
- Mixed command sampling: dedicated flat envs cover omni/curves/in-place and full stop/restart. Stair envs retain forward speed range and insert `--stair-stop-prob` stops/restarts. No arbitrary sideways spin on narrow stairs is implied.
- `--robustness-curriculum` starts fractional DR/360-degree XY+Z+angular velocity impulses and upgrades only after performance gates. The attained scale, direction/velocity limits, optimizer/config/source are checkpointed. Evaluate clean and full-strength stress separately; training-profile evaluation restores the attained checkpoint scale.
- `tools/eval/stair_transition.py` reports entry/exit yaw/roll/pitch/touch, spatially triggered stop/restart and consecutive PNGs, excluding post-reset samples. Compare the same seeds, speed, duration and top-hold rule; numeric success alone does not show natural gait. `go2_stairs_omni_v10/model123` was stopped for multi-riser target bug and is not a candidate; r2 restarts from the original v9.
- Use `--aligned-start` as an additional matched check to distinguish initial yaw recovery from impact-induced turning. R2 improved top heading but still had entry riser snags. V11 enables `--riser-contact-clear --w-riser-stall -2`: narrow first/last-riser low-foot touch proxy restores clearance pressure when foot XY speed collapses against a riser. The proxy is reward-only and not a terrain sensor; no behavior pass is implied until evaluated. Keep the original r2 source/checkpoints as controls.
- V12 defaults add flat-only `--flat-foot-cap -300 --flat-clear-speed-gain 6 --flat-cmd-step-prob .5`: speed-related low/high clearance limits, stronger high-speed lift pressure, and mixed step/ramp commands. Stair shaping is unchanged; validated rewards matched exactly on stair rows. V11 stopped at1554 because measured high-speed lift had regressed despite unchanged target interpolation. Compare actual per-leg p95 by speed before claiming preservation. Fixed-command evaluators disable training stop/step samplers to align reset RNG; clean paired setup state/model/RNG equality was checked. `stair_suite.py` runs sequential bounded speed/stage checks.

## Process and concurrency essentials (full rules: work-discipline section 3)
- Before launching: `bash tools/proc.sh list`, read-only look at other load (`ps`, `nvidia-smi`), one CPU-heavy job at a time. Jobs you did not start are not yours to stop.
- Launch and stop only through `tools/proc.sh`; monitor the log with a filter that includes `Traceback|Error|Killed` and the completion line, and re-arm monitors per run.
- Do not run CPU-heavy evaluations while training unless needed; they slow the run. Resume restores optimizer, learning rate and curriculum; truncate `metrics.csv` to the checkpoint iteration first.
- Read every progress event critically: survival (flat max 1000, stair max 2250), falls vs timeouts, tracking, actual vs commanded speed, curriculum cap, body height in evaluations.
- When the work ends: `proc.sh stop-all`, stop leftover monitors and background tasks, confirm with `proc.sh list` plus a read-only `ps`, and say so in the final answer (work-discipline 3.5).

## Verify before claiming
- Low loss or rising reward is not success: evaluate and look at behavior. Decompose rewards (`env.term_means`) before changing weights. Confirm what an observation, action or reward term means before trusting it.
- Look at pictures (render a frame, replay) for terrain and gait.
- Speed tracking, falls and contact fraction do not show wobble: also check the wobble metrics, and treat what the user sees as evidence before your own metrics.
- State the verification layer every time: MuJoCo only, sim2sim, real standing, real motion.

## Records
Append a Chinese section per session to `docs/record.md`: goal and environment, then per problem phenomenon, attempts, cause (or "unknown" with what is excluded), choice and files changed, verification (and how many runs), then a conclusion with the verification layer and next step. New pitfalls go to `cautious.md`; changed commands or conventions go to this skill. Search for stale text with `grep -rn`.

## Stair curriculum (2026-11-18, experimental)
- `train.py --stairs --track-sigma 0.05`: simulated riser heights 0.05/0.10/0.15 m for each of 5/10/15 steps, always 0.25 m tread; 1.2 m total lateral width is an assumption, not user-measured. Stage advances on at least 128 current-stage finished episodes with at least 70% success in the recent window. Completion means the four feet remain within the platform bounds for 0.5 s and each actually touches the top during that interval, allowing alternating swing. Initial approach always points at stairs. DR retains friction, mass, noise and pushes; actor remains blind and critic adds 15 terrain heights. Resume resets rollout state and RNG, so is not exact replay.
- Evaluate and inspect using `MUJOCO_GL=egl uv run python src/rl01/go2_13_stairs_eval.py <checkpoint> --stage 0 --num-envs 16 --seconds 20 --out <png>` and `uv run python src/rl01/go2_06_plot.py <run>`; evaluate the same seeds and settings for comparison. Reports include per-level four-foot positions and lateral drift; position on its own is not proof of foot contact. Pause the owned 1024-env run before rendering if memory is low. Earlier v1 stalled and v2 showed lateral deviation; those checkpoints have been deleted per the user's request, and v3 introduced lateral termination. Check `docs/record.md` for latest results.

- `--stair-front-bonus 0.2 --stair-rear-bonus 0.15` rewards a foot once per new tread after three consecutive touch readings, with a front foot reaching that tread before rear reward. `--w-diagonal 0.1` rewards diagonal support while moving; inspect gait and actual success rather than assuming it works. `go2_13_stairs_eval.py` can capture dense frames via `--frame-start 4 --frame-interval 0.1` and reports top-platform foot lift and tilt.
- Mixed flat + stairs and top-platform walk options in `go2_04_train_base.py`: `--flat-frac 0.25`, `--stair-mix-prev 0.3`, `--stair-top 2.0 --stair-top-steps 100`, `--riser-clear-margin 0.045`, `--obs-taps 0 1 2 3 4 6 9 13 18 24`, plus `speed_clear` + Huber `w_foot_cap -120` + `w_orient_low -20 --w-ang-vel-low -0.4` applied on flat envs, approach (`<0.68 m`), and top platform.
- Interactive stair viewer: `uv run python src/rl01/go2_12_stairs_play.py runs/go2_stairs_v6/model_1000.pt --height 15 --steps 10 --push 0`. Height choices 5/10/15 cm, steps 5/10/15; close the window to exit. For a window-free execution check use `--headless-seconds 1`. Pause CPU-heavy training before the user views it.

## D1 Max flat omni training (MuJoCo)

- Use `rl01.d1_04_train_omni` (`src/rl01/d1_04_train_omni.py`) with an explicit `--max-seconds` inside `tools/supervise.py`, registered by `tools/proc.sh`. `--resume` restores weights and optimizer in a new stage directory; `--free-gait --omni-brake --auto-curriculum --vx-max 3.5 --robustness 1.0` enables `0.65 -> 3.5 m/s` forward speed curriculum, 360° impulses, and rear-wheel reverse braking on stop (`cmd -> 0`, keeping `settled_stand` gated until speed decays).
- The D1 Max actor uses 60 observations and the critic 64. Actuators are mapped by all 16 original joint names. `d1_03_omni_env.py` combines wheel velocity targets (speed-scaled skid-steer differential `eff_track 1.58 -> 2.10` when rolling without `vy`), low rear-wheel stepping on yaw onset and decoupled alternating support during lateral movement. The wheel-clearance metric uses the lowest point of the oriented collision cylinder.
- Latest trained checkpoints: `runs/d1_omni_v11_s3/model_600.pt` passed `d1_max_omni.py` `tracking` 12/12 + `stress` 16/16 and `d1_max_speed.py` 5/6 (`straight 3.579 m/s`, `left_arc`, `right_arc`, `pushed_left_arc`, `pushed_right_arc`); `runs/d1_omni_v11_s4/model_400.pt` completed 400/400 iters (`fall_rate=0.0000`, `tilt_deg=0.88°`, set as default in `d1_05_web_preview.py`; full `v11_s4` eval skipped per user instruction). Both use `web/app.js` synchronized checkpoint speed limits, uninterrupted moving turns/taps, and `50 Hz` interpolated rendering with `1 m` grid-snapped sliding floor.
- **D1 Max in-place short-tap torso twist vs long-hold stepping design (`--twist-turn`, `runs/d1_free_vt_r10_s3/model_500.pt`, user-verified `model_450.pt` in WebLab)**:
  - **Why this design was chosen** (from real-robot `jpeg/turn.mp4` 00:04 & MuJoCo probes): On the real D1 Max, a short tap twists the torso over **grounded, stationary wheels** (front ABAD pair leans parallel to one side, rear ABAD pair leans oppositely, chassis stays flat) and **holds that twisted leg pose after release**; only when cumulative twist exceeds the kinematic range (repeated taps or long-hold) do the legs step diagonally to follow the torso.
  - **Conditional collision exclusion (`build_model(..., exclude_hip_base=self.cfg.twist_turn)`)**: In `models/agibot_d1_max/d1_max.xml`, the `BASE_LINK_collision` box overlaps all four `*_HIP_LINK_collision` capsules by `19 mm` at `ABAD=0`, locking legs at `ABAD >= 0` and preventing inward leg adduction. However, adding `<exclude>` globally in `d1_max.xml` breaks legacy `r9_s1`/`v11` checkpoints that relied on the phantom collision to stop their hidden inward stand bias (`stand front_w` collapsed `440 -> 255 mm`). Scoping `spec.add_exclude("BASE_LINK", f"{leg}_HIP_LINK")` inside `build_model(..., exclude_hip_base=self.cfg.twist_turn)` keeps `d1_max.xml` untouched and preserves 100% legacy physics while unlocking `0.00 mm` lift / `0.10°` tilt pure closed-chain torso twist up to `12.8°` actual yaw.
  - **Threshold calibration**: Measuring `r9_s1` long-hold turns showed one diagonal step covers `+5.94°..+8.41°` (`front_w 471–550 mm`, mean `510 mm`, `max|abad|=0.145`). Closed-chain MuJoCo probing showed actual torso yaw is `~1.25×` the nominal LUT rotation angle. Therefore `--twist-limit-deg 6.5` (integrated at `0.80 * wz * dt` → `~8.2°` actual yaw before stepping) cleanly matches both `r9`'s single-step stride and the real robot's `00:04` twist posture.
  - **Smooth state machine, stance-width shaping & zero-saturation training (`d1_03_omni_env.py`)**:
    1. Precompute an exact left-right mirrored 1D nonlinear 3D IK lookup table `_build_twist_table()` (`±0.20 rad`, including wheel cylinder roll-height `dz_wheel` compensation; mirror error `< 1e-15`).
    2. Within `|yaw_twist| < limit`, in-place turns keep `moving=False` (`0 mm` lift prior) and hold `yaw_twist` frozen when `cmd -> 0` so short taps never spring back.
    3. Crossing `limit` in the turn direction latches `turn_stepping=True` (hysteresis prevents chattering as twist unwinds), ramps `step_blend` `0 -> 1` over `0.10 s`, and **only unwinds `yaw_twist`** once `step_blend >= 0.50` (or when `|vx|/|vy| > 0.03`), preventing recoil if a short tap stops right at the boundary while ensuring a smooth blend from twisted hold into immediate long-press stepping.
    4. **Reward decomposition & explicit stance width (`w_err_rms`)**: Compute `settled_stand` symmetry/posture penalties relative to `_twist_ref(self.yaw_twist)` instead of `home_leg_q`. Because `pair_dy_asym` (`dy_L + dy_R`) and `abad_sym` (`q_L + q_R`) are blind to symmetric inward pinching (`-d, +d`) and symmetric outward spider splay (`+d, -d`), add explicit non-saturating stance-width shaping `w_err_rms = sqrt(0.5*((dy_FL-dy_FR)² + (dy_RL-dy_RR)²))` (multi-scale Gaussian `0.090 / 0.025 m` + linear capped penalty on `settled_stand`; deadzoned excess `> 55 mm` & `|abad| > 0.12` linear penalty + `abad_s = 0.16` on `in_place_turn`, keeping `0.24` for lateral `vy`).
    5. **Train from scratch with `--desired-kl 0.01` (avoid warm-start clip saturation)**: Warm-starting from `r9_s1` (`r10_s1`/`r10_s2`) inherited raw actor outputs deep past `[-1, 1]` clipping (`ABAD ±1.01`, `KNEE +1.96`, `5.3σ` saturated), which starved PPO of gradient and locked stand at `360 mm / +3.37°` even when zero action earned `+6.2` higher posture reward. Training from scratch (`--init-std 0.45 --lr 8e-4 --desired-kl 0.01`, stronger `-0.60` clip penalty under `twist_turn`) reached 0 falls across all 500 iters (`183 s`): `stand fw=431–438 mm / tilt=0.09° / |raw|max=0.14`, `turn±0.55 fw=421–511 mm / |ab|max=0.092 / tilt=0.41–0.82°`, `tap1_hold ±4.3° / clr=0.00 mm / fshift=15 mm`, `Tap1→2→3→step`, `Tap1→long-hold` zero recoil, and `24/24` 8-dir pushes.
    6. `vy_turn_only` + `twist_turn` sampling includes 24% `short_tap` (`0.10–0.24 s` → `stand` hold) and 55% same-direction chaining after a twisted hold (half tap, half long-hold) so the policy practices Tap 1 → Tap 2 → Tap 3 → step and Tap 1 → immediate long-hold transitions.
- **Latest unified omni + twist-turn baseline (`runs/d1_omni_v12_s3/model_500.pt`, default in `d1_05_web_preview.py`)**:
  - Combine `--free-gait --omni-brake --twist-turn --twist-limit-deg 6.5 --rot180-sym 1.5` (and omit `--max-reverse` so `max_reverse=None` keeps forward & reverse symmetric up to `±3.5 m/s`).
  - Why this works and fixes `v11` & `v12_s1/s2`:
    1. **Moving short-tap twist-hold + moving diagonal leg-stepping turns**: Removing `|vx|` gating from `_sync_free_phase()` / `free_controls()`, removing `|vx| > 0.03` from `yaw_twist` unwind, and gating `rolling_drive` on `~step_moving` lets short taps twist and hold torso yaw even while driving at `±1.5..±3.0 m/s` (`clr <= 0.44 mm`), while sustained turns past `6.5°` smoothly transition into compact alternating diagonal leg stepping assisted by speed-scaled `step_track = 0.215 + 0.72 * clip(|drive_vx|/3.5, 0, 1)` (instead of `v11`'s `1.58–2.10` locked-leg skid-steer).
    2. **Trailing-pair camber-splay fix (`w_max_err`, `w_fr_asym`, max+mean `turn_abad_excess`)**: `w_err_rms` (`sqrt(0.5*(dw_f^2+dw_r^2))`) and 4-leg mean ABAD diluted single-end widening in fast turns (`v12_s1` splayed front legs to `592–612 mm` in reverse while pitching `-3.6°`). Tracking per-pair worst width `w_max_err`, front-rear mismatch `w_fr_asym`, and `mean + 0.5*max` ABAD excess with tighter `15 mm / 0.085 rad` bounds eliminates camber splay on both ends.
    3. **Exact `D2` (`mirror` + `rot180`) symmetry without changing checkpoint format**: D1 Max is `99.98%` 180° Z-rotation (`rot180`: `FBL↔RAR, FAR↔RBL`, negate `(wx,wy,gx,gy,vx,vy,q,dq,act)`) equivariant in MuJoCo (`1-step obs err = 0.00018`). Passing `(rot180_obs, rot180_action)` into `PPO(..., mirror=..., sym_coef=1.5)` enforces exact forward/reverse turn symmetry (`fw/rw` within `~3–15 mm`, `±3.5 m/s` cruise & symmetric rear/front reverse-wheel braking in `0.68/0.70 s`, `32/32` 8-dir pushes, `d1_max_speed` `5/6 PASS`) while preserving 100% compatibility with `MirroredActor` and existing `web/server.py`.
- Independently validate each checkpoint before increasing `--robustness`: use `MUJOCO_GL=egl uv run python tools/eval/d1_max_omni.py CHECKPOINT --stage all --profile promotion --out DIR` and `MUJOCO_GL=egl uv run python tools/eval/d1_max_speed.py CHECKPOINT --turn-rate 0.26 --out DIR`, inspect training curves, pose traces and consecutive PNGs. Validate stationary and moving recovery from eight world-frame push azimuths and use `--sampled` separately from policy-mean evaluation.
- For a shared GPU trial, use `--device cuda --gpu-memory-gib 10` and record allocator peak, driver process usage and throughput. The MuJoCo rollout still uses CPU, so compare matched environment/thread counts before choosing the faster device.

- D1 Max's new `--champ-gait` uses a separate checkpoint task contract. Start from scratch or resume a CHAMP checkpoint. Measured yaw from the last placement, measured lateral movement and hip/roll posture cues drive the alternating FBL+RAR / FAR+RBL planner. The nominal all-support / swing timing is 40 / 180 ms. Use `--champ-ik --champ-refine` for the wheel-center IK and lower short-tap profile.
- D1 omni implements the shared training cadence using the nearer iteration or wall-clock limit. Its automatic health output covers finite optimization, falls and tilt. Use it in the 5% review alongside the task's behavior metrics. Independent stage evaluation adds synchronized side, three-quarter and overhead consecutive frames plus exact wheel contact and slow/fast stride diagnostics. The nominal step trigger thresholds are simulation settings.
