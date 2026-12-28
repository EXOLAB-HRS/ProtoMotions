# gv2t follow-up fine-tunes: portable launch kit (2026-12-21)

Candidate runs, no version name. Origin: human-plant-v2 `output/261221/e02_teacher_v54_gv2_targets` (gv2t fine-tunes of the
workshop-policy continuation on `human_model_v5_4`). Body, commands, critic inputs, ws344 I/O adapter and actor (2048-1024, 79
outputs, VIC A+B ended) are those of the gv2t runs. Task 0.6 / AMP 0.4 in every recipe.

## Recipes (`examples/experiments/steering/mlp_human_model_v5_tc_walk33_v54_ft_gv2t_*.py`)

Common task terms (weight): heading 0.3, head_roll_stability 0.15, head_angular_stability 0.15, speed_tracking 1.0,
cadence_tracking 0.8, cadence_phase_contact 0.1, vic_upper_prior 0.3, trunk_posture 0.3, human_angles 1.5, human_moments 0.5,
ground_force 0.4, knee_landing 0.2, step_width 0.3, elbow_flexion 0.3, posture_means 1.6, gait_symmetry 0.3, vic_imp_prior 0.1,
vic_cocontraction 0.03, ws_arms / ws_trunk / ws_hipfoot 0 (logged only), upper_targets 2.6, frontal_targets 1.2,
sagittal_targets 2.2. Sum 14.33.

Fixes:
- **F1 focus terms** (`protomotions/envs/control/human_target_focus.py`), protected: knee_landing_focus 1.0 (knee_loading_peak,
  knee_at_landing), head_focus 1.0 (head_pitch_rom, head_roll_rom), thorax_focus 0.6 (thorax_tilt_rom, thorax_lean_mean). Same z
  as the parent term; per feature 0.5 K(z) + 0.5 clamp(1 - |z| / 8, 0, 1). Task sum 14.33 -> 16.93.
- **F2 arm shift ramp**: ws344 adapter option `ws_arm_shift_scale_schedule` = 15M: the workshop-kit arm shift (L_Shoulder_x -38 deg,
  R_Shoulder_x +62 deg) times 1 -> 0 linearly over the first 15M training transitions. Clock = the agent's `step_count` (all
  ranks and envs; saved in every checkpoint): a resumed run continues the ramp, evaluation rollouts do not advance it, a fork from
  another run restarts it at 0 (the launcher sets step_count 0).
- **F5 linear slopes**: `split_score_linear_mix` 0.5 / `split_score_span` 8 (human_angles, human_moments, trunk_posture) and
  head_angular_stability `linear_mix` 0.5 / `span` 8: (1 - m) K + m clamp(1 - |z| / span, 0, 1). Defaults 0 = unchanged.
- **F3 ampfix**: AMP pack AMASS (`amass_pack_v50_r3_nosoft`), discriminator always fresh, grad penalty 5 -> 20, discriminator lr
  1e-4 -> 2.5e-5 (also written into the forked optimizer state), logit weight decay 0.01 -> 0.05.

| id | KIND | recipe | content | AMP pack | disc input |
|---|---|---|---|---|---|
| A | all | gv2t_all_r1 | F1 + F2 + F5 + F3 | AMASS, fresh | 777 (26 bodies) |
| B | allnoamp | gv2t_allnoamp_r1 | F1 + F2 + F5, discriminator defaults (5 / 1e-4 / 0.01) | AMASS, fresh | 777 |
| C | focus | gv2t_focus_r1 | F1 only (control) | ws pack (VARIANT=ws); kept if the parent used it | 777 |
| D | allnotwist | gv2t_allnotwist_r1 | A + discriminator without Torso, Spine, Chest, Neck, L/R Thorax, L/R Shoulder (= v5.0 AMASS DISC_DROP) | AMASS, fresh | 537 (18 bodies) |
| E | all, SEED=3203 | gv2t_all_r1 | A with another seed | AMASS, fresh | 777 |
| - | focusns | gv2t_focus_noshift_r1 | F1 + F2 | VARIANT ws / amass | 777 |
| L1 | lsgan | gv2t_all_lsgan_r1 | A with the LSGAN discriminator (grad penalty 5) | AMASS, fresh | 777 |
| L2 | lsganlocal | gv2t_all_lsganlocal_r1 | L1 + compact 2-frame local discriminator observation | AMASS, fresh | 293 |
| L3 | lsganlocalnv | gv2t_all_lsganlocalnv_r1 | L2 without the 59 joint velocities per frame | AMASS, fresh | 175 |

The launcher (`launch_gv2t.py check`) refuses any other weight, F-setting, pack / label / cell combination or input SHA.

## LSGAN follow-ups (L1 lsgan, L2 lsganlocal, L3 lsganlocalnv; 2026-12-21)

Why: in the running gv2t runs the BCE discriminator saturates (agent_acc 0.986-0.994) and the BCE style reward
-log(1 - sigmoid(d)) = softplus(d) is ~0 for the agent (unnormalised AMP reward 0.03-0.07) even with grad penalty 20, lr 2.5e-5,
logit weight decay 0.05. Task 0.6 / AMP 0.4 unchanged.
- `amp_parameters.discriminator_loss` = `"bce"` (default, byte-identical to before) | `"lsgan"` (Peng et al. 2021 AMP). With d the
  discriminator output and w the region weight of a sample:
  class loss = 0.5 (E_expert[(d - 1)^2] + 0.5 (E_w,agent[(d + 1)^2] + E_w,replay[(d + 1)^2])) (BCE: -log sigmoid(d) and softplus(d) in
  the same places), + grad penalty w_gp E_expert[||grad d||^2] on the normalised expert input + weight decays, both as for BCE;
  style reward r = max(0, 1 - 0.25 (d - 1)^2) in [0, 1] (d = +1 -> 1, d = -1 -> 0). Accuracies still count d > 0 as expert; LSGAN adds
  `discriminator/agent_reward_mean` and `expert_reward_mean`. `discriminator_reward_threshold` compares the unnormalised reward on the
  loss's own scale (LSGAN [0, 1]; the config default 0.05 would end episodes whenever d < -0.95). The launcher refuses any recipe whose
  threshold is >= 0 or whose `discriminator_max_cumulative_bad_transitions` is < 2**20 (all gv2t recipes: -1 / 2**30, termination off).
  Grad penalty 5: our class loss is halved, Peng writes (w_gp / 2) E||grad||^2 next to an un-halved loss with w_gp 10 (= 2.5 here);
  5 is the IsaacGymEnvs / ASE AMP value with this loss structure (10 would have been 4 x Peng).
- L2 discriminator observation `disc_local_obs` (`protomotions/envs/obs/amp_local.py`), per frame: root height 1, root rotation in the
  heading frame (tan-norm) 6, root linear velocity 3 and angular velocity 3 in the heading frame, 59 joint positions, 59 joint
  velocities, Head / L_Hand / R_Hand / L_Ankle / R_Ankle positions relative to the root in the heading frame 15 = 146; frames = current
  state and the previous control step: 292, + cadence condition 1 = 293 inputs (777 before). Agent side: env state + state history
  index 0; expert side: motion lib at t and t - dt; both through the same per-frame function (CPU test: torch.equal on 12 AMASS frames).
  It replaces `disc_coords_obs` in the env, the model inputs and the expert reference; the disc critic is unchanged.
- L3: option `disc_local_include_dof_vel` False (static param `include_dof_vel` of both obs functions): 87 per frame, 175 inputs.
  Why: on a gv2t_r1 rollout (64 envs x 750 steps, `disc_obs_stats.py`) the agent's joint-velocity SD is 3.7 x the AMASS pack's
  (median over DOFs) and the SD of dof_vel - finite difference of dof_pos / dt is 2.9 x (0.203 vs 0.090 rad/s): a sim-vs-mocap cue.
- `disc_obs_stats.py ROLLOUT_DIR PACK.pt [--no-dof-vel] [--json f]`: agent (gait_val_v1 rollout, gv1_chunk_*.pt) vs expert (pack) mean
  / SD per feature block of disc_local_obs, mean shift in expert SDs, top-10 features, heading-frame check, velocity-consistency cue. CPU.
  The discriminator obs normaliser (RunningMeanStd) divides by sqrt(var + 1e-5) (SD floor 0.0032) and clamps at +-5.
- Launcher checks: discriminator_loss (lsgan for L1 / L2, bce for every other recipe), F3 = 5 / 2.5e-5 / 0.05, task 0.6 / AMP 0.4
  (every recipe), F1 / F2 / F5 as all, AMASS + fresh discriminator, input 777 / 293 / 175, style-reward termination off, L2 / L3 key bodies, include_dof_vel and frames identical for env and
  expert. Tests: `protomotions/tests/test_amp_lsgan_local.py` (CPU).
```
SITE_ENV=~/gv2t_site.env MODE=main KIND=lsganlocal PTAG=<tag> INIT_CKPT=... INIT_SHA=... bash submit_gv2t.sh
SITE_ENV=~/gv2t_site.env MODE=multi RUNS="lsgan lsganlocal lsganlocalnv" PTAG=<tag> INIT_CKPT=... INIT_SHA=... bash submit_gv2t.sh
```

## Residual continuation (2026-12-26, human-plant-v2 output/261226/e08_teacher_v54_gv2t_resid_kneeankle; candidate)

- KIND `kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8` = `...tswsx20tr` with knee_curve 8.0 (4.0), knee_landing_focus 1.0 (3.0) and pushoff_focus 4.5 (1.5). Two run options, off by default:
- `KEEP_STATE=1` (`--keep-state`): continue the parent's training state. A normal fork drops the optimizer moments and the advantage EMA (it restarts at 0 / 1: 99 % of the
  advantages clamped, 7 of 8 actor minibatches skipped at first in the A3 run), the motion weights and, for these recipes, the discriminator. With the option all of these are the
  parent's; epoch and transitions still start at 0. Refused unless the parent's recipe is this recipe's control, its resolved configs differ only in the recipe step, AMP pack
  and discriminator input are the same, and its knee ramp (3200 control steps) is finished. VIC alpha 1 / beta 0, the ramp counter and curriculum stage 2 come from the parent's env state in both cases.
- `RESID=kneeankle` (needs `KEEP_STATE=1`): policy mean = parent + w (trainable - parent), parent = the frozen INIT_CKPT. w = 1 on knee and ankle flexion, 0.3 on hip flexion (joint target,
  stiffness and feed-forward torque of both legs), 0 on all other outputs (`resid_spec.py`: names -> indices from the parent's resolved configs; the launcher derives them again from
  its own config and refuses a difference). Run name `...resid`; recorded in `manifest.json` and `models/<model>/hc_residual.json`.
- A checkpoint of such a run is NOT a policy by itself. It is marked in its state_dict and refuses to load without the same `HC_RESID_*` and base file (older code refuses the unknown keys). For a
  rollout export the `env` line of `hc_residual.json`. Tools that read only `_actor.mu.*` from the file do not see the marks.
```
SITE_ENV=<env> MODE=main KIND=kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8 RESID=kneeankle KEEP_STATE=1 PTAG=<tag> INIT_CKPT=... INIT_SHA=... bash submit_gv2t.sh
```

### Round 2: hip and ankle effort (2026-12-26, human-plant-v2 output/261226/e10_teacher_v54_gv2t_resid_effort; candidate)

- KIND `...trkc8ef8` = `...trkc8` with pushoff_focus 1.5 again (4.5) + the new term effort_curve 8.0 (`human_target_effort.py`: hip moment, hip power, ankle power against people's curves now, hip / knee / ankle work of the last stride; moment and velocity at the same instant). `RESID=hipkneeankle` = weight 1 on
  hip, knee and ankle flexion. `KEEP_STATE=1` accepts a parent several recipe steps back when every step in between is a weight step or a new term; its configs may differ in exactly those.
- INIT_CKPT may be a residual checkpoint itself (one level only). The frozen base is then its whole policy, root + w_parent (parent - root), and the new run adds w (trainable - parent) with the trainable
  copy started from the parent's own network, so it starts as the parent exactly for any w. `HC_RESID_ROOT` = the file the parent stands on, taken from its `hc_residual.json` and checked against its marks.
  An evaluation needs all three files; the `env` line of the new `hc_residual.json` has them.

### Round 3: fore-aft ground force (2026-12-27, human-plant-v2 output/261227/e02_teacher_v54_gv2t_resid_foreaft; candidate)

- KIND `...trkc8ef8fx16` = `...trkc8ef8` with force_curve 16.0 (4.0): each leg's fore-aft ground force against people's curve, the only change. Why: at 10-30 % of the stride the excess hip extension moment of round 2
  equals the missing braking force x hip height; the hip geometry part is about 0.
- `RESID_CONTINUE=1` (`--resid-continue`; with `RESID` and `KEEP_STATE=1`): INIT_CKPT is a residual checkpoint and the run goes on training that same residual. `HC_RESID_*` are the parent's own (same frozen base, root and
  weights), so no third level is stacked and an evaluation needs the same files as the parent plus the new checkpoint. `hc_residual.json` = the parent's with `continued_from`.

### Round 6: posture axes and knee stiffness (2026-12-29, human-plant-v2 output/261229/e02_teacher_v54_gv2t_posture_knee; candidate)

- KIND `...trkc8ef8fx16hafsks` = `...fx16hafs` + the term knee_stiffness 6.0 in the force signal, whose gain goes from 0.5 to 0.75 (the signal is divided by the spread of its own advantage, not by the sum of the weights;
  with the third term that spread grows 1.5 x on the parent's rollouts, so 0.75 keeps the push of the two old terms). `RESID=hipkneeankle_upper_rot`.
- KIND `...trkc8ef8fx16hafspk` = `...hafsks` + the term posture_axes 12.0 in the head and arm signal (neck forward and side tilt, upper arm turn, hand twist, hand bend against people,
  `protomotions/robot_configs/human_model/human_model_v5_4/posture_axes_targets.json`), which now also moves the forearm and hand outputs. `RESID=hipkneeankle_upper_rot_hand` (legs + upper body, 45 outputs) or
  `RESID=upper_rot_hand` (27 outputs, legs frozen: the force signal has nothing to move and is skipped; run name `...residarms`). Both terms have weight 0 in the environment reward (`human_target_posture.py`).
- The parent stands on four files. Copy to the other server, same folder names: the parent's run folder (`manifest.json`; in `models/<model>/`: avg_halflast.ckpt, hc_residual.json, resolved_configs.pt and the one env_*.ckpt)
  and the four checkpoints named in its `hc_residual.json` ("base", then "root"), each at `CKPT_ROOT/<experiment>/<run>/models/<model>/<file>` (`<experiment>/` may be left out). They are found by SHA-256; the recorded paths need not exist.

Commands on another server, one Slurm job per GPU slice (`SLURM_GRES` of the site env = one slice; `PM_COMMIT` = this commit):

```
export SITE_ENV=~/gv2t_site.env KEEP_STATE=1 PTAG=kaR5avgHL FOOTPRINT=0 INIT_SHA=97726ecba36496f43fedf5dc0295ecdbdb810aa7b559df5fb128bd3a30ef086d
export INIT_CKPT=<CKPT_ROOT>/<experiment>/<run>/models/<model>/avg_halflast.ckpt; K=kneefixamp40m2kc4fx4mom30up30th18tswsx20trkc8ef8fx16hafs; cd <PM_ROOT>/examples/experiments/steering/gv2t_launch
one() { CHECK_KINDS=$K$1 SMOKE_KINDS=$K$1 KIND=$K$1 RESID=$2 SEED=$3 MODE=$4 bash submit_gv2t.sh; }        # MODE check (CPU, no Slurm) | smoke | main
for M in check smoke; do                                                                                  # wait for "SMOKE PASSED" of a run before its main
  one pk upper_rot_hand 3203 $M; one pk hipkneeankle_upper_rot_hand 3203 $M; one pk hipkneeankle_upper_rot_hand 3204 $M; one ks hipkneeankle_upper_rot 3203 $M; done
one pk upper_rot_hand 3203 main                       # A  ft-kaR5avgHL-to-gv2t<KIND>residarms-r1-s3203   legs frozen
one pk hipkneeankle_upper_rot_hand 3203 main          # B  ft-kaR5avgHL-to-gv2t<KIND>resid-r1-s3203
one pk hipkneeankle_upper_rot_hand 3204 main          # C  ft-kaR5avgHL-to-gv2t<KIND>resid-r1-s3204       B with another seed
one ks hipkneeankle_upper_rot 3203 main               # D  ft-kaR5avgHL-to-gv2t<KIND>resid-r1-s3203       knee stiffness only
```

To watch: `v50/kneestiff_{score,outside,k_0_5,k_30_45,k_95_100}` (N m/rad), `v50/posture_{absz_*,deg_*}`, `[v50_kneestiff]` / `[v50_postureaxes]` in train.log, and `force_stream/multiplier` (parent: 2.1 at gain 0.5; the same value here means that
the old force terms kept their share). The head and arm critic (pk) and the force critic (both) start new because their terms changed: 25 epochs of warm-up. An evaluation of a checkpoint needs its own file and all five below it (`env` line of `hc_residual.json`).

## focus3 (2026-12-22, human-plant-v2 output/261223/e01_teacher_v54_gv2t_focus3; candidate)

- KIND `focus3` (gv2t_focus3_r1) = focus2_chainamp_noarm_gp20_r1 + pushoff_focus 1.5, upper3_focus 1.5, impedance_focus 1.0, frontal_shape 1.0
  (`human_target_focus3.py`, targets `HC_FOCUS3_TARGETS`, validator stride definitions). KIND `focus3ampbal` (gv2t_focus3_ampbal_r1) = the same with
  `amp_parameters.advantage_stream_balance` True: AMP advantage x gain, gain = robust scale (task) / robust scale (AMP), EMA 0.9, cap 200; the task
  advantage is not changed. Scalars `adv_norm/balance_*` (gain, robust scales, capped, amp_share); `adv_norm/amp_stream_std` then includes the gain.
- Both KEEP the parent's discriminator, disc critic and normalisers. `launch_gv2t.py` refuses a parent without 97 discriminator inputs or with
  another AMP pack, so INIT_CKPT must be a noarm run's checkpoint, for MODE=smoke too. As in every fork, optimizer moments and the advantage
  EMA (mean / SD) of the parent are dropped: the EMA restarts at 0 / 1 and most advantages are clamped in the first ~20 epochs.
- `CHECK_KINDS="focus3 focus3ampbal"` limits the CPU checks; `launch_gv2t.py init` writes the forked checkpoint without training.
```
SITE_ENV=<env> MODE=smoke SMOKE_KINDS="focus3 focus3ampbal" CHECK_KINDS="focus3 focus3ampbal" FOOTPRINT=0 PTAG=<tag> INIT_CKPT=... INIT_SHA=... bash submit_gv2t.sh
SITE_ENV=<env> MODE=multi RUNS="focus3 focus3ampbal" PTAG=<tag> INIT_CKPT=... INIT_SHA=... bash submit_gv2t.sh
```

## kneefix (2026-12-22, human-plant-v2 output/261223/e02_teacher_v54_gv2t_kneefix; candidate)

- KIND `kneefix` (gv2t_kneefix_r1) = focus3 + VIC option `v4_kpass_min_angle_deg` {"Knee_y": 5}: the passive stiffness / damping subtracted from
  the knee's total is taken at >= 5 deg of flexion, so hyperextension tissue no longer cancels the active stiffness; blended in over 3200 control
  steps (`v4_kpass_min_angle_ramp_steps`; counter saved in the env checkpoint's vic_schedule). `HC_VIC_FIXED` (evaluation) = full law always.
  Scalars `env/vic_kpass/*`. The impedance prior still sees the real k_pass.
- KIND `kneefixamp20` (gv2t_kneefix_amp20_r1) = kneefix + balanced AMP with task 0.8 / AMP 0.2, `amp_parameters.advantage_mask_key` amp_walk_mask (no
  AMP advantage while the commanded speed is below cadence_min_speed; `adv_norm/amp_mask_mean`), fresh discriminator without the head (79 inputs).
- KIND `kneefixamp40m2po45` (gv2t_kneefix_amp40_m2_po45_r1, 2026-12-24) = kneefixamp40kl3mom15 ("M2") with reward weight pushoff_focus 4.5 instead of
  1.5. KIND `kneefixamp40m2po45ang30up30` = kneefixamp40m2po45 with human_angles 3.0 and upper3_focus 3.0 instead of 1.5 each. New weight steps are
  listed in `WSTEP` of launch_gv2t.py (recipe, control recipe, weights old / new); the launcher refuses any other difference from the control.
- KIND `kneefixamp40kl3mom15` (gv2t_kneefix_amp40_kl3_mom15_r1, 2026-12-24) = kneefixamp40kl3 with reward weight human_moments 1.5 instead of 0.5. The
  launcher refuses any other difference from kneefix_amp40_kl3.
- KIND `kneefixamp40mom15` (gv2t_kneefix_amp40_mom15_r1, 2026-12-24) = kneefix_amp40 with reward weight human_moments 1.5 instead of 0.5. The launcher
  refuses any other difference (the same comparison now also runs for `kneefixamp40kl3`, whose one change is knee_landing_focus 3.0).
- KIND `kneefixamp40nav` (gv2t_kneefix_amp40_noangvel_r1, 2026-12-24) = kneefix_amp40 whose discriminator does not see the pelvis angular velocity
  (`include_root_ang_vel` False on the agent and the expert side, input 73 instead of 79). The launcher refuses any other difference.
- KIND `kneefixamp40wd` (gv2t_kneefix_amp40_walkdisc_r1, 2026-12-23) = kneefix_amp40 (kneefixamp20 with task 0.6 / AMP 0.4) whose discriminator
  compares walking with walking: `amp_parameters.discriminator_mask_key` amp_walk_mask (agent / replay samples under a standing command enter neither
  its loss nor its observation normaliser) and `expert_min_speed` 0.3 (centred 0.5 s mean pelvis speed, m/s; `[amp_expert_speed]` log line), and the
  expert `cadence_cond` is the commanded ratio 1.0 (`fixed_ratio`; the policy side is always 1.0 in this line). The
  launcher refuses any other difference from kneefix_amp40. Scalars `discriminator/agent_{acc,logit}_{walk,stand}`, `agent_reward_walk`.
- Parent for all: a run with 97 discriminator inputs. Commands as for focus3 with SMOKE_KINDS / RUNS "kneefix kneefixamp20".

## Evaluation of a trained run (no agent)

Tools that rebuild the env from `resolved_configs.pt` without an agent (gait_val rollouts, MC+CB rollouts, videos) have no
training-step clock. For recipes with the arm-shift schedule (A all, B allnoamp, D allnotwist, E, L1 lsgan, L2 lsganlocal, L3 lsganlocalnv, focusns) they MUST set
`HC_WS_ARM_SHIFT_MULT` to the multiplier the checkpoint was trained to: `HC_WS_ARM_SHIFT_MULT=0` for any checkpoint past 15M
transitions (epoch >= 229 at 2048 envs); for an earlier checkpoint `1 - transitions / 15e6`. Without it the adapter raises
(it never falls back to the full shift). C (focus) and other recipes without the schedule ignore the variable (full shift, as
trained). Note: `resolved_configs.pt` stores the adapter map as an absolute path of the training checkout; another machine
needs that path (or a symlink) to exist.

## Site settings (`SITE_ENV`, from `site_env.template`; keep the filled copy outside the repo)

`PM_ROOT` (this checkout, clean), `DATA_ROOT`, `CKPT_ROOT`, `OUT_ROOT`, `PY`, `HPV2_ROOT` (record only), `SLURM_PARTITION`,
`SLURM_GRES`, `SLURM_EXTRA` (e.g. `'--comment="field=robotics;appl=pytorch"'`), optional `SLURM_CPUS` / `SLURM_MEM` (empty = not
passed), `SLURM_TIME_SMOKE` / `_MAIN` / `_MULTI`, `EXTRA_LD_LIBRARY_PATH`, `EXTRA_PATH`, `PM_COMMIT`, `MULTI_ISOLATE_DATA`.

## Data layout

- `DATA_ROOT/<relative_path>` for every `DATA` row of `data_files.tsv` (SHA-256 and size listed; the launcher checks the SHAs).
  The ws pack (1.09 GB) is needed only for VARIANT=ws (C, focusns ws).
- `CKPT_ROOT/<run>/manifest.json` and `CKPT_ROOT/<run>/models/<model>/{epoch_NNN.ckpt, env_*.ckpt}` for the start checkpoint
  (exactly one env_*.ckpt; the manifest's `model` dir name must equal `<model>`). Smoke default: the ws344 run's epoch_1071 rows.
- `PM` rows (adapter map json, v5.3 usda) are in this repo under git LFS: run `git lfs pull` after cloning / pulling.

## Commands

```
SITE_ENV=~/gv2t_site.env MODE=check bash submit_gv2t.sh          # CPU, every recipe / pack combo
SITE_ENV=~/gv2t_site.env MODE=smoke bash submit_gv2t.sh          # 1 GPU: smokes all, allnoamp, focus, allnotwist (256 env, 0.5M) + footprint
SITE_ENV=~/gv2t_site.env MODE=main KIND=all PTAG=<tag> INIT_CKPT=<run>/models/<model>/epoch_NNN.ckpt INIT_SHA=<sha256> bash submit_gv2t.sh
SITE_ENV=~/gv2t_site.env MODE=multi RUNS="all allnoamp focus:ws allnotwist all:amass:3203" PTAG=<tag> INIT_CKPT=... INIT_SHA=... bash submit_gv2t.sh
```
Run names `ft-<PTAG>-to-gv2t<kind>[amass]-r1-s<seed>` under `OUT_ROOT`; 60M transitions (~915 epochs of 2048 envs x 32), checkpoint
every 50 epochs. MODE=multi starts each run as its own process on the job's single GPU (staggered by `MULTI_STAGGER_S`, 30 s), each
with its own seed, OUT dir, `MASTER_PORT` (Lightning DDP binds one even on 1 device; the default is derived from the job id and
would collide), `XDG_CACHE_HOME`, `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `CUDA_CACHE_PATH`, `TMPDIR`, VIC state file and
logs (`OUT_ROOT/<run>/{runtime,logs}`); MODE=multi also gives each process its own `XDG_DATA_HOME` (Kit data dir;
`MULTI_ISOLATE_DATA=0` to share) and a MASTER_PORT the OS reports free at start. Inputs are only read; each run writes its forked checkpoint and env state in its own dir.
A sampler writes VRAM / RSS / epochs per process to `OUT_ROOT/logs/multi_<job>.tsv` (`footprint.py` summarises it).

## Footprint (HRIS server, RTX PRO 6000 Blackwell 96 GB, gv2t_all_r1, 2048 env, batch 8192)

Not measured yet (2026-12-21: no extra GPU job; to be read from the main runs). The smoke job can measure it (FOOTPRINT=1):
`OUT_ROOT/footprint_<job>/footprint.json`.
