# MobileBench π0.5: recurrent fast/slow latent memory

π0.5 extended with a fixed-size recurrent memory so the policy can act on facts that are no longer visible
(which mat a block came from, which colour a card showed). Current design: v1.11
([../MobileBench_Method_v1_11_Kinematics_Memory_VLM_Complete.md](../MobileBench_Method_v1_11_Kinematics_Memory_VLM_Complete.md));
v1.2 is the earlier, larger design. Robot-side code: `Zhu-Chenyu/Memory-Augmented-VLA`.

## Model (`src/openpi/models_pytorch/mobilebench/v111.py`, `--arch v1.11`)

Per policy update t:

1. Old fast/slow memory tokens + a Motion Encoder of the motion executed since t−1 are concatenated with the
   image/text/state tokens **before** the VLM, so the VLM output `H_t` (read via the prefix KV) already sees history.
2. External MLP writers update memory from pooled `H_t`: **fast** every update, **slow** every K updates
   (K=2, gated per episode). Memory resets at episode start; it is never reset between nav and manipulation.
3. `H_t` predicts the current affordance (nav point / object point + validity).
4. `H_t` + new memories + a Kinematics Encoder (workspace samples, state, gripper/TCP, base capability) are fused
   into `Z_t`; two flow-matching action heads read it: **upper** (EEF pose + gripper) and **base** (body command).
5. Optional goal head (real tasks, v3/v4): predicts the target direction from `H_t` + memory; its detached token
   enters `Z_t`.

Losses: flow matching on actions, affordance points, and slow-memory phase text (multi-positive contrastive loss against frozen CLIP
text embeddings of "phase – object – holding state – destination" sentences; hard negatives change one fact).
Fast memory has no direct loss. Training is truncated BPTT over 16-frame windows of whole episodes; LoRA on the
VLM and action expert, EMA 0.99. Not in the doc, chosen here: K=2, λ_slow=0.05, λ_aff=1.

## Data and scripts (`scripts/mobilebench/`)

| Domain | Prep | Labels | Serve / eval |
|---|---|---|---|
| RMBench (SAPIEN, bimanual) | `prep_rmbench*.py`, `prep_rmbench_task.py` | `annotate_phases.py`, `annotate_rmbench_subtasks.py` | `serve_rmbench.py` + RMBench `policy/mobilebench_pi05` |
| MagicSim Go2 nav | `prep_magicsim_nav.py`, `nav_episodes.py` | `nav_labels.py`, `nav_phase_text.py` | `serve_magicsim_nav.py` |
| MagicSim / HF Go2Plus mobile manip | `prep_magicsim_mm.py`, `prep_mmbench_hf.py`, `subset_mm.py` | `mm_labels.py`, `mmbench_labels.py` | `serve_magicsim_mm.py`, `magicsim_eval/` |
| Real Go2Plus (Quest teleop) | `prep_go2real.py` (v1–v4), `make_lerobot_go2real.py` | in `prep_go2real.py` (card colour in every phase) | `serve_go2real.py`; π0.5 baseline `serve_pi05_go2real.py` |

Trainer: `train_rmbench.py` (all domains; `mm_episodes.py` / `rmbench_episodes.py` build episode windows).
Real-task flags: `--goal` (v3 goal head + decision-frame weighting), `--goal_dir --swap_prob --tf_prob` (v4
card-swap augmentation: card frames from an other-colour donor episode, target direction negated, goal token
teacher-forced). π0.5 LoRA baselines: `pi05_rmbench_<task>_lora`, `pi05_go2real_<task>_lora` in `training/config.py`.

## Results so far

RMBench, 100 seeds (`demo_clean`), memory π0.5 vs the paper's π0.5 / Mem-0 (paper: 50 demos/task; ours ~500, so
only the head-to-head row is matched):

| put_back_block (same seeds, our own π0.5 LoRA) | 62% vs 18% |
|---|---|
| press_button / rearrange / swap_blocks / blocks_ranking | 24 / 32 / 31 / 13% (paper π0.5 0 / 13 / 24 / 6) |
| cover_blocks / observe_and_pickup / battery_try / swap_T | 0 / 5 / 2 / 1% (paper π0.5 0 / 9 / 16 / 15) |

MagicSim nav ("Navigate to the fridge"): in-distribution 96%, any start heading 93%, held-out start strip 57%.

Real Go2Plus (pilot, small n): card→cube 8/16, cup→plate 2/4 with memory v2 vs π0.5 1/10 each. Both models
over-pick the left side. v3's goal head ignored the card under a card-swap test; v4 (card-swap augmentation)
is in training.

Known gotchas: equivalence tests need TF32 off; clip gradients per parameter group; do not re-plan mid-chunk
(memory is written once per chunk; re-planning every 25 steps dropped put_back_block from 5/11 to 0/11).
