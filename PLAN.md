# PLAN.md (v2): Mirror-aware monocular depth — fixing the study

You are Claude Code working in the existing `mirrordepth` repository. Phases 0–6 of the first plan are done. This file replaces the old PLAN.md. Read all of it before doing anything, follow the phases in order, and stop at every **STOP** marker.

## 1. Where we are, and what went wrong

The pipeline runs end to end, but the results don't test the idea. A review found three problems:

1. **The trained models barely trained.** With 57 training images and batch size 8, each run had about 160 optimizer steps, and warm-up took half of them. For E1 and E3, the best checkpoint was chosen at epoch 0, which is essentially untouched DAv2. That's why E1, E3 and every ablation match B0 to two or three decimals.
2. **The color-fill pseudo-labels are wrong for large mirrors.** Mirror3D-NYU mirrors are big wall and bathroom mirrors. A large flat-colored region looks like a big object close to the camera, so the "virtual" label puts the mirror nearer than objects in front of it (see rows 739 and 1269 of `results/figures/pseudolabels.png`). The same issue makes B1 a weak "upper bound" on NYU. On Booster, where mirrors are smaller, B1 halves the mirror error, so the trick itself works on small mirrors.
3. **Possible ground-truth issue.** `data.py` reads the `depths` field of `nyu_depth_v2_labeled.mat`. In the official release that field is hole-filled depth; raw sensor depth is `rawDepths`. Mirror3D's delta corrections are defined relative to raw sensor depth. DAv2's non-mirror AbsRel on NYU (0.13) is also higher than expected.

The fixes, in order: verify the ground truth, replace color-fill labels with **plane-fit labels**, train by **steps** with proper checkpoint selection, add a **learning sanity test**, and only then **add more training data**.

The current README's explanation ("the bottleneck is the training set") is not supported and must be rewritten at the end from the new results.

## 2. House rules (unchanged unless noted)

1. **One entry point.** Everything runs through `python -m mirrordepth <stage> --config <file>`. New: `python -m mirrordepth study --study configs/study.yaml` runs every experiment listed in that file, in order, in **one Python process**, skipping finished stages via the `DONE.json` stamps. No shell loops, no `nohup`, no background jobs, no parallel training processes.
2. **Resumable and idempotent.** Unchanged: stamps per stage, `last.pt` resume, `--force <stage>`.
3. **Everything stays inside the repository.** Caches in `./.cache/`; nothing written outside the repository.
4. **Folder layout.** As before, plus `.claude/agents/` (the subagents in section 9, git-ignored) and `configs/study.yaml`. No other new top-level files or folders.
5. **No leftovers.** No scratch scripts, no copies, no extra notebooks. `git status` must show only intentional changes at the end of each phase.
6. **Environment.** Keep the existing conda environment `github_projects` and the interpreter-by-full-path setup from Phase 0 (accepted deviation from the old rule 6). But the **README must give generic instructions** (`python -m venv .venv && pip install -r requirements.txt`), with no machine-specific paths.
7. **Logging, temp files, git, disk:** unchanged. One commit per phase. Don't push.
8. **Old results.** Move the current `runs/` experiments to `runs/_v1/` (git-ignored) instead of deleting them, so we can compare. Don't report v1 numbers in the new README except one line saying the first version was undertrained.

## 3. Phase 7 — Ground-truth check (small, do first)

1. Read Mirror3D's reference scripts (`mirror3d/utils/export_mat_image.py` and `mirror3d/dataset/gen_refinedD_from_delta.py` in https://github.com/3dlg-hcvc/mirror3d) and find which `.mat` field the raw depth comes from (`depths` or `rawDepths`) and how the delta is applied.
2. If our `data.py` differs, fix it and reprocess Mirror3D-NYU (`--force data`).
3. Check the RGB/depth crop and orientation: overlay depth edges on RGB for 4 images and save the figure to `runs/_checks/nyu_alignment.png`.
4. Rerun B0 and B1 on val and test.

**STOP:** report the depth field Mirror3D uses vs ours, B0/B1 numbers before and after, and the alignment figure. Then run the **experiment-auditor** subagent (section 9) on this phase and include its report.

## 4. Phase 8 — Plane-fit pseudo-labels

**Idea.** For a flat surface, disparity (inverse depth) is exactly linear in pixel coordinates: `disp(u, v) = a·u + b·v + c`. This still holds after DAv2's unknown scale and shift. A mirror is flat and usually coplanar with the wall or frame around it, so we can label the mirror by fitting that plane to the teacher's disparity *just outside* the mirror, which DAv2 predicts well, and extending it inside.

**Algorithm** (`pseudolabel.method: plane_fit`), per image:
1. Run the frozen teacher once on the **original** image to get `D` (disparity).
2. Split the mask into mirror instances: use Mirror3D instance IDs where available (keep them in a new `instance/` folder during data processing); otherwise use connected components (drop components under 0.5% of the image).
3. For each instance, take a ring: `dilate(mask, r_out) − dilate(mask, r_in)`, defaults `r_in = 8 px`, `r_out = 24 px` at the processed resolution. Remove ring pixels belonging to other mirror instances or outside the image.
4. Fit `a·u + b·v + c` to `D` on the ring with RANSAC (inlier threshold 2% of the ring's median disparity, 500 iterations), then refit on inliers by least squares.
5. **Quality checks.** Mark the instance as *unreliable* if any of these hold: fewer than 300 inliers, inlier ratio below 0.5, the ring covers less than 25% of the mask's perimeter (big mirrors cut off by the image border), or the fitted plane gives non-positive disparity anywhere inside the mask.
6. Label: inside reliable instances use the plane; outside all mirrors use `D`. Unreliable instances get **zero loss weight** inside the mask, not a bad label.
7. Save the label, a per-pixel weight map, and per-instance fit statistics (inliers, ratio, residual, reliable flag) to `.npz`, plus a summary CSV.

**New baseline B1p:** the same plane fit at test time, using **ground-truth masks**. This is the real oracle for mask-based methods.

**Keep the old color-fill labels** as `pseudolabel.method: color_fill`, for one comparison experiment.

**Figure update:** `pseudolabels.png` gets columns RGB with ring overlay, teacher on original, color-fill label, plane-fit label, and ground truth. Use the same 3 images as before (739, 664, 1269) plus 2 more. Mark unreliable instances with a hatched overlay.

**STOP:** report B1p vs B0 vs B1 on NYU val/test and Booster, the share of reliable instances, and the new pseudo-label figure. Run the **figure-reviewer** and **experiment-auditor** subagents and include their reports. If B1p is not clearly better than B0 on NYU mirror AbsRel, do not continue; explain what you see.

## 5. Phase 9 — Training that actually trains

Change `train.py` and the configs:

1. **Train by steps.** `train.total_steps` (default 3000), `warmup_steps` 100, cosine decay to 10% of peak. Epochs are derived, not set. Drop `epochs` from configs.
2. **Validate every 100 steps** on Mirror3D-NYU val. Choose the best checkpoint by val mirror AbsRel, **excluding step 0**. Log `step`, not `epoch`, in `history.csv`, and record the chosen step in `DONE.json`.
3. Log the number of trainable parameters and, at the first validation, the mean absolute change in the student's output vs the teacher's on val images (it must be greater than 0).
4. **Learning sanity test** (`tests/test_can_overfit.py`, GPU, marked `slow`): train on 4 NYU images for 300 steps with plane-fit labels and no distillation. Training loss must drop by at least 70%, and the student's prediction on those 4 images must move clearly toward the label. If this fails, the training loop is broken; fix it before anything else.
5. **Baseline-match guard:** after evaluating any trained experiment, if every mirror metric is within 0.003 of B0, write `"warning": "model output ~ B0"` into `metrics.json` and print it in the report. Never present such a result as a method outcome without that warning.

Then run, on Mirror3D-NYU train only:

| ID | Labels | Notes |
|---|---|---|
| E1c | color-fill pseudo-labels | old label type, new training |
| E1p | plane-fit pseudo-labels | new label type |
| E2 | Mirror3D ground-truth depth | supervised |

**STOP:** report E1c, E1p, E2 against B0, B1, B1p, with training curves. Run the **experiment-auditor** and include its report.

## 6. Phase 10 — More training data

Only start this phase if E1p moved clearly away from B0 in Phase 9 (better or worse, but not identical).

**Datasets (masks only; they have no depth, which plane-fit labels don't need):**
- **PMD** (Progressive Mirror Detection, Lin et al., CVPR 2020): about 5,000 training images with mirror masks.
- **MSD** (Mirror Segmentation Dataset, Yang et al., ICCV 2019): about 3,000 training images with mirror masks.

Rules:
- Find the official downloads from the papers' project pages or GitHub. If a dataset needs a form, a login, or emailing the authors, **STOP** and tell me exactly what to do.
- Use their **train splits only** for training. They are never used for evaluation.
- **Leakage check:** PMD collects images from existing datasets, which may include NYUv2. Compute perceptual hashes (e.g. `imagehash.phash`) of every PMD/MSD training image and every Mirror3D-NYU val/test image and Booster image, and remove training images within Hamming distance 6 of any evaluation image. Report how many were removed.
- Resize to the same processing resolution as NYU; store in `data/processed/pmd/train/` and `data/processed/msd/train/` with the same format (rgb, mask, instance, no depth).
- Their images may not be redistributed: never put PMD or MSD photos in committed figures.
- Generate plane-fit pseudo-labels for them (Phase 8 code, unchanged).
- Mix datasets with sampling weights in config (default: NYU 0.2, PMD 0.5, MSD 0.3 per batch) so the small NYU set isn't drowned out.

Experiments (`total_steps` 6000 for runs with the extra data):

| ID | Training data and labels | Question it answers |
|---|---|---|
| E1p+ | plane-fit labels, NYU + PMD + MSD | does more pseudo-labeled data help? |
| E3p+ | E1p+ labels + NYU ground truth | do the two signals combine? |
| E4p+ | E3p+ + auxiliary mask head | does mask guidance help? |
| S1–S3 | E1p+ with NYU only / NYU+MSD / NYU+MSD+PMD (S3 = E1p+) | **data-scaling curve** |

**STOP:** report all results with training curves. Run the **experiment-auditor** and include its report.

## 7. Phase 11 — Ablations and robustness

On the best of E1p+/E3p+/E4p+ (chosen on **val**, never test):
- LoRA rank 4 / 16 / 32
- `w_mirror` 1 / 5
- ring width (`r_out` 16 / 24 / 40)
- unreliable instances: zero weight (default) vs plane label anyway
- A3: DAv2-Base backbone, only if total compute so far is under 10 hours

**Statistics** for every reported test number: mean over images plus a 95% bootstrap confidence interval (1,000 resamples over images, seeded). For each method vs B0, a paired bootstrap on per-image mirror AbsRel. Report the CI in the tables, and call a difference "clear" only if the paired CI excludes 0.

Note in the README that Booster's mask class 3 covers both mirrors **and** transparent glass, so Booster "mirror" numbers include glass.

## 8. Phase 12 — Report, figures, README, cleanup

1. Regenerate all tables and figures (the figures notebook from the old plan, section 7.1, still applies). Add two figures:
   - `data_scaling.png`: val and test mirror AbsRel against number of training images (S1–S3), with CIs.
   - `labels_compare.png`: color-fill vs plane-fit labels vs ground truth on 4 NYU images.
2. Main table: B0, B1, B1p, E1c, E1p, E2, E1p+, E3p+, E4p+, with CIs. Ablation table separately.
3. **Rewrite the README** from the new results only: what changed from v1 and why (one short paragraph), method with plane-fit labels (credit Depth4ToM for the original color-fill idea), results, honest limitations, generic how-to-run, data download steps, licenses (including PMD/MSD terms), credits to Yuqi Wen for the original CS 543 project.
4. Run the **figure-reviewer**, **experiment-auditor**, and **repo-hygiene** subagents. Fix everything they mark as a blocker, then run them again.

**STOP:** final summary with the main table, the figures, and all three subagent reports.

## 9. Subagents

Three read-only subagents are defined in `.claude/agents/`. They review work in a **fresh context**, so they don't inherit your assumptions about what the results "should" mean. Rules:
- Run them exactly where this plan says, using the Task/Agent tool with the subagent's name.
- Paste their reports **verbatim** into your STOP message, then add your response to each finding (fixed / disagree, with reason).
- Never edit their findings, and never tell them what conclusion to reach. Give them only the phase number and what changed.
- Anything they mark **BLOCKER** must be fixed (or explicitly argued against to me) before continuing.
- Do not use subagents to run training or anything on the GPU. All compute stays in the single main process.

| Subagent | When | What it checks |
|---|---|---|
| `experiment-auditor` | every STOP | numbers vs saved files, models that didn't change, checkpoint step, leakage, claims vs evidence |
| `figure-reviewer` | Phases 8 and 12 | readability, color scales, plausibility of depth and labels |
| `repo-hygiene` | Phase 12 | layout, leftovers, paths, secrets, sizes, notebook outputs |

## 10. Final checks (Phase 12)

All must be true before you say you're done:
- `python -m mirrordepth study --study configs/study.yaml` runs end to end, skipping finished stages.
- `pytest -q` passes (the slow overfit test included, run once with `-m slow`).
- No experiment in the main table carries the "model output ~ B0" warning without that being stated in the README.
- Every number in the README matches `results/main_table.csv`, and every claim cites a table or figure.
- The figures notebook runs top to bottom on CPU with no errors.
- No machine-specific paths, usernames or tokens anywhere in tracked files.
- No data, checkpoints, PMD/MSD/Booster images, or `.claude/` committed.
- All three subagents report no blockers.

## 11. What not to do

- Don't tune or select anything on test sets.
- Don't add data before Phase 9 shows the model actually moves away from B0.
- Don't explain a result with a story that wasn't tested. If you don't know why something happened, say so.
- Don't change the evaluation protocol after seeing results without telling me.
- If something fails twice the same way, stop and explain.
