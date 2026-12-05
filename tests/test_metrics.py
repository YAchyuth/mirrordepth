"""Phase 2 metric checks: perfect prediction -> zero error; a known scale/shift offset
aligns back to zero error. CPU-only, no model inference."""
import numpy as np

from mirrordepth.evaluate import align_and_convert_to_depth, align_least_squares, compute_metrics


def test_perfect_prediction_zero_error():
    gt_depth = np.random.RandomState(0).uniform(0.5, 5.0, size=(20, 20)).astype(np.float32)
    valid = np.ones_like(gt_depth, dtype=bool)
    pred_disp = 1.0 / gt_depth

    depth_pred, _, _ = align_and_convert_to_depth(pred_disp, gt_depth, valid)
    m = compute_metrics(depth_pred, gt_depth, valid)

    assert np.isclose(m["AbsRel"], 0.0, atol=1e-4)
    assert np.isclose(m["RMSE"], 0.0, atol=1e-3)
    assert np.isclose(m["delta125"], 1.0)
    assert np.isclose(m["delta105"], 1.0)


def test_known_scale_shift_recovered():
    rng = np.random.RandomState(1)
    gt_depth = rng.uniform(0.5, 5.0, size=(20, 20)).astype(np.float32)
    valid = np.ones_like(gt_depth, dtype=bool)
    true_disp = 1.0 / gt_depth

    scale, shift = 3.7, 0.2
    pred_disp = (true_disp - shift) / scale  # so scale*pred_disp + shift == true_disp exactly

    depth_pred, a, b = align_and_convert_to_depth(pred_disp, gt_depth, valid)
    m = compute_metrics(depth_pred, gt_depth, valid)

    assert np.isclose(a, scale, rtol=1e-3)
    assert np.isclose(b, shift, atol=1e-3)
    assert np.isclose(m["AbsRel"], 0.0, atol=1e-4)


def test_alignment_robust_to_large_outlier_block():
    """PLAN.md Phase 12 item 2: a large, contiguous, differently-distributed block of pixels
    (a stand-in for a big mirror's reflection-disparity) can dominate or sign-flip a plain
    whole-image OLS fit -- this is exactly what broke NYU test images 670/730/709. The fit must
    stay close to the relationship the inlier majority actually supports."""
    rng = np.random.RandomState(7)
    n = 200 * 200
    scale, shift = 2.0, 0.1

    true_disp = rng.uniform(0.2, 1.0, size=n)
    pred_disp = (true_disp - shift) / scale  # 65% of pixels: a clean, recoverable relationship

    n_out = int(0.35 * n)  # 35%: a "flat mirror" -- near-constant true depth, wildly unrelated disparity
    out_idx = rng.choice(n, n_out, replace=False)
    true_disp[out_idx] = 0.5 + rng.uniform(-0.02, 0.02, size=n_out)
    pred_disp[out_idx] = rng.uniform(-5, 15, size=n_out)

    gt_depth = 1.0 / true_disp
    valid = np.ones(n, dtype=bool)

    # Sanity check the test itself is adversarial: plain OLS should indeed break on this data.
    ols_a, *_ = np.linalg.lstsq(np.stack([pred_disp, np.ones(n)], axis=1), true_disp, rcond=None)[0]
    assert abs(ols_a - scale) > 1.0, "test fixture isn't actually adversarial to plain OLS"

    a, b = align_least_squares(pred_disp, gt_depth, valid, seed=0)
    assert np.isclose(a, scale, rtol=0.05)
    assert np.isclose(b, shift, atol=0.05)
