"""Phase 2 metric checks: perfect prediction -> zero error; a known scale/shift offset
aligns back to zero error. CPU-only, no model inference."""
import numpy as np

from mirrordepth.evaluate import align_and_convert_to_depth, compute_metrics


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
