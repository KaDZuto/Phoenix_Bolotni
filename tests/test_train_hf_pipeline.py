import numpy as np
import pandas as pd

from scripts.train_hf_pipeline import (
    calibration_curve_for_tau,
    decide_from_probabilities,
    grouped_split,
    joint_calibration,
    choose_reject_threshold,
)


def test_decide_from_probabilities_uses_negative_classes_and_reject():
    probs = np.array([
        [0.01, 0.01, 0.95, 0.03],  # known species 2
        [0.02, 0.90, 0.05, 0.03],  # _noise
        [0.88, 0.05, 0.04, 0.03],  # _background
        [0.25, 0.25, 0.25, 0.25],  # abstain
    ])
    pred, score, detected, abstain = decide_from_probabilities(
        probs, target_threshold=0.5, reject_threshold=0.4,
        known_idx=[2, 3], noise_idx=1, bg_idx=0, n_classes=4,
    )
    assert pred.tolist() == [2, 1, 0, 4]
    assert detected.tolist() == [True, False, False, True]
    assert abstain.tolist() == [False, False, False, True]
    assert np.allclose(score, probs[:, [2, 3]].sum(axis=1))


def test_choose_reject_threshold_is_validation_only_and_has_curve():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(4), size=20)
    y = np.array([2 if i % 2 == 0 else 1 for i in range(20)])
    q, curve, best = choose_reject_threshold(
        probs, y, target_threshold=0.4,
        known_idx=[2, 3], noise_idx=1, bg_idx=0, n_classes=4,
    )
    assert 0.0 <= q <= 0.95
    assert set(["reject_threshold", "validation_accuracy", "coverage"]).issubset(curve.columns)
    assert float(best.validation_accuracy) == float(curve.validation_accuracy.max())


def test_joint_calibration_keeps_coverage_floor_and_sweeps_both_thresholds():
    rng = np.random.default_rng(1)
    probs = rng.dirichlet(np.ones(4), size=30)
    y = np.array([2 if i % 3 else 1 for i in range(30)])
    best = joint_calibration(
        probs, y, known_idx=[2, 3], noise_idx=1, bg_idx=0, n_classes=4,
        min_coverage=0.6,
    )
    assert best["coverage"] >= 0.6
    assert 0.0 <= best["threshold"] <= 0.95
    assert 0.0 <= best["reject_threshold"] <= 0.95
    assert best["macro_f1"] >= 0.0
    assert best["score"] == best["macro_f1"] + 0.05 * best["accuracy"]


def test_calibration_curve_for_tau_matches_swept_reject_threshold():
    rng = np.random.default_rng(2)
    probs = rng.dirichlet(np.ones(4), size=12)
    y = np.array([2 if i % 2 else 0 for i in range(12)])
    curve = calibration_curve_for_tau(
        probs, y, target_threshold=0.3,
        known_idx=[2, 3], noise_idx=1, bg_idx=0, n_classes=4,
    )
    assert len(curve) == 182
    assert curve.reject_threshold.iloc[0] == 0.0
    assert curve.coverage.is_monotonic_decreasing


def test_grouped_split_never_mixes_groups_or_recordings():
    labels = ["a", "b", "c"] * 10
    rows = []
    for i, label in enumerate(labels):
        # 10 independent observers per class: enough for 5-fold grouped splitting.
        group = f"observer_{i % 10}"
        rows.append({
            "recording_id": f"rec_{i}",
            "group_id": group,
            "label": label,
            "path": f"/tmp/{i}.wav",
            "feature_path": f"/tmp/{i}.npy",
        })
    df = pd.DataFrame(rows)
    splits = grouped_split(df, seed=42)
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        assert set(splits[left].group_id).isdisjoint(splits[right].group_id)
        assert set(splits[left].recording_id).isdisjoint(splits[right].recording_id)
