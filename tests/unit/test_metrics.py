import numpy as np

from reqcluster.ml.metrics import compute

COORDS = np.array([[0, 0], [0, 1], [1, 0], [9, 9], [9, 8], [8, 9]], dtype=np.float32)


def test_perfect_clustering_scores_max():
    m = compute(np.array([0, 0, 0, 1, 1, 1]), COORDS, 0, ["A", "A", "A", "B", "B", "B"])
    assert m["has_ground_truth"] is True
    assert m["purity"] == 1.0
    assert m["ari"] == 1.0
    assert m["v_measure"] == 1.0
    assert m["hungarian_accuracy"] == 1.0
    assert m["accuracy_noise_inclusive"] == 1.0
    assert m["n_clusters"] == 2
    assert m["noise_count"] == 0


def test_noise_and_coverage():
    m = compute(np.array([0, 0, 1, 1, -1]), None, 0)
    assert m["n"] == 5
    assert m["noise_count"] == 1
    assert m["noise_rate"] == 0.2
    assert m["coverage"] == 0.8


def test_no_ground_truth_returns_intrinsic_only():
    m = compute(np.array([0, 0, 1, 1]), COORDS[[0, 1, 3, 4]], 0)
    assert m["has_ground_truth"] is False
    assert "purity" not in m
    assert m["silhouette"] is not None


def test_single_generic_label_is_not_ground_truth():
    m = compute(np.array([0, 0, 1, 1]), COORDS[[0, 1, 3, 4]], 0, ["General", "", "General", ""])
    assert m["has_ground_truth"] is False


def test_noise_counts_as_wrong_in_inclusive_accuracy():
    labels = np.array([0, 0, 0, 1, 1, -1, -1, -1])
    gt = ["A", "A", "A", "B", "B", "B", "A", "B"]
    x = np.zeros((8, 2), dtype=np.float32)
    m = compute(labels, x, 0, gt)
    assert m["hungarian_accuracy"] == 5 / 8  # noise counts as wrong
    assert m["hungarian_accuracy_clustered"] == 1.0  # non-noise points all matched
    assert m["accuracy_noise_inclusive"] == 5 / 8


def test_single_cluster_hungarian_matches_largest_reference_group():
    m = compute(np.array([0, 0, 0, 0]), None, 0, ["A", "A", "B", "B"])
    assert m["hungarian_accuracy"] == 0.5
    assert m["accuracy_noise_inclusive"] == 0.5


def test_noise_cannot_beat_wrong_assignments():
    gt = ["A"] * 10 + ["B"] * 10 + ["C"] * 10
    right = np.array([0] * 10 + [1] * 10 + [2] * 10)
    wrong = right.copy()
    wrong[[0, 10, 20]] = [1, 2, 0]  # 90% right
    noisy = right.copy()
    noisy[[1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19]] = -1  # 40% noise
    noisy[21:] = -1  # leaves 1 per class clustered
    a, b = compute(wrong, None, 0, gt), compute(noisy, None, 0, gt)
    for k in ("ari", "nmi", "v_measure", "purity", "hungarian_accuracy"):
        assert a[k] > b[k], k
    assert b["ari_clustered"] == 1.0  # old clustered-only view kept
