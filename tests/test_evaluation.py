"""Tests of the CSD evaluation metrics (evaluation_utils) & the CSD monitor score (training_utils)."""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from pcs_transformer.utils import (
    DEFAULT_SEQ_METRICS,
    apply_eval_metrics_mean_across_seq,
    apply_eval_metrics_per_seq,
    csd_monitor_score,
    eval_metric_means,
    evaluate_predictions_per_group,
    within_peptide_agreement,
)


def _csd(*values):
    return list(values) + [0.0] * (6 - len(values))


CASES = [  # (prediction, label)
    (_csd(0, 0, 1), _csd(0, 1)),
    (_csd(0, 0, 0, 0, 1), _csd(0, 1)),
    (_csd(0, 0.7, 0.3), _csd(0, 1)),
    (_csd(0, 1), _csd(0, 0.9, 0.1)),
    (_csd(0, 0.8, 0.2), _csd(0, 0.9, 0.1)),
    (_csd(0, 0.5, 0.3, 0.2), _csd(0, 0.6, 0.4)),
    (_csd(0, 0.6, 0, 0.4), _csd(0, 0.6, 0.4)),
    (_csd(0.01, 0.96, 0.01, 0.01, 0.01), _csd(0, 1)),
    (_csd(0, 0.5, 0.5), _csd(0, 0.5, 0.5)),
    (_csd(0, 0, 0, 1), _csd(0, 0.6, 0.4)),
]
PRED = torch.tensor([c[0] for c in CASES])
LABEL = torch.tensor([c[1] for c in CASES])
THRESHOLD = 0.05


@pytest.fixture(scope="module")
def per_seq() -> pd.DataFrame:
    out = apply_eval_metrics_per_seq(PRED, LABEL, {m: [] for m in DEFAULT_SEQ_METRICS}, cs_presence_threshold=THRESHOLD)
    return pd.DataFrame({m: v[0].numpy() for m, v in out.items()})


def test_metrics_match_numpy_references(per_seq):
    charges = np.arange(1, 7)

    def sd(v):
        return math.sqrt(v @ (charges - v @ charges) ** 2)

    for i, (p, q) in enumerate(CASES):
        p, q = np.array(p), np.array(q)
        assert math.isclose(per_seq.wasserstein[i], np.abs(np.cumsum(p) - np.cumsum(q)).sum(), abs_tol=1e-4)
        assert math.isclose(per_seq.rps[i], ((np.cumsum(p) - np.cumsum(q)) ** 2).sum(), abs_tol=1e-4)
        assert math.isclose(per_seq.hellinger[i], math.sqrt(max(0, 1 - np.sqrt(p * q).sum())), abs_tol=1e-3)
        assert math.isclose(per_seq.delta_mean_cs[i], p @ charges - q @ charges, abs_tol=1e-4)
        assert math.isclose(per_seq.delta_cs_spread[i], sd(p) - sd(q), abs_tol=1e-4)
        assert per_seq.exact_set_match[i] == float(np.array_equal(p >= THRESHOLD, q > 0))
        assert math.isclose(per_seq.mass_outside_label_cs[i], p[q == 0].sum(), abs_tol=1e-5)
        assert math.isclose(per_seq.label_mass_missed[i], q[p < THRESHOLD].sum(), abs_tol=1e-5)


def test_ratio_metrics_only_for_multi_cs_labels(per_seq):
    multi = (LABEL > 0).sum(1).numpy() > 1
    for metric in ("ratio_tv", "signed_ratio_tv"):
        assert per_seq[metric][~multi].isna().all()


def test_batch_accumulated_means_equal_overall_means(per_seq):
    sums = None
    for rows in (slice(0, 4), slice(4, None)):
        sums = apply_eval_metrics_mean_across_seq(PRED[rows], LABEL[rows], sums, cs_presence_threshold=THRESHOLD)
    means = eval_metric_means(sums)
    multi = (LABEL > 0).sum(1).numpy() > 1
    for metric in DEFAULT_SEQ_METRICS:
        for category, rows in (("single_cs", ~multi), ("multi_cs", multi)):
            values = per_seq[metric].values[rows]
            ref = np.nanmean(values) if np.isfinite(values).any() else float("nan")
            got = means[f"{metric}_{category}"]
            assert (math.isnan(ref) and math.isnan(got)) or math.isclose(ref, got, abs_tol=1e-4), (metric, category)


def test_evaluate_predictions_per_group(tmp_path):
    df = pd.DataFrame(
        {"PXD_id": ["A"] * 5 + ["B"] * 5, "csd_prediction": list(PRED.numpy()), "csd_vector": list(LABEL.numpy())}
    )
    df["dominant_cs"] = LABEL.argmax(1).numpy() + 1
    df["predicted_dom_cs"] = PRED.argmax(1).numpy() + 1
    seq, group = evaluate_predictions_per_group(
        df, tmp_path, 6, group_cols=("PXD_id",), cs_presence_threshold=THRESHOLD
    )
    assert len(seq) == len(df) and set(group.multi_cs) == {False, True}
    assert group.n.sum() == len(df)
    assert (tmp_path / "eval_metrics_per_sequence.parquet").exists()


def test_csd_monitor_score():
    assert csd_monitor_score({"rps_single_cs": 0.1, "rps_multi_cs": 0.3}) == pytest.approx(0.2)
    assert csd_monitor_score({"rps_single_cs": 0.1, "rps_multi_cs": float("nan")}) == pytest.approx(0.1)


# ---------------- within-peptide agreement
WP_LABEL = torch.tensor(
    [
        [0, 1, 0, 0, 0, 0],  # peptide a, 3 observations
        [0, 0.5, 0.5, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],  # peptide b, 2 observations
        [0, 0, 0.8, 0.2, 0, 0],
        [0, 1, 0, 0, 0, 0],  # peptide c, 1 observation (not used)
    ],
    dtype=torch.float64,
)
WP_IDS = ["a", "a", "a", "b", "b", "c"]
WP_CONSTANT = torch.tensor([[0, 0.5, 0.5, 0, 0, 0]] * 6, dtype=torch.float64)


def test_within_peptide_perfect_prediction():
    res = within_peptide_agreement(WP_LABEL, WP_LABEL, WP_IDS)
    assert res["within_peptide_r2"] == pytest.approx(1) and res["within_peptide_pearson"] == pytest.approx(1)
    assert res["within_peptide_n_peptides"] == 2 and res["within_peptide_n_obs"] == 5


def test_within_peptide_sequence_only_model():
    """the same prediction in all observations of a peptide: R2 = 0, Pearson undefined"""
    res = within_peptide_agreement(WP_CONSTANT, WP_LABEL, WP_IDS)
    assert res["within_peptide_r2"] == pytest.approx(0) and math.isnan(res["within_peptide_pearson"])
    # also w/ float rounding noise instead of exact constants
    noisy = WP_CONSTANT + 1e-17 * torch.randn(6, 6, dtype=torch.float64)
    assert math.isnan(within_peptide_agreement(noisy, WP_LABEL, WP_IDS)["within_peptide_pearson"])


def test_within_peptide_right_direction_half_size():
    half = 0.5 * WP_LABEL + 0.5 * WP_CONSTANT
    res = within_peptide_agreement(half, WP_LABEL, WP_IDS)
    assert res["within_peptide_pearson"] == pytest.approx(1) and res["within_peptide_r2"] == pytest.approx(0.75)
    # encoded sequences as peptide ids (identical rows = same peptide) give the same result
    encoded = torch.tensor([[1, 2], [1, 2], [1, 2], [3, 4], [3, 4], [5, 6]])
    assert within_peptide_agreement(half, WP_LABEL, encoded) == res
