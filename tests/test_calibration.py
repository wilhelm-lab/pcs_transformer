"""Candidate scoring & selection of the PID/RID calibration (calibration_utils)."""

import numpy as np
import pandas as pd
import pytest
import torch

from pcs_transformer.model.output_normalization import output_normalization_fn
from pcs_transformer.utils import (
    default_selection_metric,
    score_metadata_candidates,
    select_best_candidate,
    select_calibration_levels,
)
from pcs_transformer.utils.evaluation_utils import apply_eval_metrics_mean_across_seq, eval_metric_means
from pcs_transformer.utils.training_utils import csd_monitor_score

NUM_CHARGES = 6


def _labels(n_seq: int, generator: torch.Generator) -> torch.Tensor:
    """CSD label vectors, every 3rd sequence single-CS"""
    labels = torch.rand(n_seq, NUM_CHARGES, generator=generator) * (
        torch.rand(n_seq, NUM_CHARGES, generator=generator) > 0.5
    )
    labels[::3] = 0
    labels[::3, 1] = 1
    labels[labels.sum(dim=1) == 0, 2] = 1
    return labels / labels.sum(dim=1, keepdim=True)


def test_rps_macro_is_the_early_stopping_score():
    """rps_macro of every candidate = csd_monitor_score() of the validation (training_utils.validate_one_epoch())"""
    generator = torch.Generator().manual_seed(0)
    n_seq, n_candidates = 50, 4
    logits = torch.randn(n_seq, n_candidates, NUM_CHARGES, generator=generator)
    labels = _labels(n_seq, generator)
    softmax = output_normalization_fn("softmax")
    scores = score_metadata_candidates(
        logits,
        labels,
        labels.argmax(dim=1).numpy() + 1,
        None,
        NUM_CHARGES,
        metrics=("rps_macro",),
        to_probabilities=softmax,
    )
    for c in range(n_candidates):
        expected = csd_monitor_score(
            eval_metric_means(
                apply_eval_metrics_mean_across_seq(predicted_label=softmax(logits[:, c]), actual_label=labels)
            )
        )
        assert scores.rps_macro[c] == pytest.approx(expected, rel=1e-5)


def test_rps_macro_selects_the_matching_candidate():
    generator = torch.Generator().manual_seed(1)
    n_seq = 40
    labels = _labels(n_seq, generator)
    noise = torch.randn(n_seq, 3, NUM_CHARGES, generator=generator)
    logits = noise * 3
    logits[:, 1] = torch.log(labels + 1e-6)  # candidate 1 reproduces the labels
    scores = score_metadata_candidates(
        logits,
        labels,
        labels.argmax(dim=1).numpy() + 1,
        None,
        NUM_CHARGES,
        metrics=("rps_macro",),
        to_probabilities=output_normalization_fn("softmax"),
    )
    assert select_best_candidate(scores, "rps_macro") == 1
    table = pd.DataFrame({"kind": ["project"] * 3, "pid": [0, 1, 2]})
    chosen = select_calibration_levels(
        logits,
        labels,
        labels.argmax(dim=1).numpy() + 1,
        table,
        np.ones(n_seq, dtype=bool),
        None,
        NUM_CHARGES,
        "rps_macro",
        to_probabilities=output_normalization_fn("softmax"),
    )
    assert chosen["L1a"] == 1


def test_rps_macro_needs_probabilities():
    with pytest.raises(ValueError):
        score_metadata_candidates(
            torch.zeros(2, 1, NUM_CHARGES),
            torch.eye(NUM_CHARGES)[:2],
            np.array([1, 2]),
            None,
            NUM_CHARGES,
            metrics=("rps_macro",),
        )


def test_default_selection_metric_per_flavour():
    assert default_selection_metric({"model": {"model_flavour": "relative"}}) == "rps_macro"
    assert default_selection_metric({"model": {"model_flavour": "dominant"}}) == "mean_loss"
