"""Tests of the validation of CSD models (training_utils.validate_one_epoch) on a tiny fake model & data loader."""

import math

import pytest
import torch

from pcs_transformer.utils import CSD_MONITOR_KEY, initialize_loss_criterion, validate_one_epoch


class FakeModel(torch.nn.Module):
    """returns fixed logits from the first 6 tokens; softmax output normalization"""

    output_normalization = "softmax"

    def forward(self, src, list_of_scalar_meta_tensors=None, list_of_categorical_meta_tensors=None):
        return src[:, :6].float()

    def to_probabilities(self, logits):
        return torch.softmax(logits, -1)


@pytest.fixture
def loader():
    torch.manual_seed(0)
    label = torch.zeros(10, 6)
    label[:6, 1] = 1  # single-CS
    label[6:, 1], label[6:, 2] = 0.7, 0.3  # multi-CS
    seq = torch.randint(0, 5, (10, 8))
    seq[1] = seq[0]  # the same peptide twice (within-peptide metric)
    return [{"seq": seq[:5], "csd_vector": label[:5]}, {"seq": seq[5:], "csd_vector": label[5:]}]


COLUMNS = {"sequence_column": "seq", "label_column": "csd_vector", "model_features": None}


def _validate(loader, csd_eval_metrics=True, trim=None):
    criterion = initialize_loss_criterion("mse_loss", {"reduction": "none"}, "relative", "softmax")
    return validate_one_epoch(FakeModel(), loader, COLUMNS, criterion, trim, False, "cpu", 6, csd_eval_metrics)


def test_validate_one_epoch_csd_metrics_and_monitor(loader):
    metrics, trimmed = _validate(loader)
    assert trimmed is None
    assert metrics[CSD_MONITOR_KEY] == pytest.approx(0.5 * (metrics["val_rps_single_cs"] + metrics["val_rps_multi_cs"]))
    assert metrics["val_loss"] == metrics["val_loss_untrimmed"]
    assert {"dom_cs_mcc", "val_within_peptide_r2", "val_within_peptide_pearson"} <= set(metrics)
    assert metrics["val_within_peptide_n_peptides"] == 1


def test_validate_one_epoch_loss_over_the_whole_set(loader):
    """the loss is computed once over the whole validation set, not as a mean of the batch means"""
    metrics, _ = _validate(loader, csd_eval_metrics=False)
    seq = torch.cat([b["seq"] for b in loader])
    label = torch.cat([b["csd_vector"] for b in loader])
    expected = ((torch.softmax(seq[:, :6].float(), -1) - label) ** 2).mean(-1).mean()
    assert math.isclose(metrics["val_loss"], expected.item(), rel_tol=1e-6)
    assert CSD_MONITOR_KEY not in metrics


def test_validate_one_epoch_trimming(loader):
    metrics, _ = _validate(loader, trim=0.2)
    assert metrics["val_loss"] <= metrics["val_loss_untrimmed"]
