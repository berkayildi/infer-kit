import importlib.util
from pathlib import Path

import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "train_sidtd", Path(__file__).parents[1] / "scripts" / "train_sidtd.py"
)
train_sidtd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_sidtd)


def test_source_id_maps_fakes_to_their_genuine_document():
    assert train_sidtd.source_id("templates/Images/fakes/esp_id_77_fake_2_103.jpg") == "esp_id_77"
    assert train_sidtd.source_id("templates/Images/reals/esp_id_77.jpg") == "esp_id_77"


def test_split_by_source_keeps_each_document_in_one_split():
    samples = []
    for doc in range(50):
        samples.append((f"reals/esp_id_{doc}.jpg", 0))
        samples.append((f"fakes/esp_id_{doc}_fake_1_{doc}.jpg", 1))
    splits = train_sidtd.split_by_source(samples, seed=0)
    seen = [{train_sidtd.source_id(n) for n, _ in s} for s in splits.values()]
    assert sum(len(s) for s in splits.values()) == len(samples)
    assert not (seen[0] & seen[1]) and not (seen[0] & seen[2]) and not (seen[1] & seen[2])


@pytest.mark.parametrize(
    ("scores", "labels", "auc"),
    [
        ([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], 1.0),
        ([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1], 0.0),
        ([0.1, 0.6, 0.4, 0.9], [0, 0, 1, 1], 0.75),
    ],
)
def test_roc_auc(scores, labels, auc):
    assert train_sidtd.roc_auc(torch.tensor(scores), torch.tensor(labels)) == pytest.approx(auc)


def test_roc_auc_counts_ties_as_half():
    assert train_sidtd.roc_auc(torch.tensor([0.5, 0.5]), torch.tensor([0, 1])) == 0.5
    assert train_sidtd.roc_auc(
        torch.tensor([1.0, 1.0, 1.0, 0.0]), torch.tensor([0, 1, 1, 0])
    ) == pytest.approx(0.75)


def test_roc_auc_rejects_single_class():
    with pytest.raises(ValueError):
        train_sidtd.roc_auc(torch.tensor([0.1, 0.9]), torch.tensor([1, 1]))


def test_split_by_source_rejects_single_class_split():
    samples = [(f"reals/esp_id_{doc}.jpg", 0) for doc in range(20)]
    with pytest.raises(ValueError):
        train_sidtd.split_by_source(samples, seed=0)
