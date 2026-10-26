"""
Unit tests for Dataset loading, synthesis, and stratification.
"""

import json
from pathlib import Path
import pytest
import torch

from data.prepare_data import CLASSES, generate_synthetic_dataset, create_stratified_splits
from data.dataset import get_dataloaders, load_split_records


def test_split_records_integrity():
    splits_file = Path("data/splits.json")
    if not splits_file.exists():
        pytest.skip("data/splits.json not yet generated")

    splits = load_split_records("data/splits.json")
    assert "train" in splits
    assert "val" in splits
    assert "test" in splits

    train_ids = set(r["id"] for r in splits["train"])
    val_ids = set(r["id"] for r in splits["val"])
    test_ids = set(r["id"] for r in splits["test"])

    # Disjoint splits verification (no data leakage!)
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_dataloaders_classification_batch_shape():
    splits_file = Path("data/splits.json")
    if not splits_file.exists():
        pytest.skip("data/splits.json not yet generated")

    loaders = get_dataloaders(task="classification", batch_size=4)
    images, labels = next(iter(loaders["train"]))

    assert images.shape == (4, 3, 200, 200)
    assert labels.shape == (4,)
    assert 0 <= labels.min().item()
    assert labels.max().item() < len(CLASSES)

