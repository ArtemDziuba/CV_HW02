import json
import os
from unittest.mock import patch

import numpy as np
import pytest

from src import dataset as data


def test_loader_pins_revision_and_supports_cache(synthetic_dataset, tmp_path):
    with patch.object(data, "hf_load_dataset", return_value=synthetic_dataset) as loader:
        assert data.load_dataset(tmp_path, local_files_only=True) is synthetic_dataset
    assert loader.call_args.args == (data.DATASET_ID,)
    assert loader.call_args.kwargs["revision"] == data.DATASET_REVISION
    assert loader.call_args.kwargs["cache_dir"] == str(tmp_path)
    assert loader.call_args.kwargs["download_config"].local_files_only


def test_split_sizes_membership_and_determinism(synthetic_dataset, split_dir, tmp_path):
    splits = data.load_splits(synthetic_dataset, split_dir)
    repeated = data.generate_splits(synthetic_dataset, data_dir=tmp_path / "second")
    assert repeated == splits
    assert [len(splits[s]["indices"]) for s in ("train", "validation", "test")] == [2944, 736, 3669]
    train, val, test = (set(splits[s]["sample_ids"]) for s in ("train", "validation", "test"))
    assert not train & val and not train & test and not val & test
    assert set(splits["train"]["indices"]) | set(splits["validation"]["indices"]) == set(range(3680))
    assert splits["test"]["indices"] == list(range(3669))
    for split in splits.values():
        assert len(split["class_counts"]) == 37
        assert min(split["class_counts"]) > 0
        assert max(split["class_counts"]) - min(split["class_counts"]) <= 1
        assert split["dataset_revision"] == data.DATASET_REVISION
    assert data.generate_splits(synthetic_dataset, data_dir=split_dir) == splits


def test_class_mapping(split_dir):
    mapping = data.get_class_mapping(split_dir)
    assert list(mapping) == list(range(37))
    assert mapping[0] == {"name": "breed_0", "species": "cat"}
    assert mapping[1]["species"] == "dog"
    assert data.get_class_names(split_dir) == [f"breed_{i}" for i in range(37)]


@pytest.mark.parametrize("field,value", [
    ("indices", [0]), ("sample_ids", ["wrong"]), ("dataset_revision", "other"),
    ("source_split", "test"), ("class_counts", [0] * 37), ("split_id", "other"),
])
def test_corrupt_splits_are_rejected(synthetic_dataset, split_dir, field, value):
    path = split_dir / "splits" / "validation.json"
    definition = json.loads(path.read_text())
    definition[field] = value
    path.write_text(json.dumps(definition))
    with pytest.raises(ValueError, match="fail validation"):
        data.generate_splits(synthetic_dataset, data_dir=split_dir)
    assert json.loads(path.read_text())[field] == value


def test_partial_splits_and_changed_seed_are_rejected(synthetic_dataset, split_dir):
    with pytest.raises(ValueError, match="settings differ"):
        data.generate_splits(synthetic_dataset, seed=1, data_dir=split_dir)
    (split_dir / "splits" / "test.json").unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        data.generate_splits(synthetic_dataset, data_dir=split_dir)


def test_float_indices_cannot_pass_integer_equality(synthetic_dataset, split_dir):
    path = split_dir / "splits" / "train.json"
    definition = json.loads(path.read_text())
    definition["indices"] = [float(i) for i in definition["indices"]]
    path.write_text(json.dumps(definition))
    with pytest.raises(ValueError, match="integer lists"):
        data.load_splits(synthetic_dataset, split_dir)


def test_duplicate_ids_and_wrong_sizes_rejected(synthetic_dataset):
    bad = synthetic_dataset.copy()
    bad["test"] = synthetic_dataset["test"].select(range(10))
    with pytest.raises(ValueError, match="expected 3669"):
        data._inspect(bad)
    bad["test"] = synthetic_dataset["test"].remove_columns("image_id").add_column(
        "image_id", synthetic_dataset["train"]["image_id"][:3669]
    )
    with pytest.raises(ValueError, match="unique"):
        data._inspect(bad)


def test_dataset_transform_and_few_shot(synthetic_dataset, split_dir):
    train = data.PetDataset(synthetic_dataset, "train", data_dir=split_dir, transform=lambda im: im.size)
    assert train[0]["image"] == (2, 2)
    assert train[0]["sample_id"].startswith(data.DATASET_ID + "/train_")
    one = data.create_few_shot_subset(train, 1, seed=12)
    five = data.create_few_shot_subset(train, 5, seed=12)
    assert one.indices == data.create_few_shot_subset(train, 1, seed=12).indices
    assert set(one.indices) < set(five.indices) <= set(train.indices)
    assert np.bincount(train._labels[list(five.indices)], minlength=37).tolist() == [5] * 37
    assert len(five) == 185
    assert set(data.create_few_shot_subset(train, None).indices) == set(train.indices)
    assert five.transform is train.transform
    assert five.split_id == train.split_id
    with pytest.raises(ValueError, match="only"):
        data.create_few_shot_subset(train, 1000)
    for split in ("test", "validation"):
        with pytest.raises(ValueError, match="training split"):
            data.create_few_shot_subset(data.PetDataset(synthetic_dataset, split, data_dir=split_dir), 1)


def test_pytorch_dataloader_when_installed(synthetic_dataset, split_dir):
    torch = pytest.importorskip("torch")
    train = data.PetDataset(synthetic_dataset, "train", data_dir=split_dir,
                            transform=lambda image: np.asarray(image).copy())
    batch = next(iter(torch.utils.data.DataLoader(train, batch_size=4)))
    assert batch["image"].shape == (4, 2, 2, 3)
    assert len(batch["sample_id"]) == 4


@pytest.mark.integration
@pytest.mark.skipif(os.getenv("PET_RUN_INTEGRATION") != "1", reason="opt in with PET_RUN_INTEGRATION=1")
def test_real_dataset(tmp_path):
    real = data.load_dataset(cache_dir=".cache/huggingface", local_files_only=True)
    splits = data.generate_splits(real, data_dir=tmp_path)
    assert splits == data.load_splits(real, tmp_path)
    assert data.get_class_names(tmp_path)[0] == "abyssinian"
    assert data.get_class_mapping(tmp_path)[36] == {"name": "yorkshire_terrier", "species": "dog"}
    train = data.PetDataset(real, "train", data_dir=tmp_path)
    assert train[0]["image"].size[0] > 0
    one = data.create_few_shot_subset(train, 1, 42)
    forty = data.create_few_shot_subset(train, 40, 42)
    assert set(one.indices) < set(forty.indices)
    assert np.bincount(train._labels[list(forty.indices)], minlength=37).tolist() == [40] * 37
