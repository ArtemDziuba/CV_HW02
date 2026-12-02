"""Synthetic official-size data: no image downloads or models needed."""

from io import BytesIO

from datasets import ClassLabel, Dataset, DatasetDict, Features, Image, Value
import numpy as np
from PIL import Image as PILImage
import pytest

from src.dataset import generate_splits


@pytest.fixture(scope="session")
def synthetic_dataset():
    image = BytesIO()
    PILImage.new("RGB", (2, 2), "red").save(image, format="PNG")
    features = Features({
        "image": Image(), "image_id": Value("string"),
        "label": ClassLabel(names=[f"breed_{i}" for i in range(37)]),
        "label_cat_dog": ClassLabel(names=["cat", "dog"]),
    })
    splits = {}
    for split, size in (("train", 3680), ("test", 3669)):
        labels = (np.arange(size) % 37).tolist()
        splits[split] = Dataset.from_dict({
            "image": [{"bytes": image.getvalue(), "path": None}] * size,
            "image_id": [f"{split}_{i}" for i in range(size)],
            "label": labels, "label_cat_dog": [label % 2 for label in labels],
        }, features=features)
    return DatasetDict(splits)


@pytest.fixture
def split_dir(tmp_path, synthetic_dataset):
    directory = tmp_path / "data"
    generate_splits(synthetic_dataset, data_dir=directory)
    return directory
