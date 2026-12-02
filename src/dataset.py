"""Pinned Oxford-IIIT Pet data and validated, shared split definitions.

Indices always refer to the original Hugging Face split, never a concatenation.
Images are decoded lazily; transformations belong to the calling notebook.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from datasets import DatasetDict, DownloadConfig
from datasets import load_dataset as hf_load_dataset
from sklearn.model_selection import train_test_split

DATASET_ID = "timm/oxford-iiit-pet"
DATASET_REVISION = "089695c834a7deb60505b7cc506672db1c31a6aa"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
NUM_CLASSES = 37
OFFICIAL_SIZES = {"train": 3680, "test": 3669}


def load_dataset(
    cache_dir: str | Path | None = None, *, local_files_only: bool = False
) -> DatasetDict:
    """Load the pinned revision, reusing the HF cache; optionally forbid downloads."""
    dataset = hf_load_dataset(
        DATASET_ID,
        revision=DATASET_REVISION,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        download_config=DownloadConfig(local_files_only=local_files_only),
    )
    _inspect(dataset)
    return dataset


def _inspect(dataset: DatasetDict) -> dict[str, Any]:
    if set(dataset) != set(OFFICIAL_SIZES):
        raise ValueError("Expected only the official train and test splits.")
    names = list(getattr(dataset["train"].features.get("label"), "names", []))
    if len(names) != NUM_CLASSES or len(set(names)) != NUM_CLASSES:
        raise ValueError("Expected 37 distinct ClassLabel names in original order.")
    classes = {str(i): {"name": name, "species": None} for i, name in enumerate(names)}
    all_ids: set[str] = set()
    for split, size in OFFICIAL_SIZES.items():
        source = dataset[split]
        if len(source) != size:
            raise ValueError(f"Official {split}: expected {size} samples, got {len(source)}.")
        if not {"image", "image_id", "label"}.issubset(source.column_names):
            raise ValueError("Missing required image, image_id or label feature.")
        if list(getattr(source.features["label"], "names", [])) != names:
            raise ValueError("Class ordering differs between official splits.")
        labels = np.asarray(source["label"][:])
        if labels.dtype.kind not in "iu" or np.any((labels < 0) | (labels >= NUM_CLASSES)):
            raise ValueError("Invalid breed labels.")
        if set(labels.tolist()) != set(range(NUM_CLASSES)):
            raise ValueError(f"Some breeds are missing from official {split}.")
        for image_id in source["image_id"][:]:
            if not isinstance(image_id, str) or not image_id or image_id in all_ids:
                raise ValueError("image_id must be nonempty and unique across official splits.")
            all_ids.add(image_id)
        if "label_cat_dog" in source.column_names:
            species_names = getattr(source.features["label_cat_dog"], "names", [])
            for label, species in zip(labels, source["label_cat_dog"][:]):
                if not isinstance(species, int) or not 0 <= species < len(species_names):
                    raise ValueError("Invalid species label.")
                name = species_names[species]
                previous = classes[str(label)]["species"]
                if previous is not None and previous != name:
                    raise ValueError("Inconsistent species for a breed.")
                classes[str(label)]["species"] = name
    return {
        "schema_version": 1,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "classes": classes,
    }


def _sample_ids(source: Any, indices: list[int]) -> list[str]:
    ids = source["image_id"][:]
    return [f"{DATASET_ID}/{ids[i]}" for i in indices]


def _definitions(dataset: DatasetDict, seed: int, fraction: float) -> dict[str, dict]:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    if isinstance(fraction, bool) or not isinstance(fraction, (float, int)) or not 0 < fraction < 1:
        raise ValueError("validation_fraction must lie strictly between 0 and 1.")
    train, validation = train_test_split(
        np.arange(len(dataset["train"])),
        test_size=fraction,
        random_state=seed,
        stratify=dataset["train"]["label"][:],
    )
    membership = {
        "train": sorted(train.tolist()),
        "validation": sorted(validation.tolist()),
        "test": list(range(len(dataset["test"]))),
    }
    payload = {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "seed": seed,
        "validation_fraction": fraction,
        "indices": membership,
    }
    split_id = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    result = {}
    for split, indices in membership.items():
        original = "test" if split == "test" else "train"
        counts = np.bincount(np.asarray(dataset[original]["label"][:])[indices], minlength=NUM_CLASSES)
        if np.any(counts == 0) or counts.max() > 1.5 * counts.min():
            raise ValueError(f"{split} must contain every breed with approximately balanced counts.")
        result[split] = {
            "schema_version": 1,
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "split_id": split_id,
            "split": split,
            "source_split": original,
            "source_size": len(dataset[original]),
            "seed": seed,
            "validation_fraction": fraction,
            "indices": indices,
            "sample_ids": _sample_ids(dataset[original], indices),
            "class_counts": counts.tolist(),
        }
    if fraction == 0.2 and [len(result[s]["indices"]) for s in membership] != [2944, 736, 3669]:
        raise ValueError("Observed default split sizes do not match 2944/736/3669.")
    return result


def _paths(data_dir: str | Path) -> dict[str, Path]:
    root = Path(data_dir)
    return {**{s: root / "splits" / f"{s}.json" for s in ("train", "validation", "test")},
            "classes": root / "classes.json"}


def _write_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def generate_splits(
    dataset: DatasetDict | None = None,
    seed: int = 42,
    validation_fraction: float = 0.2,
    data_dir: str | Path = DATA_DIR,
) -> dict[str, dict]:
    """Create definitions once, or validate existing files without overwriting them."""
    if dataset is None:
        dataset = load_dataset()
    classes = _inspect(dataset)
    paths = _paths(data_dir)
    if any(path.exists() for path in paths.values()):
        existing = load_splits(dataset, data_dir)
        if existing["train"]["seed"] != seed or existing["train"]["validation_fraction"] != validation_fraction:
            raise ValueError("Saved split settings differ; use a separate data_dir for another protocol.")
        return existing
    splits = _definitions(dataset, seed, validation_fraction)
    _write_new(paths["classes"], classes)
    for split, definition in splits.items():
        _write_new(paths[split], definition)
    return splits


def load_splits(
    dataset: DatasetDict | None = None, data_dir: str | Path = DATA_DIR
) -> dict[str, dict]:
    """Validate revision, classes, IDs, disjointness and exact seeded membership.

    Missing/partial files and changed data are errors. No files are regenerated.
    """
    paths = _paths(data_dir)
    if not all(path.is_file() for path in paths.values()):
        raise FileNotFoundError("Split definitions are missing or incomplete; initialize a fresh data_dir.")
    if dataset is None:
        dataset = load_dataset()
    with paths["classes"].open(encoding="utf-8") as stream:
        if json.load(stream) != _inspect(dataset):
            raise ValueError("Saved class mapping or revision differs from the dataset.")
    saved = {}
    for split in ("train", "validation", "test"):
        with paths[split].open(encoding="utf-8") as stream:
            saved[split] = json.load(stream)
        definition = saved[split]
        if not isinstance(definition, dict) or any(
            not isinstance(definition.get(field), list)
            or any(type(value) is not int for value in definition[field])
            for field in ("indices", "class_counts")
        ):
            raise ValueError("Saved splits fail validation: indices and counts must be integer lists.")
    try:
        expected = _definitions(dataset, saved["train"]["seed"], saved["train"]["validation_fraction"])
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed saved split metadata.") from exc
    if saved != expected:
        raise ValueError("Saved splits fail validation: metadata, indices, IDs or class counts differ.")
    return saved


def get_class_mapping(data_dir: str | Path = DATA_DIR) -> dict[int, dict[str, str | None]]:
    """Read index -> {name, species} in the original dataset order, without downloads."""
    with _paths(data_dir)["classes"].open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    if metadata.get("dataset_id") != DATASET_ID or metadata.get("dataset_revision") != DATASET_REVISION:
        raise ValueError("Class mapping references a different dataset revision.")
    classes = metadata.get("classes", {})
    if set(classes) != {str(i) for i in range(NUM_CLASSES)}:
        raise ValueError("Expected class indices 0 through 36.")
    values = [classes[str(i)] for i in range(NUM_CLASSES)]
    if any(not isinstance(v, dict) or not isinstance(v.get("name"), str) for v in values):
        raise ValueError("Invalid class names.")
    if len({v["name"] for v in values}) != NUM_CLASSES:
        raise ValueError("Duplicate class names.")
    return {i: value for i, value in enumerate(values)}


def get_class_names(data_dir: str | Path = DATA_DIR) -> list[str]:
    """Read breed names in the shared output-score ordering."""
    return [value["name"] for value in get_class_mapping(data_dir).values()]


class PetDataset:
    """Minimal PyTorch map-style dataset returning image, label and sample_id.

    Implements the DataLoader protocol without importing or requiring torch.
    Supply a notebook transform that produces collatable images/tensors.
    """

    def __init__(
        self, dataset: DatasetDict, split: str, *, transform: Callable | None = None,
        data_dir: str | Path = DATA_DIR,
    ) -> None:
        if split not in ("train", "validation", "test"):
            raise ValueError("split must be train, validation or test.")
        definitions = load_splits(dataset, data_dir)
        definition = definitions[split]
        self.split = split
        self.split_id = definition["split_id"]
        self.dataset_revision = DATASET_REVISION
        self.source = dataset[definition["source_split"]]
        self.indices = tuple(definition["indices"])
        self.transform = transform
        self._labels = np.asarray(self.source["label"][:])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.source[self.indices[index]]
        image = self.transform(row["image"]) if self.transform else row["image"]
        return {"image": image, "label": row["label"],
                "sample_id": f"{DATASET_ID}/{row['image_id']}"}


def create_few_shot_subset(
    dataset: PetDataset, images_per_class: int | None, seed: int = 42
) -> PetDataset:
    """Select training-only nested subsets; None means all available train samples.

    For a fixed seed and input training dataset, every breed has one shuffled
    ordering, so increasing images_per_class preserves all smaller subsets.
    """
    if not isinstance(dataset, PetDataset) or dataset.split != "train":
        raise ValueError("Few-shot subsets require a PetDataset training split.")
    if images_per_class is not None and (
        isinstance(images_per_class, bool) or not isinstance(images_per_class, int) or images_per_class < 1
    ):
        raise ValueError("images_per_class must be a positive integer or None.")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    rng = np.random.default_rng(seed)
    indices = np.asarray(dataset.indices)
    selected = []
    for label in range(NUM_CLASSES):
        candidates = rng.permutation(indices[dataset._labels[indices] == label])
        if images_per_class is not None and len(candidates) < images_per_class:
            raise ValueError(f"Breed {label} has only {len(candidates)} training images.")
        selected.extend(candidates[:images_per_class].tolist())
    subset = object.__new__(PetDataset)
    subset.__dict__ = dataset.__dict__.copy()
    subset.indices = tuple(selected)
    return subset
