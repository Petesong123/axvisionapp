from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit


@dataclass(frozen=True)
class Sample:
    image_path: Path
    mask_path: Path
    image_relative_path: str
    mask_relative_path: str
    label: int
    group: str


def collect_samples(data_root: Path) -> list[Sample]:
    data_root = data_root.resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_root}")

    group_dirs = sorted(
        (
            path
            for path in data_root.iterdir()
            if path.is_dir() and re.fullmatch(r"kos\d+", path.name, flags=re.IGNORECASE)
        ),
        key=lambda path: path.name.casefold(),
    )
    if not group_dirs:
        raise ValueError(f"No kosXX group folders found under {data_root}")

    samples: list[Sample] = []
    seen_images: set[str] = set()
    for group_dir in group_dirs:
        image_paths = sorted(
            (path for path in group_dir.iterdir() if path.is_file() and path.suffix.casefold() == ".jpg"),
            key=lambda path: path.name.casefold(),
        )
        if not image_paths:
            raise ValueError(f"No JPG images found in {group_dir}")

        actual_masks = {
            path.name.casefold()
            for path in group_dir.iterdir()
            if path.is_file()
            and path.suffix.casefold() == ".bmp"
            and path.stem.casefold().endswith("_label")
        }
        expected_masks = {f"{path.stem}_label.bmp".casefold() for path in image_paths}
        if actual_masks != expected_masks:
            missing = sorted(expected_masks - actual_masks)
            orphaned = sorted(actual_masks - expected_masks)
            raise ValueError(
                f"JPG/mask mismatch in {group_dir.name}; missing={missing}, orphaned={orphaned}"
            )

        for image_path in image_paths:
            identity = image_path.relative_to(data_root).as_posix().casefold()
            if identity in seen_images:
                raise ValueError(f"Duplicate image path: {image_path}")
            seen_images.add(identity)

            mask_path = image_path.with_name(f"{image_path.stem}_label.bmp")
            with Image.open(image_path) as image:
                image.load()
                image_size = image.size
            with Image.open(mask_path) as mask:
                mask.load()
                if mask.size != image_size:
                    raise ValueError(
                        f"Image/mask dimensions differ for {image_path.name}: "
                        f"{image_size} != {mask.size}"
                    )
                label = int(np.any(np.asarray(mask) > 0))

            samples.append(
                Sample(
                    image_path=image_path,
                    mask_path=mask_path,
                    image_relative_path=image_path.relative_to(data_root).as_posix(),
                    mask_relative_path=mask_path.relative_to(data_root).as_posix(),
                    label=label,
                    group=group_dir.name,
                )
            )

    return samples


def write_labels_csv(samples: Iterable[Sample], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image_path", "mask_path", "label", "group"],
        )
        writer.writeheader()
        for sample in samples:
            writer.writerow(
                {
                    "image_path": sample.image_relative_path,
                    "mask_path": sample.mask_relative_path,
                    "label": sample.label,
                    "group": sample.group,
                }
            )


def split_groups(groups: Iterable[str], random_state: int = 2026) -> dict[str, str]:
    unique_groups = np.asarray(sorted(set(groups)), dtype=str)
    if unique_groups.size < 5:
        raise ValueError("At least five kos groups are required for a 60/20/20 split.")

    first_split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
    train_validation_indices, test_indices = next(
        first_split.split(np.zeros(unique_groups.size), groups=unique_groups)
    )
    train_validation_groups = unique_groups[train_validation_indices]
    test_groups = set(unique_groups[test_indices].tolist())

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=random_state + 1,
    )
    train_indices, validation_indices = next(
        second_split.split(
            np.zeros(train_validation_groups.size),
            groups=train_validation_groups,
        )
    )
    result = {
        **{group: "train" for group in train_validation_groups[train_indices].tolist()},
        **{
            group: "validation"
            for group in train_validation_groups[validation_indices].tolist()
        },
        **{group: "test" for group in test_groups},
    }

    expected = set(unique_groups.tolist())
    if set(result) != expected:
        raise RuntimeError("The group split did not assign every group exactly once.")
    if set(result.values()) != {"train", "validation", "test"}:
        raise RuntimeError("The group split is missing a required partition.")
    return result
