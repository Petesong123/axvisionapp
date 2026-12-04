from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.dataset import Sample, collect_samples, split_groups, write_labels_csv
from app.ml.preprocessing import PREPROCESSING_VERSION, extract_features, preprocessing_spec

MODEL_VERSION = "kolektorsdd-hog-logreg-v1"
RANDOM_STATE = 2026
CLASSIFIER_OPTIONS = {
    "class_weight": "balanced",
    "max_iter": 5000,
    "random_state": RANDOM_STATE,
    "solver": "liblinear",
}


def make_classifier() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(**CLASSIFIER_OPTIONS)),
        ]
    )


def choose_threshold(labels: Sequence[int], scores: Sequence[float]) -> float:
    y_true = np.asarray(labels, dtype=np.int8)
    class_scores = np.asarray(scores, dtype=np.float64)
    if y_true.size == 0 or y_true.size != class_scores.size:
        raise ValueError("Validation labels and scores must be non-empty and equally sized.")
    if set(np.unique(y_true).tolist()) != {0, 1}:
        raise ValueError("Validation data must contain both classes.")
    if not np.all(np.isfinite(class_scores)) or np.any((class_scores < 0) | (class_scores > 1)):
        raise ValueError("Validation model scores must be finite and between 0 and 1.")

    candidates = np.unique(np.concatenate(([0.0], class_scores, [1.0])))
    best: tuple[float, float, float] | None = None
    for threshold in candidates:
        predicted = (class_scores >= threshold).astype(np.int8)
        candidate = (
            float(f1_score(y_true, predicted, pos_label=1, zero_division=0)),
            float(precision_score(y_true, predicted, pos_label=1, zero_division=0)),
            float(threshold),
        )
        if best is None or candidate > best:
            best = candidate
    if best is None:
        raise RuntimeError("No validation threshold candidates were evaluated.")
    return best[2]


def calculate_metrics(labels: Sequence[int], predictions: Sequence[int]) -> dict[str, object]:
    y_true = np.asarray(labels, dtype=np.int8)
    y_pred = np.asarray(predictions, dtype=np.int8)
    if y_true.size == 0 or y_true.size != y_pred.size:
        raise ValueError("Labels and predictions must be non-empty and equally sized.")
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "defect_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "defect_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix_label_order": [0, 1],
        "confusion_matrix": matrix.tolist(),
        "sample_count": int(y_true.size),
        "class_counts": {
            "normal_0": int(np.count_nonzero(y_true == 0)),
            "defect_1": int(np.count_nonzero(y_true == 1)),
        },
    }


def _validate_partition_labels(samples: Sequence[Sample], split_by_group: dict[str, str]) -> None:
    split_groups = {
        name: {group for group, split in split_by_group.items() if split == name}
        for name in ("train", "validation", "test")
    }
    if (
        split_groups["train"] & split_groups["validation"]
        or split_groups["train"] & split_groups["test"]
        or split_groups["validation"] & split_groups["test"]
    ):
        raise RuntimeError("kos group leakage detected between data partitions.")

    for split_name in split_groups:
        labels = {sample.label for sample in samples if split_by_group[sample.group] == split_name}
        if labels != {0, 1}:
            raise ValueError(f"{split_name} partition must contain normal and defect samples.")


def _dataset_digest(samples: Sequence[Sample]) -> str:
    digest = hashlib.sha256()
    for sample in samples:
        for path in (sample.image_path, sample.mask_path):
            digest.update(path.name.encode("utf-8"))
            with path.open("rb") as file:
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, content: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(content, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _select_test_samples(
    samples: Sequence[Sample],
    labels: np.ndarray,
    test_indices: np.ndarray,
    deployment_dir: Path,
) -> list[dict[str, object]]:
    selected: list[tuple[Sample, int]] = []
    for label in (0, 1):
        eligible = sorted(
            (
                (samples[int(index)], int(labels[int(index)]))
                for index in test_indices
                if int(labels[int(index)]) == label
            ),
            key=lambda item: item[0].image_relative_path.casefold(),
        )
        if len(eligible) < 2:
            raise ValueError(f"At least two fixed test samples of class {label} are required.")
        selected.extend(eligible[:2])

    selected.sort(key=lambda item: item[0].image_relative_path.casefold())
    samples_dir = deployment_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    for index, (sample, label) in enumerate(selected, start=1):
        sample_id = f"sample-{index:02d}"
        filename = f"{sample_id}.jpg"
        shutil.copyfile(sample.image_path, samples_dir / filename)
        entries.append(
            {
                "id": sample_id,
                "filename": filename,
                "reference_label": label,
            }
        )
    return entries


def train_and_save(
    data_root: Path,
    artifacts_dir: Path,
    deployment_dir: Path,
    random_state: int = RANDOM_STATE,
) -> dict[str, object]:
    samples = collect_samples(data_root)
    labels = np.asarray([sample.label for sample in samples], dtype=np.int8)
    split_by_group = split_groups((sample.group for sample in samples), random_state)
    _validate_partition_labels(samples, split_by_group)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    write_labels_csv(samples, artifacts_dir / "labels.csv")
    split_path = artifacts_dir / "splits.csv"
    with split_path.open("w", newline="", encoding="utf-8-sig") as file:
        import csv

        writer = csv.DictWriter(file, fieldnames=["image_path", "group", "split", "label"])
        writer.writeheader()
        for sample in samples:
            writer.writerow(
                {
                    "image_path": sample.image_relative_path,
                    "group": sample.group,
                    "split": split_by_group[sample.group],
                    "label": sample.label,
                }
            )

    split_names = np.asarray([split_by_group[sample.group] for sample in samples])
    indices = {
        name: np.flatnonzero(split_names == name)
        for name in ("train", "validation", "test")
    }
    features = np.vstack([extract_features(sample.image_path) for sample in samples])

    classifier = make_classifier()
    classifier.fit(features[indices["train"]], labels[indices["train"]])
    class_positions = np.flatnonzero(classifier.classes_ == 1)
    if class_positions.size != 1:
        raise RuntimeError("Trained classifier does not expose the defect class.")
    defect_position = int(class_positions[0])

    validation_scores = classifier.predict_proba(features[indices["validation"]])[
        :, defect_position
    ]
    threshold = choose_threshold(labels[indices["validation"]], validation_scores)
    validation_predictions = (validation_scores >= threshold).astype(np.int8)

    test_scores = classifier.predict_proba(features[indices["test"]])[:, defect_position]
    test_predictions = (test_scores >= threshold).astype(np.int8)
    metrics: dict[str, object] = {
        "model_version": MODEL_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "positive_class": 1,
        "split_seed": random_state,
        "threshold": {
            "value": threshold,
            "selected_on": "validation",
            "criterion": "maximum defect F1 on classifier scores; ties prefer higher precision then threshold",
            "score_note": "Classifier score is not accuracy or a calibrated real-world defect probability.",
        },
        "split_group_counts": {
            name: len(
                {samples[int(index)].group for index in partition_indices}
            )
            for name, partition_indices in indices.items()
        },
        "split_sample_counts": {
            name: int(partition_indices.size) for name, partition_indices in indices.items()
        },
        "validation": calculate_metrics(
            labels[indices["validation"]],
            validation_predictions,
        ),
        "test": calculate_metrics(labels[indices["test"]], test_predictions),
        "classifier": {
            "name": "LogisticRegression",
            **CLASSIFIER_OPTIONS,
        },
    }
    for split_metrics in (metrics["validation"], metrics["test"]):
        if isinstance(split_metrics, dict):
            split_metrics["confusion_matrix_orientation"] = (
                "rows=true labels, columns=predicted labels"
            )

    deployment_dir.mkdir(parents=True, exist_ok=True)
    preprocessing_source = Path(__file__).with_name("preprocessing.py")
    deployment_preprocessing = deployment_dir / "preprocessing.py"
    shutil.copyfile(preprocessing_source, deployment_preprocessing)
    preprocessing_sha256 = hashlib.sha256(deployment_preprocessing.read_bytes()).hexdigest()

    prediction_fields = [
        "image_path",
        "group",
        "true_label",
        "predicted_label",
        "defect_model_score",
        "threshold",
        "is_misclassified",
    ]
    prediction_rows: list[dict[str, object]] = []
    error_rows: list[dict[str, object]] = []
    for index, score, prediction in zip(
        indices["test"],
        test_scores,
        test_predictions,
        strict=True,
    ):
        sample = samples[int(index)]
        row: dict[str, object] = {
            "image_path": sample.image_relative_path,
            "group": sample.group,
            "true_label": sample.label,
            "predicted_label": int(prediction),
            "defect_model_score": f"{float(score):.8f}",
            "threshold": f"{threshold:.8f}",
            "is_misclassified": int(sample.label != int(prediction)),
        }
        prediction_rows.append(row)
        if sample.label != int(prediction):
            error_rows.append(row)
    metrics["test_wrong_case_count"] = len(error_rows)

    def write_prediction_csv(path: Path, rows: list[dict[str, object]]) -> None:
        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=prediction_fields)
            writer.writeheader()
            writer.writerows(rows)

    write_prediction_csv(artifacts_dir / "test_predictions.csv", prediction_rows)
    write_prediction_csv(artifacts_dir / "error_cases.csv", error_rows)

    run_signature = {
        "dataset_sha256": _dataset_digest(samples),
        "groups": split_by_group,
        "preprocessing": preprocessing_spec(),
        "classifier": metrics["classifier"],
        "threshold": threshold,
        "preprocessing_sha256": preprocessing_sha256,
    }
    run_id = hashlib.sha256(
        json.dumps(run_signature, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    metrics["run_id"] = run_id

    model_path = deployment_dir / "model.joblib"
    temporary_model_path = deployment_dir / "model.joblib.tmp"
    joblib.dump(
        {
            "model": classifier,
            "threshold": threshold,
            "model_version": MODEL_VERSION,
            "preprocessing_version": PREPROCESSING_VERSION,
            "preprocessing_sha256": preprocessing_sha256,
            "run_id": run_id,
        },
        temporary_model_path,
    )
    temporary_model_path.replace(model_path)

    spec = preprocessing_spec()
    spec["model_version"] = MODEL_VERSION
    spec["run_id"] = run_id
    spec["model_score_note"] = (
        "Classifier score in [0, 1]; not accuracy, not a calibrated real-world defect probability."
    )
    _write_json(artifacts_dir / "preprocessing.json", spec)
    _write_json(artifacts_dir / "metrics.json", metrics)
    _write_json(deployment_dir / "model-info.json", {
        "model_version": MODEL_VERSION,
        "preprocessing_version": PREPROCESSING_VERSION,
        "run_id": run_id,
        "threshold": threshold,
        "preprocessing_sha256": preprocessing_sha256,
        "score_note": "Not accuracy or a calibrated real-world defect probability.",
        "positive_class": 1,
    })
    sample_manifest = _select_test_samples(
        samples,
        labels,
        indices["test"],
        deployment_dir,
    )
    _write_json(deployment_dir / "samples.json", {"samples": sample_manifest})

    counts = Counter(sample.label for sample in samples)
    return {
        "samples": len(samples),
        "class_counts": {"normal_0": counts[0], "defect_1": counts[1]},
        "split_group_counts": metrics["split_group_counts"],
        "split_sample_counts": metrics["split_sample_counts"],
        "run_id": run_id,
        "threshold": threshold,
        "test_wrong_case_count": len(error_rows),
        "validation": metrics["validation"],
        "test": metrics["test"],
        "saved_model": str(model_path),
        "saved_preprocessing_code": str(deployment_preprocessing),
        "saved_labels": str(artifacts_dir / "labels.csv"),
        "saved_splits": str(split_path),
        "saved_error_cases": str(artifacts_dir / "error_cases.csv"),
        "saved_metrics": str(artifacts_dir / "metrics.json"),
        "saved_samples": len(sample_manifest),
    }
