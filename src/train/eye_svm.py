"""Regularized linear SVM on pinned CNN vectors; no image or test-data access."""

import argparse
import csv
import json
import platform
import random
import warnings
from pathlib import Path

import numpy as np
import sklearn
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from scripts.analyze_eye_validation_thresholds import digest, score_at
from src.data.schema import EYE_STATE
from src.data.splits import assert_no_leakage, fingerprint
from src.eval.metrics import classification_metrics, save_metrics


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def inspect_inputs(metadata_path, cache, parent_predictions):
    metadata_path, cache, parent_predictions = map(Path, (metadata_path, cache, parent_predictions))
    metadata = read(metadata_path)
    if set(metadata["parts"]) != {"train", "val"}:
        raise ValueError("Only training and validation metadata allowed")
    parts = metadata["parts"]
    assert_no_leakage(parts)
    if {r["dataset"] for rows in parts.values() for r in rows} != {"rt_bene"}:
        raise ValueError("Only RT-BENE cached eye data allowed")
    manifest = read(cache / "cache_manifest.json")
    if digest(cache / "cache_manifest.json") != metadata["cache_manifest_sha256"]:
        raise ValueError("Original feature-cache manifest changed")
    if metadata["original_checkpoint_sha256"] != manifest["signature"]["checkpoint_sha256"]:
        raise ValueError("Metadata refers to another CNN feature extractor")
    for name in ("train", "val"):
        if fingerprint(parts[name]) != manifest["signature"]["membership"][name]:
            raise ValueError("Cache row membership/order metadata changed")
        if {r["label_drowsiness"] for r in parts[name]} != {0, 1}:
            raise ValueError("Both eye classes required")
        if digest(cache / f"{name}_features.npy") != manifest["feature_files_sha256"][name]:
            raise ValueError("Cached feature SHA-256 mismatch")
    if digest(parent_predictions) != metadata["parent_predictions_sha256"]:
        raise ValueError("Original validation predictions changed")
    with parent_predictions.open(newline="") as stream:
        parent = list(csv.DictReader(stream))
    if [int(r["label"]) for r in parent] != [r["label_drowsiness"] for r in parts["val"]]:
        raise ValueError("Parent validation labels/order differ")
    return metadata, manifest, [float(r["p_1"]) for r in parent]


def head_development(rows, count, seed):
    subjects = sorted({r["subject_id"] for r in rows})
    if not 0 < count < len(subjects):
        raise ValueError("Development drivers must be a strict training subset")
    random.Random(seed).shuffle(subjects)
    dev = set(subjects[:count])
    fit_indices = np.array([i for i, r in enumerate(rows) if r["subject_id"] not in dev])
    dev_indices = np.array([i for i, r in enumerate(rows) if r["subject_id"] in dev])
    for indices in (fit_indices, dev_indices):
        if {rows[i]["label_drowsiness"] for i in indices} != {0, 1}:
            raise ValueError("Head fit/development partitions each need both classes")
    return fit_indices, dev_indices, sorted(dev)


def margin_curve(truth, margins):
    """All attainable strict-margin decisions, including default zero and extremes."""
    y, margins = np.asarray(truth), np.asarray(margins, dtype=np.float64)
    if (
        y.ndim != 1
        or margins.shape != y.shape
        or set(y.tolist()) != {0, 1}
        or not np.isfinite(margins).all()
    ):
        raise ValueError("Paired binary labels and finite decision margins required")
    unique = np.unique(margins)
    thresholds = np.unique(
        np.r_[
            np.nextafter(unique[0], -np.inf),
            unique[:-1] + (unique[1:] - unique[:-1]) / 2,
            unique[-1],
            0.0,
        ]
    )
    if not np.isfinite(thresholds).all():
        raise ValueError("Decision margins outside supported numeric range")
    order = np.argsort(margins, kind="stable")
    prefix = np.r_[0, np.cumsum(y[order])]
    negatives = np.searchsorted(margins[order], thresholds, side="right")
    fn = prefix[negatives]
    tn = negatives - fn
    tp = y.sum() - fn
    fp = len(y) - negatives - tp
    result = []
    for threshold, a, b, c, d in zip(thresholds, tn, fp, fn, tp, strict=True):
        closed_f1 = 2 * d / (2 * d + b + c) if 2 * d + b + c else 0.0
        open_f1 = 2 * a / (2 * a + b + c) if 2 * a + b + c else 0.0
        result.append(
            {
                "threshold": float(threshold),
                "macro_f1": float((open_f1 + closed_f1) / 2),
                "precision": float(d / (d + b)) if d + b else 0.0,
                "recall": float(d / y.sum()),
                "closed_f1": float(closed_f1),
                "accuracy": float((a + d) / len(y)),
                "tn": int(a),
                "fp": int(b),
                "fn": int(c),
                "tp": int(d),
            }
        )
    return result


def best_margin(points):
    return max(
        points, key=lambda p: (p["macro_f1"], p["precision"], -abs(p["threshold"]), -p["threshold"])
    )


def fit_model(features, labels, config, c):
    model = LinearSVC(
        C=c,
        class_weight=config["class_weight"],
        dual=False,
        random_state=config["seed"],
        max_iter=config["max_iter"],
        tol=config["tol"],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(features, labels)
    if model.classes_.tolist() != [0, 1]:
        raise ValueError("Expected open=0, closed=1 class order")
    return model


def save_parameters(path, scaler, model):
    with Path(str(path) + ".tmp").open("wb") as stream:
        np.savez_compressed(
            stream,
            mean=scaler.mean_,
            scale=scaler.scale_,
            coef=model.coef_,
            intercept=model.intercept_,
            classes=model.classes_,
        )
    Path(str(path) + ".tmp").replace(path)


def parameter_margins(path, features):
    with np.load(path, allow_pickle=False) as p:
        if p["classes"].tolist() != [0, 1] or not np.all(p["scale"] > 0):
            raise ValueError("Invalid portable SVM parameters")
        return (((features - p["mean"]) / p["scale"]) @ p["coef"].T + p["intercept"]).ravel()


def run(metadata_path, cache, parent_predictions, config, output):
    metadata_path, cache, parent_predictions, output = map(
        Path, (metadata_path, cache, parent_predictions, output)
    )
    metadata, manifest, parent_scores = inspect_inputs(metadata_path, cache, parent_predictions)
    source = Path(__file__).resolve().parents[2] / "SOURCE_COMMIT"
    signature = {
        "metadata_sha256": digest(metadata_path),
        "cache_manifest_sha256": digest(cache / "cache_manifest.json"),
        "parent_predictions_sha256": digest(parent_predictions),
        "config": config,
        "source_identity": source.read_text().strip() if source.is_file() else digest(__file__),
    }
    output.mkdir(parents=True, exist_ok=True)
    if (output / "run_signature.json").exists():
        if read(output / "run_signature.json") != signature:
            raise ValueError("Existing SVM run uses different pinned inputs")
    elif any(output.iterdir()):
        raise ValueError("Preserve existing output files")
    else:
        write(output / "run_signature.json", signature)
    if (output / "summary.json").is_file():
        result = read(output / "summary.json")
        for name, expected in result["artifact_sha256"].items():
            if digest(output / name) != expected:
                raise ValueError("Completed SVM artifact changed")
        print("Completed SVM run verified; no training repeated.", flush=True)
        return result
    rows = metadata["parts"]["train"]
    x = np.load(cache / "train_features.npy", mmap_mode="r", allow_pickle=False)
    if x.shape != (len(rows), metadata["feature_dim"]) or not np.isfinite(x).all():
        raise ValueError("Invalid training feature matrix")
    y = np.array([r["label_drowsiness"] for r in rows])
    fit_ids, dev_ids, dev_drivers = head_development(
        rows, config["development_driver_count"], config["seed"]
    )
    development = {
        "fit_drivers": sorted({rows[i]["subject_id"] for i in fit_ids}),
        "development_drivers": dev_drivers,
        "fit_images": len(fit_ids),
        "development_images": len(dev_ids),
        "selection_metric": "mean per-development-driver average precision; ties prefer lower C",
        "limitation": "Backbone saw all training groups; head development is not a backbone test",
    }
    write(output / "head_development.json", development)
    scaler = StandardScaler().fit(x[fit_ids])
    fit_x = scaler.transform(np.asarray(x[fit_ids], dtype=np.float64))
    dev_x = scaler.transform(np.asarray(x[dev_ids], dtype=np.float64))
    trials = []
    dev_subjects = np.array([rows[i]["subject_id"] for i in dev_ids])
    for c in config["C_values"]:
        record_path = output / f"trial_C_{c:g}.json"
        predictions_path = output / f"development_C_{c:g}.csv"
        if record_path.exists():
            record = read(record_path)
            if record["C"] != c or digest(predictions_path) != record["predictions_sha256"]:
                raise ValueError("Saved completed trial changed")
            print(f"Reusing completed C={c:g}", flush=True)
        else:
            print(
                f"Fitting C={c:g} on {len(fit_ids):,} training vectors; allow several minutes...",
                flush=True,
            )
            model = fit_model(fit_x, y[fit_ids], config, c)
            margins = model.decision_function(dev_x)
            per_driver = {
                s: float(
                    average_precision_score(
                        y[dev_ids][dev_subjects == s], margins[dev_subjects == s]
                    )
                )
                for s in dev_drivers
            }
            with predictions_path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["path", "subject_id", "label", "margin"])
                writer.writerows(
                    (rows[i]["path"], rows[i]["subject_id"], int(y[i]), float(m))
                    for i, m in zip(dev_ids, margins, strict=True)
                )
            record = {
                "C": c,
                "driver_average_precision": per_driver,
                "mean_driver_average_precision": float(np.mean(list(per_driver.values()))),
                "solver_iterations": int(np.max(model.n_iter_)),
                "predictions_sha256": digest(predictions_path),
            }
            write(record_path, record)
        trials.append(record)
        print(json.dumps(record), flush=True)
    chosen = max(trials, key=lambda r: (r["mean_driver_average_precision"], -r["C"]))
    write(output / "chosen_regularization.json", chosen)
    del fit_x, dev_x
    final_path = output / "svm_parameters.npz"
    model_info = output / "model_info.json"
    if model_info.exists():
        if digest(final_path) != read(model_info)["parameters_sha256"]:
            raise ValueError("Saved final SVM parameters changed")
    else:
        print(
            f"Chosen C={chosen['C']:g}. Fitting final SVM on all {len(rows):,} training vectors...",
            flush=True,
        )
        final_scaler = StandardScaler().fit(x)
        final_model = fit_model(
            final_scaler.transform(np.asarray(x, dtype=np.float64)), y, config, chosen["C"]
        )
        save_parameters(final_path, final_scaler, final_model)
        check = final_model.decision_function(
            final_scaler.transform(np.asarray(x[:8], dtype=np.float64))
        )
        if not np.allclose(parameter_margins(final_path, x[:8]), check, rtol=1e-10, atol=1e-10):
            raise ValueError("Portable parameter reconstruction failed")
        write(
            model_info,
            {
                "parameters_sha256": digest(final_path),
                "C": chosen["C"],
                "feature_extractor_checkpoint_sha256": manifest["signature"]["checkpoint_sha256"],
                "feature_dim": metadata["feature_dim"],
                "class_order": EYE_STATE,
                "decision_score": "raw signed SVM margin; not a probability",
                "solver_iterations": int(np.max(final_model.n_iter_)),
            },
        )
    # No validation feature matrix is loaded until C is chosen and the final model fitted.
    validation = metadata["parts"]["val"]
    val_x = np.load(cache / "val_features.npy", mmap_mode="r", allow_pickle=False)
    if val_x.shape != (len(validation), metadata["feature_dim"]) or not np.isfinite(val_x).all():
        raise ValueError("Invalid validation feature matrix")
    truth = [r["label_drowsiness"] for r in validation]
    margins = parameter_margins(final_path, val_x)
    curve = margin_curve(truth, margins)
    fitted = best_margin(curve)
    eligible = [
        p
        for p in curve
        if p["precision"] + 1e-12 >= config["min_closed_precision"]
        and p["recall"] + 1e-12 >= config["min_closed_recall"]
    ]
    eligible_best = best_margin(eligible) if eligible else None
    baseline = score_at(truth, parent_scores, config["original_cutoff"])
    if not np.isclose(baseline["macro_f1"], config["expected_parent_macro_f1"], rtol=0, atol=1e-12):
        raise ValueError("Parent validation reference differs")
    improves = eligible_best is not None and eligible_best["macro_f1"] > baseline["macro_f1"]
    point = eligible_best if improves else fitted
    predictions = [int(m > point["threshold"]) for m in margins]
    report = classification_metrics(truth, predictions, EYE_STATE)
    report.update(
        task="eye-state",
        split="val",
        decision_threshold=point["threshold"],
        score_type="svm_margin",
    )
    save_metrics(report, output, "svm_validation")
    with (output / "validation_predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "subject_id", "label", "margin", "prediction"])
        writer.writerows(
            (r["path"], r["subject_id"], y, float(m), p)
            for r, y, m, p in zip(validation, truth, margins, predictions, strict=True)
        )
    with (output / "validation_margin_curve.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curve[0]))
        writer.writeheader()
        writer.writerows(curve)
    subjects = np.array([r["subject_id"] for r in validation])
    result = {
        "chosen_C": chosen["C"],
        "head_development": development,
        "trials": trials,
        "validation_samples": len(truth),
        "baseline_validation": baseline,
        "svm_at_default_zero_margin": score_at(truth, margins, 0.0),
        "svm_at_fitted_cutoff": fitted,
        "best_eligible_svm_point": eligible_best,
        "reported_svm_point": point,
        "svm_average_precision": float(average_precision_score(truth, margins)),
        "svm_roc_auc": float(roc_auc_score(truth, margins)),
        "per_driver": {
            s: score_at(
                np.asarray(truth)[subjects == s], margins[subjects == s], point["threshold"]
            )
            for s in sorted(set(subjects))
        },
        "validation_selection": "svm" if improves else "parent",
        "active_model_changed": False,
        "test_accessed": False,
        "image_extraction_performed": False,
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "limitations": [
            "Repeated two-driver validation and cutoff fitting are optimistic",
            "Backbone saw all training groups; head development is not a fresh backbone test",
            "Margins are not calibrated probabilities; no independent test or full-system claim",
        ],
        "artifact_sha256": {
            p.name: digest(p)
            for p in output.iterdir()
            if p.is_file() and not p.name.endswith(".tmp")
        },
    }
    write(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "cache", "parent-predictions", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    print(
        json.dumps(
            run(args.metadata, args.cache, args.parent_predictions, config, args.output), indent=2
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
