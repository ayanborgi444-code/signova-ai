import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from app.ml.features import STATIC_FEATURE_DIM, extract_sequence_tensor, extract_summary_vector


def group_aware_split(
    X_summary: np.ndarray,
    X_seq: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Dict[str, Any]:
    indices = np.arange(len(y))
    unique_groups = np.unique(groups)

    if len(unique_groups) >= 3:
        gss1 = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=42)
        train_val_idx, test_idx = next(gss1.split(X_summary, y, groups))
        rel_val = val_ratio / max(1e-6, (1.0 - test_ratio))
        if len(np.unique(groups[train_val_idx])) >= 2:
            gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=42)
            tr_sub, val_sub = next(gss2.split(X_summary[train_val_idx], y[train_val_idx], groups[train_val_idx]))
            train_idx = train_val_idx[tr_sub]
            val_idx = train_val_idx[val_sub]
        else:
            split_pt = max(1, int(len(train_val_idx) * (1 - rel_val)))
            train_idx = train_val_idx[:split_pt]
            val_idx = train_val_idx[split_pt:]
    else:
        rng = np.random.default_rng(42)
        rng.shuffle(indices)
        n_test = max(1, int(len(indices) * test_ratio))
        n_val = max(1, int(len(indices) * val_ratio))
        test_idx = indices[:n_test]
        val_idx = indices[n_test : n_test + n_val]
        train_idx = indices[n_test + n_val :]

    return {
        "train": (X_summary[train_idx], X_seq[train_idx], y[train_idx]),
        "val": (X_summary[val_idx], X_seq[val_idx], y[val_idx]),
        "test": (X_summary[test_idx], X_seq[test_idx], y[test_idx]),
    }


def train_and_evaluate(
    samples: List[Dict[str, Any]],
    algorithm: str,
    classes: List[str],
    config: Dict[str, Any],
    models_dir: Path,
    version: str,
    log_cb: Callable[[int, str], None],
    stop_check: Callable[[], bool],
) -> Dict[str, Any]:
    class_to_idx = {c: i for i, c in enumerate(classes)}
    X_sum_list, X_seq_list, y_list, group_list = [], [], [], []

    for row in samples:
        payload = json.loads(row["feature_json"])
        frames = payload.get("frames", [])
        X_sum_list.append(extract_summary_vector(frames))
        X_seq_list.append(extract_sequence_tensor(frames, target_len=24))
        y_list.append(class_to_idx[row["gesture_name"]])
        group_list.append(row["group_id"])

    X_sum = np.stack(X_sum_list, axis=0)
    X_seq = np.stack(X_seq_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    groups = np.array(group_list)

    split = group_aware_split(
        X_sum,
        X_seq,
        y,
        groups,
        val_ratio=float(config.get("valSplit", 0.15)),
        test_ratio=float(config.get("testSplit", 0.15)),
    )
    X_tr, X_seq_tr, y_tr = split["train"]
    X_va, X_seq_va, y_va = split["val"]
    X_te, X_seq_te, y_te = split["test"]

    log_cb(20, f"Dataset split: Train={len(y_tr)}, Val={len(y_va)}, Test={len(y_te)}")

    epoch_history: List[Dict[str, Any]] = []
    artifact_path = models_dir / f"{version}.joblib"

    if algorithm == "random_forest":
        log_cb(45, "Training RandomForestClassifier...")
        clf = RandomForestClassifier(
            n_estimators=int(config.get("nEstimators", 100)),
            max_depth=int(config.get("maxDepth", 16)),
            random_state=42,
            n_jobs=-1,
        )
        clf.fit(X_tr, y_tr)
        if stop_check():
            raise InterruptedError("Training stopped by user")
        joblib.dump({"algorithm": "random_forest", "classes": classes, "model": clf}, artifact_path)

        y_tr_pred = clf.predict(X_tr)
        y_va_pred = clf.predict(X_va)
        t0 = time.perf_counter()
        y_te_pred = clf.predict(X_te)
        latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(y_te))

    elif algorithm == "svm":
        log_cb(45, "Training RBF-Kernel SVC with probability calibration...")
        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svc", SVC(C=float(config.get("cParam", 1.0)), kernel="rbf", probability=True, random_state=42)),
            ]
        )
        clf.fit(X_tr, y_tr)
        if stop_check():
            raise InterruptedError("Training stopped by user")
        joblib.dump({"algorithm": "svm", "classes": classes, "model": clf}, artifact_path)

        y_tr_pred = clf.predict(X_tr)
        y_va_pred = clf.predict(X_va)
        t0 = time.perf_counter()
        y_te_pred = clf.predict(X_te)
        latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(y_te))

    else:
        log_cb(35, "Building TensorFlow/Keras LSTM model for dynamic gestures...")
        import tensorflow as tf

        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(24, STATIC_FEATURE_DIM)),
                tf.keras.layers.Masking(mask_value=0.0),
                tf.keras.layers.LSTM(64, return_sequences=True),
                tf.keras.layers.Dropout(0.25),
                tf.keras.layers.LSTM(32),
                tf.keras.layers.Dense(32, activation="relu"),
                tf.keras.layers.Dense(len(classes), activation="softmax"),
            ]
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=float(config.get("learningRate", 0.001))),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        epochs = int(config.get("epochs", 35))
        hist = model.fit(
            X_seq_tr,
            y_tr,
            validation_data=(X_seq_va, y_va),
            epochs=epochs,
            batch_size=16,
            verbose=0,
        )
        for ep_idx in range(len(hist.history["loss"])):
            epoch_history.append(
                {
                    "epoch": ep_idx + 1,
                    "trainLoss": round(float(hist.history["loss"][ep_idx]), 4),
                    "valLoss": round(float(hist.history["val_loss"][ep_idx]), 4),
                    "trainAcc": round(float(hist.history["accuracy"][ep_idx]), 4),
                    "valAcc": round(float(hist.history["val_accuracy"][ep_idx]), 4),
                }
            )
        artifact_path = models_dir / f"{version}.keras"
        model.save(artifact_path)

        y_tr_pred = np.argmax(model.predict(X_seq_tr, verbose=0), axis=1)
        y_va_pred = np.argmax(model.predict(X_seq_va, verbose=0), axis=1)
        t0 = time.perf_counter()
        y_te_pred = np.argmax(model.predict(X_seq_te, verbose=0), axis=1)
        latency_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(y_te))

    train_acc = float(accuracy_score(y_tr, y_tr_pred))
    val_acc = float(accuracy_score(y_va, y_va_pred))
    test_acc = float(accuracy_score(y_te, y_te_pred))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_te, y_te_pred, labels=list(range(len(classes))), zero_division=0
    )
    cm = confusion_matrix(y_te, y_te_pred, labels=list(range(len(classes)))).tolist()

    per_class = [
        {
            "label": classes[i],
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i in range(len(classes))
    ]

    active_mask = sup > 0
    macro_p = float(np.mean(prec[active_mask])) if np.any(active_mask) else 0.0
    macro_r = float(np.mean(rec[active_mask])) if np.any(active_mask) else 0.0
    macro_f1 = float(np.mean(f1[active_mask])) if np.any(active_mask) else 0.0

    log_cb(95, f"Test Accuracy={test_acc:.3f}, F1={macro_f1:.3f}")

    return {
        "artifact_path": str(artifact_path),
        "train_accuracy": round(train_acc, 4),
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "precision": round(macro_p, 4),
        "recall": round(macro_r, 4),
        "f1_score": round(macro_f1, 4),
        "confusion_matrix": cm,
        "per_class": per_class,
        "epoch_history": epoch_history,
        "inference_latency_ms": round(latency_ms, 3),
        "split_counts": {"train": int(len(y_tr)), "val": int(len(y_va)), "test": int(len(y_te))},
    }
