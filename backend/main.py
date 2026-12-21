import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.database.db import MODELS_DIR, PROCESSED_DIR, UPLOADS_DIR, get_connection, init_db
from app.dataset.inspector import extract_landmarks_from_media, inspect_dataset_folder, unpack_archive
from app.ml.features import extract_frame_vector, extract_sequence_tensor, extract_summary_vector
from app.ml.trainer import train_and_evaluate
from app.models.schemas import (
    GestureCollectRequest,
    GestureCreateRequest,
    LocalDatasetRequest,
    PredictRequest,
    TrainingStartRequest,
)

init_db()

app = FastAPI(title="SIGNOVA AI — ISL Recognition API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

active_model_cache: Dict[str, Any] = {"version": None, "algorithm": None, "classes": [], "model": None}
training_state: Dict[str, Any] = {
    "runId": None,
    "status": "idle",
    "algorithm": "random_forest",
    "progress": 0,
    "stage": "Idle",
    "logs": [],
    "error": None,
    "stopRequested": False,
}


def load_active_model() -> None:
    conn = get_connection()
    row = conn.execute("SELECT * FROM models WHERE is_active = 1 ORDER BY id DESC LIMIT 1").fetchone()
    conn.close()
    if not row:
        active_model_cache.update({"version": None, "algorithm": None, "classes": [], "model": None})
        return
    apath = Path(row["artifact_path"])
    if not apath.exists():
        return
    if row["algorithm"] == "lstm_sequence":
        import tensorflow as tf

        active_model_cache.update(
            {
                "version": row["version"],
                "algorithm": row["algorithm"],
                "classes": json.loads(row["classes_json"]),
                "model": tf.keras.models.load_model(apath),
            }
        )
    else:
        bundle = joblib.load(apath)
        active_model_cache.update(
            {
                "version": row["version"],
                "algorithm": bundle["algorithm"],
                "classes": bundle["classes"],
                "model": bundle["model"],
            }
        )


load_active_model()


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "engine": "SIGNOVA Python FastAPI + MediaPipe + Scikit-Learn/Keras",
        "sqliteConnected": True,
        "modelLoaded": active_model_cache["model"] is not None,
        "activeModelVersion": active_model_cache["version"],
    }


def _load_manual_sample_rows():
    conn = get_connection()
    rows = [
        dict(r)
        for r in conn.execute(
            """SELECT id, gesture_name, feature_json, frame_count
               FROM samples
               WHERE is_valid = 1 AND source_type IN ('webcam_static', 'webcam_sequence')
               ORDER BY id DESC"""
        ).fetchall()
    ]
    has_dyn = bool(conn.execute("SELECT 1 FROM samples WHERE is_valid = 1 AND frame_count > 1 LIMIT 1").fetchone())
    conn.close()
    return rows, has_dyn


def _raw_cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _match_manual_prototypes(frames_dicts: List[List[Dict[str, Any]]], rows: List[Dict[str, Any]]):
    if not frames_dicts or not rows:
        return [], "", 0.0
    live_pose = extract_frame_vector(frames_dicts[-1])
    live_sum = extract_summary_vector(frames_dicts)
    live_seq = extract_sequence_tensor(frames_dicts, 16) if len(frames_dicts) > 1 else None

    best_by_class: Dict[str, float] = {}
    for r in rows:
        payload = json.loads(r["feature_json"])
        s_frames = payload.get("frames", [])
        if not s_frames:
            continue
        is_seq = len(s_frames) > 1
        sim = 0.0
        if not is_seq:
            p_pose = extract_frame_vector(s_frames[-1])
            cos = max(0.0, _raw_cos(live_pose, p_pose))
            denom = float(np.linalg.norm(live_pose) + np.linalg.norm(p_pose))
            dist = float(np.linalg.norm(live_pose - p_pose) / denom) if denom > 1e-8 else 1.0
            sim = cos * (1.0 - 0.32 * min(1.0, dist))
        elif live_seq is not None:
            p_sum = extract_summary_vector(s_frames)
            p_seq = extract_sequence_tensor(s_frames, 16)
            sum_cos = max(0.0, _raw_cos(live_sum, p_sum))
            best_seq_cos = 0.0
            for shift in (-2, -1, 0, 1, 2):
                vals = []
                for t in range(16):
                    p_idx = t + shift
                    if 0 <= p_idx < 16:
                        vals.append(max(0.0, _raw_cos(live_seq[t], p_seq[p_idx])))
                if vals:
                    best_seq_cos = max(best_seq_cos, float(np.mean(vals)))
            sim = min(0.99, 0.35 * sum_cos + 0.65 * best_seq_cos)
        else:
            p_pose = extract_frame_vector(s_frames[-1])
            sim = max(0.0, _raw_cos(live_pose, p_pose)) * 0.88

        lbl = r["gesture_name"]
        if sim > best_by_class.get(lbl, 0.0):
            best_by_class[lbl] = sim

    ranked = sorted(
        [{"label": k, "confidence": round(min(0.99, max(0.0, v)), 4)} for k, v in best_by_class.items()],
        key=lambda x: x["confidence"],
        reverse=True,
    )
    top = ranked[0] if ranked else {"label": "", "confidence": 0.0}
    return ranked[:3], top["label"], top["confidence"]


@app.get("/api/model/status")
def model_status():
    conn = get_connection()
    row = conn.execute("SELECT * FROM models WHERE is_active = 1 ORDER BY id DESC LIMIT 1").fetchone()
    conn.close()
    manual_rows, has_dyn = _load_manual_sample_rows()
    manual_classes = list(dict.fromkeys(r["gesture_name"] for r in manual_rows))
    if not row:
        return {
            "trained": False,
            "status": "Model Not Trained",
            "loadedInMemory": False,
            "model": None,
            "manualClasses": manual_classes,
            "manualSampleCount": len(manual_rows),
            "hasDynamicSamples": has_dyn,
            "canPredict": len(manual_rows) > 0,
        }
    return {
        "trained": True,
        "status": "Ready",
        "loadedInMemory": active_model_cache["model"] is not None,
        "manualClasses": manual_classes,
        "manualSampleCount": len(manual_rows),
        "hasDynamicSamples": has_dyn,
        "canPredict": active_model_cache["model"] is not None or len(manual_rows) > 0,
        "model": {
            "id": row["id"],
            "version": row["version"],
            "algorithm": row["algorithm"],
            "classes": json.loads(row["classes_json"]),
            "trainAccuracy": row["train_accuracy"],
            "valAccuracy": row["val_accuracy"],
            "testAccuracy": row["test_accuracy"],
            "precision": row["precision_score"],
            "recall": row["recall_score"],
            "f1Score": row["f1_score"],
            "inferenceLatencyMs": row["inference_latency_ms"],
            "createdAt": row["created_at"],
        },
    }


@app.post("/api/dataset/upload")
async def upload_dataset(files: List[UploadFile] = File(...), name: str = Form("Uploaded Dataset")):
    slug = f"ds_{int(time.time())}"
    extract_dir = PROCESSED_DIR / slug
    extract_dir.mkdir(parents=True, exist_ok=True)

    for uf in files:
        dest = UPLOADS_DIR / Path(uf.filename).name
        content = await uf.read()
        dest.write_bytes(content)
        if dest.name.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz")):
            unpack_archive(dest, extract_dir)
        else:
            (extract_dir / dest.name).write_bytes(content)

    inspection = inspect_dataset_folder(extract_dir)
    conn = get_connection()
    cur = conn.execute(
        """INSERT INTO datasets (name, source_format, root_path, total_files, class_count, structure_json, status)
           VALUES (?, 'upload', ?, ?, ?, ?, 'inspected')""",
        (name, str(extract_dir), inspection["totalFiles"], len(inspection["classes"]), json.dumps(inspection)),
    )
    ds_id = cur.lastrowid

    extracted = extract_landmarks_from_media(inspection["sampleMediaItems"])
    valid_count = 0
    for item in extracted:
        if item["isValid"]:
            valid_count += 1
        conn.execute(
            "INSERT OR IGNORE INTO gestures (name, category, description, is_dynamic) VALUES (?, 'Imported Dataset', '', ?)",
            (item["gestureName"], 1 if len(item["frames"]) > 1 else 0),
        )
        conn.execute(
            """INSERT INTO samples (dataset_id, gesture_name, category, source_type, group_id, feature_json, frame_count, is_valid)
               VALUES (?, ?, 'Imported Dataset', ?, ?, ?, ?, ?)""",
            (
                ds_id,
                item["gestureName"],
                item["sourceType"],
                item["groupId"],
                json.dumps({"frames": item["frames"], "isSequence": len(item["frames"]) > 1}),
                max(1, len(item["frames"])),
                1 if item["isValid"] else 0,
            ),
        )

    conn.execute("UPDATE datasets SET sample_count = ?, status = 'preprocessed' WHERE id = ?", (valid_count, ds_id))
    conn.commit()
    conn.close()
    return {"ok": True, "datasetId": ds_id, "inspection": inspection, "preprocessedSamples": valid_count}


@app.post("/api/dataset/inspect-local")
def inspect_local_dataset(req: LocalDatasetRequest):
    root = Path(req.folderPath).resolve()
    if not root.exists() or not root.is_dir():
        raise HTTPException(status_code=404, detail=f"Directory not found: {root}")
    inspection = inspect_dataset_folder(root)
    conn = get_connection()
    cur = conn.execute(
        """INSERT INTO datasets (name, source_format, root_path, total_files, class_count, structure_json, status)
           VALUES (?, 'local_folder', ?, ?, ?, ?, 'inspected')""",
        (req.name or root.name, str(root), inspection["totalFiles"], len(inspection["classes"]), json.dumps(inspection)),
    )
    ds_id = cur.lastrowid
    if req.preprocessMedia:
        extracted = extract_landmarks_from_media(inspection["sampleMediaItems"])
        valid_count = 0
        for item in extracted:
            if item["isValid"]:
                valid_count += 1
            conn.execute(
                "INSERT OR IGNORE INTO gestures (name, category, description, is_dynamic) VALUES (?, 'Imported Dataset', '', ?)",
                (item["gestureName"], 1 if len(item["frames"]) > 1 else 0),
            )
            conn.execute(
                """INSERT INTO samples (dataset_id, gesture_name, category, source_type, group_id, feature_json, frame_count, is_valid)
                   VALUES (?, ?, 'Imported Dataset', ?, ?, ?, ?, ?)""",
                (
                    ds_id,
                    item["gestureName"],
                    item["sourceType"],
                    item["groupId"],
                    json.dumps({"frames": item["frames"], "isSequence": len(item["frames"]) > 1}),
                    max(1, len(item["frames"])),
                    1 if item["isValid"] else 0,
                ),
            )
        conn.execute("UPDATE datasets SET sample_count = ?, status = 'preprocessed' WHERE id = ?", (valid_count, ds_id))
    conn.commit()
    conn.close()
    return {"ok": True, "datasetId": ds_id, "inspection": inspection}


@app.get("/api/dataset/huggingface/classes")
def hf_list_classes(repoId: str = "Angirekula/isl-isolated-40words"):
    from huggingface_hub import HfApi

    api = HfApi()
    tree = api.list_repo_tree(repo_id=repoId, repo_type="dataset", recursive=False)
    dirs = sorted([entry.path for entry in tree if not hasattr(entry, "size") or entry.path.count("/") == 0])
    return {"ok": True, "repoId": repoId, "classes": dirs}


@app.post("/api/dataset/huggingface/import")
def hf_import_dataset(payload: Dict[str, Any]):
    import os
    from huggingface_hub import snapshot_download

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    repo_id = str(payload.get("repoId", "Angirekula/isl-isolated-40words"))
    selected_classes = payload.get("classes", [])
    target_dir = PROCESSED_DIR / f"hf_{int(time.time())}"
    allow_patterns = [f"{c}/*" for c in selected_classes] if selected_classes else None

    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(target_dir),
        allow_patterns=allow_patterns,
    )

    inspection = inspect_dataset_folder(target_dir)
    conn = get_connection()
    cur = conn.execute(
        """INSERT INTO datasets (name, source_format, root_path, total_files, class_count, structure_json, status)
           VALUES (?, 'huggingface', ?, ?, ?, ?, 'inspected')""",
        (repo_id, str(target_dir), inspection["totalFiles"], len(inspection["classes"]), json.dumps(inspection)),
    )
    ds_id = cur.lastrowid
    extracted = extract_landmarks_from_media(inspection["sampleMediaItems"])
    valid_count = 0
    for item in extracted:
        if item["isValid"]:
            valid_count += 1
        conn.execute(
            "INSERT OR IGNORE INTO gestures (name, category, description, is_dynamic) VALUES (?, 'Imported Dataset', '', ?)",
            (item["gestureName"], 1 if len(item["frames"]) > 1 else 0),
        )
        conn.execute(
            """INSERT INTO samples (dataset_id, gesture_name, category, source_type, group_id, feature_json, frame_count, is_valid)
               VALUES (?, ?, 'Imported Dataset', ?, ?, ?, ?, ?)""",
            (
                ds_id,
                item["gestureName"],
                item["sourceType"],
                item["groupId"],
                json.dumps({"frames": item["frames"], "isSequence": len(item["frames"]) > 1}),
                max(1, len(item["frames"])),
                1 if item["isValid"] else 0,
            ),
        )
    conn.execute("UPDATE datasets SET sample_count = ?, status = 'preprocessed' WHERE id = ?", (valid_count, ds_id))
    conn.commit()
    conn.close()
    return {"ok": True, "datasetId": ds_id, "inspection": inspection, "preprocessedSamples": valid_count}


@app.get("/api/dataset/classes")
def dataset_classes():
    conn = get_connection()
    rows = conn.execute(
        """SELECT gesture_name as name, MAX(category) as category, COUNT(*) as total_samples,
           SUM(CASE WHEN is_valid = 1 THEN 1 ELSE 0 END) as valid_samples
           FROM samples GROUP BY gesture_name ORDER BY valid_samples DESC"""
    ).fetchall()
    conn.close()
    return {"classes": [dict(r) for r in rows]}


@app.get("/api/gesture/library")
def gesture_library():
    conn = get_connection()
    gestures = [dict(r) for r in conn.execute("SELECT * FROM gestures ORDER BY category, name").fetchall()]
    counts = {
        r["gesture_name"].lower(): dict(r)
        for r in conn.execute(
            """SELECT gesture_name, COUNT(*) as total,
               SUM(CASE WHEN is_valid = 1 THEN 1 ELSE 0 END) as valid,
               SUM(CASE WHEN is_valid = 1 AND source_type IN ('webcam_static', 'webcam_sequence') THEN 1 ELSE 0 END) as manual
               FROM samples GROUP BY gesture_name"""
        ).fetchall()
    }
    conn.close()
    active_classes = {c.lower() for c in active_model_cache["classes"]}
    for g in gestures:
        st = counts.get(g["name"].lower(), {})
        g["sample_count"] = st.get("total", 0)
        g["valid_sample_count"] = st.get("valid", 0)
        manual_cnt = st.get("manual", 0)
        is_tr = g["name"].lower() in active_classes
        g["training_status"] = "trained" if is_tr else ("ready_to_train" if g["valid_sample_count"] > 0 else "no_samples")
        g["recognition_available"] = (is_tr and active_model_cache["model"] is not None) or manual_cnt > 0
        g["recognition_mode"] = "trained_model" if (is_tr and active_model_cache["model"] is not None) else ("sample_match" if manual_cnt > 0 else "none")
    return {"gestures": gestures}


@app.post("/api/gesture/add")
def add_gesture(req: GestureCreateRequest):
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO gestures (name, category, description, is_dynamic) VALUES (?, ?, ?, ?)",
            (req.name.strip(), req.category.strip(), req.description.strip(), 1 if req.isDynamic else 0),
        )
        conn.commit()
    except Exception as exc:
        conn.close()
        raise HTTPException(status_code=400, detail=str(exc))
    conn.close()
    return {"ok": True}


@app.post("/api/gesture/collect")
def collect_gesture(req: GestureCollectRequest):
    if not req.frames:
        raise HTTPException(status_code=400, detail="Frames are required.")
    conn = get_connection()
    conn.execute(
        "INSERT OR IGNORE INTO gestures (name, category, description, is_dynamic) VALUES (?, ?, '', ?)",
        (req.gestureName.strip(), req.category.strip(), 1 if req.isDynamic else 0),
    )
    payload = {"frames": [ [h.model_dump() for h in f] for f in req.frames ], "isSequence": len(req.frames) > 1}
    conn.execute(
        """INSERT INTO samples (dataset_id, gesture_name, category, source_type, group_id, feature_json, frame_count, is_valid)
           VALUES (NULL, ?, ?, ?, ?, ?, ?, 1)""",
        (
            req.gestureName.strip(),
            req.category.strip(),
            "webcam_sequence" if len(req.frames) > 1 else "webcam_static",
            req.groupId or f"rec_{int(time.time() * 1000)}",
            json.dumps(payload),
            len(req.frames),
        ),
    )
    conn.commit()
    conn.close()
    return {"ok": True, "frameCount": len(req.frames)}


@app.post("/api/training/start")
def start_training(req: TrainingStartRequest):
    if training_state["status"] == "running":
        raise HTTPException(status_code=409, detail="Training already running")

    conn = get_connection()
    rows = [dict(r) for r in conn.execute("SELECT * FROM samples WHERE is_valid = 1").fetchall()]
    if req.selectedClasses:
        allowed = {c.lower() for c in req.selectedClasses}
        rows = [r for r in rows if r["gesture_name"].lower() in allowed]

    classes = sorted({r["gesture_name"] for r in rows})
    if len(classes) < 2:
        conn.close()
        raise HTTPException(status_code=400, detail="At least 2 gesture classes with valid samples are required.")

    cur = conn.execute(
        "INSERT INTO training_runs (status, algorithm, dataset_id, progress, current_stage, config_json) VALUES ('running', ?, ?, 5, 'Starting', ?)",
        (req.algorithm, req.datasetId, json.dumps(req.model_dump())),
    )
    run_id = cur.lastrowid
    conn.commit()
    conn.close()

    training_state.update(
        {
            "runId": run_id,
            "status": "running",
            "algorithm": req.algorithm,
            "progress": 5,
            "stage": "Starting",
            "logs": [],
            "error": None,
            "stopRequested": False,
        }
    )

    def worker():
        try:
            conn_w = get_connection()
            cnt = conn_w.execute("SELECT COUNT(*) FROM models").fetchone()[0]
            version = f"v{cnt + 1}.0-{req.algorithm}"

            def log_cb(pct: int, msg: str):
                training_state["progress"] = pct
                training_state["stage"] = msg
                training_state["logs"].append(msg)

            res = train_and_evaluate(
                rows,
                req.algorithm,
                classes,
                req.model_dump(),
                MODELS_DIR,
                version,
                log_cb,
                lambda: bool(training_state["stopRequested"]),
            )
            conn_w.execute("UPDATE models SET is_active = 0")
            conn_w.execute(
                """INSERT INTO models (
                    version, algorithm, dataset_id, classes_json, train_accuracy, val_accuracy, test_accuracy,
                    precision_score, recall_score, f1_score, confusion_matrix_json, per_class_metrics_json,
                    epoch_history_json, inference_latency_ms, sample_counts_json, artifact_path, is_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)""",
                (
                    version,
                    req.algorithm,
                    req.datasetId,
                    json.dumps(classes),
                    res["train_accuracy"],
                    res["val_accuracy"],
                    res["test_accuracy"],
                    res["precision"],
                    res["recall"],
                    res["f1_score"],
                    json.dumps(res["confusion_matrix"]),
                    json.dumps(res["per_class"]),
                    json.dumps(res["epoch_history"]),
                    res["inference_latency_ms"],
                    json.dumps(res["split_counts"]),
                    res["artifact_path"],
                ),
            )
            conn_w.execute(
                "UPDATE training_runs SET status = 'completed', progress = 100, current_stage = 'Completed', finished_at = datetime('now') WHERE id = ?",
                (run_id,),
            )
            conn_w.commit()
            conn_w.close()
            load_active_model()
            training_state.update({"status": "completed", "progress": 100, "stage": "Completed"})
        except Exception as exc:
            training_state.update({"status": "failed", "error": str(exc), "stage": "Failed"})

    threading.Thread(target=worker, daemon=True).start()
    return {"ok": True, "runId": run_id}


@app.get("/api/training/status")
def training_status():
    return {**training_state, "activeModelVersion": active_model_cache["version"]}


@app.post("/api/training/stop")
def training_stop():
    training_state["stopRequested"] = True
    return {"ok": True}


@app.post("/api/predict")
def predict(req: PredictRequest):
    manual_rows, _ = _load_manual_sample_rows()
    has_model = active_model_cache["model"] is not None
    has_manual = len(manual_rows) > 0

    if not has_model and not has_manual:
        return {
            "gesture": None,
            "confidence": 0.0,
            "top3": [],
            "status": "model_unavailable",
            "latencyMs": 0.0,
            "handsDetected": [],
            "modelVersion": None,
            "algorithm": None,
        }

    frames_dicts = [[h.model_dump() for h in f] for f in req.frames]
    last_frame = frames_dicts[-1] if frames_dicts else []
    if not last_frame:
        return {
            "gesture": None,
            "confidence": 0.0,
            "top3": [],
            "status": "no_hands",
            "latencyMs": 0.0,
            "handsDetected": [],
            "modelVersion": active_model_cache["version"] or "Manual Sample Match",
            "algorithm": active_model_cache["algorithm"] or "sample_matcher",
        }

    t0 = time.perf_counter()
    if not has_model and has_manual:
        top3, top_lbl, conf = _match_manual_prototypes(frames_dicts, manual_rows)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        status = "recognized" if conf >= req.threshold else "low_confidence"
        return {
            "gesture": top_lbl if status == "recognized" else None,
            "rawTopGesture": top_lbl,
            "confidence": conf,
            "top3": top3,
            "status": status,
            "latencyMs": latency_ms,
            "handsDetected": [h["handedness"] for h in last_frame],
            "modelVersion": "Manual Sample Match",
            "algorithm": "sample_matcher",
        }

    algo = active_model_cache["algorithm"]
    classes = active_model_cache["classes"]
    model = active_model_cache["model"]

    if algo == "lstm_sequence":
        tensor = np.expand_dims(extract_sequence_tensor(frames_dicts, 24), axis=0)
        probs = model.predict(tensor, verbose=0)[0]
    else:
        vec = np.expand_dims(extract_summary_vector(frames_dicts), axis=0)
        probs = model.predict_proba(vec)[0]

    ranked = sorted(
        [{"label": classes[i], "confidence": round(float(probs[i]), 4)} for i in range(len(classes))],
        key=lambda x: x["confidence"],
        reverse=True,
    )
    top = ranked[0]
    used_version = active_model_cache["version"]
    used_algo = algo

    if has_manual:
        p_top3, p_lbl, p_conf = _match_manual_prototypes(frames_dicts, manual_rows)
        active_set = {c.lower() for c in classes}
        in_trained = p_lbl.lower() in active_set
        if p_lbl and ((not in_trained and p_conf >= max(req.threshold, 0.72)) or (p_conf >= 0.85 and (top["confidence"] < req.threshold or p_conf > top["confidence"] + 0.1))):
            ranked = p_top3
            top = {"label": p_lbl, "confidence": p_conf}
            used_version = f"{used_version} + Manual Match" if in_trained else "Manual Sample Match"
            used_algo = f"{algo}+sample_matcher" if in_trained else "sample_matcher"

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    status = "recognized" if top["confidence"] >= req.threshold else "low_confidence"
    return {
        "gesture": top["label"] if status == "recognized" else None,
        "rawTopGesture": top["label"],
        "confidence": top["confidence"],
        "top3": ranked[:3],
        "status": status,
        "latencyMs": latency_ms,
        "handsDetected": [h["handedness"] for h in last_frame],
        "modelVersion": used_version,
        "algorithm": used_algo,
    }


@app.get("/api/analytics")
def analytics():
    conn = get_connection()
    models = [dict(r) for r in conn.execute("SELECT * FROM models ORDER BY id DESC").fetchall()]
    conn.close()
    if not models:
        return {"evaluated": False, "activeModel": None, "models": []}
    active = next((m for m in models if m["is_active"] == 1), models[0])
    return {
        "evaluated": True,
        "activeModel": {
            "version": active["version"],
            "algorithm": active["algorithm"],
            "classes": json.loads(active["classes_json"]),
            "trainAccuracy": active["train_accuracy"],
            "valAccuracy": active["val_accuracy"],
            "testAccuracy": active["test_accuracy"],
            "precision": active["precision_score"],
            "recall": active["recall_score"],
            "f1Score": active["f1_score"],
            "confusionMatrix": json.loads(active["confusion_matrix_json"]),
            "perClass": json.loads(active["per_class_metrics_json"]),
            "epochHistory": json.loads(active["epoch_history_json"]),
            "inferenceLatencyMs": active["inference_latency_ms"],
            "splitCounts": json.loads(active["sample_counts_json"]),
            "createdAt": active["created_at"],
        },
        "models": models,
    }


@app.websocket("/ws/predict")
async def ws_predict(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            req = PredictRequest(**data)
            res = predict(req)
            await websocket.send_json({"type": "prediction", **res})
    except WebSocketDisconnect:
        pass
