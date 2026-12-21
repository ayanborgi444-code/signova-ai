import json
import os
import tarfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List
import cv2
import mediapipe as mp
import pandas as pd

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".avi", ".mkv"}
SPLIT_DIRS = {"train", "training", "val", "validation", "test", "testing"}


def unpack_archive(archive_path: Path, target_dir: Path) -> str:
    target_dir.mkdir(parents=True, exist_ok=True)
    name_lower = archive_path.name.lower()
    if name_lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                if ".." in Path(member.filename).parts:
                    continue
                zf.extract(member, target_dir)
        return "zip"
    if name_lower.endswith((".tar", ".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                if ".." in Path(member.name).parts:
                    continue
                tf.extract(member, target_dir)
        return "tar"
    raise ValueError(f"Unsupported archive format: {archive_path.name}")


def inspect_dataset_folder(root_dir: Path) -> Dict[str, Any]:
    classes: Dict[str, int] = {}
    json_classes: Dict[str, int] = {}
    sidecar_meta: Dict[str, Dict[str, Any]] = {}
    image_count = 0
    video_count = 0
    csv_count = 0
    json_count = 0
    missing_empty = 0
    items: List[Dict[str, Any]] = []
    csv_columns: List[str] = []
    notes: List[str] = []

    all_files: List[Path] = []
    for dirpath, _, filenames in os.walk(root_dir):
        if "__MACOSX" in dirpath:
            continue
        for fname in filenames:
            if fname.startswith("."):
                continue
            all_files.append(Path(dirpath) / fname)

    # First pass: read JSON sidecars (e.g. Angirekula/isl-isolated-40words)
    for fpath in all_files:
        if fpath.suffix.lower() != ".json":
            continue
        if fpath.stat().st_size == 0:
            missing_empty += 1
            continue
        json_count += 1
        rel = fpath.relative_to(root_dir).as_posix()
        stem = rel[:-5]
        try:
            meta = json.loads(fpath.read_text(encoding="utf-8"))
            word_label = (meta.get("normalized_word") or meta.get("word") or "").strip() or None
            if word_label:
                json_classes[word_label] = json_classes.get(word_label, 0) + 1
            sidecar_meta[stem] = {"label": word_label, "signer": meta.get("signer")}
        except Exception:
            notes.append(f"Invalid JSON metadata file: {rel}")

    for fpath in all_files:
        ext = fpath.suffix.lower()
        if ext == ".json":
            continue
        if fpath.stat().st_size == 0:
            missing_empty += 1
            continue
        rel = fpath.relative_to(root_dir).as_posix()
        parts = rel.split("/")

        if ext in IMAGE_EXTS or ext in VIDEO_EXTS:
            mtype = "image" if ext in IMAGE_EXTS else "video"
            if mtype == "image":
                image_count += 1
            else:
                video_count += 1

            stem = rel.rsplit(".", 1)[0]
            sc = sidecar_meta.get(stem, {})
            label = sc.get("label")
            if not label:
                if len(parts) >= 3 and parts[0].lower() in SPLIT_DIRS:
                    label = parts[1]
                elif len(parts) >= 2:
                    label = parts[-2]
            if label:
                classes[label] = classes.get(label, 0) + 1
            items.append(
                {
                    "relativePath": rel,
                    "absolutePath": str(fpath),
                    "mediaType": mtype,
                    "inferredLabel": label,
                    "signerId": sc.get("signer"),
                }
            )
        elif ext == ".csv":
            csv_count += 1
            try:
                df = pd.read_csv(fpath, nrows=5)
                if not csv_columns:
                    csv_columns = list(df.columns)
            except Exception:
                pass
            items.append({"relativePath": rel, "absolutePath": str(fpath), "mediaType": "csv", "inferredLabel": None, "signerId": None})

    if classes:
        structure = "folder_per_class"
    elif csv_count > 0:
        structure = "csv_landmarks"
    elif json_count > 0:
        structure = "json_metadata_only"
        classes = json_classes
        notes.append(
            f"Found {json_count} JSON metadata files across {len(json_classes)} ISL words, but 0 video/image files."
        )
    else:
        structure = "flat_unlabeled"

    return {
        "detectedStructure": structure,
        "needsLabelConfiguration": len(classes) == 0 and structure != "csv_landmarks",
        "totalFiles": image_count + video_count + csv_count + json_count,
        "imageFiles": image_count,
        "videoFiles": video_count,
        "csvFiles": csv_count,
        "jsonFiles": json_count,
        "missingOrEmptyFiles": missing_empty,
        "classes": classes,
        "csvPreviewColumns": csv_columns,
        "sampleMediaItems": items,
        "notes": notes,
    }


def extract_landmarks_from_media(
    media_items: List[Dict[str, Any]], max_video_frames: int = 24
) -> List[Dict[str, Any]]:
    mp_hands = mp.solutions.hands
    extracted: List[Dict[str, Any]] = []

    with mp_hands.Hands(static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5) as hands_model:
        for item in media_items:
            label = item.get("inferredLabel")
            if not label or item["mediaType"] == "csv":
                continue

            fpath = item["absolutePath"]
            frames_landmarks: List[List[Dict[str, Any]]] = []

            if item["mediaType"] == "image":
                img = cv2.imread(fpath)
                if img is None:
                    continue
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                res = hands_model.process(rgb)
                if res.multi_hand_landmarks:
                    frame_hands = []
                    for idx, h_lms in enumerate(res.multi_hand_landmarks):
                        handed = "Right"
                        if res.multi_handedness and idx < len(res.multi_handedness):
                            handed = res.multi_handedness[idx].classification[0].label
                        frame_hands.append(
                            {
                                "handedness": handed,
                                "score": 1.0,
                                "landmarks": [{"x": lm.x, "y": lm.y, "z": lm.z} for lm in h_lms.landmark],
                            }
                        )
                    frames_landmarks.append(frame_hands)
            else:
                cap = cv2.VideoCapture(fpath)
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_video_frames
                step = max(1, total // max_video_frames)
                frame_idx = 0
                while cap.isOpened() and len(frames_landmarks) < max_video_frames:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if frame_idx % step == 0:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        res = hands_model.process(rgb)
                        if res.multi_hand_landmarks:
                            frame_hands = []
                            for idx, h_lms in enumerate(res.multi_hand_landmarks):
                                handed = "Right"
                                if res.multi_handedness and idx < len(res.multi_handedness):
                                    handed = res.multi_handedness[idx].classification[0].label
                                frame_hands.append(
                                    {
                                        "handedness": handed,
                                        "score": 1.0,
                                        "landmarks": [{"x": lm.x, "y": lm.y, "z": lm.z} for lm in h_lms.landmark],
                                    }
                                )
                            frames_landmarks.append(frame_hands)
                    frame_idx += 1
                cap.release()

            extracted.append(
                {
                    "gestureName": label,
                    "sourceType": "uploaded_image" if item["mediaType"] == "image" else "uploaded_video",
                    "groupId": item.get("signerId") or Path(fpath).stem,
                    "frames": frames_landmarks,
                    "isValid": len(frames_landmarks) > 0,
                }
            )
    return extracted
