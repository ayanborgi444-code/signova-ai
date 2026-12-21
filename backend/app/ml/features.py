from typing import List, Dict, Any
import numpy as np

STATIC_FEATURE_DIM = 126  # 21*3 Left + 21*3 Right


def extract_frame_vector(hands: List[Dict[str, Any]]) -> np.ndarray:
    vec = np.zeros(STATIC_FEATURE_DIM, dtype=np.float32)
    if not hands:
        return vec

    for hand in hands:
        lms = hand.get("landmarks", [])
        if len(lms) < 21:
            continue
        pts = np.array([[p["x"], p["y"], p.get("z", 0.0)] for p in lms[:21]], dtype=np.float32)
        wrist = pts[0]
        centered = pts - wrist
        dists = np.linalg.norm(centered, axis=1)
        max_dist = float(np.max(dists))
        if max_dist < 1e-6:
            max_dist = 1e-6
        normalized = (centered / max_dist).flatten()
        offset = 0 if hand.get("handedness", "Right") == "Left" else 63
        vec[offset : offset + 63] = normalized
    return vec


def extract_summary_vector(frames: List[List[Dict[str, Any]]]) -> np.ndarray:
    if not frames:
        return np.zeros(STATIC_FEATURE_DIM * 2, dtype=np.float32)
    frame_vecs = np.stack([extract_frame_vector(f) for f in frames], axis=0)
    mean_pose = np.mean(frame_vecs, axis=0)
    if len(frame_vecs) > 1:
        vel = np.mean(np.abs(np.diff(frame_vecs, axis=0)), axis=0)
    else:
        vel = np.zeros(STATIC_FEATURE_DIM, dtype=np.float32)
    return np.concatenate([mean_pose, vel], axis=0)


def extract_sequence_tensor(frames: List[List[Dict[str, Any]]], target_len: int = 24) -> np.ndarray:
    if not frames:
        return np.zeros((target_len, STATIC_FEATURE_DIM), dtype=np.float32)
    raw = np.stack([extract_frame_vector(f) for f in frames], axis=0)
    if len(raw) == target_len:
        return raw
    indices = np.linspace(0, len(raw) - 1, num=target_len).astype(int)
    return raw[indices]
