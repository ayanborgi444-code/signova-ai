import os
import sqlite3
from pathlib import Path

STORAGE_ROOT = Path(os.getenv("STORAGE_DIR", "../storage")).resolve()
UPLOADS_DIR = STORAGE_ROOT / "uploads"
PROCESSED_DIR = STORAGE_ROOT / "processed"
MODELS_DIR = STORAGE_ROOT / "trained_models"
SAMPLES_DIR = STORAGE_ROOT / "gesture_samples"
DB_PATH = STORAGE_ROOT / "signova_python.db"

for d in (STORAGE_ROOT, UPLOADS_DIR, PROCESSED_DIR, MODELS_DIR, SAMPLES_DIR):
    d.mkdir(parents=True, exist_ok=True)


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> None:
    conn = get_connection()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS gestures (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL UNIQUE COLLATE NOCASE,
            category TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            is_dynamic INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            source_format TEXT NOT NULL,
            root_path TEXT NOT NULL,
            total_files INTEGER NOT NULL DEFAULT 0,
            class_count INTEGER NOT NULL DEFAULT 0,
            sample_count INTEGER NOT NULL DEFAULT 0,
            structure_json TEXT NOT NULL DEFAULT '{}',
            label_mapping_json TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL DEFAULT 'inspected',
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id INTEGER REFERENCES datasets(id) ON DELETE CASCADE,
            gesture_name TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'Custom',
            source_type TEXT NOT NULL,
            group_id TEXT NOT NULL,
            feature_json TEXT NOT NULL,
            frame_count INTEGER NOT NULL DEFAULT 1,
            thumbnail_path TEXT,
            is_valid INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS models (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            version TEXT NOT NULL UNIQUE,
            algorithm TEXT NOT NULL,
            dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
            classes_json TEXT NOT NULL,
            train_accuracy REAL NOT NULL,
            val_accuracy REAL NOT NULL,
            test_accuracy REAL NOT NULL,
            precision_score REAL NOT NULL,
            recall_score REAL NOT NULL,
            f1_score REAL NOT NULL,
            confusion_matrix_json TEXT NOT NULL,
            per_class_metrics_json TEXT NOT NULL,
            epoch_history_json TEXT NOT NULL DEFAULT '[]',
            inference_latency_ms REAL NOT NULL DEFAULT 0,
            sample_counts_json TEXT NOT NULL DEFAULT '{}',
            artifact_path TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS training_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            status TEXT NOT NULL,
            algorithm TEXT NOT NULL,
            dataset_id INTEGER,
            progress INTEGER NOT NULL DEFAULT 0,
            current_stage TEXT NOT NULL DEFAULT '',
            logs_json TEXT NOT NULL DEFAULT '[]',
            config_json TEXT NOT NULL DEFAULT '{}',
            model_id INTEGER,
            error_message TEXT,
            started_at TEXT NOT NULL DEFAULT (datetime('now')),
            finished_at TEXT
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_version TEXT NOT NULL,
            gesture_name TEXT NOT NULL,
            confidence REAL NOT NULL,
            top3_json TEXT NOT NULL DEFAULT '[]',
            latency_ms REAL NOT NULL DEFAULT 0,
            source TEXT NOT NULL DEFAULT 'live',
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        """
    )

    initial_vocab = [
        ("Apple", "Fruits", "ISL sign for Apple", 0),
        ("Banana", "Fruits", "ISL sign for Banana", 1),
        ("Mango", "Fruits", "ISL sign for Mango", 0),
        ("Tomato", "Vegetables", "ISL sign for Tomato", 0),
        ("Onion", "Vegetables", "ISL sign for Onion", 0),
        ("Cauliflower", "Vegetables", "ISL sign for Cauliflower", 0),
        ("Hello", "Common Words", "Greeting gesture in ISL", 1),
        ("Thank You", "Common Words", "Gratitude gesture in ISL", 1),
        ("Goodbye", "Common Words", "Farewell gesture in ISL", 1),
        ("Yes", "Common Words", "Affirmation gesture in ISL", 0),
        ("No", "Common Words", "Negation gesture in ISL", 0),
        ("Please", "Common Words", "Polite request gesture in ISL", 1),
        ("Sorry", "Common Words", "Apology gesture in ISL", 1),
        ("Help", "Common Words", "Assistance request gesture in ISL", 1),
        ("I Want", "Market Conversation", "Expressing item request", 1),
        ("How Much", "Market Conversation", "Asking price in market", 1),
        ("One Kilogram", "Market Conversation", "Specifying 1 kg quantity", 0),
        ("Anything Else", "Market Conversation", "Shopkeeper follow-up question", 1),
    ]
    conn.executemany(
        "INSERT OR IGNORE INTO gestures (name, category, description, is_dynamic) VALUES (?, ?, ?, ?)",
        initial_vocab,
    )
    conn.commit()
    conn.close()
