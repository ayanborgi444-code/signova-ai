import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';

const STORAGE_ROOT = path.resolve(process.env.STORAGE_DIR || './storage');
export const UPLOADS_DIR = path.join(STORAGE_ROOT, 'uploads');
export const PROCESSED_DIR = path.join(STORAGE_ROOT, 'processed');
export const MODELS_DIR = path.join(STORAGE_ROOT, 'trained_models');
export const SAMPLES_DIR = path.join(STORAGE_ROOT, 'gesture_samples');
export const DB_PATH = path.join(STORAGE_ROOT, 'signova.db');

for (const dir of [STORAGE_ROOT, UPLOADS_DIR, PROCESSED_DIR, MODELS_DIR, SAMPLES_DIR]) {
  fs.mkdirSync(dir, { recursive: true });
}

export const db = new DatabaseSync(DB_PATH);

db.exec(`
  PRAGMA journal_mode = WAL;
  PRAGMA foreign_keys = ON;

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

  CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS cloud_sync_map (
    entity_type TEXT NOT NULL,
    cloud_id TEXT NOT NULL,
    local_key TEXT NOT NULL,
    PRIMARY KEY (entity_type, cloud_id)
  );

  CREATE INDEX IF NOT EXISTS idx_samples_gesture ON samples(gesture_name);
  CREATE INDEX IF NOT EXISTS idx_samples_dataset ON samples(dataset_id);
`);

const INITIAL_VOCABULARY: Array<{ name: string; category: string; description: string; is_dynamic: number }> = [
  // FRUITS
  { name: 'Apple', category: 'Fruits', description: 'ISL sign for Apple (fruit)', is_dynamic: 0 },
  { name: 'Banana', category: 'Fruits', description: 'ISL sign for Banana (fruit)', is_dynamic: 1 },
  { name: 'Mango', category: 'Fruits', description: 'ISL sign for Mango (fruit)', is_dynamic: 0 },
  // VEGETABLES
  { name: 'Tomato', category: 'Vegetables', description: 'ISL sign for Tomato (vegetable)', is_dynamic: 0 },
  { name: 'Onion', category: 'Vegetables', description: 'ISL sign for Onion (vegetable)', is_dynamic: 0 },
  { name: 'Cauliflower', category: 'Vegetables', description: 'ISL sign for Cauliflower (vegetable)', is_dynamic: 0 },
  // COMMON WORDS
  { name: 'Hello', category: 'Common Words', description: 'Greeting gesture in ISL', is_dynamic: 1 },
  { name: 'Thank You', category: 'Common Words', description: 'Gratitude gesture in ISL', is_dynamic: 1 },
  { name: 'Goodbye', category: 'Common Words', description: 'Farewell gesture in ISL', is_dynamic: 1 },
  { name: 'Yes', category: 'Common Words', description: 'Affirmation gesture in ISL', is_dynamic: 0 },
  { name: 'No', category: 'Common Words', description: 'Negation gesture in ISL', is_dynamic: 0 },
  { name: 'Please', category: 'Common Words', description: 'Polite request gesture in ISL', is_dynamic: 1 },
  { name: 'Sorry', category: 'Common Words', description: 'Apology gesture in ISL', is_dynamic: 1 },
  { name: 'Help', category: 'Common Words', description: 'Assistance request gesture in ISL', is_dynamic: 1 },
  // MARKET CONVERSATION
  { name: 'I Want', category: 'Market Conversation', description: 'Expressing item request at market', is_dynamic: 1 },
  { name: 'How Much', category: 'Market Conversation', description: 'Asking price in market conversation', is_dynamic: 1 },
  { name: 'One Kilogram', category: 'Market Conversation', description: 'Specifying 1 kg quantity in market', is_dynamic: 0 },
  { name: 'Anything Else', category: 'Market Conversation', description: 'Shopkeeper follow-up question in ISL', is_dynamic: 1 },
];

const insertGestureStmt = db.prepare(`
  INSERT OR IGNORE INTO gestures (name, category, description, is_dynamic)
  VALUES (?, ?, ?, ?)
`);

for (const g of INITIAL_VOCABULARY) {
  insertGestureStmt.run(g.name, g.category, g.description, g.is_dynamic);
}

const DEFAULT_SETTINGS: Record<string, string> = {
  confidence_threshold: '0.65',
  smoothing_window: '5',
  temporal_consistency: '3',
  sequence_length: '24',
  speech_enabled: 'true',
  speech_rate: '1.0',
  camera_facing: 'user',
  backend_mode: 'integrated',
};

const insertSettingStmt = db.prepare(`
  INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)
`);
for (const [k, v] of Object.entries(DEFAULT_SETTINGS)) {
  insertSettingStmt.run(k, v);
}

export function safeResolveInside(baseDir: string, targetSubPath: string): string {
  const normalizedBase = path.resolve(baseDir);
  const resolved = path.resolve(normalizedBase, targetSubPath);
  if (resolved !== normalizedBase && !resolved.startsWith(normalizedBase + path.sep)) {
    throw new Error('Access denied: path escapes storage boundary');
  }
  return resolved;
}
