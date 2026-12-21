import 'dotenv/config';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import express from 'express';
import multer from 'multer';
import { GoogleGenAI } from '@google/genai';
import { WebSocketServer, WebSocket } from 'ws';
import {
  MODELS_DIR,
  PROCESSED_DIR,
  SAMPLES_DIR,
  UPLOADS_DIR,
  db,
  safeResolveInside,
} from './server/db.ts';
import {
  applyCsvAnnotationLabels,
  ingestLandmarkCsv,
  inspectDirectoryStructure,
  unpackArchiveToDatasetDir,
} from './server/dataset.ts';
import {
  type HfDownloadProgress,
  downloadHuggingFaceSubset,
  listHuggingFaceClasses,
  validateHuggingFaceRepoId,
} from './server/huggingface.ts';
import {
  type AnySerializedModel,
  type ManualSamplePrototype,
  type TrainingSampleItem,
  evaluateClassifier,
  extractMLFeatureVector,
  extractSequenceVectors,
  extractSummaryVector,
  loadModelArtifact,
  matchCollectedPrototypes,
  predictWithArtifact,
  prepareManualPrototypes,
  runStratifiedKFoldCV,
  saveModelArtifact,
  splitDatasetNoLeakage,
  trainEnsembleVoting,
  trainKNN,
  trainRandomForest,
  trainSVM,
  trainSequenceModel,
} from './server/ml.ts';
import type { EpochMetric, HandDetection, SampleFeaturePayload } from './server/types.ts';
import {
  MAX_SAMPLE_ENCODED_LEN,
  decodeFramesBinaryGzip,
  decodeObjectGzipBase64,
  encodeFramesBinaryGzip,
  encodeObjectGzipBase64,
  splitIntoChunks,
} from './server/syncEncoding.ts';

const PORT = Number(process.env.PORT || 3000);
const isProduction = process.env.NODE_ENV === 'production';

// Server-side Gemini clients (text + v1beta speech/audio)
function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured in server secrets.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

function getAudioGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured in server secrets.');
  }
  return new GoogleGenAI({
    apiKey,
    apiVersion: 'v1beta',
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

const ai = process.env.GEMINI_API_KEY
  ? new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    })
  : null;

const audioAi = process.env.GEMINI_API_KEY
  ? new GoogleGenAI({
      apiKey: process.env.GEMINI_API_KEY,
      apiVersion: 'v1beta',
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    })
  : null;

type VoiceLangCode = 'en-IN' | 'hi-IN' | 'kn-IN';
const ttsCache = new Map<string, { audioBase64: string; mimeType: string }>();
const formatCache = new Map<string, Record<string, string>>();

const app = express();
app.use(express.json({ limit: '25mb' }));

// Ensure uploads go safely inside UPLOADS_DIR
const upload = multer({
  dest: UPLOADS_DIR,
  limits: { fileSize: 512 * 1024 * 1024 }, // 512 MB max per upload
});

// Active trained model cache loaded from disk
let activeModelArtifact: AnySerializedModel | null = null;
let activeModelVersion: string | null = null;
let activeModelCreatedAt: string | null = null;

// Cached manual webcam sample prototypes for immediate live recognition
let manualPrototypesCache: ManualSamplePrototype[] = [];
let hasDynamicSamplesCache = false;

function refreshManualPrototypesCache() {
  const manualRows = db
    .prepare(
      `SELECT id, gesture_name, feature_json, created_at
       FROM samples
       WHERE is_valid = 1 AND source_type IN ('webcam_static', 'webcam_sequence')
       ORDER BY id DESC`
    )
    .all() as Array<{ id: number; gesture_name: string; feature_json: string; created_at: string }>;

  const parsed = manualRows.map((r) => {
    const payload = JSON.parse(r.feature_json) as SampleFeaturePayload;
    return {
      id: r.id,
      gesture_name: r.gesture_name,
      frames: payload.frames || [],
      created_at: r.created_at,
    };
  });

  manualPrototypesCache = prepareManualPrototypes(parsed);
  hasDynamicSamplesCache = Boolean(
    db.prepare('SELECT 1 FROM samples WHERE is_valid = 1 AND frame_count > 1 LIMIT 1').get()
  );
}

function getManualClassesList(): string[] {
  const seen = new Map<string, string>();
  for (const p of manualPrototypesCache) {
    const k = p.label.toLowerCase();
    if (!seen.has(k)) seen.set(k, p.label);
  }
  return Array.from(seen.values());
}

function refreshActiveModelFromDisk() {
  const row = db
    .prepare('SELECT version, artifact_path, created_at FROM models WHERE is_active = 1 ORDER BY id DESC LIMIT 1')
    .get() as { version: string; artifact_path: string; created_at: string } | undefined;
  if (row) {
    const loaded = loadModelArtifact(row.artifact_path);
    if (loaded) {
      activeModelArtifact = loaded;
      activeModelVersion = row.version;
      activeModelCreatedAt = row.created_at;
      return;
    }
  }
  activeModelArtifact = null;
  activeModelVersion = null;
  activeModelCreatedAt = null;
}

refreshActiveModelFromDisk();
refreshManualPrototypesCache();

// WebSocket clients
const trainingClients = new Set<WebSocket>();

function broadcastTrainingEvent(payload: unknown) {
  const msg = JSON.stringify(payload);
  for (const ws of trainingClients) {
    if (ws.readyState === WebSocket.OPEN) {
      ws.send(msg);
    }
  }
}

// Training coordinator state
let currentTrainingState: {
  runId: number | null;
  status: 'idle' | 'running' | 'completed' | 'stopped' | 'failed';
  algorithm: string;
  progress: number;
  stage: string;
  logs: string[];
  error: string | null;
  stopRequested: boolean;
} = {
  runId: null,
  status: 'idle',
  algorithm: 'random_forest',
  progress: 0,
  stage: 'Idle',
  logs: [],
  error: null,
  stopRequested: false,
};

function appendTrainingLog(line: string) {
  const stamped = `[${new Date().toLocaleTimeString('en-US', { hour12: false })}] ${line}`;
  currentTrainingState.logs.push(stamped);
  if (currentTrainingState.logs.length > 200) {
    currentTrainingState.logs.shift();
  }
  if (currentTrainingState.runId !== null) {
    db.prepare('UPDATE training_runs SET logs_json = ?, progress = ?, current_stage = ? WHERE id = ?').run(
      JSON.stringify(currentTrainingState.logs),
      currentTrainingState.progress,
      currentTrainingState.stage,
      currentTrainingState.runId
    );
  }
  broadcastTrainingEvent({
    type: 'training_update',
    state: {
      runId: currentTrainingState.runId,
      status: currentTrainingState.status,
      algorithm: currentTrainingState.algorithm,
      progress: currentTrainingState.progress,
      stage: currentTrainingState.stage,
      latestLog: stamped,
      error: currentTrainingState.error,
    },
  });
}

// ============================================================
// HEALTH & OVERVIEW
// ============================================================
app.get('/api/health', (_req, res) => {
  res.json({
    status: 'ok',
    engine: 'SIGNOVA Node/ML Engine',
    sqliteConnected: true,
    modelLoaded: Boolean(activeModelArtifact),
    activeModelVersion,
    timestamp: new Date().toISOString(),
  });
});

app.get('/api/overview', (_req, res) => {
  const activeModel = db
    .prepare('SELECT * FROM models WHERE is_active = 1 ORDER BY id DESC LIMIT 1')
    .get() as Record<string, unknown> | undefined;

  const gestureCount = (
    db.prepare('SELECT COUNT(*) as cnt FROM gestures').get() as { cnt: number }
  ).cnt;

  const sampleStats = db
    .prepare(
      `SELECT
        COUNT(*) as total,
        SUM(CASE WHEN is_valid = 1 THEN 1 ELSE 0 END) as valid_count,
        COUNT(DISTINCT gesture_name) as populated_classes
       FROM samples`
    )
    .get() as { total: number; valid_count: number | null; populated_classes: number };

  const datasetCount = (
    db.prepare('SELECT COUNT(*) as cnt FROM datasets').get() as { cnt: number }
  ).cnt;

  const latestDataset = db
    .prepare('SELECT * FROM datasets ORDER BY id DESC LIMIT 1')
    .get() as Record<string, unknown> | undefined;

  const recentPredictions = db
    .prepare('SELECT * FROM predictions ORDER BY id DESC LIMIT 12')
    .all();

  const trainingHistory = db
    .prepare('SELECT * FROM training_runs ORDER BY id DESC LIMIT 8')
    .all();

  const trainedModels = db
    .prepare(
      'SELECT id, version, algorithm, train_accuracy, val_accuracy, test_accuracy, f1_score, inference_latency_ms, is_active, created_at FROM models ORDER BY id DESC LIMIT 10'
    )
    .all();

  res.json({
    modelStatus: activeModel
      ? {
          trained: true,
          version: activeModel.version,
          algorithm: activeModel.algorithm,
          testAccuracy: activeModel.test_accuracy,
          valAccuracy: activeModel.val_accuracy,
          trainAccuracy: activeModel.train_accuracy,
          f1Score: activeModel.f1_score,
          lastTrainedAt: activeModel.created_at,
          classes: JSON.parse(String(activeModel.classes_json || '[]')),
          inferenceLatencyMs: activeModel.inference_latency_ms,
        }
      : {
          trained: false,
          label: 'Model Not Trained',
        },
    datasetStatus: {
      totalDatasets: datasetCount,
      latestDataset: latestDataset || null,
      totalSamples: sampleStats.total || 0,
      validSamples: sampleStats.valid_count || 0,
      populatedClasses: sampleStats.populated_classes || 0,
    },
    totalRegisteredClasses: gestureCount,
    recentPredictions,
    trainingHistory,
    trainedModels,
  });
});

// ============================================================
// MODEL STATUS & EVALUATION
// ============================================================
app.get('/api/model/status', (_req, res) => {
  const activeModel = db
    .prepare('SELECT * FROM models WHERE is_active = 1 ORDER BY id DESC LIMIT 1')
    .get() as Record<string, unknown> | undefined;

  const manualClasses = getManualClassesList();
  const manualSampleCount = manualPrototypesCache.length;

  if (!activeModel) {
    res.json({
      trained: false,
      status: 'Model Not Trained',
      loadedInMemory: false,
      model: null,
      manualClasses,
      manualSampleCount,
      hasDynamicSamples: hasDynamicSamplesCache,
      canPredict: manualSampleCount > 0,
    });
    return;
  }

  res.json({
    trained: true,
    status: 'Ready',
    loadedInMemory: Boolean(activeModelArtifact),
    manualClasses,
    manualSampleCount,
    hasDynamicSamples: hasDynamicSamplesCache,
    canPredict: Boolean(activeModelArtifact) || manualSampleCount > 0,
    model: {
      id: activeModel.id,
      version: activeModel.version,
      algorithm: activeModel.algorithm,
      classes: JSON.parse(String(activeModel.classes_json || '[]')),
      trainAccuracy: activeModel.train_accuracy,
      valAccuracy: activeModel.val_accuracy,
      testAccuracy: activeModel.test_accuracy,
      precision: activeModel.precision_score,
      recall: activeModel.recall_score,
      f1Score: activeModel.f1_score,
      inferenceLatencyMs: activeModel.inference_latency_ms,
      createdAt: activeModel.created_at,
    },
  });
});

app.post('/api/model/activate', (req, res) => {
  const { version } = req.body as { version?: string };
  if (!version) {
    res.status(400).json({ error: 'Model version is required' });
    return;
  }
  const target = db.prepare('SELECT * FROM models WHERE version = ?').get(version) as
    | { id: number; artifact_path: string }
    | undefined;
  if (!target) {
    res.status(404).json({ error: 'Model version not found' });
    return;
  }
  db.prepare('UPDATE models SET is_active = 0').run();
  db.prepare('UPDATE models SET is_active = 1 WHERE id = ?').run(target.id);
  refreshActiveModelFromDisk();
  res.json({ ok: true, activeModelVersion });
});

app.post('/api/model/evaluate', (_req, res) => {
  if (!activeModelArtifact || !activeModelVersion) {
    res.status(400).json({ error: 'No trained model is currently active to evaluate.' });
    return;
  }

  const classes = activeModelArtifact.classes;
  const classToIdx = new Map(classes.map((c, i) => [c, i]));
  const rows = db
    .prepare('SELECT id, gesture_name, group_id, feature_json FROM samples WHERE is_valid = 1')
    .all() as Array<{ id: number; gesture_name: string; group_id: string; feature_json: string }>;

  const items: TrainingSampleItem[] = [];
  for (const r of rows) {
    if (!classToIdx.has(r.gesture_name)) continue;
    const payload = JSON.parse(r.feature_json) as SampleFeaturePayload;
    items.push({
      id: r.id,
      label: r.gesture_name,
      groupId: r.group_id,
      summaryVec: extractSummaryVector(payload.frames),
      mlVec: extractMLFeatureVector(payload.frames),
      seqVecs: extractSequenceVectors(payload.frames, 16),
    });
  }

  if (items.length < 4) {
    res.status(400).json({ error: 'Not enough valid samples in database to re-evaluate.' });
    return;
  }

  const split = splitDatasetNoLeakage(items, 0.15, 0.2, 42);
  const metrics = evaluateClassifier(activeModelArtifact, split, classToIdx);

  db.prepare(
    `UPDATE models SET
      train_accuracy = ?, val_accuracy = ?, test_accuracy = ?,
      precision_score = ?, recall_score = ?, f1_score = ?,
      confusion_matrix_json = ?, per_class_metrics_json = ?,
      inference_latency_ms = ?, sample_counts_json = ?
     WHERE version = ?`
  ).run(
    metrics.trainAccuracy,
    metrics.valAccuracy,
    metrics.testAccuracy,
    metrics.precision,
    metrics.recall,
    metrics.f1Score,
    JSON.stringify(metrics.confusionMatrix),
    JSON.stringify(metrics.perClass),
    metrics.inferenceLatencyMs,
    JSON.stringify(metrics.splitCounts),
    activeModelVersion
  );

  res.json({ ok: true, version: activeModelVersion, metrics });
});

// ============================================================
// GESTURE LIBRARY & SAMPLE COLLECTION
// ============================================================
app.get('/api/gesture/library', (_req, res) => {
  const gestures = db.prepare('SELECT * FROM gestures ORDER BY category, name').all() as Array<{
    id: number;
    name: string;
    category: string;
    description: string;
    is_dynamic: number;
    created_at: string;
  }>;

  const sampleCounts = db
    .prepare(
      `SELECT gesture_name,
        COUNT(*) as total_samples,
        SUM(CASE WHEN is_valid = 1 THEN 1 ELSE 0 END) as valid_samples,
        SUM(CASE WHEN is_valid = 1 AND source_type IN ('webcam_static', 'webcam_sequence') THEN 1 ELSE 0 END) as manual_samples,
        MAX(thumbnail_path) as preview_image
       FROM samples
       GROUP BY gesture_name`
    )
    .all() as Array<{
    gesture_name: string;
    total_samples: number;
    valid_samples: number;
    manual_samples: number;
    preview_image: string | null;
  }>;

  const countMap = new Map(sampleCounts.map((s) => [s.gesture_name.toLowerCase(), s]));
  const activeClasses = new Set((activeModelArtifact?.classes || []).map((c) => c.toLowerCase()));

  const enriched = gestures.map((g) => {
    const stats = countMap.get(g.name.toLowerCase());
    const sampleCount = stats?.valid_samples ?? 0;
    const manualCount = stats?.manual_samples ?? 0;
    const isTrained = activeClasses.has(g.name.toLowerCase());
    return {
      ...g,
      sample_count: stats?.total_samples ?? 0,
      valid_sample_count: sampleCount,
      training_status: isTrained ? 'trained' : sampleCount > 0 ? 'ready_to_train' : 'no_samples',
      recognition_available: (isTrained && Boolean(activeModelArtifact)) || manualCount > 0,
      recognition_mode: isTrained && Boolean(activeModelArtifact) ? 'trained_model' : manualCount > 0 ? 'sample_match' : 'none',
      preview_image: stats?.preview_image ? `/api/sample-thumbnail/${path.basename(stats.preview_image)}` : null,
    };
  });

  res.json({ gestures: enriched });
});

app.post('/api/gesture/add', (req, res) => {
  const { name, category, description, isDynamic } = req.body as {
    name?: string;
    category?: string;
    description?: string;
    isDynamic?: boolean;
  };

  const cleanName = (name || '').trim();
  if (!cleanName || cleanName.length > 64) {
    res.status(400).json({ error: 'Gesture name is required (max 64 chars).' });
    return;
  }

  const cleanCategory = (category || 'Custom').trim() || 'Custom';
  try {
    const info = db
      .prepare('INSERT INTO gestures (name, category, description, is_dynamic) VALUES (?, ?, ?, ?)')
      .run(cleanName, cleanCategory, (description || '').trim(), isDynamic ? 1 : 0);
    const created = db.prepare('SELECT * FROM gestures WHERE id = ?').get(info.lastInsertRowid);
    res.json({ ok: true, gesture: created });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Failed to create gesture';
    if (msg.includes('UNIQUE')) {
      res.status(409).json({ error: `Gesture "${cleanName}" already exists in the library.` });
      return;
    }
    res.status(500).json({ error: msg });
  }
});

async function tryAutoSyncManualModel(): Promise<{
  autoTrained: boolean;
  activeModelVersion: string | null;
  trainedClasses: string[];
}> {
  if (currentTrainingState.status === 'running') {
    return {
      autoTrained: false,
      activeModelVersion,
      trainedClasses: activeModelArtifact?.classes ?? [],
    };
  }

  const allValid = db
    .prepare('SELECT id, gesture_name, group_id, feature_json FROM samples WHERE is_valid = 1')
    .all() as Array<{ id: number; gesture_name: string; group_id: string; feature_json: string }>;

  const counts = new Map<string, number>();
  for (const r of allValid) {
    counts.set(r.gesture_name, (counts.get(r.gesture_name) || 0) + 1);
  }

  const eligibleClasses = Array.from(counts.entries())
    .filter(([, cnt]) => cnt >= 3)
    .map(([name]) => name)
    .sort();

  const eligibleSet = new Set(eligibleClasses);
  const eligibleRows = allValid.filter((r) => eligibleSet.has(r.gesture_name));

  // Fast auto-train whenever 2+ classes have 3+ samples and sample count is small/interactive
  if (eligibleClasses.length < 2 || eligibleRows.length > 400) {
    return {
      autoTrained: false,
      activeModelVersion,
      trainedClasses: activeModelArtifact?.classes ?? [],
    };
  }

  const activeAlgo = activeModelArtifact?.algorithm;
  const algo: 'random_forest' | 'svm' | 'knn' | 'ensemble_voting' =
    activeAlgo === 'svm' || activeAlgo === 'knn' || activeAlgo === 'random_forest' || activeAlgo === 'ensemble_voting'
      ? activeAlgo
      : 'ensemble_voting';

  const classToIdx = new Map(eligibleClasses.map((c, idx) => [c, idx]));
  const items: TrainingSampleItem[] = eligibleRows.map((r) => {
    const payload = JSON.parse(r.feature_json) as SampleFeaturePayload;
    return {
      id: r.id,
      label: r.gesture_name,
      groupId: r.group_id,
      summaryVec: extractSummaryVector(payload.frames),
      mlVec: extractMLFeatureVector(payload.frames),
      seqVecs: extractSequenceVectors(payload.frames, 16),
    };
  });

  const split = splitDatasetNoLeakage(items, 0.15, 0.15, 42);
  if (split.train.length < 2) {
    return {
      autoTrained: false,
      activeModelVersion,
      trainedClasses: activeModelArtifact?.classes ?? [],
    };
  }

  const xTrain = split.train.map((s) => s.mlVec || s.summaryVec);
  const yTrain = split.train.map((s) => classToIdx.get(s.label)!);
  const xVal = split.val.map((s) => s.mlVec || s.summaryVec);
  const yVal = split.val.map((s) => classToIdx.get(s.label)!);

  let artifact: AnySerializedModel;
  let epochHistory: EpochMetric[] = [];
  if (algo === 'svm') {
    const resSvm = await trainSVM(xTrain, yTrain, xVal, yVal, eligibleClasses, { epochs: 35, cParam: 1.0 });
    artifact = resSvm.model;
    epochHistory = resSvm.history;
  } else if (algo === 'knn') {
    artifact = await trainKNN(xTrain, yTrain, eligibleClasses, { k: 5 });
  } else if (algo === 'random_forest') {
    artifact = await trainRandomForest(xTrain, yTrain, eligibleClasses, { nEstimators: 60, maxDepth: 14 });
  } else {
    const resEns = await trainEnsembleVoting(xTrain, yTrain, xVal, yVal, eligibleClasses, {
      nEstimators: 40,
      maxDepth: 12,
      epochs: 28,
    });
    artifact = resEns.model;
    epochHistory = resEns.history;
  }

  const cvSummary = await runStratifiedKFoldCV([...split.train, ...split.val], eligibleClasses, classToIdx, algo, 3);
  const metrics = evaluateClassifier(artifact, split, classToIdx, epochHistory, cvSummary);
  const countModels = (db.prepare('SELECT COUNT(*) as cnt FROM models').get() as { cnt: number }).cnt;
  const version = `v${countModels + 1}.0-${algo}`;
  const artifactPath = saveModelArtifact(MODELS_DIR, version, artifact);

  db.prepare('UPDATE models SET is_active = 0').run();
  const modelInfo = db
    .prepare(
      `INSERT INTO models (
        version, algorithm, dataset_id, classes_json,
        train_accuracy, val_accuracy, test_accuracy,
        precision_score, recall_score, f1_score,
        confusion_matrix_json, per_class_metrics_json, epoch_history_json,
        inference_latency_ms, sample_counts_json, artifact_path, is_active
      ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)`
    )
    .run(
      version,
      algo,
      JSON.stringify(eligibleClasses),
      metrics.trainAccuracy,
      metrics.valAccuracy,
      metrics.testAccuracy,
      metrics.precision,
      metrics.recall,
      metrics.f1Score,
      JSON.stringify(metrics.confusionMatrix),
      JSON.stringify(metrics.perClass),
      JSON.stringify(metrics.epochHistory),
      metrics.inferenceLatencyMs,
      JSON.stringify(metrics.splitCounts),
      artifactPath
    );

  const modelId = Number(modelInfo.lastInsertRowid);
  db.prepare(
    `INSERT INTO training_runs (status, algorithm, dataset_id, progress, current_stage, logs_json, config_json, model_id, finished_at)
     VALUES ('completed', ?, NULL, 100, 'Auto-synced after manual sample collection', ?, ?, ?, datetime('now'))`
  ).run(
    algo,
    JSON.stringify([`Auto-trained ${version} across ${eligibleClasses.length} classes (${eligibleRows.length} samples).`]),
    JSON.stringify({ autoSync: true, selectedClasses: eligibleClasses }),
    modelId
  );

  refreshActiveModelFromDisk();
  return {
    autoTrained: true,
    activeModelVersion,
    trainedClasses: eligibleClasses,
  };
}

app.post('/api/gesture/collect', async (req, res) => {
  const { gestureName, category, frames, isDynamic, groupId, thumbnailDataUrl, autoRetrain } = req.body as {
    gestureName?: string;
    category?: string;
    frames?: HandDetection[][];
    isDynamic?: boolean;
    groupId?: string;
    thumbnailDataUrl?: string;
    autoRetrain?: boolean;
  };

  const cleanName = (gestureName || '').trim();
  if (!cleanName) {
    res.status(400).json({ error: 'gestureName is required.' });
    return;
  }
  if (!Array.isArray(frames) || frames.length === 0) {
    res.status(400).json({ error: 'At least one detected hand frame is required.' });
    return;
  }

  const validFrames = frames.filter((f) => Array.isArray(f) && f.length > 0 && f.some((h) => h.landmarks?.length === 21));
  if (validFrames.length === 0) {
    res.status(400).json({ error: 'No valid 21-point hand landmarks found in submitted frames.' });
    return;
  }

  const cleanCategory = (category || 'Custom').trim() || 'Custom';
  db.prepare('INSERT OR IGNORE INTO gestures (name, category, description, is_dynamic) VALUES (?, ?, ?, ?)').run(
    cleanName,
    cleanCategory,
    `Collected ISL gesture: ${cleanName}`,
    isDynamic ? 1 : 0
  );

  let savedThumbPath: string | null = null;
  if (thumbnailDataUrl && thumbnailDataUrl.startsWith('data:image/jpeg;base64,')) {
    const base64 = thumbnailDataUrl.replace(/^data:image\/jpeg;base64,/, '');
    const buf = Buffer.from(base64, 'base64');
    if (buf.length > 0 && buf.length < 2 * 1024 * 1024) {
      const fileName = `sample_${Date.now()}_${Math.random().toString(36).slice(2, 8)}.jpg`;
      const outPath = safeResolveInside(SAMPLES_DIR, fileName);
      fs.writeFileSync(outPath, buf);
      savedThumbPath = fileName;
    }
  }

  const payload: SampleFeaturePayload = {
    frames: validFrames,
    isSequence: validFrames.length > 1,
  };

  const info = db
    .prepare(
      `INSERT INTO samples (dataset_id, gesture_name, category, source_type, group_id, feature_json, frame_count, thumbnail_path, is_valid)
       VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, 1)`
    )
    .run(
      cleanName,
      cleanCategory,
      validFrames.length > 1 ? 'webcam_sequence' : 'webcam_static',
      groupId || `rec_${Date.now()}`,
      JSON.stringify(payload),
      validFrames.length,
      savedThumbPath
    );

  refreshManualPrototypesCache();
  const syncResult = autoRetrain === false ? { autoTrained: false, activeModelVersion, trainedClasses: activeModelArtifact?.classes ?? [] } : await tryAutoSyncManualModel();

  res.json({
    ok: true,
    sampleId: Number(info.lastInsertRowid),
    frameCount: validFrames.length,
    thumbnailUrl: savedThumbPath ? `/api/sample-thumbnail/${savedThumbPath}` : null,
    autoTrained: syncResult.autoTrained,
    activeModelVersion: syncResult.activeModelVersion,
    recognitionMode: syncResult.trainedClasses.some((c) => c.toLowerCase() === cleanName.toLowerCase())
      ? 'trained_model'
      : 'sample_match',
    hasDynamicSamples: hasDynamicSamplesCache,
  });
});

app.get('/api/gesture/samples/:name', (req, res) => {
  const name = req.params.name;
  const rows = db
    .prepare(
      'SELECT id, gesture_name, category, source_type, group_id, frame_count, thumbnail_path, is_valid, created_at FROM samples WHERE gesture_name = ? COLLATE NOCASE ORDER BY id DESC LIMIT 100'
    )
    .all(name) as Array<Record<string, unknown>>;

  res.json({
    samples: rows.map((r) => ({
      ...r,
      thumbnailUrl: r.thumbnail_path ? `/api/sample-thumbnail/${path.basename(String(r.thumbnail_path))}` : null,
    })),
  });
});

app.delete('/api/gesture/sample/:id', (req, res) => {
  const id = Number(req.params.id);
  if (!Number.isInteger(id)) {
    res.status(400).json({ error: 'Invalid sample id' });
    return;
  }
  const existing = db.prepare('SELECT thumbnail_path FROM samples WHERE id = ?').get(id) as
    | { thumbnail_path: string | null }
    | undefined;
  if (!existing) {
    refreshManualPrototypesCache();
    res.json({ ok: true, alreadyDeleted: true });
    return;
  }
  if (existing.thumbnail_path) {
    try {
      const p = safeResolveInside(SAMPLES_DIR, path.basename(existing.thumbnail_path));
      if (fs.existsSync(p)) fs.unlinkSync(p);
    } catch {
      // ignore missing file
    }
  }
  const mapRow = db
    .prepare('SELECT cloud_id FROM cloud_sync_map WHERE entity_type = ? AND local_key = ?')
    .get('sample', String(id)) as { cloud_id: string } | undefined;
  db.prepare('DELETE FROM samples WHERE id = ?').run(id);
  if (mapRow?.cloud_id) {
    db.prepare('DELETE FROM cloud_sync_map WHERE entity_type = ? AND cloud_id = ?').run('sample', mapRow.cloud_id);
  }
  refreshManualPrototypesCache();
  res.json({ ok: true, cloudId: mapRow?.cloud_id || null });
});

app.get('/api/sample-thumbnail/:file', (req, res) => {
  try {
    const file = path.basename(req.params.file);
    const full = safeResolveInside(SAMPLES_DIR, file);
    if (!fs.existsSync(full)) {
      res.status(404).end();
      return;
    }
    res.sendFile(full);
  } catch {
    res.status(403).end();
  }
});

// ============================================================
// DATASET UPLOAD, INSPECTION & PREPROCESSING
// ============================================================
app.post('/api/dataset/upload', upload.array('files', 500), async (req, res) => {
  try {
    const files = (req.files as Express.Multer.File[]) || [];
    if (files.length === 0) {
      res.status(400).json({ error: 'No files uploaded.' });
      return;
    }

    const datasetName =
      (typeof req.body.name === 'string' && req.body.name.trim()) ||
      path.parse(files[0].originalname).name ||
      `dataset_${Date.now()}`;
    const slug = `ds_${Date.now()}_${datasetName.replace(/[^a-zA-Z0-9_-]/g, '_')}`;

    let rootPath = '';
    let sourceFormat = 'files';

    if (
      files.length === 1 &&
      (/\.(zip|tar|tgz|gz)$/i.test(files[0].originalname))
    ) {
      const extMatch = files[0].originalname.match(/\.(tar\.gz|zip|tar|tgz)$/i);
      const safeUploadPath = files[0].path + (extMatch ? extMatch[0].toLowerCase() : '');
      fs.renameSync(files[0].path, safeUploadPath);
      const unpacked = await unpackArchiveToDatasetDir(safeUploadPath, slug);
      rootPath = unpacked.extractDir;
      sourceFormat = unpacked.sourceFormat;
    } else {
      rootPath = safeResolveInside(PROCESSED_DIR, slug);
      fs.mkdirSync(rootPath, { recursive: true });
      const pathsMeta = typeof req.body.relativePaths === 'string' ? JSON.parse(req.body.relativePaths) : null;
      files.forEach((f, idx) => {
        const relRaw = Array.isArray(pathsMeta) && typeof pathsMeta[idx] === 'string' ? pathsMeta[idx] : f.originalname;
        const cleanRel = relRaw.replace(/\\/g, '/').replace(/^\/+/, '').replace(/\.\./g, '');
        const dest = safeResolveInside(rootPath, cleanRel || f.originalname);
        fs.mkdirSync(path.dirname(dest), { recursive: true });
        fs.renameSync(f.path, dest);
      });
      if (files.every((f) => f.originalname.toLowerCase().endsWith('.csv'))) {
        sourceFormat = 'csv';
      }
    }

    const inspection = inspectDirectoryStructure(rootPath);
    const info = db
      .prepare(
        `INSERT INTO datasets (name, source_format, root_path, total_files, class_count, sample_count, structure_json, status)
         VALUES (?, ?, ?, ?, ?, 0, ?, ?)`
      )
      .run(
        datasetName,
        sourceFormat,
        rootPath,
        inspection.totalFiles,
        Object.keys(inspection.classes).length,
        JSON.stringify(inspection),
        inspection.detectedStructure === 'csv_landmarks' ? 'ready_for_csv_ingest' : 'inspected'
      );

    const datasetId = Number(info.lastInsertRowid);

    // If pure landmark CSV, ingest immediately!
    let csvIngestResult: { imported: number; skipped: number; classesFound: string[] } | null = null;
    if (inspection.detectedStructure === 'csv_landmarks') {
      const csvItem = inspection.sampleMediaItems.find((m) => m.mediaType === 'csv');
      if (csvItem) {
        csvIngestResult = ingestLandmarkCsv(csvItem.absolutePath, datasetId);
        db.prepare('UPDATE datasets SET sample_count = ?, class_count = ?, status = ? WHERE id = ?').run(
          csvIngestResult.imported,
          csvIngestResult.classesFound.length,
          'preprocessed',
          datasetId
        );
      }
    }

    const dataset = db.prepare('SELECT * FROM datasets WHERE id = ?').get(datasetId);
    res.json({ ok: true, dataset, inspection, csvIngestResult });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Dataset upload failed';
    res.status(400).json({ error: message });
  }
});

let hfImportState: HfDownloadProgress = {
  active: false,
  repoId: '',
  completedFiles: 0,
  totalFiles: 0,
  currentClass: '',
  error: null,
};

app.get('/api/dataset/huggingface/classes', async (req, res) => {
  try {
    const repoId = String(req.query.repoId || 'Angirekula/isl-isolated-40words');
    const classes = await listHuggingFaceClasses(repoId);
    res.json({ ok: true, repoId: validateHuggingFaceRepoId(repoId), classes });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to list Hugging Face classes' });
  }
});

app.get('/api/dataset/huggingface/status', (_req, res) => {
  res.json(hfImportState);
});

app.post('/api/dataset/huggingface/import', async (req, res) => {
  if (hfImportState.active) {
    res.status(409).json({ error: 'A Hugging Face dataset download is already in progress.' });
    return;
  }

  const {
    repoId = 'Angirekula/isl-isolated-40words',
    classes = [],
    maxPerClass = 6,
    name,
  } = req.body as {
    repoId?: string;
    classes?: string[];
    maxPerClass?: number;
    name?: string;
  };

  try {
    const cleanRepo = validateHuggingFaceRepoId(repoId);
    hfImportState = {
      active: true,
      repoId: cleanRepo,
      completedFiles: 0,
      totalFiles: 0,
      currentClass: 'Querying repository...',
      error: null,
    };

    const result = await downloadHuggingFaceSubset(
      cleanRepo,
      Array.isArray(classes) ? classes : [],
      Math.max(1, Math.min(50, Number(maxPerClass) || 6)),
      (p) => {
        hfImportState = p;
      }
    );

    const inspection = inspectDirectoryStructure(result.extractDir);
    const dsName = (name || `${cleanRepo} (${Object.keys(inspection.classes).length} words)`).trim();
    const info = db
      .prepare(
        `INSERT INTO datasets (name, source_format, root_path, total_files, class_count, sample_count, structure_json, status)
         VALUES (?, 'huggingface', ?, ?, ?, 0, ?, 'inspected')`
      )
      .run(dsName, result.extractDir, inspection.totalFiles, Object.keys(inspection.classes).length, JSON.stringify(inspection));

    const dataset = db.prepare('SELECT * FROM datasets WHERE id = ?').get(Number(info.lastInsertRowid));
    hfImportState = { ...hfImportState, active: false, currentClass: 'Completed' };

    res.json({
      ok: true,
      dataset,
      inspection,
      downloadedVideos: result.downloadedVideos,
      downloadedJsons: result.downloadedJsons,
    });
  } catch (err) {
    const message = err instanceof Error ? err.message : 'Hugging Face import failed';
    hfImportState = { ...hfImportState, active: false, error: message };
    res.status(400).json({ error: message });
  }
});

app.post('/api/dataset/inspect-local', (req, res) => {
  const { folderPath, name } = req.body as { folderPath?: string; name?: string };
  if (!folderPath || typeof folderPath !== 'string') {
    res.status(400).json({ error: 'Local folder path is required.' });
    return;
  }

  const resolved = path.resolve(folderPath.trim());
  if (!fs.existsSync(resolved) || !fs.statSync(resolved).isDirectory()) {
    res.status(404).json({
      error: `Folder not found on backend host: ${resolved}. If using cloud preview, upload a ZIP/TAR archive or folder via drag-and-drop.`,
    });
    return;
  }

  const inspection = inspectDirectoryStructure(resolved);
  const dsName = (name || path.basename(resolved) || 'Local ISL Dataset').trim();

  const info = db
    .prepare(
      `INSERT INTO datasets (name, source_format, root_path, total_files, class_count, sample_count, structure_json, status)
       VALUES (?, 'local_folder', ?, ?, ?, 0, ?, 'inspected')`
    )
    .run(dsName, resolved, inspection.totalFiles, Object.keys(inspection.classes).length, JSON.stringify(inspection));

  const dataset = db.prepare('SELECT * FROM datasets WHERE id = ?').get(Number(info.lastInsertRowid));
  res.json({ ok: true, dataset, inspection });
});

app.get('/api/dataset/list', (_req, res) => {
  const datasets = db.prepare('SELECT * FROM datasets ORDER BY id DESC').all() as Array<Record<string, unknown>>;
  const counts = db
    .prepare('SELECT dataset_id, COUNT(*) as cnt FROM samples WHERE is_valid = 1 AND dataset_id IS NOT NULL GROUP BY dataset_id')
    .all() as Array<{ dataset_id: number; cnt: number }>;
  const countMap = new Map(counts.map((c) => [c.dataset_id, c.cnt]));

  res.json({
    datasets: datasets.map((d) => ({
      ...d,
      sample_count: countMap.get(Number(d.id)) ?? Number(d.sample_count || 0),
    })),
  });
});

app.get('/api/dataset/inspect', (req, res) => {
  const idParam = req.query.datasetId ? Number(req.query.datasetId) : null;
  const ds = idParam
    ? (db.prepare('SELECT * FROM datasets WHERE id = ?').get(idParam) as Record<string, unknown> | undefined)
    : (db.prepare('SELECT * FROM datasets ORDER BY id DESC LIMIT 1').get() as Record<string, unknown> | undefined);

  if (!ds) {
    res.json({ dataset: null, inspection: null });
    return;
  }
  const inspection = JSON.parse(String(ds.structure_json || '{}'));
  res.json({ dataset: ds, inspection });
});

app.get('/api/dataset/classes', (_req, res) => {
  const rows = db
    .prepare(
      `SELECT gesture_name as name,
        MAX(category) as category,
        COUNT(*) as total_samples,
        SUM(CASE WHEN is_valid = 1 THEN 1 ELSE 0 END) as valid_samples,
        SUM(CASE WHEN frame_count > 1 THEN 1 ELSE 0 END) as dynamic_samples
       FROM samples
       GROUP BY gesture_name
       ORDER BY valid_samples DESC, gesture_name ASC`
    )
    .all();
  res.json({ classes: rows });
});

app.post('/api/dataset/configure-labels', (req, res) => {
  const { datasetId, labelColumn, fileColumn, defaultLabel } = req.body as {
    datasetId?: number;
    labelColumn?: string;
    fileColumn?: string;
    defaultLabel?: string;
  };

  if (!datasetId) {
    res.status(400).json({ error: 'datasetId is required' });
    return;
  }

  const ds = db.prepare('SELECT * FROM datasets WHERE id = ?').get(datasetId) as
    | { id: number; root_path: string; structure_json: string }
    | undefined;
  if (!ds) {
    res.status(404).json({ error: 'Dataset not found' });
    return;
  }

  const inspection = inspectDirectoryStructure(ds.root_path);
  let updatedItems = inspection.sampleMediaItems;

  if (inspection.csvFiles > 0 && labelColumn) {
    const csvItem = updatedItems.find((m) => m.mediaType === 'csv');
    if (csvItem) {
      if (inspection.detectedStructure === 'csv_landmarks') {
        const csvRes = ingestLandmarkCsv(csvItem.absolutePath, datasetId, labelColumn);
        db.prepare('UPDATE datasets SET sample_count = ?, class_count = ?, status = ? WHERE id = ?').run(
          csvRes.imported,
          csvRes.classesFound.length,
          'preprocessed',
          datasetId
        );
        res.json({ ok: true, csvIngestResult: csvRes });
        return;
      }
      updatedItems = applyCsvAnnotationLabels(csvItem.absolutePath, updatedItems, labelColumn, fileColumn || 'filename');
    }
  } else if (defaultLabel) {
    updatedItems = updatedItems.map((m) => (m.mediaType !== 'csv' && !m.inferredLabel ? { ...m, inferredLabel: defaultLabel.trim() } : m));
  }

  const classes: Record<string, number> = {};
  for (const m of updatedItems) {
    if (m.inferredLabel && m.mediaType !== 'csv') {
      classes[m.inferredLabel] = (classes[m.inferredLabel] || 0) + 1;
    }
  }

  const newInspection = {
    ...inspection,
    classes,
    needsLabelConfiguration: Object.keys(classes).length === 0,
    sampleMediaItems: updatedItems,
  };

  db.prepare('UPDATE datasets SET structure_json = ?, label_mapping_json = ?, class_count = ? WHERE id = ?').run(
    JSON.stringify(newInspection),
    JSON.stringify({ labelColumn, fileColumn, defaultLabel }),
    Object.keys(classes).length,
    datasetId
  );

  res.json({ ok: true, inspection: newInspection });
});

app.get('/api/dataset/media', (req, res) => {
  const datasetId = Number(req.query.datasetId);
  const relPath = String(req.query.path || '');
  if (!datasetId || !relPath) {
    res.status(400).json({ error: 'datasetId and path are required' });
    return;
  }
  const ds = db.prepare('SELECT root_path, structure_json FROM datasets WHERE id = ?').get(datasetId) as
    | { root_path: string; structure_json: string }
    | undefined;
  if (!ds) {
    res.status(404).end();
    return;
  }

  const inspection = JSON.parse(ds.structure_json || '{}') as {
    sampleMediaItems?: Array<{ relativePath: string; absolutePath: string }>;
  };
  const match = inspection.sampleMediaItems?.find((m) => m.relativePath === relPath);
  if (!match) {
    res.status(404).end();
    return;
  }

  try {
    const resolvedRoot = path.resolve(ds.root_path);
    const resolvedFile = path.resolve(match.absolutePath);
    if (resolvedFile !== resolvedRoot && !resolvedFile.startsWith(resolvedRoot + path.sep)) {
      res.status(403).end();
      return;
    }
    if (!fs.existsSync(resolvedFile)) {
      res.status(404).end();
      return;
    }
    res.sendFile(resolvedFile);
  } catch {
    res.status(403).end();
  }
});

app.post('/api/dataset/ingest-samples', (req, res) => {
  const { datasetId, samples } = req.body as {
    datasetId?: number;
    samples?: Array<{
      gestureName: string;
      sourceType: 'uploaded_image' | 'uploaded_video';
      groupId: string;
      frames: HandDetection[][];
      isValid: boolean;
    }>;
  };

  if (!datasetId || !Array.isArray(samples)) {
    res.status(400).json({ error: 'datasetId and samples array are required.' });
    return;
  }

  const insertGesture = db.prepare(`
    INSERT OR IGNORE INTO gestures (name, category, description, is_dynamic)
    VALUES (?, 'Imported Dataset', 'Imported from ISL dataset', ?)
  `);
  const insertSample = db.prepare(`
    INSERT INTO samples (dataset_id, gesture_name, category, source_type, group_id, feature_json, frame_count, is_valid)
    VALUES (?, ?, 'Imported Dataset', ?, ?, ?, ?, ?)
  `);

  let validInserted = 0;
  let invalidRecorded = 0;

  for (const s of samples) {
    const label = (s.gestureName || '').trim();
    if (!label) continue;
    const isDynamic = s.frames.length > 1 ? 1 : 0;
    insertGesture.run(label, isDynamic);
    insertSample.run(
      datasetId,
      label,
      s.sourceType,
      s.groupId,
      JSON.stringify({ frames: s.frames, isSequence: s.frames.length > 1 }),
      Math.max(1, s.frames.length),
      s.isValid ? 1 : 0
    );
    if (s.isValid) validInserted++;
    else invalidRecorded++;
  }

  const countRow = db
    .prepare('SELECT COUNT(*) as cnt, COUNT(DISTINCT gesture_name) as cls FROM samples WHERE dataset_id = ? AND is_valid = 1')
    .get(datasetId) as { cnt: number; cls: number };

  db.prepare('UPDATE datasets SET sample_count = ?, class_count = ?, status = ? WHERE id = ?').run(
    countRow.cnt,
    countRow.cls,
    'preprocessed',
    datasetId
  );

  refreshManualPrototypesCache();
  res.json({ ok: true, validInserted, invalidRecorded, totalValidForDataset: countRow.cnt });
});

app.post('/api/dataset/remove-invalid', (_req, res) => {
  const result = db.prepare('DELETE FROM samples WHERE is_valid = 0').run();
  refreshManualPrototypesCache();
  res.json({ ok: true, removedCount: Number(result.changes || 0) });
});

app.get('/api/dataset/export', (req, res) => {
  const format = String(req.query.format || 'json').toLowerCase();
  const rows = db
    .prepare('SELECT id, gesture_name, category, source_type, group_id, frame_count, feature_json, created_at FROM samples WHERE is_valid = 1')
    .all() as Array<{
    id: number;
    gesture_name: string;
    category: string;
    source_type: string;
    group_id: string;
    frame_count: number;
    feature_json: string;
    created_at: string;
  }>;

  if (format === 'csv') {
    const header = ['id', 'label', 'category', 'source_type', 'group_id', 'frame_count'];
    for (let i = 0; i < 21; i++) header.push(`x${i}`, `y${i}`, `z${i}`);
    const lines = [header.join(',')];

    for (const r of rows) {
      const payload = JSON.parse(r.feature_json) as SampleFeaturePayload;
      const firstHand = payload.frames?.[0]?.[0];
      if (!firstHand) continue;
      const cols: (string | number)[] = [
        r.id,
        `"${r.gesture_name.replace(/"/g, '""')}"`,
        `"${r.category.replace(/"/g, '""')}"`,
        r.source_type,
        r.group_id,
        r.frame_count,
      ];
      for (let i = 0; i < 21; i++) {
        const pt = firstHand.landmarks[i] || { x: 0, y: 0, z: 0 };
        cols.push(pt.x.toFixed(6), pt.y.toFixed(6), pt.z.toFixed(6));
      }
      lines.push(cols.join(','));
    }

    res.setHeader('Content-Type', 'text/csv');
    res.setHeader('Content-Disposition', 'attachment; filename="signova_isl_landmarks.csv"');
    res.send(lines.join('\n'));
    return;
  }

  res.setHeader('Content-Type', 'application/json');
  res.setHeader('Content-Disposition', 'attachment; filename="signova_isl_processed.json"');
  res.send(
    JSON.stringify(
      rows.map((r) => ({
        id: r.id,
        label: r.gesture_name,
        category: r.category,
        sourceType: r.source_type,
        groupId: r.group_id,
        frameCount: r.frame_count,
        features: JSON.parse(r.feature_json),
      })),
      null,
      2
    )
  );
});

app.delete('/api/dataset/:id', (req, res) => {
  const id = Number(req.params.id);
  if (!Number.isInteger(id)) {
    res.status(400).json({ error: 'Invalid dataset id' });
    return;
  }
  db.prepare('DELETE FROM datasets WHERE id = ?').run(id);
  res.json({ ok: true });
});

// ============================================================
// REAL MACHINE LEARNING TRAINING PIPELINE
// ============================================================
app.post('/api/training/start', (req, res) => {
  if (currentTrainingState.status === 'running') {
    res.status(409).json({ error: 'A training run is already in progress.' });
    return;
  }

  const {
    algorithm = 'ensemble_voting',
    selectedClasses = [],
    datasetId = null,
    valSplit = 0.15,
    testSplit = 0.15,
    nEstimators = 45,
    maxDepth = 13,
    epochs = 35,
    learningRate = 0.02,
    cParam = 1.2,
    kNeighbors = 5,
  } = req.body as {
    algorithm?: 'random_forest' | 'svm' | 'knn' | 'ensemble_voting' | 'lstm_sequence';
    selectedClasses?: string[];
    datasetId?: number | null;
    valSplit?: number;
    testSplit?: number;
    nEstimators?: number;
    maxDepth?: number;
    epochs?: number;
    learningRate?: number;
    cParam?: number;
    kNeighbors?: number;
  };

  // Query valid samples
  let rows: Array<{ id: number; gesture_name: string; group_id: string; feature_json: string }>;
  if (datasetId) {
    rows = db
      .prepare('SELECT id, gesture_name, group_id, feature_json FROM samples WHERE is_valid = 1 AND dataset_id = ?')
      .all(datasetId) as typeof rows;
  } else {
    rows = db
      .prepare('SELECT id, gesture_name, group_id, feature_json FROM samples WHERE is_valid = 1')
      .all() as typeof rows;
  }

  if (Array.isArray(selectedClasses) && selectedClasses.length > 0) {
    const allowed = new Set(selectedClasses.map((c) => c.toLowerCase()));
    rows = rows.filter((r) => allowed.has(r.gesture_name.toLowerCase()));
  }

  const classCounts = new Map<string, number>();
  for (const r of rows) {
    classCounts.set(r.gesture_name, (classCounts.get(r.gesture_name) || 0) + 1);
  }

  const classes = Array.from(classCounts.keys()).sort();
  if (classes.length < 2) {
    res.status(400).json({
      error: `At least 2 gesture classes with valid samples are required to train a classifier (found ${classes.length}). Collect samples in Gesture Library or upload a dataset first.`,
    });
    return;
  }

  const minClassCount = Math.min(...classes.map((c) => classCounts.get(c) || 0));
  if (minClassCount < 3) {
    res.status(400).json({
      error: `Each selected gesture class needs at least 3 valid samples for train/val/test splitting (lowest class has ${minClassCount}).`,
    });
    return;
  }

  const runInfo = db
    .prepare(
      `INSERT INTO training_runs (status, algorithm, dataset_id, progress, current_stage, config_json)
       VALUES ('running', ?, ?, 5, 'Preparing training samples', ?)`
    )
    .run(algorithm, datasetId, JSON.stringify({ selectedClasses: classes, valSplit, testSplit, nEstimators, maxDepth, epochs, learningRate, cParam }));

  const runId = Number(runInfo.lastInsertRowid);
  currentTrainingState = {
    runId,
    status: 'running',
    algorithm,
    progress: 5,
    stage: 'Preprocessing landmarks & splitting dataset',
    logs: [],
    error: null,
    stopRequested: false,
  };

  res.json({ ok: true, runId, classes });

  // Run training asynchronously so UI receives live progress via polling & WebSockets
  (async () => {
    try {
      appendTrainingLog(`Starting ${algorithm} training across ${classes.length} classes (${rows.length} total samples).`);
      const classToIdx = new Map(classes.map((c, idx) => [c, idx]));

      const items: TrainingSampleItem[] = rows.map((r) => {
        const payload = JSON.parse(r.feature_json) as SampleFeaturePayload;
        return {
          id: r.id,
          label: r.gesture_name,
          groupId: r.group_id,
          summaryVec: extractSummaryVector(payload.frames),
          mlVec: extractMLFeatureVector(payload.frames),
          seqVecs: extractSequenceVectors(payload.frames, 16),
        };
      });

      const split = splitDatasetNoLeakage(items, Number(valSplit), Number(testSplit), 42);
      currentTrainingState.progress = 15;
      currentTrainingState.stage = 'Group-aware train/val/test split + StandardScaler';
      appendTrainingLog(
        `No-leakage split completed: Train=${split.train.length}, Val=${split.val.length}, Test=${split.test.length} samples (292-D landmark, velocity, curl & trajectory pipeline).`
      );

      if (split.train.length < 2 || split.test.length < 1) {
        throw new Error('Insufficient samples after train/val/test split.');
      }

      const xTrain = split.train.map((s) => s.mlVec || s.summaryVec);
      const yTrain = split.train.map((s) => classToIdx.get(s.label)!);
      const xVal = split.val.map((s) => s.mlVec || s.summaryVec);
      const yVal = split.val.map((s) => classToIdx.get(s.label)!);

      let artifact: AnySerializedModel;
      let epochHistory: EpochMetric[] = [];
      const shouldStop = () => currentTrainingState.stopRequested;

      if (algorithm === 'random_forest') {
        currentTrainingState.stage = 'Training Random Forest CART ensemble';
        artifact = await trainRandomForest(
          xTrain,
          yTrain,
          classes,
          { nEstimators: Number(nEstimators), maxDepth: Number(maxDepth), useScaler: true },
          (pct, msg) => {
            currentTrainingState.progress = 15 + Math.round(pct * 0.65);
            appendTrainingLog(msg);
          },
          shouldStop
        );
      } else if (algorithm === 'svm') {
        currentTrainingState.stage = 'Optimizing RBF-Kernel Multi-Class SVM';
        const resSvm = await trainSVM(
          xTrain,
          yTrain,
          xVal,
          yVal,
          classes,
          { epochs: Number(epochs), cParam: Number(cParam), useScaler: true },
          (pct, metric, msg) => {
            currentTrainingState.progress = 15 + Math.round(pct * 0.65);
            appendTrainingLog(`${msg} — train_acc=${(metric.trainAcc * 100).toFixed(1)}% val_acc=${(metric.valAcc * 100).toFixed(1)}%`);
          },
          shouldStop
        );
        artifact = resSvm.model;
        epochHistory = resSvm.history;
      } else if (algorithm === 'knn') {
        currentTrainingState.stage = 'Indexing Standardized Weighted k-NN Metric Space';
        artifact = await trainKNN(xTrain, yTrain, classes, { k: Number(kNeighbors) }, (pct, msg) => {
          currentTrainingState.progress = 15 + Math.round(pct * 0.65);
          appendTrainingLog(msg);
        });
      } else if (algorithm === 'ensemble_voting') {
        currentTrainingState.stage = 'Training Soft-Voting Ensemble (RF + RBF-SVM + Weighted k-NN)';
        const resEns = await trainEnsembleVoting(
          xTrain,
          yTrain,
          xVal,
          yVal,
          classes,
          {
            nEstimators: Number(nEstimators),
            maxDepth: Number(maxDepth),
            epochs: Number(epochs),
            cParam: Number(cParam),
            k: Number(kNeighbors),
          },
          (pct, metric, msg) => {
            currentTrainingState.progress = 15 + Math.round(pct * 0.65);
            if (metric) {
              appendTrainingLog(`${msg} — val_acc=${(metric.valAcc * 100).toFixed(1)}%`);
            } else {
              appendTrainingLog(msg);
            }
          },
          shouldStop
        );
        artifact = resEns.model;
        epochHistory = resEns.history;
      } else {
        currentTrainingState.stage = 'Training Sequential Recurrent Model (Dynamic Gestures)';
        const resSeq = await trainSequenceModel(
          split.train.map((s) => s.seqVecs),
          yTrain,
          split.val.map((s) => s.seqVecs),
          yVal,
          classes,
          { epochs: Number(epochs), learningRate: Number(learningRate) },
          (pct, metric, msg) => {
            currentTrainingState.progress = 15 + Math.round(pct * 0.65);
            appendTrainingLog(`${msg} — loss=${metric.trainLoss.toFixed(3)} val_acc=${(metric.valAcc * 100).toFixed(1)}%`);
          },
          shouldStop
        );
        artifact = resSeq.model;
        epochHistory = resSeq.history;
      }

      currentTrainingState.progress = 85;
      currentTrainingState.stage = 'Running Stratified K-Fold Cross-Validation';
      const cvSummary = await runStratifiedKFoldCV([...split.train, ...split.val], classes, classToIdx, algorithm, 5);
      if (cvSummary) {
        appendTrainingLog(
          `${cvSummary.folds}-Fold Cross-Validation Accuracy: ${(cvSummary.meanAccuracy * 100).toFixed(1)}% ± ${(cvSummary.stdAccuracy * 100).toFixed(1)}%`
        );
      }

      currentTrainingState.progress = 92;
      currentTrainingState.stage = 'Evaluating on held-out test split';
      appendTrainingLog('Evaluating trained model on held-out validation and test splits...');

      const metrics = evaluateClassifier(artifact, split, classToIdx, epochHistory, cvSummary);
      const countModels = (db.prepare('SELECT COUNT(*) as cnt FROM models').get() as { cnt: number }).cnt;
      const version = `v${countModels + 1}.0-${algorithm}`;
      const artifactPath = saveModelArtifact(MODELS_DIR, version, artifact);

      db.prepare('UPDATE models SET is_active = 0').run();
      const modelInfo = db
        .prepare(
          `INSERT INTO models (
            version, algorithm, dataset_id, classes_json,
            train_accuracy, val_accuracy, test_accuracy,
            precision_score, recall_score, f1_score,
            confusion_matrix_json, per_class_metrics_json, epoch_history_json,
            inference_latency_ms, sample_counts_json, artifact_path, is_active
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)`
        )
        .run(
          version,
          algorithm,
          datasetId,
          JSON.stringify(classes),
          metrics.trainAccuracy,
          metrics.valAccuracy,
          metrics.testAccuracy,
          metrics.precision,
          metrics.recall,
          metrics.f1Score,
          JSON.stringify(metrics.confusionMatrix),
          JSON.stringify(metrics.perClass),
          JSON.stringify(metrics.epochHistory),
          metrics.inferenceLatencyMs,
          JSON.stringify(metrics.splitCounts),
          artifactPath
        );

      const modelId = Number(modelInfo.lastInsertRowid);
      refreshActiveModelFromDisk();

      currentTrainingState.status = 'completed';
      currentTrainingState.progress = 100;
      currentTrainingState.stage = 'Completed';
      appendTrainingLog(
        `Model ${version} saved & activated! Train=${(metrics.trainAccuracy * 100).toFixed(1)}%, Val=${(metrics.valAccuracy * 100).toFixed(1)}%, Test=${(metrics.testAccuracy * 100).toFixed(1)}%, F1=${(metrics.f1Score * 100).toFixed(1)}%.`
      );

      db.prepare(
        `UPDATE training_runs SET status = 'completed', progress = 100, current_stage = 'Completed', model_id = ?, finished_at = datetime('now') WHERE id = ?`
      ).run(modelId, runId);

      broadcastTrainingEvent({
        type: 'training_completed',
        version,
        metrics,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Training failed';
      const isStop = msg.toLowerCase().includes('stopped');
      currentTrainingState.status = isStop ? 'stopped' : 'failed';
      currentTrainingState.error = isStop ? null : msg;
      currentTrainingState.stage = isStop ? 'Stopped by user' : 'Failed';
      appendTrainingLog(isStop ? 'Training safely stopped by user.' : `ERROR: ${msg}`);

      db.prepare(
        `UPDATE training_runs SET status = ?, current_stage = ?, error_message = ?, finished_at = datetime('now') WHERE id = ?`
      ).run(currentTrainingState.status, currentTrainingState.stage, msg, runId);
    }
  })();
});

app.get('/api/training/status', (_req, res) => {
  res.json({
    ...currentTrainingState,
    activeModelVersion,
  });
});

app.post('/api/training/stop', (_req, res) => {
  if (currentTrainingState.status !== 'running') {
    res.json({ ok: true, message: 'No active training run.' });
    return;
  }
  currentTrainingState.stopRequested = true;
  res.json({ ok: true, message: 'Stop signal sent safely.' });
});

app.get('/api/training/history', (_req, res) => {
  const runs = db.prepare('SELECT * FROM training_runs ORDER BY id DESC LIMIT 25').all();
  const models = db.prepare('SELECT * FROM models ORDER BY id DESC LIMIT 25').all();
  res.json({ runs, models });
});

// ============================================================
// PREDICTION & ANALYTICS
// ============================================================
function runPredictionPipeline(frames: HandDetection[][], threshold: number, source = 'live') {
  const hasModel = Boolean(activeModelArtifact && activeModelVersion);
  const hasManual = manualPrototypesCache.length > 0;

  if (!hasModel && !hasManual) {
    return {
      gesture: null,
      confidence: 0,
      top3: [],
      status: 'model_unavailable' as const,
      latencyMs: 0,
      handsDetected: [],
      modelVersion: null,
      algorithm: null,
    };
  }

  const lastFrame = frames[frames.length - 1] || [];
  const handsDetected = lastFrame.map((h) => h.handedness);
  if (lastFrame.length === 0) {
    return {
      gesture: null,
      confidence: 0,
      top3: [],
      status: 'no_hands' as const,
      latencyMs: 0,
      handsDetected: [],
      modelVersion: activeModelVersion || 'Manual Sample Match',
      algorithm: activeModelArtifact?.algorithm || 'sample_matcher',
    };
  }

  // Case 1: Only manual samples exist (e.g., 1 custom class or < 3 samples) -> direct geometric/sequence match
  if (!hasModel && hasManual) {
    const protoRes = matchCollectedPrototypes(frames, manualPrototypesCache);
    const status = protoRes.confidence >= threshold ? ('recognized' as const) : ('low_confidence' as const);
    if (status === 'recognized') {
      db.prepare(
        'INSERT INTO predictions (model_version, gesture_name, confidence, top3_json, latency_ms, source) VALUES (?, ?, ?, ?, ?, ?)'
      ).run('Manual Sample Match', protoRes.topLabel, protoRes.confidence, JSON.stringify(protoRes.top3), protoRes.latencyMs, source);
    }
    return {
      gesture: status === 'recognized' ? protoRes.topLabel : null,
      rawTopGesture: protoRes.topLabel,
      confidence: protoRes.confidence,
      top3: protoRes.top3,
      status,
      latencyMs: protoRes.latencyMs,
      handsDetected,
      modelVersion: 'Manual Sample Match',
      algorithm: 'sample_matcher',
    };
  }

  // Case 2: Trained ML model active (+ check manual webcam prototypes for newly recorded or exact-pose classes)
  const baseRes = predictWithArtifact(activeModelArtifact!, frames);
  let chosen = baseRes;
  let usedVersion = activeModelVersion!;
  let usedAlgo: string = activeModelArtifact!.algorithm;

  if (hasManual) {
    const protoRes = matchCollectedPrototypes(frames, manualPrototypesCache);
    const activeClassSet = new Set(activeModelArtifact!.classes.map((c) => c.toLowerCase()));
    const protoInTrained = activeClassSet.has(protoRes.topLabel.toLowerCase());

    // Prefer manual prototype when it matches a class not yet in the trained model,
    // or when the user's exact live camera recording beats an uncertain/low-confidence base prediction
    if (
      protoRes.topLabel &&
      ((!protoInTrained && protoRes.confidence >= Math.max(threshold, 0.72)) ||
        (protoRes.confidence >= 0.85 &&
          (baseRes.confidence < threshold || protoRes.confidence > baseRes.confidence + 0.1)))
    ) {
      chosen = protoRes;
      usedVersion = protoInTrained ? `${activeModelVersion} + Manual Match` : 'Manual Sample Match';
      usedAlgo = protoInTrained ? `${activeModelArtifact!.algorithm}+sample_matcher` : 'sample_matcher';
    }
  }

  const status = chosen.confidence >= threshold ? ('recognized' as const) : ('low_confidence' as const);

  if (status === 'recognized') {
    db.prepare(
      'INSERT INTO predictions (model_version, gesture_name, confidence, top3_json, latency_ms, source) VALUES (?, ?, ?, ?, ?, ?)'
    ).run(usedVersion, chosen.topLabel, chosen.confidence, JSON.stringify(chosen.top3), chosen.latencyMs, source);
  }

  return {
    gesture: status === 'recognized' ? chosen.topLabel : null,
    rawTopGesture: chosen.topLabel,
    confidence: chosen.confidence,
    top3: chosen.top3,
    status,
    latencyMs: chosen.latencyMs,
    handsDetected,
    modelVersion: usedVersion,
    algorithm: usedAlgo,
  };
}

app.post('/api/predict', (req, res) => {
  const { frames, threshold = 0.65, source = 'live' } = req.body as {
    frames?: HandDetection[][];
    threshold?: number;
    source?: string;
  };

  if (!Array.isArray(frames)) {
    res.status(400).json({ error: 'frames array is required.' });
    return;
  }

  const prediction = runPredictionPipeline(frames, Number(threshold), source);
  res.json(prediction);
});

// ============================================================
// INDIAN FEMALE VOICE ASSISTANT (TTS), TRANSCRIPTION & CHAT FORMAT
// ============================================================
function normalizeSpeechText(text: string): string {
  const trimmed = text.trim();
  if (!trimmed) return '';
  if (/^[A-Z0-9\s.,?!'":;-]+$/.test(trimmed)) {
    const lower = trimmed.toLowerCase();
    return lower.charAt(0).toUpperCase() + lower.slice(1);
  }
  return trimmed;
}

function splitSpeechChunks(text: string, maxLen = 180): string[] {
  if (text.length <= maxLen) return [text];
  const chunks: string[] = [];
  let remaining = text;
  while (remaining.length > maxLen) {
    let splitIdx = -1;
    for (const sep of ['. ', '। ', '? ', '! ', ', ', ' ']) {
      const idx = remaining.lastIndexOf(sep, maxLen);
      if (idx > 20) {
        splitIdx = idx + sep.length;
        break;
      }
    }
    if (splitIdx <= 0) splitIdx = maxLen;
    chunks.push(remaining.slice(0, splitIdx).trim());
    remaining = remaining.slice(splitIdx).trim();
  }
  if (remaining) chunks.push(remaining);
  return chunks;
}

async function synthesizeIndianFemaleAudio(
  rawText: string,
  lang: VoiceLangCode
): Promise<{ buffer: Buffer; mimeType: string }> {
  const cleanText = normalizeSpeechText(rawText);
  const cacheKey = `${lang}::${cleanText}`;
  const cached = ttsCache.get(cacheKey);
  if (cached) {
    return {
      buffer: Buffer.from(cached.audioBase64, 'base64'),
      mimeType: cached.mimeType,
    };
  }

  const tl = lang === 'hi-IN' ? 'hi' : lang === 'kn-IN' ? 'kn' : 'en-IN';
  const parts = splitSpeechChunks(cleanText, 180);
  const mp3Buffers: Buffer[] = [];

  for (const part of parts) {
    const url = `https://translate.googleapis.com/translate_tts?ie=UTF-8&client=tw-ob&tl=${encodeURIComponent(
      tl
    )}&q=${encodeURIComponent(part)}`;
    const upstream = await fetch(url, {
      headers: {
        'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36',
      },
    });
    if (!upstream.ok) {
      throw new Error(`Indian TTS upstream status ${upstream.status}`);
    }
    const arr = await upstream.arrayBuffer();
    if (arr.byteLength > 0) {
      mp3Buffers.push(Buffer.from(arr));
    }
  }

  if (mp3Buffers.length === 0) {
    throw new Error('TTS returned empty audio.');
  }

  const combined = Buffer.concat(mp3Buffers);
  if (ttsCache.size >= 150) {
    const oldestKey = ttsCache.keys().next().value;
    if (oldestKey) ttsCache.delete(oldestKey);
  }
  ttsCache.set(cacheKey, {
    audioBase64: combined.toString('base64'),
    mimeType: 'audio/mpeg',
  });

  return { buffer: combined, mimeType: 'audio/mpeg' };
}

app.post('/api/tts', async (req, res) => {
  try {
    const { text, language = 'en-IN' } = req.body as {
      text?: string;
      language?: VoiceLangCode;
    };
    const cleanText = normalizeSpeechText(text || '');
    if (!cleanText) {
      res.status(400).json({ error: 'text is required.' });
      return;
    }

    const lang: VoiceLangCode = language === 'hi-IN' || language === 'kn-IN' ? language : 'en-IN';
    const { buffer, mimeType } = await synthesizeIndianFemaleAudio(cleanText, lang);
    res.json({ ok: true, audioBase64: buffer.toString('base64'), mimeType });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'TTS generation failed.';
    res.status(500).json({ error: msg });
  }
});

app.post('/api/tts-audio', async (req, res) => {
  try {
    const { text, language = 'en-IN' } = req.body as {
      text?: string;
      language?: VoiceLangCode;
    };
    const cleanText = normalizeSpeechText(text || '');
    if (!cleanText) {
      res.status(400).json({ error: 'text is required.' });
      return;
    }

    const lang: VoiceLangCode = language === 'hi-IN' || language === 'kn-IN' ? language : 'en-IN';
    const { buffer, mimeType } = await synthesizeIndianFemaleAudio(cleanText, lang);
    res.setHeader('Content-Type', mimeType);
    res.setHeader('Content-Length', String(buffer.length));
    res.setHeader('Cache-Control', 'no-store');
    res.end(buffer);
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'TTS audio failed.';
    res.status(500).json({ error: msg });
  }
});


app.post('/api/transcribe', async (req, res) => {
  try {
    const { audioBase64, mimeType = 'audio/webm', language = 'auto' } = req.body as {
      audioBase64?: string;
      mimeType?: string;
      language?: 'en-IN' | 'hi-IN' | 'kn-IN' | 'auto';
    };
    if (!audioBase64) {
      res.status(400).json({ error: 'audioBase64 is required.' });
      return;
    }

    const client = audioAi || getAudioGeminiClient();
    const langHint =
      language === 'hi-IN'
        ? 'The speaker is likely speaking Hindi (use Devanagari script) or Indian English.'
        : language === 'kn-IN'
        ? 'The speaker is likely speaking Kannada (use Kannada script) or Indian English.'
        : language === 'en-IN'
        ? 'The speaker is likely speaking Indian English (or Hindi/Kannada).'
        : 'Detect whether the speaker is using English, Hindi (write in Devanagari), or Kannada (write in Kannada script).';

    const interaction = await client.interactions.create({
      model: 'gemini-3.5-transcribe',
      input: [
        {
          type: 'audio',
          data: audioBase64,
          mime_type: mimeType,
        },
        {
          type: 'text',
          text: `Transcribe the spoken audio verbatim and cleanly. ${langHint} Return only the transcribed speech text without extra commentary.`,
        },
      ],
      store: false,
    });

    const transcript = (interaction.output_text || '').trim();
    res.json({ ok: true, text: transcript });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Audio transcription failed.';
    res.status(500).json({ error: msg });
  }
});

async function createFastFormatInteraction(
  client: GoogleGenAI,
  opts: {
    input: string;
    system_instruction: string;
    schema: Record<string, unknown>;
  }
) {
  const withTimeout = <T,>(promise: Promise<T>, ms: number): Promise<T> =>
    Promise.race([
      promise,
      new Promise<never>((_, reject) => setTimeout(() => reject(new Error('Format timeout')), ms)),
    ]);

  try {
    return await withTimeout(
      client.interactions.create({
        model: 'gemini-3.5-flash-lite',
        input: opts.input,
        system_instruction: opts.system_instruction,
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: opts.schema,
        },
        store: false,
      }),
      3500
    );
  } catch {
    return await withTimeout(
      client.interactions.create({
        model: 'gemini-4-hydrogen',
        input: opts.input,
        system_instruction: opts.system_instruction,
        generation_config: { thinking_level: 'low' },
        response_format: {
          type: 'text',
          mime_type: 'application/json',
          schema: opts.schema,
        },
        store: false,
      }),
      3500
    );
  }
}

app.post('/api/conversation/format', async (req, res) => {
  try {
    const { words, rawText, targetLanguage = 'en-IN', mode = 'signer_to_voice' } = req.body as {
      words?: string[];
      rawText?: string;
      targetLanguage?: VoiceLangCode;
      mode?: 'signer_to_voice' | 'shopkeeper_to_signer';
    };

    const lang: VoiceLangCode = targetLanguage === 'hi-IN' || targetLanguage === 'kn-IN' ? targetLanguage : 'en-IN';
    const client = ai || getGeminiClient();

    if (mode === 'signer_to_voice') {
      const cleanWords = Array.isArray(words) ? words.map((w) => w.trim()).filter(Boolean) : [];
      if (cleanWords.length === 0 && !rawText?.trim()) {
        res.status(400).json({ error: 'words or rawText is required.' });
        return;
      }
      const glossInput = cleanWords.length > 0 ? cleanWords.join(' ') : rawText!.trim();
      const cacheKey = `s2v::${lang}::${glossInput.toUpperCase()}`;
      const cached = formatCache.get(cacheKey);
      if (cached) {
        res.json({ ok: true, ...cached, cached: true });
        return;
      }

      const targetDesc =
        lang === 'hi-IN'
          ? 'polite, natural spoken Hindi in pure Devanagari script (हिन्दी)'
          : lang === 'kn-IN'
          ? 'polite, natural spoken Kannada in pure Kannada script (ಕನ್ನಡ)'
          : 'polite, natural conversational Indian English';

      const interaction = await createFastFormatInteraction(client, {
        input: `Convert these Indian Sign Language (ISL) gloss tokens into a natural everyday market/conversation sentence.\nISL signs: "${glossInput}"\nTarget spoken language: ${targetDesc}.\nPreserve exact meaning without adding unrelated facts.`,
        system_instruction:
          'You translate Indian Sign Language glosses into clear, natural spoken sentences in English, Hindi (Devanagari), or Kannada (Kannada script). Keep sentences short, polite, and faithful to the signed words.',
        schema: {
          type: 'object',
          properties: {
            spokenText: {
              type: 'string',
              description: 'Natural sentence in the target language script ready for TTS.',
            },
            englishText: {
              type: 'string',
              description: 'Clear natural English version of the signed sentence.',
            },
          },
          required: ['spokenText', 'englishText'],
        },
      });

      const parsed = JSON.parse((interaction.output_text || '{}').trim()) as {
        spokenText?: string;
        englishText?: string;
      };
      const payload = {
        spokenText: (parsed.spokenText || glossInput).trim(),
        englishText: (parsed.englishText || glossInput).trim(),
      };
      if (formatCache.size >= 150) {
        const oldest = formatCache.keys().next().value;
        if (oldest) formatCache.delete(oldest);
      }
      formatCache.set(cacheKey, payload);
      res.json({
        ok: true,
        ...payload,
      });
      return;
    }

    const reply = (rawText || '').trim();
    if (!reply) {
      res.status(400).json({ error: 'rawText is required.' });
      return;
    }

    const interaction = await createFastFormatInteraction(client, {
      input: `The shopkeeper/speaker said: "${reply}". Provide a clear English translation (if not already English) and a concise uppercase ISL-friendly keyword gloss (using " · " separators) so a deaf signer can read it quickly.`,
      system_instruction:
        'You convert spoken Indian English, Hindi, or Kannada replies into clear English and concise uppercase sign-language keyword glosses for deaf users.',
      schema: {
        type: 'object',
        properties: {
          englishText: { type: 'string' },
          signGloss: { type: 'string' },
        },
        required: ['englishText', 'signGloss'],
      },
    });

    const parsed = JSON.parse((interaction.output_text || '{}').trim()) as {
      englishText?: string;
      signGloss?: string;
    };
    res.json({
      ok: true,
      englishText: (parsed.englishText || reply).trim(),
      signGloss: (parsed.signGloss || reply.toUpperCase()).trim(),
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Conversation formatting failed.';
    res.status(500).json({ error: msg });
  }
});

app.get('/api/analytics', (_req, res) => {
  const models = db.prepare('SELECT * FROM models ORDER BY id DESC').all() as Array<Record<string, unknown>>;
  if (models.length === 0) {
    res.json({
      evaluated: false,
      activeModel: null,
      models: [],
    });
    return;
  }

  const active = models.find((m) => Number(m.is_active) === 1) || models[0];
  const loadedActive =
    activeModelVersion === active.version && activeModelArtifact
      ? activeModelArtifact
      : loadModelArtifact(String(active.artifact_path || ''));
  const featureImportance =
    loadedActive && 'featureImportance' in loadedActive ? loadedActive.featureImportance : undefined;

  res.json({
    evaluated: true,
    activeModel: {
      id: active.id,
      version: active.version,
      algorithm: active.algorithm,
      classes: JSON.parse(String(active.classes_json || '[]')),
      trainAccuracy: active.train_accuracy,
      valAccuracy: active.val_accuracy,
      testAccuracy: active.test_accuracy,
      precision: active.precision_score,
      recall: active.recall_score,
      f1Score: active.f1_score,
      confusionMatrix: JSON.parse(String(active.confusion_matrix_json || '[]')),
      perClass: JSON.parse(String(active.per_class_metrics_json || '[]')),
      epochHistory: JSON.parse(String(active.epoch_history_json || '[]')),
      inferenceLatencyMs: active.inference_latency_ms,
      splitCounts: JSON.parse(String(active.sample_counts_json || '{}')),
      featureImportance: featureImportance || [],
      createdAt: active.created_at,
    },
    models: models.map((m) => ({
      id: m.id,
      version: m.version,
      algorithm: m.algorithm,
      trainAccuracy: m.train_accuracy,
      valAccuracy: m.val_accuracy,
      testAccuracy: m.test_accuracy,
      precision: m.precision_score,
      recall: m.recall_score,
      f1Score: m.f1_score,
      inferenceLatencyMs: m.inference_latency_ms,
      isActive: Boolean(m.is_active),
      createdAt: m.created_at,
    })),
  });
});

// ============================================================
// SETTINGS
// ============================================================
app.get('/api/settings', (_req, res) => {
  const rows = db.prepare('SELECT key, value FROM settings').all() as Array<{ key: string; value: string }>;
  const settings: Record<string, string> = {};
  for (const r of rows) settings[r.key] = r.value;
  res.json({ settings });
});

app.post('/api/settings', (req, res) => {
  const { settings } = req.body as { settings?: Record<string, string | number | boolean> };
  if (!settings || typeof settings !== 'object') {
    res.status(400).json({ error: 'settings object required' });
    return;
  }
  const stmt = db.prepare('INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)');
  for (const [k, v] of Object.entries(settings)) {
    stmt.run(k, String(v));
  }
  res.json({ ok: true });
});

// ============================================================
// CLOUD SYNC (FIRESTORE <-> LOCAL SQLITE & MODEL ENGINE)
// ============================================================
function sanitizeCloudId(raw: string): string {
  const cleaned = raw.trim().replace(/[^a-zA-Z0-9_-]/g, '_').replace(/_+/g, '_').slice(0, 120);
  return cleaned || `item_${Date.now()}`;
}

function getLatestOrphanedModelFile(): {
  fileName: string;
  version: string;
  algorithm: string;
  classes: string[];
  sizeBytes: number;
} | null {
  try {
    const existingVersions = new Set(
      (db.prepare('SELECT version FROM models').all() as Array<{ version: string }>).map((r) => r.version)
    );
    const files = fs
      .readdirSync(MODELS_DIR)
      .filter((f) => f.endsWith('.json'))
      .map((fileName) => {
        const full = safeResolveInside(MODELS_DIR, fileName);
        const stat = fs.statSync(full);
        return { fileName, full, mtimeMs: stat.mtimeMs, sizeBytes: stat.size };
      })
      .sort((a, b) => b.mtimeMs - a.mtimeMs);

    for (const f of files) {
      const version = f.fileName.replace(/\.json$/i, '');
      if (existingVersions.has(version)) continue;
      const loaded = loadModelArtifact(f.full);
      if (loaded) {
        return {
          fileName: f.fileName,
          version,
          algorithm: loaded.algorithm,
          classes: loaded.classes || [],
          sizeBytes: f.sizeBytes,
        };
      }
    }
  } catch {
    // ignore read errors
  }
  return null;
}

app.get('/api/sync/sample-payload/:id', (req, res) => {
  const id = Number(req.params.id);
  if (!Number.isInteger(id)) {
    res.status(400).json({ error: 'Invalid sample id' });
    return;
  }
  const row = db
    .prepare(
      'SELECT id, gesture_name, category, source_type, group_id, feature_json, frame_count, is_valid, created_at FROM samples WHERE id = ?'
    )
    .get(id) as
    | {
        id: number;
        gesture_name: string;
        category: string;
        source_type: string;
        group_id: string;
        feature_json: string;
        frame_count: number;
        is_valid: number;
        created_at: string;
      }
    | undefined;
  if (!row) {
    res.status(404).json({ error: 'Sample not found' });
    return;
  }
  const payload = JSON.parse(row.feature_json) as SampleFeaturePayload;
  const encodedLandmarks = encodeFramesBinaryGzip(payload.frames || []);
  if (encodedLandmarks.length > MAX_SAMPLE_ENCODED_LEN) {
    res.status(413).json({ error: 'Encoded sample exceeds cloud size limit.' });
    return;
  }
  const cloudId = sanitizeCloudId(`s_${row.group_id}_${row.id}`);
  res.json({
    ok: true,
    cloudId,
    sample: {
      localId: row.id,
      gestureName: row.gesture_name.slice(0, 64),
      category: (row.category || 'Custom').slice(0, 64),
      sourceType: row.source_type,
      groupId: (row.group_id || `grp_${row.id}`).slice(0, 128),
      frameCount: Math.max(1, Math.min(300, Number(row.frame_count) || (payload.frames || []).length || 1)),
      isValid: Boolean(row.is_valid),
      encoding: 'f32_gz_b64_v1',
      encodedLandmarks,
      createdAt: row.created_at,
    },
  });
});

app.get('/api/sync/model-bundle/:version', (req, res) => {
  const version = String(req.params.version || '').trim();
  const row = db.prepare('SELECT * FROM models WHERE version = ?').get(version) as Record<string, unknown> | undefined;
  if (!row) {
    res.status(404).json({ error: 'Model version not found' });
    return;
  }
  const artifactPath = String(row.artifact_path || '');
  const artifact = loadModelArtifact(artifactPath);
  if (!artifact) {
    res.status(404).json({ error: 'Model artifact file not found on disk' });
    return;
  }
  const encodedArtifact = encodeObjectGzipBase64(artifact);
  const chunks = splitIntoChunks(encodedArtifact);
  if (chunks.length > 30) {
    res.status(413).json({ error: 'Model artifact too large for Firestore chunk storage.' });
    return;
  }
  const encodedMetrics = encodeObjectGzipBase64({
    confusionMatrix: JSON.parse(String(row.confusion_matrix_json || '[]')),
    perClass: JSON.parse(String(row.per_class_metrics_json || '[]')),
    epochHistory: JSON.parse(String(row.epoch_history_json || '[]')),
    sampleCounts: JSON.parse(String(row.sample_counts_json || '{}')),
  });
  const clamp01 = (v: unknown) => Math.max(0, Math.min(1, Number(v) || 0));
  const cloudId = sanitizeCloudId(`m_${version}`);
  res.json({
    ok: true,
    cloudId,
    model: {
      version: version.slice(0, 80),
      algorithm: String(row.algorithm),
      classes: (JSON.parse(String(row.classes_json || '[]')) as string[]).slice(0, 120),
      trainAccuracy: clamp01(row.train_accuracy),
      valAccuracy: clamp01(row.val_accuracy),
      testAccuracy: clamp01(row.test_accuracy),
      precisionScore: clamp01(row.precision_score),
      recallScore: clamp01(row.recall_score),
      f1Score: clamp01(row.f1_score),
      inferenceLatencyMs: Math.max(0, Math.min(60000, Number(row.inference_latency_ms) || 0)),
      encodedMetrics: encodedMetrics.length <= 200000 ? encodedMetrics : '',
      chunkCount: chunks.length,
      artifactEncoding: 'gz_b64_v1',
      isActive: Boolean(row.is_active),
    },
    chunks,
  });
});

app.get('/api/sync/export-local', (_req, res) => {
  const gestures = (db.prepare('SELECT id, name, category, description, is_dynamic FROM gestures ORDER BY id').all() as Array<{
    id: number;
    name: string;
    category: string;
    description: string;
    is_dynamic: number;
  }>).map((g) => ({
    localId: g.id,
    cloudId: sanitizeCloudId(`g_${g.name.toLowerCase()}`),
    name: g.name.slice(0, 64),
    category: (g.category || 'Custom').slice(0, 64),
    description: (g.description || '').slice(0, 500),
    isDynamic: Boolean(g.is_dynamic),
  }));

  const sampleIds = (db.prepare('SELECT id, gesture_name, category, source_type, group_id, frame_count, is_valid FROM samples WHERE is_valid = 1 ORDER BY id DESC LIMIT 400').all() as Array<{
    id: number;
    gesture_name: string;
    category: string;
    source_type: string;
    group_id: string;
    frame_count: number;
    is_valid: number;
  }>);

  const samplePayloads: Array<Record<string, unknown>> = [];
  for (const s of sampleIds) {
    const full = db.prepare('SELECT feature_json FROM samples WHERE id = ?').get(s.id) as { feature_json: string } | undefined;
    if (!full) continue;
    const payload = JSON.parse(full.feature_json) as SampleFeaturePayload;
    const encodedLandmarks = encodeFramesBinaryGzip(payload.frames || []);
    if (encodedLandmarks.length > MAX_SAMPLE_ENCODED_LEN) continue;
    const mapRow = db
      .prepare('SELECT cloud_id FROM cloud_sync_map WHERE entity_type = ? AND local_key = ?')
      .get('sample', String(s.id)) as { cloud_id: string } | undefined;
    samplePayloads.push({
      localId: s.id,
      cloudId: mapRow?.cloud_id || sanitizeCloudId(`s_${s.group_id}_${s.id}`),
      gestureName: s.gesture_name.slice(0, 64),
      category: (s.category || 'Custom').slice(0, 64),
      sourceType: s.source_type,
      groupId: (s.group_id || `grp_${s.id}`).slice(0, 128),
      frameCount: Math.max(1, Math.min(300, Number(s.frame_count) || (payload.frames || []).length || 1)),
      isValid: Boolean(s.is_valid),
      encoding: 'f32_gz_b64_v1',
      encodedLandmarks,
    });
  }

  const modelsMeta = (db.prepare('SELECT version, algorithm, is_active, classes_json FROM models ORDER BY is_active DESC, id DESC LIMIT 10').all() as Array<{
    version: string;
    algorithm: string;
    is_active: number;
    classes_json: string;
  }>).map((m) => ({
    version: m.version,
    cloudId: sanitizeCloudId(`m_${m.version}`),
    algorithm: m.algorithm,
    isActive: Boolean(m.is_active),
    classes: JSON.parse(String(m.classes_json || '[]')),
  }));

  const settingsRows = db.prepare('SELECT key, value FROM settings').all() as Array<{ key: string; value: string }>;
  const settings = settingsRows.map((r) => ({
    cloudId: sanitizeCloudId(`set_${r.key}`),
    key: r.key.slice(0, 64),
    value: String(r.value).slice(0, 500),
  }));

  const syncMaps = db.prepare('SELECT entity_type, cloud_id, local_key FROM cloud_sync_map').all() as Array<{
    entity_type: string;
    cloud_id: string;
    local_key: string;
  }>;

  res.json({
    ok: true,
    gestures,
    samples: samplePayloads,
    models: modelsMeta,
    settings,
    syncMaps,
    orphanedModelFile: getLatestOrphanedModelFile(),
  });
});

app.post('/api/sync/recover-local-model', (_req, res) => {
  const orphan = getLatestOrphanedModelFile();
  if (!orphan) {
    res.json({ ok: false, message: 'No unindexed local model file found.' });
    return;
  }
  const full = safeResolveInside(MODELS_DIR, orphan.fileName);
  const artifact = loadModelArtifact(full);
  if (!artifact) {
    res.status(400).json({ error: 'Failed to parse local model artifact.' });
    return;
  }
  db.prepare('UPDATE models SET is_active = 0').run();
  db.prepare(
    `INSERT OR REPLACE INTO models (
      version, algorithm, dataset_id, classes_json,
      train_accuracy, val_accuracy, test_accuracy,
      precision_score, recall_score, f1_score,
      confusion_matrix_json, per_class_metrics_json, epoch_history_json,
      inference_latency_ms, sample_counts_json, artifact_path, is_active
    ) VALUES (?, ?, NULL, ?, 0, 0, 0, 0, 0, 0, '[]', '[]', '[]', 0, '{}', ?, 1)`
  ).run(orphan.version, orphan.algorithm, JSON.stringify(orphan.classes), full);
  refreshActiveModelFromDisk();
  res.json({ ok: true, version: orphan.version, classes: orphan.classes, algorithm: orphan.algorithm });
});

app.post('/api/sync/map', (req, res) => {
  const { entityType, cloudId, localKey } = req.body as {
    entityType?: string;
    cloudId?: string;
    localKey?: string | number;
  };
  if (!entityType || !cloudId || localKey === undefined) {
    res.status(400).json({ error: 'entityType, cloudId, and localKey are required' });
    return;
  }
  db.prepare('INSERT OR REPLACE INTO cloud_sync_map (entity_type, cloud_id, local_key) VALUES (?, ?, ?)').run(
    String(entityType),
    String(cloudId),
    String(localKey)
  );
  res.json({ ok: true });
});

app.post('/api/sync/import-cloud', (req, res) => {
  try {
    const {
      gestures = [],
      samples = [],
      models = [],
      settings = [],
    } = req.body as {
      gestures?: Array<{
        cloudId: string;
        name: string;
        category: string;
        description: string;
        isDynamic: boolean;
      }>;
      samples?: Array<{
        cloudId: string;
        gestureName: string;
        category: string;
        sourceType: string;
        groupId: string;
        frameCount: number;
        isValid: boolean;
        encoding: string;
        encodedLandmarks: string;
      }>;
      models?: Array<{
        cloudId: string;
        version: string;
        algorithm: string;
        classes: string[];
        trainAccuracy: number;
        valAccuracy: number;
        testAccuracy: number;
        precisionScore: number;
        recallScore: number;
        f1Score: number;
        inferenceLatencyMs: number;
        encodedMetrics?: string;
        isActive: boolean;
        artifactChunks?: string[];
        artifactEncoding?: string;
      }>;
      settings?: Array<{
        cloudId: string;
        key: string;
        value: string;
      }>;
    };

    let gesturesImported = 0;
    let samplesImported = 0;
    let modelsImported = 0;
    let settingsImported = 0;

    const upsertMap = db.prepare(
      'INSERT OR REPLACE INTO cloud_sync_map (entity_type, cloud_id, local_key) VALUES (?, ?, ?)'
    );
    const getMap = db.prepare(
      'SELECT local_key FROM cloud_sync_map WHERE entity_type = ? AND cloud_id = ?'
    );

    const insertGesture = db.prepare(
      'INSERT OR IGNORE INTO gestures (name, category, description, is_dynamic) VALUES (?, ?, ?, ?)'
    );
    for (const g of gestures) {
      if (!g.name) continue;
      insertGesture.run(g.name, g.category || 'Custom', g.description || '', g.isDynamic ? 1 : 0);
      if (g.cloudId) upsertMap.run('gesture', g.cloudId, g.name);
      gesturesImported++;
    }

    const insertSample = db.prepare(
      `INSERT INTO samples (dataset_id, gesture_name, category, source_type, group_id, feature_json, frame_count, is_valid)
       VALUES (NULL, ?, ?, ?, ?, ?, ?, ?)`
    );
    for (const s of samples) {
      if (!s.cloudId || !s.gestureName || !s.encodedLandmarks) continue;
      const mapped = getMap.get('sample', s.cloudId) as { local_key: string } | undefined;
      if (mapped) {
        const existsLocal = db.prepare('SELECT id FROM samples WHERE id = ?').get(Number(mapped.local_key));
        if (existsLocal) continue;
      }
      // Also avoid duplicating identical group_id + gesture_name already present locally
      const existingByGroup = db
        .prepare('SELECT id FROM samples WHERE group_id = ? AND gesture_name = ? COLLATE NOCASE LIMIT 1')
        .get(s.groupId, s.gestureName) as { id: number } | undefined;
      if (existingByGroup) {
        upsertMap.run('sample', s.cloudId, String(existingByGroup.id));
        continue;
      }
      let frames: HandDetection[][] = [];
      if (s.encoding === 'f32_gz_b64_v1') {
        frames = decodeFramesBinaryGzip(s.encodedLandmarks);
      } else {
        const parsed = decodeObjectGzipBase64<SampleFeaturePayload>(s.encodedLandmarks);
        frames = parsed.frames || [];
      }
      if (!frames.length) continue;

      insertGesture.run(s.gestureName, s.category || 'Custom', `Synced ISL gesture: ${s.gestureName}`, frames.length > 1 ? 1 : 0);
      const info = insertSample.run(
        s.gestureName,
        s.category || 'Custom',
        s.sourceType || (frames.length > 1 ? 'webcam_sequence' : 'webcam_static'),
        s.groupId || `cloud_${s.cloudId}`,
        JSON.stringify({ frames, isSequence: frames.length > 1 }),
        frames.length,
        s.isValid === false ? 0 : 1
      );
      upsertMap.run('sample', s.cloudId, String(info.lastInsertRowid));
      samplesImported++;
    }

    let anyActiveSet = false;
    for (const m of models) {
      if (!m.version || !Array.isArray(m.artifactChunks) || m.artifactChunks.length === 0) continue;
      const safeFileName = `${m.version.replace(/[^a-zA-Z0-9._-]/g, '_')}.json`;
      const outPath = safeResolveInside(MODELS_DIR, safeFileName);

      if (!fs.existsSync(outPath)) {
        const joined = m.artifactChunks.join('');
        const artifact = decodeObjectGzipBase64<AnySerializedModel>(joined);
        saveModelArtifact(MODELS_DIR, m.version, artifact);
      }

      let confusionMatrix: unknown = [];
      let perClass: unknown = [];
      let epochHistory: unknown = [];
      let sampleCounts: unknown = {};
      if (m.encodedMetrics) {
        try {
          const decoded = decodeObjectGzipBase64<{
            confusionMatrix?: unknown;
            perClass?: unknown;
            epochHistory?: unknown;
            sampleCounts?: unknown;
          }>(m.encodedMetrics);
          confusionMatrix = decoded.confusionMatrix ?? [];
          perClass = decoded.perClass ?? [];
          epochHistory = decoded.epochHistory ?? [];
          sampleCounts = decoded.sampleCounts ?? {};
        } catch {
          // keep empty defaults if metrics decode fails
        }
      }

      if (m.isActive) {
        db.prepare('UPDATE models SET is_active = 0').run();
        anyActiveSet = true;
      }

      db.prepare(
        `INSERT OR REPLACE INTO models (
          version, algorithm, dataset_id, classes_json,
          train_accuracy, val_accuracy, test_accuracy,
          precision_score, recall_score, f1_score,
          confusion_matrix_json, per_class_metrics_json, epoch_history_json,
          inference_latency_ms, sample_counts_json, artifact_path, is_active
        ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      ).run(
        m.version,
        m.algorithm,
        JSON.stringify(m.classes || []),
        Number(m.trainAccuracy) || 0,
        Number(m.valAccuracy) || 0,
        Number(m.testAccuracy) || 0,
        Number(m.precisionScore) || 0,
        Number(m.recallScore) || 0,
        Number(m.f1Score) || 0,
        JSON.stringify(confusionMatrix),
        JSON.stringify(perClass),
        JSON.stringify(epochHistory),
        Number(m.inferenceLatencyMs) || 0,
        JSON.stringify(sampleCounts),
        outPath,
        m.isActive ? 1 : 0
      );
      if (m.cloudId) upsertMap.run('model', m.cloudId, m.version);
      modelsImported++;
    }

    if (!anyActiveSet && modelsImported > 0) {
      const activeCount = (db.prepare('SELECT COUNT(*) as cnt FROM models WHERE is_active = 1').get() as { cnt: number }).cnt;
      if (activeCount === 0) {
        const newest = db.prepare('SELECT id FROM models ORDER BY id DESC LIMIT 1').get() as { id: number } | undefined;
        if (newest) db.prepare('UPDATE models SET is_active = 1 WHERE id = ?').run(newest.id);
      }
    }

    const upsertSetting = db.prepare('INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)');
    for (const s of settings) {
      if (!s.key) continue;
      upsertSetting.run(s.key, String(s.value));
      settingsImported++;
    }

    refreshManualPrototypesCache();
    refreshActiveModelFromDisk();

    res.json({
      ok: true,
      gesturesImported,
      samplesImported,
      modelsImported,
      settingsImported,
      activeModelVersion,
      manualSampleCount: manualPrototypesCache.length,
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Cloud import failed';
    res.status(500).json({ error: msg });
  }
});

// ============================================================
// SERVER BOOTSTRAP (Vite Dev Middleware or Dist + WebSockets)
// ============================================================
async function startServer() {
  const httpServer = http.createServer(app);
  const wss = new WebSocketServer({ noServer: true });

  httpServer.on('upgrade', (request, socket, head) => {
    const reqUrl = request.url || '';
    if (reqUrl.startsWith('/ws/training') || reqUrl.startsWith('/ws/predict')) {
      wss.handleUpgrade(request, socket, head, (ws) => {
        wss.emit('connection', ws, request);
      });
    }
  });

  wss.on('connection', (ws, request) => {
    const reqUrl = request.url || '';
    if (reqUrl.startsWith('/ws/training')) {
      trainingClients.add(ws);
      ws.send(
        JSON.stringify({
          type: 'training_snapshot',
          state: {
            runId: currentTrainingState.runId,
            status: currentTrainingState.status,
            algorithm: currentTrainingState.algorithm,
            progress: currentTrainingState.progress,
            stage: currentTrainingState.stage,
            logs: currentTrainingState.logs,
            error: currentTrainingState.error,
          },
        })
      );
      ws.on('close', () => trainingClients.delete(ws));
      return;
    }

    if (reqUrl.startsWith('/ws/predict')) {
      ws.on('message', (raw) => {
        try {
          const msg = JSON.parse(raw.toString()) as {
            frames?: HandDetection[][];
            threshold?: number;
            source?: string;
            requestId?: number;
          };
          const pred = runPredictionPipeline(msg.frames || [], Number(msg.threshold ?? 0.65), msg.source || 'live');
          ws.send(JSON.stringify({ type: 'prediction', requestId: msg.requestId, ...pred }));
        } catch (err) {
          ws.send(JSON.stringify({ type: 'error', error: err instanceof Error ? err.message : 'Invalid payload' }));
        }
      });
    }
  });

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve('dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`SIGNOVA AI server listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start SIGNOVA AI server:', err);
  process.exit(1);
});
