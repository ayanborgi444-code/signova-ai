import type {
  AnalyticsResponse,
  CollectedSampleItem,
  DatasetInspection,
  DatasetRecord,
  GestureItem,
  HandDetection,
  HealthResponse,
  ModelStatusResponse,
  PredictionResponse,
  TrainingRunRecord,
  TrainingStatusResponse,
} from '../types/signova';

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  const text = await res.text();
  let data: Record<string, unknown> = {};
  try {
    data = text ? (JSON.parse(text) as Record<string, unknown>) : {};
  } catch {
    throw new Error(text || `HTTP ${res.status}`);
  }
  if (!res.ok) {
    throw new Error(typeof data.error === 'string' ? data.error : typeof data.detail === 'string' ? data.detail : `Request failed (${res.status})`);
  }
  return data as T;
}

export const api = {
  health: () => request<HealthResponse>('/api/health'),
  modelStatus: () => request<ModelStatusResponse>('/api/model/status'),
  activateModel: (version: string) =>
    request<{ ok: boolean; activeModelVersion: string }>('/api/model/activate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ version }),
    }),
  evaluateModel: () =>
    request<{ ok: boolean; version: string }>('/api/model/evaluate', { method: 'POST' }),

  gestureLibrary: () => request<{ gestures: GestureItem[] }>('/api/gesture/library'),
  addGesture: (payload: { name: string; category: string; description: string; isDynamic: boolean }) =>
    request<{ ok: boolean; gesture: GestureItem }>('/api/gesture/add', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  collectSample: (payload: {
    gestureName: string;
    category: string;
    frames: HandDetection[][];
    isDynamic: boolean;
    groupId?: string;
    thumbnailDataUrl?: string;
    autoRetrain?: boolean;
  }) =>
    request<{
      ok: boolean;
      sampleId: number;
      frameCount: number;
      thumbnailUrl: string | null;
      autoTrained?: boolean;
      activeModelVersion?: string | null;
      recognitionMode?: 'trained_model' | 'sample_match';
      hasDynamicSamples?: boolean;
    }>('/api/gesture/collect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  gestureSamples: (name: string) =>
    request<{ samples: CollectedSampleItem[] }>(`/api/gesture/samples/${encodeURIComponent(name)}`),
  deleteSample: (id: number) =>
    request<{ ok: boolean; cloudId?: string | null; alreadyDeleted?: boolean }>(`/api/gesture/sample/${id}`, {
      method: 'DELETE',
    }),

  listDatasets: () => request<{ datasets: DatasetRecord[] }>('/api/dataset/list'),
  inspectDataset: (datasetId?: number) =>
    request<{ dataset: DatasetRecord | null; inspection: DatasetInspection | null }>(
      datasetId ? `/api/dataset/inspect?datasetId=${datasetId}` : '/api/dataset/inspect'
    ),
  datasetClasses: () =>
    request<{
      classes: Array<{
        name: string;
        category: string;
        total_samples: number;
        valid_samples: number;
        dynamic_samples: number;
      }>;
    }>('/api/dataset/classes'),
  uploadDataset: (formData: FormData) =>
    request<{
      ok: boolean;
      dataset: DatasetRecord;
      inspection: DatasetInspection;
      csvIngestResult?: { imported: number; skipped: number; classesFound: string[] } | null;
    }>('/api/dataset/upload', {
      method: 'POST',
      body: formData,
    }),
  inspectLocalDataset: (folderPath: string, name?: string) =>
    request<{ ok: boolean; dataset: DatasetRecord; inspection: DatasetInspection }>('/api/dataset/inspect-local', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ folderPath, name }),
    }),
  listHuggingFaceClasses: (repoId = 'Angirekula/isl-isolated-40words') =>
    request<{ ok: boolean; repoId: string; classes: string[] }>(
      `/api/dataset/huggingface/classes?repoId=${encodeURIComponent(repoId)}`
    ),
  huggingFaceStatus: () =>
    request<{
      active: boolean;
      repoId: string;
      completedFiles: number;
      totalFiles: number;
      currentClass: string;
      error: string | null;
    }>('/api/dataset/huggingface/status'),
  importHuggingFaceDataset: (payload: {
    repoId: string;
    classes: string[];
    maxPerClass: number;
    name?: string;
  }) =>
    request<{
      ok: boolean;
      dataset: DatasetRecord;
      inspection: DatasetInspection;
      downloadedVideos: number;
      downloadedJsons: number;
    }>('/api/dataset/huggingface/import', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  configureDatasetLabels: (payload: {
    datasetId: number;
    labelColumn?: string;
    fileColumn?: string;
    defaultLabel?: string;
  }) =>
    request<{ ok: boolean; inspection?: DatasetInspection; csvIngestResult?: unknown }>('/api/dataset/configure-labels', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  ingestDatasetSamples: (
    datasetId: number,
    samples: Array<{
      gestureName: string;
      sourceType: 'uploaded_image' | 'uploaded_video';
      groupId: string;
      frames: HandDetection[][];
      isValid: boolean;
    }>
  ) =>
    request<{ ok: boolean; validInserted: number; invalidRecorded: number; totalValidForDataset: number }>(
      '/api/dataset/ingest-samples',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ datasetId, samples }),
      }
    ),
  removeInvalidSamples: () => request<{ ok: boolean; removedCount: number }>('/api/dataset/remove-invalid', { method: 'POST' }),
  deleteDataset: (id: number) => request<{ ok: boolean }>(`/api/dataset/${id}`, { method: 'DELETE' }),

  startTraining: (payload: {
    algorithm: 'random_forest' | 'svm' | 'knn' | 'ensemble_voting' | 'lstm_sequence';
    selectedClasses: string[];
    datasetId?: number | null;
    valSplit: number;
    testSplit: number;
    nEstimators?: number;
    maxDepth?: number;
    epochs?: number;
    learningRate?: number;
    cParam?: number;
    kNeighbors?: number;
  }) =>
    request<{ ok: boolean; runId: number; classes: string[] }>('/api/training/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  trainingStatus: () => request<TrainingStatusResponse>('/api/training/status'),
  stopTraining: () => request<{ ok: boolean; message: string }>('/api/training/stop', { method: 'POST' }),
  trainingHistory: () => request<{ runs: TrainingRunRecord[]; models: unknown[] }>('/api/training/history'),

  predict: (frames: HandDetection[][], threshold = 0.65, source = 'conversation') =>
    request<PredictionResponse>('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ frames, threshold, source }),
    }),

  tts: (text: string, language: 'en-IN' | 'hi-IN' | 'kn-IN' = 'en-IN') =>
    request<{ ok: boolean; audioBase64: string; mimeType: string; cached?: boolean }>('/api/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, language }),
    }),

  transcribe: (audioBase64: string, mimeType: string, language: 'en-IN' | 'hi-IN' | 'kn-IN' | 'auto' = 'auto') =>
    request<{ ok: boolean; text: string }>('/api/transcribe', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ audioBase64, mimeType, language }),
    }),

  formatConversation: (payload: {
    words?: string[];
    rawText?: string;
    targetLanguage: 'en-IN' | 'hi-IN' | 'kn-IN';
    mode: 'signer_to_voice' | 'shopkeeper_to_signer';
  }) =>
    request<{ ok: boolean; spokenText?: string; englishText: string; signGloss?: string }>(
      '/api/conversation/format',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    ),

  analytics: () => request<AnalyticsResponse>('/api/analytics'),
  getSettings: () => request<{ settings: Record<string, string> }>('/api/settings'),
  saveSettings: (settings: Record<string, string | number | boolean>) =>
    request<{ ok: boolean }>('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ settings }),
    }),

  syncExportLocal: () =>
    request<{
      ok: boolean;
      gestures: Array<{
        localId: number;
        cloudId: string;
        name: string;
        category: string;
        description: string;
        isDynamic: boolean;
      }>;
      samples: Array<{
        localId: number;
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
      models: Array<{
        version: string;
        cloudId: string;
        algorithm: string;
        isActive: boolean;
        classes: string[];
      }>;
      settings: Array<{ cloudId: string; key: string; value: string }>;
      orphanedModelFile: {
        fileName: string;
        version: string;
        algorithm: string;
        classes: string[];
        sizeBytes: number;
      } | null;
    }>('/api/sync/export-local'),
  syncSamplePayload: (id: number) =>
    request<{
      ok: boolean;
      cloudId: string;
      sample: {
        localId: number;
        gestureName: string;
        category: string;
        sourceType: string;
        groupId: string;
        frameCount: number;
        isValid: boolean;
        encoding: string;
        encodedLandmarks: string;
      };
    }>(`/api/sync/sample-payload/${id}`),
  syncModelBundle: (version: string) =>
    request<{
      ok: boolean;
      cloudId: string;
      model: {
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
        encodedMetrics: string;
        chunkCount: number;
        artifactEncoding: string;
        isActive: boolean;
      };
      chunks: string[];
    }>(`/api/sync/model-bundle/${encodeURIComponent(version)}`),
  syncImportCloud: (payload: {
    gestures: Array<{
      cloudId: string;
      name: string;
      category: string;
      description: string;
      isDynamic: boolean;
    }>;
    samples: Array<{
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
    models: Array<{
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
    settings: Array<{ cloudId: string; key: string; value: string }>;
  }) =>
    request<{
      ok: boolean;
      gesturesImported: number;
      samplesImported: number;
      modelsImported: number;
      settingsImported: number;
      activeModelVersion: string | null;
      manualSampleCount: number;
    }>('/api/sync/import-cloud', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  syncMap: (entityType: string, cloudId: string, localKey: string | number) =>
    request<{ ok: boolean }>('/api/sync/map', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ entityType, cloudId, localKey }),
    }),
  syncRecoverLocalModel: () =>
    request<{ ok: boolean; version?: string; classes?: string[]; algorithm?: string; message?: string }>(
      '/api/sync/recover-local-model',
      { method: 'POST' }
    ),
};

export function getWsUrl(path: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}${path}`;
}
