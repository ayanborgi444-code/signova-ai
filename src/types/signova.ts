export type NavPageId =
  | 'conversation'
  | 'training'
  | 'dataset'
  | 'library'
  | 'analytics';

export interface LandmarkPoint {
  x: number;
  y: number;
  z: number;
}

export interface HandDetection {
  handedness: 'Left' | 'Right';
  score: number;
  landmarks: LandmarkPoint[];
}

export interface HealthResponse {
  status: string;
  engine: string;
  sqliteConnected: boolean;
  modelLoaded: boolean;
  activeModelVersion: string | null;
  timestamp: string;
}

export interface ModelStatusResponse {
  trained: boolean;
  status: string;
  loadedInMemory: boolean;
  manualClasses?: string[];
  manualSampleCount?: number;
  hasDynamicSamples?: boolean;
  canPredict?: boolean;
  model: {
    id: number;
    version: string;
    algorithm: string;
    classes: string[];
    trainAccuracy: number;
    valAccuracy: number;
    testAccuracy: number;
    precision: number;
    recall: number;
    f1Score: number;
    inferenceLatencyMs: number;
    createdAt: string;
  } | null;
}

export interface GestureItem {
  id: number;
  name: string;
  category: string;
  description: string;
  is_dynamic: number;
  created_at: string;
  sample_count: number;
  valid_sample_count: number;
  training_status: 'trained' | 'ready_to_train' | 'no_samples';
  recognition_available: boolean;
  recognition_mode?: 'trained_model' | 'sample_match' | 'none';
  preview_image: string | null;
}

export interface CollectedSampleItem {
  id: number;
  gesture_name: string;
  category: string;
  source_type: string;
  group_id: string;
  frame_count: number;
  thumbnailUrl: string | null;
  is_valid: number;
  created_at: string;
}

export interface DatasetMediaItem {
  relativePath: string;
  absolutePath: string;
  mediaType: 'image' | 'video' | 'csv';
  inferredLabel: string | null;
  splitHint: string | null;
  signerId?: string | null;
  sizeBytes: number;
}

export interface DatasetInspection {
  detectedStructure: string;
  needsLabelConfiguration: boolean;
  totalFiles: number;
  imageFiles: number;
  videoFiles: number;
  csvFiles: number;
  jsonFiles?: number;
  missingOrEmptyFiles: number;
  classes: Record<string, number>;
  csvPreviewColumns: string[];
  sampleMediaItems: DatasetMediaItem[];
  notes: string[];
}

export interface DatasetRecord {
  id: number;
  name: string;
  source_format: string;
  root_path: string;
  total_files: number;
  class_count: number;
  sample_count: number;
  structure_json: string;
  label_mapping_json: string;
  status: string;
  created_at: string;
}

export interface TrainingStatusResponse {
  runId: number | null;
  status: 'idle' | 'running' | 'completed' | 'stopped' | 'failed';
  algorithm: string;
  progress: number;
  stage: string;
  logs: string[];
  error: string | null;
  activeModelVersion: string | null;
}

export interface TrainingRunRecord {
  id: number;
  status: string;
  algorithm: string;
  dataset_id: number | null;
  progress: number;
  current_stage: string;
  logs_json: string;
  config_json: string;
  model_id: number | null;
  error_message: string | null;
  started_at: string;
  finished_at: string | null;
}

export interface PredictionCandidate {
  label: string;
  confidence: number;
}

export interface PredictionResponse {
  gesture: string | null;
  rawTopGesture?: string;
  confidence: number;
  top3: PredictionCandidate[];
  status: 'recognized' | 'low_confidence' | 'no_hands' | 'model_unavailable';
  latencyMs: number;
  handsDetected: string[];
  modelVersion: string | null;
  algorithm: string | null;
}

export interface AnalyticsResponse {
  evaluated: boolean;
  activeModel: {
    id: number;
    version: string;
    algorithm: string;
    classes: string[];
    trainAccuracy: number;
    valAccuracy: number;
    testAccuracy: number;
    precision: number;
    recall: number;
    f1Score: number;
    confusionMatrix: number[][];
    perClass: Array<{
      label: string;
      precision: number;
      recall: number;
      f1: number;
      support: number;
    }>;
    epochHistory: Array<{
      epoch: number;
      trainLoss: number;
      valLoss: number;
      trainAcc: number;
      valAcc: number;
    }>;
    inferenceLatencyMs: number;
    splitCounts: {
      train?: number;
      val?: number;
      test?: number;
      cvFolds?: number;
      cvMeanAccuracy?: number;
      cvStdAccuracy?: number;
      featureDim?: number;
    };
    featureImportance?: Array<{
      group: string;
      importance: number;
    }>;
    createdAt: string;
  } | null;
  models: Array<{
    id: number;
    version: string;
    algorithm: string;
    trainAccuracy: number;
    valAccuracy: number;
    testAccuracy: number;
    precision: number;
    recall: number;
    f1Score: number;
    inferenceLatencyMs: number;
    isActive: boolean;
    createdAt: string;
  }>;
}

export interface NotificationItem {
  id: string;
  title: string;
  detail: string;
  level: 'info' | 'success' | 'warning' | 'error';
  time: string;
}
