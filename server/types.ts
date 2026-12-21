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

export interface SampleFeaturePayload {
  /** Single frame: [HandDetection[]] or sequence: HandDetection[][] */
  frames: HandDetection[][];
  isSequence: boolean;
}

export interface GestureRecord {
  id: number;
  name: string;
  category: string;
  description: string;
  is_dynamic: number;
  created_at: string;
  sample_count?: number;
  valid_sample_count?: number;
  training_status?: string;
  recognition_available?: boolean;
  preview_image?: string | null;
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

export interface PerClassMetric {
  label: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface EpochMetric {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  trainAcc: number;
  valAcc: number;
}

export interface FeatureGroupImportance {
  group: string;
  importance: number;
}

export interface CrossValidationSummary {
  folds: number;
  meanAccuracy: number;
  stdAccuracy: number;
}

export interface ModelMetricsSummary {
  trainAccuracy: number;
  valAccuracy: number;
  testAccuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  confusionMatrix: number[][];
  perClass: PerClassMetric[];
  epochHistory: EpochMetric[];
  inferenceLatencyMs: number;
  splitCounts: {
    train: number;
    val: number;
    test: number;
    cvFolds?: number;
    cvMeanAccuracy?: number;
    cvStdAccuracy?: number;
    featureDim?: number;
  };
  featureImportance?: FeatureGroupImportance[];
  cvSummary?: CrossValidationSummary;
}

export interface ModelRecord {
  id: number;
  version: string;
  algorithm: string;
  dataset_id: number | null;
  classes_json: string;
  train_accuracy: number;
  val_accuracy: number;
  test_accuracy: number;
  precision_score: number;
  recall_score: number;
  f1_score: number;
  confusion_matrix_json: string;
  per_class_metrics_json: string;
  epoch_history_json: string;
  inference_latency_ms: number;
  sample_counts_json: string;
  artifact_path: string;
  is_active: number;
  created_at: string;
}

export interface PredictionCandidate {
  label: string;
  confidence: number;
}

export interface PredictionResult {
  gesture: string | null;
  confidence: number;
  top3: PredictionCandidate[];
  status: 'recognized' | 'low_confidence' | 'no_hands' | 'model_unavailable';
  latencyMs: number;
  handsDetected: string[];
  modelVersion: string | null;
  algorithm: string | null;
}
