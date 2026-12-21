import fs from 'node:fs';
import path from 'node:path';
import type {
  CrossValidationSummary,
  EpochMetric,
  FeatureGroupImportance,
  HandDetection,
  LandmarkPoint,
  ModelMetricsSummary,
  PerClassMetric,
  PredictionCandidate,
} from './types.ts';

export const STATIC_FEATURE_DIM = 126; // 21*3 Left + 21*3 Right
export const SEQUENCE_AGG_DIM = 252; // 126 mean pose + 126 mean absolute velocity
export const ML_FEATURE_DIM = 292; // 126 meanPose + 126 meanVel + 34 shapeDescriptor + 6 wristDisplacement

export interface StandardScaler {
  mean: number[];
  std: number[];
}

export function fitStandardScaler(X: number[][]): StandardScaler {
  if (!X || X.length === 0) return { mean: [], std: [] };
  const dim = X[0].length;
  const mean = new Array<number>(dim).fill(0);
  const std = new Array<number>(dim).fill(1);
  const n = X.length;

  for (const row of X) {
    for (let j = 0; j < dim; j++) mean[j] += row[j] / n;
  }
  for (let j = 0; j < dim; j++) {
    let varSum = 0;
    for (let i = 0; i < n; i++) {
      const d = X[i][j] - mean[j];
      varSum += d * d;
    }
    const s = Math.sqrt(varSum / Math.max(1, n));
    std[j] = s > 1e-4 ? s : 1;
  }
  return { mean, std };
}

export function applyStandardScalerVec(x: number[], scaler?: StandardScaler): number[] {
  if (!scaler || scaler.mean.length !== x.length) return x;
  const out = new Array<number>(x.length);
  for (let j = 0; j < x.length; j++) {
    const val = (x[j] - scaler.mean[j]) / scaler.std[j];
    out[j] = Math.max(-8, Math.min(8, val));
  }
  return out;
}

/**
 * Normalizes a single frame of 0-2 hands into a canonical 126-D vector:
 * - Left hand occupies [0..62]
 * - Right hand occupies [63..125]
 * Each hand is centered at wrist (landmark 0) and scaled by max L2 distance from wrist.
 */
export function extractFrameVector(hands: HandDetection[]): number[] {
  const vec = new Array<number>(STATIC_FEATURE_DIM).fill(0);
  if (!hands || hands.length === 0) return vec;

  for (const hand of hands) {
    if (!hand.landmarks || hand.landmarks.length < 21) continue;
    const wrist = hand.landmarks[0];
    let maxDist = 1e-6;
    const centered: LandmarkPoint[] = [];

    for (let i = 0; i < 21; i++) {
      const p = hand.landmarks[i];
      const dx = p.x - wrist.x;
      const dy = p.y - wrist.y;
      const dz = (p.z ?? 0) - (wrist.z ?? 0);
      const dist = Math.hypot(dx, dy, dz);
      if (dist > maxDist) maxDist = dist;
      centered.push({ x: dx, y: dy, z: dz });
    }

    const offset = hand.handedness === 'Left' ? 0 : 63;
    for (let i = 0; i < 21; i++) {
      vec[offset + i * 3] = centered[i].x / maxDist;
      vec[offset + i * 3 + 1] = centered[i].y / maxDist;
      vec[offset + i * 3 + 2] = centered[i].z / maxDist;
    }
  }
  return vec;
}

/**
 * Converts a frame sequence (1 or more frames) into a 252-D feature vector
 * combining mean spatial pose (126) and mean temporal frame-to-frame motion (126).
 */
export function extractSummaryVector(frames: HandDetection[][]): number[] {
  if (!frames || frames.length === 0) {
    return new Array<number>(SEQUENCE_AGG_DIM).fill(0);
  }
  const frameVecs = frames.map((f) => extractFrameVector(f));
  const meanPose = new Array<number>(STATIC_FEATURE_DIM).fill(0);
  const meanVel = new Array<number>(STATIC_FEATURE_DIM).fill(0);

  for (const fv of frameVecs) {
    for (let i = 0; i < STATIC_FEATURE_DIM; i++) {
      meanPose[i] += fv[i] / frameVecs.length;
    }
  }

  if (frameVecs.length > 1) {
    const steps = frameVecs.length - 1;
    for (let t = 1; t < frameVecs.length; t++) {
      for (let i = 0; i < STATIC_FEATURE_DIM; i++) {
        meanVel[i] += Math.abs(frameVecs[t][i] - frameVecs[t - 1][i]) / steps;
      }
    }
  }

  return [...meanPose, ...meanVel];
}

/**
 * Rich 292-D engineered ML feature vector combining:
 * - [0..125] Mean canonical 3D landmark pose
 * - [126..251] Mean temporal velocity
 * - [252..285] Mean 34-D rotation/scale-invariant geometric handshape (curls, spreads, palm angles)
 * - [286..291] Net Left/Right wrist trajectory displacement across sequence
 */
export function extractMLFeatureVector(frames: HandDetection[][]): number[] {
  const base252 = extractSummaryVector(frames);
  if (!frames || frames.length === 0) {
    return [...base252, ...new Array<number>(40).fill(0)];
  }
  const meanShape = new Array<number>(34).fill(0);
  for (const f of frames) {
    const s = extractShapeDescriptor(f);
    for (let i = 0; i < 34; i++) meanShape[i] += s[i] / frames.length;
  }
  const wristDisp = new Array<number>(6).fill(0);
  if (frames.length > 1) {
    const traj = extractWristTrajectory(frames, Math.min(16, frames.length));
    if (traj.length >= 2) {
      const first = traj[0];
      const last = traj[traj.length - 1];
      for (let i = 0; i < 6; i++) wristDisp[i] = last[i] - first[i];
    }
  }
  return [...base252, ...meanShape, ...wristDisp];
}

export function extractSequenceVectors(frames: HandDetection[][], targetLen = 16): number[][] {
  if (!frames || frames.length === 0) {
    return Array.from({ length: targetLen }, () => new Array<number>(STATIC_FEATURE_DIM).fill(0));
  }
  const raw = frames.map((f) => extractFrameVector(f));
  if (raw.length === targetLen) return raw;
  const resampled: number[][] = [];
  for (let i = 0; i < targetLen; i++) {
    const srcIdx = Math.min(raw.length - 1, Math.floor((i * raw.length) / targetLen));
    resampled.push(raw[srcIdx]);
  }
  return resampled;
}

export interface TrainingSampleItem {
  id: number;
  label: string;
  groupId: string;
  summaryVec: number[];
  mlVec?: number[];
  seqVecs: number[][];
}

export interface SplitResult {
  train: TrainingSampleItem[];
  val: TrainingSampleItem[];
  test: TrainingSampleItem[];
}

function seededRandom(seed: number): () => number {
  let s = seed % 2147483647;
  if (s <= 0) s += 2147483646;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

/**
 * Group-aware stratified split so frames/samples sharing a groupId (same video/recording)
 * never leak across train, val, and test splits.
 */
export function splitDatasetNoLeakage(
  items: TrainingSampleItem[],
  valRatio = 0.15,
  testRatio = 0.15,
  seed = 42
): SplitResult {
  const rng = seededRandom(seed);
  const byLabel = new Map<string, Map<string, TrainingSampleItem[]>>();

  for (const item of items) {
    if (!byLabel.has(item.label)) byLabel.set(item.label, new Map());
    const grpMap = byLabel.get(item.label)!;
    if (!grpMap.has(item.groupId)) grpMap.set(item.groupId, []);
    grpMap.get(item.groupId)!.push(item);
  }

  const train: TrainingSampleItem[] = [];
  const val: TrainingSampleItem[] = [];
  const test: TrainingSampleItem[] = [];

  for (const [, grpMap] of byLabel.entries()) {
    const groups = Array.from(grpMap.values());
    // Shuffle groups deterministically
    for (let i = groups.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [groups[i], groups[j]] = [groups[j], groups[i]];
    }

    if (groups.length >= 4) {
      const nTest = Math.max(1, Math.round(groups.length * testRatio));
      const nVal = Math.max(1, Math.round(groups.length * valRatio));
      const nTrain = Math.max(1, groups.length - nTest - nVal);

      groups.slice(0, nTrain).forEach((g) => train.push(...g));
      groups.slice(nTrain, nTrain + nVal).forEach((g) => val.push(...g));
      groups.slice(nTrain + nVal).forEach((g) => test.push(...g));
    } else if (groups.length === 3) {
      // Keep 2 distinct groups in train so small 3-sample classes stay well represented
      train.push(...groups[0], ...groups[1]);
      test.push(...groups[2]);
    } else {
      // Fallback when fewer than 3 distinct groupIds exist for a class
      const flat = groups.flat();
      for (let i = flat.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [flat[i], flat[j]] = [flat[j], flat[i]];
      }
      if (flat.length >= 4) {
        const nTest = Math.max(1, Math.round(flat.length * testRatio));
        const nVal = Math.max(1, Math.round(flat.length * valRatio));
        const nTrain = Math.max(1, flat.length - nTest - nVal);
        train.push(...flat.slice(0, nTrain));
        val.push(...flat.slice(nTrain, nTrain + nVal));
        test.push(...flat.slice(nTrain + nVal));
      } else if (flat.length === 3) {
        train.push(flat[0], flat[1]);
        test.push(flat[2]);
      } else {
        train.push(...flat);
      }
    }
  }

  // Ensure val and test are non-empty if overall samples allow
  if (test.length === 0 && train.length > 3) {
    test.push(train.pop()!);
  }
  if (val.length === 0 && train.length > 3) {
    val.push(train.pop()!);
  }

  return { train, val, test };
}

// ============================================================
// 1. RANDOM FOREST CLASSIFIER (Real CART Gini Ensemble)
// ============================================================
interface DecisionNode {
  featureIndex?: number;
  threshold?: number;
  left?: DecisionNode;
  right?: DecisionNode;
  probs?: number[];
}

export interface SerializedRandomForest {
  algorithm: 'random_forest';
  classes: string[];
  nEstimators: number;
  maxDepth: number;
  trees: DecisionNode[];
  featureDim?: number;
  scaler?: StandardScaler;
  featureImportance?: FeatureGroupImportance[];
}

function giniCounts(counts: number[], total: number): number {
  if (total === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < counts.length; i++) {
    const p = counts[i] / total;
    sumSq += p * p;
  }
  return 1 - sumSq;
}

function summarizeFeatureGroups(rawImportances: number[], dim: number): FeatureGroupImportance[] {
  const sumRange = (start: number, end: number) => {
    let acc = 0;
    for (let i = start; i < Math.min(end, rawImportances.length); i++) acc += rawImportances[i];
    return acc;
  };
  const gPose = sumRange(0, 126);
  const gVel = sumRange(126, 252);
  const gShape = dim >= 286 ? sumRange(252, 286) : 0;
  const gTraj = dim >= 292 ? sumRange(286, 292) : 0;
  const total = gPose + gVel + gShape + gTraj || 1;
  const items: FeatureGroupImportance[] = [
    { group: 'Spatial 3D Landmarks', importance: Number((gPose / total).toFixed(4)) },
    { group: 'Temporal Velocity', importance: Number((gVel / total).toFixed(4)) },
  ];
  if (dim >= 286) {
    items.push({ group: 'Curl Angles & Spread', importance: Number((gShape / total).toFixed(4)) });
  }
  if (dim >= 292) {
    items.push({ group: 'Wrist Trajectory', importance: Number((gTraj / total).toFixed(4)) });
  }
  return items;
}

function buildDecisionTree(
  X: number[][],
  y: number[],
  indices: number[],
  numClasses: number,
  depth: number,
  maxDepth: number,
  minSamplesLeaf: number,
  mTry: number,
  rng: () => number,
  importances?: number[],
  totalRootSamples?: number
): DecisionNode {
  const counts = new Array<number>(numClasses).fill(0);
  for (const idx of indices) counts[y[idx]]++;

  const total = indices.length;
  const probs = counts.map((c) => c / Math.max(1, total));
  const pure = counts.some((c) => c === total);

  if (depth >= maxDepth || total < minSamplesLeaf * 2 || pure) {
    return { probs };
  }

  const dim = X[0].length;
  // Filter to features that vary across the current node's samples so sparse/static dimensions don't stall splits
  const activeFeatures: number[] = [];
  for (let f = 0; f < dim; f++) {
    let minV = X[indices[0]][f];
    let maxV = minV;
    for (let k = 1; k < indices.length; k++) {
      const v = X[indices[k]][f];
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    if (maxV - minV > 1e-7) {
      activeFeatures.push(f);
    }
  }
  if (activeFeatures.length === 0) {
    return { probs };
  }

  // Pick random feature subset from active varying features
  const candidateFeatures: number[] = [];
  const used = new Set<number>();
  const targetK = Math.min(mTry, activeFeatures.length);
  while (candidateFeatures.length < targetK) {
    const f = activeFeatures[Math.floor(rng() * activeFeatures.length)];
    if (!used.has(f)) {
      used.add(f);
      candidateFeatures.push(f);
    }
  }

  let bestGini = Infinity;
  let bestFeature = -1;
  let bestThreshold = 0;
  const parentGini = giniCounts(counts, total);

  for (const f of candidateFeatures) {
    // Sort indices along feature f
    const vals = indices.map((idx) => ({ idx, val: X[idx][f], cls: y[idx] }));
    vals.sort((a, b) => a.val - b.val);

    const leftCounts = new Array<number>(numClasses).fill(0);
    const rightCounts = [...counts];

    // Evaluate quantile split candidates (up to 24 thresholds per feature for speed)
    const step = Math.max(1, Math.floor(vals.length / 24));
    let ptr = 0;
    for (let i = 0; i < vals.length - 1; i++) {
      leftCounts[vals[i].cls]++;
      rightCounts[vals[i].cls]--;
      ptr++;

      if (vals[i].val === vals[i + 1].val) continue;
      if (ptr % step !== 0 && vals.length > 32) continue;

      const leftTotal = i + 1;
      const rightTotal = vals.length - leftTotal;
      if (leftTotal < minSamplesLeaf || rightTotal < minSamplesLeaf) continue;

      const weightedGini =
        (leftTotal / total) * giniCounts(leftCounts, leftTotal) +
        (rightTotal / total) * giniCounts(rightCounts, rightTotal);

      if (weightedGini < bestGini) {
        bestGini = weightedGini;
        bestFeature = f;
        bestThreshold = (vals[i].val + vals[i + 1].val) / 2;
      }
    }
  }

  if (bestFeature === -1) {
    return { probs };
  }

  if (importances && totalRootSamples && totalRootSamples > 0) {
    const gain = Math.max(0, (total / totalRootSamples) * (parentGini - bestGini));
    importances[bestFeature] = (importances[bestFeature] ?? 0) + gain;
  }

  const leftIndices: number[] = [];
  const rightIndices: number[] = [];
  for (const idx of indices) {
    if (X[idx][bestFeature] <= bestThreshold) leftIndices.push(idx);
    else rightIndices.push(idx);
  }

  if (leftIndices.length === 0 || rightIndices.length === 0) {
    return { probs };
  }

  return {
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: buildDecisionTree(
      X,
      y,
      leftIndices,
      numClasses,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      mTry,
      rng,
      importances,
      totalRootSamples
    ),
    right: buildDecisionTree(
      X,
      y,
      rightIndices,
      numClasses,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      mTry,
      rng,
      importances,
      totalRootSamples
    ),
  };
}

function predictTreeProbs(node: DecisionNode, x: number[]): number[] {
  let curr: DecisionNode = node;
  while (curr.featureIndex !== undefined && curr.threshold !== undefined && curr.left && curr.right) {
    curr = x[curr.featureIndex] <= curr.threshold ? curr.left : curr.right;
  }
  return curr.probs || [];
}

export async function trainRandomForest(
  X: number[][],
  y: number[],
  classes: string[],
  options: { nEstimators: number; maxDepth: number; minSamplesLeaf?: number; useScaler?: boolean },
  onProgress?: (pct: number, msg: string) => void,
  shouldStop?: () => boolean
): Promise<SerializedRandomForest> {
  const rng = seededRandom(1337);
  const nEstimators = Math.max(5, Math.min(120, options.nEstimators));
  const maxDepth = Math.max(3, Math.min(20, options.maxDepth));
  const minSamplesLeaf = options.minSamplesLeaf ?? 1;
  const dim = X[0].length;
  const scaler = options.useScaler !== false ? fitStandardScaler(X) : undefined;
  const XScaled = scaler ? X.map((row) => applyStandardScalerVec(row, scaler)) : X;
  const mTry = Math.max(8, Math.floor(Math.sqrt(dim) * 1.4));
  const trees: DecisionNode[] = [];
  const rawImportances = new Array<number>(dim).fill(0);

  // Index samples per class for stratified bootstrap so small classes are never omitted
  const classBuckets = new Map<number, number[]>();
  for (let i = 0; i < y.length; i++) {
    if (!classBuckets.has(y[i])) classBuckets.set(y[i], []);
    classBuckets.get(y[i])!.push(i);
  }
  const bucketList = Array.from(classBuckets.values());

  for (let t = 0; t < nEstimators; t++) {
    if (shouldStop && shouldStop()) {
      throw new Error('Training stopped by user');
    }
    const bootIndices: number[] = [];
    for (const bucket of bucketList) {
      bootIndices.push(bucket[Math.floor(rng() * bucket.length)]);
    }
    while (bootIndices.length < XScaled.length) {
      bootIndices.push(Math.floor(rng() * XScaled.length));
    }
    const tree = buildDecisionTree(
      XScaled,
      y,
      bootIndices,
      classes.length,
      0,
      maxDepth,
      minSamplesLeaf,
      mTry,
      rng,
      rawImportances,
      XScaled.length
    );
    trees.push(tree);

    if (onProgress && (t % 3 === 0 || t === nEstimators - 1)) {
      const pct = Math.round(((t + 1) / nEstimators) * 100);
      onProgress(pct, `Trained CART decision tree ${t + 1}/${nEstimators}`);
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  return {
    algorithm: 'random_forest',
    classes,
    nEstimators,
    maxDepth,
    trees,
    featureDim: dim,
    scaler,
    featureImportance: summarizeFeatureGroups(rawImportances, dim),
  };
}

export function predictRandomForestProbs(model: SerializedRandomForest, x: number[]): number[] {
  const scaled = applyStandardScalerVec(x, model.scaler);
  const sums = new Array<number>(model.classes.length).fill(0);
  for (const tree of model.trees) {
    const p = predictTreeProbs(tree, scaled);
    for (let c = 0; c < sums.length; c++) {
      sums[c] += p[c] ?? 0;
    }
  }
  const n = Math.max(1, model.trees.length);
  return sums.map((v) => v / n);
}

// ============================================================
// 2. RBF-KERNEL APPROXIMATED MULTI-CLASS SVM
// ============================================================
export interface SerializedSVM {
  algorithm: 'svm';
  classes: string[];
  rffWeights: number[][]; // [rffDim][inputDim]
  rffBiases: number[]; // [rffDim]
  weights: number[][]; // [numClasses][rffDim]
  biases: number[]; // [numClasses]
  gamma: number;
  featureDim?: number;
  scaler?: StandardScaler;
}

function projectRFF(x: number[], rffWeights: number[][], rffBiases: number[]): number[] {
  const D = rffWeights.length;
  const scale = Math.sqrt(2 / D);
  const z = new Array<number>(D);
  for (let i = 0; i < D; i++) {
    let dot = rffBiases[i];
    const w = rffWeights[i];
    for (let j = 0; j < x.length; j++) {
      dot += w[j] * x[j];
    }
    z[i] = scale * Math.cos(dot);
  }
  return z;
}

function softmax(logits: number[]): number[] {
  let maxVal = -Infinity;
  for (const v of logits) if (v > maxVal) maxVal = v;
  const exps = logits.map((v) => Math.exp(Math.max(-30, Math.min(30, v - maxVal))));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

export async function trainSVM(
  X: number[][],
  y: number[],
  XVal: number[][],
  yVal: number[],
  classes: string[],
  options: { epochs: number; cParam: number; gamma?: number; useScaler?: boolean; rffDim?: number },
  onProgress?: (pct: number, epochMetric: EpochMetric, msg: string) => void,
  shouldStop?: () => boolean
): Promise<{ model: SerializedSVM; history: EpochMetric[] }> {
  const rng = seededRandom(2026);
  const inputDim = X[0].length;
  const scaler = options.useScaler !== false ? fitStandardScaler(X) : undefined;
  const XScaled = scaler ? X.map((row) => applyStandardScalerVec(row, scaler)) : X;
  const XValScaled = scaler ? XVal.map((row) => applyStandardScalerVec(row, scaler)) : XVal;

  const rffDim = options.rffDim ?? 256;
  // Scale gamma inversely to feature dimension when using standardized features
  const defaultGamma = scaler ? Math.min(0.25, 4.0 / Math.max(32, inputDim)) : 0.35;
  const gamma = options.gamma ?? defaultGamma;
  const std = Math.sqrt(2 * gamma);

  const rffWeights: number[][] = Array.from({ length: rffDim }, () =>
    Array.from({ length: inputDim }, () => {
      // Box-Muller Gaussian
      const u1 = Math.max(1e-7, rng());
      const u2 = rng();
      return std * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    })
  );
  const rffBiases: number[] = Array.from({ length: rffDim }, () => rng() * 2 * Math.PI);

  const Z = XScaled.map((x) => projectRFF(x, rffWeights, rffBiases));
  const ZVal = XValScaled.map((x) => projectRFF(x, rffWeights, rffBiases));

  const K = classes.length;
  const weights: number[][] = Array.from({ length: K }, () => new Array<number>(rffDim).fill(0));
  const biases: number[] = new Array<number>(K).fill(0);

  const epochs = Math.max(10, Math.min(150, options.epochs));
  const reg = 1 / Math.max(0.05, options.cParam * XScaled.length);
  const history: EpochMetric[] = [];
  const order = Array.from({ length: Z.length }, (_, i) => i);

  for (let ep = 1; ep <= epochs; ep++) {
    if (shouldStop && shouldStop()) throw new Error('Training stopped by user');
    const lr = 0.16 / (1 + 0.04 * ep);

    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }

    let totalLoss = 0;
    let trainCorrect = 0;

    for (const idx of order) {
      const z = Z[idx];
      const target = y[idx];
      const scores = new Array<number>(K);
      for (let c = 0; c < K; c++) {
        let s = biases[c];
        const w = weights[c];
        for (let d = 0; d < rffDim; d++) s += w[d] * z[d];
        scores[c] = s;
      }

      // Multi-class Softmax + L2 margin optimization
      let predClass = 0;
      for (let c = 1; c < K; c++) if (scores[c] > scores[predClass]) predClass = c;
      if (predClass === target) trainCorrect++;

      const probs = softmax(scores);
      totalLoss += -Math.log(Math.max(1e-7, probs[target]));

      for (let c = 0; c < K; c++) {
        const grad = probs[c] - (c === target ? 1 : 0);
        const w = weights[c];
        for (let d = 0; d < rffDim; d++) {
          w[d] -= lr * (grad * z[d] + reg * w[d]);
        }
        biases[c] -= lr * grad;
      }
    }

    // Validation evaluation
    let valLoss = 0;
    let valCorrect = 0;
    for (let i = 0; i < ZVal.length; i++) {
      const z = ZVal[i];
      const target = yVal[i];
      const scores = weights.map((w, c) => {
        let s = biases[c];
        for (let d = 0; d < rffDim; d++) s += w[d] * z[d];
        return s;
      });
      const probs = softmax(scores);
      valLoss += -Math.log(Math.max(1e-7, probs[target]));
      let pred = 0;
      for (let c = 1; c < K; c++) if (probs[c] > probs[pred]) pred = c;
      if (pred === target) valCorrect++;
    }

    const metric: EpochMetric = {
      epoch: ep,
      trainLoss: Number((totalLoss / Math.max(1, Z.length)).toFixed(4)),
      valLoss: Number((valLoss / Math.max(1, ZVal.length)).toFixed(4)),
      trainAcc: Number((trainCorrect / Math.max(1, Z.length)).toFixed(4)),
      valAcc: Number((valCorrect / Math.max(1, ZVal.length)).toFixed(4)),
    };
    history.push(metric);

    if (onProgress && (ep % 2 === 0 || ep === epochs)) {
      onProgress(Math.round((ep / epochs) * 100), metric, `RBF-SVM optimization epoch ${ep}/${epochs}`);
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  return {
    model: {
      algorithm: 'svm',
      classes,
      rffWeights,
      rffBiases,
      weights,
      biases,
      gamma,
      featureDim: inputDim,
      scaler,
    },
    history,
  };
}

export function predictSVMProbs(model: SerializedSVM, x: number[]): number[] {
  const scaled = applyStandardScalerVec(x, model.scaler);
  const z = projectRFF(scaled, model.rffWeights, model.rffBiases);
  const scores = model.weights.map((w, c) => {
    let s = model.biases[c];
    for (let d = 0; d < z.length; d++) s += w[d] * z[d];
    return s;
  });
  return softmax(scores);
}

// ============================================================
// 3. SEQUENTIAL RECURRENT NEURAL CLASSIFIER (Dynamic Gestures)
// ============================================================
export interface SerializedSequenceModel {
  algorithm: 'lstm_sequence';
  classes: string[];
  inputDim: number;
  hiddenDim: number;
  wIn: number[][]; // [hiddenDim][inputDim]
  wRec: number[][]; // [hiddenDim][hiddenDim]
  bHid: number[]; // [hiddenDim]
  wOut: number[][]; // [numClasses][hiddenDim]
  bOut: number[]; // [numClasses]
}

export async function trainSequenceModel(
  seqs: number[][][],
  y: number[],
  seqsVal: number[][][],
  yVal: number[],
  classes: string[],
  options: { epochs: number; learningRate: number; hiddenDim?: number },
  onProgress?: (pct: number, epochMetric: EpochMetric, msg: string) => void,
  shouldStop?: () => boolean
): Promise<{ model: SerializedSequenceModel; history: EpochMetric[] }> {
  const rng = seededRandom(4096);
  const inputDim = STATIC_FEATURE_DIM;
  const hiddenDim = options.hiddenDim ?? 48;
  const K = classes.length;

  const initScaleIn = Math.sqrt(2 / (inputDim + hiddenDim));
  const initScaleRec = 1 / Math.sqrt(hiddenDim);
  const initScaleOut = Math.sqrt(2 / (hiddenDim + K));

  const wIn: number[][] = Array.from({ length: hiddenDim }, () =>
    Array.from({ length: inputDim }, () => (rng() * 2 - 1) * initScaleIn)
  );
  const wRec: number[][] = Array.from({ length: hiddenDim }, () =>
    Array.from({ length: hiddenDim }, () => (rng() * 2 - 1) * initScaleRec)
  );
  const bHid = new Array<number>(hiddenDim).fill(0);
  const wOut: number[][] = Array.from({ length: K }, () =>
    Array.from({ length: hiddenDim }, () => (rng() * 2 - 1) * initScaleOut)
  );
  const bOut = new Array<number>(K).fill(0);

  const epochs = Math.max(10, Math.min(120, options.epochs));
  const lrBase = Math.max(0.001, Math.min(0.1, options.learningRate));
  const history: EpochMetric[] = [];
  const order = Array.from({ length: seqs.length }, (_, i) => i);

  const forwardSeq = (seq: number[][]) => {
    const T = seq.length;
    const states: number[][] = [];
    let hPrev = new Array<number>(hiddenDim).fill(0);
    for (let t = 0; t < T; t++) {
      const xt = seq[t];
      const hNext = new Array<number>(hiddenDim);
      for (let i = 0; i < hiddenDim; i++) {
        let sum = bHid[i];
        const wi = wIn[i];
        const wr = wRec[i];
        for (let j = 0; j < inputDim; j++) sum += wi[j] * xt[j];
        for (let j = 0; j < hiddenDim; j++) sum += wr[j] * hPrev[j];
        // Residual leaky tanh state for stable gradient flow
        hNext[i] = 0.75 * Math.tanh(sum) + 0.25 * hPrev[i];
      }
      states.push(hNext);
      hPrev = hNext;
    }
    const lastH = states[states.length - 1];
    const logits = wOut.map((wo, c) => {
      let s = bOut[c];
      for (let i = 0; i < hiddenDim; i++) s += wo[i] * lastH[i];
      return s;
    });
    return { states, probs: softmax(logits) };
  };

  for (let ep = 1; ep <= epochs; ep++) {
    if (shouldStop && shouldStop()) throw new Error('Training stopped by user');
    const lr = lrBase / (1 + 0.02 * ep);

    for (let i = order.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [order[i], order[j]] = [order[j], order[i]];
    }

    let trainLoss = 0;
    let trainCorrect = 0;

    for (const idx of order) {
      const seq = seqs[idx];
      const target = y[idx];
      const { states, probs } = forwardSeq(seq);
      trainLoss += -Math.log(Math.max(1e-7, probs[target]));

      let pred = 0;
      for (let c = 1; c < K; c++) if (probs[c] > probs[pred]) pred = c;
      if (pred === target) trainCorrect++;

      const dLogits = probs.map((p, c) => p - (c === target ? 1 : 0));
      const lastH = states[states.length - 1];
      const dh = new Array<number>(hiddenDim).fill(0);

      for (let c = 0; c < K; c++) {
        const g = dLogits[c];
        for (let i = 0; i < hiddenDim; i++) {
          dh[i] += wOut[c][i] * g;
          wOut[c][i] -= lr * (g * lastH[i] + 1e-4 * wOut[c][i]);
        }
        bOut[c] -= lr * g;
      }

      // Truncated BPTT over last up to 8 frames
      let dhNext = dh;
      const startT = Math.max(0, seq.length - 8);
      for (let t = seq.length - 1; t >= startT; t--) {
        const hCurr = states[t];
        const hPrev = t > 0 ? states[t - 1] : new Array<number>(hiddenDim).fill(0);
        const xt = seq[t];
        const dhPrev = new Array<number>(hiddenDim).fill(0);

        for (let i = 0; i < hiddenDim; i++) {
          const tanhPart = (hCurr[i] - 0.25 * hPrev[i]) / 0.75;
          const dtanh = Math.max(-5, Math.min(5, dhNext[i])) * 0.75 * (1 - tanhPart * tanhPart);
          for (let j = 0; j < inputDim; j++) {
            wIn[i][j] -= lr * (dtanh * xt[j] + 1e-4 * wIn[i][j]);
          }
          for (let j = 0; j < hiddenDim; j++) {
            dhPrev[j] += wRec[i][j] * dtanh + 0.25 * (i === j ? dhNext[i] : 0);
            wRec[i][j] -= lr * (dtanh * hPrev[j] + 1e-4 * wRec[i][j]);
          }
          bHid[i] -= lr * dtanh;
        }
        dhNext = dhPrev;
      }
    }

    let valLoss = 0;
    let valCorrect = 0;
    for (let i = 0; i < seqsVal.length; i++) {
      const { probs } = forwardSeq(seqsVal[i]);
      valLoss += -Math.log(Math.max(1e-7, probs[yVal[i]]));
      let pred = 0;
      for (let c = 1; c < K; c++) if (probs[c] > probs[pred]) pred = c;
      if (pred === yVal[i]) valCorrect++;
    }

    const metric: EpochMetric = {
      epoch: ep,
      trainLoss: Number((trainLoss / Math.max(1, seqs.length)).toFixed(4)),
      valLoss: Number((valLoss / Math.max(1, seqsVal.length)).toFixed(4)),
      trainAcc: Number((trainCorrect / Math.max(1, seqs.length)).toFixed(4)),
      valAcc: Number((valCorrect / Math.max(1, seqsVal.length)).toFixed(4)),
    };
    history.push(metric);

    if (onProgress && (ep % 2 === 0 || ep === epochs)) {
      onProgress(Math.round((ep / epochs) * 100), metric, `Sequential RNN epoch ${ep}/${epochs}`);
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  return {
    model: {
      algorithm: 'lstm_sequence',
      classes,
      inputDim,
      hiddenDim,
      wIn,
      wRec,
      bHid,
      wOut,
      bOut,
    },
    history,
  };
}

export function predictSequenceProbs(model: SerializedSequenceModel, seq: number[][]): number[] {
  let hPrev = new Array<number>(model.hiddenDim).fill(0);
  for (let t = 0; t < seq.length; t++) {
    const xt = seq[t];
    const hNext = new Array<number>(model.hiddenDim);
    for (let i = 0; i < model.hiddenDim; i++) {
      let sum = model.bHid[i];
      const wi = model.wIn[i];
      const wr = model.wRec[i];
      for (let j = 0; j < model.inputDim; j++) sum += wi[j] * xt[j];
      for (let j = 0; j < model.hiddenDim; j++) sum += wr[j] * hPrev[j];
      hNext[i] = 0.75 * Math.tanh(sum) + 0.25 * hPrev[i];
    }
    hPrev = hNext;
  }
  const logits = model.wOut.map((wo, c) => {
    let s = model.bOut[c];
    for (let i = 0; i < model.hiddenDim; i++) s += wo[i] * hPrev[i];
    return s;
  });
  return softmax(logits);
}

// ============================================================
// 4. DISTANCE-WEIGHTED K-NEAREST NEIGHBORS (Standardized Metric Space)
// ============================================================
export interface SerializedKNN {
  algorithm: 'knn';
  classes: string[];
  k: number;
  featureDim: number;
  scaler: StandardScaler;
  trainX: number[][];
  trainY: number[];
}

export async function trainKNN(
  X: number[][],
  y: number[],
  classes: string[],
  options: { k?: number } = {},
  onProgress?: (pct: number, msg: string) => void
): Promise<SerializedKNN> {
  const scaler = fitStandardScaler(X);
  const scaledX = X.map((row) => applyStandardScalerVec(row, scaler));
  // Cap stored prototypes at 600 stratified samples for real-time <3ms live inference
  const maxTotal = 600;
  let keptX = scaledX;
  let keptY = y;
  if (scaledX.length > maxTotal) {
    const perClassMax = Math.max(4, Math.floor(maxTotal / Math.max(1, classes.length)));
    const counts = new Map<number, number>();
    keptX = [];
    keptY = [];
    for (let i = 0; i < scaledX.length; i++) {
      const c = y[i];
      const cur = counts.get(c) || 0;
      if (cur < perClassMax) {
        keptX.push(scaledX[i]);
        keptY.push(c);
        counts.set(c, cur + 1);
      }
    }
  }
  const k = Math.max(1, Math.min(15, options.k ?? 5, keptX.length));
  if (onProgress) {
    onProgress(100, `Indexed ${keptX.length} standardized k-NN reference vectors (k=${k})`);
    await new Promise((r) => setTimeout(r, 0));
  }
  return {
    algorithm: 'knn',
    classes,
    k,
    featureDim: X[0].length,
    scaler,
    trainX: keptX,
    trainY: keptY,
  };
}

export function predictKNNProbs(model: SerializedKNN, x: number[]): number[] {
  const q = applyStandardScalerVec(x, model.scaler);
  const dim = Math.max(1, q.length);
  const neighbors: Array<{ cls: number; weight: number }> = [];

  for (let i = 0; i < model.trainX.length; i++) {
    const ref = model.trainX[i];
    let sqDiff = 0;
    let dot = 0;
    let nq = 0;
    let nr = 0;
    for (let j = 0; j < dim; j++) {
      const a = q[j];
      const b = ref[j];
      const d = a - b;
      sqDiff += d * d;
      dot += a * b;
      nq += a * a;
      nr += b * b;
    }
    const meanSq = sqDiff / dim;
    const cos = nq > 1e-8 && nr > 1e-8 ? Math.max(0, dot / (Math.sqrt(nq) * Math.sqrt(nr))) : 0;
    const kernelSim = 0.6 * Math.exp(-0.55 * meanSq) + 0.4 * Math.pow(cos, 1.5);
    neighbors.push({ cls: model.trainY[i], weight: kernelSim });
  }

  neighbors.sort((a, b) => b.weight - a.weight);
  const topK = neighbors.slice(0, Math.min(model.k, neighbors.length));
  const classVotes = new Array<number>(model.classes.length).fill(0);
  let totalW = 0;
  for (const nb of topK) {
    classVotes[nb.cls] += nb.weight;
    totalW += nb.weight;
  }
  if (totalW <= 1e-8) {
    return new Array<number>(model.classes.length).fill(1 / Math.max(1, model.classes.length));
  }
  return classVotes.map((v) => v / totalW);
}

// ============================================================
// 5. SOFT-VOTING ENSEMBLE (Random Forest + RBF-SVM + Weighted k-NN)
// ============================================================
export interface SerializedEnsemble {
  algorithm: 'ensemble_voting';
  classes: string[];
  featureDim: number;
  rf: SerializedRandomForest;
  svm: SerializedSVM;
  knn: SerializedKNN;
  weights: { rf: number; svm: number; knn: number };
  featureImportance?: FeatureGroupImportance[];
}

export async function trainEnsembleVoting(
  X: number[][],
  y: number[],
  XVal: number[][],
  yVal: number[],
  classes: string[],
  options: { nEstimators?: number; maxDepth?: number; epochs?: number; cParam?: number; k?: number } = {},
  onProgress?: (pct: number, epochMetric: EpochMetric | null, msg: string) => void,
  shouldStop?: () => boolean
): Promise<{ model: SerializedEnsemble; history: EpochMetric[] }> {
  const rf = await trainRandomForest(
    X,
    y,
    classes,
    { nEstimators: options.nEstimators ?? 45, maxDepth: options.maxDepth ?? 13, useScaler: true },
    (pct, msg) => onProgress?.(Math.round(pct * 0.45), null, `[RF] ${msg}`),
    shouldStop
  );

  const svmRes = await trainSVM(
    X,
    y,
    XVal,
    yVal,
    classes,
    { epochs: options.epochs ?? 32, cParam: options.cParam ?? 1.2, useScaler: true, rffDim: 192 },
    (pct, metric, msg) => onProgress?.(45 + Math.round(pct * 0.45), metric, `[SVM] ${msg}`),
    shouldStop
  );

  const knn = await trainKNN(X, y, classes, { k: options.k ?? 5 }, (pct, msg) =>
    onProgress?.(90 + Math.round(pct * 0.1), null, `[k-NN] ${msg}`)
  );

  return {
    model: {
      algorithm: 'ensemble_voting',
      classes,
      featureDim: X[0].length,
      rf,
      svm: svmRes.model,
      knn,
      weights: { rf: 0.42, svm: 0.33, knn: 0.25 },
      featureImportance: rf.featureImportance,
    },
    history: svmRes.history,
  };
}

export function predictEnsembleProbs(model: SerializedEnsemble, x: number[]): number[] {
  const pRf = predictRandomForestProbs(model.rf, x);
  const pSvm = predictSVMProbs(model.svm, x);
  const pKnn = predictKNNProbs(model.knn, x);
  const w = model.weights;
  const K = model.classes.length;
  const fused = new Array<number>(K).fill(0);
  let total = 0;
  for (let c = 0; c < K; c++) {
    fused[c] = w.rf * (pRf[c] ?? 0) + w.svm * (pSvm[c] ?? 0) + w.knn * (pKnn[c] ?? 0);
    total += fused[c];
  }
  return total > 0 ? fused.map((v) => v / total) : fused;
}

// ============================================================
// STRATIFIED GROUP-AWARE K-FOLD CROSS-VALIDATION
// ============================================================
export async function runStratifiedKFoldCV(
  items: TrainingSampleItem[],
  classes: string[],
  classToIdx: Map<string, number>,
  algorithm: 'random_forest' | 'svm' | 'knn' | 'ensemble_voting' | 'lstm_sequence',
  desiredFolds = 5
): Promise<CrossValidationSummary | undefined> {
  if (items.length < 6 || classes.length < 2) return undefined;
  const groupsPerClass = new Map<string, TrainingSampleItem[][]>();
  for (const item of items) {
    if (!groupsPerClass.has(item.label)) groupsPerClass.set(item.label, []);
    const arr = groupsPerClass.get(item.label)!;
    const existing = arr.find((g) => g[0].groupId === item.groupId);
    if (existing) existing.push(item);
    else arr.push([item]);
  }
  const minGroups = Math.min(...classes.map((c) => (groupsPerClass.get(c) || []).length));
  const folds = Math.min(desiredFolds, minGroups);
  if (folds < 2) return undefined;

  const foldBuckets: TrainingSampleItem[][] = Array.from({ length: folds }, () => []);
  for (const c of classes) {
    const grps = groupsPerClass.get(c) || [];
    grps.forEach((g, idx) => {
      foldBuckets[idx % folds].push(...g);
    });
  }

  const accs: number[] = [];
  for (let f = 0; f < folds; f++) {
    const valItems = foldBuckets[f];
    const trainItems = foldBuckets.flatMap((b, idx) => (idx === f ? [] : b));
    if (trainItems.length < 2 || valItems.length === 0) continue;

    const xTrain = trainItems.map((s) => s.mlVec || s.summaryVec);
    const yTrain = trainItems.map((s) => classToIdx.get(s.label)!);
    const xVal = valItems.map((s) => s.mlVec || s.summaryVec);
    const yVal = valItems.map((s) => classToIdx.get(s.label)!);

    let cvModel: AnySerializedModel;
    if (algorithm === 'knn') {
      cvModel = await trainKNN(xTrain, yTrain, classes, { k: 5 });
    } else if (algorithm === 'svm') {
      const r = await trainSVM(xTrain, yTrain, xVal, yVal, classes, { epochs: 20, cParam: 1.0, rffDim: 128 });
      cvModel = r.model;
    } else if (algorithm === 'lstm_sequence') {
      const r = await trainSequenceModel(
        trainItems.map((s) => s.seqVecs),
        yTrain,
        valItems.map((s) => s.seqVecs),
        yVal,
        classes,
        { epochs: 16, learningRate: 0.025, hiddenDim: 32 }
      );
      cvModel = r.model;
    } else if (algorithm === 'ensemble_voting') {
      const r = await trainEnsembleVoting(xTrain, yTrain, xVal, yVal, classes, {
        nEstimators: 20,
        maxDepth: 10,
        epochs: 18,
      });
      cvModel = r.model;
    } else {
      cvModel = await trainRandomForest(xTrain, yTrain, classes, { nEstimators: 25, maxDepth: 10 });
    }

    let ok = 0;
    for (const item of valItems) {
      if (predictIndex(cvModel, item) === classToIdx.get(item.label)) ok++;
    }
    accs.push(ok / valItems.length);
  }

  if (accs.length === 0) return undefined;
  const mean = accs.reduce((a, b) => a + b, 0) / accs.length;
  const variance = accs.reduce((a, b) => a + (b - mean) * (b - mean), 0) / accs.length;
  return {
    folds: accs.length,
    meanAccuracy: Number(mean.toFixed(4)),
    stdAccuracy: Number(Math.sqrt(variance).toFixed(4)),
  };
}

// ============================================================
// UNIFIED ARTIFACT TYPE, PREDICTION & EVALUATION
// ============================================================
export type AnySerializedModel =
  | SerializedRandomForest
  | SerializedSVM
  | SerializedSequenceModel
  | SerializedKNN
  | SerializedEnsemble;

function getSummaryInputForModel(model: AnySerializedModel, frames: HandDetection[][]): number[] {
  const dim = 'featureDim' in model ? model.featureDim : undefined;
  return dim === ML_FEATURE_DIM ? extractMLFeatureVector(frames) : extractSummaryVector(frames);
}

function getSummaryInputForItem(model: AnySerializedModel, item: TrainingSampleItem): number[] {
  const dim = 'featureDim' in model ? model.featureDim : undefined;
  return dim === ML_FEATURE_DIM && item.mlVec ? item.mlVec : item.summaryVec;
}

export function predictWithArtifact(
  model: AnySerializedModel,
  frames: HandDetection[][]
): { top3: PredictionCandidate[]; topLabel: string; confidence: number; latencyMs: number } {
  const t0 = performance.now();
  let probs: number[];

  if (model.algorithm === 'random_forest') {
    probs = predictRandomForestProbs(model, getSummaryInputForModel(model, frames));
  } else if (model.algorithm === 'svm') {
    probs = predictSVMProbs(model, getSummaryInputForModel(model, frames));
  } else if (model.algorithm === 'knn') {
    probs = predictKNNProbs(model, getSummaryInputForModel(model, frames));
  } else if (model.algorithm === 'ensemble_voting') {
    probs = predictEnsembleProbs(model, getSummaryInputForModel(model, frames));
  } else {
    probs = predictSequenceProbs(model, extractSequenceVectors(frames, 16));
  }

  const ranked = probs
    .map((p, idx) => ({ label: model.classes[idx], confidence: Number(p.toFixed(4)) }))
    .sort((a, b) => b.confidence - a.confidence);

  const latencyMs = Number((performance.now() - t0).toFixed(2));
  return {
    top3: ranked.slice(0, 3),
    topLabel: ranked[0]?.label ?? '',
    confidence: ranked[0]?.confidence ?? 0,
    latencyMs,
  };
}

function predictIndex(model: AnySerializedModel, item: TrainingSampleItem): number {
  let probs: number[];
  if (model.algorithm === 'random_forest') {
    probs = predictRandomForestProbs(model, getSummaryInputForItem(model, item));
  } else if (model.algorithm === 'svm') {
    probs = predictSVMProbs(model, getSummaryInputForItem(model, item));
  } else if (model.algorithm === 'knn') {
    probs = predictKNNProbs(model, getSummaryInputForItem(model, item));
  } else if (model.algorithm === 'ensemble_voting') {
    probs = predictEnsembleProbs(model, getSummaryInputForItem(model, item));
  } else {
    probs = predictSequenceProbs(model, item.seqVecs);
  }
  let best = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[best]) best = i;
  }
  return best;
}

export function evaluateClassifier(
  model: AnySerializedModel,
  split: SplitResult,
  classToIdx: Map<string, number>,
  epochHistory: EpochMetric[] = [],
  cvSummary?: CrossValidationSummary
): ModelMetricsSummary {
  const K = model.classes.length;

  const evalSplit = (items: TrainingSampleItem[]) => {
    if (items.length === 0) return { acc: 0, preds: [] as number[], trues: [] as number[] };
    let correct = 0;
    const preds: number[] = [];
    const trues: number[] = [];
    for (const item of items) {
      const t = classToIdx.get(item.label) ?? 0;
      const p = predictIndex(model, item);
      preds.push(p);
      trues.push(t);
      if (p === t) correct++;
    }
    return { acc: Number((correct / items.length).toFixed(4)), preds, trues };
  };

  const trainRes = evalSplit(split.train);
  const valRes = evalSplit(split.val);

  const t0 = performance.now();
  const testRes = evalSplit(split.test);
  const elapsed = performance.now() - t0;
  const inferenceLatencyMs = Number((elapsed / Math.max(1, split.test.length)).toFixed(3));

  const cm: number[][] = Array.from({ length: K }, () => new Array<number>(K).fill(0));
  for (let i = 0; i < testRes.trues.length; i++) {
    cm[testRes.trues[i]][testRes.preds[i]]++;
  }

  const perClass: PerClassMetric[] = [];
  let sumP = 0;
  let sumR = 0;
  let sumF1 = 0;
  let activeClasses = 0;

  for (let c = 0; c < K; c++) {
    const tp = cm[c][c];
    let fp = 0;
    let fn = 0;
    for (let r = 0; r < K; r++) {
      if (r !== c) {
        fp += cm[r][c];
        fn += cm[c][r];
      }
    }
    const support = tp + fn;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    perClass.push({
      label: model.classes[c],
      precision: Number(precision.toFixed(4)),
      recall: Number(recall.toFixed(4)),
      f1: Number(f1.toFixed(4)),
      support,
    });

    if (support > 0) {
      sumP += precision;
      sumR += recall;
      sumF1 += f1;
      activeClasses++;
    }
  }

  const featureImportance = 'featureImportance' in model ? model.featureImportance : undefined;
  const featureDim = 'featureDim' in model ? model.featureDim : undefined;
  const denom = Math.max(1, activeClasses);
  return {
    trainAccuracy: trainRes.acc,
    valAccuracy: valRes.acc,
    testAccuracy: testRes.acc,
    precision: Number((sumP / denom).toFixed(4)),
    recall: Number((sumR / denom).toFixed(4)),
    f1Score: Number((sumF1 / denom).toFixed(4)),
    confusionMatrix: cm,
    perClass,
    epochHistory,
    inferenceLatencyMs,
    splitCounts: {
      train: split.train.length,
      val: split.val.length,
      test: split.test.length,
      cvFolds: cvSummary?.folds,
      cvMeanAccuracy: cvSummary?.meanAccuracy,
      cvStdAccuracy: cvSummary?.stdAccuracy,
      featureDim,
    },
    featureImportance,
    cvSummary,
  };
}

export function saveModelArtifact(modelsDir: string, version: string, artifact: AnySerializedModel): string {
  const safeName = version.replace(/[^a-zA-Z0-9._-]/g, '_') + '.json';
  const fullPath = path.join(modelsDir, safeName);
  fs.writeFileSync(fullPath, JSON.stringify(artifact), 'utf-8');
  return fullPath;
}

export function loadModelArtifact(artifactPath: string): AnySerializedModel | null {
  if (!artifactPath || !fs.existsSync(artifactPath)) return null;
  const raw = fs.readFileSync(artifactPath, 'utf-8');
  return JSON.parse(raw) as AnySerializedModel;
}

// ============================================================
// 4. DIRECT MANUAL SAMPLE PROTOTYPE MATCHER
// Matches live static poses & dynamic 16-frame actions against
// manually collected webcam samples (even with 1 class or <3 samples).
// ============================================================
export interface ManualSamplePrototype {
  id: number;
  label: string;
  isSequence: boolean;
  handCount: number;
  createdAt: string;
  poseVec126: number[];
  shapeVec34: number[];
  summaryVec252: number[];
  seqVecs16: number[][];
  seqShapes16: number[][];
  seqWristTraj16: number[][];
}

function ptDist(a: LandmarkPoint, b: LandmarkPoint): number {
  return Math.hypot(a.x - b.x, a.y - b.y, (a.z ?? 0) - (b.z ?? 0));
}

function vecCos(ax: number, ay: number, az: number, bx: number, by: number, bz: number): number {
  const dot = ax * bx + ay * by + az * bz;
  const na = Math.hypot(ax, ay, az);
  const nb = Math.hypot(bx, by, bz);
  if (na < 1e-6 || nb < 1e-6) return 0;
  return Math.max(-1, Math.min(1, dot / (na * nb)));
}

/**
 * Extracts 34 rotation/scale-invariant geometric handshape features:
 * - Left hand [0..15], Right hand [16..31]:
 *   5 fingertip-to-wrist ratios, 4 fingertip spread ratios, 5 finger curl cosines, 2 palm tilt cues
 * - Inter-hand [32..33]: normalized wrist distance & index-tip distance when 2 hands are present
 */
export function extractShapeDescriptor(hands: HandDetection[]): number[] {
  const desc = new Array<number>(34).fill(0);
  if (!hands || hands.length === 0) return desc;

  let leftHand: HandDetection | null = null;
  let rightHand: HandDetection | null = null;
  let leftPalm = 0;
  let rightPalm = 0;

  for (const hand of hands) {
    const lms = hand.landmarks;
    if (!lms || lms.length < 21) continue;
    const palmScale = Math.max(1e-5, ptDist(lms[0], lms[9]));
    const offset = hand.handedness === 'Left' ? 0 : 16;

    if (hand.handedness === 'Left') {
      leftHand = hand;
      leftPalm = palmScale;
    } else {
      rightHand = hand;
      rightPalm = palmScale;
    }

    // 5 fingertip-to-wrist distance ratios
    const tips = [4, 8, 12, 16, 20];
    for (let i = 0; i < tips.length; i++) {
      desc[offset + i] = ptDist(lms[0], lms[tips[i]]) / palmScale;
    }

    // 4 adjacent fingertip spread distance ratios
    const pairs: Array<[number, number]> = [[4, 8], [8, 12], [12, 16], [16, 20]];
    for (let i = 0; i < pairs.length; i++) {
      desc[offset + 5 + i] = ptDist(lms[pairs[i][0]], lms[pairs[i][1]]) / palmScale;
    }

    // 5 finger curl cosines (angle between proximal & distal phalanges)
    const curls: Array<[number, number, number]> = [
      [1, 2, 4],
      [5, 6, 8],
      [9, 10, 12],
      [13, 14, 16],
      [17, 18, 20],
    ];
    for (let i = 0; i < curls.length; i++) {
      const [m, p, t] = curls[i];
      desc[offset + 9 + i] = vecCos(
        lms[p].x - lms[m].x,
        lms[p].y - lms[m].y,
        (lms[p].z ?? 0) - (lms[m].z ?? 0),
        lms[t].x - lms[p].x,
        lms[t].y - lms[p].y,
        (lms[t].z ?? 0) - (lms[p].z ?? 0)
      );
    }

    // 2 palm direction cues
    desc[offset + 14] = (lms[9].x - lms[0].x) / palmScale;
    desc[offset + 15] = (lms[9].y - lms[0].y) / palmScale;
  }

  if (leftHand && rightHand) {
    const avgPalm = Math.max(1e-5, (leftPalm + rightPalm) / 2);
    desc[32] = Math.min(5, ptDist(leftHand.landmarks[0], rightHand.landmarks[0]) / avgPalm);
    desc[33] = Math.min(5, ptDist(leftHand.landmarks[8], rightHand.landmarks[8]) / avgPalm);
  }

  return desc;
}

function swapSingleHandDescriptor(desc34: number[]): number[] {
  return [
    ...desc34.slice(16, 32),
    ...desc34.slice(0, 16),
    desc34[32],
    desc34[33],
  ];
}

function swapSingleHandPose126(vec126: number[]): number[] {
  return [...vec126.slice(63, 126), ...vec126.slice(0, 63)];
}

/**
 * Extracts normalized 6-D wrist trajectory per frame [leftDx, leftDy, leftDz, rightDx, rightDy, rightDz]
 * relative to mean sequence wrist position so waving/up-down/pushing actions preserve spatial direction.
 */
function extractWristTrajectory(frames: HandDetection[][], targetLen = 16): number[][] {
  const resampled: HandDetection[][] = [];
  if (!frames || frames.length === 0) {
    return Array.from({ length: targetLen }, () => [0, 0, 0, 0, 0, 0]);
  }
  for (let i = 0; i < targetLen; i++) {
    const idx = Math.min(frames.length - 1, Math.floor((i * frames.length) / targetLen));
    resampled.push(frames[idx] || []);
  }

  let lSumX = 0, lSumY = 0, lSumZ = 0, lCnt = 0, lScaleSum = 0;
  let rSumX = 0, rSumY = 0, rSumZ = 0, rCnt = 0, rScaleSum = 0;

  for (const f of resampled) {
    for (const h of f) {
      if (!h.landmarks || h.landmarks.length < 21) continue;
      const w = h.landmarks[0];
      const sc = Math.max(0.02, ptDist(w, h.landmarks[9]));
      if (h.handedness === 'Left') {
        lSumX += w.x; lSumY += w.y; lSumZ += w.z ?? 0; lScaleSum += sc; lCnt++;
      } else {
        rSumX += w.x; rSumY += w.y; rSumZ += w.z ?? 0; rScaleSum += sc; rCnt++;
      }
    }
  }

  const lMean = lCnt > 0 ? { x: lSumX / lCnt, y: lSumY / lCnt, z: lSumZ / lCnt, s: lScaleSum / lCnt } : null;
  const rMean = rCnt > 0 ? { x: rSumX / rCnt, y: rSumY / rCnt, z: rSumZ / rCnt, s: rScaleSum / rCnt } : null;

  return resampled.map((f) => {
    const v = [0, 0, 0, 0, 0, 0];
    for (const h of f) {
      if (!h.landmarks || h.landmarks.length < 21) continue;
      const w = h.landmarks[0];
      if (h.handedness === 'Left' && lMean) {
        v[0] = (w.x - lMean.x) / lMean.s;
        v[1] = (w.y - lMean.y) / lMean.s;
        v[2] = ((w.z ?? 0) - lMean.z) / lMean.s;
      } else if (h.handedness === 'Right' && rMean) {
        v[3] = (w.x - rMean.x) / rMean.s;
        v[4] = (w.y - rMean.y) / rMean.s;
        v[5] = ((w.z ?? 0) - rMean.z) / rMean.s;
      }
    }
    return v;
  });
}

function rawCosineSimilarity(a: number[], b: number[]): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na < 1e-8 || nb < 1e-8) return 0;
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

function normalizedL2Distance(a: number[], b: number[]): number {
  let sqDiff = 0;
  let na = 0;
  let nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const d = a[i] - b[i];
    sqDiff += d * d;
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) + Math.sqrt(nb);
  if (denom < 1e-8) return 1;
  return Math.sqrt(sqDiff) / denom;
}

export function prepareManualPrototypes(
  rows: Array<{ id: number; gesture_name: string; frames: HandDetection[][]; created_at: string }>
): ManualSamplePrototype[] {
  return rows
    .filter((r) => r.frames && r.frames.length > 0)
    .map((r) => {
      const isSequence = r.frames.length > 1;
      const repFrame = r.frames[r.frames.length - 1];
      const seqShapes16: number[][] = [];
      if (isSequence) {
        for (let i = 0; i < 16; i++) {
          const idx = Math.min(r.frames.length - 1, Math.floor((i * r.frames.length) / 16));
          seqShapes16.push(extractShapeDescriptor(r.frames[idx] || []));
        }
      }
      return {
        id: r.id,
        label: r.gesture_name,
        isSequence,
        handCount: repFrame?.length || 1,
        createdAt: r.created_at,
        poseVec126: extractFrameVector(repFrame),
        shapeVec34: extractShapeDescriptor(repFrame),
        summaryVec252: extractSummaryVector(r.frames),
        seqVecs16: isSequence ? extractSequenceVectors(r.frames, 16) : [],
        seqShapes16,
        seqWristTraj16: isSequence ? extractWristTrajectory(r.frames, 16) : [],
      };
    });
}

export function matchCollectedPrototypes(
  frames: HandDetection[][],
  prototypes: ManualSamplePrototype[]
): { top3: PredictionCandidate[]; topLabel: string; confidence: number; latencyMs: number } {
  const t0 = performance.now();
  if (!frames || frames.length === 0 || prototypes.length === 0) {
    return {
      top3: [],
      topLabel: '',
      confidence: 0,
      latencyMs: Number((performance.now() - t0).toFixed(2)),
    };
  }

  const lastFrame = frames[frames.length - 1] || [];
  const livePose126 = extractFrameVector(lastFrame);
  const liveShape34 = extractShapeDescriptor(lastFrame);
  const liveSummary252 = extractSummaryVector(frames);
  const liveSeq16 = frames.length > 1 ? extractSequenceVectors(frames, 16) : [];
  const liveWristTraj16 = frames.length > 1 ? extractWristTrajectory(frames, 16) : [];
  const liveSeqShapes16 =
    frames.length > 1
      ? Array.from({ length: 16 }, (_, i) => {
          const idx = Math.min(frames.length - 1, Math.floor((i * frames.length) / 16));
          return extractShapeDescriptor(frames[idx] || []);
        })
      : [];

  const simsByClass = new Map<string, number[]>();

  for (const proto of prototypes) {
    let sim = 0;

    if (!proto.isSequence) {
      const poseCos = Math.max(0, rawCosineSimilarity(livePose126, proto.poseVec126));
      const poseDist = normalizedL2Distance(livePose126, proto.poseVec126);
      const poseScore = poseCos * (1 - 0.28 * Math.min(1, poseDist));

      const shapeCos = Math.max(0, rawCosineSimilarity(liveShape34, proto.shapeVec34));
      const shapeDist = normalizedL2Distance(liveShape34, proto.shapeVec34);
      const shapeScore = shapeCos * (1 - 0.34 * Math.min(1, shapeDist));

      sim = 0.55 * poseScore + 0.45 * shapeScore;

      // Single-hand handedness flicker fallback (only if both are 1 hand and exact slot yielded < 0.25)
      if (sim < 0.25 && lastFrame.length === 1 && proto.handCount === 1) {
        const sPose = swapSingleHandPose126(livePose126);
        const sShape = swapSingleHandDescriptor(liveShape34);
        const swPose = Math.max(0, rawCosineSimilarity(sPose, proto.poseVec126)) * (1 - 0.28 * Math.min(1, normalizedL2Distance(sPose, proto.poseVec126)));
        const swShape = Math.max(0, rawCosineSimilarity(sShape, proto.shapeVec34)) * (1 - 0.34 * Math.min(1, normalizedL2Distance(sShape, proto.shapeVec34)));
        sim = Math.max(sim, 0.88 * (0.55 * swPose + 0.45 * swShape));
      }

      if (lastFrame.length !== proto.handCount) {
        sim *= 0.8;
      }
    } else if (liveSeq16.length > 0 && proto.seqVecs16.length === 16) {
      const sumCos = Math.max(0, rawCosineSimilarity(liveSummary252, proto.summaryVec252));
      let bestSeqComposite = 0;

      for (const shift of [-3, -2, -1, 0, 1, 2, 3]) {
        let poseShapeAcc = 0;
        let trajAcc = 0;
        let count = 0;
        for (let t = 0; t < 16; t++) {
          const pIdx = t + shift;
          if (pIdx >= 0 && pIdx < 16) {
            const pCos = Math.max(0, rawCosineSimilarity(liveSeq16[t], proto.seqVecs16[pIdx]));
            const sCos = Math.max(0, rawCosineSimilarity(liveSeqShapes16[t], proto.seqShapes16[pIdx]));
            poseShapeAcc += 0.55 * pCos + 0.45 * sCos;

            const tCos = rawCosineSimilarity(liveWristTraj16[t], proto.seqWristTraj16[pIdx]);
            trajAcc += Math.max(0, (tCos + 1) / 2);
            count++;
          }
        }
        if (count > 0) {
          const poseShapeAvg = poseShapeAcc / count;
          const trajAvg = trajAcc / count;
          const composite = 0.72 * poseShapeAvg + 0.28 * trajAvg;
          if (composite > bestSeqComposite) bestSeqComposite = composite;
        }
      }
      sim = Math.min(0.99, 0.3 * sumCos + 0.7 * bestSeqComposite);
      if (lastFrame.length !== proto.handCount) {
        sim *= 0.86;
      }
    } else {
      const poseCos = Math.max(0, rawCosineSimilarity(livePose126, proto.poseVec126));
      const shapeCos = Math.max(0, rawCosineSimilarity(liveShape34, proto.shapeVec34));
      sim = (0.55 * poseCos + 0.45 * shapeCos) * 0.88;
      if (lastFrame.length !== proto.handCount) {
        sim *= 0.82;
      }
    }

    if (!simsByClass.has(proto.label)) simsByClass.set(proto.label, []);
    simsByClass.get(proto.label)!.push(sim);
  }

  const ranked = Array.from(simsByClass.entries())
    .map(([label, sims]) => {
      sims.sort((a, b) => b - a);
      const topK = sims.slice(0, 3);
      const topKAvg = topK.reduce((acc, v) => acc + v, 0) / topK.length;
      const score = sims.length >= 2 ? 0.65 * sims[0] + 0.35 * topKAvg : sims[0];
      return {
        label,
        confidence: Number(Math.min(0.99, Math.max(0, score)).toFixed(4)),
      };
    })
    .sort((a, b) => b.confidence - a.confidence);

  const latencyMs = Number((performance.now() - t0).toFixed(2));
  return {
    top3: ranked.slice(0, 3),
    topLabel: ranked[0]?.label ?? '',
    confidence: ranked[0]?.confidence ?? 0,
    latencyMs,
  };
}

