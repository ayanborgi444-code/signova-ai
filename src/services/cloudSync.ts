import {
  collection,
  deleteDoc,
  doc,
  getDocs,
  limit,
  query,
  serverTimestamp,
  setDoc,
  updateDoc,
  where,
} from 'firebase/firestore';
import { OperationType, auth, db, handleFirestoreError } from '../firebase';
import { api } from './api';

export interface CloudSyncSummary {
  gesturesCount: number;
  samplesCount: number;
  modelsCount: number;
  activeModelVersion: string | null;
  orphanedModelVersion: string | null;
}

function sanitizeId(raw: string): string {
  const cleaned = raw.trim().replace(/[^a-zA-Z0-9_-]/g, '_').replace(/_+/g, '_').slice(0, 120);
  return cleaned || `item_${Date.now()}`;
}

export function canWriteToCloud(): boolean {
  const user = auth.currentUser;
  return Boolean(user && user.emailVerified);
}

/**
 * Pulls shared (isPublic == true) gestures, compressed landmark samples, trained model
 * artifacts (chunked), and settings from Firestore into the local backend ML engine.
 * Safe for visitors opening a shared link (no sign-in required for reads).
 */
export async function hydrateBackendFromCloud(): Promise<CloudSyncSummary> {
  const gesturesDocs = new Map<
    string,
    { cloudId: string; name: string; category: string; description: string; isDynamic: boolean }
  >();
  const samplesDocs = new Map<
    string,
    {
      cloudId: string;
      gestureName: string;
      category: string;
      sourceType: string;
      groupId: string;
      frameCount: number;
      isValid: boolean;
      encoding: string;
      encodedLandmarks: string;
    }
  >();
  const modelsMeta: Array<{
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
    encodedMetrics: string;
    chunkCount: number;
    artifactEncoding: string;
    isActive: boolean;
    updatedMs: number;
  }> = [];
  const settingsDocs = new Map<string, { cloudId: string; key: string; value: string }>();

  // 1) Load gestures
  try {
    const gSnap = await getDocs(query(collection(db, 'gestures'), where('isPublic', '==', true), limit(250)));
    for (const d of gSnap.docs) {
      const data = d.data();
      gesturesDocs.set(d.id, {
        cloudId: d.id,
        name: String(data.name || ''),
        category: String(data.category || 'Custom'),
        description: String(data.description || ''),
        isDynamic: Boolean(data.isDynamic),
      });
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, 'gestures');
  }

  // 2) Load samples
  try {
    const sSnap = await getDocs(query(collection(db, 'samples'), where('isPublic', '==', true), limit(400)));
    for (const d of sSnap.docs) {
      const data = d.data();
      if (!data.encodedLandmarks) continue;
      samplesDocs.set(d.id, {
        cloudId: d.id,
        gestureName: String(data.gestureName || ''),
        category: String(data.category || 'Custom'),
        sourceType: String(data.sourceType || 'webcam_static'),
        groupId: String(data.groupId || d.id),
        frameCount: Number(data.frameCount) || 1,
        isValid: data.isValid !== false,
        encoding: String(data.encoding || 'f32_gz_b64_v1'),
        encodedLandmarks: String(data.encodedLandmarks),
      });
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, 'samples');
  }

  // 3) Load models metadata (fetch artifact chunks for the newest active model + up to 4 latest models)
  try {
    const mSnap = await getDocs(query(collection(db, 'models'), where('isPublic', '==', true), limit(20)));
    for (const d of mSnap.docs) {
      const data = d.data();
      const updatedMs =
        data.updatedAt && typeof data.updatedAt.toMillis === 'function' ? data.updatedAt.toMillis() : 0;
      modelsMeta.push({
        cloudId: d.id,
        version: String(data.version || d.id),
        algorithm: String(data.algorithm || 'ensemble_voting'),
        classes: Array.isArray(data.classes) ? data.classes.map(String) : [],
        trainAccuracy: Number(data.trainAccuracy) || 0,
        valAccuracy: Number(data.valAccuracy) || 0,
        testAccuracy: Number(data.testAccuracy) || 0,
        precisionScore: Number(data.precisionScore) || 0,
        recallScore: Number(data.recallScore) || 0,
        f1Score: Number(data.f1Score) || 0,
        inferenceLatencyMs: Number(data.inferenceLatencyMs) || 0,
        encodedMetrics: String(data.encodedMetrics || ''),
        chunkCount: Number(data.chunkCount) || 0,
        artifactEncoding: String(data.artifactEncoding || 'gz_b64_v1'),
        isActive: Boolean(data.isActive),
        updatedMs,
      });
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, 'models');
  }

  // Sort models: active newest first, then most recently updated
  modelsMeta.sort((a, b) => {
    if (a.isActive !== b.isActive) return a.isActive ? -1 : 1;
    return b.updatedMs - a.updatedMs;
  });

  // Load chunks for active model + latest 2 backups to keep startup fast & quota-friendly
  const modelsWithChunks: Array<{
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
    encodedMetrics: string;
    isActive: boolean;
    artifactChunks: string[];
    artifactEncoding: string;
  }> = [];

  for (const m of modelsMeta.slice(0, 3)) {
    const chunkPath = `models/${m.cloudId}/chunks`;
    try {
      const cSnap = await getDocs(query(collection(db, chunkPath), where('isPublic', '==', true), limit(30)));
      const ordered = cSnap.docs
        .map((cd) => ({
          index: Number(cd.data().chunkIndex) || 0,
          data: String(cd.data().data || ''),
        }))
        .sort((a, b) => a.index - b.index);
      if (ordered.length > 0 && ordered.length >= m.chunkCount) {
        modelsWithChunks.push({
          ...m,
          artifactChunks: ordered.map((c) => c.data),
          isActive: modelsWithChunks.length === 0 ? true : false,
        });
      }
    } catch (error) {
      handleFirestoreError(error, OperationType.LIST, chunkPath);
    }
  }

  // 4) Load settings
  try {
    const setSnap = await getDocs(query(collection(db, 'settings'), where('isPublic', '==', true), limit(50)));
    for (const d of setSnap.docs) {
      const data = d.data();
      if (!data.key) continue;
      settingsDocs.set(d.id, {
        cloudId: d.id,
        key: String(data.key),
        value: String(data.value ?? ''),
      });
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, 'settings');
  }

  let activeModelVersion: string | null = null;
  if (
    gesturesDocs.size > 0 ||
    samplesDocs.size > 0 ||
    modelsWithChunks.length > 0 ||
    settingsDocs.size > 0
  ) {
    const importRes = await api.syncImportCloud({
      gestures: Array.from(gesturesDocs.values()),
      samples: Array.from(samplesDocs.values()),
      models: modelsWithChunks,
      settings: Array.from(settingsDocs.values()),
    });
    activeModelVersion = importRes.activeModelVersion;
  }

  // Check if backend has an orphaned local model file awaiting recovery/upload
  let orphanedModelVersion: string | null = null;
  try {
    const exp = await api.syncExportLocal();
    orphanedModelVersion = exp.orphanedModelFile?.version ?? null;
    if (!activeModelVersion) {
      activeModelVersion = exp.models.find((m) => m.isActive)?.version ?? null;
    }
  } catch {
    // ignore
  }

  return {
    gesturesCount: gesturesDocs.size,
    samplesCount: samplesDocs.size,
    modelsCount: modelsMeta.length,
    activeModelVersion,
    orphanedModelVersion,
  };
}

export async function syncGestureToCloud(gesture: {
  name: string;
  category: string;
  description?: string;
  isDynamic?: boolean;
}): Promise<void> {
  const user = auth.currentUser;
  if (!user || !user.emailVerified) return;
  const cloudId = sanitizeId(`g_${gesture.name.toLowerCase()}`);
  const path = `gestures/${cloudId}`;
  try {
    await setDoc(doc(db, 'gestures', cloudId), {
      name: gesture.name.slice(0, 64),
      category: (gesture.category || 'Custom').slice(0, 64),
      description: (gesture.description || '').slice(0, 500),
      isDynamic: Boolean(gesture.isDynamic),
      isPublic: true,
      ownerId: user.uid,
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    });
    await api.syncMap('gesture', cloudId, gesture.name);
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, path);
  }
}

export async function syncSampleToCloud(localSampleId: number): Promise<void> {
  const user = auth.currentUser;
  if (!user || !user.emailVerified) return;
  const bundle = await api.syncSamplePayload(localSampleId);
  const cloudId = sanitizeId(bundle.cloudId);
  const path = `samples/${cloudId}`;
  try {
    await setDoc(doc(db, 'samples', cloudId), {
      gestureName: bundle.sample.gestureName,
      category: bundle.sample.category,
      sourceType: bundle.sample.sourceType,
      groupId: bundle.sample.groupId,
      frameCount: bundle.sample.frameCount,
      isValid: bundle.sample.isValid,
      encoding: bundle.sample.encoding,
      encodedLandmarks: bundle.sample.encodedLandmarks,
      isPublic: true,
      ownerId: user.uid,
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    });
    await api.syncMap('sample', cloudId, String(localSampleId));
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, path);
  }
}

export async function deleteSampleFromCloud(cloudId: string | null | undefined): Promise<void> {
  const user = auth.currentUser;
  if (!user || !user.emailVerified || !cloudId) return;
  const cleanId = sanitizeId(cloudId);
  const path = `samples/${cleanId}`;
  try {
    await deleteDoc(doc(db, 'samples', cleanId));
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, path);
  }
}

export async function syncModelVersionToCloud(version: string): Promise<void> {
  const user = auth.currentUser;
  if (!user || !user.emailVerified) return;
  const bundle = await api.syncModelBundle(version);
  const modelId = sanitizeId(bundle.cloudId);
  const modelPath = `models/${modelId}`;

  try {
    // 1) Create parent model doc first (required by Master Gate for chunks!)
    await setDoc(doc(db, 'models', modelId), {
      version: bundle.model.version,
      algorithm: bundle.model.algorithm,
      classes: bundle.model.classes,
      trainAccuracy: bundle.model.trainAccuracy,
      valAccuracy: bundle.model.valAccuracy,
      testAccuracy: bundle.model.testAccuracy,
      precisionScore: bundle.model.precisionScore,
      recallScore: bundle.model.recallScore,
      f1Score: bundle.model.f1Score,
      inferenceLatencyMs: bundle.model.inferenceLatencyMs,
      encodedMetrics: bundle.model.encodedMetrics,
      chunkCount: bundle.model.chunkCount,
      artifactEncoding: bundle.model.artifactEncoding,
      isActive: bundle.model.isActive,
      isPublic: true,
      ownerId: user.uid,
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    });

    // 2) Upload ordered compressed artifact chunks
    for (let i = 0; i < bundle.chunks.length; i++) {
      const chunkId = `chunk_${i}`;
      await setDoc(doc(db, 'models', modelId, 'chunks', chunkId), {
        modelId,
        chunkIndex: i,
        data: bundle.chunks[i],
        isPublic: true,
        ownerId: user.uid,
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
    }

    await api.syncMap('model', modelId, version);
  } catch (error) {
    handleFirestoreError(error, OperationType.WRITE, modelPath);
  }
}

export async function syncActivatedModelToCloud(version: string): Promise<void> {
  const user = auth.currentUser;
  if (!user || !user.emailVerified) return;
  const targetId = sanitizeId(`m_${version}`);

  try {
    // Deactivate other models owned by this user
    const ownSnap = await getDocs(
      query(collection(db, 'models'), where('ownerId', '==', user.uid), limit(25))
    );
    for (const d of ownSnap.docs) {
      if (d.id !== targetId && d.data().isActive === true) {
        await updateDoc(doc(db, 'models', d.id), {
          isActive: false,
          updatedAt: serverTimestamp(),
        });
      }
    }
    const targetDoc = ownSnap.docs.find((d) => d.id === targetId);
    if (targetDoc) {
      await updateDoc(doc(db, 'models', targetId), {
        isActive: true,
        updatedAt: serverTimestamp(),
      });
    } else {
      await syncModelVersionToCloud(version);
    }
  } catch (error) {
    handleFirestoreError(error, OperationType.UPDATE, `models/${targetId}`);
  }
}

export async function pushAllLocalToCloud(): Promise<{
  gesturesSaved: number;
  samplesSaved: number;
  modelsSaved: number;
  settingsSaved: number;
}> {
  const user = auth.currentUser;
  if (!user || !user.emailVerified) {
    throw new Error('Sign in with Google first to save your collected samples and trained models to the cloud.');
  }

  let exported = await api.syncExportLocal();

  // If SQLite has no active model yet, recover the latest orphaned trained model file on disk
  if (exported.models.length === 0 && exported.orphanedModelFile) {
    await api.syncRecoverLocalModel();
    exported = await api.syncExportLocal();
  }

  let gesturesSaved = 0;
  for (const g of exported.gestures) {
    await syncGestureToCloud(g);
    gesturesSaved++;
  }

  let samplesSaved = 0;
  for (const s of exported.samples) {
    const cloudId = sanitizeId(s.cloudId);
    const path = `samples/${cloudId}`;
    try {
      await setDoc(doc(db, 'samples', cloudId), {
        gestureName: s.gestureName,
        category: s.category,
        sourceType: s.sourceType,
        groupId: s.groupId,
        frameCount: s.frameCount,
        isValid: s.isValid,
        encoding: s.encoding,
        encodedLandmarks: s.encodedLandmarks,
        isPublic: true,
        ownerId: user.uid,
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
      await api.syncMap('sample', cloudId, String(s.localId));
      samplesSaved++;
    } catch (error) {
      handleFirestoreError(error, OperationType.WRITE, path);
    }
  }

  let modelsSaved = 0;
  for (const m of exported.models.slice(0, 3)) {
    await syncModelVersionToCloud(m.version);
    modelsSaved++;
  }

  let settingsSaved = 0;
  for (const st of exported.settings) {
    const cloudId = sanitizeId(st.cloudId);
    try {
      await setDoc(doc(db, 'settings', cloudId), {
        key: st.key,
        value: st.value,
        isPublic: true,
        ownerId: user.uid,
        createdAt: serverTimestamp(),
        updatedAt: serverTimestamp(),
      });
      settingsSaved++;
    } catch (error) {
      handleFirestoreError(error, OperationType.WRITE, `settings/${cloudId}`);
    }
  }

  return { gesturesSaved, samplesSaved, modelsSaved, settingsSaved };
}
