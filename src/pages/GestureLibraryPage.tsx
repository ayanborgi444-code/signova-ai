import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Camera, CameraOff, Cpu, Hand, Play, Plus, Search, Trash2, Video, X } from 'lucide-react';
import { useWebcamHands } from '../hooks/useWebcamHands';
import { api } from '../services/api';
import {
  deleteSampleFromCloud,
  syncGestureToCloud,
  syncModelVersionToCloud,
  syncSampleToCloud,
} from '../services/cloudSync';
import type { CollectedSampleItem, GestureItem, HandDetection, NavPageId } from '../types/signova';

interface GestureLibraryPageProps {
  onNotify: (title: string, detail: string, level?: 'info' | 'success' | 'warning' | 'error') => void;
  onNavigate: (page: NavPageId) => void;
  onDataChanged: () => void;
}

const CATEGORIES = ['All', 'Fruits', 'Vegetables', 'Common Words', 'Market Conversation', 'Custom', 'Imported Dataset'];

export const GestureLibraryPage: React.FC<GestureLibraryPageProps> = ({
  onNotify,
  onNavigate,
  onDataChanged,
}) => {
  const [gestures, setGestures] = useState<GestureItem[]>([]);
  const [categoryFilter, setCategoryFilter] = useState('All');
  const [searchQuery, setSearchQuery] = useState('');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Add New Gesture modal/form
  const [showAddForm, setShowAddForm] = useState(false);
  const [newName, setNewName] = useState('');
  const [newCategory, setNewCategory] = useState('Custom');
  const [newDesc, setNewDesc] = useState('');
  const [newDynamic, setNewDynamic] = useState(false);

  // Sample Collector drawer/modal
  const [collectingGesture, setCollectingGesture] = useState<GestureItem | null>(null);
  const [collectedSamples, setCollectedSamples] = useState<CollectedSampleItem[]>([]);
  const [recordingSequence, setRecordingSequence] = useState(false);
  const [seqFramesRecorded, setSeqFramesRecorded] = useState(0);
  const [collectorStatusMsg, setCollectorStatusMsg] = useState<string | null>(null);
  const [deletingSampleId, setDeletingSampleId] = useState<number | null>(null);
  const recordedSeqRef = useRef<HandDetection[][]>([]);
  const lastSeqCaptureRef = useRef<number>(0);
  const latestHandsRef = useRef<HandDetection[]>([]);

  const loadLibrary = useCallback(async () => {
    try {
      const res = await api.gestureLibrary();
      setGestures(res.gestures);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load gesture library');
    }
  }, []);

  useEffect(() => {
    loadLibrary();
  }, [loadLibrary]);

  const loadSamplesForGesture = useCallback(async (name: string) => {
    try {
      const res = await api.gestureSamples(name);
      setCollectedSamples(res.samples);
    } catch {
      setCollectedSamples([]);
    }
  }, []);

  const onCollectorFrameHands = useCallback(
    (hands: HandDetection[]) => {
      latestHandsRef.current = hands;
      if (recordingSequence && hands.length > 0) {
        const now = performance.now();
        if (now - lastSeqCaptureRef.current >= 75) {
          lastSeqCaptureRef.current = now;
          recordedSeqRef.current.push(hands);
          setSeqFramesRecorded(recordedSeqRef.current.length);
          if (recordedSeqRef.current.length >= 16) {
            setRecordingSequence(false);
          }
        }
      }
    },
    [recordingSequence]
  );

  const {
    videoRef,
    canvasRef,
    isStreaming,
    isLoadingModel,
    cameraError,
    currentHands,
    startCamera,
    stopCamera,
    captureSnapshotDataUrl,
  } = useWebcamHands({ sequenceBufferSize: 20, mirrored: true, onFrameHands: onCollectorFrameHands });

  // Automatically save sequence when recording finishes at 16 frames
  useEffect(() => {
    if (!recordingSequence && recordedSeqRef.current.length >= 16 && collectingGesture) {
      const framesToSave = [...recordedSeqRef.current];
      recordedSeqRef.current = [];
      setSeqFramesRecorded(0);
      const thumb = captureSnapshotDataUrl() || undefined;
      api
        .collectSample({
          gestureName: collectingGesture.name,
          category: collectingGesture.category,
          frames: framesToSave,
          isDynamic: true,
          thumbnailDataUrl: thumb,
        })
        .then((res) => {
          void syncSampleToCloud(res.sampleId).catch(() => {});
          if (res.autoTrained && res.activeModelVersion) {
            void syncModelVersionToCloud(res.activeModelVersion).catch(() => {});
          }
          const syncText = res.autoTrained
            ? `Synced to Live Camera (${res.activeModelVersion} auto-updated).`
            : `Ready in Live Camera via Direct Sample Match.`;
          setCollectorStatusMsg(`Saved 16-frame action for "${collectingGesture.name}" — ${syncText}`);
          onNotify('Sequence Sample Saved', `Recorded ${framesToSave.length}-frame action for "${collectingGesture.name}". ${syncText}`, 'success');
          loadSamplesForGesture(collectingGesture.name);
          loadLibrary();
          onDataChanged();
        })
        .catch((err) => setErrorMsg(err instanceof Error ? err.message : 'Failed to save sample'));
    }
  }, [recordingSequence, collectingGesture, captureSnapshotDataUrl, loadLibrary, loadSamplesForGesture, onDataChanged, onNotify]);

  const handleCaptureStaticSample = async () => {
    if (!collectingGesture) return;
    if (latestHandsRef.current.length === 0) {
      setErrorMsg('No hand detected in webcam frame. Position your hand clearly before capturing.');
      return;
    }
    setErrorMsg(null);
    const thumb = captureSnapshotDataUrl() || undefined;
    try {
      const res = await api.collectSample({
        gestureName: collectingGesture.name,
        category: collectingGesture.category,
        frames: [latestHandsRef.current],
        isDynamic: false,
        thumbnailDataUrl: thumb,
      });
      void syncSampleToCloud(res.sampleId).catch(() => {});
      if (res.autoTrained && res.activeModelVersion) {
        void syncModelVersionToCloud(res.activeModelVersion).catch(() => {});
      }
      const syncText = res.autoTrained
        ? `Synced to Live Camera (${res.activeModelVersion} auto-updated).`
        : `Ready in Live Camera via Direct Sample Match.`;
      setCollectorStatusMsg(`Saved pose for "${collectingGesture.name}" — ${syncText}`);
      onNotify('Static Sample Saved', `Captured landmark pose for "${collectingGesture.name}". ${syncText}`, 'success');
      await loadSamplesForGesture(collectingGesture.name);
      await loadLibrary();
      onDataChanged();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to save sample');
    }
  };

  const handleAddGesture = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newName.trim()) return;
    setErrorMsg(null);
    try {
      const res = await api.addGesture({
        name: newName.trim(),
        category: newCategory,
        description: newDesc.trim(),
        isDynamic: newDynamic,
      });
      void syncGestureToCloud({
        name: res.gesture.name,
        category: res.gesture.category,
        description: res.gesture.description,
        isDynamic: Boolean(res.gesture.is_dynamic),
      }).catch(() => {});
      setNewName('');
      setNewDesc('');
      setShowAddForm(false);
      await loadLibrary();
      onDataChanged();
      onNotify('Gesture Class Added', `"${res.gesture.name}" added. Record samples to train it.`, 'success');
      // Open collector right away for the new gesture
      setCollectingGesture({
        ...res.gesture,
        sample_count: 0,
        valid_sample_count: 0,
        training_status: 'no_samples',
        recognition_available: false,
        preview_image: null,
      });
      loadSamplesForGesture(res.gesture.name);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to add gesture');
    }
  };

  const filtered = gestures.filter((g) => {
    const matchesCat = categoryFilter === 'All' || g.category === categoryFilter;
    const matchesSearch =
      !searchQuery.trim() ||
      g.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
      g.category.toLowerCase().includes(searchQuery.toLowerCase());
    return matchesCat && matchesSearch;
  });

  return (
    <div className="space-y-6">
      {errorMsg && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800 flex items-center justify-between">
          <span>{errorMsg}</span>
          <button type="button" onClick={() => setErrorMsg(null)} className="underline">
            Dismiss
          </button>
        </div>
      )}

      {/* Header Toolbar */}
      <div className="bg-white border border-[#E6E4F2] rounded-2xl p-5 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="flex flex-wrap items-center gap-1 p-1 bg-[#F1F0FA] rounded-xl">
          {CATEGORIES.map((cat) => (
            <button
              key={cat}
              type="button"
              onClick={() => setCategoryFilter(cat)}
              className={`px-3 py-1.5 text-xs font-medium rounded-lg transition-colors whitespace-nowrap ${
                categoryFilter === cat
                  ? 'bg-white text-[#29263A] shadow-sm'
                  : 'text-[#77748A] hover:text-[#29263A]'
              }`}
            >
              {cat}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-[#77748A] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search ISL signs..."
              className="pl-8 pr-3 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs text-[#29263A] w-48"
            />
          </div>

          <button
            type="button"
            onClick={() => setShowAddForm((v) => !v)}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#8B7CF6] text-white text-xs font-medium hover:bg-[#7A6AE8] whitespace-nowrap"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Add New Gesture</span>
          </button>
        </div>
      </div>

      {/* Add New Gesture Class Form */}
      {showAddForm && (
        <form
          onSubmit={handleAddGesture}
          className="bg-white border border-[#E6E4F2] rounded-2xl p-5 grid grid-cols-1 sm:grid-cols-12 gap-3 items-end"
        >
          <div className="sm:col-span-3">
            <label className="block text-xs font-medium text-[#29263A] mb-1">Gesture Name</label>
            <input
              type="text"
              required
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder="e.g. Namaste or Fifty Rupees"
              className="w-full px-3 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs"
            />
          </div>
          <div className="sm:col-span-3">
            <label className="block text-xs font-medium text-[#29263A] mb-1">Category</label>
            <select
              value={newCategory}
              onChange={(e) => setNewCategory(e.target.value)}
              className="w-full px-3 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs"
            >
              <option value="Fruits">Fruits</option>
              <option value="Vegetables">Vegetables</option>
              <option value="Common Words">Common Words</option>
              <option value="Market Conversation">Market Conversation</option>
              <option value="Custom">Custom</option>
            </select>
          </div>
          <div className="sm:col-span-3">
            <label className="block text-xs font-medium text-[#29263A] mb-1">Description</label>
            <input
              type="text"
              value={newDesc}
              onChange={(e) => setNewDesc(e.target.value)}
              placeholder="Optional ISL note"
              className="w-full px-3 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs"
            />
          </div>
          <div className="sm:col-span-3 flex items-center gap-3">
            <label className="flex items-center gap-1.5 text-xs text-[#29263A]">
              <input
                type="checkbox"
                checked={newDynamic}
                onChange={(e) => setNewDynamic(e.target.checked)}
                className="accent-[#8B7CF6]"
              />
              <span>Dynamic</span>
            </label>
            <button
              type="submit"
              className="flex-1 py-2 rounded-xl bg-[#29263A] text-white text-xs font-medium hover:bg-[#3A3650]"
            >
              Create & Record
            </button>
          </div>
        </form>
      )}

      {/* Sample Collector Modal */}
      {collectingGesture && (
        <div
          className="fixed inset-0 z-50 bg-[#29263A]/35 backdrop-blur-[1px] flex items-center justify-center p-3 sm:p-5"
          role="dialog"
          aria-modal="true"
          aria-label={`Collect samples for ${collectingGesture.name}`}
        >
          <div className="bg-white border border-[#C8C2EC] rounded-2xl p-4 sm:p-5 space-y-3.5 max-w-5xl w-full max-h-[92vh] overflow-y-auto shadow-xl">
            <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-[#F1F0FA]">
              <div>
                <h3 className="font-display font-semibold text-[#29263A] text-sm sm:text-base">
                  Collect Samples: {collectingGesture.name}
                </h3>
                <p className="text-xs text-[#77748A]">
                  {collectingGesture.category} · 10+ samples recommended per gesture
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    stopCamera();
                    onNavigate('conversation');
                  }}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#8B7CF6] text-xs font-medium text-white hover:bg-[#7A6AE8]"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>Test in Conversation</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    stopCamera();
                    onNavigate('training');
                  }}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#F1F0FA] text-xs font-medium text-[#29263A] hover:bg-[#E4E1F4]"
                >
                  <Cpu className="w-3.5 h-3.5 text-[#8B7CF6]" />
                  <span>Retrain Model</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    stopCamera();
                    setCollectingGesture(null);
                    setCollectorStatusMsg(null);
                  }}
                  className="p-1.5 rounded-lg text-[#77748A] hover:text-[#29263A]"
                  aria-label="Close sample collector"
                >
                  <X className="w-5 h-5" />
                </button>
              </div>
            </div>

            {collectorStatusMsg && (
              <div className="p-2.5 rounded-xl bg-[#F1F0FA] border border-[#C8C2EC] text-xs text-[#29263A] flex items-center justify-between gap-3">
                <span>{collectorStatusMsg}</span>
                <button
                  type="button"
                  onClick={() => {
                    stopCamera();
                    onNavigate('conversation');
                  }}
                  className="text-xs font-semibold text-[#8B7CF6] hover:underline whitespace-nowrap"
                >
                  Open Conversation Mode
                </button>
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
              <div className="lg:col-span-7 space-y-2.5">
                <div className="flex flex-wrap items-center gap-2">
                  {!isStreaming ? (
                    <button
                      type="button"
                      onClick={() => startCamera()}
                      disabled={isLoadingModel}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#8B7CF6] text-white text-xs font-medium hover:bg-[#7A6AE8]"
                    >
                      <Camera className="w-3.5 h-3.5" />
                      <span>{isLoadingModel ? 'Loading MediaPipe...' : 'Open Webcam'}</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={stopCamera}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#29263A] text-white text-xs font-medium"
                    >
                      <CameraOff className="w-3.5 h-3.5" />
                      <span>Stop Camera</span>
                    </button>
                  )}

                  <button
                    type="button"
                    disabled={!isStreaming || currentHands.length === 0 || recordingSequence}
                    onClick={handleCaptureStaticSample}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#65B89A] text-white text-xs font-medium disabled:opacity-40"
                  >
                    <Hand className="w-3.5 h-3.5" />
                    <span>Capture Static Sample</span>
                  </button>

                  <button
                    type="button"
                    disabled={!isStreaming || recordingSequence}
                    onClick={() => {
                      recordedSeqRef.current = [];
                      lastSeqCaptureRef.current = 0;
                      setSeqFramesRecorded(0);
                      setCollectorStatusMsg('Perform the action smoothly across ~1.2 seconds...');
                      setRecordingSequence(true);
                    }}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-[#F1F0FA] border border-[#E4E1F4] text-[#29263A] text-xs font-medium disabled:opacity-40"
                  >
                    <Video className="w-3.5 h-3.5 text-[#8B7CF6]" />
                    <span>
                      {recordingSequence ? `Perform Action (${seqFramesRecorded}/16)` : 'Record 16-Frame Sequence'}
                    </span>
                  </button>
                </div>

                {cameraError && (
                  <div className="p-2.5 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800">
                    {cameraError}
                  </div>
                )}

                <div className="relative w-full h-[clamp(230px,46vh,380px)] rounded-xl overflow-hidden bg-[#F1F0FA] border border-[#E4E1F4]">
                  <video ref={videoRef} playsInline muted className="w-full h-full object-contain -scale-x-100" />
                  <canvas ref={canvasRef} className="absolute inset-0 w-full h-full object-contain pointer-events-none" />
                  {!isStreaming && (
                    <div className="absolute inset-0 flex items-center justify-center p-4 text-center text-xs text-[#77748A]">
                      Click Open Webcam to capture full-frame MediaPipe hand landmarks for "{collectingGesture.name}"
                    </div>
                  )}
                </div>
              </div>

              <div className="lg:col-span-5 space-y-3">
              <div className="space-y-1.5">
                <div className="flex justify-between text-xs">
                  <span className="font-medium text-[#29263A]">Sample Collection Progress</span>
                  <span className="font-mono tabular-nums text-[#8B7CF6]">
                    {collectedSamples.length} / 10 recommended
                  </span>
                </div>
                <div className="h-2 rounded-full bg-[#F1F0FA] overflow-hidden">
                  <div
                    className="h-full bg-[#65B89A] transition-all"
                    style={{ width: `${Math.min(100, (collectedSamples.length / 10) * 100)}%` }}
                  />
                </div>
              </div>

              <div className="text-xs font-medium text-[#29263A] pt-1">
                Collected Samples ({collectedSamples.length})
              </div>
              {collectedSamples.length === 0 ? (
                <p className="text-xs text-[#77748A] py-8 text-center border border-dashed border-[#E4E1F4] rounded-xl">
                  No samples captured yet for this gesture.
                </p>
              ) : (
                <div className="grid grid-cols-2 gap-2 max-h-64 overflow-y-auto pr-1">
                  {collectedSamples.map((s) => (
                    <div
                      key={s.id}
                      className="rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] p-2 flex flex-col gap-1.5"
                    >
                      {s.thumbnailUrl ? (
                        <img
                          src={s.thumbnailUrl}
                          alt={`${s.gesture_name} sample`}
                          referrerPolicy="no-referrer"
                          className="w-full h-20 object-cover rounded-lg"
                        />
                      ) : (
                        <div className="w-full h-20 rounded-lg bg-[#F1F0FA] flex items-center justify-center text-[11px] font-mono text-[#77748A]">
                          {s.frame_count} frame(s)
                        </div>
                      )}
                      <div className="flex items-center justify-between text-[11px]">
                        <span className="font-mono text-[#77748A]">{s.frame_count}f</span>
                        <button
                          type="button"
                          disabled={deletingSampleId === s.id}
                          onClick={async () => {
                            if (deletingSampleId === s.id) return;
                            setDeletingSampleId(s.id);
                            setErrorMsg(null);
                            try {
                              const delRes = await api.deleteSample(s.id);
                              if (delRes.cloudId) {
                                void deleteSampleFromCloud(delRes.cloudId).catch(() => {});
                              }
                              setCollectedSamples((prev) => prev.filter((item) => item.id !== s.id));
                              await loadSamplesForGesture(collectingGesture.name);
                              await loadLibrary();
                              onDataChanged();
                            } catch (err) {
                              const msg = err instanceof Error ? err.message : 'Failed to delete sample';
                              if (msg.toLowerCase().includes('not found')) {
                                setCollectedSamples((prev) => prev.filter((item) => item.id !== s.id));
                                await loadSamplesForGesture(collectingGesture.name);
                                await loadLibrary();
                                onDataChanged();
                              } else {
                                setErrorMsg(msg);
                              }
                            } finally {
                              setDeletingSampleId(null);
                            }
                          }}
                          className="text-[#77748A] hover:text-rose-600 disabled:opacity-40"
                          title="Delete incorrect sample"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Gesture Vocabulary Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {filtered.map((g) => (
          <div
            key={g.id}
            className="bg-white border border-[#E6E4F2] rounded-2xl p-5 flex flex-col justify-between gap-4 hover:border-[#C8C2EC] transition-colors"
          >
            <div className="space-y-3">
              {g.preview_image ? (
                <img
                  src={g.preview_image}
                  alt={`Captured sample for ${g.name}`}
                  referrerPolicy="no-referrer"
                  className="w-full h-36 object-cover rounded-xl border border-[#F1F0FA]"
                />
              ) : (
                <div className="w-full h-36 rounded-xl bg-[#FAFAFF] border border-[#F1F0FA] flex flex-col items-center justify-center text-center px-4">
                  <Hand className="w-6 h-6 text-[#8B7CF6]/70 mb-1.5" />
                  <span className="text-xs font-medium text-[#29263A]">No verified sample captured yet</span>
                  <span className="text-[11px] text-[#77748A] mt-0.5">
                    Record webcam landmarks or import labeled ISL dataset
                  </span>
                </div>
              )}

              <div>
                <div className="text-xs text-[#77748A]">
                  {g.category} · {g.is_dynamic ? 'Dynamic' : 'Static'}
                </div>
                <h3 className="font-display font-semibold text-[#29263A] text-base mt-0.5">{g.name}</h3>
              </div>
            </div>

            <div className="pt-3 border-t border-[#F1F0FA] flex items-center justify-between gap-2 text-xs">
              <div className="font-mono tabular-nums">
                <span className="text-[#29263A] font-medium">{g.valid_sample_count} samples</span>
                <span className="text-[#77748A] ml-2">
                  ·{' '}
                  {g.recognition_mode === 'trained_model'
                    ? 'ML Trained'
                    : g.recognition_mode === 'sample_match'
                    ? 'Live Match Ready'
                    : g.training_status === 'ready_to_train'
                    ? 'Untrained'
                    : 'Needs Data'}
                </span>
              </div>

              <button
                type="button"
                onClick={() => {
                  setCollectorStatusMsg(null);
                  setCollectingGesture(g);
                  loadSamplesForGesture(g.name);
                }}
                className="px-3 py-1.5 rounded-xl bg-[#F1F0FA] text-[#29263A] font-medium hover:bg-[#E4E1F4] whitespace-nowrap"
              >
                Collect Samples
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
