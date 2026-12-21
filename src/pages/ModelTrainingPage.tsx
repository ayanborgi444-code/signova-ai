import React, { useCallback, useEffect, useState } from 'react';
import { Check, Cpu, Play, Square } from 'lucide-react';
import { api, getWsUrl } from '../services/api';
import { syncActivatedModelToCloud, syncModelVersionToCloud } from '../services/cloudSync';
import type { DatasetRecord, NavPageId, TrainingRunRecord, TrainingStatusResponse } from '../types/signova';

interface ModelTrainingPageProps {
  onTrainingFinished: () => void;
  onNotify: (title: string, detail: string, level?: 'info' | 'success' | 'warning' | 'error') => void;
  onNavigate: (page: NavPageId) => void;
}

export const ModelTrainingPage: React.FC<ModelTrainingPageProps> = ({
  onTrainingFinished,
  onNotify,
  onNavigate,
}) => {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [availableClasses, setAvailableClasses] = useState<
    Array<{ name: string; valid_samples: number; dynamic_samples: number }>
  >([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('all');
  const [selectedClasses, setSelectedClasses] = useState<string[]>([]);
  const [algorithm, setAlgorithm] = useState<'ensemble_voting' | 'random_forest' | 'svm' | 'knn' | 'lstm_sequence'>('ensemble_voting');

  const [valSplit, setValSplit] = useState(0.15);
  const [testSplit, setTestSplit] = useState(0.15);
  const [nEstimators, setNEstimators] = useState(45);
  const [maxDepth, setMaxDepth] = useState(13);
  const [epochs, setEpochs] = useState(35);
  const [learningRate, setLearningRate] = useState(0.02);
  const [cParam, setCParam] = useState(1.2);
  const [kNeighbors, setKNeighbors] = useState(5);

  const [status, setStatus] = useState<TrainingStatusResponse | null>(null);
  const [history, setHistory] = useState<TrainingRunRecord[]>([]);
  const [savedModels, setSavedModels] = useState<
    Array<{
      id: number;
      version: string;
      algorithm: string;
      train_accuracy: number;
      val_accuracy: number;
      test_accuracy: number;
      f1_score: number;
      is_active: number;
      created_at: string;
    }>
  >([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    try {
      const [dsRes, clsRes, stRes, histRes] = await Promise.all([
        api.listDatasets(),
        api.datasetClasses(),
        api.trainingStatus(),
        api.trainingHistory(),
      ]);
      setDatasets(dsRes.datasets);
      setAvailableClasses(clsRes.classes);
      setSelectedClasses((prev) =>
        prev.length > 0 ? prev : clsRes.classes.filter((c) => c.valid_samples >= 3).map((c) => c.name)
      );
      setStatus(stRes);
      setHistory(histRes.runs);
      setSavedModels(histRes.models as typeof savedModels);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load training configuration');
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  // Live WebSocket updates + polling safety net during active training
  useEffect(() => {
    const ws = new WebSocket(getWsUrl('/ws/training'));
    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data) as {
          type: string;
          state?: TrainingStatusResponse & { latestLog?: string };
          version?: string;
        };
        if (msg.type === 'training_snapshot' && msg.state) {
          setStatus((prev) => ({ ...(prev || {}), ...msg.state! }));
        } else if (msg.type === 'training_update' && msg.state) {
          setStatus((prev) => ({
            ...(prev || { logs: [], activeModelVersion: null }),
            ...msg.state!,
            logs: msg.state!.latestLog
              ? [...(prev?.logs || []), msg.state!.latestLog].slice(-150)
              : prev?.logs || [],
          }));
        } else if (msg.type === 'training_completed') {
          if (msg.version) {
            void syncModelVersionToCloud(msg.version).catch(() => {});
          }
          onNotify('Model Training Completed', `Saved & activated model ${msg.version}`, 'success');
          loadData();
          onTrainingFinished();
        }
      } catch {
        // ignore
      }
    };
    return () => ws.close();
  }, [loadData, onNotify, onTrainingFinished]);

  useEffect(() => {
    if (status?.status !== 'running') return;
    const timer = setInterval(async () => {
      try {
        const st = await api.trainingStatus();
        setStatus(st);
        if (st.status !== 'running') {
          loadData();
          onTrainingFinished();
        }
      } catch {
        // ignore
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [status?.status, loadData, onTrainingFinished]);

  const handleStart = async () => {
    setErrorMsg(null);
    try {
      await api.startTraining({
        algorithm,
        selectedClasses,
        datasetId: selectedDatasetId === 'all' ? null : Number(selectedDatasetId),
        valSplit,
        testSplit,
        nEstimators,
        maxDepth,
        epochs,
        learningRate,
        cParam,
        kNeighbors,
      });
      const st = await api.trainingStatus();
      setStatus(st);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to start training';
      setErrorMsg(msg);
      onNotify('Training Cannot Start', msg, 'warning');
    }
  };

  const handleStop = async () => {
    await api.stopTraining();
  };

  const toggleClass = (name: string) => {
    setSelectedClasses((prev) =>
      prev.includes(name) ? prev.filter((c) => c !== name) : [...prev, name]
    );
  };

  const isRunning = status?.status === 'running';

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

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Training Configuration */}
        <div className="xl:col-span-7 bg-white border border-[#E6E4F2] rounded-2xl p-6 space-y-6">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="font-display font-semibold text-[#29263A] text-base">
                Configure Machine Learning Pipeline
              </h2>
              <p className="text-xs text-[#77748A] mt-0.5">
                Group-aware train / validation / test split prevents frame leakage across recordings.
              </p>
            </div>
            <Cpu className="w-5 h-5 text-[#8B7CF6]" />
          </div>

          {/* Dataset & Algorithm Selection */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-[#29263A] mb-1.5">Dataset Source</label>
              <select
                value={selectedDatasetId}
                onChange={(e) => setSelectedDatasetId(e.target.value)}
                className="w-full px-3.5 py-2.5 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-sm text-[#29263A]"
              >
                <option value="all">All Valid Samples (Collected + Datasets)</option>
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.sample_count} samples)
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-[#29263A] mb-1.5">Model Architecture</label>
              <select
                value={algorithm}
                onChange={(e) => setAlgorithm(e.target.value as typeof algorithm)}
                className="w-full px-3.5 py-2.5 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-sm text-[#29263A]"
              >
                <option value="ensemble_voting">Soft-Voting Ensemble (RF + RBF-SVM + k-NN)</option>
                <option value="random_forest">Random Forest (CART Gini Ensemble)</option>
                <option value="svm">SVM — RBF Kernel (Random Fourier Features)</option>
                <option value="knn">Weighted k-NN (Standardized Metric Space)</option>
                <option value="lstm_sequence">Sequential LSTM / RNN (Dynamic Gestures)</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 p-3 rounded-xl bg-[#FAFAFF] border border-[#E4E1F4] text-[11px]">
            <div>
              <div className="font-semibold text-[#29263A]">292-D Features</div>
              <div className="text-[#77748A]">3D Pose + Vel + Curls</div>
            </div>
            <div>
              <div className="font-semibold text-[#29263A]">StandardScaler</div>
              <div className="text-[#77748A]">Z-Score fit on train split</div>
            </div>
            <div>
              <div className="font-semibold text-[#29263A]">No-Leakage Split</div>
              <div className="text-[#77748A]">Group-aware stratification</div>
            </div>
            <div>
              <div className="font-semibold text-[#29263A]">Stratified K-Fold CV</div>
              <div className="text-[#77748A]">Out-of-fold generalization</div>
            </div>
          </div>

          {/* Class Selection */}
          <div>
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-medium text-[#29263A]">
                Gesture Classes ({selectedClasses.length} selected)
              </span>
              {availableClasses.length > 0 && (
                <button
                  type="button"
                  onClick={() =>
                    setSelectedClasses(
                      selectedClasses.length === availableClasses.length
                        ? []
                        : availableClasses.map((c) => c.name)
                    )
                  }
                  className="text-xs text-[#8B7CF6] hover:underline"
                >
                  {selectedClasses.length === availableClasses.length ? 'Deselect All' : 'Select All'}
                </button>
              )}
            </div>

            {availableClasses.length === 0 ? (
              <div className="p-6 rounded-xl border border-dashed border-[#E4E1F4] bg-[#FAFAFF] text-center space-y-2">
                <p className="text-xs font-medium text-[#29263A]">
                  No preprocessed gesture samples found in SQLite
                </p>
                <p className="text-xs text-[#77748A]">
                  Record webcam samples in Gesture Library or upload/extract an ISL dataset in Dataset Manager first.
                </p>
                <div className="flex justify-center gap-2 pt-2">
                  <button
                    type="button"
                    onClick={() => onNavigate('library')}
                    className="px-3 py-1.5 rounded-xl bg-[#8B7CF6] text-white text-xs font-medium"
                  >
                    Collect Webcam Samples
                  </button>
                  <button
                    type="button"
                    onClick={() => onNavigate('dataset')}
                    className="px-3 py-1.5 rounded-xl bg-white border border-[#E4E1F4] text-xs font-medium"
                  >
                    Upload Dataset
                  </button>
                </div>
              </div>
            ) : (
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-2 max-h-48 overflow-y-auto p-1">
                {availableClasses.map((c) => {
                  const active = selectedClasses.includes(c.name);
                  return (
                    <button
                      key={c.name}
                      type="button"
                      onClick={() => toggleClass(c.name)}
                      className={`px-3 py-2 rounded-xl border text-left text-xs transition-colors flex items-center justify-between ${
                        active
                          ? 'bg-[#F1F0FA] border-[#8B7CF6] text-[#29263A]'
                          : 'bg-white border-[#E4E1F4] text-[#77748A]'
                      }`}
                    >
                      <span className="truncate font-medium">{c.name}</span>
                      <span className="font-mono text-[11px] ml-1 shrink-0">{c.valid_samples}</span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Hyperparameters & Split Ratios */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2 border-t border-[#F1F0FA]">
            <div>
              <label className="block text-[11px] text-[#77748A] mb-1">Val Split</label>
              <input
                type="number"
                step={0.05}
                min={0.1}
                max={0.3}
                value={valSplit}
                onChange={(e) => setValSplit(Number(e.target.value))}
                className="w-full px-3 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs font-mono"
              />
            </div>
            <div>
              <label className="block text-[11px] text-[#77748A] mb-1">Test Split</label>
              <input
                type="number"
                step={0.05}
                min={0.1}
                max={0.35}
                value={testSplit}
                onChange={(e) => setTestSplit(Number(e.target.value))}
                className="w-full px-3 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs font-mono"
              />
            </div>

            {(algorithm === 'random_forest' || algorithm === 'ensemble_voting') && (
              <>
                <div>
                  <label className="block text-[11px] text-[#77748A] mb-1">Trees (n_estimators)</label>
                  <input
                    type="number"
                    min={10}
                    max={120}
                    value={nEstimators}
                    onChange={(e) => setNEstimators(Number(e.target.value))}
                    className="w-full px-3 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs font-mono"
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-[#77748A] mb-1">Max Depth</label>
                  <input
                    type="number"
                    min={3}
                    max={20}
                    value={maxDepth}
                    onChange={(e) => setMaxDepth(Number(e.target.value))}
                    className="w-full px-3 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs font-mono"
                  />
                </div>
              </>
            )}

            {(algorithm === 'svm' || algorithm === 'ensemble_voting' || algorithm === 'lstm_sequence') && (
              <div>
                <label className="block text-[11px] text-[#77748A] mb-1">Epochs</label>
                <input
                  type="number"
                  min={10}
                  max={120}
                  value={epochs}
                  onChange={(e) => setEpochs(Number(e.target.value))}
                  className="w-full px-3 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs font-mono"
                />
              </div>
            )}

            {(algorithm === 'svm' || algorithm === 'ensemble_voting') && (
              <div>
                <label className="block text-[11px] text-[#77748A] mb-1">SVM Margin (C)</label>
                <input
                  type="number"
                  step={0.25}
                  min={0.1}
                  max={10}
                  value={cParam}
                  onChange={(e) => setCParam(Number(e.target.value))}
                  className="w-full px-3 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs font-mono"
                />
              </div>
            )}

            {(algorithm === 'knn' || algorithm === 'ensemble_voting') && (
              <div>
                <label className="block text-[11px] text-[#77748A] mb-1">Neighbors (k)</label>
                <input
                  type="number"
                  min={1}
                  max={15}
                  value={kNeighbors}
                  onChange={(e) => setKNeighbors(Number(e.target.value))}
                  className="w-full px-3 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs font-mono"
                />
              </div>
            )}

            {algorithm === 'lstm_sequence' && (
              <div>
                <label className="block text-[11px] text-[#77748A] mb-1">Learning Rate</label>
                <input
                  type="number"
                  step={0.005}
                  min={0.001}
                  max={0.1}
                  value={learningRate}
                  onChange={(e) => setLearningRate(Number(e.target.value))}
                  className="w-full px-3 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs font-mono"
                />
              </div>
            )}
          </div>

          <div className="flex items-center gap-3 pt-2">
            {!isRunning ? (
              <button
                type="button"
                onClick={handleStart}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[#8B7CF6] text-white text-sm font-medium hover:bg-[#7A6AE8] transition-colors"
              >
                <Play className="w-4 h-4" />
                <span>Start Training</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={handleStop}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-rose-600 text-white text-sm font-medium hover:bg-rose-700 transition-colors"
              >
                <Square className="w-4 h-4" />
                <span>Stop Training Safely</span>
              </button>
            )}
          </div>
        </div>

        {/* Live Progress & Logs */}
        <div className="xl:col-span-5 bg-white border border-[#E6E4F2] rounded-2xl p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="font-display font-semibold text-[#29263A] text-sm">Training Execution & Logs</h3>
            <span className="font-mono text-xs text-[#77748A]">{status?.status || 'idle'}</span>
          </div>

          <div className="p-4 rounded-xl bg-[#FAFAFF] border border-[#F1F0FA] space-y-2">
            <div className="flex justify-between text-xs">
              <span className="font-medium text-[#29263A]">{status?.stage || 'Ready to train'}</span>
              <span className="font-mono tabular-nums text-[#8B7CF6]">{status?.progress ?? 0}%</span>
            </div>
            <div className="h-2 rounded-full bg-[#F1F0FA] overflow-hidden">
              <div
                className={`h-full transition-all duration-200 ${
                  status?.status === 'failed' ? 'bg-rose-500' : 'bg-[#8B7CF6]'
                }`}
                style={{ width: `${status?.progress ?? 0}%` }}
              />
            </div>
            {status?.error && <p className="text-xs text-rose-600 mt-1">{status.error}</p>}
          </div>

          <div className="bg-[#FAFAFF] border border-[#F1F0FA] rounded-xl p-3 h-64 overflow-y-auto font-mono text-[11px] text-[#29263A] space-y-1">
            {!status?.logs || status.logs.length === 0 ? (
              <div className="text-[#77748A]">Training logs will stream here when a run starts.</div>
            ) : (
              status.logs.map((line, i) => (
                <div key={i} className="leading-relaxed">
                  {line}
                </div>
              ))
            )}
          </div>
        </div>
      </div>

      {/* Saved Model Versions & Run History */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-[#E6E4F2] rounded-2xl p-6">
          <h3 className="font-display font-semibold text-[#29263A] text-sm mb-3">Saved Model Versions</h3>
          {savedModels.length === 0 ? (
            <p className="text-xs text-[#77748A] py-6 text-center">No model versions saved yet.</p>
          ) : (
            <div className="divide-y divide-[#F1F0FA]">
              {savedModels.map((m) => (
                <div key={m.id} className="py-3 flex items-center justify-between text-xs">
                  <div>
                    <div className="font-mono font-semibold text-[#29263A]">{m.version}</div>
                    <div className="text-[#77748A]">
                      {m.algorithm} · Train {(m.train_accuracy * 100).toFixed(1)}% · Val {(m.val_accuracy * 100).toFixed(1)}% · Test{' '}
                      {(m.test_accuracy * 100).toFixed(1)}%
                    </div>
                  </div>
                  {m.is_active === 1 ? (
                    <span className="inline-flex items-center gap-1 text-[#65B89A] font-medium">
                      <Check className="w-3.5 h-3.5" /> Active
                    </span>
                  ) : (
                    <button
                      type="button"
                      onClick={async () => {
                        setErrorMsg(null);
                        try {
                          await api.activateModel(m.version);
                          void syncActivatedModelToCloud(m.version).catch(() => {});
                          onNotify('Model Activated', `Switched live recognition to ${m.version}`, 'info');
                          await loadData();
                          onTrainingFinished();
                        } catch (err) {
                          setErrorMsg(err instanceof Error ? err.message : 'Failed to activate model');
                        }
                      }}
                      className="px-3 py-1.5 rounded-lg bg-[#F1F0FA] text-[#29263A] hover:bg-[#E4E1F4]"
                    >
                      Activate
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="bg-white border border-[#E6E4F2] rounded-2xl p-6">
          <h3 className="font-display font-semibold text-[#29263A] text-sm mb-3">Recent Training Runs</h3>
          {history.length === 0 ? (
            <p className="text-xs text-[#77748A] py-6 text-center">No training runs executed yet.</p>
          ) : (
            <div className="divide-y divide-[#F1F0FA] max-h-60 overflow-y-auto">
              {history.map((r) => (
                <div key={r.id} className="py-2.5 flex items-center justify-between text-xs">
                  <div>
                    <span className="font-medium text-[#29263A]">Run #{r.id} · {r.algorithm}</span>
                    <div className="text-[#77748A]">{r.current_stage}</div>
                  </div>
                  <span
                    className={`font-mono font-medium ${
                      r.status === 'completed'
                        ? 'text-[#65B89A]'
                        : r.status === 'failed'
                        ? 'text-rose-600'
                        : 'text-[#77748A]'
                    }`}
                  >
                    {r.status}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
