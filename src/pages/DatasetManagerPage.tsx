import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Cpu,
  Download,
  FileArchive,
  FolderOpen,
  Globe,
  Play,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../services/api';
import { extractLandmarksFromImageFile, extractLandmarksFromVideoFile } from '../services/mediapipe';
import type { DatasetInspection, DatasetRecord, HandDetection, NavPageId } from '../types/signova';

interface DatasetManagerPageProps {
  onNotify: (title: string, detail: string, level?: 'info' | 'success' | 'warning' | 'error') => void;
  onDatasetChanged: () => void;
  onNavigate?: (page: NavPageId) => void;
}

const CORE_HF_CLASSES = ['hello', 'thank_you', 'goodbye', 'yes', 'no', 'please', 'sorry', 'help', 'market', 'water'];

export const DatasetManagerPage: React.FC<DatasetManagerPageProps> = ({ onNotify, onDatasetChanged, onNavigate }) => {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [selectedDataset, setSelectedDataset] = useState<DatasetRecord | null>(null);
  const [inspection, setInspection] = useState<DatasetInspection | null>(null);
  const [classesSummary, setClassesSummary] = useState<
    Array<{ name: string; category: string; total_samples: number; valid_samples: number }>
  >([]);

  const [datasetName, setDatasetName] = useState('');
  const [localFolderPath, setLocalFolderPath] = useState('');
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Label mapping config
  const [labelCol, setLabelCol] = useState('label');
  const [fileCol, setFileCol] = useState('filename');
  const [defaultLabel, setDefaultLabel] = useState('');

  // Preprocessing state
  const [preprocessing, setPreprocessing] = useState(false);
  const [prepProgress, setPrepProgress] = useState({ done: 0, total: 0, valid: 0, skipped: 0, currentFile: '' });

  // Hugging Face importer state
  const [hfRepoId, setHfRepoId] = useState('Angirekula/isl-isolated-40words');
  const [hfClasses, setHfClasses] = useState<string[]>([]);
  const [hfSelectedClasses, setHfSelectedClasses] = useState<string[]>(CORE_HF_CLASSES);
  const [hfMaxPerClass, setHfMaxPerClass] = useState(8);
  const [hfLoadingClasses, setHfLoadingClasses] = useState(false);
  const [hfDownloading, setHfDownloading] = useState(false);
  const [hfProgress, setHfProgress] = useState({ completedFiles: 0, totalFiles: 0, currentClass: '' });

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadAll = useCallback(async (targetId?: number) => {
    try {
      const [listRes, clsRes] = await Promise.all([api.listDatasets(), api.datasetClasses()]);
      setDatasets(listRes.datasets);
      setClassesSummary(clsRes.classes);

      const idToInspect = targetId ?? listRes.datasets[0]?.id;
      if (idToInspect) {
        const inspRes = await api.inspectDataset(idToInspect);
        setSelectedDataset(inspRes.dataset);
        setInspection(inspRes.inspection);
      } else {
        setSelectedDataset(null);
        setInspection(null);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load datasets');
    }
  }, []);

  useEffect(() => {
    loadAll();
    setHfLoadingClasses(true);
    api
      .listHuggingFaceClasses('Angirekula/isl-isolated-40words')
      .then((res) => setHfClasses(res.classes))
      .catch(() => {})
      .finally(() => setHfLoadingClasses(false));
  }, [loadAll]);

  const handleUploadFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList);
    if (files.length === 0) return;
    setErrorMsg(null);
    setUploading(true);

    try {
      const fd = new FormData();
      fd.append('name', datasetName.trim() || files[0].name.replace(/\.(zip|tar|tgz|tar\.gz|csv)$/i, ''));
      const relPaths = files.map((f) => (f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name);
      fd.append('relativePaths', JSON.stringify(relPaths));
      for (const f of files) {
        fd.append('files', f);
      }

      const res = await api.uploadDataset(fd);
      setDatasetName('');
      onNotify(
        'Dataset Uploaded & Inspected',
        `${res.dataset.name}: ${res.inspection.totalFiles} files across ${Object.keys(res.inspection.classes).length} detected labels.`,
        'success'
      );
      if (res.csvIngestResult) {
        onNotify(
          'CSV Landmarks Imported',
          `Ingested ${res.csvIngestResult.imported} samples across ${res.csvIngestResult.classesFound.length} classes.`,
          'success'
        );
      }
      await loadAll(res.dataset.id);
      onDatasetChanged();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Upload failed';
      setErrorMsg(msg);
      onNotify('Dataset Upload Error', msg, 'error');
    } finally {
      setUploading(false);
    }
  };

  const handleInspectLocal = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!localFolderPath.trim()) return;
    setErrorMsg(null);
    setUploading(true);
    try {
      const res = await api.inspectLocalDataset(localFolderPath.trim(), datasetName.trim() || undefined);
      onNotify(
        'Local Folder Inspected',
        `Found ${res.inspection.totalFiles} files in ${Object.keys(res.inspection.classes).length} classes.`,
        'success'
      );
      await loadAll(res.dataset.id);
      onDatasetChanged();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Local inspection failed';
      setErrorMsg(msg);
    } finally {
      setUploading(false);
    }
  };

  const handleApplyLabelConfig = async () => {
    if (!selectedDataset) return;
    setErrorMsg(null);
    try {
      const res = await api.configureDatasetLabels({
        datasetId: selectedDataset.id,
        labelColumn: labelCol,
        fileColumn: fileCol,
        defaultLabel: defaultLabel.trim() || undefined,
      });
      if (res.inspection) setInspection(res.inspection);
      onNotify('Label Configuration Updated', 'Dataset label mapping has been updated.', 'success');
      await loadAll(selectedDataset.id);
      onDatasetChanged();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to configure labels');
    }
  };

  const runMediaPreprocessing = async (
    targetDataset: DatasetRecord,
    targetInspection: DatasetInspection
  ): Promise<number> => {
    const items = targetInspection.sampleMediaItems.filter((m) => m.mediaType !== 'csv' && m.inferredLabel);
    if (items.length === 0) {
      setErrorMsg('No labeled image or video files available to preprocess. Configure label mapping first.');
      return 0;
    }

    setErrorMsg(null);
    setPreprocessing(true);
    setPrepProgress({ done: 0, total: items.length, valid: 0, skipped: 0, currentFile: '' });

    const batch: Array<{
      gestureName: string;
      sourceType: 'uploaded_image' | 'uploaded_video';
      groupId: string;
      frames: HandDetection[][];
      isValid: boolean;
    }> = [];

    let validCount = 0;
    let skippedCount = 0;

    try {
      for (let i = 0; i < items.length; i++) {
        const item = items[i];
        setPrepProgress({
          done: i,
          total: items.length,
          valid: validCount,
          skipped: skippedCount,
          currentFile: item.relativePath,
        });

        const mediaUrl = `/api/dataset/media?datasetId=${targetDataset.id}&path=${encodeURIComponent(
          item.relativePath
        )}`;
        let frames: HandDetection[][] = [];
        try {
          if (item.mediaType === 'image') {
            const hands = await extractLandmarksFromImageFile(mediaUrl);
            if (hands.length > 0) frames = [hands];
          } else {
            frames = await extractLandmarksFromVideoFile(mediaUrl, 12);
          }
        } catch {
          frames = [];
        }

        const isValid = frames.length > 0;
        if (isValid) validCount++;
        else skippedCount++;

        batch.push({
          gestureName: item.inferredLabel!,
          sourceType: item.mediaType === 'image' ? 'uploaded_image' : 'uploaded_video',
          groupId: item.signerId || item.relativePath.replace(/\.[^/.]+$/, ''),
          frames,
          isValid,
        });

        // Flush every 15 items
        if (batch.length >= 15 || i === items.length - 1) {
          await api.ingestDatasetSamples(targetDataset.id, batch.splice(0, batch.length));
        }
      }

      setPrepProgress({
        done: items.length,
        total: items.length,
        valid: validCount,
        skipped: skippedCount,
        currentFile: 'Completed',
      });
      onNotify(
        'Dataset Preprocessing Complete',
        `Extracted MediaPipe landmarks for ${validCount} valid samples (${skippedCount} had no detected hands).`,
        'success'
      );
      await loadAll(targetDataset.id);
      onDatasetChanged();
      return validCount;
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Preprocessing failed');
      return validCount;
    } finally {
      setPreprocessing(false);
    }
  };

  const handlePreprocessMedia = async () => {
    if (!selectedDataset || !inspection) return;
    await runMediaPreprocessing(selectedDataset, inspection);
  };

  const handleHuggingFaceImport = async (autoPreprocessAndTrain: boolean) => {
    setErrorMsg(null);
    setHfDownloading(true);
    setHfProgress({ completedFiles: 0, totalFiles: 0, currentClass: 'Connecting to Hugging Face...' });

    const poll = window.setInterval(() => {
      api
        .huggingFaceStatus()
        .then((st) => {
          if (st.active) {
            setHfProgress({
              completedFiles: st.completedFiles,
              totalFiles: st.totalFiles,
              currentClass: st.currentClass,
            });
          }
        })
        .catch(() => {});
    }, 500);

    try {
      const res = await api.importHuggingFaceDataset({
        repoId: hfRepoId,
        classes: hfSelectedClasses,
        maxPerClass: hfMaxPerClass,
      });
      window.clearInterval(poll);
      setHfDownloading(false);
      setSelectedDataset(res.dataset);
      setInspection(res.inspection);

      onNotify(
        'Hugging Face Dataset Downloaded',
        `Downloaded ${res.downloadedVideos} ISL video clips across ${Object.keys(res.inspection.classes).length} words.`,
        'success'
      );
      await loadAll(res.dataset.id);
      onDatasetChanged();

      if (autoPreprocessAndTrain) {
        const validCount = await runMediaPreprocessing(res.dataset, res.inspection);
        if (validCount >= 6) {
          const trainedLabels = Object.keys(res.inspection.classes);
          await api.startTraining({
            algorithm: 'random_forest',
            selectedClasses: trainedLabels,
            datasetId: res.dataset.id,
            valSplit: 0.15,
            testSplit: 0.15,
            nEstimators: 45,
            maxDepth: 14,
          });
          onNotify('Training Started', `Training Random Forest model on ${trainedLabels.length} ISL words from ${hfRepoId}.`, 'info');
          onDatasetChanged();
          if (onNavigate) onNavigate('training');
        }
      }
    } catch (err) {
      window.clearInterval(poll);
      setHfDownloading(false);
      const msg = err instanceof Error ? err.message : 'Hugging Face import failed';
      setErrorMsg(msg);
      onNotify('Hugging Face Import Error', msg, 'error');
    }
  };

  const handleRemoveInvalid = async () => {
    try {
      const res = await api.removeInvalidSamples();
      onNotify('Cleaned Dataset', `Removed ${res.removedCount} samples without valid hand landmarks.`, 'info');
      await loadAll(selectedDataset?.id);
      onDatasetChanged();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to remove invalid samples');
    }
  };

  const chartData = inspection
    ? Object.entries(inspection.classes)
        .map(([label, count]) => ({ label, count }))
        .slice(0, 20)
    : classesSummary.map((c) => ({ label: c.name, count: c.valid_samples })).slice(0, 20);

  return (
    <div className="space-y-6">
      {errorMsg && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800 flex items-center justify-between">
          <span>{errorMsg}</span>
          <button type="button" onClick={() => setErrorMsg(null)} className="underline ml-4">
            Dismiss
          </button>
        </div>
      )}

      {/* Direct Hugging Face ISL-40 Dataset Importer */}
      <div className="bg-white border border-[#E6E4F2] rounded-2xl p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <Globe className="w-4 h-4 text-[#8B7CF6]" />
              <h2 className="font-display font-semibold text-[#29263A] text-base">
                Import Directly from Hugging Face Dataset
              </h2>
            </div>
            <p className="text-xs text-[#77748A] mt-0.5">
              Download real ISL `.mp4` video clips and `.json` signer metadata directly from Hugging Face (`Angirekula/isl-isolated-40words`) and extract MediaPipe landmarks.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setHfLoadingClasses(true);
                api
                  .listHuggingFaceClasses(hfRepoId)
                  .then((r) => setHfClasses(r.classes))
                  .catch((e) => setErrorMsg(e instanceof Error ? e.message : 'Failed to load HF classes'))
                  .finally(() => setHfLoadingClasses(false));
              }}
              disabled={hfLoadingClasses}
              className="px-3 py-1.5 rounded-xl bg-[#F1F0FA] text-xs font-medium text-[#29263A] hover:bg-[#E4E1F4]"
            >
              {hfLoadingClasses ? 'Loading...' : 'Refresh Classes'}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
          <div className="md:col-span-5">
            <label className="block text-[11px] font-medium text-[#77748A] mb-1">Hugging Face Dataset Repo</label>
            <input
              type="text"
              value={hfRepoId}
              onChange={(e) => setHfRepoId(e.target.value)}
              className="w-full px-3.5 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs font-mono text-[#29263A]"
            />
          </div>
          <div className="md:col-span-3">
            <label className="block text-[11px] font-medium text-[#77748A] mb-1">Clips Per Word</label>
            <select
              value={hfMaxPerClass}
              onChange={(e) => setHfMaxPerClass(Number(e.target.value))}
              className="w-full px-3.5 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs text-[#29263A]"
            >
              <option value={6}>6 clips / word (Fast Training)</option>
              <option value={10}>10 clips / word (Balanced)</option>
              <option value={18}>18 clips / word (High Accuracy)</option>
              <option value={36}>Up to 36 clips / word (Full)</option>
            </select>
          </div>
          <div className="md:col-span-4 flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setHfSelectedClasses(CORE_HF_CLASSES)}
              className="px-3 py-2 rounded-xl border border-[#E4E1F4] bg-white text-xs text-[#29263A] hover:bg-[#FAFAFF]"
            >
              Core 10 Words
            </button>
            <button
              type="button"
              onClick={() => setHfSelectedClasses(hfClasses.length > 0 ? hfClasses : CORE_HF_CLASSES)}
              className="px-3 py-2 rounded-xl border border-[#E4E1F4] bg-white text-xs text-[#29263A] hover:bg-[#FAFAFF]"
            >
              All {hfClasses.length || 40} Words
            </button>
            <button
              type="button"
              onClick={() => setHfSelectedClasses([])}
              className="px-3 py-2 rounded-xl border border-[#E4E1F4] bg-white text-xs text-[#77748A]"
            >
              Clear
            </button>
          </div>
        </div>

        {hfClasses.length > 0 && (
          <div className="flex flex-wrap gap-1.5 max-h-36 overflow-y-auto p-2 rounded-xl bg-[#FAFAFF] border border-[#F1F0FA]">
            {hfClasses.map((cls) => {
              const selected = hfSelectedClasses.includes(cls);
              return (
                <button
                  key={cls}
                  type="button"
                  onClick={() =>
                    setHfSelectedClasses((prev) =>
                      prev.includes(cls) ? prev.filter((c) => c !== cls) : [...prev, cls]
                    )
                  }
                  className={`px-2.5 py-1 rounded-lg text-xs font-medium transition-colors ${
                    selected
                      ? 'bg-[#8B7CF6] text-white'
                      : 'bg-white border border-[#E4E1F4] text-[#77748A] hover:text-[#29263A]'
                  }`}
                >
                  {cls.replace(/_/g, ' ')}
                </button>
              );
            })}
          </div>
        )}

        {(hfDownloading || preprocessing) && (
          <div className="p-4 rounded-xl bg-[#F1F0FA] border border-[#E4E1F4] space-y-2">
            <div className="flex justify-between text-xs font-medium text-[#29263A]">
              <span>
                {hfDownloading
                  ? `Downloading from Hugging Face (${hfProgress.currentClass})...`
                  : `Extracting MediaPipe Landmarks: ${prepProgress.currentFile}`}
              </span>
              <span className="font-mono tabular-nums">
                {hfDownloading
                  ? `${hfProgress.completedFiles}/${hfProgress.totalFiles || '...'} files`
                  : `${prepProgress.done}/${prepProgress.total} (Valid: ${prepProgress.valid}, No Hands: ${prepProgress.skipped})`}
              </span>
            </div>
            <div className="h-2 rounded-full bg-white overflow-hidden">
              <div
                className="h-full bg-[#8B7CF6] transition-all"
                style={{
                  width: hfDownloading
                    ? `${(hfProgress.completedFiles / Math.max(1, hfProgress.totalFiles)) * 100}%`
                    : `${(prepProgress.done / Math.max(1, prepProgress.total)) * 100}%`,
                }}
              />
            </div>
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={hfDownloading || preprocessing || hfSelectedClasses.length < 2}
            onClick={() => handleHuggingFaceImport(true)}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-[#8B7CF6] text-white text-xs font-medium hover:bg-[#7A6AE8] disabled:opacity-50"
          >
            <Cpu className="w-4 h-4" />
            <span>
              Download, Extract Landmarks & Train ({hfSelectedClasses.length} words)
            </span>
          </button>
          <button
            type="button"
            disabled={hfDownloading || preprocessing || hfSelectedClasses.length === 0}
            onClick={() => handleHuggingFaceImport(false)}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[#F1F0FA] border border-[#E4E1F4] text-[#29263A] text-xs font-medium hover:bg-[#E4E1F4] disabled:opacity-50"
          >
            <Download className="w-4 h-4 text-[#8B7CF6]" />
            <span>Download & Inspect Only</span>
          </button>
        </div>
      </div>

      {/* Upload & Local Path Row */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 bg-white border border-[#E6E4F2] rounded-2xl p-6 space-y-4">
          <div>
            <h2 className="font-display font-semibold text-[#29263A] text-base">
              Upload ISL Dataset Archive or Media
            </h2>
            <p className="text-xs text-[#77748A] mt-0.5">
              Supports ZIP, TAR/TAR.GZ archives, CSV annotation/landmark files, MP4 videos, and labeled image folders.
            </p>
          </div>

          <input
            type="text"
            value={datasetName}
            onChange={(e) => setDatasetName(e.target.value)}
            placeholder="Optional dataset name (e.g. HuggingFace ISL Subset)"
            className="w-full px-3.5 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-sm text-[#29263A] placeholder:text-[#77748A]/60"
          />

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              if (e.dataTransfer.files) handleUploadFiles(e.dataTransfer.files);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`cursor-pointer rounded-2xl border-2 border-dashed p-8 text-center transition-colors ${
              dragOver
                ? 'border-[#8B7CF6] bg-[#F1F0FA]'
                : 'border-[#DCD9EE] bg-[#FAFAFF] hover:border-[#8B7CF6]/60'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".zip,.tar,.tgz,.gz,.csv,.jpg,.jpeg,.png,.webp,.mp4,.webm,.mov"
              onChange={(e) => e.target.files && handleUploadFiles(e.target.files)}
              className="hidden"
            />
            <UploadCloud className="w-8 h-8 text-[#8B7CF6] mx-auto mb-2" />
            <div className="text-sm font-medium text-[#29263A]">
              {uploading ? 'Uploading & inspecting archive...' : 'Drop ZIP, TAR, CSV, images, or videos here'}
            </div>
            <div className="text-xs text-[#77748A] mt-1">
              Click to browse files — directory structure is inspected automatically without assuming fixed folder names.
            </div>
          </div>
        </div>

        {/* Local Hugging Face Folder Inspector */}
        <div className="lg:col-span-5 bg-white border border-[#E6E4F2] rounded-2xl p-6 flex flex-col justify-between space-y-4">
          <div className="space-y-2">
            <div className="flex items-center gap-2">
              <FolderOpen className="w-4 h-4 text-[#8B7CF6]" />
              <h2 className="font-display font-semibold text-[#29263A] text-base">
                Local Dataset Folder (Hugging Face)
              </h2>
            </div>
            <p className="text-xs text-[#77748A] leading-relaxed">
              When running locally on Windows 11, provide the path to your downloaded Indian Sign Language dataset directory to inspect its structure directly without re-uploading.
            </p>
          </div>

          <form onSubmit={handleInspectLocal} className="space-y-3">
            <input
              type="text"
              value={localFolderPath}
              onChange={(e) => setLocalFolderPath(e.target.value)}
              placeholder="e.g. C:\SIGNOVA_AI\ISL_DATASET"
              className="w-full px-3.5 py-2.5 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs font-mono text-[#29263A]"
            />
            <button
              type="submit"
              disabled={uploading || !localFolderPath.trim()}
              className="w-full py-2.5 rounded-xl bg-[#F1F0FA] border border-[#E4E1F4] text-xs font-semibold text-[#29263A] hover:bg-[#E8E5F8] disabled:opacity-50 transition-colors"
            >
              Inspect Local Folder
            </button>
          </form>

          <div className="pt-3 border-t border-[#F1F0FA] flex flex-wrap items-center gap-2">
            <a
              href="/api/dataset/export?format=json"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white border border-[#E4E1F4] text-xs text-[#29263A] hover:bg-[#FAFAFF]"
            >
              <Download className="w-3.5 h-3.5 text-[#8B7CF6]" />
              <span>Export JSON</span>
            </a>
            <a
              href="/api/dataset/export?format=csv"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white border border-[#E4E1F4] text-xs text-[#29263A] hover:bg-[#FAFAFF]"
            >
              <Download className="w-3.5 h-3.5 text-[#8B7CF6]" />
              <span>Export CSV</span>
            </a>
            <button
              type="button"
              onClick={handleRemoveInvalid}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-white border border-[#E4E1F4] text-xs text-[#77748A] hover:text-rose-600"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>Remove Invalid</span>
            </button>
          </div>
        </div>
      </div>

      {/* Inspected Dataset Panel */}
      {selectedDataset && inspection && (
        <div className="bg-white border border-[#E6E4F2] rounded-2xl p-6 space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 pb-4 border-b border-[#F1F0FA]">
            <div>
              <div className="flex items-center gap-2">
                <FileArchive className="w-4 h-4 text-[#8B7CF6]" />
                <h3 className="font-display font-semibold text-[#29263A] text-base">{selectedDataset.name}</h3>
                <span className="text-xs font-mono text-[#77748A]">
                  · {selectedDataset.source_format} · {inspection.detectedStructure}
                </span>
              </div>
              <div className="text-xs text-[#77748A] mt-1 font-mono tabular-nums">
                Files: {inspection.totalFiles} (Images: {inspection.imageFiles}, Videos: {inspection.videoFiles}, CSV: {inspection.csvFiles}, JSON: {inspection.jsonFiles ?? 0}) · Empty/Corrupt: {inspection.missingOrEmptyFiles} · Valid Preprocessed Samples: {selectedDataset.sample_count}
              </div>
              {inspection.notes && inspection.notes.length > 0 && (
                <div className="mt-2 p-3 rounded-xl bg-[#FDF7FA] border border-[#E8B8D8] text-xs text-[#29263A] space-y-1">
                  {inspection.notes.map((note, idx) => (
                    <div key={idx}>{note}</div>
                  ))}
                </div>
              )}
            </div>

            <div className="flex items-center gap-2 shrink-0">
              {(inspection.imageFiles > 0 || inspection.videoFiles > 0) && (
                <button
                  type="button"
                  onClick={handlePreprocessMedia}
                  disabled={preprocessing || inspection.needsLabelConfiguration}
                  className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#8B7CF6] text-white text-xs font-medium hover:bg-[#7A6AE8] disabled:opacity-50"
                >
                  <Play className="w-3.5 h-3.5" />
                  <span>{preprocessing ? 'Extracting Landmarks...' : 'Extract MediaPipe Landmarks'}</span>
                </button>
              )}
              <button
                type="button"
                onClick={async () => {
                  setErrorMsg(null);
                  try {
                    await api.deleteDataset(selectedDataset.id);
                    await loadAll();
                    onDatasetChanged();
                  } catch (err) {
                    setErrorMsg(err instanceof Error ? err.message : 'Failed to delete dataset');
                  }
                }}
                className="p-2 rounded-xl border border-[#E4E1F4] text-[#77748A] hover:text-rose-600"
                title="Delete dataset record"
              >
                <Trash2 className="w-4 h-4" />
              </button>
            </div>
          </div>

          {preprocessing && (
            <div className="p-4 rounded-xl bg-[#F1F0FA] border border-[#E4E1F4] space-y-2">
              <div className="flex justify-between text-xs font-medium text-[#29263A]">
                <span>Preprocessing: {prepProgress.currentFile}</span>
                <span className="font-mono tabular-nums">
                  {prepProgress.done}/{prepProgress.total} (Valid: {prepProgress.valid}, No Hands: {prepProgress.skipped})
                </span>
              </div>
              <div className="h-2 rounded-full bg-white overflow-hidden">
                <div
                  className="h-full bg-[#8B7CF6] transition-all"
                  style={{ width: `${(prepProgress.done / Math.max(1, prepProgress.total)) * 100}%` }}
                />
              </div>
            </div>
          )}

          {/* Label Configuration Helper when ambiguous or CSV annotations */}
          {(inspection.needsLabelConfiguration || inspection.csvPreviewColumns.length > 0) && (
            <div className="p-4 rounded-xl bg-[#FAFAFF] border border-[#E4E1F4] space-y-3">
              <div className="text-xs font-semibold text-[#29263A]">
                Label Mapping Configuration
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-4 gap-3">
                <input
                  type="text"
                  value={labelCol}
                  onChange={(e) => setLabelCol(e.target.value)}
                  placeholder="CSV label column (e.g. label)"
                  className="px-3 py-2 rounded-xl border border-[#E4E1F4] bg-white text-xs"
                />
                <input
                  type="text"
                  value={fileCol}
                  onChange={(e) => setFileCol(e.target.value)}
                  placeholder="CSV filename column"
                  className="px-3 py-2 rounded-xl border border-[#E4E1F4] bg-white text-xs"
                />
                <input
                  type="text"
                  value={defaultLabel}
                  onChange={(e) => setDefaultLabel(e.target.value)}
                  placeholder="Fallback label for flat files"
                  className="px-3 py-2 rounded-xl border border-[#E4E1F4] bg-white text-xs"
                />
                <button
                  type="button"
                  onClick={handleApplyLabelConfig}
                  className="px-3 py-2 rounded-xl bg-[#29263A] text-white text-xs font-medium hover:bg-[#3A3650]"
                >
                  Apply Label Mapping
                </button>
              </div>
              {inspection.csvPreviewColumns.length > 0 && (
                <div className="text-[11px] text-[#77748A] font-mono">
                  Detected CSV columns: {inspection.csvPreviewColumns.slice(0, 10).join(', ')}
                </div>
              )}
            </div>
          )}

          {/* Class Distribution Chart */}
          {chartData.length > 0 && (
            <div>
              <h4 className="text-xs font-semibold text-[#29263A] mb-3">
                Class Distribution ({Object.keys(inspection.classes).length} classes detected)
              </h4>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#F1F0FA" />
                    <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#77748A' }} />
                    <YAxis tick={{ fontSize: 11, fill: '#77748A' }} />
                    <Tooltip />
                    <Bar dataKey="count" fill="#8B7CF6" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      )}

      {/* All Datasets & Current SQLite Preprocessed Classes */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-[#E6E4F2] rounded-2xl p-6">
          <h3 className="font-display font-semibold text-[#29263A] text-sm mb-3">Imported Datasets</h3>
          {datasets.length === 0 ? (
            <p className="text-xs text-[#77748A] py-6 text-center">No external datasets uploaded yet.</p>
          ) : (
            <div className="divide-y divide-[#F1F0FA]">
              {datasets.map((d) => (
                <button
                  key={d.id}
                  type="button"
                  onClick={() => loadAll(d.id)}
                  className={`w-full py-3 px-2 text-left flex items-center justify-between rounded-lg hover:bg-[#FAFAFF] ${
                    selectedDataset?.id === d.id ? 'bg-[#F1F0FA]/70' : ''
                  }`}
                >
                  <div>
                    <div className="text-sm font-medium text-[#29263A]">{d.name}</div>
                    <div className="text-xs text-[#77748A] font-mono">
                      {d.source_format} · {d.status}
                    </div>
                  </div>
                  <div className="text-right font-mono text-xs tabular-nums text-[#29263A]">
                    <div>{d.class_count} classes</div>
                    <div className="text-[#77748A]">{d.sample_count} samples</div>
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="bg-white border border-[#E6E4F2] rounded-2xl p-6">
          <h3 className="font-display font-semibold text-[#29263A] text-sm mb-3">
            Ready Training Classes in Database
          </h3>
          {classesSummary.length === 0 ? (
            <p className="text-xs text-[#77748A] py-6 text-center">
              No preprocessed landmark samples yet. Upload a dataset or collect webcam samples in Gesture Library.
            </p>
          ) : (
            <div className="divide-y divide-[#F1F0FA] max-h-64 overflow-y-auto">
              {classesSummary.map((c) => (
                <div key={c.name} className="py-2.5 flex items-center justify-between text-xs">
                  <div className="flex items-center gap-2">
                    <CheckCircle2 className="w-3.5 h-3.5 text-[#65B89A]" />
                    <span className="font-medium text-[#29263A]">{c.name}</span>
                    <span className="text-[#77748A]">{c.category}</span>
                  </div>
                  <span className="font-mono tabular-nums text-[#29263A]">
                    {c.valid_samples} valid / {c.total_samples} total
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
