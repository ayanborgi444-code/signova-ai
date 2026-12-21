import fs from 'node:fs';
import path from 'node:path';
import { PROCESSED_DIR, safeResolveInside } from './db.ts';

const HF_REPO_REGEX = /^[a-zA-Z0-9._-]+\/[a-zA-Z0-9._-]+$/;
const VIDEO_FILE_REGEX = /\.(mp4|mov|webm|avi|mkv)$/i;

interface HfTreeEntry {
  type: 'directory' | 'file';
  path: string;
  size: number;
}

export function validateHuggingFaceRepoId(repoId: string): string {
  const clean = repoId.trim().replace(/^https?:\/\/huggingface\.co\/datasets\//i, '').split('?')[0].replace(/\/+$/, '');
  if (!HF_REPO_REGEX.test(clean)) {
    throw new Error('Invalid Hugging Face dataset repository ID. Expected format: owner/dataset-name');
  }
  return clean;
}

export async function listHuggingFaceClasses(repoId: string): Promise<string[]> {
  const cleanRepo = validateHuggingFaceRepoId(repoId);
  const url = `https://huggingface.co/api/datasets/${cleanRepo}/tree/main`;
  const res = await fetch(url, { headers: { Accept: 'application/json' } });
  if (!res.ok) {
    throw new Error(`Hugging Face API returned ${res.status} for dataset ${cleanRepo}`);
  }
  const entries = (await res.json()) as HfTreeEntry[];
  return entries
    .filter((e) => e.type === 'directory' && !e.path.startsWith('.'))
    .map((e) => e.path)
    .sort();
}

export interface HfDownloadProgress {
  active: boolean;
  repoId: string;
  completedFiles: number;
  totalFiles: number;
  currentClass: string;
  error: string | null;
}

export async function downloadHuggingFaceSubset(
  repoId: string,
  targetClasses: string[],
  maxVideosPerClass: number,
  onProgress?: (p: HfDownloadProgress) => void
): Promise<{ extractDir: string; downloadedVideos: number; downloadedJsons: number }> {
  const cleanRepo = validateHuggingFaceRepoId(repoId);
  const availableDirs = await listHuggingFaceClasses(cleanRepo);
  const allowedSet = new Set(availableDirs);

  const chosen =
    targetClasses.length > 0
      ? targetClasses.filter((c) => allowedSet.has(c))
      : availableDirs;

  if (chosen.length === 0) {
    throw new Error(`None of the requested classes exist in ${cleanRepo}`);
  }

  const slug = `hf_${cleanRepo.replace(/[^a-zA-Z0-9_-]/g, '_')}_${Date.now()}`;
  const extractDir = safeResolveInside(PROCESSED_DIR, slug);
  fs.mkdirSync(extractDir, { recursive: true });

  // Gather file list across chosen class directories
  const downloadQueue: Array<{ classDir: string; filePath: string }> = [];

  for (const cls of chosen) {
    const treeUrl = `https://huggingface.co/api/datasets/${cleanRepo}/tree/main/${encodeURIComponent(cls)}`;
    const res = await fetch(treeUrl, { headers: { Accept: 'application/json' } });
    if (!res.ok) continue;
    const entries = (await res.json()) as HfTreeEntry[];
    const videoEntries = entries
      .filter((e) => e.type === 'file' && VIDEO_FILE_REGEX.test(e.path))
      .slice(0, maxVideosPerClass > 0 ? maxVideosPerClass : entries.length);

    const jsonSet = new Set(entries.filter((e) => e.type === 'file' && e.path.endsWith('.json')).map((e) => e.path));

    for (const v of videoEntries) {
      downloadQueue.push({ classDir: cls, filePath: v.path });
      const sidecar = v.path.replace(/\.[^/.]+$/, '.json');
      if (jsonSet.has(sidecar)) {
        downloadQueue.push({ classDir: cls, filePath: sidecar });
      }
    }
  }

  if (downloadQueue.length === 0) {
    throw new Error(`No downloadable video files found in ${cleanRepo} for selected classes.`);
  }

  let completed = 0;
  let downloadedVideos = 0;
  let downloadedJsons = 0;

  // Bounded concurrency pool (5 parallel downloads)
  const concurrency = 5;
  let cursor = 0;

  async function worker() {
    while (cursor < downloadQueue.length) {
      const idx = cursor++;
      const item = downloadQueue[idx];
      const safeRel = item.filePath.replace(/^\/+/, '').replace(/\.\./g, '');
      const dest = safeResolveInside(extractDir, safeRel);
      fs.mkdirSync(path.dirname(dest), { recursive: true });

      const encodedPath = safeRel
        .split('/')
        .map((seg) => encodeURIComponent(seg))
        .join('/');
      const rawUrl = `https://huggingface.co/datasets/${cleanRepo}/resolve/main/${encodedPath}`;
      const resp = await fetch(rawUrl);
      if (resp.ok) {
        const buf = Buffer.from(await resp.arrayBuffer());
        fs.writeFileSync(dest, buf);
        if (safeRel.endsWith('.json')) downloadedJsons++;
        else downloadedVideos++;
      }

      completed++;
      if (onProgress) {
        onProgress({
          active: true,
          repoId: cleanRepo,
          completedFiles: completed,
          totalFiles: downloadQueue.length,
          currentClass: item.classDir,
          error: null,
        });
      }
    }
  }

  await Promise.all(Array.from({ length: concurrency }, () => worker()));

  return { extractDir, downloadedVideos, downloadedJsons };
}
