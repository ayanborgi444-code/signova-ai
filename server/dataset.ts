import fs from 'node:fs';
import path from 'node:path';
import AdmZip from 'adm-zip';
import * as tar from 'tar';
import { parse } from 'csv-parse/sync';
import { PROCESSED_DIR, UPLOADS_DIR, db, safeResolveInside } from './db.ts';
import type { HandDetection, LandmarkPoint } from './types.ts';

const IMAGE_EXTS = new Set(['.jpg', '.jpeg', '.png', '.webp', '.bmp']);
const VIDEO_EXTS = new Set(['.mp4', '.webm', '.mov', '.avi', '.mkv']);
const CSV_EXTS = new Set(['.csv']);
const JSON_EXTS = new Set(['.json']);

export interface InspectedMediaItem {
  relativePath: string;
  absolutePath: string;
  mediaType: 'image' | 'video' | 'csv';
  inferredLabel: string | null;
  splitHint: string | null;
  signerId: string | null;
  videoMeta?: {
    fps?: string;
    resolution?: string;
    duration?: string;
    sourceCorpus?: string;
  };
  sizeBytes: number;
}

export interface DatasetInspectionSummary {
  detectedStructure:
    | 'split_folder_per_class'
    | 'folder_per_class'
    | 'csv_landmarks'
    | 'csv_annotations'
    | 'json_metadata_only'
    | 'flat_unlabeled';
  needsLabelConfiguration: boolean;
  totalFiles: number;
  imageFiles: number;
  videoFiles: number;
  csvFiles: number;
  jsonFiles: number;
  missingOrEmptyFiles: number;
  classes: Record<string, number>;
  csvPreviewColumns: string[];
  sampleMediaItems: InspectedMediaItem[];
  notes: string[];
}

function walkDirectory(rootDir: string): string[] {
  const results: string[] = [];
  const stack = [rootDir];
  while (stack.length > 0) {
    const current = stack.pop()!;
    let entries: fs.Dirent[];
    try {
      entries = fs.readdirSync(current, { withFileTypes: true });
    } catch {
      continue;
    }
    for (const entry of entries) {
      if (entry.name.startsWith('.') || entry.name === '__MACOSX') continue;
      const full = path.join(current, entry.name);
      if (entry.isDirectory()) {
        stack.push(full);
      } else if (entry.isFile()) {
        results.push(full);
      }
    }
  }
  return results;
}

export async function unpackArchiveToDatasetDir(
  archivePath: string,
  datasetSlug: string
): Promise<{ extractDir: string; sourceFormat: string }> {
  const ext = path.extname(archivePath).toLowerCase();
  const extractDir = safeResolveInside(PROCESSED_DIR, datasetSlug);
  fs.mkdirSync(extractDir, { recursive: true });

  if (ext === '.zip') {
    const zip = new AdmZip(archivePath);
    for (const entry of zip.getEntries()) {
      if (entry.isDirectory) continue;
      const normalized = entry.entryName.replace(/\\/g, '/').replace(/^\/+/, '');
      if (normalized.includes('..')) continue;
      const target = safeResolveInside(extractDir, normalized);
      fs.mkdirSync(path.dirname(target), { recursive: true });
      fs.writeFileSync(target, entry.getData());
    }
    return { extractDir, sourceFormat: 'zip' };
  }

  if (ext === '.tar' || ext === '.gz' || ext === '.tgz' || archivePath.toLowerCase().endsWith('.tar.gz')) {
    await tar.x({
      file: archivePath,
      cwd: extractDir,
      strip: 0,
      filter: (p) => !p.includes('..'),
    });
    return { extractDir, sourceFormat: 'tar' };
  }

  throw new Error(`Unsupported archive format: ${ext}`);
}

export function inspectDirectoryStructure(rootDir: string): DatasetInspectionSummary {
  const files = walkDirectory(rootDir);
  let imageFiles = 0;
  let videoFiles = 0;
  let csvFiles = 0;
  let jsonFiles = 0;
  let missingOrEmptyFiles = 0;
  const classes: Record<string, number> = {};
  const jsonClasses: Record<string, number> = {};
  const sidecarMetaByStem = new Map<
    string,
    { label?: string; signer?: string; fps?: string; resolution?: string; duration?: string; sourceCorpus?: string }
  >();
  const mediaItems: InspectedMediaItem[] = [];
  const csvPreviewColumns: string[] = [];
  const notes: string[] = [];

  const splitNames = new Set(['train', 'training', 'val', 'validation', 'test', 'testing']);

  // Detect if there's a single wrapping root folder
  const rawRels = files.map((f) => path.relative(rootDir, f).replace(/\\/g, '/'));
  const topFolders = new Set(rawRels.map((r) => r.split('/')[0]).filter(Boolean));
  const stripFirst = topFolders.size === 1 && rawRels.every((r) => r.includes('/'));

function formatGestureLabel(raw: string): string {
  return raw
    .trim()
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .split(' ')
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1).toLowerCase())
    .join(' ');
}

  // First pass: parse JSON metadata sidecars (e.g. Angirekula/isl-isolated-40words)
  for (const full of files) {
    const ext = path.extname(full).toLowerCase();
    if (!JSON_EXTS.has(ext)) continue;
    const stat = fs.statSync(full);
    if (stat.size === 0) {
      missingOrEmptyFiles++;
      continue;
    }
    jsonFiles++;
    let rel = path.relative(rootDir, full).replace(/\\/g, '/');
    if (stripFirst) rel = rel.split('/').slice(1).join('/');
    const parts = rel.split('/').filter(Boolean);
    const stemKey = rel.replace(/\.json$/i, '');

    try {
      const parsed = JSON.parse(fs.readFileSync(full, 'utf-8')) as Record<string, unknown>;
      const rawWord =
        (typeof parsed.normalized_word === 'string' && parsed.normalized_word.trim()) ||
        (typeof parsed.word === 'string' && parsed.word.trim()) ||
        (parts.length >= 2 ? parts[parts.length - 2] : undefined);
      const wordLabel = rawWord ? formatGestureLabel(rawWord) : undefined;

      if (wordLabel) {
        jsonClasses[wordLabel] = (jsonClasses[wordLabel] || 0) + 1;
      }

      sidecarMetaByStem.set(stemKey, {
        label: wordLabel,
        signer: typeof parsed.signer === 'string' ? parsed.signer : undefined,
        fps: parsed.fps !== undefined ? String(parsed.fps) : undefined,
        resolution: typeof parsed.resolution === 'string' ? parsed.resolution : undefined,
        duration: parsed.duration !== undefined ? String(parsed.duration) : undefined,
        sourceCorpus: typeof parsed.dataset === 'string' ? parsed.dataset : undefined,
      });
    } catch {
      notes.push(`Invalid JSON metadata file: ${rel}`);
    }
  }

  // Second pass: index images, videos, and CSV files
  for (const full of files) {
    const ext = path.extname(full).toLowerCase();
    if (JSON_EXTS.has(ext)) continue;

    const stat = fs.statSync(full);
    if (stat.size === 0) {
      missingOrEmptyFiles++;
      continue;
    }

    let rel = path.relative(rootDir, full).replace(/\\/g, '/');
    if (stripFirst) {
      rel = rel.split('/').slice(1).join('/');
    }
    const parts = rel.split('/').filter(Boolean);

    if (IMAGE_EXTS.has(ext) || VIDEO_EXTS.has(ext)) {
      const mediaType = IMAGE_EXTS.has(ext) ? 'image' : 'video';
      if (mediaType === 'image') imageFiles++;
      else videoFiles++;

      const stemKey = rel.replace(/\.[^/.]+$/, '');
      const sidecar = sidecarMetaByStem.get(stemKey);

      let inferredLabel: string | null = sidecar?.label || null;
      let splitHint: string | null = null;

      if (!inferredLabel) {
        if (parts.length >= 3 && splitNames.has(parts[0].toLowerCase())) {
          splitHint = parts[0].toLowerCase();
          inferredLabel = formatGestureLabel(parts[1]);
        } else if (parts.length >= 2) {
          inferredLabel = formatGestureLabel(parts[parts.length - 2]);
        }
      }

      if (inferredLabel) {
        classes[inferredLabel] = (classes[inferredLabel] || 0) + 1;
      }

      mediaItems.push({
        relativePath: rel,
        absolutePath: full,
        mediaType,
        inferredLabel,
        splitHint,
        signerId: sidecar?.signer || null,
        videoMeta: sidecar
          ? {
              fps: sidecar.fps,
              resolution: sidecar.resolution,
              duration: sidecar.duration,
              sourceCorpus: sidecar.sourceCorpus,
            }
          : undefined,
        sizeBytes: stat.size,
      });
    } else if (CSV_EXTS.has(ext)) {
      csvFiles++;
      try {
        const sampleText = fs.readFileSync(full, 'utf-8').slice(0, 16384);
        const rows = parse(sampleText, { columns: true, to: 5, skip_empty_lines: true }) as Record<string, string>[];
        if (rows.length > 0 && csvPreviewColumns.length === 0) {
          csvPreviewColumns.push(...Object.keys(rows[0]));
        }
      } catch {
        notes.push(`Could not preview CSV header for ${rel}`);
      }
      mediaItems.push({
        relativePath: rel,
        absolutePath: full,
        mediaType: 'csv',
        inferredLabel: null,
        splitHint: null,
        signerId: null,
        sizeBytes: stat.size,
      });
    }
  }

  let detectedStructure: DatasetInspectionSummary['detectedStructure'] = 'flat_unlabeled';
  const hasSplitFolders = mediaItems.some((m) => m.splitHint !== null);
  const classKeys = Object.keys(classes);

  const hasLandmarkCols = csvPreviewColumns.some((c) => /^(x0|lm_0_x|hand0_x)$/i.test(c.trim()));
  const hasAnnotationCols = csvPreviewColumns.some((c) => /^(label|class|gesture|sign)$/i.test(c.trim()));

  if (csvFiles > 0 && hasLandmarkCols && imageFiles === 0 && videoFiles === 0) {
    detectedStructure = 'csv_landmarks';
  } else if (csvFiles > 0 && hasAnnotationCols && (imageFiles > 0 || videoFiles > 0)) {
    detectedStructure = 'csv_annotations';
  } else if (hasSplitFolders && classKeys.length > 0) {
    detectedStructure = 'split_folder_per_class';
  } else if (classKeys.length >= 1) {
    detectedStructure = 'folder_per_class';
  } else if (jsonFiles > 0 && imageFiles === 0 && videoFiles === 0) {
    detectedStructure = 'json_metadata_only';
    Object.assign(classes, jsonClasses);
    notes.push(
      `Found ${jsonFiles} JSON metadata files across ${Object.keys(jsonClasses).length} ISL word folders, but 0 local video/image files. This repository stores metadata manifests pointing to source video corpora (e.g. INCLUDE/CISLR/ISL500). Add or download the corresponding .mp4/.mov clips into these folders before landmark extraction.`
    );
  } else {
    detectedStructure = 'flat_unlabeled';
    notes.push('Files appear in a flat folder without class subfolders. Configure label mapping before preprocessing.');
  }

  const needsLabelConfiguration =
    detectedStructure === 'flat_unlabeled' ||
    (detectedStructure === 'csv_annotations' && classKeys.length === 0);

  return {
    detectedStructure,
    needsLabelConfiguration,
    totalFiles: imageFiles + videoFiles + csvFiles + jsonFiles,
    imageFiles,
    videoFiles,
    csvFiles,
    jsonFiles,
    missingOrEmptyFiles,
    classes,
    csvPreviewColumns,
    sampleMediaItems: mediaItems,
    notes,
  };
}

/**
 * Directly ingests a CSV file containing pre-extracted hand landmarks:
 * expects a label column (label/class/gesture/sign) and landmark columns x0,y0,z0...x20,y20,z20
 * (optionally up to 42 landmarks for 2 hands).
 */
export function ingestLandmarkCsv(
  csvPath: string,
  datasetId: number,
  labelColumnOverride?: string
): { imported: number; skipped: number; classesFound: string[] } {
  const raw = fs.readFileSync(csvPath, 'utf-8');
  const rows = parse(raw, { columns: true, skip_empty_lines: true, trim: true }) as Record<string, string>[];
  if (rows.length === 0) {
    throw new Error('CSV file contains no rows');
  }

  const cols = Object.keys(rows[0]);
  const labelCol =
    labelColumnOverride ||
    cols.find((c) => /^(label|class|gesture|sign|target)$/i.test(c)) ||
    '';

  if (!labelCol || !(labelCol in rows[0])) {
    throw new Error(`No label column found in CSV. Columns detected: ${cols.slice(0, 12).join(', ')}`);
  }

  const insertGesture = db.prepare(`
    INSERT OR IGNORE INTO gestures (name, category, description, is_dynamic)
    VALUES (?, 'Imported Dataset', 'Imported from landmark CSV dataset', 0)
  `);
  const insertSample = db.prepare(`
    INSERT INTO samples (dataset_id, gesture_name, category, source_type, group_id, feature_json, frame_count, is_valid)
    VALUES (?, ?, 'Imported Dataset', 'csv_row', ?, ?, 1, 1)
  `);

  let imported = 0;
  let skipped = 0;
  const classesSet = new Set<string>();

  for (let rIdx = 0; rIdx < rows.length; rIdx++) {
    const row = rows[rIdx];
    const label = (row[labelCol] || '').trim();
    if (!label) {
      skipped++;
      continue;
    }

    const landmarks: LandmarkPoint[] = [];
    for (let i = 0; i < 21; i++) {
      const x = Number(row[`x${i}`] ?? row[`lm_${i}_x`] ?? row[`hand0_x${i}`]);
      const y = Number(row[`y${i}`] ?? row[`lm_${i}_y`] ?? row[`hand0_y${i}`]);
      const z = Number(row[`z${i}`] ?? row[`lm_${i}_z`] ?? row[`hand0_z${i}`] ?? 0);
      if (Number.isFinite(x) && Number.isFinite(y)) {
        landmarks.push({ x, y, z: Number.isFinite(z) ? z : 0 });
      }
    }

    if (landmarks.length < 21) {
      skipped++;
      continue;
    }

    const hands: HandDetection[] = [{ handedness: 'Right', score: 1, landmarks }];
    const groupId = row['group_id'] || row['video_id'] || row['person_id'] || `csv_${datasetId}_${rIdx}`;

    insertGesture.run(label);
    insertSample.run(datasetId, label, groupId, JSON.stringify({ frames: [hands], isSequence: false }));
    classesSet.add(label);
    imported++;
  }

  return { imported, skipped, classesFound: Array.from(classesSet) };
}

export function applyCsvAnnotationLabels(
  csvPath: string,
  mediaItems: InspectedMediaItem[],
  labelCol = 'label',
  fileCol = 'filename'
): InspectedMediaItem[] {
  const raw = fs.readFileSync(csvPath, 'utf-8');
  const rows = parse(raw, { columns: true, skip_empty_lines: true, trim: true }) as Record<string, string>[];
  const map = new Map<string, string>();
  for (const r of rows) {
    const f = (r[fileCol] || r['file'] || r['path'] || r['image'] || r['video'] || '').trim();
    const l = (r[labelCol] || r['class'] || r['gesture'] || r['sign'] || '').trim();
    if (f && l) {
      map.set(path.basename(f), l);
      map.set(f.replace(/\\/g, '/'), l);
    }
  }
  return mediaItems.map((m) => {
    const matched = map.get(m.relativePath) || map.get(path.basename(m.relativePath));
    return matched ? { ...m, inferredLabel: matched } : m;
  });
}

export function getUploadsPathForFile(filename: string): string {
  return safeResolveInside(UPLOADS_DIR, filename);
}
