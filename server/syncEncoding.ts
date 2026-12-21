import zlib from 'node:zlib';
import type { HandDetection } from './types.ts';

export const MAX_MODEL_CHUNK_LEN = 340_000;
export const MAX_SAMPLE_ENCODED_LEN = 195_000;

/**
 * Packs 21-point hand landmark sequences into a compact binary Float32 stream
 * and compresses with gzip + base64 for Firestore storage (`f32_gz_b64_v1`).
 */
export function encodeFramesBinaryGzip(frames: HandDetection[][]): string {
  const safeFrames = Array.isArray(frames) ? frames.slice(0, 300) : [];
  let totalHands = 0;
  for (const frame of safeFrames) {
    if (Array.isArray(frame)) {
      totalHands += Math.min(4, frame.length);
    }
  }

  // Header: 4 bytes (frameCount)
  // Per frame: 1 byte (handCount)
  // Per hand: 1 byte (handedness) + 4 bytes (score) + 21*3*4 bytes (252 bytes) = 257 bytes
  const bufSize = 4 + safeFrames.length + totalHands * 257;
  const buf = Buffer.allocUnsafe(bufSize);
  let offset = 0;
  buf.writeUInt32LE(safeFrames.length, offset);
  offset += 4;

  for (const frame of safeFrames) {
    const hands = Array.isArray(frame) ? frame.slice(0, 4) : [];
    buf.writeUInt8(hands.length, offset);
    offset += 1;
    for (const hand of hands) {
      buf.writeUInt8(hand.handedness === 'Left' ? 0 : 1, offset);
      offset += 1;
      buf.writeFloatLE(Number(hand.score) || 0, offset);
      offset += 4;
      const lm = hand.landmarks || [];
      for (let i = 0; i < 21; i++) {
        const pt = lm[i];
        buf.writeFloatLE(Number(pt?.x) || 0, offset);
        buf.writeFloatLE(Number(pt?.y) || 0, offset + 4);
        buf.writeFloatLE(Number(pt?.z) || 0, offset + 8);
        offset += 12;
      }
    }
  }

  const compressed = zlib.gzipSync(buf.subarray(0, offset), { level: 6 });
  return compressed.toString('base64');
}

export function decodeFramesBinaryGzip(encoded: string): HandDetection[][] {
  const raw = zlib.gunzipSync(Buffer.from(encoded, 'base64'));
  let offset = 0;
  if (raw.length < 4) return [];
  const frameCount = raw.readUInt32LE(offset);
  offset += 4;

  const frames: HandDetection[][] = [];
  for (let f = 0; f < frameCount && offset < raw.length; f++) {
    const handCount = raw.readUInt8(offset);
    offset += 1;
    const hands: HandDetection[] = [];
    for (let h = 0; h < handCount && offset + 257 <= raw.length; h++) {
      const handedness: 'Left' | 'Right' = raw.readUInt8(offset) === 0 ? 'Left' : 'Right';
      offset += 1;
      const score = raw.readFloatLE(offset);
      offset += 4;
      const landmarks = [];
      for (let i = 0; i < 21; i++) {
        const x = raw.readFloatLE(offset);
        const y = raw.readFloatLE(offset + 4);
        const z = raw.readFloatLE(offset + 8);
        offset += 12;
        landmarks.push({ x, y, z });
      }
      hands.push({ handedness, score, landmarks });
    }
    frames.push(hands);
  }
  return frames;
}

export function encodeObjectGzipBase64(obj: unknown): string {
  const buf = Buffer.from(JSON.stringify(obj), 'utf8');
  return zlib.gzipSync(buf, { level: 6 }).toString('base64');
}

export function decodeObjectGzipBase64<T>(encoded: string): T {
  const raw = zlib.gunzipSync(Buffer.from(encoded, 'base64'));
  return JSON.parse(raw.toString('utf8')) as T;
}

export function splitIntoChunks(str: string, chunkSize = MAX_MODEL_CHUNK_LEN): string[] {
  const chunks: string[] = [];
  for (let i = 0; i < str.length; i += chunkSize) {
    chunks.push(str.slice(i, i + chunkSize));
  }
  return chunks.length > 0 ? chunks : [''];
}
