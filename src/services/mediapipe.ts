import { FilesetResolver, HandLandmarker, type HandLandmarkerResult } from '@mediapipe/tasks-vision';
import type { HandDetection } from '../types/signova';

const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

let videoLandmarkerPromise: Promise<HandLandmarker> | null = null;
let imageLandmarkerPromise: Promise<HandLandmarker> | null = null;

async function createHandLandmarker(runningMode: 'VIDEO' | 'IMAGE'): Promise<HandLandmarker> {
  const vision = await FilesetResolver.forVisionTasks('/mediapipe-wasm');
    return HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: '/models/hand_landmarker.task',
        delegate: 'GPU',
      },
      runningMode,
      numHands: 2,
      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.55,
      minTrackingConfidence: 0.55,
    }).catch(async () => {
      // Fallback to CPU delegate if WebGL/GPU delegate fails on a host
      const visionCpu = await FilesetResolver.forVisionTasks('/mediapipe-wasm');
      return HandLandmarker.createFromOptions(visionCpu, {
        baseOptions: {
          modelAssetPath: '/models/hand_landmarker.task',
          delegate: 'CPU',
        },
        runningMode,
        numHands: 2,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.55,
        minTrackingConfidence: 0.55,
      });
    });
}

export function getVideoHandLandmarker(): Promise<HandLandmarker> {
  if (!videoLandmarkerPromise) {
    videoLandmarkerPromise = createHandLandmarker('VIDEO');
  }
  return videoLandmarkerPromise;
}

export function getImageHandLandmarker(): Promise<HandLandmarker> {
  if (!imageLandmarkerPromise) {
    imageLandmarkerPromise = createHandLandmarker('IMAGE');
  }
  return imageLandmarkerPromise;
}

export function convertMediaPipeResult(res: HandLandmarkerResult): HandDetection[] {
  if (!res.landmarks || res.landmarks.length === 0) return [];
  const detections: HandDetection[] = [];
  for (let i = 0; i < res.landmarks.length; i++) {
    const lms = res.landmarks[i];
    const handedCat = res.handedness?.[i]?.[0];
    const handedness: 'Left' | 'Right' = handedCat?.categoryName === 'Left' ? 'Left' : 'Right';
    detections.push({
      handedness,
      score: Number((handedCat?.score ?? 1).toFixed(3)),
      landmarks: lms.map((p) => ({
        x: Number(p.x.toFixed(5)),
        y: Number(p.y.toFixed(5)),
        z: Number((p.z ?? 0).toFixed(5)),
      })),
    });
  }
  return detections;
}

export function drawHandOverlay(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  hands: HandDetection[],
  mirrored = true
) {
  ctx.clearRect(0, 0, width, height);
  if (!hands || hands.length === 0) return;

  for (const hand of hands) {
    const isLeft = hand.handedness === 'Left';
    const boneColor = isLeft ? '#8B7CF6' : '#E8B8D8';
    const jointColor = isLeft ? '#6B5CE7' : '#C97FB0';

    const pts = hand.landmarks.map((p) => ({
      x: (mirrored ? 1 - p.x : p.x) * width,
      y: p.y * height,
    }));

    // Connections
    ctx.strokeStyle = boneColor;
    ctx.lineWidth = 2.5;
    ctx.lineCap = 'round';
    for (const [a, b] of HAND_CONNECTIONS) {
      if (!pts[a] || !pts[b]) continue;
      ctx.beginPath();
      ctx.moveTo(pts[a].x, pts[a].y);
      ctx.lineTo(pts[b].x, pts[b].y);
      ctx.stroke();
    }

    // Joints
    for (let i = 0; i < pts.length; i++) {
      const pt = pts[i];
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, i === 0 ? 5 : 3.5, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? '#65B89A' : jointColor;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = '#FFFFFF';
      ctx.stroke();
    }

    // Handedness label near wrist
    if (pts[0]) {
      const label = `${hand.handedness} Hand`;
      ctx.font = '600 12px "DM Sans", sans-serif';
      const textW = ctx.measureText(label).width;
      const boxX = Math.max(8, Math.min(width - textW - 20, pts[0].x - textW / 2));
      const boxY = Math.min(height - 28, pts[0].y + 18);
      ctx.fillStyle = 'rgba(41, 38, 58, 0.82)';
      ctx.beginPath();
      ctx.roundRect(boxX - 6, boxY - 12, textW + 12, 20, 6);
      ctx.fill();
      ctx.fillStyle = '#FFFFFF';
      ctx.fillText(label, boxX, boxY + 2);
    }
  }
}

export async function extractLandmarksFromImageFile(imgUrl: string): Promise<HandDetection[]> {
  const landmarker = await getImageHandLandmarker();
  const img = new Image();
  img.crossOrigin = 'anonymous';
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error(`Failed to decode image ${imgUrl}`));
    img.src = imgUrl;
  });
  const res = landmarker.detect(img);
  return convertMediaPipeResult(res);
}

export async function extractLandmarksFromVideoFile(
  videoUrl: string,
  maxFrames = 12
): Promise<HandDetection[][]> {
  const landmarker = await getImageHandLandmarker();
  const video = document.createElement('video');
  video.crossOrigin = 'anonymous';
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';
  video.src = videoUrl;

  try {
    await new Promise<void>((resolve, reject) => {
      const timer = window.setTimeout(() => reject(new Error(`Timeout loading video ${videoUrl}`)), 8000);
      video.onloadedmetadata = () => {
        window.clearTimeout(timer);
        resolve();
      };
      video.onerror = () => {
        window.clearTimeout(timer);
        reject(new Error(`Failed to decode video ${videoUrl}`));
      };
    });

    const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 2;
    const canvas = document.createElement('canvas');
    canvas.width = Math.min(640, video.videoWidth || 480);
    canvas.height = Math.min(480, video.videoHeight || 360);
    const ctx = canvas.getContext('2d');
    if (!ctx) return [];

    const frames: HandDetection[][] = [];
    for (let i = 0; i < maxFrames; i++) {
      const t = (duration * i) / Math.max(1, maxFrames - 1);
      video.currentTime = Math.min(Math.max(0, duration - 0.05), Math.max(0, t));
      await new Promise<void>((resolve) => {
        const timer = window.setTimeout(() => resolve(), 1500);
        video.onseeked = () => {
          window.clearTimeout(timer);
          resolve();
        };
      });
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const res = landmarker.detect(canvas);
      const hands = convertMediaPipeResult(res);
      if (hands.length > 0) {
        frames.push(hands);
      }
    }
    return frames;
  } finally {
    video.pause();
    video.removeAttribute('src');
    video.load();
  }
}
