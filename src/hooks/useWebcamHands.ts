import { useCallback, useEffect, useRef, useState } from 'react';
import { convertMediaPipeResult, drawHandOverlay, getVideoHandLandmarker } from '../services/mediapipe';
import type { HandDetection } from '../types/signova';

export interface CameraDeviceInfo {
  deviceId: string;
  label: string;
}

export function useWebcamHands(options?: {
  sequenceBufferSize?: number;
  mirrored?: boolean;
  onFrameHands?: (hands: HandDetection[], sequenceSnapshot: HandDetection[][]) => void;
}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastVideoTimeRef = useRef<number>(-1);
  const sequenceBufferRef = useRef<HandDetection[][]>([]);
  const lastSeqPushRef = useRef<number>(0);
  const lastHandsSeenAtRef = useRef<number>(0);
  const prevSmoothedHandsRef = useRef<Map<'Left' | 'Right', HandDetection['landmarks']>>(new Map());
  const onFrameHandsRef = useRef(options?.onFrameHands);
  onFrameHandsRef.current = options?.onFrameHands;

  const [isStreaming, setIsStreaming] = useState(false);
  const [isLoadingModel, setIsLoadingModel] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [devices, setDevices] = useState<CameraDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [currentHands, setCurrentHands] = useState<HandDetection[]>([]);

  const bufferSize = options?.sequenceBufferSize ?? 20;
  const mirrored = options?.mirrored ?? true;

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      const cams = all
        .filter((d) => d.kind === 'videoinput')
        .map((d, idx) => ({
          deviceId: d.deviceId,
          label: d.label || `Camera ${idx + 1}`,
        }));
      setDevices(cams);
      if (cams.length > 0 && !selectedDeviceId) {
        const front = cams.find((c) => /front|user|integrated|webcam/i.test(c.label));
        setSelectedDeviceId(front ? front.deviceId : cams[0].deviceId);
      }
    } catch {
      // ignore enumeration errors before permission
    }
  }, [selectedDeviceId]);

  const stopCamera = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d');
      ctx?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
    sequenceBufferRef.current = [];
    lastSeqPushRef.current = 0;
    lastHandsSeenAtRef.current = 0;
    prevSmoothedHandsRef.current.clear();
    setCurrentHands([]);
    setIsStreaming(false);
  }, []);

  const startCamera = useCallback(
    async (overrideDeviceId?: string) => {
      setCameraError(null);
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError('Webcam API is unavailable in this browser context. Use HTTPS or localhost.');
        return;
      }

      stopCamera();
      setIsLoadingModel(true);

      try {
        const targetId = overrideDeviceId ?? selectedDeviceId;
        const constraints: MediaStreamConstraints = {
          video: targetId
            ? { deviceId: { exact: targetId }, width: { ideal: 1280 }, height: { ideal: 720 } }
            : { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        };

        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        streamRef.current = stream;

        const video = videoRef.current;
        if (!video) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        video.srcObject = stream;
        await video.play();
        await refreshDevices();

        const landmarker = await getVideoHandLandmarker();
        setIsLoadingModel(false);
        setIsStreaming(true);

        const processFrame = () => {
          const v = videoRef.current;
          const c = canvasRef.current;
          if (!v || !streamRef.current) return;

          if (v.readyState >= 2 && v.videoWidth > 0 && v.currentTime !== lastVideoTimeRef.current) {
            lastVideoTimeRef.current = v.currentTime;
            if (c && (c.width !== v.videoWidth || c.height !== v.videoHeight)) {
              c.width = v.videoWidth;
              c.height = v.videoHeight;
            }

            const result = landmarker.detectForVideo(v, performance.now());
            const rawHands = convertMediaPipeResult(result);
            const hands: HandDetection[] = rawHands.map((h) => {
              const prevLms = prevSmoothedHandsRef.current.get(h.handedness);
              if (!prevLms || prevLms.length !== h.landmarks.length) {
                prevSmoothedHandsRef.current.set(h.handedness, h.landmarks);
                return h;
              }
              // Adaptive EMA smoothing: fast response on real motion, low jitter when holding still
              const wristJump = Math.hypot(
                h.landmarks[0].x - prevLms[0].x,
                h.landmarks[0].y - prevLms[0].y
              );
              const alpha = wristJump > 0.03 ? 0.88 : 0.72;
              const smoothed = h.landmarks.map((p, idx) => ({
                x: Number((alpha * p.x + (1 - alpha) * prevLms[idx].x).toFixed(5)),
                y: Number((alpha * p.y + (1 - alpha) * prevLms[idx].y).toFixed(5)),
                z: Number((alpha * p.z + (1 - alpha) * prevLms[idx].z).toFixed(5)),
              }));
              prevSmoothedHandsRef.current.set(h.handedness, smoothed);
              return { ...h, landmarks: smoothed };
            });

            const nowMs = performance.now();
            if (hands.length === 0) {
              if (lastHandsSeenAtRef.current > 0 && nowMs - lastHandsSeenAtRef.current > 450) {
                sequenceBufferRef.current = [];
                prevSmoothedHandsRef.current.clear();
              }
            } else {
              lastHandsSeenAtRef.current = nowMs;
              if (nowMs - lastSeqPushRef.current >= 68 || sequenceBufferRef.current.length === 0) {
                lastSeqPushRef.current = nowMs;
                sequenceBufferRef.current.push(hands);
                if (sequenceBufferRef.current.length > bufferSize) {
                  sequenceBufferRef.current.shift();
                }
              }
            }

            setCurrentHands(hands);

            if (c) {
              const ctx = c.getContext('2d');
              if (ctx) {
                drawHandOverlay(ctx, c.width, c.height, hands, mirrored);
              }
            }

            if (onFrameHandsRef.current) {
              onFrameHandsRef.current(hands, [...sequenceBufferRef.current]);
            }
          }

          rafRef.current = requestAnimationFrame(processFrame);
        };

        rafRef.current = requestAnimationFrame(processFrame);
      } catch (err) {
        setIsLoadingModel(false);
        stopCamera();
        const e = err as { name?: string; message?: string };
        if (e.name === 'NotAllowedError' || e.name === 'PermissionDeniedError') {
          setCameraError('Webcam permission denied. Allow camera access in your browser address bar and try again.');
        } else if (e.name === 'NotFoundError' || e.name === 'DevicesNotFoundError') {
          setCameraError('No webcam device detected on this machine.');
        } else if (e.name === 'NotReadableError') {
          setCameraError('Camera is currently in use by another application.');
        } else {
          setCameraError(e.message || 'Unable to start webcam.');
        }
      }
    },
    [bufferSize, mirrored, refreshDevices, selectedDeviceId, stopCamera]
  );

  const captureSnapshotDataUrl = useCallback((): string | null => {
    const v = videoRef.current;
    if (!v || v.videoWidth === 0) return null;
    const tmp = document.createElement('canvas');
    tmp.width = 320;
    tmp.height = 240;
    const ctx = tmp.getContext('2d');
    if (!ctx) return null;
    if (mirrored) {
      ctx.translate(tmp.width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(v, 0, 0, tmp.width, tmp.height);
    return tmp.toDataURL('image/jpeg', 0.72);
  }, [mirrored]);

  useEffect(() => {
    refreshDevices();
    return () => stopCamera();
  }, [refreshDevices, stopCamera]);

  return {
    videoRef,
    canvasRef,
    isStreaming,
    isLoadingModel,
    cameraError,
    devices,
    selectedDeviceId,
    setSelectedDeviceId,
    currentHands,
    startCamera,
    stopCamera,
    captureSnapshotDataUrl,
    clearSequenceBuffer: () => {
      sequenceBufferRef.current = [];
    },
  };
}
