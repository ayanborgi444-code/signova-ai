import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  Hand,
  Loader2,
  Mic,
  MicOff,
  Plus,
  RefreshCw,
  RotateCcw,
  Send,
  Sparkles,
  Trash2,
  Video,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react';
import { useWebcamHands } from '../hooks/useWebcamHands';
import { api, getWsUrl } from '../services/api';
import { syncModelVersionToCloud, syncSampleToCloud } from '../services/cloudSync';
import type { HandDetection, ModelStatusResponse, NavPageId, PredictionResponse } from '../types/signova';

type VoiceLanguage = 'en-IN' | 'hi-IN' | 'kn-IN';

interface ConversationModePageProps {
  modelStatus: ModelStatusResponse | null;
  onNavigate: (page: NavPageId) => void;
  onRefreshState?: () => Promise<void> | void;
  onNotify?: (title: string, detail: string, level?: 'info' | 'success' | 'warning' | 'error') => void;
  defaultThreshold?: number;
  defaultSmoothing?: number;
  defaultConsistency?: number;
}

interface ConversationMessage {
  id: string;
  speaker: 'Signer' | 'Shopkeeper';
  text: string;
  subtitle?: string;
  language: VoiceLanguage;
  pending?: boolean;
  time: string;
}

interface SpeechRecognitionInstance {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((evt: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  onerror: ((evt: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

const LANGUAGE_OPTIONS: Array<{ id: VoiceLanguage; short: string; label: string }> = [
  { id: 'en-IN', short: 'EN', label: 'English (India)' },
  { id: 'hi-IN', short: 'हिन्दी', label: 'Hindi' },
  { id: 'kn-IN', short: 'ಕನ್ನಡ', label: 'Kannada' },
];

function quickLocalEnglishSentence(words: string[]): string {
  if (words.length === 0) return '';
  const raw = words.map((w) => w.trim().toLowerCase()).filter(Boolean).join(' ');
  return raw.charAt(0).toUpperCase() + raw.slice(1);
}

export const ConversationModePage: React.FC<ConversationModePageProps> = ({
  modelStatus,
  onNavigate,
  onRefreshState,
  onNotify,
  defaultThreshold = 0.65,
  defaultSmoothing = 3,
  defaultConsistency = 2,
}) => {
  const [threshold, setThreshold] = useState(defaultThreshold);
  const [smoothingWindow, setSmoothingWindow] = useState(Math.min(4, defaultSmoothing));
  const [consistencyRequired, setConsistencyRequired] = useState(Math.min(3, defaultConsistency));
  const [voiceLang, setVoiceLang] = useState<VoiceLanguage>('en-IN');
  const [ttsEnabled, setTtsEnabled] = useState(true);
  const [aiGrammarEnabled, setAiGrammarEnabled] = useState(true);
  const [autoSendOnPause, setAutoSendOnPause] = useState(true);
  const [speakEachSign, setSpeakEachSign] = useState(false);
  const [wsConnected, setWsConnected] = useState(false);

  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [stableGesture, setStableGesture] = useState<string | null>(null);
  const [sentenceWords, setSentenceWords] = useState<string[]>([]);
  const [messages, setMessages] = useState<ConversationMessage[]>([]);
  const [autoSendCountdownMs, setAutoSendCountdownMs] = useState<number | null>(null);

  const [isSpeaking, setIsSpeaking] = useState(false);
  const [listeningSpeech, setListeningSpeech] = useState(false);
  const [isTranscribing, setIsTranscribing] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [speechError, setSpeechError] = useState<string | null>(null);
  const [shopkeeperDraft, setShopkeeperDraft] = useState('');

  // Inline Quick Teach Sign
  const [quickRecordOpen, setQuickRecordOpen] = useState(false);
  const [quickName, setQuickName] = useState('');
  const [quickSaving, setQuickSaving] = useState(false);
  const [quickStatusMsg, setQuickStatusMsg] = useState<string | null>(null);
  const [recordingQuickSeq, setRecordingQuickSeq] = useState(false);
  const [quickSeqCount, setQuickSeqCount] = useState(0);

  const wsRef = useRef<WebSocket | null>(null);
  const lastInferRef = useRef(0);
  const probHistoryRef = useRef<Array<Record<string, number>>>([]);
  const smoothingQueueRef = useRef<Array<{ label: string; confidence: number }>>([]);
  const lowConfStreakRef = useRef<number>(0);
  const lastAddedRef = useRef<{ label: string; at: number }>({ label: '', at: 0 });
  const latestHandsRef = useRef<HandDetection[]>([]);
  const quickSeqFramesRef = useRef<HandDetection[][]>([]);
  const lastQuickSeqCaptureRef = useRef<number>(0);

  // Fast MP3 Audio playback + client Blob URL cache
  const activeAudioRef = useRef<HTMLAudioElement | null>(null);
  const fetchAbortRef = useRef<AbortController | null>(null);
  const audioUrlCacheRef = useRef<Map<string, string>>(new Map());
  const speakRequestIdRef = useRef(0);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const recTimerRef = useRef<number | null>(null);
  const recognitionRef = useRef<SpeechRecognitionInstance | null>(null);
  const chatScrollRef = useRef<HTMLDivElement | null>(null);

  const isModelTrained = Boolean(modelStatus?.trained && modelStatus.model);
  const manualClasses = modelStatus?.manualClasses ?? [];
  const canPredict = Boolean(modelStatus?.canPredict || isModelTrained || manualClasses.length > 0);
  const shouldSendSequence = Boolean(
    modelStatus?.model?.algorithm === 'lstm_sequence' || modelStatus?.hasDynamicSamples
  );

  useEffect(() => {
    onRefreshState?.();
  }, [onRefreshState]);

  useEffect(() => {
    if (chatScrollRef.current) {
      chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
    }
  }, [messages]);

  const stopAllAudio = useCallback(() => {
    speakRequestIdRef.current += 1;
    if (fetchAbortRef.current) {
      fetchAbortRef.current.abort();
      fetchAbortRef.current = null;
    }
    if (activeAudioRef.current) {
      activeAudioRef.current.pause();
      activeAudioRef.current.currentTime = 0;
      activeAudioRef.current = null;
    }
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    setIsSpeaking(false);
  }, []);

  const speakWithBrowserFallback = useCallback((text: string, lang: VoiceLanguage) => {
    if (!('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = lang;
    u.rate = 0.98;
    u.pitch = 1.08;

    const voices = window.speechSynthesis.getVoices();
    const femaleIndiaRegex = /(neerja|heera|swara|sapna|kalpana|priya|veena|lekha|aditi|raveena|kavya|ananya|female|woman|google हिन्दी|google ಕನ್ನಡ)/i;
    const exactLangVoices = voices.filter((v) => v.lang.toLowerCase().startsWith(lang.split('-')[0].toLowerCase()));
    const preferred =
      exactLangVoices.find((v) => femaleIndiaRegex.test(v.name)) ||
      exactLangVoices.find((v) => /in/i.test(v.lang)) ||
      voices.find((v) => /en-in/i.test(v.lang) && femaleIndiaRegex.test(v.name)) ||
      exactLangVoices[0] ||
      voices.find((v) => /in/i.test(v.lang));
    if (preferred) u.voice = preferred;

    u.onstart = () => setIsSpeaking(true);
    u.onend = () => setIsSpeaking(false);
    u.onerror = () => setIsSpeaking(false);
    window.speechSynthesis.speak(u);
  }, []);

  const speakPhrase = useCallback(
    async (text: string, overrideLang?: VoiceLanguage, forceSpeak = false) => {
      const clean = text.trim();
      if (!clean || (!ttsEnabled && !forceSpeak)) return;
      const lang = overrideLang ?? voiceLang;
      stopAllAudio();
      const reqId = speakRequestIdRef.current;

      const playBlobUrl = async (url: string) => {
        if (reqId !== speakRequestIdRef.current) return;
        const audio = new Audio(url);
        activeAudioRef.current = audio;
        setIsSpeaking(true);
        audio.onended = () => {
          if (reqId === speakRequestIdRef.current) setIsSpeaking(false);
        };
        audio.onerror = () => {
          if (reqId === speakRequestIdRef.current) setIsSpeaking(false);
        };
        await audio.play();
      };

      const cacheKey = `${lang}::${clean.toLowerCase()}`;
      const cachedUrl = audioUrlCacheRef.current.get(cacheKey);
      if (cachedUrl) {
        try {
          await playBlobUrl(cachedUrl);
          return;
        } catch {
          // fall through
        }
      }

      const controller = new AbortController();
      fetchAbortRef.current = controller;
      setIsSpeaking(true);

      try {
        const res = await fetch('/api/tts-audio', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: clean, language: lang }),
          signal: controller.signal,
        });
        if (!res.ok) throw new Error(`TTS audio status ${res.status}`);

        const blob = await res.blob();
        if (reqId !== speakRequestIdRef.current) return;

        const objectUrl = URL.createObjectURL(blob);
        if (audioUrlCacheRef.current.size >= 100) {
          const oldestKey = audioUrlCacheRef.current.keys().next().value;
          if (oldestKey) {
            const oldUrl = audioUrlCacheRef.current.get(oldestKey);
            if (oldUrl) URL.revokeObjectURL(oldUrl);
            audioUrlCacheRef.current.delete(oldestKey);
          }
        }
        audioUrlCacheRef.current.set(cacheKey, objectUrl);
        await playBlobUrl(objectUrl);
      } catch (err) {
        if ((err as { name?: string })?.name === 'AbortError') return;
        if (reqId === speakRequestIdRef.current) {
          setIsSpeaking(false);
          speakWithBrowserFallback(clean, lang);
        }
      }
    },
    [speakWithBrowserFallback, stopAllAudio, ttsEnabled, voiceLang]
  );

  useEffect(() => {
    return () => {
      stopAllAudio();
      for (const u of audioUrlCacheRef.current.values()) {
        URL.revokeObjectURL(u);
      }
      audioUrlCacheRef.current.clear();
      if (recTimerRef.current) window.clearInterval(recTimerRef.current);
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
        mediaRecorderRef.current.stop();
      }
      if (recognitionRef.current) {
        recognitionRef.current.stop();
      }
    };
  }, [stopAllAudio]);

  const commitSignerSentence = useCallback(
    async (wordsOverride?: string[]) => {
      const targetWords = wordsOverride ?? sentenceWords;
      if (targetWords.length === 0) return;

      const rawGloss = targetWords.join(' ');
      const targetLang = voiceLang;
      const msgId = `${Date.now()}_s`;
      const initialText = quickLocalEnglishSentence(targetWords);
      const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

      // Clear active sentence builder & countdown immediately so user can start next sentence
      setSentenceWords([]);
      setAutoSendCountdownMs(null);
      lastAddedRef.current = { label: '', at: 0 };

      // Add message immediately to chat box (zero UI delay)
      setMessages((prev) => [
        ...prev,
        {
          id: msgId,
          speaker: 'Signer',
          text: initialText,
          subtitle: aiGrammarEnabled ? `Signs: ${rawGloss}` : undefined,
          language: targetLang,
          pending: aiGrammarEnabled,
          time: timeStr,
        },
      ]);

      let finalSpokenText = initialText;
      let finalSubtitle: string | undefined = targetLang !== 'en-IN' ? `Signs: ${rawGloss}` : undefined;

      if (aiGrammarEnabled) {
        try {
          const formatted = await api.formatConversation({
            words: targetWords,
            targetLanguage: targetLang,
            mode: 'signer_to_voice',
          });
          finalSpokenText = formatted.spokenText || initialText;
          if (targetLang !== 'en-IN') {
            finalSubtitle = `${formatted.englishText} · Signs: ${rawGloss}`;
          } else if (formatted.englishText && formatted.englishText.toUpperCase() !== rawGloss) {
            finalSubtitle = `Signs: ${rawGloss}`;
          } else {
            finalSubtitle = undefined;
          }
        } catch {
          finalSpokenText = initialText;
        }
      }

      setMessages((prev) =>
        prev.map((m) =>
          m.id === msgId
            ? {
                ...m,
                text: finalSpokenText,
                subtitle: finalSubtitle,
                pending: false,
              }
            : m
        )
      );

      void speakPhrase(finalSpokenText, targetLang, true);
    },
    [aiGrammarEnabled, sentenceWords, speakPhrase, voiceLang]
  );

  const handlePrediction = useCallback(
    (res: PredictionResponse) => {
      if (res.status === 'no_hands') {
        probHistoryRef.current = [];
        smoothingQueueRef.current = [];
        lowConfStreakRef.current = 0;
        lastAddedRef.current.label = '';
        setStableGesture(null);
        setPrediction(res);
        return;
      }

      // Linear-recency weighted rolling probability smoothing
      let displayRes = res;
      if (res.top3 && res.top3.length > 0) {
        const frameMap: Record<string, number> = {};
        for (const item of res.top3) {
          frameMap[item.label] = item.confidence;
        }
        probHistoryRef.current.push(frameMap);
        if (probHistoryRef.current.length > smoothingWindow) {
          probHistoryRef.current.shift();
        }

        const labelTotals: Record<string, number> = {};
        let weightSum = 0;
        probHistoryRef.current.forEach((scores, idx) => {
          const w = idx + 1;
          weightSum += w;
          for (const [label, conf] of Object.entries(scores)) {
            labelTotals[label] = (labelTotals[label] ?? 0) + conf * w;
          }
        });

        if (weightSum > 0) {
          const smoothedTop3 = Object.entries(labelTotals)
            .map(([label, total]) => ({
              label,
              confidence: Number((total / weightSum).toFixed(4)),
            }))
            .sort((a, b) => b.confidence - a.confidence)
            .slice(0, 3);

          if (smoothedTop3.length > 0) {
            const best = smoothedTop3[0];
            const recognizedBySmooth = best.confidence >= threshold;
            displayRes = {
              ...res,
              top3: smoothedTop3,
              rawTopGesture: best.label,
              confidence: best.confidence,
              gesture: recognizedBySmooth ? best.label : null,
              status: recognizedBySmooth ? 'recognized' : 'low_confidence',
            };
          }
        }
      }

      setPrediction(displayRes);

      if (displayRes.status !== 'recognized' || !displayRes.gesture) {
        if (displayRes.status === 'low_confidence') {
          lowConfStreakRef.current += 1;
          if (lowConfStreakRef.current >= 2) {
            smoothingQueueRef.current = [];
            setStableGesture(null);
          }
        }
        return;
      }

      lowConfStreakRef.current = 0;
      smoothingQueueRef.current.push({ label: displayRes.gesture, confidence: displayRes.confidence });
      if (smoothingQueueRef.current.length > smoothingWindow) {
        smoothingQueueRef.current.shift();
      }

      const requiredHits = displayRes.algorithm?.includes('sample_matcher')
        ? Math.min(consistencyRequired, 2)
        : consistencyRequired;
      const recent = smoothingQueueRef.current.slice(-requiredHits);
      const allAgree =
        recent.length >= requiredHits && recent.every((item) => item.label === displayRes.gesture);

      if (allAgree) {
        setStableGesture(displayRes.gesture);
        const now = Date.now();
        // Append immediately on any new gesture; only prevent accidental repeat of same continuous hold within 2.2s
        if (lastAddedRef.current.label !== displayRes.gesture || now - lastAddedRef.current.at > 2200) {
          lastAddedRef.current = { label: displayRes.gesture, at: now };
          const word = displayRes.gesture.toUpperCase();
          setSentenceWords((prev) => [...prev, word]);
          if (speakEachSign) {
            void speakPhrase(displayRes.gesture);
          }
        }
      }
    },
    [consistencyRequired, smoothingWindow, speakEachSign, speakPhrase, threshold]
  );

  useEffect(() => {
    const ws = new WebSocket(getWsUrl('/ws/predict'));
    wsRef.current = ws;
    ws.onopen = () => setWsConnected(true);
    ws.onclose = () => setWsConnected(false);
    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data) as PredictionResponse & { type?: string };
        if (msg.type === 'prediction') handlePrediction(msg);
      } catch {
        // ignore parse errors
      }
    };
    return () => ws.close();
  }, [handlePrediction]);

  const onFrameHands = useCallback(
    (hands: HandDetection[], seqSnapshot: HandDetection[][]) => {
      latestHandsRef.current = hands;

      if (recordingQuickSeq && hands.length > 0) {
        const nowTs = performance.now();
        if (nowTs - lastQuickSeqCaptureRef.current >= 75) {
          lastQuickSeqCaptureRef.current = nowTs;
          quickSeqFramesRef.current.push(hands);
          setQuickSeqCount(quickSeqFramesRef.current.length);
          if (quickSeqFramesRef.current.length >= 16) {
            setRecordingQuickSeq(false);
          }
        }
      }

      const now = performance.now();
      if (now - lastInferRef.current < 95) return; // ~10.5 Hz snappy recognition
      lastInferRef.current = now;

      if (!canPredict) {
        setPrediction({
          gesture: null,
          confidence: 0,
          top3: [],
          status: 'model_unavailable',
          latencyMs: 0,
          handsDetected: hands.map((h) => h.handedness),
          modelVersion: null,
          algorithm: null,
        });
        return;
      }

      if (hands.length === 0) {
        handlePrediction({
          gesture: null,
          confidence: 0,
          top3: [],
          status: 'no_hands',
          latencyMs: 0,
          handsDetected: [],
          modelVersion: modelStatus?.model?.version ?? (manualClasses.length > 0 ? 'Manual Sample Match' : null),
          algorithm: modelStatus?.model?.algorithm ?? (manualClasses.length > 0 ? 'sample_matcher' : null),
        });
        return;
      }

      const frames = shouldSendSequence ? seqSnapshot.slice(-16) : [hands];
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.send(JSON.stringify({ frames, threshold, source: 'conversation' }));
      } else {
        api.predict(frames, threshold, 'conversation').then(handlePrediction).catch(() => {});
      }
    },
    [
      canPredict,
      handlePrediction,
      manualClasses.length,
      modelStatus,
      recordingQuickSeq,
      shouldSendSequence,
      threshold,
    ]
  );

  const {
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
  } = useWebcamHands({ sequenceBufferSize: 20, mirrored: true, onFrameHands });

  // Auto-send full sentence smoothly ~1.8s after signer finishes signing and lowers hands
  useEffect(() => {
    if (!autoSendOnPause || sentenceWords.length === 0 || !isStreaming || currentHands.length > 0) {
      setAutoSendCountdownMs(null);
      return;
    }

    const totalDelay = 1800;
    const startedAt = Date.now();
    setAutoSendCountdownMs(totalDelay);

    const interval = window.setInterval(() => {
      const remaining = Math.max(0, totalDelay - (Date.now() - startedAt));
      setAutoSendCountdownMs(remaining);
      if (remaining <= 0) {
        window.clearInterval(interval);
        void commitSignerSentence();
      }
    }, 100);

    return () => window.clearInterval(interval);
  }, [autoSendOnPause, commitSignerSentence, currentHands.length, isStreaming, sentenceWords]);

  // Save quick 16-frame action when finished
  useEffect(() => {
    if (!recordingQuickSeq && quickSeqFramesRef.current.length >= 16 && quickName.trim()) {
      const framesToSave = [...quickSeqFramesRef.current];
      quickSeqFramesRef.current = [];
      setQuickSeqCount(0);
      setQuickSaving(true);
      const targetName = quickName.trim();
      const thumb = captureSnapshotDataUrl() || undefined;
      api
        .collectSample({
          gestureName: targetName,
          category: 'Custom',
          frames: framesToSave,
          isDynamic: true,
          thumbnailDataUrl: thumb,
        })
        .then(async (res) => {
          void syncSampleToCloud(res.sampleId).catch(() => {});
          if (res.autoTrained && res.activeModelVersion) {
            void syncModelVersionToCloud(res.activeModelVersion).catch(() => {});
          }
          probHistoryRef.current = [];
          smoothingQueueRef.current = [];
          await onRefreshState?.();
          const msg = res.autoTrained
            ? `Recorded "${targetName}" and updated ${res.activeModelVersion}.`
            : `Recorded "${targetName}" — ready to sign now.`;
          setQuickStatusMsg(msg);
          onNotify?.('Sample Synced', msg, 'success');
        })
        .catch((err) => {
          setQuickStatusMsg(err instanceof Error ? err.message : 'Failed to save sample');
        })
        .finally(() => setQuickSaving(false));
    }
  }, [captureSnapshotDataUrl, onNotify, onRefreshState, quickName, recordingQuickSeq]);

  const handleQuickStaticCapture = async () => {
    const clean = quickName.trim();
    if (!clean) {
      setQuickStatusMsg('Enter a gesture name first.');
      return;
    }
    if (latestHandsRef.current.length === 0) {
      setQuickStatusMsg('Show your hand clearly in the camera frame before capturing.');
      return;
    }
    setQuickSaving(true);
    setQuickStatusMsg(null);
    const thumb = captureSnapshotDataUrl() || undefined;
    try {
      const res = await api.collectSample({
        gestureName: clean,
        category: 'Custom',
        frames: [latestHandsRef.current],
        isDynamic: false,
        thumbnailDataUrl: thumb,
      });
      void syncSampleToCloud(res.sampleId).catch(() => {});
      if (res.autoTrained && res.activeModelVersion) {
        void syncModelVersionToCloud(res.activeModelVersion).catch(() => {});
      }
      probHistoryRef.current = [];
      smoothingQueueRef.current = [];
      await onRefreshState?.();
      const msg = res.autoTrained
        ? `Saved "${clean}" & updated ${res.activeModelVersion}.`
        : `Saved "${clean}" — ready immediately.`;
      setQuickStatusMsg(msg);
      onNotify?.('Sample Synced', msg, 'success');
    } catch (err) {
      setQuickStatusMsg(err instanceof Error ? err.message : 'Failed to save sample');
    } finally {
      setQuickSaving(false);
    }
  };

  const appendShopkeeperMessage = useCallback(
    async (rawText: string) => {
      const clean = rawText.trim();
      if (!clean) return;
      const msgId = `${Date.now()}_k`;
      const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

      setMessages((prev) => [
        ...prev,
        {
          id: msgId,
          speaker: 'Shopkeeper',
          text: clean,
          language: voiceLang,
          pending: aiGrammarEnabled,
          time: timeStr,
        },
      ]);

      if (!aiGrammarEnabled) return;
      try {
        const formatted = await api.formatConversation({
          rawText: clean,
          targetLanguage: voiceLang,
          mode: 'shopkeeper_to_signer',
        });
        const parts: string[] = [];
        if (formatted.englishText && formatted.englishText.toLowerCase() !== clean.toLowerCase()) {
          parts.push(`English: ${formatted.englishText}`);
        }
        if (formatted.signGloss) {
          parts.push(`Signs: ${formatted.signGloss}`);
        }
        setMessages((prev) =>
          prev.map((m) =>
            m.id === msgId
              ? {
                  ...m,
                  subtitle: parts.length > 0 ? parts.join(' · ') : undefined,
                  pending: false,
                }
              : m
          )
        );
      } catch {
        setMessages((prev) => prev.map((m) => (m.id === msgId ? { ...m, pending: false } : m)));
      }
    },
    [aiGrammarEnabled, voiceLang]
  );

  const startBrowserSpeechFallback = useCallback(() => {
    const win = window as unknown as {
      SpeechRecognition?: new () => SpeechRecognitionInstance;
      webkitSpeechRecognition?: new () => SpeechRecognitionInstance;
    };
    const SpeechRec = win.SpeechRecognition || win.webkitSpeechRecognition;
    if (!SpeechRec) {
      setSpeechError('Microphone transcription unavailable here. Type the shopkeeper reply below.');
      return;
    }

    const rec = new SpeechRec();
    rec.continuous = false;
    rec.interimResults = false;
    rec.lang = voiceLang;
    rec.onresult = (evt) => {
      const lastIdx = evt.results.length - 1;
      const transcript = evt.results[lastIdx]?.[0]?.transcript?.trim();
      if (transcript) {
        void appendShopkeeperMessage(transcript);
      }
    };
    rec.onerror = (evt) => {
      setSpeechError(`Speech recognition error: ${evt.error}`);
      setListeningSpeech(false);
    };
    rec.onend = () => setListeningSpeech(false);
    recognitionRef.current = rec;
    rec.start();
    setListeningSpeech(true);
  }, [appendShopkeeperMessage, voiceLang]);

  const toggleShopkeeperMic = async () => {
    setSpeechError(null);

    if (listeningSpeech) {
      if (recTimerRef.current) {
        window.clearInterval(recTimerRef.current);
        recTimerRef.current = null;
      }
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
        mediaRecorderRef.current.stop();
        setListeningSpeech(false);
        return;
      }
      if (recognitionRef.current) {
        recognitionRef.current.stop();
        setListeningSpeech(false);
        return;
      }
      setListeningSpeech(false);
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      startBrowserSpeechFallback();
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const preferredMime = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
        ? 'audio/webm;codecs=opus'
        : MediaRecorder.isTypeSupported('audio/webm')
        ? 'audio/webm'
        : MediaRecorder.isTypeSupported('audio/mp4')
        ? 'audio/mp4'
        : '';

      const recorder = preferredMime
        ? new MediaRecorder(stream, { mimeType: preferredMime })
        : new MediaRecorder(stream);

      audioChunksRef.current = [];
      recorder.ondataavailable = (evt) => {
        if (evt.data.size > 0) audioChunksRef.current.push(evt.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        if (recTimerRef.current) {
          window.clearInterval(recTimerRef.current);
          recTimerRef.current = null;
        }
        setRecordingSeconds(0);

        const mimeType = (recorder.mimeType || 'audio/webm').split(';')[0];
        const blob = new Blob(audioChunksRef.current, { type: mimeType });
        if (blob.size < 400) return;

        setIsTranscribing(true);
        try {
          const base64 = await new Promise<string>((resolve, reject) => {
            const reader = new FileReader();
            reader.onloadend = () => {
              const resStr = String(reader.result || '');
              const idx = resStr.indexOf(',');
              resolve(idx >= 0 ? resStr.slice(idx + 1) : resStr);
            };
            reader.onerror = () => reject(new Error('Failed to encode audio.'));
            reader.readAsDataURL(blob);
          });
          const res = await api.transcribe(base64, mimeType, voiceLang);
          if (res.text) {
            await appendShopkeeperMessage(res.text);
          } else {
            setSpeechError('No speech detected in recording. Please try speaking closer to the mic.');
          }
        } catch (err) {
          setSpeechError(err instanceof Error ? err.message : 'Transcription failed.');
        } finally {
          setIsTranscribing(false);
        }
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setListeningSpeech(true);
      setRecordingSeconds(0);
      recTimerRef.current = window.setInterval(() => {
        setRecordingSeconds((s) => s + 1);
      }, 1000);
    } catch {
      startBrowserSpeechFallback();
    }
  };

  const sendShopkeeperText = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!shopkeeperDraft.trim()) return;
    const text = shopkeeperDraft.trim();
    setShopkeeperDraft('');
    await appendShopkeeperMessage(text);
  };

  const statusLabel = !canPredict
    ? 'No Model or Samples'
    : !isStreaming
    ? 'Camera Stopped'
    : currentHands.length === 0
    ? 'No Hands Detected'
    : prediction?.status === 'low_confidence'
    ? 'Low Confidence'
    : stableGesture
    ? 'Captured'
    : 'Detecting...';

  return (
    <div className="w-full max-w-[1240px] mx-auto my-auto space-y-3">
      {!canPredict && (
        <div className="bg-white border border-[#E8B8D8] rounded-2xl p-3 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2.5">
          <div>
            <h2 className="font-display font-semibold text-[#29263A] text-sm">
              Teach a Sign or Train a Model to Start Conversations
            </h2>
            <p className="text-xs text-[#77748A]">
              Use Quick Teach below, collect samples in Gesture Library, or train an ML model.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setQuickRecordOpen(true)}
              className="px-3 py-1.5 rounded-xl bg-[#65B89A] text-white text-xs font-medium"
            >
              Quick Teach Sign
            </button>
            <button
              type="button"
              onClick={() => onNavigate('library')}
              className="px-3 py-1.5 rounded-xl bg-[#F1F0FA] text-[#29263A] text-xs font-medium"
            >
              Gesture Library
            </button>
            <button
              type="button"
              onClick={() => onNavigate('training')}
              className="px-3 py-1.5 rounded-xl bg-[#8B7CF6] text-white text-xs font-medium"
            >
              Model Training
            </button>
          </div>
        </div>
      )}

      {/* Centered Laptop-Aligned Two-Column Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch">
        {/* Left: Centered Signer Camera + Live Downside Sentence Output */}
        <div className="lg:col-span-7 bg-white border border-[#E6E4F2] rounded-2xl p-3.5 sm:p-4 flex flex-col justify-between gap-2.5">
          {/* Camera Controls Bar */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              {!isStreaming ? (
                <button
                  type="button"
                  onClick={() => startCamera()}
                  disabled={isLoadingModel}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#8B7CF6] text-white text-xs font-medium hover:bg-[#7A6AE8] disabled:opacity-60 whitespace-nowrap"
                >
                  <Camera className="w-4 h-4" />
                  <span>{isLoadingModel ? 'Loading MediaPipe...' : 'Start Camera'}</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={stopCamera}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl bg-[#29263A] text-white text-xs font-medium hover:bg-[#3A3650] whitespace-nowrap"
                >
                  <CameraOff className="w-4 h-4" />
                  <span>Stop Camera</span>
                </button>
              )}

              {devices.length > 0 && (
                <select
                  aria-label="Select camera"
                  value={selectedDeviceId}
                  onChange={(e) => {
                    setSelectedDeviceId(e.target.value);
                    if (isStreaming) startCamera(e.target.value);
                  }}
                  className="px-2.5 py-1.5 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs text-[#29263A] max-w-[165px]"
                >
                  {devices.map((d) => (
                    <option key={d.deviceId} value={d.deviceId}>
                      {d.label}
                    </option>
                  ))}
                </select>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              <button
                type="button"
                onClick={() => setQuickRecordOpen((v) => !v)}
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl border transition-colors whitespace-nowrap ${
                  quickRecordOpen
                    ? 'bg-[#8B7CF6] border-[#8B7CF6] text-white'
                    : 'bg-[#FAFAFF] border-[#E4E1F4] text-[#29263A] hover:bg-[#F1F0FA]'
                }`}
              >
                <Plus className="w-3.5 h-3.5" />
                <span>Quick Teach</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  if (ttsEnabled) stopAllAudio();
                  setTtsEnabled((v) => !v);
                }}
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl border transition-colors whitespace-nowrap ${
                  ttsEnabled
                    ? 'bg-[#F1F0FA] border-[#8B7CF6]/40 text-[#29263A]'
                    : 'bg-white border-[#E4E1F4] text-[#77748A]'
                }`}
              >
                {ttsEnabled ? (
                  <Volume2 className="w-3.5 h-3.5 text-[#8B7CF6]" />
                ) : (
                  <VolumeX className="w-3.5 h-3.5" />
                )}
                <span>{ttsEnabled ? 'Voice On' : 'Muted'}</span>
              </button>

              <span className="font-mono text-[11px] text-[#77748A] hidden sm:inline">
                {wsConnected ? 'WS' : 'HTTP'}
              </span>
            </div>
          </div>

          {quickRecordOpen && (
            <div className="p-2.5 rounded-xl bg-[#FAFAFF] border border-[#E4E1F4] space-y-1.5">
              <div className="flex flex-col sm:flex-row sm:items-center gap-2">
                <input
                  type="text"
                  value={quickName}
                  onChange={(e) => setQuickName(e.target.value)}
                  placeholder="Gesture word (e.g. Namaste, Water, Tomato)"
                  className="flex-1 px-3 py-1.5 rounded-xl border border-[#E4E1F4] bg-white text-xs text-[#29263A]"
                />
                <button
                  type="button"
                  disabled={!isStreaming || currentHands.length === 0 || quickSaving || recordingQuickSeq}
                  onClick={handleQuickStaticCapture}
                  className="inline-flex items-center justify-center gap-1 px-3 py-1.5 rounded-xl bg-[#65B89A] text-white text-xs font-medium disabled:opacity-40 whitespace-nowrap"
                >
                  <Hand className="w-3.5 h-3.5" />
                  <span>Pose</span>
                </button>
                <button
                  type="button"
                  disabled={!isStreaming || !quickName.trim() || quickSaving || recordingQuickSeq}
                  onClick={() => {
                    setQuickStatusMsg('Perform hand action smoothly...');
                    quickSeqFramesRef.current = [];
                    lastQuickSeqCaptureRef.current = 0;
                    setQuickSeqCount(0);
                    setRecordingQuickSeq(true);
                  }}
                  className="inline-flex items-center justify-center gap-1 px-3 py-1.5 rounded-xl bg-[#8B7CF6] text-white text-xs font-medium disabled:opacity-40 whitespace-nowrap"
                >
                  <Video className="w-3.5 h-3.5" />
                  <span>{recordingQuickSeq ? `${quickSeqCount}/16` : '16f Action'}</span>
                </button>
              </div>
              {quickStatusMsg && <div className="text-[11px] text-[#29263A] font-medium">{quickStatusMsg}</div>}
            </div>
          )}

          {cameraError && (
            <div className="p-2.5 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800 flex items-center justify-between gap-2">
              <span>{cameraError}</span>
              <button
                type="button"
                onClick={() => startCamera()}
                className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-white border border-rose-200 font-medium text-rose-700 shrink-0"
              >
                <RefreshCw className="w-3 h-3" />
                <span>Retry</span>
              </button>
            </div>
          )}

          {/* Centered Laptop Camera Viewport */}
          <div className="relative w-full h-[clamp(230px,42vh,340px)] mx-auto rounded-xl overflow-hidden bg-[#F1F0FA] border border-[#E4E1F4] flex items-center justify-center">
            <video
              ref={videoRef}
              playsInline
              muted
              className="w-full h-full object-contain -scale-x-100"
            />
            <canvas
              ref={canvasRef}
              className="absolute inset-0 w-full h-full object-contain pointer-events-none"
            />

            {!isStreaming && (
              <div className="absolute inset-0 flex flex-col items-center justify-center p-4 text-center bg-[#F1F0FA]">
                <div className="w-9 h-9 rounded-2xl bg-white border border-[#E4E1F4] flex items-center justify-center mb-1.5">
                  <Hand className="w-4 h-4 text-[#8B7CF6]" />
                </div>
                <p className="font-display font-semibold text-[#29263A] text-sm">Signer Camera Ready</p>
                <p className="text-xs text-[#77748A] mt-0.5 max-w-xs">
                  Perform signs one by one; recognized words appear below and auto-send into chat with voice.
                </p>
              </div>
            )}

            {isStreaming && (
              <div className="absolute bottom-2 left-2 right-2 flex items-center justify-between gap-2 px-3 py-1.5 rounded-xl bg-white/94 backdrop-blur-sm border border-[#E4E1F4] text-xs">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="font-semibold text-[#29263A]">{statusLabel}</span>
                  <span className="text-[#C8C4DC]" aria-hidden="true">·</span>
                  {stableGesture ? (
                    <span className="font-semibold text-[#8B7CF6] truncate">
                      {stableGesture}{' '}
                      <span className="font-mono text-[#65B89A]">
                        ({((prediction?.confidence ?? 0) * 100).toFixed(0)}%)
                      </span>
                    </span>
                  ) : prediction?.rawTopGesture && currentHands.length > 0 ? (
                    <span className="text-[#77748A] truncate">
                      {prediction.rawTopGesture} ({(prediction.confidence * 100).toFixed(0)}%)
                    </span>
                  ) : (
                    <span className="text-[#77748A] truncate">
                      {currentHands.length > 0
                        ? currentHands.map((h) => h.handedness).join(' + ')
                        : 'Show hand in center frame'}
                    </span>
                  )}
                </div>
                {prediction && canPredict && (
                  <span className="font-mono tabular-nums text-[11px] text-[#77748A] shrink-0">
                    {prediction.latencyMs}ms
                  </span>
                )}
              </div>
            )}
          </div>

          {/* Compact Sensitivity Controls */}
          <div className="grid grid-cols-3 gap-3 text-[11px]">
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-[#77748A]">Confidence</span>
                <span className="font-mono tabular-nums text-[#29263A]">{(threshold * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0.4}
                max={0.9}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="w-full accent-[#8B7CF6]"
              />
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-[#77748A]">Smoothing</span>
                <span className="font-mono tabular-nums text-[#29263A]">{smoothingWindow}f</span>
              </div>
              <input
                type="range"
                min={2}
                max={8}
                step={1}
                value={smoothingWindow}
                onChange={(e) => setSmoothingWindow(Number(e.target.value))}
                className="w-full accent-[#8B7CF6]"
              />
            </div>
            <div>
              <div className="flex justify-between mb-0.5">
                <span className="text-[#77748A]">Stability</span>
                <span className="font-mono tabular-nums text-[#29263A]">{consistencyRequired}x</span>
              </div>
              <input
                type="range"
                min={1}
                max={5}
                step={1}
                value={consistencyRequired}
                onChange={(e) => setConsistencyRequired(Number(e.target.value))}
                className="w-full accent-[#8B7CF6]"
              />
            </div>
          </div>

          {/* Downside Live Words & Sentence Builder */}
          <div className="p-3 rounded-xl bg-[#FAFAFF] border border-[#E4E1F4] space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <div className="flex items-center gap-2">
                <span className="font-semibold text-[#29263A]">Live Sign Text</span>
                {autoSendCountdownMs !== null && autoSendCountdownMs > 0 && (
                  <span className="font-mono text-[#8B7CF6]">
                    · Sending in {(autoSendCountdownMs / 1000).toFixed(1)}s
                  </span>
                )}
              </div>
              <div className="flex flex-wrap items-center gap-2.5 text-[#29263A]">
                <label className="inline-flex items-center gap-1 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoSendOnPause}
                    onChange={(e) => setAutoSendOnPause(e.target.checked)}
                    className="accent-[#8B7CF6] rounded"
                  />
                  <span>Auto-Send</span>
                </label>
                <label className="inline-flex items-center gap-1 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={aiGrammarEnabled}
                    onChange={(e) => setAiGrammarEnabled(e.target.checked)}
                    className="accent-[#8B7CF6] rounded"
                  />
                  <span>Smart Sentence</span>
                </label>
                <label className="inline-flex items-center gap-1 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={speakEachSign}
                    onChange={(e) => setSpeakEachSign(e.target.checked)}
                    className="accent-[#8B7CF6] rounded"
                  />
                  <span>Speak Each Word</span>
                </label>
              </div>
            </div>

            <div className="min-h-[36px] flex flex-wrap items-center gap-1.5">
              {sentenceWords.length > 0 ? (
                sentenceWords.map((word, idx) => (
                  <span
                    key={`${word}_${idx}`}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-white border border-[#DCD8F0] text-xs font-semibold text-[#29263A]"
                  >
                    <span>{word}</span>
                    <button
                      type="button"
                      onClick={() => setSentenceWords((prev) => prev.filter((_, i) => i !== idx))}
                      className="text-[#77748A] hover:text-rose-600"
                      aria-label={`Remove ${word}`}
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </span>
                ))
              ) : (
                <span className="text-xs text-[#77748A]">
                  Each recognized hand gesture writes here automatically...
                </span>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => void commitSignerSentence()}
                  disabled={sentenceWords.length === 0}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#8B7CF6] text-white text-xs font-medium disabled:opacity-40 hover:bg-[#7A6AE8]"
                >
                  <Send className="w-3.5 h-3.5" />
                  <span>Send & Speak</span>
                </button>
                <button
                  type="button"
                  onClick={() => void speakPhrase(quickLocalEnglishSentence(sentenceWords), voiceLang, true)}
                  disabled={sentenceWords.length === 0 || isSpeaking}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white border border-[#E4E1F4] text-xs text-[#29263A] disabled:opacity-40"
                >
                  <Volume2 className="w-3.5 h-3.5 text-[#8B7CF6]" />
                  <span>{isSpeaking ? 'Speaking...' : 'Speak'}</span>
                </button>
                <button
                  type="button"
                  onClick={() => setSentenceWords((prev) => prev.slice(0, -1))}
                  disabled={sentenceWords.length === 0}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white border border-[#E4E1F4] text-xs text-[#29263A] disabled:opacity-40"
                >
                  <RotateCcw className="w-3 h-3" />
                  <span>Undo</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSentenceWords([]);
                    setAutoSendCountdownMs(null);
                  }}
                  disabled={sentenceWords.length === 0}
                  className="px-2.5 py-1.5 rounded-xl bg-white border border-[#E4E1F4] text-xs text-[#77748A] disabled:opacity-40"
                >
                  Clear
                </button>
              </div>
              {prediction && isStreaming && currentHands.length > 0 && prediction.top3.length > 0 && (
                <span className="text-[11px] font-mono text-[#77748A] truncate">
                  {prediction.top3
                    .slice(0, 2)
                    .map((c) => `${c.label} ${(c.confidence * 100).toFixed(0)}%`)
                    .join(' · ')}
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Right: Systematic Chat Box Aligned to Camera Height */}
        <div className="lg:col-span-5 bg-white border border-[#E6E4F2] rounded-2xl p-3.5 sm:p-4 flex flex-col justify-between gap-3">
          {/* Compact Systematic Header with Inline Language Switcher */}
          <div className="flex flex-wrap items-center justify-between gap-2 pb-2.5 border-b border-[#F1F0FA]">
            <div className="min-w-0">
              <h2 className="font-display font-semibold text-[#29263A] text-sm sm:text-base">
                Conversation Chat
              </h2>
              <p className="text-[11px] text-[#77748A] truncate">
                Indian Female Voice · {LANGUAGE_OPTIONS.find((l) => l.id === voiceLang)?.label}
              </p>
            </div>

            <div className="flex items-center gap-1.5 shrink-0">
              <div
                className="inline-flex items-center p-0.5 rounded-lg bg-[#F1F0FA] border border-[#E4E1F4]"
                role="group"
                aria-label="Voice language"
              >
                {LANGUAGE_OPTIONS.map((opt) => {
                  const active = voiceLang === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setVoiceLang(opt.id)}
                      title={opt.label}
                      className={`px-2 py-1 rounded-md text-[11px] font-semibold transition-colors whitespace-nowrap ${
                        active
                          ? 'bg-white text-[#8B7CF6] shadow-xs'
                          : 'text-[#77748A] hover:text-[#29263A]'
                      }`}
                    >
                      {opt.short}
                    </button>
                  );
                })}
              </div>

              {messages.length > 0 && (
                <button
                  type="button"
                  onClick={() => setMessages([])}
                  className="p-1.5 rounded-lg text-[#77748A] hover:text-rose-600 hover:bg-[#FAFAFF]"
                  title="Clear conversation"
                  aria-label="Clear conversation"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </div>

          {/* Scrollable Chat Thread */}
          <div ref={chatScrollRef} className="flex-1 overflow-y-auto space-y-2.5 py-1 min-h-[260px] max-h-[410px]">
            {messages.length === 0 ? (
              <div className="h-full min-h-[240px] flex flex-col items-center justify-center px-4 text-center text-xs text-[#77748A] space-y-1.5">
                <div className="w-8 h-8 rounded-xl bg-[#F1F0FA] text-[#8B7CF6] flex items-center justify-center">
                  <Sparkles className="w-4 h-4" />
                </div>
                <p className="font-medium text-[#29263A]">Ready for Two-Way Dialogue</p>
                <p className="max-w-xs">
                  Signed sentences auto-send here with natural Indian female voice in{' '}
                  {LANGUAGE_OPTIONS.find((l) => l.id === voiceLang)?.label}.
                </p>
              </div>
            ) : (
              messages.map((m) => (
                <div
                  key={m.id}
                  className={`flex flex-col ${m.speaker === 'Signer' ? 'items-end' : 'items-start'}`}
                >
                  <div className="flex items-center gap-2 text-[11px] text-[#77748A] mb-0.5">
                    <span>
                      {m.speaker === 'Signer' ? 'Signer' : 'Shopkeeper'} · {m.time}
                    </span>
                    <button
                      type="button"
                      onClick={() => void speakPhrase(m.text, m.language, true)}
                      className="inline-flex items-center gap-0.5 text-[#8B7CF6] hover:underline"
                    >
                      <Volume2 className="w-3 h-3" />
                      <span>Speak</span>
                    </button>
                  </div>
                  <div
                    className={`max-w-[90%] px-3.5 py-2 rounded-2xl text-sm ${
                      m.speaker === 'Signer'
                        ? 'bg-[#8B7CF6] text-white'
                        : 'bg-[#F1F0FA] text-[#29263A] border border-[#E4E1F4]'
                    }`}
                  >
                    <div className="font-medium leading-snug flex items-center gap-1.5">
                      <span>{m.text}</span>
                      {m.pending && <Loader2 className="w-3 h-3 animate-spin opacity-75 shrink-0" />}
                    </div>
                    {m.subtitle && (
                      <div
                        className={`text-[11px] mt-1 pt-1 border-t ${
                          m.speaker === 'Signer'
                            ? 'border-white/25 text-white/90'
                            : 'border-[#E4E1F4] text-[#77748A]'
                        }`}
                      >
                        {m.subtitle}
                      </div>
                    )}
                  </div>
                </div>
              ))
            )}
          </div>

          {/* Shopkeeper Voice / Text Input */}
          <div className="pt-2.5 border-t border-[#F1F0FA] space-y-2">
            {speechError && (
              <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 rounded-lg px-2.5 py-1.5">
                {speechError}
              </div>
            )}
            <form onSubmit={sendShopkeeperText} className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={toggleShopkeeperMic}
                disabled={isTranscribing}
                className={`inline-flex items-center gap-1 px-2.5 py-2 rounded-xl text-xs font-medium shrink-0 transition-colors ${
                  listeningSpeech
                    ? 'bg-rose-600 text-white'
                    : 'bg-[#F1F0FA] border border-[#E4E1F4] text-[#29263A] hover:bg-[#E4E1F4]'
                }`}
              >
                {isTranscribing ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-[#8B7CF6]" />
                ) : listeningSpeech ? (
                  <MicOff className="w-3.5 h-3.5" />
                ) : (
                  <Mic className="w-3.5 h-3.5 text-[#8B7CF6]" />
                )}
                <span>
                  {isTranscribing
                    ? 'Transcribing...'
                    : listeningSpeech
                    ? `Stop (${recordingSeconds}s)`
                    : 'Speak'}
                </span>
              </button>

              <input
                type="text"
                value={shopkeeperDraft}
                onChange={(e) => setShopkeeperDraft(e.target.value)}
                placeholder="Type reply (EN / हिन्दी / ಕನ್ನಡ)..."
                className="flex-1 min-w-0 px-3 py-2 rounded-xl border border-[#E4E1F4] bg-[#FAFAFF] text-xs text-[#29263A]"
              />
              <button
                type="submit"
                disabled={!shopkeeperDraft.trim()}
                className="px-3 py-2 rounded-xl bg-[#29263A] text-white text-xs font-medium disabled:opacity-40 shrink-0"
              >
                Reply
              </button>
            </form>
          </div>
        </div>
      </div>
    </div>
  );
};
