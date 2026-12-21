import React, { useCallback, useEffect, useState } from 'react';
import { RefreshCw } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../services/api';
import type { AnalyticsResponse, NavPageId } from '../types/signova';

interface ModelAnalyticsPageProps {
  onNavigate: (page: NavPageId) => void;
}

export const ModelAnalyticsPage: React.FC<ModelAnalyticsPageProps> = ({ onNavigate }) => {
  const [data, setData] = useState<AnalyticsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [evaluating, setEvaluating] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadAnalytics = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await api.analytics();
      setData(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load analytics');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAnalytics();
  }, [loadAnalytics]);

  const handleReEvaluate = async () => {
    setEvaluating(true);
    setErrorMsg(null);
    try {
      await api.evaluateModel();
      await loadAnalytics();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Evaluation failed');
    } finally {
      setEvaluating(false);
    }
  };

  if (loading && !data) {
    return <div className="h-64 bg-white border border-[#E6E4F2] rounded-2xl animate-pulse" />;
  }

  if (!data?.evaluated || !data.activeModel) {
    return (
      <div className="bg-white border border-[#E6E4F2] rounded-2xl p-10 text-center space-y-3">
        <h2 className="font-display font-semibold text-lg text-[#29263A]">
          Model Evaluation Has Not Yet Been Performed
        </h2>
        <p className="text-sm text-[#77748A] max-w-md mx-auto">
          No trained models exist in the database. Train a Random Forest, SVM, or Sequential LSTM/RNN model first to inspect genuine test accuracy, confusion matrix, and per-class precision/recall.
        </p>
        <div className="pt-2">
          <button
            type="button"
            onClick={() => onNavigate('training')}
            className="px-5 py-2.5 rounded-xl bg-[#8B7CF6] text-white text-sm font-medium hover:bg-[#7A6AE8]"
          >
            Open Model Training
          </button>
        </div>
      </div>
    );
  }

  const m = data.activeModel;
  const splitChartData = [
    { split: 'Train Split', accuracy: Number((m.trainAccuracy * 100).toFixed(1)), samples: m.splitCounts.train ?? 0 },
    { split: 'Validation Split', accuracy: Number((m.valAccuracy * 100).toFixed(1)), samples: m.splitCounts.val ?? 0 },
    { split: 'Held-Out Test Split', accuracy: Number((m.testAccuracy * 100).toFixed(1)), samples: m.splitCounts.test ?? 0 },
  ];

  const perClassChart = m.perClass.map((c) => ({
    label: c.label,
    precision: Number((c.precision * 100).toFixed(1)),
    recall: Number((c.recall * 100).toFixed(1)),
    f1: Number((c.f1 * 100).toFixed(1)),
  }));

  const maxCmVal = Math.max(1, ...m.confusionMatrix.flat());

  return (
    <div className="space-y-6">
      {errorMsg && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-xs text-rose-800">{errorMsg}</div>
      )}

      {/* Active Model Header & Re-Evaluate */}
      <div className="bg-white border border-[#E6E4F2] rounded-2xl p-6 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <div className="text-xs text-[#77748A] font-mono">
            Active Model · {m.version} · {m.algorithm}
          </div>
          <h2 className="font-display font-bold text-xl text-[#29263A] mt-0.5">
            Held-Out Test Evaluation Metrics
          </h2>
          <p className="text-xs text-[#77748A] mt-1 font-mono tabular-nums">
            Split sizes — Train: {m.splitCounts.train ?? 0} · Validation: {m.splitCounts.val ?? 0} · Test: {m.splitCounts.test ?? 0}
            {m.splitCounts.featureDim ? ` · ${m.splitCounts.featureDim}-D Standardized Features` : ''}
            {m.splitCounts.cvFolds && m.splitCounts.cvMeanAccuracy !== undefined
              ? ` · ${m.splitCounts.cvFolds}-Fold CV: ${(m.splitCounts.cvMeanAccuracy * 100).toFixed(1)}% ± ${((m.splitCounts.cvStdAccuracy ?? 0) * 100).toFixed(1)}%`
              : ''}
          </p>
        </div>

        <button
          type="button"
          onClick={handleReEvaluate}
          disabled={evaluating}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#F1F0FA] border border-[#E4E1F4] text-xs font-medium text-[#29263A] hover:bg-[#E4E1F4] shrink-0"
        >
          <RefreshCw className={`w-3.5 h-3.5 text-[#8B7CF6] ${evaluating ? 'animate-spin' : ''}`} />
          <span>{evaluating ? 'Evaluating...' : 'Re-Evaluate Active Model'}</span>
        </button>
      </div>

      {/* KPI Metrics Row */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        <div className="bg-white border border-[#E6E4F2] rounded-2xl p-4">
          <div className="text-xs text-[#77748A]">Test Accuracy (Held-Out)</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-[#29263A] mt-1">
            {(m.testAccuracy * 100).toFixed(1)}%
          </div>
        </div>
        <div className="bg-white border border-[#E6E4F2] rounded-2xl p-4">
          <div className="text-xs text-[#77748A]">Macro Precision (Test)</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-[#29263A] mt-1">
            {(m.precision * 100).toFixed(1)}%
          </div>
        </div>
        <div className="bg-white border border-[#E6E4F2] rounded-2xl p-4">
          <div className="text-xs text-[#77748A]">Macro Recall (Test)</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-[#29263A] mt-1">
            {(m.recall * 100).toFixed(1)}%
          </div>
        </div>
        <div className="bg-white border border-[#E6E4F2] rounded-2xl p-4">
          <div className="text-xs text-[#77748A]">Macro F1-Score (Test)</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-[#29263A] mt-1">
            {(m.f1Score * 100).toFixed(1)}%
          </div>
        </div>
        <div className="bg-white border border-[#E6E4F2] rounded-2xl p-4">
          <div className="text-xs text-[#77748A]">Inference Latency</div>
          <div className="text-2xl font-bold font-mono tabular-nums text-[#29263A] mt-1">
            {m.inferenceLatencyMs} ms
          </div>
        </div>
      </div>

      {/* Charts: Split Comparison + Epoch Loss/Accuracy */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white border border-[#E6E4F2] rounded-2xl p-6">
          <h3 className="font-display font-semibold text-sm text-[#29263A] mb-1">
            Accuracy Across Dataset Splits (%)
          </h3>
          <p className="text-xs text-[#77748A] mb-4">
            Training accuracy vs Validation accuracy vs Held-Out Test accuracy
          </p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={splitChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#F1F0FA" />
                <XAxis dataKey="split" tick={{ fontSize: 11, fill: '#77748A' }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#77748A' }} />
                <Tooltip />
                <Bar dataKey="accuracy" name="Accuracy (%)" fill="#8B7CF6" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white border border-[#E6E4F2] rounded-2xl p-6">
          <h3 className="font-display font-semibold text-sm text-[#29263A] mb-1">
            Training vs Validation Epoch Curves
          </h3>
          <p className="text-xs text-[#77748A] mb-4">
            Loss and validation convergence for iterative models (SVM / Sequential LSTM-RNN)
          </p>
          {m.epochHistory.length === 0 ? (
            <div className="h-64 flex items-center justify-center text-xs text-[#77748A] bg-[#FAFAFF] rounded-xl border border-dashed border-[#E4E1F4] px-6 text-center">
              Tree and distance-based learners ({m.algorithm}) build without gradient epochs. Train Soft-Voting Ensemble, RBF-SVM, or Sequential LSTM/RNN to inspect epoch convergence curves.
            </div>
          ) : (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={m.epochHistory}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#F1F0FA" />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: '#77748A' }} />
                  <YAxis tick={{ fontSize: 11, fill: '#77748A' }} />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="trainLoss" name="Train Loss" stroke="#8B7CF6" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="valLoss" name="Val Loss" stroke="#E8B8D8" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="valAcc" name="Val Acc" stroke="#65B89A" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {m.featureImportance && m.featureImportance.length > 0 && (
        <div className="bg-white border border-[#E6E4F2] rounded-2xl p-6 space-y-3">
          <div>
            <h3 className="font-display font-semibold text-sm text-[#29263A]">
              Gini Impurity Feature Importance by Signal Group
            </h3>
            <p className="text-xs text-[#77748A]">
              Measured directly from decision-tree impurity reductions across the trained model
            </p>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            {m.featureImportance.map((fg) => (
              <div key={fg.group} className="p-3.5 rounded-xl bg-[#FAFAFF] border border-[#E4E1F4] space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-[#29263A]">{fg.group}</span>
                  <span className="font-mono tabular-nums font-semibold text-[#8B7CF6]">
                    {(fg.importance * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="h-2 rounded-full bg-[#F1F0FA] overflow-hidden">
                  <div
                    className="h-full rounded-full bg-[#8B7CF6]"
                    style={{ width: `${Math.min(100, fg.importance * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Per-Class Precision & Recall + Confusion Matrix */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-6 bg-white border border-[#E6E4F2] rounded-2xl p-6">
          <h3 className="font-display font-semibold text-sm text-[#29263A] mb-1">
            Per-Class Precision & Recall (Held-Out Test Split)
          </h3>
          <p className="text-xs text-[#77748A] mb-4">Measured strictly on unseen test split samples</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={perClassChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#F1F0FA" />
                <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#77748A' }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#77748A' }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="precision" name="Precision %" fill="#8B7CF6" radius={[4, 4, 0, 0]} />
                <Bar dataKey="recall" name="Recall %" fill="#65B89A" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-6 bg-white border border-[#E6E4F2] rounded-2xl p-6 overflow-x-auto">
          <h3 className="font-display font-semibold text-sm text-[#29263A] mb-1">
            Confusion Matrix (Held-Out Test Split)
          </h3>
          <p className="text-xs text-[#77748A] mb-4">Rows = Actual Class · Columns = Predicted Class</p>

          <table className="w-full text-xs border-collapse font-mono tabular-nums">
            <thead>
              <tr>
                <th className="p-2 text-left text-[#77748A] border-b border-[#E6E4F2]">Actual \ Pred</th>
                {m.classes.map((c) => (
                  <th key={c} className="p-2 text-center text-[#29263A] border-b border-[#E6E4F2] truncate max-w-[80px]">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {m.confusionMatrix.map((row, rIdx) => (
                <tr key={m.classes[rIdx] || rIdx}>
                  <td className="p-2 font-medium text-[#29263A] border-b border-[#F1F0FA]">
                    {m.classes[rIdx]}
                  </td>
                  {row.map((val, cIdx) => {
                    const intensity = val / maxCmVal;
                    const bg =
                      rIdx === cIdx && val > 0
                        ? `rgba(101, 184, 154, ${0.15 + intensity * 0.45})`
                        : val > 0
                        ? `rgba(232, 184, 216, ${0.2 + intensity * 0.5})`
                        : 'transparent';
                    return (
                      <td
                        key={cIdx}
                        style={{ backgroundColor: bg }}
                        className="p-2 text-center border-b border-[#F1F0FA] text-[#29263A]"
                      >
                        {val}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Model Version Comparison Table */}
      <div className="bg-white border border-[#E6E4F2] rounded-2xl p-6 overflow-x-auto">
        <h3 className="font-display font-semibold text-sm text-[#29263A] mb-3">
          Model Version Comparison
        </h3>
        <table className="w-full text-xs text-left">
          <thead>
            <tr className="border-b border-[#E6E4F2] text-[#77748A]">
              <th className="py-2.5 pr-4">Version</th>
              <th className="py-2.5 pr-4">Algorithm</th>
              <th className="py-2.5 pr-4 text-right">Train Acc</th>
              <th className="py-2.5 pr-4 text-right">Val Acc</th>
              <th className="py-2.5 pr-4 text-right">Test Acc</th>
              <th className="py-2.5 pr-4 text-right">F1-Score</th>
              <th className="py-2.5 text-right">Latency</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#F1F0FA] font-mono tabular-nums">
            {data.models.map((ver) => (
              <tr key={ver.id}>
                <td className="py-2.5 pr-4 font-medium text-[#29263A]">
                  {ver.version} {ver.isActive ? ' (Active)' : ''}
                </td>
                <td className="py-2.5 pr-4 text-[#77748A] font-sans">{ver.algorithm}</td>
                <td className="py-2.5 pr-4 text-right">{(ver.trainAccuracy * 100).toFixed(1)}%</td>
                <td className="py-2.5 pr-4 text-right">{(ver.valAccuracy * 100).toFixed(1)}%</td>
                <td className="py-2.5 pr-4 text-right font-semibold text-[#29263A]">
                  {(ver.testAccuracy * 100).toFixed(1)}%
                </td>
                <td className="py-2.5 pr-4 text-right">{(ver.f1Score * 100).toFixed(1)}%</td>
                <td className="py-2.5 text-right text-[#77748A]">{ver.inferenceLatencyMs} ms</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
