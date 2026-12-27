import React, { useEffect, useState } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';
import { BarChart3, RefreshCw } from 'lucide-react';
import api from './api';

const CHART_COLORS = ['#2C2A4A', '#059669', '#D97706', '#DC2626', '#6366F1', '#0891B2'];

const ModelEvaluation = () => {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const loadArtifacts = () => {
    setLoading(true);
    setError(null);
    api
      .get('/evaluation-artifacts')
      .then((res) => {
        setData(res.data);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.response?.data?.detail || 'Failed to load evaluation artifacts.');
        setLoading(false);
      });
  };

  useEffect(() => {
    loadArtifacts();
  }, []);

  if (loading) {
    return (
      <div className="p-8 text-center text-brand-primary font-medium">
        Loading saved experiment artifacts...
      </div>
    );
  }

  if (error) {
    return (
      <div className="p-8 max-w-xl mx-auto">
        <div className="card border-red-200 bg-red-50 text-red-800 text-center space-y-3">
          <p className="font-semibold">{error}</p>
          <button type="button" onClick={loadArtifacts} className="btn-secondary">
            Retry
          </button>
        </div>
      </div>
    );
  }

  const exp = data?.experiments;
  const cal = data?.calibration;
  const routing = data?.routing;
  const rag = data?.rag;
  const ds = data?.dataset_summary;

  if (!exp && !cal && !routing) {
    return (
      <div className="p-8 max-w-2xl mx-auto">
        <div className="card-highlighted text-center space-y-2">
          <h2 className="text-xl font-bold text-brand-primary">No Experiment Artifacts Found</h2>
          <p className="text-sm text-slate-600">
            Run <code className="font-mono">scripts/run_experiments.py</code> and{' '}
            <code className="font-mono">scripts/evaluate_rag.py</code> to generate saved metrics.
          </p>
        </div>
      </div>
    );
  }

  // Build PR Curve chart data across balanced models (lr_balanced, rf_balanced, xgb_unbalanced)
  const prModels = (exp?.models_reduced || []).filter((m) =>
    ['lr_balanced', 'rf_balanced', 'xgb_unbalanced'].includes(m.key)
  );
  const prGrid = Array.from({ length: 21 }, (_, idx) => {
    const rTarget = Number((idx * 0.05).toFixed(2));
    const point = { recall: rTarget };
    prModels.forEach((m) => {
      const curve = m.test_pr_curve || [];
      let closest = null;
      let minDiff = Infinity;
      curve.forEach((pt) => {
        const diff = Math.abs(pt.recall - rTarget);
        if (diff < minDiff) {
          minDiff = diff;
          closest = pt.precision;
        }
      });
      if (closest !== null) point[m.key] = Number(closest.toFixed(4));
    });
    return point;
  });

  // Build Reliability Diagram data on Test bins
  const calMethods = cal?.methods || [];
  const reliabilityData = Array.from({ length: 10 }, (_, idx) => {
    const binCenter = Number(((idx + 0.5) / 10).toFixed(2));
    const row = { bin: binCenter, ideal: binCenter };
    calMethods.forEach((m) => {
      const b = (m.test_reliability_bins || [])[idx];
      if (b && b.fraction_positives !== null) {
        row[m.method] = Number(b.fraction_positives.toFixed(4));
      }
    });
    return row;
  });

  // Build Automation vs Error Trade-Off frontier
  const tradeOffData = (routing?.validation_pareto_frontier || []).map((p) => ({
    automation_pct: Number((p.automation_rate * 100).toFixed(1)),
    error_pct: Number((p.automated_error_rate * 100).toFixed(2)),
    thresholds: `${p.low_threshold}/${p.high_threshold}`,
  }));

  return (
    <div className="p-6 md:p-8 max-w-7xl mx-auto space-y-8">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-brand-primary flex items-center gap-3">
            <BarChart3 className="w-7 h-7" />
            Model Evaluation &amp; Experiments
          </h1>
          <p className="text-slate-500 mt-1">
            All numbers below are loaded directly from saved experiment artifacts (never hardcoded).
          </p>
        </div>
        <button type="button" onClick={loadArtifacts} className="btn-secondary inline-flex items-center gap-2 self-start">
          <RefreshCw className="w-4 h-4" /> Refresh Artifacts
        </button>
      </div>

      {/* Dataset Summary Strip */}
      {ds && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
          <div className="card-highlighted p-4">
            <div className="text-xs font-bold uppercase text-brand-primary/70">UNSW-NB15 Raw</div>
            <div className="text-2xl font-bold text-brand-primary mt-1">{ds.raw_combined_rows.toLocaleString()}</div>
          </div>
          <div className="card-highlighted p-4">
            <div className="text-xs font-bold uppercase text-brand-primary/70">Deduplicated</div>
            <div className="text-2xl font-bold text-brand-primary mt-1">{ds.deduplicated_rows.toLocaleString()}</div>
          </div>
          <div className="card-highlighted p-4">
            <div className="text-xs font-bold uppercase text-brand-primary/70">Subsampled Splits</div>
            <div className="text-xl font-bold text-brand-primary mt-1 font-mono">
              {ds.splits.train.rows}/{ds.splits.val.rows}/{ds.splits.test.rows}
            </div>
          </div>
          <div className="card-highlighted p-4">
            <div className="text-xs font-bold uppercase text-brand-primary/70">Best Reduced Model</div>
            <div className="text-base font-bold text-brand-primary mt-1">{exp?.best_reduced_model_name}</div>
          </div>
        </div>
      )}

      {/* Model Comparison Table */}
      {exp?.models_reduced && (
        <div className="card p-0 overflow-hidden">
          <div className="p-5 border-b border-slate-200">
            <h2 className="text-lg font-bold text-brand-primary">
              Test Set Model Comparison (UNSW-NB15 Reduced 12 Features)
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="bg-brand-secondary text-brand-primary uppercase text-xs tracking-wider">
                  <th className="p-3.5">Model</th>
                  <th className="p-3.5">Balanced</th>
                  <th className="p-3.5">Accuracy</th>
                  <th className="p-3.5">Precision</th>
                  <th className="p-3.5">Recall</th>
                  <th className="p-3.5">F1</th>
                  <th className="p-3.5">ROC-AUC</th>
                  <th className="p-3.5">PR-AUC</th>
                </tr>
              </thead>
              <tbody>
                {exp.models_reduced.map((m) => {
                  const tm = m.test_metrics;
                  const isWinner = m.key === exp.best_reduced_model_key;
                  return (
                    <tr
                      key={m.key}
                      className={`border-t border-slate-100 ${isWinner ? 'bg-brand-secondary/35 font-semibold' : ''}`}
                    >
                      <td className="p-3.5 text-brand-primary">
                        {m.model_family} {isWinner && <span className="badge-clear ml-1">Selected</span>}
                      </td>
                      <td className="p-3.5">{m.balanced ? 'Yes' : 'No'}</td>
                      <td className="p-3.5 font-mono">{tm.accuracy.toFixed(4)}</td>
                      <td className="p-3.5 font-mono">{tm.precision.toFixed(4)}</td>
                      <td className="p-3.5 font-mono">{tm.recall.toFixed(4)}</td>
                      <td className="p-3.5 font-mono">{tm.f1.toFixed(4)}</td>
                      <td className="p-3.5 font-mono">{tm.roc_auc.toFixed(4)}</td>
                      <td className="p-3.5 font-mono">{tm.pr_auc.toFixed(4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Charts Grid: PR Curve & Reliability Diagram */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="card">
          <h2 className="text-lg font-bold text-brand-primary mb-4">Test Precision-Recall Curve</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={prGrid} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="recall" label={{ value: 'Recall', position: 'insideBottom', offset: -5 }} />
                <YAxis domain={[0, 1]} label={{ value: 'Precision', angle: -90, position: 'insideLeft' }} />
                <Tooltip />
                <Legend />
                {prModels.map((m, i) => (
                  <Line
                    key={m.key}
                    type="monotone"
                    dataKey={m.key}
                    stroke={CHART_COLORS[i % CHART_COLORS.length]}
                    strokeWidth={2}
                    dot={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <h2 className="text-lg font-bold text-brand-primary mb-1">
            Test Reliability Diagram (Chosen: {cal?.chosen_method})
          </h2>
          <p className="text-xs text-slate-500 mb-4">
            {calMethods.map((m) => `${m.method}: Brier=${m.test_brier_score.toFixed(4)}, ECE=${m.test_ece.toFixed(4)}`).join(' | ')}
          </p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={reliabilityData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="bin" />
                <YAxis domain={[0, 1]} />
                <Tooltip />
                <Legend />
                <Line type="linear" dataKey="ideal" stroke="#94a3b8" strokeDasharray="5 5" dot={false} name="Perfectly Calibrated" />
                {calMethods.map((m, i) => (
                  <Line
                    key={m.method}
                    type="monotone"
                    dataKey={m.method}
                    stroke={CHART_COLORS[i % CHART_COLORS.length]}
                    strokeWidth={2}
                    connectNulls
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Automation vs Error Trade-Off & Feature Ablation */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {routing && (
          <div className="card">
            <h2 className="text-lg font-bold text-brand-primary mb-1">
              Automation vs. Error Trade-Off (Validation Pareto)
            </h2>
            <p className="text-xs text-slate-500 mb-4">
              Selected ({routing.selected_low_threshold} / {routing.selected_high_threshold}) → Test Automation:{' '}
              {(routing.test_at_selected.automation_rate * 100).toFixed(1)}%, Auto Error:{' '}
              {(routing.test_at_selected.automated_error_rate * 100).toFixed(2)}%
            </p>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={tradeOffData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="automation_pct" unit="%" />
                  <YAxis unit="%" />
                  <Tooltip />
                  <Line
                    type="monotone"
                    dataKey="error_pct"
                    name="Automated Error (%)"
                    stroke="#2C2A4A"
                    strokeWidth={2.5}
                    dot={{ r: 3 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {exp?.feature_ablation && (
          <div className="card p-0 overflow-hidden">
            <div className="p-5 border-b border-slate-200">
              <h2 className="text-lg font-bold text-brand-primary">Feature Ablation (Test Set)</h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-sm">
                <thead>
                  <tr className="bg-brand-secondary text-brand-primary uppercase text-xs">
                    <th className="p-3.5">Configuration</th>
                    <th className="p-3.5">Features</th>
                    <th className="p-3.5">F1</th>
                    <th className="p-3.5">PR-AUC</th>
                  </tr>
                </thead>
                <tbody>
                  {exp.feature_ablation.map((a, idx) => (
                    <tr key={idx} className="border-t border-slate-100">
                      <td className="p-3.5 text-slate-800">{a.ablation}</td>
                      <td className="p-3.5 font-mono">{a.num_raw_features}</td>
                      <td className="p-3.5 font-mono font-semibold text-brand-primary">
                        {a.test_metrics.f1.toFixed(4)}
                      </td>
                      <td className="p-3.5 font-mono">{a.test_metrics.pr_auc.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* RAG Evaluation Table */}
      {rag?.results && (
        <div className="card p-0 overflow-hidden">
          <div className="p-5 border-b border-slate-200">
            <h2 className="text-lg font-bold text-brand-primary">
              RAG Grounding &amp; Retrieval Evaluation ({rag.embedding_model})
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="bg-brand-secondary text-brand-primary uppercase text-xs">
                  <th className="p-3.5">Config</th>
                  <th className="p-3.5">Top-k</th>
                  <th className="p-3.5">Precision@k</th>
                  <th className="p-3.5">Mean Similarity</th>
                  <th className="p-3.5">LLM Available</th>
                  <th className="p-3.5">Grounding Pass Rate</th>
                </tr>
              </thead>
              <tbody>
                {rag.results.map((r) => (
                  <tr key={r.config} className="border-t border-slate-100">
                    <td className="p-3.5 font-mono font-semibold text-brand-primary">{r.config}</td>
                    <td className="p-3.5 font-mono">{r.top_k}</td>
                    <td className="p-3.5 font-mono">
                      {r.precision_at_k !== null ? r.precision_at_k.toFixed(4) : '—'}
                    </td>
                    <td className="p-3.5 font-mono">
                      {r.mean_similarity !== null ? r.mean_similarity.toFixed(4) : '—'}
                    </td>
                    <td className="p-3.5 font-mono">{(r.llm_available_rate * 100).toFixed(0)}%</td>
                    <td className="p-3.5 font-mono font-bold text-emerald-700">
                      {r.grounding_pass_rate !== null
                        ? `${(r.grounding_pass_rate * 100).toFixed(0)}%${
                            r.available_llm_queries !== undefined
                              ? ` (${r.grounding_passed_count}/${r.available_llm_queries})`
                              : ''
                          }`
                        : 'N/A'}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};

export default ModelEvaluation;
