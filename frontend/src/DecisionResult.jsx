import React, { useState, useEffect } from 'react';
import { useLocation, useParams, Link } from 'react-router-dom';
import { ShieldCheck, ShieldAlert, AlertTriangle, ArrowLeft, Info, Sparkles } from 'lucide-react';
import api from './api';

const DecisionResult = () => {
  const { id } = useParams();
  const location = useLocation();
  const stateResult = location.state?.result;

  const [fetchedResult, setFetchedResult] = useState(null);
  const [loading, setLoading] = useState(!stateResult);
  const [explaining, setExplaining] = useState(false);
  const [explainError, setExplainError] = useState(null);
  const [error, setError] = useState(null);
  const result = fetchedResult || stateResult;

  useEffect(() => {
    if (stateResult || !id) return;
    let cancelled = false;
    const fetchCase = async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await api.get(`/case/${id}`);
        if (!cancelled) setFetchedResult(res.data);
      } catch (err) {
        if (!cancelled) {
          setError(
            err.response?.status === 404
              ? 'This case could not be found.'
              : 'Failed to load case details. Please try again.'
          );
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    fetchCase();
    return () => {
      cancelled = true;
    };
  }, [id, stateResult]);

  if (loading) {
    return <div className="p-8 text-center text-brand-primary font-medium">Loading case analysis...</div>;
  }

  if (error || !result) {
    return (
      <div className="p-8 max-w-xl mx-auto">
        <div className="card border-red-200 bg-red-50 text-red-800 space-y-3">
          <p className="font-semibold">{error || 'No result data available for this case.'}</p>
          <Link to="/history" className="btn-secondary inline-flex items-center gap-2 text-sm">
            <ArrowLeft className="w-4 h-4" /> Back to Case History
          </Link>
        </div>
      </div>
    );
  }

  const {
    attack_probability,
    raw_probability,
    calibrator_used,
    low_threshold,
    high_threshold,
    routing_decision,
    top_contributing_features,
    similar_cases,
    evidence_relevance,
    explanation,
    explanation_status,
    explanation_grounded,
    grounding_check,
    model_used,
    human_decision,
    reviewed_by,
  } = result;

  const getRoutingBadge = (decision) => {
    if (decision === 'AUTO_CLEAR') {
      return (
        <span className="badge-clear px-4 py-2 text-sm">
          <ShieldCheck className="w-4 h-4" /> AUTO_CLEAR
        </span>
      );
    }
    if (decision === 'AUTO_ESCALATE') {
      return (
        <span className="badge-escalate px-4 py-2 text-sm">
          <ShieldAlert className="w-4 h-4" /> AUTO_ESCALATE
        </span>
      );
    }
    if (decision === 'HUMAN_REVIEW') {
      return (
        <span className="badge-review px-4 py-2 text-sm">
          <AlertTriangle className="w-4 h-4" /> HUMAN_REVIEW
        </span>
      );
    }
    return null;
  };

  const threatPercentage = (attack_probability * 100).toFixed(1);
  const lowPct = Math.max(0, Math.min(100, low_threshold * 100));
  const highPct = Math.max(lowPct, Math.min(100, high_threshold * 100));
  const isExplanationUnavailable =
    explanation_status === 'unavailable' ||
    explanation_status === 'not_generated' ||
    !explanation ||
    explanation.startsWith('Explanation unavailable') ||
    explanation.startsWith('Error:');

  const handleGenerateExplanation = async () => {
    setExplaining(true);
    setExplainError(null);
    try {
      const res = await api.post(`/case/${id}/explain`);
      setFetchedResult(res.data);
    } catch (err) {
      setExplainError(err.response?.data?.detail || 'Failed to generate explanation.');
    } finally {
      setExplaining(false);
    }
  };

  return (
    <div className="p-6 md:p-8 max-w-7xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <Link to="/history" className="text-xs font-semibold text-brand-primary hover:underline inline-flex items-center gap-1 mb-1">
            <ArrowLeft className="w-3.5 h-3.5" /> Case History
          </Link>
          <h1 className="text-3xl font-bold text-brand-primary">Case Analysis Result</h1>
          <p className="text-slate-500 font-mono text-sm mt-1">
            {id}
            {human_decision
              ? ` • Human Decision: ${human_decision}${reviewed_by ? ` (by ${reviewed_by})` : ''}`
              : ''}
          </p>
        </div>
        {getRoutingBadge(routing_decision)}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Probability Meter & Top Features */}
        <div className="card lg:col-span-2 space-y-6 border-t-4 border-t-brand-primary">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
            <h2 className="text-xl font-bold text-brand-primary">
              Prediction Engine ({model_used})
            </h2>
            {calibrator_used && (
              <span className="px-2.5 py-1 rounded-md bg-brand-secondary text-brand-primary text-xs font-semibold">
                Calibration: {calibrator_used}
                {raw_probability !== undefined && ` (raw ${(raw_probability * 100).toFixed(1)}%)`}
              </span>
            )}
          </div>

          <div className="flex flex-col items-center py-4">
            <div className="text-5xl font-bold text-brand-primary">{threatPercentage}%</div>
            <div className="text-slate-500 uppercase tracking-widest text-xs font-semibold mt-1">
              Calibrated Attack Probability
            </div>

            <div className="w-full max-w-lg h-6 bg-slate-200 rounded-full mt-6 relative overflow-hidden flex border border-brand-primary/15">
              <div className="h-full bg-emerald-500/80" style={{ width: `${lowPct}%` }} />
              <div className="h-full bg-amber-400/80" style={{ width: `${highPct - lowPct}%` }} />
              <div className="h-full bg-red-500/80" style={{ width: `${100 - highPct}%` }} />
              <div
                className="absolute top-0 bottom-0 w-1.5 bg-brand-primary z-10"
                style={{ left: `calc(${Math.min(99, Math.max(0, attack_probability * 100))}% - 3px)` }}
              />
            </div>

            <div className="w-full max-w-lg flex justify-between mt-2 text-xs text-slate-600 font-mono">
              <span>0%</span>
              <span className="text-emerald-700 font-semibold">Clear &lt; {lowPct.toFixed(0)}%</span>
              <span className="text-red-700 font-semibold">Escalate &gt; {highPct.toFixed(0)}%</span>
              <span>100%</span>
            </div>
          </div>

          <div>
            <h3 className="text-xs font-bold text-brand-primary uppercase tracking-wider mb-3">
              Top Contributing Features
            </h3>
            {top_contributing_features && top_contributing_features.length > 0 ? (
              <div className="space-y-3">
                {top_contributing_features.map((f, i) => (
                  <div key={i}>
                    <div className="flex justify-between text-sm mb-1">
                      <span className="text-slate-700 font-mono">{f.feature}</span>
                      <span className="text-brand-primary font-semibold">
                        {(f.importance * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="w-full bg-brand-secondary/60 h-2.5 rounded-full overflow-hidden">
                      <div
                        className="bg-brand-primary h-2.5 rounded-full"
                        style={{ width: `${Math.min(100, f.importance * 100)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-sm text-slate-500 italic">Feature importance unavailable for this model.</p>
            )}
          </div>
        </div>

        {/* RAG & LLM Explanation */}
        <div className="card-highlighted space-y-5">
          <h2 className="text-xl font-bold text-brand-primary border-b border-brand-primary/15 pb-3">
            AI Evidence &amp; Explanation
          </h2>

          <div className="bg-white p-4 rounded-xl border border-brand-primary/15 flex flex-col items-center">
            <span className="text-xs text-brand-primary uppercase font-bold tracking-wider">
              Evidence Relevance Score
            </span>
            <div className="text-2xl font-mono text-brand-primary font-bold mt-1">
              {((evidence_relevance || 0) * 100).toFixed(1)}%
            </div>
          </div>

          <div className="bg-white p-4 rounded-xl border border-brand-primary/15 space-y-3">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div className="flex items-center gap-2">
                <span className="text-xs text-brand-primary uppercase font-bold tracking-wider">
                  Generated Reasoning
                </span>
                {explanation_grounded === true && (
                  <span className="badge-clear text-[10px] py-0.5 px-2">Grounded</span>
                )}
                {explanation_grounded === false && (
                  <span className="badge-escalate text-[10px] py-0.5 px-2">Grounding Flagged</span>
                )}
              </div>
              {isExplanationUnavailable && (
                <button
                  type="button"
                  onClick={handleGenerateExplanation}
                  disabled={explaining}
                  className="btn-secondary px-2.5 py-1 text-xs inline-flex items-center gap-1"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  {explaining ? 'Generating...' : 'Generate Explanation'}
                </button>
              )}
            </div>
            {explanation_grounded === false && (
              <div className="p-2.5 rounded-lg bg-red-50 border border-red-200 text-red-900 text-xs space-y-1">
                <p className="font-semibold">
                  Grounding check flagged unverified references in the explanation:
                </p>
                {grounding_check?.ungrounded_case_ids?.length > 0 && (
                  <p>Case IDs: {grounding_check.ungrounded_case_ids.join(', ')}</p>
                )}
                {grounding_check?.ungrounded_scores?.length > 0 && (
                  <p>Similarity scores: {grounding_check.ungrounded_scores.join(', ')}</p>
                )}
                {grounding_check?.ungrounded_labels?.length > 0 && (
                  <p>Labels: {grounding_check.ungrounded_labels.join(', ')}</p>
                )}
              </div>
            )}
            {explainError && (
              <div className="p-2 rounded bg-red-50 border border-red-200 text-red-800 text-xs">
                {explainError}
              </div>
            )}
            {isExplanationUnavailable ? (
              <div className="p-3 rounded-lg bg-amber-50 border border-amber-200 text-amber-900 text-xs flex items-start gap-2">
                <Info className="w-4 h-4 shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold">
                    {explanation_status === 'not_generated'
                      ? 'Explanation not generated yet'
                      : 'Explanation unavailable'}
                  </p>
                  <p className="mt-0.5 text-amber-800">
                    {explanation || 'Click "Generate Explanation" to retrieve similar historical cases and create grounded reasoning.'}
                  </p>
                </div>
              </div>
            ) : (
              <p className="text-slate-700 text-sm leading-relaxed whitespace-pre-line">{explanation}</p>
            )}
          </div>

          <div>
            <span className="text-xs text-brand-primary uppercase font-bold tracking-wider mb-2 block">
              Retrieved Similar Cases ({similar_cases?.length || 0})
            </span>
            {similar_cases && similar_cases.length > 0 ? (
              <div className="space-y-2.5 max-h-72 overflow-y-auto pr-1">
                {similar_cases.map((c, i) => (
                  <div key={i} className="bg-white p-3 rounded-lg text-xs border border-brand-primary/15 space-y-1.5">
                    <div className="flex justify-between items-center">
                      <span className="font-mono text-brand-primary font-bold">{c.case_id}</span>
                      <span className={c.human_decision === 'Attack' ? 'badge-escalate' : 'badge-clear'}>
                        {c.human_decision}
                      </span>
                    </div>
                    <div className="text-slate-500 font-mono">
                      Similarity: {(c.similarity * 100).toFixed(1)}%
                    </div>
                    {c.features && (
                      <div className="text-[11px] text-slate-600 font-mono bg-brand-secondary/35 p-2 rounded">
                        {Object.entries(c.features)
                          .slice(0, 5)
                          .map(([k, v]) => `${k}=${v ?? '—'}`)
                          .join(', ')}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-slate-500 italic">No similar historical cases retrieved.</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default DecisionResult;
