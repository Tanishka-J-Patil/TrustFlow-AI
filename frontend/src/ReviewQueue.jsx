import React, { useEffect, useState } from 'react';
import { ShieldAlert, Check, X, Clock, RefreshCw, Search, Info, Sparkles } from 'lucide-react';
import api from './api';

const ReviewQueue = () => {
  const [cases, setCases] = useState([]);
  const [search, setSearch] = useState('');
  const [loading, setLoading] = useState(true);
  const [explainingId, setExplainingId] = useState(null);
  const [error, setError] = useState(null);
  const [actionError, setActionError] = useState(null);

  const fetchCases = () => {
    setLoading(true);
    setError(null);
    api
      .get('/review-queue')
      .then((res) => {
        setCases(res.data);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.response?.data?.detail || 'Failed to load queue data.');
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchCases();
  }, []);

  const handleDecision = async (caseId, decision) => {
    setActionError(null);
    try {
      await api.post('/human-decision', { case_id: caseId, human_decision: decision });
      setCases((prev) => prev.filter((c) => c.case_id !== caseId));
    } catch (err) {
      setActionError(err.response?.data?.detail || 'Failed to submit human decision.');
    }
  };

  const handleGenerateExplanation = async (caseId) => {
    setActionError(null);
    setExplainingId(caseId);
    try {
      const res = await api.post(`/case/${caseId}/explain`);
      setCases((prev) => prev.map((c) => (c.case_id === caseId ? res.data : c)));
    } catch (err) {
      setActionError(err.response?.data?.detail || 'Failed to generate explanation.');
    } finally {
      setExplainingId(null);
    }
  };

  const getTimeWaiting = (createdAt) => {
    const minutes = Math.max(0, Math.floor((new Date() - new Date(createdAt)) / 60000));
    return `${minutes}m ago`;
  };

  const filtered = cases.filter((c) => {
    if (!search.trim()) return true;
    const q = search.toLowerCase();
    return (
      c.case_id?.toLowerCase().includes(q) ||
      c.dataset?.toLowerCase().includes(q) ||
      JSON.stringify(c.input_data || {}).toLowerCase().includes(q)
    );
  });

  return (
    <div className="p-6 md:p-8 max-w-7xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-brand-primary">Human Review Queue</h1>
          <p className="text-slate-500 mt-1">
            Uncertain cases routed between thresholds for analyst verification.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-3" />
            <input
              type="text"
              placeholder="Filter case ID or feature..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="pl-9 pr-3 py-2 bg-white border border-brand-primary/20 rounded-lg text-sm focus:outline-none focus:ring-2 focus:ring-brand-primary/30"
            />
          </div>
          <button type="button" onClick={fetchCases} className="btn-secondary inline-flex items-center gap-2">
            <RefreshCw className="w-4 h-4" />
            Refresh
          </button>
        </div>
      </div>

      {actionError && (
        <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-red-800 text-sm">
          {actionError}
        </div>
      )}

      {loading ? (
        <div className="card text-center py-10 text-brand-primary font-medium">Loading review queue...</div>
      ) : error ? (
        <div className="card border-red-200 bg-red-50 text-center py-8 space-y-3">
          <div className="text-red-800 font-semibold">{error}</div>
          <button type="button" onClick={fetchCases} className="btn-secondary">
            Retry
          </button>
        </div>
      ) : filtered.length === 0 ? (
        <div className="card-highlighted text-center py-12 text-slate-600">
          <ShieldAlert className="w-12 h-12 mx-auto mb-3 text-brand-primary/50" />
          <h2 className="text-xl font-bold text-brand-primary mb-1">
            {cases.length === 0 ? 'Queue is empty' : 'No matching cases'}
          </h2>
          <p className="text-sm">
            {cases.length === 0
              ? 'No cases currently require human classification.'
              : 'Try clearing your search filter.'}
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          {filtered.map((c) => {
            const unavail =
              c.explanation_status === 'unavailable' ||
              !c.explanation ||
              c.explanation.startsWith('Explanation unavailable');
            return (
              <div key={c.case_id} className="card hover:border-brand-primary/30 transition-colors">
                <div className="flex flex-col lg:flex-row justify-between gap-6">
                  <div className="flex-1 space-y-4">
                    <div className="flex flex-wrap items-center gap-3 border-b border-slate-200 pb-3">
                      <span className="text-lg font-bold text-brand-primary font-mono">{c.case_id}</span>
                      <span className="badge-review">HUMAN_REVIEW</span>
                      <span className="px-2.5 py-0.5 rounded bg-brand-secondary text-brand-primary text-xs font-mono font-semibold">
                        Prob: {(c.attack_probability * 100).toFixed(1)}%
                      </span>
                      <span className="flex items-center gap-1 text-xs text-slate-500 ml-auto">
                        <Clock className="w-3.5 h-3.5" /> {getTimeWaiting(c.created_at)}
                      </span>
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2.5">
                      {c.input_data &&
                        Object.entries(c.input_data).map(([k, v]) => (
                          <div key={k} className="bg-brand-secondary/35 border border-brand-primary/10 px-2.5 py-2 rounded-lg">
                            <div className="text-[10px] text-brand-primary/70 uppercase font-bold truncate" title={k}>
                              {k.replace(/_/g, ' ')}
                            </div>
                            <div className="text-xs font-mono text-slate-800 mt-0.5">{String(v)}</div>
                          </div>
                        ))}
                    </div>

                    <div className="bg-brand-surface p-3.5 rounded-lg border border-slate-200 space-y-2">
                      <div className="flex items-center justify-between gap-2 flex-wrap">
                        <div className="flex items-center gap-2">
                          <h3 className="text-xs font-bold text-brand-primary uppercase tracking-wider">
                            AI Explanation
                          </h3>
                          {c.explanation_grounded === true && (
                            <span className="badge-clear text-[10px] py-0.5 px-2">Grounded</span>
                          )}
                          {c.explanation_grounded === false && (
                            <span className="badge-escalate text-[10px] py-0.5 px-2">Grounding Flagged</span>
                          )}
                        </div>
                        {unavail && (
                          <button
                            type="button"
                            onClick={() => handleGenerateExplanation(c.case_id)}
                            disabled={explainingId === c.case_id}
                            className="btn-secondary px-2.5 py-1 text-xs inline-flex items-center gap-1"
                          >
                            <Sparkles className="w-3.5 h-3.5" />
                            {explainingId === c.case_id ? 'Generating...' : 'Generate Explanation'}
                          </button>
                        )}
                      </div>
                      {c.explanation_grounded === false && (
                        <p className="text-xs text-red-800 bg-red-50 border border-red-200 rounded px-2.5 py-1.5">
                          Warning: grounding check flagged unverified case IDs, scores, or labels in this explanation.
                        </p>
                      )}
                      {unavail ? (
                        <p className="text-xs text-amber-800 flex items-center gap-1.5">
                          <Info className="w-4 h-4 shrink-0" />
                          {c.explanation_status === 'not_generated'
                            ? 'Explanation not generated yet (from CSV batch) — click Generate Explanation or classify using features above.'
                            : 'Explanation unavailable — classify using event features above.'}
                        </p>
                      ) : (
                        <p className="text-sm text-slate-700 leading-relaxed">{c.explanation}</p>
                      )}
                    </div>

                    {c.similar_cases && c.similar_cases.length > 0 && (
                      <div className="flex flex-wrap gap-2">
                        {c.similar_cases.map((sim, i) => (
                          <div
                            key={i}
                            className="bg-brand-secondary/50 px-2.5 py-1 rounded-md text-xs border border-brand-primary/15 flex items-center gap-2"
                          >
                            <span className="font-mono text-brand-primary font-semibold">{sim.case_id}</span>
                            <span className={sim.human_decision === 'Attack' ? 'text-red-700 font-bold' : 'text-emerald-700 font-bold'}>
                              {sim.human_decision}
                            </span>
                            <span className="text-slate-500 font-mono">
                              {(sim.similarity * 100).toFixed(0)}%
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="flex flex-row lg:flex-col justify-center gap-3 lg:min-w-[190px]">
                    <button
                      type="button"
                      onClick={() => handleDecision(c.case_id, 'Attack')}
                      className="flex-1 bg-red-600 hover:bg-red-700 text-white px-4 py-2.5 rounded-lg font-medium inline-flex items-center justify-center gap-2 transition-colors"
                    >
                      <Check className="w-4 h-4" /> Confirm Attack
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDecision(c.case_id, 'Normal')}
                      className="flex-1 btn-secondary inline-flex items-center justify-center gap-2"
                    >
                      <X className="w-4 h-4" /> Mark Normal
                    </button>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};

export default ReviewQueue;
