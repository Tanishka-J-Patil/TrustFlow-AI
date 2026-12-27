import React, { useEffect, useState, useCallback } from 'react';
import { Sliders, Save, RotateCcw, AlertTriangle } from 'lucide-react';
import api from './api';

const DEFAULTS = {
  unsw_nb15: { low: 0.2, high: 0.75, label: 'UNSW Recommended (0.20 / 0.75)' },
  demo: { low: 0.0, high: 1.0, label: 'Demo Safe Fallback (0.00 / 1.00 — 100% Review)' },
};

const Settings = () => {
  const [dataset, setDataset] = useState('unsw_nb15');
  const [lowThreshold, setLowThreshold] = useState(0.2);
  const [highThreshold, setHighThreshold] = useState(0.75);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);
  const [successMsg, setSuccessMsg] = useState(null);

  const loadSettings = useCallback((targetDataset) => {
    setLoading(true);
    setError(null);
    setSuccessMsg(null);
    api
      .get('/settings', { params: { dataset: targetDataset } })
      .then((res) => {
        setLowThreshold(Number(res.data.low_threshold));
        setHighThreshold(Number(res.data.high_threshold));
        setLoading(false);
      })
      .catch((err) => {
        setError(err.response?.data?.detail || 'Failed to load routing settings.');
        setLoading(false);
      });
  }, []);

  useEffect(() => {
    loadSettings(dataset);
  }, [dataset, loadSettings]);

  const handleSave = async (e) => {
    e.preventDefault();
    setError(null);
    setSuccessMsg(null);

    const low = Number(lowThreshold);
    const high = Number(highThreshold);
    if (Number.isNaN(low) || Number.isNaN(high) || low < 0 || high > 1 || low >= high) {
      setError('Thresholds must satisfy 0 <= low_threshold < high_threshold <= 1.');
      return;
    }

    setSaving(true);
    try {
      await api.put('/settings', {
        dataset,
        low_threshold: low,
        high_threshold: high,
      });
      setSuccessMsg(`Confidence routing thresholds saved for ${dataset}.`);
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to update settings.');
    } finally {
      setSaving(false);
    }
  };

  if (loading) {
    return (
      <div className="p-8 text-center text-brand-primary font-medium">
        Loading threshold settings...
      </div>
    );
  }

  const lowPct = Math.max(0, Math.min(100, Number(lowThreshold) * 100));
  const highPct = Math.max(lowPct, Math.min(100, Number(highThreshold) * 100));
  const allHumanReview = Number(lowThreshold) === 0 && Number(highThreshold) === 1;

  return (
    <div className="p-6 md:p-8 max-w-3xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-brand-primary flex items-center gap-3">
            <Sliders className="w-7 h-7" />
            Routing Threshold Settings
          </h1>
          <p className="text-slate-500 mt-1">
            Configure per-dataset calibrated probability cutoffs for automated vs. human triage.
          </p>
        </div>

        <div className="flex gap-2 self-start">
          <button
            type="button"
            onClick={() => setDataset('unsw_nb15')}
            className={`px-3 py-2 rounded-lg text-xs font-semibold border transition-colors ${
              dataset === 'unsw_nb15'
                ? 'bg-brand-primary text-white border-brand-primary'
                : 'bg-white text-brand-primary border-brand-primary/20 hover:bg-brand-secondary/60'
            }`}
          >
            UNSW-NB15
          </button>
          <button
            type="button"
            onClick={() => setDataset('demo')}
            className={`px-3 py-2 rounded-lg text-xs font-semibold border transition-colors ${
              dataset === 'demo'
                ? 'bg-brand-primary text-white border-brand-primary'
                : 'bg-white text-brand-primary border-brand-primary/20 hover:bg-brand-secondary/60'
            }`}
          >
            Demo
          </button>
        </div>
      </div>

      <div className="card space-y-6">
        {error && (
          <div className="p-3 rounded-lg bg-red-50 border border-red-200 text-red-800 text-sm">
            {error}
          </div>
        )}
        {successMsg && (
          <div className="p-3 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-800 text-sm">
            {successMsg}
          </div>
        )}
        {allHumanReview && (
          <div className="p-3 rounded-lg bg-amber-50 border border-amber-200 text-amber-900 text-sm flex items-start gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>
              All events for <strong>{dataset}</strong> route to <strong>HUMAN_REVIEW</strong>{' '}
              because no threshold pair met the automated error target.
            </span>
          </div>
        )}

        {/* Visual Zone Preview */}
        <div className="card-highlighted space-y-3">
          <p className="text-xs font-bold uppercase tracking-wider text-brand-primary">
            Live Probability Zone Preview ({dataset})
          </p>
          <div className="w-full h-6 rounded-full overflow-hidden flex border border-brand-primary/15">
            <div
              className="bg-emerald-500/80 h-full transition-all"
              style={{ width: `${lowPct}%` }}
              title="AUTO_CLEAR"
            />
            <div
              className="bg-amber-400/80 h-full transition-all"
              style={{ width: `${Math.max(0, highPct - lowPct)}%` }}
              title="HUMAN_REVIEW"
            />
            <div
              className="bg-red-500/80 h-full transition-all"
              style={{ width: `${Math.max(0, 100 - highPct)}%` }}
              title="AUTO_ESCALATE"
            />
          </div>
          <div className="flex flex-wrap justify-between gap-2 text-xs font-mono text-slate-700">
            <span className="badge-clear">AUTO_CLEAR &lt; {lowPct.toFixed(0)}%</span>
            <span className="badge-review">
              HUMAN_REVIEW {lowPct.toFixed(0)}% – {highPct.toFixed(0)}%
            </span>
            <span className="badge-escalate">AUTO_ESCALATE &gt; {highPct.toFixed(0)}%</span>
          </div>
        </div>

        <form onSubmit={handleSave} className="space-y-5">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">
            <div>
              <label className="block text-sm font-semibold text-brand-primary mb-1.5">
                Low Threshold (AUTO_CLEAR ceiling)
              </label>
              <input
                type="number"
                step="0.01"
                min="0"
                max="0.99"
                value={lowThreshold}
                onChange={(e) => setLowThreshold(e.target.value)}
                className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2.5 font-mono text-slate-800 focus:outline-none focus:ring-2 focus:ring-brand-primary/30 focus:border-brand-primary"
              />
            </div>

            <div>
              <label className="block text-sm font-semibold text-brand-primary mb-1.5">
                High Threshold (AUTO_ESCALATE floor)
              </label>
              <input
                type="number"
                step="0.01"
                min="0.01"
                max="1"
                value={highThreshold}
                onChange={(e) => setHighThreshold(e.target.value)}
                className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2.5 font-mono text-slate-800 focus:outline-none focus:ring-2 focus:ring-brand-primary/30 focus:border-brand-primary"
              />
            </div>
          </div>

          <div className="flex flex-wrap gap-3 pt-2">
            <button
              type="submit"
              disabled={saving}
              className="btn-primary inline-flex items-center gap-2"
            >
              <Save className="w-4 h-4" />
              {saving ? 'Saving...' : 'Save Thresholds'}
            </button>
            <button
              type="button"
              onClick={() => {
                setLowThreshold(DEFAULTS[dataset].low);
                setHighThreshold(DEFAULTS[dataset].high);
                setError(null);
                setSuccessMsg(null);
              }}
              className="btn-secondary inline-flex items-center gap-2"
            >
              <RotateCcw className="w-4 h-4" />
              Reset to {DEFAULTS[dataset].label}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};

export default Settings;
