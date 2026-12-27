import React, { useEffect, useState, useCallback } from 'react';
import { Sliders, Save, RotateCcw, AlertTriangle } from 'lucide-react';
import api from './api';

const Settings = ({ user }) => {
  const isAdmin = user?.role === 'admin';
  const [lowThreshold, setLowThreshold] = useState('');
  const [highThreshold, setHighThreshold] = useState('');
  const [recommendedLow, setRecommendedLow] = useState(null);
  const [recommendedHigh, setRecommendedHigh] = useState(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState(null);
  const [successMsg, setSuccessMsg] = useState(null);

  const loadSettings = useCallback(() => {
    setLoading(true);
    setError(null);
    setSuccessMsg(null);
    api
      .get('/settings')
      .then((res) => {
        setLowThreshold(String(res.data.low_threshold));
        setHighThreshold(String(res.data.high_threshold));
        setRecommendedLow(Number(res.data.recommended_low_threshold));
        setRecommendedHigh(Number(res.data.recommended_high_threshold));
        setLoading(false);
      })
      .catch((err) => {
        setError(err.response?.data?.detail || 'Failed to load routing settings.');
        setLoading(false);
      });
  }, []);

  useEffect(() => {
    loadSettings();
  }, [loadSettings]);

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
        low_threshold: low,
        high_threshold: high,
      });
      setSuccessMsg('Confidence routing thresholds saved.');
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

  const lowNum = Number(lowThreshold) || 0;
  const highNum = Number(highThreshold) || 0;
  const lowPct = Math.max(0, Math.min(100, lowNum * 100));
  const highPct = Math.max(lowPct, Math.min(100, highNum * 100));
  const allHumanReview = lowNum === 0 && highNum === 1;

  return (
    <div className="p-6 md:p-8 max-w-3xl mx-auto space-y-6">
      <div>
        <h1 className="text-3xl font-bold text-brand-primary flex items-center gap-3">
          <Sliders className="w-7 h-7" />
          Routing Threshold Settings
        </h1>
        <p className="text-slate-500 mt-1">
          Configure calibrated UNSW-NB15 attack probability cutoffs for automated vs. human triage.
        </p>
      </div>

      <div className="card space-y-6">
        {user && !isAdmin && (
          <div className="p-3 rounded-lg bg-brand-secondary/50 border border-brand-primary/20 text-brand-primary text-sm">
            Signed in as <strong>{user.username}</strong> (role: <code>analyst</code>). Only{' '}
            <strong>admin</strong> users can modify routing thresholds.
          </div>
        )}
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
              All events currently route to <strong>HUMAN_REVIEW</strong> (thresholds set to 0.00 / 1.00).
            </span>
          </div>
        )}

        <div className="card-highlighted space-y-3">
          <p className="text-xs font-bold uppercase tracking-wider text-brand-primary">
            Live Probability Zone Preview (UNSW-NB15)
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
                disabled={!isAdmin}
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
                disabled={!isAdmin}
                onChange={(e) => setHighThreshold(e.target.value)}
                className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2.5 font-mono text-slate-800 focus:outline-none focus:ring-2 focus:ring-brand-primary/30 focus:border-brand-primary"
              />
            </div>
          </div>

          <div className="flex flex-wrap gap-3 pt-2">
            <button
              type="submit"
              disabled={saving || !isAdmin}
              className="btn-primary inline-flex items-center gap-2"
            >
              <Save className="w-4 h-4" />
              {saving ? 'Saving...' : 'Save Thresholds'}
            </button>
            {recommendedLow !== null && recommendedHigh !== null && (
              <button
                type="button"
                disabled={!isAdmin}
                onClick={() => {
                  setLowThreshold(String(recommendedLow));
                  setHighThreshold(String(recommendedHigh));
                  setError(null);
                  setSuccessMsg(null);
                }}
                className="btn-secondary inline-flex items-center gap-2"
              >
                <RotateCcw className="w-4 h-4" />
                Reset to Artifact Recommended ({recommendedLow.toFixed(2)} / {recommendedHigh.toFixed(2)})
              </button>
            )}
          </div>
        </form>
      </div>
    </div>
  );
};

export default Settings;
