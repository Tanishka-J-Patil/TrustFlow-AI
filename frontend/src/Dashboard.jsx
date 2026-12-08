import React, { useEffect, useState } from 'react';
import {
  BarChart,
  Bar,
  Cell,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import { ShieldCheck, Zap, Users, AlertTriangle, RefreshCw } from 'lucide-react';
import api from './api';

const StatCard = ({ title, value, icon: Icon, badgeText }) => (
  <div className="card border-t-4 border-t-brand-primary flex items-start justify-between gap-4">
    <div>
      <p className="text-slate-500 text-xs font-semibold uppercase tracking-wider">{title}</p>
      <p className="text-3xl font-bold text-brand-primary mt-2">{value}</p>
      {badgeText && <p className="text-xs text-slate-500 mt-1">{badgeText}</p>}
    </div>
    <div className="p-3 rounded-xl bg-brand-secondary text-brand-primary shrink-0">
      <Icon className="w-6 h-6" />
    </div>
  </div>
);

const Dashboard = () => {
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const fetchMetrics = () => {
    setLoading(true);
    setError(null);
    api
      .get('/metrics')
      .then((res) => {
        setMetrics(res.data);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.response?.data?.detail || 'Failed to load metrics data.');
        setLoading(false);
      });
  };

  useEffect(() => {
    fetchMetrics();
  }, []);

  if (loading) {
    return (
      <div className="p-8 flex items-center justify-center min-h-[60vh]">
        <div className="card text-center px-8 py-6 text-brand-primary font-medium">
          Loading operational metrics...
        </div>
      </div>
    );
  }

  if (error || !metrics) {
    return (
      <div className="p-8 flex flex-col items-center justify-center min-h-[60vh] space-y-4">
        <div className="card border-red-200 bg-red-50 text-red-800 text-center max-w-md">
          <p className="font-semibold mb-3">{error || 'No metrics available.'}</p>
          <button type="button" onClick={fetchMetrics} className="btn-secondary">
            Retry
          </button>
        </div>
      </div>
    );
  }

  const chartData = [
    { name: 'AUTO_CLEAR', count: metrics.auto_cleared, color: '#059669' },
    { name: 'HUMAN_REVIEW', count: metrics.human_review, color: '#D97706' },
    { name: 'AUTO_ESCALATE', count: metrics.auto_escalated, color: '#DC2626' },
  ];

  return (
    <div className="p-6 md:p-8 space-y-8 max-w-7xl mx-auto">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-brand-primary">System Overview</h1>
          <p className="text-slate-500 mt-1">
            Live triage metrics across automated and human-reviewed events.
          </p>
        </div>
        <button
          type="button"
          onClick={fetchMetrics}
          className="btn-secondary inline-flex items-center gap-2 self-start"
        >
          <RefreshCw className="w-4 h-4" />
          Refresh
        </button>
      </div>

      {/* 4 Required KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-5">
        <StatCard
          title="Total Cases"
          value={metrics.total_cases}
          icon={ShieldCheck}
          badgeText="Processed events"
        />
        <StatCard
          title="Automation Rate"
          value={`${(metrics.automation_rate * 100).toFixed(1)}%`}
          icon={Zap}
          badgeText="Auto-cleared + escalated"
        />
        <StatCard
          title="Human-Review Rate"
          value={`${(metrics.human_review_rate * 100).toFixed(1)}%`}
          icon={AlertTriangle}
          badgeText="Routed to analysts"
        />
        <StatCard
          title="AI-Human Agreement"
          value={`${(metrics.ai_human_agreement_rate * 100).toFixed(1)}%`}
          icon={Users}
          badgeText="Over reviewed cases"
        />
      </div>

      {metrics.total_cases === 0 ? (
        <div className="card-highlighted text-center py-12">
          <h2 className="text-lg font-bold text-brand-primary">No cases submitted yet</h2>
          <p className="text-slate-600 text-sm mt-1">
            Submit a single event or upload a CSV batch to populate live routing metrics.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="card lg:col-span-2 border-t-4 border-t-brand-primary">
            <h2 className="text-xl font-bold text-brand-primary mb-4">Routing Breakdown</h2>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 16, right: 24, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" stroke="#475569" fontSize={12} />
                  <YAxis stroke="#475569" allowDecimals={false} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#ffffff',
                      border: '1px solid #E5E3F8',
                      borderRadius: '8px',
                    }}
                  />
                  <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                    {chartData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="card-highlighted flex flex-col justify-between">
            <div>
              <h2 className="text-xl font-bold text-brand-primary mb-3">Triage Breakdown</h2>
              <p className="text-slate-600 text-sm leading-relaxed">{metrics.note}</p>
            </div>

            <div className="mt-6 space-y-3">
              <div className="flex justify-between items-center bg-white px-4 py-3 rounded-lg border border-brand-primary/10">
                <span className="badge-clear">AUTO_CLEAR</span>
                <span className="font-mono font-bold text-slate-800">{metrics.auto_cleared}</span>
              </div>
              <div className="flex justify-between items-center bg-white px-4 py-3 rounded-lg border border-brand-primary/10">
                <span className="badge-review">HUMAN_REVIEW</span>
                <span className="font-mono font-bold text-slate-800">{metrics.human_review}</span>
              </div>
              <div className="flex justify-between items-center bg-white px-4 py-3 rounded-lg border border-brand-primary/10">
                <span className="badge-escalate">AUTO_ESCALATE</span>
                <span className="font-mono font-bold text-slate-800">{metrics.auto_escalated}</span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default Dashboard;
