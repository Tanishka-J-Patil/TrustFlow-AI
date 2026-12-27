import React, { useEffect, useState, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { ChevronLeft, ChevronRight, RefreshCw, Eye, Trash2 } from 'lucide-react';
import api from './api';

const PAGE_SIZE = 15;

const RoutingBadge = ({ decision }) => {
  if (decision === 'AUTO_CLEAR') return <span className="badge-clear">AUTO_CLEAR</span>;
  if (decision === 'AUTO_ESCALATE') return <span className="badge-escalate">AUTO_ESCALATE</span>;
  if (decision === 'HUMAN_REVIEW') return <span className="badge-review">HUMAN_REVIEW</span>;
  return <span className="text-xs text-slate-600">{decision}</span>;
};

const CaseHistory = ({ user }) => {
  const isAdmin = user?.role === 'admin';
  const navigate = useNavigate();
  const [cases, setCases] = useState([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [routingFilter, setRoutingFilter] = useState('ALL');
  const [decisionFilter, setDecisionFilter] = useState('ALL');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const fetchHistory = useCallback(() => {
    setLoading(true);
    setError(null);
    api
      .get('/case-history', {
        params: {
          page,
          limit: PAGE_SIZE,
          routing: routingFilter,
          decision: decisionFilter,
        },
      })
      .then((res) => {
        setCases(res.data.data || []);
        setTotal(res.data.total || 0);
        setLoading(false);
      })
      .catch((err) => {
        setError(err.response?.data?.detail || 'Failed to load case history.');
        setLoading(false);
      });
  }, [page, routingFilter, decisionFilter]);

  useEffect(() => {
    fetchHistory();
  }, [fetchHistory]);

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  const handleDelete = (caseId) => {
    if (!window.confirm('Delete this case?')) return;
    api
      .delete(`/case/${caseId}`)
      .then(() => fetchHistory())
      .catch(() => setError('Failed to delete case.'));
  };

  return (
    <div className="p-6 md:p-8 max-w-7xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-brand-primary">Case History Audit Trail</h1>
          <p className="text-slate-500 mt-1">Filterable record of automated and analyst-reviewed cases.</p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <select
            value={routingFilter}
            onChange={(e) => {
              setPage(1);
              setRoutingFilter(e.target.value);
            }}
            className="bg-white border border-brand-primary/20 rounded-lg px-3 py-2 text-sm text-brand-primary font-medium"
          >
            <option value="ALL">All Routing</option>
            <option value="AUTO_CLEAR">AUTO_CLEAR</option>
            <option value="HUMAN_REVIEW">HUMAN_REVIEW</option>
            <option value="AUTO_ESCALATE">AUTO_ESCALATE</option>
          </select>

          <select
            value={decisionFilter}
            onChange={(e) => {
              setPage(1);
              setDecisionFilter(e.target.value);
            }}
            className="bg-white border border-brand-primary/20 rounded-lg px-3 py-2 text-sm text-brand-primary font-medium"
          >
            <option value="ALL">All Decisions</option>
            <option value="Attack">Human: Attack</option>
            <option value="Normal">Human: Normal</option>
            <option value="Pending">Pending Review</option>
          </select>

          <button type="button" onClick={fetchHistory} className="btn-secondary inline-flex items-center gap-1.5">
            <RefreshCw className="w-4 h-4" /> Refresh
          </button>
        </div>
      </div>

      {loading ? (
        <div className="card text-center py-10 text-brand-primary font-medium">Loading case history...</div>
      ) : error ? (
        <div className="card border-red-200 bg-red-50 text-center py-8 space-y-3">
          <div className="text-red-800 font-semibold">{error}</div>
          <button type="button" onClick={fetchHistory} className="btn-secondary">
            Retry
          </button>
        </div>
      ) : cases.length === 0 ? (
        <div className="card-highlighted text-center py-12">
          <h2 className="text-lg font-bold text-brand-primary">No cases found</h2>
          <p className="text-sm text-slate-600 mt-1">
            No cases match the selected filters yet.
          </p>
        </div>
      ) : (
        <div className="card p-0 overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="bg-brand-secondary text-brand-primary uppercase text-xs tracking-wider">
                  <th className="p-4">Case ID</th>
                  <th className="p-4">Timestamp</th>
                  <th className="p-4">AI Prob</th>
                  <th className="p-4">Routing</th>
                  <th className="p-4">Final Decision</th>
                  <th className="p-4">Actions</th>
                </tr>
              </thead>
              <tbody>
                {cases.map((c) => (
                  <tr key={c.case_id} className="border-t border-slate-100 hover:bg-brand-secondary/25 transition-colors">
                    <td className="p-4 font-mono text-brand-primary font-semibold">{c.case_id}</td>
                    <td className="p-4 text-slate-600">{new Date(c.created_at).toLocaleString()}</td>
                    <td className="p-4 font-mono font-bold text-brand-primary">
                      {(c.attack_probability * 100).toFixed(1)}%
                    </td>
                    <td className="p-4">
                      <RoutingBadge decision={c.routing_decision} />
                    </td>
                    <td className="p-4 font-semibold">
                      {c.human_decision ? (
                        <span className={c.human_decision === 'Attack' ? 'text-red-700' : 'text-emerald-700'}>
                          {c.human_decision} ({c.reviewed_by ? `by ${c.reviewed_by}` : 'Human'})
                        </span>
                      ) : c.routing_decision === 'AUTO_CLEAR' ? (
                        <span className="text-emerald-700">Normal (Auto)</span>
                      ) : c.routing_decision === 'AUTO_ESCALATE' ? (
                        <span className="text-red-700">Attack (Auto)</span>
                      ) : (
                        <span className="text-amber-700">Pending</span>
                      )}
                    </td>
                    <td className="p-4 flex items-center gap-3">
                      <button
                        type="button"
                        onClick={() => navigate(`/case/${c.case_id}`)}
                        className="text-brand-primary hover:underline inline-flex items-center gap-1 font-medium"
                      >
                        <Eye className="w-4 h-4" /> View
                      </button>
                      {isAdmin && (
                        <button
                          type="button"
                          onClick={() => handleDelete(c.case_id)}
                          className="text-red-600 hover:underline inline-flex items-center gap-1 font-medium"
                        >
                          <Trash2 className="w-4 h-4" /> Delete
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Pagination */}
          <div className="px-4 py-3 bg-brand-secondary/35 border-t border-brand-primary/10 flex items-center justify-between text-xs text-brand-primary font-medium">
            <span>
              Showing page {page} of {totalPages} ({total} total)
            </span>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="btn-secondary px-3 py-1.5 text-xs inline-flex items-center gap-1"
              >
                <ChevronLeft className="w-4 h-4" /> Prev
              </button>
              <button
                type="button"
                disabled={page >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className="btn-secondary px-3 py-1.5 text-xs inline-flex items-center gap-1"
              >
                Next <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default CaseHistory;
