import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { Upload, FileSpreadsheet, Download, Send, CheckCircle2, AlertCircle } from 'lucide-react';
import api from './api';

const DEMO_DEFAULT = {
  network_bytes: 5000,
  connection_duration_sec: 120,
  failed_login_count: 0,
  unique_ports_contacted: 1,
  outbound_connections: 2,
  unusual_login_hour: 0,
  payload_size_kb: 15.5,
  reputation_score: 80,
  previous_incidents: 0,
  connection_frequency: 0.5,
  protocol_type: 'TCP',
  is_foreign_location: 0,
};

const UNSW_DEFAULT = {
  sttl: 31,
  ct_state_ttl: 0,
  tcprtt: 0.0007,
  dttl: 29,
  ct_srv_dst: 4,
  ackdat: 0.0002,
  dload: 50000,
  ct_dst_src_ltm: 2,
  synack: 0.0005,
  dinpkt: 0.5,
  sbytes: 1500,
  rate: 1000,
};

const UNSW_LABELS = {
  sttl: 'Source TTL (0-255)',
  ct_state_ttl: 'State-TTL Count',
  tcprtt: 'TCP RTT (sec)',
  dttl: 'Dest TTL (0-255)',
  ct_srv_dst: 'Service-Dest Count',
  ackdat: 'TCP ACK-Data Time',
  dload: 'Dest Load (bps)',
  ct_dst_src_ltm: 'Dest-Src LTM Count',
  synack: 'TCP SYN-ACK Time',
  dinpkt: 'Dest Inter-Packet (ms)',
  sbytes: 'Source Bytes',
  rate: 'Packet Rate (/sec)',
};

const RoutingBadge = ({ decision }) => {
  if (decision === 'AUTO_CLEAR') return <span className="badge-clear">AUTO_CLEAR</span>;
  if (decision === 'AUTO_ESCALATE') return <span className="badge-escalate">AUTO_ESCALATE</span>;
  if (decision === 'HUMAN_REVIEW') return <span className="badge-review">HUMAN_REVIEW</span>;
  return <span className="text-slate-500 text-xs">{decision}</span>;
};

const SubmitCase = () => {
  const navigate = useNavigate();
  const [dataset, setDataset] = useState('unsw_nb15');
  const [mode, setMode] = useState('single'); // 'single' | 'csv'
  const [unswAvailable, setUnswAvailable] = useState(true);

  const [demoForm, setDemoForm] = useState(DEMO_DEFAULT);
  const [unswForm, setUnswForm] = useState(UNSW_DEFAULT);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // CSV state
  const [csvFile, setCsvFile] = useState(null);
  const [persistCsv, setPersistCsv] = useState(false);
  const [csvResult, setCsvResult] = useState(null);

  useEffect(() => {
    api
      .get('/schemas')
      .then((res) => {
        const avail = Boolean(res.data?.unsw_nb15?.available);
        setUnswAvailable(avail);
        if (!avail) setDataset('demo');
      })
      .catch(() => {
        // Ignore schema preflight error; user can still submit
      });
  }, []);

  const handleDemoChange = (e) => {
    const { name, value } = e.target;
    const intFields = ['unusual_login_hour', 'is_foreign_location', 'unique_ports_contacted', 'outbound_connections', 'previous_incidents'];
    setDemoForm((prev) => ({
      ...prev,
      [name]: intFields.includes(name)
        ? parseInt(value, 10) || 0
        : name === 'protocol_type'
          ? value
          : parseFloat(value) || 0,
    }));
  };

  const handleUnswChange = (e) => {
    const { name, value } = e.target;
    setUnswForm((prev) => ({
      ...prev,
      [name]: value === '' ? 0 : parseFloat(value),
    }));
  };

  const handleSingleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const endpoint = dataset === 'unsw_nb15' ? '/predict-unsw' : '/predict';
      const payload = dataset === 'unsw_nb15' ? unswForm : demoForm;
      const res = await api.post(endpoint, payload);
      navigate(`/case/${res.data.case_id}`, { state: { result: res.data } });
    } catch (err) {
      const detail = err.response?.data?.detail;
      const msg = Array.isArray(detail) ? detail.map((d) => d.msg).join(', ') : detail || err.message;
      setError(`Failed to analyze event: ${msg}`);
    } finally {
      setLoading(false);
    }
  };

  const handleCsvSubmit = async (e) => {
    e.preventDefault();
    if (!csvFile) {
      setError('Please select a CSV file to upload.');
      return;
    }
    setLoading(true);
    setError(null);
    setCsvResult(null);

    const formData = new FormData();
    formData.append('file', csvFile);

    try {
      const res = await api.post(
        `/predict-csv?dataset=${dataset}&persist=${persistCsv}`,
        formData,
        { headers: { 'Content-Type': 'multipart/form-data' } }
      );
      setCsvResult(res.data);
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'CSV batch prediction failed.');
    } finally {
      setLoading(false);
    }
  };

  const downloadSampleCsv = () => {
    const sample = dataset === 'unsw_nb15' ? UNSW_DEFAULT : DEMO_DEFAULT;
    const headers = Object.keys(sample);
    const values = headers.map((h) => sample[h]);
    const csvContent = `${headers.join(',')}\n${values.join(',')}\n`;
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `trustflow_${dataset}_sample.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="p-6 md:p-8 max-w-5xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-brand-primary">Submit Event or CSV Batch</h1>
          <p className="text-slate-500 mt-1">
            Run calibrated threat inference, confidence routing, and RAG explanation.
          </p>
        </div>

        {/* Mode Toggle */}
        <div className="inline-flex rounded-lg border border-brand-primary/20 bg-white p-1 self-start">
          <button
            type="button"
            onClick={() => {
              setMode('single');
              setError(null);
            }}
            className={`px-3 py-1.5 rounded-md text-sm font-medium transition-colors ${
              mode === 'single' ? 'bg-brand-primary text-white' : 'text-brand-primary hover:bg-brand-secondary/50'
            }`}
          >
            Single Event
          </button>
          <button
            type="button"
            onClick={() => {
              setMode('csv');
              setError(null);
            }}
            className={`px-3 py-1.5 rounded-md text-sm font-medium transition-colors ${
              mode === 'csv' ? 'bg-brand-primary text-white' : 'text-brand-primary hover:bg-brand-secondary/50'
            }`}
          >
            CSV Batch Upload
          </button>
        </div>
      </div>

      {/* Schema Switcher */}
      <div className="card-highlighted flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <p className="text-xs font-bold uppercase tracking-wider text-brand-primary">
            Feature Schema Pipeline
          </p>
          <p className="text-sm text-slate-600 mt-0.5">
            {dataset === 'unsw_nb15'
              ? 'UNSW-NB15 Real Network Flow Pipeline (12 TRAIN-selected features + Isotonic calibration)'
              : 'Demo Synthetic Pipeline (12 original event features)'}
          </p>
        </div>
        <div className="flex gap-2">
          <button
            type="button"
            disabled={!unswAvailable}
            onClick={() => {
              setDataset('unsw_nb15');
              setCsvResult(null);
              setError(null);
            }}
            className={`px-3 py-2 rounded-lg text-xs font-semibold border transition-colors ${
              dataset === 'unsw_nb15'
                ? 'bg-brand-primary text-white border-brand-primary'
                : 'bg-white text-brand-primary border-brand-primary/20 hover:bg-brand-secondary/60'
            } disabled:opacity-40`}
          >
            UNSW-NB15 (Real)
          </button>
          <button
            type="button"
            onClick={() => {
              setDataset('demo');
              setCsvResult(null);
              setError(null);
            }}
            className={`px-3 py-2 rounded-lg text-xs font-semibold border transition-colors ${
              dataset === 'demo'
                ? 'bg-brand-primary text-white border-brand-primary'
                : 'bg-white text-brand-primary border-brand-primary/20 hover:bg-brand-secondary/60'
            }`}
          >
            Demo (12-Feature)
          </button>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-red-50 border border-red-200 text-red-800 text-sm flex items-start gap-2.5">
          <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {mode === 'single' ? (
        <div className="card">
          <form onSubmit={handleSingleSubmit} className="space-y-6">
            {dataset === 'unsw_nb15' ? (
              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
                {Object.keys(UNSW_DEFAULT).map((key) => (
                  <div key={key}>
                    <label className="block text-xs font-semibold text-brand-primary mb-1">
                      {UNSW_LABELS[key] || key}
                    </label>
                    <input
                      type="number"
                      step="any"
                      min="0"
                      name={key}
                      value={unswForm[key]}
                      onChange={handleUnswChange}
                      className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm text-slate-800 font-mono focus:outline-none focus:ring-2 focus:ring-brand-primary/30 focus:border-brand-primary"
                    />
                  </div>
                ))}
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
                <div>
                  <label className="block text-xs font-semibold text-brand-primary mb-1">Network Bytes</label>
                  <input type="number" min="0" name="network_bytes" value={demoForm.network_bytes} onChange={handleDemoChange} className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono" />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-brand-primary mb-1">Connection Duration (sec)</label>
                  <input type="number" min="0" step="any" name="connection_duration_sec" value={demoForm.connection_duration_sec} onChange={handleDemoChange} className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono" />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-brand-primary mb-1">Failed Login Count</label>
                  <input type="number" min="0" name="failed_login_count" value={demoForm.failed_login_count} onChange={handleDemoChange} className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono" />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-brand-primary mb-1">Unique Ports Contacted</label>
                  <input type="number" min="0" name="unique_ports_contacted" value={demoForm.unique_ports_contacted} onChange={handleDemoChange} className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono" />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-brand-primary mb-1">Outbound Connections</label>
                  <input type="number" min="0" name="outbound_connections" value={demoForm.outbound_connections} onChange={handleDemoChange} className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono" />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-brand-primary mb-1">Unusual Login Hour (0/1)</label>
                  <input type="number" min="0" max="1" name="unusual_login_hour" value={demoForm.unusual_login_hour} onChange={handleDemoChange} className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono" />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-brand-primary mb-1">Payload Size (KB)</label>
                  <input type="number" min="0" step="any" name="payload_size_kb" value={demoForm.payload_size_kb} onChange={handleDemoChange} className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono" />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-brand-primary mb-1">Reputation Score (0-100)</label>
                  <input type="number" min="0" max="100" step="any" name="reputation_score" value={demoForm.reputation_score} onChange={handleDemoChange} className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono" />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-brand-primary mb-1">Previous Incidents</label>
                  <input type="number" min="0" name="previous_incidents" value={demoForm.previous_incidents} onChange={handleDemoChange} className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono" />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-brand-primary mb-1">Connection Frequency</label>
                  <input type="number" min="0" step="0.1" name="connection_frequency" value={demoForm.connection_frequency} onChange={handleDemoChange} className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono" />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-brand-primary mb-1">Protocol Type</label>
                  <select name="protocol_type" value={demoForm.protocol_type} onChange={handleDemoChange} className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono">
                    <option value="TCP">TCP</option>
                    <option value="UDP">UDP</option>
                    <option value="ICMP">ICMP</option>
                  </select>
                </div>
                <div>
                  <label className="block text-xs font-semibold text-brand-primary mb-1">Is Foreign Location (0/1)</label>
                  <input type="number" min="0" max="1" name="is_foreign_location" value={demoForm.is_foreign_location} onChange={handleDemoChange} className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm font-mono" />
                </div>
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="btn-primary w-full py-3 text-base flex items-center justify-center gap-2"
            >
              <Send className="w-4 h-4" />
              {loading ? 'Running Inference & RAG...' : 'Submit Case & Analyze'}
            </button>
          </form>
        </div>
      ) : (
        <div className="space-y-6">
          <div className="card space-y-5">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-200 pb-4">
              <div className="flex items-center gap-2.5">
                <FileSpreadsheet className="w-5 h-5 text-brand-primary" />
                <h2 className="text-lg font-bold text-brand-primary">Batch CSV Ingestion</h2>
              </div>
              <button
                type="button"
                onClick={downloadSampleCsv}
                className="btn-secondary text-xs inline-flex items-center gap-1.5 self-start"
              >
                <Download className="w-4 h-4" />
                Download Sample CSV ({dataset})
              </button>
            </div>

            <form onSubmit={handleCsvSubmit} className="space-y-4">
              <label className="block border-2 border-dashed border-brand-primary/25 rounded-xl p-6 text-center bg-brand-secondary/20 hover:bg-brand-secondary/35 cursor-pointer transition-colors">
                <Upload className="w-8 h-8 text-brand-primary mx-auto mb-2" />
                <span className="text-sm font-medium text-brand-primary block">
                  {csvFile ? csvFile.name : 'Choose a .csv file to validate and score'}
                </span>
                <span className="text-xs text-slate-500 mt-1 block">
                  Validates required columns, numeric bounds, and runs the shared ML + calibration pipeline.
                </span>
                <input
                  type="file"
                  accept=".csv,text/csv"
                  onChange={(e) => setCsvFile(e.target.files?.[0] || null)}
                  className="hidden"
                />
              </label>

              <label className="inline-flex items-center gap-2 text-sm text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={persistCsv}
                  onChange={(e) => setPersistCsv(e.target.checked)}
                  className="rounded border-slate-300 text-brand-primary focus:ring-brand-primary"
                />
                Save valid rows to Case History &amp; Review Queue
              </label>

              <button
                type="submit"
                disabled={loading || !csvFile}
                className="btn-primary w-full py-3 flex items-center justify-center gap-2"
              >
                <Upload className="w-4 h-4" />
                {loading ? 'Processing CSV...' : 'Validate & Predict Batch'}
              </button>
            </form>
          </div>

          {csvResult && (
            <div className="space-y-5">
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3">
                <div className="card-highlighted p-4 text-center">
                  <div className="text-xs text-slate-500 uppercase font-semibold">Total</div>
                  <div className="text-2xl font-bold text-brand-primary">{csvResult.summary.total_rows}</div>
                </div>
                <div className="card-highlighted p-4 text-center">
                  <div className="text-xs text-slate-500 uppercase font-semibold">Valid</div>
                  <div className="text-2xl font-bold text-emerald-700">{csvResult.summary.valid_rows}</div>
                </div>
                <div className="card-highlighted p-4 text-center">
                  <div className="text-xs text-slate-500 uppercase font-semibold">Invalid</div>
                  <div className="text-2xl font-bold text-red-700">{csvResult.summary.invalid_rows}</div>
                </div>
                <div className="card p-4 text-center">
                  <div className="text-xs text-emerald-700 uppercase font-semibold">AUTO_CLEAR</div>
                  <div className="text-2xl font-bold text-emerald-700">{csvResult.summary.auto_clear}</div>
                </div>
                <div className="card p-4 text-center">
                  <div className="text-xs text-amber-700 uppercase font-semibold">REVIEW</div>
                  <div className="text-2xl font-bold text-amber-700">{csvResult.summary.human_review}</div>
                </div>
                <div className="card p-4 text-center">
                  <div className="text-xs text-red-700 uppercase font-semibold">ESCALATE</div>
                  <div className="text-2xl font-bold text-red-700">{csvResult.summary.auto_escalate}</div>
                </div>
              </div>

              <div className="card overflow-x-auto p-0">
                <table className="w-full text-left border-collapse text-sm">
                  <thead>
                    <tr className="bg-brand-secondary text-brand-primary uppercase text-xs tracking-wider">
                      <th className="p-3.5">Row</th>
                      <th className="p-3.5">Status</th>
                      <th className="p-3.5">Probability</th>
                      <th className="p-3.5">Routing</th>
                      <th className="p-3.5">Details</th>
                    </tr>
                  </thead>
                  <tbody>
                    {csvResult.results.map((r) => (
                      <tr key={r.row_index} className="border-t border-slate-100 hover:bg-brand-secondary/20">
                        <td className="p-3.5 font-mono text-slate-600">#{r.row_index}</td>
                        <td className="p-3.5">
                          {r.status === 'ok' ? (
                            <span className="inline-flex items-center gap-1 text-emerald-700 font-medium">
                              <CheckCircle2 className="w-4 h-4" /> Valid
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 text-red-700 font-medium">
                              <AlertCircle className="w-4 h-4" /> Invalid
                            </span>
                          )}
                        </td>
                        <td className="p-3.5 font-mono font-semibold text-brand-primary">
                          {r.status === 'ok' ? `${(r.attack_probability * 100).toFixed(1)}%` : '—'}
                        </td>
                        <td className="p-3.5">
                          {r.status === 'ok' ? <RoutingBadge decision={r.routing_decision} /> : '—'}
                        </td>
                        <td className="p-3.5 text-xs text-slate-600">
                          {r.status === 'ok'
                            ? `${r.predicted_label} (${r.case_id})`
                            : r.errors?.join('; ')}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

export default SubmitCase;
