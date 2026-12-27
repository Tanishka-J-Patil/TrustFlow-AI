import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { Upload, FileSpreadsheet, Download, Send, CheckCircle2, AlertCircle, Sparkles } from 'lucide-react';
import api from './api';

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
  const [mode, setMode] = useState('single'); // 'single' | 'csv'
  const [schemaInfo, setSchemaInfo] = useState(null);
  const [schemaLoading, setSchemaLoading] = useState(true);
  const [formValues, setFormValues] = useState({});
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // CSV state (persisted by default)
  const [csvFile, setCsvFile] = useState(null);
  const [persistCsv, setPersistCsv] = useState(true);
  const [csvResult, setCsvResult] = useState(null);

  useEffect(() => {
    setSchemaLoading(true);
    api
      .get('/schemas')
      .then((res) => {
        const info = res.data;
        setSchemaInfo(info);
        const blank = {};
        (info.columns || []).forEach((c) => {
          blank[c] = '';
        });
        setFormValues(blank);
        setSchemaLoading(false);
      })
      .catch((err) => {
        setError(err.response?.data?.detail || 'Failed to load UNSW-NB15 feature schema.');
        setSchemaLoading(false);
      });
  }, []);

  const handleFieldChange = (e) => {
    const { name, value } = e.target;
    setFormValues((prev) => ({
      ...prev,
      [name]: value,
    }));
  };

  const fillTrainMedians = () => {
    if (!schemaInfo?.example) return;
    const filled = {};
    (schemaInfo.columns || []).forEach((col) => {
      filled[col] = String(schemaInfo.example[col] ?? '');
    });
    setFormValues(filled);
    setError(null);
  };

  const handleSingleSubmit = async (e) => {
    e.preventDefault();
    if (!schemaInfo?.columns?.length) return;
    setError(null);

    const payload = {};
    for (const col of schemaInfo.columns) {
      const raw = formValues[col];
      if (raw === '' || raw === null || raw === undefined) {
        setError(`Please enter a numeric value for "${UNSW_LABELS[col] || col}".`);
        return;
      }
      const num = Number(raw);
      if (Number.isNaN(num)) {
        setError(`"${UNSW_LABELS[col] || col}" must be a valid number.`);
        return;
      }
      payload[col] = num;
    }

    setLoading(true);
    try {
      const res = await api.post('/predict', payload);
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
        `/predict-csv?persist=${persistCsv}`,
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
    if (!schemaInfo?.columns || !schemaInfo?.example) return;
    const headers = schemaInfo.columns;
    const values = headers.map((h) => schemaInfo.example[h] ?? '');
    const csvContent = `${headers.join(',')}\n${values.join(',')}\n`;
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'trustflow_unsw_nb15_template.csv';
    a.click();
    URL.revokeObjectURL(url);
  };

  if (schemaLoading) {
    return (
      <div className="p-8 text-center text-brand-primary font-medium">
        Loading UNSW-NB15 schema...
      </div>
    );
  }

  const columns = schemaInfo?.columns || [];
  const fieldsMeta = schemaInfo?.fields || {};

  return (
    <div className="p-6 md:p-8 max-w-5xl mx-auto space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold text-brand-primary">Submit Event or CSV Batch</h1>
          <p className="text-slate-500 mt-1">
            UNSW-NB15 calibrated threat inference, confidence routing, and RAG explanation.
          </p>
        </div>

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

      <div className="card-highlighted flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <p className="text-xs font-bold uppercase tracking-wider text-brand-primary">
            Active Pipeline: UNSW-NB15 (12 TRAIN-Selected Features)
          </p>
          <p className="text-sm text-slate-600 mt-0.5">
            Values are validated against the train schema, calibrated, and routed automatically.
          </p>
        </div>
        {mode === 'single' && schemaInfo?.example && (
          <button
            type="button"
            onClick={fillTrainMedians}
            className="btn-secondary text-xs inline-flex items-center gap-1.5 self-start shrink-0"
          >
            <Sparkles className="w-4 h-4" />
            Fill Train Median Values
          </button>
        )}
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
            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
              {columns.map((key) => {
                const meta = fieldsMeta[key] || {};
                return (
                  <div key={key}>
                    <label className="block text-xs font-semibold text-brand-primary mb-1">
                      {UNSW_LABELS[key] || key}
                    </label>
                    <input
                      type="number"
                      step="any"
                      min={meta.min ?? 0}
                      max={key === 'sttl' || key === 'dttl' ? 255 : undefined}
                      name={key}
                      value={formValues[key] ?? ''}
                      onChange={handleFieldChange}
                      placeholder={meta.train_median !== undefined ? `train median: ${meta.train_median}` : ''}
                      className="w-full bg-white border border-slate-300 rounded-lg px-3 py-2 text-sm text-slate-800 font-mono focus:outline-none focus:ring-2 focus:ring-brand-primary/30 focus:border-brand-primary"
                    />
                  </div>
                );
              })}
            </div>

            <button
              type="submit"
              disabled={loading || columns.length === 0}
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
                <h2 className="text-lg font-bold text-brand-primary">Batch CSV Ingestion (UNSW-NB15)</h2>
              </div>
              <button
                type="button"
                onClick={downloadSampleCsv}
                disabled={!schemaInfo?.example}
                className="btn-secondary text-xs inline-flex items-center gap-1.5 self-start"
              >
                <Download className="w-4 h-4" />
                Download Train-Median CSV Template
              </button>
            </div>

            <form onSubmit={handleCsvSubmit} className="space-y-4">
              <label className="block border-2 border-dashed border-brand-primary/25 rounded-xl p-6 text-center bg-brand-secondary/20 hover:bg-brand-secondary/35 cursor-pointer transition-colors">
                <Upload className="w-8 h-8 text-brand-primary mx-auto mb-2" />
                <span className="text-sm font-medium text-brand-primary block">
                  {csvFile ? csvFile.name : 'Choose a .csv file to validate and score'}
                </span>
                <span className="text-xs text-slate-500 mt-1 block">
                  Requires the 12 UNSW-NB15 columns and runs the shared ML + calibration pipeline.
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
                          {r.status === 'ok' ? (
                            <div className="flex items-center justify-between gap-2">
                              <span>
                                {r.predicted_label} ({r.case_id})
                              </span>
                              {r.persisted && (
                                <button
                                  type="button"
                                  onClick={() => navigate(`/case/${r.case_id}`)}
                                  className="text-brand-primary font-semibold hover:underline shrink-0"
                                >
                                  Open &amp; Explain
                                </button>
                              )}
                            </div>
                          ) : (
                            r.errors?.join('; ')
                          )}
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
