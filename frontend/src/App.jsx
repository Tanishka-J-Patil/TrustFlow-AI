import React, { useState, useEffect } from 'react';
import { BrowserRouter, Routes, Route, Link, Navigate, useLocation } from 'react-router-dom';
import {
  LayoutDashboard,
  PlusCircle,
  ShieldAlert,
  History,
  BarChart3,
  Settings as SettingsIcon,
  LogOut,
  Menu,
  X,
} from 'lucide-react';
import api from './api';

import Auth from './Auth';
import Dashboard from './Dashboard';
import SubmitCase from './SubmitCase';
import ReviewQueue from './ReviewQueue';
import CaseHistory from './CaseHistory';
import DecisionResult from './DecisionResult';
import ModelEvaluation from './ModelEvaluation';
import Settings from './Settings';

const NAV_ITEMS = [
  { path: '/', label: 'Dashboard', icon: LayoutDashboard },
  { path: '/submit', label: 'Submit & CSV', icon: PlusCircle },
  { path: '/review', label: 'Review Queue', icon: ShieldAlert },
  { path: '/history', label: 'Case History', icon: History },
  { path: '/evaluation', label: 'Model Evaluation', icon: BarChart3 },
  { path: '/settings', label: 'Settings', icon: SettingsIcon },
];

const Layout = ({ children, onLogout, user }) => {
  const location = useLocation();
  const [mobileOpen, setMobileOpen] = useState(false);

  const isActive = (path) => location.pathname === path;

  const navLinkClass = (path) =>
    `flex items-center gap-3 px-4 py-3 rounded-lg text-sm font-medium transition-colors ${
      isActive(path)
        ? 'bg-brand-secondary text-brand-primary font-semibold shadow-sm'
        : 'text-white/80 hover:bg-white/10 hover:text-white'
    }`;

  const navIconClass = (path) =>
    `w-5 h-5 shrink-0 ${isActive(path) ? 'text-brand-primary' : 'text-brand-secondary/80'}`;

  return (
    <div className="flex h-screen bg-brand-surface text-slate-800 overflow-hidden">
      {/* Mobile overlay */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/40 lg:hidden"
          onClick={() => setMobileOpen(false)}
        />
      )}

      {/* Sidebar (#2C2A4A primary) */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-64 bg-brand-primary text-white flex flex-col transform transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="p-6 border-b border-white/10 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="p-2 rounded-lg bg-brand-secondary text-brand-primary">
              <ShieldAlert className="w-6 h-6" />
            </div>
            <div>
              <span className="text-lg font-bold tracking-wide text-white block leading-tight">
                TrustFlow AI
              </span>
              <span className="text-[11px] text-brand-secondary/80 uppercase tracking-wider">
                Security Triage
              </span>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setMobileOpen(false)}
            className="lg:hidden text-white/80 hover:text-white"
            aria-label="Close navigation"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <nav className="flex-1 p-4 space-y-1.5 overflow-y-auto">
          {NAV_ITEMS.map(({ path, label, icon: Icon }) => (
            <Link
              key={path}
              to={path}
              onClick={() => setMobileOpen(false)}
              className={navLinkClass(path)}
            >
              <Icon className={navIconClass(path)} />
              <span>{label}</span>
            </Link>
          ))}
        </nav>

        <div className="p-4 border-t border-white/10 space-y-2.5">
          {user && (
            <div className="px-3 py-2 rounded-lg bg-white/10 text-xs flex items-center justify-between gap-2">
              <span className="font-mono text-white truncate">{user.username}</span>
              <span className="px-2 py-0.5 rounded bg-brand-secondary text-brand-primary font-semibold uppercase text-[10px] shrink-0">
                {user.role}
              </span>
            </div>
          )}
          <button
            type="button"
            onClick={onLogout}
            className="flex items-center gap-3 px-4 py-2.5 w-full rounded-lg text-sm font-medium text-red-200 hover:bg-red-500/20 hover:text-white transition-colors text-left"
          >
            <LogOut className="w-5 h-5" />
            <span>Sign Out</span>
          </button>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 flex flex-col min-w-0 overflow-hidden">
        <header className="lg:hidden bg-brand-primary text-white px-4 py-3 flex items-center justify-between shadow-sm">
          <div className="flex items-center gap-2.5">
            <ShieldAlert className="w-5 h-5 text-brand-secondary" />
            <span className="font-bold tracking-wide">TrustFlow AI</span>
          </div>
          <button
            type="button"
            onClick={() => setMobileOpen(true)}
            className="p-1.5 rounded-lg hover:bg-white/10"
            aria-label="Open navigation"
          >
            <Menu className="w-6 h-6" />
          </button>
        </header>

        <main className="flex-1 overflow-y-auto">{children}</main>
      </div>
    </div>
  );
};

const ProtectedRoute = ({ children, token }) => {
  if (!token) {
    return <Navigate to="/auth" replace />;
  }
  return children;
};

function App() {
  const [token, setToken] = useState(localStorage.getItem('token'));
  const [user, setUser] = useState(null);

  const handleLogout = () => {
    localStorage.removeItem('token');
    setToken(null);
    setUser(null);
  };

  useEffect(() => {
    if (!token) {
      setUser(null);
      return;
    }
    let cancelled = false;
    api
      .get('/me')
      .then((res) => {
        if (!cancelled) setUser(res.data);
      })
      .catch(() => {
        if (!cancelled) setUser(null);
      });
    return () => {
      cancelled = true;
    };
  }, [token]);

  useEffect(() => {
    const interceptorId = api.interceptors.response.use(
      (response) => response,
      (error) => {
        const requestUrl = error.config?.url || '';
        const isAuthEndpoint = requestUrl.endsWith('/login') || requestUrl.endsWith('/signup');
        if (error.response?.status === 401 && !isAuthEndpoint) {
          localStorage.removeItem('token');
          setToken(null);
          setUser(null);
        }
        return Promise.reject(error);
      }
    );
    return () => api.interceptors.response.eject(interceptorId);
  }, []);

  return (
    <BrowserRouter>
      <Routes>
        <Route
          path="/auth"
          element={token ? <Navigate to="/" replace /> : <Auth onLogin={setToken} />}
        />
        <Route
          path="*"
          element={
            <ProtectedRoute token={token}>
              <Layout onLogout={handleLogout} user={user}>
                <Routes>
                  <Route path="/" element={<Dashboard />} />
                  <Route path="/submit" element={<SubmitCase />} />
                  <Route path="/review" element={<ReviewQueue />} />
                  <Route path="/history" element={<CaseHistory user={user} />} />
                  <Route path="/evaluation" element={<ModelEvaluation />} />
                  <Route path="/settings" element={<Settings user={user} />} />
                  <Route path="/case/:id" element={<DecisionResult />} />
                </Routes>
              </Layout>
            </ProtectedRoute>
          }
        />
      </Routes>
    </BrowserRouter>
  );
}

export default App;
