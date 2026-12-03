import React, { useState, useEffect } from 'react';
import { Navbar } from './components/Navbar';
import { LiveMonitor } from './pages/LiveMonitor';
import { AlertCenter } from './pages/AlertCenter';
import { CoinDeepDive } from './pages/CoinDeepDive';
import { ModelLab } from './pages/ModelLab';
import { ReplayStudio } from './pages/ReplayStudio';
import { wsService } from './services/websocket';
import { fetchSnapshots, fetchAlerts } from './services/api';
import { Alert, SymbolSnapshot } from './types';
import { AlertTriangle, X, ArrowRight, ShieldCheck } from 'lucide-react';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'monitor' | 'alerts' | 'deepdive' | 'models' | 'replay'>('monitor');
  const [selectedSymbol, setSelectedSymbol] = useState<string>('BTCUSDT');
  const [snapshots, setSnapshots] = useState<SymbolSnapshot[]>([]);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [isConnected, setIsConnected] = useState<boolean>(true);
  const [unreadAlertCount, setUnreadAlertCount] = useState<number>(0);
  const [toastAlert, setToastAlert] = useState<Alert | null>(null);

  // Initial data loading
  useEffect(() => {
    fetchSnapshots()
      .then((data) => {
        setSnapshots(data);
        if (data.length > 0 && !data.find(s => s.symbol === selectedSymbol)) {
          setSelectedSymbol(data[0].symbol);
        }
      })
      .catch((err) => console.warn('Failed initial snapshots fetch:', err));

    fetchAlerts({ limit: 100 })
      .then((data) => setAlerts(data))
      .catch((err) => console.warn('Failed initial alerts fetch:', err));
  }, []);

  // Real-time WebSocket connection
  useEffect(() => {
    wsService.connect();

    const unsubscribe = wsService.subscribe((msg: { type: string; data: any }) => {
      setIsConnected(true);

      if (msg.type === 'snapshot') {
        const snap = msg.data as SymbolSnapshot;
        setSnapshots((prev) => {
          const idx = prev.findIndex((s) => s.symbol === snap.symbol);
          if (idx >= 0) {
            const next = [...prev];
            next[idx] = snap;
            return next;
          }
          return [...prev, snap];
        });
      } else if (msg.type === 'alert') {
        const alert = msg.data as Alert;
        setAlerts((prev) => [alert, ...prev.slice(0, 199)]);

        if (alert.severity === 'CRITICAL' || alert.severity === 'HIGH') {
          setToastAlert(alert);
          setUnreadAlertCount((prev) => prev + 1);

          setTimeout(() => {
            setToastAlert((curr: Alert | null) => (curr?.alert_id === alert.alert_id ? null : curr));
          }, 8000);
        }
      }
    });

    return () => {
      unsubscribe();
      wsService.disconnect();
    };
  }, []);

  const handleSelectCoin = (symbol: string) => {
    setSelectedSymbol(symbol);
    setActiveTab('deepdive');
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans selection:bg-cyan-500/20 selection:text-cyan-300">
      {/* Top Application Shell Header */}
      <Navbar
        activeTab={activeTab}
        onSelectTab={(tab: string) => {
          setActiveTab(tab as any);
          if (tab === 'alerts') {
            setUnreadAlertCount(0);
          }
        }}
        isConnected={isConnected}
        unreadAlerts={unreadAlertCount}
      />

      {/* Floating High Severity Alert Toast */}
      {toastAlert && (
        <div className="fixed bottom-6 right-6 z-50 max-w-sm sm:max-w-md w-full bg-slate-900/95 backdrop-blur-xl border border-rose-500/40 rounded-xl shadow-2xl shadow-rose-950/40 p-4 transition-all duration-300 animate-slideUp">
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-3">
              <span className="p-2 bg-rose-500/10 text-rose-400 rounded-lg border border-rose-500/20 shrink-0 mt-0.5">
                <AlertTriangle className="w-5 h-5" />
              </span>
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-[10px] font-mono font-bold text-rose-400 uppercase tracking-wider">
                    {toastAlert.severity} SURVEILLANCE ALERT
                  </span>
                  <span className="text-[11px] font-mono text-slate-400">&bull; {toastAlert.symbol}</span>
                </div>
                <div className="text-sm font-bold text-white mt-0.5">
                  Composite Risk: <span className="font-mono text-rose-400">{toastAlert.risk_score.toFixed(1)}/100</span>
                </div>
              </div>
            </div>
            <button
              onClick={() => setToastAlert(null)}
              className="text-slate-400 hover:text-white p-1 rounded transition-colors"
              aria-label="Dismiss alert"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <p className="text-xs text-slate-300 mt-2.5 line-clamp-2 pl-10">
            {(toastAlert.triggers && toastAlert.triggers[0]) ||
              (toastAlert.trigger_reasons && toastAlert.trigger_reasons[0]) ||
              'Abnormal order flow and volume surge detected.'}
          </p>

          <div className="mt-3 flex items-center justify-end gap-2 pl-10">
            <button
              onClick={() => {
                handleSelectCoin(toastAlert.symbol);
                setToastAlert(null);
              }}
              className="px-3 py-1.5 bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold rounded-lg shadow-sm flex items-center gap-1.5 transition-colors"
            >
              <span>Inspect Deep Dive</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Main Viewport Content Area */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
        {activeTab === 'monitor' && (
          <LiveMonitor
            snapshots={snapshots}
            isConnected={isConnected}
            onSelectCoin={handleSelectCoin}
          />
        )}
        {activeTab === 'alerts' && (
          <AlertCenter
            alerts={alerts}
            onSelectCoin={handleSelectCoin}
          />
        )}
        {activeTab === 'deepdive' && (
          <CoinDeepDive
            symbol={selectedSymbol}
            onSelectCoin={handleSelectCoin}
          />
        )}
        {activeTab === 'models' && <ModelLab />}
        {activeTab === 'replay' && <ReplayStudio />}
      </main>

      {/* Global Application Footer */}
      <footer className="border-t border-slate-900 bg-slate-950/80 py-5 text-xs text-slate-500">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-slate-400 font-medium">
            <ShieldCheck className="w-4 h-4 text-cyan-500" />
            <span>CryptoGuard Surveillance Engine</span>
            <span className="text-slate-600">&bull;</span>
            <span className="text-slate-500 text-[11px]">Real-Time Market Anomaly Detection</span>
          </div>
          <div className="text-[11px] text-slate-600 text-center sm:text-right">
            Research & Compliance Analytics &bull; Purged & Embargoed 90m Cross-Validation
          </div>
        </div>
      </footer>
    </div>
  );
};

export default App;
