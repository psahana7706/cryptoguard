import React, { useState } from 'react';
import { RiskBadge } from '../components/RiskBadge';
import { Alert } from '../types';
import { 
  AlertTriangle, 
  Search, 
  Filter, 
  ArrowRight, 
  Clock, 
  ShieldAlert,
  SlidersHorizontal,
  CheckCircle2
} from 'lucide-react';

interface AlertCenterProps {
  alerts: Alert[];
  onSelectCoin: (symbol: string) => void;
}

export const AlertCenter: React.FC<AlertCenterProps> = ({ alerts, onSelectCoin }) => {
  const [selectedSeverity, setSelectedSeverity] = useState<string>('ALL');
  const [searchTerm, setSearchTerm] = useState<string>('');
  const [showSuppressed, setShowSuppressed] = useState<boolean>(false);

  const filtered = alerts.filter((a) => {
    if (!showSuppressed && a.is_suppressed) return false;
    if (selectedSeverity !== 'ALL' && a.severity !== selectedSeverity) return false;
    if (searchTerm && !a.symbol.toLowerCase().includes(searchTerm.toLowerCase())) return false;
    return true;
  });

  const criticalCount = alerts.filter((a) => a.severity === 'CRITICAL').length;
  const highCount = alerts.filter((a) => a.severity === 'HIGH').length;
  const mediumCount = alerts.filter((a) => a.severity === 'MEDIUM').length;
  const lowCount = alerts.filter((a) => a.severity === 'LOW').length;

  const getBorderColor = (sev: string) => {
    switch (sev) {
      case 'CRITICAL':
        return 'border-l-rose-500';
      case 'HIGH':
        return 'border-l-orange-500';
      case 'MEDIUM':
        return 'border-l-amber-500';
      case 'LOW':
        return 'border-l-cyan-500';
      default:
        return 'border-l-emerald-500';
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Header & Metrics Banner */}
      <div className="bg-slate-900/80 backdrop-blur-md border border-slate-800/80 rounded-xl p-5 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2.5">
            <span className="p-2 rounded-lg bg-rose-500/10 text-rose-400 border border-rose-500/20">
              <ShieldAlert className="w-5 h-5" />
            </span>
            <div>
              <h1 className="text-base sm:text-lg font-bold text-white uppercase tracking-wider">
                Surveillance Alert Center
              </h1>
              <p className="text-xs text-slate-400">
                Audited anomaly detections, temporal cooldown suppression, and multi-model consensus
              </p>
            </div>
          </div>
        </div>

        {/* Quick Severity Counters */}
        <div className="flex items-center gap-2 flex-wrap">
          <div className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-xs font-mono">
            <span className="text-slate-400">Total: </span>
            <span className="font-bold text-white">{alerts.length}</span>
          </div>
          <div className="px-3 py-1.5 rounded-lg bg-rose-950/40 border border-rose-800/40 text-xs font-mono text-rose-300">
            <span>Critical: </span>
            <span className="font-bold">{criticalCount}</span>
          </div>
          <div className="px-3 py-1.5 rounded-lg bg-orange-950/40 border border-orange-800/40 text-xs font-mono text-orange-300">
            <span>High: </span>
            <span className="font-bold">{highCount}</span>
          </div>
        </div>
      </div>

      {/* Filter Controls Toolbar */}
      <div className="bg-slate-900/80 backdrop-blur-md border border-slate-800/80 rounded-xl p-4 flex flex-col lg:flex-row items-stretch lg:items-center justify-between gap-3 shadow-sm">
        {/* Severity Selector Pills */}
        <div className="flex items-center gap-1.5 overflow-x-auto pb-1 lg:pb-0 text-xs font-medium">
          <button
            onClick={() => setSelectedSeverity('ALL')}
            className={`px-3 py-1.5 rounded-lg transition-colors whitespace-nowrap ${
              selectedSeverity === 'ALL'
                ? 'bg-slate-800 text-white font-semibold border border-slate-700/80 shadow-xs'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40'
            }`}
          >
            All ({alerts.length})
          </button>
          <button
            onClick={() => setSelectedSeverity('CRITICAL')}
            className={`px-3 py-1.5 rounded-lg transition-colors whitespace-nowrap ${
              selectedSeverity === 'CRITICAL'
                ? 'bg-rose-950/80 text-rose-300 font-semibold border border-rose-800/60'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40'
            }`}
          >
            Critical ({criticalCount})
          </button>
          <button
            onClick={() => setSelectedSeverity('HIGH')}
            className={`px-3 py-1.5 rounded-lg transition-colors whitespace-nowrap ${
              selectedSeverity === 'HIGH'
                ? 'bg-orange-950/80 text-orange-300 font-semibold border border-orange-800/60'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40'
            }`}
          >
            High ({highCount})
          </button>
          <button
            onClick={() => setSelectedSeverity('MEDIUM')}
            className={`px-3 py-1.5 rounded-lg transition-colors whitespace-nowrap ${
              selectedSeverity === 'MEDIUM'
                ? 'bg-amber-950/80 text-amber-300 font-semibold border border-amber-800/60'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40'
            }`}
          >
            Medium ({mediumCount})
          </button>
          <button
            onClick={() => setSelectedSeverity('LOW')}
            className={`px-3 py-1.5 rounded-lg transition-colors whitespace-nowrap ${
              selectedSeverity === 'LOW'
                ? 'bg-cyan-950/80 text-cyan-300 font-semibold border border-cyan-800/60'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/40'
            }`}
          >
            Low ({lowCount})
          </button>
        </div>

        {/* Search & Cooldown Toggle */}
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative flex-1 sm:w-56">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              placeholder="Filter by symbol..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="w-full bg-slate-950 border border-slate-800 rounded-lg pl-8 pr-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-500 transition-colors"
            />
          </div>

          <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer bg-slate-950 px-3 py-1.5 rounded-lg border border-slate-800 select-none">
            <input
              type="checkbox"
              checked={showSuppressed}
              onChange={(e) => setShowSuppressed(e.target.checked)}
              className="rounded bg-slate-900 border-slate-700 text-cyan-500 focus:ring-0"
            />
            <span className="text-[11px] font-medium">Include Cooldowns</span>
          </label>
        </div>
      </div>

      {/* Alert Ledger Cards */}
      <div className="bg-slate-900/80 backdrop-blur-md border border-slate-800/80 rounded-xl overflow-hidden shadow-sm">
        {filtered.length === 0 ? (
          <div className="p-12 text-center text-slate-500 text-sm flex flex-col items-center justify-center gap-2">
            <CheckCircle2 className="w-8 h-8 text-slate-600 mb-1" />
            <span className="font-medium text-slate-300">No alerts matching filter criteria</span>
            <span className="text-xs text-slate-500">
              No anomaly events recorded under the current severity and symbol thresholds.
            </span>
          </div>
        ) : (
          <div className="divide-y divide-slate-800/80">
            {filtered.map((alert) => {
              const dateObj = new Date(alert.timestamp_ms);
              const timeStr = dateObj.toLocaleTimeString([], { hour12: false });
              const dateStr = dateObj.toLocaleDateString();

              return (
                <div
                  key={alert.alert_id}
                  className={`p-4 sm:p-5 transition-colors hover:bg-slate-800/40 border-l-4 ${getBorderColor(
                    alert.severity
                  )} flex flex-col lg:flex-row items-start lg:items-center justify-between gap-4 ${
                    alert.is_suppressed ? 'opacity-65 bg-slate-950/40' : ''
                  }`}
                >
                  {/* Left: Badge, Symbol, Time, ID */}
                  <div className="flex items-start sm:items-center gap-3.5 min-w-[240px]">
                    <RiskBadge score={alert.risk_score} severity={alert.severity} size="md" />
                    <div>
                      <div className="flex items-center gap-2">
                        <button
                          onClick={() => onSelectCoin(alert.symbol)}
                          className="font-mono font-bold text-sm text-cyan-300 hover:text-cyan-200 hover:underline transition-colors"
                        >
                          {alert.symbol}
                        </button>
                        {alert.is_suppressed && (
                          <span className="text-[9px] font-mono uppercase px-1.5 py-0.5 rounded bg-amber-950/60 text-amber-400 border border-amber-800/40">
                            {alert.suppression_reason || 'Suppressed'}
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-2 text-[11px] text-slate-400 font-mono mt-0.5">
                        <Clock className="w-3 h-3 text-slate-500" />
                        <span>{dateStr} {timeStr} UTC</span>
                        <span className="text-slate-600">&bull;</span>
                        <span className="text-slate-500 text-[10px]">ID: {alert.alert_id.slice(-8)}</span>
                      </div>
                    </div>
                  </div>

                  {/* Middle: Triggers & Reasoning */}
                  <div className="flex-1 max-w-2xl w-full">
                    <ul className="space-y-1 text-xs text-slate-300 font-sans">
                      {alert.triggers.map((t, idx) => (
                        <li key={idx} className="flex items-start gap-2">
                          <span className="text-cyan-400 font-bold mt-0.5 text-xs">&bull;</span>
                          <span className="text-slate-200">{t}</span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  {/* Right: Detector Agreement & Deep Dive Audit */}
                  <div className="flex items-center justify-between lg:justify-end gap-4 w-full lg:w-auto pt-2 lg:pt-0 border-t lg:border-t-0 border-slate-800/60">
                    <div className="text-left lg:text-right">
                      <div className="text-[10px] font-semibold uppercase text-slate-500 tracking-wider mb-1">
                        Consensus
                      </div>
                      <div className="flex items-center gap-1 text-[10px] font-mono">
                        {Object.entries(alert.model_agreement).map(([name, score]) => (
                          <span
                            key={name}
                            title={`${name}: ${(score * 100).toFixed(0)}%`}
                            className={`px-1.5 py-0.5 rounded border ${
                              score >= 0.70
                                ? 'bg-orange-950/80 text-orange-400 border-orange-800/40 font-bold'
                                : 'bg-slate-950 text-slate-400 border-slate-800'
                            }`}
                          >
                            {name.charAt(0).toUpperCase()}:{(score * 100).toFixed(0)}
                          </span>
                        ))}
                      </div>
                    </div>

                    <button
                      onClick={() => onSelectCoin(alert.symbol)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-cyan-400 hover:text-cyan-300 text-xs font-semibold rounded-lg border border-slate-700/80 shadow-xs transition-colors shrink-0"
                    >
                      <span>Audit</span>
                      <ArrowRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
