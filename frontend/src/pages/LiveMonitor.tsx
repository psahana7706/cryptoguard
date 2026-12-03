import React, { useState } from 'react';
import { RiskBadge } from '../components/RiskBadge';
import { MetricCard } from '../components/MetricCard';
import { SymbolSnapshot } from '../types';
import { 
  Layers, 
  AlertTriangle, 
  TrendingUp, 
  Activity, 
  Search, 
  ArrowRight,
  Filter,
  CheckCircle2,
  Clock
} from 'lucide-react';

interface LiveMonitorProps {
  snapshots: SymbolSnapshot[];
  onSelectCoin: (symbol: string) => void;
  isConnected: boolean;
}

export const LiveMonitor: React.FC<LiveMonitorProps> = ({
  snapshots,
  onSelectCoin,
  isConnected,
}) => {
  const [searchTerm, setSearchTerm] = useState('');
  const [severityFilter, setSeverityFilter] = useState<'ALL' | 'ANOMALIES' | 'NORMAL'>('ALL');

  // Sort by risk score descending
  const sorted = [...snapshots].sort((a, b) => b.risk_score - a.risk_score);
  
  const filtered = sorted.filter((s) => {
    const matchesSearch = s.symbol.toLowerCase().includes(searchTerm.toLowerCase());
    if (!matchesSearch) return false;
    if (severityFilter === 'ANOMALIES') {
      return s.severity === 'CRITICAL' || s.severity === 'HIGH' || s.severity === 'MEDIUM';
    }
    if (severityFilter === 'NORMAL') {
      return s.severity === 'NORMAL' || s.severity === 'LOW';
    }
    return true;
  });

  const criticalCount = snapshots.filter((s) => s.severity === 'CRITICAL' || s.severity === 'HIGH').length;
  const maxRisk = snapshots.length > 0 ? Math.max(...snapshots.map((s) => s.risk_score)) : 0;

  return (
    <div className="space-y-6">
      {/* 4 Summary Metric Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          title="Monitored Pairs"
          value={snapshots.length}
          subtitle="Real-time SPOT 1m feed"
          icon={Layers}
          badgeText="Binance Spot"
          badgeVariant="cyan"
          valueColor="text-white"
        />

        <MetricCard
          title="Active Anomalies"
          value={criticalCount}
          subtitle="Score &ge; 75 (High / Critical)"
          icon={AlertTriangle}
          badgeText={criticalCount > 0 ? "Elevated" : "Nominal"}
          badgeVariant={criticalCount > 0 ? "rose" : "emerald"}
          valueColor={criticalCount > 0 ? "text-rose-400" : "text-emerald-400"}
        />

        <MetricCard
          title="Peak Market Risk"
          value={`${maxRisk.toFixed(1)}`}
          subtitle="Composite multi-model index"
          icon={TrendingUp}
          badgeText="0–100 Scale"
          badgeVariant={maxRisk >= 75 ? "rose" : maxRisk >= 50 ? "amber" : "cyan"}
          valueColor={maxRisk >= 75 ? "text-rose-400" : maxRisk >= 50 ? "text-amber-400" : "text-cyan-300"}
        />

        <MetricCard
          title="Stream Ingestion"
          value={isConnected ? "ACTIVE" : "OFFLINE"}
          subtitle="1-minute candle cadence"
          icon={Activity}
          badgeText={isConnected ? "Streaming" : "Standby"}
          badgeVariant={isConnected ? "emerald" : "rose"}
          valueColor={isConnected ? "text-emerald-400" : "text-rose-400"}
        />
      </div>

      {/* Main Ledger Panel */}
      <div className="bg-slate-900/80 backdrop-blur-md border border-slate-800/80 rounded-xl overflow-hidden shadow-sm">
        {/* Section Header & Search Toolbar */}
        <div className="p-4 sm:p-5 border-b border-slate-800/80 flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-sm sm:text-base font-bold text-white uppercase tracking-wider">
                Live Market Surveillance Ledger
              </h2>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-400 border border-slate-700/60">
                {filtered.length} of {snapshots.length} Assets
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-0.5">
              Ranked continuously by calibrated multi-model risk index (0–100)
            </p>
          </div>

          {/* Search & Quick Filters */}
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="relative flex-1 sm:w-60">
              <Search className="w-3.5 h-3.5 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                placeholder="Filter by symbol (e.g. BTC)..."
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className="w-full bg-slate-950 border border-slate-800 rounded-lg pl-8 pr-3 py-1.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-cyan-500 transition-colors"
              />
            </div>

            <div className="flex items-center bg-slate-950 p-1 rounded-lg border border-slate-800 text-xs">
              <button
                onClick={() => setSeverityFilter('ALL')}
                className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors ${
                  severityFilter === 'ALL'
                    ? 'bg-slate-800 text-white font-semibold shadow-xs'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                All
              </button>
              <button
                onClick={() => setSeverityFilter('ANOMALIES')}
                className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors ${
                  severityFilter === 'ANOMALIES'
                    ? 'bg-rose-950/80 text-rose-300 font-semibold border border-rose-800/50'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Anomalies
              </button>
              <button
                onClick={() => setSeverityFilter('NORMAL')}
                className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors ${
                  severityFilter === 'NORMAL'
                    ? 'bg-slate-800 text-white font-semibold shadow-xs'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                Normal
              </button>
            </div>
          </div>
        </div>

        {/* Empty State */}
        {filtered.length === 0 ? (
          <div className="p-12 text-center text-slate-500 text-sm flex flex-col items-center justify-center gap-2">
            <Activity className="w-8 h-8 text-slate-600 mb-1" />
            <span className="font-medium text-slate-400">No market data available</span>
            <span className="text-xs text-slate-500">
              Start historical replay in Replay Studio or verify backend WebSocket stream.
            </span>
          </div>
        ) : (
          <>
            {/* Desktop / Tablet Table View (hidden on small mobile) */}
            <div className="hidden md:block overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="bg-slate-950/60 text-[11px] uppercase tracking-wider text-slate-400 border-b border-slate-800/80 font-mono">
                    <th className="py-3 px-4 font-semibold">Symbol</th>
                    <th className="py-3 px-4 font-semibold text-right">Price (USD)</th>
                    <th className="py-3 px-4 font-semibold text-right">1m Return</th>
                    <th className="py-3 px-4 font-semibold text-right">5m Return</th>
                    <th className="py-3 px-4 font-semibold text-center">Volume Spike</th>
                    <th className="py-3 px-4 font-semibold">Risk Index</th>
                    <th className="py-3 px-4 font-semibold">Detector Consensus</th>
                    <th className="py-3 px-4 font-semibold">Primary Trigger</th>
                    <th className="py-3 px-4 font-semibold text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 text-xs">
                  {filtered.map((row) => {
                    const ret1mPositive = row.return_1m >= 0;
                    const ret5mPositive = row.return_5m >= 0;

                    return (
                      <tr
                        key={row.symbol}
                        onClick={() => onSelectCoin(row.symbol)}
                        className="hover:bg-slate-800/40 cursor-pointer transition-colors group"
                      >
                        <td className="py-3 px-4 font-bold font-mono text-cyan-300 group-hover:text-cyan-200">
                          {row.symbol}
                        </td>
                        <td className="py-3 px-4 font-mono font-medium text-slate-200 text-right">
                          ${row.price < 1.0 ? row.price.toFixed(4) : row.price.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                        </td>
                        <td className={`py-3 px-4 font-mono font-semibold text-right ${ret1mPositive ? 'text-emerald-400' : 'text-rose-400'}`}>
                          {ret1mPositive ? '+' : ''}{(row.return_1m * 100).toFixed(2)}%
                        </td>
                        <td className={`py-3 px-4 font-mono font-semibold text-right ${ret5mPositive ? 'text-emerald-400' : 'text-rose-400'}`}>
                          {ret5mPositive ? '+' : ''}{(row.return_5m * 100).toFixed(2)}%
                        </td>
                        <td className="py-3 px-4 text-center font-mono">
                          <span className={`inline-block px-2 py-0.5 rounded text-[11px] font-medium ${
                            row.volume_spike_ratio >= 3.0 
                              ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30 font-bold' 
                              : 'text-slate-400 bg-slate-800/50'
                          }`}>
                            {row.volume_spike_ratio.toFixed(1)}x
                          </span>
                        </td>
                        <td className="py-3 px-4">
                          <RiskBadge score={row.risk_score} severity={row.severity} size="sm" />
                        </td>
                        <td className="py-3 px-4">
                          <div className="flex items-center gap-1.5 text-[10px] font-mono">
                            {Object.entries(row.model_agreement).map(([mod, sc]) => {
                              const initial = mod.charAt(0).toUpperCase();
                              const isElevated = sc >= 0.70;
                              return (
                                <span
                                  key={mod}
                                  title={`${mod}: ${(sc * 100).toFixed(0)}%`}
                                  className={`px-1.5 py-0.5 rounded border ${
                                    isElevated
                                      ? 'bg-orange-950/80 text-orange-400 border-orange-800/50 font-bold'
                                      : 'bg-slate-950 text-slate-400 border-slate-800'
                                  }`}
                                >
                                  {initial}:{(sc * 100).toFixed(0)}
                                </span>
                              );
                            })}
                          </div>
                        </td>
                        <td className="py-3 px-4 text-slate-300 max-w-xs truncate" title={row.triggers.join('; ')}>
                          {row.triggers.length > 0 ? row.triggers[0] : 'Normal stationary trading'}
                        </td>
                        <td className="py-3 px-4 text-right">
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              onSelectCoin(row.symbol);
                            }}
                            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[11px] text-cyan-400 font-semibold border border-slate-700/80 transition-colors shadow-xs"
                          >
                            <span>Audit</span>
                            <ArrowRight className="w-3 h-3" />
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Mobile Responsive Cards View (shown on screens < 768px) */}
            <div className="md:hidden divide-y divide-slate-800/80">
              {filtered.map((row) => {
                const ret1mPositive = row.return_1m >= 0;
                const ret5mPositive = row.return_5m >= 0;

                return (
                  <div
                    key={row.symbol}
                    onClick={() => onSelectCoin(row.symbol)}
                    className="p-4 space-y-3 hover:bg-slate-800/30 transition-colors cursor-pointer"
                  >
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <span className="font-bold font-mono text-cyan-300 text-sm">
                          {row.symbol}
                        </span>
                        <RiskBadge score={row.risk_score} severity={row.severity} size="sm" />
                      </div>
                      <span className="font-mono font-bold text-sm text-white">
                        ${row.price < 1.0 ? row.price.toFixed(4) : row.price.toLocaleString(undefined, { minimumFractionDigits: 2 })}
                      </span>
                    </div>

                    <div className="grid grid-cols-3 gap-2 text-[11px] font-mono bg-slate-950/60 p-2 rounded-lg border border-slate-800/60">
                      <div>
                        <span className="text-slate-500 block text-[9px] uppercase">1m Ret</span>
                        <span className={`font-semibold ${ret1mPositive ? 'text-emerald-400' : 'text-rose-400'}`}>
                          {ret1mPositive ? '+' : ''}{(row.return_1m * 100).toFixed(2)}%
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-500 block text-[9px] uppercase">5m Ret</span>
                        <span className={`font-semibold ${ret5mPositive ? 'text-emerald-400' : 'text-rose-400'}`}>
                          {ret5mPositive ? '+' : ''}{(row.return_5m * 100).toFixed(2)}%
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-500 block text-[9px] uppercase">Vol Spike</span>
                        <span className="text-amber-400 font-semibold">{row.volume_spike_ratio.toFixed(1)}x</span>
                      </div>
                    </div>

                    <div className="flex items-center justify-between text-xs text-slate-400 pt-1">
                      <span className="truncate max-w-[200px]">
                        {row.triggers.length > 0 ? row.triggers[0] : 'Normal regime'}
                      </span>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          onSelectCoin(row.symbol);
                        }}
                        className="text-cyan-400 font-semibold text-[11px] flex items-center gap-1 hover:underline"
                      >
                        Deep Dive &rarr;
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </>
        )}
      </div>
    </div>
  );
};
