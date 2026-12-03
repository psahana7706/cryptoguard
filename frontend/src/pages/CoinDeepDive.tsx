import React, { useEffect, useState } from 'react';
import { RiskBadge } from '../components/RiskBadge';
import { fetchCoinDeepDive, fetchSymbols } from '../services/api';
import { Candle, CoinDeepDive as CoinData } from '../types';
import { 
  LineChart, 
  BarChart3, 
  ShieldCheck, 
  AlertCircle, 
  TrendingUp, 
  Clock, 
  Layers,
  ArrowUpRight,
  ArrowDownRight
} from 'lucide-react';

interface CoinDeepDiveProps {
  initialSymbol?: string;
  symbol?: string;
  onSelectCoin?: (symbol: string) => void;
}

export const CoinDeepDive: React.FC<CoinDeepDiveProps> = ({ 
  initialSymbol = 'BTCUSDT', 
  symbol, 
  onSelectCoin 
}) => {
  const [symbols, setSymbols] = useState<string[]>([]);
  const [selectedSymbol, setSelectedSymbol] = useState<string>(symbol || initialSymbol);
  const [data, setData] = useState<CoinData | null>(null);
  const [loading, setLoading] = useState<boolean>(true);

  useEffect(() => {
    if (symbol) {
      setSelectedSymbol(symbol);
    }
  }, [symbol]);

  useEffect(() => {
    fetchSymbols()
      .then((s) => setSymbols(s))
      .catch((e) => console.error(e));
  }, []);

  useEffect(() => {
    if (!selectedSymbol) return;
    setLoading(true);
    fetchCoinDeepDive(selectedSymbol)
      .then((d) => {
        setData(d);
        setLoading(false);
      })
      .catch((e) => {
        console.error(e);
        setLoading(false);
      });
  }, [selectedSymbol]);

  const candles = data?.candles || [];
  const snapshot = data?.snapshot;

  // SVG Candlestick & Volume Chart with Axis Ticks
  const renderCandlestickChart = (candles: Candle[]) => {
    if (!candles || candles.length === 0) {
      return (
        <div className="h-72 flex flex-col items-center justify-center text-slate-500 text-xs gap-2">
          <LineChart className="w-8 h-8 text-slate-600" />
          <span>No historical candle records available for {selectedSymbol}</span>
        </div>
      );
    }

    const width = 860;
    const height = 280;
    const padding = { top: 20, right: 65, bottom: 35, left: 20 };

    const minPrice = Math.min(...candles.map((c) => c.low));
    const maxPrice = Math.max(...candles.map((c) => c.high));
    const priceRange = maxPrice - minPrice || 1;
    const maxVolume = Math.max(...candles.map((c) => c.volume)) || 1;

    const candleWidth = Math.max(2, (width - padding.left - padding.right) / candles.length - 2);

    return (
      <div className="w-full overflow-x-auto">
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full min-w-[600px] h-72 font-mono select-none">
          {/* Horizontal Price Gridlines & Labels */}
          {[0, 0.25, 0.5, 0.75, 1.0].map((frac, i) => {
            const y = padding.top + (1 - frac) * (height - padding.top - padding.bottom);
            const p = minPrice + frac * priceRange;
            return (
              <g key={i}>
                <line
                  x1={padding.left}
                  y1={y}
                  x2={width - padding.right}
                  y2={y}
                  stroke="#1e293b"
                  strokeDasharray="4 4"
                  strokeWidth="0.75"
                />
                <text
                  x={width - padding.right + 8}
                  y={y + 3}
                  textAnchor="start"
                  fill="#64748b"
                  fontSize="9"
                  className="font-mono"
                >
                  ${p < 1 ? p.toFixed(4) : p.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                </text>
              </g>
            );
          })}

          {/* Candlesticks & Volume Bars */}
          {candles.map((c, i) => {
            const x = padding.left + i * ((width - padding.left - padding.right) / candles.length);
            const isUp = c.close >= c.open;
            const color = isUp ? '#10b981' : '#f43f5e';

            const yOpen = padding.top + ((maxPrice - c.open) / priceRange) * (height - padding.top - padding.bottom);
            const yClose = padding.top + ((maxPrice - c.close) / priceRange) * (height - padding.top - padding.bottom);
            const yHigh = padding.top + ((maxPrice - c.high) / priceRange) * (height - padding.top - padding.bottom);
            const yLow = padding.top + ((maxPrice - c.low) / priceRange) * (height - padding.top - padding.bottom);

            const bodyTop = Math.min(yOpen, yClose);
            const bodyHeight = Math.max(2, Math.abs(yClose - yOpen));

            // Volume bar at bottom
            const volHeight = (c.volume / maxVolume) * 45;
            const yVol = height - padding.bottom - volHeight;

            return (
              <g key={c.open_time} className="hover:opacity-80 transition-opacity">
                {/* Volume Bar */}
                <rect
                  x={x}
                  y={yVol}
                  width={candleWidth}
                  height={volHeight}
                  fill={color}
                  opacity="0.2"
                  rx="1"
                />
                {/* Wick */}
                <line 
                  x1={x + candleWidth / 2} 
                  y1={yHigh} 
                  x2={x + candleWidth / 2} 
                  y2={yLow} 
                  stroke={color} 
                  strokeWidth="1" 
                />
                {/* Body */}
                <rect 
                  x={x} 
                  y={bodyTop} 
                  width={candleWidth} 
                  height={bodyHeight} 
                  fill={color} 
                  rx="1" 
                />
              </g>
            );
          })}

          {/* Time axis label */}
          <text 
            x={width - padding.right} 
            y={height - 10} 
            textAnchor="end" 
            fill="#64748b" 
            fontSize="9"
          >
            Chronological 1-Minute Horizon
          </text>
        </svg>
      </div>
    );
  };

  return (
    <div className="space-y-6">
      {/* Top Header & Asset Overview Bar */}
      <div className="bg-slate-900/80 backdrop-blur-md border border-slate-800/80 rounded-xl p-5 shadow-sm flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        {/* Coin Selector & Price */}
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Asset:</span>
            <select
              value={selectedSymbol}
              onChange={(e) => setSelectedSymbol(e.target.value)}
              className="bg-slate-950 border border-slate-700/80 rounded-lg px-3 py-1.5 font-mono font-bold text-sm text-cyan-300 focus:outline-none focus:border-cyan-500 shadow-sm transition-colors cursor-pointer"
            >
              {symbols.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>

          {snapshot && (
            <div className="flex items-center gap-3 pl-2 sm:border-l border-slate-800">
              <span className="font-mono text-2xl font-bold text-white tracking-tight">
                ${snapshot.price < 1 ? snapshot.price.toFixed(4) : snapshot.price.toLocaleString(undefined, { minimumFractionDigits: 2 })}
              </span>
              <RiskBadge score={snapshot.risk_score} severity={snapshot.severity} size="md" />
            </div>
          )}
        </div>

        {/* Dynamic Metric Pills */}
        {snapshot && (
          <div className="flex items-center gap-4 sm:gap-6 text-xs font-mono flex-wrap">
            <div className="bg-slate-950 px-3 py-1.5 rounded-lg border border-slate-800">
              <span className="text-slate-500 block text-[9px] uppercase">1m Return</span>
              <div className="flex items-center gap-1">
                {snapshot.return_1m >= 0 ? (
                  <ArrowUpRight className="w-3.5 h-3.5 text-emerald-400" />
                ) : (
                  <ArrowDownRight className="w-3.5 h-3.5 text-rose-400" />
                )}
                <span className={`font-bold ${snapshot.return_1m >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                  {snapshot.return_1m >= 0 ? '+' : ''}{(snapshot.return_1m * 100).toFixed(2)}%
                </span>
              </div>
            </div>

            <div className="bg-slate-950 px-3 py-1.5 rounded-lg border border-slate-800">
              <span className="text-slate-500 block text-[9px] uppercase">5m Return</span>
              <div className="flex items-center gap-1">
                {snapshot.return_5m >= 0 ? (
                  <ArrowUpRight className="w-3.5 h-3.5 text-emerald-400" />
                ) : (
                  <ArrowDownRight className="w-3.5 h-3.5 text-rose-400" />
                )}
                <span className={`font-bold ${snapshot.return_5m >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                  {snapshot.return_5m >= 0 ? '+' : ''}{(snapshot.return_5m * 100).toFixed(2)}%
                </span>
              </div>
            </div>

            <div className="bg-slate-950 px-3 py-1.5 rounded-lg border border-slate-800">
              <span className="text-slate-500 block text-[9px] uppercase">Volume Spike</span>
              <span className="text-amber-400 font-bold block mt-0.5">
                {snapshot.volume_spike_ratio.toFixed(1)}x baseline
              </span>
            </div>
          </div>
        )}
      </div>

      {/* Main Interactive Candlestick Chart */}
      <div className="bg-slate-900/80 backdrop-blur-md border border-slate-800/80 rounded-xl p-5 shadow-sm space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
          <div>
            <div className="flex items-center gap-2">
              <h3 className="text-sm font-bold text-white uppercase tracking-wider">
                {selectedSymbol} 1-Minute OHLCV & Volume Overlay
              </h3>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-cyan-950/60 text-cyan-400 border border-cyan-800/40">
                Live Window
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-0.5">
              Causal time-series: Green/Red candle bodies with volume magnitude bars
            </p>
          </div>
          <span className="text-xs text-slate-400 font-mono">
            {candles.length} candles in buffer
          </span>
        </div>

        {loading ? (
          <div className="h-72 flex items-center justify-center text-xs text-slate-500 font-mono">
            Loading candlestick stream...
          </div>
        ) : (
          renderCandlestickChart(candles)
        )}
      </div>

      {/* Multi-Model Consensus & Feature Attribution Panels */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Model Consensus Progress Bars */}
        <div className="bg-slate-900/80 backdrop-blur-md border border-slate-800/80 rounded-xl p-5 shadow-sm space-y-4">
          <div className="border-b border-slate-800/80 pb-3">
            <h3 className="text-sm font-bold text-white uppercase tracking-wider">
              Detector Model Consensus
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Individual model anomaly probability and reconstruction activations
            </p>
          </div>

          <div className="space-y-3.5">
            {data?.model_scores &&
              Object.entries(data.model_scores).map(([name, score]) => {
                const pct = Math.round(score * 100);
                const isHigh = score >= 0.70;
                return (
                  <div key={name} className="space-y-1.5">
                    <div className="flex justify-between text-xs font-mono">
                      <span className="text-slate-300 capitalize font-medium">
                        {name.replace('_', ' ')}
                      </span>
                      <span className={isHigh ? 'text-orange-400 font-bold' : 'text-slate-400'}>
                        {pct}% ({score.toFixed(3)})
                      </span>
                    </div>
                    <div className="w-full bg-slate-950 rounded-full h-2 overflow-hidden border border-slate-800">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${
                          score >= 0.85
                            ? 'bg-rose-500'
                            : score >= 0.70
                            ? 'bg-orange-500'
                            : score >= 0.50
                            ? 'bg-amber-500'
                            : 'bg-cyan-500'
                        }`}
                        style={{ width: `${Math.max(4, pct)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
          </div>
        </div>

        {/* Feature Triggers & Anomaly Attributions */}
        <div className="bg-slate-900/80 backdrop-blur-md border border-slate-800/80 rounded-xl p-5 shadow-sm space-y-4">
          <div className="border-b border-slate-800/80 pb-3">
            <h3 className="text-sm font-bold text-white uppercase tracking-wider">
              Trigger Attribution & Reasons
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Explainable feature anomalies driving the current composite score
            </p>
          </div>

          {snapshot?.triggers && snapshot.triggers.length > 0 ? (
            <ul className="space-y-2 text-xs">
              {snapshot.triggers.map((t, i) => (
                <li 
                  key={i} 
                  className="p-3 rounded-lg bg-slate-950/80 border border-slate-800 text-slate-200 flex items-start gap-2.5"
                >
                  <span className="text-cyan-400 font-bold text-sm leading-none mt-0.5">&bull;</span>
                  <span className="font-sans leading-relaxed">{t}</span>
                </li>
              ))}
            </ul>
          ) : (
            <div className="p-8 text-center text-xs text-slate-500 flex flex-col items-center justify-center gap-2">
              <ShieldCheck className="w-7 h-7 text-emerald-500/60" />
              <span className="font-medium text-slate-300">Stationary Regime</span>
              <span>No anomaly triggers active for this asset. Market metrics conform to baseline distribution.</span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
