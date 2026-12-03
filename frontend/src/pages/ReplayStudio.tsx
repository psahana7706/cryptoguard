import React, { useEffect, useState, useRef } from 'react';
import { api } from '../services/api';
import { ReplayStatus, ReplayStartRequest } from '../types';
import { 
  PlayCircle, 
  StopCircle, 
  CheckCircle2, 
  Database, 
  Sliders, 
  Activity, 
  Info, 
  Gauge, 
  RotateCcw,
  Sparkles,
  Layers
} from 'lucide-react';

export const ReplayStudio: React.FC = () => {
  const [status, setStatus] = useState<ReplayStatus>({
    is_running: false,
    speed_multiplier: 10,
    current_index: 0,
    total_candles: 0,
    progress_percent: 0,
    current_symbol: '',
  });

  const [selectedDataset, setSelectedDataset] = useState<string>('btcusdt_1m.csv');
  const [symbol, setSymbol] = useState<string>('BTCUSDT');
  const [speedMultiplier, setSpeedMultiplier] = useState<number>(30);
  const [loop, setLoop] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [message, setMessage] = useState<{ text: string; type: 'success' | 'error' | 'info' } | null>(null);

  const pollIntervalRef = useRef<number | null>(null);

  // Poll status periodically
  const fetchStatus = async () => {
    try {
      const data = await api.getReplayStatus();
      setStatus(data);
    } catch (err: any) {
      // Replay server might be starting or quiet
    }
  };

  useEffect(() => {
    fetchStatus();
    pollIntervalRef.current = window.setInterval(fetchStatus, 1000);
    return () => {
      if (pollIntervalRef.current) clearInterval(pollIntervalRef.current);
    };
  }, []);

  const handleStart = async () => {
    setLoading(true);
    setMessage(null);
    try {
      const req: ReplayStartRequest = {
        dataset_file: selectedDataset,
        speed_multiplier: speedMultiplier,
        symbol: symbol,
        loop: loop
      };
      const res = await api.startReplay(req);
      setMessage({ text: res.message || 'Replay simulation initiated successfully.', type: 'success' });
      await fetchStatus();
    } catch (err: any) {
      setMessage({ text: err.response?.data?.detail || err.message || 'Failed to start replay', type: 'error' });
    } finally {
      setLoading(false);
    }
  };

  const handleStop = async () => {
    setLoading(true);
    setMessage(null);
    try {
      const res = await api.stopReplay();
      setMessage({ text: res.message || 'Replay simulation stopped.', type: 'info' });
      await fetchStatus();
    } catch (err: any) {
      setMessage({ text: err.response?.data?.detail || err.message || 'Failed to stop replay', type: 'error' });
    } finally {
      setLoading(false);
    }
  };

  const isRunning = Boolean(status.is_running || status.active);
  const currentSpeed = status.speed_multiplier ?? status.speed ?? 10;
  const currentProgress = status.progress_percent ?? status.progress_pct ?? 0;
  const candlesProcessed = status.current_index ?? status.candles_replayed ?? 0;

  const datasets = [
    {
      id: 'btcusdt_1m.csv',
      name: 'BTCUSDT — Real Binance SPOT Public Data (Processed)',
      tag: 'Real Archive',
      description: 'Official Binance Public Data archive (data.binance.vision). Real 1m OHLCV SPOT klines with microsecond-to-UTC normalized timestamps.',
      defaultSymbol: 'BTCUSDT',
      recommendedSpeed: 60
    },
    {
      id: 'ethusdt_1m.csv',
      name: 'ETHUSDT — Real Binance SPOT Public Data (Processed)',
      tag: 'Real Archive',
      description: 'Official Binance Public Data archive (data.binance.vision). Real 1m OHLCV SPOT klines for Ethereum, normalized and deduplicated.',
      defaultSymbol: 'ETHUSDT',
      recommendedSpeed: 60
    },
    {
      id: 'sample_pump_candidate_1m.csv',
      name: 'PUMPUSDT — Coordinated Surge & Dump Scenario (Synthetic Test)',
      tag: 'Bench Test',
      description: '1,440 candles (24h) containing quiet accumulation, explosive 12.4% run-up + 4.8x volume surge, followed by sharp dump reversal.',
      defaultSymbol: 'PUMPUSDT',
      recommendedSpeed: 30
    },
    {
      id: 'sample_btcusdt_1m.csv',
      name: 'BTCUSDT — Baseline Control Corpus',
      tag: 'Control Corpus',
      description: '1,440 candles of Binance 1m BTC/USDT price action. High liquidity, organic volatility spikes, benchmark control.',
      defaultSymbol: 'BTCUSDT',
      recommendedSpeed: 60
    }
  ];

  return (
    <div className="space-y-6">
      {/* Top Header Banner */}
      <div className="bg-slate-900/80 backdrop-blur-md border border-slate-800/80 rounded-xl p-5 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="p-2.5 bg-emerald-500/10 text-emerald-400 rounded-lg border border-emerald-500/20">
            <PlayCircle className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-base sm:text-lg font-bold text-white uppercase tracking-wider">
              Deterministic Historical Replay Studio
            </h1>
            <p className="text-xs text-slate-400 mt-0.5">
              Replay historical candle series at variable clock speeds through the streaming feature and ML pipeline
            </p>
          </div>
        </div>

        <div>
          {isRunning ? (
            <span className="px-3 py-1.5 rounded-lg text-xs font-mono font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 flex items-center gap-2">
              <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse"></span>
              REPLAY ACTIVE ({currentSpeed}x)
            </span>
          ) : (
            <span className="px-3 py-1.5 rounded-lg text-xs font-mono font-medium bg-slate-950 text-slate-400 border border-slate-800">
              REPLAYER STANDBY
            </span>
          )}
        </div>
      </div>

      {message && (
        <div
          className={`p-4 rounded-xl border text-xs flex items-center justify-between shadow-xs ${
            message.type === 'success'
              ? 'bg-emerald-950/40 border-emerald-800/60 text-emerald-300'
              : message.type === 'error'
              ? 'bg-rose-950/40 border-rose-800/60 text-rose-300'
              : 'bg-cyan-950/40 border-cyan-800/60 text-cyan-300'
          }`}
        >
          <div className="flex items-center gap-2">
            <Info className="w-4 h-4 shrink-0" />
            <span>{message.text}</span>
          </div>
          <button onClick={() => setMessage(null)} className="text-xs hover:underline opacity-80 font-mono ml-3">
            Dismiss
          </button>
        </div>
      )}

      {/* Main Grid: Controls & Status */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Controls Column (2 cols) */}
        <div className="lg:col-span-2 space-y-6">
          {/* Step 1: Dataset Selection */}
          <div className="bg-slate-900/80 backdrop-blur-md border border-slate-800/80 rounded-xl p-5 shadow-sm space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
              <h2 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                <Database className="w-4 h-4 text-cyan-400" />
                <span>1. Select Historical Dataset</span>
              </h2>
              <span className="text-[10px] font-mono text-slate-500">4 Verified Corpora</span>
            </div>

            <div className="space-y-2.5">
              {datasets.map((ds) => {
                const isSelected = selectedDataset === ds.id;
                return (
                  <div
                    key={ds.id}
                    onClick={() => {
                      if (!isRunning) {
                        setSelectedDataset(ds.id);
                        setSymbol(ds.defaultSymbol);
                        setSpeedMultiplier(ds.recommendedSpeed);
                      }
                    }}
                    className={`p-3.5 rounded-lg border transition-all cursor-pointer ${
                      isSelected
                        ? 'bg-cyan-950/30 border-cyan-500/60 shadow-xs'
                        : 'bg-slate-950/60 border-slate-800/80 hover:border-slate-700'
                    } ${isRunning ? 'opacity-60 cursor-not-allowed' : ''}`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        {isSelected && <CheckCircle2 className="w-4 h-4 text-cyan-400 shrink-0" />}
                        <span className={`font-semibold text-xs ${isSelected ? 'text-cyan-200' : 'text-slate-200'}`}>
                          {ds.name}
                        </span>
                      </div>
                      <span className="text-[10px] font-mono text-cyan-400 bg-cyan-950/80 px-2 py-0.5 rounded border border-cyan-800/40 shrink-0">
                        {ds.tag}
                      </span>
                    </div>
                    <p className="text-[11px] text-slate-400 mt-1 pl-6 leading-relaxed">
                      {ds.description}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Step 2: Simulation Rate & Parameters */}
          <div className="bg-slate-900/80 backdrop-blur-md border border-slate-800/80 rounded-xl p-5 shadow-sm space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
              <h2 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
                <Sliders className="w-4 h-4 text-cyan-400" />
                <span>2. Simulation Parameters</span>
              </h2>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label className="text-xs font-semibold text-slate-300">
                    Playback Clock Rate:
                  </label>
                  <span className="text-cyan-400 font-mono font-bold text-xs bg-slate-950 px-2 py-0.5 rounded border border-slate-800">
                    {speedMultiplier}x Speed
                  </span>
                </div>
                
                <div className="flex items-center gap-1.5 mb-2">
                  {[1, 5, 10, 30, 60, 120].map((rate) => (
                    <button
                      key={rate}
                      type="button"
                      disabled={isRunning}
                      onClick={() => setSpeedMultiplier(rate)}
                      className={`flex-1 py-1 rounded text-[10px] font-mono font-semibold transition-colors border ${
                        speedMultiplier === rate
                          ? 'bg-cyan-950 text-cyan-300 border-cyan-500/50'
                          : 'bg-slate-950 text-slate-400 border-slate-800 hover:text-slate-200'
                      }`}
                    >
                      {rate}x
                    </button>
                  ))}
                </div>

                <input
                  type="range"
                  min="1"
                  max="120"
                  step="5"
                  disabled={isRunning}
                  value={speedMultiplier}
                  onChange={(e) => setSpeedMultiplier(Number(e.target.value))}
                  className="w-full accent-cyan-500 cursor-pointer h-1.5 bg-slate-950 rounded-lg"
                />
              </div>

              <div>
                <label className="text-xs font-semibold text-slate-300 block mb-1.5">
                  Stream Symbol Pair
                </label>
                <input
                  type="text"
                  disabled={isRunning}
                  value={symbol}
                  onChange={(e) => setSymbol(e.target.value.toUpperCase())}
                  className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-1.5 text-xs text-white font-mono focus:border-cyan-500 focus:outline-none transition-colors"
                />
                <span className="text-[10px] text-slate-500 font-mono mt-1 block">
                  Broadcasts as ticker symbol over WebSocket
                </span>
              </div>
            </div>

            <div className="flex items-center gap-2.5 pt-2 border-t border-slate-800/80">
              <input
                type="checkbox"
                id="loopToggle"
                checked={loop}
                disabled={isRunning}
                onChange={(e) => setLoop(e.target.checked)}
                className="rounded bg-slate-950 border-slate-800 text-cyan-500 focus:ring-0 cursor-pointer"
              />
              <label htmlFor="loopToggle" className="text-xs text-slate-300 cursor-pointer select-none">
                Continuous Loop (Restart playback automatically when end of dataset is reached)
              </label>
            </div>

            {/* Launch / Stop Action Button */}
            <div className="pt-2">
              {!isRunning ? (
                <button
                  onClick={handleStart}
                  disabled={loading}
                  className="w-full bg-gradient-to-r from-emerald-600 to-teal-600 hover:from-emerald-500 hover:to-teal-500 text-white font-semibold py-2.5 px-4 rounded-lg shadow-sm flex items-center justify-center gap-2 transition-all disabled:opacity-50 text-xs sm:text-sm tracking-wide"
                >
                  <PlayCircle className="w-4 h-4" />
                  <span>{loading ? 'Initiating Replay...' : 'Launch Streaming Replay'}</span>
                </button>
              ) : (
                <button
                  onClick={handleStop}
                  disabled={loading}
                  className="w-full bg-gradient-to-r from-rose-600 to-red-600 hover:from-rose-500 hover:to-red-500 text-white font-semibold py-2.5 px-4 rounded-lg shadow-sm flex items-center justify-center gap-2 transition-all disabled:opacity-50 text-xs sm:text-sm tracking-wide"
                >
                  <StopCircle className="w-4 h-4" />
                  <span>{loading ? 'Halting...' : 'Halt Replay Engine'}</span>
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Telemetry Column (1 col) */}
        <div className="space-y-6">
          <div className="bg-slate-900/80 backdrop-blur-md border border-slate-800/80 rounded-xl p-5 shadow-sm space-y-5">
            <h3 className="text-sm font-bold text-white uppercase tracking-wider flex items-center gap-2">
              <Gauge className="w-4 h-4 text-purple-400" />
              <span>Replay Telemetry</span>
            </h3>

            {/* Progress Bar */}
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs font-mono">
                <span className="text-slate-400">Buffer Progress</span>
                <span className="text-cyan-400 font-bold">{currentProgress.toFixed(1)}%</span>
              </div>
              <div className="w-full bg-slate-950 h-2.5 rounded-full overflow-hidden border border-slate-800">
                <div
                  className="bg-gradient-to-r from-emerald-500 via-cyan-500 to-indigo-500 h-full rounded-full transition-all duration-300"
                  style={{ width: `${Math.min(currentProgress, 100)}%` }}
                />
              </div>
            </div>

            {/* Live Metrics Grid */}
            <div className="grid grid-cols-2 gap-3 text-xs font-mono">
              <div className="bg-slate-950 border border-slate-800 p-3 rounded-lg">
                <span className="text-slate-500 block text-[10px] uppercase">Candles Replayed</span>
                <span className="text-base font-bold text-white mt-0.5 block">
                  {candlesProcessed} <span className="text-[10px] text-slate-500 font-normal">/ {status.total_candles || 1440}</span>
                </span>
              </div>

              <div className="bg-slate-950 border border-slate-800 p-3 rounded-lg">
                <span className="text-slate-500 block text-[10px] uppercase">Active Pair</span>
                <span className="text-base font-bold text-cyan-400 mt-0.5 block truncate">
                  {status.current_symbol || symbol || '—'}
                </span>
              </div>

              <div className="bg-slate-950 border border-slate-800 p-3 rounded-lg">
                <span className="text-slate-500 block text-[10px] uppercase">Multiplier</span>
                <span className="text-base font-bold text-purple-400 mt-0.5 block">
                  {currentSpeed}x
                </span>
              </div>

              <div className="bg-slate-950 border border-slate-800 p-3 rounded-lg">
                <span className="text-slate-500 block text-[10px] uppercase">Stream Price</span>
                <span className="text-base font-bold text-emerald-400 mt-0.5 block truncate">
                  {status.current_price ? `$${status.current_price.toFixed(2)}` : '—'}
                </span>
              </div>
            </div>

            {/* Streaming Guarantee Note */}
            <div className="p-3.5 bg-slate-950/70 border border-slate-800/80 rounded-lg text-xs text-slate-400 space-y-1.5 leading-relaxed">
              <div className="font-semibold text-slate-300 flex items-center gap-1.5">
                <Activity className="w-3.5 h-3.5 text-cyan-400" />
                <span>Deterministic Parity</span>
              </div>
              <p className="text-[11px]">
                The deterministic replayer feeds historical candle ticks through the identical bounded queue and causal feature ring buffer as the Binance WebSocket client.
              </p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
