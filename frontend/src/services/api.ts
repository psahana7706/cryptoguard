import {
  Alert,
  CoinDeepDive,
  ModelMetricsResponse,
  ReplayStartRequest,
  ReplayStatus,
  SymbolSnapshot,
} from '../types';

const API_BASE = '/api/v1';

export async function fetchHealth(): Promise<any> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error('Health check failed');
  return res.json();
}

export async function fetchSymbols(): Promise<string[]> {
  const res = await fetch(`${API_BASE}/symbols`);
  if (!res.ok) throw new Error('Failed to fetch symbols');
  return res.json();
}

export async function fetchSnapshots(): Promise<SymbolSnapshot[]> {
  const res = await fetch(`${API_BASE}/snapshots`);
  if (!res.ok) throw new Error('Failed to fetch snapshots');
  return res.json();
}

export async function fetchAlerts(params?: {
  symbol?: string;
  severity?: string;
  limit?: number;
  offset?: number;
}): Promise<Alert[]> {
  const query = new URLSearchParams();
  if (params?.symbol) query.append('symbol', params.symbol);
  if (params?.severity) query.append('severity', params.severity);
  if (params?.limit) query.append('limit', params.limit.toString());
  if (params?.offset) query.append('offset', params.offset.toString());

  const res = await fetch(`${API_BASE}/alerts?${query.toString()}`);
  if (!res.ok) throw new Error('Failed to fetch alerts');
  return res.json();
}

export async function fetchCoinDeepDive(symbol: string): Promise<CoinDeepDive> {
  const res = await fetch(`${API_BASE}/coin/${encodeURIComponent(symbol)}`);
  if (!res.ok) throw new Error(`Failed to fetch deep dive for ${symbol}`);
  return res.json();
}

export async function fetchModelMetrics(): Promise<ModelMetricsResponse> {
  const res = await fetch(`${API_BASE}/models/metrics`);
  if (!res.ok) throw new Error('Failed to fetch model metrics');
  return res.json();
}

export async function startReplay(
  datasetOrReq: string | ReplayStartRequest,
  symbol?: string,
  speedMultiplier?: number
): Promise<any> {
  let bodyPayload: any;
  if (typeof datasetOrReq === 'object') {
    bodyPayload = {
      dataset_file: datasetOrReq.dataset_file || datasetOrReq.csv_path || 'sample_pump_candidate_1m.csv',
      symbol: datasetOrReq.symbol || 'PUMPUSDT',
      speed_multiplier: datasetOrReq.speed_multiplier || datasetOrReq.speed || 30,
      loop: datasetOrReq.loop ?? false,
    };
  } else {
    bodyPayload = {
      dataset_file: datasetOrReq,
      symbol: symbol || 'PUMPUSDT',
      speed_multiplier: speedMultiplier || 30,
    };
  }

  const res = await fetch(`${API_BASE}/replay/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(bodyPayload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to start replay');
  }
  return res.json();
}

export async function stopReplay(): Promise<any> {
  const res = await fetch(`${API_BASE}/replay/stop`, { method: 'POST' });
  if (!res.ok) throw new Error('Failed to stop replay');
  return res.json();
}

export async function fetchReplayStatus(): Promise<ReplayStatus> {
  const res = await fetch(`${API_BASE}/replay/status`);
  if (!res.ok) throw new Error('Failed to fetch replay status');
  return res.json();
}

export const api = {
  getHealth: fetchHealth,
  getSymbols: fetchSymbols,
  getSnapshots: fetchSnapshots,
  getAlerts: fetchAlerts,
  getCoinDeepDive: fetchCoinDeepDive,
  getModelMetrics: fetchModelMetrics,
  startReplay,
  stopReplay,
  getReplayStatus: fetchReplayStatus,
};
