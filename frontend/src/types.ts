export interface SymbolSnapshot {
  symbol: string;
  price: number;
  return_1m: number;
  return_5m: number;
  volume_spike_ratio: number;
  risk_score: number;
  severity: 'NORMAL' | 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  is_anomaly: boolean;
  last_update_ms: number;
  model_agreement: Record<string, number>;
  triggers: string[];
}

export interface Alert {
  alert_id: string;
  symbol: string;
  timestamp_ms: number;
  risk_score: number;
  severity: 'NORMAL' | 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  triggers: string[];
  model_agreement: Record<string, number>;
  is_suppressed: boolean;
  suppression_reason?: string;
  created_at_ms: number;
  id?: string;
  trigger_reasons?: string[];
}

export type AlertEvent = Alert;

export interface Candle {
  symbol: string;
  open_time: number;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  close_time: number;
  number_of_trades?: number;
  taker_buy_base_volume?: number;
}

export interface CoinDeepDive {
  symbol: string;
  snapshot?: SymbolSnapshot;
  candles: Candle[];
  features: Record<string, number>;
  model_scores: Record<string, number>;
  feature_contributions: Array<{ trigger?: string; feature?: string; impact?: number }>;
  recent_alerts: Alert[];
}

export interface ModelMetricItem {
  model_name: string;
  model_type: string;
  pr_auc: number;
  f1_score: number;
  precision: number;
  recall: number;
  decision_threshold: number;
  false_positives_per_coin_day: number;
  lead_time_minutes: string;
  p50_latency_us: number;
  throughput_ops_sec: number;
  version: string;
}

export interface ModelMetricsResponse {
  evaluation_mode: string;
  embargo_buffer_minutes: number;
  models: ModelMetricItem[];
}

export type ModelMetrics = ModelMetricsResponse;

export interface ReplayStatus {
  is_running?: boolean;
  active?: boolean;
  current_index?: number;
  total_candles?: number;
  progress_percent?: number;
  progress_pct?: number;
  speed_multiplier?: number;
  speed?: number;
  candles_replayed?: number;
  elapsed_seconds?: number;
  current_symbol?: string;
  current_price?: number;
  current_timestamp_ms?: number;
}

export interface ReplayStartRequest {
  csv_path?: string;
  dataset_file?: string;
  symbol?: string;
  speed_multiplier?: number;
  speed?: number;
  loop?: boolean;
}
