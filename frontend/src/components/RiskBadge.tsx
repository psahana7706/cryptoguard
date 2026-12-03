import React from 'react';

interface RiskBadgeProps {
  score: number;
  severity: 'NORMAL' | 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
  showScore?: boolean;
  size?: 'sm' | 'md' | 'lg';
}

export const RiskBadge: React.FC<RiskBadgeProps> = ({
  score,
  severity,
  showScore = true,
  size = 'md',
}) => {
  const getColors = () => {
    switch (severity) {
      case 'CRITICAL':
        return 'bg-rose-500/10 text-rose-400 border-rose-500/30';
      case 'HIGH':
        return 'bg-orange-500/10 text-orange-400 border-orange-500/30';
      case 'MEDIUM':
        return 'bg-amber-500/10 text-amber-400 border-amber-500/30';
      case 'LOW':
        return 'bg-cyan-500/10 text-cyan-400 border-cyan-500/30';
      default:
        return 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20';
    }
  };

  const getDotColor = () => {
    switch (severity) {
      case 'CRITICAL':
        return 'bg-rose-400 animate-pulse';
      case 'HIGH':
        return 'bg-orange-400';
      case 'MEDIUM':
        return 'bg-amber-400';
      case 'LOW':
        return 'bg-cyan-400';
      default:
        return 'bg-emerald-400';
    }
  };

  const sizeClasses = {
    sm: 'text-[10px] px-2 py-0.5 gap-1',
    md: 'text-xs px-2.5 py-1 gap-1.5 font-medium',
    lg: 'text-sm px-3 py-1.5 gap-2 font-semibold',
  }[size];

  return (
    <span
      className={`inline-flex items-center rounded-md font-mono uppercase tracking-wider border ${getColors()} ${sizeClasses}`}
    >
      <span className={`w-1.5 h-1.5 rounded-full ${getDotColor()}`}></span>
      <span>{severity}</span>
      {showScore && (
        <span className="opacity-90 font-bold ml-0.5">
          {score.toFixed(0)}
        </span>
      )}
    </span>
  );
};
