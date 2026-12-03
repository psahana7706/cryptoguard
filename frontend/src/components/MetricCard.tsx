import React from 'react';
import { LucideIcon } from 'lucide-react';

interface MetricCardProps {
  title: string;
  value: string | number;
  subtitle?: string;
  icon: LucideIcon;
  badgeText?: string;
  badgeVariant?: 'emerald' | 'cyan' | 'amber' | 'rose' | 'slate';
  valueColor?: string;
}

export const MetricCard: React.FC<MetricCardProps> = ({
  title,
  value,
  subtitle,
  icon: Icon,
  badgeText,
  badgeVariant = 'slate',
  valueColor = 'text-white',
}) => {
  const getBadgeClasses = () => {
    switch (badgeVariant) {
      case 'emerald':
        return 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20';
      case 'cyan':
        return 'bg-cyan-500/10 text-cyan-400 border-cyan-500/20';
      case 'amber':
        return 'bg-amber-500/10 text-amber-400 border-amber-500/20';
      case 'rose':
        return 'bg-rose-500/10 text-rose-400 border-rose-500/20';
      default:
        return 'bg-slate-800 text-slate-400 border-slate-700/60';
    }
  };

  return (
    <div className="bg-slate-900/80 backdrop-blur-md border border-slate-800/80 rounded-xl p-4 sm:p-5 flex flex-col justify-between hover:border-slate-700/80 transition-all duration-200 shadow-sm">
      <div className="flex items-center justify-between gap-3">
        <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
          {title}
        </span>
        <div className="w-8 h-8 rounded-lg bg-slate-800/80 border border-slate-700/50 flex items-center justify-center text-slate-300">
          <Icon className="w-4 h-4 text-cyan-400" />
        </div>
      </div>

      <div className="mt-3 flex items-baseline justify-between gap-2 flex-wrap">
        <span className={`text-2xl sm:text-3xl font-bold font-mono tracking-tight ${valueColor}`}>
          {value}
        </span>
        {badgeText && (
          <span
            className={`text-[10px] font-mono uppercase px-2 py-0.5 rounded-full border ${getBadgeClasses()}`}
          >
            {badgeText}
          </span>
        )}
      </div>

      {subtitle && (
        <div className="mt-2 text-xs text-slate-400 flex items-center gap-1.5">
          <span className="truncate">{subtitle}</span>
        </div>
      )}
    </div>
  );
};
