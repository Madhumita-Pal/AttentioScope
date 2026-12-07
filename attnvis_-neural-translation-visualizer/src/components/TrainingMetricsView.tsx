import React, { useState } from 'react';
import type { ModelTrainingInfo } from '../types';

interface TrainingMetricsViewProps {
  modelInfo: ModelTrainingInfo | null;
  onLoadSentence: (sentence: string) => void;
}

export const TrainingMetricsView: React.FC<TrainingMetricsViewProps> = ({
  modelInfo,
  onLoadSentence,
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  if (!modelInfo) {
    return (
      <div className="bg-[#1a1a1c] border border-white/10 rounded p-8 font-mono text-xs text-zinc-400">
        Loading training telemetry from model checkpoint…
      </div>
    );
  }

  const epochs = modelInfo.epochs;
  const lastEpoch = epochs[epochs.length - 1];
  const activeEpoch = hoverIdx !== null ? epochs[hoverIdx] : lastEpoch;

  const chartW = 540;
  const chartH = 220;
  const padL = 46;
  const padR = 18;
  const padT = 18;
  const padB = 34;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;

  const maxLoss = Math.max(1, ...epochs.map((e) => Math.max(e.trainLoss, e.valLoss)));

  const xPos = (idx: number) =>
    epochs.length <= 1 ? padL + plotW / 2 : padL + (idx / (epochs.length - 1)) * plotW;

  const yLoss = (val: number) => padT + plotH - (val / (maxLoss * 1.08)) * plotH;

  const yAcc = (val: number) =>
    padT + plotH - (Math.min(100, Math.max(0, val)) / 100) * plotH;

  const buildPath = (pts: [number, number][]) =>
    pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' ');

  const trainLossPath = buildPath(epochs.map((e, i) => [xPos(i), yLoss(e.trainLoss)]));
  const valLossPath = buildPath(epochs.map((e, i) => [xPos(i), yLoss(e.valLoss)]));
  const valAccPath = buildPath(epochs.map((e, i) => [xPos(i), yAcc(e.valTokenAcc)]));
  const bleu2Path = buildPath(epochs.map((e, i) => [xPos(i), yAcc(e.valBleu2)]));

  return (
    <div className="space-y-4">
      {/* KPI Stat Grid */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-px bg-white/10 border border-white/10 rounded overflow-hidden">
        <div className="bg-[#1a1a1c] p-4">
          <div className="font-mono text-[10px] uppercase tracking-[0.15em] text-zinc-400">
            Parallel Corpus Pairs
          </div>
          <div className="text-2xl font-semibold font-mono tabular-nums text-zinc-100 mt-1.5">
            {modelInfo.dataset.totalPairs.toLocaleString()}
          </div>
          <div className="text-xs font-mono text-zinc-400 mt-1 tabular-nums">
            {modelInfo.dataset.trainPairs.toLocaleString()} train · {modelInfo.dataset.validationPairs.toLocaleString()} val
          </div>
        </div>

        <div className="bg-[#1a1a1c] p-4">
          <div className="font-mono text-[10px] uppercase tracking-[0.15em] text-zinc-400">
            Validation Cross-Entropy
          </div>
          <div className="text-2xl font-semibold font-mono tabular-nums text-zinc-100 mt-1.5">
            {lastEpoch?.valLoss.toFixed(4)}
            <span className="text-xs font-normal text-zinc-500 ml-1.5">nats</span>
          </div>
          <div className="text-xs font-mono text-zinc-400 mt-1 tabular-nums">
            Perplexity: {lastEpoch?.valPpl.toFixed(2)}
          </div>
        </div>

        <div className="bg-[#1a1a1c] p-4">
          <div className="font-mono text-[10px] uppercase tracking-[0.15em] text-zinc-400">
            Validation Token Acc
          </div>
          <div className="text-2xl font-semibold font-mono tabular-nums text-emerald-400 mt-1.5">
            {lastEpoch?.valTokenAcc.toFixed(2)}%
          </div>
          <div className="text-xs font-mono text-zinc-400 mt-1 tabular-nums">
            Train acc: {lastEpoch?.trainTokenAcc.toFixed(2)}%
          </div>
        </div>

        <div className="bg-[#1a1a1c] p-4">
          <div className="font-mono text-[10px] uppercase tracking-[0.15em] text-zinc-400">
            Held-Out BLEU-2 / BLEU-1
          </div>
          <div className="text-2xl font-semibold font-mono tabular-nums text-blue-400 mt-1.5">
            {lastEpoch?.valBleu2.toFixed(1)}
            <span className="text-sm font-normal text-zinc-500 ml-1.5">
              / {lastEpoch?.valBleu1.toFixed(1)}
            </span>
          </div>
          <div className="text-xs font-mono text-zinc-400 mt-1 tabular-nums">
            Runtime: {modelInfo.trainingDurationSec.toFixed(1)}s
          </div>
        </div>
      </div>

      {/* Dual Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-[#1a1a1c] border border-white/10 rounded p-5">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h2 className="font-display text-sm font-extrabold uppercase tracking-[-0.03em] text-zinc-100">
                Cross-Entropy Loss (BPTT + Adam)
              </h2>
              <p className="text-xs text-zinc-400 font-mono tabular-nums mt-0.5">
                Epoch {activeEpoch.epoch}: Train {activeEpoch.trainLoss.toFixed(4)} · Val {activeEpoch.valLoss.toFixed(4)}
              </p>
            </div>
            <div className="flex items-center gap-3 text-xs font-mono text-zinc-400">
              <span className="flex items-center gap-1.5">
                <span className="w-4 h-0.5 bg-[#3b82f6] inline-block" /> Train
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-4 h-0.5 border-t-2 border-dashed border-cyan-400 inline-block" /> Val
              </span>
            </div>
          </div>

          <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full h-[220px]">
            {[0.25, 0.5, 0.75, 1.0].map((frac) => {
              const val = maxLoss * 1.08 * frac;
              const y = yLoss(val);
              return (
                <g key={frac}>
                  <line x1={padL} y1={y} x2={chartW - padR} y2={y} stroke="rgba(228,228,231,0.08)" strokeWidth={1} />
                  <text x={padL - 8} y={y + 4} textAnchor="end" className="fill-zinc-500 text-[10px] font-mono">
                    {val.toFixed(2)}
                  </text>
                </g>
              );
            })}

            <path d={trainLossPath} fill="none" stroke="#3b82f6" strokeWidth={2.2} />
            <path d={valLossPath} fill="none" stroke="#22d3ee" strokeWidth={2.2} strokeDasharray="5 4" />

            {hoverIdx !== null && (
              <line
                x1={xPos(hoverIdx)}
                y1={padT}
                x2={xPos(hoverIdx)}
                y2={chartH - padB}
                stroke="rgba(228,228,231,0.35)"
                strokeDasharray="3 3"
              />
            )}

            {epochs.map((e, i) => (
              <g key={e.epoch}>
                <circle cx={xPos(i)} cy={yLoss(e.trainLoss)} r={hoverIdx === i ? 4.5 : 3} fill="#3b82f6" />
                <circle cx={xPos(i)} cy={yLoss(e.valLoss)} r={hoverIdx === i ? 4.5 : 3} fill="#22d3ee" />
                <text x={xPos(i)} y={chartH - 12} textAnchor="middle" className="fill-zinc-500 text-[10px] font-mono">
                  E{e.epoch}
                </text>
                <rect
                  x={xPos(i) - plotW / Math.max(2, epochs.length * 2)}
                  y={padT}
                  width={plotW / Math.max(1, epochs.length)}
                  height={plotH}
                  fill="transparent"
                  className="cursor-crosshair"
                  onMouseEnter={() => setHoverIdx(i)}
                  onMouseLeave={() => setHoverIdx(null)}
                />
              </g>
            ))}
          </svg>
        </div>

        <div className="bg-[#1a1a1c] border border-white/10 rounded p-5">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h2 className="font-display text-sm font-extrabold uppercase tracking-[-0.03em] text-zinc-100">
                Validation Accuracy & BLEU-2
              </h2>
              <p className="text-xs text-zinc-400 font-mono tabular-nums mt-0.5">
                Epoch {activeEpoch.epoch}: Acc {activeEpoch.valTokenAcc.toFixed(2)}% · BLEU-2 {activeEpoch.valBleu2.toFixed(2)}
              </p>
            </div>
            <div className="flex items-center gap-3 text-xs font-mono text-zinc-400">
              <span className="flex items-center gap-1.5">
                <span className="w-4 h-0.5 bg-emerald-400 inline-block" /> Acc %
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-4 h-0.5 border-t-2 border-dashed border-amber-400 inline-block" /> BLEU-2
              </span>
            </div>
          </div>

          <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full h-[220px]">
            {[25, 50, 75, 100].map((val) => {
              const y = yAcc(val);
              return (
                <g key={val}>
                  <line x1={padL} y1={y} x2={chartW - padR} y2={y} stroke="rgba(228,228,231,0.08)" strokeWidth={1} />
                  <text x={padL - 8} y={y + 4} textAnchor="end" className="fill-zinc-500 text-[10px] font-mono">
                    {val}%
                  </text>
                </g>
              );
            })}

            <path d={valAccPath} fill="none" stroke="#10b981" strokeWidth={2.2} />
            <path d={bleu2Path} fill="none" stroke="#f59e0b" strokeWidth={2.2} strokeDasharray="5 4" />

            {hoverIdx !== null && (
              <line
                x1={xPos(hoverIdx)}
                y1={padT}
                x2={xPos(hoverIdx)}
                y2={chartH - padB}
                stroke="rgba(228,228,231,0.35)"
                strokeDasharray="3 3"
              />
            )}

            {epochs.map((e, i) => (
              <g key={e.epoch}>
                <circle cx={xPos(i)} cy={yAcc(e.valTokenAcc)} r={hoverIdx === i ? 4.5 : 3} fill="#10b981" />
                <circle cx={xPos(i)} cy={yAcc(e.valBleu2)} r={hoverIdx === i ? 4.5 : 3} fill="#f59e0b" />
                <text x={xPos(i)} y={chartH - 12} textAnchor="middle" className="fill-zinc-500 text-[10px] font-mono">
                  E{e.epoch}
                </text>
                <rect
                  x={xPos(i) - plotW / Math.max(2, epochs.length * 2)}
                  y={padT}
                  width={plotW / Math.max(1, epochs.length)}
                  height={plotH}
                  fill="transparent"
                  className="cursor-crosshair"
                  onMouseEnter={() => setHoverIdx(i)}
                  onMouseLeave={() => setHoverIdx(null)}
                />
              </g>
            ))}
          </svg>
        </div>
      </div>

      {/* Unseen Validation Table */}
      <div className="bg-[#1a1a1c] border border-white/10 rounded overflow-hidden">
        <div className="px-5 py-4 border-b border-white/10">
          <h2 className="font-display text-sm font-extrabold uppercase tracking-[-0.03em] text-zinc-100">
            Held-Out Validation Predictions
          </h2>
          <p className="text-xs text-zinc-400 mt-1">
            Unseen sentence compositions withheld from training. Click any row to load into the visualizer.
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-black/60 border-b border-white/10 font-mono text-[10px] uppercase tracking-[0.14em] text-zinc-400">
              <tr>
                <th className="py-3 px-4 font-medium">Source (English)</th>
                <th className="py-3 px-4 font-medium">Reference (French)</th>
                <th className="py-3 px-4 font-medium">Model Prediction</th>
                <th className="py-3 px-4 font-medium text-right">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/5">
              {modelInfo.unseenValidationSamples.map((row, idx) => (
                <tr key={idx} className="hover:bg-white/[0.03]">
                  <td className="py-3 px-4 font-mono text-zinc-200">{row.source}</td>
                  <td className="py-3 px-4 font-mono text-zinc-400">{row.reference}</td>
                  <td className="py-3 px-4 font-mono text-blue-400 font-medium">{row.prediction}</td>
                  <td className="py-3 px-4 text-right">
                    <button
                      type="button"
                      onClick={() => onLoadSentence(row.source)}
                      className="px-3 py-1.5 text-[11px] font-mono uppercase text-blue-400 hover:text-white hover:bg-[#3b82f6] rounded-[2px] transition-colors whitespace-nowrap cursor-pointer"
                    >
                      Inspect
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
