import React from 'react';
import type { TranslationResult } from '../types';
import { computeMatrixForHead, type HeadSelection } from './AttentionHeatmap';

interface StepInspectorProps {
  result: TranslationResult;
  layerIndex: 0 | 1;
  headSelection: HeadSelection;
  stepIndex: number;
}

export const StepInspector: React.FC<StepInspectorProps> = ({
  result,
  layerIndex,
  headSelection,
  stepIndex,
}) => {
  const step = result.steps[stepIndex];
  if (!step) return null;

  const headArg: 'mean' | 0 | 1 | 2 | 3 =
    headSelection === 'mean' || headSelection === 'grid'
      ? 'mean'
      : (Number(headSelection) as 0 | 1 | 2 | 3);

  const matrix = computeMatrixForHead(result, layerIndex, headArg);
  const attnRow = matrix[stepIndex] ?? [];

  const rankedSources = result.sourceTokens
    .map((token, idx) => ({
      token,
      idx,
      weight: attnRow[idx] ?? 0,
      encNorm: result.encoderNorms[layerIndex]?.[idx] ?? 0,
    }))
    .sort((a, b) => b.weight - a.weight);

  const entropy =
    layerIndex === 0 ? step.entropyBitsLayer1 : step.entropyBitsLayer2;
  const maxEntropy = Math.log2(Math.max(2, result.sourceTokens.length));

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
      {/* Left Card: Softmax Distribution */}
      <div className="bg-[#1a1a1c] border border-white/10 rounded p-5">
        <div className="flex items-center justify-between mb-4">
          <div className="font-mono text-[11px] uppercase tracking-[0.15em] text-zinc-400">
            Softmax Distribution ({step.token})
          </div>
          <span className="font-mono text-[11px] text-zinc-500 tabular-nums">
            Step {step.step + 1} / {result.steps.length}
          </span>
        </div>

        <div className="space-y-3">
          {step.topCandidates.map((cand, i) => (
            <div key={`${cand.tokenId}-${i}`} className="space-y-1.5">
              <div className="flex items-center justify-between text-xs font-mono">
                <span className={i === 0 ? 'text-white font-semibold' : 'text-zinc-300'}>
                  {cand.token}
                </span>
                <span className="tabular-nums text-zinc-300">
                  {(cand.probability * 100).toFixed(2)}%
                </span>
              </div>
              <div className="h-1.5 bg-white/10 rounded-none overflow-hidden">
                <div
                  className={`h-full transition-all duration-150 ${
                    i === 0 ? 'bg-[#3b82f6]' : 'bg-zinc-500'
                  }`}
                  style={{ width: `${Math.max(1.5, cand.probability * 100)}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Right Card: Step Telemetry & Source Alignment */}
      <div className="bg-[#1a1a1c] border border-white/10 rounded p-5 flex flex-col justify-between gap-4">
        <div>
          <div className="font-mono text-[11px] uppercase tracking-[0.15em] text-zinc-400 mb-3">
            Step Telemetry
          </div>

          <div className="grid grid-cols-2 gap-px bg-white/10 border border-white/10 rounded overflow-hidden">
            <div className="bg-[#1a1a1c] p-3">
              <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-zinc-500">
                Entropy
              </div>
              <div className="font-mono text-sm text-zinc-100 tabular-nums mt-0.5">
                {entropy.toFixed(3)} / {maxEntropy.toFixed(1)} b
              </div>
            </div>
            <div className="bg-[#1a1a1c] p-3">
              <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-zinc-500">
                Peak Src
              </div>
              <div className="font-mono text-sm text-blue-400 font-semibold truncate mt-0.5">
                {rankedSources[0]?.token ?? '—'}
              </div>
            </div>
            <div className="bg-[#1a1a1c] p-3">
              <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-zinc-500">
                P(Selected)
              </div>
              <div className="font-mono text-sm text-zinc-100 tabular-nums mt-0.5">
                {(step.probability * 100).toFixed(2)}%
              </div>
            </div>
            <div className="bg-[#1a1a1c] p-3">
              <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-zinc-500">
                Peak Weight
              </div>
              <div className="font-mono text-sm text-zinc-100 tabular-nums mt-0.5">
                {(rankedSources[0]?.weight ?? 0).toFixed(4)}
              </div>
            </div>
          </div>
        </div>

        <div>
          <div className="font-mono text-[11px] uppercase tracking-[0.15em] text-zinc-400 mb-2.5">
            Top Attended Source Tokens (Layer {layerIndex + 1})
          </div>
          <div className="space-y-2">
            {rankedSources.slice(0, 4).map((item) => (
              <div key={`src-rank-${item.idx}`} className="flex items-center gap-3 text-xs font-mono">
                <span className="w-20 text-zinc-300 truncate text-right">{item.token}</span>
                <div className="flex-1 h-1.5 bg-white/10 overflow-hidden">
                  <div
                    className="h-full bg-[#3b82f6] transition-all duration-150"
                    style={{ width: `${Math.max(1.5, item.weight * 100)}%` }}
                  />
                </div>
                <span className="w-14 text-right tabular-nums text-zinc-400">
                  {item.weight.toFixed(4)}
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
