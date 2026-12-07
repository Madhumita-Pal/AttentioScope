import React, { useMemo } from 'react';
import type { ColormapName, TranslationResult } from '../types';
import { getAttentionCellColors, getLegendGradient } from '../utils/colormaps';

export type HeadSelection = 'mean' | '0' | '1' | '2' | '3' | 'grid';

interface AttentionHeatmapProps {
  result: TranslationResult;
  layerIndex: 0 | 1;
  headSelection: HeadSelection;
  colormap: ColormapName;
  showValues: boolean;
  threshold: number;
  selectedStep: number | null;
  hoveredCell: { row: number; col: number } | null;
  onSelectStep: (step: number | null) => void;
  onHoverCell: (cell: { row: number; col: number } | null) => void;
}

export function computeMatrixForHead(
  result: TranslationResult,
  layerIndex: 0 | 1,
  head: 'mean' | 0 | 1 | 2 | 3
): number[][] {
  const layerAttn = result.attention[layerIndex];
  if (!layerAttn || layerAttn.length === 0) return [];
  if (head !== 'mean') {
    return layerAttn[head] ?? [];
  }
  const numHeads = layerAttn.length;
  const numTgt = layerAttn[0]?.length ?? 0;
  const numSrc = layerAttn[0]?.[0]?.length ?? 0;
  const mean: number[][] = [];
  for (let t = 0; t < numTgt; t++) {
    const row = new Array<number>(numSrc).fill(0);
    for (let j = 0; j < numSrc; j++) {
      let sum = 0;
      for (let h = 0; h < numHeads; h++) {
        sum += layerAttn[h][t]?.[j] ?? 0;
      }
      row[j] = sum / numHeads;
    }
    mean.push(row);
  }
  return mean;
}

const BipartiteAlignmentRibbon: React.FC<{
  sourceTokens: string[];
  targetTokens: string[];
  matrix: number[][];
  activeRow: number | null;
  activeCol: number | null;
  threshold: number;
  onSelectStep: (step: number) => void;
  onHoverCell: (cell: { row: number; col: number } | null) => void;
}> = ({
  sourceTokens,
  targetTokens,
  matrix,
  activeRow,
  activeCol,
  threshold,
  onSelectStep,
  onHoverCell,
}) => {
  const S = sourceTokens.length;
  const T = targetTokens.length;
  const width = Math.max(680, Math.max(S, T) * 76);
  const height = 160;
  const padX = 44;
  const usableW = width - padX * 2;

  const srcX = (j: number) =>
    S <= 1 ? width / 2 : padX + (j / (S - 1)) * usableW;
  const tgtX = (t: number) =>
    T <= 1 ? width / 2 : padX + (t / (T - 1)) * usableW;

  const edges = useMemo(() => {
    const list: { t: number; j: number; w: number }[] = [];
    for (let t = 0; t < matrix.length; t++) {
      for (let j = 0; j < (matrix[t]?.length ?? 0); j++) {
        const w = matrix[t][j];
        if (w >= Math.max(0.06, threshold)) {
          list.push({ t, j, w });
        }
      }
    }
    list.sort((a, b) => a.w - b.w);
    return list;
  }, [matrix, threshold]);

  const hasFocus = activeRow !== null || activeCol !== null;

  return (
    <div className="border-b border-white/10 bg-[#121214] px-5 py-3.5 overflow-x-auto">
      <div className="flex items-center justify-between mb-2">
        <span className="font-mono text-[10px] uppercase tracking-[0.15em] text-zinc-400">
          Bipartite Token Alignment Flow
        </span>
        <span className="text-[11px] font-mono text-zinc-400 tabular-nums">
          {activeRow !== null
            ? `y[${activeRow}] = "${targetTokens[activeRow]}"`
            : 'Hover or click any token or cell to trace beams'}
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-[160px] min-w-[620px] select-none"
        role="img"
        aria-label="Bipartite token alignment diagram connecting source and target tokens"
      >
        <text x={8} y={24} className="fill-zinc-500 text-[10px] font-mono">
          SRC
        </text>
        <text x={8} y={142} className="fill-zinc-500 text-[10px] font-mono">
          TGT
        </text>

        {edges.map(({ t, j, w }) => {
          const x1 = srcX(j);
          const x2 = tgtX(t);
          const y1 = 36;
          const y2 = 124;
          const isHighlighted =
            (activeRow !== null && activeRow === t) ||
            (activeCol !== null && activeCol === j);
          const opacity = hasFocus
            ? isHighlighted
              ? Math.min(0.95, 0.28 + w * 0.85)
              : 0.06
            : Math.min(0.75, 0.12 + w * 0.72);
          const strokeWidth = isHighlighted ? 1.2 + w * 4.2 : 0.8 + w * 2.8;

          return (
            <path
              key={`${t}-${j}`}
              d={`M ${x1} ${y1} C ${x1} ${(y1 + y2) / 2}, ${x2} ${(y1 + y2) / 2}, ${x2} ${y2}`}
              fill="none"
              stroke={isHighlighted ? '#3b82f6' : '#71717a'}
              strokeOpacity={opacity}
              strokeWidth={strokeWidth}
              strokeLinecap="round"
            />
          );
        })}

        {sourceTokens.map((tok, j) => {
          const x = srcX(j);
          const wFocus =
            activeRow !== null ? matrix[activeRow]?.[j] ?? 0 : activeCol === j ? 1 : 0;
          const isHot =
            activeCol === j || (activeRow !== null && wFocus >= Math.max(0.15, threshold));
          return (
            <g
              key={`src-${j}`}
              className="cursor-pointer"
              onMouseEnter={() => onHoverCell({ row: activeRow ?? 0, col: j })}
              onMouseLeave={() => onHoverCell(null)}
            >
              <rect
                x={x - 32}
                y={8}
                width={64}
                height={25}
                rx={2}
                fill={isHot ? 'rgba(59, 130, 246, 0.2)' : '#1a1a1c'}
                stroke={isHot ? '#3b82f6' : 'rgba(228, 228, 231, 0.14)'}
                strokeWidth={isHot ? 1.5 : 1}
              />
              <text
                x={x}
                y={24}
                textAnchor="middle"
                className={`text-[11px] font-mono ${
                  isHot ? 'fill-blue-400 font-semibold' : 'fill-zinc-200'
                }`}
              >
                {tok.length > 8 ? tok.slice(0, 7) + '…' : tok}
              </text>
            </g>
          );
        })}

        {targetTokens.map((tok, t) => {
          const x = tgtX(t);
          const isHot = activeRow === t;
          return (
            <g
              key={`tgt-${t}`}
              className="cursor-pointer"
              onClick={() => onSelectStep(t)}
              onMouseEnter={() => onHoverCell({ row: t, col: activeCol ?? 0 })}
              onMouseLeave={() => onHoverCell(null)}
            >
              <rect
                x={x - 32}
                y={127}
                width={64}
                height={25}
                rx={2}
                fill={isHot ? '#3b82f6' : '#1a1a1c'}
                stroke={isHot ? '#60a5fa' : 'rgba(228, 228, 231, 0.14)'}
                strokeWidth={isHot ? 1.5 : 1}
              />
              <text
                x={x}
                y={143}
                textAnchor="middle"
                className={`text-[11px] font-mono ${
                  isHot ? 'fill-white font-semibold' : 'fill-zinc-200'
                }`}
              >
                {tok.length > 8 ? tok.slice(0, 7) + '…' : tok}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};

const SingleMatrix: React.FC<{
  title?: string;
  sourceTokens: string[];
  targetTokens: string[];
  matrix: number[][];
  colormap: ColormapName;
  showValues: boolean;
  threshold: number;
  compact?: boolean;
  activeRow: number | null;
  activeCol: number | null;
  onCellClick: (row: number, col: number) => void;
  onCellHover: (cell: { row: number; col: number } | null) => void;
}> = ({
  title,
  sourceTokens,
  targetTokens,
  matrix,
  colormap,
  showValues,
  threshold,
  compact = false,
  activeRow,
  activeCol,
  onCellClick,
  onCellHover,
}) => {
  const cellSize = compact ? 28 : 42;
  const labelW = compact ? 74 : 108;

  return (
    <div className={compact ? 'border border-white/10 rounded bg-[#141416] p-3.5' : 'p-5'}>
      {title && (
        <div className="flex items-center justify-between mb-2">
          <span className="font-mono text-xs font-semibold text-zinc-200">{title}</span>
          <span className="text-[11px] font-mono text-zinc-500 tabular-nums">
            {targetTokens.length}×{sourceTokens.length}
          </span>
        </div>
      )}

      <div className="overflow-x-auto">
        <div className="inline-block min-w-max">
          {/* Column headers (Source tokens) */}
          <div
            className="flex items-end pb-2"
            style={{
              paddingLeft: `${labelW}px`,
              height: compact ? '52px' : '72px',
            }}
          >
            {sourceTokens.map((tok, j) => {
              const isColHot = activeCol === j;
              return (
                <div
                  key={`col-${j}`}
                  style={{ width: `${cellSize}px` }}
                  className="shrink-0 flex items-end justify-start pl-2 mr-[3px]"
                >
                  <span
                    className={`font-mono leading-none inline-block origin-bottom-left -rotate-45 whitespace-nowrap px-1 py-0.5 rounded-[2px] ${
                      compact ? 'text-[10px]' : 'text-[11px]'
                    } ${
                      isColHot
                        ? 'text-blue-400 font-semibold bg-blue-500/15'
                        : 'text-zinc-400'
                    }`}
                    title={`src[${j}]: ${tok}`}
                  >
                    {tok}
                  </span>
                </div>
              );
            })}
          </div>

          {/* Matrix Rows */}
          <div className="space-y-[3px]">
            {targetTokens.map((tgtTok, t) => {
              const row = matrix[t] ?? [];
              const isRowHot = activeRow === t;
              return (
                <div key={`row-${t}`} className="flex items-center">
                  <button
                    type="button"
                    onClick={() => onCellClick(t, activeCol ?? 0)}
                    style={{ width: `${labelW}px` }}
                    className={`shrink-0 text-right pr-3 font-mono truncate transition-colors cursor-pointer ${
                      compact ? 'text-[11px]' : 'text-xs'
                    } ${
                      isRowHot
                        ? 'text-blue-400 font-semibold'
                        : 'text-zinc-300 hover:text-white'
                    }`}
                    title={`tgt[${t}]: ${tgtTok}`}
                  >
                    {tgtTok}
                  </button>

                  <div className="flex items-center">
                    {sourceTokens.map((srcTok, j) => {
                      const val = row[j] ?? 0;
                      const belowThreshold = val < threshold;
                      const { bg, fg } = getAttentionCellColors(val, colormap);
                      const isTarget = activeRow === t && activeCol === j;
                      const isCrosshair = activeRow === t || activeCol === j;

                      return (
                        <button
                          key={`cell-${t}-${j}`}
                          type="button"
                          onClick={() => onCellClick(t, j)}
                          onMouseEnter={() => onCellHover({ row: t, col: j })}
                          onMouseLeave={() => onCellHover(null)}
                          style={{
                            width: `${cellSize}px`,
                            height: `${cellSize}px`,
                            backgroundColor: bg,
                            color: fg,
                            opacity: belowThreshold ? 0.2 : 1,
                          }}
                          className={`mr-[3px] rounded-[1px] border border-black/40 flex items-center justify-center font-mono tabular-nums transition-transform duration-100 cursor-crosshair focus-visible:outline-2 focus-visible:outline-[#3b82f6] ${
                            compact ? 'text-[9px]' : 'text-[11px]'
                          } ${
                            isTarget
                              ? 'ring-2 ring-white ring-offset-1 ring-offset-[#1a1a1c] z-10 scale-[1.03]'
                              : isCrosshair
                              ? 'ring-1 ring-white/30'
                              : ''
                          }`}
                          title={`α(${tgtTok} ← ${srcTok}) = ${val.toFixed(4)}`}
                          aria-label={`Attention from ${tgtTok} to ${srcTok}: ${val.toFixed(3)}`}
                        >
                          {showValues && !compact ? val.toFixed(2).replace(/^0\./, '.') : ''}
                        </button>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};

export const AttentionHeatmap: React.FC<AttentionHeatmapProps> = ({
  result,
  layerIndex,
  headSelection,
  colormap,
  showValues,
  threshold,
  selectedStep,
  hoveredCell,
  onSelectStep,
  onHoverCell,
}) => {
  const activeRow = hoveredCell?.row ?? selectedStep;
  const activeCol = hoveredCell?.col ?? null;

  const primaryHead: 'mean' | 0 | 1 | 2 | 3 =
    headSelection === 'mean' || headSelection === 'grid'
      ? 'mean'
      : (Number(headSelection) as 0 | 1 | 2 | 3);

  const primaryMatrix = useMemo(
    () => computeMatrixForHead(result, layerIndex, primaryHead),
    [result, layerIndex, primaryHead]
  );

  const activeWeight =
    activeRow !== null && activeCol !== null
      ? primaryMatrix[activeRow]?.[activeCol] ?? null
      : null;

  return (
    <div className="bg-[#1a1a1c] border border-white/10 rounded overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-4 px-5 py-4 border-b border-white/10">
        <div>
          <h2 className="font-display text-base font-extrabold uppercase tracking-[-0.04em] text-zinc-100">
            Cross-Attention Matrix
          </h2>
          <p className="font-mono text-[11px] uppercase tracking-[0.14em] text-zinc-400 mt-1 tabular-nums">
            Layer {layerIndex + 1} ·{' '}
            {headSelection === 'grid'
              ? 'All 4 Heads'
              : headSelection === 'mean'
              ? 'Head Mean'
              : `Head ${Number(headSelection) + 1}`}{' '}
            · {result.targetTokens.length}×{result.sourceTokens.length}
          </p>
        </div>

        <div className="flex items-center gap-4">
          {activeRow !== null && activeCol !== null && activeWeight !== null && (
            <div className="px-2.5 py-1 bg-black border border-white/10 rounded-[2px] text-xs font-mono text-zinc-200 tabular-nums">
              α[{result.targetTokens[activeRow]} ← {result.sourceTokens[activeCol]}] ={' '}
              <span className="font-bold text-blue-400">{activeWeight.toFixed(4)}</span>
            </div>
          )}

          <div className="flex items-center gap-2 text-[11px] font-mono text-zinc-400 tabular-nums">
            <span>0.00</span>
            <div
              className="w-24 h-2.5 rounded-[1px] border border-white/15"
              style={{ background: getLegendGradient(colormap) }}
            />
            <span>1.00</span>
          </div>
        </div>
      </div>

      <BipartiteAlignmentRibbon
        sourceTokens={result.sourceTokens}
        targetTokens={result.targetTokens}
        matrix={primaryMatrix}
        activeRow={activeRow}
        activeCol={activeCol}
        threshold={threshold}
        onSelectStep={(step) => onSelectStep(step)}
        onHoverCell={onHoverCell}
      />

      {headSelection === 'grid' ? (
        <div className="p-4 grid grid-cols-1 xl:grid-cols-2 gap-4 bg-[#121214]">
          {([0, 1, 2, 3] as const).map((h) => (
            <SingleMatrix
              key={h}
              title={`Decoder Layer ${layerIndex + 1} · Head ${h + 1}`}
              sourceTokens={result.sourceTokens}
              targetTokens={result.targetTokens}
              matrix={computeMatrixForHead(result, layerIndex, h)}
              colormap={colormap}
              showValues={false}
              threshold={threshold}
              compact
              activeRow={activeRow}
              activeCol={activeCol}
              onCellClick={(r) => onSelectStep(r)}
              onCellHover={onHoverCell}
            />
          ))}
        </div>
      ) : (
        <SingleMatrix
          sourceTokens={result.sourceTokens}
          targetTokens={result.targetTokens}
          matrix={primaryMatrix}
          colormap={colormap}
          showValues={showValues}
          threshold={threshold}
          activeRow={activeRow}
          activeCol={activeCol}
          onCellClick={(r) => onSelectStep(r)}
          onCellHover={onHoverCell}
        />
      )}
    </div>
  );
};
