import React, { useCallback, useEffect, useState } from 'react';
import { ArrowRight, Download } from 'lucide-react';
import {
  AttentionHeatmap,
  type HeadSelection,
} from './components/AttentionHeatmap';
import { StepInspector } from './components/StepInspector';
import { ArchitectureView } from './components/ArchitectureView';
import { TrainingMetricsView } from './components/TrainingMetricsView';
import { CorpusExplorerView } from './components/CorpusExplorerView';
import type {
  AttentionMode,
  ColormapName,
  DecodingStrategy,
  ModelTrainingInfo,
  TranslationResult,
} from './types';

type ActiveTab = 'visualizer' | 'architecture' | 'training' | 'corpus';

interface ProbePreset {
  label: string;
  phenomenon: string;
  text: string;
}

const PROBE_PRESETS: ProbePreset[] = [
  {
    label: 'Adjective Inversion',
    phenomenon: 'EN [red book] → FR [livre rouge]',
    text: 'she reads a red book in the garden .',
  },
  {
    label: 'Negation Bracketing',
    phenomenon: 'EN [do not] → FR [ne ... pas]',
    text: 'i do not understand this sentence .',
  },
  {
    label: 'Neural Domain',
    phenomenon: 'Multi-noun reordering',
    text: 'the neural network translates the sentence .',
  },
  {
    label: 'Interrogative',
    phenomenon: 'Question focus alignment',
    text: 'where is the train station ?',
  },
  {
    label: 'Compound Future',
    phenomenon: 'Auxiliary verb alignment',
    text: 'we are going to the library tomorrow morning .',
  },
  {
    label: 'Past Tense',
    phenomenon: 'Passé composé auxiliary',
    text: 'the scientist analyzed the complex report today .',
  },
  {
    label: 'OOV Stress Test',
    phenomenon: 'Demonstrates <unk> fallback',
    text: 'the astronaut reads a purple book yesterday .',
  },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('visualizer');
  const [sourceInput, setSourceInput] = useState<string>(PROBE_PRESETS[1].text);
  const [layerIndex, setLayerIndex] = useState<0 | 1>(1);
  const [headSelection, setHeadSelection] = useState<HeadSelection>('mean');
  const [attentionMode, setAttentionMode] = useState<AttentionMode>('learned');
  const [decodingStrategy, setDecodingStrategy] = useState<DecodingStrategy>('greedy');
  const [colormap, setColormap] = useState<ColormapName>('cobalt');
  const [threshold, setThreshold] = useState<number>(0);
  const [showValues, setShowValues] = useState<boolean>(true);

  const [result, setResult] = useState<TranslationResult | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelTrainingInfo | null>(null);

  const [selectedStep, setSelectedStep] = useState<number | null>(0);
  const [hoveredCell, setHoveredCell] = useState<{ row: number; col: number } | null>(null);

  const runTranslate = useCallback(
    async (
      text: string,
      attnMode: AttentionMode = attentionMode,
      strategy: DecodingStrategy = decodingStrategy
    ) => {
      const trimmed = text.trim();
      if (!trimmed) {
        setError('Enter an English source sentence to translate and inspect.');
        return;
      }
      setLoading(true);
      setError(null);
      try {
        const res = await fetch('/api/translate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            text: trimmed,
            attentionMode: attnMode,
            decodingStrategy: strategy,
          }),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data?.error || 'Translation request failed');
        }
        setResult(data as TranslationResult);
        setSelectedStep(0);
        setHoveredCell(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Unable to reach translation API');
      } finally {
        setLoading(false);
      }
    },
    [attentionMode, decodingStrategy]
  );

  useEffect(() => {
    fetch('/api/model-info')
      .then((r) => (r.ok ? r.json() : null))
      .then((info) => {
        if (info) setModelInfo(info);
      })
      .catch(() => {});

    runTranslate(PROBE_PRESETS[1].text, 'learned', 'greedy');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleAttentionModeChange = (mode: AttentionMode) => {
    setAttentionMode(mode);
    runTranslate(sourceInput, mode, decodingStrategy);
  };

  const handleDecodingChange = (strategy: DecodingStrategy) => {
    setDecodingStrategy(strategy);
    runTranslate(sourceInput, attentionMode, strategy);
  };

  const handlePresetClick = (preset: ProbePreset) => {
    setSourceInput(preset.text);
    runTranslate(preset.text, attentionMode, decodingStrategy);
  };

  const handleLoadFromSubView = (sentence: string) => {
    setSourceInput(sentence);
    setActiveTab('visualizer');
    runTranslate(sentence, attentionMode, decodingStrategy);
  };

  const handleExportMatrix = () => {
    if (!result) return;
    const payload = {
      exportedAt: new Date().toISOString(),
      sourceText: result.sourceText,
      translation: result.translation,
      sourceTokens: result.sourceTokens,
      targetTokens: result.targetTokens,
      attentionMode: result.attentionMode,
      decodingStrategy: result.decodingStrategy,
      attentionByLayerAndHead: result.attention,
      steps: result.steps,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'attention-matrix-trace.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  const inspectedStepIndex =
    hoveredCell?.row ?? (selectedStep !== null ? selectedStep : 0);

  return (
    <div className="min-h-screen lg:h-screen lg:overflow-hidden flex flex-col bg-[#111113] text-[#e4e4e7]">
      {/* Strict 3-Zone Top Bar */}
      <header className="h-16 shrink-0 bg-[#111113] border-b border-white/10 px-6 flex items-center justify-between gap-8">
        {/* Zone 1: Single-line Brand Wordmark */}
        <button
          type="button"
          onClick={() => setActiveTab('visualizer')}
          className="font-display text-lg sm:text-xl font-extrabold uppercase tracking-[-0.04em] text-[#e4e4e7] whitespace-nowrap shrink-0 cursor-pointer"
        >
          AttentioScope
        </button>

        {/* Zone 2: 4 Clean Single-Line Nav Links */}
        <nav className="flex items-center gap-6 overflow-x-auto" aria-label="Primary Navigation">
          {(
            [
              ['visualizer', 'Visualizer'],
              ['architecture', 'Architecture'],
              ['training', 'Training'],
              ['corpus', 'Corpus'],
            ] as [ActiveTab, string][]
          ).map(([id, label]) => {
            const isActive = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`py-1 font-mono text-xs uppercase tracking-[0.06em] transition-colors whitespace-nowrap shrink-0 border-b cursor-pointer ${
                  isActive
                    ? 'text-[#3b82f6] border-[#3b82f6]'
                    : 'text-[#a1a1aa] border-transparent hover:text-[#e4e4e7]'
                }`}
              >
                {label}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: 1 Primary Action */}
        <div className="shrink-0">
          <button
            type="button"
            onClick={handleExportMatrix}
            disabled={!result}
            className="px-4 py-2 text-xs font-semibold uppercase tracking-[0.05em] text-white bg-[#3b82f6] rounded-[2px] hover:bg-blue-500 disabled:opacity-40 transition-colors whitespace-nowrap shrink-0 inline-flex items-center gap-2 cursor-pointer disabled:cursor-not-allowed"
          >
            <Download className="w-3.5 h-3.5" />
            Export Matrix
          </button>
        </div>
      </header>

      {/* Main Content Area */}
      {activeTab === 'visualizer' ? (
        <main className="flex-1 flex flex-col lg:flex-row lg:overflow-hidden">
          {/* Left Fixed Control & Parameter Sidebar */}
          <aside className="w-full lg:w-[340px] shrink-0 bg-[#1a1a1c] border-b lg:border-b-0 lg:border-r border-white/10 lg:overflow-y-auto p-6 space-y-5">
            <div>
              <div className="font-mono text-[10px] uppercase tracking-[0.15em] text-[#a1a1aa] mb-2.5">
                Configuration
              </div>

              <div className="bg-[#1a1a1c] border border-white/10 rounded p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <label
                    htmlFor="source-input"
                    className="font-mono text-[10px] uppercase tracking-[0.15em] text-[#a1a1aa]"
                  >
                    Source Sentence (EN)
                  </label>
                  <span className="text-[10px] font-mono text-zinc-500 tabular-nums">
                    EN → FR
                  </span>
                </div>

                <textarea
                  id="source-input"
                  rows={2}
                  value={sourceInput}
                  onChange={(e) => setSourceInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && !e.shiftKey) {
                      e.preventDefault();
                      runTranslate(sourceInput);
                    }
                  }}
                  placeholder="Enter English sentence…"
                  className="w-full bg-black border border-white/10 text-[#e4e4e7] p-3 font-mono text-[13px] rounded-[2px] focus:outline-none focus:border-[#3b82f6] resize-none"
                />

                <button
                  type="button"
                  onClick={() => runTranslate(sourceInput)}
                  disabled={loading}
                  className="w-full py-2.5 px-4 text-xs font-semibold uppercase tracking-[0.05em] text-white bg-[#3b82f6] hover:bg-blue-500 disabled:opacity-60 rounded-[2px] transition-colors inline-flex items-center justify-center gap-2 whitespace-nowrap cursor-pointer"
                >
                  {loading ? 'Decoding Sequence…' : 'Trace Attention'}
                  {!loading && <ArrowRight className="w-3.5 h-3.5" />}
                </button>

                {result && result.oovTokens.length > 0 && (
                  <div className="p-2.5 bg-amber-500/10 border border-amber-500/30 rounded-[2px] text-[11px] font-mono text-amber-200 leading-relaxed">
                    <span className="font-semibold text-amber-400">▲ OOV:</span>{' '}
                    {result.oovTokens.join(', ')} mapped to &lt;unk&gt;.
                  </div>
                )}

                {error && (
                  <div className="p-2.5 bg-rose-500/10 border border-rose-500/30 rounded-[2px] text-[11px] font-mono text-rose-200">
                    <span className="font-semibold text-rose-400">✖ Error:</span> {error}
                  </div>
                )}
              </div>
            </div>

            {/* Linguistic Probes */}
            <div>
              <div className="font-mono text-[10px] uppercase tracking-[0.15em] text-[#a1a1aa] mb-2">
                Linguistic Probes
              </div>
              <div className="space-y-1.5">
                {PROBE_PRESETS.map((preset) => {
                  const isCurrent =
                    sourceInput.trim().toLowerCase() === preset.text.toLowerCase();
                  return (
                    <button
                      key={preset.label}
                      type="button"
                      onClick={() => handlePresetClick(preset)}
                      className={`w-full text-left p-2.5 rounded-[2px] border transition-colors cursor-pointer ${
                        isCurrent
                          ? 'border-[#3b82f6] bg-[#3b82f6]/15'
                          : 'bg-black/30 border-white/10 hover:border-zinc-500'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-[#3b82f6]">
                          {preset.label}
                        </span>
                        <span className="text-[10px] font-mono text-zinc-500 truncate">
                          {preset.phenomenon}
                        </span>
                      </div>
                      <div className="font-mono text-xs text-zinc-200 truncate mt-1">
                        {preset.text}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Decoder Params */}
            <div>
              <div className="font-mono text-[10px] uppercase tracking-[0.15em] text-[#a1a1aa] mb-2">
                Decoder Params
              </div>
              <div className="bg-[#1a1a1c] border border-white/10 rounded p-3.5 space-y-3.5">
                <div>
                  <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#a1a1aa] mb-1.5">
                    Layer
                  </div>
                  <div className="grid grid-cols-2 bg-black p-0.5 rounded-[4px] border border-white/5">
                    {(
                      [
                        [0, 'Syntactic'],
                        [1, 'Semantic'],
                      ] as [0 | 1, string][]
                    ).map(([idx, label]) => (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => setLayerIndex(idx)}
                        className={`py-1.5 text-[11px] font-mono rounded-[2px] transition-colors whitespace-nowrap cursor-pointer ${
                          layerIndex === idx
                            ? 'bg-[#1a1a1c] text-[#e4e4e7]'
                            : 'text-[#a1a1aa] hover:text-zinc-200'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#a1a1aa] mb-1.5">
                    Heads
                  </div>
                  <div className="grid grid-cols-3 gap-0.5 bg-black p-0.5 rounded-[4px] border border-white/5">
                    {(
                      [
                        ['mean', 'Mean'],
                        ['0', 'H1'],
                        ['1', 'H2'],
                        ['2', 'H3'],
                        ['3', 'H4'],
                        ['grid', '2×2'],
                      ] as [HeadSelection, string][]
                    ).map(([val, label]) => (
                      <button
                        key={val}
                        type="button"
                        onClick={() => setHeadSelection(val)}
                        className={`py-1.5 text-[11px] font-mono rounded-[2px] transition-colors whitespace-nowrap cursor-pointer ${
                          headSelection === val
                            ? 'bg-[#1a1a1c] text-[#3b82f6] font-semibold'
                            : 'text-[#a1a1aa] hover:text-zinc-200'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#a1a1aa] mb-1.5">
                    Strategy
                  </div>
                  <div className="grid grid-cols-2 bg-black p-0.5 rounded-[4px] border border-white/5">
                    {(
                      [
                        ['greedy', 'Greedy'],
                        ['beam', 'Beam (k=3)'],
                      ] as [DecodingStrategy, string][]
                    ).map(([strat, label]) => (
                      <button
                        key={strat}
                        type="button"
                        onClick={() => handleDecodingChange(strat)}
                        className={`py-1.5 text-[11px] font-mono rounded-[2px] transition-colors whitespace-nowrap cursor-pointer ${
                          decodingStrategy === strat
                            ? 'bg-[#1a1a1c] text-[#e4e4e7]'
                            : 'text-[#a1a1aa] hover:text-zinc-200'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-[#a1a1aa] mb-1.5">
                    Attention Ablation
                  </div>
                  <div className="grid grid-cols-3 bg-black p-0.5 rounded-[4px] border border-white/5">
                    {(
                      [
                        ['learned', 'Learned'],
                        ['uniform', 'Uniform'],
                        ['none', 'Disabled'],
                      ] as [AttentionMode, string][]
                    ).map(([mode, label]) => (
                      <button
                        key={mode}
                        type="button"
                        onClick={() => handleAttentionModeChange(mode)}
                        className={`py-1.5 text-[11px] font-mono rounded-[2px] transition-colors whitespace-nowrap cursor-pointer ${
                          attentionMode === mode
                            ? 'bg-[#1a1a1c] text-[#e4e4e7]'
                            : 'text-[#a1a1aa] hover:text-zinc-200'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="pt-2 border-t border-white/10 space-y-3">
                  <div>
                    <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-[0.14em] text-[#a1a1aa] mb-1.5">
                      <span>Colormap</span>
                      <span className="text-zinc-300">{colormap}</span>
                    </div>
                    <div className="grid grid-cols-4 bg-black p-0.5 rounded-[4px] border border-white/5">
                      {(['cobalt', 'viridis', 'amber', 'slate'] as ColormapName[]).map(
                        (cm) => (
                          <button
                            key={cm}
                            type="button"
                            onClick={() => setColormap(cm)}
                            className={`py-1 text-[10px] font-mono uppercase rounded-[2px] transition-colors cursor-pointer ${
                              colormap === cm
                                ? 'bg-[#1a1a1c] text-[#e4e4e7]'
                                : 'text-[#a1a1aa] hover:text-zinc-200'
                            }`}
                          >
                            {cm}
                          </button>
                        )
                      )}
                    </div>
                  </div>

                  <div>
                    <div className="flex items-center justify-between text-[11px] font-mono mb-1">
                      <label htmlFor="threshold-slider" className="text-[#a1a1aa] uppercase tracking-[0.12em] text-[10px]">
                        Threshold τ
                      </label>
                      <span className="tabular-nums text-zinc-200">
                        α ≥ {threshold.toFixed(2)}
                      </span>
                    </div>
                    <input
                      id="threshold-slider"
                      type="range"
                      min={0}
                      max={0.4}
                      step={0.02}
                      value={threshold}
                      onChange={(e) => setThreshold(Number(e.target.value))}
                      className="w-full accent-[#3b82f6] cursor-pointer"
                    />
                  </div>

                  <label className="flex items-center justify-between text-[11px] font-mono text-zinc-300 cursor-pointer">
                    <span>Show cell weights</span>
                    <input
                      type="checkbox"
                      checked={showValues}
                      onChange={(e) => setShowValues(e.target.checked)}
                      className="accent-[#3b82f6] rounded-[2px]"
                    />
                  </label>
                </div>
              </div>
            </div>
          </aside>

          {/* Right Main Interpretability Viewport */}
          <section className="flex-1 min-w-0 lg:overflow-y-auto p-6 space-y-5 bg-[radial-gradient(circle_at_50%_50%,#1a1a1e_0%,#111113_100%)]">
            {/* Inference Output Card */}
            <div className="bg-[#1a1a1c] border border-white/10 rounded p-5">
              <div className="font-mono text-[10px] uppercase tracking-[0.15em] text-[#a1a1aa]">
                Inference Output (FR)
              </div>
              <div className="font-mono text-xl sm:text-2xl text-[#e4e4e7] mt-2">
                {result ? result.translation || '(empty)' : 'Decoding…'}
              </div>

              {result && (
                <div className="mt-4 flex flex-wrap items-center gap-1.5">
                  {result.targetTokens.map((tok, idx) => {
                    const isSelected = inspectedStepIndex === idx;
                    return (
                      <button
                        key={`out-tok-${idx}`}
                        type="button"
                        onClick={() => setSelectedStep(idx)}
                        onMouseEnter={() =>
                          setHoveredCell({ row: idx, col: hoveredCell?.col ?? 0 })
                        }
                        onMouseLeave={() => setHoveredCell(null)}
                        className={`px-2.5 py-1 text-xs font-mono rounded-[2px] transition-colors cursor-pointer whitespace-nowrap ${
                          isSelected
                            ? 'bg-[#3b82f6] text-white font-semibold'
                            : 'bg-white/10 text-[#a1a1aa] hover:text-white'
                        }`}
                      >
                        {tok}
                      </button>
                    );
                  })}
                </div>
              )}

              {result && (
                <div className="flex flex-wrap items-center justify-between gap-4 border-t border-white/10 pt-4 mt-4 font-mono text-xs tabular-nums">
                  <div
                    className={
                      result.attentionMode === 'learned'
                        ? 'text-[#10b981]'
                        : 'text-amber-400'
                    }
                  >
                    {result.attentionMode === 'learned'
                      ? '● Learned Attention'
                      : result.attentionMode === 'uniform'
                      ? '▲ Uniform Attention (1/S)'
                      : '✖ Attention Disabled'}
                  </div>
                  <div className="text-zinc-400">
                    {result.steps.length} steps / {result.latencyMs.toFixed(1)}ms
                  </div>
                </div>
              )}
            </div>

            {/* Cross-Attention Matrix & Bipartite Ribbon */}
            {result ? (
              <AttentionHeatmap
                result={result}
                layerIndex={layerIndex}
                headSelection={headSelection}
                colormap={colormap}
                showValues={showValues}
                threshold={threshold}
                selectedStep={selectedStep}
                hoveredCell={hoveredCell}
                onSelectStep={(step) => setSelectedStep(step)}
                onHoverCell={setHoveredCell}
              />
            ) : (
              <div className="bg-[#1a1a1c] border border-white/10 rounded p-12 text-center font-mono text-xs text-zinc-400">
                Running encoder-decoder inference…
              </div>
            )}

            {/* Softmax Distribution & Step Telemetry */}
            {result && result.steps.length > 0 && (
              <StepInspector
                result={result}
                layerIndex={layerIndex}
                headSelection={headSelection}
                stepIndex={Math.min(inspectedStepIndex, result.steps.length - 1)}
              />
            )}
          </section>
        </main>
      ) : (
        <main className="flex-1 lg:overflow-y-auto p-6 bg-[radial-gradient(circle_at_50%_50%,#1a1a1e_0%,#111113_100%)]">
          <div className="max-w-[1360px] mx-auto">
            {activeTab === 'architecture' && <ArchitectureView modelInfo={modelInfo} />}
            {activeTab === 'training' && (
              <TrainingMetricsView
                modelInfo={modelInfo}
                onLoadSentence={handleLoadFromSubView}
              />
            )}
            {activeTab === 'corpus' && (
              <CorpusExplorerView onSelectSentence={handleLoadFromSubView} />
            )}
          </div>
        </main>
      )}
    </div>
  );
}
