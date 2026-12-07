import React, { useState } from 'react';
import type { ModelTrainingInfo } from '../types';

interface ArchitectureViewProps {
  modelInfo: ModelTrainingInfo | null;
}

type ModuleKey = 'encoder' | 'attention' | 'decoder' | 'output';

const MODULE_DETAILS: Record<
  ModuleKey,
  {
    title: string;
    subtitle: string;
    equation: string;
    shapes: string[];
    explanation: string;
  }
> = {
  encoder: {
    title: '2-Layer Bidirectional GRU Encoder',
    subtitle: 'Contextualizes every source word with both left-to-right and right-to-left recurrent passes',
    equation:
      'e_j^(1) = tanh(W_enc1 [h_j^→ ; h_j^←]),   e_j^(2) = tanh(W_enc2 [h_j^→2 ; h_j^←2]) + 0.5 · e_j^(1)',
    shapes: [
      'Source Embedding: [S, 32]',
      'Bi-GRU Layer 1 (Fwd + Bwd): [S, 64] → [S, 32]',
      'Bi-GRU Layer 2 + Residual: [S, 64] → [S, 32]',
      'Bridge State Init: [2·32] → [32] per decoder layer',
    ],
    explanation:
      'A unidirectional RNN only encodes past words when reading left-to-right. By running forward and backward GRUs at both encoder layers, each state e_j captures the surrounding grammatical context—essential for French gender agreement and adjective-noun reordering.',
  },
  attention: {
    title: 'Multi-Layer 4-Head Scaled Dot-Product Cross-Attention',
    subtitle: 'Independent cross-attention modules at Decoder Layer 1 and Decoder Layer 2',
    equation:
      'α_{t,j}^(l,h) = softmax_j( (W_Q^(l,h) s_t^(l)) · (W_K^(l,h) e_j^(l)) / √8 )',
    shapes: [
      '4 Heads × 8 dims = 32d total projection',
      'Queries Q from Decoder Layer l state: [1, 32]',
      'Keys K & Values V from Encoder Layer l: [S, 32]',
      'Context c_t^(l) = W_O^(l) · Concat_h(Σ_j α_{t,j}^(l,h) v_{j}^(l,h))',
    ],
    explanation:
      'Instead of compressing the entire English sentence into a single fixed vector, each decoding step queries all S encoder hidden states across 4 parallel subspaces. Different heads specialize in subject tracking, verb agreement, negation bracketing ("ne ... pas"), and punctuation boundaries.',
  },
  decoder: {
    title: '2-Layer Stacked Recurrent GRU Decoder',
    subtitle: 'Autoregressive sequence generation conditioned on previous token and attention context',
    equation:
      's_t^(1) = GRU_1([E_tgt(y_{t-1}) ; c_{t-1}^(2)], s_{t-1}^(1)),   s_t^(2) = GRU_2([s_t^(1) ; c_t^(1)], s_{t-1}^(2))',
    shapes: [
      'Target Embedding: [32]',
      'Layer 1 Input [y_{t-1}, c_{t-1}^(2)]: [64] → s_t^(1): [32]',
      'Layer 2 Input [s_t^(1), c_t^(1)]: [64] → s_t^(2): [32]',
    ],
    explanation:
      'Layer 1 fuses the previous emitted French token with the previous step’s Layer 2 context to form a syntactic query. After Layer 1 attends over Encoder Layer 1, Layer 2 refines the representation and executes a second cross-attention lookup over Encoder Layer 2.',
  },
  output: {
    title: 'Deep Output Projection & Vocabulary Softmax',
    subtitle: 'Combines recurrent state and retrieved source context to score French vocabulary tokens',
    equation:
      'u_t = tanh(W_u [s_t^(2) ; c_t^(2)] + b_u),   P(y_t | y_{<t}, x) = softmax(W_out u_t + b_out)',
    shapes: [
      'Concatenation [s_t^(2) ; c_t^(2)]: [64]',
      'Bottleneck Hidden u_t: [32]',
      'Vocabulary Logits: [334] → Softmax Probabilities',
    ],
    explanation:
      'By concatenating the decoder hidden state with the freshly attended context vector c_t^(2) right before the output projection, the model can directly copy or align lexical semantics without forcing everything through the recurrent bottleneck.',
  },
};

export const ArchitectureView: React.FC<ArchitectureViewProps> = ({ modelInfo }) => {
  const [selectedModule, setSelectedModule] = useState<ModuleKey>('attention');
  const active = MODULE_DETAILS[selectedModule];

  return (
    <div className="space-y-4">
      <div className="bg-[#1a1a1c] border border-white/10 rounded p-6">
        <div className="flex flex-wrap items-baseline justify-between gap-4 pb-5 border-b border-white/10">
          <div>
            <h1 className="font-display text-xl font-extrabold uppercase tracking-[-0.04em] text-zinc-100">
              Recurrent Encoder-Decoder Architecture
            </h1>
            <p className="text-xs text-zinc-400 mt-1">
              Click any block in the computational graph to inspect tensor shapes and forward equations.
            </p>
          </div>
          {modelInfo && (
            <div className="flex items-center gap-6 text-xs font-mono tabular-nums text-zinc-400">
              <span>
                Params:{' '}
                <strong className="text-zinc-100">
                  {modelInfo.architecture.totalParameters.toLocaleString()}
                </strong>
              </span>
              <span>
                d_model: <strong className="text-zinc-100">{modelInfo.architecture.dModel}</strong>
              </span>
              <span>
                Heads:{' '}
                <strong className="text-blue-400">
                  {modelInfo.architecture.numHeads} × {modelInfo.architecture.headDim}d
                </strong>
              </span>
            </div>
          )}
        </div>

        {/* Interactive SVG Architecture Schematic */}
        <div className="py-6 overflow-x-auto">
          <svg
            viewBox="0 0 980 300"
            className="w-full min-w-[780px] h-[285px] select-none"
            role="img"
            aria-label="Interactive Seq2Seq Architecture Diagram"
          >
            <defs>
              <marker
                id="arrowDark"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#71717a" />
              </marker>
              <marker
                id="arrowBlueDark"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#3b82f6" />
              </marker>
            </defs>

            {/* Encoder Block */}
            <g onClick={() => setSelectedModule('encoder')} className="cursor-pointer">
              <rect
                x={28}
                y={30}
                width={250}
                height={226}
                rx={4}
                fill={selectedModule === 'encoder' ? 'rgba(59, 130, 246, 0.14)' : '#141416'}
                stroke={selectedModule === 'encoder' ? '#3b82f6' : 'rgba(228,228,231,0.14)'}
                strokeWidth={selectedModule === 'encoder' ? 2 : 1}
              />
              <text x={48} y={58} className="fill-zinc-100 text-[13px] font-semibold">
                Encoder (2-Layer Bi-GRU)
              </text>
              <text x={48} y={76} className="fill-zinc-400 text-[11px] font-mono">
                x_1 ... x_S → e^(1), e^(2) ∈ R^32
              </text>

              <rect x={48} y={96} width={210} height={44} rx={2} fill="#1a1a1c" stroke="rgba(228,228,231,0.12)" />
              <text x={153} y={116} textAnchor="middle" className="fill-zinc-200 text-[11px] font-medium">
                Layer 2 Bi-GRU + Residual
              </text>
              <text x={153} y={131} textAnchor="middle" className="fill-zinc-400 text-[10px] font-mono">
                [h→2 ; h←2] → e_j^(2)
              </text>

              <rect x={48} y={156} width={210} height={44} rx={2} fill="#1a1a1c" stroke="rgba(228,228,231,0.12)" />
              <text x={153} y={176} textAnchor="middle" className="fill-zinc-200 text-[11px] font-medium">
                Layer 1 Bi-GRU
              </text>
              <text x={153} y={191} textAnchor="middle" className="fill-zinc-400 text-[10px] font-mono">
                [h→1 ; h←1] → e_j^(1)
              </text>

              <rect x={48} y={214} width={210} height={28} rx={2} fill="#09090b" stroke="rgba(228,228,231,0.1)" />
              <text x={153} y={232} textAnchor="middle" className="fill-zinc-300 text-[11px] font-mono">
                English Embeddings ({modelInfo?.architecture.srcVocabSize ?? 227} × 32)
              </text>
            </g>

            {/* Attention Block */}
            <g onClick={() => setSelectedModule('attention')} className="cursor-pointer">
              <rect
                x={338}
                y={46}
                width={230}
                height={194}
                rx={4}
                fill={selectedModule === 'attention' ? 'rgba(59, 130, 246, 0.14)' : '#141416'}
                stroke={selectedModule === 'attention' ? '#3b82f6' : 'rgba(228,228,231,0.14)'}
                strokeWidth={selectedModule === 'attention' ? 2 : 1}
              />
              <text x={358} y={74} className="fill-zinc-100 text-[13px] font-semibold">
                4-Head Cross-Attention
              </text>
              <text x={358} y={92} className="fill-zinc-400 text-[11px] font-mono">
                Layers 1 & 2 · d_k = 8
              </text>

              <rect x={358} y={110} width={190} height={50} rx={2} fill="#1a1a1c" stroke="rgba(228,228,231,0.12)" />
              <text x={453} y={130} textAnchor="middle" className="fill-blue-400 text-[11px] font-semibold">
                Layer 2 Attention (4 Heads)
              </text>
              <text x={453} y={147} textAnchor="middle" className="fill-zinc-400 text-[10px] font-mono">
                Q: s_t^(2) · K,V: e^(2) → c_t^(2)
              </text>

              <rect x={358} y={172} width={190} height={50} rx={2} fill="#1a1a1c" stroke="rgba(228,228,231,0.12)" />
              <text x={453} y={192} textAnchor="middle" className="fill-blue-400 text-[11px] font-semibold">
                Layer 1 Attention (4 Heads)
              </text>
              <text x={453} y={209} textAnchor="middle" className="fill-zinc-400 text-[10px] font-mono">
                Q: s_t^(1) · K,V: e^(1) → c_t^(1)
              </text>
            </g>

            {/* Decoder Block */}
            <g onClick={() => setSelectedModule('decoder')} className="cursor-pointer">
              <rect
                x={628}
                y={30}
                width={200}
                height={226}
                rx={4}
                fill={selectedModule === 'decoder' ? 'rgba(59, 130, 246, 0.14)' : '#141416'}
                stroke={selectedModule === 'decoder' ? '#3b82f6' : 'rgba(228,228,231,0.14)'}
                strokeWidth={selectedModule === 'decoder' ? 2 : 1}
              />
              <text x={646} y={58} className="fill-zinc-100 text-[13px] font-semibold">
                Decoder (2-Layer GRU)
              </text>
              <text x={646} y={76} className="fill-zinc-400 text-[11px] font-mono">
                Autoregressive step t
              </text>

              <rect x={646} y={96} width={164} height={44} rx={2} fill="#1a1a1c" stroke="rgba(228,228,231,0.12)" />
              <text x={728} y={116} textAnchor="middle" className="fill-zinc-200 text-[11px] font-medium">
                Decoder GRU Layer 2
              </text>
              <text x={728} y={131} textAnchor="middle" className="fill-zinc-400 text-[10px] font-mono">
                [s_t^(1) ; c_t^(1)] → s_t^(2)
              </text>

              <rect x={646} y={156} width={164} height={44} rx={2} fill="#1a1a1c" stroke="rgba(228,228,231,0.12)" />
              <text x={728} y={176} textAnchor="middle" className="fill-zinc-200 text-[11px] font-medium">
                Decoder GRU Layer 1
              </text>
              <text x={728} y={191} textAnchor="middle" className="fill-zinc-400 text-[10px] font-mono">
                [y_&#123;t-1&#125; ; c_&#123;t-1&#125;] → s_t^(1)
              </text>

              <rect x={646} y={214} width={164} height={28} rx={2} fill="#09090b" stroke="rgba(228,228,231,0.1)" />
              <text x={728} y={232} textAnchor="middle" className="fill-zinc-300 text-[11px] font-mono">
                French Token y_&#123;t-1&#125;
              </text>
            </g>

            {/* Output Projection */}
            <g onClick={() => setSelectedModule('output')} className="cursor-pointer">
              <rect
                x={872}
                y={82}
                width={94}
                height={128}
                rx={4}
                fill={selectedModule === 'output' ? 'rgba(59, 130, 246, 0.14)' : '#141416'}
                stroke={selectedModule === 'output' ? '#3b82f6' : 'rgba(228,228,231,0.14)'}
                strokeWidth={selectedModule === 'output' ? 2 : 1}
              />
              <text x={919} y={118} textAnchor="middle" className="fill-zinc-100 text-[12px] font-semibold">
                Output
              </text>
              <text x={919} y={136} textAnchor="middle" className="fill-zinc-400 text-[10px] font-mono">
                tanh + Linear
              </text>
              <text x={919} y={160} textAnchor="middle" className="fill-blue-400 text-[11px] font-mono font-semibold">
                Softmax
              </text>
              <text x={919} y={178} textAnchor="middle" className="fill-zinc-400 text-[10px] font-mono">
                {modelInfo?.architecture.tgtVocabSize ?? 334} classes
              </text>
            </g>

            {/* Arrows */}
            <line x1={278} y1={134} x2={334} y2={134} stroke="#3b82f6" strokeWidth={1.6} markerEnd="url(#arrowBlueDark)" />
            <line x1={278} y1={196} x2={334} y2={196} stroke="#3b82f6" strokeWidth={1.6} markerEnd="url(#arrowBlueDark)" />
            <line x1={568} y1={128} x2={624} y2={128} stroke="#3b82f6" strokeWidth={1.6} markerEnd="url(#arrowBlueDark)" />
            <line x1={568} y1={190} x2={624} y2={190} stroke="#3b82f6" strokeWidth={1.6} markerEnd="url(#arrowBlueDark)" />
            <line x1={828} y1={146} x2={868} y2={146} stroke="#71717a" strokeWidth={1.6} markerEnd="url(#arrowDark)" />
          </svg>
        </div>
      </div>

      {/* Selected Module Deep Dive */}
      <div className="bg-[#1a1a1c] border border-white/10 rounded p-6">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-white/10">
          <div>
            <h2 className="font-display text-base font-extrabold uppercase tracking-[-0.03em] text-zinc-100">
              {active.title}
            </h2>
            <p className="text-xs text-zinc-400 mt-0.5">{active.subtitle}</p>
          </div>
          <div className="grid grid-cols-4 gap-0.5 p-0.5 bg-black rounded border border-white/10">
            {(['encoder', 'attention', 'decoder', 'output'] as ModuleKey[]).map((key) => (
              <button
                key={key}
                type="button"
                onClick={() => setSelectedModule(key)}
                className={`px-3 py-1.5 text-[11px] font-mono uppercase rounded-[2px] transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  selectedModule === key
                    ? 'bg-[#1a1a1c] text-zinc-100 font-semibold'
                    : 'text-zinc-500 hover:text-zinc-200'
                }`}
              >
                {key}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 pt-5">
          <div className="lg:col-span-2 space-y-4">
            <div className="bg-black border border-white/10 rounded p-4">
              <div className="font-mono text-[10px] uppercase tracking-[0.15em] text-zinc-500 mb-1.5">
                Forward Computation
              </div>
              <div className="font-mono text-xs sm:text-sm text-blue-400 break-words leading-relaxed">
                {active.equation}
              </div>
            </div>
            <p className="text-sm text-zinc-300 leading-relaxed">{active.explanation}</p>
          </div>

          <div className="bg-black border border-white/10 rounded p-4">
            <div className="font-mono text-[10px] uppercase tracking-[0.15em] text-zinc-400 mb-3">
              Tensor Dimensions
            </div>
            <ul className="space-y-2 text-xs font-mono text-zinc-300 tabular-nums">
              {active.shapes.map((s) => (
                <li key={s} className="pb-2 border-b border-white/10 last:border-none last:pb-0">
                  {s}
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
};
