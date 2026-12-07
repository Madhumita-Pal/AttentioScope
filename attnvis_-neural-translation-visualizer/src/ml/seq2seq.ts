import {
  EOS_ID,
  PAD_ID,
  SOS_ID,
  type Vocabulary,
  detokenize,
  encodeTokens,
  tokenize,
} from './tokenizer.ts';

export interface Seq2SeqConfig {
  dModel: number; // 48
  numLayers: number; // 2
  numHeads: number; // 4
  headDim: number; // 12 (dModel / numHeads)
  maxDecodeLen: number;
}

export interface LinearLayer {
  inDim: number;
  outDim: number;
  w: Float64Array; // [outDim * inDim]
  b: Float64Array; // [outDim]
}

export interface GruLayer {
  inDim: number;
  hiddenDim: number;
  // Concatenated input [x, h_prev] -> gates z, r, n
  wz: LinearLayer;
  wr: LinearLayer;
  wn: LinearLayer; // W_n * x + U_n * (r * h_prev) + b_n
  un: LinearLayer; // recurrent part for candidate state
}

export interface MultiHeadAttentionLayer {
  dModel: number;
  numHeads: number;
  headDim: number;
  wq: LinearLayer;
  wk: LinearLayer;
  wv: LinearLayer;
  wo: LinearLayer;
}

export interface Seq2SeqWeights {
  config: Seq2SeqConfig;
  srcVocab: Vocabulary;
  tgtVocab: Vocabulary;
  srcEmbed: Float64Array; // [srcVocab.size * dModel]
  tgtEmbed: Float64Array; // [tgtVocab.size * dModel]
  encFwd1: GruLayer;
  encBwd1: GruLayer;
  encProj1: LinearLayer; // 2*H -> H
  encFwd2: GruLayer;
  encBwd2: GruLayer;
  encProj2: LinearLayer; // 2*H -> H
  bridge1: LinearLayer; // 2*H -> H
  bridge2: LinearLayer; // 2*H -> H
  decGru1: GruLayer; // inDim = D + H
  decAttn1: MultiHeadAttentionLayer;
  decGru2: GruLayer; // inDim = H + H
  decAttn2: MultiHeadAttentionLayer;
  outHidden: LinearLayer; // 2*H -> H
  outVocab: LinearLayer; // H -> tgtVocab.size
}

export interface TokenCandidate {
  token: string;
  tokenId: number;
  probability: number;
}

export interface StepTrace {
  step: number;
  token: string;
  tokenId: number;
  probability: number;
  entropyBitsLayer1: number;
  entropyBitsLayer2: number;
  topCandidates: TokenCandidate[];
}

export interface TranslationResult {
  sourceText: string;
  sourceTokens: string[];
  sourceTokenIds: number[];
  oovTokens: string[];
  targetTokens: string[];
  translation: string;
  attentionMode: 'learned' | 'uniform' | 'none';
  decodingStrategy: 'greedy' | 'beam';
  // attention[layer][head][tgtStep][srcPos]
  attention: number[][][][];
  // encoderNorms[layer][srcPos]
  encoderNorms: number[][];
  steps: StepTrace[];
  latencyMs: number;
}

function createRng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function makeLinear(inDim: number, outDim: number, rng: () => number, scaleMult = 1.0): LinearLayer {
  const scale = Math.sqrt(2.0 / (inDim + outDim)) * scaleMult;
  const w = new Float64Array(outDim * inDim);
  for (let i = 0; i < w.length; i++) {
    // Approximate Gaussian via sum of uniforms
    const u = rng() + rng() + rng() - 1.5;
    w[i] = u * scale * 1.15;
  }
  return {
    inDim,
    outDim,
    w,
    b: new Float64Array(outDim),
  };
}

function makeGru(inDim: number, hiddenDim: number, rng: () => number): GruLayer {
  return {
    inDim,
    hiddenDim,
    wz: makeLinear(inDim + hiddenDim, hiddenDim, rng),
    wr: makeLinear(inDim + hiddenDim, hiddenDim, rng),
    wn: makeLinear(inDim, hiddenDim, rng),
    un: makeLinear(hiddenDim, hiddenDim, rng),
  };
}

function makeMha(dModel: number, numHeads: number, rng: () => number): MultiHeadAttentionLayer {
  return {
    dModel,
    numHeads,
    headDim: Math.floor(dModel / numHeads),
    wq: makeLinear(dModel, dModel, rng),
    wk: makeLinear(dModel, dModel, rng),
    wv: makeLinear(dModel, dModel, rng),
    wo: makeLinear(dModel, dModel, rng),
  };
}

export function initSeq2SeqWeights(
  srcVocab: Vocabulary,
  tgtVocab: Vocabulary,
  config: Seq2SeqConfig = {
    dModel: 48,
    numLayers: 2,
    numHeads: 4,
    headDim: 12,
    maxDecodeLen: 28,
  },
  seed = 1337
): Seq2SeqWeights {
  const rng = createRng(seed);
  const D = config.dModel;
  const H = config.dModel;

  const srcEmbed = new Float64Array(srcVocab.size * D);
  const tgtEmbed = new Float64Array(tgtVocab.size * D);
  const embScale = 0.25;
  for (let i = 0; i < srcEmbed.length; i++) srcEmbed[i] = (rng() * 2 - 1) * embScale;
  for (let i = 0; i < tgtEmbed.length; i++) tgtEmbed[i] = (rng() * 2 - 1) * embScale;

  return {
    config,
    srcVocab,
    tgtVocab,
    srcEmbed,
    tgtEmbed,
    encFwd1: makeGru(D, H, rng),
    encBwd1: makeGru(D, H, rng),
    encProj1: makeLinear(2 * H, H, rng),
    encFwd2: makeGru(H, H, rng),
    encBwd2: makeGru(H, H, rng),
    encProj2: makeLinear(2 * H, H, rng),
    bridge1: makeLinear(2 * H, H, rng),
    bridge2: makeLinear(2 * H, H, rng),
    decGru1: makeGru(D + H, H, rng),
    decAttn1: makeMha(H, config.numHeads, rng),
    decGru2: makeGru(H + H, H, rng),
    decAttn2: makeMha(H, config.numHeads, rng),
    outHidden: makeLinear(2 * H, H, rng),
    outVocab: makeLinear(H, tgtVocab.size, rng),
  };
}

// --- Math Primitives ---

function sigmoid(x: number): number {
  if (x > 20) return 1;
  if (x < -20) return 0;
  return 1 / (1 + Math.exp(-x));
}

function linearForward(layer: LinearLayer, x: Float64Array, out?: Float64Array): Float64Array {
  const y = out ?? new Float64Array(layer.outDim);
  const { inDim, outDim, w, b } = layer;
  for (let r = 0; r < outDim; r++) {
    let sum = b[r];
    const rowOff = r * inDim;
    for (let c = 0; c < inDim; c++) {
      sum += w[rowOff + c] * x[c];
    }
    y[r] = sum;
  }
  return y;
}

function linearBackward(
  layer: LinearLayer,
  gradLayer: LinearLayer,
  x: Float64Array,
  dy: Float64Array,
  dx: Float64Array
): void {
  const { inDim, outDim, w } = layer;
  const gw = gradLayer.w;
  const gb = gradLayer.b;
  for (let r = 0; r < outDim; r++) {
    const g = dy[r];
    if (g === 0) continue;
    gb[r] += g;
    const rowOff = r * inDim;
    for (let c = 0; c < inDim; c++) {
      gw[rowOff + c] += g * x[c];
      dx[c] += g * w[rowOff + c];
    }
  }
}

interface GruStepCache {
  x: Float64Array;
  hPrev: Float64Array;
  xh: Float64Array;
  z: Float64Array;
  r: Float64Array;
  rh: Float64Array;
  unRh: Float64Array;
  n: Float64Array;
  h: Float64Array;
}

function gruStepForward(gru: GruLayer, x: Float64Array, hPrev: Float64Array): GruStepCache {
  const { inDim, hiddenDim } = gru;
  const xh = new Float64Array(inDim + hiddenDim);
  xh.set(x, 0);
  xh.set(hPrev, inDim);

  const zPre = linearForward(gru.wz, xh);
  const rPre = linearForward(gru.wr, xh);
  const z = new Float64Array(hiddenDim);
  const r = new Float64Array(hiddenDim);
  const rh = new Float64Array(hiddenDim);

  for (let i = 0; i < hiddenDim; i++) {
    z[i] = sigmoid(zPre[i]);
    r[i] = sigmoid(rPre[i]);
    rh[i] = r[i] * hPrev[i];
  }

  const wnX = linearForward(gru.wn, x);
  const unRh = linearForward(gru.un, rh);
  const n = new Float64Array(hiddenDim);
  const h = new Float64Array(hiddenDim);

  for (let i = 0; i < hiddenDim; i++) {
    n[i] = Math.tanh(wnX[i] + unRh[i]);
    h[i] = (1 - z[i]) * n[i] + z[i] * hPrev[i];
  }

  return { x, hPrev, xh, z, r, rh, unRh, n, h };
}

function gruStepBackward(
  gru: GruLayer,
  gradGru: GruLayer,
  cache: GruStepCache,
  dh: Float64Array,
  dxOut: Float64Array,
  dhPrevOut: Float64Array
): void {
  const { inDim, hiddenDim } = gru;
  const { x, hPrev, xh, z, r, rh, n } = cache;

  const dzPre = new Float64Array(hiddenDim);
  const drPre = new Float64Array(hiddenDim);
  const dnPre = new Float64Array(hiddenDim);
  const drh = new Float64Array(hiddenDim);

  for (let i = 0; i < hiddenDim; i++) {
    const dhi = dh[i];
    dhPrevOut[i] += dhi * z[i];
    const dz = dhi * (hPrev[i] - n[i]);
    dzPre[i] = dz * z[i] * (1 - z[i]);

    const dn = dhi * (1 - z[i]);
    dnPre[i] = dn * (1 - n[i] * n[i]);
  }

  linearBackward(gru.wn, gradGru.wn, x, dnPre, dxOut);
  linearBackward(gru.un, gradGru.un, rh, dnPre, drh);

  for (let i = 0; i < hiddenDim; i++) {
    dhPrevOut[i] += drh[i] * r[i];
    const dr = drh[i] * hPrev[i];
    drPre[i] = dr * r[i] * (1 - r[i]);
  }

  const dxh = new Float64Array(inDim + hiddenDim);
  linearBackward(gru.wz, gradGru.wz, xh, dzPre, dxh);
  linearBackward(gru.wr, gradGru.wr, xh, drPre, dxh);

  for (let i = 0; i < inDim; i++) dxOut[i] += dxh[i];
  for (let i = 0; i < hiddenDim; i++) dhPrevOut[i] += dxh[inDim + i];
}

interface MhaForwardResult {
  context: Float64Array; // [dModel]
  weights: number[][]; // [numHeads][srcLen]
  qProj: Float64Array; // [dModel]
  kProjs: Float64Array[]; // [srcLen][dModel]
  vProjs: Float64Array[]; // [srcLen][dModel]
  headCat: Float64Array; // [dModel]
}

function mhaStepForward(
  mha: MultiHeadAttentionLayer,
  queryState: Float64Array,
  encStates: Float64Array[],
  precomputedK?: Float64Array[],
  precomputedV?: Float64Array[],
  attentionMode: 'learned' | 'uniform' | 'none' = 'learned'
): MhaForwardResult {
  const S = encStates.length;
  const { dModel, numHeads, headDim } = mha;
  const qProj = linearForward(mha.wq, queryState);
  const kProjs = precomputedK ?? encStates.map((e) => linearForward(mha.wk, e));
  const vProjs = precomputedV ?? encStates.map((e) => linearForward(mha.wv, e));

  const weights: number[][] = [];
  const headCat = new Float64Array(dModel);
  const invSqrtD = 1.0 / Math.sqrt(headDim);

  if (attentionMode === 'none') {
    const zeroWeights = Array.from({ length: numHeads }, () => new Array(S).fill(0));
    const context = new Float64Array(dModel);
    return { context, weights: zeroWeights, qProj, kProjs, vProjs, headCat };
  }

  for (let h = 0; h < numHeads; h++) {
    const off = h * headDim;
    const wHead = new Array<number>(S);

    if (attentionMode === 'uniform') {
      const u = 1.0 / S;
      for (let j = 0; j < S; j++) wHead[j] = u;
    } else {
      const scores = new Float64Array(S);
      let maxScore = -Infinity;
      for (let j = 0; j < S; j++) {
        let dot = 0;
        const kj = kProjs[j];
        for (let d = 0; d < headDim; d++) {
          dot += qProj[off + d] * kj[off + d];
        }
        const sc = dot * invSqrtD;
        scores[j] = sc;
        if (sc > maxScore) maxScore = sc;
      }
      let sumExp = 0;
      for (let j = 0; j < S; j++) {
        const ex = Math.exp(scores[j] - maxScore);
        wHead[j] = ex;
        sumExp += ex;
      }
      const invSum = 1.0 / (sumExp || 1e-12);
      for (let j = 0; j < S; j++) {
        wHead[j] *= invSum;
      }
    }

    weights.push(wHead);

    for (let j = 0; j < S; j++) {
      const a = wHead[j];
      const vj = vProjs[j];
      for (let d = 0; d < headDim; d++) {
        headCat[off + d] += a * vj[off + d];
      }
    }
  }

  const context = linearForward(mha.wo, headCat);
  return { context, weights, qProj, kProjs, vProjs, headCat };
}

function mhaStepBackward(
  mha: MultiHeadAttentionLayer,
  gradMha: MultiHeadAttentionLayer,
  queryState: Float64Array,
  encStates: Float64Array[],
  res: MhaForwardResult,
  dContext: Float64Array,
  dQueryOut: Float64Array,
  dEncOut: Float64Array[],
  dKAccum: Float64Array[],
  dVAccum: Float64Array[]
): void {
  const S = encStates.length;
  const { dModel, numHeads, headDim } = mha;
  const invSqrtD = 1.0 / Math.sqrt(headDim);

  const dHeadCat = new Float64Array(dModel);
  linearBackward(mha.wo, gradMha.wo, res.headCat, dContext, dHeadCat);

  const dQProj = new Float64Array(dModel);

  for (let h = 0; h < numHeads; h++) {
    const off = h * headDim;
    const wHead = res.weights[h];
    const dAlpha = new Float64Array(S);

    for (let j = 0; j < S; j++) {
      const a = wHead[j];
      const vj = res.vProjs[j];
      const dvj = dVAccum[j];
      let da = 0;
      for (let d = 0; d < headDim; d++) {
        const dhc = dHeadCat[off + d];
        da += dhc * vj[off + d];
        dvj[off + d] += a * dhc;
      }
      dAlpha[j] = da;
    }

    // Softmax Jacobian
    let dotAlphaDAlpha = 0;
    for (let j = 0; j < S; j++) {
      dotAlphaDAlpha += wHead[j] * dAlpha[j];
    }

    for (let j = 0; j < S; j++) {
      const dScore = wHead[j] * (dAlpha[j] - dotAlphaDAlpha) * invSqrtD;
      const kj = res.kProjs[j];
      const dkj = dKAccum[j];
      for (let d = 0; d < headDim; d++) {
        dQProj[off + d] += dScore * kj[off + d];
        dkj[off + d] += dScore * res.qProj[off + d];
      }
    }
  }

  linearBackward(mha.wq, gradMha.wq, queryState, dQProj, dQueryOut);
  void dEncOut;
}

// --- Encoder Forward ---

interface EncoderForwardCache {
  srcIds: number[];
  S: number;
  srcEmbs: Float64Array[];
  fwd1: GruStepCache[];
  bwd1: GruStepCache[];
  cat1: Float64Array[];
  enc1Pre: Float64Array[];
  enc1: Float64Array[];
  fwd2: GruStepCache[];
  bwd2: GruStepCache[];
  cat2: Float64Array[];
  enc2Pre: Float64Array[];
  enc2: Float64Array[];
  summary1: Float64Array;
  summary2: Float64Array;
  decInit1: Float64Array;
  decInit2: Float64Array;
}

function encodeSequence(weights: Seq2SeqWeights, srcIds: number[]): EncoderForwardCache {
  const D = weights.config.dModel;
  const H = weights.config.dModel;
  const S = srcIds.length;

  const srcEmbs: Float64Array[] = new Array(S);
  for (let j = 0; j < S; j++) {
    const id = srcIds[j];
    const emb = new Float64Array(D);
    emb.set(weights.srcEmbed.subarray(id * D, (id + 1) * D));
    srcEmbs[j] = emb;
  }

  // Layer 1 Bi-GRU
  const fwd1: GruStepCache[] = new Array(S);
  const bwd1: GruStepCache[] = new Array(S);
  let hF: Float64Array = new Float64Array(H);
  for (let j = 0; j < S; j++) {
    fwd1[j] = gruStepForward(weights.encFwd1, srcEmbs[j], hF);
    hF = fwd1[j].h;
  }
  let hB: Float64Array = new Float64Array(H);
  for (let j = S - 1; j >= 0; j--) {
    bwd1[j] = gruStepForward(weights.encBwd1, srcEmbs[j], hB);
    hB = bwd1[j].h;
  }

  const cat1: Float64Array[] = new Array(S);
  const enc1Pre: Float64Array[] = new Array(S);
  const enc1: Float64Array[] = new Array(S);
  for (let j = 0; j < S; j++) {
    const c = new Float64Array(2 * H);
    c.set(fwd1[j].h, 0);
    c.set(bwd1[j].h, H);
    cat1[j] = c;
    const p = linearForward(weights.encProj1, c);
    enc1Pre[j] = p;
    const e = new Float64Array(H);
    for (let i = 0; i < H; i++) e[i] = Math.tanh(p[i]);
    enc1[j] = e;
  }

  // Layer 2 Bi-GRU
  const fwd2: GruStepCache[] = new Array(S);
  const bwd2: GruStepCache[] = new Array(S);
  hF = new Float64Array(H);
  for (let j = 0; j < S; j++) {
    fwd2[j] = gruStepForward(weights.encFwd2, enc1[j], hF);
    hF = fwd2[j].h;
  }
  hB = new Float64Array(H);
  for (let j = S - 1; j >= 0; j--) {
    bwd2[j] = gruStepForward(weights.encBwd2, enc1[j], hB);
    hB = bwd2[j].h;
  }

  const cat2: Float64Array[] = new Array(S);
  const enc2Pre: Float64Array[] = new Array(S);
  const enc2: Float64Array[] = new Array(S);
  for (let j = 0; j < S; j++) {
    const c = new Float64Array(2 * H);
    c.set(fwd2[j].h, 0);
    c.set(bwd2[j].h, H);
    cat2[j] = c;
    const p = linearForward(weights.encProj2, c);
    enc2Pre[j] = p;
    const e = new Float64Array(H);
    for (let i = 0; i < H; i++) {
      e[i] = Math.tanh(p[i]) + 0.5 * enc1[j][i];
    }
    enc2[j] = e;
  }

  const summary1 = new Float64Array(2 * H);
  summary1.set(fwd1[S - 1].h, 0);
  summary1.set(bwd1[0].h, H);
  const decInit1 = linearForward(weights.bridge1, summary1);
  for (let i = 0; i < H; i++) decInit1[i] = Math.tanh(decInit1[i]);

  const summary2 = new Float64Array(2 * H);
  summary2.set(fwd2[S - 1].h, 0);
  summary2.set(bwd2[0].h, H);
  const decInit2 = linearForward(weights.bridge2, summary2);
  for (let i = 0; i < H; i++) decInit2[i] = Math.tanh(decInit2[i]);

  return {
    srcIds,
    S,
    srcEmbs,
    fwd1,
    bwd1,
    cat1,
    enc1Pre,
    enc1,
    fwd2,
    bwd2,
    cat2,
    enc2Pre,
    enc2,
    summary1,
    summary2,
    decInit1,
    decInit2,
  };
}

// --- Zero Gradient Structure & Adam State ---

function zeroLinearLike(l: LinearLayer): LinearLayer {
  return {
    inDim: l.inDim,
    outDim: l.outDim,
    w: new Float64Array(l.w.length),
    b: new Float64Array(l.b.length),
  };
}

function zeroGruLike(g: GruLayer): GruLayer {
  return {
    inDim: g.inDim,
    hiddenDim: g.hiddenDim,
    wz: zeroLinearLike(g.wz),
    wr: zeroLinearLike(g.wr),
    wn: zeroLinearLike(g.wn),
    un: zeroLinearLike(g.un),
  };
}

function zeroMhaLike(m: MultiHeadAttentionLayer): MultiHeadAttentionLayer {
  return {
    dModel: m.dModel,
    numHeads: m.numHeads,
    headDim: m.headDim,
    wq: zeroLinearLike(m.wq),
    wk: zeroLinearLike(m.wk),
    wv: zeroLinearLike(m.wv),
    wo: zeroLinearLike(m.wo),
  };
}

export function createZeroGradients(weights: Seq2SeqWeights): Seq2SeqWeights {
  return {
    config: weights.config,
    srcVocab: weights.srcVocab,
    tgtVocab: weights.tgtVocab,
    srcEmbed: new Float64Array(weights.srcEmbed.length),
    tgtEmbed: new Float64Array(weights.tgtEmbed.length),
    encFwd1: zeroGruLike(weights.encFwd1),
    encBwd1: zeroGruLike(weights.encBwd1),
    encProj1: zeroLinearLike(weights.encProj1),
    encFwd2: zeroGruLike(weights.encFwd2),
    encBwd2: zeroGruLike(weights.encBwd2),
    encProj2: zeroLinearLike(weights.encProj2),
    bridge1: zeroLinearLike(weights.bridge1),
    bridge2: zeroLinearLike(weights.bridge2),
    decGru1: zeroGruLike(weights.decGru1),
    decAttn1: zeroMhaLike(weights.decAttn1),
    decGru2: zeroGruLike(weights.decGru2),
    decAttn2: zeroMhaLike(weights.decAttn2),
    outHidden: zeroLinearLike(weights.outHidden),
    outVocab: zeroLinearLike(weights.outVocab),
  };
}

function collectFloatArrays(w: Seq2SeqWeights): Float64Array[] {
  const pushLinear = (arr: Float64Array[], l: LinearLayer) => {
    arr.push(l.w, l.b);
  };
  const pushGru = (arr: Float64Array[], g: GruLayer) => {
    pushLinear(arr, g.wz);
    pushLinear(arr, g.wr);
    pushLinear(arr, g.wn);
    pushLinear(arr, g.un);
  };
  const pushMha = (arr: Float64Array[], m: MultiHeadAttentionLayer) => {
    pushLinear(arr, m.wq);
    pushLinear(arr, m.wk);
    pushLinear(arr, m.wv);
    pushLinear(arr, m.wo);
  };

  const out: Float64Array[] = [w.srcEmbed, w.tgtEmbed];
  pushGru(out, w.encFwd1);
  pushGru(out, w.encBwd1);
  pushLinear(out, w.encProj1);
  pushGru(out, w.encFwd2);
  pushGru(out, w.encBwd2);
  pushLinear(out, w.encProj2);
  pushLinear(out, w.bridge1);
  pushLinear(out, w.bridge2);
  pushGru(out, w.decGru1);
  pushMha(out, w.decAttn1);
  pushGru(out, w.decGru2);
  pushMha(out, w.decAttn2);
  pushLinear(out, w.outHidden);
  pushLinear(out, w.outVocab);
  return out;
}

export interface AdamOptimizer {
  step: number;
  m: Float64Array[];
  v: Float64Array[];
}

export function createAdamOptimizer(weights: Seq2SeqWeights): AdamOptimizer {
  const arrays = collectFloatArrays(weights);
  return {
    step: 0,
    m: arrays.map((a) => new Float64Array(a.length)),
    v: arrays.map((a) => new Float64Array(a.length)),
  };
}

export function applyAdamStep(
  weights: Seq2SeqWeights,
  grads: Seq2SeqWeights,
  opt: AdamOptimizer,
  batchSize: number,
  lr: number,
  maxGradNorm = 5.0
): number {
  const wArr = collectFloatArrays(weights);
  const gArr = collectFloatArrays(grads);
  const invBatch = 1.0 / batchSize;

  let normSq = 0;
  for (let k = 0; k < gArr.length; k++) {
    const g = gArr[k];
    for (let i = 0; i < g.length; i++) {
      g[i] *= invBatch;
      normSq += g[i] * g[i];
    }
  }
  const gradNorm = Math.sqrt(normSq);
  const clipScale = gradNorm > maxGradNorm ? maxGradNorm / gradNorm : 1.0;

  opt.step += 1;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const bc1 = 1 - Math.pow(beta1, opt.step);
  const bc2 = 1 - Math.pow(beta2, opt.step);
  const stepSize = lr * (Math.sqrt(bc2) / bc1);

  for (let k = 0; k < wArr.length; k++) {
    const w = wArr[k];
    const g = gArr[k];
    const m = opt.m[k];
    const v = opt.v[k];
    for (let i = 0; i < w.length; i++) {
      const gi = g[i] * clipScale;
      const mi = beta1 * m[i] + (1 - beta1) * gi;
      const vi = beta2 * v[i] + (1 - beta2) * gi * gi;
      m[i] = mi;
      v[i] = vi;
      w[i] -= (stepSize * mi) / (Math.sqrt(vi) + eps);
      g[i] = 0;
    }
  }

  return gradNorm;
}

// --- Forward + Backward (Training Step on 1 Sentence Pair) ---

export interface PairLossResult {
  loss: number;
  correctTokens: number;
  totalTokens: number;
}

export function forwardBackwardPair(
  weights: Seq2SeqWeights,
  grads: Seq2SeqWeights,
  srcIds: number[],
  tgtIds: number[], // [y_1, y_2, ..., EOS]
  computeGrads = true
): PairLossResult {
  const D = weights.config.dModel;
  const H = weights.config.dModel;
  const T = tgtIds.length;
  const S = srcIds.length;

  const enc = encodeSequence(weights, srcIds);

  // Precompute K, V for both attention layers across encoder sequence
  const k1 = enc.enc1.map((e) => linearForward(weights.decAttn1.wk, e));
  const v1 = enc.enc1.map((e) => linearForward(weights.decAttn1.wv, e));
  const k2 = enc.enc2.map((e) => linearForward(weights.decAttn2.wk, e));
  const v2 = enc.enc2.map((e) => linearForward(weights.decAttn2.wv, e));

  const decInputIds = new Array<number>(T);
  decInputIds[0] = SOS_ID;
  for (let t = 1; t < T; t++) decInputIds[t] = tgtIds[t - 1];

  const decEmbs: Float64Array[] = new Array(T);
  const gru1Caches: GruStepCache[] = new Array(T);
  const attn1Res: MhaForwardResult[] = new Array(T);
  const gru2Caches: GruStepCache[] = new Array(T);
  const attn2Res: MhaForwardResult[] = new Array(T);
  const outCat: Float64Array[] = new Array(T);
  const outHiddenPre: Float64Array[] = new Array(T);
  const outHiddenAct: Float64Array[] = new Array(T);
  const probs: Float64Array[] = new Array(T);

  let h1: Float64Array = enc.decInit1;
  let h2: Float64Array = enc.decInit2;
  let prevCtx2: Float64Array = new Float64Array(H);

  let loss = 0;
  let correctTokens = 0;

  for (let t = 0; t < T; t++) {
    const tokId = decInputIds[t];
    const emb = new Float64Array(D);
    emb.set(weights.tgtEmbed.subarray(tokId * D, (tokId + 1) * D));
    decEmbs[t] = emb;

    const in1 = new Float64Array(D + H);
    in1.set(emb, 0);
    in1.set(prevCtx2, D);
    const g1 = gruStepForward(weights.decGru1, in1, h1);
    gru1Caches[t] = g1;
    h1 = g1.h;

    const a1 = mhaStepForward(weights.decAttn1, h1, enc.enc1, k1, v1, 'learned');
    attn1Res[t] = a1;

    const in2 = new Float64Array(H + H);
    in2.set(h1, 0);
    in2.set(a1.context, H);
    const g2 = gruStepForward(weights.decGru2, in2, h2);
    gru2Caches[t] = g2;
    h2 = g2.h;

    const a2 = mhaStepForward(weights.decAttn2, h2, enc.enc2, k2, v2, 'learned');
    attn2Res[t] = a2;
    prevCtx2 = a2.context;

    const cat = new Float64Array(2 * H);
    cat.set(h2, 0);
    cat.set(a2.context, H);
    outCat[t] = cat;

    const uPre = linearForward(weights.outHidden, cat);
    outHiddenPre[t] = uPre;
    const u = new Float64Array(H);
    for (let i = 0; i < H; i++) u[i] = Math.tanh(uPre[i]);
    outHiddenAct[t] = u;

    const logits = linearForward(weights.outVocab, u);
    let maxLogit = -Infinity;
    for (let v = 0; v < logits.length; v++) {
      if (logits[v] > maxLogit) maxLogit = logits[v];
    }
    const p = new Float64Array(logits.length);
    let sumExp = 0;
    for (let v = 0; v < logits.length; v++) {
      const ex = Math.exp(logits[v] - maxLogit);
      p[v] = ex;
      sumExp += ex;
    }
    const invSum = 1.0 / (sumExp || 1e-12);
    let bestId = 0;
    let bestP = -1;
    for (let v = 0; v < logits.length; v++) {
      p[v] *= invSum;
      if (p[v] > bestP) {
        bestP = p[v];
        bestId = v;
      }
    }
    probs[t] = p;

    const goldId = tgtIds[t];
    if (bestId === goldId) correctTokens += 1;
    loss += -Math.log(Math.max(p[goldId], 1e-12));
  }

  if (!computeGrads) {
    return { loss, correctTokens, totalTokens: T };
  }

  // --- Backward Pass (BPTT) ---
  const dEnc1 = Array.from({ length: S }, () => new Float64Array(H));
  const dEnc2 = Array.from({ length: S }, () => new Float64Array(H));
  const dK1 = Array.from({ length: S }, () => new Float64Array(H));
  const dV1 = Array.from({ length: S }, () => new Float64Array(H));
  const dK2 = Array.from({ length: S }, () => new Float64Array(H));
  const dV2 = Array.from({ length: S }, () => new Float64Array(H));

  let dh1Next = new Float64Array(H);
  let dh2Next = new Float64Array(H);
  let dPrevCtx2Next = new Float64Array(H);

  for (let t = T - 1; t >= 0; t--) {
    const p = probs[t];
    const dLogits = new Float64Array(p.length);
    for (let v = 0; v < p.length; v++) dLogits[v] = p[v];
    dLogits[tgtIds[t]] -= 1.0;

    const dOutAct = new Float64Array(H);
    linearBackward(weights.outVocab, grads.outVocab, outHiddenAct[t], dLogits, dOutAct);

    const dOutPre = new Float64Array(H);
    for (let i = 0; i < H; i++) {
      const a = outHiddenAct[t][i];
      dOutPre[i] = dOutAct[i] * (1 - a * a);
    }

    const dOutCat = new Float64Array(2 * H);
    linearBackward(weights.outHidden, grads.outHidden, outCat[t], dOutPre, dOutCat);

    const dh2Total = new Float64Array(H);
    const dCtx2Total = new Float64Array(H);
    for (let i = 0; i < H; i++) {
      dh2Total[i] = dOutCat[i] + dh2Next[i];
      dCtx2Total[i] = dOutCat[H + i] + dPrevCtx2Next[i];
    }

    // Backprop through Layer 2 Attention
    mhaStepBackward(
      weights.decAttn2,
      grads.decAttn2,
      gru2Caches[t].h,
      enc.enc2,
      attn2Res[t],
      dCtx2Total,
      dh2Total,
      dEnc2,
      dK2,
      dV2
    );

    // Backprop through Layer 2 GRU
    const dIn2 = new Float64Array(H + H);
    const dh2Prev = new Float64Array(H);
    gruStepBackward(weights.decGru2, grads.decGru2, gru2Caches[t], dh2Total, dIn2, dh2Prev);
    dh2Next = dh2Prev;

    const dh1Total = new Float64Array(H);
    const dCtx1Total = new Float64Array(H);
    for (let i = 0; i < H; i++) {
      dh1Total[i] = dIn2[i] + dh1Next[i];
      dCtx1Total[i] = dIn2[H + i];
    }

    // Backprop through Layer 1 Attention
    mhaStepBackward(
      weights.decAttn1,
      grads.decAttn1,
      gru1Caches[t].h,
      enc.enc1,
      attn1Res[t],
      dCtx1Total,
      dh1Total,
      dEnc1,
      dK1,
      dV1
    );

    // Backprop through Layer 1 GRU
    const dIn1 = new Float64Array(D + H);
    const dh1Prev = new Float64Array(H);
    gruStepBackward(weights.decGru1, grads.decGru1, gru1Caches[t], dh1Total, dIn1, dh1Prev);
    dh1Next = dh1Prev;

    // Accumulate gradient into target embedding
    const tokId = decInputIds[t];
    const embOff = tokId * D;
    for (let i = 0; i < D; i++) {
      grads.tgtEmbed[embOff + i] += dIn1[i];
    }

    // Pass dPrevCtx2 gradient to step t-1
    const dNextCtx2 = new Float64Array(H);
    for (let i = 0; i < H; i++) dNextCtx2[i] = dIn1[D + i];
    dPrevCtx2Next = dNextCtx2;
  }

  // Accumulate K, V linear gradients across all source positions
  for (let j = 0; j < S; j++) {
    linearBackward(weights.decAttn2.wk, grads.decAttn2.wk, enc.enc2[j], dK2[j], dEnc2[j]);
    linearBackward(weights.decAttn2.wv, grads.decAttn2.wv, enc.enc2[j], dV2[j], dEnc2[j]);
    linearBackward(weights.decAttn1.wk, grads.decAttn1.wk, enc.enc1[j], dK1[j], dEnc1[j]);
    linearBackward(weights.decAttn1.wv, grads.decAttn1.wv, enc.enc1[j], dV1[j], dEnc1[j]);
  }

  // Bridge gradients from initial decoder states
  const dBridge2Pre = new Float64Array(H);
  const dBridge1Pre = new Float64Array(H);
  for (let i = 0; i < H; i++) {
    dBridge2Pre[i] = dh2Next[i] * (1 - enc.decInit2[i] * enc.decInit2[i]);
    dBridge1Pre[i] = dh1Next[i] * (1 - enc.decInit1[i] * enc.decInit1[i]);
  }
  const dSummary2 = new Float64Array(2 * H);
  const dSummary1 = new Float64Array(2 * H);
  linearBackward(weights.bridge2, grads.bridge2, enc.summary2, dBridge2Pre, dSummary2);
  linearBackward(weights.bridge1, grads.bridge1, enc.summary1, dBridge1Pre, dSummary1);

  // Backprop through Encoder Layer 2
  const dFwd2H = Array.from({ length: S }, () => new Float64Array(H));
  const dBwd2H = Array.from({ length: S }, () => new Float64Array(H));
  for (let i = 0; i < H; i++) {
    dFwd2H[S - 1][i] += dSummary2[i];
    dBwd2H[0][i] += dSummary2[H + i];
  }

  for (let j = 0; j < S; j++) {
    const de2 = dEnc2[j];
    const dProj2 = new Float64Array(H);
    for (let i = 0; i < H; i++) {
      const tanhVal = Math.tanh(enc.enc2Pre[j][i]);
      dProj2[i] = de2[i] * (1 - tanhVal * tanhVal);
      dEnc1[j][i] += de2[i] * 0.5; // residual connection
    }
    const dCat2 = new Float64Array(2 * H);
    linearBackward(weights.encProj2, grads.encProj2, enc.cat2[j], dProj2, dCat2);
    for (let i = 0; i < H; i++) {
      dFwd2H[j][i] += dCat2[i];
      dBwd2H[j][i] += dCat2[H + i];
    }
  }

  let dhFwd2 = new Float64Array(H);
  for (let j = S - 1; j >= 0; j--) {
    const dhTot = new Float64Array(H);
    for (let i = 0; i < H; i++) dhTot[i] = dFwd2H[j][i] + dhFwd2[i];
    const dhPrev = new Float64Array(H);
    gruStepBackward(weights.encFwd2, grads.encFwd2, enc.fwd2[j], dhTot, dEnc1[j], dhPrev);
    dhFwd2 = dhPrev;
  }

  let dhBwd2 = new Float64Array(H);
  for (let j = 0; j < S; j++) {
    const dhTot = new Float64Array(H);
    for (let i = 0; i < H; i++) dhTot[i] = dBwd2H[j][i] + dhBwd2[i];
    const dhPrev = new Float64Array(H);
    gruStepBackward(weights.encBwd2, grads.encBwd2, enc.bwd2[j], dhTot, dEnc1[j], dhPrev);
    dhBwd2 = dhPrev;
  }

  // Backprop through Encoder Layer 1
  const dFwd1H = Array.from({ length: S }, () => new Float64Array(H));
  const dBwd1H = Array.from({ length: S }, () => new Float64Array(H));
  for (let i = 0; i < H; i++) {
    dFwd1H[S - 1][i] += dSummary1[i];
    dBwd1H[0][i] += dSummary1[H + i];
  }

  for (let j = 0; j < S; j++) {
    const de1 = dEnc1[j];
    const dProj1 = new Float64Array(H);
    for (let i = 0; i < H; i++) {
      const tanhVal = enc.enc1[j][i];
      dProj1[i] = de1[i] * (1 - tanhVal * tanhVal);
    }
    const dCat1 = new Float64Array(2 * H);
    linearBackward(weights.encProj1, grads.encProj1, enc.cat1[j], dProj1, dCat1);
    for (let i = 0; i < H; i++) {
      dFwd1H[j][i] += dCat1[i];
      dBwd1H[j][i] += dCat1[H + i];
    }
  }

  const dSrcEmbs = Array.from({ length: S }, () => new Float64Array(D));
  let dhFwd1 = new Float64Array(H);
  for (let j = S - 1; j >= 0; j--) {
    const dhTot = new Float64Array(H);
    for (let i = 0; i < H; i++) dhTot[i] = dFwd1H[j][i] + dhFwd1[i];
    const dhPrev = new Float64Array(H);
    gruStepBackward(weights.encFwd1, grads.encFwd1, enc.fwd1[j], dhTot, dSrcEmbs[j], dhPrev);
    dhFwd1 = dhPrev;
  }

  let dhBwd1 = new Float64Array(H);
  for (let j = 0; j < S; j++) {
    const dhTot = new Float64Array(H);
    for (let i = 0; i < H; i++) dhTot[i] = dBwd1H[j][i] + dhBwd1[i];
    const dhPrev = new Float64Array(H);
    gruStepBackward(weights.encBwd1, grads.encBwd1, enc.bwd1[j], dhTot, dSrcEmbs[j], dhPrev);
    dhBwd1 = dhPrev;
  }

  for (let j = 0; j < S; j++) {
    const id = srcIds[j];
    const embOff = id * D;
    const dEmb = dSrcEmbs[j];
    for (let i = 0; i < D; i++) {
      grads.srcEmbed[embOff + i] += dEmb[i];
    }
  }

  return { loss, correctTokens, totalTokens: T };
}

// --- Inference & Attention Extraction ---

function computeEntropyBits(weights: number[]): number {
  let h = 0;
  for (let i = 0; i < weights.length; i++) {
    const p = weights[i];
    if (p > 1e-12) {
      h -= p * Math.log2(p);
    }
  }
  return h;
}

function vectorNorm(v: Float64Array): number {
  let sum = 0;
  for (let i = 0; i < v.length; i++) sum += v[i] * v[i];
  return Math.sqrt(sum);
}

function softmaxLogits(logits: Float64Array): Float64Array {
  let maxL = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxL) maxL = logits[i];
  }
  const probs = new Float64Array(logits.length);
  let sumExp = 0;
  for (let i = 0; i < logits.length; i++) {
    const ex = Math.exp(logits[i] - maxL);
    probs[i] = ex;
    sumExp += ex;
  }
  const inv = 1.0 / (sumExp || 1e-12);
  for (let i = 0; i < logits.length; i++) probs[i] *= inv;
  return probs;
}

function topKCandidates(probs: Float64Array, vocab: Vocabulary, k = 5): TokenCandidate[] {
  const best: TokenCandidate[] = [];
  for (let i = 0; i < probs.length; i++) {
    if (i === PAD_ID || i === SOS_ID) continue;
    const p = probs[i];
    if (best.length < k || p > best[best.length - 1].probability) {
      best.push({
        token: vocab.idToToken[i],
        tokenId: i,
        probability: p,
      });
      best.sort((a, b) => b.probability - a.probability);
      if (best.length > k) best.pop();
    }
  }
  return best;
}

export function translateSentence(
  weights: Seq2SeqWeights,
  sourceText: string,
  options: {
    attentionMode?: 'learned' | 'uniform' | 'none';
    decodingStrategy?: 'greedy' | 'beam';
    beamWidth?: number;
  } = {}
): TranslationResult {
  const t0 = performance.now();
  const attentionMode = options.attentionMode ?? 'learned';
  const decodingStrategy = options.decodingStrategy ?? 'greedy';
  const beamWidth = options.beamWidth ?? 3;

  const rawTokens = tokenize(sourceText);
  const safeTokens = rawTokens.length > 0 ? rawTokens : ['.'];
  const srcIds = encodeTokens(safeTokens, weights.srcVocab, false, true);
  const sourceTokens = [...safeTokens, '<eos>'];

  const oovTokens: string[] = [];
  for (let i = 0; i < safeTokens.length; i++) {
    if (!(safeTokens[i] in weights.srcVocab.tokenToId)) {
      oovTokens.push(safeTokens[i]);
    }
  }

  const D = weights.config.dModel;
  const H = weights.config.dModel;
  const numHeads = weights.config.numHeads;
  const maxSteps = weights.config.maxDecodeLen;

  const enc = encodeSequence(weights, srcIds);
  const k1 = enc.enc1.map((e) => linearForward(weights.decAttn1.wk, e));
  const v1 = enc.enc1.map((e) => linearForward(weights.decAttn1.wv, e));
  const k2 = enc.enc2.map((e) => linearForward(weights.decAttn2.wk, e));
  const v2 = enc.enc2.map((e) => linearForward(weights.decAttn2.wv, e));

  const encoderNorms = [
    enc.enc1.map((v) => Number(vectorNorm(v).toFixed(3))),
    enc.enc2.map((v) => Number(vectorNorm(v).toFixed(3))),
  ];

  // Helper to run 1 decoder step
  const decodeOneStep = (
    prevTokId: number,
    h1Prev: Float64Array,
    h2Prev: Float64Array,
    prevCtx2: Float64Array
  ) => {
    const emb = weights.tgtEmbed.subarray(prevTokId * D, (prevTokId + 1) * D);
    const in1 = new Float64Array(D + H);
    in1.set(emb, 0);
    in1.set(prevCtx2, D);

    const g1 = gruStepForward(weights.decGru1, in1, h1Prev);
    const a1 = mhaStepForward(weights.decAttn1, g1.h, enc.enc1, k1, v1, attentionMode);

    const in2 = new Float64Array(H + H);
    in2.set(g1.h, 0);
    in2.set(a1.context, H);

    const g2 = gruStepForward(weights.decGru2, in2, h2Prev);
    const a2 = mhaStepForward(weights.decAttn2, g2.h, enc.enc2, k2, v2, attentionMode);

    const cat = new Float64Array(2 * H);
    cat.set(g2.h, 0);
    cat.set(a2.context, H);

    const uPre = linearForward(weights.outHidden, cat);
    const u = new Float64Array(H);
    for (let i = 0; i < H; i++) u[i] = Math.tanh(uPre[i]);
    const logits = linearForward(weights.outVocab, u);
    const probs = softmaxLogits(logits);

    return {
      h1: g1.h,
      h2: g2.h,
      ctx2: a2.context,
      attn1: a1.weights,
      attn2: a2.weights,
      probs,
    };
  };

  interface BeamHypothesis {
    tokens: number[];
    score: number;
    h1: Float64Array;
    h2: Float64Array;
    ctx2: Float64Array;
    attnLayer1: number[][][]; // [step][head][src]
    attnLayer2: number[][][];
    steps: StepTrace[];
    finished: boolean;
  }

  let finalHyp: BeamHypothesis;

  if (decodingStrategy === 'beam') {
    let beams: BeamHypothesis[] = [
      {
        tokens: [],
        score: 0,
        h1: enc.decInit1,
        h2: enc.decInit2,
        ctx2: new Float64Array(H),
        attnLayer1: [],
        attnLayer2: [],
        steps: [],
        finished: false,
      },
    ];

    for (let step = 0; step < maxSteps; step++) {
      const candidates: BeamHypothesis[] = [];
      let anyActive = false;

      for (const beam of beams) {
        if (beam.finished) {
          candidates.push(beam);
          continue;
        }
        anyActive = true;
        const prevId = beam.tokens.length === 0 ? SOS_ID : beam.tokens[beam.tokens.length - 1];
        const out = decodeOneStep(prevId, beam.h1, beam.h2, beam.ctx2);
        const top = topKCandidates(out.probs, weights.tgtVocab, Math.max(5, beamWidth + 2));

        const mean1 = new Array<number>(srcIds.length).fill(0);
        const mean2 = new Array<number>(srcIds.length).fill(0);
        for (let j = 0; j < srcIds.length; j++) {
          for (let h = 0; h < numHeads; h++) {
            mean1[j] += out.attn1[h][j] / numHeads;
            mean2[j] += out.attn2[h][j] / numHeads;
          }
        }
        const ent1 = computeEntropyBits(mean1);
        const ent2 = computeEntropyBits(mean2);

        for (let b = 0; b < Math.min(beamWidth, top.length); b++) {
          const cand = top[b];
          const logP = Math.log(Math.max(cand.probability, 1e-12));
          candidates.push({
            tokens: [...beam.tokens, cand.tokenId],
            score: beam.score + logP,
            h1: out.h1,
            h2: out.h2,
            ctx2: out.ctx2,
            attnLayer1: [...beam.attnLayer1, out.attn1],
            attnLayer2: [...beam.attnLayer2, out.attn2],
            steps: [
              ...beam.steps,
              {
                step,
                token: cand.token,
                tokenId: cand.tokenId,
                probability: cand.probability,
                entropyBitsLayer1: ent1,
                entropyBitsLayer2: ent2,
                topCandidates: top.slice(0, 5),
              },
            ],
            finished: cand.tokenId === EOS_ID,
          });
        }
      }

      if (!anyActive) break;
      candidates.sort((a, b) => {
        const normA = a.score / Math.pow(Math.max(1, a.tokens.length), 0.7);
        const normB = b.score / Math.pow(Math.max(1, b.tokens.length), 0.7);
        return normB - normA;
      });
      beams = candidates.slice(0, beamWidth);
      if (beams.every((b) => b.finished)) break;
    }

    finalHyp = beams[0];
  } else {
    // Greedy decoding
    let h1: Float64Array = enc.decInit1;
    let h2: Float64Array = enc.decInit2;
    let ctx2: Float64Array = new Float64Array(H);
    const tokens: number[] = [];
    const attnLayer1: number[][][] = [];
    const attnLayer2: number[][][] = [];
    const steps: StepTrace[] = [];

    for (let step = 0; step < maxSteps; step++) {
      const prevId = step === 0 ? SOS_ID : tokens[tokens.length - 1];
      const out = decodeOneStep(prevId, h1, h2, ctx2);
      h1 = out.h1;
      h2 = out.h2;
      ctx2 = out.ctx2;

      const top = topKCandidates(out.probs, weights.tgtVocab, 5);
      const best = top[0];

      const mean1 = new Array<number>(srcIds.length).fill(0);
      const mean2 = new Array<number>(srcIds.length).fill(0);
      for (let j = 0; j < srcIds.length; j++) {
        for (let h = 0; h < numHeads; h++) {
          mean1[j] += out.attn1[h][j] / numHeads;
          mean2[j] += out.attn2[h][j] / numHeads;
        }
      }

      tokens.push(best.tokenId);
      attnLayer1.push(out.attn1);
      attnLayer2.push(out.attn2);
      steps.push({
        step,
        token: best.token,
        tokenId: best.tokenId,
        probability: best.probability,
        entropyBitsLayer1: computeEntropyBits(mean1),
        entropyBitsLayer2: computeEntropyBits(mean2),
        topCandidates: top,
      });

      if (best.tokenId === EOS_ID) break;
    }

    finalHyp = {
      tokens,
      score: 0,
      h1,
      h2,
      ctx2,
      attnLayer1,
      attnLayer2,
      steps,
      finished: true,
    };
  }

  // Reformat attention from [step][head][src] -> [layer][head][step][src]
  const T = finalHyp.steps.length;
  const attention: number[][][][] = [0, 1].map((layerIdx) => {
    const srcAttn = layerIdx === 0 ? finalHyp.attnLayer1 : finalHyp.attnLayer2;
    return Array.from({ length: numHeads }, (_, headIdx) =>
      Array.from({ length: T }, (__, stepIdx) =>
        srcAttn[stepIdx][headIdx].map((w) => Number(w.toFixed(4)))
      )
    );
  });

  const targetTokens = finalHyp.tokens.map((id) => weights.tgtVocab.idToToken[id]);
  const translation = detokenize(targetTokens);

  return {
    sourceText,
    sourceTokens,
    sourceTokenIds: srcIds,
    oovTokens,
    targetTokens,
    translation,
    attentionMode,
    decodingStrategy,
    attention,
    encoderNorms,
    steps: finalHyp.steps,
    latencyMs: Number((performance.now() - t0).toFixed(2)),
  };
}

// --- Serialization (Compact Precision JSON) ---

function serializeLinear(l: LinearLayer) {
  return {
    inDim: l.inDim,
    outDim: l.outDim,
    w: Array.from(l.w, (x) => Number(x.toFixed(5))),
    b: Array.from(l.b, (x) => Number(x.toFixed(5))),
  };
}

function deserializeLinear(obj: { inDim: number; outDim: number; w: number[]; b: number[] }): LinearLayer {
  return {
    inDim: obj.inDim,
    outDim: obj.outDim,
    w: Float64Array.from(obj.w),
    b: Float64Array.from(obj.b),
  };
}

function serializeGru(g: GruLayer) {
  return {
    inDim: g.inDim,
    hiddenDim: g.hiddenDim,
    wz: serializeLinear(g.wz),
    wr: serializeLinear(g.wr),
    wn: serializeLinear(g.wn),
    un: serializeLinear(g.un),
  };
}

function deserializeGru(obj: ReturnType<typeof serializeGru>): GruLayer {
  return {
    inDim: obj.inDim,
    hiddenDim: obj.hiddenDim,
    wz: deserializeLinear(obj.wz),
    wr: deserializeLinear(obj.wr),
    wn: deserializeLinear(obj.wn),
    un: deserializeLinear(obj.un),
  };
}

function serializeMha(m: MultiHeadAttentionLayer) {
  return {
    dModel: m.dModel,
    numHeads: m.numHeads,
    headDim: m.headDim,
    wq: serializeLinear(m.wq),
    wk: serializeLinear(m.wk),
    wv: serializeLinear(m.wv),
    wo: serializeLinear(m.wo),
  };
}

function deserializeMha(obj: ReturnType<typeof serializeMha>): MultiHeadAttentionLayer {
  return {
    dModel: obj.dModel,
    numHeads: obj.numHeads,
    headDim: obj.headDim,
    wq: deserializeLinear(obj.wq),
    wk: deserializeLinear(obj.wk),
    wv: deserializeLinear(obj.wv),
    wo: deserializeLinear(obj.wo),
  };
}

export function serializeWeights(w: Seq2SeqWeights): string {
  return JSON.stringify({
    config: w.config,
    srcVocab: w.srcVocab,
    tgtVocab: w.tgtVocab,
    srcEmbed: Array.from(w.srcEmbed, (x) => Number(x.toFixed(5))),
    tgtEmbed: Array.from(w.tgtEmbed, (x) => Number(x.toFixed(5))),
    encFwd1: serializeGru(w.encFwd1),
    encBwd1: serializeGru(w.encBwd1),
    encProj1: serializeLinear(w.encProj1),
    encFwd2: serializeGru(w.encFwd2),
    encBwd2: serializeGru(w.encBwd2),
    encProj2: serializeLinear(w.encProj2),
    bridge1: serializeLinear(w.bridge1),
    bridge2: serializeLinear(w.bridge2),
    decGru1: serializeGru(w.decGru1),
    decAttn1: serializeMha(w.decAttn1),
    decGru2: serializeGru(w.decGru2),
    decAttn2: serializeMha(w.decAttn2),
    outHidden: serializeLinear(w.outHidden),
    outVocab: serializeLinear(w.outVocab),
  });
}

export function deserializeWeights(jsonStr: string): Seq2SeqWeights {
  const obj = JSON.parse(jsonStr);
  return {
    config: obj.config,
    srcVocab: obj.srcVocab,
    tgtVocab: obj.tgtVocab,
    srcEmbed: Float64Array.from(obj.srcEmbed),
    tgtEmbed: Float64Array.from(obj.tgtEmbed),
    encFwd1: deserializeGru(obj.encFwd1),
    encBwd1: deserializeGru(obj.encBwd1),
    encProj1: deserializeLinear(obj.encProj1),
    encFwd2: deserializeGru(obj.encFwd2),
    encBwd2: deserializeGru(obj.encBwd2),
    encProj2: deserializeLinear(obj.encProj2),
    bridge1: deserializeLinear(obj.bridge1),
    bridge2: deserializeLinear(obj.bridge2),
    decGru1: deserializeGru(obj.decGru1),
    decAttn1: deserializeMha(obj.decAttn1),
    decGru2: deserializeGru(obj.decGru2),
    decAttn2: deserializeMha(obj.decAttn2),
    outHidden: deserializeLinear(obj.outHidden),
    outVocab: deserializeLinear(obj.outVocab),
  };
}

export function countParameters(w: Seq2SeqWeights): number {
  return collectFloatArrays(w).reduce((sum, arr) => sum + arr.length, 0);
}
