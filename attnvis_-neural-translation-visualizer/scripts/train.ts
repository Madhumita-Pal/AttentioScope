import fs from 'fs';
import path from 'path';
import {
  applyAdamStep,
  countParameters,
  createAdamOptimizer,
  createZeroGradients,
  forwardBackwardPair,
  initSeq2SeqWeights,
  serializeWeights,
  translateSentence,
} from '../src/ml/seq2seq.ts';
import { buildVocabulary, encodeTokens, tokenize } from '../src/ml/tokenizer.ts';

interface CorpusRow {
  en: string;
  fr: string;
  srcIds: number[];
  tgtIds: number[];
}

function runGradientCheck() {
  const srcVocab = buildVocabulary([['the', 'cat', '.'], ['a', 'dog', '.']], 1);
  const tgtVocab = buildVocabulary([['le', 'chat', '.'], ['un', 'chien', '.']], 1);
  const w = initSeq2SeqWeights(srcVocab, tgtVocab, {
    dModel: 8,
    numLayers: 2,
    numHeads: 2,
    headDim: 4,
    maxDecodeLen: 12,
  });
  const g = createZeroGradients(w);
  const srcIds = encodeTokens(['the', 'cat', '.'], srcVocab, false, true);
  const tgtIds = encodeTokens(['le', 'chat', '.'], tgtVocab, false, true);

  forwardBackwardPair(w, g, srcIds, tgtIds, true);

  const eps = 1e-5;
  const checks: { name: string; wArr: Float64Array; gArr: Float64Array; idx: number }[] = [
    { name: 'outVocab.w[0]', wArr: w.outVocab.w, gArr: g.outVocab.w, idx: 0 },
    { name: 'decAttn2.wq.w[3]', wArr: w.decAttn2.wq.w, gArr: g.decAttn2.wq.w, idx: 3 },
    { name: 'decAttn1.wk.w[5]', wArr: w.decAttn1.wk.w, gArr: g.decAttn1.wk.w, idx: 5 },
    { name: 'decGru2.wz.w[2]', wArr: w.decGru2.wz.w, gArr: g.decGru2.wz.w, idx: 2 },
    { name: 'decGru1.wn.w[4]', wArr: w.decGru1.wn.w, gArr: g.decGru1.wn.w, idx: 4 },
    { name: 'encProj2.w[1]', wArr: w.encProj2.w, gArr: g.encProj2.w, idx: 1 },
    { name: 'encFwd1.wz.w[2]', wArr: w.encFwd1.wz.w, gArr: g.encFwd1.wz.w, idx: 2 },
    { name: 'encBwd1.un.w[3]', wArr: w.encBwd1.un.w, gArr: g.encBwd1.un.w, idx: 3 },
    { name: 'srcEmbed[4*8+1]', wArr: w.srcEmbed, gArr: g.srcEmbed, idx: 4 * 8 + 1 },
    { name: 'tgtEmbed[1*8+2]', wArr: w.tgtEmbed, gArr: g.tgtEmbed, idx: 1 * 8 + 2 },
  ];

  let maxRelErr = 0;
  for (const c of checks) {
    const orig = c.wArr[c.idx];
    c.wArr[c.idx] = orig + eps;
    const lossPlus = forwardBackwardPair(w, g, srcIds, tgtIds, false).loss;
    c.wArr[c.idx] = orig - eps;
    const lossMinus = forwardBackwardPair(w, g, srcIds, tgtIds, false).loss;
    c.wArr[c.idx] = orig;

    const numGrad = (lossPlus - lossMinus) / (2 * eps);
    const anaGrad = c.gArr[c.idx];
    const denom = Math.max(1e-6, Math.abs(numGrad) + Math.abs(anaGrad));
    const relErr = Math.abs(numGrad - anaGrad) / denom;
    if (relErr > maxRelErr) maxRelErr = relErr;
    if (relErr > 1e-4) {
      throw new Error(
        `Gradient check failed on ${c.name}: analytic=${anaGrad}, numeric=${numGrad}, relErr=${relErr}`
      );
    }
  }
  console.log(`BPTT gradient check passed (max relative error = ${maxRelErr.toExponential(2)})`);
}

function createRng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (1664525 * s + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function shuffleInPlace<T>(arr: T[], rng: () => number): void {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
}

function computeCorpusBleu1And2(refs: string[][], hyps: string[][]): { bleu1: number; bleu2: number } {
  let match1 = 0;
  let total1 = 0;
  let match2 = 0;
  let total2 = 0;
  let refLen = 0;
  let hypLen = 0;

  for (let i = 0; i < refs.length; i++) {
    const r = refs[i];
    const h = hyps[i];
    refLen += r.length;
    hypLen += h.length;

    const r1 = new Map<string, number>();
    for (const tok of r) r1.set(tok, (r1.get(tok) ?? 0) + 1);
    for (const tok of h) {
      const cnt = r1.get(tok) ?? 0;
      if (cnt > 0) {
        match1++;
        r1.set(tok, cnt - 1);
      }
    }
    total1 += h.length;

    const r2 = new Map<string, number>();
    for (let k = 0; k < r.length - 1; k++) {
      const bg = r[k] + '\u0000' + r[k + 1];
      r2.set(bg, (r2.get(bg) ?? 0) + 1);
    }
    for (let k = 0; k < h.length - 1; k++) {
      const bg = h[k] + '\u0000' + h[k + 1];
      const cnt = r2.get(bg) ?? 0;
      if (cnt > 0) {
        match2++;
        r2.set(bg, cnt - 1);
      }
    }
    total2 += Math.max(0, h.length - 1);
  }

  const bp = hypLen >= refLen ? 1 : Math.exp(1 - refLen / Math.max(1, hypLen));
  const p1 = match1 / Math.max(1, total1);
  const p2 = match2 / Math.max(1, total2);
  const bleu1 = bp * p1 * 100;
  const bleu2 = bp * Math.sqrt(Math.max(1e-9, p1 * p2)) * 100;
  return {
    bleu1: Number(bleu1.toFixed(2)),
    bleu2: Number(bleu2.toFixed(2)),
  };
}

async function main() {
  runGradientCheck();

  const corpusPath = path.resolve(process.cwd(), 'data/corpus.tsv');
  if (!fs.existsSync(corpusPath)) {
    throw new Error('Missing data/corpus.tsv. Run scripts/generate_corpus.ts first.');
  }

  const lines = fs
    .readFileSync(corpusPath, 'utf8')
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean);

  console.log(`Loaded ${lines.length} parallel sentence pairs from ${corpusPath}`);

  const rawPairs = lines.map((line) => {
    const [en, fr] = line.split('\t');
    return { en, fr, enToks: tokenize(en), frToks: tokenize(fr) };
  });

  const srcVocab = buildVocabulary(
    rawPairs.map((p) => p.enToks),
    1
  );
  const tgtVocab = buildVocabulary(
    rawPairs.map((p) => p.frToks),
    1
  );

  console.log(`Vocabularies: English=${srcVocab.size} tokens, French=${tgtVocab.size} tokens`);

  const allRows: CorpusRow[] = rawPairs.map((p) => ({
    en: p.en,
    fr: p.fr,
    srcIds: encodeTokens(p.enToks, srcVocab, false, true),
    tgtIds: encodeTokens(p.frToks, tgtVocab, false, true),
  }));

  // Keep first 25 curated examples in train (repeated 4x so rare idioms converge cleanly), shuffle the remaining 12,475 and split 1,000 for validation
  const curated = allRows.slice(0, 25);
  const rest = allRows.slice(25);
  const rng = createRng(2026);
  shuffleInPlace(rest, rng);

  const valRows = rest.slice(0, 1000);
  const trainRows = [...curated, ...curated, ...curated, ...curated, ...rest.slice(1000)];

  const weights = initSeq2SeqWeights(
    srcVocab,
    tgtVocab,
    {
      dModel: 32,
      numLayers: 2,
      numHeads: 4,
      headDim: 8,
      maxDecodeLen: 26,
    },
    777
  );

  const totalParams = countParameters(weights);
  console.log(
    `Initialized 2-Layer Bi-GRU + 2-Layer 4-Head Attention Seq2Seq (${totalParams.toLocaleString()} params)`
  );

  const grads = createZeroGradients(weights);
  const optimizer = createAdamOptimizer(weights);

  const epochs = 6;
  const batchSize = 24;
  const baseLr = 0.0045;

  const history: {
    epoch: number;
    trainLoss: number;
    trainPpl: number;
    trainTokenAcc: number;
    valLoss: number;
    valPpl: number;
    valTokenAcc: number;
    valBleu1: number;
    valBleu2: number;
    learningRate: number;
    elapsedSec: number;
  }[] = [];

  const totalStart = performance.now();
  const dataDir = path.resolve(process.cwd(), 'data');
  const weightsPath = path.join(dataDir, 'model-weights.json');
  const historyPath = path.join(dataDir, 'training-history.json');

  const saveCheckpoint = (curHistory: typeof history) => {
    const probeSentences = [
      'she reads a red book in the garden .',
      'i do not understand this sentence .',
      'the big black cat sleeps on the mat .',
      'where is the train station ?',
      'the scientist analyzes the new system .',
      'we are going to the library tomorrow morning .',
    ];

    const validationSamples = probeSentences.map((s) => {
      const out = translateSentence(weights, s, { attentionMode: 'learned', decodingStrategy: 'greedy' });
      return {
        source: s,
        translation: out.translation,
      };
    });

    const unseenSamples = valRows.slice(0, 6).map((r) => {
      const out = translateSentence(weights, r.en, { attentionMode: 'learned', decodingStrategy: 'greedy' });
      return {
        source: r.en,
        reference: r.fr,
        prediction: out.translation,
      };
    });

    const summary = {
      architecture: {
        type: '2-Layer Bidirectional GRU Encoder + 2-Layer Stacked GRU Decoder with 4-Head Scaled Dot-Product Cross-Attention',
        dModel: weights.config.dModel,
        numLayers: weights.config.numLayers,
        numHeads: weights.config.numHeads,
        headDim: weights.config.headDim,
        totalParameters: totalParams,
        srcVocabSize: srcVocab.size,
        tgtVocabSize: tgtVocab.size,
      },
      dataset: {
        totalPairs: allRows.length,
        trainPairs: rest.slice(1000).length + curated.length,
        validationPairs: valRows.length,
        languagePair: 'English → French',
      },
      trainingDurationSec: Number(((performance.now() - totalStart) / 1000).toFixed(2)),
      epochs: curHistory,
      probeTranslations: validationSamples,
      unseenValidationSamples: unseenSamples,
    };

    fs.writeFileSync(weightsPath, serializeWeights(weights), 'utf8');
    fs.writeFileSync(historyPath, JSON.stringify(summary, null, 2), 'utf8');
    return unseenSamples;
  };

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const epochStart = performance.now();
    shuffleInPlace(trainRows, rng);

    const lr = baseLr * (0.2 + 0.8 * 0.5 * (1 + Math.cos(((epoch - 1) / epochs) * Math.PI)));

    let trainLossSum = 0;
    let trainToks = 0;
    let trainCorrect = 0;

    for (let start = 0; start < trainRows.length; start += batchSize) {
      const end = Math.min(start + batchSize, trainRows.length);
      const bs = end - start;
      for (let i = start; i < end; i++) {
        const res = forwardBackwardPair(weights, grads, trainRows[i].srcIds, trainRows[i].tgtIds, true);
        trainLossSum += res.loss;
        trainToks += res.totalTokens;
        trainCorrect += res.correctTokens;
      }
      applyAdamStep(weights, grads, optimizer, bs, lr, 5.0);
    }

    let valLossSum = 0;
    let valToks = 0;
    let valCorrect = 0;
    for (let i = 0; i < valRows.length; i++) {
      const res = forwardBackwardPair(weights, grads, valRows[i].srcIds, valRows[i].tgtIds, false);
      valLossSum += res.loss;
      valToks += res.totalTokens;
      valCorrect += res.correctTokens;
    }

    const bleuRefs: string[][] = [];
    const bleuHyps: string[][] = [];
    for (let i = 0; i < 200; i++) {
      const pred = translateSentence(weights, valRows[i].en, {
        attentionMode: 'learned',
        decodingStrategy: 'greedy',
      });
      bleuRefs.push(tokenize(valRows[i].fr));
      bleuHyps.push(pred.targetTokens.filter((t) => t !== '<eos>' && t !== '<pad>'));
    }
    const { bleu1, bleu2 } = computeCorpusBleu1And2(bleuRefs, bleuHyps);

    const trainLoss = trainLossSum / Math.max(1, trainToks);
    const valLoss = valLossSum / Math.max(1, valToks);
    const trainAcc = (trainCorrect / Math.max(1, trainToks)) * 100;
    const valAcc = (valCorrect / Math.max(1, valToks)) * 100;
    const elapsedSec = (performance.now() - epochStart) / 1000;

    const record = {
      epoch,
      trainLoss: Number(trainLoss.toFixed(4)),
      trainPpl: Number(Math.exp(Math.min(20, trainLoss)).toFixed(2)),
      trainTokenAcc: Number(trainAcc.toFixed(2)),
      valLoss: Number(valLoss.toFixed(4)),
      valPpl: Number(Math.exp(Math.min(20, valLoss)).toFixed(2)),
      valTokenAcc: Number(valAcc.toFixed(2)),
      valBleu1: bleu1,
      valBleu2: bleu2,
      learningRate: Number(lr.toFixed(5)),
      elapsedSec: Number(elapsedSec.toFixed(2)),
    };
    history.push(record);

    console.log(
      `Epoch ${epoch}/${epochs} | Train Loss ${record.trainLoss} (Acc ${record.trainTokenAcc}%) | Val Loss ${record.valLoss} (Acc ${record.valTokenAcc}%, BLEU-1 ${record.valBleu1}, BLEU-2 ${record.valBleu2}) | ${record.elapsedSec}s`
    );

    const unseenSamples = saveCheckpoint(history);
    if (epoch === epochs) {
      console.log(`Saved weights (${(fs.statSync(weightsPath).size / 1024 / 1024).toFixed(2)} MB) and training history.`);
      console.log('Sample unseen validation translations:');
      for (const s of unseenSamples) {
        console.log(`  EN: ${s.source}`);
        console.log(`  REF: ${s.reference}`);
        console.log(`  HYP: ${s.prediction}`);
      }
    }
  }
}

main();
