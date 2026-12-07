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

export type AttentionMode = 'learned' | 'uniform' | 'none';
export type DecodingStrategy = 'greedy' | 'beam';
export type ColormapName = 'cobalt' | 'viridis' | 'amber' | 'slate';

export interface TranslationResult {
  sourceText: string;
  sourceTokens: string[];
  sourceTokenIds: number[];
  oovTokens: string[];
  targetTokens: string[];
  translation: string;
  attentionMode: AttentionMode;
  decodingStrategy: DecodingStrategy;
  // attention[layer][head][tgtStep][srcPos]
  attention: number[][][][];
  // encoderNorms[layer][srcPos]
  encoderNorms: number[][];
  steps: StepTrace[];
  latencyMs: number;
}

export interface EpochMetric {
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
}

export interface ModelTrainingInfo {
  architecture: {
    type: string;
    dModel: number;
    numLayers: number;
    numHeads: number;
    headDim: number;
    totalParameters: number;
    srcVocabSize: number;
    tgtVocabSize: number;
  };
  dataset: {
    totalPairs: number;
    trainPairs: number;
    validationPairs: number;
    languagePair: string;
  };
  trainingDurationSec: number;
  epochs: EpochMetric[];
  probeTranslations: { source: string; translation: string }[];
  unseenValidationSamples: { source: string; reference: string; prediction: string }[];
}

export interface CorpusItem {
  id: number;
  en: string;
  fr: string;
}

export interface CorpusPageResponse {
  totalCorpusSize: number;
  totalMatches: number;
  page: number;
  totalPages: number;
  limit: number;
  items: CorpusItem[];
}
