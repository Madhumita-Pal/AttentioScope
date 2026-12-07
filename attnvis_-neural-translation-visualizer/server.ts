import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import {
  deserializeWeights,
  translateSentence,
  type Seq2SeqWeights,
} from './src/ml/seq2seq.ts';

interface CorpusItem {
  id: number;
  en: string;
  fr: string;
}

const PORT = Number(process.env.PORT || 3000);
const DATA_DIR = path.resolve(process.cwd(), 'data');
const WEIGHTS_PATH = path.join(DATA_DIR, 'model-weights.json');
const HISTORY_PATH = path.join(DATA_DIR, 'training-history.json');
const CORPUS_PATH = path.join(DATA_DIR, 'corpus.tsv');

let cachedWeights: Seq2SeqWeights | null = null;
let cachedWeightsMtime = 0;
let cachedHistory: unknown = null;
let cachedHistoryMtime = 0;
let cachedCorpus: CorpusItem[] | null = null;

function getWeights(): Seq2SeqWeights {
  if (!fs.existsSync(WEIGHTS_PATH)) {
    throw new Error('Model weights file not found at data/model-weights.json');
  }
  const mtime = fs.statSync(WEIGHTS_PATH).mtimeMs;
  if (!cachedWeights || mtime !== cachedWeightsMtime) {
    const raw = fs.readFileSync(WEIGHTS_PATH, 'utf8');
    cachedWeights = deserializeWeights(raw);
    cachedWeightsMtime = mtime;
  }
  return cachedWeights;
}

function getTrainingHistory(): unknown {
  if (!fs.existsSync(HISTORY_PATH)) {
    throw new Error('Training history file not found at data/training-history.json');
  }
  const mtime = fs.statSync(HISTORY_PATH).mtimeMs;
  if (!cachedHistory || mtime !== cachedHistoryMtime) {
    cachedHistory = JSON.parse(fs.readFileSync(HISTORY_PATH, 'utf8'));
    cachedHistoryMtime = mtime;
  }
  return cachedHistory;
}

function getCorpus(): CorpusItem[] {
  if (!cachedCorpus) {
    if (!fs.existsSync(CORPUS_PATH)) {
      return [];
    }
    const lines = fs
      .readFileSync(CORPUS_PATH, 'utf8')
      .split('\n')
      .map((l) => l.trim())
      .filter(Boolean);
    cachedCorpus = lines.map((line, idx) => {
      const [en = '', fr = ''] = line.split('\t');
      return { id: idx + 1, en, fr };
    });
  }
  return cachedCorpus;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.get('/api/health', (_req, res) => {
    const weightsReady = fs.existsSync(WEIGHTS_PATH);
    const corpusReady = fs.existsSync(CORPUS_PATH);
    res.json({
      ok: weightsReady,
      weightsReady,
      corpusReady,
      corpusCount: corpusReady ? getCorpus().length : 0,
    });
  });

  app.post('/api/translate', (req, res) => {
    try {
      const body = req.body as {
        text?: unknown;
        attentionMode?: unknown;
        decodingStrategy?: unknown;
      };
      const text = typeof body?.text === 'string' ? body.text.trim() : '';
      if (!text) {
        res.status(400).json({ error: 'Please provide a non-empty source sentence.' });
        return;
      }
      if (text.length > 320) {
        res.status(400).json({ error: 'Source sentence exceeds 320-character limit.' });
        return;
      }

      const attentionMode =
        body.attentionMode === 'uniform' || body.attentionMode === 'none'
          ? body.attentionMode
          : 'learned';
      const decodingStrategy = body.decodingStrategy === 'beam' ? 'beam' : 'greedy';

      const weights = getWeights();
      const result = translateSentence(weights, text, {
        attentionMode,
        decodingStrategy,
        beamWidth: 3,
      });

      res.json(result);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Translation inference error';
      res.status(500).json({ error: msg });
    }
  });

  app.get('/api/model-info', (_req, res) => {
    try {
      const history = getTrainingHistory();
      res.json(history);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to load model metadata';
      res.status(500).json({ error: msg });
    }
  });

  app.get('/api/vocab', (_req, res) => {
    try {
      const w = getWeights();
      res.json({
        source: w.srcVocab.idToToken.slice(4),
        target: w.tgtVocab.idToToken.slice(4),
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to load vocabulary';
      res.status(500).json({ error: msg });
    }
  });

  app.get('/api/corpus', (req, res) => {
    const q = typeof req.query.q === 'string' ? req.query.q.trim().toLowerCase() : '';
    const page = Math.max(1, Number(req.query.page || 1));
    const limit = Math.min(50, Math.max(5, Number(req.query.limit || 20)));

    const all = getCorpus();
    const filtered = q
      ? all.filter((item) => item.en.includes(q) || item.fr.includes(q))
      : all;

    const total = filtered.length;
    const totalPages = Math.max(1, Math.ceil(total / limit));
    const safePage = Math.min(page, totalPages);
    const start = (safePage - 1) * limit;
    const items = filtered.slice(start, start + limit);

    res.json({
      totalCorpusSize: all.length,
      totalMatches: total,
      page: safePage,
      totalPages,
      limit,
      items,
    });
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`AttentioScope API & App listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
