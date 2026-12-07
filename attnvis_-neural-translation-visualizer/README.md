# AttentioScope — Attention Visualizer for Machine Translation

**AttentioScope** is an interactive interpretability workbench and neural machine translation (NMT) visualizer. It serves a recurrent sequence-to-sequence model (`English → French`) trained from scratch with Backpropagation Through Time (BPTT) and Adam on a **12,500-pair parallel corpus**, exposing per-layer and per-head cross-attention weights, bipartite token alignment beams, softmax candidate distributions, and live attention-ablation diagnostics.

---

## 1. Model & Training Summary

| Specification | Value |
| :--- | :--- |
| **Architecture** | 2-Layer Bidirectional GRU Encoder + 2-Layer Stacked GRU Decoder with 4-Head Scaled Dot-Product Cross-Attention |
| **Model Dimension (`d_model`)** | `32` (`4` attention heads × `8` dimensions per head) |
| **Total Parameters** | `91,598` |
| **Vocabulary Size** | `227` English source tokens · `334` French target tokens |
| **Parallel Corpus** | `12,500` unique sentence pairs (`11,500` train / `1,000` validation) |
| **Training Setup** | `6` epochs, batch size `24`, cosine-annealed Adam (`lr = 0.0045 → 0.00114`), gradient clipping (`5.0`), verified against finite-difference gradient check (`4.01e-5` max relative error) |
| **Final Metrics (Epoch 6)** | Train Loss `0.7288` (`77.90%` acc) · Val Loss `0.6819` (`1.98` perplexity, `79.24%` token acc) · Held-out `BLEU-1: 73.51` / `BLEU-2: 60.26` |

---

## 2. Top Navigation Bar

The fixed `64px` header provides global navigation and export actions:

- **`AttentioScope` (Wordmark Button)**: Returns to the primary `Visualizer` view.
- **`Visualizer`**: Opens the split-pane translation and attention inspection workbench.
- **`Architecture`**: Opens the interactive neural network schematic, equations, and tensor shape inspector.
- **`Training`**: Opens the training/validation loss, perplexity, accuracy, and BLEU charts along with held-out validation samples.
- **`Corpus`**: Opens the searchable 12,500-pair parallel dataset browser and vocabulary viewer.
- **`Export Matrix` (Primary Button)**: Downloads the active translation result—including source/target tokens, step-by-step softmax traces, and the full `[layer][head][targetStep][sourcePos]` attention tensor—as `attention-matrix-trace.json`.

---

## 3. Visualizer Controls, Settings & Options

### Left Sidebar — Configuration & Probes

1. **Source Sentence (EN) Textarea & `Trace Attention` Button**
   - Enter any English sentence (up to 320 characters) and click **`Trace Attention`** (or press `Enter`; use `Shift+Enter` for a newline) to run live inference via `POST /api/translate`.
   - **Out-of-Vocabulary (`OOV`) Notice**: If any input word is outside the `227`-token source vocabulary, an amber warning lists those words and explains that they mapped to `<unk>`.

2. **Linguistic Probes (7 Quick Presets)**
   Clicking any preset populates the source input and immediately traces attention:
   - **`Adjective Inversion`** (`she reads a red book in the garden .`) — Demonstrates non-monotonic English → French noun-adjective reordering (`red book` → `livre rouge`).
   - **`Negation Bracketing`** (`i do not understand this sentence .`) — Demonstrates split alignment around French discontinuous negation (`ne ... pas`).
   - **`Neural Domain`** (`the neural network translates the sentence .`) — Demonstrates multi-noun domain phrasing.
   - **`Interrogative`** (`where is the train station ?`) — Demonstrates question-word focus alignment.
   - **`Compound Future`** (`we are going to the library tomorrow morning .`) — Demonstrates auxiliary verb alignment (`are going to` → `allons`).
   - **`Past Tense`** (`the scientist analyzed the complex report today .`) — Demonstrates compound past (*passé composé*) alignment.
   - **`OOV Stress Test`** (`the astronaut reads a purple book yesterday .`) — Intentionally includes unseen tokens (`astronaut`, `purple`, `yesterday`) to demonstrate `<unk>` fallback behavior.

3. **Decoder Params**
   - **`Layer` (`Syntactic` | `Semantic`)**:
     - `Syntactic` inspects **Decoder Layer 1** (`attention[0]`), which consumes the previous token embedding and attends over Encoder Layer 1.
     - `Semantic` inspects **Decoder Layer 2** (`attention[1]`), which refines the hidden representation and attends over Encoder Layer 2 before output projection.
   - **`Heads` (`Mean` | `H1` | `H2` | `H3` | `H4` | `2×2`)**:
     - `Mean` averages attention weights across all 4 heads for the active layer.
     - `H1`–`H4` isolate a single attention head (`0`–`3`) to inspect head specialization.
     - `2×2` renders all 4 heads side-by-side in a synchronized multi-head comparison grid.
   - **`Strategy` (`Greedy` | `Beam (k=3)`)**:
     - `Greedy` selects the highest-probability token (`argmax`) at every decoding step.
     - `Beam (k=3)` runs length-normalized beam search (`width = 3`, length penalty exponent `0.7`) to explore higher-scoring whole-sentence translations.
   - **`Attention Ablation` (`Learned` | `Uniform` | `Disabled`)**:
     - `Learned` uses the trained scaled dot-product cross-attention weights $\alpha_{t,j}^{(l,h)}$.
     - `Uniform` overrides all attention weights with $1 / S$ (equal weight across every source token), showing how removing focal alignment degrades translation quality.
     - `Disabled` zeroes out the attention context vector $c_t^{(l)}$ (`0` weights), demonstrating the classic fixed-state encoder-decoder bottleneck.

4. **Display & Calibration Settings**
   - **`Colormap` (`Cobalt` | `Viridis` | `Amber` | `Slate`)**: Switches the heatmap color scale and colorbar legend; foreground text contrast automatically adapts for readability.
   - **`Threshold τ` Slider (`0.00` – `0.40`, step `0.02`)**: Dims heatmap cells and hides bipartite alignment arcs whose weight is below $\tau$, isolating dominant token alignments.
   - **`Show cell weights` Checkbox**: Toggles numeric attention weights (e.g., `.76`, `.44`) inside each cell of the single-matrix view.

---

### Main Viewport — Visualizations & Telemetry

1. **Inference Output (FR) Card**
   - Displays the detokenized French translation, an interactive strip of generated target tokens (click or hover any token to inspect its decoding step), the active attention state (`● Learned Attention`, `▲ Uniform Attention (1/S)`, or `✖ Attention Disabled`), total decoding steps, and API inference latency in milliseconds.

2. **Bipartite Token Alignment Flow**
   - An interactive SVG diagram positioned above the heatmap matrix with source tokens along the top row (`SRC`) and generated target tokens along the bottom row (`TGT`).
   - Curved Bezier ribbons connect source and target tokens with stroke thickness and opacity scaled to attention weight $\alpha_{t,j}$. Hovering any token or matrix cell highlights its alignment beams in blue.

3. **Cross-Attention Matrix**
   - Displays target tokens on the vertical axis (rows) and encoded source tokens (`... <eos>`) on the horizontal axis (columns, angled `-45°`).
   - Hovering any cell highlights its row/column crosshair and displays the exact readout `α[target ← source]` in the panel header. Clicking a cell pins that decoding step in the inspectors below.

4. **Softmax Distribution & Step Telemetry Cards**
   - **`Softmax Distribution`**: Shows the Top-5 candidate target tokens and their softmax probabilities at the selected decoding step $t$.
   - **`Step Telemetry`**: Displays a 4-cell metric grid (`Entropy` in bits vs $\log_2 S$ max entropy, `Peak Src` token, `P(Selected)`, and `Peak Weight`) alongside a ranked horizontal bar breakdown of the top-4 attended source tokens at step $t$.

---

## 4. Secondary Views

### `Architecture` Tab
- Interactive SVG block diagram covering the **Encoder (2-Layer Bi-GRU)**, **4-Head Cross-Attention**, **Decoder (2-Layer GRU)**, and **Output Projection**.
- Clicking any block (or using the `encoder` / `attention` / `decoder` / `output` selector buttons) updates the bottom panel with its forward-pass equation, tensor dimensions, and architectural explanation.

### `Training` Tab
- **KPI Strip**: Total parallel pairs (`12,500`), validation cross-entropy & perplexity, validation token accuracy, and held-out BLEU-2 / BLEU-1.
- **Interactive Loss & Accuracy/BLEU Charts**: Hover across epochs `E1`–`E6` to inspect exact training vs. validation cross-entropy loss, token accuracy %, and BLEU-2 scores.
- **Held-Out Validation Predictions Table**: Compares unseen English inputs against ground-truth French references and model predictions; click **`Inspect`** on any row to load that sentence directly into the `Visualizer`.

### `Corpus` Tab
- **Search Filter**: Live debounced search across all `12,500` English and French sentence pairs.
- **`Show Vocab` / `Hide Vocab` Toggle**: Expands scrollable lists of all `227` English source tokens and `334` French target tokens.
- **Paginated Corpus Table**: Browse pairs with `Prev` / `Next` controls and click **`Visualize`** on any row to inspect its attention map in the `Visualizer`.

---

## 5. Lightweight Backend API

Served by Express (`server.ts`) on port `3000` (with automatic checkpoint hot-reloading when `data/model-weights.json` changes):

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/api/health` | `GET` | Returns server readiness, weight availability, and corpus count (`12500`). |
| `/api/translate` | `POST` | Accepts `{ text, attentionMode?: 'learned' \| 'uniform' \| 'none', decodingStrategy?: 'greedy' \| 'beam' }` and returns tokens, translation, 4D attention tensor, encoder norms, step traces, and latency. |
| `/api/model-info` | `GET` | Returns architecture hyperparameters, dataset splits, per-epoch training history, and validation samples from `data/training-history.json`. |
| `/api/corpus` | `GET` | Supports `?q=&page=1&limit=20` for searching and paginating `data/corpus.tsv`. |
| `/api/vocab` | `GET` | Returns the trained English source and French target vocabulary token lists. |

---

## 6. Project Structure & Scripts

```text
├── data/
│   ├── corpus.tsv              # 12,500 parallel English–French sentence pairs
│   ├── model-weights.json      # Trained Seq2Seq + Multi-Head Attention checkpoint
│   └── training-history.json   # Epoch metrics, architecture metadata, validation samples
├── scripts/
│   ├── generate_corpus.ts      # Reproducible parallel corpus generator
│   └── train.ts                # BPTT gradient check + 6-epoch Adam training pipeline
├── src/
│   ├── ml/
│   │   ├── tokenizer.ts        # Word/contraction tokenizer & vocabulary utilities
│   │   └── seq2seq.ts          # 2-Layer Bi-GRU + 2-Layer GRU + 4-Head Attention + BPTT
│   ├── components/
│   │   ├── AttentionHeatmap.tsx
│   │   ├── StepInspector.tsx
│   │   ├── ArchitectureView.tsx
│   │   ├── TrainingMetricsView.tsx
│   │   └── CorpusExplorerView.tsx
│   ├── utils/colormaps.ts      # Dark-calibrated Cobalt, Viridis, Amber, Slate ramps
│   ├── types.ts
│   ├── App.tsx
│   ├── index.css
│   └── main.tsx
├── server.ts                   # Express API + Vite dev / production static server
├── package.json
└── vite.config.ts
```

### Commands

```bash
# Regenerate the 12,500-pair parallel corpus
npx tsx scripts/generate_corpus.ts

# Run BPTT gradient check and retrain the model
npx tsx scripts/train.ts

# Start development server (Express API + Vite middleware on port 3000)
npm run dev

# Type-check, build frontend bundle, and run production server
npm run lint
npm run build
npm start
```
