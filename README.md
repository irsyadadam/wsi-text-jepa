# WSI + clinical-text JEPA on frozen foundation-model embeddings (TCGA)

**Question.** Can self-supervised, latent-space prediction between pathology and clinical-text embeddings (JEPA)
extract overall-survival signal that a linear probe on the raw embeddings misses, under the published
PIBD (ICLR 2024) and ICFNet (2025) 5-fold splits?

**Encoders (frozen).** H-optimus-0 for WSI tiles, Qwen3-Embedding-8B for clinical text.

**Answer so far (one seed).** No. JEPA features alone score below the raw embeddings on both benchmarks
(paired −0.058 ICFNet, −0.053 PIBD); raw + JEPA adds +0.013 on ICFNet and −0.014 on PIBD. Full tables in §4–5.

---

## 1. Repository layout

| Folder | Contents |
|---|---|
| `jepa/` | all code (embedding passes, splits, packing, model, training, probe, text audit) |
| `scripts/` | environment setup and multi-GPU launchers |
| `tests/` | synthetic checks for masking, forward/backward, EMA and readout |
| `results/` | probe tables (`runs/probe_jepa*/`) and per-fold JEPA training logs and configs (`runs/jepa_fold*/`) |
| `data/store/` | **placeholder**: the TCGA trajectory store, with `train/` and `val/` splits (not included) |
| `benchmarks/` | **placeholder**: PIBD and ICFNet split and label files (see `benchmarks/README.md`) |
| `embeddings/wsi/` | **placeholder**: H-optimus-0 tile embeddings (`python -m jepa.embed_wsi`) |
| `embeddings/text/` | **placeholder**: Qwen3-Embedding-8B text-chunk embeddings (`python -m jepa.embed_text`) |
| `embeddings/splits/` | **placeholder**: fold lists and SSL pools (`python -m jepa.splits`) |
| `embeddings/` | also receives `packed.pt` (`python -m jepa.pack`) and `text_audit.json` |
| `runs/` | **placeholder**: JEPA checkpoints `jepa_fold<k>/` and probe outputs |

Every location can be overridden: `STORE_DIR`, `BENCH_DIR`, `EMB_DIR`, `RUNS_DIR` (see `jepa/paths.py`).
Logs go to `$LOG_DIR` (default `logs/`).

## 2. Pipeline

```
bash scripts/setup_env.sh                       # python env (keeps an existing CUDA torch)
bash scripts/embed_wsi_all.sh --bs 2048         # 1. H-optimus-0 per tile, one process per GPU
bash scripts/run_after_wsi.sh                   # 2-6. text pass, splits, pack, audit, JEPA folds, probes
# or step by step:
python -m jepa.embed_text --rank 0 --world 1    # 2. Qwen3-Embedding-8B per text chunk
python -m jepa.splits                           # 3. benchmark folds -> SSL pools
python -m jepa.pack                             # 4. per-patient token table
python -m jepa.train --fold 0 --gpu 0           # 5. one JEPA per fold index (0..4)
python -m jepa.probe --tag jepa                 # 6. linear Cox probe, raw vs JEPA features
python -m tests.test_jepa_synthetic             # sanity checks, CPU
```

H-optimus-0 is gated on the Hugging Face Hub: set `HF_TOKEN` for an account that accepted its terms.

## 3. Decisions

### D1. Data source: a TCGA trajectory store, not raw GDC slides
The store already holds, per patient, the pathology tiles (lossless JPEG-XL, $3\times224\times224$ uint8 RGB at
$0.5\,\mu$m/px, about 180 tiles per patient, 1.5 M tiles in train) and the cleaned EHR text, tokenised with the
pinned Qwen/Qwen3-0.6B tokenizer (rev `c1899de2`). We decode text back to strings with that tokenizer and
re-encode it with Qwen3-Embedding-8B. Outcome records were already removed by the store's cleaning step
(`clean.outcome_records_dropped = 12` in the manifest), which limits label leakage through the text. One landmark
per patient (the initial pathologic diagnosis), so inputs are diagnosis-time only.

### D2. Frozen encoders, embeddings computed once
1. WSI: H-optimus-0 (ViT-g/14) final CLS token per tile, $1536$-d, bf16 autocast, normalisation from the model
   card (mean $(0.707, 0.579, 0.704)$, std $(0.212, 0.230, 0.178)$). Batch $2048$ tiles per GPU (about $41$ GB);
   the pass is compute-bound at about $215$ tiles/s per A100 (all 4 GPUs at 99–100% util), so a larger batch would
   not run faster.
2. Text: Qwen3-Embedding-8B, documents encoded without an instruction prefix, last-token pooling, L2-normalised,
   $4096$-d. Each EHR record is cut into windows of $\le 256$ tokens and each window is one JEPA text token
   (TCGA averages about 5 records and 1,200 tokens per patient, so whole-record tokens would leave too few text
   tokens to mask). A whole-document embedding is also kept for the raw-embedding probe baseline.
3. Genomics text exists in the store but is not used (this project is WSI + text only).

### D3. Benchmark splits kept verbatim, one SSL model per fold index
The PIBD and ICFNet repos ship one 5-fold split file per cohort and fold (columns `train`, `val`; `val` is the
test fold). We use them unchanged, and check them: no train∩test within a fold, and the 5 test folds partition each
cohort (passes for all 10 cohorts). Cohort sizes: PIBD BLCA 359, BRCA 871, COADREAD 298, HNSC 394, STAD 319;
ICFNet BLCA 373, BRCA 956, GBMLGG 569, LUAD 453, UCEC 480. The PIBD BRCA and BLCA patients are all inside the
ICFNet lists.

For fold index $k$:

$$\text{TEST}_k = \text{PIBD fold-}k\text{ test} \cup \text{ICFNet fold-}k\text{ test}, \qquad
\text{SSL}_k = \text{all TCGA patients in the store} \setminus \text{TEST}_k .$$

$|\text{TEST}_k| = 920, 955, 992, 994, 951$ for $k = 0..4$, so each SSL pool is about 9.4 k patients drawn from all 33
TCGA projects (both store splits). Five JEPA models are trained, and each is shared by both benchmarks. No fold-$k$
test patient of either benchmark is seen during pretraining (not even unlabelled), and the probe for
(benchmark, cancer, $k$) is fit only on that benchmark's fold-$k$ train list.

Rejected alternatives: (a) one SSL model on everyone (transductive SSL on test inputs: no labels, but reviewers will
object); (b) one SSL model per (benchmark, cancer, fold) = 50 models, with near-identical pools; (c) SSL only on
non-benchmark cancers (throws away the in-domain tissue for the 10 cohorts).

### D4. Labels for evaluation are the benchmarks' own
The probe uses each benchmark's `survival_months` and `censorship` (event $= 1 - $ censorship) per `case_id`
(see `benchmarks/README.md`; ICFNet's label file is a CSV wrapped in two zip layers). Store OS labels are not used for the benchmark tables. Pretraining uses no labels.

### D5. JEPA on the final embeddings (sequence = tiles + text chunks)
1. Tokens: WSI token = $\mathrm{Linear}(1536\to d)$ of the tile embedding + 2-D Fourier features of the tile's
   $(x, y)$ (tile units, centred per slide) + slide-index embedding + modality embedding. Text token =
   $\mathrm{Linear}(4096\to d)$ + record-index embedding + modality embedding. $d = 768$.
2. Context encoder $f_\theta$: 8-layer pre-LN Transformer, 12 heads, sees only context tokens (padding mask).
   Target encoder $f_\xi$: EMA of $f_\theta$ (momentum $0.996 \to 1.0$, linear), sees all tokens, outputs
   layer-normed, stop-gradient. Predictor $g_\phi$: 4-layer Transformer, width $384$; context outputs plus
   learned [MASK] queries that carry the target token's position + modality embedding.
3. Masking (sampled per patient, per step). Random masking over the concatenated sequence would let the model fill
   masked tiles from neighbouring tiles and never use the text, so 60% of steps are cross-modal:
   1. W→T, $p = 0.3$: context = all sampled tiles, targets = all text tokens.
   2. T→W, $p = 0.3$: context = all text tokens, targets = a random $25\%$ of sampled tiles.
   3. joint, $p = 0.4$: 4 spatial blocks hide about $50\%$ of tiles (nearest tiles to random centres), $50\%$ of
      text chunks hidden; context = the rest.
   Patients with only one modality always get `joint` on that modality.
4. Loss: L1 between predictor output and target-encoder output at target positions, averaged within each
   modality, then across the modalities present (so text, with ~10× fewer tokens, is not swamped).
5. Per-step tile subsample of $256$ tiles per patient (augmentation and bounded cost); text capped at $64$ chunks.
6. Optimisation: AdamW ($\beta = 0.9, 0.95$), lr $1.5\times10^{-4}$, 10-epoch warm-up, cosine to $1\%$,
   weight decay $0.05$, batch $128$ patients, $100$ epochs, bf16 autocast, grad-clip $1.0$. $5\%$ of $\text{SSL}_k$
   is held out to track the SSL loss only. The final checkpoint is used: no label-based model selection, so no
   test information leaks through early stopping.
7. Collapse monitors logged every epoch: per-dimension std of target-encoder outputs and of context outputs.

### D6. Readout: linear Cox probe (not the discrete-time hazard head in the slide figure)
The evaluation is linear probing, matching the preliminary study, so the readout is a ridge Cox model on frozen
features: standardise on fold-$k$ train, $\alpha \in \{1, 10, 10^2, 10^3, 10^4\}$ picked by inner 5-fold C-index on
fold-$k$ train, Breslow ties, C-index on the fold-$k$ test set; report the mean over the 5 folds per cohort (the
benchmarks' protocol). JEPA features: $[z_\text{wsi}, z_\text{txt}]$, the context encoder run on all tokens (no
masking, all tiles) and mean-pooled per modality ($2d = 1536$-d). Baselines on identical patients: mean H-optimus-0
tile embedding, Qwen3 whole-document embedding, and their concatenation.

The comparison against PIBD / ICFNet numbers is cross-modality (they use WSI + genomics, supervised end to end;
this uses WSI + clinical text, linear probe), and must be reported as such.

### D7. Engineering choices made during the run
1. WSI pass at batch 2048 (41 GB); compute-bound at ~240 tiles/s per A100, 1.81 M tiles in ~33 min.
2. Text pass at a 262,144-token budget per batch (76–78 GB peak); 393,216 OOMs.
3. JEPA batches are built in 10 DataLoader workers per fold with 4 torch threads per trainer; building them
   in the training loop left the GPU idle (5 processes × 128 threads).
4. Probe: ridge Cox on 256 principal components fit on the fold's train list, same for every feature set
   (Newton-Cox on 5,632 raw dims took too long); 48–64 fits in parallel.

## 4. Results (2026-12-01, one seed, all 5 folds)

C-index on each benchmark's own test folds and labels, on the patients the SMB store covers. Probe: ridge Cox on
256 principal components fit on the fold's train list; alpha in {1, 10, 1e2, 1e3, 1e4} by inner 5-fold C-index on
that train list. Cells are mean ± SD over 5 folds; Avg = mean of the cohort means. Source:
`results/runs/probe_jepa/per_fold.csv` (raw-only run: `results/runs/probe_jepa_raw/`).

Features: Raw WSI = mean H-optimus-0 tile embedding (1536); Raw text = Qwen3-Embedding-8B whole-document embedding
(4096); Raw WSI + text = both (5632); JEPA halves = fold-k context encoder mean over tile tokens (z_wsi, 768) and
text tokens (z_txt, 768); Raw + JEPA = raw WSI + text plus both JEPA halves (7168).

Store coverage of each cohort (patients): ICFNet BLCA 300/373, BRCA 915/956, GBMLGG 558/569, LUAD 402/453,
UCEC 457/480; PIBD BLCA 289/359, BRCA 830/871, COADREAD 277/298, HNSC 386/394, STAD 308/319.

### ICFNet cohorts

| Features | BLCA | BRCA | GBMLGG | LUAD | UCEC | Avg |
|---|---|---|---|---|---|---|
| Raw WSI | 0.591 ± 0.040 | 0.629 ± 0.067 | 0.761 ± 0.024 | 0.513 ± 0.049 | 0.602 ± 0.064 | 0.619 |
| Raw text | 0.570 ± 0.027 | 0.730 ± 0.049 | 0.811 ± 0.029 | 0.563 ± 0.033 | 0.651 ± 0.093 | 0.665 |
| Raw WSI + text | 0.618 ± 0.028 | 0.722 ± 0.025 | 0.808 ± 0.027 | 0.551 ± 0.034 | 0.699 ± 0.049 | 0.680 |
| JEPA, WSI half | 0.553 ± 0.062 | 0.610 ± 0.115 | 0.744 ± 0.048 | 0.526 ± 0.066 | 0.600 ± 0.173 | 0.606 |
| JEPA, text half | 0.602 ± 0.048 | 0.645 ± 0.065 | 0.758 ± 0.041 | 0.527 ± 0.066 | 0.572 ± 0.058 | 0.621 |
| JEPA, both halves | 0.589 ± 0.044 | 0.674 ± 0.095 | 0.757 ± 0.046 | 0.512 ± 0.079 | 0.577 ± 0.062 | 0.622 |
| Raw + JEPA | 0.630 ± 0.020 | 0.728 ± 0.023 | 0.809 ± 0.028 | 0.579 ± 0.039 | 0.720 ± 0.052 | 0.693 |
| ICFNet paper (WSI + genomics, supervised, full cohorts) | 0.709 | 0.724 | 0.854 | 0.697 | 0.702 | 0.737 |

### PIBD cohorts

| Features | BLCA | BRCA | COADREAD | HNSC | STAD | Avg |
|---|---|---|---|---|---|---|
| Raw WSI | 0.609 ± 0.051 | 0.549 ± 0.027 | 0.466 ± 0.040 | 0.540 ± 0.078 | 0.542 ± 0.045 | 0.541 |
| Raw text | 0.552 ± 0.080 | 0.629 ± 0.043 | 0.551 ± 0.112 | 0.588 ± 0.071 | 0.490 ± 0.132 | 0.562 |
| Raw WSI + text | 0.586 ± 0.073 | 0.669 ± 0.053 | 0.528 ± 0.143 | 0.594 ± 0.061 | 0.552 ± 0.122 | 0.586 |
| JEPA, WSI half | 0.555 ± 0.092 | 0.615 ± 0.066 | 0.490 ± 0.106 | 0.524 ± 0.031 | 0.532 ± 0.134 | 0.543 |
| JEPA, text half | 0.607 ± 0.090 | 0.624 ± 0.096 | 0.474 ± 0.060 | 0.508 ± 0.050 | 0.523 ± 0.118 | 0.547 |
| JEPA, both halves | 0.607 ± 0.060 | 0.639 ± 0.044 | 0.423 ± 0.059 | 0.514 ± 0.034 | 0.480 ± 0.127 | 0.532 |
| Raw + JEPA | 0.590 ± 0.055 | 0.656 ± 0.103 | 0.523 ± 0.156 | 0.568 ± 0.028 | 0.525 ± 0.178 | 0.572 |
| PIBD paper (WSI + genomics, supervised, full cohorts) | 0.667 | 0.736 | 0.768 | 0.684 | 0.640 | 0.699 |

### Paired against Raw WSI + text (25 cohort-folds per benchmark)

| Features | ICFNet diff (SE) | ICFNet folds better | PIBD diff (SE) | PIBD folds better |
|---|---|---|---|---|
| JEPA, WSI half | −0.073 (0.019) | 5/25 | −0.043 (0.016) | 7/25 |
| JEPA, text half | −0.059 (0.014) | 5/25 | −0.039 (0.023) | 8/25 |
| JEPA, both halves | −0.058 (0.014) | 5/25 | −0.053 (0.022) | 7/25 |
| Raw + JEPA | +0.013 (0.005) | 19/25 | −0.014 (0.012) | 12/25 |

### Per-fold C-index (folds 0–4)

| Bench | Cohort | Raw WSI + text | JEPA, both halves | Raw + JEPA |
|---|---|---|---|---|
| ICFNet | BLCA | 0.647, 0.583, 0.595, 0.625, 0.642 | 0.545, 0.629, 0.567, 0.562, 0.644 | 0.618, 0.634, 0.602, 0.639, 0.655 |
| ICFNet | BRCA | 0.698, 0.720, 0.698, 0.754, 0.742 | 0.700, 0.542, 0.661, 0.808, 0.657 | 0.740, 0.727, 0.705, 0.761, 0.710 |
| ICFNet | GBMLGG | 0.821, 0.765, 0.813, 0.835, 0.807 | 0.805, 0.704, 0.764, 0.717, 0.798 | 0.817, 0.761, 0.823, 0.830, 0.815 |
| ICFNet | LUAD | 0.590, 0.524, 0.568, 0.567, 0.507 | 0.453, 0.466, 0.509, 0.648, 0.485 | 0.592, 0.563, 0.572, 0.637, 0.531 |
| ICFNet | UCEC | 0.745, 0.746, 0.653, 0.704, 0.645 | 0.560, 0.589, 0.639, 0.619, 0.481 | 0.767, 0.743, 0.682, 0.757, 0.649 |
| PIBD | BLCA | 0.478, 0.679, 0.618, 0.572, 0.586 | 0.642, 0.659, 0.550, 0.651, 0.536 | 0.507, 0.654, 0.622, 0.590, 0.577 |
| PIBD | BRCA | 0.684, 0.688, 0.604, 0.738, 0.629 | 0.631, 0.596, 0.621, 0.713, 0.634 | 0.599, 0.690, 0.527, 0.802, 0.661 |
| PIBD | COADREAD | 0.759, 0.418, 0.456, 0.433, 0.574 | 0.387, 0.493, 0.349, 0.415, 0.468 | 0.733, 0.544, 0.342, 0.401, 0.592 |
| PIBD | HNSC | 0.685, 0.601, 0.533, 0.540, 0.609 | 0.542, 0.535, 0.536, 0.485, 0.470 | 0.571, 0.611, 0.563, 0.559, 0.535 |
| PIBD | STAD | 0.431, 0.429, 0.584, 0.711, 0.606 | 0.258, 0.576, 0.535, 0.515, 0.514 | 0.304, 0.389, 0.579, 0.749, 0.604 |

### Fold sizes (train / test / deaths in test, folds 0–4)

| Bench | Cohort | Train | Test | Test deaths |
|---|---|---|---|---|
| ICFNet | BLCA | 240, 239, 242, 236, 243 | 60, 61, 58, 64, 57 | 23, 27, 26, 28, 27 |
| ICFNet | BRCA | 733, 732, 732, 733, 730 | 182, 183, 183, 182, 185 | 23, 25, 26, 24, 25 |
| ICFNet | GBMLGG | 446, 446, 446, 447, 447 | 112, 112, 112, 111, 111 | 38, 38, 37, 37, 36 |
| ICFNet | LUAD | 322, 321, 324, 323, 318 | 80, 81, 78, 79, 84 | 29, 25, 27, 28, 29 |
| ICFNet | UCEC | 368, 365, 363, 367, 365 | 89, 92, 94, 90, 92 | 14, 15, 15, 14, 14 |
| PIBD | BLCA | 236, 234, 221, 233, 232 | 53, 55, 68, 56, 57 | 21, 27, 23, 27, 23 |
| PIBD | BRCA | 657, 670, 656, 677, 660 | 173, 160, 174, 153, 170 | 9, 13, 31, 12, 30 |
| PIBD | COADREAD | 222, 208, 232, 220, 226 | 55, 69, 45, 57, 51 | 5, 18, 8, 9, 10 |
| PIBD | HNSC | 331, 319, 313, 259, 322 | 55, 67, 73, 127, 64 | 18, 26, 29, 80, 19 |
| PIBD | STAD | 268, 255, 208, 264, 237 | 40, 53, 100, 44, 71 | 10, 18, 40, 11, 39 |

### Reading

1. JEPA features alone are worse than the raw embeddings on both benchmarks (−0.058 and −0.053 paired).
2. Raw + JEPA: +0.013 on ICFNet (19/25 folds better), −0.014 on PIBD (12/25). Small, one benchmark, one seed.
3. Fold-to-fold SD within a cohort is about 0.03–0.18; some PIBD test folds have 5–9 deaths. Single-cohort
   differences under about 0.05 are noise.
4. The JEPA trained cleanly (target spread 0.976 per dimension, val loss = train loss): the gap is in what it learns.
   The ridge penalty is not the cause (alpha = 1e4 chosen for JEPA in 4/25 ICFNet and 2/25 PIBD cohort-folds).
5. Untested hypothesis: pan-cancer pretraining makes the dominant JEPA directions separate cancer types and
   histology, which carries no signal inside one cohort. Next test: regress cancer project out of the JEPA
   features, or pretrain on the 10 benchmark cohorts only.

Text audit: 2 of 10,398 patients have outcome-like wording (TCGA-CV-A6JM "Deceased", TCGA-BS-A0T9 "Death date:"
field); the other 869 matches are OCR noise, anatomy ("cervical os"), "vital tumor", or boilerplate.

## 5. Leaderboards: JEPA placed in the PIBD and ICFNet tables

Paper rows are verbatim from PIBD Table 1 (ICLR 2024) and ICFNet Table 2 (arXiv 2501.02778), checked against the
PDFs. Sorted by Overall (unweighted mean of the 5 cohort means; "=" = tie). Modality: G genomics, P pathology,
T text. ICFNet * = re-run by the ICFNet authors; ICFNet's T = patient information + treatment protocols. PIBD prints
MCAT (Cat) HNSC as 0.564 ± 0.840 (copied as printed).

Caveats: our row is on the SMB-store subset of each cohort (e.g. ICFNet BLCA 300/373, LUAD 402/453; PIBD BLCA
289/359); frozen encoders + linear Cox vs end-to-end supervised paper models; clinical text instead of genomics;
one seed.

### PIBD table

| Rank | Method | Group | Modality | BRCA | BLCA | COADREAD | HNSC | STAD | Overall |
|---|---|---|---|---|---|---|---|---|---|
| 1 | PIBD | Info. theory, multimodal | G+P | 0.736 ± 0.072 | 0.667 ± 0.061 | 0.768 ± 0.124 | 0.640 ± 0.039 | 0.684 ± 0.035 | 0.699 |
| 2 | SurvPath | Multimodal | G+P | 0.724 ± 0.094 | 0.660 ± 0.054 | 0.758 ± 0.143 | 0.606 ± 0.080 | 0.667 ± 0.035 | 0.683 |
| 3 | MOTCat | Multimodal | G+P | 0.727 ± 0.027 | 0.659 ± 0.069 | 0.742 ± 0.124 | 0.656 ± 0.041 | 0.621 ± 0.065 | 0.681 |
| 4 | MCAT (KP) | Multimodal | G+P | 0.727 ± 0.027 | 0.644 ± 0.062 | 0.709 ± 0.162 | 0.618 ± 0.093 | 0.643 ± 0.075 | 0.668 |
| 5= | Porpoise (KP) | Multimodal | G+P | 0.691 ± 0.038 | 0.619 ± 0.055 | 0.721 ± 0.157 | 0.630 ± 0.040 | 0.661 ± 0.085 | 0.664 |
| 5= | L-MIB | Info. theory | G+P | 0.687 ± 0.071 | 0.662 ± 0.093 | 0.720 ± 0.167 | 0.615 ± 0.085 | 0.634 ± 0.060 | 0.664 |
| 7 | CLAM-MB | Unimodal | P | 0.696 ± 0.098 | 0.623 ± 0.045 | 0.721 ± 0.159 | 0.620 ± 0.034 | 0.648 ± 0.050 | 0.662 |
| 8= | TransMIL | Unimodal | P | 0.663 ± 0.053 | 0.617 ± 0.045 | 0.747 ± 0.151 | 0.619 ± 0.062 | 0.660 ± 0.072 | 0.661 |
| 8= | SNNTrans+CLAM-MB | Multimodal | G+P | 0.699 ± 0.064 | 0.625 ± 0.060 | 0.716 ± 0.160 | 0.638 ± 0.066 | 0.629 ± 0.065 | 0.661 |
| 10 | Porpoise (Cat) | Multimodal | G+P | 0.668 ± 0.070 | 0.617 ± 0.056 | 0.738 ± 0.151 | 0.614 ± 0.058 | 0.660 ± 0.106 | 0.660 |
| 11 | ABMIL | Unimodal | P | 0.672 ± 0.051 | 0.624 ± 0.059 | 0.730 ± 0.151 | 0.624 ± 0.042 | 0.636 ± 0.043 | 0.657 |
| 12 | CLAM-SB | Unimodal | P | 0.675 ± 0.074 | 0.643 ± 0.044 | 0.717 ± 0.172 | 0.630 ± 0.048 | 0.616 ± 0.078 | 0.656 |
| 13 | DeepIMV | Info. theory | G+P | 0.659 ± 0.089 | 0.638 ± 0.054 | 0.749 ± 0.145 | 0.604 ± 0.061 | 0.597 ± 0.047 | 0.649 |
| 14 | CLAM-SB-FT | Info. theory | P | 0.606 ± 0.110 | 0.633 ± 0.065 | 0.725 ± 0.150 | 0.620 ± 0.084 | 0.654 ± 0.051 | 0.648 |
| 15 | MCAT (Cat) | Multimodal | G+P | 0.685 ± 0.109 | 0.640 ± 0.076 | 0.724 ± 0.137 | 0.564 ± 0.840 | 0.625 ± 0.118 | 0.647 |
| 16 | AMISL | Unimodal | P | 0.681 ± 0.036 | 0.627 ± 0.032 | 0.710 ± 0.091 | 0.607 ± 0.048 | 0.553 ± 0.012 | 0.636 |
| 17 | SNNTrans | Unimodal | G | 0.679 ± 0.053 | 0.583 ± 0.060 | 0.739 ± 0.124 | 0.570 ± 0.035 | 0.547 ± 0.041 | 0.622 |
| 18 | MIB | Info. theory | G+P | 0.602 ± 0.112 | 0.573 ± 0.036 | 0.711 ± 0.182 | 0.555 ± 0.055 | 0.588 ± 0.057 | 0.606 |
| 19 | MLP | Unimodal | G | 0.622 ± 0.079 | 0.530 ± 0.077 | 0.712 ± 0.114 | 0.520 ± 0.064 | 0.497 ± 0.031 | 0.576 |
| 20 | SNN | Unimodal | G | 0.621 ± 0.073 | 0.521 ± 0.070 | 0.711 ± 0.162 | 0.514 ± 0.076 | 0.485 ± 0.047 | 0.570 |
| 21 | **Ours: JEPA only (frozen, linear Cox)** | Ours | P+T | 0.639 ± 0.044 | 0.607 ± 0.060 | 0.423 ± 0.059 | 0.514 ± 0.034 | 0.480 ± 0.127 | 0.532 |

Placement among the 20 PIBD-table methods: JEPA only 21st of 21 (0.532, below SNN 0.570). Per cohort: 17th on
BRCA (0.639) and BLCA (0.607), 20th on HNSC (0.514), last on COADREAD (0.423 vs 0.709–0.768 for every paper
method) and STAD (0.480).

### ICFNet table

| Rank | Method | Group | Modality | BLCA | BRCA | GBMLGG | LUAD | UCEC | Overall |
|---|---|---|---|---|---|---|---|---|---|
| 1 | ICFNet | Multimodal | P+G+T | 0.709 ± 0.044 | 0.724 ± 0.041 | 0.854 ± 0.023 | 0.697 ± 0.044 | 0.702 ± 0.030 | 0.737 |
| 2 | CMTA | Multimodal | P+G | 0.691 ± 0.043 | 0.668 ± 0.043 | 0.853 ± 0.012 | 0.686 ± 0.036 | 0.698 ± 0.041 | 0.719 |
| 3 | MOTCat+Text | Multimodal | P+G+T | 0.667 ± 0.033 | 0.713 ± 0.036 | 0.834 ± 0.024 | 0.676 ± 0.048 | 0.667 ± 0.016 | 0.711 |
| 4 | MOTCat* | Multimodal | P+G | 0.664 ± 0.031 | 0.658 ± 0.012 | 0.839 ± 0.027 | 0.668 ± 0.036 | 0.670 ± 0.038 | 0.699 |
| 5= | MCAT | Multimodal | P+G | 0.672 ± 0.032 | 0.659 ± 0.031 | 0.835 ± 0.024 | 0.659 ± 0.027 | 0.649 ± 0.043 | 0.695 |
| 5= | CCL* | Multimodal | P+G | 0.649 ± 0.037 | 0.643 ± 0.035 | 0.842 ± 0.025 | 0.669 ± 0.032 | 0.671 ± 0.048 | 0.695 |
| 7 | Porpoise | Multimodal | P+G | 0.636 ± 0.024 | 0.652 ± 0.042 | 0.834 ± 0.017 | 0.647 ± 0.031 | 0.695 ± 0.032 | 0.693 |
| 8 | G-HANet | Unimodal | P | 0.630 ± 0.032 | 0.664 ± 0.065 | 0.817 ± 0.022 | 0.612 ± 0.028 | 0.729 ± 0.050 | 0.690 |
| 9 | SNNTrans | Unimodal | G | 0.659 ± 0.032 | 0.647 ± 0.063 | 0.839 ± 0.014 | 0.638 ± 0.022 | 0.656 ± 0.038 | 0.688 |
| 10 | SurvPath* | Multimodal | P+G | 0.614 ± 0.061 | 0.656 ± 0.036 | 0.795 ± 0.025 | 0.620 ± 0.036 | 0.691 ± 0.024 | 0.675 |
| 11 | SNN | Unimodal | G | 0.618 ± 0.022 | 0.624 ± 0.060 | 0.834 ± 0.012 | 0.611 ± 0.047 | 0.679 ± 0.040 | 0.673 |
| 12 | MMP* | Multimodal | P+G | 0.640 ± 0.029 | 0.681 ± 0.042 | 0.850 ± 0.020 | 0.614 ± 0.051 | 0.572 ± 0.050 | 0.671 |
| 13 | TransMIL | Unimodal | P | 0.608 ± 0.139 | 0.626 ± 0.042 | 0.798 ± 0.033 | 0.641 ± 0.033 | 0.657 ± 0.044 | 0.666 |
| 14 | Surformer | Unimodal | P | 0.594 ± 0.027 | 0.628 ± 0.037 | 0.809 ± 0.026 | 0.591 ± 0.064 | 0.681 ± 0.028 | 0.661 |
| 15 | DTFD-MIL | Unimodal | P | 0.546 ± 0.021 | 0.609 ± 0.059 | 0.792 ± 0.023 | 0.585 ± 0.066 | 0.656 ± 0.045 | 0.638 |
| 16 | CLAM-SB | Unimodal | P | 0.559 ± 0.034 | 0.573 ± 0.044 | 0.779 ± 0.031 | 0.594 ± 0.063 | 0.644 ± 0.061 | 0.630 |
| 17 | AttnMIL | Unimodal | P | 0.551 ± 0.049 | 0.577 ± 0.043 | 0.786 ± 0.026 | 0.561 ± 0.078 | 0.639 ± 0.057 | 0.623 |
| 18= | CLAM-MB | Unimodal | P | 0.565 ± 0.027 | 0.578 ± 0.032 | 0.776 ± 0.034 | 0.582 ± 0.072 | 0.609 ± 0.082 | 0.622 |
| 18= | **Ours: JEPA only (frozen, linear Cox)** | Ours | P+T | 0.589 ± 0.044 | 0.674 ± 0.095 | 0.757 ± 0.046 | 0.512 ± 0.079 | 0.577 ± 0.062 | 0.622 |
| 20 | DeepAttenMISL | Unimodal | P | 0.504 ± 0.042 | 0.524 ± 0.043 | 0.734 ± 0.029 | 0.548 ± 0.050 | 0.597 ± 0.059 | 0.581 |

Placement among the 19 ICFNet-table methods: JEPA only tied 18th of 20 with CLAM-MB (0.622, above DeepAttenMISL
0.581). Per cohort: 4th on BRCA (0.674, behind ICFNet, MOTCat+Text, MMP*), 15th on BLCA (0.589), 19th on GBMLGG
(0.757) and UCEC (0.577), last on LUAD (0.512).

## 6. Open risks

1. Text leakage: TCGA clinical text can carry stage and treatment, which are strong prognostic factors. That is
   legitimate input, but check that no text window mentions vital status, follow-up length or death.
2. ICFNet's "patient information and treatment protocols" text and our EHR text overlap in content; the
   comparison is still cross-modality.
3. Patients missing a modality (no tiles, or no text) enter SSL with `joint` masking and the probe with zeros
   for the missing half; counts are in `embeddings/splits/coverage.json` after `python -m jepa.splits`.
