# WaterSIC experiment journal

Goal: a 10-minute / 16MB submission quantized with WaterSIC
([Lifar, Savkin, Ordentlich, Polyanskiy 2026, arXiv:2603.04956](https://arxiv.org/abs/2603.04956))
scoring about 1.13 val BPB or better, with every step, error and number recorded here.

Baseline to beat: the int6 + lzma reproduction of PR #549
(`2026-03-29_LeakyReLU_LegalTTT_ParallelMuon_Copy`, 8×H100, seed 1337, 2026-04-05):
15,879,074 bytes, 1.12173 BPB sliding window, 1.11949 after legal TTT.

Hardware:
- **PC**: RTX 5070 12GB under WSL2 Ubuntu 24.04, torch 2.11 + cu128. Free; used for all
  correctness and quantizer-comparison runs.
- **RunPod**: paid; only for runs whose numbers will be reported.

---

## 2026-12-03

### 1. Audit of the existing WaterSIC code
Found that the WaterSIC path in the PR #549 copy had never run end to end:

| Problem | Effect |
|---|---|
| Calibration called `model(tokens)` without targets | Crash |
| Hooks only on `nn.Linear`; this model multiplies banked 3D weights directly | No activations captured |
| Hook names (`blocks.0.attn.c_q`) never matched weight names (`...c_q.weight`) | Every matrix skipped |
| Failures silently fell back to int8 | "WaterSIC" artifacts were really int8 |
| Stored a full `L` matrix per layer | Overhead larger than the savings |
| Dequantization failures fell back to all-zero weights | Silently broken model |

`2026-04-05_Waterfill6bit` is not WaterSIC either: it is activation-weighted per-column int6. Its
own unit test reports the waterfill output error at 2.00e-05 against 1.84e-06 for plain per-column
int6, about 10x worse.

### 2. RunPod smoke run (1×A100 80GB secure, $2.19/hr)
- Community H100 and A100 returned `SUPPLY_CONSTRAINT` on every try (8 attempts) even though the
  pricing API listed stock as High. Secure-cloud A100 deployed.
- Ran the PR #549 copy with `WATERSIC_ENABLED=1`, 240 s training, TTT off, stride 2048.
- Training, EMA and eval worked (171 steps, 1405 ms/step, 21.6 GB peak). Crashed at calibration:
  `TypeError: GPT.forward() missing 1 required positional argument: 'target_ids'`.
- Pod terminated right after. Cost: **$0.39** (balance $25.00 → $24.61).

### 3. Rewrite (new record `2026-12-03_WaterSIC`)
First pass was GPTQ + per-row scales + per-matrix bit widths. After checking it against the
paper, rewrote it to the paper's PlainWaterSIC:
- **SIC**: columns rounded in order, each error cancelled in later columns through the Cholesky
  factor of H⁻¹, H = E[xxᵀ] of the matmul input. GPTQ is the equal-step special case.
- **Waterfilling**: column j's step is c·U_jj (U = upper Cholesky factor of H⁻¹ in rounding order).
  One c is shared by every matrix, so it waterfills across layers too.
- **Rate control**: c bisected on the codes' empirical entropy to a byte budget, then corrected
  until the real lzma artifact fits.
- **Codes**: unclamped integers, compressed by lzma. **LMMSE**: per-column shrink applied inside
  the SIC loop. The decoder stores one fp16 step per column.
- **Calibration** on training tokens (first train shard), never validation.

Other changes:
- Hessians recorded inside the attention and MLP forwards, at the banked matmuls.
- SDPA fallback for GPUs without FlashAttention 3.
- `LOAD_MODEL=path` quantize-only mode, which skips training and the redundant evals.
- int6 and WaterSIC share one serialize/eval path.
- Removed: ~400 lines of broken WaterSIC code and its fake-QAT branch; a duplicate stride-64 eval
  that ran whenever `EVAL_STRIDE != 64`; unused zlib/zstd and int8 helpers. A ponytail pass took
  the file from 2057 to 1979 lines.

`test_watersic.py` (CPU), synthetic correlated inputs:

| c | bits/weight | SIC output error | plain rounding, same steps |
|---|---|---|---|
| 0.002 | 9.42 | 8.84e-03 | 2.33e-02 |
| 0.004 | 8.43 | 3.56e-02 | 9.39e-02 |
| 0.008 | 7.44 | 1.43e-01 | 3.74e-01 |

Rate control lands at 39,980 bytes for a 40,000-byte budget.

### 4. PC reference checkpoint
- Same model as the submission, `TRAIN_BATCH_TOKENS=131072` to fit 12GB, 600 s wallclock, TTT off.
- 831 steps at 723 ms/step, 4.2 GB peak.

| Stage | val BPB | Size |
|---|---|---|
| End of training | 1.4356 | |
| After EMA (exported) | 1.5193 | |
| int6 + lzma roundtrip | **1.5285** | **12,863,391 bytes** |

EMA is worse than the raw weights only because 831 steps is short for decay 0.997. Every
quantizer is compared on the same exported weights.

### 5. PC quantizer sweep, attempt 1
- First launch never ran: PowerShell mangled the nested quotes, so the script was never copied.
  Fix: put settings inside scripts and run `wsl -- bash /mnt/c/...script.sh`, with no nested quoting.
- Second launch crashed in WaterSIC:
  `torch._C._LinAlgError: linalg.cholesky: ... not positive-definite (leading minor of order 17)`.
  Real activation covariances are ill-conditioned enough that fp32 Cholesky fails at 1% damping.
- Fix: factorize in float64 and multiply damping by 10 until it succeeds. Also skipped the step-0
  and post-EMA evals under `LOAD_MODEL`, which saves ~3.5 min per run.

### 6. PC quantizer sweep, attempt 2 (reference checkpoint, roundtrip BPB, stride 2048, no TTT)

| Run | Budget | c | Code bits/weight | Total bytes | Roundtrip BPB | vs int6 |
|---|---|---|---|---|---|---|
| int6 baseline | | | | 12,863,391 | 1.5285 | |
| ws_equal | 12,863,391 | 1.39e-2 | 3.41 | 12,860,005 | **1.5283** | −0.0002 |
| ws_11M | 11,000,000 | 2.15e-2 | 2.83 | 10,996,129 | 1.5392 | +0.0107 (−14.5% bytes) |
| ws_9M | 9,000,000 | 3.49e-2 | 2.22 | 8,996,789 | 1.5665 | +0.0380 (−30% bytes) |

Findings:
- **At equal bytes WaterSIC only ties int6.** int6 codes compress to about the same ~3.4 bits/weight
  under lzma, so int6+lzma is already entropy-coded rounding. The paper's gains are largest at 2-3 bits.
- WaterSIC's use here is going below int6's size to make room for more parameters. That needs
  int5/int4 baselines at matched bytes before the 11M/9M rows mean anything.
- lzma output runs ~5% above the entropy estimate (12.13M estimated vs 12.77M actual).
- **Quantization took 515-548 s** on the 5070: every bisection pass recomputed float64 Cholesky
  factors for all 66 matrices (FP64 is 1/64 rate on consumer GPUs) plus the full SIC loop.
  Next: factorize once per matrix, bisect on a cheap rounding-entropy estimate, SIC only at the end.

### 7. Faster rate control
- Split the quantizer into `_watersic_prepare` (permutation plus float64 Cholesky of H⁻¹, once per
  matrix) and `_watersic_sic` (the column loop for a given c).
- Bisection now runs on a rounding-only entropy estimate (no column loop). After each full SIC pass,
  the ratio of real lzma bytes to that estimate is measured and the next bisection uses it.
- CPU check: 3 SIC passes to fit the budget, down from about 20 (14 bisection + 6 corrections).
- Added `INT_CLIP_RANGE` (31/15/7) so int5 and int4 baselines run through the same code as int6.

### 8. PC sweep 3: matched-bytes baselines
Running int5 and int4 rounding+lzma on the reference checkpoint, plus WaterSIC at int6's size again
to time the faster rate control and confirm the 1.5283 result.

Results (reference checkpoint, roundtrip BPB):

| Run | Total bytes | Roundtrip BPB |
|---|---|---|
| int6 rounding | 12,863,391 | 1.5285 |
| int5 rounding | 9,570,338 | 1.5588 |
| int4 rounding | 6,147,462 | 1.8538 |
| WaterSIC v2 (int6 size) | 12,835,478 | 1.5284 (quant 90.0 s, 2 SIC passes) |

- Faster rate control works: 90 s instead of 515 s, and the same BPB as v1 (1.5283 vs 1.5284).
- **WaterSIC sits on the int-k rounding curve.** Interpolating the WaterSIC points at 11.0MB (1.5392)
  and 9.0MB (1.5665) gives ≈1.5587 at int5's 9.57MB; int5 scores 1.5588. No gain anywhere, even
  though SIC cut layer output error 2.6x in the CPU check.
- Hypothesis: the objective is absolute output error, but q/k are RMS-normalized per head after
  projection, so relative error per row is what matters. Per-column steps give small-norm rows a
  coarse grid; int-k has per-row scales. The paper's full method has per-row diagonal rescalers
  (Ŵ = T·Z·diag(α)·Γ) for this.

### 9. Row-normalized WaterSIC (simplest version of the paper's T rescaler)
Next: divide each row by its RMS before WaterSIC, store one fp16 scale per row, multiply back at
decode. Compare at int6's size and at int5's size.
- Implemented `WATERSIC_ROW_NORM=1` (default): rows divided by their RMS before SIC, with fp16 row
  scales stored as `.row` and applied at decode.
- Bug 1: test codes overflowed int16 (row normalization makes weights ~50x larger, so the old
  test c values meant ~14-bit codes). Fixed with int32 for codes beyond ±32767; test c rescaled.
- Bug 2: rate control looped forever, because the needed c (~7.5 in the test) was above the
  bisection's upper bound of 1.0. Widened the bracket to [1e-4, 1e3] and made an unreachable
  budget raise an error instead of looping.
- CPU check passes: SIC 2.6x below rounding at the same steps; rate control 39,756 / 40,000 bytes.
- Running on the PC: row-normalized WaterSIC at int6's size (12,863,391) and int5's (9,570,338).
- **Mistake: the PC ran the old script.** The copy step hid scp errors (`2>/dev/null`), so the PC
  still had the pre-row-norm file (md5 `0ffbf913…` vs local `af20637d…`). Neither run tested row
  normalization. Fix: `pc_sync.sh` copies and fails unless the PC md5 matches local; it now runs
  before every sweep.
- One accidental result is still valid, plain WaterSIC (no row norm) at int5's size:

| Run | Total bytes | Roundtrip BPB |
|---|---|---|
| int5 rounding | 9,570,338 | 1.5588 |
| plain WaterSIC | 9,544,042 | **1.5565** (−0.0023, fewer bytes) |

  At ~2.4 bits/weight WaterSIC beats rounding slightly, as the paper predicts for lower rates.
  The int6-size rerun reproduced 1.5284 exactly. Rate control took 5 SIC passes (223 s) at this
  budget: the lzma/estimate ratio oscillates near the target.
- Rerunning the row-normalized sweep with a verified sync.

Row-normalized results (verified sync, md5 `af20637d…`):

| Size | Rounding | Plain WaterSIC | Row-normalized WaterSIC |
|---|---|---|---|
| ~12.83-12.86MB | int6 1.5285 | 1.5284 | 1.5351 (+0.0067) |
| ~9.54-9.57MB | int5 1.5588 | **1.5565** | 1.5856 (+0.0291) |

- **Hypothesis rejected**: equal relative error per row is worse than equal absolute output error
  (the paper's objective), and much worse at low rates. Row-norm code removed entirely rather than
  kept behind a flag.

### 10. Damping sweep
At int5's size (plain WaterSIC):

| Damping | Total bytes | Roundtrip BPB |
|---|---|---|
| 0.001 | 9,543,379 | 1.5573 |
| 0.01 (default) | 9,544,042 | 1.5565 |
| 0.1 | 9,560,011 | 1.5563 |

Insensitive (±0.0005, within noise). Keeping 0.01.

### 11. Drift correction, simplest form (GPTQ-style sequential)
- `WATERSIC_SEQUENTIAL=1`: blocks are quantized in order. Before each block, the earlier blocks'
  weights are replaced by their dequantized versions and H is re-measured, so the block's SIC
  works against the activations it will actually see.
- This is not yet the paper's full drift correction, which also uses the cross-covariance between
  original and quantized activations (target W·Σ_{X,X̂}·Σ_X̂⁻¹).
- Bug caught before running: the second matrix of block 0 used the refreshed H before any refresh
  had happened (uninitialized variable).
- Queued on the PC after the damping sweep: sequential WaterSIC at int5's and int6's sizes.
- Launch mistake: the "wait for the damping sweep" loop used `pgrep -f pc_sweep4.sh`, which
  matched its own command line, so it waited forever. Killed it and launched directly.
- Note: WSL's clock was ~11 h off (log ages of ~39,800 s), so wall-clock timestamps on the PC are
  not trustworthy; durations inside a log are fine.

Drift-correction results:

| Size | Plain WaterSIC | Sequential (drift-corrected) |
|---|---|---|
| ~12.83MB | 1.5284 | 1.5287 |
| ~9.56MB | 1.5565 | 1.5573 |

- **No gain** (within ±0.0005 noise). Quantization took 125-181 s with the per-block refreshes.
- Every layer-wise improvement so far (SIC, drift correction, damping) leaves BPB unchanged even
  though SIC clearly lowers layer output error. Suspect most of the int6 loss
  (1.5193 → 1.5285) comes from tensors WaterSIC doesn't touch: int8 token embeddings, bigram and
  value embeddings, fp16 small tensors.

### 12. Attribution of the int6 loss (diagnostic, throwaway patch)
`ATTR_FP=blocks|rest` restores one group to full precision after int6 dequantization:
- blocks at full precision: remaining loss comes from everything else
- rest at full precision: remaining loss comes from the 66 block matrices
Running on the PC.

| What stays at full precision | Roundtrip BPB | Loss vs fp (1.5193) |
|---|---|---|
| block matrices (rest int6/int8) | 1.5194 | +0.0001 |
| everything else (blocks int6) | 1.5283 | +0.0090 |

- **Nearly all of the int6 loss comes from the 66 block matrices**, which are exactly what
  WaterSIC quantizes. The embeddings and other tensors are not the problem.
- So either (a) H is close to isotropic and WaterSIC has nothing to exploit (it collapses to
  entropy-coded rounding, i.e. int6+lzma), or (b) layer output error is a poor proxy for BPB here.

### 13. Diagnostic: activation anisotropy and layer output error
For each matrix, on the real checkpoint and calibration H:
- the paper's predicted WaterSIC-over-GPTQ gain, ½·log₂(mean ℓ²/geomean ℓ²) bits (Thm 3.3)
- eigenvalue spread of H
- layer output error tr((W−Ŵ)H(W−Ŵ)ᵀ), int6 vs WaterSIC at the equal-size c (0.0139)
Running on the PC.
- First attempt crashed in the diagnostic's own Cholesky (no damping escalation); fixed.
- Full table in `diag_layer_error.txt`. Summary:

| | int6 | WaterSIC (same size, c=0.0139) |
|---|---|---|
| Total layer output error, all 66 matrices | 1x | **0.077x** (13x lower) |
| layer 0 mlp.proj | 2,770 | 12.1 (6.39 bits) |
| layer 10 mlp.proj | 9.1 | 9.1 (2.20 bits) |
| layer 10 attn.c_q | 2.09 | 3.36 (1.90 bits) |
| Roundtrip BPB | 1.5285 | 1.5284 |

- **WaterSIC works as designed but optimizes the wrong thing for this model.** One shared c
  equalizes *absolute* output error across matrices (≈4/row-block for attn, ≈12 for mlp.fc), so
  early layers with huge input energy (layer-0 mlp.proj H eigenvalues to ~3e4) get 5-6 bits and
  the last layers get ~2 bits. Absolute error early barely moves the loss; the last layers
  (nearest the logits) matter most. A 13x cut in total layer error buys nothing.
- Anisotropy is real: Thm 3.3's predicted gain over GPTQ averages 0.23 bits per matrix and
  reaches 1.0 bit in late mlp.proj. The win inside a matrix is real; the cross-matrix allocation
  is what's wrong.

### 14. Fisher-weighted WaterSIC
Weight each matrix's distortion by loss sensitivity s_m = E‖∂L/∂y_m‖² / d_out (y_m = that matmul's
output), measured with backward passes on calibration tokens. Scaling H_m by s_m makes the shared
c mean "equal loss impact" instead of "equal output error". No format change: only the
per-column steps move.
- Implemented `WATERSIC_FISHER=1`: gradient hooks on all 66 matmul outputs during a backward pass
  over 65,536 calibration tokens. Per-matrix weights are normalized to geomean 1 and scale H.

Results:

| Size | Rounding | Plain WaterSIC | **Fisher WaterSIC** | Quantization loss removed |
|---|---|---|---|---|
| ~12.84-12.86MB | int6 1.5285 | 1.5284 | **1.5267** (−0.0018) | 20% (0.0092 → 0.0074) |
| ~9.57MB | int5 1.5588 | 1.5565 | **1.5493** (−0.0095) | 24% (0.0395 → 0.0300) |

- **First clear win over rounding at matched bytes.** Quantization 135-170 s.
- Fisher weights: layer 0 inputs (fc 5.4, c_v 6.0, attn.proj 3.8) and the last two layers
  (9.c_k 8.1, 10.c_k 5.2, 10.mlp.fc 3.0, 10.mlp.proj 2.7) matter most; middle-layer mlp.proj least
  (0.17-0.3). Plain WaterSIC had allocated nearly the opposite way.
- Full-scale context: the April 8xH100 run lost 0.0080 BPB to int6 (post-EMA 1.1371 → roundtrip
  1.1451; sliding 1.1217; TTT 1.1195). Removing ~20% of that at equal size would give roughly
  1.120 sliding / 1.118 TTT.

### 15. Fisher exponent sweep
Weight H by s^p instead of s: p = 0.5 and 2 at int5's size, where the effect is largest.

| Fisher weighting | Total bytes | BPB at int5 size |
|---|---|---|
| s^0.5 | 9,569,273 | 1.5515 |
| **s^1** | 9,566,826 | **1.5493** |
| s^2 | 9,557,077 | 1.5607 |

- The plain Fisher weight (p = 1), the theoretically motivated one, is best.
- Cleanup: removed the exponent knob and sequential drift correction (no gain in §11), and made
  `WATERSIC_FISHER=1` the default. 2066 → 2047 lines; CPU check passes.

### Current best (reference checkpoint, PC)
Fisher-weighted PlainWaterSIC: 1.5267 at int6's size (int6 1.5285) and 1.5493 at int5's size
(int5 1.5588).

### 16. Per-row Fisher weights (experiment)
- The user chose to hold off on the 8xH100 run (secure $35.12/hr, ≤ $20.49 for 35 min; community
  8x showed no stock) and keep improving for free on the PC.
- Generalized Fisher weighting from one weight per matrix to one per output row: rows are scaled by
  √s_r before WaterSIC and 1/√s_r is stored per row in fp16 (~80KB for the whole model).
  `WATERSIC_FISHER_ROWS=0` keeps the per-matrix weight; it now also stores a (constant) row scale.
- Bug: the row-scale dict was built before `mats` existed (UnboundLocalError in the CPU check);
  fixed. The check now also covers the Fisher path (quantize → dequantize roundtrip under budget).
- Running: per-row at int5 and int6 sizes, plus per-matrix at int5 to confirm the reimplementation
  reproduces 1.5493.

### 17. Ideas from parameter-golf issue #140 (leaderboard commentary, inactive since Apr 2026)
- Official SOTA as of the issue: **1.1147** (#1019, the #549 stack + AR self-generated Full GPTQ +
  XSA on all layers + BigramHash 3072). Pending fixed-predictor entries reach ~1.08-1.09 with
  SP4096/SP8192 tokenizers, depth recurrence, MuonEq-R, parallel residuals and QK-Gain 5.0.
- **Compliance problem in our script:** calibration read `fineweb_train` *after* the 600 s cap,
  which the Mar 25 ruling (#677, #1028) treats as using training data at eval time (PRs were
  closed for it). **Fixed:** with WaterSIC on, training stops `WATERSIC_CALIB_RESERVE_S` (15 s)
  early, the EMA weights are applied, and H plus the Fisher weights are collected right away and
  timed (`watersic:calibration_time`, `train_plus_calibration`). Only weight-only work (rate
  control, SIC) runs after the cap.
- **The fair baseline is Full GPTQ, not int6 rounding** (#756: GPTQ at int6 is "near-optimal",
  quantization gap ~0.0036). Built a throwaway GPTQ variant (act-order, SIC error feedback, per-row
  int-k scales clamped) and queued GPTQ int6 and int5 on the reference checkpoint.
- Cheap knobs the script lacks: QK-Gain 5.0 (ours 1.5), XSA on all 11 layers (ours last 4),
  BigramHash 3072, lzma preset 9 or brotli, and a self-extracting code wrapper (~98KB → ~25KB of
  counted bytes). Larger: MuonEq-R + depth recurrence, SP4096/8192 tokenizer.
- Caveat from the issue: small single-GPU runs only show direction ("1xH100 not a viable proxy").

### 16 (results). Per-row Fisher weights

| Size | Rounding | Fisher per matrix | **Fisher per row** | Quant loss removed vs rounding |
|---|---|---|---|---|
| ~12.85MB | int6 1.5285 | 1.5267 | **1.5237** (12,853,235 B) | 52% (0.0092 → 0.0044) |
| ~9.55MB | int5 1.5588 | 1.5484 (rerun) / 1.5493 | **1.5381** (9,552,119 B) | 52% (0.0395 → 0.0188) |

- Per-row Fisher weighting halves the quantization loss at both sizes. The per-matrix rerun
  (1.5484) reproduces §14 (1.5493), so the reimplementation is sound.
- Removed the `WATERSIC_FISHER_ROWS` switch: per-row is now the only Fisher mode.

### 18. Full GPTQ baseline (throwaway variant): GPTQ wins

| Method | ~12.9-13.0MB | ~9.6-9.8MB |
|---|---|---|
| int-k rounding | 1.5285 (12,863,391 B) | 1.5588 (9,570,338 B) |
| Fisher-row WaterSIC | 1.5237 (12,853,235 B) | 1.5381 (9,552,119 B) |
| **Full GPTQ** | **1.5222** (13,035,144 B) | **1.5347** (9,812,224 B) |

- GPTQ used 1.4-2.7% more bytes. At WaterSIC's own size-vs-BPB slope (~0.0044 BPB/MB), GPTQ is
  still ~0.001-0.002 better at equal bytes. GPTQ's int6 loss here is 0.0029, consistent with
  #756's "~0.0036, near-optimal".
- Both use SIC. GPTQ steps are per row (from the row max, so every row gets the same relative
  precision), flat across columns, and clamped. Ours are Fisher-weighted per row, waterfilled per
  column, and unclamped.
- The paper's full method has both a row rescaler T and a column rescaler Γ, so next: combine
  GPTQ-style row scaling with WaterSIC column waterfilling and Fisher weighting. Bar to clear at
  int5 size: ≈1.5358 at 9.57MB (GPTQ moved along the slope).

### 19. Row × column step structure (int5 size, 9,570,338 B budget)
Temporary knobs: `WATERSIC_ROWS` = fisher | max | fisher_max | fishermat_max (row scale = √Fisher,
1/row-max, both, or matrix-mean Fisher with row-max) and `WATERSIC_COLS` = waterfill | flat.
Rows are always stored as fp16 `.row`. Variants running:
- max + waterfill: GPTQ-style rows, WaterSIC columns
- fisher_max + waterfill
- fisher + flat
- fishermat_max + flat: Fisher-allocated, entropy-coded GPTQ
- max + flat: unclamped, entropy-coded GPTQ at exactly matched bytes (direct GPTQ comparison)

| Rows | Columns | Total bytes | BPB at int5 size |
|---|---|---|---|
| **fisher** | **waterfill** (current, §16) | 9,552,119 | **1.5381** |
| fisher_max | waterfill | 9,562,130 | 1.5438 |
| max | flat (≈ unclamped entropy-coded GPTQ) | 9,566,446 | 1.5612 |
| max | waterfill | 9,545,734 | 1.5764 |
| fisher | flat | 9,562,190 | 1.5883 |
| fishermat_max | flat | 9,568,666 | 1.6031 |
| (full GPTQ int5, clamped, moved to 9.57MB) | | | ≈1.5358 |

- Fisher rows + waterfilled columns stays the best WaterSIC variant; mixing in GPTQ-style row-max
  scaling hurts.
- Column waterfilling clearly helps once rows are Fisher-weighted (flat columns: 1.5883 vs 1.5381),
  so WaterSIC's core idea is pulling its weight here.
- Puzzle: max + flat should be close to GPTQ but scores 1.5612 vs ≈1.5358. Remaining differences:
  clamping/clip search, and the per-column LMMSE shrink (GPTQ has none). Suspect LMMSE: on columns
  where most codes are 0, the gain (col·z)/(z·z) is fit to a handful of entries.

### 20. LMMSE on/off
`WATERSIC_LMMSE=0` uses the plain grid step. Running for fisher+waterfill and max+flat.

| Variant (int5 size) | With LMMSE | **Without LMMSE** |
|---|---|---|
| **fisher rows + waterfill** | 1.5381 | **1.5271** (9,552,993 B) |
| max rows + flat (≈ GPTQ) | 1.5612 | 1.5409 (9,565,893 B) |
| full GPTQ int5, moved to 9.57MB | | ≈1.5358 |

- **The per-column LMMSE shrink was costing 0.011-0.020 BPB.** Without it, Fisher-WaterSIC beats
  full GPTQ by ≈0.009 at equal bytes. Quantization loss at 9.55MB: 0.0078 (GPTQ ≈0.0165, int5
  rounding 0.0395).
- Likely cause: applied per column in weight space, the shrink fights the SIC error feedback that
  follows (the paper computes it in whitened coordinates). Measured either way, so removed.
- Cleanup: deleted LMMSE and the `WATERSIC_ROWS` / `WATERSIC_COLS` switches; the SIC loop now
  returns the grid steps directly. 2073 → 2059 lines. CPU check passes.

### 21. Final method vs full GPTQ int6 at its exact size
Running the cleaned-up method at GPTQ int6's size (13,035,144 B; GPTQ 1.5222) and again at int5's.

| Method | Total bytes | Roundtrip BPB | Quant loss (fp 1.5193) |
|---|---|---|---|
| int6 rounding | 12,863,391 | 1.5285 | 0.0092 |
| full GPTQ int6 | 13,035,144 | 1.5222 | 0.0029 |
| **Fisher-WaterSIC (final)** | **12,996,854** | **1.5211** | **0.0018** |
| **Fisher-WaterSIC (final)** | 9,558,274 | 1.5272 | 0.0079 |

- **Beats full GPTQ at its own size with fewer bytes**: 38% less quantization loss than GPTQ, 80%
  less than int6 rounding. The int5-size rerun reproduces §20 (1.5272 vs 1.5271).
- At 9.56MB the loss is 0.0079, roughly what int6 rounding loses at 12.86MB, so ~3.3MB could go to
  a bigger model instead.
- Quantization time on the 5070: 107-141 s (weights + H only, so after the 600 s cap is fine).

## Summary so far (reference checkpoint, PC)
1. Plain WaterSIC ties int6 at equal bytes: one shared c equalizes absolute output error, which
   starves the layers the loss cares about.
2. Fisher weights per matrix, then per row, fix the allocation.
3. Removing the per-column LMMSE shrink is the last big step.
4. Tried and dropped: per-row RMS normalization, sequential drift correction, Fisher exponents ≠ 1,
   GPTQ-style row scaling, flat columns, damping changes.

### 22. First 8xH100 run (RunPod community, approved cap $12.55)
- Committed the method as `516152a` on branch `watersic-fisher` (ponytail pass first:
  `_calibration_tokens` helper shared by the H and Fisher collectors).
- Job: the April PR #549 recipe unchanged (11L, TTT on, stride 64, seed 1337) with
  `WATERSIC_ENABLED=1` and the default 15,950,000-byte budget. Script uploaded with scp (md5
  `60279a1f…` = the committed file); nothing pushed to GitHub.
- Orchestration: retry community 8xH100 deploy every 60 s for ≤ 30 min; refuse any pod above
  $22/hr; 35-minute kill switch from creation; terminate right after the run.
- Attempt 1 at 15:56: `SUPPLY_CONSTRAINT` again. Retrying.
- All 30 attempts (15:56-16:26) returned `SUPPLY_CONSTRAINT`. **No pod, nothing spent**; balance
  still $24.58, no pods running.
- Every community request this session has failed (1xH100, 1xA100, 8xH100) while secure cloud
  deployed on the first try, which suggests an account- or API-level limit on community pods
  rather than a real shortage. The request's minimums (32 vCPU, 128GB RAM, 100GB disk) may also
  have narrowed the pool.
- Retry approved without the CPU/RAM minimums and with a 50GB disk; same $12.55 cap.
- Community retry stopped after 5 more failed attempts (no pod). User approved running: switched to
  the offered fallback, secure 8xH100 at $35.12/hr with the 35-minute cap (≤ $20.49).
- 16:37: user explicitly approved secure 8xH100 (≤ $20.49). First secure attempt also returned
  SUPPLY_CONSTRAINT; retrying every 60 s for ≤ 30 min.
- 16:38: **secure 8xH100 pod created** ($35.12/hr), one minute after approval. SSH came up at 16:45
  (~7 min image load); job started 16:45. Kill switch 17:13.
- The dataset download (81 files, one at a time) took ~7 min of 8xH100 time (≈ $4). For future runs
  the job now fetches the same files 16 at a time and only 64 train shards (training reads ~56).
  Tested on the PC: 882MB in 10 s.
- The user kept the 17:13 cap rather than extending to ~$24.58, so the TTT eval (~7 min) will
  probably be cut off; the sliding-window score should finish first.
- Training started ~16:52 (on-pod md5 `60279a1f…` = commit 516152a).

### 22 (results). 8xH100 run: training fine, WaterSIC artifact decoded to NaN
Secure 8xH100, 16:38-17:13 (kill switch), cost **$19.18** (balance $24.58 → $5.40).

| Stage | Result |
|---|---|
| Training | 6,937 steps, 84.3 ms/step, stopped at 585.1 s |
| Calibration (inside the budget) | 1.0 s; train + calibration 586.1 s |
| Post-EMA (before quantization) | **1.1377** (April: 1.1371) |
| WaterSIC rate control | 4 passes, 65.5 s, c = 1.848e-2, 4.26 bits/weight |
| Artifact | **15,942,291 bytes** (code 99,055) |
| Roundtrip / sliding / TTT | **NaN** (TTT cut off by the kill switch anyway) |

- **Cause:** row scales are stored as 1/√(Fisher weight) in fp16. Full-scale Fisher weights span far
  more decades than on the PC checkpoint (layer-0 mlp.proj mean 0.0036 vs a 0.17 minimum on the
  PC), so near-dead rows got 1/√s > 65,504 = **inf** in fp16. Those rows also round to all-zero
  codes, and 0 × inf = NaN.
- Reproduced in `test_watersic.py` (rows with Fisher 1e-14 decode non-finite). Fixed:
  - Fisher weights floored at 1e-6 of the geomean (1/√ ≤ 1000)
  - the quantizer raises on any non-finite fp16 step or row scale
  - `main` raises right after dequantization if any weight is non-finite (fail fast; this run spent
    ~8 min evaluating a NaN model)
- Orchestrator now copies `final_model.pt` back as soon as it's written, so a quantization failure
  can be redone on the PC instead of retraining. This run's checkpoint was lost when the pod was
  terminated.
- Verifying the fix doesn't change PC results: rerunning the GPTQ-int6-size comparison (was 1.5211).
- PC regression with the fix: **1.5211** at 13,002,184 B, identical BPB to before (bytes differ
  slightly because the code itself grew). The fix only matters for the extreme full-scale Fisher
  weights.
- Ponytail: dropped the quantizer-level finiteness check; the post-dequantization check in `main`
  covers it and the int6 path too.

### 23. 8xH100 rerun with the NaN fix
- User topped up to $29.08 and approved secure 8xH100 (≤ $20.49, 35-minute kill switch).
- Script = commit `674b3c3` (md5 `8a46c9b4…`); parallel download of 64 shards; checkpoint copied
  back as soon as it's written; same April recipe with `WATERSIC_ENABLED=1`, TTT on.
- 17:36-18:06: all 30 secure 8xH100 deploy attempts returned SUPPLY_CONSTRAINT. No pod, nothing
  spent (balance $29.08).
- User chose a patient retry: every 2 min for up to 3 h (90 attempts), same run and cap (≤ $20.49).
- 18:50: pod created on the first patient-retry attempt; download took seconds (67 files, parallel).
- **Degraded node:** training ran at **339.6 ms/step** vs 84.3 ms on the 16:38 pod. Same code path
  (FA3 present, torch 2.9.1, 208 CPUs, full NV18 NVLink). Every GPU reported throttle reasons
  `0x8C` (HW slowdown + power brake) at ~240 W of a 700 W limit. It would have reached ~1,700 of
  ~6,900 steps, so no comparable score.
- User chose to terminate at 19:04. Cost **$6.50** (balance $29.08 → $22.58).
- Guards added: the job aborts before training if any GPU reports HW slowdown or power brake
  (0x88 bits); the orchestrator aborts if step_avg > 150 ms at step 500. Both tested on the
  logged values.
- Confirmed against the README: "8xH100s (specifically the SXM variant)" with template y5cejece4j.
  Our request (NVIDIA H100 80GB HBM3 = SXM5, 8 GPUs, that template) already matches; both pods
  reported H100 80GB HBM3, 700 W limit, NV18 NVLink. The slow pod was a hardware fault.
- Patient retry restarted (every 2 min, ≤ 3 h, ≤ $20.49) with the degraded-node guards.

### 24. 8xH100 SXM run with Fisher-WaterSIC: **1.1180 BPB**
Secure pod 11:13:18; job started 11:16; healthy node (84.1 ms/step, guards passed); kill switch
11:48:18 after TTT finished. Cost **$21.29**, ~$0.80 over the $20.49 cap (the switch fired at
exactly 35 min, so most likely per-minute rounding or disk charges). Balance $22.58 → $1.29.

| | April (int6, PR #549 copy) | **Fisher-WaterSIC (674b3c3)** |
|---|---|---|
| Steps in 600 s | 7,158 | 6,955 |
| Post-EMA (before quantization) | 1.1371 | 1.1378 |
| Artifact (code + weights) | 15,879,074 B | **15,927,882 B** |
| Roundtrip | 1.1451 (+0.0080) | **1.1415 (+0.0037)** |
| **Sliding window, stride 64** | 1.1217 | **1.1180** |
| Legal score-first TTT | 1.1195 | **1.1180** |

- Quantization loss is 54% lower than April's int6; the final score is 0.0037 better.
- Calibration inside the budget: 1.0 s (train + calibration 586.1 s). Rate control: 3 passes,
  80.0 s, c = 1.834e-2, 4.26 bits/weight.
- TTT added nothing on top of WaterSIC (1.1180 → 1.1180), matching issue #140's note that TTT is
  neutral on well-quantized stacks.
- Context: the official SOTA in issue #140 was 1.1147 (#1019). A record claim also needs multiple
  seeds; this is one seed (1337).
- Files: `train_seed1337.log` (run log without per-chunk TTT lines). The trained checkpoint was
  copied back (`~/pg_checkpoints/watersic_seed1337_20261204.pt`, 106MB, not in git); the `.ptz`
  artifact was lost when the pod was terminated.

## 2026-12-04

### 25. Drop-in test against a real leaderboard GPTQ (PC, free)
Question: does Fisher-WaterSIC beat the GPTQ that top entries actually ship, not just my own GPTQ?
Target: upstream record `2026-03-29_Loader_FullGPTQ_XSA11_BigramHash2816` (1.1122 3-seed mean, Full
Hessian GPTQ int6 + lzma, no QAT, no TTT; same PR #549 model as ours).
- Trained it on the RTX 5070 with **its own script**, patched only to fall back to SDPA when FA3 is
  missing. Its README settings (BIGRAM 2816×112, XSA on all 11 layers, USE_GPTQ=1,
  GPTQ_RESERVE_MS=14000) plus the PC settings used for every PC run (TRAIN_BATCH_TOKENS=131072,
  WARMDOWN_ITERS=600, 600 s). 794 steps; its own GPTQ export (64 calibration batches, 5.6 s).
- Then loaded its `final_model.pt` into our script (`LOAD_MODEL`, strict load) and ran
  Fisher-WaterSIC with the byte budget set so our weight blob is no larger than theirs.
- Both scripts score with identical `eval_val`, tokenizer LUTs and validation loading (diffed); the
  model forward differs only in optional features that are off.

| | Weight blob | Roundtrip BPB | Quantization loss |
|---|---|---|---|
| Full precision (post-EMA) | | 1.5202 | |
| Upstream Full GPTQ int6 | 10,247,640 B | 1.5329 | 0.0127 |
| **Fisher-WaterSIC** | **10,245,692 B** | **1.5257** | **0.0055** |

- **57% less quantization loss than the shipped GPTQ, 0.0072 BPB better, with fewer weight bytes.**
  WaterSIC: calibration 3.3 s, rate control 3 passes / 83.4 s, c = 1.093e-2, 2.70 bits/weight.
- Whole artifact: 10,344,358 B (theirs) vs 10,345,062 B (ours); our script is 2,652 B longer
  (99,370 vs 96,718), so at an equal *total* we would give up ~700 B of weights.
- Caveats: 794 steps on one GPU, one seed. Their GPTQ loses 0.0127 here but only 0.0036 on 8×H100
  (their seed-1337 log: post-EMA 1.1317 → roundtrip 1.1353), so the absolute gap will shrink.
- **Open question:** our 8×H100 WaterSIC loss was 0.0037 (§24), about the same as their GPTQ's 0.0036
  at full scale. Different checkpoints (their loader/XSA-11/BigramHash 2816 vs our April stack), so
  not a head-to-head, but it means the PC advantage may not survive at full scale. The real test is
  their 8×H100 checkpoint quantized both ways (one paid run, ~$21). The relative cut (57%) is close to the 54% cut
  versus April's int6 on 8×H100, but that run did not include this GPTQ, so it is untested at scale.
- Hiccup: with EVAL_STRIDE=2048 (= seq len) their script skips the normal sliding eval and runs an
  extra stride-64 pass (>1 h on one 5070). Killed it after the roundtrip line; the "FAILED" in its
  log is that kill. Roundtrip is the metric for all PC comparisons.
- Repro: `pc_up1019.sh` flow (train with their script, then
  `LOAD_MODEL=.../final_model.pt WATERSIC_ENABLED=1 WATERSIC_TARGET_BYTES=<their blob + our code>`).
