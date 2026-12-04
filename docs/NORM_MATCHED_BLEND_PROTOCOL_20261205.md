# Prospective study: Does blended Muon/AdamW improvement persist when hidden update magnitude is matched?

Registered locally **before any new training or heldout evaluation**. Source SHA and H/T/D must be independently posted to GitHub before starting training. First complete valid execution is authoritative. No outcome-based exclusions, additional pools, seed/timestep/learning-rate changes or comparator substitutions. The 2026-11-08 B25/B50 positive study is prior evidence, not a confirmation cohort for this study.

## H: falsifiable alternatives

The last Digits study showed mixed Muon/AdamW proposals improved shifted CE while meeting pooled clean noninferiority, but mixed hidden update magnitudes differed from hard switching. H1 asks whether **half-blend directional composition** preserves the gain under **constant hidden Frobenius update norm**. Competing explanation: benefits were principally from the effective hidden update norm, so normalization may eliminate them. H2 checks clean noninferiority under the same magnitude control. H3/H4 independently repeat raw half-blend vs raw Muon as positive controls on new seeds, WITHOUT allowing H3/H4 to rescue H1/H2.

## T: fixed factorial, model/data/optimizer

- Digits MLP 8x8, hidden Linear(64,128), ReLU, head Linear(128,10). 800 canonical Digits train + 809 **reused historical test images** from prior SGO trials, no genuinely independent image dataset. Same fixed train/test labels only; no performance-driven selection.
- Exactly **12 new transformation pools ×4 independent initialization keys each ×4 policies** = 48 paired training blocks /192 final models, each 25 epochs of 8 minibatches (=200 true optimizer updates, batch100). Every policy in a block sees identical initial tensor, fit transform candidate indices and minibatch schedule. 4 uniformly sampled fit transforms per update from a pool of64.
- Fit transform integer keys `4200000+20000*pool+[0..63]`; heldout keys `4205000+20000*pool+[0..47]`, pools 0..11. Initialization `18900000000+7919*(4*pool+seed)`; schedule `25500000000+1201*pool`, seeds 0..3. No overlap with the previous blend experiment's environment and init keys.
- All four arms use **pure hidden Muon in updates1..80**, and head/bias AdamW throughout. After update80:
  - `Mraw`: original Muon proposal applied without normalization.
  - `B50raw`: mean of hidden Muon and AdamW **parameter update proposals**, unnormalized.
  - `Mmatch`: pure Muon proposal, scaled at every step to prescribed Frobenius magnitude **0.0825**.
  - `B50match`: 50/50 proposal update mean, scaled at every step to the **same absolute Frobenius magnitude 0.0825**.
- The norm 0.0825 is fixed using rounded magnitudes observed in the 2026-11-08 **training traces**, not chosen from the new study's heldout outcomes. Every matched applied hidden step after80 must differ from0.0825 by less than 2e-6, otherwise execution INVALID. The raw arms record their natural update magnitude.
- Both hidden optimizer shadow states receive the **same true gradient from the actual trajectory** on every step, without reset or non-realized branch training. Only the chosen actual hidden update is applied; output/bias always AdamW. AdamW hidden/head: lr=.005 wd=.001 betas(.9,.999), eps=1e-8, foreach=fused=False. Muon hidden 128x64 only: lr=.005 wd=.001 momentum=.95 nesterov=True NS5 eps=1e-7 adjust_lr_fn='match_rms_adamw'. No clipping/annealing/quantization. CPU, 1 thread per worker, float32 parameters and gradients, internal bfloat16 NS, float64 CE aggregation. Python3.13.5, torch2.10.0+cpu, numpy2.3.5, scipy1.17.0, sklearn1.8.0 (actual backend snapshot). CPU clock not pinned.
- **Global sealing barrier:** train only on 800 fit images and their 64 fit transform keys. Save every complete final model with BOTH optimizer states, all 38,400 update traces, sources/config SHA256 and split hashes; audit 192 tensor/file digests and all matched norm and model/schedule grids, then write one immutable GLOBAL_SEAL. **Only after successful global seal construct evaluation transformations.** Evaluate all192 models on 48 heldout transforms ×809 reused test images (9,216 integer counts/CE sums) +192 clean count/CE sums. No test-data leakage into policy or hyperparameters.

## D: four pre-fixed directional statistical decisions

**Independent unit = 12 transformation pools**, with four paired initialization trajectories and48 environments aggregated *inside* each pool. Form four paired pool-level effects:
- `matched_shift`: shifted CE(Mmatch) minus shifted CE(B50match); one-sided t11 H0≤0, H1>0; PASS only if Holm4-adjusted p<.05 AND point mean gain≥.01 CE.
- `matched_clean`: clean CE(B50match) minus clean CE(Mmatch); one-sided noninferiority H0≥+.05, H1<+.05; PASS only if Holm4 p<.05 AND point mean penalty<.05 CE.
- `raw_shift`: shifted CE(Mraw) minus shifted CE(B50raw); same gain and null as matched_shift.
- `raw_clean`: clean CE(B50raw) minus clean CE(Mraw); same noninferiority as matched_clean.

**All FOUR tests are ONE Holm4 family**, including noninferiority tests against +.05. The *primary mechanism test* asks whether both `matched_shift` AND `matched_clean` pass; the *raw positive-control conjunction* is reported separately. Failure of matching or any missing/nonfinite/zero-SE/hash/grid/heldout-sealing violation is **INVALID**, not biological/scientific FAIL. Report raw 12 pool differences, 12-pool t11 pointwise two-sided95% CI and unadjusted/adjusted p. No exploratory test rescues registered criteria. Per-pool clean margin violations and matched-vs-raw contrasts are **secondary** only.

## C: counter-explanations and limits

Norm control matches the **applied hidden update norm** exactly per update, but matched and raw trajectories diverge after step80. If `matched_shift` remains positive, raw hidden step norm alone cannot explain the within-constant-norm matched-arm difference; however optimizer state trajectories, update direction, effective higher-order step interactions, training stochasticity, output-layer behavior, loss distribution and spectral geometry may still jointly explain the result. A truly isolated direction-versus-size mediator or optimal state-space region is not identified. This does NOT directly test online training-environment seed selection or any initial-seed screening policy, nor GPU equal-wallclock, whole-dataset FashionMNIST or newly collected test images. Reused Digits images must not be advertised as independent new-image validation.

## U: statistical / physical uncertainty

The t11 pool-level SE is **conditional** on 800/809 fixed Digits images, the transformation generator, hardware and optimizer hyperparameters; 12 independently seeded environment pools are not 48 independent image collections. A combined standard uncertainty across new images/tasks/CPU backend (u_c) is not identifiable from this sample. Capture CPU model, clock uncontrolled, process/thread and versions; no performance timing statement unless separately measured under specified batch/clock/parallelism. Test source hash changed after freeze => invalid, never silently regenerate a favorable run. When optimizer norm is zero or nonfinite, abort and record incident; do not redefine epsilon after outcome.

## Variable table / dimensional check

| Symbol | 意味(日本語) | SI単位 | 定義 | 定義域/前提条件 | 型 |
|---|---|---|---|---|---|
| p | 独立変換環境群 | 1 | 0..11 | 整数 | 整数スカラー |
| i | 初期化識別子 | 1 | 0..3 | 整数 | 整数スカラー |
| t | 更新番号 | 1 | 1..200 | 整数 | 整数スカラー |
| W | 更新前の隠れ層重み | 1 | 128×64 | 有限、float32 | 行列 |
| D_M,D_A | Muon/AdamW実更新候補 | 1 | 候補weight−W | 128×64、有限 | 行列 |
| α | AdamW提案混合率 | 1 | 0または0.5 | [0,1] | 実数スカラー |
| D_α | 生の混合更新 | 1 | (1−α)D_M+α D_A | 128×64 | 行列 |
| τ | 規定更新ノルム | 1 | .0825 | 正、固定 | 実数スカラー |
| \widehat{D}_α | ノルム整合更新 | 1 | τD_α/||D_α||_F | 非ゼロD_α、後半120更新 | 行列 |
| S_q,C_q | 方式qの変換・clean評価CE | 1 | 固定809画像のCE平均 | 非負、有限 | 実数スカラー |
| Δ,G | 比較CE改善・clean悪化 | 1 | 基準S−対象S、対象C−基準C | 実数 | 実数スカラー |
| m | clean非劣性マージン | 1 | +.05 CE | 正、事前固定 | 実数スカラー |
| n | 独立環境群数 | 1 | 12 | 正整数 | 整数スカラー |
| SE | 12群の差の標準誤差 | 1 | 標本標準偏差/√12 | 非負、有限 | 実数スカラー |
| u_c | 別データ/装置の合成不確かさ | 1 | 当該試験では同定不能 | 未知 | 未推定値 |

Dimensional check: τ, D, and ||D||_F are dimensionless under this normalized-coordinate parameterization, so τD/||D|| has correct update units; CE, p, m and SE are dimensionless (SI1). CE +.01 is **not** 1 percentage point accuracy. The only t used is update count (SI1), not physical time in seconds.

**No X announcement, no paid GPU, no force-push, no latest-result-only positivity.**
