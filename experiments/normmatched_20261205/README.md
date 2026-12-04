# Norm-matched Muon/AdamW blend — 2026-12-05

Result: [RESULT.md](RESULT.md) · Pre-outcome local protocol: [PROTOCOL.md](PROTOCOL.md) · External pre-outcome registration: [GitHub Issue #137](https://github.com/Unjuno/seed-guided-optimization/issues/137)

**Main result:** on the fixed Digits MLP/12 transformation pools, 50% Muon/AdamW hidden-proposal blending after80 updates improved sampled shifted CE over pure Muon even with identical constant hidden update Frobenius norm0.0825 per step. Preregistered pooled clean CE noninferiority (margin+.05 CE) also passed. **3/12 environment pools violated the clean margin**; new images/architectures and real GPU savings have not been tested. The study manipulates seed *inputs* but does not itself optimize/choose seeds.

## Intended reproducible environment

CPU Python3.13.5, torch2.10.0+cpu, numpy2.3.5, scipy1.17.0, scikit-learn1.8.0, MKLDNN true, OMP/MKL/OPENBLAS_NUM_THREADS=1. Four parallel CPU workers on AMD EPYC9V74; clocks uncontrolled; one torch thread per worker. batch100, four 8x8 transformed variants, 200 updates. No GPU, no zero-point, no quantization. Obtain pinned versions from the frozen `runs/freeze.json`.

## Recheck supplied archive **without new training**

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m unittest discover -s tests -v
python audit_independent.py
python replay_and_reinfer.py
```

`run_normmatch.py analyze` attempts exclusive writes and must be run in an empty `results/` directory after preserving archived outputs; the ZIP already includes frozen result files. To check the supplied ZIP *without overwriting*, run the last two auditor commands; `replay_and_reinfer.py` repeats only four models and two selected raw-image inference rows.

The full-evidence ZIP includes all 192 `.pt` states and raw integer CE/count rows. The small review ZIP excludes `.pt` but carries full training source, exact pre-outcome protocol, 38,400 update trace CSVs, all heldout rows, hashes and audit receipts. The small review ZIP **cannot** run the full original checkpoint audit because it intentionally omits weights.

## To run a **new** study in a clean copy

**Do not replace the original authoritative outcome**, register a new frozen protocol/seed keys first. In a clean folder with `code`, `tests`, `PROTOCOL.md` and `run_normmatch.py`, remove *all* prior `runs/` (only in a separate copy, never in the archived evidence), run:

```bash
python -m unittest discover -s tests -v
python run_normmatch.py freeze
for p in $(seq 0 11); do python run_normmatch.py train --pool "$p"; done
python run_normmatch.py seal
for p in $(seq 0 11); do python run_normmatch.py evaluate --pool "$p"; done
python run_normmatch.py analyze
python audit_independent.py
```

The runner's SHA256 freeze rejects source/protocol modifications; running in a new copy with changes creates a distinct scientific trial, not a duplicate of the fixed result. No heldout environments are constructed before `GLOBAL_SEAL.json`.
