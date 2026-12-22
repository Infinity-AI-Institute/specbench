# Earlier single-turn results

Measured on 2026-11-05 and 2026-11-06 on one B300 with vLLM 0.33.0rc1.dev751. Each request is one agent turn with at
most 6k tokens of context, and prefix caching is off. That is lighter than real agent traffic, so use the main table to
choose a drafter for production and these to compare methods across model sizes.

**Correction:** the highest load was published as 128 users. The test client allowed at most 100 open connections, so
the server never saw more than 100 requests at once. The column is labelled 100 below. The client is fixed, and these
runs have not been repeated.

Every number is the mean of two server starts. Speedups are against no speculation at the same load. The rows, settings and
file hashes of each run are in `runs/`.

## Qwen3.8-27B

| Method | 1 user | 4 | 16 | 64 | 100 |
|---|---|---|---|---|---|
| None (tok/s) | 86 | 265 | 544 | 702 | 764 |
| DFlash2 k7 (z-lab) | 2.82x | 1.96x | 1.34x | 1.10x | 1.05x |
| DSpark k7 (RedHatAI) | 2.67x | 1.94x | 1.30x | 1.11x | 1.04x |
| Native MTP k5 | 2.51x | 1.84x | 1.28x | 1.15x | 1.10x |
| Native MTP k7 | 2.51x | 1.88x | 1.30x | 1.12x | 1.05x |
| Native MTP k3 | 2.25x | 1.70x | 1.30x | 1.08x | 1.03x |

DFlash2 is fastest for one user. From 64 users up, native MTP with 5 draft tokens is fastest.

## Qwen3.5 family

Speedup at 1 user / 100 users, using each method's best draft length:

| Method | 0.8B | 2B | 4B | 9B | 27B |
|---|---|---|---|---|---|
| None (tok/s) | 677 / 7,630 | 562 / 5,498 | 342 / 3,850 | 234 / 2,570 | 87 / 777 |
| Native MTP | 1.63x / 1.15x | 1.57x / 1.10x | 2.05x / 1.06x | 2.10x / 1.07x | 2.59x / 1.06x |
| DFlash | 0.99x / 0.78x | 1.50x / 0.91x | 2.15x / 1.01x | 2.25x / 0.97x | 2.72x / 1.03x |
| DFlash2 | - | 1.36x / 0.91x | 2.01x / 0.95x | - | - |
| DSpark | - | 1.46x / 0.91x | 1.07x / 0.76x | - | - |
| EAGLE-3 | - | - | 1.69x / 0.98x | 1.87x / 1.03x | 1.31x / 0.95x |

A dash means there was no public drafter that this vLLM build could load. DFlash leads for one user from 4B up. At 100
users, native MTP is the only method above 1.05x at every size.

One of the two 0.8B DFlash runs failed the check for state carried between requests; the other passed.
