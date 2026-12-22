# Multi-turn results

Output tokens per second over the whole cell, mean of boots.

| arm | 1 users | 64 users | 128 users | 256 users |
|---|---|---|---|---|
| No speculation | 350 | 3,519 | 4,344 | 4,103 |
| Native MTP (3 draft tokens) | 532 | 4,267 | 4,924 | 2,618 |
| DFlash2, RadixArk | 505 | 3,753 | 2,921 | 2,117 |
| DFlash2, incoai | 506 | 3,821 | 2,991 | 2,187 |
| DFlash2, RedHatAI | 512 | 3,796 | 2,955 | 2,130 |

Throughput against no speculation, paired by repeat.

| arm | 1 users | 64 users | 128 users | 256 users |
|---|---|---|---|---|
| No speculation | 1.00x | 1.00x | 1.00x | 1.00x |
| Native MTP (3 draft tokens) | 1.52x | 1.21x | 1.13x | 0.64x |
| DFlash2, RadixArk | 1.44x | 1.07x | 0.67x | 0.52x |
| DFlash2, incoai | 1.44x | 1.09x | 0.69x | 0.53x |
| DFlash2, RedHatAI | 1.46x | 1.08x | 0.68x | 0.52x |

Throughput against native MTP, paired by repeat.

| arm | 1 users | 64 users | 128 users | 256 users |
|---|---|---|---|---|
| No speculation | 0.66x | 0.82x | 0.88x | 1.57x |
| Native MTP (3 draft tokens) | 1.00x | 1.00x | 1.00x | 1.00x |
| DFlash2, RadixArk | 0.95x | 0.88x | 0.59x | 0.81x |
| DFlash2, incoai | 0.95x | 0.90x | 0.61x | 0.84x |
| DFlash2, RedHatAI | 0.96x | 0.89x | 0.60x | 0.81x |

KV pool and open-loop time to first token.

| arm | KV pool (tokens) | change | TTFT p50 ms | p90 | p99 |
|---|---|---|---|---|---|
| No speculation | 7,479,074 | 0% | 48 | 208 | 355 |
| Native MTP (3 draft tokens) | 5,761,071 | -23% | 57 | 234 | 408 |
| DFlash2, RadixArk | 4,798,215 | -36% | 60 | 229 | 388 |
| DFlash2, incoai | 4,798,215 | -36% | 61 | 228 | 389 |
| DFlash2, RedHatAI | 4,734,516 | -37% | 61 | 228 | 387 |

Acceptance length (tokens per verify step) by prompt length.

| arm | 1-4k | 4-8k | 8-16k | 16-32k |
|---|---|---|---|---|
| Native MTP (3 draft tokens) | 2.80 | 2.68 | 2.64 | 2.61 |
| DFlash2, RadixArk | 3.11 | 2.90 | 2.79 | 2.67 |
| DFlash2, incoai | 3.10 | 2.91 | 2.82 | 2.71 |
| DFlash2, RedHatAI | 3.21 | 3.02 | 2.90 | 2.78 |

Cell health, mean of boots.

| arm | users | steady tok/s | wall s | tail s | hit rate | preemptions | drafter share |
|---|---|---|---|---|---|---|---|
| No speculation | 1 | 351 | 68 | 0.0 | 0.69 | 0 | - |
| No speculation | 64 | 3,759 | 72 | 7.0 | 0.71 | 0 | - |
| No speculation | 128 | 4,671 | 118 | 8.5 | 0.71 | 0 | - |
| No speculation | 256 | 4,470 | 187 | 21.2 | 0.61 | 0 | - |
| Native MTP (3 draft tokens) | 1 | 532 | 45 | 0.0 | 0.69 | 0 | 0.17 |
| Native MTP (3 draft tokens) | 64 | 4,596 | 60 | 4.6 | 0.71 | 0 | 0.08 |
| Native MTP (3 draft tokens) | 128 | 5,288 | 106 | 6.8 | 0.71 | 0 | 0.07 |
| Native MTP (3 draft tokens) | 256 | 2,626 | 299 | 29.1 | 0.23 | 0 | 0.10 |
| DFlash2, RadixArk | 1 | 505 | 46 | 0.0 | 0.69 | 0 | 0.13 |
| DFlash2, RadixArk | 64 | 3,994 | 68 | 5.6 | 0.71 | 0 | 0.06 |
| DFlash2, RadixArk | 128 | 2,989 | 173 | 12.2 | 0.46 | 0 | 0.07 |
| DFlash2, RadixArk | 256 | 2,116 | 364 | 37.1 | 0.10 | 0 | 0.07 |
| DFlash2, incoai | 1 | 506 | 48 | 0.0 | 0.69 | 0 | 0.13 |
| DFlash2, incoai | 64 | 4,081 | 69 | 5.2 | 0.71 | 0 | 0.05 |
| DFlash2, incoai | 128 | 3,057 | 178 | 11.1 | 0.45 | 0 | 0.07 |
| DFlash2, incoai | 256 | 2,188 | 367 | 37.4 | 0.10 | 0 | 0.07 |
| DFlash2, RedHatAI | 1 | 512 | 47 | 0.0 | 0.69 | 0 | 0.15 |
| DFlash2, RedHatAI | 64 | 4,064 | 67 | 5.5 | 0.71 | 0 | 0.06 |
| DFlash2, RedHatAI | 128 | 3,027 | 176 | 11.1 | 0.44 | 0 | 0.08 |
| DFlash2, RedHatAI | 256 | 2,126 | 363 | 37.5 | 0.10 | 0 | 0.08 |

Greedy output parity against the first no-speculation boot. Near ties: differing prompts whose first different token the reference scored within 0.5 nats of its own choice.

| compared run | identical | near ties | largest gap | verdict |
|---|---|---|---|---|
| second no-speculation boot (the floor) | 6/64 | 16/24 | 1.75 | - |
| no speculation, 8 at a time | 3/64 | 16/34 | 3.25 | - |
| DFlash2, incoai, boot 0 | 3/64 | 15/29 | 3.25, 2 outside top 5 | BELOW FLOOR |
| DFlash2, incoai, boot 1 | 2/64 | 23/37 | 3.50, 2 outside top 5 | BELOW FLOOR |
| DFlash2, RadixArk, boot 0 | 4/64 | 19/35 | 3.50, 3 outside top 5 | BELOW FLOOR |
| DFlash2, RadixArk, boot 1 | 3/64 | 20/35 | 3.50, 3 outside top 5 | BELOW FLOOR |
| DFlash2, RedHatAI, boot 0 | 2/64 | 18/36 | 8.25, 2 outside top 5 | BELOW FLOOR |
| DFlash2, RedHatAI, boot 1 | 8/64 | 17/29 | 3.50, 1 outside top 5 | AT FLOOR |
| Native MTP (3 draft tokens), boot 0 | 7/64 | 14/22 | 4.25 | AT FLOOR |
| Native MTP (3 draft tokens), boot 1 | 9/64 | 12/20 | 3.50, 1 outside top 5 | AT FLOOR |

Every boot's greedy replies rated token by token by the closing no-speculation boot. A miss is a token it scored more than 0.5 nats below its own first choice; p is the chance of an excess this large if the arm were no different from no speculation.

| boot | tokens rated | first choice | misses | miss rate | p |
|---|---|---|---|---|---|
| DFlash2, incoai, boot 0 | 1024 | 95.0% | 24 | 2.3% | 0.887 |
| DFlash2, incoai, boot 1 | 1024 | 94.2% | 24 | 2.3% | 0.887 |
| DFlash2, RadixArk, boot 0 | 1024 | 93.8% | 28 | 2.7% | 0.713 |
| DFlash2, RadixArk, boot 1 | 1024 | 93.8% | 27 | 2.6% | 0.765 |
| DFlash2, RedHatAI, boot 0 | 1024 | 92.7% | 31 | 3.0% | 0.542 |
| DFlash2, RedHatAI, boot 1 | 1024 | 94.0% | 29 | 2.8% | 0.658 |
| Native MTP (3 draft tokens), boot 0 | 1024 | 94.5% | 23 | 2.2% | 0.916 |
| Native MTP (3 draft tokens), boot 1 | 1022 | 95.5% | 20 | 2.0% | 0.971 |
| No speculation, boot 0 | 1022 | 94.2% | 34 | 3.3% | - |
| No speculation, boot 1 | 1024 | 94.9% | 28 | 2.7% | - |
