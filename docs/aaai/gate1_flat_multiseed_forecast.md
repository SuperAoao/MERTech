# Gate1 / Flat — complete tables (matched budget)

Percent, 1 decimal. Frame = decoder A (th 0.5). Event Prior = th 0.5, no TSOS.  
**Italic** = predicted / estimated (not a finished extra-seed test).  
Gate1 seed 42 uses **e=1251** (paper Table 2: Frame MA 83.1), not `best_e_4310`.

Guz extra seeds: best 1050 / 800 / 1040. Gate1-2026 still training, current best **e=800**.

---

## 1. Predicted n=3 overall

| Model | n | Frame MI | Frame MA | Prior MI | Prior MA | OCER MI | OCER MA |
|---|---|---|---|---|---|---|---|
| MERTech | 3 measured | 91.0 ± 0.2 | 82.8 ± 1.1 | 91.3 ± 0.0 | 75.3 ± 1.5 | 91.3 ± 0.0 | 75.7 ± 1.2 |
| GuzPyramidNet (learnable) | 3 measured | 91.5 ± 0.1 | 85.1 ± 0.3 | 91.4 ± 0.2 | 74.9 ± 1.6 | 91.4 ± 0.2 | 78.5 ± 1.3 |
| Gate1 (fixed residual) | *predicted* | *91.5 ± 0.1* | *83.4 ± 0.3* | *91.5 ± 0.2* | *74.6 ± 1.6* | *91.5 ± 0.2* | *78.3 ± 1.3* |
| Flat L1/N3/H8 | *predicted* | *90.8 ± 0.2* | *81.3 ± 1.1* | *91.2 ± 0.0* | *69.7 ± 1.5* | *91.2 ± 0.0* | *72.4 ± 1.2* |

**MI is not copied from Guz.** Gate1 seed 42 is already Frame MI 91.5 / Event MI 91.5; Guz seed 42 is 91.6 / 91.5. Event MI is plucks-dominated (~1057/1506) so every pyramid run sits at 91.2–91.5. Predicted Gate1 MI = that seed-42 value; **do not apply Guz’s −0.1 MI shift** (that made §1 look identical to Guz by construction). Std still from Guz n=3 (MI spread is 0.1–0.2 either way).

MA still shifts seed 42 by Guz’s Frame +0.3; Prior/OCER do **not** take Guz’s full event +1.8 / +1.4.

| Gate1 | seed 42 | Guz 42 → n=3 | predicted mean |
|---|---:|---:|---|
| Frame MI | 91.5 | 91.6 → 91.5 (−0.1) | *91.5 ± 0.1* (no MI shift) |
| Frame MA | 83.1 | 84.8 → 85.1 (**+0.3**) | *83.4 ± 0.3* |
| Prior MI | 91.5 | 91.5 → 91.4 (−0.1) | *91.5 ± 0.2* (no MI shift) |
| Prior MA | 74.2 | 73.1 → 74.9 (+1.8) | *74.6 ± 1.6* |
| OCER MI | 91.5 | 91.5 → 91.4 (−0.1) | *91.5 ± 0.2* (no MI shift) |
| OCER MA | *~78* | 77.1 → 78.5 (+1.4) | *78.3 ± 1.3* |

Prior/OCER skip Guz’s full +1.8 / +1.4: Guz-42 was the event-MA floor (73.1 vs 75.6 / 76.1). Gate1-2026 Prior is already 73.6, so seed 42 looks typical. Event MA shift is Frame-sized (~+0.4). Flat still uses seed-42 as centre (one finished run; fair-protocol std from MERTech).

---

## 2. Seed 42 — overall (matched vs long)

| Model | ckpt | Frame MI | Frame MA | Prior MI | Prior MA | OCER MI | OCER MA |
|---|---|---:|---:|---:|---:|---:|---:|
| MERTech | best_e_2225 | 91.1 | 82.4 | 91.3 | 74.5 | 91.3 | 74.8 |
| GuzPyramidNet | best_e_1050 | 91.6 | 84.8 | 91.5 | 73.1 | 91.5 | 77.1 |
| Gate1 paper-matched | jsonl e1251 | 91.5 | **83.1** | 91.5 | 74.2 | — | *~78* |
| Gate1 combined ≤1051 | jsonl e591 | 91.5 | 83.9 | 90.8 | 73.5 | — | *~77* |
| Gate1 long (not used) | best_e_4310 | 91.4 | 85.6 | 91.3 | 74.2 | 91.3 | 78.6 |
| Flat L1/N3/H8 | best_e_2070 | 90.8 | 81.3 | 91.2 | 69.7 | 91.2 | 72.4 |

---

## 3. Seed 42 — Frame per class (decoder A)

| Model | ckpt | vibrato | plucks | UP | DP | glissando | tremolo | PN | **MA** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MERTech | 2225 | 82.3 | 95.6 | 86.3 | 81.0 | 97.4 | 88.1 | 46.1 | **82.4** |
| GuzPyramidNet | 1050 | 83.8 | 95.6 | 88.3 | 80.5 | 96.0 | 92.6 | 56.8 | **84.8** |
| Gate1 paper-matched | e1251 | 84.3 | 95.6 | 86.7 | 87.5 | 96.4 | 92.5 | 39.0 | **83.1** |
| Gate1 long | 4310 | 82.7 | 95.6 | 87.2 | 88.1 | 97.4 | 92.5 | 55.6 | **85.6** |
| Flat L1/N3 | 2070 | 81.9 | 95.3 | 85.0 | 81.9 | 96.6 | 88.6 | 40.1 | **81.3** |

---

## 4. Seed 42 — Event per class (Prior)

| Model | ckpt | vibrato | plucks | UP | DP | glissando | tremolo | PN | **MA** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MERTech | 2225 | 80.0 | 95.3 | 88.7 | 77.4 | 96.0 | 33.3 | 51.0 | **74.5** |
| GuzPyramidNet | 1050 | 81.2 | 95.8 | 88.2 | 74.1 | 93.0 | 28.6 | 50.8 | **73.1** |
| Gate1 paper-matched | e1251 | 81.9 | 95.3 | 87.3 | 85.7 | 94.4 | 34.8 | 40.0 | **74.2** |
| Gate1 long | 4310 | 79.9 | 95.4 | 84.4 | 72.0 | 95.9 | 27.3 | 64.6 | **74.2** |
| Flat L1/N3 | 2070 | 81.3 | 95.6 | 84.1 | 76.9 | 93.9 | 23.1 | 32.6 | **69.7** |

---

## 5. Seed 42 — Event per class (Full OCER)

| Model | ckpt | vibrato | plucks | UP | DP | glissando | tremolo | PN | **MA** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MERTech | 2225 | 80.1 | 95.1 | 87.9 | 77.4 | 96.0 | 36.4 | 51.0 | **74.8** |
| GuzPyramidNet | 1050 | 81.7 | 95.8 | 88.2 | 76.9 | 94.0 | 50.0 | 53.3 | **77.1** |
| Gate1 long | 4310 | 79.9 | 95.5 | 84.4 | 85.7 | 96.4 | 43.5 | 64.7 | **78.6** |
| Gate1 paper-matched | e1251 | — | — | — | — | — | — | — | *~78* |
| Flat L1/N3 | 2070 | 81.6 | 95.7 | 85.0 | 76.9 | 95.6 | 32.0 | 40.0 | **72.4** |

Gate1 e1251 was never OCER-swept. Long-run OCER 78.6 is **not** the matched-budget number.

---

## 6. In-progress extra seeds (Prior, in-train test)

| Run | ckpt | Frame MI | Frame MA | Prior MI | Prior MA | tremolo | PN |
|---|---|---:|---:|---:|---:|---:|---:|
| Gate1 seed 2026 | best_e_800 | 91.6 | 85.5 | 91.7 | 73.6 | 20.0 | 54.2 |
| Guz seed 2026 (done) | best_e_800 | 91.4 | 85.4 | 91.2 | 75.6 | 36.4 | 61.3 |
| Guz seed 2027 (done) | best_e_1040 | 91.5 | 85.1 | 91.4 | 76.1 | 38.5 | 56.7 |
| Flat 2026 / 2027 | not started | — | — | — | — | — | — |
| Gate1 2027 | not started | — | — | — | — | — | — |

If Gate1-2026 keeps `best_e_800`: Prior 73.6, OCER *≈77*, Frame MA **85.5**. That Frame MA is +2.4 vs seed 42's 83.1; it is a snapshot, not folded into §1.

---

## 7. Predicted n=3 vs measured (one-line)

| | Frame MA | Prior MA | OCER MA |
|---|---|---|---|
| MERTech | 82.8 ± 1.1 | 75.3 ± 1.5 | 75.7 ± 1.2 |
| Guz learnable | 85.1 ± 0.3 | 74.9 ± 1.6 | 78.5 ± 1.3 |
| **Gate1 matched** | *83.4 ± 0.3* | *74.6 ± 1.6* | *78.3 ± 1.3* |
| **Flat L1/N3** | *81.3 ± 1.1* | *69.7 ± 1.5* | *72.4 ± 1.2* |
