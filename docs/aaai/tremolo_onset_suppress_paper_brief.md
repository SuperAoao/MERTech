# AAAI Paper Brief: Tremolo Onset Suppression

> **Audience:** Codex / LLM paper drafting. Treat this file as the **single source of truth** for the tremolo-onset-suppress component. Prefer claims marked `CLAIMABLE`; avoid claims marked `DO NOT CLAIM` unless new experiments are added.
>
> **Code refs:** `function/metrics_ipt.py` → `suppress_tremolo_onsets_same_pitch`, `onset_for_class_event_extraction`; config key `eval.tremolo_onset_suppress`.
>
> **Venue context:** AAAI submission; primary dataset Guzheng_Tech99 (MERTech-style IPT). Method name in paper: **Tremolo Same-Pitch Onset Suppression** (abbrev. **TSOS** or “tremolo onset suppress”).

---

## 0. One-sentence pitch

Tremolo (yaozhi) produces many repeated plucks on one sustained pitch; a shared onset detector therefore fires repeated rising edges that incorrectly split one long tremolo event into many short ones—we introduce an **evaluation-time, pitch-conditioned onset peak suppression** that merges those spurious onsets **only for tremolo event decoding**, without changing training or the network.

---

## 1. Motivation (for Intro / Method)

### Phenomenon
- Guzheng IPT classes include **tremolo** (`yaozhi`, class index 5) and **PN** (`dianyin`, class index 6).
- Frame-level tremolo F1 is often already high (~0.92–0.94), while **event-level** tremolo F1 is much lower and unstable (~0.2–0.5 across runs).
- Root cause (decoding, not representation): MERTech-style event extraction (`extract_notes`) starts a new event at every **onset rising edge**. During continuous tremolo on the **same string/pitch**, the onset head still produces multiple peaks → one musically continuous tremolo is fragmented → event F1 collapses (false splits / mismatched intervals).

### Design goals
1. Fix **tremolo event over-segmentation** without hurting other techniques.
2. Remain **model-agnostic** (works with MERTech baseline, FPT, etc.).
3. Remain **train-free** (no extra loss / head) so it is a fair, portable decoding prior.
4. Condition on **pitch continuity**: only suppress onsets that continue an active tremolo at the **same predicted pitch bin**.

### What it is / is not
| Is | Is not |
|----|--------|
| Eval / inference decoding post-process | A learned module |
| Applied only to **predicted** tremolo event extraction | Applied to GT / reference labels |
| Tremolo-class only | Global onset NMS for all classes |
| Uses onset + tremolo-frame + pitch heads already in MERTech | Requires PN head / FPT |

---

## 2. Method (write this into the paper Method section)

### 2.1 Placement in the pipeline

Standard MERTech IPT event path (per technique class \(c\)):

1. Model outputs: onset \(o_t\), technique frames \(f_{c,t}\), pitch \(p_{k,t}\).
2. Binarize / peak-detect onsets; run `extract_notes(onset, frame_c)` → intervals.
3. Evaluate with mir_eval-style note/event matching (onset tolerance typically 50 ms).

**TSOS inserts between (1) and (2), only when \(c =\) tremolo and only for estimates:**

```
onset_for_tremolo ← SuppressTremoloOnsetsSamePitch(onset, tremolo_frame, pitch)
events_tremolo    ← extract_notes(onset_for_tremolo, tremolo_frame)
```

Other classes use the original onset stream unchanged.

### 2.2 Algorithm (precise)

**Inputs**
- `onset_prob` — shared onset probabilities, shape `(T,)` or `(1,T)`
- `tremolo_prob` — tremolo channel of IPT frames, shape `(T,)`
- `pitch_prob` — pitch probabilities, shape `(P, T)` (MIDI-style bins)
- Thresholds: `onset_th`, `tremolo_th` (= frame threshold for tremolo), `pitch_th` (default **0.5**)

**Helpers**
- Rising-edge peaks: same logic as `extract_notes` onset_diff (binary onset > `onset_th`, peak where \(o_t - o_{t-1} = 1\)).
- `dominant_pitch_bin(t)`: \(\arg\max_k p_{k,t}\) if \(\max_k p_{k,t} > pitch\_th\), else undefined.

**State machine over peaks in time order**

Maintain `(in_event, event_pitch)`.

For each onset peak at frame \(t\):
1. **Event break check:** if any frame in `(last_peak, t)` has `tremolo_prob ≤ tremolo_th`, set `in_event ← false`, clear `event_pitch`.
2. If `tremolo_prob[t] ≤ tremolo_th`: skip (do not treat as tremolo continuation); continue.
3. Let `pitch_t ← dominant_pitch_bin(t)`.
4. **Suppress** iff `in_event` and both pitches defined and `pitch_t == event_pitch`:
   - set `onset_prob[t] ← 0` (remove this rising edge for subsequent `extract_notes`).
5. Else: start / refresh event: `in_event ← true`, `event_pitch ← pitch_t`.

**Output:** modified onset probability array (only suppressed peak frames zeroed).

### 2.3 Pseudocode (copy into paper / appendix)

```text
function SuppressTremoloOnsetsSamePitch(o, trem, pitch, τ_o, τ_tr, τ_p):
    ô ← copy(o)
    peaks ← RisingEdgePeaks(o > τ_o)
    in_event ← false; event_pitch ← ∅; last ← 0
    for t in peaks:
        if exists u ∈ (last, t) with trem[u] ≤ τ_tr:
            in_event ← false; event_pitch ← ∅
        if trem[t] ≤ τ_tr:
            last ← t+1; continue
        π ← DominantPitchBin(pitch[:, t], τ_p)   # or ∅
        if in_event and π ≠ ∅ and event_pitch ≠ ∅ and π = event_pitch:
            ô[t] ← 0                              # suppress spurious onset
        else:
            in_event ← true; event_pitch ← π
        last ← t+1
    return ô
```

### 2.4 Hyperparameters (report exactly)

| Symbol | Config key | Default | Role |
|--------|------------|---------|------|
| \(\tau_o\) | `eval.onset_threshold` | 0.5 | Onset binarization / peaks |
| \(\tau_{tr}\) | `eval.frame_threshold` (tremolo ch.) | 0.5 | Active tremolo region |
| \(\tau_p\) | `eval.tremolo_onset_suppress.pitch_threshold` | 0.5 | Valid dominant pitch |
| enable | `eval.tremolo_onset_suppress.enabled` | false/true | Ablation switch |

Config snippet:

```yaml
eval:
  tremolo_onset_suppress:
    enabled: true
    pitch_threshold: 0.5
```

### 2.5 Scope constraints (must state in paper)

- **Estimates only** (`for_estimates=True`); reference events are never modified.
- **Tremolo class only**; vibrato / plucks / UP / DP / glissando / PN unchanged.
- Requires pitch predictions; if missing, suppression is disabled with a warning.
- Does **not** alter frame-level metrics (operates on onset stream used for event segmentation).
- Orthogonal to FPT / PN head / onset bypass (orthogonal decoding prior).

---

## 3. Intended paper narrative

### Suggested Method subsection title
**“Pitch-Conditioned Tremolo Onset Suppression”**

### Suggested 1-paragraph Method text (editable)

> Rapid tremolo on the guzheng consists of dense repeated excitations of the same string. In the MERTech decoding pipeline, each rising edge of a shared onset detector opens a new event; consequently, a single continuous tremolo region is over-segmented into many short events, which severely hurts event-level F1 even when frame-level tremolo recognition is accurate. We therefore introduce a lightweight, training-free post-process applied only when decoding tremolo events: among onset peaks that fall inside an active tremolo activation, we suppress peaks whose dominant predicted pitch matches that of the currently open tremolo event, and we close the event whenever tremolo activation drops below threshold. Peaks at a different pitch, or outside tremolo activation, are kept. The procedure uses only the existing onset, tremolo-frame, and pitch heads and does not modify training or non-tremolo classes.

### Related-work hooks (optional)
- Contrast with generic onset NMS / peak picking: **class- and pitch-conditioned**, not global.
- Contrast with learned duration / CRFs: **zero training cost**, interpretable musical prior (same-string tremolo).
- Position as **technique-aware decoding** complementary to representation learning (FPT).

---

## 4. Experimental status & claim policy

### CLAIMABLE (with current implementation + existing runs)
- Clear **problem diagnosis**: high tremolo frame F1 vs low/unstable tremolo event F1.
- Method is **eval-only**, **tremolo-specific**, **pitch-conditioned**.
- Method is **compatible** with MERTech / FPT pipelines (enabled in multiple configs).
- Qualitative failure cases exist under `failure_inspection` focusing on classes `{tremolo=5, PN=6}`.

### DO NOT CLAIM (until dedicated ablations exist)
- “TSOS significantly improves overall IPT event F1 / SOTA” — **not established**; overall note F1 often dominated by plucks; tremolo event remains noisy.
- “TSOS alone explains gains of FPT / PN-head runs” — confound: those runs differ in architecture, ckpt metric, early stopping, etc.
- Large automatic gains on PN — **out of scope** (suppress does not target PN).
- Learned / end-to-end component — it is decoding.

### MUST-RUN for AAAI (minimum bar)
**Same checkpoint, test set, suppress ON vs OFF** (only flip `eval.tremolo_onset_suppress.enabled`):

Report at least:
- tremolo frame F1 (should be ≈ unchanged)
- tremolo event F1 (expected ↑ if method works)
- micro note / IPT event F1 (may be small Δ)
- counts: #predicted tremolo events before/after (expect ↓)

Recommended checkpoints for this ablation:
1. `runs/guzheng/2026-07-05_baseline/best_e_1665` (no FPT; clean MERTech control)
2. Best fair FPT run with suppress historically on (e.g. `L2_N2_H8` `best_e_1700`) — show ON/OFF both
3. Optional: `fpt_pn_head` `best_e_1605` (historically suppress off) — show adding TSOS at test time

---

## 5. Observed numbers (context only; refresh after ON/OFF ablation)

> These are **cross-run** observations, not a controlled ablation. Use only as motivation / appendix until Table A is filled.

| Run (test) | Suppress | Tremolo frame | Tremolo event | Note F1 |
|------------|----------|---------------|---------------|---------|
| baseline `best_e_1665` | OFF | 0.927 | 0.417 | 0.915 |
| fpt_pn_head `best_e_1605` | OFF/None | 0.935 | 0.286 | 0.910 |
| fpt_onset_bypass `best_e_1355` | ON | 0.932 | 0.526 | 0.908 |
| L2_N2_H8 `best_e_1700` | ON | 0.927 | 0.316 | 0.912 |

**Interpretation for writers:** frame stays high either way; event varies a lot across models → **need same-ckpt ON/OFF**, otherwise do not argue magnitude.

---

## 6. Figures & tables to add (priority ordered)

### Must-have (AAAI reviewers will look for these)

| ID | Type | Content | Why |
|----|------|---------|-----|
| **Fig.1** | Schematic (1-col or 2-col) | Timeline: tremolo activation + shared onset peaks; left = over-segmented events; right = after same-pitch suppress → one long event | Instantly communicates the idea |
| **Fig.2** | Qualitative case study | Real chunk from failure inspection: GT tremolo interval(s) vs pred events **before/after** TSOS (same model). Annotate suppressed peaks | Credibility beyond toy drawing |
| **Table A** | Ablation | Same ckpt × {TSOS off, TSOS on}: tremolo F/E, micro note, #tremolo events | The only rigorous evidence |
| **Table B** | Main results (system) | MERTech / +FPT / +… with **TSOS status column** explicit | Avoid confounding decoding with learning |

### Strongly recommended

| ID | Type | Content |
|----|------|---------|
| **Fig.3** | Per-class bar | Event F1 per technique, suppress OFF vs ON (same ckpt) |
| **Fig.4** | Error breakdown | Within tremolo GT regions: #onset peaks before/after; precision/recall of tremolo events |
| **Alg.1** | Pseudocode | Short version of §2.3 in the paper body or appendix |

### Optional / appendix

| ID | Type | Content |
|----|------|---------|
| Fig.S1 | Pitch-threshold sweep | \(\tau_p \in \{0.3,0.4,0.5,0.6\}\) on tremolo event F1 |
| Fig.S2 | Failure modes | Cases where pitch flips mid-tremolo → event wrongly split; or wrong pitch → missed suppress |
| Table S1 | Interaction | TSOS × {baseline, FPT} factorial (2×2) on one seed |

### Figure design notes (for Codex / illustrator)
- Prefer **piano-roll / binary activation strips** over dense spectrograms for clarity.
- Use a consistent legend: GT interval (green), pred event (blue), suppressed onset (red ×), kept onset (black ▲).
- One composition per figure; Fig.1 should not mix PN / FPT architecture diagrams.

---

## 7. Suggested paper outline slots

1. **Intro pain point:** “frame-strong / event-weak” tremolo.
2. **Method · Decoding:** TSOS subsection after backbone / FPT.
3. **Experiments · Ablations:** Table A first among decoding ablations.
4. **Analysis:** Fig.2 + Fig.3; mention TSOS does not target PN.
5. **Limitations:** depends on pitch quality; pitch errors can block suppression; does not fix tremolo/PN confusion at frame level; eval-only (could be made differentiable later—future work).

---

## 8. Limitations (honest; include in paper)

1. Not a learned contribution; gains may be small on **micro-averaged** scores if tremolo is rare.
2. Relies on pitch head; pitch errors → under-suppression or wrong merges.
3. Assumes tremolo continuity ≈ same pitch bin; pitch ornamentation / octave errors can break the state machine.
4. Does not address PN (dianyin) difficulty.
5. Without controlled ON/OFF ablation, cross-run comparisons are confounded.

---

## 9. Repro commands (for Experiments / appendix)

```bash
# Example: evaluate one checkpoint with suppress ON
# (wire the same flags your scripts/test.py already reads from config)
python scripts/test.py \
  --config configs/fpt_tremolo_onset_suppress.yaml \
  --checkpoint runs/guzheng/<run>/best_e_<N>

# Ablation OFF: identical config except
# eval.tremolo_onset_suppress.enabled: false
```

Implementation entry points:
- `function/metrics_ipt.py::suppress_tremolo_onsets_same_pitch`
- `function/metrics_ipt.py::onset_for_class_event_extraction`
- Config: `configs/fpt_tremolo_onset_suppress.yaml`

---

## 10. Codex drafting checklist

When generating LaTeX / paper text from this brief:

- [ ] Call it a **decoding / post-processing** method, not a network module
- [ ] State **tremolo-only** + **estimates-only** + **same-pitch** conditions
- [ ] Include **Alg.1** or equivalent
- [ ] Do not invent ON/OFF Δ% until Table A is filled from real runs
- [ ] Keep FPT / PN head claims **separate** from TSOS claims
- [ ] Cite MERTech event extraction (`extract_notes` rising-edge) as the fragmentation mechanism
- [ ] Suggest Fig.1 + Fig.2 + Table A as the minimal visual set for this contribution

---

## 11. Glossary

| Paper term | Code / data term |
|------------|------------------|
| Tremolo | `tremolo` / yaozhi / IPT index 5 |
| Pluck note / PN | `PN` / dianyin / IPT index 6 |
| Shared onset head | MERTech onset output |
| Event F1 | IPT event-level per-class / micro F1 via mir_eval-style matching |
| Frame F1 | Frame-level multi-label F1 on IPT channels |
| TSOS | `tremolo_onset_suppress` |

---

*Last updated for AAAI drafting. Refresh §5 and Table A after running controlled suppress ON/OFF tests.*
