# Figure captions (AAAI draft)

## Figure 1. Tremolo same-pitch onset suppression (schematic)

**File:** `fig1_tsos_schematic.pdf` / `.png`

During continuous tremolo (yaozhi), a shared onset detector fires repeated rising edges on the same pitch. (a) Without TSOS, each rising edge opens a new event and over-segments one tremolo into many short events. (b) TSOS suppresses continuation peaks that share the active tremolo pitch, yielding a single decoded event. Black triangles: kept peaks; red crosses: suppressed peaks.

## Figure 2. Illustrative decoding case study

**File:** `fig2_tsos_case_study.pdf` / `.png`

Illustrative example constructed to match the observed failure mode (high tremolo frame F1, fragmented event decoding), using the same suppression rule as in code (`suppress_tremolo_onsets_same_pitch`). (a) Dense shared onset peaks inside a tremolo region. (b) Strong frame-level tremolo activation vs. one GT event. (c) Without TSOS: six fragmented predicted events. (d) With TSOS: five same-pitch continuation peaks are suppressed (red ×) and a single predicted event remains.

> Replace with a real checkpoint dump (same model, suppress ON/OFF) when available for the camera-ready version.
