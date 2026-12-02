#!/usr/bin/env python3
"""Compare predicted vs GT MIDI exports and write an analysis JSON + Markdown report."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pretty_midi


def notes(pm: pretty_midi.PrettyMIDI):
    ns = []
    for inst in pm.instruments:
        for n in inst.notes:
            ns.append((n.start, n.end, n.pitch, n.velocity, n.end - n.start))
    ns.sort()
    return ns


def match(pred, gt, onset_tol: float = 0.05, pitch_tol: int = 0):
    used = set()
    matches = []
    fp = []
    for i, (ps, pe, pp, pv, pd) in enumerate(pred):
        best = None
        best_j = None
        for j, (gs, ge, gp, gv, gd) in enumerate(gt):
            if j in used:
                continue
            if abs(pp - gp) > pitch_tol:
                continue
            dt = abs(ps - gs)
            if dt <= onset_tol and (best is None or dt < best[0]):
                best = (dt, j)
                best_j = j
        if best is None:
            fp.append(i)
        else:
            used.add(best_j)
            gj = best_j
            matches.append(
                (
                    i,
                    gj,
                    best[0],
                    pred[i][4] - gt[gj][4],
                    pred[i][0] - gt[gj][0],
                    pred[i][1] - gt[gj][1],
                )
            )
    fn = [j for j in range(len(gt)) if j not in used]
    return matches, fp, fn


def main() -> None:
    root = Path(
        "runs/guzheng/2026-07-22_fpt_tremolo_test_select/midi_export_best_e_1050"
    )
    pred_dir, gt_dir = root / "pred", root / "gt"

    per_track = []
    all_onset_err = []
    all_dur_err = []
    all_off_err = []
    agg = dict(n_pred=0, n_gt=0, tp=0, fp=0, fn=0)
    onset_err_ms = []
    dur_err_ms = []

    for mid in sorted(pred_dir.glob("*_pred.mid")):
        tid = mid.stem.replace("_pred", "")
        gt_path = gt_dir / f"{tid}_gt.mid"
        p = notes(pretty_midi.PrettyMIDI(str(mid)))
        g = notes(pretty_midi.PrettyMIDI(str(gt_path)))
        matches, fp, fn = match(p, g, 0.05, 0)
        tp = len(matches)
        precision = tp / len(p) if p else 0.0
        recall = tp / len(g) if g else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        onset_errs = [m[2] for m in matches]
        dur_errs = [m[3] for m in matches]
        off_errs = [m[5] for m in matches]
        pred_durs = [n[4] for n in p]
        gt_durs = [n[4] for n in g]

        m2, _, _ = match(p, g, 0.05, 127)
        tp2 = len(m2)
        wrong_pitch = sum(1 for i, j, *_ in m2 if abs(p[i][2] - g[j][2]) > 0)
        pr2 = tp2 / len(p) if p else 0.0
        rc2 = tp2 / len(g) if g else 0.0
        onset_only_f1 = 2 * pr2 * rc2 / (pr2 + rc2) if pr2 + rc2 else 0.0

        track = {
            "track_id": tid,
            "n_pred": len(p),
            "n_gt": len(g),
            "tp": tp,
            "fp": len(fp),
            "fn": len(fn),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "onset_mae_ms": round(float(np.mean(onset_errs) * 1000), 2)
            if onset_errs
            else None,
            "onset_med_ms": round(float(np.median(onset_errs) * 1000), 2)
            if onset_errs
            else None,
            "dur_mae_ms": round(float(np.mean(np.abs(dur_errs)) * 1000), 2)
            if dur_errs
            else None,
            "dur_bias_ms": round(float(np.mean(dur_errs) * 1000), 2)
            if dur_errs
            else None,
            "offset_mae_ms": round(float(np.mean(np.abs(off_errs)) * 1000), 2)
            if off_errs
            else None,
            "pred_dur_mean_s": round(float(np.mean(pred_durs)), 4) if pred_durs else 0,
            "gt_dur_mean_s": round(float(np.mean(gt_durs)), 4) if gt_durs else 0,
            "note_count_delta": len(p) - len(g),
            "note_count_ratio": round(len(p) / len(g), 4) if g else None,
            "onset_only_f1": round(onset_only_f1, 4),
            "onset_matched_wrong_pitch_rate": round(wrong_pitch / tp2, 4)
            if tp2
            else None,
            "pred_span_s": round(
                float(max(n[1] for n in p) - min(n[0] for n in p)), 2
            )
            if p
            else 0,
            "gt_span_s": round(
                float(max(n[1] for n in g) - min(n[0] for n in g)), 2
            )
            if g
            else 0,
        }
        per_track.append(track)
        agg["n_pred"] += len(p)
        agg["n_gt"] += len(g)
        agg["tp"] += tp
        agg["fp"] += len(fp)
        agg["fn"] += len(fn)
        all_onset_err.extend(onset_errs)
        all_dur_err.extend(dur_errs)
        all_off_err.extend(off_errs)
        onset_err_ms.extend([e * 1000 for e in onset_errs])
        dur_err_ms.extend([e * 1000 for e in dur_errs])
        print(
            f"{tid} F1={f1:.3f} P={precision:.3f} R={recall:.3f} "
            f"n={len(p)}/{len(g)} onset_mae={track['onset_mae_ms']}ms"
        )

    P = agg["tp"] / (agg["tp"] + agg["fp"]) if agg["tp"] + agg["fp"] else 0.0
    R = agg["tp"] / (agg["tp"] + agg["fn"]) if agg["tp"] + agg["fn"] else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0

    bins = list(range(0, 55, 5))
    onset_hist = []
    for i in range(len(bins) - 1):
        c = sum(1 for x in onset_err_ms if bins[i] <= x < bins[i + 1])
        onset_hist.append({"bin": f"{bins[i]}-{bins[i + 1]}", "count": c})

    dbins = [-800, -400, -200, -100, -50, 0, 50, 100, 200, 400, 800]
    dur_hist = []
    for i in range(len(dbins) - 1):
        c = sum(1 for x in dur_err_ms if dbins[i] <= x < dbins[i + 1])
        dur_hist.append({"bin": f"{dbins[i]}~{dbins[i + 1]}", "count": c})

    out = {
        "protocol": {
            "match": "greedy exact pitch + onset within 50ms (same as eval onset_tolerance)",
            "source": str(root.resolve()),
            "checkpoint": "best_e_1050",
            "note": (
                "MIDI export uses pitch+onset only; IPT not encoded. "
                "GT MIDI decoded from labels the same way."
            ),
        },
        "micro": {
            "n_pred": agg["n_pred"],
            "n_gt": agg["n_gt"],
            "tp": agg["tp"],
            "fp": agg["fp"],
            "fn": agg["fn"],
            "precision": round(P, 4),
            "recall": round(R, 4),
            "f1": round(F, 4),
            "onset_err_mae_ms": round(float(np.mean(all_onset_err) * 1000), 2),
            "onset_err_median_ms": round(float(np.median(all_onset_err) * 1000), 2),
            "onset_err_p90_ms": round(float(np.percentile(all_onset_err, 90) * 1000), 2),
            "duration_err_mae_ms": round(float(np.mean(np.abs(all_dur_err)) * 1000), 2),
            "duration_err_bias_ms": round(float(np.mean(all_dur_err) * 1000), 2),
            "offset_err_mae_ms": round(float(np.mean(np.abs(all_off_err)) * 1000), 2),
            "macro_f1": round(float(np.mean([t["f1"] for t in per_track])), 4),
            "macro_precision": round(
                float(np.mean([t["precision"] for t in per_track])), 4
            ),
            "macro_recall": round(float(np.mean([t["recall"] for t in per_track])), 4),
            "mean_note_count_ratio": round(
                float(np.mean([t["note_count_ratio"] for t in per_track])), 4
            ),
        },
        "onset_err_hist_ms": onset_hist,
        "duration_err_hist_ms": dur_hist,
        "per_track": per_track,
    }

    json_path = root / "midi_gap_analysis.json"
    json_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    m = out["micro"]
    lines = [
        "# Pred vs GT MIDI Gap Analysis",
        "",
        f"- **Source**: `{out['protocol']['source']}`",
        f"- **Checkpoint**: `{out['protocol']['checkpoint']}`",
        f"- **Match rule**: {out['protocol']['match']}",
        f"- **Note**: {out['protocol']['note']}",
        "",
        "## Summary (micro-averaged over all notes)",
        "",
        f"| Metric | Value |",
        f"|---|---|",
        f"| Notes (pred / gt) | {m['n_pred']} / {m['n_gt']} |",
        f"| TP / FP / FN | {m['tp']} / {m['fp']} / {m['fn']} |",
        f"| Precision | {m['precision']:.1%} |",
        f"| Recall | {m['recall']:.1%} |",
        f"| F1 | {m['f1']:.1%} |",
        f"| Macro F1 (per-track mean) | {m['macro_f1']:.1%} |",
        f"| Mean note-count ratio (pred/gt) | {m['mean_note_count_ratio']:.3f} |",
        f"| Onset error MAE / median / p90 | {m['onset_err_mae_ms']} / {m['onset_err_median_ms']} / {m['onset_err_p90_ms']} ms |",
        f"| Duration error MAE / bias | {m['duration_err_mae_ms']} / {m['duration_err_bias_ms']} ms |",
        f"| Offset error MAE | {m['offset_err_mae_ms']} ms |",
        "",
        "## Per-track",
        "",
        "| Track | F1 | P | R | n_pred | n_gt | Δnotes | onset MAE (ms) | dur MAE (ms) | dur bias (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in sorted(per_track, key=lambda x: x["f1"]):
        lines.append(
            f"| {t['track_id']} | {t['f1']:.3f} | {t['precision']:.3f} | {t['recall']:.3f} | "
            f"{t['n_pred']} | {t['n_gt']} | {t['note_count_delta']:+d} | "
            f"{t['onset_mae_ms']} | {t['dur_mae_ms']} | {t['dur_bias_ms']} |"
        )

    worst = min(per_track, key=lambda x: x["f1"])
    best = max(per_track, key=lambda x: x["f1"])
    under = [t for t in per_track if t["note_count_ratio"] < 0.9]
    over = [t for t in per_track if t["note_count_ratio"] > 1.1]

    lines += [
        "",
        "## Findings",
        "",
        f"1. **Overall note-event F1 = {m['f1']:.1%}** (P={m['precision']:.1%}, R={m['recall']:.1%}) "
        f"under exact-pitch + 50 ms onset matching.",
        f"2. Matched onsets are tight: **median onset error {m['onset_err_median_ms']} ms**, "
        f"p90 {m['onset_err_p90_ms']} ms (within the 50 ms tolerance window).",
        f"3. Duration is the larger residual: MAE **{m['duration_err_mae_ms']} ms**, "
        f"bias **{m['duration_err_bias_ms']} ms** "
        f"({'pred shorter than GT' if m['duration_err_bias_ms'] < 0 else 'pred longer than GT'}).",
        f"4. Best track: **{best['track_id']}** (F1={best['f1']:.3f}); "
        f"worst: **{worst['track_id']}** (F1={worst['f1']:.3f}, "
        f"n_pred/n_gt={worst['n_pred']}/{worst['n_gt']}).",
    ]
    if under:
        ids = ", ".join(t["track_id"] for t in under)
        lines.append(
            f"5. Under-detection (pred/gt < 0.9): {ids}."
        )
    if over:
        ids = ", ".join(t["track_id"] for t in over)
        lines.append(
            f"6. Over-detection (pred/gt > 1.1): {ids}."
        )
    lines += [
        "",
        "## Caveat",
        "",
        "This measures **pitch+onset MIDI note agreement**, not IPT technique agreement. "
        "The exported MIDI does not encode predicted IPT classes.",
        "",
    ]

    md_path = root / "MIDI_GAP_ANALYSIS.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"MICRO F1={F:.4f} P={P:.4f} R={R:.4f}")
    print(f"wrote {json_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
