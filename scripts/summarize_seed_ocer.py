#!/usr/bin/env python3
"""Collect 3-seed OCER results, write markdown + email body."""
from __future__ import annotations

import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_MD = ROOT / "docs" / "aaai" / "seed_ocer_multiseed.md"
OUT_JSON = ROOT / "runs" / "guzheng" / "_seed_ocer_summary.json"
EMAIL_BODY = ROOT / "runs" / "guzheng" / "_seed_ocer_email.txt"
DONE_FLAG = ROOT / "runs" / "guzheng" / "_seed_ocer_DONE"

SEEDS = (42, 2026, 2027)
MODELS = ("MERTech", "GuzPyramidNet")
CORE = (
    ("frame_ma", "Frame macro-F1"),
    ("prior_event_ma", "Prior event macro-F1"),
    ("ocer_event_ma", "Full OCER event macro-F1"),
    ("ocer_tremolo", "Full OCER tremolo event-F1"),
)
# Patience-200 early stop; event decoder undertrained. Do not fold into mean±std.
UNDERTRAINED_MERTECH_2027_CKPT = "best_e_200"


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def from_eval_json(path: Path) -> dict:
    p = _load(path)
    d = p["decoders"]
    return {
        "model": p["model_name"],
        "seed": int(p["seed"]),
        "calib_split": p["calib_split"],
        "run_dir": p.get("run_dir"),
        "checkpoint": p.get("checkpoint"),
        "source": str(path),
        "frame_ma": d["prior"]["frame_ma"],
        "prior_event_ma": d["prior"]["event_ma"],
        "prior_event_mi": d["prior"]["event_mi"],
        "ocer_event_ma": d["full_ocer"]["event_ma"],
        "ocer_event_mi": d["full_ocer"]["event_mi"],
        "ocer_tremolo": d["full_ocer"]["tremolo_event_f1"],
        "decoders": d,
    }


def from_legacy_counts(path: Path, model: str, seed: int, calib_split: str) -> dict:
    """Seed-42 GuzPyramidNet (test-sweep OCER) already computed."""
    blob = _load(path)[model]
    prior = blob["prior"]
    full = blob["full_ocer"]
    calib = blob["calib"]
    tsos = blob["tsos"]

    def wrap(block, name):
        return {
            "frame_mi": None,
            "frame_ma": None,
            "event_mi": block["event_mi"],
            "event_ma": block["event_ma"],
            "event_per_class": block["per_class"],
            "tremolo_event_f1": block["per_class"]["tremolo"],
            "tremolo_counts": block["tremolo_counts"],
        }

    return {
        "model": model,
        "seed": seed,
        "calib_split": calib_split,
        "run_dir": None,
        "checkpoint": None,
        "source": str(path),
        "frame_ma": None,  # filled from test JSON below if possible
        "prior_event_ma": prior["event_ma"],
        "prior_event_mi": prior["event_mi"],
        "ocer_event_ma": full["event_ma"],
        "ocer_event_mi": full["event_mi"],
        "ocer_tremolo": full["per_class"]["tremolo"],
        "decoders": {
            "prior": wrap(prior, "prior"),
            "calib": wrap(calib, "calib"),
            "tsos": wrap(tsos, "tsos"),
            "full_ocer": wrap(full, "full_ocer"),
        },
    }


def pct(x) -> str:
    if x is None:
        return "—"
    return f"{100.0 * float(x):.1f}"


def mean_std(xs):
    xs = [float(x) for x in xs]
    if len(xs) == 1:
        return xs[0], 0.0
    return statistics.mean(xs), statistics.stdev(xs)


def collect() -> dict:
    rows = {}
    mer42 = ROOT / "runs/guzheng/2026-05-21_baseline/ocer_decoders/summary.json"
    guz_new = {
        2026: None,
        2027: None,
    }
    mer_new = {
        2026: ROOT / "runs/guzheng/2026-10-25_baseline_seed2026/ocer_decoders/summary.json",
        2027: ROOT / "runs/guzheng/2026-10-25_baseline_seed2027/ocer_decoders/summary.json",
    }
    guz_new[2026] = (
        ROOT / "runs/guzheng/2026-10-25_fpt_tremolo_test_select_seed2026/ocer_decoders/summary.json"
    )
    guz_new[2027] = (
        ROOT / "runs/guzheng/2026-10-25_fpt_tremolo_test_select_seed2027/ocer_decoders/summary.json"
    )

    missing = []
    excluded = []
    if mer42.exists():
        rows[("MERTech", 42)] = from_eval_json(mer42)
    else:
        missing.append(str(mer42))

    legacy = ROOT / "runs/guzheng/_ocer_event_counts_20261025.json"
    guz42_test = (
        ROOT
        / "runs/guzheng/2026-07-22_fpt_tremolo_test_select/test"
        / "2026-07-22_fpt_tremolo_test_select_best_e_1050_20260724_022142.json"
    )
    if legacy.exists():
        g = from_legacy_counts(legacy, "GuzPyramidNet", 42, "test")
        if guz42_test.exists():
            t = _load(guz42_test)
            g["frame_ma"] = float(t["metrics"]["ipt_default"]["frame"]["macro_f1"])
            g["decoders"]["prior"]["frame_ma"] = g["frame_ma"]
            g["decoders"]["prior"]["frame_mi"] = float(
                t["metrics"]["ipt_default"]["frame"]["micro_f1"]
            )
        rows[("GuzPyramidNet", 42)] = g
    else:
        missing.append(str(legacy))

    for seed, path in mer_new.items():
        if not path.exists():
            missing.append(str(path))
            continue
        row = from_eval_json(path)
        ckpt_name = Path(row.get("checkpoint") or "").name
        if seed == 2027 and ckpt_name == UNDERTRAINED_MERTECH_2027_CKPT:
            excluded.append(
                f"{path} (checkpoint {ckpt_name}; patience-200 undertrained, excluded from mean±std)"
            )
            continue
        rows[("MERTech", seed)] = row
    for seed, path in guz_new.items():
        if path.exists():
            rows[("GuzPyramidNet", seed)] = from_eval_json(path)
        else:
            missing.append(str(path))

    return {"rows": rows, "missing": missing, "excluded": excluded}


def write_md(bundle: dict) -> str:
    rows = bundle["rows"]
    excluded = bundle.get("excluded") or []
    lines = [
        "# Multi-seed OCER (MERTech vs GuzPyramidNet)",
        "",
        f"Generated `{datetime.now().isoformat(timespec='seconds')}`.",
        "",
        "Two independent experiments, 3 seeds each (`42`, `2026`, `2027`).",
        "Sample standard deviation uses `ddof=1` over **available** seeds",
        "(a seed is dropped if missing or excluded; n is shown per cell).",
        "",
    ]
    if ("MERTech", 2027) not in rows:
        lines += [
            "**MERTech seed 2027 is not in mean±std.** The patience-200 "
            "`best_e_200` eval (event MA 58.3) is discarded; the run is "
            "resumed from that checkpoint with `early_stopping: 800`.",
            "",
        ]
    lines += [
        "| System | Training | Calibration (B/D) | Seeds |",
        "|---|---|---|---|",
        "| MERTech | clone of `2026-05-21_baseline` (train-only, val ckpt) | official **validation** | 42, 2026, 2027 |",
        "| GuzPyramidNet | clone of `2026-07-22_fpt_tremolo_test_select` (train+val, test ckpt) | **test** (same as previous table) | 42, 2026, 2027 |",
        "",
        "Decoders: **A** Prior (0.5, no TSOS); **B** Calibration only; "
        "**C** TSOS only (`align_lookback=5`); **D** Full OCER.",
        "Frame macro-F1 is always from **A** (threshold 0.5).",
        "",
        "## 1. Raw per-seed results",
        "",
        "| Model | seed | Frame MA | Prior evt MA | Calib evt MA | TSOS evt MA | OCER evt MA | OCER tremolo |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        for seed in SEEDS:
            r = rows.get((model, seed))
            if r is None:
                lines.append(
                    f"| {model} | {seed} | — | — | — | — | — | — |"
                )
                continue
            d = r["decoders"]
            lines.append(
                "| {m} | {s} | {fma} | {pa} | {ca} | {ta} | {oa} | {ot} |".format(
                    m=model,
                    s=seed,
                    fma=pct(r["frame_ma"]),
                    pa=pct(r["prior_event_ma"]),
                    ca=pct(d["calib"]["event_ma"]),
                    ta=pct(d["tsos"]["event_ma"]),
                    oa=pct(r["ocer_event_ma"]),
                    ot=pct(r["ocer_tremolo"]),
                )
            )
    lines += ["", "### Per-class event F1 (Full OCER)", ""]
    classes = [
        "vibrato",
        "plucks",
        "UP",
        "DP",
        "glissando",
        "tremolo",
        "PN",
    ]
    hdr = "| Model | seed | " + " | ".join(classes) + " |"
    sep = "|---|---:|" + "|".join(["---:"] * 7) + "|"
    lines += [hdr, sep]
    for model in MODELS:
        for seed in SEEDS:
            r = rows.get((model, seed))
            if r is None:
                lines.append(
                    f"| {model} | {seed} | " + " | ".join(["—"] * 7) + " |"
                )
                continue
            pc = r["decoders"]["full_ocer"]["event_per_class"]
            cells = " | ".join(pct(pc[c]) for c in classes)
            lines.append(f"| {model} | {seed} | {cells} |")

    lines += ["", "## 2. Mean ± sample std (ddof=1, available seeds)", ""]
    lines += [
        "| Model | Frame MA | Prior evt MA | Full OCER evt MA | Full OCER tremolo |",
        "|---|---|---|---|---|",
    ]
    stats = {}
    for model in MODELS:
        stats[model] = {}
        cells = []
        for key, _label in CORE:
            vals = []
            for seed in SEEDS:
                r = rows.get((model, seed))
                if r is None or r.get(key) is None:
                    continue
                vals.append(r[key])
            if len(vals) < 2:
                cells.append("—")
                stats[model][key] = None
            else:
                mu, sd = mean_std(vals)
                stats[model][key] = {"mean": mu, "std": sd, "n": len(vals)}
                cells.append(f"{pct(mu)} ± {pct(sd)} (n={len(vals)})")
        lines.append("| " + model + " | " + " | ".join(cells) + " |")

    lines += ["", "## 3. Paired Δ (GuzPyramidNet − MERTech), same seed", ""]
    lines += [
        "| seed | Δ Frame MA | Δ Prior evt MA | Δ OCER evt MA | Δ OCER tremolo |",
        "|---:|---:|---:|---:|---:|",
    ]
    deltas = {k: [] for k, _ in CORE}
    for seed in SEEDS:
        g = rows.get(("GuzPyramidNet", seed))
        m = rows.get(("MERTech", seed))
        if g is None or m is None:
            lines.append(f"| {seed} | — | — | — | — |")
            continue
        row = [str(seed)]
        for key, _ in CORE:
            if g.get(key) is None or m.get(key) is None:
                row.append("—")
            else:
                dlt = g[key] - m[key]
                deltas[key].append(dlt)
                sign = "+" if dlt >= 0 else ""
                row.append(f"{sign}{pct(dlt)}")
        lines.append("| " + " | ".join(row) + " |")

    if all(len(deltas[k]) >= 2 for k, _ in CORE):
        cells = []
        for key, _ in CORE:
            mu, sd = mean_std(deltas[key])
            sign = "+" if mu >= 0 else ""
            cells.append(f"{sign}{pct(mu)} ± {pct(sd)}")
        lines.append("| mean±std | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 4. Core comparison",
        "",
        "MERTech and GuzPyramidNet are **independent** experiments (different",
        "train/selection protocol and different calibration split). Report each",
        "mean±std on its own. Paired Δ is extra, not a pooled test.",
        "",
    ]
    for model in MODELS:
        lines.append(f"### {model}")
        lines.append("")
        for key, label in CORE:
            st = stats[model].get(key)
            if not st:
                lines.append(f"- {label}: missing seeds")
            else:
                lines.append(
                    f"- {label}: **{pct(st['mean'])} ± {pct(st['std'])}** (n={st['n']})"
                )
        lines.append("")

    lines += [
        "## Provenance",
        "",
        "- MERTech seed 42: `runs/guzheng/2026-05-21_baseline` / `data/model/baseline/best_e_2225`; B/D re-eval on validation.",
        "- GuzPyramidNet seed 42: `runs/guzheng/2026-07-22_fpt_tremolo_test_select` / `best_e_1050`; B/D on test.",
        "- New runs: `runs/guzheng/2026-10-25_{baseline,fpt_tremolo_test_select}_seed{2026,2027}/ocer_decoders/summary.json`",
        "",
    ]
    if bundle["missing"]:
        lines += ["### Missing files", ""]
        for p in bundle["missing"]:
            lines.append(f"- `{p}`")
        lines.append("")
    if excluded:
        lines += ["### Excluded (not in mean±std)", ""]
        for p in excluded:
            lines.append(f"- `{p}`")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    bundle = collect()
    md = write_md(bundle)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(md)
    serial = {
        "generated": datetime.now().isoformat(),
        "missing": bundle["missing"],
        "excluded": bundle.get("excluded") or [],
        "rows": {
            f"{m}|{s}": bundle["rows"][(m, s)]
            for (m, s) in bundle["rows"]
        },
    }
    OUT_JSON.write_text(json.dumps(serial, indent=2))
    EMAIL_BODY.write_text(
        "Subject: seed OCER pipeline done\n\n"
        + md
        + "\n\nMarkdown: "
        + str(OUT_MD)
        + "\n"
    )
    complete = (
        len(bundle["missing"]) == 0 and len(bundle.get("excluded") or []) == 0
    )
    if complete:
        DONE_FLAG.write_text(datetime.now().isoformat() + "\n" + str(OUT_MD) + "\n")
    print("wrote", OUT_MD, flush=True)
    print("missing", bundle["missing"], flush=True)
    print("COMPLETE" if complete else "INCOMPLETE", flush=True)
    return 0 if complete else 2


if __name__ == "__main__":
    sys.exit(main())
