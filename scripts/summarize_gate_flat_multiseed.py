#!/usr/bin/env python3
"""Collect extra-seed Gate1 / Flat L1N3 OCER summaries into markdown."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_MD = ROOT / "docs" / "aaai" / "gate1_flat_multiseed.md"
OUT_JSON = ROOT / "runs" / "guzheng" / "_gate_flat_summary.json"
EMAIL_BODY = ROOT / "runs" / "guzheng" / "_gate_flat_email.txt"
DONE_FLAG = ROOT / "runs" / "guzheng" / "_gate_flat_DONE"

JOBS = [
    ("Gate1", 42, ROOT / "runs/guzheng/2026-07-25_fpt_tremolo_test_select_gate1/ocer_decoders/summary.json"),
    ("Gate1", 2026, ROOT / "runs/guzheng/2026-10-29_gate1_seed2026/ocer_decoders/summary.json"),
    ("Gate1", 2027, ROOT / "runs/guzheng/2026-10-29_gate1_seed2027/ocer_decoders/summary.json"),
    ("FlatL1N3", 42, ROOT / "runs/guzheng/2026-10-19_fpt_flat_L1_N3_H8/ocer_decoders/summary.json"),
    ("FlatL1N3", 2026, ROOT / "runs/guzheng/2026-10-29_flat_L1_N3_H8_seed2026/ocer_decoders/summary.json"),
    ("FlatL1N3", 2027, ROOT / "runs/guzheng/2026-10-29_flat_L1_N3_H8_seed2027/ocer_decoders/summary.json"),
]


def pct(x) -> str:
    if x is None:
        return "—"
    return f"{100.0 * float(x):.1f}"


def from_eval(path: Path) -> dict:
    p = json.loads(path.read_text())
    d = p["decoders"]
    return {
        "model": p.get("model_name"),
        "seed": p.get("seed"),
        "checkpoint": p.get("checkpoint"),
        "source": str(path),
        "frame_ma": d["prior"]["frame_ma"],
        "prior_event_ma": d["prior"]["event_ma"],
        "ocer_event_ma": d["full_ocer"]["event_ma"],
        "prior_tremolo": d["prior"].get("tremolo_event_f1"),
        "ocer_tremolo": d["full_ocer"].get("tremolo_event_f1"),
        "decoders": d,
    }


def main() -> int:
    rows = {}
    missing = []
    for model, seed, path in JOBS:
        if path.exists():
            rows[(model, seed)] = from_eval(path)
        else:
            missing.append(str(path))

    lines = [
        "# Gate1 and Flat L1/N3 extra seeds",
        "",
        f"Generated `{datetime.now().isoformat(timespec='seconds')}`.",
        "",
        "Gate1 = fixed residual `x + fused` (score-chase). "
        "FlatL1N3 = capacity-matched single-scale Transformer (fair). "
        "Seed 42 reused from existing runs; 2026/2027 are new.",
        "New runs use `validation_interval: 20`. Seed 42 used interval 5.",
        "",
        "| Model | seed | Frame MA | Prior evt MA | OCER evt MA | Prior tremolo | OCER tremolo |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, seed, _ in JOBS:
        r = rows.get((model, seed))
        if r is None:
            lines.append(f"| {model} | {seed} | — | — | — | — | — |")
            continue
        lines.append(
            "| {m} | {s} | {fma} | {pa} | {oa} | {pt} | {ot} |".format(
                m=model,
                s=seed,
                fma=pct(r["frame_ma"]),
                pa=pct(r["prior_event_ma"]),
                oa=pct(r["ocer_event_ma"]),
                pt=pct(r["prior_tremolo"]),
                ot=pct(r["ocer_tremolo"]),
            )
        )
    lines += ["", "## Provenance", ""]
    for model, seed, path in JOBS:
        lines.append(f"- {model} {seed}: `{path}`")
    if missing:
        lines += ["", "### Missing", ""]
        for p in missing:
            lines.append(f"- `{p}`")
        lines.append("")
    md = "\n".join(lines)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text(md)
    serial = {
        "generated": datetime.now().isoformat(),
        "missing": missing,
        "rows": {f"{m}|{s}": rows[(m, s)] for (m, s) in rows},
    }
    OUT_JSON.write_text(json.dumps(serial, indent=2))
    EMAIL_BODY.write_text(
        "Subject: gate1 + flat extra-seed pipeline done\n\n"
        + md
        + "\n\nMarkdown: "
        + str(OUT_MD)
        + "\n"
    )
    complete = len(missing) == 0
    if complete:
        DONE_FLAG.write_text(datetime.now().isoformat() + "\n" + str(OUT_MD) + "\n")
    print("wrote", OUT_MD, flush=True)
    print("missing", missing, flush=True)
    print("COMPLETE" if complete else "INCOMPLETE", flush=True)
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
