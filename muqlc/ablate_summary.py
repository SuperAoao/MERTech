"""Summary of the NoteHead ablation (experiments/plan_1224_three_experiments.md, part 1).

Reads runs/guzheng/muqlc_repro/onset_s*/ablation/<variant>/result.json, prints seed mean +- sample SD and the
seed-paired difference to `full`, and writes experiments/analysis/note_head_ablation.json.
The t-test only reflects seed variation (10 test recordings), not track sampling.
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 123, 3407, 2026, 2027]
VARIANTS = ["full", "att", "mean", "max", "nolen", "pred", "mix"]
KEYS = {"MI": "micro_f1", "MA": "macro_f1", "MA-T": "ma_t", "P": "micro_precision", "R": "micro_recall"}

res = {v: [json.loads((ROOT / f"runs/guzheng/muqlc_repro/onset_s{s}/ablation/{v}/result.json").read_text())
           for s in SEEDS] for v in VARIANTS}
for s, r in zip(SEEDS, res["full"]):  # `full` must equal the stored main result
    old = json.loads((ROOT / f"runs/guzheng/muqlc_repro/onset_s{s}/note_head_s{s}/result.json").read_text())
    print(f"s{s} full {r['note_head']['test']['macro_f1']:.6f} stored {old['note_head']['test']['macro_f1']:.6f}")
out = {}
for sp in ("validation", "test"):
    print(f"\n== {sp} (event)")
    for v in VARIANTS:
        o = out.setdefault(v, {})[sp] = {}
        line = f"{v:6s}"
        for k, key in KEYS.items():
            x = np.array([r["note_head"][sp][key] for r in res[v]]) * 100
            f = np.array([r["note_head"][sp][key] for r in res["full"]]) * 100
            o[k] = {"per_seed": x.tolist(), "mean": x.mean(), "sd": x.std(ddof=1)}
            line += f"  {k} {x.mean():.2f}±{x.std(ddof=1):.2f}"
            if v != "full":
                o[k].update(diff=(x - f).mean(), p_seed_t=float(ttest_rel(x, f).pvalue))
                if k in ("MA", "MA-T"):
                    line += f" ({(x - f).mean():+.2f}, p {o[k]['p_seed_t']:.2f})"
        pc = {c: float(np.mean([r["note_head"][sp]["per_class_f1"][c] for r in res[v]]) * 100)
              for c in res[v][0]["note_head"][sp]["per_class_f1"]}
        o["per_class_f1"] = pc
        print(line); print("       ", {c: round(x, 1) for c, x in pc.items()})
(ROOT / "experiments/analysis/note_head_ablation.json").write_text(json.dumps(out, indent=1))
