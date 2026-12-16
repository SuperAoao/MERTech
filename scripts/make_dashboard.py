#!/usr/bin/env python3
"""Build experiments/dashboard.html: one self-contained page with live progress and all results.

Reads only what runs already write (run_meta.json, ipt_metrics.jsonl, test/latest.json,
_events.log, muqlc status.json / eval_*.json) and experiments/RESULTS.md. Safe to call at
any time; run_queue.sh and muqlc/run_all.sh call it after every job, and the `dashboard`
tmux loop refreshes it every 10 minutes for live progress.

    python3 scripts/make_dashboard.py          # writes experiments/dashboard.html

Python 3.8 compatible (it also runs inside the guzheng env). Stdlib only.
"""
import datetime as dt
import glob
import html
import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(ROOT, "experiments", "dashboard.html")
RESULTS_MD = os.path.join(ROOT, "experiments", "RESULTS.md")

# Structured campaigns only (runs/<dataset>/<protocol>/<model>_s<seed>); dated legacy dirs are skipped.
DATASETS = [("guzheng", "Guzheng_Tech99"), ("huqin", "CCOM-HuQin")]
TECH99_CLASSES = ["vibrato", "plucks", "UP", "DP", "glissando", "tremolo", "PN"]
HUQIN_MA7 = ["Normal", "Vibrato", "UPort", "DPort", "Trill", "DTG", "Tremolo"]  # >= 10 test events
STALE_MIN = 30  # a "running" run with no file update for this long is flagged


def now():
    return dt.datetime.now()


def esc(x):
    return html.escape(str(x))


def load_json(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def pct(x, nd=1):
    return "—" if x is None else ("%.*f" % (nd, 100.0 * x))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def mtime(p):
    try:
        return dt.datetime.fromtimestamp(os.path.getmtime(p))
    except OSError:
        return None


def ago(t):
    if t is None:
        return "—"
    m = int((now() - t).total_seconds() // 60)
    if m < 60:
        return "%d 分钟前" % m
    if m < 60 * 48:
        return "%d 小时 %d 分前" % (m // 60, m % 60)
    return "%d 天前" % (m // 1440)


def fmt_dur(sec):
    if sec is None or sec < 0:
        return "—"
    h, m = int(sec // 3600), int(sec % 3600 // 60)
    return "%dh%02dm" % (h, m) if h else "%dm" % m


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return ""


# ---------------------------------------------------------------- data collection

def read_jsonl(p):
    out = []
    try:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError:
        pass
    return out


def max_epochs(run_dir):
    p = os.path.join(run_dir, "resolved_config.yaml")
    try:
        m = re.search(r"max_epochs:\s*(\d+)", open(p).read())
        return int(m.group(1)) if m else None
    except OSError:
        return None


def collect_runs():
    runs = []
    for sub, ds in DATASETS:
        for meta_p in sorted(glob.glob(os.path.join(RUNS, sub, "*", "*", "run_meta.json"))):
            run_dir = os.path.dirname(meta_p)
            protocol = os.path.basename(os.path.dirname(run_dir))
            if protocol.startswith("_"):
                continue
            meta = load_json(meta_p) or {}
            test = load_json(os.path.join(run_dir, "test", "latest.json"))
            curve = read_jsonl(os.path.join(run_dir, "ipt_metrics.jsonl"))
            stamps = [t for t in (mtime(os.path.join(run_dir, "ipt_metrics.jsonl")),
                                  mtime(os.path.join(run_dir, "last.pt")), mtime(meta_p)) if t]
            last_upd = max(stamps) if stamps else None
            best = sorted(glob.glob(os.path.join(run_dir, "best_e_*")))
            runs.append(dict(
                dataset=sub, dataset_name=ds, protocol=protocol, name=os.path.basename(run_dir),
                model=meta.get("model_id", os.path.basename(run_dir)), seed=meta.get("seed"),
                status=meta.get("status", "?"), started=meta.get("started_at"),
                finished=meta.get("finished_at"), commit=(meta.get("git_commit") or "")[:7],
                run_dir=run_dir, test=test, curve=curve, last_upd=last_upd,
                best_epoch=int(best[-1].rsplit("_", 1)[1]) if best else None,
                max_epochs=max_epochs(run_dir)))
    return runs


def collect_muqlc():
    out = []
    for root in sorted(glob.glob(os.path.join(RUNS, "*", "muqlc_*"))):
        stages = []
        for st in sorted(glob.glob(os.path.join(root, "*", "status.json"))):
            s = load_json(st) or {}
            s["dir"] = os.path.basename(os.path.dirname(st))
            s["mtime"] = mtime(st)
            stages.append(s)
        evals = {}
        for ep in sorted(glob.glob(os.path.join(root, "eval_s*.json"))):
            seed = re.search(r"eval_s(\d+)", ep).group(1)
            evals[seed] = load_json(ep)
        out.append(dict(root=root, name=os.path.basename(root), stages=stages, evals=evals))
    return out


def collect_events(n=25):
    lines = []
    for p in glob.glob(os.path.join(RUNS, "*", "*", "_events.log")):
        camp = os.path.relpath(os.path.dirname(p), RUNS)
        try:
            for line in open(p):
                line = line.strip()
                if line:
                    ts, _, rest = line.partition(" ")
                    lines.append((ts[:19].replace("T", " "), camp, rest))
        except OSError:
            pass
    lines.sort()
    return lines[-n:][::-1]


def gpu_status():
    q = sh("nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total "
           "--format=csv,noheader,nounits")
    gpus = []
    for line in q.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 4:
            gpus.append(dict(idx=parts[0], util=parts[1], used=parts[2], total=parts[3]))
    return gpus


def tmux_sessions():
    q = sh("tmux ls -F '#{session_name}\t#{session_created}' 2>/dev/null")
    out = []
    for line in q.strip().splitlines():
        if "\t" in line:
            name, created = line.split("\t", 1)
            try:
                created = dt.datetime.fromtimestamp(int(created)).strftime("%m-%d %H:%M")
            except ValueError:
                pass
            out.append((name, created))
    return out


# ---------------------------------------------------------------- metrics helpers

def m_get(test, *path):
    o = test.get("metrics", {}) if test else {}
    for k in path:
        if not isinstance(o, dict) or k not in o:
            return None
        o = o[k]
    return o


def curve_point(r):
    d = r.get("ipt_default", {})
    f, e = d.get("frame", {}), d.get("event", {})
    return dict(epoch=r.get("epoch"), fMI=f.get("micro_f1"), fMA=f.get("macro_f1"),
                eMI=e.get("micro_f1"), eMA=e.get("macro_f1"), score=r.get("checkpoint_score"))


def run_row_metrics(r):
    t = r["test"]
    ev_pc = m_get(t, "ipt_default", "event", "per_class_f1") or {}
    fr_pc = m_get(t, "ipt_default", "frame", "per_class_f1") or {}
    pp_pc = m_get(t, "frame_pp", "per_class_f1") or {}
    pMI, pMA = m_get(t, "frame_pp", "micro_f1"), m_get(t, "frame_pp", "macro_f1")
    if pMI is None:  # runs tested before frame_pp existed: same numbers live in prepost
        pMI = m_get(t, "prepost", "after", "frame_f1")
        after = m_get(t, "prepost", "per_class_frame_f1_after")
        if isinstance(after, list) and after:
            pMA = mean(after)
            pp_pc = dict(zip(fr_pc.keys(), after))
    row = dict(
        fMI=m_get(t, "ipt_default", "frame", "micro_f1"), fMA=m_get(t, "ipt_default", "frame", "macro_f1"),
        pMI=pMI, pMA=pMA,
        eMI=m_get(t, "ipt_default", "event", "micro_f1"), eMA=m_get(t, "ipt_default", "event", "macro_f1"),
        onset=m_get(t, "onset", "peak", "f1"), ev_pc=ev_pc, fr_pc=fr_pc, pp_pc=pp_pc,
        fP=m_get(t, "prepost", "before", "frame_precision"), fR=m_get(t, "prepost", "before", "frame_recall"),
        pP=m_get(t, "prepost", "after", "frame_precision"), pR=m_get(t, "prepost", "after", "frame_recall"),
        eP=m_get(t, "prepost", "after", "note_precision"), eR=m_get(t, "prepost", "after", "note_recall"))
    if r["dataset"] == "guzheng":
        row["eMAT"] = mean([ev_pc.get(c) for c in TECH99_CLASSES if c != "tremolo"])
    else:
        row["fMA7"] = mean([fr_pc.get(c) for c in HUQIN_MA7])
        row["pMA7"] = mean([pp_pc.get(c) for c in HUQIN_MA7])
        row["eMA7"] = mean([ev_pc.get(c) for c in HUQIN_MA7])
    return row


# ---------------------------------------------------------------- rendering

def spark(points, keys, w=420, h=120):
    """Inline SVG line chart of validation curves (0-100 scale auto-fit)."""
    pts = [p for p in points if p.get("epoch") is not None]
    if len(pts) < 2:
        return '<div class="muted">验证点不足，暂无曲线</div>'
    xs = [p["epoch"] for p in pts]
    vals = [100 * p[k] for p in pts for k, _, _ in keys if p.get(k) is not None]
    if not vals:
        return ""
    lo, hi = max(0.0, min(vals) - 2), min(100.0, max(vals) + 2)
    if hi - lo < 5:
        lo = max(0.0, hi - 5)
    pad_l, pad_b, pad_t = 34, 18, 6
    x0, x1 = min(xs), max(xs)

    def X(e):
        return pad_l + (w - pad_l - 6) * (e - x0) / max(1, (x1 - x0))

    def Y(v):
        return pad_t + (h - pad_t - pad_b) * (1 - (v - lo) / max(1e-6, (hi - lo)))

    parts = ['<svg viewBox="0 0 %d %d" class="spark" role="img">' % (w, h)]
    for frac in (0, 0.5, 1):
        v = lo + (hi - lo) * frac
        parts.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" class="grid"/>' % (pad_l, w - 6, Y(v), Y(v)))
        parts.append('<text x="%d" y="%.1f" class="axis" text-anchor="end">%.0f</text>' % (pad_l - 4, Y(v) + 3, v))
    parts.append('<text x="%d" y="%d" class="axis">ep %d</text>' % (pad_l, h - 3, x0))
    parts.append('<text x="%d" y="%d" class="axis" text-anchor="end">ep %d</text>' % (w - 6, h - 3, x1))
    for k, label, cls in keys:
        seg = [(X(p["epoch"]), Y(100 * p[k])) for p in pts if p.get(k) is not None]
        if len(seg) > 1:
            d = " ".join(("M" if i == 0 else "L") + "%.1f,%.1f" % xy for i, xy in enumerate(seg))
            parts.append('<path d="%s" class="ln %s"><title>%s</title></path>' % (d, cls, esc(label)))
    parts.append("</svg>")
    legend = " ".join('<span class="lg %s">%s</span>' % (cls, esc(label)) for _, label, cls in keys)
    return "".join(parts) + '<div class="legend">%s</div>' % legend


def table(headers, rows, best_cols=(), classes=None, groups=None):
    """rows: list of lists of (display, sortvalue) or str. Highlights max of best_cols."""
    best = {}
    cells = [r["cells"] if isinstance(r, dict) else r for r in rows]
    for c in best_cols:
        vals = [r[c][1] for r in cells if c < len(r) and isinstance(r[c], tuple) and r[c][1] is not None]
        if vals:
            best[c] = max(vals)
    out = ['<div class="tw"><table%s><thead>' % (' class="%s"' % classes if classes else "")]
    if groups:
        out.append('<tr class="grp">%s</tr>' % "".join(
            '<th colspan="%d"%s>%s</th>' % (n, ' class="g"' if lab else "", esc(lab)) for lab, n in groups))
    out.append("<tr>")
    out += ["<th>%s</th>" % h for h in headers]
    out.append("</tr></thead><tbody>")
    for r in rows:
        cls = ""
        if isinstance(r, dict):
            cls, r = r.get("cls", ""), r["cells"]
        out.append('<tr class="%s">' % cls)
        for i, c in enumerate(r):
            if isinstance(c, tuple):
                disp, v = c
                b = i in best and v is not None and abs(v - best[i]) < 1e-9
                out.append('<td class="num%s">%s</td>' % (" best" if b else "", disp))
            else:
                out.append("<td>%s</td>" % c)
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def N(x):
    return (pct(x), x)


def seed_mean_rows(rs, keyfn, nfixed):
    """Extra row per (protocol, model) with >= 2 finished seeds: mean ± std of every numeric cell."""
    groups = {}
    for r in rs:
        if r["status"] == "finished" and r["test"]:
            groups.setdefault((r["protocol"], r["model"]), []).append(keyfn(r))
    out = []
    for (proto, model), cells in sorted(groups.items()):
        if len(cells) < 2:
            continue
        row = [esc(proto), "<code>%s</code>" % esc(model), "%d 个 seed" % len(cells), "均值 ± std", ""]
        for i in range(nfixed, len(cells[0])):
            vals = [c[i][1] for c in cells if isinstance(c[i], tuple) and c[i][1] is not None]
            if len(vals) == len(cells):
                mu = sum(vals) / len(vals)
                sd = (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
                row.append(("%.1f ± %.1f" % (100 * mu, 100 * sd), None))
            else:
                row.append(("—", None))
        out.append((proto, model, {"cls": "ext", "cells": row}))
    return out


def with_means(rs, cells):
    """Per-run rows sorted by protocol/model/seed, each group followed by its seed-mean row."""
    ordered = sorted(rs, key=lambda r: (r["protocol"], r["model"], r["seed"] or 0))
    means = {(p, m): row for p, m, row in seed_mean_rows(ordered, cells, 5)}
    out = []
    for i, r in enumerate(ordered):
        out.append(cells(r))
        nxt = ordered[i + 1] if i + 1 < len(ordered) else None
        key = (r["protocol"], r["model"])
        if key in means and (nxt is None or (nxt["protocol"], nxt["model"]) != key):
            out.append(means[key])
    return out


def status_badge(r):
    st = r["status"]
    if st == "finished":
        return '<span class="b ok">完成</span>'
    if st == "running":
        if r["last_upd"] and (now() - r["last_upd"]).total_seconds() > STALE_MIN * 60:
            return '<span class="b bad">无更新 %s</span>' % ago(r["last_upd"])
        return '<span class="b run">运行中</span>'
    if st == "failed":
        return '<span class="b bad">失败</span>'
    return '<span class="b">%s</span>' % esc(st)


def render_live(runs, muqlc, gpus, sessions, events):
    out = ['<section><h2>正在进行</h2><div class="cards">']
    # GPU + tmux
    g = "".join('<div class="kv"><b>GPU %s</b> 利用率 %s%% · 显存 %.1f / %.0f GB</div>' % (
        esc(x["idx"]), esc(x["util"]), float(x["used"]) / 1024, float(x["total"]) / 1024) for x in gpus) \
        or '<div class="muted">nvidia-smi 不可用</div>'
    t = "".join('<div class="kv"><code>%s</code> <span class="muted">创建于 %s</span></div>' % (esc(n), esc(c))
                for n, c in sessions) or '<div class="muted">没有 tmux 会话</div>'
    out.append('<div class="card"><h3>机器</h3>%s<h4>tmux 会话</h4>%s</div>' % (g, t))

    active = [r for r in runs if r["status"] == "running"]
    for r in active:
        pts = [curve_point(x) for x in r["curve"]]
        ep = pts[-1]["epoch"] if pts else 0
        tot = r["max_epochs"] or 0
        eta = ""
        try:
            el = (now() - dt.datetime.fromisoformat(r["started"][:19])).total_seconds()
            if ep and tot:
                eta = "已用 %s · 预计还需 %s" % (fmt_dur(el), fmt_dur(el / ep * (tot - ep)))
        except Exception:
            pass
        bestp = max(pts, key=lambda p: p["score"] or -1) if pts else None
        last = pts[-1] if pts else {}
        prog = 100.0 * ep / tot if tot else 0
        out.append(
            '<div class="card wide"><h3>%s / %s / <code>%s</code> %s</h3>'
            '<div class="bar"><div style="width:%.1f%%"></div></div>'
            '<div class="kv">epoch %s / %s（%.0f%%）· %s · 最后更新 %s</div>'
            '<div class="kv">最新 val：frame MI/MA %s / %s · event MI/MA %s / %s</div>'
            '<div class="kv">目前 best（选 checkpoint 用的分数）：epoch %s · frame MA %s · event MA %s</div>%s</div>' % (
                esc(r["dataset_name"]), esc(r["protocol"]), esc(r["name"]), status_badge(r), prog,
                ep, tot or "?", prog, eta, ago(r["last_upd"]),
                pct(last.get("fMI")), pct(last.get("fMA")), pct(last.get("eMI")), pct(last.get("eMA")),
                bestp["epoch"] if bestp else "—", pct(bestp and bestp["fMA"]), pct(bestp and bestp["eMA"]),
                spark(pts, [("fMA", "val frame MA", "c1"), ("eMA", "val event MA", "c2"),
                            ("fMI", "val frame MI", "c3")])))
    for m in muqlc:
        for s in m["stages"]:
            if s.get("state") == "running":
                out.append('<div class="card"><h3>%s / %s <span class="b run">运行中</span></h3>'
                           '<div class="kv">best %s @ epoch %s · 已用 %s · 更新于 %s</div></div>' % (
                               esc(m["name"]), esc(s["dir"]), pct(s.get("best")), s.get("best_epoch"),
                               fmt_dur(s.get("elapsed_s")), ago(s["mtime"])))
    if not active and not any(s.get("state") == "running" for m in muqlc for s in m["stages"]):
        out.append('<div class="card"><h3>训练</h3><div class="muted">当前没有正在训练的 run。</div></div>')
    out.append("</div>")
    # events
    rows = []
    for ts, camp, rest in events:
        kind = rest.split(" ", 1)[0]
        cls = {"DONE": "ok", "PIPELINE_DONE": "ok", "QUEUE_DONE": "ok", "FAILED": "bad", "START": "run",
               "WAIT": "", "WAIT_DONE": "", "SKIP": "bad"}.get(kind, "")
        rows.append([esc(ts), "<code>%s</code>" % esc(camp), '<span class="b %s">%s</span> %s' % (
            cls, esc(kind), esc(rest[len(kind):]))])
    out.append("<h3>最近事件（队列日志）</h3>" + table(["时间", "队列", "事件"], rows, classes="compact"))
    out.append("</section>")
    return "".join(out)


HUQIN_CLASSES = ["Normal", "Vibrato", "UPort", "DPort", "Trill", "DTG", "Tremolo", "Pizz", "DianG", "PaoG"]


def ident_cells(r):
    return [esc(r["protocol"]), "<code>%s</code>" % esc(r["model"]), esc(r["seed"]), status_badge(r),
            esc(r["best_epoch"] or "—")]


IDENT_HEAD = ["协议", "模型", "seed", "状态", "best ep"]


def render_dataset(title, anchor, rs, classes, sub_label, sub_classes, note, extra_rows=None, onset_col=False):
    """Overview (frame raw / frame PP / event: MI, MA, sub-MA, P, R) + three per-class F1 tables.

    extra_rows: dict kind -> list of row dicts for overview/fr/pp/ev (reference rows, MuQ-LC)."""
    extra_rows = extra_rows or {}
    sub = lambda pc: mean([pc.get(c) for c in sub_classes]) if pc else None

    def ov_cells(r):
        m = run_row_metrics(r)
        cells = ident_cells(r)
        for k in ("f", "p", "e"):
            pc = {"f": m["fr_pc"], "p": m["pp_pc"], "e": m["ev_pc"]}[k]
            cells += [N(m[k + "MI"]), N(m[k + "MA"]), N(sub(pc)), N(m[k + "P"]), N(m[k + "R"])]
        if onset_col:
            cells.append(N(m["onset"]))
        return cells

    grp = [("", 5), ("Frame F1（原始，0.5 阈值）", 5), ("Frame F1（PP，MERTech 原文口径）", 5),
           ("Event F1（onset ±50 ms）", 5)] + ([("Onset", 1)] if onset_col else [])
    sub_h = ["MI", "MA", sub_label, "P", "R"]
    head = IDENT_HEAD + sub_h * 3 + (["峰 F1"] if onset_col else [])
    ov_rows = list(extra_rows.get("ov", [])) + with_means(rs, ov_cells)
    out = ['<section><h2>%s</h2>%s<h3 id="%s-ov">总览（test）</h3>%s' % (
        esc(title), note, anchor, table(head, ov_rows, range(5, len(head)), groups=grp))]

    for kind, label, key, keyMI, keyMA in (
            ("fr", "各类 Frame F1（原始）", "fr_pc", "fMI", "fMA"),
            ("pp", "各类 Frame F1（PP）", "pp_pc", "pMI", "pMA"),
            ("ev", "各类 Event F1", "ev_pc", "eMI", "eMA")):
        def pc_cells(r, key=key, keyMI=keyMI, keyMA=keyMA):
            m = run_row_metrics(r)
            pc = m[key]
            return ident_cells(r) + [N(m[keyMI]), N(m[keyMA]), N(sub(pc))] + [N(pc.get(c)) for c in classes]
        h = IDENT_HEAD + ["MI", "MA", sub_label] + classes
        rows = list(extra_rows.get(kind, [])) + with_means(rs, pc_cells)
        out.append('<h3>%s（test）</h3>%s' % (label, table(h, rows, range(5, len(h)))))
    out.append("</section>")
    return "".join(out)


def ext_row(name, seed, vals, ncols):
    """A highlighted non-run row: vals is a list of (display, value) aligned after the ident columns."""
    cells = [esc(name[0]), "<code>%s</code>" % esc(name[1]), esc(seed), "", ""] + vals
    cells += [("", None)] * (ncols - len(cells))
    return {"cls": "ext", "cells": cells}


def render_tech99(runs, muqlc):
    rs = [r for r in runs if r["dataset"] == "guzheng"]
    sub_cls = [c for c in TECH99_CLASSES if c != "tremolo"]
    ref = {"cls": "ref", "cells": ["—", "<i>MERTech 原文</i>", "", "", "",
                                   ("91.4", None), ("84.5", None), ("—", None), ("", None), ("", None),
                                   ("90.0", None), ("80.4", None), ("—", None), ("", None), ("", None),
                                   ("91.6", None), ("76.1", None), ("—", None), ("", None), ("", None)]}
    extra = {"ov": [ref], "fr": [], "pp": [], "ev": []}
    for mq in muqlc:
        for seed, ev in mq["evals"].items():
            if not ev:
                continue
            ours = (ev.get("ours_protocol_B2") or {}).get("test", {}).get("frame_raw", {})
            fpc = dict(zip(TECH99_CLASSES, ours.get("per_class_f1") or []))
            evt = (ev.get("events") or {}).get("test", {})
            epc = evt.get("per_class_f1", {})
            na = ("n/a", None)
            nm = (mq["name"], "MuQ-LC B2")
            extra["ov"].append(ext_row(nm, seed, [
                N(ours.get("micro_f1")), N(ours.get("macro_f1")), N(mean([fpc.get(c) for c in sub_cls])), na, na,
                na, na, na, na, na,
                N(evt.get("micro_f1")), N(evt.get("macro_f1")), N(mean([epc.get(c) for c in sub_cls])), na, na], 20))
            extra["fr"].append(ext_row(nm, seed, [N(ours.get("micro_f1")), N(ours.get("macro_f1")),
                                                  N(mean([fpc.get(c) for c in sub_cls]))]
                                       + [N(fpc.get(c)) for c in TECH99_CLASSES], 8 + len(TECH99_CLASSES)))
            extra["ev"].append(ext_row(nm, seed, [N(evt.get("micro_f1")), N(evt.get("macro_f1")),
                                                  N(mean([epc.get(c) for c in sub_cls]))]
                                       + [N(epc.get(c)) for c in TECH99_CLASSES], 8 + len(TECH99_CLASSES)))
    note = ('<p class="note">test 集。<b>Frame（原始）</b>：75 Hz 帧、0.5 阈值，直接用帧输出算。'
            '<b>Frame（PP）</b>：MERTech 原文口径，先用 onset+帧输出解出音符，再渲染回帧后算。'
            '<b>Event</b>：音符级，onset ±50 ms 且类别一致才算对。'
            'MA-T = 去掉 tremolo 的 6 类 macro F1。原始 frame 的 P/R 取自 prepost.before（拼接全部片段后用 mir_eval 算），'
            '和 MI 有 0.2–0.3 的差别。'
            'MuQ-LC 行：frame 为 25 Hz 输出重复到 75 Hz 后按我们切片算的原始口径，event 来自它自己的解码器，PP 和 P/R 不适用。'
            '同一模型有多个 seed 时自动加“均值 ± std”行。粗体为该列最高（原文行不参与）。</p>')
    return render_dataset("Guzheng_Tech99", "t99", rs, TECH99_CLASSES, "MA-T", sub_cls, note, extra)


def render_huqin(runs):
    rs = [r for r in runs if r["dataset"] == "huqin"]
    if not rs:
        return ""
    note = ('<p class="note">test 集，按曲目划分（train 36 段 / val 9 / test 12）。口径同 Tech99。'
            '<b>MA10</b> = 全部 10 类；<b>MA7</b> 只算 test 中事件数 ≥ 10 的 7 类'
            '（Normal、Vibrato、UPort、DPort、Trill、DTG、Tremolo）；Pizz、DianG 样本太少，PaoG 在 test 中没有。</p>')
    return render_dataset("CCOM-HuQin（同域训练）", "hq", rs, HUQIN_CLASSES, "MA7", HUQIN_MA7, note,
                          onset_col=True).replace("<th>MA</th>", "<th>MA10</th>")


def render_muqlc(muqlc):
    paper = {"B0": ("≈82.35", "82.89"), "B1": ("≈85.89", "85.80"), "B2": ("≈87.88", "88.11")}
    out = []
    for mq in muqlc:
        for seed, ev in mq["evals"].items():
            if not ev:
                continue
            rows, pcrows = [], []
            for st in ("B0", "B1", "B2"):
                if st not in ev:
                    continue
                for sp, spn in (("validation", "val"), ("test", "test")):
                    d = ev[st].get(sp, {})
                    pc = d.get("per_class_f1", {})
                    pcrows.append(["%s · %s" % (st, spn), N(d.get("micro_f1")), N(d.get("macro_f1"))]
                                  + [N(pc.get(c)) for c in TECH99_CLASSES])
                v, t = ev[st].get("validation", {}), ev[st].get("test", {})
                rows.append([st, N(v.get("micro_f1")), N(v.get("macro_f1")), N(t.get("micro_f1")),
                             N(t.get("macro_f1")), paper[st][0], paper[st][1]])
            evt = ev.get("events") or {}
            rows.append({"cls": "ext", "cells": [
                "Event（onset head + 解码）", N(evt.get("validation", {}).get("micro_f1")),
                N(evt.get("validation", {}).get("macro_f1")), N(evt.get("test", {}).get("micro_f1")),
                N(evt.get("test", {}).get("macro_f1")), "—", "MI 92.74 / MA 81.06"]})
            evrows = []
            for sp, spn in (("validation", "val"), ("test", "test")):
                d = evt.get(sp, {})
                pc, nr, ne = d.get("per_class_f1", {}), d.get("n_ref", {}), d.get("n_est", {})
                evrows.append(["Event F1 · %s" % spn, N(d.get("micro_f1")), N(d.get("macro_f1"))]
                              + [N(pc.get(c)) for c in TECH99_CLASSES])
                evrows.append({"cls": "ref", "cells": ["检出 / 标注数 · %s" % spn, "", ""]
                               + ["%s / %s" % (ne.get(c, "—"), nr.get(c, "—")) for c in TECH99_CLASSES]})
            stages = " · ".join("%s %s（%s）" % (esc(s["dir"]), esc(s.get("state")), fmt_dur(s.get("elapsed_s")))
                                for s in mq["stages"])
            dec = evt.get("decoder") or {}
            out.append(
                "<h3>%s · s%s</h3><p class=\"note\">%s。解码参数（validation 上调）：θ=%s，NMS %s ms，d+ %s ms，"
                "d− %s ms，η=%s</p>%s<h4>各类 Frame F1（原文口径，25 Hz）</h4>%s<h4>各类 Event F1</h4>%s" % (
                    esc(mq["name"]), esc(seed), stages, dec.get("theta"), dec.get("nms_ms"), dec.get("dplus_ms"),
                    dec.get("dminus_ms"), esc(dec.get("eta")),
                    table(["阶段", "val MI", "val MA", "test MI", "test MA", "原文 s42 test MA",
                           "原文 3 seed 均值"], rows),
                    table(["阶段 · 划分", "MI", "MA"] + TECH99_CLASSES, pcrows, range(1, 3 + len(TECH99_CLASSES))),
                    table(["", "MI", "MA"] + TECH99_CLASSES, evrows)))
    if not out:
        return ""
    return ('<section><h2>MuQ-LC 复现（原文协议：25 Hz frame，0.5 阈值）</h2>%s</section>' % "".join(out))


def render_voting():
    """Zero-parameter note voting (scripts/analyze_note_voting.py outputs in experiments/analysis/)."""
    files = sorted(glob.glob(os.path.join(ROOT, "experiments", "analysis", "note_voting_*test*.json")))
    blocks = []
    variants = [("none", "不投票"), ("onset_only", "onset_only 投票"), ("seg_all", "seg_all 投票"),
                ("onset_only_gt", "onset_only（标注 onset，oracle）")]
    for f in files:
        d = load_json(f) or {}
        rows = []
        for run, res in d.items():
            name = run.split("::")[0]
            for v, lab in variants:
                x = res.get(v)
                if not x or "frame_sub" not in x:
                    continue
                cls = x.get("classes") or []
                rows.append({"cls": "" if v != "none" else "ref2", "cells": [
                    "<code>%s</code>" % esc(name), esc(lab), N(x["frame_mi"]), N(x["frame_ma"]), N(x["frame_sub"]),
                    N(x["event_mi"]), N(x["event_ma"]), N(x["event_sub"])]
                    + ["%s" % pct(e) for e in x["event_per_class"]]})
        if rows:
            blocks.append("<h3>%s</h3>%s" % (esc(os.path.basename(f)), table(
                ["run", "变体", "frame MI", "frame MA", "frame 子集 MA", "event MI", "event MA", "event 子集 MA"]
                + [esc(c) for c in cls], rows)))
    if not blocks:
        return ""
    note = ('<p class="note">训练无关的音符投票：在预测 onset 切出的每个音符段内平均 IPT 概率。onset_only 只把平均值写回音符开头 4 帧'
            '（改变事件标签，不动其余帧）；seg_all 写回整段。子集 MA：Tech99 为 MA-T（去掉 tremolo），HuQin 为 MA7。'
            '右侧为各类 event F1。数据来自 experiments/analysis/note_voting_*test*.json。</p>')
    return '<section><h2>免参数音符投票对照（test）</h2>%s%s</section>' % (note, "".join(blocks))


def render_posthoc():
    """NoteHead decision diagnostics and post-hoc note classifiers (experiments/analysis/posthoc_note/)."""
    files = sorted(glob.glob(os.path.join(ROOT, "experiments", "analysis", "posthoc_note", "*.json")))
    rows = []
    for f in files:
        d = load_json(f) or {}
        name = os.path.splitext(os.path.basename(f))[0]
        for split, res in (d.get("results") or {}).items():
            for variant, x in res.items():
                if not isinstance(x, dict) or "event_sub" not in x:
                    continue
                rows.append(["<code>%s</code>" % esc(name), esc(split), esc(variant), N(x["frame_mi"]),
                             N(x["frame_ma"]), N(x["frame_sub"]), N(x["event_mi"]), N(x["event_ma"]),
                             N(x["event_sub"])])
    if not rows:
        return ""
    note = ('<p class="note">在冻结模型的缓存输出上比较不同的事件判定方式（scripts/posthoc_note.py）。'
            '“NoteHead note logits at onset”：让 NoteHead 的音符判断直接写进音符开头 4 帧（即事件标签），'
            '而不是只按门控加到帧输出上。子集 MA：Tech99 为 MA-T，HuQin 为 MA7。</p>')
    return '<section><h2>NoteHead 判定方式诊断</h2>%s%s</section>' % (note, table(
        ["诊断", "划分", "判定方式", "frame MI", "frame MA", "frame 子集 MA", "event MI", "event MA", "event 子集 MA"],
        rows, classes="compact"))


def render_all_runs(runs):
    rows = []
    for r in sorted(runs, key=lambda r: r["started"] or "", reverse=True):
        pts = [curve_point(x) for x in r["curve"]]
        rows.append([esc((r["started"] or "")[:16].replace("T", " ")), esc(r["dataset_name"]),
                     esc(r["protocol"]), "<code>%s</code>" % esc(r["name"]), status_badge(r),
                     esc("%s / %s" % (pts[-1]["epoch"] if pts else 0, r["max_epochs"] or "?")),
                     esc(r["best_epoch"] or "—"), esc((r["finished"] or "")[:16].replace("T", " ")),
                     "<code>%s</code>" % esc(r["commit"])])
    return '<section><h2>全部 run</h2>%s</section>' % table(
        ["开始", "数据集", "协议", "run", "状态", "epoch", "best ep", "结束", "commit"], rows, classes="compact")


# --- minimal markdown -> html for RESULTS.md (headings, tables, lists, bold, code, paragraphs)

def md_inline(s):
    s = esc(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?!\*)", r"<i>\1</i>", s)
    return s


def md_to_html(text):
    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            body = [r for r in block[1:] if not all(re.fullmatch(r":?-{2,}:?", c or "--") for c in r)]
            out.append('<div class="tw"><table class="md"><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>' % (
                "".join("<th>%s</th>" % md_inline(c) for c in block[0]),
                "".join("<tr>%s</tr>" % "".join("<td>%s</td>" % md_inline(c) for c in r) for r in body)))
            continue
        m = re.match(r"(#{1,4})\s+(.*)", ln)
        if m:
            lvl = min(len(m.group(1)) + 1, 5)
            out.append("<h%d>%s</h%d>" % (lvl, md_inline(m.group(2)), lvl))
        elif re.match(r"\s*([-*]|\d+\.)\s+", ln):
            items = []
            while i < len(lines) and re.match(r"\s*([-*]|\d+\.)\s+", lines[i]):
                ind = len(lines[i]) - len(lines[i].lstrip())
                txt = re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[i])
                items.append('<li style="margin-left:%dem">%s</li>' % (ind // 2, md_inline(txt)))
                i += 1
            out.append("<ul>%s</ul>" % "".join(items))
            continue
        elif ln.strip() == "---":
            out.append("<hr>")
        elif ln.strip():
            out.append("<p>%s</p>" % md_inline(ln))
        i += 1
    return "".join(out)


CSS = """
:root{--bg:#fafaf9;--fg:#1c1917;--mut:#78716c;--card:#fff;--bd:#e7e5e4;--hl:#f5f5f4;
--c1:#2563eb;--c2:#dc2626;--c3:#16a34a;--ok:#15803d;--okb:#dcfce7;--run:#1d4ed8;--runb:#dbeafe;--bad:#b91c1c;--badb:#fee2e2}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#f5f5f4;--mut:#a8a29e;--card:#292524;--bd:#44403c;--hl:#312e2b;
--c1:#60a5fa;--c2:#f87171;--c3:#4ade80;--ok:#86efac;--okb:#14532d;--run:#93c5fd;--runb:#1e3a8a;--bad:#fca5a5;--badb:#7f1d1d}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif}
header{padding:20px 28px 8px}header h1{margin:0;font-size:22px}header .muted{margin-top:2px}
nav{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--bd);padding:8px 28px;z-index:2;
display:flex;gap:16px;flex-wrap:wrap}nav a{color:var(--mut);text-decoration:none}nav a:hover{color:var(--fg)}
main{padding:0 28px 60px;max-width:1700px}section{margin-top:28px}h2{font-size:18px;margin:0 0 10px}
h3{font-size:15px;margin:14px 0 6px}h4{font-size:13px;margin:10px 0 4px;color:var(--mut)}
.muted{color:var(--mut)}.note{color:var(--mut);font-size:12.5px;margin:4px 0 8px;max-width:1100px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:12px 14px}
.card.wide{grid-column:span 2}.card h3{margin-top:0}.kv{margin:2px 0}
.bar{height:6px;background:var(--hl);border-radius:3px;margin:6px 0;overflow:hidden}.bar div{height:100%;background:var(--c1)}
.tw{overflow-x:auto;border:1px solid var(--bd);border-radius:8px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-size:12.5px}th,td{padding:5px 8px;border-bottom:1px solid var(--bd);
white-space:nowrap;text-align:left}th{position:sticky;top:0;background:var(--hl);font-weight:600}
td.num{text-align:right;font-variant-numeric:tabular-nums}td.best{font-weight:700;color:var(--c1)}
tr.ref td{color:var(--mut);font-style:italic}
tr.grp th{background:var(--card);text-align:center;font-size:12px}tr.grp th.g{border-left:2px solid var(--bd);border-right:2px solid var(--bd)}
thead tr+tr th{top:auto}tr.ext td{background:var(--hl)}tbody tr:hover td{background:var(--hl)}
table.md td,table.md th{white-space:normal}table.compact td{padding:3px 8px}
code{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--hl);padding:0 4px;border-radius:4px}
.b{display:inline-block;padding:0 7px;border-radius:9px;font-size:11.5px;background:var(--hl);color:var(--mut)}
.b.ok{background:var(--okb);color:var(--ok)}.b.run{background:var(--runb);color:var(--run)}.b.bad{background:var(--badb);color:var(--bad)}
svg.spark{width:100%;max-width:560px;height:auto;margin-top:6px}.grid{stroke:var(--bd)}
.axis{font-size:9px;fill:var(--mut)}.ln{fill:none;stroke-width:1.6}.ln.c1{stroke:var(--c1)}.ln.c2{stroke:var(--c2)}.ln.c3{stroke:var(--c3)}
.legend{font-size:11.5px}.lg{margin-right:12px}.lg:before{content:"";display:inline-block;width:10px;height:3px;margin-right:4px;vertical-align:middle}
.lg.c1:before{background:var(--c1)}.lg.c2:before{background:var(--c2)}.lg.c3:before{background:var(--c3)}
details{margin-top:28px}summary{cursor:pointer;font-size:18px;font-weight:600}.mdbody{max-width:1200px}
.mdbody ul{padding-left:20px;margin:4px 0}.mdbody p{margin:6px 0}
@media (max-width:760px){.card.wide{grid-column:span 1}main,header,nav{padding-left:12px;padding-right:12px}}
"""


def main():
    runs = collect_runs()
    muqlc = collect_muqlc()
    gen = now().strftime("%Y-%m-%d %H:%M")
    commit = sh("git -C %s log --oneline -1" % ROOT).strip()
    try:
        md = md_to_html(open(RESULTS_MD, encoding="utf-8").read())
    except OSError:
        md = '<p class="muted">没有找到 RESULTS.md</p>'
    body = "".join([
        render_live(runs, muqlc, gpu_status(), tmux_sessions(), collect_events()),
        '<div id="t99"></div>', render_tech99(runs, muqlc),
        '<div id="hq"></div>', render_huqin(runs),
        '<div id="mq"></div>', render_muqlc(muqlc),
        '<div id="vote"></div>', render_voting(),
        '<div id="diag"></div>', render_posthoc(),
        '<div id="all"></div>', render_all_runs(runs),
        '<details id="notes"><summary>结论与笔记（experiments/RESULTS.md 全文）</summary><div class="mdbody">%s</div></details>' % md,
    ])
    page = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="300">
<title>MERTech 实验进展</title><style>%s</style></head><body>
<header><h1>MERTech 实验进展</h1><div class="muted">生成于 %s · 每 10 分钟及每个 run 结束时自动更新 · 仓库 %s</div></header>
<nav><a href="#">正在进行</a><a href="#t99-ov">Tech99</a><a href="#hq-ov">HuQin</a><a href="#mq">MuQ-LC</a>
<a href="#vote">投票对照</a><a href="#diag">判定诊断</a><a href="#all">全部 run</a><a href="#notes">结论与笔记</a></nav><main>%s</main></body></html>""" % (
        CSS, gen, esc(commit), body)
    tmp = OUT + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(page)
    os.replace(tmp, OUT)
    print("wrote %s (%d runs)" % (os.path.relpath(OUT, ROOT), len(runs)))


if __name__ == "__main__":
    main()
