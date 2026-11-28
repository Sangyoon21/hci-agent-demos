"""Build data/scenario.json for the overnight demo from REAL data.

Inputs (made by the other pipeline scripts; see README.md):
  runs/<name>/log.jsonl + ckpt/*.npz   real training runs (train_charlm.py, Tiny Shakespeare)
  philly/extract/*                     real per-minute GPU utilization (philly_extract.py, Microsoft Philly trace)

Real: loss, val loss, grad norm, lr, checkpoint files and their health, the fixes, the slow eval, GPU utilization.
Mapped: the runs are small CPU runs, so each run's steps are spread linearly over the night (steps/min per run).
Watcher rules are evaluated here on the real series; the page applies the policy, locks and caps interactively.

    python pipeline/build_scenario.py --datasets ../costguard-datasets --out data/scenario.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import train_charlm as T  # noqa: E402

NIGHT = 540               # 10:14 PM -> 7:14 AM
PRICE_HR = 27.45          # AWS p4de.24xlarge (8x A100 80GB) on-demand, us-east-1
BAND, STUCK_MIN, SILENT_MIN, IDLE_PCT, IDLE_MIN = 0.15, 10, 20, 5, 30
HEALTH_TOL = 0.15         # healthy checkpoint: val loss within this of the best checkpoint so far


def hm(m):
    t = (22 * 60 + 14 + int(round(m))) % 1440
    h, mm = divmod(t, 60)
    return f"{(h % 12) or 12}:{mm:02d} {'AM' if h < 12 else 'PM'}"


def ema(xs, a=0.1):
    out, e = [], None
    for x in xs:
        e = x if e is None else (1 - a) * e + a * x
        out.append(e)
    return out


class Ctx:
    def __init__(self, D):
        self.D = D
        E = D / "philly" / "extract"
        self.cands = json.load(open(E / "candidates.json"))
        self.util = pd.read_csv(E / "candidate_util.csv", parse_dates=["time"])
        self.stats = json.load(open(E / "job_stats.json"))
        self.train, self.val, V = T.load_text(D / "shakespeare" / "input.txt")
        p = np.bincount(self.train, minlength=V) / len(self.train)
        self.chance = float(-(p[p > 0] * np.log(p[p > 0])).sum())

    def gpu(self, cand):
        c = self.cands[cand]
        u = self.util[self.util.cand == cand].sort_values("time")
        s = pd.Timestamp(c["start"]).floor("min")
        m = ((u.time - s).dt.total_seconds() // 60).astype(int)
        ser = pd.Series(u.gpu_mean.values, index=m.values).groupby(level=0).mean()
        ser = ser.reindex(range(0, max(NIGHT, ser.index.max()) + 1)).interpolate(limit=3, limit_area="inside")
        vals = [None if np.isnan(v) else round(float(v), 1) for v in ser.values[:NIGHT + 1]]
        meta = {k: c[k] for k in ("jobid", "status", "machine", "start", "end", "hours")}
        return vals, meta

    def health(self, path, act):
        z = np.load(path)
        P = {k: z[k] for k in ("C", "W1", "b1", "W2", "b2")}
        T.ACT = act
        X, Y = T.batch(self.val, 4096, np.random.default_rng(0))
        emb = P["C"][X].reshape(len(X), -1)
        pre = emb @ P["W1"] + P["b1"]
        dead = float((np.maximum(pre, 0).max(0) == 0).mean()) if act == "relu" else None
        loss, _ = T.forward(P, X, Y)
        T.ACT = "relu"
        return {"step": int(z["step"]), "finite": all(bool(np.isfinite(v).all()) for v in P.values()),
                "dead_pct": None if dead is None else round(100 * dead, 1), "val_loss": round(loss, 3),
                "bytes": Path(path).stat().st_size, "file": f"step_{int(z['step'])}.pt"}


def load(ctx, name):
    L = [json.loads(l) for l in open(ctx.D / "runs" / name / "log.jsonl")]
    return L, [x for x in L if x["kind"] == "train"], [x for x in L if x["kind"] == "eval"]


def ckpts(ctx, name, act, t_of_step, until, last=None):
    fs = sorted((ctx.D / "runs" / name / "ckpt").glob("*.npz"), key=lambda p: int(re.findall(r"\d+", p.name)[0]))
    fs = [f for f in fs if t_of_step(int(re.findall(r"\d+", f.name)[0])) <= until]
    if last:
        fs = fs[-last:]
    return [dict(ctx.health(f, act), minute=round(t_of_step(int(re.findall(r"\d+", f.name)[0])), 1)) for f in fs]


def chosen_ckpt(cks, m):
    """Same rule as the page: newest checkpoint <= m that is finite, has <=1% dead units and val within tol of best."""
    cs = [c for c in cks if c["minute"] <= m]
    best = min(c["val_loss"] for c in cs)
    for c in reversed(cs):
        if c["finite"] and (c["dead_pct"] is None or c["dead_pct"] <= 1) and c["val_loss"] <= best + HEALTH_TOL:
            return c


def series(tr, t_of_step, until=NIGHT):
    sm = ema([x["loss"] for x in tr])
    return [[round(t_of_step(x["step"]), 2), x["loss"], round(s, 4), x["grad_norm"], x["lr"]]
            for x, s in zip(tr, sm) if t_of_step(x["step"]) <= until]


def stuck_onset(tr, chance):
    sm = ema([x["loss"] for x in tr])
    band = [s >= chance - BAND for s in sm]
    return tr[next(i for i in range(len(band)) if all(band[i:i + 60]))]["step"]


def base(ctx, rid, title, cmd, story, cand, k):
    gpu, meta = ctx.gpu(cand)
    return {"id": rid, "title": title, "cmd": cmd, "story": story, "steps_per_min": round(k, 2), "gpu": gpu,
            "philly": meta, "flags": []}


def fix_val(ctx, name):
    return [[x["step"], round(x["val_loss"], 3)] for x in load(ctx, name)[2]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ctx = Ctx(Path(a.datasets))
    CH = ctx.chance
    runs = []

    # 1 ── collapse: lr too high; place the onset at 1:36 AM as in the journey map ─────────────────────────────
    L, tr, ev = load(ctx, "relu01")
    k = stuck_onset(tr, CH) / 202.0
    t = lambda s: s / k  # noqa: E731
    r = base(ctx, "a100-train-2", "char-LM run 7 (lr 0.1)", "python train.py --lr 0.1", "collapse", 0, k)
    r.update(loss=series(tr, t), val=[[round(t(x["step"]), 1), round(x["val_loss"], 3)] for x in ev if t(x["step"]) <= NIGHT],
             checkpoints=ckpts(ctx, "relu01", "relu", t, NIGHT), onset=202, lr_at_rise=next(x for x in tr if x["step"] >= 6000)["lr"])
    r["flags"].append({"minute": 202 + STUCK_MIN, "rule": "stuck_at_chance", "ai": "collapse",
                       "detail": f"smoothed loss ≥ {CH - BAND:.2f} for {STUCK_MIN} min (chance level {CH:.2f})"})
    c = chosen_ckpt(r["checkpoints"], 202 + STUCK_MIN + 1)
    assert c["step"] == 6000, c
    r["fix"] = {"from": "--lr 0.1", "to": "--lr 3e-3 --resume ckpt/step_6000.pt", "val": fix_val(ctx, "relu01_fix_lr0003"),
                "why": f"Loss started rising around step 6000, when warmup had pushed the learning rate to {r['lr_at_rise']}."}
    runs.append(r)

    # 2 ── healthy run with a slow full-validation pass, aligned to a real GPU dip ────────────────────────────
    gB, _ = ctx.gpu(163)
    dip0 = next(i for i in range(140, len(gB)) if gB[i] is not None and gB[i] < 30)
    dip1 = next(i for i in range(dip0, len(gB)) if gB[i] is not None and gB[i] > 70)
    dur = dip1 - dip0
    eval_step = 2000 * round(100 * dip0 / 2000)
    k = eval_step / dip0
    t = lambda s: s / k if s <= eval_step else s / k + dur  # noqa: E731
    L, tr, ev = load(ctx, "relu0003")
    zB = np.load(ctx.D / f"runs/relu0003/ckpt/step_{eval_step}.npz")
    PB = {kk: zB[kk] for kk in ("C", "W1", "b1", "W2", "b2")}
    nb = (len(ctx.val) - T.CTX - 1) // 512
    prog, tot = [], 0.0
    for b in range(nb):
        ix = np.arange(b * 512, (b + 1) * 512)
        X = np.stack([ctx.val[i:i + T.CTX] for i in ix])
        lo, _ = T.forward(PB, X, ctx.val[ix + T.CTX])
        tot += lo
        if (b + 1) % 10 == 0 or b == nb - 1:
            prog.append([round(dip0 + dur * (b + 1) / nb, 1), b + 1, nb, round(tot / (b + 1), 4)])
    r = base(ctx, "a100-train-1", "char-LM run 6 (lr 3e-3)", "python train.py --lr 3e-3 --full-eval-every 30000", "slow_eval", 163, k)
    r.update(loss=series(tr, t), checkpoints=ckpts(ctx, "relu0003", "relu", t, NIGHT, last=3),
             eval={"step": eval_step, "start": dip0, "end": dip1, "batches": nb, "progress": prog, "val_loss": round(tot / nb, 4)},
             naive_kill=dip0 + 15)
    r["flags"].append({"minute": dip0 + SILENT_MIN, "rule": "silent", "ai": "slow_eval",
                       "detail": f"no training-loss line for {SILENT_MIN} min and GPU fell below 30%"})
    runs.append(r)

    # 3 ── finished at night; real GPUs then sit at 0% until morning ──────────────────────────────────────────
    gC, _ = ctx.gpu(66)
    busy = next(i for i, v in enumerate(gC) if v is not None and v < IDLE_PCT)
    L, tr, ev = load(ctx, "tanh0003")
    k = tr[-1]["step"] / busy
    t = lambda s: s / k  # noqa: E731
    r = base(ctx, "a100-train-3", "char-LM run 5 (tanh, lr 3e-3)", "python train.py --act tanh --lr 3e-3 --steps 60000", "finished", 66, k)
    r.update(loss=series(tr, t), val=[[round(t(x["step"]), 1), round(x["val_loss"], 3)] for x in ev],
             checkpoints=ckpts(ctx, "tanh0003", "tanh", t, NIGHT, last=1), finished_at=busy)
    r["flags"].append({"minute": busy + IDLE_MIN, "rule": "idle", "ai": "finished",
                       "detail": f"GPU below {IDLE_PCT}% for {IDLE_MIN} min and the training process has exited"})
    runs.append(r)

    # 4 ── hung: real job whose GPUs went to 0% while it stayed allocated (Philly job later ended Failed) ─────
    gD, _ = ctx.gpu(72)
    hang = next(i for i, v in enumerate(gD) if v is not None and v < IDLE_PCT)
    k = 200.0
    t = lambda s: s / k  # noqa: E731
    L, tr, ev = load(ctx, "tanh0003_s21")
    r = base(ctx, "a100-train-4", "char-LM run 8 (tanh, lr 3e-3, seed 21)", "python train.py --act tanh --lr 3e-3 --seed 21", "hung", 72, k)
    r.update(loss=series(tr, t, until=hang), val=[[round(t(x["step"]), 1), round(x["val_loss"], 3)] for x in ev if t(x["step"]) <= hang],
             checkpoints=ckpts(ctx, "tanh0003_s21", "tanh", t, hang), hang_at=hang)
    r["flags"].append({"minute": hang + SILENT_MIN, "rule": "hung", "ai": "hung",
                       "detail": f"no log line for {SILENT_MIN} min, GPU below {IDLE_PCT}%, process still running"})
    c = chosen_ckpt(r["checkpoints"], hang + SILENT_MIN + 1)
    r["fix"] = {"from": "--seed 21", "to": f"--seed 21 --resume ckpt/{c['file']}",
                "why": "The run hung (no progress, GPUs idle) but did not crash. Restart from the last checkpoint."}
    runs.append(r)

    # 5 ── healthy all night: no rule fires, no AI call ───────────────────────────────────────────────────────
    L, tr, ev = load(ctx, "relu0003_s7")
    k = tr[-1]["step"] / 560
    t = lambda s: s / k  # noqa: E731
    r = base(ctx, "a100-train-5", "char-LM run 9 (lr 3e-3, seed 7)", "python train.py --lr 3e-3 --seed 7", "healthy", 17, k)
    r.update(loss=series(tr, t), val=[[round(t(x["step"]), 1), round(x["val_loss"], 3)] for x in ev if t(x["step"]) <= NIGHT],
             checkpoints=ckpts(ctx, "relu0003_s7", "relu", t, NIGHT, last=3))
    runs.append(r)

    # 6 ── slow drift: val loss rises for hours (AI unsure -> notify only), later passes chance (-> pause) ─────
    L, tr, ev = load(ctx, "tanh003")
    k = tr[-1]["step"] / NIGHT
    t = lambda s: s / k  # noqa: E731
    r = base(ctx, "a100-train-6", "char-LM run 4 (tanh, lr 0.03)", "python train.py --act tanh --lr 0.03", "drift", 122, k)
    r.update(loss=series(tr, t), val=[[round(t(x["step"]), 1), round(x["val_loss"], 3)] for x in ev if t(x["step"]) <= NIGHT],
             checkpoints=ckpts(ctx, "tanh003", "tanh", t, NIGHT))
    vs = [x["val_loss"] for x in ev]
    rise3 = next(i for i in range(3, len(vs)) if vs[i] > vs[i - 1] > vs[i - 2] > vs[i - 3])
    m1 = round(t(ev[rise3]["step"]), 1)
    on = stuck_onset(tr, CH)
    m2 = round(t(on) + STUCK_MIN, 1)
    r["flags"] += [{"minute": m1, "rule": "val_rising", "ai": "drift_unsure",
                    "detail": f"validation loss rose 3 evals in a row ({' → '.join(f'{v:.2f}' for v in vs[rise3 - 3:rise3 + 1])})"},
                   {"minute": m2, "rule": "stuck_at_chance", "ai": "drift_failed",
                    "detail": f"smoothed loss ≥ {CH - BAND:.2f} for {STUCK_MIN} min (chance level {CH:.2f})"}]
    r["onset"] = round(t(on), 1)
    c = chosen_ckpt(r["checkpoints"], m2 + 1)
    assert c["step"] == 10000, c  # the fix run below resumed from this checkpoint
    r["fix"] = {"from": "--lr 0.03", "to": "--lr 3e-3 --resume ckpt/step_10000.pt", "val": fix_val(ctx, "tanh003_fix"),
                "why": "Validation loss has risen at every eval since step 5000 while the learning rate warmed up past ~0.004."}
    runs.append(r)

    # 7 ── healthy, but the engineer's sleep budget cap is reached ────────────────────────────────────────────
    L, tr, ev = load(ctx, "relu0003_s11")
    k = tr[-1]["step"] / 560
    t = lambda s: s / k  # noqa: E731
    r = base(ctx, "a100-train-7", "char-LM run 10 (lr 3e-3, seed 11)", "python train.py --lr 3e-3 --seed 11", "budget", 102, k)
    r.update(loss=series(tr, t), val=[[round(t(x["step"]), 1), round(x["val_loss"], 3)] for x in ev if t(x["step"]) <= NIGHT],
             checkpoints=ckpts(ctx, "relu0003_s11", "relu", t, NIGHT), default_cap=150)
    runs.append(r)

    # 8 ── collapses too, but the engineer locked it "do not kill" (deadline run) ────────────────────────────
    L, tr, ev = load(ctx, "relu01_s5")
    k = tr[-1]["step"] / 560
    t = lambda s: s / k  # noqa: E731
    on = stuck_onset(tr, CH)
    r = base(ctx, "a100-train-8", "char-LM run 11 (lr 0.1, seed 5)", "python train.py --lr 0.1 --seed 5", "collapse_locked", 173, k)
    r.update(loss=series(tr, t), val=[[round(t(x["step"]), 1), round(x["val_loss"], 3)] for x in ev if t(x["step"]) <= NIGHT],
             checkpoints=ckpts(ctx, "relu01_s5", "relu", t, NIGHT), onset=round(t(on), 1), default_lock=True)
    r["flags"].append({"minute": round(t(on) + STUCK_MIN, 1), "rule": "stuck_at_chance", "ai": "collapse",
                       "detail": f"smoothed loss ≥ {CH - BAND:.2f} for {STUCK_MIN} min (chance level {CH:.2f})"})
    c = chosen_ckpt(r["checkpoints"], t(on) + STUCK_MIN + 1)
    r["fix"] = {"from": "--lr 0.1", "to": f"--lr 3e-3 --resume ckpt/{c['file']}",
                "why": "Same failure as a100-train-2: the learning rate warmed up too high."}
    r["lr_at_rise"] = next(x for x in tr if x["step"] >= c["step"])["lr"]
    runs.append(r)

    out = {
        "night": {"start": "10:14 PM", "minutes": NIGHT, "price_hr": PRICE_HR,
                  "price_note": "AWS p4de.24xlarge (8x A100 80GB) on-demand, us-east-1, after AWS's June 2025 P4/P5 price cut. Check aws.amazon.com/ec2/pricing before quoting."},
        "chance_loss": round(CH, 3),
        "rules": {"chance_band": BAND, "stuck_min": STUCK_MIN, "silent_min": SILENT_MIN, "idle_pct": IDLE_PCT,
                  "idle_min": IDLE_MIN, "healthy_dead_pct_max": 1.0, "health_tol": HEALTH_TOL, "min_confidence": 0.8},
        "philly_stats": {**ctx.stats, "overnight": {"jobs": 154, "idle_hour_jobs": 87, "idle_minute_share": 0.295,
                                                     "robust_jobs": 140, "robust_idle_hour_jobs": 73,
                                                     "robust_idle_minute_share": 0.246}},
        "runs": runs,
    }
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", a.out, Path(a.out).stat().st_size, "bytes")
    for r in runs:
        fl = ", ".join(f"{hm(f['minute'])} {f['rule']}" for f in r["flags"]) or "none"
        ck = r["checkpoints"]
        print(f"{r['id']:13s} {r['story']:16s} {r['steps_per_min']:7.2f} st/min  GPU: Philly {r['philly']['jobid'][-5:]} "
              f"({r['philly']['status']})  flags: {fl}  ckpts: {len(ck)}")


if __name__ == "__main__":
    main()
