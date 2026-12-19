"""Gate 1 pre-measurement: how far do known methods already go? No candidate is run here.

    python measure.py tune      # one setting per method, chosen on tuning lives (500 laws, initialisations 1-6)
    python measure.py final     # measured on other lives (2000 laws, initialisations 11-16), living and reset copy
    python measure.py table     # print the table from the saved results

A method gets ONE setting for all families (the individual is never told the family): the one with the lowest
mean of (mature loss / ideal loss) over the judged open families.
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from worlds import World, FAMILIES, K, first_contacts
from ideal import regress, run_length, GUESS
from controls import METHODS, STATE
from controls2 import SEEDED
import controls3  # registers the subspace expansion controls
import controls4  # registers the run-length reader control

OUT = Path(__file__).with_name("out")
JUDGED = ("subspace", "sparse", "features", "none")
SHOWN = (0, 1, 2, 4, 8, 16, 31)


def late(err2, L):
    """Mean first-K loss per law over the last fifth of the life, and the mean loss at each position there."""
    laws = len(L["lengths"])
    cut = int(0.8 * laws)
    per = first_contacts(err2, L)
    keep = (L["law"] >= cut) & (L["pos"] < K)
    curve = np.bincount(L["pos"][keep], weights=err2[keep], minlength=K) / (laws - cut)
    tenths = [float(per[laws * i // 10:laws * (i + 1) // 10].mean()) for i in range(10)]
    return float(per[cut:].mean()), curve, tenths


def tune_task(a):
    family, seed, names = a
    L = World(family, seed, 500).life()
    rs = np.zeros(len(L["Y"]), bool)
    ideal = late(regress(L["F"], L["Y"], L["pos"], World(family, seed, 500).noise), L)[0]
    rows = []
    for name in names:
        fn, grid = METHODS[name]
        for i, cfg in enumerate(grid):
            kw = dict(cfg, seed=seed) if name in SEEDED else cfg
            rows.append(dict(method=name, cfg=i, family=family, seed=seed, ratio=late(fn(L, rs, **kw), L)[0] / ideal))
    return rows


def final_task(a):
    family, seed, chosen = a
    t0 = time.time()
    w = World(family, seed, 2000)
    L = w.life()
    living, reset = np.zeros(len(L["Y"]), bool), L["pos"] == 0
    row = dict(family=family, seed=seed, noise=w.noise, span=w.span, methods={})
    for key, err in (("ideal", regress(L["F"], L["Y"], L["pos"], w.noise)),
                     ("ideal_unknown", run_length(L["F"], L["Y"], w.noise, w.span)),
                     ("blind_newborn", regress(L["X"], L["Y"], L["pos"], GUESS))):
        m, curve, tenths = late(err, L)
        row[key] = dict(loss=m, curve=[float(curve[p]) for p in SHOWN], all_ticks=float(err.mean()))
    if family == "stats":            # room without telling anyone the changes: fixed default guesses against the true statistics
        row["blind_unknown"] = dict(all_ticks=float(run_length(L["X"], L["Y"], GUESS, (40, 160)).mean()))
    for name, i in chosen.items():
        fn, grid = METHODS[name]
        kw = dict(grid[i], seed=seed) if name in SEEDED else grid[i]
        e_life, e_reset = fn(L, living, **kw), fn(L, reset, **kw)
        m, curve, tenths = late(e_life, L)
        row["methods"][name] = dict(life=m, reset=late(e_reset, L)[0], curve=[float(curve[p]) for p in SHOWN],
                                    tenths=tenths, all_ticks=float(e_life.mean()))
    row["seconds"] = round(time.time() - t0)
    return row


def choose(rows):
    chosen = {}
    for name in METHODS:
        sel = [r for r in rows if r["method"] == name and r["family"] in JUDGED]
        if not sel:
            continue
        score = {}
        for i in sorted({r["cfg"] for r in sel}):
            score[i] = float(np.mean([np.mean([r["ratio"] for r in sel if r["cfg"] == i and r["family"] == f]) for f in JUDGED]))
        score = {i: v if np.isfinite(v) else float("inf") for i, v in score.items()}      # a setting that diverged loses
        best = min(score, key=score.get)
        chosen[name] = dict(cfg=best, setting=METHODS[name][1][best], score=score[best], tried=len(score))
    return chosen


def table(rows):
    print("| family | ideal | ideal, changes unknown | blind newborn | room |")
    print("|---|---:|---:|---:|---:|")
    for f in FAMILIES:
        s = [r for r in rows if r["family"] == f]
        a, u, b = (np.mean([r[k]["loss"] for r in s]) for k in ("ideal", "ideal_unknown", "blind_newborn"))
        print(f"| {f} | {a:.2f} | {u:.2f} | {b:.2f} | x{b / a:.1f} |")
    s = [r for r in rows if r["family"] == "stats" and "blind_unknown" in r]
    if s:
        a, b = np.mean([r["ideal_unknown"]["all_ticks"] for r in s]), np.mean([r["blind_unknown"]["all_ticks"] for r in s])
        print(f"stats, nobody told the changes, loss per tick: knows the statistics {a:.3f}, default guesses {b:.3f}, room x{b / a:.2f}")
        for name in s[0]["methods"]:
            print(f"   {name}: living {np.mean([r['methods'][name]['all_ticks'] for r in s]):.3f}")
    print()
    print("| family | method | mature loss | reset copy | G | / ideal | first guess | after 1 | after 4 | after 16 | lives growing |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for f in FAMILIES:
        s = [r for r in rows if r["family"] == f]
        ideal = np.mean([r["ideal"]["loss"] for r in s])
        for name in s[0]["methods"]:
            life = np.mean([r["methods"][name]["life"] for r in s])
            reset = np.mean([r["methods"][name]["reset"] for r in s])
            curve = np.mean([r["methods"][name]["curve"] for r in s], axis=0)
            g = (reset - life) / (reset - ideal) if reset - ideal > 0.5 * ideal else float("nan")
            grew = sum(r["methods"][name]["life"] < r["methods"][name]["reset"] for r in s)
            print(f"| {f} | {name} | {life:.2f} | {reset:.2f} | {g:.2f} | x{life / ideal:.1f} | {curve[0]:.3f} | {curve[1]:.3f} |"
                  f" {curve[3]:.3f} | {curve[5]:.3f} | {grew}/{len(s)} |")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    mode = sys.argv[1]
    if mode == "tune":
        names = sys.argv[2:] or [n for n in METHODS if n != "gru"]
        seeds = (1, 2, 3) if names == ["gru"] else range(1, 7)
        jobs = [(f, s, names) for f in FAMILIES for s in seeds]
        rows = []
        with ProcessPoolExecutor(max_workers=15) as pool:
            for r in pool.map(tune_task, jobs):
                rows += r
                print("tuned", r[0]["family"], r[0]["seed"], flush=True)
        path = OUT / "tune.json"
        old = [r for r in json.loads(path.read_text()) if r["method"] not in names] if path.exists() else []
        path.write_text(json.dumps(old + rows) + chr(10))
        chosen = choose(old + rows)
        (OUT / "chosen.json").write_text(json.dumps(chosen, indent=1) + chr(10))
        for k, v in chosen.items():
            print(k, v, flush=True)
    if mode == "final":
        chosen = {k: v["cfg"] for k, v in json.loads((OUT / "chosen.json").read_text()).items()}
        jobs = [(f, s, chosen) for f in FAMILIES for s in range(11, 17)]
        rows = []
        with ProcessPoolExecutor(max_workers=15) as pool:
            for r in pool.map(final_task, jobs):
                rows.append(r)
                print("measured", r["family"], r["seed"], r["seconds"], "s", flush=True)
                (OUT / "premeasure.json").write_text(json.dumps(rows, indent=1) + chr(10))
        table(rows)
    if mode == "table":
        table(json.loads((OUT / "premeasure.json").read_text()))
