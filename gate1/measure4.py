"""The second-order control (controls5) on the five families and the feature-shape variants (2026-12-19).

    python measure4.py        # lives of 2000 laws; settings compared on initialisations 1-6, reported on 11-16

The tuning lives of measure.py (500 laws) are too short for a statistic in 560 dimensions to settle, so the setting
is chosen here on full-length lives with other initialisations: lowest mean of (mature loss / ideal loss) over all
worlds. Hazard is fixed at the value chosen for the run-length control (0.01).
"""

import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from worlds import World, FAMILIES
from worlds2 import World2, KINDS
from ideal import regress
from measure import late
import controls5

OUT = Path(__file__).with_name("out")
EDGES = (2.0, 3.0)
WORLDS = [("family", f) for f in FAMILIES] + [("kind", k) for k in KINDS[1:]]


def task(a):
    (sort, name), seed = a
    t0 = time.time()
    w = World(name, seed, 2000) if sort == "family" else World2(name, seed, 2000)
    L = w.life()
    living = np.zeros(len(L["Y"]), bool)
    row = dict(world=name if sort == "family" else "features:" + name, seed=seed,
               ideal=late(regress(L["F"], L["Y"], L["pos"], w.noise), L)[0], edges={})
    for edge in EDGES:
        keep = {}
        m, curve, tenths = late(controls5.quad_heads(L, living, 0.01, edge, keep=keep), L)
        row["edges"][str(edge)] = dict(life=m, tenths=tenths, rank=float(np.mean(keep["ranks"][-len(keep["ranks"]) // 5:])))
    row["seconds"] = round(time.time() - t0)
    return row


if __name__ == "__main__":
    jobs = [(w, s) for w in WORLDS for s in list(range(1, 7)) + list(range(11, 17))]
    rows = []
    with ProcessPoolExecutor(max_workers=15) as pool:
        for r in pool.map(task, jobs):
            rows.append(r)
            print("measured", r["world"], r["seed"], r["seconds"], "s", round(r["ideal"], 2),
                  {e: (round(v["life"], 2), round(v["rank"], 1)) for e, v in r["edges"].items()}, flush=True)
            (OUT / "quad.json").write_text(json.dumps(rows, indent=1) + chr(10))
    tune = [r for r in rows if r["seed"] < 10]
    score = {e: float(np.mean([r["edges"][e]["life"] / r["ideal"] for r in tune])) for e in map(str, EDGES)}
    best = min(score, key=score.get)
    print("chosen on initialisations 1-6:", best, score)
    print("| world | ideal | control | rank | first tenth | last tenth |")
    for _, name in WORLDS:
        s = [r for r in rows if r["seed"] > 10 and r["world"].split(":")[-1] == name]
        v = [r["edges"][best] for r in s]
        print(f"| {s[0]['world']} | {np.mean([r['ideal'] for r in s]):.2f} | {np.mean([x['life'] for x in v]):.2f} |"
              f" {np.mean([x['rank'] for x in v]):.1f} | {np.mean([x['tenths'][0] for x in v]):.1f} | {np.mean([x['tenths'][-1] for x in v]):.1f} |")
