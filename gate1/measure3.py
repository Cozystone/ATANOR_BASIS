"""Checks of Astra's adaptive reader and plastic reader on this bench (2026-12-19).

    python measure3.py <checkout of codex/astra-adaptive-reader> repro      # the five families, lives 11-16
    python measure3.py <checkout of codex/astra-adaptive-reader> variants   # the feature family with other shapes

Astra's code is imported from the given checkout (commit dee6a0d), not copied here. Scored by measure.late.
  astra plastic     gate1/astra/plastic.py, predict(mode "net", compress=True): the final model (reported 6.40)
  astra reader      gate1/astra/reader.py, predict(mode "net"): the model before feature learning (reported 13.66)
  astra linear      the same with the divisive normalisation off (reported 14.65)
"""

import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from worlds import World, FAMILIES
from worlds2 import World2, KINDS
from ideal import regress, run_length
from controls import METHODS
import controls2, controls3, controls4  # noqa: registers the controls
from measure import late, SHOWN

OUT = Path(__file__).with_name("out")
CONTROLS = ("cross prior + noise, 32 lags", controls4.NAME)


def astra(root, name):
    path = str(Path(root) / "gate1" / "astra")
    if path not in sys.path:
        sys.path.append(path)                    # appended: this folder's own modules keep priority
    return importlib.import_module(name)


def cell(err, L):
    m, curve, tenths = late(err, L)
    return dict(life=m, curve=[float(curve[p]) for p in SHOWN], tenths=tenths, all_ticks=float(err.mean()))


def task(a):
    root, kind, seed, chosen, family = a
    t0 = time.time()
    w = World2(kind, seed, 2000) if family is None else World(family, seed, 2000)
    L = w.life()
    X, Y = L["X"], L["Y"]
    living = np.zeros(len(Y), bool)
    row = dict(family=family or "features:" + kind, seed=seed, methods={})
    row["ideal"] = cell(regress(L["F"], Y, L["pos"], w.noise), L)
    row["ideal_unknown"] = cell(run_length(L["F"], Y, w.noise, w.span), L)
    plastic, reader = astra(root, "plastic"), astra(root, "reader")
    out, Q, W, gain = plastic._stream(X, Y, 6, True, .003, living, True)
    row["methods"]["astra plastic"] = cell((Y - out[:, 0]) ** 2, L)
    row["methods"]["astra plastic"]["rank"] = float(out[L["law"] >= 1600, 3].mean())
    if hasattr(w, "V"):                                                  # how well the learned units match the hidden ones
        true = w.V / np.linalg.norm(w.V, axis=1, keepdims=True)
        got = (Q @ W).T
        got /= np.linalg.norm(got, axis=1, keepdims=True) + 1e-12
        row["methods"]["astra plastic"]["match"] = np.abs(true @ got.T).max(1).tolist()
    for mode in ("net", "linear"):
        o = reader.predict(X, Y, mode)
        row["methods"]["astra reader" if mode == "net" else "astra linear"] = cell((Y - o[:, 0]) ** 2, L)
    for name in CONTROLS:
        fn, grid = METHODS[name]
        row["methods"][name] = cell(fn(L, living, **grid[chosen[name]]), L)
    row["seconds"] = round(time.time() - t0)
    return row


if __name__ == "__main__":
    root, mode = sys.argv[1], sys.argv[2]
    chosen = {k: v["cfg"] for k, v in json.loads((OUT / "chosen.json").read_text()).items()}
    if mode == "repro":
        jobs = [(root, None, s, chosen, f) for f in FAMILIES for s in range(11, 17)]
    else:
        jobs = [(root, k, s, chosen, None) for k in KINDS[1:] for s in range(11, 17)]
    _x, _y = np.eye(3), np.ones(3)                # compile once here, so the workers only read the cache
    astra(root, "plastic")._stream(_x, _y, 6, True, .003, np.zeros(3, bool), True)
    astra(root, "reader").predict(_x, _y, "net")
    rows = []
    with ProcessPoolExecutor(max_workers=15) as pool:
        for r in pool.map(task, jobs):
            rows.append(r)
            print("measured", r["family"], r["seed"], r["seconds"], "s", {k: round(v["life"], 2) for k, v in r["methods"].items()},
                  "ideal", round(r["ideal"]["life"], 2), flush=True)
            (OUT / f"astra_{mode}.json").write_text(json.dumps(rows, indent=1) + chr(10))
    fams = sorted({r["family"] for r in rows}, key=[r["family"] for r in rows].index)
    names = ["ideal", "ideal_unknown"] + list(rows[0]["methods"])
    print("| family | " + " | ".join(names) + " |")
    for f in fams:
        s = [r for r in rows if r["family"] == f]
        vals = [np.mean([(r[n] if n in r else r["methods"][n])["life"] for r in s]) for n in names]
        print(f"| {f} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
