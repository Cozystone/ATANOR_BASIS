"""Second pre-measurement: the stronger known methods, the subspace diagnostic and the repaired noise-family room.

    python measure.py tune "cross prior" "expansion" "expansion + cross prior"
    python measure2.py

Adds to out/premeasure.json (the first results are kept in out/premeasure_first.json).
"""

import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from worlds import World, FAMILIES, N
from ideal import run_length, GUESS
from controls import METHODS, rls
from controls2 import NEW, SEEDED, overlap
from measure import late, SHOWN, table

OUT = Path(__file__).with_name("out")


def task(a):
    family, seed, chosen, names = a
    t0 = time.time()
    w = World(family, seed, 2000)
    L = w.life()
    living, reset = np.zeros(len(L["Y"]), bool), L["pos"] == 0
    row, spreads = dict(family=family, seed=seed, methods={}, overlap={}), {}
    for name in names:
        fn, grid = METHODS[name]
        kw = dict(grid[chosen[name]], seed=seed) if name in SEEDED else dict(grid[chosen[name]])
        keep = {}
        e_life, e_reset = fn(L, living, keep=keep, **kw), fn(L, reset, **kw)
        m, curve, tenths = late(e_life, L)
        row["methods"][name] = dict(life=m, reset=late(e_reset, L)[0], curve=[float(curve[p]) for p in SHOWN],
                                    tenths=tenths, all_ticks=float(e_life.mean()))
        if keep.get("Q") is not None and family == "features":
            keep["diag"]["found"] = overlap(keep["Q"] @ keep["Q"].T, w.V.T)
        if "diag" in keep:
            row["methods"][name]["diag"] = keep["diag"]
        if name == "cross prior":
            spreads["cross prior"] = keep["S"]
    basis = dict(subspace=getattr(w, "U", None), sparse=np.eye(N)[:, w.S] if family == "sparse" else None,
                 features=w.V.T if family == "features" else None).get(family)
    if basis is not None and "cross prior" in names:
        keep = {}
        rls(L, living, keep=keep, **METHODS["learned prior"][1][chosen["learned prior"]])
        spreads["learned prior"] = keep["S"]
        row["overlap"] = {k: overlap(S, basis) for k, S in spreads.items()}
        row["overlap"]["chance"] = basis.shape[1] / N
    if family == "stats" and "cross prior" in names:
        row["blind_unknown"] = dict(all_ticks=float(run_length(L["X"], L["Y"], GUESS, (40, 160)).mean()))
    row["seconds"] = round(time.time() - t0)
    return row


if __name__ == "__main__":
    chosen = {k: v["cfg"] for k, v in json.loads((OUT / "chosen.json").read_text()).items()}
    if not (OUT / "premeasure_first.json").exists():
        shutil.copy(OUT / "premeasure.json", OUT / "premeasure_first.json")
    rows = json.loads((OUT / "premeasure.json").read_text())
    names = tuple(sys.argv[1:]) or NEW
    jobs = [(f, s, chosen, names) for f in FAMILIES for s in range(11, 17)]
    with ProcessPoolExecutor(max_workers=15) as pool:
        for r in pool.map(task, jobs):
            old = next(x for x in rows if x["family"] == r["family"] and x["seed"] == r["seed"])
            old["methods"].update(r["methods"])
            if r["overlap"]:
                old["overlap"] = r["overlap"]
            if "blind_unknown" in r:
                old["blind_unknown"] = r["blind_unknown"]
            print("measured", r["family"], r["seed"], r["seconds"], "s", r["overlap"], flush=True)
            (OUT / "premeasure.json").write_text(json.dumps(rows, indent=1) + chr(10))
    table(rows)
