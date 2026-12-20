import numpy as np, pathlib, json
from due_order import events
d = pathlib.Path(r"D:\claude-tmp\claude\s\103738729418\scratchpad\judge18"); rng = np.random.default_rng(5)
def ci(x):
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)]
    return f"{100*x.mean():+.2f} [{100*np.percentile(b,2.5):.2f}, {100*np.percentile(b,97.5):.2f}]"
Y = lambda t: np.load(d / f"{t}.npz")["y"].astype(float)
def reach(t):
    l = np.load(d / f"{t}.npz")["log"]; ix, tt, v, h = events(l); n = len(l)
    hit = np.bincount(ix, np.asarray(h).any(1), minlength=n); tot = np.bincount(ix, minlength=n)
    return hit, tot
def rci(a, b):
    (ha, ta), (hb, tb) = reach(a), reach(b); n = len(ha); f = lambda i: ha[i].sum()/ta[i].sum() - hb[i].sum()/tb[i].sum()
    bs = [f(rng.integers(0, n, n)) for _ in range(2000)]
    return f"{100*ha.sum()/ta.sum():.2f} vs {100*hb.sum()/tb.sum():.2f}: {100*f(np.arange(n)):+.2f} [{100*np.percentile(bs,2.5):.2f}, {100*np.percentile(bs,97.5):.2f}]"
print("COLOR survival", {a: round(100*Y(f"color_{a}").mean(), 2) for a in ("par_on","par_off","new_on","new_off","new_loop","graft_on")})
print(" reach new_on vs par_on", rci("color_new_on", "color_par_on")); print(" reach graft vs par", rci("color_graft_on", "color_par_on"))
for a, b in (("new_on","par_on"),("new_on","new_off"),("new_on","new_loop"),("new_off","par_off"),("graft_on","par_on"),("new_on","graft_on")):
    print(f" surv {a}-{b}", ci(Y(f"color_{a}")-Y(f"color_{b}")))
for law in ("place","time","order"):
    print(law.upper(), "new_on-par_on", ci(Y(f"{law}_new_on")-Y(f"{law}_par_on")), "| new_on-base", ci(Y(f"{law}_new_on")-Y(f"{law}_base")), "| on-off", ci(Y(f"{law}_new_on")-Y(f"{law}_new_off")), "| on-loop", ci(Y(f"{law}_new_on")-Y(f"{law}_new_loop")), "| carry-fresh", ci(Y(f"{law}_carry")-Y(f"{law}_fresh")))
print("LONG new_on-par_on", ci(Y("long_new_on")-Y("long_par_on")), "| on-off", ci(Y("long_new_on")-Y("long_new_off")), "| on-loop", ci(Y("long_new_on")-Y("long_new_loop")))
A = {t: np.load(d / f"switch_{t}.npz")["a"] for t in ("base","par_on","new_off","new_on")}
def ratio(t, col, i): a = A[t][i]; return a[a[:,0] > 0, col].mean()
n = len(A["base"])
for col, name in ((1, "refind within 96"), (2, "refind by end")):
    f = lambda i: ratio("new_off", col, i) - ratio("base", col, i); bs = [f(rng.integers(0, n, n)) for _ in range(4000)]
    print("SWITCH bare", name, f"{100*ratio('new_off',col,np.arange(n)):.2f} vs {100*ratio('base',col,np.arange(n)):.2f}: {100*f(np.arange(n)):+.2f} [{100*np.percentile(bs,2.5):.2f}, {100*np.percentile(bs,97.5):.2f}]")
print("SWITCH end survival new_on-par_on", ci(A["new_on"][:,3]-A["par_on"][:,3]), "| new_off-base", ci(A["new_off"][:,3]-A["base"][:,3]), "| new_on-new_off", ci(A["new_on"][:,3]-A["new_off"][:,3]), "| par_on-base", ci(A["par_on"][:,3]-A["base"][:,3]))
