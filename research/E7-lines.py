"""E7: reference values for the substrate contrast in the second world, same kind with unseen reliabilities (0.1 / 0.5 / 0.9)."""
import importlib.util
import torch
spec = importlib.util.spec_from_file_location("ladder", __file__.replace("E7-lines.py", "E6-ladder.py"))
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
gen = torch.Generator(device="cuda").manual_seed(7)
S = {rho: E.world2(rho, 8192, 1024, gen) for rho in (0.1, 0.5, 0.9)}
one = E.best_coef(S.values())
rows = {rho: (E.ladder(*S[rho], one), E.ladder(*S[rho], E.best_coef([S[rho]]))) for rho in S}
keys = ("always zero", "sense only (0.2 x)", "sense + both cues (fixed)", "sense + both cues, coefficient learned in life")
print("| predictor | " + " | ".join(f"rho {r}" for r in S) + " | mean |")
for k in keys:
    v = [rows[r][0][k] for r in S]
    print(f"| {k}, one coefficient for all | " + " | ".join(f"{a:.5f}" for a in v) + f" | {sum(v) / 3:.5f} |")
v = [rows[r][1]["sense + both cues (fixed)"] for r in S]
print("| sense + both cues, own coefficient per reliability | " + " | ".join(f"{a:.5f}" for a in v) + f" | {sum(v) / 3:.5f} |")
