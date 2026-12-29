def edit(p, pairs):
    t = open(p, encoding='utf-8', newline='').read()
    for a, b in pairs:
        assert t.count(a) == 1, (p, t.count(a), a[:90]); t = t.replace(a, b)
    open(p, 'w', encoding='utf-8', newline='').write(t)
edit('called_lean.py', [("nights.own(ME + 'axes_one5.pt', NM, 1)", "nights.own(ME + 'axes_one5.pt', NM, 1, free=False)")])
edit('called_lean2.py', [("nights.own(ME + 'axes_one5.pt', NM, 1)", "nights.own(ME + 'axes_one5.pt', NM, 1, free=False)")])
edit('called_lean3.py', [("nights.own(ME + 'axes_one5.pt', NM, 1)", "nights.own(ME + 'axes_one5.pt', NM, 1, free=False)")])
edit('hold_check.py', [("nights.own(ME + 'axes_one5.pt', NM, M)", "nights.own(ME + 'axes_one5.pt', NM, M, free=False)")])
