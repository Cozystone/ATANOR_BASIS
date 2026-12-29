import glob, collections
where = collections.defaultdict(set)
for pat in ('nursery/*.py', 'nursery/night/**/*.py', 'nursery/fast9/*.py', 'nursery/gates/*.py', 'nursery/body/*.py', 'life_home/**/*.py', 'mouth/*.py', 'maker/**/*.py', 'ga*/**/*.py', 'memory_seat/**/*.py', 'na_check/*.py'):
    for f in glob.glob(pat, recursive=True):
        try: t = open(f, encoding='utf-8', errors='ignore').read()
        except Exception: continue
        for ch in set(t):
            o = ord(ch)
            if 0x3130 <= o < 0x3190 or 0x3200 <= o < 0x3300 or 0x2460 <= o < 0x2500: where[ch].add(f.replace('\\', '/'))
for ch in sorted(where): print(ch, hex(ord(ch)), len(where[ch]), sorted(where[ch])[:3])
