"""split_copies.py FILE OUTDIR BIRTH     (seat 기억, 12-30 10:45)  a file of many copies -> one file a copy, named so that the guard of its birth is found (c00_BIRTH_u0.pt ..)"""
import sys, os, torch; f, out, birth = sys.argv[1:4]; z = torch.load(f, map_location='cpu', weights_only=False); b = torch.load(sys.argv[4], map_location='cpu', weights_only=False) if len(sys.argv) > 4 else None; os.makedirs(out, exist_ok=True)
if b is not None: print('birth file', type(b).__name__, [(k, tuple(v.shape)) if torch.is_tensor(v) else (k, type(v).__name__) for k, v in (b.items() if isinstance(b, dict) else [])][:4], '| a copy', [(k, tuple(v.shape)) for k, v in z[0].items()][:4], '| names not in the birth file', [k for k in z[0] if k not in b][:5], '| names not in the copy', [k for k in b if k not in z[0]][:5])
for m, x in enumerate(z): torch.save(x, f'{out}/c{m:02d}_{birth}_u0.pt')
print(len(z), 'copies written to', out)
