"""Post hoc paired shock diagnostic. Only the evaluator sees world internals."""
import sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from plastic_measure import VARIANT, HERE, ProcessPoolExecutor, World, np, json, predict, first_contacts, FAMILIES


def probe(seed):
    w = World('features', seed)
    d = w.life()
    X, Y, law = d['X'], d['Y'], d['law']
    rng = np.random.default_rng([seed, FAMILIES.index(w.family), 2])
    assert np.array_equal(rng.integers(40, 161, w.laws), d['lengths'])
    rng.normal(size=X.shape)
    theta = rng.normal(size=(w.laws, d['F'].shape[1]))
    expected = (d['F']*theta[law]).sum(1) + w.noise*rng.normal(size=len(Y))
    np.testing.assert_allclose(Y, expected)
    out = predict(X, Y,compress=VARIANT=="compressed")
    saved = json.loads((HERE/f'results/{VARIANT}/paired/features_{seed}.json').read_text())
    np.testing.assert_allclose(first_contacts((Y-out[:,0])**2, d), saved['methods']['net']['losses'])
    rows = []
    for t in np.flatnonzero(d['pos']==0)[-400::25]:
        i = law[t]
        alt = Y[:t+3].copy()
        alt[t+1:] += d['F'][t+1:t+3] @ (theta[i-1]-theta[i])
        other = predict(X[:t+3], alt,compress=VARIANT=="compressed")
        np.testing.assert_allclose(other[t], out[t])
        rows.append(dict(seed=seed, law=int(i), persistent=out[t:t+3,1].tolist(),
                         impulse=other[t:t+3,1].tolist()))
    return rows


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows = sum(pool.map(probe,range(11,17)), [])
    (HERE/'results'/VARIANT/'shock.json').write_text(json.dumps(rows,allow_nan=False))
    for key in ('persistent','impulse'):
        p = np.array([r[key] for r in rows])
        print(key,len(rows),(p>=.5).sum(0),p.mean(0))
