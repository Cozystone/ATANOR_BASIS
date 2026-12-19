"""Post hoc audit. Match axes only after completing each public life."""
from plastic_measure import VARIANT, HERE, World, np, json, first_contacts
from plastic import _stream
from scipy.optimize import linear_sum_assignment


def audit(seed):
    world = World("features", seed)
    d = world.life()
    X,Y = d["X"],d["Y"]
    out,Q,W,g = _stream(X,Y,6,True,.003,np.zeros(len(Y),np.bool_),VARIANT=="compressed")
    ref = json.loads((HERE/f"results/{VARIANT}/paired/features_{seed}.json").read_text())
    np.testing.assert_allclose(first_contacts((Y-out[:,0])**2,d),ref["methods"]["net"]["losses"])
    t=len(Y)//2
    alt=Y[:t+1].copy()
    alt[-1]+=100
    prefix=_stream(X[:t+1],alt,6,True,.003,np.zeros(t+1,np.bool_),VARIANT=="compressed")[0]
    np.testing.assert_allclose(prefix[:,0],out[:t+1,0],atol=1e-10)
    axes=world.V/np.linalg.norm(world.V,axis=1,keepdims=True)
    def match(B):
        c=np.abs(axes@B)
        i,j=linear_sum_assignment(-c)
        return c[i,j].tolist()
    return dict(seed=seed,learned=match(Q@W),basis=match(Q),gain=g[:W.shape[1]].tolist())


if __name__=="__main__":
    rows=[audit(s) for s in range(11,17)]
    (HERE/"results"/VARIANT/"audit.json").write_text(json.dumps(rows))
    for key in ("learned","basis"):
        a=np.array([r[key] for r in rows])
        print(key,a.shape,a.mean(),a.min(),a.mean(1))
