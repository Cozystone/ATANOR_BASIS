"""Gate 1 worlds: a stream in which the hidden law changes without notice.

Each tick: input x (unit vector, N numbers), the learner predicts y, then sees y.
A life stays inside one family. What the laws of a family share differs between families:
  subspace   every law lies in the same hidden 4-dimensional subspace
  sparse     the same 6 inputs matter in every law
  stats      observation noise and how often laws change are fixed for the life (and differ between lives)
  features   every law is a linear mix of the same 8 hidden nonlinear features
  none       nothing in the content of laws is shared (noise 0); only the change statistics and input statistics are

In every family y has variance about 1 and, seen from raw x, the law has total prior variance N, so a
structure-blind learner starts equally calibrated everywhere. Evaluator only: law index, position, features.
"""

import numpy as np

N, K = 32, 32
FAMILIES = ("subspace", "sparse", "stats", "features", "none")


class World:
    def __init__(self, family, seed, laws=2000):
        self.family, self.seed, self.laws = family, int(seed), laws
        r = np.random.default_rng([self.seed, FAMILIES.index(family), 1])
        self.noise, self.span = 0.05, (40, 160)
        if family == "subspace":
            self.U = np.linalg.qr(r.normal(size=(N, 4)))[0]
        if family == "sparse":
            self.S = np.sort(r.choice(N, 6, replace=False))
        if family == "stats":
            self.noise = float(np.exp(r.uniform(np.log(0.1), np.log(1.0))))
            mean = float(np.exp(r.uniform(np.log(80), np.log(320))))
            self.span = (int(0.5 * mean), int(1.5 * mean))
        if family == "features":
            self.V = 2.0 * r.normal(size=(8, N))
            probe = r.normal(size=(4096, N))
            probe /= np.linalg.norm(probe, axis=1, keepdims=True)
            self.scale = 1.0 / np.sqrt((np.tanh(probe @ self.V.T) ** 2).sum(1).mean())
        if family == "none":
            self.noise = 0.0

    def features(self, X):
        """The coordinates in which the family's laws are plain linear with prior N(0, I). Evaluator only."""
        if self.family == "subspace":
            return X @ self.U * np.sqrt(N / 4)
        if self.family == "sparse":
            return X[:, self.S] * np.sqrt(N / 6)
        if self.family == "features":
            return np.tanh(X @ self.V.T) * self.scale
        return X

    def life(self):
        r = np.random.default_rng([self.seed, FAMILIES.index(self.family), 2])
        lengths = r.integers(self.span[0], self.span[1] + 1, size=self.laws)
        T = int(lengths.sum())
        X = r.normal(size=(T, N))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        F = self.features(X)
        law = np.repeat(np.arange(self.laws), lengths)
        pos = np.concatenate([np.arange(n) for n in lengths])
        theta = r.normal(size=(self.laws, F.shape[1]))
        Y = (F * theta[law]).sum(1) + self.noise * r.normal(size=T)
        return dict(X=X, Y=Y, F=F, law=law, pos=pos, lengths=lengths)


def first_contacts(err2, life):
    """Per law: summed squared error over its first K ticks."""
    keep = life["pos"] < K
    return np.bincount(life["law"][keep], weights=err2[keep], minlength=len(life["lengths"]))
