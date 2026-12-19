"""Variants of the nonlinear family, to see how general a learner of the tanh family is. Evaluator side only.

Same seeds give the same hidden directions V, the same inputs and the same law coefficients as worlds.World
("features"); only the shape of the hidden features differs:
  tanh       the original family (unchanged)
  softsign   u / (1 + |u|)             another saturating odd function
  crelu      max(u, 0), centred         not symmetric: an odd part and an even part
  square     u * u, centred             even: no linear correlation between x and any feature
  wide       tanh, 16 features lying in the same 8-dimensional subspace (more features than dimensions)
Every feature is centred on its mean and the whole is scaled so that y has variance about 1, as in the original.
"""

import numpy as np
from worlds import World, N

KINDS = ("tanh", "softsign", "crelu", "square", "wide")
SHAPES = dict(tanh=np.tanh, wide=np.tanh, softsign=lambda u: u / (1 + np.abs(u)),
              crelu=lambda u: np.maximum(u, 0.0), square=lambda u: u * u)


class World2(World):
    def __init__(self, kind, seed, laws=2000):
        super().__init__("features", seed, laws)
        self.kind = kind
        if kind == "tanh":
            return
        r = np.random.default_rng([int(seed), KINDS.index(kind), 7])
        if kind == "wide":
            q = np.linalg.qr(self.V.T)[0]                                  # the same 8-dimensional subspace
            self.V = r.normal(size=(16, 8)) * np.sqrt(4.0 * N / 8) @ q.T   # rows as long as the original ones
        probe = r.normal(size=(16384, N))
        probe /= np.linalg.norm(probe, axis=1, keepdims=True)
        g = SHAPES[kind](probe @ self.V.T)
        self.mean = g.mean(0)
        self.scale = 1.0 / np.sqrt(((g - self.mean) ** 2).sum(1).mean())

    def features(self, X):
        if self.kind == "tanh":
            return super().features(X)
        return (SHAPES[self.kind](X @ self.V.T) - self.mean) * self.scale
