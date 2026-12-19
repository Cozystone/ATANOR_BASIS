"""E3: how fast can the grammar of 05/06 be run on this PC's GPU?  No evolution, no selection: random newborn genomes only.

    python E3-speed.py

Grammar (05, encoding of 06): 8 compartments holding a total of 1, up to 24 lines. A line moves k * q[src] * g from src
to dst, where g is the contact value v or 1 - v; the contact is a compartment, the x sense, the y sense or a constant.
One observation = contact with x (lines touching y are closed), read the prediction sum(b * q), contact with y (lines
touching x are closed). Signed values are passed as (1 + v) / 2. Birth: 12 lines of strength 2048/32768, uniform
compartments, as in 06. The world is the one of 05: theta uniform in [-1, 1], replaced with probability 1/8 after each
observation; the observation is the true one with probability rho, else an independent uniform value.
Every population shares one stream (paired random numbers); populations differ.
"""

import time
import torch

CELLS, LINES = 8, 24


def newborn(n, gen, dev):
    src = torch.randint(0, CELLS, (n, LINES), generator=gen, device=dev)
    dst = (src + torch.randint(1, CELLS, (n, LINES), generator=gen, device=dev)) % CELLS      # never the source itself
    contact = torch.randint(0, CELLS + 3, (n, LINES), generator=gen, device=dev)                # 0-7 cells, 8 x, 9 y, 10 constant
    comp = torch.randint(0, 2, (n, LINES), generator=gen, device=dev).bool()
    k = torch.zeros(n, LINES, device=dev)
    k[:, :12] = 2048 / 32768
    b = torch.rand(n, CELLS, generator=gen, device=dev) * 2 - 1
    return src, dst, contact, comp, k, b


def stream(pops, T, rho, gen, dev):
    """x and y for every population, each (pops, T)."""
    x = torch.randint(0, 2, (pops, T), generator=gen, device=dev).float() * 2 - 1
    switch = torch.rand(pops, T, generator=gen, device=dev) < 1 / 8
    fresh = torch.rand(pops, T, generator=gen, device=dev) * 2 - 1
    theta = torch.empty(pops, T, device=dev)
    cur = torch.rand(pops, generator=gen, device=dev) * 2 - 1
    for t in range(T):
        theta[:, t] = cur
        cur = torch.where(switch[:, t], fresh[:, t], cur)
    real = torch.rand(pops, T, generator=gen, device=dev) < rho
    other = torch.rand(pops, T, generator=gen, device=dev) * 2 - 1
    return x, x * torch.where(real, theta, other)


def life(genome, x, y, per):
    """Runs every individual through its population's stream. Returns the mean squared prediction error of each."""
    src, dst, contact, comp, k, b = genome
    n, T = src.shape[0], x.shape[1]
    q = torch.full((n, CELLS), 1 / CELLS, device=src.device)
    loss = torch.zeros(n, device=src.device)
    one = torch.ones(n, 1, device=src.device)
    open_x, open_y = contact != CELLS + 1, contact != CELLS
    for t in range(T):
        xs = x[:, t].repeat_interleave(per).unsqueeze(1)
        ys = y[:, t].repeat_interleave(per).unsqueeze(1)
        for phase in (0, 1):
            vals = torch.cat([q, (1 + xs) / 2, (1 + ys) / 2, one], 1)
            g = vals.gather(1, contact)
            g = torch.where(comp, 1 - g, g)
            f = k * q.gather(1, src) * g * (open_x if phase == 0 else open_y)
            q = q.scatter_add(1, src, -f).scatter_add(1, dst, f)
            if phase == 0:
                loss += ((q * b).sum(1) - ys[:, 0]) ** 2
    return loss / T


if __name__ == "__main__":
    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(1)
    print(torch.cuda.get_device_name(0))
    for pops, per, T in ((128, 512, 256), (128, 512, 2048), (16, 256, 2048)):
        n = pops * per
        genome = newborn(n, gen, dev)
        x, y = stream(pops, T, 0.7, gen, dev)
        life(genome, x[:, :8], y[:, :8], per)
        torch.cuda.synchronize()
        t0 = time.time()
        loss = life(genome, x, y, per)
        torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"{n} individuals x {T} observations: {dt:.1f} s, {n * T / dt / 1e6:.1f} million observations/s, "
              f"{torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB")
