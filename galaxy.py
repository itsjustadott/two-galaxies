"""Two galaxies, one rule. Everything here follows from gravity."""
import sys
import numpy as np
from numba import njit, prange

G = 1.0          # strength of gravity
SOFT = 0.08      # softening: gravity stops growing below this distance
THETA = 0.7      # how far is "far enough" to group stars together
DT = 0.05        # one time step

# ---------- the rule ----------

@njit(fastmath=True)
def pull(dx, dy, dz, mass):
    r2 = dx*dx + dy*dy + dz*dz + SOFT*SOFT
    f = G * mass / (r2 * np.sqrt(r2))
    return f*dx, f*dy, f*dz

# ---------- the tree: boxes inside boxes ----------

@njit
def build_tree(pos, mass):
    n = len(pos)
    child = np.full((3*n, 8), -1, np.int64)    # -1 empty, >=n box, else star
    center = np.zeros((3*n, 3))
    half = np.zeros(3*n)
    half[0] = np.abs(pos).max() * 1.001
    boxes = 1
    for i in range(n):
        b = 0
        while True:
            k = 0
            for a in range(3):
                k |= (pos[i, a] > center[b, a]) << a
            c = child[b, k]
            if c == -1:                        # free spot: the star moves in
                child[b, k] = i
                break
            if c < n:                          # taken: split into smaller boxes
                new = boxes
                boxes += 1
                half[new] = half[b] / 2
                j = 0
                for a in range(3):
                    side = 1 if (k >> a) & 1 else -1
                    center[new, a] = center[b, a] + side*half[new]
                    j |= (pos[c, a] > center[new, a]) << a
                child[new, j] = c
                child[b, k] = n + new
                b = new
            else:
                b = c - n
    com = np.zeros((boxes, 3))                 # every box gets a total mass
    total = np.zeros(boxes)                    # and a center of mass
    for b in range(boxes - 1, -1, -1):
        for c in child[b]:
            if c == -1:
                continue
            m = mass[c] if c < n else total[c - n]
            p = pos[c] if c < n else com[c - n]
            total[b] += m
            com[b] += m * p
        com[b] /= total[b]
    return child[:boxes], com, total, (2*half[:boxes] / THETA)**2

@njit(parallel=True, fastmath=True)
def gravity(pos, mass):
    child, com, total, reach = build_tree(pos, mass)
    n = len(pos)
    acc = np.zeros((n, 3))
    for i in prange(n):
        x, y, z = pos[i]
        ax = ay = az = 0.0
        todo = np.empty(512, np.int64)
        todo[0] = 0
        k = 1
        while k > 0:
            k -= 1
            for c in child[todo[k]]:
                if c == -1 or c == i:
                    continue
                if c < n:                      # a single star
                    px, py, pz = pull(pos[c, 0]-x, pos[c, 1]-y, pos[c, 2]-z, mass[c])
                else:
                    b = c - n
                    dx, dy, dz = com[b, 0]-x, com[b, 1]-y, com[b, 2]-z
                    if dx*dx + dy*dy + dz*dz < reach[b]:
                        todo[k] = b            # too close: look inside the box
                        k += 1
                        continue
                    px, py, pz = pull(dx, dy, dz, total[b])   # far: one big star
                ax += px
                ay += py
                az += pz
        acc[i, 0], acc[i, 1], acc[i, 2] = ax, ay, az
    return acc

# ---------- building a galaxy ----------

def sphere(rng, r):
    v = rng.normal(size=(len(r), 3))
    return v / np.linalg.norm(v, axis=1)[:, None] * r[:, None]

def round_cloud(rng, n, total, scale, edge):
    """A ball of particles (Hernquist profile), dense inside, thin outside."""
    q = np.sqrt(rng.random(n) * (edge / (edge + scale))**2)
    return sphere(rng, scale * q / (1 - q)), np.full(n, total / max(n, 1))

def make_galaxy(n_stars, seed, halo=5.8, spin=1):
    rng = np.random.default_rng(seed)
    n_bulge, n_halo = n_stars // 6, int(n_stars * 0.7) if halo else 0

    r = rng.gamma(2.0, 1.0, n_stars - n_bulge)         # disk: thinner outside
    r = np.where(r > 6, 6 * rng.random(len(r))**0.5, r)
    a = rng.random(len(r)) * 2*np.pi
    disk = np.c_[r*np.cos(a), r*np.sin(a), rng.normal(0, 0.06, len(r))]
    bulge, m_bulge = round_cloud(rng, n_bulge, 0.25, 0.18, 2)
    dark, m_dark = round_cloud(rng, n_halo, halo, 4.0, 22)

    pos = np.vstack([disk, bulge, dark])
    mass = np.r_[np.full(len(r), 1.0 / len(r)), m_bulge, m_dark]
    acc = gravity(pos, mass)

    # the right sideways speed: v = sqrt(a * r)
    dist = np.linalg.norm(pos, axis=1)
    inward = -(acc * pos).sum(1) / dist
    v = np.sqrt(np.maximum(inward * dist, 0))
    vel = np.empty_like(pos)
    d = len(disk)
    vel[:d] = spin * v[:d, None] * np.c_[-np.sin(a), np.cos(a), 0*a]
    vel[:d] += rng.normal(0, 0.11, (d, 3)) * [1, 1, 0.5] * np.exp(-r / 4)[:, None]
    # round clouds do not spin: their stars fly in every direction
    vel[d:] = rng.normal(size=(len(pos) - d, 3)) * jeans(dist[d:], v[d:])[:, None]
    vel[d:] -= vel[d:].mean(0)
    return pos, vel, mass, np.arange(len(pos)) < n_stars

def jeans(dist, v):
    """Random speed that keeps a round cloud from collapsing."""
    return v / np.sqrt(np.clip(1.3 + dist / 3, 1.6, 3.4))

def tilt(p, x, z):
    cx, sx, cz, sz = np.cos(x), np.sin(x), np.cos(z), np.sin(z)
    R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ \
        np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return p @ R.T

# ---------- the loop ----------

def run(pos, vel, mass, steps, save, every=2):
    for step in range(steps):
        if step % every == 0:
            save(step, pos, vel)
        vel += gravity(pos, mass) * DT         # speed first
        pos += vel * DT                        # then position

# ---------- the collision ----------

def aim(A, B, gap, miss, speed=1.0):
    """Put B at a distance and let the two fall together. miss=0 is head-on."""
    M, share = A[2].sum() + B[2].sum(), B[2].sum() / (A[2].sum() + B[2].sum())
    v = np.sqrt(2 * G * M / gap) * speed
    side = v * np.sqrt(miss / gap)
    x = np.array([gap, 0, 0.0])
    w = np.array([-np.sqrt(v*v - side*side), side, 0])
    pos = np.vstack([A[0] - x*share, B[0] + x*(1 - share)])
    vel = np.vstack([A[1] - w*share, B[1] + w*(1 - share)])
    return pos, vel, np.r_[A[2], B[2]], np.r_[A[3], B[3]]

if __name__ == "__main__":
    spin = -1 if "--flip" in sys.argv else 1
    A, B = make_galaxy(60_000, 11, spin=spin), make_galaxy(60_000, 22, spin=spin)
    A = tilt(A[0], 0.35, 0.3), tilt(A[1], 0.35, 0.3), A[2], A[3]
    B = tilt(B[0], -0.5, 1.2), tilt(B[1], -0.5, 1.2), B[2], B[3]
    pos, vel, mass, star = aim(A, B, gap=20, miss=3)
    frames = []
    run(pos, vel, mass, 2400, lambda s, p, v: frames.append(p[star].astype("f4")), 4)
    np.save("collision.npy", np.array(frames))
