"""Step 3: every star pulls on every other star. Slow, then one line faster."""
import time
import numpy as np
from numba import njit

SOFT = 0.25

def pull(dx, dy, dz, mass):
    r2 = dx*dx + dy*dy + dz*dz + SOFT*SOFT
    f = mass / (r2 * r2**0.5)
    return f*dx, f*dy, f*dz

def gravity(pos, mass, acc):
    n = len(pos)
    for i in range(n):
        for j in range(n):
            if i != j:
                fx, fy, fz = pull(pos[j][0] - pos[i][0], pos[j][1] - pos[i][1],
                                  pos[j][2] - pos[i][2], mass)
                acc[i][0] += fx
                acc[i][1] += fy
                acc[i][2] += fz
    return acc

if __name__ == "__main__":
    n, mass = 1000, 0.02
    pos = np.random.default_rng(5).normal(size=(n, 3))
    t = time.perf_counter()
    slow = gravity(pos.tolist(), mass, [[0.0]*3 for _ in range(n)])
    slow_time = time.perf_counter() - t
    print("plain Python:", round(slow_time, 3), "seconds per frame")

    pull = njit(pull)              # the same as writing @njit above each function
    gravity = njit(gravity)
    gravity(pos, mass, np.zeros((n, 3)))      # the first call also translates the code
    t = time.perf_counter()
    for _ in range(20):
        fast = gravity(pos, mass, np.zeros((n, 3)))
    fast_time = (time.perf_counter() - t) / 20
    print("with @njit:  ", round(fast_time, 4), "seconds per frame")
    print("about", round(slow_time / fast_time), "times faster")
    print("same answer: ", np.allclose(slow, fast))
