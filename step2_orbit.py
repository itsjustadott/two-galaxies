"""Step 2: one heavy star, one light star, one perfect speed."""
import numpy as np
from math import sqrt

G, M, dt = 1.0, 9.0, 0.03
pos = np.array([3.0, 0.0])

r = sqrt(pos @ pos)
pull = G * M / r**2
speed = sqrt(pull * r)
vel = np.array([0.0, speed])

for step in range(4000):
    r = sqrt(pos @ pos)
    pull = -G * M / r**2 * pos/r
    vel += pull * dt       # speed first
    pos += vel * dt        # then position
    if step % 400 == 0:
        print(step, "distance", round(sqrt(pos @ pos), 3))
