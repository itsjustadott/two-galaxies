"""Step 1: two dots and one rule. Run with SOFT = 0 to get the cannon."""
import numpy as np
from math import sqrt

G, SOFT, dt = 1.0, 0.3, 0.01

class Dot:
    def __init__(self, x, y, mass):
        self.pos, self.vel, self.mass = np.array([x, y]), np.zeros(2), mass

def attract(a, b):
    d = b.pos - a.pos
    r = sqrt(d @ d + SOFT**2)
    pull = G * b.mass / r**2
    a.vel += pull * d/r * dt

a, b = Dot(-3.0, 0.004, 4.0), Dot(3.0, -0.004, 4.0)
for step in range(1200):
    attract(a, b)
    attract(b, a)
    a.pos += a.vel * dt
    b.pos += b.vel * dt
    if step % 100 == 0:
        print(step, a.pos.round(3), b.pos.round(3))
