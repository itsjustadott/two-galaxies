# Two galaxies, 177 lines

The code from the Just a Dot video **"I Wrote 177 Lines of Code and Destroyed Two Galaxies"**.
Everything follows from one rule: gravity.

| File | What it does |
|---|---|
| `step1_two_dots.py` | Two dots pull on each other. |
| `step2_orbit.py` | One light star circles a heavy one. |
| `step3_thousand_stars.py` | A thousand stars, first in plain Python, then with one line that makes it much faster. |
| `galaxy.py` | The full simulation: builds two galaxies and lets them collide. 177 lines. |

## How to run it

You need [Python 3](https://www.python.org/downloads/). Then, in a terminal, in this folder:

```
pip install -r requirements.txt
python step1_two_dots.py
python step2_orbit.py
python step3_thousand_stars.py
python galaxy.py
```

The step files print numbers. They do not open a window.

`galaxy.py` is the slow one: about half an hour on the 4-core machine I tested it on. Yours may be faster or slower.
It prints nothing while it works. At the end it saves about 860 MB to `collision.npy`,
and it needs 2 to 3 GB of free memory.
For a quick try, change both `60_000` values near the bottom to `5_000` (about 2 minutes).

To make both galaxies spin the other way: `python galaxy.py --flip`

## See the result

`collision.npy` holds 600 snapshots of the star positions. This draws one of them:

```
pip install matplotlib
```

```python
import numpy as np
import matplotlib.pyplot as plt

frames = np.load("collision.npy", mmap_mode="r")   # (snapshot, star, xyz)
p = frames[200]                                     # try any number from 0 to 599
plt.figure(figsize=(8, 8), facecolor="black")
plt.scatter(p[:, 0], p[:, 1], s=0.1, c="white", linewidths=0)
plt.axis("equal")
plt.axis("off")
plt.show()
```

The code that drew the video itself (camera, colors, text) is not included here.

## What is simplified

- Each dot stands for a small piece of a galaxy, not a single real star.
- There are only stars and dark matter. Real spiral galaxies also contain gas.
- Distant stars are grouped together (the Barnes-Hut method, 1986), so the answer is slightly approximate.
- The units are made up to keep the numbers simple (`G = 1`).
