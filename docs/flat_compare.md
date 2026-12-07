# Flat test track: divot vs twin-rail divot in sim

`research/flat_compare.py`: 16-arch level track from `scripts/build_flat.py`, tilted by hand (gravity tilted in
the sim). Fitted die: 16.16 mm, 5.342 g, edge 0.8000000008945003 mm, μ 0.66, contact
1.421 ms / 1.24. The die starts at rest in valley 0, centred, offset sideways or
turned.

![flat compare](renders/flat_compare.png)

| Track | Tilt | Start | Outcome | Speed, last 8 arches (mm/s) | Sideways at end (mm) | Yaw at end (°) | Max sideways (mm) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| divot | 0.5° | +0 mm, +0° | stalled (0/16) | nan | – | – | 0.00 |
| divot | 0.5° | +2 mm, +0° | stalled (0/16) | nan | – | – | 2.00 |
| divot | 0.5° | -2 mm, +0° | stalled (0/16) | nan | – | – | 2.00 |
| divot | 0.5° | +0 mm, +8° | stalled (1/16) | nan | – | – | 0.22 |
| divot | 0.5° | +0 mm, -8° | stalled (1/16) | nan | – | – | 0.22 |
| divot | 1° | +0 mm, +0° | stalled (0/16) | nan | – | – | 0.00 |
| divot | 1° | +2 mm, +0° | stalled (0/16) | nan | – | – | 2.00 |
| divot | 1° | -2 mm, +0° | stalled (0/16) | nan | – | – | 2.00 |
| divot | 1° | +0 mm, +8° | stalled (2/16) | nan | – | – | 0.24 |
| divot | 1° | +0 mm, -8° | stalled (2/16) | nan | – | – | 0.24 |
| divot | 1.5° | +0 mm, +0° | stalled (1/16) | nan | – | – | 0.01 |
| divot | 1.5° | +2 mm, +0° | stalled (1/16) | nan | – | – | 2.01 |
| divot | 1.5° | -2 mm, +0° | stalled (1/16) | nan | – | – | 2.00 |
| divot | 1.5° | +0 mm, +8° | stalled (9/16) | nan | – | – | 0.25 |
| divot | 1.5° | +0 mm, -8° | stalled (7/16) | nan | – | – | 0.26 |
| divot | 2° | +0 mm, +0° | finished (16/16) | 148 | +0.01 | -0.02 | 0.12 |
| divot | 2° | +2 mm, +0° | finished (16/16) | 141 | +0.01 | +0.14 | 2.01 |
| divot | 2° | -2 mm, +0° | finished (16/16) | 143 | -0.01 | -0.07 | 2.01 |
| divot | 2° | +0 mm, +8° | finished (16/16) | 179 | +0.01 | -0.01 | 0.55 |
| divot | 2° | +0 mm, -8° | finished (16/16) | 184 | +0.00 | -0.01 | 0.55 |
| divot | 3° | +0 mm, +0° | finished (16/16) | 269 | +0.00 | -0.00 | 0.03 |
| divot | 3° | +2 mm, +0° | finished (16/16) | 255 | +0.02 | -0.03 | 2.01 |
| divot | 3° | -2 mm, +0° | finished (16/16) | 255 | -0.02 | +0.03 | 2.01 |
| divot | 3° | +0 mm, +8° | finished (16/16) | 270 | +0.00 | -0.00 | 0.87 |
| divot | 3° | +0 mm, -8° | finished (16/16) | 273 | +0.00 | -0.00 | 0.87 |
| divot | 5° | +0 mm, +0° | finished (16/16) | 382 | +0.00 | -0.00 | 0.00 |
| divot | 5° | +2 mm, +0° | finished (16/16) | 364 | +0.00 | -0.00 | 2.00 |
| divot | 5° | -2 mm, +0° | finished (16/16) | 364 | +0.00 | -0.00 | 2.01 |
| divot | 5° | +0 mm, +8° | finished (16/16) | 371 | -0.01 | +0.01 | 1.14 |
| divot | 5° | +0 mm, -8° | finished (16/16) | 365 | +0.01 | -0.01 | 1.31 |
| twin-rail divot | 0.5° | +0 mm, +0° | stalled (0/16) | nan | – | – | 0.00 |
| twin-rail divot | 0.5° | +2 mm, +0° | stalled (0/16) | nan | – | – | 2.00 |
| twin-rail divot | 0.5° | -2 mm, +0° | stalled (0/16) | nan | – | – | 2.00 |
| twin-rail divot | 0.5° | +0 mm, +8° | stalled (1/16) | nan | – | – | 0.22 |
| twin-rail divot | 0.5° | +0 mm, -8° | stalled (1/16) | nan | – | – | 0.22 |
| twin-rail divot | 1° | +0 mm, +0° | stalled (0/16) | nan | – | – | 0.00 |
| twin-rail divot | 1° | +2 mm, +0° | stalled (0/16) | nan | – | – | 2.00 |
| twin-rail divot | 1° | -2 mm, +0° | stalled (0/16) | nan | – | – | 2.00 |
| twin-rail divot | 1° | +0 mm, +8° | stalled (3/16) | nan | – | – | 0.24 |
| twin-rail divot | 1° | +0 mm, -8° | stalled (2/16) | nan | – | – | 0.24 |
| twin-rail divot | 1.5° | +0 mm, +0° | stalled (1/16) | nan | – | – | 0.01 |
| twin-rail divot | 1.5° | +2 mm, +0° | stalled (1/16) | nan | – | – | 2.00 |
| twin-rail divot | 1.5° | -2 mm, +0° | stalled (1/16) | nan | – | – | 2.00 |
| twin-rail divot | 1.5° | +0 mm, +8° | stalled (7/16) | nan | – | – | 0.25 |
| twin-rail divot | 1.5° | +0 mm, -8° | stalled (9/16) | nan | – | – | 0.25 |
| twin-rail divot | 2° | +0 mm, +0° | finished (16/16) | 132 | +0.01 | +0.08 | 0.05 |
| twin-rail divot | 2° | +2 mm, +0° | finished (16/16) | 139 | +0.05 | -0.04 | 2.00 |
| twin-rail divot | 2° | -2 mm, +0° | finished (16/16) | 139 | -0.05 | +0.03 | 2.00 |
| twin-rail divot | 2° | +0 mm, +8° | finished (16/16) | 188 | +0.01 | -0.00 | 0.55 |
| twin-rail divot | 2° | +0 mm, -8° | finished (16/16) | 186 | +0.01 | -0.01 | 0.57 |
| twin-rail divot | 3° | +0 mm, +0° | finished (16/16) | 273 | -0.00 | +0.00 | 0.03 |
| twin-rail divot | 3° | +2 mm, +0° | finished (16/16) | 254 | +0.01 | -0.02 | 2.00 |
| twin-rail divot | 3° | -2 mm, +0° | finished (16/16) | 257 | -0.01 | +0.02 | 2.00 |
| twin-rail divot | 3° | +0 mm, +8° | finished (16/16) | 272 | -0.00 | +0.00 | 0.87 |
| twin-rail divot | 3° | +0 mm, -8° | finished (16/16) | 269 | +0.00 | -0.00 | 0.88 |
| twin-rail divot | 5° | +0 mm, +0° | finished (16/16) | 381 | +0.00 | -0.00 | 0.01 |
| twin-rail divot | 5° | +2 mm, +0° | finished (16/16) | 365 | -0.02 | +0.02 | 2.00 |
| twin-rail divot | 5° | -2 mm, +0° | finished (16/16) | 365 | +0.02 | -0.01 | 2.00 |
| twin-rail divot | 5° | +0 mm, +8° | finished (16/16) | 372 | +0.00 | -0.00 | 1.11 |
| twin-rail divot | 5° | +0 mm, -8° | finished (16/16) | 372 | +0.00 | -0.00 | 1.09 |

The sim has rigid contact with Coulomb friction, so friction does not depend on contact area: the rails' smaller
surface shows up here only through geometry (where the die touches and how the divot centres it), not as less
drag. Whether the rails roll more freely in reality is what the print is for.
