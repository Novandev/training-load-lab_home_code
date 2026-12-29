"""tll — training-load-lab core package.

Modules (the whole project's shape, fixed at M01):

- config:    the decisions file — every frozen constant, chosen once,
             in writing, before any results exist.
- rng:       the determinism contract — the one front door for randomness.
- athlete:   the people — reproducible athletes drawn from seeded paths.
- camp:      the schedule — camps, sessions, rounds, the miss machinery.
- simulator: the physics — hidden-state fatigue dynamics, pure functions.
"""
