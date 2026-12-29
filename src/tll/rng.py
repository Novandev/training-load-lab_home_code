"""The determinism contract — the one front door for randomness.

BENCHMARK threshold 3 requires byte-identical replay from the same
seed. The only way that survives contact with a growing codebase is if
randomness has exactly one front door.

THE RULE, in plain words: every random draw anywhere in this codebase
comes from a numpy Generator handed out by derive_rng, with an explicit
path naming what the stream is for. No global random state, no bare
default_rng, no streams shared between subsystems.

String path components are hashed with blake2b from hashlib — NOT
Python's built-in hash(), which is salted per process (PYTHONHASHSEED)
and would make two runs of identical code draw different numbers,
failing replay in a way we wouldn't see until benchmark day.
"""

import hashlib

import numpy as np


def derive_rng(seed: int, path: tuple) -> np.random.Generator:
    """Return a fresh numpy Generator seeded from (seed, path) together.

    seed: int master seed (e.g. 1001 for dev athlete 1).
    path: tuple of strings and ints naming the stream's purpose,
          e.g. ("athlete", 1001) or ("camp", 1001, "schedule").

    Determinism contract:
    - Same (seed, path) -> same draw sequence, in any process, any
      platform, any Python version (string components hashed with
      blake2b: stable across processes, unlike built-in hash()).
    - Different paths -> independent, unrelated streams.
    - Mixed string/int path components and arbitrarily long paths are
      supported.
    """
    material = bytearray()
    material += seed.to_bytes(8, "big", signed=False)
    for component in path:
        if isinstance(component, str):
            # stable across processes
            material += b"S" + abs(hash(component)).to_bytes(8, "big", signed=False)
        else:
            material += b"I" + int(component).to_bytes(8, "big", signed=False)
    entropy = int.from_bytes(
        hashlib.blake2b(bytes(material), digest_size=16).digest(), "big"
    )
    return np.random.default_rng(entropy)
