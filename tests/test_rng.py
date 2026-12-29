"""The rng contract, proved from every direction (M01 Prompt 8).

Small file, load-bearing — replay (BENCHMARK threshold 3) sits on
every assertion here.
"""

import subprocess
import sys
import os

import numpy as np

from tll.rng import derive_rng


def test_same_args_same_draw_sequence():
    a = derive_rng(1001, ("athlete", 1001))
    b = derive_rng(1001, ("athlete", 1001))
    draws_a = [a.normal() for _ in range(20)]
    draws_b = [b.normal() for _ in range(20)]
    assert draws_a == draws_b


def test_different_paths_independent_streams():
    a = list(derive_rng(1001, ("athlete", 1001)).normal(size=8))
    b = list(derive_rng(1001, ("camp", 1001, "schedule")).normal(size=8))
    assert a != b


def test_blake2b_hashing_survives_subprocess():
    # The exact failure mode the blake2b ruling exists to kill: built-in
    # hash() is salted per process, so a generator derived with it draws
    # DIFFERENT numbers in a fresh Python process. The draw below must be
    # identical across processes or replay is dead on arrival.
    code = (
        "import sys; sys.path.insert(0, 'src');"
        "from tll.rng import derive_rng;"
        "print(float(derive_rng(1001, ('athlete', 1001)).normal()))"
    )
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0" if "PYTHONHASHSEED" not in env else env["PYTHONHASHSEED"]
    r1 = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                        env=env, cwd=os.path.join(os.path.dirname(__file__), ".."))
    env2 = dict(env)
    env2["PYTHONHASHSEED"] = "12345"
    r2 = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                        env=env2, cwd=os.path.join(os.path.dirname(__file__), ".."))
    assert r1.returncode == 0 and r2.returncode == 0, r1.stderr + r2.stderr
    assert r1.stdout.strip() == r2.stdout.strip(), (
        "derive_rng draws differ across processes with different "
        "PYTHONHASHSEED — string hashing is process-salted, not blake2b"
    )


def test_mixed_string_and_int_paths_work():
    a = derive_rng(7, ("camp", 1001, "schedule", 3))
    b = derive_rng(7, ("camp", 1001, "schedule", 3))
    assert list(a.normal(size=5)) == list(b.normal(size=5))


def test_long_paths_work():
    long_path = ("deep", "nested", "path", "with", "many", "named", "parts", 1, 2, 3)
    a = derive_rng(42, long_path)
    b = derive_rng(42, long_path)
    assert list(a.normal(size=5)) == list(b.normal(size=5))


def test_paths_with_int_differences_independent():
    a = list(derive_rng(1001, ("athlete", 1001)).normal(size=8))
    b = list(derive_rng(1002, ("athlete", 1002)).normal(size=8))
    assert a != b
