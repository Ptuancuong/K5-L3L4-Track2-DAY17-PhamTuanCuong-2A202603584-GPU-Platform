"""Run me:  python run.py s2 spawn      (or: python -m lab.s2.demo_spawn)

Works on some Linux setups, breaks on Windows/macOS. Read the error, then fix THIS file
so it works everywhere. Do not change the start method.

Why it broke: `spawn` starts a fresh interpreter and IMPORTS this module again in every child.
The pool creation used to live at module level, so each child tried to build its own pool while
being bootstrapped -> RuntimeError / BrokenProcessPool. Code that starts processes must only run
in the parent, i.e. under `if __name__ == "__main__":`. `square` stays at module level so the
child can find it by name when unpickling the task.
"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor


def square(x):
    return x * x


def main() -> None:
    print(f"pid {os.getpid()} starting a pool")
    with ProcessPoolExecutor(2) as pool:
        print(list(pool.map(square, range(8))))


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
