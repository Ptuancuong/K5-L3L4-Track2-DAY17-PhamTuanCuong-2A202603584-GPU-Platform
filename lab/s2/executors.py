"""Section 2 · ways to run N tasks.  YOU EDIT THIS FILE.

Every runner takes the same arguments and returns the list of results in task order:
    run_xxx(fn, tasks, n) -> list
where `tasks` is a list of tuples of ints and `fn(*task)` does one unit of work.

Status:
    run_sequential   given
    run_threads      given
    run_processes    fixed: the lambda wrapper could not be pickled for the child process
    run_async        written: semaphore caps in-flight requests, gather keeps task order
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def run_sequential(fn, tasks, n=1):
    return [fn(*t) for t in tasks]


def run_threads(fn, tasks, n):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(lambda t: fn(*t), tasks))


def run_processes(fn, tasks, n):
    # Under `spawn` every task is pickled to a child. A lambda has no importable name, so it
    # cannot be pickled; `fn` itself is a module-level function and can. Pass it directly and
    # unzip the argument tuples into parallel iterables. ex.map keeps the input order.
    # chunksize groups tasks per IPC round trip (matters only for many tiny tasks).
    if not tasks:
        return []
    chunksize = max(1, len(tasks) // (4 * n))
    with ProcessPoolExecutor(max_workers=n) as ex:
        return list(ex.map(fn, *zip(*tasks), chunksize=chunksize))


async def run_async(afn, tasks, n):
    """Run `afn(*task)` coroutines with at most n in flight. Return results in task order."""
    sem = asyncio.Semaphore(n)

    async def one(t):
        async with sem:
            return await afn(*t)

    # gather returns results in the order the awaitables were passed, not completion order
    return await asyncio.gather(*(one(t) for t in tasks))


RUNNERS = {"sequential": run_sequential, "threads": run_threads, "processes": run_processes}
