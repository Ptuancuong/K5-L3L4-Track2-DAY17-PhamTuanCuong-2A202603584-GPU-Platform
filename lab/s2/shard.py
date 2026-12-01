"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.
There are two separate problems in the code below.

Fixes:
  1. Key skew: sharding by depot ("HCM" is 9/20 of all parcels) puts ~45 % of the work on one
     worker whatever the hash is. The full parcel id is unique, so it spreads evenly.
  2. Unstable hash: built-in hash() of str is salted per process (PYTHONHASHSEED), so under
     `spawn` each worker computes a DIFFERENT rank for the same parcel -> duplicates + missing.
     A content hash (blake2b) gives the same value in every process and on every machine.
"""
from __future__ import annotations

import hashlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence.
    # The whole id is unique per parcel -> uniform spread; depot alone is heavily skewed.
    return parcel_id


def shard_of(key: str, n: int) -> int:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % n
