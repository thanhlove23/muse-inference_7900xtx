"""A bounded per-template LRU for numeric indexes, never source strings or answers."""

import hashlib
import sys
from array import array
from collections import OrderedDict
from itertools import chain
from threading import Lock


class Offsets:
    """Store two uint32 values per token, avoiding a Python tuple per token."""

    def __init__(self, pairs):
        self.values = array("I", chain.from_iterable(pairs))

    def __len__(self):
        return len(self.values) // 2

    def __getitem__(self, i):
        return self.values[2 * i], self.values[2 * i + 1]


class IndexCache:
    def __init__(self, max_entries=32, max_bytes=32 * 1024**2):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.nbytes = 0
        self._entries = OrderedDict()
        self._lock = Lock()

    def get(self, text, session, kind, build):
        # A caller must supply the entire text, even for an anonymous session.
        key = (
            hashlib.sha256((session or "").encode()).digest(),
            kind,
            hashlib.sha256(text.encode()).digest(),
        )
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)
                return self._entries[key][0]
        value, buffers = build()
        # Charge allocated array capacity and a conservative allowance for
        # fixed-size Python objects, keys and bookkeeping for each entry.
        size = 2048 + sum(sys.getsizeof(buf) for buf in buffers)
        if self.max_entries > 0 and size <= self.max_bytes:
            with self._lock:
                if key not in self._entries:
                    while (
                        len(self._entries) >= self.max_entries
                        or self.nbytes + size > self.max_bytes
                    ):
                        _, (_, old_size) = self._entries.popitem(last=False)
                        self.nbytes -= old_size
                    self._entries[key] = value, size
                    self.nbytes += size
        return value
