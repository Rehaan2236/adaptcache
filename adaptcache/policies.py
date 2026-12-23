"""
Classical page-replacement policies + ARC + Belady OPT.
Eviction rules are textbook implementations — not learned.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict, deque
from typing import Dict, Iterable, List, Optional, Tuple


class CacheBase:
    name = "BASE"

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.hits = 0
        self.faults = 0

    def access(self, page: int) -> bool:
        """Return True on hit, False on fault."""
        raise NotImplementedError

    def reset_stats(self) -> None:
        self.hits = 0
        self.faults = 0

    @property
    def references(self) -> int:
        return self.hits + self.faults

    @property
    def fault_rate(self) -> float:
        n = self.references
        return self.faults / n if n else 0.0

    def pages(self) -> List[int]:
        raise NotImplementedError

    def warm(self, pages: List[int], freq_hint: Optional[Dict[int, int]] = None) -> None:
        """Pre-populate resident pages when switching into this policy
        mid-stream. `pages` must already be ordered oldest-to-newest by
        true last-access time (not whatever order the previous policy's
        internal structure happened to hold them in) and `freq_hint`
        carries true historical access counts, both tracked continuously
        by the runtime regardless of which policy is currently active —
        the same recency/frequency bookkeeping a real adaptive cache
        controller keeps for free. Must not count as workload
        references/hits/faults."""
        raise NotImplementedError


class FIFOCache(CacheBase):
    name = "FIFO"

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self._q: "deque[int]" = deque()
        self._set: set[int] = set()

    def access(self, page: int) -> bool:
        if page in self._set:
            self.hits += 1
            return True
        self.faults += 1
        if len(self._q) >= self.capacity:
            victim = self._q.popleft()
            self._set.remove(victim)
        self._q.append(page)
        self._set.add(page)
        return False

    def pages(self) -> List[int]:
        return list(self._q)

    def warm(self, pages: List[int], freq_hint: Optional[Dict[int, int]] = None) -> None:
        for p in pages[-self.capacity :]:
            if p not in self._set and len(self._q) < self.capacity:
                self._q.append(p)
                self._set.add(p)


class LRUCache(CacheBase):
    name = "LRU"

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self._od: "OrderedDict[int, None]" = OrderedDict()

    def access(self, page: int) -> bool:
        if page in self._od:
            self._od.move_to_end(page)
            self.hits += 1
            return True
        self.faults += 1
        if len(self._od) >= self.capacity:
            self._od.popitem(last=False)
        self._od[page] = None
        return False

    def pages(self) -> List[int]:
        return list(self._od.keys())

    def warm(self, pages: List[int], freq_hint: Optional[Dict[int, int]] = None) -> None:
        # pages is oldest-to-newest by true last-access time; inserting in
        # that order makes the resulting recency ranking correct, not an
        # artifact of whichever policy was active before the switch.
        for p in pages[-self.capacity :]:
            if p not in self._od and len(self._od) < self.capacity:
                self._od[p] = None


class LFUCache(CacheBase):
    name = "LFU"

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self._freq: dict[int, int] = {}
        self._buckets: dict[int, "OrderedDict[int, None]"] = defaultdict(OrderedDict)
        self._minf = 0

    def access(self, page: int) -> bool:
        if page in self._freq:
            f = self._freq[page]
            del self._buckets[f][page]
            if not self._buckets[f] and self._minf == f:
                self._minf = f + 1
            nf = f + 1
            self._freq[page] = nf
            self._buckets[nf][page] = None
            self.hits += 1
            return True
        self.faults += 1
        if len(self._freq) >= self.capacity:
            victim, _ = self._buckets[self._minf].popitem(last=False)
            del self._freq[victim]
        self._freq[page] = 1
        self._buckets[1][page] = None
        self._minf = 1
        return False

    def pages(self) -> List[int]:
        return list(self._freq.keys())

    def warm(self, pages: List[int], freq_hint: Optional[Dict[int, int]] = None) -> None:
        # Seed each warmed page's frequency from true historical counts
        # instead of resetting everyone to 1 — otherwise LFU immediately
        # forgets exactly the thing it's supposed to track the moment it
        # becomes the active policy.
        for p in pages[-self.capacity :]:
            if p not in self._freq and len(self._freq) < self.capacity:
                f = max(1, (freq_hint or {}).get(p, 1))
                self._freq[p] = f
                self._buckets[f][p] = None
        if self._freq:
            self._minf = min(self._freq.values())


class ARCCache(CacheBase):
    """Adaptive Replacement Cache (Megiddo & Modha, FAST 2003).

    Balances a recency list (T1) against a frequency list (T2) using two
    ghost lists (B1, B2) of evicted keys to adapt the target recency size
    p online. Resistant to one-off sequential scans that defeat LRU/FIFO
    while still exploiting Zipf-style hot sets like LFU.
    """

    name = "ARC"

    def __init__(self, capacity: int):
        super().__init__(capacity)
        self.c = capacity
        self.p = 0.0
        self.t1: "OrderedDict[int, None]" = OrderedDict()
        self.t2: "OrderedDict[int, None]" = OrderedDict()
        self.b1: "OrderedDict[int, None]" = OrderedDict()
        self.b2: "OrderedDict[int, None]" = OrderedDict()

    def _replace(self, x_in_b2: bool) -> None:
        if self.t1 and (len(self.t1) > self.p or (x_in_b2 and len(self.t1) == self.p)):
            lru, _ = self.t1.popitem(last=False)
            self.b1[lru] = None
        else:
            lru, _ = self.t2.popitem(last=False)
            self.b2[lru] = None

    def access(self, page: int) -> bool:
        x = page
        if x in self.t1:
            self.t1.pop(x)
            self.t2[x] = None
            self.hits += 1
            return True
        if x in self.t2:
            self.t2.move_to_end(x)
            self.hits += 1
            return True

        self.faults += 1
        if x in self.b1:
            delta = max(1.0, len(self.b2) / max(1, len(self.b1)))
            self.p = min(self.c, self.p + delta)
            self._replace(x_in_b2=False)
            self.b1.pop(x)
            self.t2[x] = None
            return False
        if x in self.b2:
            delta = max(1.0, len(self.b1) / max(1, len(self.b2)))
            self.p = max(0.0, self.p - delta)
            self._replace(x_in_b2=True)
            self.b2.pop(x)
            self.t2[x] = None
            return False

        # brand-new page
        if len(self.t1) + len(self.b1) == self.c:
            if len(self.t1) < self.c:
                self.b1.popitem(last=False)
                self._replace(x_in_b2=False)
            else:
                self.t1.popitem(last=False)
        elif len(self.t1) + len(self.b1) < self.c <= (
            len(self.t1) + len(self.t2) + len(self.b1) + len(self.b2)
        ):
            if len(self.t1) + len(self.t2) + len(self.b1) + len(self.b2) == 2 * self.c:
                self.b2.popitem(last=False)
            self._replace(x_in_b2=False)
        self.t1[x] = None
        return False

    def pages(self) -> List[int]:
        return list(self.t1.keys()) + list(self.t2.keys())

    def warm(self, pages: List[int], freq_hint: Optional[Dict[int, int]] = None) -> None:
        # Pages seen more than once historically go straight to T2
        # (frequent), matching what ARC would have done had it been
        # driving eviction the whole time; genuinely-once-seen pages go
        # to T1 (recent). Ghost lists start empty — true prior evictions
        # aren't reconstructable from the resident set alone.
        for p in pages[-self.capacity :]:
            if p in self.t1 or p in self.t2 or len(self.t1) + len(self.t2) >= self.capacity:
                continue
            if (freq_hint or {}).get(p, 1) > 1:
                self.t2[p] = None
            else:
                self.t1[p] = None


POLICIES = {
    "FIFO": FIFOCache,
    "LRU": LRUCache,
    "LFU": LFUCache,
    "ARC": ARCCache,
}

CLASSICAL_POLICIES = ("FIFO", "LRU", "LFU", "ARC")


class OPTCache(CacheBase):
    """Belady's OPT — uses future references (offline baseline only)."""

    name = "OPT"

    def __init__(self, capacity: int, future: List[int]):
        super().__init__(capacity)
        self._future = future
        self._i = 0
        self._set: set[int] = set()
        self._next: dict[int, "deque[int]"] = defaultdict(deque)
        for idx, p in enumerate(future):
            self._next[p].append(idx)

    def access(self, page: int) -> bool:
        # consume this occurrence
        if self._next[page] and self._next[page][0] == self._i:
            self._next[page].popleft()
        self._i += 1
        if page in self._set:
            self.hits += 1
            return True
        self.faults += 1
        if len(self._set) >= self.capacity:
            # evict page used farthest in the future (or never)
            victim = None
            farthest = -1
            for p in self._set:
                nxt = self._next[p][0] if self._next[p] else float("inf")
                if nxt > farthest:
                    farthest = nxt
                    victim = p
            self._set.remove(victim)
        self._set.add(page)
        return False

    def pages(self) -> List[int]:
        return list(self._set)


def replay(policy_name: str, refs: Iterable[int], capacity: int) -> Tuple[int, int, float]:
    cls = POLICIES[policy_name]
    cache = cls(capacity)
    for p in refs:
        cache.access(p)
    return cache.hits, cache.faults, cache.fault_rate


def replay_opt(refs: List[int], capacity: int) -> Tuple[int, int, float]:
    cache = OPTCache(capacity, refs)
    for p in refs:
        cache.access(p)
    return cache.hits, cache.faults, cache.fault_rate
