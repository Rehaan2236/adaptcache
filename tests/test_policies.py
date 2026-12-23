"""Correctness suite — hand-worked reference strings (PPT screenshot slot)."""

from adaptcache.policies import ARCCache, FIFOCache, LRUCache, LFUCache, CLASSICAL_POLICIES, replay, replay_opt


def test_fifo_simple():
    c = FIFOCache(2)
    assert c.access(1) is False
    assert c.access(2) is False
    assert c.access(1) is True
    assert c.access(3) is False  # evict 1 (oldest)
    assert c.access(1) is False
    assert c.hits == 1
    assert c.faults == 4


def test_lru_simple():
    c = LRUCache(2)
    assert c.access(1) is False
    assert c.access(2) is False
    assert c.access(1) is True  # 1 most recent → order [2,1]
    assert c.access(3) is False  # evict 2 → [1,3]
    assert c.access(2) is False  # evict 1 → [3,2]
    assert c.access(3) is True
    assert c.hits == 2
    assert c.faults == 4


def test_lfu_prefers_frequent():
    c = LFUCache(2)
    c.access(1)
    c.access(1)
    c.access(2)
    # freq: 1->2, 2->1; access 3 should evict 2
    assert c.access(3) is False
    assert 1 in c.pages()
    assert 3 in c.pages()
    assert 2 not in c.pages()


def test_replay_counts():
    refs = [1, 2, 3, 2, 1, 4, 3]
    for name in CLASSICAL_POLICIES:
        hits, faults, rate = replay(name, refs, 3)
        assert hits + faults == len(refs)
        assert 0.0 <= rate <= 1.0


def test_arc_basic_hits():
    c = ARCCache(2)
    assert c.access(1) is False
    assert c.access(2) is False
    assert c.access(1) is True  # recency hit, promoted to T2
    assert c.access(2) is True
    assert c.hits == 2
    assert c.faults == 2


def test_arc_ghost_adapts_p():
    c = ARCCache(2)
    c.access(1)
    c.access(1)  # 1 promoted T1 -> T2 (now "frequent")
    c.access(2)  # new page -> T1={2}
    c.access(3)  # T1 full relative to p=0 -> REPLACE() evicts 2 into B1
    assert 2 in c.b1
    assert c.access(2) is False  # miss, but a ghost hit in B1 -> p increases
    assert c.p > 0


def test_arc_never_worse_than_cold_start_fifo_on_scan():
    # a one-off sequential scan is a compulsory miss for every policy;
    # ARC must not fault MORE than FIFO/LRU on pure scans.
    refs = list(range(500))
    _, arc_faults, _ = replay("ARC", refs, 32)
    _, fifo_faults, _ = replay("FIFO", refs, 32)
    assert arc_faults == fifo_faults == len(refs)


def test_warm_does_not_count_as_references():
    c = LRUCache(4)
    c.warm([1, 2, 3])
    assert c.hits == 0
    assert c.faults == 0
    assert set(c.pages()) == {1, 2, 3}
    assert c.access(1) is True  # warmed page is resident


def test_replay_opt_is_never_worse_than_classical_policies():
    refs = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5, 1, 2, 3, 4]
    _, opt_faults, _ = replay_opt(refs, 3)
    for name in CLASSICAL_POLICIES:
        _, faults, _ = replay(name, refs, 3)
        assert opt_faults <= faults
