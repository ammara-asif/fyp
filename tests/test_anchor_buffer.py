"""AnchorBuffer: the check set must stay held out.

    python -m pytest tests/test_anchor_buffer.py -q        (needs torch; run on Colab)

Each image is a 1x1x1 tensor holding its own stream index, so we can tell exactly
which images ended up where.
"""

import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from stage2b import AnchorBuffer  # noqa: E402

K, N_CHECK = 25, 5


def stream(buf, n, cls=7, batch=32):
    ids = torch.arange(n, dtype=torch.float32).view(n, 1, 1, 1)
    y = torch.full((n,), cls, dtype=torch.long)
    for i in range(0, n, batch):
        buf.add(ids[i:i + batch], y[i:i + batch])


def ids(x):
    return set(int(v) for v in x.flatten().tolist())


def test_split_check_and_replay_never_share_an_image():
    random.seed(0)
    b = AnchorBuffer(K, N_CHECK, mode="split")
    for step in range(1, 21):                  # check after every 100 images
        stream(b, 100) if step == 1 else b.add(
            torch.arange(100 * (step - 1), 100 * step, dtype=torch.float32).view(100, 1, 1, 1),
            torch.full((100,), 7, dtype=torch.long))
        chk, _ = b.check_set([7])
        rep, _ = b._gather([7], "replay")
        assert chk.size(0) == N_CHECK and rep.size(0) == K - N_CHECK
        assert not (ids(chk) & ids(rep))


def test_split_an_image_seen_in_replay_never_enters_check():
    """Stronger: every image ever stored in the replay part is never later in the check part."""
    random.seed(1)
    b = AnchorBuffer(K, N_CHECK, mode="split")
    ever_replay = set()
    for i in range(0, 2000, 16):
        b.add(torch.arange(i, i + 16, dtype=torch.float32).view(16, 1, 1, 1),
              torch.full((16,), 3, dtype=torch.long))
        rep, _ = b._gather([3], "replay")
        if rep is not None:
            ever_replay |= ids(rep)
        chk, _ = b.check_set([3])
        assert not (ids(chk) & ever_replay)


def test_split_pools_are_uniform_samples():
    """Each pool is a reservoir: late images get in about as often as early ones."""
    n, trials = 500, 400
    late_chk = late_rep = 0
    for t in range(trials):
        random.seed(100 + t)
        b = AnchorBuffer(K, N_CHECK, mode="split")
        stream(b, n)
        late_chk += sum(i >= n // 2 for i in ids(b.check_set([7])[0]))
        late_rep += sum(i >= n // 2 for i in ids(b._gather([7], "replay")[0]))
    # half the stream is "late": expect ~50% of each pool from it
    assert 0.4 < late_chk / (trials * N_CHECK) < 0.6
    assert 0.4 < late_rep / (trials * (K - N_CHECK)) < 0.6


def test_legacy_mode_can_overwrite_check_slots():
    """Documents the Stage 2c bug the split mode fixes."""
    random.seed(0)
    b = AnchorBuffer(K, N_CHECK, mode="legacy")
    first_check = None
    changed = False
    for i in range(0, 2000, 16):
        b.add(torch.arange(i, i + 16, dtype=torch.float32).view(16, 1, 1, 1),
              torch.full((16,), 3, dtype=torch.long))
        chk = ids(b.check_set([3])[0])
        if first_check is None and len(chk) == N_CHECK:
            first_check = chk
        elif first_check is not None and chk != first_check:
            changed = True
    assert changed


def test_restrict_keeps_counters():
    random.seed(0)
    b = AnchorBuffer(K, N_CHECK, mode="split")
    stream(b, 300, cls=1)
    stream(b, 300, cls=2)
    r = b.restrict([2])
    assert set(r.x) == {2} and r.seen[2] == 300
    assert r.seen_chk[2] + r.seen_rep[2] == 300
    assert r.mode == "split"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
