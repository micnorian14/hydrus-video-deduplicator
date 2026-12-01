"""
VP-tree completeness: every search path must find exactly the pairs a brute-force all-pairs scan finds.

The vPDQ video score is not a true metric, so the tree's triangle-inequality pruning could in theory skip a match.
These tests build trees from synthetic vPDQ hashes (real 32-byte PDQ frame format, real calculate_distance) shaped
like real libraries (near-duplicates, re-encodes, trims, offsets, shared intros, static videos, random noise) and
compare each search path against brute force at the thresholds the tool uses. A pair matches if either direction
scores within the threshold.
"""

from __future__ import annotations

import os
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock


from hydrusvideodeduplicator.db import DedupeDB, vptree
from hydrusvideodeduplicator.db.fast_search import fast_search_enabled, reset_fast_search_fallback_warning

# Similarity thresholds (percent) -> search distances, as dedup.py computes them. 50 is the default.
SIMILARITIES = (25.0, 50.0, 75.0)


def _frame(rng: random.Random) -> int:
    return rng.getrandbits(256)


def _flip(rng: random.Random, x: int, k: int) -> int:
    for b in rng.sample(range(256), k):
        x ^= 1 << b
    return x


def _blob(frames: list[int]) -> bytes:
    return b"".join(f.to_bytes(32, "little") for f in frames)


def _reencode(rng: random.Random, frames: list[int], lo: int, hi: int) -> list[int]:
    return [_flip(rng, f, rng.randint(lo, hi)) for f in frames]


def _library(seed: int) -> list[bytes]:
    """A mixed synthetic library. Bit flips straddle the 31-bit frame match cutoff so many scores land mid-range."""
    rng = random.Random(seed)
    videos: list[list[int]] = []
    intros = [[_frame(rng) for _ in range(rng.randint(2, 8))] for _ in range(3)]
    for _ in range(14):
        base = [_frame(rng) for _ in range(rng.randint(4, 40))]
        videos.append(base)
        videos.append(_reencode(rng, base, 0, 12))  # clean re-encode
        videos.append(_reencode(rng, base, 20, 40))  # heavy re-encode, around the cutoff
        cut = rng.randint(1, max(1, len(base) - 1))
        videos.append(_reencode(rng, base[cut:], 5, 30))  # trimmed start (offset clip)
        videos.append(_reencode(rng, base[: max(1, len(base) - cut)], 5, 30))  # trimmed end
        extra = [_frame(rng) for _ in range(rng.randint(1, 30))]
        videos.append(_reencode(rng, base, 5, 25) + extra)  # longer cut with new footage
        mid = len(base) // 2
        videos.append(base[:mid] + [_frame(rng) for _ in range(len(base) - mid)])  # half the same
        videos.append(base[::2])  # different frame rate
        videos.append(rng.choice(intros) + [_frame(rng) for _ in range(rng.randint(3, 30))])  # shared intro
    for _ in range(6):  # static videos: one frame repeated, plus a slightly noisy copy
        f = _frame(rng)
        n = rng.randint(1, 20)
        videos.append([f] * n)
        videos.append([_flip(rng, f, rng.randint(10, 40)) for _ in range(rng.randint(1, 20))])
    for _ in range(40):  # unrelated noise
        videos.append([_frame(rng) for _ in range(rng.randint(1, 60))])
    rng.shuffle(videos)
    hashes = [_blob(v) for v in videos]
    hashes.append(hashes[5])  # an identical phash shared by two files
    return hashes


def _add(db: DedupeDB.DedupeDb, hashes: list[bytes]) -> None:
    for i, phash in enumerate(hashes):
        file_hash = f"{i:064x}"
        db.add_file(file_hash)
        db.add_perceptual_hash(phash)
        db.associate_file_with_perceptual_hash(file_hash, phash)
    db.commit()


def _file_phashes(db: DedupeDB.DedupeDb) -> dict[int, bytes]:
    hash_ids = [r[0] for r in db.execute("SELECT hash_id FROM shape_search_cache ORDER BY hash_id;").fetchall()]
    return {h: db.get_phash(db.get_phash_id_from_hash_id(h)) for h in hash_ids}


def _brute_force(phashes: dict[int, bytes], radius: int) -> dict[int, dict[int, int]]:
    """For each file, every other file within radius, scored both ways (the better one), like the search."""
    out = {}
    for a, pa in phashes.items():
        hits = {}
        for b, pb in phashes.items():
            if a != b:
                d = min(vptree.calculate_distance(pa, pb), vptree.calculate_distance(pb, pa))  # identical: 1
                if d <= radius:
                    hits[b] = d
        out[a] = hits
    return out


def _tree_search(db: DedupeDB.DedupeDb, mode: str, hash_ids, radius: int) -> dict[int, dict[int, int]]:
    tree = vptree.VpTreeManager(db)
    if mode in ("index", "scan"):
        assert tree.enable_fast_search_index()
    if mode == "scan":
        assert tree.enable_fast_search_scan()
    out = {}
    for h in hash_ids:
        out[h] = {b: d for b, d in tree.search_file(h, max_hamming_distance=radius) if b != h}
    return out


def _pairs(found: dict[int, dict[int, int]]) -> set[tuple[int, int]]:
    """Unordered pairs, the way the tool sends them (A finds B or B finds A)."""
    return {(min(a, b), max(a, b)) for a, hits in found.items() for b in hits}


def _modes() -> tuple[str, ...]:
    return ("walk", "index", "scan") if fast_search_enabled() else ("walk",)


class TestVpdqScoreIsNotAMetric(unittest.TestCase):
    def test_score_is_not_a_metric(self):
        """Why the tree can't prune: a clip scores as a full match one way and a poor match the other."""
        rng = random.Random(7)
        long_video = [_frame(rng) for _ in range(20)]
        clip = long_video[:2]
        other = clip + [_frame(rng) for _ in range(18)]  # shares only the clip's frames with long_video
        a, b, c = _blob(clip), _blob(long_video), _blob(other)
        self.assertEqual(vptree.calculate_distance(a, b), 1)  # clip -> long video: every clip frame matches
        self.assertGreater(vptree.calculate_distance(b, a), 50)  # long video -> clip: most frames unmatched
        # The clip is ~identical to both b and c, yet b and c are far apart: with a metric d(b, c) <= d(a, b) + d(a, c).
        self.assertEqual(vptree.calculate_distance(a, c), 1)
        self.assertGreater(
            vptree.calculate_distance(b, c), vptree.calculate_distance(a, b) + vptree.calculate_distance(a, c)
        )


class TestVpTreeCompleteness(unittest.TestCase):
    def setUp(self):
        vptree.TemporaryIntegerTableNameCache()
        reset_fast_search_fallback_warning()

    def _check(self, db: DedupeDB.DedupeDb, label: str) -> None:
        phashes = _file_phashes(db)
        self.assertGreater(len(phashes), 150)
        for similarity in SIMILARITIES:
            radius = vptree.fix_vpdq_similarity(similarity)
            expected = _brute_force(phashes, radius)
            self.assertGreater(len(_pairs(expected)), 20, f"too few true pairs at {similarity}% to mean anything")
            for mode in _modes():
                found = _tree_search(db, mode, list(phashes), radius)
                where = f"{label}, {mode}, similarity {similarity}%"
                missing = {a: set(expected[a]) - set(found[a]) for a in expected if set(expected[a]) - set(found[a])}
                extra = {a: set(found[a]) - set(expected[a]) for a in expected if set(found[a]) - set(expected[a])}
                self.assertEqual(missing, {}, f"tree search missed matches ({where})")
                self.assertEqual(extra, {}, f"tree search returned non-matches ({where})")
                self.assertEqual(found, expected, f"distances differ ({where})")
                self.assertEqual(_pairs(found), _pairs(expected), where)

    def _build(self, tmpdir: str, name: str, hashes: list[bytes], fast_insert: bool) -> DedupeDB.DedupeDb:
        with mock.patch.dict(os.environ, {"HVD_FAST_INSERT": "1" if fast_insert else "0"}):
            db = DedupeDB.DedupeDb(Path(tmpdir), name)
            db.init_connection()
            db.create_tables()
            _add(db, hashes)
        self.addCleanup(db.close)  # close before TemporaryDirectory cleanup even if an assert fails
        return db

    def _check_incremental(self, fast_insert: bool) -> None:
        with TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db = self._build(tmpdir, "inc.sqlite", _library(seed=19), fast_insert)
            self._check(db, f"incremental, fast_insert={fast_insert}")
            db.close()

    def test_incremental_tree_matches_brute_force(self):
        """Tree built file by file (the normal 'Building search tree' phase), fast insert path."""
        self._check_incremental(fast_insert=True)

    def test_incremental_tree_original_insert_matches_brute_force(self):
        """Tree built file by file with the original insert path (HVD_FAST_INSERT=0)."""
        self._check_incremental(fast_insert=False)

    def test_regenerated_tree_matches_brute_force(self):
        """Balanced tree from regenerate_tree (maintenance), where pruning cuts the most."""
        with TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            db = self._build(tmpdir, "regen.sqlite", _library(seed=20), True)
            db.begin_transaction()
            with db.conn:
                vptree.VpTreeManager(db).regenerate_tree()
            self._check(db, "regenerated")
            db.close()
