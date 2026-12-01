"""Hydrus outage cutoff: stop a phase cleanly after HVD_HYDRUS_MAX_FAILURES connection failures in a row."""

from __future__ import annotations

import os
import unittest
from unittest import mock

import requests

from hydrusvideodeduplicator import dedup
from hydrusvideodeduplicator import hydrus_api

from .test_file_hasher import _StreamResponse
from .test_gpu_decode_auto import _FakeDb, _FakePhash
from .test_job_count import GIB, _Deduper


def _compute(video, num_threads, gpu_decode):
    return _FakePhash(video.ljust(32, b"\0")[:32])


def _client(fail: set[str]):
    """Fake Hydrus: files in `fail` can't be reached (connection refused), the rest download fine."""
    client = mock.MagicMock()

    def get_file(hash_=None, **kwargs):
        if hash_ in fail:
            raise hydrus_api.ConnectionError("Connection refused")
        return _StreamResponse([hash_.encode()])

    client.client.get_file.side_effect = get_file
    return client


def _serial_deduper(client):
    deduper = _Deduper.make(full_speed=True)
    deduper.client = client
    deduper.should_skip_step_fn = None
    deduper.page_logger = mock.MagicMock()
    return deduper


def _auto_deduper(client):
    deduper = dedup.HydrusVideoDeduplicator.__new__(dedup.HydrusVideoDeduplicator)
    deduper.db = _FakeDb()
    deduper.client = client
    deduper.job_count = 1
    deduper.gpu_decode = False
    deduper.gpu_decode_auto = True
    deduper.gpu_decode_available = False
    deduper.page_logger = mock.MagicMock()
    deduper.update_progress_callback = None
    deduper.should_skip_step_fn = None
    deduper.full_speed = True
    deduper.gpu_profile = None
    return deduper


def _hash(deduper, hashes, env="3"):
    with (
        mock.patch.dict(os.environ, {"HVD_HYDRUS_MAX_FAILURES": env}),
        mock.patch.object(dedup, "compute_phash", _compute),
        mock.patch.object(dedup, "video_prefers_gpu_decode", lambda _video: False),
        mock.patch.object(dedup, "memory_status", lambda: (100 * GIB, 128 * GIB)),
        mock.patch.object(dedup.FileHasher, "_sleep_unless_cancelled", return_value=True),  # skip the 3 s wait
    ):
        return deduper.add_perceptual_hashes_to_db(hashes)


class TestSettingAndClassification(unittest.TestCase):
    def test_env_var(self):
        cases = {"": 3, "0": 0, "5": 5, " 2 ": 2}
        for value, expected in cases.items():
            with mock.patch.dict(os.environ, {"HVD_HYDRUS_MAX_FAILURES": value}):
                self.assertEqual(dedup.hydrus_max_failures(), expected, value)
        for value in ("abc", "-1"):
            with mock.patch.dict(os.environ, {"HVD_HYDRUS_MAX_FAILURES": value}), self.assertWarns(UserWarning):
                self.assertEqual(dedup.hydrus_max_failures(), 3)

    def test_connection_failures(self):
        for exc in (
            hydrus_api.ConnectionError("refused"),
            requests.ConnectTimeout("connect timeout"),
            requests.ReadTimeout("read timeout"),
            requests.ConnectionError("reset"),
            requests.exceptions.ChunkedEncodingError("dropped mid-download"),
            ConnectionResetError("reset"),
        ):
            self.assertTrue(dedup.is_hydrus_connection_failure(exc), exc)
            self.assertTrue(dedup.is_hydrus_connection_failure(dedup.HydrusApiException(exc)), exc)

    def test_not_connection_failures(self):
        for exc in (
            hydrus_api.ServerError(mock.MagicMock()),  # Hydrus answered
            hydrus_api.MissingParameter(mock.MagicMock()),
            dedup.FailedPerceptualHashException("corrupt video"),
            ValueError("x"),
        ):
            self.assertFalse(dedup.is_hydrus_connection_failure(exc), exc)
            self.assertFalse(dedup.is_hydrus_connection_failure(dedup.HydrusApiException(exc)), exc)

    def test_counter_resets_on_success_and_on_an_answer(self):
        counter = dedup.HydrusFailureCounter(limit=3)
        down = hydrus_api.ConnectionError("refused")
        counter.failure(down)
        counter.failure(down)
        counter.success()
        counter.failure(down)
        counter.failure(down)
        counter.failure(hydrus_api.ServerError(mock.MagicMock()))  # an error answer still means Hydrus is up
        counter.failure(down)
        counter.failure(down)
        with self.assertRaises(dedup.HydrusStoppedRespondingError) as ctx:
            counter.failure(down)
        self.assertEqual(ctx.exception.failures, 3)
        off = dedup.HydrusFailureCounter(limit=0)
        for _ in range(50):
            off.failure(down)


class TestHashingCutoff(unittest.TestCase):
    def _assert_stopped(self, deduper, hashes):
        with self.assertRaises(dedup.HydrusStoppedRespondingError) as ctx:
            _hash(deduper, hashes)
        stats = ctx.exception.stats
        self.assertIsNotNone(stats)
        self.assertEqual(stats.failed_from_api_errors_count, 3)
        self.assertEqual(stats.failed_from_phash_count, 0)
        deduper.page_logger.add_failed_video.assert_not_called()  # not marked failed: retried next run
        return stats

    def test_serial_stops_after_three_in_a_row_and_keeps_progress(self):
        hashes = ["a", "b", "c", "d", "e", "f", "g"]
        deduper = _serial_deduper(_client(fail={"c", "d", "e", "f", "g"}))
        stats = self._assert_stopped(deduper, hashes)
        self.assertEqual(stats.success_hash_count, 2)
        self.assertEqual(sorted(deduper.db.saved), ["a", "b"])
        requested = [c.kwargs.get("hash_") for c in deduper.client.client.get_file.call_args_list]
        self.assertNotIn("g", requested)  # stopped instead of failing through every remaining file

    def test_auto_mode_stops_after_three_in_a_row(self):
        hashes = ["a", "b", "c", "d", "e", "f", "g", "h"]
        deduper = _auto_deduper(_client(fail={"b", "c", "d", "e", "f", "g", "h"}))
        self._assert_stopped(deduper, hashes)
        self.assertEqual(sorted(deduper.db.saved), ["a"])

    def test_success_resets_the_count(self):
        hashes = ["a", "b", "c", "d", "e", "f", "g"]
        deduper = _serial_deduper(_client(fail={"b", "c", "e", "f"}))
        stats = _hash(deduper, hashes)
        self.assertEqual(stats.success_hash_count, 3)
        self.assertEqual(stats.failed_from_api_errors_count, 4)
        deduper.page_logger.add_failed_video.assert_not_called()

    def test_zero_turns_the_cutoff_off(self):
        hashes = ["a", "b", "c", "d", "e", "f"]
        deduper = _serial_deduper(_client(fail={"b", "c", "d", "e", "f"}))
        stats = _hash(deduper, hashes, env="0")
        self.assertEqual(stats.failed_from_api_errors_count, 5)


class TestSendCutoff(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(dedup, "HYDRUS_SEND_RETRY_DELAY_S", 0.0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _wrap(self, send, env="3"):
        with mock.patch.dict(os.environ, {"HVD_HYDRUS_MAX_FAILURES": env}):
            return dedup.send_with_outage_cutoff(send)

    def test_retries_a_pair_until_hydrus_answers(self):
        send = mock.MagicMock(side_effect=[hydrus_api.ConnectionError("refused"), requests.ReadTimeout("t"), None])
        self._wrap(send)("a", "b")
        self.assertEqual(send.call_count, 3)

    def test_stops_after_three_failures_in_a_row(self):
        send = mock.MagicMock(side_effect=hydrus_api.ConnectionError("refused"))
        with self.assertRaises(dedup.HydrusStoppedRespondingError):
            self._wrap(send)("a", "b")
        self.assertEqual(send.call_count, 3)

    def test_other_errors_are_raised_at_once(self):
        error = hydrus_api.ServerError(mock.MagicMock())
        send = mock.MagicMock(side_effect=error)
        with self.assertRaises(hydrus_api.ServerError):
            self._wrap(send)("a", "b")
        self.assertEqual(send.call_count, 1)

    def test_zero_leaves_send_unchanged(self):
        send = mock.MagicMock()
        self.assertIs(self._wrap(send, env="0"), send)


class TestRunContinuesCleanly(unittest.TestCase):
    def _deduper(self):
        d = dedup.HydrusVideoDeduplicator.__new__(dedup.HydrusVideoDeduplicator)
        d.db = mock.MagicMock()
        d.client = mock.MagicMock()
        d.client.get_video_hashes.return_value = ["a"]
        d.filter_unhashed = lambda hashes: hashes
        d.search_tags = []
        d.hydlog = mock.MagicMock()
        d.update_progress_callback = None
        d.gpu_decode_auto = False
        d.page_logger = mock.MagicMock()
        d.page_logger.sent = 0
        d.dry_run = False
        d.process_phashed_file_queue = mock.MagicMock()
        d.run_maintenance = mock.MagicMock()
        d.find_potential_duplicates = mock.MagicMock(return_value=0)
        return d

    def _printed(self, printer) -> str:
        return "\n".join(str(c.args[0]) for c in printer.call_args_list if c.args)

    def test_outage_while_hashing_warns_once_and_skips_sending(self):
        d = self._deduper()
        exc = dedup.HydrusStoppedRespondingError(3)
        exc.stats = dedup.PerceptualHashingStats(success_hash_count=2, failed_from_api_errors_count=3)
        d.add_perceptual_hashes_to_db = mock.MagicMock(side_effect=exc)
        with mock.patch.object(dedup, "print") as printer:
            d._deduplicate_body(skip_hashing=False)
        out = self._printed(printer)
        self.assertEqual(out.count("WARNING: Hydrus stopped responding"), 1)
        self.assertIn("perceptual hashing was stopped", out)
        d.process_phashed_file_queue.assert_called_once()  # the hashes saved so far still go into the tree
        d.find_potential_duplicates.assert_not_called()  # no point sending pairs to a Hydrus that is down

    def test_outage_while_sending_warns(self):
        d = self._deduper()
        d.find_potential_duplicates.side_effect = dedup.HydrusStoppedRespondingError(3)
        with mock.patch.object(dedup, "print") as printer:
            self.assertEqual(d._deduplicate_body(skip_hashing=True), 0)
        out = self._printed(printer)
        self.assertEqual(out.count("WARNING: Hydrus stopped responding"), 1)
        self.assertIn("searching for duplicates was stopped", out)
