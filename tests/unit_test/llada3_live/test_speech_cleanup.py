"""Verify MTP cancellation, slot ownership and post-warmup collection."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.mtp_speech import MTPSpeech, Speech


class SpeechTests(unittest.IsolatedAsyncioTestCase):
    async def test_cleanup(self):
        service = object.__new__(MTPSpeech)
        job = Speech()
        job.cancelled = threading.Event()
        job.future = asyncio.get_running_loop().create_future()
        job.events.put_nowait({"type": "audio"})
        service.jobs = {job.id: job}
        service.cleanup_tasks = set()
        # Stream disconnect and explicit cancellation can race. Do not free
        # the slot until the synthesis thread has actually returned.
        closing = asyncio.create_task(service.close_stream(job.id))
        cancel = asyncio.create_task(service.cancel(job.id))
        await asyncio.sleep(0)
        self.assertTrue(job.cancelled.is_set())
        self.assertIn(job.id, service.jobs)
        job.future.set_result(None)
        await asyncio.gather(closing, cancel)
        self.assertNotIn(job.id, service.jobs)
        self.assertEqual(job.events.get_nowait()["type"], "cancelled")
        self.assertTrue(job.events.empty())
        await service.cancel(job.id)

    async def test_gc_only_after_sglang_warmup(self):
        service = object.__new__(MTPSpeech)
        with (
            ThreadPoolExecutor(1) as executor,
            patch("duplex_live.mtp_speech.gc") as gc,
        ):
            service.executor = executor
            service.initialize = Mock()
            service.backend = "torch"
            await service.start()
            gc.collect.assert_not_called()
            gc.freeze.assert_not_called()
            service.backend = "sglang"
            service.initialize.side_effect = RuntimeError("warmup failed")
            with self.assertRaises(RuntimeError):
                await service.start()
            gc.freeze.assert_not_called()
            service.initialize.side_effect = None
            await service.start()
            gc.collect.assert_called_once_with()
            gc.freeze.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
