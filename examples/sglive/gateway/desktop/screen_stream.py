"""Persistent ScreenCaptureKit capture for a native observation session."""

from __future__ import annotations

import math
import threading
import time
from collections import Counter
from concurrent.futures import Future, TimeoutError

import AppKit
import CoreMedia as CM
import libdispatch
import objc
import Quartz as Q
import ScreenCaptureKit as SC

FRAME_WAIT_S = 0.05
STREAM_FPS = 30
FRAME_STATUS_NAMES = {
    SC.SCFrameStatusComplete: "complete",
    SC.SCFrameStatusIdle: "idle",
    SC.SCFrameStatusBlank: "blank",
    SC.SCFrameStatusSuspended: "suspended",
    SC.SCFrameStatusStarted: "started",
    SC.SCFrameStatusStopped: "stopped",
}


class ScreenOutput(AppKit.NSObject, protocols=[objc.protocolNamed("SCStreamOutput")]):
    def stream_didOutputSampleBuffer_ofType_(self, stream, sample, output_type):
        if output_type != SC.SCStreamOutputTypeScreen or not CM.CMSampleBufferIsValid(
            sample
        ):
            return
        attachments = CM.CMSampleBufferGetSampleAttachmentsArray(sample, False)
        status = attachments[0].get(SC.SCStreamFrameInfoStatus) if attachments else None
        with self.condition:
            if status == SC.SCFrameStatusStarted:
                self.latest = None
                self.latest_idle_at = None
                self.status_counts.clear()
            self.status_counts[FRAME_STATUS_NAMES.get(status, "unknown")] += 1
            if status in (
                SC.SCFrameStatusBlank,
                SC.SCFrameStatusSuspended,
                SC.SCFrameStatusStopped,
            ):
                self.latest = None
            elif status in (SC.SCFrameStatusComplete, SC.SCFrameStatusIdle):
                timestamp = CM.CMSampleBufferGetPresentationTimeStamp(sample)
                presented = CM.CMTimeGetSeconds(timestamp)
                acquired_at = None
                if timestamp.flags & CM.kCMTimeFlags_Valid and math.isfinite(presented):
                    host_now = CM.CMTimeGetSeconds(
                        CM.CMClockGetTime(CM.CMClockGetHostTimeClock())
                    )
                    acquired_at = time.monotonic() - (host_now - presented)
                if status == SC.SCFrameStatusIdle:
                    self.latest_idle_at = acquired_at
                elif acquired_at is not None:
                    image = CM.CMSampleBufferGetImageBuffer(sample)
                    if image is not None:
                        self.latest = image, acquired_at
            self.condition.notify_all()


class ScreenStream:
    """Own one bounded stream until the session ends or its configuration changes."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.condition = threading.Condition()
        self.stream = self.output = self.key = self.configuration = None
        self.context = None
        self.queue = libdispatch.dispatch_queue_create(b"sglive.capture", None)
        self.generation = 0
        self.stream_generation = None
        self.missed_fence = None
        self.starts = self.stops = self.reads = 0

    def _stop(self, deadline: float) -> None:
        stream = self.stream
        self.stream = self.output = self.key = self.configuration = None
        self.stream_generation = None
        self.missed_fence = None
        if stream is not None:
            self.stops += 1
            stopped = Future()
            stream.stopCaptureWithCompletionHandler_(
                lambda error: stopped.set_result(error)
            )
            try:
                stopped.result(timeout=max(0, deadline - time.monotonic()))
            except TimeoutError:
                pass

    def invalidate(self, generation: int | None = None) -> int | None:
        if generation is not None and generation != self.generation:
            return None
        expired = self.generation
        self.generation += 1
        return expired

    def close(self, expired: int | None = None) -> None:
        if expired is None:
            expired = self.invalidate()
        with self.lock:
            if self.stream_generation == expired:
                self._stop(time.monotonic() + 2)
        with self.condition:
            self.condition.notify_all()

    def configuration_for(self, key: tuple, generation: int, deadline: float):
        if not self.lock.acquire(timeout=max(0, deadline - time.monotonic())):
            raise TimeoutError("Capture busy")
        try:
            if generation != self.generation:
                raise TimeoutError("Capture session ended")
            if self.key == key and self.stream_generation == generation:
                return self.configuration
            return None
        finally:
            self.lock.release()

    def frame(
        self,
        key: tuple,
        discover,
        not_before: float,
        deadline: float,
        generation: int,
        timings: dict | None = None,
    ):
        if timings is not None:
            timings.update(not_before=not_before, stream_generation=generation)
        if not self.lock.acquire(timeout=max(0, deadline - time.monotonic())):
            raise TimeoutError("Capture busy")
        try:
            if generation != self.generation or time.monotonic() >= deadline:
                raise TimeoutError("Capture session ended")
            if self.key != key or self.stream_generation != generation:
                initialization = time.monotonic()
                if timings is not None:
                    timings["stream_initializations"] = 1
                self._stop(deadline)
                capture, configuration = discover(deadline)
                if generation != self.generation or time.monotonic() >= deadline:
                    raise TimeoutError("Capture session ended")
                stream = SC.SCStream.alloc().initWithFilter_configuration_delegate_(
                    capture, configuration, None
                )
                output = ScreenOutput.alloc().init()
                output.condition, output.latest = self.condition, None
                output.latest_idle_at = None
                output.status_counts = Counter()
                added, error = stream.addStreamOutput_type_sampleHandlerQueue_error_(
                    output, SC.SCStreamOutputTypeScreen, self.queue, None
                )
                if not added:
                    raise RuntimeError(f"Cannot add screen stream output: {error}")
                self.stream, self.output, self.key = stream, output, key
                self.stream_generation = generation
                self.configuration = capture, configuration
                started = Future()
                stream.startCaptureWithCompletionHandler_(
                    lambda error: started.set_result(error)
                )
                try:
                    error = started.result(timeout=max(0, deadline - time.monotonic()))
                    if error is not None:
                        raise RuntimeError(f"Cannot start screen stream: {error}")
                    if generation != self.generation:
                        raise TimeoutError("Capture session ended")
                except (RuntimeError, TimeoutError):
                    self._stop(deadline)
                    raise
                self.starts += 1
                if timings is not None:
                    timings["stream_init_ms"] = (
                        time.monotonic() - initialization
                    ) * 1000
            output = self.output
            waiting = time.monotonic()
            with self.condition:
                waited = False

                def report(outcome):
                    if timings is not None:
                        timings["stream_outcome"] = outcome
                        timings["not_before"] = not_before
                        timings["latest_complete_at"] = (
                            output.latest[1] if output.latest else None
                        )
                        timings["latest_idle_at"] = output.latest_idle_at
                        timings["stream_generation"] = generation
                        timings["frame_status_counts"] = dict(output.status_counts)
                        timings["stream_wait_ms"] = (time.monotonic() - waiting) * 1000

                until = min(deadline, time.monotonic() + FRAME_WAIT_S)
                while output.latest is None or output.latest[1] < not_before:
                    if generation != self.generation:
                        raise TimeoutError("Capture session ended")
                    if self.missed_fence == not_before:
                        report("miss_skipped")
                        raise TimeoutError("No fresh complete screen frame")
                    remaining = until - time.monotonic()
                    if remaining <= 0:
                        self.missed_fence = not_before
                        report("miss_waited")
                        raise TimeoutError("No fresh complete screen frame")
                    waited = True
                    self.condition.wait(remaining)
                if generation != self.generation:
                    raise TimeoutError("Capture session ended")
                self.reads += 1
                self.missed_fence = None
                report("hit_waited" if waited else "hit_immediate")
                if timings is not None:
                    timings["stream_frame_hit"] = 1
                return output.latest
        finally:
            self.lock.release()

    def cgimage(self, pixel_buffer):
        image = Q.CIImage.imageWithCVPixelBuffer_(pixel_buffer)
        if self.context is None:
            self.context = Q.CIContext.contextWithOptions_(None)
        return self.context.createCGImage_fromRect_(image, image.extent())
