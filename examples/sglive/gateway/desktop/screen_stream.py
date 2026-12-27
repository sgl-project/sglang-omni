"""Demand-driven ScreenCaptureKit frames for the native desktop."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, TimeoutError

import AppKit
import CoreMedia as CM
import libdispatch
import objc
import Quartz as Q
import ScreenCaptureKit as SC

FRAME_WAIT_S = 0.25
STREAM_IDLE_S = 0.5


class ScreenOutput(AppKit.NSObject, protocols=[objc.protocolNamed("SCStreamOutput")]):
    def stream_didOutputSampleBuffer_ofType_(self, stream, sample, output_type):
        if output_type != SC.SCStreamOutputTypeScreen or not CM.CMSampleBufferIsValid(
            sample
        ):
            return
        attachments = CM.CMSampleBufferGetSampleAttachmentsArray(sample, False)
        if (
            not attachments
            or attachments[0].get(SC.SCStreamFrameInfoStatus)
            != SC.SCFrameStatusComplete
        ):
            return
        image = CM.CMSampleBufferGetImageBuffer(sample)
        if image is not None:
            host_now = CM.CMTimeGetSeconds(
                CM.CMClockGetTime(CM.CMClockGetHostTimeClock())
            )
            presented = CM.CMTimeGetSeconds(
                CM.CMSampleBufferGetPresentationTimeStamp(sample)
            )
            acquired_at = time.monotonic() - max(0, host_now - presented)
            with self.condition:
                self.latest = image, acquired_at
                self.condition.notify_all()


class ScreenStream:
    """Keep one frame while observation requests remain active."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.condition = threading.Condition()
        self.output = None
        self.stream = None
        self.key = None
        self.timer: threading.Timer | None = None
        self.context = None
        self.queue = libdispatch.dispatch_queue_create(b"sglive.capture", None)
        self.generation = 0

    def close(self) -> None:
        with self.lock:
            self.generation += 1
            if self.timer is not None:
                self.timer.cancel()
                self.timer = None
            if self.stream is not None:
                stopped = Future()
                self.stream.stopCaptureWithCompletionHandler_(
                    lambda error: stopped.set_result(error)
                )
                try:
                    stopped.result(timeout=2)
                except TimeoutError:
                    pass
                self.stream = None
                self.key = None
            with self.condition:
                self.output = None

    def expire(self, generation: int) -> None:
        with self.lock:
            if generation == self.generation:
                self.close()

    def frame(self, key: tuple, content_filter, configuration, not_before: float):
        with self.lock:
            if self.key != key:
                self.close()
                stream = SC.SCStream.alloc().initWithFilter_configuration_delegate_(
                    content_filter, configuration, None
                )
                output = ScreenOutput.alloc().init()
                output.condition = self.condition
                output.latest = None
                added, error = stream.addStreamOutput_type_sampleHandlerQueue_error_(
                    output, SC.SCStreamOutputTypeScreen, self.queue, None
                )
                if not added:
                    raise RuntimeError(f"Cannot add screen stream output: {error}")
                self.stream, self.key, self.output = stream, key, output
                started = Future()
                stream.startCaptureWithCompletionHandler_(
                    lambda error: started.set_result(error)
                )
                try:
                    error = started.result(timeout=2)
                    if error is not None:
                        raise RuntimeError(f"Cannot start screen stream: {error}")
                except (RuntimeError, TimeoutError):
                    self.close()
                    raise
            self.generation += 1
            if self.timer is not None:
                self.timer.cancel()
            self.timer = threading.Timer(STREAM_IDLE_S, self.expire, (self.generation,))
            self.timer.daemon = True
            self.timer.start()
            deadline = time.monotonic() + FRAME_WAIT_S
            with self.condition:
                while self.output.latest is None or self.output.latest[1] < not_before:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("No fresh screen frame")
                    self.condition.wait(remaining)
                image, acquired_at = self.output.latest
            ci_image = Q.CIImage.imageWithCVPixelBuffer_(image)
            if self.context is None:
                self.context = Q.CIContext.contextWithOptions_(None)
            return (
                self.context.createCGImage_fromRect_(ci_image, ci_image.extent()),
                acquired_at,
            )
