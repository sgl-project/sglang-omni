# SPDX-License-Identifier: Apache-2.0
"""Lightweight process-local coordination for FlashInfer sampling JIT prewarm.

Uses only the Python standard library at import time so stage bootstrap and
non-engine modules avoid importing torch, sglang, or flashinfer prematurely.
"""

from __future__ import annotations

import importlib
import logging
import os
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

logger = logging.getLogger(__name__)


class PrewarmHook(Protocol):
    def __call__(self) -> None: ...


@dataclass
class FlashInferPrewarmState:
    lock: threading.Lock
    worker: threading.Thread | None = None


class DeferredFlashInferLoadState(threading.local):
    depth: int = 0


FLASHINFER_PREWARM_STATE = FlashInferPrewarmState(lock=threading.Lock())
DEFERRED_FLASHINFER_LOAD_STATE = DeferredFlashInferLoadState()
FLASHINFER_PREWARM_WAIT_LOG_THRESHOLD_S = 0.5
TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


def deferred_flashinfer_hooks() -> list[PrewarmHook]:
    hooks = getattr(DEFERRED_FLASHINFER_LOAD_STATE, "hooks", None)
    if hooks is None:
        hooks = []
        DEFERRED_FLASHINFER_LOAD_STATE.hooks = hooks
    else:
        pass
    return hooks


def deferred_flashinfer_waiters() -> list[PrewarmHook]:
    waiters = getattr(DEFERRED_FLASHINFER_LOAD_STATE, "waiters", None)
    if waiters is None:
        waiters = []
        DEFERRED_FLASHINFER_LOAD_STATE.waiters = waiters
    else:
        pass
    return waiters


def is_flashinfer_sampling_load_deferred() -> bool:
    return DEFERRED_FLASHINFER_LOAD_STATE.depth > 0


def register_deferred_flashinfer_load(
    load_hook: PrewarmHook,
    wait_hook: PrewarmHook | None = None,
) -> None:
    """Schedule a FlashInfer sampling warmup hook for the end of the defer scope."""

    deferred_flashinfer_hooks().append(load_hook)
    if wait_hook is not None:
        register_flashinfer_prewarm_waiter(wait_hook)
    else:
        pass


def register_flashinfer_prewarm_waiter(wait_hook: PrewarmHook) -> None:
    """Ensure a background FlashInfer prewarm thread is joined when leaving the defer scope."""

    waiters = deferred_flashinfer_waiters()
    if wait_hook not in waiters:
        waiters.append(wait_hook)
    else:
        pass


def is_cuda_platform() -> bool:
    platforms_module = importlib.import_module("sglang_omni.platforms")
    return bool(platforms_module.current_platform.is_cuda())


def jit_compile_disabled_by_env() -> bool:
    crash_flag = os.environ.get("SGLANG_CRASH_ON_JIT_COMPILE", "").strip().lower()
    disable_flag = os.environ.get("FLASHINFER_DISABLE_JIT", "").strip().lower()
    return crash_flag in TRUTHY_ENV_VALUES or bool(disable_flag)


def load_flashinfer_sampling_spec() -> object:
    sampling_module = importlib.import_module("flashinfer.sampling")
    return sampling_module.gen_sampling_module()


def make_flashinfer_file_lock(lock_path: object) -> object:
    filelock_module = importlib.import_module("filelock")
    return filelock_module.FileLock(lock_path, thread_local=False)


def start_flashinfer_sampling_prewarm() -> bool:
    """Build FlashInfer sampling JIT module on a background CPU thread when needed."""

    if not is_cuda_platform():
        return False
    elif jit_compile_disabled_by_env():
        return False
    else:
        pass
    with FLASHINFER_PREWARM_STATE.lock:
        if (
            FLASHINFER_PREWARM_STATE.worker is not None
            and FLASHINFER_PREWARM_STATE.worker.is_alive()
        ):
            if is_flashinfer_sampling_load_deferred():
                register_flashinfer_prewarm_waiter(wait_flashinfer_sampling_prewarm)
            else:
                pass
            return True
        else:
            pass
        try:
            spec = load_flashinfer_sampling_spec()
            if spec.is_aot or spec.is_compiled:
                return False
            else:
                pass

            def build_sampling_module() -> None:
                try:
                    # note (0xtoward): share FlashInfer's per-module lock and re-check compilation so concurrent cold workers build once.
                    with make_flashinfer_file_lock(spec.lock_path):
                        if not spec.is_aot and not spec.is_compiled:
                            spec.build()
                        else:
                            pass
                except Exception:
                    logger.warning(
                        "Background FlashInfer sampling JIT prewarm failed; falling back to lazy load",
                        exc_info=True,
                    )

            # note (0xtoward): spec.build runs host nvcc and ninja only, so it overlaps GPU warmup safely.
            worker = threading.Thread(
                target=build_sampling_module,
                name="flashinfer-sampling-prewarm",
                daemon=True,
            )
            worker.start()
        except Exception:
            logger.warning(
                "Could not start background FlashInfer sampling JIT prewarm; falling back to lazy load",
                exc_info=True,
            )
            return False
        FLASHINFER_PREWARM_STATE.worker = worker
        if is_flashinfer_sampling_load_deferred():
            register_flashinfer_prewarm_waiter(wait_flashinfer_sampling_prewarm)
        else:
            pass
        return True


def wait_flashinfer_sampling_prewarm() -> None:
    """Wait for any in-flight FlashInfer sampling JIT prewarm to finish."""

    with FLASHINFER_PREWARM_STATE.lock:
        worker = FLASHINFER_PREWARM_STATE.worker
    if worker is not None:
        wait_start = time.monotonic()
        worker.join()
        waited = time.monotonic() - wait_start
        if waited >= FLASHINFER_PREWARM_WAIT_LOG_THRESHOLD_S:
            logger.info(
                f"Waited {waited:.2f} s for background FlashInfer sampling JIT prewarm"
            )
        else:
            pass
    else:
        pass


@contextmanager
def defer_flashinfer_sampling_load() -> Generator[None, None, None]:
    """Overlap FlashInfer sampling JIT compilation with remaining stage construction in this process."""

    DEFERRED_FLASHINFER_LOAD_STATE.depth += 1
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        DEFERRED_FLASHINFER_LOAD_STATE.depth -= 1
        if DEFERRED_FLASHINFER_LOAD_STATE.depth == 0:
            hooks = list(deferred_flashinfer_hooks())
            deferred_flashinfer_hooks().clear()
            waiters = list(deferred_flashinfer_waiters())
            deferred_flashinfer_waiters().clear()
            for wait_hook in waiters:
                wait_hook()
            if succeeded:
                for load_hook in hooks:
                    load_hook()
            else:
                pass
        else:
            pass
