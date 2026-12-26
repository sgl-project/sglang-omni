# SPDX-License-Identifier: Apache-2.0
"""Download each service's Hugging Face models ahead of its startup."""

import asyncio
import concurrent.futures
import logging
import os
import threading
import time
from dataclasses import dataclass, field

from huggingface_hub import snapshot_download

from sglang_omni.config.schema import ServiceConfig

logger = logging.getLogger(__name__)

PREFETCH_ENV = "SGLANG_OMNI_PREFETCH_SERVICE_MODELS"
# A service that sets one of these reads another cache or Hub than the launcher would
# fill, so its models are left to the service.
SERVICE_HUB_ENV_KEYS = ("HF_HOME", "HF_HUB_CACHE", "HF_ENDPOINT", "HF_TOKEN")
# The values huggingface_hub reads as true for HF_HUB_OFFLINE.
HUB_ENV_TRUE_VALUES = {"1", "ON", "YES", "TRUE"}
MODEL_FLAGS = (
    ("--model-path", "--revision"),
    ("--speculative-draft-model-path", "--speculative-draft-model-revision"),
)


@dataclass(frozen=True, kw_only=True)
class ModelSpec:
    """One Hugging Face snapshot a service loads."""

    repo_id: str
    revision: str | None


def flag_value(command: list[str], flag: str) -> str | None:
    for index, argument in enumerate(command):
        if argument == flag and index + 1 < len(command):
            return command[index + 1]
        elif argument.startswith(f"{flag}="):
            return argument.removeprefix(f"{flag}=")
        else:
            pass
    return None


def positional_model_path(command: list[str]) -> str | None:
    """The model a serve command names as its first word after serve, as in sgl-omni serve Qwen/Qwen3-ASR-1.7B."""
    # note: ServeCommand.parse_args in sglang_omni/cli/serve.py rewrites this
    # word to --model-path, and sglang serve does the same.
    if "serve" not in command:
        return None
    else:
        next_words = command[command.index("serve") + 1 :]
        if next_words and not next_words[0].startswith("-"):
            return next_words[0]
        else:
            return None


def service_model_specs(command: list[str]) -> list[ModelSpec]:
    """The Hub models a service command names: its model and its draft model."""
    specs: list[ModelSpec] = []
    for path_flag, revision_flag in MODEL_FLAGS:
        repo_id = flag_value(command, path_flag)
        if repo_id is None and path_flag == "--model-path":
            repo_id = positional_model_path(command)
        else:
            pass
        if repo_id is not None and not os.path.isdir(repo_id):
            # note: sgl-omni serve pins a version as repo@revision (see
            # resolve_checkpoint in sglang_omni/utils/checkpoint.py);
            # sglang.launch_server uses --revision instead.
            repo_id, _, pinned_revision = repo_id.partition("@")
            specs.append(
                ModelSpec(
                    repo_id=repo_id,
                    revision=pinned_revision or flag_value(command, revision_flag),
                )
            )
        else:
            pass
    return specs


def should_prefetch(service: ServiceConfig) -> bool:
    if os.environ.get(PREFETCH_ENV, "1") == "0":
        return False
    elif any(
        environment.get("HF_HUB_OFFLINE", "").upper() in HUB_ENV_TRUE_VALUES
        for environment in (os.environ, service.env)
    ):
        return False
    else:
        return not any(key in service.env for key in SERVICE_HUB_ENV_KEYS)


def prefetch_model(spec: ModelSpec) -> None:
    start_seconds = time.monotonic()
    snapshot_download(spec.repo_id, revision=spec.revision)
    logger.info(
        f"prefetched {spec.repo_id!r} in {time.monotonic() - start_seconds:.2f} s"
    )


@dataclass(kw_only=True)
class ModelPrefetcher:
    """Downloads each service's models ahead of its startup, in startup order.

    A service's downloads start once its startup predecessors' downloads are done,
    so services that start one after another download one after another (each
    download gets the whole link) while services that start together download
    together. A model two services share downloads once.
    """

    services: list[ServiceConfig]
    service_downloads: dict[str, list[concurrent.futures.Future[None]]] = field(
        default_factory=dict
    )
    cancelled: threading.Event = field(default_factory=threading.Event)

    def start(self, dependencies: list[list[int]]) -> None:
        downloads: dict[ModelSpec, concurrent.futures.Future[None]] = {}
        downloads_done: list[concurrent.futures.Future[None]] = []
        for service_index, service in enumerate(self.services):
            if should_prefetch(service):
                specs = service_model_specs(service.command)
            else:
                specs = []
            new_downloads = {
                spec: concurrent.futures.Future[None]()
                for spec in specs
                if spec not in downloads
            }
            downloads.update(new_downloads)
            self.service_downloads[service.name] = [downloads[spec] for spec in specs]
            downloads_done.append(concurrent.futures.Future[None]())
            # note: daemon threads, so a failed or interrupted launch does not wait
            # for a download nobody needs any more.
            threading.Thread(
                target=self.download_in_turn,
                args=(
                    new_downloads,
                    [downloads_done[index] for index in dependencies[service_index]],
                    self.service_downloads[service.name],
                    downloads_done[service_index],
                ),
                daemon=True,
            ).start()

    def download_in_turn(
        self,
        new_downloads: dict[ModelSpec, concurrent.futures.Future[None]],
        predecessor_downloads_done: list[concurrent.futures.Future[None]],
        service_downloads: list[concurrent.futures.Future[None]],
        downloads_done: concurrent.futures.Future[None],
    ) -> None:
        concurrent.futures.wait(predecessor_downloads_done)
        for spec, download in new_downloads.items():
            if self.cancelled.is_set():
                pass
            else:
                try:
                    prefetch_model(spec)
                except Exception as error:  # noqa: BLE001
                    # note: the service downloads the model itself, so the real
                    # error surfaces there.
                    logger.warning(
                        f"prefetch of {spec.repo_id!r} failed, the service will "
                        f"download it: {error!r}"
                    )
            download.set_result(None)
        concurrent.futures.wait(service_downloads)
        downloads_done.set_result(None)

    async def wait_for(self, service: ServiceConfig) -> None:
        downloads = self.service_downloads.get(service.name, [])
        if downloads:
            wait_start_seconds = time.monotonic()
            await asyncio.gather(*map(asyncio.wrap_future, downloads))
            logger.info(
                f"service {service.name!r} waited "
                f"{time.monotonic() - wait_start_seconds:.2f} s for its models"
            )
        else:
            pass

    def cancel(self) -> None:
        self.cancelled.set()
