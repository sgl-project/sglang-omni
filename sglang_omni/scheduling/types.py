# SPDX-License-Identifier: Apache-2.0
"""Scheduling types used by OmniScheduler and SGLang components."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import (
    TYPE_CHECKING,
    Generic,
    Literal,
    NotRequired,
    Protocol,
    SupportsIndex,
    SupportsInt,
)

from typing_extensions import TypedDict, TypeVar

from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.message import OutgoingMessage

if TYPE_CHECKING:
    import torch
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
else:
    pass


class SchedulerStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()
    ABORTED = auto()


@dataclass
class SchedulerRequest:
    request_id: str
    status: SchedulerStatus = SchedulerStatus.WAITING
    data: ARRequestData | None = None
    error: Exception | None = None
    arrival_time: float = 0.0
    finish_time: float | None = None


ValueT = TypeVar("ValueT", default=object)


@dataclass(slots=True, frozen=True)
class PreparedResult:
    """Wait for the copy before checking whether the result still needs CPU work."""

    wait_for_copy: Callable[[], None]
    finish: Callable[[], StagePayload]


@dataclass(slots=True, frozen=True)
class DeferredResult:
    """Reserve host memory before preparing a result on the decode thread."""

    prepare: Callable[[], PreparedResult]
    buffer_bytes: int


class CompletionFuture(Protocol):
    def done(self) -> bool: ...

    def result(self, timeout: float | None = None) -> object: ...


@dataclass(slots=True)
class DeferredAdmission(Generic[ValueT]):
    value: ValueT
    ready: CompletionFuture


@dataclass
class SchedulerOutput:
    requests: list[SchedulerRequest]
    batch_data: ScheduleBatch | None
    step_id: int = 0

    @property
    def request_ids(self) -> list[str]:
        return [r.request_id for r in self.requests]

    @property
    def chunked_request(self) -> Req | None:
        """The request whose prompt chunk this step runs before its last chunk."""
        # note (ratish): a decode batch that began as a prefill batch keeps that batch's chunked_req.
        if self.batch_data.forward_mode.is_extend():
            return self.batch_data.chunked_req
        else:
            return None


@dataclass
class RequestOutput:
    request_id: str
    data: str | bytes | bytearray | SupportsInt | SupportsIndex | None = None
    finished: bool = False
    extra: dict[str, torch.Tensor] | None = None


@dataclass
class ModelRunnerOutput:
    outputs: dict[str, RequestOutput]
    req_ids: list[str] = field(default_factory=list)
    req_id_to_index: dict[str, int] = field(default_factory=dict)
    can_run_cuda_graph: bool = False
    # Reporting tokens for this completed step. These are deliberately separate
    # from the GPU FutureMap relay used as the next forward's input.
    next_token_ids: "torch.Tensor | None" = None
    # Optional pinned-host copy used for CPU-side result processing without a
    # pageable device-to-host synchronization.
    host_token_ids: "torch.Tensor | None" = None


class TranscriptWord(TypedDict):
    """One word with start and end in seconds from the beginning of the audio."""

    word: str
    start: float
    end: float


class SpecTokensDetailsDict(TypedDict):
    """Per-request speculative decoding statistics a finished request reports."""

    spec_accept_rate: NotRequired[float]
    spec_accept_length: float
    spec_num_correct_drafts: int
    spec_num_proposed_drafts: NotRequired[int]
    spec_verify_ct: int
    spec_correct_drafts_histogram: list[int]


def chunked_spec_tokens_details(
    chunk_details: list[SpecTokensDetailsDict | None],
) -> SpecTokensDetailsDict | None:
    """Speculative decoding statistics of a chunked upload: the counts of its kept chunks, summed.

    A chunk reports none when it is silent or no verify decoded it, and so does the upload when every chunk does.
    """
    reported_details = [details for details in chunk_details if details is not None]
    if not reported_details:
        return None
    else:
        pass
    verify_count = sum(details["spec_verify_ct"] for details in reported_details)
    correct_draft_count = sum(
        details["spec_num_correct_drafts"] for details in reported_details
    )
    # A request's histogram grows to the most drafts one of its verifies accepted, so chunks differ in length.
    histogram = [0] * max(
        len(details["spec_correct_drafts_histogram"]) for details in reported_details
    )
    for details in reported_details:
        for accepted_draft_count, verify_rounds in enumerate(
            details["spec_correct_drafts_histogram"]
        ):
            histogram[accepted_draft_count] += verify_rounds
    upload_details = SpecTokensDetailsDict(
        # A chunk's accept length is its output tokens over its verifies, so weighting by verifies gives the upload's tokens over its verifies.
        spec_accept_length=sum(
            details["spec_accept_length"] * details["spec_verify_ct"]
            for details in reported_details
        )
        / verify_count,
        spec_num_correct_drafts=correct_draft_count,
        spec_verify_ct=verify_count,
        spec_correct_drafts_histogram=histogram,
    )
    # A chunk leaves the proposed count out under an adaptive draft width, and the upload's rate needs every chunk's.
    if all("spec_num_proposed_drafts" in details for details in reported_details):
        proposed_draft_count = sum(
            details["spec_num_proposed_drafts"] for details in reported_details
        )
        upload_details["spec_num_proposed_drafts"] = proposed_draft_count
        upload_details["spec_accept_rate"] = correct_draft_count / proposed_draft_count
    else:
        pass
    return upload_details


MAX_BEAM_WIDTH = 16
# A finished beam scores cum_logprob / num_tokens ** length_penalty in Python floats; within +-10 that power stays finite and nonzero for any context length below 1e30 tokens.
MAX_BEAM_LENGTH_PENALTY = 10.0


class BeamLogitRules(Protocol):
    """Model rules that mask a beam group's next-token scores before each selection."""

    def mask_scores(self, scores: torch.Tensor, step_index: int) -> None:
        """Set the disallowed tokens of scores [rows, vocab] to -inf; step_index counts generated tokens."""

    def advance(
        self, parent_indices: torch.Tensor, next_token_ids: torch.Tensor
    ) -> None:
        """Follow the survivors: beam i continues beam parent_indices[i] with next_token_ids[i]."""


DiversityMode = Literal["parent", "rank"]
DIVERSITY_MODES: tuple[DiversityMode, ...] = ("parent", "rank")
EARLY_STOPPING_VALUES: dict[str, bool | Literal["never"]] = {
    "true": True,
    "false": False,
    "never": "never",
}


def parse_beam_diversity_mode(raw: object) -> DiversityMode:
    """beam_search_diversity_mode: "parent" (the default, TensorRT-LLM's beam kernel) or "rank" (the rule #4331 gave)."""
    if raw is None:
        return "parent"
    elif isinstance(raw, str) and raw.strip().lower() in DIVERSITY_MODES:
        return raw.strip().lower()  # type: ignore[return-value]
    else:
        raise ValueError(
            f'beam_search_diversity_mode must be "parent" or "rank", got {raw!r}'
        )


def parse_beam_early_stopping(raw: object) -> bool | Literal["never"]:
    """Hugging Face's early_stopping values, True, False or "never"; form fields send them as the strings "true", "false" and "never"."""
    if raw is None:
        return False
    elif isinstance(raw, bool):
        return raw
    elif isinstance(raw, str) and raw.strip().lower() in EARLY_STOPPING_VALUES:
        return EARLY_STOPPING_VALUES[raw.strip().lower()]
    else:
        raise ValueError(
            'beam_search_early_stopping must be true, false or "never", ' f"got {raw!r}"
        )


@dataclass(frozen=True, kw_only=True)
class BeamSearchSettings:
    beam_width: int
    diversity_rate: float
    # The beam repetition penalty of TensorRT-LLM and Hugging Face when not 1; it counts each beam's decoder prompt, prompt_token_ids, as well as its generated tokens.
    repetition_penalty: float = 1.0
    prompt_token_ids: tuple[int, ...] = ()
    logit_rules: BeamLogitRules | None
    # "parent": TensorRT-LLM's beam kernel, rate * the parent beam's index. "rank": rate * (rank within parent % beam_width), the rule #4331 gave.
    diversity_mode: DiversityMode = "parent"
    length_penalty: float = 1.0
    early_stopping: bool | Literal["never"] = False


@dataclass(frozen=True, kw_only=True)
class BeamHypothesis:
    token_ids: list[int]
    token_logprobs: list[float]
    cumulative_logprob: float
    score: float
    finish_reason: Literal["stop", "length"]


@dataclass
class ARRequestData:
    """Backend-neutral autoregressive request state."""

    input_ids: "torch.Tensor | None" = None
    attention_mask: "torch.Tensor | None" = None
    model_inputs: dict[str, object] = field(default_factory=dict)
    output_ids: list[int] = field(default_factory=list)
    extra_model_outputs: dict[str, torch.Tensor | list[torch.Tensor] | list[int]] = (
        field(default_factory=dict)
    )
    finish_reason: str | None = None
    weight_version: str | None = None
    spec_tokens_details: SpecTokensDetailsDict | None = None
    return_logprob: bool = False
    output_token_logprobs: list[list[float | int]] = field(default_factory=list)
    capture_model_output_keys: tuple[str, ...] = ()
    max_new_tokens: int | None = None
    enforce_request_limits: bool = False
    temperature: float = 0.0
    decode_path: Literal["plain", "spec"] = "plain"
    fallback_reason: str | None = None
    # note(ratish): the scheduler clears both on every request it finishes and
    # compacts the history of every request it retracts, whatever the model.
    prefill_input_embeds: "torch.Tensor | None" = None
    decode_input_embeds: list["torch.Tensor"] | None = field(default_factory=list)
    beam_search: BeamSearchSettings | None = None
    beam_hypotheses: list[BeamHypothesis] | None = None


RequestDataT = TypeVar("RequestDataT", bound=ARRequestData, default=ARRequestData)
RequestDataInput = TypeVar(
    "RequestDataInput",
    bound=ARRequestData,
    default=ARRequestData,
    contravariant=True,
)


class StreamOutputBuilder(Protocol[RequestDataInput]):
    def __call__(
        self,
        request_id: str,
        request_data: RequestDataInput,
        request_output: RequestOutput,
        /,
    ) -> Iterable[OutgoingMessage]: ...


def speculative_presence_penalty_of(request: Req) -> float:
    """The presence_penalty select_decode_path took over from SGLang for this request, or zero.

    SamplingParams is a slotted msgspec struct, so the value cannot live beside presence_penalty, and a request SGLang builds without passing through admission carries no attribute at all.
    """
    return getattr(request, "speculative_presence_penalty", 0.0)


def sampled_logprobs_to_list(
    next_token_logprobs: torch.Tensor | None,
) -> list[float] | None:
    """Convert sampler-produced per-row selected-token logprobs to a list.

    The sampler owns logprob semantics such as temperature and original-logprob
    mode. Rollout code should preserve those selected-token values instead of
    recomputing logprobs from logits.
    """

    if next_token_logprobs is None:
        return None
    else:
        pass
    if hasattr(next_token_logprobs, "detach"):
        values = next_token_logprobs.detach().float().cpu().tolist()
    elif hasattr(next_token_logprobs, "tolist"):
        values = next_token_logprobs.tolist()
    else:
        values = next_token_logprobs
    if isinstance(values, (int, float)):
        return [float(values)]
    else:
        pass
    if not isinstance(values, (list, tuple)):
        return None
    else:
        pass

    out: list[float] = []
    for value in values:
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                return None
            else:
                pass
            value = value[0]
        else:
            pass
        out.append(float(value))
    return out
