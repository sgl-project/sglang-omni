# SPDX-License-Identifier: Apache-2.0
"""Every omni override takes the parameters of the method it overrides."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import sys
from types import FunctionType

from sglang.srt.managers.scheduler import Scheduler

import sglang_omni
from sglang_omni.model_runner.sglang_model_runner import is_serving_stack_import_error
from sglang_omni.scheduling.omni_scheduler import OmniScheduler

KNOWN_GAPS = {
    (
        "OmniScheduler.get_next_batch_to_run",
        "last_batch",
    ): "omni's own loops call it without arguments",
    (
        "OmniScheduler.get_next_batch_to_run",
        "running_batch",
    ): "omni's own loops call it without arguments",
    (
        "OmniPrefillScheduler.get_next_batch_to_run",
        "last_batch",
    ): "omni's own loops call it without arguments",
    (
        "OmniPrefillScheduler.get_next_batch_to_run",
        "running_batch",
    ): "omni's own loops call it without arguments",
    (
        "OmniDecodeScheduler.get_next_batch_to_run",
        "last_batch",
    ): "omni's own loops call it without arguments",
    (
        "OmniDecodeScheduler.get_next_batch_to_run",
        "running_batch",
    ): "omni's own loops call it without arguments",
    (
        "NemotronTalkerScheduler.get_next_batch_to_run",
        "last_batch",
    ): "omni's own loops call it without arguments",
    (
        "NemotronTalkerScheduler.get_next_batch_to_run",
        "running_batch",
    ): "omni's own loops call it without arguments",
    (
        "GPTSoVITSScheduler.get_next_batch_to_run",
        "last_batch",
    ): "omni's own loops call it without arguments",
    (
        "GPTSoVITSScheduler.get_next_batch_to_run",
        "running_batch",
    ): "omni's own loops call it without arguments",
    (
        "SGLModelRunner.post_capture_resize_kv_pool",
        "draft_runners",
    ): "only SGLang's scheduler constructor passes it, and omni resizes from its own runner",
    (
        "HYV3SpeechForCausalLM.forward",
        "input_embeds",
    ): "this model's batches carry no input embeddings",
    (
        "Ming3DenseTTSModel.forward",
        "get_embedding",
    ): "only an embedding request passes it",
    (
        "Ming3AudioThinker.load_weights",
        "is_nextn",
    ): "only the next-token draft loaders pass it",
    (
        "AppleOmniPlatform.get_device",
        "local_rank",
    ): "every caller passes the device index by position",
    (
        "OmniScheduler.flush_cache",
        "pp_all_idle",
    ): "only SGLang's pipeline parallel loop passes it",
    (
        "PDKVLifecycle.is_fully_idle",
        "ignore_idle_batches",
    ): "only the elastic expert parallel tick passes it",
    (
        "OmniDecodeScheduler.is_fully_idle",
        "ignore_idle_batches",
    ): "only the elastic expert parallel tick passes it",
    (
        "SeededDraftProposer.propose",
        "before_forward",
    ): "SGLang's DSpark worker does not pass it",
    (
        "TalkerDraftProposer.propose",
        "before_forward",
    ): "the talker passes its own hook to the draft forward",
}


def plain_function(member: object) -> FunctionType | None:
    if isinstance(member, (staticmethod, classmethod)):
        member = member.__func__
    else:
        pass
    if isinstance(member, property):
        member = member.fget
    else:
        pass
    if isinstance(member, FunctionType):
        return inspect.unwrap(member)
    else:
        return None


def parameters_omni_cannot_take(ours: FunctionType, theirs: FunctionType) -> list[str]:
    our_parameters = inspect.signature(ours).parameters
    takes_any_positional = any(
        parameter.kind is parameter.VAR_POSITIONAL
        for parameter in our_parameters.values()
    )
    takes_any_keyword = any(
        parameter.kind is parameter.VAR_KEYWORD for parameter in our_parameters.values()
    )
    missing = []
    for name, parameter in inspect.signature(theirs).parameters.items():
        own_parameter = our_parameters.get(name)
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        elif parameter.kind is parameter.POSITIONAL_ONLY:
            is_taken = own_parameter is not None or takes_any_positional
        else:
            is_taken = takes_any_keyword or (
                own_parameter is not None
                and own_parameter.kind is not own_parameter.POSITIONAL_ONLY
            )
        if is_taken:
            pass
        else:
            missing.append(name)
    return missing


def omni_classes() -> list[type]:
    for module_info in pkgutil.walk_packages(sglang_omni.__path__, "sglang_omni."):
        try:
            importlib.import_module(module_info.name)
        except ImportError as error:
            if is_serving_stack_import_error(error):
                raise
            else:
                pass
    classes = []
    for module_name, module in sorted(sys.modules.items()):
        if module_name.startswith("sglang_omni.") and module is not None:
            classes.extend(
                value
                for value in vars(module).values()
                if inspect.isclass(value) and value.__module__ == module_name
            )
        else:
            pass
    return classes


def test_omni_methods_take_the_parameters_of_the_sglang_methods_they_replace() -> None:
    """An override that lacks a keyword of the method it overrides ends the scheduler thread at the first prefill."""
    gaps = set()
    for cls in omni_classes():
        sglang_bases = [
            base for base in cls.__mro__[1:] if base.__module__.startswith("sglang.")
        ]
        if issubclass(cls, OmniScheduler):
            sglang_bases.append(Scheduler)
        else:
            pass
        for name, member in vars(cls).items():
            ours = plain_function(member)
            if ours is None or name.startswith("__"):
                continue
            else:
                pass
            for base in sglang_bases:
                theirs = plain_function(vars(base).get(name))
                if theirs is not None:
                    gaps.update(
                        (f"{cls.__name__}.{name}", parameter)
                        for parameter in parameters_omni_cannot_take(ours, theirs)
                    )
                    break
                else:
                    pass
    assert gaps - KNOWN_GAPS.keys() == set()
