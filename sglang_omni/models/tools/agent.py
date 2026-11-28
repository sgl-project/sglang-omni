# SPDX-License-Identifier: Apache-2.0
"""Complete a delegated task with an OpenAI-compatible chat model and the configured tools."""

import json
import logging
import os
import time

from openai import APIError, AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from sglang_omni.config.tools import (
    TaskAgentConfig,
    tool_definitions,
    tool_implementations,
)
from sglang_omni.models.tools.runner import ToolRunner
from sglang_omni.proto.tools import ToolCall

logger = logging.getLogger(__name__)

TASK_INSTRUCTIONS = (
    "You are the backend of a voice assistant. The assistant promised the user to take "
    "care of the task below and will tell the user what you report. Call the tools for "
    "anything current or specific that you do not know for sure, and report only facts "
    "that you know or that the tools returned. When the tools cannot do the task, say "
    "what is missing."
)
SPOKEN_ANSWER_INSTRUCTIONS = (
    "Now write what the assistant should say to the user about this task: at most three "
    "short spoken sentences in the language of the task, using only the facts above, "
    "with no lists, markdown, links or emoji."
)
SPOKEN_ANSWER_MAX_TOKENS = 256
# note (cuzmi): With thinking off the reasoning parser passes the content through, yet the model can still end a reasoning block in it.
REASONING_END = "</think>"
# note (cuzmi): The client refuses to start without a key, and an endpoint that takes none ignores it.
NO_API_KEY = "none"


def apology_for(task: str) -> str:
    """A spoken apology in the language of task: Chinese when it has Chinese characters, English otherwise."""
    if any("一" <= character <= "鿿" for character in task):
        return "抱歉，这件事我暂时没能办成。"
    else:
        return "Sorry, I could not get that done just now."


class TaskAgent:
    """Completes delegated tasks with the chat model and its tools, and words each result as a few spoken sentences."""

    def __init__(self, config: TaskAgentConfig) -> None:
        if config.api_key_env is None:
            api_key = NO_API_KEY
        elif config.api_key_env in os.environ:
            api_key = os.environ[config.api_key_env]
        else:
            raise ValueError(
                f"{config.api_key_env} must hold the key for {config.base_url}"
            )
        self.client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=api_key,
            timeout=config.request_timeout_s,
            max_retries=0,
        )
        self.model = config.model
        self.tool_definitions = tool_definitions(config.tools)
        self.tool_runner = ToolRunner.from_paths(tool_implementations(config.tools))
        self.chat_template_kwargs = config.chat_template_kwargs
        self.max_tool_rounds = config.max_tool_rounds

    async def run(self, task: str) -> str:
        """The spoken answer to task, or a spoken apology when the endpoint fails or answers nothing."""
        started_s = time.monotonic()
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": TASK_INSTRUCTIONS},
            {"role": "user", "content": task},
        ]
        try:
            for _ in range(self.max_tool_rounds):
                completion = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self.tool_definitions,
                    extra_body={"chat_template_kwargs": self.chat_template_kwargs},
                )
                message = completion.choices[0].message
                if not message.tool_calls:
                    messages.append(
                        {"role": "assistant", "content": message.content or ""}
                    )
                    break
                else:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": message.content or "",
                            "tool_calls": [
                                call.model_dump() for call in message.tool_calls
                            ],
                        }
                    )
                    calls = []
                    for call in message.tool_calls:
                        try:
                            arguments: object = json.loads(call.function.arguments)
                        except json.JSONDecodeError:
                            # note (cuzmi): The tool runner answers arguments that are not an object with an error the model reads.
                            arguments = call.function.arguments
                        calls.append(
                            ToolCall(
                                id=call.id, name=call.function.name, arguments=arguments
                            )
                        )
                    responses = await self.tool_runner.respond_all(calls)
                    for call, response in zip(calls, responses):
                        logger.info(
                            f"task {task!r} called {call.name}({call.arguments}) -> {response.response}"
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": response.id,
                                "content": json.dumps(
                                    response.response, ensure_ascii=False
                                ),
                            }
                        )
            messages.append({"role": "user", "content": SPOKEN_ANSWER_INSTRUCTIONS})
            completion = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=SPOKEN_ANSWER_MAX_TOKENS,
                # note (cuzmi): Rewording needs no reasoning, and a template without the switch ignores it.
                extra_body={
                    "chat_template_kwargs": {
                        **self.chat_template_kwargs,
                        "enable_thinking": False,
                    }
                },
            )
        except APIError as error:
            logger.warning(
                f"task {task!r} failed after {time.monotonic() - started_s:.1f} s: {error}"
            )
            return apology_for(task)
        else:
            content = completion.choices[0].message.content or ""
            answer = content.rpartition(REASONING_END)[2].strip()
        if not answer:
            logger.warning(f"task {task!r} got no spoken answer")
            return apology_for(task)
        else:
            logger.info(
                f"task {task!r} answered in {time.monotonic() - started_s:.1f} s: {answer!r}"
            )
            return answer
