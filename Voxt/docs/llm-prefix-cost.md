# LLM prefix reuse and token costs

Voxt has two ways to move language-model work into the recording. These apply
to Transcribe with **Clean up while you speak** enabled. Translate and Rewrite
keep their existing request paths.

| Setup | Work during recording | Work after authoritative ASR |
| --- | --- | --- |
| DeepSeek | Existing speculative cleanup and confirmed-chunk policy. | Existing answer adoption and fallback. |
| Remote SGLang | Every three seconds, consider the cumulative text for zero-output prefill. | Cancel optional prefill and generate from authoritative text. |
| Other services | Existing speculative cleanup policy. | Existing answer adoption and fallback. |

The SGLang preset requires a model id and a server address. As with other
recording-time LLM work, a loopback service is excluded to avoid competing
with local speech inference. Prefix requests use the final path's prompts
and text splitting, with the last input wrapper left open for more text.
ASR revisions or changed part boundaries can reduce the reusable prefix.
There is at most one prefill in flight and one coalesced pending plan.
Unchanged prefixes are skipped; extensions need approximately 64 new input
tokens. At most 20 requests are attempted per recording, each bounded to ten
seconds. A rejection stops warming without retrying or generating a fallback.
Normal generation settings and expert JSON cannot overwrite the zero budget.

The proposed DeepSeek switch to confirmed chunks was withdrawn after a
[real-API pilot](benchmarks/deepseek-chunks-20261201/README.md): token fees fell
but stop-to-result latency increased in all eight paired comparisons. This
change therefore preserves DeepSeek's existing cleanup behavior.

## What the APIs support

As checked on December 1, 2026, DeepSeek's public
[Chat Completions API](https://api-docs.deepseek.com/api/create-chat-completion/)
requires `max_tokens >= 1`. Its [automatic context
cache](https://api-docs.deepseek.com/guides/kv_cache/) is best effort and can
take seconds to persist. Chat Prefix Completion continues an assistant answer;
it is not a zero-output cache-preparation endpoint. Voxt therefore does not
send DeepSeek periodic one-token completions or claim it supports only-prefill.

Current SGLang explicitly preserves zero in
[`effective_max_tokens`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/openai/protocol.py)
and maps it to `max_new_tokens`. Its
[runtime client](https://github.com/sgl-project/sglang/blob/main/python/sglang/lang/backend/runtime_endpoint.py)
also uses `max_new_tokens: 0` to cache a common prefix. Older servers or servers
with different semantics can reject this request. Use a current SGLang server
with prefix caching enabled; wire-level tests do not verify a deployed GPU's
cache retention. Other compatible APIs are not assumed to support zero.

## Measure cost and latency together

For provider-reported counts, the model-token cost is:

`((prompt_tokens - cached_tokens) * miss_price + cached_tokens * hit_price + completion_tokens * output_price) / 1_000_000`

Prices here are per million tokens. Use the configured provider/model's
[current price table](https://api-docs.deepseek.com/quick_start/pricing/),
including its applicable time band. Re-reading a cached prefix is discounted,
not free. More requests can increase total cost even when each one is faster.

Voxt reads both OpenAI's `prompt_tokens_details.cached_tokens` and DeepSeek's
`prompt_cache_hit_tokens`. Debug logs record prompt, cached and completion
tokens for completed LLM calls, with separate prefix-prefill records and an
estimated-count flag. They contain no prompt text or credentials. Cancellation
or connection loss can prevent final usage from arriving; local logs cannot
replace the provider's billing records. The app does not persist a complete
per-request billing ledger today.

Before making a savings or speed claim, replay the same recordings and model
settings against the baseline and candidate. Record every request, reported
cache hit/miss and output tokens, errors/cancellations, stop-to-first-token,
stop-to-insert latency and cleaned-text quality. Include late ASR revisions,
cross-chunk corrections, a large glossary, short dictation, mixed languages
and cancelled sessions. Compare prefill intervals such as two, three and five
seconds; three seconds is an initial scheduling choice, not a measured optimum.
Chunk-only cleanup can lose later context and can be slower for short inputs
than a speculative answer that happens to match. The DeepSeek pilot uses real
LLM calls with controlled ASR replay, not microphone, ASR/GPU or native insertion
performance. No deployed SGLang
cache-retention or speed improvement has been established by this change.
