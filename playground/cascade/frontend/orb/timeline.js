const MAX_EVENTS = 4096;
const SERVER_STAGES = new Set([
  "llm.start", "llm.request", "llm.first_delta", "llm.done", "speech.span_ready", "tts.request", "tts.first_pcm",
  "tts.pcm_progress", "tts.done",
  "align.start", "align.done", "tts.emit", "tts.quiet_trimmed", "tts.leading_quiet", "tts.trailing_quiet",
]);
const NUMERIC_FIELDS = [
  "span_text_end", "audio_ms", "audio_end_ms", "audible_start_ms", "audible_end_ms", "leading_quiet_ms",
  "trailing_quiet_ms", "inserted_pause_ms",
];
const RESPONSE_STATUSES = new Set(["completed", "cancelled", "failed", "incomplete"]);

function differenceMs(endMs, startMs) {
  return Number.isFinite(endMs) && Number.isFinite(startMs) ? endMs - startMs : null;
}

export class CascadeTimeline {
  constructor(now, onChange) {
    this.now = now;
    this.onChange = onChange;
    this.enabled = false;
    this.events = [];
    this.responses = new Map();
    this.speechEnd = null;
    this.startedMs = 0;
    this.droppedEvents = 0;
  }

  record(enabled) {
    if (enabled && !this.enabled) {
      this.events = [];
      this.responses.clear();
      this.speechEnd = null;
      this.startedMs = this.now();
      this.droppedEvents = 0;
    }
    this.enabled = enabled;
    this.onChange();
  }

  mark(stage, responseId, fields = {}, nowMs = this.now()) {
    if (!this.enabled) return null;
    if (this.events.length >= MAX_EVENTS) {
      this.droppedEvents += 1;
      this.onChange();
      return null;
    }
    const event = {
      stage, response_id: responseId ?? null, elapsed_ms: Math.max(0, nowMs - this.startedMs), ...fields,
    };
    this.events.push(event);
    this.onChange();
    return event;
  }

  receive(event, receivedMs) {
    if (!this.enabled) return;
    switch (event.type) {
      case "session.created":
        this.speechEnd = null;
        break;
      case "input_audio_buffer.speech_stopped":
        this.speechEnd = this.mark("input.speech_stopped", null, {}, receivedMs);
        break;
      case "response.created": {
        const responseId = event.response?.id;
        if (!responseId) break;
        if (this.speechEnd) this.speechEnd.response_id = responseId;
        this.speechEnd = null;
        if (this.mark("response.created", responseId, {}, receivedMs)) {
          this.responses.set(responseId, { receivedAudioMs: 0, spansAwaitingPcm: [], status: null });
        }
        break;
      }
      case "response.done": {
        const responseId = event.response?.id;
        const status = event.response?.status;
        const response = this.responses.get(responseId);
        if (!response || !RESPONSE_STATUSES.has(status)) break;
        response.status = status;
        this.mark("response.done", responseId, { status }, receivedMs);
        break;
      }
      case "sglang.response.trace": {
        const response = this.responses.get(event.response_id);
        if (!response || !SERVER_STAGES.has(event.stage) || !Number.isFinite(event.server_ms)) break;
        const fields = { server_ms: event.server_ms };
        for (const field of NUMERIC_FIELDS) {
          if (Number.isFinite(event[field]) && event[field] >= 0) fields[field] = event[field];
        }
        if (!this.mark(event.stage, event.response_id, fields, receivedMs)) break;
        if (event.stage === "tts.emit" && Number.isInteger(fields.span_text_end) && Number.isFinite(fields.audio_ms)) {
          response.spansAwaitingPcm.push(fields);
        }
        break;
      }
      default:
        break;
    }
  }

  audio(responseId, durationMs, receivedMs) {
    if (!this.enabled || !(durationMs > 0)) return;
    const response = this.responses.get(responseId);
    if (!response) return;
    const audioMs = response.receivedAudioMs;
    response.receivedAudioMs += durationMs;
    if (!audioMs) this.mark("pcm.first_received", responseId, { audio_ms: audioMs }, receivedMs);
    let spanStarts;
    // Ignore roundoff when the last PCM packet ends exactly at the span start.
    while (response.spansAwaitingPcm[0]?.audio_ms + 0.01 < response.receivedAudioMs) {
      const span = response.spansAwaitingPcm.shift();
      if (this.mark("pcm.span_received", responseId, { span_text_end: span.span_text_end, audio_ms: span.audio_ms }, receivedMs)) {
        spanStarts ??= [];
        spanStarts.push({ spanTextEnd: span.span_text_end, offsetMs: Math.max(0, span.audio_ms - audioMs) });
      }
    }
    return spanStarts;
  }

  playback(event, sampleRate) {
    if (!this.enabled || !this.responses.has(event.responseId)) return;
    const stage = event.running
      ? event.samples > 0 ? "playback.resume" : "playback.start"
      : event.reason === "empty" ? "playback.buffer_empty" : "playback.stop";
    this.mark(stage, event.responseId, {
      audio_ms: event.samples * 1000 / sampleRate,
      worklet_ms: event.contextTime * 1000,
      queued_audio_ms: Number.isFinite(event.queuedSamples) ? event.queuedSamples * 1000 / sampleRate : null,
      ...(Number.isFinite(event.fadeSamples) ? { fade_ms: event.fadeSamples * 1000 / sampleRate } : {}),
    });
  }

  spanQueued(event, sampleRate) {
    if (!this.enabled || !this.responses.has(event.responseId)) return;
    for (const { spanTextEnd, queuedSamples } of event.spans) {
      this.mark("playback.span_queued", event.responseId, {
        span_text_end: spanTextEnd,
        worklet_ms: event.contextTime * 1000,
        queued_audio_ms: queuedSamples * 1000 / sampleRate,
      });
    }
  }

  snapshot() {
    const eventsByResponse = new Map();
    const events = this.events.map((event) => {
      const copy = { ...event };
      if (!eventsByResponse.has(copy.response_id)) eventsByResponse.set(copy.response_id, []);
      eventsByResponse.get(copy.response_id).push(copy);
      return copy;
    });
    const responses = [];
    for (const [responseId, response] of this.responses) {
      const reply = eventsByResponse.get(responseId) || [];
      const spans = new Map();
      const stalls = [];
      let empty = null;
      for (const event of reply) {
        if (event.stage === "response.cancel_requested" || event.stage === "playback.stop") empty = null;
        if (event.stage === "playback.buffer_empty") empty = event;
        if (event.stage === "playback.resume" && empty) {
          const durationMs = event.worklet_ms - empty.worklet_ms;
          stalls.push({
            audio_ms: empty.audio_ms,
            start_worklet_ms: empty.worklet_ms,
            duration_ms: durationMs,
          });
          empty.stage = "playback.stall";
          event.gap_ms = durationMs;
          empty = null;
        }
        if (Number.isInteger(event.span_text_end)) {
          if (!spans.has(event.span_text_end)) spans.set(event.span_text_end, {});
          const stages = spans.get(event.span_text_end);
          if (event.stage === "align.done") {
            const durationMs = differenceMs(event.server_ms, stages["align.start"]?.server_ms);
            if (durationMs !== null) stages.alignDurationMs = (stages.alignDurationMs ?? 0) + durationMs;
            stages["align.start"] = null;
          } else {
            stages[event.stage] = event;
          }
        }
      }
      const sentences = [];
      let previousEmit = null;
      let previousArrivalMs = null;
      for (const [textEnd, stages] of [...spans].sort(([first], [second]) => first - second)) {
        const request = stages["tts.request"];
        const ready = stages["speech.span_ready"];
        const emit = stages["tts.emit"];
        const arrivalMs = stages["pcm.span_received"]?.elapsed_ms ?? null;
        const previousAudibleEndMs = previousEmit?.audible_end_ms;
        const audibleStartMs = emit?.audible_start_ms;
        sentences.push({
          span_text_end: textEnd,
          span_ready_server_ms: ready?.server_ms ?? null,
          span_ready_to_tts_ms: differenceMs(request?.server_ms, ready?.server_ms),
          tts_first_pcm_ms: differenceMs(stages["tts.first_pcm"]?.server_ms, request?.server_ms),
          tts_duration_ms: differenceMs(stages["tts.done"]?.server_ms, request?.server_ms),
          align_duration_ms: stages.alignDurationMs ?? null,
          emit_interval_ms: differenceMs(emit?.server_ms, previousEmit?.server_ms),
          pcm_arrival_interval_ms: differenceMs(arrivalMs, previousArrivalMs),
          between_aligned_words_ms: differenceMs(audibleStartMs, previousAudibleEndMs),
          first_aligned_word_ms: differenceMs(audibleStartMs, emit?.audio_ms),
          leading_quiet_ms: stages["tts.leading_quiet"]?.audio_ms ?? stages["tts.done"]?.leading_quiet_ms ?? null,
          trailing_quiet_ms: stages["tts.trailing_quiet"]?.audio_ms ?? stages["tts.done"]?.trailing_quiet_ms ?? null,
          quiet_trimmed_ms: stages["tts.quiet_trimmed"]?.audio_ms ?? null,
          inserted_pause_ms: emit?.inserted_pause_ms ?? null,
          worklet_buffer_before_span_ms: stages["playback.span_queued"]?.queued_audio_ms ?? null,
          first_pcm_received_ms: arrivalMs,
        });
        previousEmit = emit;
        previousArrivalMs = arrivalMs;
      }
      responses.push({ response_id: responseId, sentences, playback_stalls: stalls });
      // A final empty buffer can occur before the server's completion event reaches the browser.
      if (empty && response.status === "completed" && Math.abs(empty.audio_ms - response.receivedAudioMs) < 5) {
        empty.stage = "playback.drained";
      }
    }
    return { schema_version: 1, dropped_events: this.droppedEvents, events, responses };
  }
}
