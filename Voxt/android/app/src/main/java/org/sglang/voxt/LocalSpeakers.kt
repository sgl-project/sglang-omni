package org.sglang.voxt

import android.content.Context
import android.util.Log
import com.k2fsa.sherpa.onnx.OfflineSpeakerDiarization
import com.k2fsa.sherpa.onnx.OfflineSpeakerDiarizationConfig
import com.k2fsa.sherpa.onnx.OfflineSpeakerSegmentationModelConfig
import com.k2fsa.sherpa.onnx.OfflineSpeakerSegmentationPyannoteModelConfig
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractorConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt

private const val MIN_MEETING_SAMPLES = 5 * SAMPLE_RATE_HZ
private const val RETRY_PADDING_SAMPLES = SAMPLE_RATE_HZ / 4
private const val SPEAKER_THREADS = 2

private data class SpeechSpan(val start: Int, val end: Int, val speaker: Int)

internal suspend fun local_meeting(
    context: Context,
    samples: FloatArray,
    recognize: suspend (FloatArray) -> String,
): Recognition = withContext(Dispatchers.Default) {
    val spans = mutableListOf<SpeechSpan>()
    if (samples.size >= MIN_MEETING_SAMPLES) {
        val config = OfflineSpeakerDiarizationConfig(
            segmentation = OfflineSpeakerSegmentationModelConfig(
                pyannote = OfflineSpeakerSegmentationPyannoteModelConfig(model = "speakers/segmentation.onnx"),
                numThreads = SPEAKER_THREADS,
            ),
            embedding = SpeakerEmbeddingExtractorConfig(model = "speakers/campplus.onnx", numThreads = SPEAKER_THREADS),
        )
        try {
            val model = OfflineSpeakerDiarization(context.assets, config)
            val segments = try {
                model.process(samples)
            } finally {
                model.release()
            }
            for (segment in segments.sortedBy { it.start }) {
                val start = (segment.start * SAMPLE_RATE_HZ).roundToInt().coerceIn(samples.indices)
                val end = (segment.end * SAMPLE_RATE_HZ).roundToInt().coerceAtMost(samples.size)
                val previous = spans.lastOrNull()
                when {
                    end <= start -> continue
                    previous?.speaker == segment.speaker -> spans[spans.lastIndex] = previous.copy(end = maxOf(previous.end, end))
                    else -> spans.add(SpeechSpan(start, end, segment.speaker))
                }
            }
        } catch (failure: IllegalArgumentException) {
            Log.w("Voxt", "Speaker analysis unavailable, using plain transcription", failure)
            spans.clear()
        } catch (failure: UnsatisfiedLinkError) {
            Log.w("Voxt", "Speaker runtime unavailable, using plain transcription", failure)
        }
    } else Unit

    suspend fun decode(start: Int, end: Int): String {
        var text = ""
        for (part in samples.speech_parts(start, end)) {
            ensureActive()
            text = join_transcript(text, recognize(part))
        }
        return text
    }
    if (spans.isEmpty()) return@withContext Recognition(decode(0, samples.size))
    val labels = mutableMapOf<Int, String>()
    val turns = mutableListOf<SpeakerTurn>()
    var position = 0
    for ((index, span) in spans.withIndex()) {
        // Split a pause or an overlap once so the decoder sees each sample exactly once.
        val next = spans.getOrNull(index + 1)
        val cut = if (next == null) samples.size else (span.end + next.start) / 2
        val start = maxOf(position, span.start)
        val end = minOf(cut, span.end)
        if (end <= start) return@withContext Recognition(decode(0, samples.size))
        val first = decode(position, cut)
        // A long utterance can decode to one control word. Retry close to the detected speech boundaries.
        val text = if (first.isBlank() || end - start >= MIN_MEETING_SAMPLES && count_units(first) <= 1) {
            val retry = decode(maxOf(position, start - RETRY_PADDING_SAMPLES), minOf(cut, end + RETRY_PADDING_SAMPLES))
            if (count_units(retry) > count_units(first)) retry else first
        } else first
        position = cut
        if (text.isBlank()) return@withContext Recognition(decode(0, samples.size))
        val speaker = labels.getOrPut(span.speaker) { "S" + (labels.size + 1).toString().padStart(2, '0') }
        turns.add(SpeakerTurn(start * 1000L / SAMPLE_RATE_HZ, end * 1000L / SAMPLE_RATE_HZ, speaker, text))
    }
    Recognition(turns.fold("") { transcript, turn -> join_transcript(transcript, turn.text) }, turns)
}
