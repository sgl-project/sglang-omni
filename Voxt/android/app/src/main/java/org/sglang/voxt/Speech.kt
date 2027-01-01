package org.sglang.voxt

import android.content.Context
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.produceIn
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

internal fun demo_audio(context: Context): Flow<ShortArray> = flow {
    val bytes = context.resources.openRawResource(R.raw.demo).use { it.readBytes() }
    val samples = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
    while (samples.hasRemaining()) {
        val block = ShortArray(minOf(BLOCK_SAMPLES, samples.remaining()))
        samples.get(block)
        emit(block)
    }
}

internal suspend fun transcribe_audio(
    blocks: Flow<ShortArray>,
    settings: Preferences,
    on_meeting: ((Meeting) -> Unit)? = null,
    live: Boolean = false,
    stop_capture: (() -> Unit)? = null,
    retry: (suspend (Exception) -> Provider)? = null,
    on_segment: (String) -> Unit,
): String = coroutineScope {
    var service = settings.service(ServiceKind.SPEECH)
    val diarize = on_meeting != null && service.model.contains("diarize", true)
    val segments = flow {
        val pending = AudioSegments(diarize, live)
        blocks.collect { block -> pending.append(block)?.let { emit(it) } }
        val tail = pending.finish()
        if (tail.isNotEmpty()) emit(tail)
    }.buffer(if (live && !diarize) 8 else 1).flowOn(Dispatchers.IO).produceIn(this)
    val remaining = ArrayDeque<FloatArray>()
    var segments_drained = false
    var transcript = ""
    val language = if (settings.other_languages.isEmpty()) settings.main_language.substringBefore('-') else ""
    val hints = if (settings.vocabulary) settings.words.map { it.written } else emptyList()
    val turns = mutableListOf<SpeakerTurn>()
    var offset_samples = 0L
    var window = 0
    var complete = true
    suspend fun recognize(samples: FloatArray): Recognition {
        while (true) {
            try {
                return Services.transcribe(service, samples, settings.speech_prompt(), language, diarize, hints)
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                currentCoroutineContext().ensureActive()
                if (retry == null) throw failure
                if (stop_capture != null && !segments_drained) {
                    // Free the microphone and close the WAV before waiting, even if the upload queue is full.
                    stop_capture()
                    for (section in segments) remaining.addLast(section)
                    segments_drained = true
                }
                service = retry(failure)
            }
        }
    }
    suspend fun accept(samples: FloatArray) {
        val result = recognize(samples)
        if (diarize && result.text.isNotBlank()) {
            val offset_ms = offset_samples * 1000 / SAMPLE_RATE_HZ
            window++
            complete = complete && result.turns.isNotEmpty()
            for (turn in result.turns) {
                // Independent requests may reuse a speaker number for someone else.
                val label = if (window == 1) turn.speaker else "$window·${turn.speaker}"
                turns.add(turn.offset_by(offset_ms, label))
            }
            if (complete && turns.isNotEmpty()) on_meeting?.invoke(Meeting(turns.toList()))
        }
        offset_samples += samples.size
        transcript = join_transcript(transcript, result.text)
        on_segment(transcript)
    }
    for (section in segments) accept(section)
    while (remaining.isNotEmpty()) accept(remaining.removeFirst())
    if (!complete) on_meeting?.invoke(Meeting())
    transcript
}

internal fun wave_header(bytes: Int): ByteArray = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
    .put("RIFF".toByteArray()).putInt(36 + bytes).put("WAVEfmt ".toByteArray()).putInt(16)
    .putShort(1).putShort(1).putInt(SAMPLE_RATE_HZ).putInt(2 * SAMPLE_RATE_HZ).putShort(2)
    .putShort(16).put("data".toByteArray()).putInt(bytes).array()

internal fun pcm_bytes(block: ShortArray): ByteArray {
    val buffer = ByteBuffer.allocate(block.size * 2).order(ByteOrder.LITTLE_ENDIAN)
    buffer.asShortBuffer().put(block)
    return buffer.array()
}

internal fun Flow<ShortArray>.save_wave(file: File): Flow<ShortArray> = flow {
    RandomAccessFile(file, "rw").use { output ->
        output.seek(44)
        try {
            collect { block ->
                output.write(pcm_bytes(block))
                emit(block)
            }
        } finally {
            val bytes = output.length() - 44
            if (bytes > 0) {
                output.seek(0)
                output.write(wave_header(Math.toIntExact(bytes)))
            }
        }
    }
}

internal fun saved_wave(file: File): Flow<ShortArray> = flow {
    RandomAccessFile(file, "r").use { recording ->
        val header = ByteArray(44)
        recording.readFully(header)
        require(header.contentEquals(wave_header(Math.toIntExact(recording.length() - 44))))
        val bytes = ByteArray(BLOCK_SAMPLES * 2)
        while (recording.filePointer < recording.length()) {
            val count = minOf(recording.length() - recording.filePointer, bytes.size.toLong()).toInt()
            recording.readFully(bytes, 0, count)
            val block = ShortArray(count / 2)
            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(block)
            emit(block)
        }
    }
}
