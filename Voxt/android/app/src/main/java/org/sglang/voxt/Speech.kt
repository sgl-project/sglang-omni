package org.sglang.voxt

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioRecordingConfiguration
import android.media.MediaRecorder
import android.os.Build
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicReference

private const val CHANNEL = AudioFormat.CHANNEL_IN_MONO
private const val ENCODING = AudioFormat.ENCODING_PCM_16BIT

internal fun demo_audio(context: Context): Flow<ShortArray> = flow {
    val bytes = context.resources.openRawResource(R.raw.demo).use { it.readBytes() }
    val samples = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
    while (samples.hasRemaining()) {
        val block = ShortArray(minOf(BLOCK_SAMPLES, samples.remaining()))
        samples.get(block)
        emit(block)
    }
}

internal fun microphone(context: Context, action: AtomicReference<Phase>, routes: MicrophoneRoutes, interrupt: () -> Unit): Flow<ShortArray> = flow {
    when (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO)) {
        PackageManager.PERMISSION_GRANTED -> Unit
        else -> throw SecurityException("Microphone permission required")
    }
    val minimum_bytes = AudioRecord.getMinBufferSize(SAMPLE_RATE_HZ, CHANNEL, ENCODING)
    check(minimum_bytes > 0) { "Recording format unavailable" }
    val recorder = AudioRecord(
        MediaRecorder.AudioSource.VOICE_RECOGNITION, SAMPLE_RATE_HZ, CHANNEL, ENCODING,
        maxOf(minimum_bytes, 4 * BLOCK_SAMPLES * Short.SIZE_BYTES),
    )
    val audio = context.getSystemService(AudioManager::class.java)
    val listener = object : AudioManager.AudioRecordingCallback() {
        override fun onRecordingConfigChanged(configs: List<AudioRecordingConfiguration>) {
            if (Build.VERSION.SDK_INT >= 29 && configs.any { it.clientAudioSessionId == recorder.audioSessionId && it.isClientSilenced }) {
                interrupt()
            }
        }
    }
    try {
        check(recorder.state == AudioRecord.STATE_INITIALIZED) { "Microphone unavailable" }
        if (Build.VERSION.SDK_INT >= 29) recorder.registerAudioRecordingCallback(context.mainExecutor, listener)
        withContext(Dispatchers.Main.immediate) { routes.attach(recorder) }
        suspend fun start_input() {
            recorder.startRecording()
            check(recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "Recording failed" }
            withContext(Dispatchers.Main.immediate) { routes.publish() }
        }
        start_input()
        while (currentCoroutineContext().isActive && action.get() != Phase.FINISHING) {
            if (audio.isMicrophoneMute) withContext(Dispatchers.Main.immediate) { interrupt() }
            if (action.get() == Phase.PAUSED) {
                recorder.stop()
                while (action.get() == Phase.PAUSED) delay(40)
                if (action.get() == Phase.FINISHING) break
                start_input()
                continue
            }
            val block = ShortArray(BLOCK_SAMPLES)
            val count = recorder.read(block, 0, block.size, AudioRecord.READ_BLOCKING)
            check(count > 0) { "Audio read failed ($count)" }
            if (action.get() != Phase.PAUSED) emit(if (count == block.size) block else block.copyOf(count))
        }
    } finally {
        withContext(NonCancellable + Dispatchers.Main.immediate) { routes.detach() }
        if (Build.VERSION.SDK_INT >= 29) recorder.unregisterAudioRecordingCallback(listener)
        recorder.release()
    }
}

internal suspend fun transcribe_audio(
    blocks: Flow<ShortArray>,
    settings: Preferences,
    on_meeting: ((Meeting) -> Unit)? = null,
    on_segment: (String) -> Unit,
): String {
    val service = settings.service(ServiceKind.SPEECH)
    val diarize = on_meeting != null && service.model.contains("diarize", true)
    val segments = flow {
        val pending = AudioSegments(diarize)
        blocks.collect { block -> pending.append(block)?.let { emit(it) } }
        val tail = pending.finish()
        if (tail.isNotEmpty()) emit(tail)
    }.buffer(1).flowOn(Dispatchers.IO)
    var transcript = ""
    val language = if (settings.other_languages.isEmpty()) settings.main_language.substringBefore('-') else ""
    val hints = if (settings.vocabulary) settings.words.map { it.written } else emptyList()
    val turns = mutableListOf<SpeakerTurn>()
    var offset_samples = 0L
    var window = 0
    var complete = true
    segments.collect { samples ->
        val result = Services.transcribe(service, samples, settings.speech_prompt(), language, diarize, hints)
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
    if (!complete) on_meeting?.invoke(Meeting())
    return transcript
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
