package org.sglang.voxt

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioRecordingConfiguration
import android.media.AudioRouting
import android.media.MediaRecorder
import android.os.Build
import android.os.Handler
import android.os.Looper
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineQwen3AsrModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs

private const val INFERENCE_THREADS = 4
private const val IDLE_RELEASE_MILLISECONDS = 60_000L
private const val MAX_TRANSCRIPT_TOKENS = 256
private const val PREVIEW_INTERVAL_SAMPLES = 3 * SAMPLE_RATE_HZ
internal const val SPEAKER_PREVIEW_INTERVAL_SAMPLES = 6 * SAMPLE_RATE_HZ
private const val PREVIEW_PAUSE_SAMPLES = SAMPLE_RATE_HZ * 350 / 1000
private const val PREVIEW_QUIET_PEAK = 328 // 1% of signed 16-bit full scale.
private const val EARLY_CLEANUP_LIMIT_SAMPLES = 60 * SAMPLE_RATE_HZ
private const val CHANNEL = AudioFormat.CHANNEL_IN_MONO
private const val ENCODING = AudioFormat.ENCODING_PCM_16BIT

internal object LocalSpeech {
    private val inference = Dispatchers.Default.limitedParallelism(1)
    private val scope = CoroutineScope(SupervisorJob() + inference)
    private var recognizer: OfflineRecognizer? = null
    private var loaded: SpeechModel? = null
    private var release: Job? = null

    suspend fun unload() = withContext(inference) {
        release?.cancel()
        recognizer?.release()
        recognizer = null
    }

    suspend fun transcribe(context: Context, samples: FloatArray, selected: SpeechModel, hotwords: String = "", language: String = ""): String = withContext(inference) {
        require(selected.local)
        release?.cancel()
        if (loaded != selected) {
            recognizer?.release()
            recognizer = null
            loaded = selected
        }
        val models = context.voxt.models
        val pack = if (selected == SpeechModel.SMALL) models.initial else models[Download.SPEECH]
        val built_in = selected == SpeechModel.SMALL && !BuildConfig.LITE
        val folder = if (built_in) "qwen" else pack.directory.absolutePath
        if (!pack.progress.value.installed) {
            throw java.io.IOException("Speech model unavailable")
        }
        val model = recognizer ?: OfflineRecognizer(
            if (built_in) context.assets else null,
            OfflineRecognizerConfig(
                modelConfig = OfflineModelConfig(
                    numThreads = INFERENCE_THREADS,
                    provider = "cpu",
                    qwen3Asr = OfflineQwen3AsrModelConfig(
                        convFrontend = "$folder/conv_frontend.onnx",
                        encoder = "$folder/encoder.int8.onnx",
                        decoder = "$folder/decoder.int8.onnx",
                        tokenizer = "$folder/tokenizer",
                        maxTotalLen = 1024,
                        maxNewTokens = MAX_TRANSCRIPT_TOKENS,
                        temperature = 0f,
                        topP = 1f,
                        seed = 1,
                    ),
                ),
            ),
        ).also { recognizer = it }
        try {
            ensureActive()
            when {
                samples.isEmpty() -> ""
                else -> {
                    val stream = model.createStream()
                    try {
                        if (hotwords.isNotBlank()) stream.setOption("hotwords", hotwords)
                        if (language.isNotEmpty()) stream.setOption("language", when (language) {
                            "yue" -> "Cantonese"
                            "fil" -> "Filipino"
                            else -> Locale.forLanguageTag(language).getDisplayLanguage(Locale.ENGLISH)
                        })
                        stream.acceptWaveform(samples, SAMPLE_RATE_HZ)
                        model.decode(stream)
                        model.getResult(stream).text.trim()
                    } finally {
                        stream.release()
                    }
                }
            }
        } finally {
            release = scope.launch {
                delay(IDLE_RELEASE_MILLISECONDS)
                recognizer?.release()
                recognizer = null
            }
        }
    }
}

internal fun demo_audio(context: Context): Flow<ShortArray> = flow {
    val bytes = context.resources.openRawResource(R.raw.demo).use { it.readBytes() }
    val samples = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
    while (samples.hasRemaining()) {
        val block = ShortArray(minOf(BLOCK_SAMPLES, samples.remaining()))
        samples.get(block)
        emit(block)
    }
}

internal fun microphone(context: Context, action: AtomicReference<Phase>, input_changed: (AudioDeviceInfo?) -> Unit, interrupt: () -> Unit): Flow<ShortArray> = flow {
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
    val route = AudioRouting.OnRoutingChangedListener { input_changed(it.routedDevice) }
    try {
        check(recorder.state == AudioRecord.STATE_INITIALIZED) { "Microphone unavailable" }
        if (Build.VERSION.SDK_INT >= 29) recorder.registerAudioRecordingCallback(context.mainExecutor, listener)
        recorder.addOnRoutingChangedListener(route, Handler(Looper.getMainLooper()))
        suspend fun start_input() {
            recorder.startRecording()
            check(recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "Recording failed" }
            val device = recorder.routedDevice
            withContext(Dispatchers.Main.immediate) { input_changed(device) }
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
        recorder.removeOnRoutingChangedListener(route)
        if (Build.VERSION.SDK_INT >= 29) recorder.unregisterAudioRecordingCallback(listener)
        recorder.release()
    }
}

private data class SpeechWindow(val samples: FloatArray, val preview_start_samples: Long? = null, val pause: Boolean = false)

internal suspend fun transcribe_audio(
    context: Context,
    blocks: Flow<ShortArray>,
    settings: Preferences = Preferences(),
    on_meeting: ((Meeting) -> Unit)? = null,
    live_preview: Boolean = false,
    on_pause: ((String) -> Unit)? = null,
    on_speaker_preview: ((Meeting) -> Unit)? = null,
    on_segment: (String) -> Unit,
): String {
    require(settings.speech_model != SpeechModel.SYSTEM)
    val service = if (settings.speech_model == SpeechModel.SERVICE) settings.service(Download.SPEECH) else null
    val local_speakers = on_meeting != null && service == null && settings.local_speakers
    val diarize = local_speakers || on_meeting != null && service?.model?.contains("diarize", true) == true
    val preview_speakers = local_speakers && live_preview && on_speaker_preview != null
    val preview_interval_samples = if (preview_speakers) SPEAKER_PREVIEW_INTERVAL_SAMPLES else PREVIEW_INTERVAL_SAMPLES
    val segments = channelFlow {
        val pending = AudioSegments(diarize)
        var since_preview_samples = 0
        var quiet_samples = 0
        var total_samples = 0L
        var heard_speech = false
        blocks.collect { block ->
            val committed = pending.append(block)
            since_preview_samples += block.size
            total_samples += block.size
            val early = on_pause != null && live_preview && service == null && total_samples < EARLY_CLEANUP_LIMIT_SAMPLES
            if (early) {
                if (block.any { abs(it.toInt()) >= PREVIEW_QUIET_PEAK }) {
                    heard_speech = true
                    quiet_samples = 0
                } else quiet_samples += block.size
            }
            val pause = early && heard_speech && quiet_samples >= PREVIEW_PAUSE_SAMPLES
            when {
                committed != null -> {
                    send(SpeechWindow(committed))
                    since_preview_samples = 0
                }
                pause || live_preview && service == null && since_preview_samples >= preview_interval_samples -> {
                    // Decode the audio through the pause before sending a draft. The displayed preview may still be mid-sentence.
                    val preview = pending.finish(MAX_SEGMENT_SAMPLES)
                    val accepted = trySend(SpeechWindow(preview, total_samples - preview.size, pause)).isSuccess
                    if (accepted && pause) heard_speech = false
                    since_preview_samples = 0
                }
                else -> Unit
            }
        }
        val tail = pending.finish()
        if (tail.isNotEmpty()) send(SpeechWindow(tail))
    }.buffer(1).flowOn(Dispatchers.IO)
    var transcript = ""
    val hotwords = settings.local_hotwords()
    val language = if (settings.other_languages.isEmpty()) settings.main_language.substringBefore('-') else ""
    val turns = mutableListOf<SpeakerTurn>()
    var offset_samples = 0L
    var window = 0
    var complete = true
    var multiple_speakers = false
    suspend fun recognize(samples: FloatArray): String = LocalSpeech.transcribe(context, samples, settings.speech_model, hotwords, language)
    segments.collect { (samples, preview_start_samples, pause) ->
        val result = when {
            service != null -> Services.transcribe(service, samples, settings.speech_prompt(), language, diarize,
                if (settings.vocabulary) settings.words.map { it.written } else emptyList())
            local_speakers && (preview_start_samples == null || preview_speakers) -> local_meeting(context, samples, ::recognize)
            else -> Recognition(recognize(samples))
        }
        if (preview_start_samples != null) {
            // Only the labels are window-local. A timestamp always refers to the start of the recording.
            if (preview_speakers) {
                val start_ms = preview_start_samples * 1000 / SAMPLE_RATE_HZ
                on_speaker_preview?.invoke(Meeting(result.turns.map { it.offset_by(start_ms) }))
            }
            val partial = join_transcript(transcript, result.text)
            on_segment(partial)
            if (pause) on_pause?.invoke(partial)
            return@collect
        }
        if (diarize && result.text.isNotBlank()) {
            val offset_ms = offset_samples * 1000 / SAMPLE_RATE_HZ
            window++
            complete = complete && result.turns.isNotEmpty()
            multiple_speakers = multiple_speakers || result.turns.any { it.speaker != result.turns.first().speaker }
            for (turn in result.turns) {
                // Independent requests may reuse a speaker number for someone else.
                val label = if (window == 1) turn.speaker else "$window·${turn.speaker}"
                turns.add(turn.offset_by(offset_ms, label))
            }
        }
        offset_samples += samples.size
        transcript = join_transcript(transcript, result.text)
        on_segment(transcript)
    }
    if (complete && turns.isNotEmpty() && (!local_speakers || multiple_speakers)) on_meeting?.invoke(Meeting(turns))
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
