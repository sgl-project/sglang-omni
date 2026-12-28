package org.sglang.voxt

import android.content.Context
import android.content.Intent
import android.net.ConnectivityManager
import android.os.Bundle
import android.os.SystemClock
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.delay
import kotlinx.coroutines.withTimeoutOrNull

private const val MAX_LISTENING_MILLISECONDS = 60_000L
private const val RESULT_TIMEOUT_MILLISECONDS = 12_000L

internal class SystemSpeechFailure(val message_id: Int) : Exception()

internal fun system_speech_error(code: Int, connected: Boolean): Int = when (code) {
    SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> R.string.no_speech
    SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> R.string.need_permission
    SpeechRecognizer.ERROR_AUDIO -> R.string.audio_error
    SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT, SpeechRecognizer.ERROR_SERVER,
    SpeechRecognizer.ERROR_SERVER_DISCONNECTED -> R.string.system_network
    SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED -> R.string.system_language
    SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE -> if (connected) R.string.system_language else R.string.system_network
    else -> R.string.system_unavailable
}

// Android owns the microphone for one utterance. Only a final result may reach the editor.
internal class SystemSpeech(
    private val preview: (String) -> Unit,
    private val update: (Long, Float) -> Unit,
    private val end: () -> Unit,
) : RecognitionListener {
    private var recognizer: SpeechRecognizer? = null
    private val result = CompletableDeferred<String>()
    private var error_code: Int? = null
    private var listening = true
    private var level = 0f

    suspend fun listen(context: Context, language: String, partial: Boolean): String {
        if (!SpeechRecognizer.isRecognitionAvailable(context)) throw SystemSpeechFailure(R.string.system_unavailable)
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, partial)
            if (language.isNotBlank()) putExtra(RecognizerIntent.EXTRA_LANGUAGE, language)
        }
        val service = SpeechRecognizer.createSpeechRecognizer(context)
        recognizer = service
        try {
            service.setRecognitionListener(this)
            service.startListening(intent)
            val start = SystemClock.elapsedRealtime()
            while (listening && !result.isCompleted) {
                val elapsed = SystemClock.elapsedRealtime() - start
                update(elapsed, level)
                if (elapsed >= MAX_LISTENING_MILLISECONDS) end()
                delay(100)
            }
            if (listening) onEndOfSpeech()
            val text = withTimeoutOrNull(RESULT_TIMEOUT_MILLISECONDS) { result.await() }
                ?: throw SystemSpeechFailure(R.string.system_unavailable)
            error_code?.let { code ->
                val connected = context.getSystemService(ConnectivityManager::class.java).activeNetwork != null
                throw SystemSpeechFailure(system_speech_error(code, connected))
            }
            return text
        } finally {
            recognizer = null
            listening = false
            try {
                if (!result.isCompleted) service.cancel()
            } finally {
                service.destroy()
            }
        }
    }

    fun stop() {
        if (!listening) return
        listening = false
        recognizer?.stopListening()
    }

    override fun onEndOfSpeech() {
        if (!listening) return
        listening = false
        end()
    }

    override fun onError(error: Int) {
        if (result.isCompleted) return
        error_code = error
        result.complete("")
    }

    override fun onResults(results: Bundle?) {
        result.complete(results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty().trim())
    }

    override fun onPartialResults(partialResults: Bundle?) {
        if (listening && !result.isCompleted) {
            partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()?.let(preview)
        }
    }

    override fun onRmsChanged(rmsdB: Float) { level = (rmsdB / 12f).coerceIn(0f, 1f) }
    override fun onReadyForSpeech(params: Bundle?) = Unit
    override fun onBeginningOfSpeech() = Unit
    override fun onBufferReceived(buffer: ByteArray?) = Unit
    override fun onEvent(eventType: Int, params: Bundle?) = Unit
}
