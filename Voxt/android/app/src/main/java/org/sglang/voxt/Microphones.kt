package org.sglang.voxt

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioDeviceCallback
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
import android.os.SystemClock
import androidx.core.content.edit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicReference

private const val CHANNEL = AudioFormat.CHANNEL_IN_MONO
private const val ENCODING = AudioFormat.ENCODING_PCM_16BIT
private const val STALL_MILLISECONDS = 1500L
private const val MAX_RESTARTS = 3

internal data class Microphones(
    val active: AudioDeviceInfo? = null,
    val inputs: List<AudioDeviceInfo> = emptyList(),
    val preferred: Int? = null,
    val unavailable: Boolean = false,
)

internal fun AudioDeviceInfo.label(context: Context): String = when (type) {
    AudioDeviceInfo.TYPE_BUILTIN_MIC -> context.getString(R.string.built_in_microphone)
    AudioDeviceInfo.TYPE_BLUETOOTH_SCO, AudioDeviceInfo.TYPE_BLE_HEADSET -> "Bluetooth"
    AudioDeviceInfo.TYPE_USB_DEVICE, AudioDeviceInfo.TYPE_USB_HEADSET, AudioDeviceInfo.TYPE_USB_ACCESSORY -> "USB"
    AudioDeviceInfo.TYPE_WIRED_HEADSET -> context.getString(R.string.wired_headset)
    else -> productName.toString().ifBlank { context.getString(R.string.microphone) }
}

// Android reassigns device IDs on reconnect. Remember a preference for each set of physical inputs.
private val AudioDeviceInfo.route: String get() = when (type) {
    AudioDeviceInfo.TYPE_BUILTIN_MIC -> "built-in"
    else -> "$type:$address:$productName"
}

internal class MicrophoneRoutes(context: Context, private val changed: (Microphones) -> Unit) : AudioDeviceCallback() {
    private val audio = context.getSystemService(AudioManager::class.java)
    private val preferences = context.getSharedPreferences("microphones", Context.MODE_PRIVATE)
    private val main = Handler(Looper.getMainLooper())
    private val routing = AudioRouting.OnRoutingChangedListener { publish() }
    private var recorder: AudioRecord? = null
    private var inputs = emptyList<AudioDeviceInfo>()
    private var group = ""
    @Volatile var disconnected = false
        private set
    private var routed = false

    fun attach(record: AudioRecord) {
        group = ""
        routed = false
        disconnected = false
        recorder = record
        record.addOnRoutingChangedListener(routing, main)
        audio.registerAudioDeviceCallback(this, main)
        refresh()
    }

    fun detach() {
        audio.unregisterAudioDeviceCallback(this)
        recorder?.removeOnRoutingChangedListener(routing)
        recorder = null
    }

    fun attached(record: AudioRecord) = recorder === record

    override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>) = refresh()
    override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>) = refresh()

    private fun refresh() {
        if (recorder == null) return
        val devices = audio.getDevices(AudioManager.GET_DEVICES_INPUTS).filter { device ->
            device.type in listOf(AudioDeviceInfo.TYPE_BUILTIN_MIC, AudioDeviceInfo.TYPE_WIRED_HEADSET,
                AudioDeviceInfo.TYPE_USB_HEADSET, AudioDeviceInfo.TYPE_USB_DEVICE, AudioDeviceInfo.TYPE_USB_ACCESSORY,
                AudioDeviceInfo.TYPE_BLUETOOTH_SCO, AudioDeviceInfo.TYPE_LINE_ANALOG) ||
                Build.VERSION.SDK_INT >= 31 && device.type == AudioDeviceInfo.TYPE_BLE_HEADSET
        }.distinctBy { it.route }.sortedBy { it.route }
        if (group.isNotEmpty() && devices.map { it.id } == inputs.map { it.id }) return
        inputs = devices
        group = inputs.joinToString("|") { it.route }
        val saved = preferences.getString(group, null)
        val target = inputs.find { it.route == saved }
        val applyPreference = target != null || recorder?.preferredDevice != null
        publish(unavailable = applyPreference && recorder?.setPreferredDevice(target) != true)
    }

    fun select(id: Int?) {
        val record = recorder ?: return
        val device = if (id == null) null else inputs.find { it.id == id } ?: return publish(unavailable = true)
        if (!record.setPreferredDevice(device)) return publish(unavailable = true)
        preferences.edit { putString(group, device?.route) }
        publish()
    }

    fun publish(unavailable: Boolean = false) {
        val record = recorder ?: return
        val active = record.routedDevice
        if (active != null) routed = true
        disconnected = routed && active == null
        changed(Microphones(active, inputs, record.preferredDevice?.id, unavailable))
    }
}

internal class MicrophoneRecovery {
    private var restarts = 0
    private var healthy_samples = 0

    fun received(samples: Int) {
        healthy_samples = minOf(healthy_samples + samples, SAMPLE_RATE_HZ)
        if (healthy_samples >= SAMPLE_RATE_HZ) restarts = 0
    }

    fun restart_delay(phase: Phase, silenced: Boolean): Long? {
        if (phase != Phase.LISTENING || silenced) return null
        healthy_samples = 0
        check(restarts < MAX_RESTARTS) { "Microphone unavailable" }
        return 150L shl restarts++
    }
}

internal fun microphone(context: Context, action: AtomicReference<Phase>, routes: MicrophoneRoutes, interrupt: () -> Unit): Flow<ShortArray> = flow {
    val minimum_bytes = AudioRecord.getMinBufferSize(SAMPLE_RATE_HZ, CHANNEL, ENCODING)
    check(minimum_bytes > 0) { "Recording format unavailable" }
    val audio = context.getSystemService(AudioManager::class.java)
    val recovery = MicrophoneRecovery()
    while (action.get() != Phase.FINISHING) {
        currentCoroutineContext().ensureActive()
        if (action.get() == Phase.PAUSED) {
            delay(40)
            continue
        }
        if (audio.isMicrophoneMute) {
            withContext(Dispatchers.Main.immediate) { interrupt() }
            continue
        }
        if (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            throw SecurityException("Microphone permission required")
        }
        val recorder = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, SAMPLE_RATE_HZ, CHANNEL, ENCODING,
            maxOf(minimum_bytes, 4 * BLOCK_SAMPLES * Short.SIZE_BYTES))
        val listener = object : AudioManager.AudioRecordingCallback() {
            override fun onRecordingConfigChanged(configs: List<AudioRecordingConfiguration>) {
                if (Build.VERSION.SDK_INT >= 29 && routes.attached(recorder) &&
                    configs.any { it.clientAudioSessionId == recorder.audioSessionId && it.isClientSilenced }) interrupt()
            }
        }
        var registered = false
        try {
            if (recorder.state == AudioRecord.STATE_INITIALIZED) {
                withContext(Dispatchers.Main.immediate) { routes.attach(recorder) }
                if (Build.VERSION.SDK_INT >= 29) {
                    recorder.registerAudioRecordingCallback(context.mainExecutor, listener)
                    registered = true
                }
                val started = try {
                    if (action.get() == Phase.LISTENING) recorder.startRecording()
                    recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING
                } catch (_: IllegalStateException) {
                    // A route can disappear between initialization and start.
                    false
                }
                withContext(Dispatchers.Main.immediate) { routes.publish() }
                var last_read = SystemClock.elapsedRealtime()
                var disconnected_at = 0L
                var block = ShortArray(BLOCK_SAMPLES)
                while (started && action.get() == Phase.LISTENING && recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                    currentCoroutineContext().ensureActive()
                    if (audio.isMicrophoneMute) {
                        withContext(Dispatchers.Main.immediate) { interrupt() }
                        break
                    }
                    if (routes.disconnected) {
                        val now = SystemClock.elapsedRealtime()
                        if (disconnected_at == 0L) disconnected_at = now
                        if (now - disconnected_at >= STALL_MILLISECONDS) break
                    } else disconnected_at = 0L
                    // A disconnected input can stop returning samples without reporting a read error.
                    val count = try {
                        recorder.read(block, 0, block.size, AudioRecord.READ_NON_BLOCKING)
                    } catch (_: IllegalStateException) {
                        AudioRecord.ERROR_INVALID_OPERATION
                    }
                    if (count < 0) break
                    if (count == 0) {
                        if (SystemClock.elapsedRealtime() - last_read >= STALL_MILLISECONDS) break
                        delay(20)
                        continue
                    }
                    if (!routes.disconnected) recovery.received(count)
                    if (action.get() != Phase.PAUSED) emit(if (count == block.size) block else block.copyOf(count))
                    if (count == block.size) block = ShortArray(BLOCK_SAMPLES)
                    last_read = SystemClock.elapsedRealtime()
                }
            }
        } finally {
            withContext(NonCancellable + Dispatchers.Main.immediate) { if (routes.attached(recorder)) routes.detach() }
            if (Build.VERSION.SDK_INT >= 29 && registered) recorder.unregisterAudioRecordingCallback(listener)
            recorder.release()
        }
        currentCoroutineContext().ensureActive()
        recovery.restart_delay(action.get(), audio.isMicrophoneMute)?.let { delay(it) }
    }
}
