package org.sglang.voxt

import android.content.Context
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioRouting
import android.os.Build
import android.os.Handler
import android.os.Looper
import androidx.core.content.edit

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

    fun attach(record: AudioRecord) {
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
        changed(Microphones(record.routedDevice, inputs, record.preferredDevice?.id, unavailable))
    }
}
