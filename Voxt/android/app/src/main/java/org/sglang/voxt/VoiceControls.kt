package org.sglang.voxt

import android.content.res.ColorStateList
import android.view.View
import org.sglang.voxt.databinding.VoiceControlsBinding
import kotlin.math.sqrt

internal fun VoiceControlsBinding.show(state: VoiceState, idle_action: Int? = null) {
    val context = root.context
    val listening = state.recording
    val ready = state.phase == Phase.READY
    val busy = !ready && !listening
    root.keepScreenOn = listening
    status.text = when (state.status) {
        R.string.listening -> context.getString(R.string.listening, state.elapsed_seconds / 60, state.elapsed_seconds % 60)
        R.string.paused -> context.getString(R.string.paused, state.elapsed_seconds / 60, state.elapsed_seconds % 60)
        R.string.paused_microphone -> context.getString(R.string.paused_microphone, state.elapsed_seconds / 60, state.elapsed_seconds % 60)
        R.string.finished -> if (context.voxt.preferences.value.show_timings) context.getString(R.string.finished, state.wait_milliseconds / 1000.0)
            else context.getString(R.string.done)
        else -> context.getString(state.status)
    }
    partial.text = state.transcript
    partial.visibility = if (state.transcript.isBlank()) View.GONE else View.VISIBLE
    val scale = 1f + 0.18f * sqrt(state.peak / 32_768f)
    halo.scaleX = scale
    halo.scaleY = scale
    microphone.backgroundTintList = ColorStateList.valueOf(context.getColor(if (listening) R.color.active else R.color.ink))
    microphone.contentDescription = context.getString(if (listening) R.string.stop else R.string.start)
    microphone.isEnabled = !busy
    microphone.setImageResource(when {
        busy -> 0
        listening -> R.drawable.stop
        else -> R.drawable.voxt
    })
    progress.visibility = if (busy) View.VISIBLE else View.GONE
    secondary.visibility = if (ready && idle_action == null) View.INVISIBLE else View.VISIBLE
    secondary.setText(if (ready && idle_action != null) idle_action else R.string.cancel)
    pause.visibility = if (listening && !state.system_speech) View.VISIBLE else View.INVISIBLE
    pause.setText(if (state.phase == Phase.PAUSED) R.string.resume else R.string.pause)
}
