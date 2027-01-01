package org.sglang.voxt

internal const val SAMPLE_RATE_HZ = 16_000
internal const val BLOCK_SAMPLES = SAMPLE_RATE_HZ / 10
private const val LIVE_TARGET_SAMPLES = 6 * SAMPLE_RATE_HZ
private const val LIVE_WINDOW_SAMPLES = 8 * SAMPLE_RATE_HZ
private const val MIN_LIVE_SAMPLES = 32 * BLOCK_SAMPLES
private const val SHORT_PAUSE_SAMPLES = 3 * BLOCK_SAMPLES
private const val LONG_PAUSE_SAMPLES = 5 * BLOCK_SAMPLES
private const val FILE_WINDOW_SAMPLES = 20 * SAMPLE_RATE_HZ
private const val QUIET_RATIO = 0.003f
private const val PCM_SCALE = 32_768f

internal class AudioSegments(meeting: Boolean = false, live: Boolean = true) {
    private val preview = live && !meeting
    private val maximum = when {
        meeting -> MEETING_WINDOW_SECONDS * SAMPLE_RATE_HZ
        preview -> LIVE_WINDOW_SAMPLES
        else -> FILE_WINDOW_SAMPLES
    }
    private val pending = FloatArray(maximum + BLOCK_SAMPLES)
    private var pending_samples = 0
    private var measured = 0
    private var peak_energy = 0f
    private var quiet_samples = 0
    private var pause_boundary = 0

    fun append(block: ShortArray): FloatArray? {
        require(block.size in 1..BLOCK_SAMPLES)
        for (sample in block) pending[pending_samples++] = sample / PCM_SCALE
        val cut = when {
            preview -> live_boundary() ?: return null
            pending_samples > maximum ->
                (maximum - 8 * SAMPLE_RATE_HZ..maximum - BLOCK_SAMPLES step BLOCK_SAMPLES).minBy(::energy)
            else -> return null
        }
        val segment = pending.copyOf(cut)
        pending.copyInto(pending, 0, cut, pending_samples)
        pending_samples -= cut
        pause_boundary = 0
        measured = 0
        peak_energy = 0f
        quiet_samples = 0
        return segment
    }

    private fun live_boundary(): Int? {
        // Wait for speech to resume so a trailing pause does not become a separate request.
        while (measured + BLOCK_SAMPLES <= pending_samples) {
            val energy = energy(measured)
            peak_energy = maxOf(peak_energy, energy)
            if (energy < peak_energy * QUIET_RATIO) {
                quiet_samples += BLOCK_SAMPLES
            } else {
                if (measured >= MIN_LIVE_SAMPLES && quiet_samples >= SHORT_PAUSE_SAMPLES) {
                    pause_boundary = measured - minOf(quiet_samples / 2, 2 * BLOCK_SAMPLES)
                    if (quiet_samples >= LONG_PAUSE_SAMPLES) return pause_boundary
                }
                quiet_samples = 0
            }
            measured += BLOCK_SAMPLES
            if (measured >= LIVE_TARGET_SAMPLES && pause_boundary > 0) return pause_boundary
        }
        if (pending_samples < maximum) return null
        // Leave the next word and at least a second of context for the final request.
        val candidates = LIVE_TARGET_SAMPLES until maximum - SAMPLE_RATE_HZ step BLOCK_SAMPLES
        return candidates.minBy(::energy) + BLOCK_SAMPLES / 2
    }

    private fun energy(start: Int): Float {
        var energy = 0f
        for (i in start until start + BLOCK_SAMPLES) energy += pending[i] * pending[i]
        return energy
    }

    fun finish(): FloatArray = pending.copyOf(pending_samples)
}

internal fun join_transcript(previous: String, next: String): String {
    val words_meet = (previous.lastOrNull()?.code ?: 0) in 1..127 && (next.firstOrNull()?.code ?: 0) in 1..127
    return if (words_meet) "$previous $next" else previous + next
}
