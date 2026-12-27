package org.sglang.voxt

internal const val SAMPLE_RATE_HZ = 16_000
internal const val BLOCK_SAMPLES = SAMPLE_RATE_HZ / 10
private const val MIN_SEGMENT_SAMPLES = 12 * SAMPLE_RATE_HZ
internal const val MAX_SEGMENT_SAMPLES = 20 * SAMPLE_RATE_HZ
private const val PCM_SCALE = 32_768f

internal class AudioSegments(meeting: Boolean = false) {
    private val maximum = if (meeting) MEETING_WINDOW_SECONDS * SAMPLE_RATE_HZ else MAX_SEGMENT_SAMPLES
    private val minimum = maximum - (MAX_SEGMENT_SAMPLES - MIN_SEGMENT_SAMPLES)
    private val pending = FloatArray(maximum + BLOCK_SAMPLES)
    private var pending_samples = 0

    fun append(block: ShortArray): FloatArray? {
        require(block.size in 1..BLOCK_SAMPLES)
        for (sample in block) pending[pending_samples++] = sample / PCM_SCALE
        return when {
            pending_samples <= maximum -> null
            else -> {
                val cut = pending.quiet_boundary(minimum, maximum)
                val segment = pending.copyOf(cut)
                pending.copyInto(pending, 0, cut, pending_samples)
                pending_samples -= cut
                segment
            }
        }
    }

    fun finish(limit: Int = maximum): FloatArray = pending.copyOfRange(maxOf(0, pending_samples - limit), pending_samples)
}

private fun FloatArray.quiet_boundary(minimum: Int, maximum: Int): Int =
    (minimum..maximum - BLOCK_SAMPLES step BLOCK_SAMPLES).minBy { start ->
        var energy = 0f
        for (i in start until start + BLOCK_SAMPLES) energy += this[i] * this[i]
        energy
    }

internal fun FloatArray.speech_parts(start: Int, end: Int): Sequence<FloatArray> = sequence {
    var position = start
    while (end - position > MAX_SEGMENT_SAMPLES) {
        val cut = quiet_boundary(position + MIN_SEGMENT_SAMPLES, position + MAX_SEGMENT_SAMPLES)
        yield(copyOfRange(position, cut))
        position = cut
    }
    if (position < end) yield(copyOfRange(position, end)) else Unit
}

internal fun join_transcript(previous: String, next: String): String {
    val words_meet = (previous.lastOrNull()?.code ?: 0) in 1..127 && (next.firstOrNull()?.code ?: 0) in 1..127
    return if (words_meet) "$previous $next" else previous + next
}
