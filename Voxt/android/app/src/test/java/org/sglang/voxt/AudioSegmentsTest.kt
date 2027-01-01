package org.sglang.voxt

import android.text.InputType
import android.view.inputmethod.EditorInfo
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class AudioSegmentsTest {
    @Test
    fun file_replay_waits_for_twenty_seconds_then_splits_at_the_quiet_pause() {
        val recording = AudioSegments(live = false)
        val loud = ShortArray(BLOCK_SAMPLES) { Short.MIN_VALUE }
        val pause = ShortArray(BLOCK_SAMPLES)
        repeat(200) { index ->
            assertNull(recording.append(if (index == 153 || index == 11) pause else loud))
        }
        val first = requireNotNull(recording.append(loud))
        assertEquals(153 * BLOCK_SAMPLES, first.size)
        assertEquals(-1f, first.last(), 0f)
        assertEquals(48 * BLOCK_SAMPLES, recording.finish().size)
        assertEquals(0f, recording.finish().first(), 0f)
    }

    @Test
    fun live_speech_waits_for_the_next_word_before_splitting_a_pause_and_keeps_a_soft_tail() {
        val speech = ShortArray(BLOCK_SAMPLES) { 8 }
        val pause = ShortArray(BLOCK_SAMPLES)
        val recording = AudioSegments()
        repeat(30) { assertNull(recording.append(speech)) }
        repeat(6) { assertNull(recording.append(pause)) }
        assertEquals(34 * BLOCK_SAMPLES, requireNotNull(recording.append(speech)).size)
        assertNull(recording.append(shortArrayOf(1, -1)))
        assertEquals(3 * BLOCK_SAMPLES + 2, recording.finish().size)
        assertArrayEquals(floatArrayOf(1f / 32768, -1f / 32768), recording.finish().takeLast(2).toFloatArray(), 0f)
    }

    @Test
    fun live_speech_uses_a_short_pause_at_six_seconds_and_limits_continuous_speech_to_eight_seconds() {
        val recording = AudioSegments()
        val speech = ShortArray(BLOCK_SAMPLES) { 500 }
        repeat(59) { assertNull(recording.append(if (it in 51..53) ShortArray(BLOCK_SAMPLES) else speech)) }
        val segment = requireNotNull(recording.append(speech))
        assertEquals(0f, segment.last(), 0f)
        assertEquals(6 * SAMPLE_RATE_HZ, segment.size + recording.finish().size)
        assertEquals(500f / 32768, recording.finish().last(), 0f)
        val continuous = AudioSegments()
        repeat(79) { assertNull(continuous.append(speech)) }
        val first = requireNotNull(continuous.append(speech))
        assertTrue(first.size in 6 * SAMPLE_RATE_HZ..7 * SAMPLE_RATE_HZ)
        assertEquals(8 * SAMPLE_RATE_HZ, first.size + continuous.finish().size)
    }

    @Test
    fun disrupted_microphone_retries_are_bounded_and_do_not_resume_a_muted_or_stopped_session() {
        val recovery = MicrophoneRecovery()
        assertNull(recovery.restart_delay(Phase.LISTENING, silenced = true))
        assertNull(recovery.restart_delay(Phase.PAUSED, silenced = false))
        assertNull(recovery.restart_delay(Phase.FINISHING, silenced = false))
        repeat(3) {
            assertTrue(requireNotNull(recovery.restart_delay(Phase.LISTENING, false)) > 0)
            recovery.received(BLOCK_SAMPLES)
        }
        assertThrows(IllegalStateException::class.java) { recovery.restart_delay(Phase.LISTENING, false) }
        repeat(10) { recovery.received(BLOCK_SAMPLES) }
        assertTrue(requireNotNull(recovery.restart_delay(Phase.LISTENING, false)) > 0)
    }

    @Test
    fun irregular_reads_preserve_every_sample_in_order_across_multiple_cuts() {
        val recording = AudioSegments()
        val samples = ShortArray(52 * SAMPLE_RATE_HZ + 17) { (it * 31).toShort() }
        val emitted = mutableListOf<FloatArray>()
        var offset = 0
        while (offset < samples.size) {
            val end = minOf(offset + BLOCK_SAMPLES - 13, samples.size)
            recording.append(samples.copyOfRange(offset, end))?.let { emitted.add(it) }
            offset = end
        }
        assertTrue(emitted.size >= 2)
        emitted.add(recording.finish())
        val actual = FloatArray(emitted.sumOf { it.size })
        offset = 0
        for (segment in emitted) {
            segment.copyInto(actual, offset)
            offset += segment.size
        }
        assertArrayEquals(FloatArray(samples.size) { samples[it] / 32768f }, actual, 0f)
    }

    @Test
    fun meeting_windows_preserve_audio_and_order_at_the_two_minute_boundary() {
        val recording = AudioSegments(meeting = true)
        val samples = ShortArray(123 * SAMPLE_RATE_HZ) { (it * 13).toShort() }
        val emitted = mutableListOf<FloatArray>()
        for (start in samples.indices step BLOCK_SAMPLES) {
            recording.append(samples.copyOfRange(start, start + BLOCK_SAMPLES))?.let(emitted::add)
        }
        assertEquals(1, emitted.size)
        assertTrue(emitted.first().size in 112 * SAMPLE_RATE_HZ..120 * SAMPLE_RATE_HZ)
        emitted.add(recording.finish())
        var output = 0
        for (window in emitted) {
            for (value in window) assertEquals(samples[output++] / 32768f, value, 0f)
        }
        assertEquals(samples.size, output)
    }

    @Test
    fun transcript_preserves_word_boundaries_and_ignores_silent_sections() {
        assertEquals("Next sentence", join_transcript("Next", "sentence"))
        assertEquals("早上好。", join_transcript("早上", "好。"))
        assertEquals("hello", join_transcript("hello", ""))
        assertEquals("hello", join_transcript("", "hello"))
    }

    @Test
    fun keyboard_respects_multiline_fields_even_when_the_editor_also_advertises_send() {
        val send = EditorInfo.IME_ACTION_SEND or EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING
        assertEquals(EditorInfo.IME_ACTION_SEND, keyboard_action(send))
        assertEquals(EditorInfo.IME_ACTION_NONE, keyboard_action(send or EditorInfo.IME_FLAG_NO_ENTER_ACTION))
        assertEquals(EditorInfo.IME_ACTION_NONE, keyboard_action(EditorInfo.IME_ACTION_UNSPECIFIED))
        assertEquals(EditorInfo.IME_ACTION_SEARCH, keyboard_action(EditorInfo.IME_ACTION_SEARCH))
        assertEquals(EditorInfo.IME_ACTION_NEXT, keyboard_action(EditorInfo.IME_ACTION_NEXT))
    }

    @Test
    fun repeated_dictation_separates_latin_words_without_adding_spaces_around_chinese_or_punctuation() {
        assertEquals("Thursday", keyboard_text("Thursday", null))
        assertEquals(" Thursday", keyboard_text("Thursday", 'y'))
        assertEquals(" Thursday", keyboard_text("Thursday", '.'))
        assertEquals("Thursday", keyboard_text("Thursday", ' '))
        assertEquals("早上好", keyboard_text("早上好", '。'))
        assertEquals("!", keyboard_text("!", 's'))
    }

    @Test
    fun keyboard_rejects_password_variants_even_when_flags_are_set() {
        val text = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
        for (variation in listOf(
            InputType.TYPE_TEXT_VARIATION_PASSWORD,
            InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD,
            InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD,
        )) {
            assertFalse(allows_dictation(text or variation))
        }
        assertFalse(allows_dictation(InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_VARIATION_PASSWORD))
        assertFalse(allows_dictation(InputType.TYPE_NULL))
        assertTrue(allows_dictation(text or InputType.TYPE_TEXT_FLAG_MULTI_LINE))
        assertTrue(allows_dictation(InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL))
    }
}
