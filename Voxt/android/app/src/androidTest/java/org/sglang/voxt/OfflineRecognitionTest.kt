package org.sglang.voxt

import android.os.Debug
import android.os.SystemClock
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.InetAddress
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.time.ZoneId

internal const val MANDARIN_SAMPLE = "卷心菜汁的颜色将根据化学物质的酸碱性发生变化"

class OfflineRecognitionTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test
    fun auto_save_requires_a_new_saved_summary_and_unchanged_consent_and_records_only_confirmed_deliveries() = runBlocking {
        val summary = Entry(feature = Feature.SUMMARY, original = "Private discussion", text = "Review on Friday.")
        val database = "isolated-${summary.id}.db"
        val directory = File(context.cacheDir, summary.id)
        try {
            MockWebServer().use { server ->
                server.start(InetAddress.getByName("127.0.0.1"), 0)
                val notes = Connector(name = "Work", endpoint = "http://127.0.0.1:${server.port}/mcp", action = NoteAction("create_note", "text"),
                    auto_save = ContentScope.SUMMARY)
                val outage = notes.copy(id = "unavailable", name = "Offline")
                val revoked = notes.copy(id = "revoked", name = "Removed")
                val approved = listOf(outage, revoked, notes, notes.copy(id = "off", auto_save = null))
                val options = Preferences(connectors = approved - revoked + revoked.copy(auto_save = ContentScope.BOTH))
                val current = MutableStateFlow(options)
                History(context, database, directory).use { history ->
                    history.auto_save_summary(summary, approved, current, "Title")
                    history.insert(summary)
                    current.value = options.copy(save_history = false)
                    history.auto_save_summary(summary, approved, current, "Title")
                    assertEquals(0, server.requestCount)
                    current.value = options
                    server.enqueue(MockResponse().setResponseCode(503))
                    server.enqueue(MockResponse().setBody("""{"id":1,"result":{"protocolVersion":"2025-03-26"}}"""))
                    server.enqueue(MockResponse().setResponseCode(202))
                    server.enqueue(MockResponse().setBody("""{"id":3,"result":{"content":[{"type":"text","text":"Saved"}]}}"""))
                    history.auto_save_summary(summary, approved, current, "Title")
                    val saved = history.entries.value.single()
                    assertEquals(mapOf(notes.id to notes.name), saved.receipts)
                    assertEquals(setOf(outage.id), history.auto_saves.value[summary.id]?.failed)
                    assertEquals(4, server.requestCount)
                    repeat(3) { server.takeRequest() }
                    val sent = JSONObject(server.takeRequest().body.readUtf8()).getJSONObject("params").getJSONObject("arguments")
                    assertEquals(summary.text, sent.getString("text"))
                    assertEquals(1, sent.length())
                    history.auto_save_summary(saved, approved, current, "Title")
                    val revision = saved.regenerated("Review next week.", "local", 320, WritingRequest(Feature.SUMMARY, saved.original))
                    history.edit(revision)
                    history.auto_save_summary(revision, approved, current, "Title")
                    history.edit(revision.select_summary_version(0))
                    History(context, database, directory).use { reopened ->
                        reopened.refresh()
                        val selected = reopened.entries.value.single()
                        assertEquals(saved.version, selected.version)
                        assertEquals(saved.receipts, selected.receipts)
                        assertEquals(revision, selected.select_summary_version(1))
                        reopened.auto_save_summary(selected, approved, current, "Title")
                    }
                    assertEquals(4, server.requestCount)
                    history.remove(setOf(saved.id))
                    assertTrue(history.auto_saves.value.isEmpty())
                }
            }
        } finally {
            context.deleteDatabase(database)
            directory.deleteRecursively()
        }
        Unit
    }

    @Test
    fun importing_automatic_language_and_no_secondary_languages_clears_previous_choices() {
        val previous = Preferences(main_language = "en", other_languages = listOf("zh", "ja"))
        val bytes = ByteArrayOutputStream().apply { context.write_library(Preferences(), this) }.toByteArray()
        val imported = context.read_writing_file(bytes.inputStream(), previous)
        val restored = read_preferences(imported.writing, previous)
        assertEquals("", restored.main_language)
        assertEquals(emptyList<String>(), restored.other_languages)
    }

    @Test
    fun portable_settings_merge_terms_and_snippets_without_copying_services_or_history() {
        val source = Preferences(save_audio = true, target = "fr", omit_period = true, spacing = Spacing.ALPHANUMERIC, translation_cleanup = false,
            speech_context = "Chemistry", cleanup_rules = "Punctuation", main_language = "zh", other_languages = listOf("en", "ja"),
            rewrite_prompt = "Formal", accounts = listOf(ServiceAccount(name = "Private", endpoint = "https://example.org/v1",
                speech = listOf("speech"), encrypted_key = "protected-value")),
            words = listOf(Term("沃克斯", "Voxt"), Term("沃克斯特", "Voxt"), Term("Xcode", "Xcode")),
            snippets = listOf(Term("地址", "图书馆")))
        val local = Preferences(save_history = false, rewrite_cleanup = false, words = listOf(Term("上海", "Shanghai")), snippets = listOf(Term("地址", "旧地址")))
        val bytes = ByteArrayOutputStream().apply { context.write_library(source, this) }.toByteArray()
        assertFalse(String(bytes, Charsets.ISO_8859_1).contains("protected-value"))
        val imported = context.read_writing_file(bytes.inputStream(), local)
        assertTrue(imported.merge)
        assertEquals(local.copy(target = "fr", omit_period = true, spacing = Spacing.ALPHANUMERIC, rewrite_prompt = "Formal",
            advanced_dictionary = true, speech_context = source.speech_context, cleanup_rules = source.cleanup_rules,
            translation_cleanup = false, rewrite_cleanup = true,
            main_language = source.main_language, other_languages = source.other_languages,
            words = local.words + source.words, snippets = source.snippets), read_preferences(imported.writing, local))
        assertFalse(context.cacheDir.listFiles().orEmpty().any { it.name.startsWith("voxt-library-") })
    }

    @Test
    fun packaged_model_transcribes_sample_and_discards_silence() = runBlocking {
        val started_milliseconds = SystemClock.elapsedRealtime()
        val text = transcribe_audio(context, demo_audio(context)) {}
        val elapsed_milliseconds = SystemClock.elapsedRealtime() - started_milliseconds
        Log.i("VoxtTest", "Sample transcription completed in $elapsed_milliseconds ms")
        assertEquals(MANDARIN_SAMPLE, text.filter { it.isLetterOrDigit() })
        val mixed = Preferences(main_language = "zh", other_languages = listOf("en"), speech_context = "化学")
        for (language in listOf(mixed, mixed.copy(other_languages = emptyList()))) {
            val transcript = transcribe_audio(context, demo_audio(context), language) {}
            assertEquals(MANDARIN_SAMPLE, transcript.filter { it.isLetterOrDigit() })
        }
        val silence = flow { repeat(40) { emit(ShortArray(BLOCK_SAMPLES)) } }
        assertEquals("", transcribe_audio(context, silence) {})
    }

    @Test
    fun offline_dictation_preserves_each_corrected_fact_and_mixed_language_terms() = runBlocking {
        val assets = InstrumentationRegistry.getInstrumentation().context.assets
        val audio = File.createTempFile("dictation-", ".wav", context.cacheDir)
        val recordings = mapOf(
            "u1_short_zh.wav" to listOf("Omni"),
            "u2_short_en.wav" to listOf("Thursday", "morning", "release"),
            "u3_code_switch.wav" to listOf("Kubernetes", "CPU", "scale out"),
            "u4_long_zh.wav" to listOf("下周三", "三点", "预算", "公园", "吃饭"),
            "u5_multi_speaker.wav" to listOf("下周三", "三点", "预算", "明天", "杭州", "上午", "航班"),
        )
        try {
            for ((name, expected) in recordings) {
                assets.open(name).use { input -> audio.outputStream().use { input.copyTo(it) } }
                val speech = transcribe_audio(context, saved_wave(audio), Preferences()) {}
                val request = WritingRequest(source = speech, spoken_input = true)
                val result = compose_text(context.voxt, request, Preferences()).text
                Log.i("VoxtTest", "$name raw=$speech result=$result")
                val edited = if (name == "u1_short_zh.wav" && !result.contains("Omni", ignoreCase = true)) {
                    assertTrue(speech, speech.startsWith("我们用"))
                    val corrected = "我们用 Omni。"
                    val glossary = Preferences(words = listOf(requireNotNull(changed_term(speech, corrected))))
                    compose_text(context.voxt, request, glossary).text.also {
                        assertEquals(corrected, it)
                        Log.i("VoxtTest", "$name with learned alias=$it")
                    }
                } else result
                assertTrue("$name $edited", expected.all { edited.contains(it, ignoreCase = true) })
                assertFalse(edited, listOf("Friday", "周二", "上海").any { edited.contains(it, ignoreCase = true) })
            }
        } finally {
            audio.delete()
        }
    }

    @Test
    fun offline_meeting_separates_budget_and_travel_speakers_but_keeps_a_single_voice_together() = runBlocking {
        val assets = InstrumentationRegistry.getInstrumentation().context.assets
        val audio = File.createTempFile("meeting-", ".wav", context.cacheDir)
        try {
            for (name in listOf("u4_long_zh.wav", "u5_multi_speaker.wav")) {
                assets.open(name).use { input -> audio.outputStream().use { input.copyTo(it) } }
                var meeting = Meeting()
                val text = transcribe_audio(context, saved_wave(audio), Preferences(local_speakers = true), { meeting = it }) {}
                assertTrue(text, "下周三" in text && "预算" in text)
                if (name == "u4_long_zh.wav") {
                    assertFalse(meeting.multiple)
                    assertTrue(text, "公园" in text)
                } else {
                    assertEquals(2, meeting.speakers.size)
                    val (budget, travel) = meeting.turns
                    assertTrue(budget.text, "预算" in budget.text && "杭州" !in budget.text)
                    assertTrue(travel.text, "杭州" in travel.text && "航班" in travel.text && "预算" !in travel.text)
                    assertTrue(travel.start_ms in 10_000..12_000 && travel.start_ms >= budget.end_ms)
                    assertEquals(text, join_transcript(budget.text, travel.text))
                }
            }
        } finally {
            audio.delete()
        }
    }

    @Test
    fun live_speaker_labels_show_the_two_topics_before_stop_without_duplicating_the_final_transcript() = runBlocking {
        val assets = InstrumentationRegistry.getInstrumentation().context.assets
        val audio = File.createTempFile("preview-", ".wav", context.cacheDir)
        try {
            assets.open("u5_multi_speaker.wav").use { input -> audio.outputStream().use { input.copyTo(it) } }
            val previews = Channel<Meeting>(1)
            var final = Meeting()
            val recording = flow {
                var total_samples = 0
                var latest = Meeting()
                saved_wave(audio).collect { block ->
                    emit(block)
                    total_samples += block.size
                    if (total_samples % SPEAKER_PREVIEW_INTERVAL_SAMPLES == 0) {
                        latest = withTimeout(30_000) { previews.receive() }
                        if (total_samples <= 10 * SAMPLE_RATE_HZ) assertFalse(latest.multiple)
                    }
                }
                assertTrue(final.turns.isEmpty())
                assertEquals(2, latest.speakers.size)
                assertTrue(latest.transcript(), "预算" in latest.turns.first().text && "杭州" in latest.turns.last().text)
                val travel_start_ms = latest.turns.last().start_ms
                assertTrue(travel_start_ms in 10_000..12_000)
                // When the preview rolls past the first words, the second speaker must keep the recording's clock.
                val next_preview = total_samples + SPEAKER_PREVIEW_INTERVAL_SAMPLES - total_samples % SPEAKER_PREVIEW_INTERVAL_SAMPLES
                while (total_samples < next_preview) {
                    val silence = ShortArray(minOf(BLOCK_SAMPLES, next_preview - total_samples))
                    emit(silence)
                    total_samples += silence.size
                }
                val shifted = withTimeout(30_000) { previews.receive() }
                val travel = shifted.turns.first { "杭州" in it.text }
                assertTrue("Second speaker moved from $travel_start_ms to ${travel.start_ms} ms", travel.start_ms in 10_000..12_000)
                assertTrue(shifted.turns.first().start_ms >= 4_000 && travel.end_ms <= 24_000)
            }
            val result = transcribe_audio(context, recording, Preferences(local_speakers = true), on_meeting = { final = it },
                live_preview = true, on_speaker_preview = { previews.trySend(it).getOrThrow() }) {}
            assertEquals(2, final.turns.size)
            assertEquals(result, join_transcript(final.turns.first().text, final.turns.last().text))
            assertTrue(result, "航班" in result && "S01" !in result && "S02" !in result)
        } finally {
            audio.delete()
        }
    }

    @Test
    fun missing_or_control_only_speech_is_retried_without_losing_the_other_speaker() = runBlocking {
        val assets = InstrumentationRegistry.getInstrumentation().context.assets
        val bytes = assets.open("u5_multi_speaker.wav").use { it.readBytes() }
        val pcm = ByteBuffer.wrap(bytes, 44, bytes.size - 44).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val samples = FloatArray(pcm.remaining()) { pcm.get() / 32768f }
        for (missing in listOf("", "system")) {
            var call = 0
            val recognition = local_meeting(context, samples) { segment ->
                call++
                if (call == 2) missing else LocalSpeech.transcribe(context, segment, SpeechModel.SMALL)
            }
            assertEquals(2, recognition.turns.size)
            assertTrue(recognition.text, "预算" in recognition.turns[0].text && "杭州" in recognition.turns[1].text)
            assertTrue(recognition.text, "航班" in recognition.text && "system" !in recognition.text)
        }
    }

    @Test
    fun memory_saving_allows_a_local_question_then_another_recording() = runBlocking {
        val settings = Preferences(reduce_memory = true, main_language = "zh")
        val before = transcribe_audio(context, demo_audio(context), settings) {}
        assertEquals(MANDARIN_SAMPLE, before.filter(Char::isLetterOrDigit))
        Log.i("VoxtTest", "Speech recognition complete, native heap ${Debug.getNativeHeapAllocatedSize()} bytes")
        val source = listOf(Entry(feature = Feature.TRANSCRIBE, text = before, original = before),
            Entry(feature = Feature.TRANSCRIBE, text = "小林负责测试，周三交付。", original = "")).question_context(ZoneId.systemDefault())
        val answer = compose_text(context.voxt, WritingRequest(Feature.SUMMARY, source, question = "谁负责测试？"), settings)
        Log.i("VoxtTest", "Local answer complete, native heap ${Debug.getNativeHeapAllocatedSize()} bytes")
        assertEquals(null, answer.warning)
        assertTrue(answer.text, answer.text.contains("小林"))
        val after = transcribe_audio(context, demo_audio(context), settings) {}
        Log.i("VoxtTest", "Speech recognition resumed, native heap ${Debug.getNativeHeapAllocatedSize()} bytes")
        assertEquals(MANDARIN_SAMPLE, after.filter(Char::isLetterOrDigit))
    }

    @Test
    fun short_recording_previews_before_stop_and_keeps_each_word_once() = runBlocking {
        val preview = CompletableDeferred<String>()
        val pause = CompletableDeferred<String>()
        val pauses = mutableListOf<String>()
        val microphone = flow {
            demo_audio(context).collect { emit(it) }
            val partial = withTimeout(15_000) { preview.await() }
            assertTrue(partial, partial.contains("卷心菜"))
            repeat(12) { emit(ShortArray(BLOCK_SAMPLES)) }
            val complete = withTimeout(15_000) { pause.await() }
            assertEquals(MANDARIN_SAMPLE, complete.filter { it.isLetterOrDigit() })
        }
        val transcript = transcribe_audio(context, microphone, live_preview = true, on_pause = { text ->
            pauses.add(text)
            pause.complete(text)
        }) { text ->
            if (text.isNotBlank()) preview.complete(text)
        }
        assertEquals(1, pauses.size)
        assertEquals(MANDARIN_SAMPLE, transcript.filter { it.isLetterOrDigit() })
    }

    @Test
    fun packaged_writing_model_preserves_corrections_and_translates_rewrites_and_summarizes() = runBlocking {
        val cases = listOf(
            WritingRequest(Feature.TRANSCRIBE, "嗯，那个，我们明天下午三点，啊不对，四点开会吧。"),
            WritingRequest(Feature.TRANSLATE, "明天下午四点在图书馆见。"),
            WritingRequest(Feature.REWRITE, "把会议记录发给我。", "改得更礼貌。"),
            WritingRequest(Feature.SUMMARY, "大家对了一下产品上线的时间。小张负责方案，小林负责测试。周三交付。"),
        )
        for (request in cases) {
            val start = SystemClock.elapsedRealtime()
            val drafts = mutableListOf<String>()
            val result = compose_text(context.voxt, request, Preferences()) { drafts.add(it) }
            val duration = SystemClock.elapsedRealtime() - start
            Log.i("VoxtTest", "${request.feature} in $duration ms, warning=${result.warning}, result=${result.text}")
            assertTrue(result.warning == null || (request.feature == Feature.TRANSCRIBE && result.warning == R.string.kept_original))
            assertNotEquals(request.source, result.text)
            if (request.feature != Feature.SUMMARY) assertTrue(drafts.isEmpty())
            when (request.feature) {
                Feature.TRANSCRIBE -> {
                    assertTrue(result.text.contains("四点"))
                    assertFalse(result.text.contains("三点"))
                }
                Feature.TRANSLATE -> {
                    assertTrue(result.text.contains("library", ignoreCase = true))
                    assertTrue(result.text.contains('4') || result.text.contains("four", ignoreCase = true))
                }
                Feature.REWRITE -> {
                    assertTrue(result.text.contains("会议记录"))
                    assertTrue(result.text.contains("请") || result.text.contains("您") || result.text.contains("麻烦"))
                }
                Feature.SUMMARY -> {
                    assertTrue(drafts.any { it.isNotBlank() && it != result.text })
                    assertTrue(drafts.all { result.text.startsWith(it) && '\uFFFD' !in it })
                    assertTrue(result.text.contains("周三"))
                    assertTrue(result.text.contains("小张") && result.text.contains("小林"))
                }
            }
        }
    }

    @Test
    fun a_local_translation_can_return_to_chinese_and_a_new_draft_keeps_its_title_after_reopening() = runBlocking {
        val settings = Preferences(main_language = "zh", target = "en")
        val translation = compose_text(context.voxt, WritingRequest(Feature.TRANSLATE, "Meet me at the library tomorrow at 4 PM."), settings)
        assertEquals(null, translation.warning)
        assertTrue(translation.text, "图书馆" in translation.text && ("四" in translation.text || "4" in translation.text))
        val request = WritingRequest(Feature.REWRITE, instruction = "写一条简短的中文通知，提醒同事周五下午三点开会。")
        val draft = compose_text(context.voxt, request, settings)
        assertEquals(null, draft.warning)
        assertTrue(draft.toString(), draft.title.isNotBlank() && "周五" in draft.text && !draft.text.contains("\"content\""))
        val entry = Entry(feature = Feature.REWRITE, original = "", text = draft.text, title = draft.title, instruction = request.instruction, spoken_input = true)
        val database = "isolated-${entry.id}.db"
        val directory = File(context.cacheDir, entry.id)
        try {
            History(context, database, directory).use { it.insert(entry) }
            History(context, database, directory).use { history ->
                history.refresh()
                assertEquals(entry, history.entries.value.single())
            }
        } finally {
            context.deleteDatabase(database)
            directory.deleteRecursively()
        }
        Unit
    }

    @Test
    fun summary_distinguishes_a_fact_from_assigned_work() = runBlocking {
        val observation = WritingRequest(Feature.SUMMARY, "$MANDARIN_SAMPLE。", template = SummaryTemplate.EXECUTIVE, instruction = "One sentence")
        val answer = compose_text(context.voxt, observation, Preferences())
        assertEquals(null, answer.warning)
        assertTrue(answer.text, listOf("卷心菜", "颜色", "酸", "碱").all { it in answer.text })
        assertFalse(answer.text, "待办" in answer.text || "观察" in answer.text || "**" in answer.text)
        val actions = observation.copy(template = SummaryTemplate.ACTIONS, instruction = "")
        val empty = compose_text(context.voxt, actions, Preferences())
        assertTrue(empty.text, "无明确待办" in empty.text)
        val assigned = compose_text(context.voxt, actions.copy(source = "大家对了一下产品上线的时间。小张负责方案，小林负责测试。周三交付。"), Preferences())
        assertEquals(null, assigned.warning)
        assertTrue(assigned.text, listOf("小张", "小林", "方案", "测试", "周三").all { it in assigned.text })
    }

    @Test
    fun counts_survive_deletion_without_retaining_transcripts_and_can_be_reset() = runBlocking {
        val source = Entry(feature = Feature.TRANSCRIBE, text = "Hello Voxt 你好", original = "source", duration_seconds = 23)
        val second = Entry(feature = Feature.TRANSCRIBE, text = "Keep this", original = "draft", duration_seconds = 4)
        val summary = Entry(feature = Feature.SUMMARY, text = "summary", original = "combined transcript", duration_seconds = 27,
            summary = SummaryDetails(sources = listOf(source.id, second.id)))
        val database = "isolated-${source.id}.db"
        val directory = File(context.cacheDir, source.id)
        try {
            History(context, database, directory).use { history ->
                history.insert(source)
                history.insert(second)
                history.insert(summary)
                history.edit(source.copy(text = "Hello Voxt 你好呀"), expected = source)
                val stale = runCatching { history.edit(source.copy(text = "stale"), expected = source) }
                assertTrue(stale.exceptionOrNull() is IllegalStateException)
                history.remove(setOf(source.id))
                val remaining = history.entries.value.single { it.feature == Feature.SUMMARY }
                assertEquals(summary.copy(original = second.text, duration_seconds = 4, summary = SummaryDetails(listOf(second.id))), remaining)
                val late_revision = summary.regenerated("Too late", "writer", 91, WritingRequest(Feature.SUMMARY, summary.original))
                val late_save = runCatching { history.edit(late_revision) }
                assertTrue(late_save.exceptionOrNull() is IllegalStateException)
                assertEquals(remaining, history.entries.value.single { it.feature == Feature.SUMMARY })
                assertEquals(VoiceInsights(1, 5, 23, 23), history.archived.value)
                history.remove(setOf(second.id))
                assertEquals(summary.copy(original = "", duration_seconds = 0, summary = SummaryDetails()), history.entries.value.single())
            }
            History(context, database, directory).use { history ->
                history.refresh()
                assertFalse(export_history(history.entries.value, Export.JSON, raw = true).contains(summary.original))
                assertEquals(VoiceInsights(2, 7, 27, 23), insights_for(history.entries.value, history.archived.value))
                history.remove(setOf(summary.id), reset_counts = true)
                assertTrue(history.entries.value.isEmpty())
                assertEquals(VoiceInsights(), history.archived.value)
            }
        } finally {
            context.deleteDatabase(database)
            directory.deleteRecursively()
        }
        Unit
    }

    @Test
    fun upgrading_first_release_history_preserves_edited_text_audio_and_typed_input() = runBlocking {
        val speech = Entry(feature = Feature.TRANSCRIBE, original = "Tuesday, no, Wednesday", text = "Wednesday", duration_seconds = 7,
            elapsed_ms = 2015, notes = "Meeting", model = "ASR", spoken_input = true)
        val recording = speech.copy(audio = "${speech.id}.wav")
        val typed = Entry(created = speech.created + 1, feature = Feature.REWRITE, original = "Release", text = "Launch", instruction = "Shorten", model = "Writer")
        val directory = File(context.cacheDir, speech.id)
        val database = "version-one-${speech.id}.db"
        try {
            directory.mkdirs()
            val audio = File(directory, recording.audio)
            demo_audio(context).save_wave(audio).collect {}
            val original_audio = audio.readBytes()
            context.openOrCreateDatabase(database, 0, null).use { legacy ->
                legacy.execSQL("CREATE TABLE history (id TEXT PRIMARY KEY, created INTEGER, feature TEXT, original TEXT, result TEXT, seconds INTEGER, elapsed INTEGER, audio TEXT, notes TEXT, instruction TEXT, target TEXT, model TEXT)")
                for (entry in listOf(recording, typed)) {
                    legacy.execSQL("INSERT INTO history VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", arrayOf<Any>(entry.id, entry.created, entry.feature.name,
                        entry.original, entry.text, entry.duration_seconds, entry.elapsed_ms, entry.audio, entry.notes, entry.instruction, entry.target, entry.model))
                }
                legacy.version = 1
            }
            repeat(2) {
                History(context, database, directory).use { history ->
                    history.refresh()
                    assertEquals(listOf(typed, recording), history.entries.value)
                    assertEquals(VoiceInsights(), history.archived.value)
                    assertTrue(original_audio.contentEquals(history.audio(recording.audio).readBytes()))
                }
            }
        } finally {
            context.deleteDatabase(database)
            directory.deleteRecursively()
        }
    }

    @Test
    fun saved_audio_can_be_replayed_then_deleted_independently_of_text() = runBlocking {
        val entry = Entry(feature = Feature.TRANSCRIBE, text = "sample", original = "original")
        val database = "isolated-${entry.id}.db"
        val directory = File(context.cacheDir, entry.id)
        val history = History(context, database, directory)
        val file = File.createTempFile("test-take-", ".wav", context.cacheDir)
        try {
            demo_audio(context).save_wave(file).collect {}
            history.insert(entry, file)
            val saved = history.entries.value.single { it.id == entry.id }
            val wav = history.audio(saved.audio)
            assertTrue(wav.exists())
            val text = transcribe_audio(context, saved_wave(wav)) {}
            assertEquals(MANDARIN_SAMPLE, text.filter { it.isLetterOrDigit() })
            history.edit(saved.copy(text = "edited"))
            history.remove(setOf(entry.id), audio_only = true)
            assertFalse(wav.exists())
            assertEquals(entry.copy(text = "edited"), history.entries.value.single { it.id == entry.id })
            history.remove(setOf(entry.id))
            assertFalse(history.entries.value.any { it.id == entry.id })
        } finally {
            history.close()
            context.deleteDatabase(database)
            directory.deleteRecursively()
            file.delete()
        }
        Unit
    }

    @Test
    fun system_speech_never_opens_the_microphone_for_saved_audio_or_a_missing_writer() = runBlocking {
        val app = context.voxt
        val previous = app.preferences.value
        val progress = app.models.initial.progress
        val installed = progress.value
        val delivered = mutableListOf<String>()
        try {
            progress.value = ModelProgress()
            app.preferences.value = Preferences().for_installed_models(false)
            val settings = app.preferences.value
            val request = WritingRequest(Feature.TRANSCRIBE, "Project notes")
            val result = compose_text(app, request, settings)
            assertEquals(request.source, result.text)
            assertEquals(null, result.warning)
            val translation = request.copy(feature = Feature.TRANSLATE)
            assertEquals(R.string.writing_required, compose_text(app, translation, settings).warning)
            withContext(Dispatchers.Main) {
                val dictation = Dictation(context, {}) { delivered.add(it) }
                dictation.start(replay = File(app.cacheDir, "missing.wav"))
                assertEquals(R.string.recording_model_required, dictation.state.status)
                dictation.start(demo = true)
                assertEquals(R.string.recording_model_required, dictation.state.status)
                dictation.start(request = translation, keyboard_mode = { Feature.TRANSLATE })
                assertEquals(R.string.writing_required, dictation.state.status)
                assertEquals(Phase.READY, dictation.state.phase)
                assertTrue(delivered.isEmpty())
            }
        } finally {
            app.preferences.value = previous
            progress.value = installed
        }
    }

    @Test
    fun cancelling_then_restarting_delivers_only_the_new_result() = runBlocking {
        val complete = CompletableDeferred<Int>()
        val delivered = mutableListOf<String>()
        withContext(Dispatchers.Main) {
            val dictation = Dictation(context, { state ->
                when {
                    state.phase == Phase.READY && state.status != R.string.ready -> complete.complete(state.status)
                    else -> Unit
                }
            }) { text -> delivered.add(text.filter { it.isLetterOrDigit() }) }
            dictation.start(demo = true)
            dictation.cancel()
            dictation.start(demo = true)
        }
        assertEquals(R.string.demo_done, withTimeout(60_000) { complete.await() })
        assertEquals(listOf(MANDARIN_SAMPLE), delivered)
    }
}
