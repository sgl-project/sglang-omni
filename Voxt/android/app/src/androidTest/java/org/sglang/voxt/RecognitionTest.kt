package org.sglang.voxt

import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.SocketPolicy
import okio.ByteString.Companion.encodeUtf8
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.net.InetAddress
import java.util.concurrent.TimeUnit

internal const val MANDARIN_SAMPLE = "卷心菜汁的颜色将根据化学物质的酸碱性发生变化"

internal fun MockWebServer.speech_settings(): Preferences {
    val account = ServiceAccount(name = "Test", endpoint = "http://127.0.0.1:$port/v1", speech = listOf("voice"))
    return Preferences(onboarded = true, save_history = false).connect(account)
}

class RecognitionTest {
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
    fun long_recordings_send_every_sample_once_and_append_the_final_short_section() = runBlocking {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            server.enqueue(MockResponse().setBody("""{"text":"First"}"""))
            server.enqueue(MockResponse().setBody("""{"text":"second"}"""))
            val expected = ShortArray(SAMPLE_RATE_HZ * 21) { (it * 17).toShort() }
            val source = flow {
                for (start in expected.indices step BLOCK_SAMPLES) emit(expected.copyOfRange(start, start + BLOCK_SAMPLES))
            }
            val results = mutableListOf<String>()
            assertEquals("First second", transcribe_audio(source, server.speech_settings()) { results.add(it) })
            assertEquals(listOf("First", "First second"), results)
            val received = ByteArrayOutputStream()
            repeat(2) {
                val request = server.takeRequest()
                assertEquals("/v1/audio/transcriptions", request.path)
                val body = request.body
                val start = body.indexOf("RIFF".encodeUtf8())
                assertTrue(start > 0)
                body.skip(start + 40)
                received.write(body.readByteArray(body.readIntLe().toLong()))
            }
            assertTrue(pcm_bytes(expected).contentEquals(received.toByteArray()))
        }
    }

    @Test
    fun live_text_arrives_before_stop_and_the_final_block_is_delivered_once() = runBlocking {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            server.enqueue(MockResponse().setBody("""{"text":"First"}"""))
            server.enqueue(MockResponse().setBody("""{"text":"second"}"""))
            val preview = CompletableDeferred<Unit>()
            val source = flow {
                repeat(80) { emit(ShortArray(BLOCK_SAMPLES) { 1 }) }
                withTimeout(5000) { preview.await() }
                emit(ShortArray(237) { 2 })
            }
            val updates = mutableListOf<String>()
            val result = transcribe_audio(source, server.speech_settings(), live = true) {
                updates.add(it)
                if (it == "First") preview.complete(Unit)
            }
            assertEquals(listOf("First", "First second"), updates)
            assertEquals("First second", result)
            assertEquals(2, server.requestCount)
        }
    }

    @Test
    fun a_failed_live_request_closes_capture_before_retry_and_preserves_the_unsubmitted_tail() = runBlocking {
        val recording = File.createTempFile("live-", ".wav", context.cacheDir)
        try {
            MockWebServer().use { server ->
                server.start(InetAddress.getByName("127.0.0.1"), 0)
                server.enqueue(MockResponse().setResponseCode(503))
                server.enqueue(MockResponse().setBody("""{"text":"First"}"""))
                server.enqueue(MockResponse().setBody("""{"text":"last"}"""))
                val settings = server.speech_settings()
                val stop = CompletableDeferred<Unit>()
                val samples = ShortArray(8 * SAMPLE_RATE_HZ) { (it * 3).toShort() }
                val source = flow {
                    for (start in samples.indices step BLOCK_SAMPLES) emit(samples.copyOfRange(start, start + BLOCK_SAMPLES))
                    stop.await()
                }
                val result = withTimeout(10_000) {
                    transcribe_audio(source.save_wave(recording), settings, live = true, stop_capture = { assertTrue(stop.complete(Unit)) }, retry = { failure ->
                        assertEquals(R.string.service_unavailable, failure.service_notice())
                        assertTrue(stop.isCompleted)
                        assertTrue(recording.readBytes().contentEquals(wave_header(samples.size * 2) + pcm_bytes(samples)))
                        settings.service(ServiceKind.SPEECH)
                    }) {}
                }
                assertEquals("First last", result)
                assertEquals(3, server.requestCount)
                val first = server.sent_audio()
                assertTrue(first.contentEquals(server.sent_audio()))
                assertTrue((first + server.sent_audio()).contentEquals(pcm_bytes(samples)))
            }
        } finally {
            recording.delete()
        }
    }

    private fun MockWebServer.sent_audio(): ByteArray {
        val body = requireNotNull(takeRequest(5, TimeUnit.SECONDS)).body
        body.skip(body.indexOf("RIFF".encodeUtf8()) + 40)
        return body.readByteArray(body.readIntLe().toLong())
    }

    @Test
    fun retry_resumes_at_failed_audio_and_keeps_the_entire_prefix_even_with_preview_disabled() = runBlocking {
        val file = File.createTempFile("retry-", ".wav", context.cacheDir)
        val app = context.voxt
        val previous = app.preferences.value
        val delivered = mutableListOf<String>()
        val states = MutableStateFlow(VoiceState())
        val dictation = Dictation(context, { states.value = it }) { delivered.add(it) }
        try {
            val samples = ShortArray(21 * SAMPLE_RATE_HZ) { (it * 3).toShort() }
            file.writeBytes(wave_header(samples.size * 2) + pcm_bytes(samples))
            MockWebServer().use { server ->
                server.start(InetAddress.getByName("127.0.0.1"), 0)
                val prefix = "A long and important first section. ".repeat(23).trimEnd()
                server.enqueue(MockResponse().setBody(JSONObject().put("text", prefix).toString()))
                server.enqueue(MockResponse().setResponseCode(429).setBody("""{"error":{"code":"insufficient_quota"}}"""))
                server.enqueue(MockResponse().setBody("""{"text":"Done"}"""))
                val settings = server.speech_settings().copy(live_preview = false)
                app.preferences.value = settings
                withContext(Dispatchers.Main) { dictation.start(replay = file) }
                val failed = withTimeout(5000) { states.first { it.retry_stage == RetryStage.SPEECH } }
                assertEquals(R.string.service_quota, failed.status)
                assertEquals(prefix, failed.transcript)
                assertTrue(delivered.isEmpty())
                app.preferences.value = settings.copy(speech_choice = null)
                withContext(Dispatchers.Main) { dictation.retry_request() }
                withTimeout(5000) { states.first { it.status == R.string.recording_model_required } }
                assertEquals(2, server.requestCount)
                val account = settings.accounts.single()
                app.preferences.value = settings.copy(accounts = listOf(account.copy(endpoint = "${account.endpoint}/other")))
                withContext(Dispatchers.Main) { dictation.retry_request() }
                assertEquals(2, server.requestCount)
                assertEquals(RetryStage.SPEECH, states.value.retry_stage)
                app.preferences.value = settings
                withContext(Dispatchers.Main) { dictation.retry_request(); dictation.retry_request() }
                withTimeout(5000) { states.first { it.completed != null } }
                assertEquals(listOf("$prefix Done"), delivered)
                assertEquals(3, server.requestCount)
                val first = server.sent_audio()
                val failed_audio = server.sent_audio()
                assertTrue(failed_audio.contentEquals(server.sent_audio()))
                assertTrue((first + failed_audio).contentEquals(pcm_bytes(samples)))
            }
        } finally {
            withContext(Dispatchers.Main) { dictation.cancel() }
            file.delete()
            app.preferences.value = previous
        }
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
            MockWebServer().use { server ->
                server.start(InetAddress.getByName("127.0.0.1"), 0)
                server.enqueue(MockResponse().setBody("""{"text":"$MANDARIN_SAMPLE"}"""))
                val text = transcribe_audio(saved_wave(wav), server.speech_settings()) {}
                assertEquals(MANDARIN_SAMPLE, text)
                val request = server.takeRequest()
                assertEquals("/v1/audio/transcriptions", request.path)
                val body = request.body
                val start = body.indexOf("RIFF".encodeUtf8())
                assertTrue(start > 0)
                body.skip(start)
                assertTrue(wav.readBytes().contentEquals(body.readByteArray(wav.length())))
            }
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
    fun missing_services_never_open_the_microphone_or_submit_a_request() = runBlocking {
        val app = context.voxt
        val previous = app.preferences.value
        val delivered = mutableListOf<String>()
        try {
            app.preferences.value = read_preferences(JSONObject())
            val settings = app.preferences.value
            val request = WritingRequest(Feature.TRANSCRIBE, "Project notes")
            val result = compose_text(request, settings)
            assertEquals(request.source, result.text)
            assertEquals(null, result.warning)
            val translation = request.copy(feature = Feature.TRANSLATE)
            assertEquals(R.string.writing_required, compose_text(translation, settings).warning)
            withContext(Dispatchers.Main) {
                val dictation = Dictation(context, {}) { delivered.add(it) }
                dictation.start(replay = File(app.cacheDir, "missing.wav"))
                assertEquals(R.string.recording_model_required, dictation.state.status)
                dictation.start(demo = true)
                assertEquals(R.string.recording_model_required, dictation.state.status)
                dictation.start()
                assertEquals(R.string.recording_model_required, dictation.state.status)
                app.preferences.value = settings.connect(ServiceAccount(name = "Speech", endpoint = "https://example.org", speech = listOf("voice")))
                dictation.start(request = translation, keyboard_mode = { Feature.TRANSLATE })
                assertEquals(R.string.writing_required, dictation.state.status)
                assertEquals(Phase.READY, dictation.state.phase)
                assertTrue(delivered.isEmpty())
            }
        } finally {
            app.preferences.value = previous
        }
    }

    @Test
    fun keyboard_cleanup_can_be_skipped_or_retried_without_reuploading_audio_or_overwriting_text() = runBlocking {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val app = context.voxt
            val previous = app.preferences.value
            val delivered = mutableListOf<String>()
            val states = MutableStateFlow(VoiceState())
            val dictation = Dictation(context, { states.value = it }) { delivered.add(it) }
            val raw = "Meet me at the library tomorrow"
            val polished = "$raw."
            try {
                val writer = ServiceAccount(name = "Writing", endpoint = "http://127.0.0.1:${server.port}/v1", language = listOf("writer"))
                app.preferences.value = server.speech_settings().connect(writer)
                for (skip in listOf(true, false)) {
                    server.enqueue(MockResponse().setBody("""{"text":"$raw"}"""))
                    server.enqueue(if (skip) MockResponse().setSocketPolicy(SocketPolicy.NO_RESPONSE) else MockResponse().setResponseCode(503))
                    withContext(Dispatchers.Main) { dictation.start(demo = true, keyboard_mode = { Feature.TRANSCRIBE }) }
                    assertEquals("/v1/audio/transcriptions", server.takeRequest(5, TimeUnit.SECONDS)?.path)
                    assertEquals("/v1/chat/completions", server.takeRequest(5, TimeUnit.SECONDS)?.path)
                    if (skip) {
                        assertTrue(states.value.can_use_raw)
                        withContext(Dispatchers.Main) { dictation.use_raw_now() }
                    }
                    val state = withTimeout(5000) { states.first { it.phase == Phase.READY } }
                    assertEquals(if (skip) null else RetryStage.CLEANUP, state.retry_stage)
                    assertEquals(if (skip) R.string.demo_done else R.string.service_unavailable, state.status)
                    assertEquals(listOf(raw), delivered)
                }
                server.enqueue(MockResponse().setResponseCode(401))
                withContext(Dispatchers.Main) { dictation.retry_request() }
                val failed = withTimeout(5000) { states.first { it.status == R.string.service_key } }
                assertEquals(raw, failed.transcript)
                assertEquals(listOf(raw), delivered)
                server.enqueue(MockResponse().setBody("""{"choices":[{"message":{"content":"$polished"}}]}"""))
                withContext(Dispatchers.Main) { dictation.retry_request() }
                withTimeout(5000) { states.first { it.status == R.string.demo_done } }
                repeat(2) { assertEquals("/v1/chat/completions", server.takeRequest(5, TimeUnit.SECONDS)?.path) }
                assertEquals(listOf(raw, polished), delivered)
                assertEquals(null, states.value.retry_stage)
                for (discard in listOf(false, true)) {
                    server.enqueue(MockResponse().setBody("""{"text":"$raw"}"""))
                    server.enqueue(MockResponse().setResponseCode(503))
                    withContext(Dispatchers.Main) { dictation.start(demo = true, keyboard_mode = { Feature.TRANSCRIBE }) }
                    withTimeout(5000) { states.first { it.retry_stage == RetryStage.CLEANUP } }
                    withContext(Dispatchers.Main) {
                        if (discard) dictation.cancel()
                        dictation.use_raw_now()
                        dictation.use_raw_now()
                    }
                    withTimeout(5000) { states.first { it.retry_stage == null } }
                    assertEquals(listOf(raw, polished, raw), delivered)
                }
                assertEquals(10, server.requestCount)
            } finally {
                withContext(Dispatchers.Main) { dictation.cancel() }
                app.preferences.value = previous
            }
        }
    }

    @Test
    fun cancelling_then_restarting_delivers_only_the_new_result() = runBlocking {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            server.enqueue(MockResponse().setSocketPolicy(SocketPolicy.NO_RESPONSE))
            server.enqueue(MockResponse().setBody("""{"text":"$MANDARIN_SAMPLE"}"""))
            val complete = CompletableDeferred<Int>()
            val delivered = mutableListOf<String>()
            val app = context.voxt
            val previous = app.preferences.value
            val dictation = Dictation(context, { state ->
                if (state.phase == Phase.READY && state.status != R.string.ready) complete.complete(state.status)
            }) { text -> delivered.add(text.filter { it.isLetterOrDigit() }) }
            try {
                app.preferences.value = server.speech_settings()
                withContext(Dispatchers.Main) { dictation.start(demo = true) }
                assertEquals("/v1/audio/transcriptions", server.takeRequest(5, TimeUnit.SECONDS)?.path)
                withContext(Dispatchers.Main) {
                    dictation.cancel()
                    dictation.start(demo = true)
                }
                assertEquals(R.string.demo_done, withTimeout(10_000) { complete.await() })
                assertEquals(listOf(MANDARIN_SAMPLE), delivered)
            } finally {
                withContext(Dispatchers.Main) { dictation.cancel() }
                app.preferences.value = previous
            }
        }
    }
}
