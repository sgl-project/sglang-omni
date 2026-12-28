package org.sglang.voxt

import android.speech.SpeechRecognizer
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.util.zip.ZipInputStream

class LibraryTest {
    @get:Rule val temporary = TemporaryFolder()

    @Test
    fun lite_without_models_opens_in_system_dictation_and_never_overwrites_an_installed_choice() {
        for (saved in listOf(JSONObject(), Preferences(use_model_mirror = true).encode())) {
            val fresh = read_preferences(saved).for_installed_models(false)
            assertTrue(fresh.onboarded)
            assertFalse(fresh.cleanup)
            assertEquals(saved.optBoolean("use_model_mirror"), fresh.use_model_mirror)
            for (keyboard in listOf(false, true)) {
                val session = fresh.for_session(Feature.TRANSCRIBE, keyboard)
                assertEquals(SpeechModel.SYSTEM, session.speech_model)
                assertFalse(session.speech_model.local)
            }
            assertEquals(fresh, read_preferences(fresh.encode()).for_installed_models(true))
        }
        val existing = Preferences(onboarded = true, speech_model = SpeechModel.LARGE, recording_model = SpeechModel.SMALL, save_audio = true)
        assertEquals(existing, read_preferences(existing.encode()).for_installed_models(true))
        assertEquals(Preferences(), read_preferences(JSONObject()).for_installed_models(true))
        val account = ServiceAccount(name = "Service", endpoint = "https://example.org/v1", speech = listOf("voice"), language = listOf("writer"))
        val configured = Preferences(onboarded = true, accounts = listOf(account))
            .select_service(Download.SPEECH, OnlineModel(account.id, "voice"))
            .select_service(Download.LANGUAGE, OnlineModel(account.id, "writer"))
        assertEquals(configured, read_preferences(configured.encode()).for_installed_models(false))
    }

    @Test
    fun system_speech_distinguishes_missing_network_from_a_language_the_provider_does_not_support() {
        assertEquals(R.string.system_network, system_speech_error(SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE, connected = false))
        assertEquals(R.string.system_language, system_speech_error(SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE, connected = true))
        assertEquals(R.string.system_language, system_speech_error(SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED, connected = false))
        assertEquals(R.string.no_speech, system_speech_error(SpeechRecognizer.ERROR_NO_MATCH, connected = true))
        assertEquals(R.string.need_permission, system_speech_error(SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS, connected = true))
    }

    @Test
    fun existing_users_see_only_unused_features_once_while_new_users_finish_setup_without_another_prompt() {
        val upgraded = read_preferences(JSONObject().put("onboarded", true).put("background_recording", true))
        assertTrue(upgraded.show_features)
        assertFalse(read_preferences(JSONObject()).show_features)
        val combined = Entry(feature = Feature.SUMMARY, original = "A\nB", text = "Notes", summary = SummaryDetails(sources = listOf("A", "B")))
        assertEquals(listOf(Highlight.SAVE), pending_features(upgraded, listOf(combined)))
        val dismissed = upgraded.copy(show_features = false)
        assertEquals(dismissed, read_preferences(dismissed.encode()))
        assertEquals(dismissed, read_preferences(upgraded.encode(include_provider = false), dismissed))
    }

    @Test
    fun disabling_an_account_model_removes_only_its_own_choices_and_recent_entries() {
        val home = ServiceAccount(name = "Home", endpoint = "https://example.org/v1", speech = listOf("asr"), language = listOf("atlas", "scribe"))
        val work = home.copy(id = "work", name = "Work", endpoint = "https://example.com/v1")
        val personal = OnlineModel(home.id, "atlas")
        val office = OnlineModel(work.id, "atlas")
        val options = Preferences(accounts = listOf(home, work), summary_model = LanguageModel.SERVICE, summary_choice = office)
            .select_service(Download.SPEECH, OnlineModel(home.id, "asr"))
            .select_service(Download.LANGUAGE, office).select_service(Download.LANGUAGE, personal).select_service(Download.LANGUAGE, office)
        val restored = read_preferences(options.encode())
        assertEquals(listOf(office, personal), restored.recent_language)
        assertEquals(listOf(OnlineModel(home.id, "asr")), restored.recent_speech)
        val hidden = work.copy(disabled_models = setOf("atlas"))
        val updated = read_preferences(restored.with_accounts(listOf(home, hidden)).encode())
        assertEquals(listOf("scribe"), updated.accounts.last().models(Download.LANGUAGE))
        assertEquals(listOf(personal), updated.recent_language)
        assertEquals(LanguageModel.SMALL, updated.language_model)
        assertEquals(LanguageModel.SMALL, updated.summary_model)
        assertEquals(SpeechModel.SERVICE, updated.speech_model)
        assertThrows(IllegalArgumentException::class.java) { updated.select_service(Download.LANGUAGE, office) }
        val enabled = read_preferences(updated.select_service(Download.LANGUAGE, office, enable = true).encode())
        assertEquals(listOf(office, personal), enabled.recent_language)
        assertEquals("https://example.com/v1/chat/completions", enabled.service(Download.LANGUAGE).endpoint)
        assertEquals("https://example.org/v1/audio/transcriptions", enabled.service(Download.SPEECH).endpoint)
        assertEquals(LanguageModel.SMALL, enabled.summary_model)
        assertThrows(IllegalArgumentException::class.java) { enabled.select_service(Download.SPEECH, office, enable = true) }
        assertTrue(updated.with_accounts(listOf(work)).recent_language.isEmpty())
        assertTrue(updated.with_accounts(listOf(work)).recent_speech.isEmpty())
        assertFalse(updated.encode(include_provider = false).toString().contains("atlas"))
        assertFalse(updated.encode(include_provider = false).toString().contains(home.id))
    }

    @Test
    fun an_import_cannot_enable_diagnostics_or_turn_off_live_preview() {
        val enabled = Preferences(developer = true, diagnostics = true, live_preview = false, show_timings = true)
        assertEquals(enabled, read_preferences(enabled.encode()))
        assertEquals(Preferences(), read_preferences(enabled.encode(), Preferences()))
        assertFalse(read_preferences(enabled.encode().put("developer", false)).diagnostics)
        val diagnostics = Diagnostics()
        repeat(52) { diagnostics.record(Feature.TRANSLATE, ProcessingOutcome.COMPLETED, it.toLong(), 7) }
        assertEquals(50, diagnostics.rows.value.size)
        assertTrue(diagnostics.rows.value.first().message.contains("51ms"))
        diagnostics.clear()
        assertTrue(diagnostics.rows.value.isEmpty())
    }

    @Test
    fun diagnostic_bundle_contains_only_the_selected_events_and_no_user_content() {
        val now = Instant.parse("2026-03-09T04:03:00Z")
        val zone = ZoneId.of("America/New_York")
        val latest = DiagnosticEvent(Feature.TRANSCRIBE, ProcessingOutcome.COMPLETED, 765, 18, now)
        val boundary = latest.copy(recorded = now.minusSeconds(300), outcome = ProcessingOutcome.CANCELLED)
        val older = latest.copy(recorded = boundary.recorded.minusMillis(1), outcome = ProcessingOutcome.FAILED)
        val rows = listOf(latest, boundary, older)
        val selected = LogRange.FIVE_MINUTES.select(rows, now, zone)
        assertEquals(listOf(latest, boundary), selected)
        assertEquals(listOf(latest), LogRange.TODAY.select(rows, now, zone))
        assertEquals(rows, LogRange.ALL.select(rows, now, zone))
        val output = ByteArrayOutputStream()
        val report = DiagnosticReport(selected)
        report.write(output)
        ZipInputStream(output.toByteArray().inputStream()).use { archive ->
            assertEquals("log.txt", archive.nextEntry.name)
            assertEquals(report.text, String(archive.readBytes()))
            assertTrue(report.text.contains("TRANSCRIBE COMPLETED 765ms chars=18"))
            assertFalse(report.text.contains("FAILED"))
            assertEquals("events.json", archive.nextEntry.name)
            val events = JSONArray(String(archive.readBytes()))
            assertEquals(2, events.length())
            assertEquals("CANCELLED", events.getJSONObject(1).getString("outcome"))
            assertEquals(setOf("feature", "outcome", "elapsed_ms", "characters"), events.getJSONObject(0).keys().asSequence().toSet())
            assertEquals(null, archive.nextEntry)
        }
    }

    @Test
    fun recording_sample_never_includes_unselected_content_or_context_from_a_different_field() {
        val recording = Entry(feature = Feature.TRANSCRIBE, original = "raw words", text = "final words", spoken_input = true,
            duration_seconds = 6, elapsed_ms = 340, audio = "recording.wav", model = "private server", notes = "private notes",
            instruction = "private instruction", title = "private title", receipts = mapOf("account" to "private destination"))
        val wave = wave_header(2) + byteArrayOf(1, 2)
        fun unpack(entry: Entry, text: Boolean, audio: Boolean): JSONObject {
            val output = ByteArrayOutputStream()
            RecordingSample(entry, text, audio).write(output) { name ->
                assertTrue(audio)
                assertEquals(recording.audio, name)
                wave.inputStream()
            }
            ZipInputStream(output.toByteArray().inputStream()).use { archive ->
                assertEquals("report.txt", archive.nextEntry.name)
                val report = String(archive.readBytes())
                assertTrue(report.contains(entry.status.name) && report.contains("340ms"))
                assertFalse(report.contains("private") || report.contains("words") || report.contains(recording.id))
                assertEquals("eval_samples.json", archive.nextEntry.name)
                val contents = String(archive.readBytes())
                assertFalse(contents.contains("private") || contents.contains(entry.id) || contents.contains("recording.wav"))
                val samples = JSONObject(contents).getJSONArray("samples")
                assertEquals(1, samples.length())
                val sample = samples.getJSONObject(0)
                assertEquals(entry.status.name, sample.getString("status"))
                assertEquals(6, sample.getInt("durationSeconds"))
                if (audio) {
                    assertEquals("audio/raw.wav", sample.getString("audioFile"))
                    assertEquals("audio/raw.wav", archive.nextEntry.name)
                    assertArrayEquals(wave, archive.readBytes())
                } else assertFalse(sample.has("audioFile"))
                assertEquals(null, archive.nextEntry)
                return sample
            }
        }
        val anonymous = unpack(recording, text = false, audio = false)
        assertFalse(anonymous.has("rawASR") || anonymous.has("cleanedOutput"))
        val words = unpack(recording.copy(audio = ""), text = true, audio = false)
        assertEquals(recording.original, words.getString("rawASR"))
        assertEquals(recording.text, words.getString("cleanedOutput"))
        val retry = unpack(recording.copy(status = TakeStatus.FAILED), text = false, audio = true)
        assertFalse(retry.has("rawASR") || retry.has("cleanedOutput"))
        val rewrite = unpack(recording.copy(feature = Feature.REWRITE, original = "private selected text"), text = true, audio = true)
        assertFalse(rewrite.has("rawASR"))
        assertEquals(recording.text, rewrite.getString("cleanedOutput"))
        assertThrows(IllegalArgumentException::class.java) { RecordingSample(recording.copy(audio = ""), false, true) }
        assertThrows(IllegalArgumentException::class.java) { RecordingSample(recording.copy(status = TakeStatus.CANCELLED), true, false) }
        assertThrows(IllegalArgumentException::class.java) { RecordingSample(recording.copy(feature = Feature.SUMMARY), true, false) }
    }

    @Test
    fun an_old_connection_cannot_start_sending_summaries_after_an_update_or_import() {
        val note = Connector(name = "Meeting notes", endpoint = "https://example.org/mcp", action = NoteAction("save_note", "text"))
        val saved = Preferences(connectors = listOf(note)).encode()
        saved.getJSONArray("connectors").getJSONObject(0).put("auto_save", "SUMMARY")
        val restored = read_preferences(saved)
        assertEquals("SUMMARY", restored.encode().getJSONArray("connectors").getJSONObject(0).optString("auto_save"))
        val shared = restored.encode(include_provider = false)
        assertFalse(shared.has("connectors"))
        val local = Preferences(connectors = listOf(note))
        assertEquals(local, read_preferences(shared.put("connectors", saved.getJSONArray("connectors")), local))
        saved.getJSONArray("connectors").getJSONObject(0).remove("auto_save")
        assertFalse(read_preferences(saved).encode().getJSONArray("connectors").getJSONObject(0).has("auto_save"))
    }

    @Test
    fun a_draft_keeps_its_title_when_exported_without_exposing_it_in_raw_only_exports() {
        val entry = Entry(feature = Feature.REWRITE, original = "", text = "Please join us on Friday.", title = "Team meeting", instruction = "Draft a notice")
        for (format in listOf(Export.TEXT, Export.MARKDOWN, Export.JSON, Export.CSV)) {
            val rendered = export_history(listOf(entry), format)
            assertTrue(rendered, entry.title in rendered && entry.text in rendered)
            assertFalse(entry.title in export_history(listOf(entry), format, cleaned = false, raw = true))
        }
        assertEquals(entry.title, JSONArray(export_history(listOf(entry), Export.JSON)).getJSONObject(0).getString("title"))
    }

    @Test
    fun questions_include_only_completed_selected_text_in_time_order_without_repeating_linked_recordings() {
        val first = Entry(feature = Feature.TRANSCRIBE, created = 1000, original = "raw draft", text = "corrected date", notes = "Friday")
        val covered = first.copy(id = "source", created = 2000, text = "sensitive original")
        val summary = Entry(feature = Feature.SUMMARY, created = 3000, original = covered.text, text = "public summary",
            summary = SummaryDetails(sources = listOf(covered.id)))
        val failed = first.copy(id = "failed", status = TakeStatus.FAILED, text = "unfinished")
        val context = listOf(summary, covered, failed, first, first).question_context(ZoneId.of("UTC"))
        assertTrue(context.indexOf("corrected date") in 0 until context.indexOf("public summary"))
        assertEquals(context.indexOf("corrected date"), context.lastIndexOf("corrected date"))
        assertTrue(context.contains("Friday") && context.contains("1970-01-01"))
        assertFalse(context.contains("sensitive original") || context.contains("unfinished") || context.contains("raw draft"))
        assertTrue(listOf(failed).question_context(ZoneId.of("UTC")).isEmpty())
    }

    @Test
    fun recent_questions_distinguish_local_today_from_elapsed_time_during_the_clock_change() {
        val zone = ZoneId.of("America/Los_Angeles")
        val now = Instant.parse("2026-11-02T07:30:00Z")
        val recent = Entry(feature = Feature.TRANSLATE, created = now.toEpochMilli(), original = "voice", text = "answer", spoken_input = true)
        val starts = mapOf(MemoryWindow.TODAY to "2026-11-01T07:00:00Z", MemoryWindow.HOURS24 to "2026-11-01T07:30:00Z",
            MemoryWindow.DAYS3 to "2026-10-30T07:30:00Z", MemoryWindow.DAYS7 to "2026-10-26T07:30:00Z", MemoryWindow.DAYS30 to "2026-10-03T07:30:00Z")
        for ((window, start) in starts) {
            val first = recent.copy(id = "first", created = Instant.parse(start).toEpochMilli(), feature = Feature.SUMMARY)
            val entries = listOf(first, recent, first.copy(created = first.created - 1), recent.copy(created = recent.created + 1),
                recent.copy(spoken_input = false), recent.copy(text = " "), recent.copy(status = TakeStatus.FAILED))
            assertEquals(window.name, listOf(recent, first), window.recordings(entries, now, zone))
        }
        val day = LocalDate.of(2026, 11, 1)
        val midnight = recent.copy(created = Instant.parse("2026-11-01T07:00:00Z").toEpochMilli())
        val last = recent.copy(id = "last", created = Instant.parse("2026-11-02T07:59:59.999Z").toEpochMilli())
        val entries = listOf(midnight, last, midnight.copy(created = midnight.created - 1), last.copy(created = last.created + 1))
        assertEquals(listOf(last, midnight), MemoryWindow.HOURS24.recordings(entries, now.plusSeconds(86400), zone, day..day))
        assertEquals(listOf(midnight), MemoryWindow.HOURS24.recordings(entries, now, zone, day..day))
    }

    @Test
    fun combining_summaries_uses_each_surviving_recording_once_and_never_a_deleted_transcript() {
        val first = Entry(feature = Feature.TRANSCRIBE, created = 1000, original = "draft", text = "Budget", notes = "Friday", duration_seconds = 6)
        val last = first.copy(id = "second", created = 2000, text = "Tickets", notes = "", duration_seconds = 12)
        val unrelated = first.copy(id = "private", text = "unselected")
        val one = Entry(feature = Feature.SUMMARY, created = 3000, text = "Dates", title = "Agenda", original = "deleted transcript",
            summary = SummaryDetails(sources = listOf(last.id, first.id, "deleted")))
        val two = one.copy(id = "two", created = 4000, text = "Book flights", title = "", summary = SummaryDetails(sources = listOf(last.id)))
        val selected = listOf(two, one)
        val request = selected.summary_request(listOf(last, unrelated, first, two, one))
        assertEquals("Budget\n\nFriday\n\nTickets", request.source)
        assertEquals(listOf(first.id, last.id), request.sources)
        assertEquals(18L, request.recording_seconds)
        val shared = selected.summary_request(listOf(last, unrelated, two, one))
        assertEquals("Agenda\n\nDates\n\nBook flights", shared.source)
        assertEquals(last.text, shared.summary_transcript)
        assertEquals(listOf(last.id), shared.sources)
        assertEquals(12L, shared.recording_seconds)
        val removed = selected.summary_request(listOf(unrelated, two, one))
        assertEquals(shared.source, removed.source)
        assertEquals("", removed.summary_transcript)
        assertTrue(removed.sources.isEmpty())
    }

    @Test
    fun daily_summary_uses_local_midnight_and_orders_completed_recordings_without_including_previous_summaries() {
        val zone = ZoneId.of("America/Los_Angeles")
        val day = LocalDate.of(2026, 11, 1)
        val midnight = day.atStartOfDay(zone).toInstant().toEpochMilli()
        val tomorrow = day.plusDays(1).atStartOfDay(zone).toInstant().toEpochMilli()
        val early = Entry(feature = Feature.TRANSCRIBE, created = midnight, original = "First", text = "First")
        val late = early.copy(id = "last", created = tomorrow - 1, feature = Feature.TRANSLATE, duration_seconds = 4)
        val history = listOf(late, early.copy(created = midnight - 1), early.copy(feature = Feature.SUMMARY),
            early.copy(status = TakeStatus.CANCELLED), early.copy(feature = Feature.REWRITE), early, early.copy(created = tomorrow))
        assertEquals(listOf(early, late), history.recordings_on(day, zone))
    }

    @Test
    fun multilingual_settings_keep_language_codes_across_devices_and_distinguish_speech_from_translation() {
        val original = Preferences(main_language = "uk", other_languages = listOf("fil", "jv", "yue"), target = "zh")
        val restored = read_preferences(original.encode(include_provider = false), Preferences())
        assertEquals(original, restored)
        assertTrue(restored.speech_prompt().contains("Ukrainian"))
        assertTrue(prompt_for(WritingRequest(Feature.TRANSLATE, "hello", target = restored.target), restored).system.contains("Chinese"))
    }

    @Test
    fun export_selection_limits_text_fields_and_includes_only_the_chosen_recordings() {
        val entry = Entry(feature = Feature.TRANSCRIBE, original = "verbatim", text = "corrected", audio = "private.wav", notes = "private note")
        val cancelled = entry.copy(status = TakeStatus.CANCELLED, audio = "cancelled.wav", text = "unfinished")
        for (format in listOf(Export.TEXT, Export.MARKDOWN, Export.JSON, Export.CSV)) {
            val raw = export_history(listOf(entry), format, cleaned = false, raw = true)
            assertTrue(raw.contains("verbatim"))
            assertFalse(raw.contains("corrected") || raw.contains("private note"))
            val clean = export_history(listOf(entry), format, cleaned = true, raw = false)
            assertTrue(clean.contains("corrected") && clean.contains("private note"))
            assertFalse(clean.contains("verbatim"))
        }
        val output = ByteArrayOutputStream()
        HistorySelection(Export.JSON, cleaned = true, raw = false, audio = true).write(listOf(entry, cancelled), output) { it.byteInputStream() }
        ZipInputStream(output.toByteArray().inputStream()).use { archive ->
            assertEquals("Voxt.json", archive.nextEntry.name)
            val text = String(archive.readBytes())
            assertFalse(text.contains("unfinished") || text.contains("verbatim"))
            assertTrue(text.contains("corrected"))
            for (recording in listOf(entry, cancelled)) {
                val name = archive.nextEntry.name
                assertTrue(name.endsWith(".wav") && recording.audio !in name)
                assertEquals(recording.audio, String(archive.readBytes()))
            }
            assertEquals(null, archive.nextEntry)
        }
    }

    @Test
    fun reprocessing_keeps_the_source_of_a_spoken_rewrite_and_the_original_translation_target() {
        val rewrite = Entry(feature = Feature.REWRITE, original = "The draft", instruction = "Shorten", text = "Draft")
        assertEquals(WritingRequest(Feature.REWRITE, "The draft", "New instruction", spoken_input = true), rewrite.writing_request("New instruction"))
        assertEquals(WritingRequest(Feature.REWRITE, "The draft", "Shorten"), rewrite.writing_request())
        val translation = Entry(feature = Feature.TRANSLATE, original = "Thank you", text = "Merci", target = "fr")
        assertEquals(WritingRequest(Feature.TRANSLATE, "Thanks", target = "fr", spoken_input = true), translation.writing_request("Thanks"))
        assertFalse(translation.writing_request().spoken_input)
        assertTrue(translation.copy(spoken_input = true).writing_request().spoken_input)
        assertFalse(Reprocess.AUDIO.accepts(translation))
        assertFalse(Reprocess.TEXT.accepts(translation.copy(status = TakeStatus.CANCELLED)))
        assertFalse(Reprocess.TEXT.accepts(translation.copy(feature = Feature.SUMMARY)))
    }

    @Test
    fun scenario_models_survive_restart_without_changing_the_keyboard_or_export() {
        val preferences = Preferences(recording_model = SpeechModel.LARGE, summary_model = LanguageModel.LARGE)
        val restored = read_preferences(preferences.encode())
        assertEquals(preferences, restored)
        assertEquals(SpeechModel.LARGE, restored.for_session(Feature.TRANSCRIBE).speech_model)
        assertEquals(LanguageModel.LARGE, restored.for_session(Feature.SUMMARY).language_model)
        assertEquals(LanguageModel.SMALL, restored.for_session(Feature.TRANSLATE).language_model)
        assertEquals(SpeechModel.SMALL, restored.for_session(Feature.TRANSCRIBE, keyboard = true).speech_model)
        val exported = preferences.encode(include_provider = false)
        assertFalse(exported.has("recording_model"))
        assertFalse(exported.has("summary_model"))
        assertEquals(preferences, read_preferences(Preferences().encode(include_provider = false), restored))
    }

    @Test
    fun a_rewrite_does_not_send_previous_instructions_to_another_account_on_the_same_service() {
        val personal = ServiceAccount(name = "Personal", endpoint = "https://example.org/v1", language = listOf("write"))
        val work = personal.copy(id = "work", name = "Work")
        val settings = Preferences(accounts = listOf(personal, work), language_model = LanguageModel.SERVICE,
            language_choice = OnlineModel(personal.id, "write"))
        val first = Draft(WritingRequest(Feature.REWRITE, "Please join.")).for_writer(settings)
        val turn = Exchange("Mention the private meeting", "Please join.")
        val second = first.copy(request = first.request.copy(conversation = listOf(turn), instruction = "Make it shorter"))
        assertTrue(prompt_for(second.for_writer(settings).request, settings).local().contains(turn.question))
        for (changed in listOf(settings.copy(language_choice = OnlineModel(work.id, "write")),
            settings.copy(accounts = listOf(personal.copy(endpoint = "https://example.com/v1"))), Preferences())) {
            val prompt = prompt_for(second.for_writer(changed).request, changed).local()
            assertFalse(prompt.contains(turn.question))
            assertTrue(prompt.contains("Please join.") && prompt.contains("Make it shorter"))
        }
    }

    @Test
    fun speaker_names_follow_all_turns_but_do_not_replace_the_original_text_or_an_edit() {
        val turns = listOf(SpeakerTurn(0, 1200, "S01", "Monday."), SpeakerTurn(1400, 2200, "S02", "OK."),
            SpeakerTurn(2400, 3000, "S01", "Thanks."))
        val meeting = Meeting(turns).renamed("S01", "Alice")
        val source = Entry(feature = Feature.TRANSCRIBE, text = "Monday. OK. Thanks.", original = "Monday. OK. Thanks.",
            meeting = read_meeting(meeting.encode()))
        assertEquals("Alice: Monday.\nS02: OK.\nAlice: Thanks.", source.summary_source())
        assertEquals("Edited", source.copy(text = "Edited").summary_source())
        assertEquals(source.original, export_history(listOf(source), Export.TEXT, cleaned = false, raw = true))
        assertThrows(IllegalArgumentException::class.java) { meeting.renamed("S03", "Another") }
        assertThrows(IllegalArgumentException::class.java) { meeting.renamed("S01", "  ") }
        assertTrue(source.should_summarize(Preferences()))
        assertFalse(source.should_summarize(Preferences(auto_summary = false)))
        assertFalse(source.should_summarize(Preferences(language_model = LanguageModel.SERVICE)))
        assertFalse(source.should_summarize(Preferences(summary_model = LanguageModel.SERVICE)))
        assertFalse(source.should_summarize(Preferences(cleanup = false)))
        val solo = source.copy(meeting = Meeting(), duration_seconds = 90, text = "声".repeat(120))
        assertTrue(solo.should_summarize(Preferences()))
        assertFalse(solo.copy(duration_seconds = 89).should_summarize(Preferences()))
        assertFalse(solo.copy(text = "声".repeat(119)).should_summarize(Preferences()))
        assertTrue(solo.copy(text = "下周", notes = "01:02").should_summarize(Preferences()))
        assertFalse(solo.copy(feature = Feature.TRANSLATE).should_summarize(Preferences()))
    }

    @Test
    fun regenerating_a_summary_preserves_versions_and_links_to_the_recording() {
        val first = Entry(feature = Feature.SUMMARY, original = "One\nTwo", text = "A", title = "Briefing", model = "first",
            summary = SummaryDetails(sources = listOf("source1", "source2")))
        val request = WritingRequest(Feature.SUMMARY, first.original, "brief", template = SummaryTemplate.EXECUTIVE)
        val second = first.regenerated("B", "second", 52, request, "Decisions")
        val third = second.regenerated("C", "third", 67, request.copy(template = SummaryTemplate.ACTIONS))
        val restored = read_summary(third.summary.encode())
        assertEquals(listOf(first.version, second.version), restored.other_versions)
        assertEquals(listOf("Briefing", "Decisions"), restored.other_versions.map { it.title })
        assertEquals("", third.title)
        val old = read_summary("""{"sources":[],"template":"DEFAULT","previous":[["A","first","DEFAULT",""]]}""")
        assertEquals(first.version.copy(title = ""), old.other_versions.single())
        assertEquals(1, old.active_index)
        assertEquals(first.summary.sources, restored.sources)
        assertEquals(SummaryTemplate.ACTIONS, restored.template)
        assertEquals(first.id, third.id)
        assertEquals(SummaryDetails(), read_summary(""))
        assertThrows(IllegalArgumentException::class.java) { first.regenerated("wrong", "model", 0, request.copy(source = "other")) }
    }

    @Test
    fun choosing_an_older_summary_changes_copy_and_export_without_reordering_later_versions() {
        val first = Entry(feature = Feature.SUMMARY, original = "Private transcript", text = "First", title = "Agenda",
            model = "local", elapsed_ms = 30, summary = SummaryDetails(sources = listOf("recording")))
        val request = WritingRequest(Feature.SUMMARY, first.original, "Condense", template = SummaryTemplate.EXECUTIVE)
        val second = first.regenerated("Second", "service", 50, request, "Decisions")
        val third = second.regenerated("Third", "local", 45, request.copy(template = SummaryTemplate.ACTIONS), "Tasks")
        val selected = third.select_summary_version(1)
        val reopened = selected.copy(summary = read_summary(selected.summary.encode()))
        assertEquals(second.version, reopened.version)
        assertEquals("Decisions\n\nSecond", reopened.copy_text)
        assertEquals(reopened.copy_text, export_history(listOf(reopened), Export.TEXT))
        val exported = JSONArray(export_history(listOf(reopened), Export.JSON)).getJSONObject(0)
        assertEquals("Decisions", exported.getString("title"))
        assertEquals("Second", exported.getString("text"))
        assertFalse(exported.has("original"))
        assertEquals(third, reopened.select_summary_version(2))
        val fourth = reopened.regenerated("Fourth", "local", 37, request, "Final")
        assertEquals(3, fourth.summary.active_index)
        assertEquals(listOf(first.version, second.version, third.version, fourth.version), (0..3).map { fourth.select_summary_version(it).version })
        assertEquals(first.original, fourth.original)
        assertEquals(first.summary.sources, fourth.summary.sources)
    }

    @Test
    fun export_omits_private_settings_and_import_cannot_enable_a_service_or_history() {
        val account = ServiceAccount(name = "Personal", endpoint = "https://example.com/v1", speech = listOf("speech"),
            language = listOf("language"), encrypted_key = "private")
        val local = Preferences(onboarded = true, save_history = false, cleanup = false,
            accounts = listOf(ServiceAccount(name = "Work", endpoint = "https://example.org/v1", speech = listOf("asr"), encrypted_key = "protected")))
        val source = Preferences(save_audio = true, background_recording = true, reduce_memory = true, local_speakers = true, keyboard_history = true, app_language = "en", target = "fr",
            rewrite_cleanup = false, allow_metered_downloads = true,
            connectors = listOf(Connector(name = "Private notes", endpoint = "https://example.org/mcp", encrypted_key = "private",
                action = NoteAction("create_note", "text", parameters = listOf("folder")), destination = mapOf("folder" to "Work"))),
            speech_model = SpeechModel.SERVICE, language_model = LanguageModel.SERVICE,
            accounts = listOf(account), speech_choice = OnlineModel(account.id, "speech"), language_choice = OnlineModel(account.id, "language"),
            words = listOf(Term("沃克斯", "Voxt")), snippets = listOf(Term("地址", "北京\n上海")))
        assertEquals(source, read_preferences(source.encode()))
        val json = source.encode(include_provider = false)
        assertFalse(json.toString().contains("private"))
        assertFalse(json.has("speech_service"))
        assertFalse(json.has("accounts"))
        assertFalse(json.has("connectors"))
        assertFalse(json.has("save_audio"))
        assertFalse(json.has("background_recording"))
        assertFalse(json.has("allow_metered_downloads"))
        assertFalse(json.has("reduce_memory"))
        assertFalse(json.has("local_speakers"))
        assertFalse(json.has("language_model"))
        val imported = read_preferences(json.put("save_history", true).put("speech_model", "SERVICE")
            .put("background_recording", true).put("allow_metered_downloads", true)
            .put("connectors", source.encode().getJSONArray("connectors"))
            .put("accounts", source.encode().getJSONArray("accounts")).put("speech_choice", source.speech_choice!!.encode())
            .put("speech_service", JSONObject().put("model", "remote").put("endpoint", "https://example.com/audio")), local)
        assertEquals(local.copy(cleanup = true, rewrite_cleanup = false, words = source.words, snippets = source.snippets, target = "fr"), imported)
        assertThrows(IllegalArgumentException::class.java) { read_preferences(json.put("target", "unknown"), local) }
        assertThrows(IllegalArgumentException::class.java) { read_preferences(JSONObject(), local) }
    }

    @Test
    fun existing_service_paths_and_encrypted_keys_survive_migration_and_relaunch() {
        val legacy = JSONObject().put("speech_model", "SERVICE").put("summary_model", "SERVICE")
            .put("speech_service", JSONObject().put("endpoint", "https://example.org/recognize").put("model", "speech").put("encrypted_key", "sealed"))
            .put("language_service", JSONObject().put("endpoint", "https://example.org/write").put("model", "editor"))
        val migrated = read_preferences(legacy)
        val restored = read_preferences(migrated.encode())
        assertEquals(migrated, restored)
        assertEquals(Provider("https://example.org/recognize", "speech", "sealed", "https://example.org/recognize"), restored.service(Download.SPEECH))
        assertEquals("https://example.org/write", restored.for_session(Feature.SUMMARY).service(Download.LANGUAGE).endpoint)
    }

    @Test
    fun separate_accounts_route_identical_model_names_and_disconnect_without_redirecting_data() {
        val home = ServiceAccount(name = "Home", endpoint = "https://example.org/v1/", speech = listOf("asr"), language = listOf("write", "brief"))
        val work = home.copy(id = "work", name = "Work", endpoint = "https://example.com/v1")
        val settings = Preferences(accounts = listOf(home, work), speech_model = SpeechModel.SERVICE, language_model = LanguageModel.SERVICE,
            speech_choice = OnlineModel(home.id, "asr"), language_choice = OnlineModel(home.id, "write"),
            recording_model = SpeechModel.SERVICE, recording_choice = OnlineModel(work.id, "asr"),
            summary_model = LanguageModel.SERVICE, summary_choice = OnlineModel(work.id, "brief"))
        val restored = read_preferences(settings.encode())
        assertEquals("https://example.org/v1/audio/transcriptions", restored.for_session(Feature.TRANSCRIBE, keyboard = true).service(Download.SPEECH).endpoint)
        assertEquals("https://example.com/v1/audio/transcriptions", restored.for_session(Feature.TRANSCRIBE).service(Download.SPEECH).endpoint)
        assertEquals("https://example.org/v1/chat/completions", restored.for_session(Feature.REWRITE).service(Download.LANGUAGE).endpoint)
        assertEquals("brief", restored.for_session(Feature.SUMMARY).service(Download.LANGUAGE).model)
        val disconnected = restored.with_accounts(listOf(home))
        assertEquals(SpeechModel.SMALL, disconnected.for_session(Feature.TRANSCRIBE).speech_model)
        assertEquals(LanguageModel.SMALL, disconnected.for_session(Feature.SUMMARY).language_model)
        assertEquals(LanguageModel.SERVICE, disconnected.for_session(Feature.REWRITE).language_model)
        assertEquals(LanguageModel.SMALL, settings.with_accounts(listOf(home.copy(endpoint = work.endpoint), work)).language_model)
    }

    @Test
    fun text_exports_preserve_quoted_lines_and_never_include_recording_paths() {
        val entry = Entry(feature = Feature.REWRITE, original = "原文", text = "=A1,\"Hello\"\n再见", instruction = "改短一些", audio = "private.wav")
        val json = export_history(listOf(entry), Export.JSON)
        val record = JSONArray(json).getJSONObject(0)
        assertEquals(entry.text, record.getString("text"))
        assertEquals(entry.original, record.getString("original"))
        assertFalse(json.contains(entry.audio))
        assertEquals(entry.text, export_history(listOf(entry), Export.TEXT))
        assertTrue(export_history(listOf(entry), Export.CSV).contains("\"'=A1,\"\"Hello\"\"\n再见\""))
    }

    @Test
    fun interrupted_recording_can_replay_all_written_samples() = runBlocking {
        val file = File(temporary.root, "interrupted.wav")
        val samples = ShortArray(SAMPLE_RATE_HZ / 2) { it.toShort() }
        flowOf(samples, shortArrayOf(42)).save_wave(file).take(1).collect {}
        val replay = saved_wave(file).toList().fold(ShortArray(0)) { previous, block -> previous + block }
        assertArrayEquals(samples, replay)
    }

    @Test
    fun saved_wave_round_trip_includes_short_final_block_and_correct_sampling_rate() = runBlocking {
        val take = File(temporary.root, "sample.wav")
        val first = ShortArray(BLOCK_SAMPLES) { (it * 101).toShort() }
        val final = shortArrayOf(0, -32768, 32767, -1)
        flowOf(first, final).save_wave(take).collect {}
        val bytes = take.readBytes()
        assertEquals("RIFF", String(bytes, 0, 4))
        val header = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(16000, header.getInt(24))
        assertEquals(2 * (first.size + final.size), header.getInt(40))
        val blocks = saved_wave(take).toList()
        assertArrayEquals(first, blocks.first())
        assertArrayEquals(final, blocks.last())
        take.writeBytes(bytes.copyOf(bytes.size - 2))
        assertThrows(IllegalArgumentException::class.java) { runBlocking { saved_wave(take).toList() } }
        Unit
    }
}
