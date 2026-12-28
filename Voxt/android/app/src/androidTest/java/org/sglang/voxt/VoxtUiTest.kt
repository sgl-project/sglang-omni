package org.sglang.voxt

import android.app.Activity
import android.content.Intent
import android.graphics.Rect
import android.os.Build
import androidx.lifecycle.ViewModelProvider
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.By
import androidx.test.uiautomator.Condition
import androidx.test.uiautomator.Direction
import androidx.test.uiautomator.UiDevice
import androidx.test.uiautomator.UiObject2
import androidx.test.uiautomator.Until
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.runBlocking
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.SocketPolicy
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.InetAddress
import java.text.DateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.TimeUnit

private const val UI_TIMEOUT_MILLISECONDS = 10_000L
private const val RECOGNITION_TIMEOUT_MILLISECONDS = 90_000L

class VoxtUiTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val device = UiDevice.getInstance(instrumentation)
    private val app = instrumentation.targetContext.voxt

    private fun control(tag: String, timeout_milliseconds: Long = UI_TIMEOUT_MILLISECONDS): UiObject2 =
        checkNotNull(device.wait(Until.findObject(By.res(tag)), timeout_milliseconds)) { "Missing Android resource ID $tag" }

    private fun enter_text(tag: String, text: String) {
        val field = control(tag)
        field.text = text
        assertTrue("$tag did not accept text", field.wait(Until.textEquals(text), UI_TIMEOUT_MILLISECONDS))
    }

    private fun launch(settings: Preferences, test: (ActivityScenario<VoxtActivity>) -> Unit) {
        // Keep test settings in memory so a stopped run cannot replace a user's saved preferences.
        val previous = app.preferences.value
        val original_step = app.setup_step
        if (!settings.onboarded) app.setup_step = SetupStep.WELCOME
        app.preferences.value = settings
        try {
            ActivityScenario.launch(VoxtActivity::class.java).use(test)
        } finally {
            app.preferences.value = previous
            if (!settings.onboarded) app.setup_step = original_step
        }
    }

    @Test
    fun system_dictation_opens_without_a_model_and_offline_setup_can_be_dismissed() {
        val initial = app.models.initial.progress
        val installed = initial.value
        try {
            initial.value = ModelProgress()
            val settings = read_preferences(JSONObject()).for_installed_models(initial.value.installed)
            launch(settings) { scenario ->
                assertEquals(app.getString(R.string.system_speech), control("voice.pipeline.speech").text)
                assertEquals(app.getString(R.string.raw_transcript), control("voice.pipeline.language").text)
                assertTrue(control("voice.systemNotice").isEnabled)
                assertTrue(control("voice.record").isClickable)
                assertFalse(device.hasObject(By.res("setup.download")))
                control("voice.offline").click()
                assertTrue(control("setup.download").isClickable)
                control("setup.close").click()
                control("voice.pipeline.speech").click()
                assertTrue(control("picker.speech.system").isClickable)
                assertTrue(control("picker.speech.setup").isClickable)
                assertFalse(device.hasObject(By.res("picker.speech.small")))
                control("picker.done").click()
                control("voice.more").click()
                control("voice.feature.translate").click()
                assertTrue(control("voice.writerRequired").isEnabled)
                assertFalse(device.hasObject(By.res("voice.record")))
                control("voice.chooseWriter").click()
                control("picker.language.setup").click()
                assertTrue(control("setup.download").isEnabled)
                control("setup.close").click()
                control("voice.clear").click()
                scenario.recreate()
                assertTrue(control("voice.record").isEnabled)
                assertFalse(app.models.initial.downloading)
            }
        } finally {
            initial.value = installed
        }
    }

    @Test
    fun navigation_menus_and_dialogs_use_the_same_ids_in_both_languages() {
        for (language in listOf("en", "zh-Hans")) {
            val settings = Preferences(app_language = language, save_history = false)
            launch(settings) {
                assertEquals(app.localized().getString(R.string.welcome), control("onboarding.title").text)
                assertTrue(control("onboarding.next").isClickable)
                assertTrue(control("onboarding.demo").isClickable)
                assertTrue(control("onboarding.skip").isClickable)
                control("onboarding.next").click()
                assertTrue(control("onboarding.keyboard").isClickable)
                control("onboarding.skip").click()
                assertTrue(control("onboarding.microphone").isEnabled)
                assertEquals(SetupStep.MICROPHONE, app.setup_step)
                control("onboarding.next").click()
                assertTrue(control("onboarding.models").isEnabled)
                control("onboarding.next").click()
                enter_text("onboarding.tryItField", "Voxt")
                control("onboarding.next").click()
                assertTrue(control("onboarding.shortcuts").isEnabled)
                device.pressBack()
                assertEquals("Voxt", control("onboarding.tryItField").text)
                assertEquals(SetupStep.TRIAL, app.setup_step)
            }
            launch(settings.copy(onboarded = true)) {
                control("tab.history").click()
                assertTrue(control("history.search").isEnabled)
                control("tab.settings").click()
                control("settings.keyboard").click()
                control("keyboard.replayOnboarding").click()
                assertTrue(control("onboarding.keyboard").isClickable)
                device.pressBack()
                device.pressBack()
                assertTrue(control("keyboard.enable").isClickable)
                control("navigation.back").click()
                control("settings.systemShortcuts").click()
                if (Build.VERSION.SDK_INT >= 33) assertTrue(control("shortcuts.addTile").isClickable)
                else assertTrue(control("shortcuts.tileHelp").isEnabled)
                control("navigation.back").click()
                control("settings.writingStyle").click()
                control("writing.transcribe").click()
                assertTrue(control("writing.cleanup").isChecked)
                assertTrue(control("writing.transcribe.prompt").isEnabled)
                device.pressBack()
                control("writing.translate").click()
                assertTrue(control("voice.translate.targetLanguage").isClickable)
                assertTrue(control("writing.translate.cleanup").isChecked)
                control("navigation.back").click()
                control("writing.rewrite").click()
                assertTrue(control("writing.rewrite.cleanup").isChecked)
                assertTrue(control("writing.rewrite.prompt").isEnabled)
                control("navigation.back").click()
                control("navigation.back").click()
                control("settings.dictionary").click()
                control("settings.snippets").click()
                assertTrue(control("dictionary.addSnippet").isClickable)
                device.pressBack()
                control("settings.dictionary").click()
                control("dictionary.addTerm").click()
                assertFalse(control("dictionary.sheet.save").isEnabled)
                control("dialog.cancel").click()
                control("tab.voice").click()
                for (kind in listOf("speech", "language")) {
                    control("voice.pipeline.$kind").click()
                    assertTrue(control("picker.$kind.small").isClickable)
                    if (kind == "language") assertTrue(control("picker.language.off").isClickable)
                    control("picker.done").click()
                }
                control("voice.more").click()
                control("voice.feature.translate").click()
                val translate = control("voice.translate")
                assertFalse(translate.isEnabled)
                enter_text("voice.source", "Hello")
                assertTrue("Translation unavailable after entering text in $language", translate.wait(Until.enabled(true), UI_TIMEOUT_MILLISECONDS))
                control("voice.clear").click()
                control("voice.more").click()
                control("voice.feature.rewrite").click()
                assertTrue(control("voice.instruction").isEnabled)
            }
        }
    }

    @Test
    fun feature_guide_opens_the_chosen_screen_and_reset_can_be_cancelled_at_either_step() {
        val settings = Preferences(onboarded = true, app_language = "en", save_history = false)
        launch(settings) {
            fun show_features() {
                control("tab.settings").click()
                control("settings.systemShortcuts").click()
                control("shortcuts.tileHelp")
                device.findObject(By.scrollable(true))?.scroll(Direction.DOWN, 1f)
                control("settings.systemShortcuts.featureHighlights").click()
                assertTrue(control("featureOnboarding.title").isEnabled)
            }
            show_features()
            control("featureOnboarding.row.systemVoiceAccess").click()
            assertTrue(control("shortcuts.transcribe").isClickable)
            show_features()
            control("featureOnboarding.row.connectorsAutoSave").click()
            assertTrue(control("connectors.search").isEnabled)
            show_features()
            control("featureOnboarding.row.multiRecordingSummaries").click()
            assertTrue(control("history.search").isEnabled)
            show_features()
            control("featureOnboarding.done").click()
            assertTrue(device.wait(Until.gone(By.res("featureOnboarding.title")), UI_TIMEOUT_MILLISECONDS))
            control("tab.settings").click()
            control("settings.search")
            device.findObject(By.scrollable(true))?.scroll(Direction.DOWN, 1f)
            control("settings.syncBackup").click()
            val previous = app.history.entries.value
            control("settings.resetAllData").click()
            control("dialog.cancel").click()
            control("settings.resetAllData").click()
            control("dialog.confirm").click()
            assertTrue(device.wait(Until.hasObject(By.text(app.localized().getString(R.string.reset_final))), UI_TIMEOUT_MILLISECONDS))
            control("dialog.cancel").click()
            assertTrue(device.wait(Until.gone(By.res("dialog.cancel")), UI_TIMEOUT_MILLISECONDS))
            assertEquals(previous, app.history.entries.value)
            assertEquals(settings, app.preferences.value)
        }
    }

    @Test
    fun clearing_history_requires_two_confirmations_even_with_a_filter_and_no_rows_selected() {
        runBlocking { app.history.refresh() }
        val previous = app.history.entries.value
        val source = Entry(feature = Feature.TRANSCRIBE, original = "draft", text = "Meeting")
        val translation = Entry(feature = Feature.TRANSLATE, original = "Hello", text = "Bonjour")
        val summary = Entry(feature = Feature.SUMMARY, original = source.text, text = "Minutes", summary = SummaryDetails(listOf(source.id)))
        val entries = listOf(source, translation, summary)
        val language = if (Locale.getDefault().language == "zh") "en" else "zh-Hans"
        try {
            launch(Preferences(onboarded = true, app_language = language, save_history = false)) {
                app.history.entries.value = entries
                control("tab.history").click()
                control("history.filter.transcribe").click()
                val local_time = DateFormat.getTimeInstance(DateFormat.SHORT, Locale.forLanguageTag(language)).format(Date(source.created))
                assertTrue(device.wait(Until.hasObject(By.textContains(local_time)), UI_TIMEOUT_MILLISECONDS))
                control("history.select").click()
                assertFalse(control("history.batch.delete").isEnabled)
                assertFalse(device.hasObject(By.res("tab.voice")))
                control("history.batch.more").click()
                control("history.batch.clearAll").click()
                assertTrue(device.wait(Until.hasObject(By.text(app.localized().getString(R.string.clear_history_review, entries.size))), UI_TIMEOUT_MILLISECONDS))
                control("dialog.cancel").click()
                control("history.selectAll").click()
                assertTrue(control("history.batch.copy").isEnabled)
                control("history.batch.delete").click()
                assertTrue(device.wait(Until.hasObject(By.text(app.localized().getString(R.string.delete_confirm, 1))), UI_TIMEOUT_MILLISECONDS))
                control("dialog.cancel").click()
                control("history.batch.more").click()
                control("history.batch.clearAll").click()
                control("dialog.confirm").click()
                assertTrue(device.wait(Until.hasObject(By.text(app.localized().getString(R.string.clear_history_final, entries.size))), UI_TIMEOUT_MILLISECONDS))
                control("dialog.cancel").click()
                control("history.selection.done").click()
                assertTrue(control("tab.voice").isEnabled)
                assertEquals(entries, app.history.entries.value)
            }
        } finally {
            runBlocking { app.history.refresh() }
        }
        assertEquals(previous, app.history.entries.value)
    }

    @Test
    fun record_controls_are_localized_for_each_interface_language() {
        val languages = mapOf("en" to "Start recording", "zh-Hans" to "开始录音", "zh-Hant" to "開始錄音", "fr" to "Démarrer l’enregistrement",
            "ja" to "録音を開始", "ko" to "녹음 시작", "de" to "Aufnahme starten", "es" to "Iniciar grabación", "ru" to "Начать запись", "hi" to "रिकॉर्डिंग शुरू करें")
        for ((language, record) in languages) {
            launch(Preferences(onboarded = true, app_language = language, save_history = false)) {
                val button = control("voice.record")
                assertTrue("Wrong record label for $language", button.hasObject(By.text(record)))
                assertTrue(control("tab.history").isClickable)
            }
        }
    }

    @Test
    fun long_live_captions_can_be_reviewed_and_return_to_the_latest_timed_turn() {
        launch(Preferences(onboarded = true, app_language = "en", save_history = false, local_speakers = true)) { scenario ->
            val turns = List(10) { index ->
                val start_ms = 56_000L + index * 2_000L
                SpeakerTurn(start_ms, start_ms + 2_000, if (index % 2 == 0) "S01" else "S02", "Remark $index")
            }
            scenario.onActivity { activity ->
                ViewModelProvider(activity)[Workspace::class.java].voice = VoiceState(Phase.LISTENING, R.string.listening,
                    elapsed_seconds = 76, speaker_preview = Meeting(turns))
            }
            val preview = control("voice.partial")
            assertTrue(preview.text, "00:56" in preview.text && "01:14" in preview.text && "Remark 9" in preview.text)
            assertFalse(device.hasObject(By.res("voice.live.jump")))
            preview.swipe(Direction.DOWN, 0.7f)
            assertTrue(control("voice.live.jump").isClickable)
            scenario.onActivity { activity ->
                val workspace = ViewModelProvider(activity)[Workspace::class.java]
                val updated = turns.drop(1) + SpeakerTurn(76_000, 78_000, "S01", "Next question")
                workspace.voice = workspace.voice.copy(elapsed_seconds = 78, speaker_preview = Meeting(updated))
            }
            assertTrue(control("voice.partial").wait(Until.textContains("Next question"), UI_TIMEOUT_MILLISECONDS))
            control("voice.live.jump").click()
            assertTrue(device.wait(Until.gone(By.res("voice.live.jump")), UI_TIMEOUT_MILLISECONDS))
            assertTrue(control("voice.partial").text.contains("01:16"))
            scenario.onActivity { activity ->
                ViewModelProvider(activity)[Workspace::class.java].voice = VoiceState(Phase.FINISHING, R.string.finishing, "Final transcript")
            }
            assertTrue(device.wait(Until.gone(By.res("voice.live.speakerCount")), UI_TIMEOUT_MILLISECONDS))
            assertEquals("Final transcript", control("voice.partial").text)
        }
    }

    @Test
    fun language_settings_and_model_search_keep_each_providers_choices_separate() {
        val personal = ServiceAccount(name = "Personal", endpoint = "https://one.example/v1", language = listOf("atlas", "scribe"))
        val work = ServiceAccount(name = "Work", endpoint = "https://two.example/v1", language = listOf("atlas"))
        val options = Preferences(onboarded = true, app_language = "en", accounts = listOf(personal, work))
        launch(options) {
            control("voice.pipeline.language").click()
            enter_text("picker.language.search", "missing")
            assertTrue(control("picker.language.empty").isEnabled)
            enter_text("picker.language.search", "work")
            val service = "picker.language.service"
            assertTrue(control("$service.${work.id}.atlas").isClickable)
            assertFalse(device.hasObject(By.res("$service.${personal.id}.atlas")))
            assertFalse(device.hasObject(By.res("picker.language.small")))
            enter_text("picker.language.search", "ATLAS")
            assertTrue(control("$service.${personal.id}.atlas").isClickable)
            assertFalse(device.hasObject(By.res("$service.${personal.id}.scribe")))
            control("$service.${work.id}.atlas").click()
            control("dialog.cancel").click()
            assertEquals(options, app.preferences.value)
            control("picker.done").click()
            control("tab.settings").click()
            control("settings.languages").click()
            assertTrue(control("language.app.zh-Hant").isClickable)
            assertTrue(control("language.app.ja").isClickable)
        }
    }

    @Test
    fun searching_all_accounts_temporarily_expands_hidden_models_without_changing_the_selection() {
        val accounts = List(4) { index ->
            ServiceAccount(name = "Provider $index", endpoint = "https://example.org/$index", language = listOf("atlas", "scribe"))
        }
        val active = accounts.first().id
        val other = accounts[1].id
        val settings = Preferences(onboarded = true, app_language = "en", accounts = accounts,
            language_model = LanguageModel.SERVICE, language_choice = OnlineModel(active, "atlas"))
        launch(settings) {
            control("voice.pipeline.language").click()
            val service = "picker.language.service"
            val group = "$service.group"
            val list = control("picker.language.list")
            list.scrollUntil(Direction.DOWN, Until.hasObject(By.res("$group.$other")))
            assertTrue(control("$service.$active.atlas").isClickable)
            assertFalse(device.hasObject(By.res("$service.$other.atlas")))
            control("$group.$active").click()
            control("$group.$other").click()
            assertTrue(control("$service.$other.atlas").isClickable)
            list.scrollUntil(Direction.UP, Until.hasObject(By.res("picker.language.search")))
            enter_text("picker.language.search", "atlas")
            for (account in accounts) assertTrue(control("$service.${account.id}.atlas").isClickable)
            assertFalse(device.hasObject(By.res("$service.$active.scribe")))
            enter_text("picker.language.search", "")
            list.scrollUntil(Direction.DOWN, Until.hasObject(By.res("$service.$other.scribe")))
            assertTrue(control("$service.$other.scribe").isClickable)
            assertFalse(device.hasObject(By.res("$service.$active.atlas")))
            assertEquals(settings, app.preferences.value)
        }
    }

    @Test
    fun disabled_models_stay_out_of_recent_choices_and_can_be_managed_per_account() {
        val personal = ServiceAccount(name = "Personal", endpoint = "https://one.example/v1", language = listOf("atlas"))
        val work = ServiceAccount(name = "Work", endpoint = "https://two.example/v1", language = listOf("atlas", "scribe"), disabled_models = setOf("atlas"))
        val options = Preferences(onboarded = true, app_language = "en", accounts = listOf(personal, work))
            .select_service(Download.LANGUAGE, OnlineModel(personal.id, "atlas"))
        launch(options) {
            control("voice.pipeline.language").click()
            assertTrue(control("picker.language.recent.${personal.id}.atlas").isClickable)
            assertFalse(device.hasObject(By.res("picker.language.recent.${work.id}.atlas")))
            enter_text("picker.language.search", "atlas")
            assertTrue(control("picker.language.service.${personal.id}.atlas").isClickable)
            assertFalse(device.hasObject(By.res("picker.language.service.${work.id}.atlas")))
            control("picker.language.disabled.${work.id}.atlas").click()
            control("dialog.cancel").click()
            control("picker.done").click()
            control("tab.settings").click()
            control("settings.providers").click()
            control("providers.configured.${work.id}").click()
            control("provider.models").click()
            assertFalse(control("provider.model.atlas").isChecked)
            assertTrue(control("provider.model.scribe").isChecked)
            control("provider.model.atlas").click()
            assertTrue(control("provider.model.atlas").isChecked)
            control("provider.model.scribe").click()
            control("provider.models.enabled").click()
            assertFalse(device.hasObject(By.res("provider.model.scribe")))
            control("provider.models.done").click()
            control("dialog.cancel").click()
            assertEquals(options, app.preferences.value)
        }
    }

    @Test
    fun rewrite_keeps_the_current_thread_and_a_new_conversation_starts_empty() {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val account = ServiceAccount(name = "Writer", endpoint = "http://127.0.0.1:${server.port}", language = listOf("writer"))
            val settings = Preferences(onboarded = true, app_language = "en", save_history = false, accounts = listOf(account),
                language_model = LanguageModel.SERVICE, language_choice = OnlineModel(account.id, "writer"))
            launch(settings) {
                fun submit(instruction: String, answer: String, title: String = ""): String {
                    val reply = if (title.isEmpty()) answer else JSONObject().put("title", title).put("content", answer).toString()
                    server.enqueue(MockResponse().setBody("""{"choices":[{"message":{"content":${JSONObject.quote(reply)}}}]}"""))
                    enter_text("voice.instruction", instruction)
                    control("voice.rewrite").click()
                    assertEquals(answer, control("voice.result").text)
                    return checkNotNull(server.takeRequest(5, TimeUnit.SECONDS)).body.readUtf8()
                }
                control("voice.more").click()
                control("voice.feature.rewrite").click()
                enter_text("voice.source", "Meeting at four")
                submit("Make it polite", "Please join at four.")
                control("voice.result.refine").click()
                assertEquals("Please join at four.", control("voice.source").text)
                val second = submit("Make it shorter", "Four, please.")
                assertTrue(second, "Make it polite" in second && "Please join at four." in second && "Make it shorter" in second)
                assertTrue(control("voice.rewrite.turn.1").text.contains("Make it shorter"))
                control("voice.rewrite.new").click()
                val fresh = submit("Write a greeting", "Hello", "Greeting")
                assertFalse(fresh, "polite" in fresh || "four" in fresh || "shorter" in fresh)
                assertEquals("Greeting", control("voice.result.title").text)
                control("voice.result.refine").click()
                assertEquals("Hello", control("voice.source").text)
                assertEquals(3, server.requestCount)
            }
        }
    }

    @Test
    fun cancelling_a_streamed_summary_discards_the_draft_and_retry_uses_the_same_recording() {
        runBlocking { app.history.refresh() }
        val previous = app.history.entries.value
        val source = Entry(feature = Feature.TRANSCRIBE, original = "Friday meeting", text = "Alice will present on Friday.")
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val account = ServiceAccount(name = "Lab", endpoint = "http://127.0.0.1:${server.port}", language = listOf("writer"))
            val settings = Preferences(onboarded = true, app_language = "en", save_history = false, accounts = listOf(account),
                summary_model = LanguageModel.SERVICE, summary_choice = OnlineModel(account.id, "writer"))
            val draft = "data: {\"choices\":[{\"delta\":{\"content\":\"Alice presents\"}}]}\n\n"
            val end = "data: {\"choices\":[{\"delta\":{\"content\":\" on Friday.\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
            server.enqueue(MockResponse().setHeader("Content-Type", "text/event-stream").setBody(draft)
                .setHeader("Content-Length", draft.length + end.length))
            server.enqueue(MockResponse().setHeader("Content-Type", "text/event-stream").setBody(draft + end))
            try {
                launch(settings) {
                    app.history.entries.value = listOf(source)
                    control("tab.history").click()
                    control("history.row.${source.id}").click()
                    control("history.detail.generateSummary").click()
                    assertEquals("Alice presents", control("meeting.draft").text)
                    assertFalse(device.hasObject(By.res("meeting.send")))
                    control("voice.cancel").click()
                    control("meeting.retry").click()
                    assertEquals("Alice presents on Friday.", control("voice.result").text)
                    assertFalse(device.hasObject(By.res("meeting.draft")))
                    assertEquals(2, server.requestCount)
                    repeat(2) {
                        val payload = JSONObject(server.takeRequest().body.readUtf8())
                        assertTrue(payload.getBoolean("stream"))
                        assertEquals(source.text, payload.getJSONArray("messages").getJSONObject(1).getString("content"))
                    }
                }
            } finally {
                runBlocking { app.history.refresh() }
            }
            assertEquals(previous, app.history.entries.value)
        }
    }

    @Test
    fun meeting_notes_reject_a_schema_and_keep_each_versions_title_out_of_the_transcript() {
        runBlocking { app.history.refresh() }
        val previous = app.history.entries.value
        val source = Entry(feature = Feature.TRANSCRIBE, original = "Friday meeting", text = "Alice will present on Friday.")
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val account = ServiceAccount(name = "Lab", endpoint = "http://127.0.0.1:${server.port}", language = listOf("writer"))
            val settings = Preferences(onboarded = true, app_language = "en", save_history = false, accounts = listOf(account),
                summary_model = LanguageModel.SERVICE, summary_choice = OnlineModel(account.id, "writer"))
            for (reply in listOf(
                """{"type":"object","properties":{"transcript_summary":{"type":"object"}}}""",
                """{"transcript_summary":{"title":"Briefing","summary":"Alice presents.","takeaways":["Friday"]},"todo_list":["Present"]}""",
                """{"title":"Schedule","content":"Friday presentation."}""",
            )) server.enqueue(MockResponse().setBody("""{"choices":[{"message":{"content":${JSONObject.quote(reply)}}}]}"""))
            try {
                launch(settings) {
                    app.history.entries.value = listOf(source)
                    control("tab.history").click()
                    control("history.row.${source.id}").click()
                    control("history.detail.generateSummary").click()
                    val retry = control("meeting.retry")
                    assertFalse(device.hasObject(By.res("meeting.send")))
                    assertFalse(device.hasObject(By.textContains("properties")))
                    retry.click()
                    assertEquals("Briefing", control("voice.result.title").text)
                    val first = "Alice presents.\n\n• Friday\n\n☐ Present"
                    assertEquals(first, control("voice.result").text)
                    control("meeting.regenerate").click()
                    control("meeting.regenerate.confirm").click()
                    control("meeting.version.v2")
                    assertEquals("Schedule", control("voice.result.title").text)
                    assertEquals("Friday presentation.", control("voice.result").text)
                    control("meeting.version.v1").click()
                    assertEquals("Briefing", control("voice.result.title").text)
                    assertEquals(first, control("voice.result").text)
                    control("tab.history").click()
                    control("history.search")
                    control("tab.voice").click()
                    assertEquals("Briefing", control("voice.result.title").text)
                    assertEquals(first, control("voice.result").text)
                    control("meeting.send").click()
                    assertEquals(first, control("send.preview").text)
                    control("dialog.close").click()
                    control("meeting.tab.transcript").click()
                    assertEquals(source.text, control("voice.result").text)
                    assertFalse(device.hasObject(By.res("voice.result.title")))
                    assertEquals(3, server.requestCount)
                }
            } finally {
                runBlocking { app.history.refresh() }
            }
            assertEquals(previous, app.history.entries.value)
        }
    }

    @Test
    fun single_recording_diagnostics_require_developer_mode_and_fresh_consent_for_each_attachment() {
        runBlocking { app.history.refresh() }
        val previous = app.history.entries.value
        val recording = Entry(feature = Feature.TRANSCRIBE, original = "Raw words", text = "Edited words", spoken_input = true)
        val saved = recording.copy(audio = "${recording.id}.wav")
        val options = Preferences(onboarded = true, app_language = "en", save_history = false)
        try {
            launch(options) {
                app.history.entries.value = listOf(saved)
                control("tab.history").click()
                control("history.row.${saved.id}").click()
                assertEquals(recording.text, control("history.detail").text)
                assertFalse(device.hasObject(By.res("history.detail.shareDebug")))
                app.preferences.value = options.copy(developer = true)
                control("history.detail.shareDebug").click()
                for (tag in listOf("debugSample.text", "debugSample.audio")) {
                    val toggle = control(tag)
                    assertFalse(toggle.isChecked)
                    toggle.click()
                    assertTrue(toggle.wait(Until.checked(true), UI_TIMEOUT_MILLISECONDS))
                }
                control("dialog.cancel").click()
                control("history.detail.shareDebug").click()
                assertFalse(control("debugSample.text").isChecked)
                assertFalse(control("debugSample.audio").isChecked)
                control("dialog.cancel").click()
                app.history.entries.value = listOf(recording)
                assertTrue(device.wait(Until.gone(By.res("recording.play")), UI_TIMEOUT_MILLISECONDS))
                control("history.detail.shareDebug").click()
                assertTrue(control("debugSample.text").isEnabled)
                assertFalse(device.hasObject(By.res("debugSample.audio")))
                control("dialog.cancel").click()
            }
        } finally {
            runBlocking { app.history.refresh() }
        }
        assertEquals(previous, app.history.entries.value)
    }

    @Test
    fun long_summary_jumps_to_playable_sources_and_back_returns_to_the_summary() {
        runBlocking { app.history.refresh() }
        val previous = app.history.entries.value
        val meeting = Entry(feature = Feature.TRANSCRIBE, original = "Private recording", text = "Budget meeting", duration_seconds = 15)
        val recording = meeting.copy(audio = "${meeting.id}.wav")
        val other = Entry(feature = Feature.TRANSCRIBE, original = "Private notes", text = "Flight plans", duration_seconds = 7)
        val summary = Entry(feature = Feature.SUMMARY, original = "Budget meeting\n\nFlight plans", text = "Decisions\n".repeat(50),
            title = "Wednesday", summary = SummaryDetails(listOf(recording.id, other.id)))
        val audio = app.history.audio(recording.audio)
        audio.parentFile?.mkdirs()
        check(audio.createNewFile())
        try {
            runBlocking { flowOf(ShortArray(SAMPLE_RATE_HZ * 15)).save_wave(audio).collect {} }
            launch(Preferences(onboarded = true, app_language = "en", save_history = false)) {
                app.history.entries.value = listOf(summary, recording, other)
                control("tab.history").click()
                control("history.filter.summaries").click()
                control("history.row.${summary.id}").click()
                fun jump_to_sources() {
                    control("summary.detail.sourcesAnchor").click()
                    // Compose exposes partially visible rows while the scroll animation still moves the tap target.
                    var previous_bounds: Rect? = null
                    assertTrue(device.wait(Condition<UiDevice, Boolean> { screen ->
                        val bounds = screen.findObject(By.res("meeting.source.${other.id}"))?.visibleBounds
                        val settled = bounds != null && !bounds.isEmpty && bounds == previous_bounds
                        previous_bounds = bounds
                        settled
                    }, UI_TIMEOUT_MILLISECONDS))
                }
                control("summary.detail.sourcesAnchor")
                assertTrue(device.hasObject(By.textContains("00:22")))
                assertFalse(device.hasObject(By.res("meeting.source.${recording.id}")))
                jump_to_sources()
                val play = control("meeting.play.${recording.id}")
                assertFalse(play.isChecked)
                play.click()
                assertTrue(play.wait(Until.checked(true), UI_TIMEOUT_MILLISECONDS))
                play.click()
                assertTrue(play.wait(Until.checked(false), UI_TIMEOUT_MILLISECONDS))
                assertFalse(device.hasObject(By.res("meeting.play.${other.id}")))
                control("meeting.source.${recording.id}").click()
                assertTrue(device.wait(Until.hasObject(By.res("history.detail").text(recording.text)), UI_TIMEOUT_MILLISECONDS))
                device.pressBack()
                assertEquals(summary.title, control("history.detail.title").text)
                jump_to_sources()
                control("meeting.source.${other.id}").click()
                assertTrue(device.wait(Until.hasObject(By.res("history.detail").text(other.text)), UI_TIMEOUT_MILLISECONDS))
                control("navigation.back").click()
                assertEquals(summary.title, control("history.detail.title").text)
                control("navigation.back").click()
                control("history.row.${summary.id}")
                app.history.entries.value = listOf(summary.copy(original = "", text = "Wednesday meeting", summary = SummaryDetails()))
                control("history.row.${summary.id}").click()
                control("meeting.sourcesRemoved")
                assertFalse(device.hasObject(By.res("summary.detail.sourcesAnchor")))
                assertFalse(control("meeting.tab.transcript").isEnabled)
                assertFalse(control("meeting.regenerate").isEnabled)
                control("meeting.send").click()
                assertEquals("Wednesday meeting", control("send.preview").text)
                assertFalse(device.hasObject(By.res("send.scope.transcript")))
                control("dialog.close").click()
            }
        } finally {
            audio.delete()
            runBlocking { app.history.refresh() }
        }
        assertEquals(previous, app.history.entries.value)
    }

    @Test
    fun recent_questions_use_the_reviewed_time_window_and_exclude_typed_drafts() {
        runBlocking { app.history.refresh() }
        val previous = app.history.entries.value
        val recent = Entry(feature = Feature.TRANSCRIBE, original = "Recent", text = "Recent")
        val older = recent.copy(id = "older", created = recent.created - TimeUnit.HOURS.toMillis(48), text = "Older")
        val typed = recent.copy(id = "typed", feature = Feature.REWRITE, text = "Private draft")
        val summary = recent.copy(id = "summary", feature = Feature.SUMMARY, text = "Recent summary")
        try {
            launch(Preferences(onboarded = true, app_language = "en")) {
                app.history.entries.value = listOf(recent, older, typed, summary)
                control("voice.more").click()
                control("voice.feature.ask").click()
                assertTrue(control("recent.row.${recent.id}").isClickable)
                assertTrue(control("recent.row.summary").isClickable)
                assertFalse(device.hasObject(By.res("recent.row.older")))
                assertFalse(device.hasObject(By.res("recent.row.typed")))
                control("recent.window.days3").click()
                assertTrue(control("recent.row.older").isClickable)
                control("recent.window.calendar").click()
                control("recent.calendar.cancel").click()
                assertTrue(control("recent.row.older").isClickable)
                control("recent.window.calendar").click()
                control("recent.calendar.confirm").click()
                assertTrue(control("recent.window.dates").text.isNotBlank())
                assertFalse(device.hasObject(By.res("recent.row.older")))
                assertTrue(control("recent.row.${recent.id}").isClickable)
                control("recent.window.days3").click()
                control("recent.row.older").click()
                control("recent.ask").click()
                control("history.ask.sources").click()
                val text = control("history.ask.context").text
                assertTrue(text, text.contains("Recent summary") && !text.contains("Older") && !text.contains("Private draft"))
                control("history.ask.done").click()
                assertTrue(control("voice.more").isClickable)
            }
        } finally {
            runBlocking { app.history.refresh() }
        }
        assertEquals(previous, app.history.entries.value)
    }

    @Test
    fun history_questions_send_only_the_previewed_selection_and_clear_on_close() {
        runBlocking { app.history.refresh() }
        val previous = app.history.entries.value
        val first = Entry(feature = Feature.TRANSCRIBE, original = "old draft", text = "Alice owns the slides.", notes = "Due Friday.")
        val second = Entry(feature = Feature.TRANSCRIBE, original = "draft", text = "Ben handles testing.")
        val private_entry = Entry(feature = Feature.TRANSCRIBE, original = "private", text = "not selected")
        val entries = listOf(second, first, private_entry)
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val endpoint = "http://127.0.0.1:${server.port}"
            val account = ServiceAccount(name = "Lab", endpoint = endpoint, language = listOf("assistant"))
            val settings = Preferences(onboarded = true, app_language = "en", accounts = listOf(account), words = listOf(Term("Alice", "private replacement")),
                summary_model = LanguageModel.SERVICE, summary_choice = OnlineModel(account.id, "assistant"))
            try {
                launch(settings) {
                    app.history.entries.value = entries
                    control("tab.history").click()
                    control("history.select").click()
                    for (entry in listOf(first, second)) control("history.row.${entry.id}").click()
                    fun ask() {
                        control("history.batch.more").click()
                        control("history.batch.ask").click()
                    }
                    ask()
                    assertTrue(device.wait(Until.hasObject(By.textContains(endpoint)), UI_TIMEOUT_MILLISECONDS))
                    control("history.ask.sources").click()
                    val preview = control("history.ask.context").text
                    assertTrue(preview.contains(first.text) && preview.contains(first.notes) && preview.contains(second.text))
                    assertFalse(preview.contains("draft") || preview.contains(private_entry.text))
                    control("history.ask.sources").click()
                    app.history.entries.value = listOf(private_entry.copy(text = "arrived later")) + entries.dropLast(1)
                    enter_text("meeting.followup.input", "Who owns the slides?")
                    assertEquals(0, server.requestCount)
                    server.enqueue(MockResponse().setBody("""{"choices":[{"message":{"content":"Alice"}}]}"""))
                    control("meeting.followup.send").click()
                    assertEquals("Alice", control("meeting.answer.0").text)
                    val request = checkNotNull(server.takeRequest(5, TimeUnit.SECONDS))
                    val messages = JSONObject(request.body.readUtf8()).getJSONArray("messages")
                    assertEquals(preview, messages.getJSONObject(0).getString("content").substringAfter("Transcript:\n"))
                    assertEquals("Who owns the slides?", messages.getJSONObject(1).getString("content"))
                    server.enqueue(MockResponse().setSocketPolicy(SocketPolicy.NO_RESPONSE))
                    enter_text("meeting.followup.input", "When?")
                    control("meeting.followup.send").click()
                    val follow_up = checkNotNull(server.takeRequest(5, TimeUnit.SECONDS))
                    assertEquals("Alice", JSONObject(follow_up.body.readUtf8()).getJSONArray("messages").getJSONObject(2).getString("content"))
                    control("meeting.followup.stop").click()
                    assertTrue(control("meeting.followup.input").wait(Until.enabled(true), UI_TIMEOUT_MILLISECONDS))
                    assertFalse(device.hasObject(By.res("meeting.answer.1")))
                    control("history.ask.done").click()
                    ask()
                    assertFalse(control("meeting.followup.input").text.orEmpty().contains("When?"))
                    assertFalse(device.hasObject(By.res("meeting.answer.0")))
                    control("history.ask.done").click()
                    assertEquals(2, server.requestCount)
                }
            } finally {
                runBlocking { app.history.refresh() }
            }
            assertEquals(previous, app.history.entries.value)
        }
    }

    @Test
    fun selected_text_returns_only_the_confirmed_answer_to_an_editable_field() {
        val previous = app.preferences.value
        app.preferences.value = Preferences(onboarded = true)
        runBlocking { app.history.refresh() }
        val original_history = app.history.entries.value.map { it.id }
        try {
            for (read_only in listOf(true, false)) {
                val intent = Intent(app, SelectionActivity::class.java).setAction(Intent.ACTION_PROCESS_TEXT).setType("text/plain")
                    .putExtra(Intent.EXTRA_PROCESS_TEXT, "明天下午四点在图书馆见。")
                    .putExtra(Intent.EXTRA_PROCESS_TEXT_READONLY, read_only)
                ActivityScenario.launchActivityForResult<SelectionActivity>(intent).use { scenario ->
                    assertEquals("明天下午四点在图书馆见。", control("selection.source").text)
                    assertFalse(control("selection.run").isEnabled)
                    control("selection.translate").click()
                    control("selection.run").click()
                    val result = control("selection.result", RECOGNITION_TIMEOUT_MILLISECONDS).text
                    assertTrue(result, result.contains("library", true))
                    if (read_only) {
                        assertFalse(device.hasObject(By.res("selection.replace")))
                        control("navigation.back").click()
                        assertEquals(Activity.RESULT_CANCELED, scenario.result.resultCode)
                    } else {
                        control("selection.replace").click()
                        assertEquals(Activity.RESULT_OK, scenario.result.resultCode)
                        assertEquals(result, scenario.result.resultData.getStringExtra(Intent.EXTRA_PROCESS_TEXT))
                    }
                }
            }
            assertEquals(original_history, app.history.entries.value.map { it.id })
        } finally {
            app.preferences.value = previous
        }
    }

    @Test
    fun sample_can_be_transcribed_edited_and_restored_without_microphone_access() {
        launch(Preferences(onboarded = true, save_history = false)) {
            control("voice.more").click()
            control("voice.feature.demo").click()
            val result = control("voice.result", RECOGNITION_TIMEOUT_MILLISECONDS).text
            assertEquals(MANDARIN_SAMPLE, result.filter { it.isLetterOrDigit() })
            control("voice.result.showOriginal").click()
            assertEquals(MANDARIN_SAMPLE, control("voice.result.original").text.filter { it.isLetterOrDigit() })
            control("voice.result.edit").click()
            enter_text("voice.result.editor", "Edited sample")
            control("voice.result.cancel").click()
            assertEquals(result, control("voice.result").text)
            control("voice.clear").click()
            assertTrue(control("voice.record").isEnabled)
            control("voice.undo").click()
            assertEquals(result, control("voice.result").text)
        }
    }
}
