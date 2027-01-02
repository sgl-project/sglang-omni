package org.sglang.voxt

import android.app.Activity
import android.content.Intent
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.By
import androidx.test.uiautomator.UiDevice
import androidx.test.uiautomator.UiObject2
import androidx.test.uiautomator.Until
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
import java.util.concurrent.TimeUnit

internal const val UI_TIMEOUT_MILLISECONDS = 10_000L
internal const val RECOGNITION_TIMEOUT_MILLISECONDS = 90_000L

abstract class VoxtUiFixture {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    protected val device = UiDevice.getInstance(instrumentation)
    internal val app = instrumentation.targetContext.voxt

    protected fun control(tag: String, timeout_milliseconds: Long = UI_TIMEOUT_MILLISECONDS): UiObject2 =
        checkNotNull(device.wait(Until.findObject(By.res(tag)), timeout_milliseconds)) { "Missing Android resource ID $tag" }

    protected fun enter_text(tag: String, text: String) {
        val field = control(tag)
        field.text = text
        assertTrue("$tag did not accept text", field.wait(Until.textEquals(text), UI_TIMEOUT_MILLISECONDS))
    }

    internal fun launch(settings: Preferences, test: (ActivityScenario<VoxtActivity>) -> Unit) {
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
}

class VoiceUiTest : VoxtUiFixture() {
    @Test
    fun voice_can_finish_with_the_full_transcript_while_cleanup_is_pending() {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val writer = ServiceAccount(name = "Writing", endpoint = "http://127.0.0.1:${server.port}/v1", language = listOf("writer"))
            val raw = "Meeting notes. ".repeat(21) + "See you tomorrow."
            server.enqueue(MockResponse().setBody(JSONObject().put("text", raw).toString()))
            server.enqueue(MockResponse().setSocketPolicy(SocketPolicy.NO_RESPONSE))
            launch(server.speech_settings().connect(writer).copy(omit_period = true)) {
                control("voice.more").click()
                control("voice.feature.demo").click()
                assertEquals("/v1/audio/transcriptions", server.takeRequest(5, TimeUnit.SECONDS)?.path)
                assertEquals("/v1/chat/completions", server.takeRequest(5, TimeUnit.SECONDS)?.path)
                control("voice.useRaw").click()
                assertEquals(raw.dropLast(1), control("voice.result").text)
                assertEquals(2, server.requestCount)
            }
        }
    }

    @Test
    fun text_translation_needs_only_a_writer_and_never_requests_microphone_access() {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val writer = ServiceAccount(name = "Writing", endpoint = "http://127.0.0.1:${server.port}/v1", language = listOf("writer"))
            val answer = "See you tomorrow."
            server.enqueue(MockResponse().setBody("""{"choices":[{"message":{"content":"$answer"}}]}"""))
            launch(Preferences(onboarded = true, save_history = false).connect(writer)) {
                control("voice.feature.translate").click()
                enter_text("voice.source", "明天见。")
                assertFalse(device.hasObject(By.res("voice.record")))
                control("voice.translate").click()
                assertEquals(answer, control("voice.result").text)
                assertEquals("/v1/chat/completions", server.takeRequest(5, TimeUnit.SECONDS)?.path)
                assertEquals(1, server.requestCount)
            }
        }
    }

    @Test
    fun latest_send_previews_only_the_selected_entry_and_waits_for_confirmation() {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val connector = Connector(name = "Notes", endpoint = "http://127.0.0.1:${server.port}", action = NoteAction("save", "text"))
            val entry = Entry(feature = Feature.TRANSCRIBE, original = "raw", text = "The edited notes")
            runBlocking { app.history.refresh() }
            val saved = app.history.entries.value
            try {
                app.history.entries.value = listOf(entry, entry.copy(text = "Private draft"))
                launch(Preferences(onboarded = true, connectors = listOf(connector))) {
                    control("voice.latestSend").click()
                    assertEquals(entry.text, control("send.preview").text)
                    control("send.action.${connector.id}").click()
                    control("dialog.cancel").click()
                    control("dialog.close").click()
                    assertTrue(control("voice.latestCopy").isEnabled)
                    assertEquals(0, server.requestCount)
                }
            } finally {
                app.history.entries.value = saved
            }
        }
    }

    @Test
    fun first_launch_opens_without_a_key_and_switching_modes_preserves_each_draft() {
        launch(read_preferences(JSONObject())) { scenario ->
            assertFalse(device.hasObject(By.res("voice.record")))
            control("voice.google").click()
            assertTrue(control("provider.apiKey").isEnabled)
            assertFalse(device.hasObject(By.res("provider.endpoint")))
            control("provider.save").click()
            assertTrue(control("provider.status").isEnabled)
            control("dialog.cancel").click()
            control("voice.custom").click()
            assertTrue(control("provider.endpoint").isEnabled)
            control("dialog.cancel").click()
            assertTrue(app.preferences.value.accounts.isEmpty())
            control("voice.feature.translate").click()
            enter_text("voice.source", "Translate me")
            assertFalse(control("voice.translate").isEnabled)
            control("voice.feature.rewrite").click()
            enter_text("voice.source", "Rewrite me")
            enter_text("voice.instruction", "Shorten")
            control("voice.feature.transcribe").click()
            scenario.recreate()
            control("voice.feature.translate").click()
            control("voice.translate")
            assertEquals("Translate me", control("voice.source").text)
            control("voice.clear").click()
            control("voice.undo").click()
            assertTrue(device.wait(Until.hasObject(By.res("voice.source").text("Translate me")), UI_TIMEOUT_MILLISECONDS))
            control("voice.feature.rewrite").click()
            assertEquals("Shorten", control("voice.instruction").text)
            assertEquals("Rewrite me", control("voice.source").text)
        }
    }

    @Test
    fun selected_text_returns_only_the_confirmed_answer_to_an_editable_field() {
        val previous = app.preferences.value
        val server = MockWebServer()
        server.start(InetAddress.getByName("127.0.0.1"), 0)
        val account = ServiceAccount(name = "Writer", endpoint = "http://127.0.0.1:${server.port}", language = listOf("writer"))
        app.preferences.value = Preferences(onboarded = true).connect(account)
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
                    server.enqueue(MockResponse().setBody("""{"choices":[{"message":{"content":"Meet me at the library at four tomorrow."}}]}"""))
                    control("selection.run").click()
                    val result = control("selection.result", RECOGNITION_TIMEOUT_MILLISECONDS).text
                    assertTrue(result, result.contains("library", true))
                    val request = checkNotNull(server.takeRequest(5, TimeUnit.SECONDS))
                    assertEquals("/chat/completions", request.path)
                    assertTrue(request.body.readUtf8().contains("明天下午四点在图书馆见。"))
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
            server.close()
        }
    }

    @Test
    fun a_failed_new_recording_cannot_restore_the_previous_cleared_result() {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            server.enqueue(MockResponse().setBody("""{"text":"Previous take"}"""))
            server.enqueue(MockResponse().setResponseCode(503))
            launch(server.speech_settings()) {
                control("voice.more").click()
                control("voice.feature.demo").click()
                assertEquals("Previous take", control("voice.result").text)
                control("voice.clear").click()
                assertTrue(control("voice.undo").isEnabled)
                control("voice.more").click()
                control("voice.feature.demo").click()
                assertTrue(control("voice.retry").isEnabled)
                assertFalse(device.hasObject(By.res("voice.undo")))
                control("voice.clear").click()
                assertTrue(control("voice.more").isEnabled)
                assertFalse(device.hasObject(By.res("voice.undo")))
            }
        }
    }

    @Test
    fun sample_can_be_transcribed_edited_and_restored_without_microphone_access() {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            server.enqueue(MockResponse().setBody("""{"text":"$MANDARIN_SAMPLE"}"""))
            launch(server.speech_settings()) {
                control("voice.more").click()
                control("voice.feature.demo").click()
                val result = control("voice.result", RECOGNITION_TIMEOUT_MILLISECONDS).text
                assertEquals(MANDARIN_SAMPLE, result.filter { it.isLetterOrDigit() })
                control("voice.result.more").click()
                control("voice.result.translate").click()
                assertEquals(result, control("voice.source").text)
                control("voice.feature.transcribe").click()
                assertEquals(result, control("voice.result").text)
                assertFalse(device.hasObject(By.res("voice.result.showOriginal")))
                control("voice.result.edit").click()
                enter_text("voice.result.editor", "Edited sample")
                control("voice.result.cancel").click()
                assertEquals(result, control("voice.result").text)
                control("voice.result.edit").click()
                enter_text("voice.result.editor", "Edited sample")
                control("voice.result.save").click()
                assertTrue(control("voice.result.learnTerm").isClickable)
                control("voice.result.showOriginal").click()
                assertEquals(MANDARIN_SAMPLE, control("voice.result.original").text.filter { it.isLetterOrDigit() })
                control("voice.result.learnTerm").click()
                control("dialog.cancel").click()
                assertTrue(app.preferences.value.words.isEmpty())
                control("voice.clear").click()
                assertTrue(control("voice.record").isEnabled)
                control("voice.undo").click()
                assertEquals("Edited sample", control("voice.result").text)
            }
            assertEquals("/v1/audio/transcriptions", server.takeRequest(5, TimeUnit.SECONDS)?.path)
            assertEquals(1, server.requestCount)
        }
    }
}
