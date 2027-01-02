package org.sglang.voxt

import kotlinx.coroutines.runBlocking
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException
import java.net.InetAddress
import java.net.SocketTimeoutException
import java.net.UnknownHostException

class ServicesTest {
    @Test
    fun provider_failures_distinguish_credentials_quota_rate_limits_and_connectivity_without_showing_private_details() {
        MockWebServer().use { server ->
            val url = server.url("/v1/test").toString()
            for ((code, detail, expected) in listOf(
                Triple(401, "secret-value", R.string.service_key),
                Triple(400, "API_KEY_INVALID", R.string.service_key),
                Triple(403, "permission_denied", R.string.service_access),
                Triple(402, "payment required", R.string.service_quota),
                Triple(429, "insufficient_quota", R.string.service_quota),
                Triple(429, "RESOURCE_EXHAUSTED quota per minute", R.string.service_rate),
                Triple(429, "busy", R.string.service_rate),
                Triple(503, "temporary error", R.string.service_unavailable),
                Triple(200, "insufficient_balance", R.string.service_quota),
            )) {
                server.enqueue(MockResponse().setResponseCode(code).setBody("""{"error":{"code":"$detail","message":"secret-value"}}"""))
                val failure = assertThrows(IOException::class.java) { runBlocking { Services.send(url, "input".toRequestBody(), "") } }
                assertEquals(expected, failure.service_notice())
                assertFalse(failure.toString().contains("secret-value"))
            }
        }
        assertEquals(R.string.service_network, UnknownHostException().service_notice())
        assertEquals(R.string.service_network, SocketTimeoutException().service_notice())
    }

    @Test
    fun google_speech_and_writing_share_chat_completions_without_rerouting_other_accounts() {
        val address = "https://generativelanguage.googleapis.com/v1beta/openai"
        val account = ServiceAccount(name = "Google", endpoint = address, speech = listOf("voice"), language = listOf("writer"))
        assertEquals("$address/chat/completions", account.service(ServiceKind.SPEECH, "voice").endpoint)
        assertEquals("$address/chat/completions", account.service(ServiceKind.LANGUAGE, "writer").endpoint)
        val custom = account.copy(endpoint = "https://example.org/v1")
        assertEquals("https://example.org/v1/audio/transcriptions", custom.service(ServiceKind.SPEECH, "voice").endpoint)
    }

    @Test
    fun gemini_uploads_pcm_as_wav_with_language_hints_and_never_inserts_the_silence_marker() = runBlocking {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val google = google_account()
            val service = google.service(ServiceKind.SPEECH, google.speech.single())
                .copy(endpoint = "http://127.0.0.1:${server.port}/v1beta/openai/chat/completions")
            for (answer in listOf("Good morning", "[NO_SPEECH]")) {
                server.enqueue(MockResponse().setBody("""{"choices":[{"finish_reason":"stop","message":{"content":"$answer"}}]}"""))
                val result = Services.transcribe(service, floatArrayOf(0.5f, -1f), "Project Voxt", "en")
                assertEquals(if (answer == "[NO_SPEECH]") "" else answer, result.text)
                val request = server.takeRequest()
                assertEquals("/v1beta/openai/chat/completions", request.path)
                val body = JSONObject(request.body.readUtf8())
                assertEquals(google.speech.single(), body.getString("model"))
                val content = body.getJSONArray("messages").getJSONObject(0).getJSONArray("content")
                val prompt = content.getJSONObject(0).getString("text")
                assertTrue(prompt.contains("Language hint: en") && prompt.contains("Project Voxt"))
                assertEquals("input_audio", content.getJSONObject(1).getString("type"))
                val audio = content.getJSONObject(1).getJSONObject("input_audio")
                assertEquals("wav", audio.getString("format"))
                val bytes = java.util.Base64.getDecoder().decode(audio.getString("data"))
                assertEquals("RIFF", String(bytes, 0, 4))
                assertEquals("WAVE", String(bytes, 8, 4))
                assertEquals(listOf(0, 64, 0, -128), bytes.drop(44).map { it.toInt() })
            }
            server.enqueue(MockResponse().setBody("""{"choices":[{"finish_reason":"length","message":{"content":"partial"}}]}"""))
            assertThrows(IOException::class.java) { runBlocking { Services.transcribe(service, floatArrayOf(0f), "") } }
            Unit
        }
    }

    @Test
    fun predictions_are_opt_in_for_plain_dictation_on_supported_models_at_the_official_endpoint() {
        val endpoint = "https://api.openai.com/v1/chat/completions"
        val provider = Provider(endpoint, "gpt-4.1-mini", "", endpoint)
        val request = WritingRequest(source = "Please move the budget meeting to Wednesday.")
        val settings = Preferences(developer = true, predicted_outputs = true)
        fun payload(destination: Provider = provider, options: Preferences = settings, input: WritingRequest = request) =
            Services.writing_payload(destination, prompt_for(input, options), false)
        assertEquals(request.source, payload().getJSONObject("prediction").getString("content"))
        assertFalse(payload(provider.copy(endpoint = "https://api.openai.com.example.org/v1")).has("prediction"))
        assertFalse(payload(provider.copy(model = "other")).has("prediction"))
        assertFalse(payload(options = settings.copy(predicted_outputs = false)).has("prediction"))
        assertFalse(payload(options = settings.copy(transcribe_system = "Keep it short")).has("prediction"))
        assertFalse(payload(input = request.copy(source = "Hello")).has("prediction"))
        for (feature in listOf(Feature.TRANSLATE, Feature.REWRITE, Feature.SUMMARY)) {
            assertFalse(payload(input = request.copy(feature = feature)).has("prediction"))
        }
    }

    @Test
    fun streamed_writing_distinguishes_completed_text_from_an_interrupted_or_filtered_response() = runBlocking {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val url = "http://127.0.0.1:${server.port}/v1/chat/completions"
            val provider = Provider(url, "writer", "", url)
            val prompt = Prompt("Summarize", "会议改到周三。")
            val first = ": hello\r\n\r\ndata: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n" +
                "data: {\"choices\":[{\"delta\":{\"content\":\"周三\"}}]}\n\n"
            val last = "data: {\"choices\":[{\"delta\":{\"content\":\"开会。\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
            fun stream(text: String) = MockResponse().setHeader("Content-Type", "text/event-stream; charset=utf-8").setChunkedBody(text, 5)
            server.enqueue(stream(first + last))
            val drafts = mutableListOf<String>()
            assertEquals("周三开会。", Services.write(provider, prompt) { drafts.add(it) })
            assertEquals(listOf("周三", "周三开会。"), drafts)
            for (body in listOf(first, first + last.replace("stop", "length"), first + last.replace("stop", "content_filter"))) {
                server.enqueue(stream(body))
                assertThrows(IOException::class.java) { runBlocking { Services.write(provider, prompt) {} } }
            }
            server.enqueue(MockResponse().setBody("""{"choices":[{"message":{"content":"One response"}}]}"""))
            assertEquals("One response", Services.write(provider, prompt) { error("A completed response must not be previewed") })
            assertEquals(5, server.requestCount)
        }
    }

    @Test
    fun follow_up_keeps_prior_questions_and_answers_in_order_and_includes_the_selected_summary() = runBlocking {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val account = ServiceAccount(name = "Lab", endpoint = "http://127.0.0.1:${server.port}", language = listOf("assistant"))
            val options = Preferences(language_choice = OnlineModel(account.id, "assistant"),
                accounts = listOf(account), words = listOf(Term("Ana", "private replacement")))
            val request = WritingRequest(Feature.SUMMARY, "Ana presents on Wednesday. Joe is in charge of testing.",
                current_summary = "Two assignments", question = "When does the first person present?",
                conversation = listOf(Exchange("Who presents?", "Ana"), Exchange("Who tests?", "Joe")))
            server.enqueue(MockResponse().setBody("""{"choices":[{"message":{"content":"Wednesday"}}]}"""))
            val result = write_text(request, options) { Services.write(options.service(ServiceKind.LANGUAGE), it) }
            assertEquals("Wednesday", result.text)
            val messages = JSONObject(server.takeRequest().body.readUtf8()).getJSONArray("messages")
            val context = messages.getJSONObject(0).getString("content")
            assertTrue(context.contains(request.source) && context.contains(request.current_summary))
            assertEquals(listOf("system", "user", "assistant", "user", "assistant", "user"),
                List(messages.length()) { messages.getJSONObject(it).getString("role") })
            assertEquals(listOf("Who presents?", "Ana", "Who tests?", "Joe", request.question),
                (1 until messages.length()).map { messages.getJSONObject(it).getString("content") })
        }
    }

    @Test
    fun connector_discovers_only_writable_notes_and_delivers_the_selected_text_to_the_saved_destination() = runBlocking {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val address = "http://127.0.0.1:${server.port}/mcp"
            val connection = Connector(name = "Local notes", endpoint = address)
            val tool = JSONObject("""{"name":"create_note","inputSchema":{"properties":{"content":{"type":"string"},"title":{"type":"string"},"folder":{"type":"string"}},"required":["content","folder"]}}""")
            val search = JSONObject(tool.toString()).put("name", "search")
            val destructive = JSONObject(tool.toString()).put("name", "save_note").put("annotations", JSONObject().put("destructiveHint", true))
            fun handshake() {
                server.enqueue(MockResponse().setHeader("Mcp-Session-Id", "test").setBody("""{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-03-26"}}"""))
                server.enqueue(MockResponse().setResponseCode(202))
            }
            handshake()
            server.enqueue(MockResponse().setHeader("Content-Type", "text/event-stream").setBody(
                "data: {\"method\":\"notifications/progress\"}\n\ndata: {\"id\":3,\"result\":{\"tools\":[$search,$destructive],\"nextCursor\":\"more\"}}\n\n"))
            server.enqueue(MockResponse().setBody("""{"id":4,"result":{"tools":[$tool]}}"""))
            val action = Notebook(connection).discover().single()
            assertEquals("create_note", action.name)
            val saved = connection.copy(action = action, destination = mapOf("folder" to "Meetings"))
            val restored = read_preferences(Preferences(connectors = listOf(saved)).encode()).connectors.single()
            assertEquals(saved, restored)
            val entry = Entry(feature = Feature.SUMMARY, original = "private transcript", text = "Summary", audio = "recording.wav")
            handshake()
            server.enqueue(MockResponse().setBody("""{"id":3,"result":{"content":[{"type":"text","text":"Saved"}]}}"""))
            Notebook(restored).save("Title", ContentScope.SUMMARY.content(entry))
            for (method in listOf("initialize", "notifications/initialized", "tools/list", "tools/list", "initialize", "notifications/initialized", "tools/call")) {
                val request = server.takeRequest()
                val body = JSONObject(request.body.readUtf8())
                assertEquals(method, body.getString("method"))
                if (method != "initialize") assertEquals("test", request.getHeader("Mcp-Session-Id"))
                if (method == "tools/call") {
                    val arguments = body.getJSONObject("params").getJSONObject("arguments")
                    assertEquals(setOf("title", "content", "folder"), arguments.keys().asSequence().toSet())
                    assertEquals("Meetings", arguments.getString("folder"))
                    assertEquals("Summary", arguments.getString("content"))
                }
            }
            assertEquals("private transcript", ContentScope.TRANSCRIPT.content(entry))
            assertEquals("Summary\n\nprivate transcript", ContentScope.BOTH.content(entry))
            for (response in listOf("""{"id":3,"result":{"isError":true,"content":[{}]}}""", """{"id":3,"result":{"content":[]}}""", """{"id":4,"result":{"content":[{}]}}""")) {
                handshake()
                server.enqueue(MockResponse().setBody(response))
                assertThrows(IOException::class.java) { runBlocking { Notebook(restored).save("Title", "note") } }
            }
            assertEquals(16, server.requestCount)
        }
    }

    @Test
    fun meeting_service_receives_the_speaker_format_and_only_supported_hints() = runBlocking {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val service = Provider("http://127.0.0.1:${server.port}/audio/transcriptions", "moss-transcribe-diarize-pro", "", "")
            server.enqueue(MockResponse().setBody("""{"text":"[0.05][S01]你好。[1.58][1.60][S02]明天见。[3.25]","segments":[
                {"start":0.05,"end":1.58,"speaker":"S01","text":"你好。"},
                {"start":1.6,"end":3.25,"speaker":"S02","text":"明天见。"}]}"""))
            val recognized = Services.transcribe(service, FloatArray(SAMPLE_RATE_HZ * 6), "private prompt", language = "zh",
                speakers = true, hints = listOf("Voxt", "Voxt", "a".repeat(31), "Xcode"))
            val payload = server.takeRequest().body.readUtf8()
            assertTrue(payload.contains("name=\"response_format\"") && payload.contains("diarized_json"))
            assertTrue(payload.contains("name=\"keyterms\"") && payload.contains("[\"Voxt\",\"Xcode\"]"))
            assertFalse(payload.contains("private prompt"))
            assertEquals("你好。明天见。", recognized.text)
            assertEquals(listOf(SpeakerTurn(50, 1580, "S01", "你好。"), SpeakerTurn(1600, 3250, "S02", "明天见。")), recognized.turns)
            server.enqueue(MockResponse().setBody("""{"text":"[0.05][S01]你好。[1.58][1.60][S02]明天见。[3.25]"}"""))
            assertEquals(recognized, Services.transcribe(service, FloatArray(SAMPLE_RATE_HZ * 6), "", speakers = true))
            server.enqueue(MockResponse().setBody("""{"text":"原始记录","segments":[{"speaker":"S01","start":-1,"end":1,"text":"半条"}]}"""))
            assertEquals(Recognition("原始记录"), Services.transcribe(service, FloatArray(SAMPLE_RATE_HZ * 6), "", speakers = true))
        }
    }

    @Test
    fun speech_requests_include_only_the_speech_context_even_when_the_term_dictionary_is_off() = runBlocking {
        MockWebServer().use { server ->
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val account = ServiceAccount(name = "Speech", endpoint = "http://127.0.0.1:${server.port}", speech = listOf("test"))
            val settings = Preferences(vocabulary = false, speech_context = "chemistry", cleanup_rules = "writing-only", words = listOf(Term("alias", "Voxt")))
            server.enqueue(MockResponse().setBody("""{"text":"sample"}"""))
            assertEquals("sample", Services.transcribe(account.service(ServiceKind.SPEECH, "test"), floatArrayOf(0f), settings.speech_context).text)
            val payload = server.takeRequest().body.readUtf8()
            assertTrue(payload.contains("name=\"prompt\"") && payload.contains("chemistry"))
            assertFalse(payload.contains("writing-only") || payload.contains("Voxt"))
            assertFalse(payload.contains("diarized_json") || payload.contains("keyterms"))
            val enabled = settings.copy(vocabulary = true)
            assertFalse(prompt_for(WritingRequest(), settings).system.contains("writing-only"))
            assertTrue(prompt_for(WritingRequest(), enabled).system.contains("writing-only"))
            assertFalse(prompt_for(WritingRequest(Feature.TRANSLATE), enabled).system.contains("writing-only"))
        }
    }

    @Test
    fun provider_accepts_https_paths_and_rejects_insecure_or_embedded_credentials() {
        assertTrue(valid_endpoint("https://example.org:443/v1/chat/completions"))
        assertFalse(valid_endpoint("http://example.org/v1/chat/completions"))
        assertFalse(valid_endpoint("https://user@example.org/v1/audio/transcriptions"))
        assertFalse(valid_endpoint("https://example.org/?token=example"))
    }

    @Test
    fun provider_posts_to_the_configured_path_and_does_not_follow_redirects() = runBlocking {
        MockWebServer().use { server ->
            val url = server.url("/v1/chat/completions").toString()
            server.enqueue(MockResponse().setBody("{\"text\":\"hello\"}"))
            assertEquals("hello", Services.send(url, "payload".toRequestBody(), "test-value").getString("text"))
            val request = server.takeRequest()
            assertEquals("POST", request.method)
            assertEquals("/v1/chat/completions", request.path)
            assertEquals("Bearer test-value", request.getHeader("Authorization"))
            assertEquals("payload", request.body.readUtf8())
            server.enqueue(MockResponse().setResponseCode(307).setHeader("Location", server.url("/different")))
            server.enqueue(MockResponse().setBody("{}"))
            assertThrows(IOException::class.java) { runBlocking { Services.send(url, "body".toRequestBody(), "") } }
            assertEquals(2, server.requestCount)
        }
    }
}
