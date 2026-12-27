package org.sglang.voxt

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import okhttp3.OkHttpClient
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.IOException
import java.net.InetAddress

class ServicesTest {
    @get:Rule val temporary = TemporaryFolder()

    @Test
    fun predictions_are_opt_in_for_plain_dictation_on_supported_models_at_the_official_endpoint() {
        val endpoint = "https://api.openai.com/v1/chat/completions"
        val provider = Provider(endpoint, "gpt-4.1-mini", "", endpoint)
        val request = WritingRequest(source = "Please move the budget meeting to Wednesday.")
        val settings = Preferences(developer = true, language_model = LanguageModel.SERVICE, predicted_outputs = true)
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
            val options = Preferences(language_model = LanguageModel.SERVICE, language_choice = OnlineModel(account.id, "assistant"),
                accounts = listOf(account), words = listOf(Term("Ana", "private replacement")))
            val request = WritingRequest(Feature.SUMMARY, "Ana presents on Wednesday. Joe is in charge of testing.",
                current_summary = "Two assignments", question = "When does the first person present?",
                conversation = listOf(Exchange("Who presents?", "Ana"), Exchange("Who tests?", "Joe")))
            server.enqueue(MockResponse().setBody("""{"choices":[{"message":{"content":"Wednesday"}}]}"""))
            val result = write_text(request, options) { Services.write(options.service(Download.LANGUAGE), it) }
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
            assertEquals("sample", Services.transcribe(account.service(Download.SPEECH, "test"), floatArrayOf(0f), settings.speech_context).text)
            val payload = server.takeRequest().body.readUtf8()
            assertTrue(payload.contains("name=\"prompt\"") && payload.contains("chemistry"))
            assertFalse(payload.contains("writing-only") || payload.contains("Voxt"))
            assertFalse(payload.contains("diarized_json") || payload.contains("keyterms"))
            assertEquals("chemistry", settings.local_hotwords())
            val enabled = settings.copy(vocabulary = true)
            assertEquals("chemistry,Voxt", enabled.local_hotwords())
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

    @Test
    fun model_download_waits_for_permission_and_stops_when_the_network_changes() = runBlocking {
        val network = MutableStateFlow(DownloadNetwork.OFFLINE)
        val allowed = MutableStateFlow(false)
        val waiting = Channel<Int>(Channel.UNLIMITED)
        val started = Channel<Unit>(Channel.UNLIMITED)
        val interrupted = CompletableDeferred<Unit>()
        withTimeout(5000) {
            val result = async {
                download_when_allowed(network, allowed, { waiting.trySend(it) }) {
                    started.trySend(Unit)
                    if (!interrupted.isCompleted) {
                        try {
                            awaitCancellation()
                        } finally {
                            interrupted.complete(Unit)
                        }
                    }
                }
            }
            assertEquals(R.string.waiting_network, waiting.receive())
            network.value = DownloadNetwork.METERED
            assertEquals(R.string.waiting_wifi, waiting.receive())
            assertTrue(started.tryReceive().isFailure)
            network.value = DownloadNetwork.UNMETERED
            started.receive()
            network.value = DownloadNetwork.METERED
            assertEquals(R.string.waiting_wifi, waiting.receive())
            assertTrue(interrupted.isCompleted)
            allowed.value = true
            started.receive()
            result.await()
        }
    }

    @Test
    fun switching_to_the_mirror_preserves_the_pinned_revision_and_backing_file() {
        val original = Download.SPEECH.files.first()
        val direct = original.url(false)
        val mirrored = original.url(true)
        assertEquals("huggingface.co", direct.host)
        assertEquals("hf-mirror.com", mirrored.host)
        assertEquals(direct, mirrored.newBuilder().host(direct.host).build())
        val other = original.copy(base = "https://example.org/files/")
        assertEquals(other.url(false), other.url(true))
        assertTrue(read_preferences(Preferences(use_model_mirror = true).encode()).use_model_mirror)
    }

    @Test
    fun a_partial_model_resumes_at_the_next_byte_and_is_installed_only_after_verification() = runBlocking {
        MockWebServer().use { server ->
            val url = server.url("/models/").toString()
            val model = ModelFile("test.gguf", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", url)
            val partial = File(temporary.root, "test.gguf.part")
            val final = File(temporary.root, model.name)
            val client = OkHttpClient()
            partial.writeText("a")
            server.enqueue(MockResponse().setResponseCode(206).setHeader("Content-Range", "bytes 1-2/3").setBody("bc"))
            download_file(client, model, temporary.root, mirror = false) {}
            val request = server.takeRequest()
            assertEquals("/models/test.gguf", request.path)
            assertEquals("bytes=1-2", request.getHeader("Range"))
            assertEquals("abc", final.readText())
            assertFalse(partial.exists())
            assertTrue(final.delete())
            server.enqueue(MockResponse().setResponseCode(206).setHeader("Content-Range", "bytes 0-2/3").setBody("bad"))
            assertThrows(IOException::class.java) { runBlocking { download_file(client, model, temporary.root, mirror = true) {} } }
            assertFalse(final.exists())
            assertFalse(partial.exists())
        }
    }
}
