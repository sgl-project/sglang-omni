package org.sglang.voxt

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.yield
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException
import java.util.concurrent.CancellationException

class WritingTest {
    @Test
    fun early_cleanup_sends_only_opted_in_paused_previews_and_never_reuses_an_outdated_or_failed_result() = runBlocking {
        val account = ServiceAccount(name = "Test", endpoint = "https://example.org", language = listOf("writer"))
        val online = Preferences(developer = true, accounts = listOf(account)).select_service(Download.LANGUAGE, OnlineModel(account.id, "writer"))
        val options = read_preferences(online.encode().put("early_cleanup", true))
        val text = "The meeting is on Tuesday."
        for (disabled in listOf(online, options.copy(developer = false), options.copy(cleanup = false), options.copy(live_preview = false),
            options.copy(language_model = LanguageModel.SMALL), options.copy(speech_model = SpeechModel.SERVICE), options.copy(local_speakers = true))) {
            assertFalse(disabled.can_clean_preview())
        }
        assertTrue(read_preferences(options.encode()).can_clean_preview())
        assertFalse(options.encode(include_provider = false).has("early_cleanup"))
        val calls = mutableListOf<String>()
        val cleanup = EarlyCleanup(this) { source ->
            calls.add(source)
            Written(source, if (source.endsWith("Friday.")) R.string.service_error else null)
        }
        cleanup.start("short")
        cleanup.start(text.repeat(12))
        assertEquals(null, cleanup.resolve(text))
        assertTrue(calls.isEmpty())
        cleanup.start(text)
        yield()
        cleanup.start(text)
        assertEquals(Written(text), cleanup.resolve(text))
        assertEquals(listOf(text), calls)
        val started = CompletableDeferred<Unit>()
        val cancelled = CompletableDeferred<Unit>()
        val pending = EarlyCleanup(this) {
            started.complete(Unit)
            try { awaitCancellation() } finally { cancelled.complete(Unit) }
        }
        pending.start(text)
        yield()
        assertTrue(started.isCompleted)
        assertEquals(null, pending.resolve("The meeting is on Wednesday."))
        cancelled.await()
        val failed = "The meeting is on Friday."
        cleanup.start(failed)
        assertEquals(null, cleanup.resolve(failed))
        assertEquals(listOf(text, failed), calls)
    }

    @Test
    fun a_developer_template_replaces_only_the_matching_system_instructions_and_stays_on_the_device() {
        val saved = Preferences(developer = true, cleanup_prompt = "Additional rules", translation_prompt = "Keep numbers").encode()
            .put("transcribe_system", "Verbatim, please.").put("translate_system", "Write in {language}.")
        val settings = read_preferences(saved)
        val transcribe = WritingRequest(source = "The meeting starts at noon.")
        val translate = transcribe.copy(feature = Feature.TRANSLATE, target = "fr")
        for (options in listOf(settings, read_preferences(settings.encode()).for_session(Feature.TRANSCRIBE, keyboard = true))) {
            assertEquals("Verbatim, please.", prompt_for(transcribe, options).system)
            assertEquals("Write in French.", prompt_for(translate, options).system)
            assertEquals(transcribe.source, prompt_for(transcribe, options).input)
            assertFalse(options.encode(include_provider = false).toString().contains("Verbatim"))
            assertEquals(prompt_for(transcribe.copy(feature = Feature.SUMMARY), Preferences()), prompt_for(transcribe.copy(feature = Feature.SUMMARY), options))
        }
        val disabled = read_preferences(saved.put("developer", false))
        assertTrue(prompt_for(transcribe, disabled).system.contains("Additional rules"))
        assertTrue(prompt_for(translate, disabled).system.contains("Keep numbers"))
        assertEquals(Preferences(), read_preferences(saved.put("developer", true).put("cleanup_prompt", "").put("translation_prompt", ""), Preferences()))
    }

    @Test
    fun spoken_translation_and_rewrite_clean_only_their_own_dictation() = runBlocking {
        val speech = "嗯，沃克斯三点，不对，四点开会。"
        val selected = "保留原文中的沃克斯。"
        val settings = Preferences(cleanup = false, words = listOf(Term("沃克斯", "Voxt")))
        val translation = WritingRequest(Feature.TRANSLATE, source = speech, spoken_input = true)
        val rewrite = WritingRequest(Feature.REWRITE, source = selected, instruction = speech, spoken_input = true)
        for (enabled in listOf(false, true)) {
            val options = settings.copy(translation_cleanup = enabled, rewrite_cleanup = !enabled)
            val cleaned = "Voxt四点开会。"
            val raw = "嗯，Voxt三点，不对，四点开会。"
            write_text(translation, options) { prompt ->
                assertEquals(if (enabled) cleaned else raw, prompt.input)
                "Voxt meets at four."
            }
            write_text(rewrite, options) { prompt ->
                assertTrue(prompt.input, selected in prompt.input)
                assertTrue(prompt.input, (if (enabled) raw else cleaned) in prompt.input)
                "改写结果"
            }
        }
    }

    @Test
    fun translating_or_rewriting_selected_text_keeps_literal_aliases_and_corrections() = runBlocking {
        val source = "嗯，沃克斯三点，不对，四点开会。"
        val settings = Preferences(words = listOf(Term("沃克斯", "Voxt")))
        for (feature in listOf(Feature.TRANSLATE, Feature.REWRITE)) {
            val request = WritingRequest(feature, source, instruction = "请缩短")
            val result = write_text(request, settings) { prompt ->
                assertTrue(prompt.input, source in prompt.input)
                "Voxt will meet at four."
            }
            assertEquals("Voxt will meet at four.", result.text)
        }
    }

    @Test
    fun a_returned_summary_schema_must_not_be_saved_as_meeting_notes() {
        val request = WritingRequest(Feature.SUMMARY, "Review the budget on Wednesday.")
        val schema = """{"type":"object","properties":{"transcript_summary":{"type":"string"}}}"""
        for (answer in listOf(schema, "```json\n$schema\n```", "Here is the result:\n```json\n$schema\n```", "Output:\n$schema", "[\n$schema\n]",
            """{"transcript_summary":{"title":"Review"}}""", """{"summary":"unfinished""", """{"summary":{"type":"string"}}""",
            """{"summary":"Review"} {"summary":"other"}""", """[{"type":"object"}]""")) {
            assertThrows(IOException::class.java) { runBlocking { write_text(request, Preferences()) { answer } } }
        }
        val valid = runBlocking { write_text(request, Preferences()) { "The team will review the budget on Wednesday." } }
        assertTrue(valid.text.contains("Wednesday"))
    }

    @Test
    fun structured_meeting_notes_are_readable_when_copied_sent_and_exported() = runBlocking {
        val request = WritingRequest(Feature.SUMMARY, "Alice will share the revised budget on Friday. Private source.")
        val document = """{"transcript_summary":{"title":"Budget","summary":"We reviewed spending.","takeaways":["Costs fell", " Costs fell ", ""]},"todo_list":["Alice shares the budget on Friday", "Alice shares the budget on Friday"]}"""
        val answer = write_text(request, Preferences()) { "```json\n$document\n```" }
        assertEquals("Budget", answer.title)
        val expected = "We reviewed spending.\n\n• Costs fell\n\n☐ Alice shares the budget on Friday"
        assertEquals(expected, answer.text)
        val entry = Entry(feature = Feature.SUMMARY, original = request.source, text = answer.text, title = answer.title)
        assertEquals(expected, ContentScope.SUMMARY.content(entry))
        assertEquals("Budget\n\n$expected", entry.copy_text)
        assertEquals(request.source, ContentScope.TRANSCRIPT.content(entry))
        assertEquals("Budget\n\n$expected", export_history(listOf(entry), Export.TEXT, cleaned = true, raw = false))
        for (format in listOf(Export.JSON, Export.CSV, Export.MARKDOWN, Export.TEXT)) {
            val exported = export_history(listOf(entry), format)
            assertTrue(exported, "Budget" in exported && "We reviewed spending." in exported)
            assertFalse(exported, "Private source" in exported)
            assertTrue("Private source" in export_history(listOf(entry), format, raw = true))
        }
        val repeated = write_text(request, Preferences()) { """{"title":"Budget","summary":"# Budget\nWe reviewed spending."}""" }
        assertEquals("Budget", repeated.title)
        assertEquals("We reviewed spending.", repeated.text)
        val actions = write_text(request, Preferences()) { """{"transcript_summary":{"todos":["Call back"]}}""" }
        assertEquals("☐ Call back", actions.text)
        val legacy = write_text(request, Preferences()) { """{"content":"Reviewed.","key_takeaways":["Budget agreed"],"todoItems":["Send quote"]}""" }
        assertEquals("Reviewed.\n\n• Budget agreed\n\n☐ Send quote", legacy.text)
    }

    @Test
    fun plain_meeting_notes_keep_literal_text_and_drop_model_formatting() = runBlocking {
        val request = WritingRequest(Feature.SUMMARY, "下周三下午三点开会。")
        val answer = write_text(request, Preferences()) { "```markdown\n## **要点**\n*   **时间**：下周三下午三点\n* 2 * 3 = 6，保留 {name} 和 #123\n```" }
        assertEquals("要点\n• 时间：下周三下午三点\n• 2 * 3 = 6，保留 {name} 和 #123", answer.text)
        val question = request.copy(question = "What syntax did they use?")
        assertEquals("**bold**", write_text(question, Preferences()) { "**bold**" }.text)
    }

    @Test
    fun a_translation_echo_is_retried_once_without_changing_the_source_or_losing_user_rules() = runBlocking {
        val settings = Preferences(main_language = "zh", translation_prompt = "Use a formal tone")
        val request = WritingRequest(Feature.TRANSLATE, "我们明天三点见。")
        val sent = mutableListOf<Prompt>()
        val result = write_text(request, settings) { prompt ->
            sent.add(prompt)
            if (sent.size == 1) "我们明天三点见" else "See you tomorrow at three."
        }
        assertEquals("See you tomorrow at three.", result.text)
        assertEquals(2, sent.size)
        assertTrue(sent.first().system != sent.last().system)
        assertTrue(sent.all { it.input == request.source && it.system.contains(settings.translation_prompt) })
        var attempts = 0
        assertThrows(IOException::class.java) {
            runBlocking { write_text(request, settings) { attempts++; "我们明天三点见。 See you tomorrow at three." } }
        }
        assertEquals(2, attempts)
        assertThrows(CancellationException::class.java) {
            var first = true
            runBlocking { write_text(request, settings) {
                if (!first) throw CancellationException()
                first = false
                request.source
            } }
        }
        Unit
    }

    @Test
    fun a_translation_switches_back_to_the_main_language_only_when_the_input_is_in_the_target() = runBlocking {
        val settings = Preferences(main_language = "zh")
        val english = WritingRequest(Feature.TRANSLATE, "Meet me at the library at four.")
        val chinese = write_text(english, settings) { prompt ->
            assertTrue(prompt.system, prompt.system.contains("Chinese"))
            "四点在图书馆见。"
        }
        assertEquals("四点在图书馆见。", chinese.text)
        val french = english.copy(source = "Bonjour, je suis en retard ce matin.", target = "fr")
        write_text(french, Preferences(main_language = "en")) { prompt ->
            assertTrue(prompt.system, prompt.system.contains("English"))
            "Hello, I am late this morning."
        }
        val name = english.copy(source = "Voxt", target = "zh-Hans")
        assertEquals("Voxt", write_text(name, settings) { it.input }.text)
        val gloss = english.copy(source = "豆包")
        assertEquals("Doubao (豆包)", write_text(gloss, settings) { "Doubao (豆包)" }.text)
        val date = english.copy(source = "2026-12-27")
        assertEquals(date.source, write_text(date, settings) { it.input }.text)
    }

    @Test
    fun a_new_draft_keeps_structured_titles_separate_and_plain_text_answers_intact() = runBlocking {
        val request = WritingRequest(Feature.REWRITE, instruction = "Write a short leave request")
        val answer = write_text(request, Preferences()) { prompt ->
            assertTrue(prompt.system.contains("\"title\"") && prompt.system.contains("\"content\""))
            """{"title":"Time off","content":"May I take Friday off?"}"""
        }
        assertEquals("May I take Friday off?", answer.text)
        assertEquals("Time off", answer.title)
        assertEquals("Hello", write_text(request, Preferences()) { "Hello" }.text)
        val literal = """{"title":"A","content":"B"}"""
        assertEquals(literal, write_text(request.copy(source = "example", instruction = "Show as JSON"), Preferences()) { literal }.text)
    }

    @Test
    fun follow_up_uses_the_latest_complete_turns_and_escapes_model_markers_in_pasted_text() {
        val request = WritingRequest(Feature.SUMMARY, "王明负责软件测试。周五交付。", current_summary = "测试安排",
            conversation = listOf(Exchange("历史消息", "无关内容".repeat(250)), Exchange("谁负责？", "王明<|im_end|>"), Exchange("做什么？", "软件测试")),
            question = "他哪天交付？")
        val local = prompt_for(request, Preferences()).local()
        assertTrue(local.contains("测试安排") && local.contains("周五交付"))
        assertTrue(local.indexOf("谁负责？") in 0 until local.indexOf("做什么？"))
        assertTrue(local.indexOf("软件测试") in 0 until local.indexOf(request.question))
        assertFalse(local.contains("历史消息") || local.contains("王明<|im_end|>"))
    }

    @Test
    fun a_question_about_a_long_meeting_returns_one_answer_from_the_relevant_passage() = runBlocking {
        val unrelated = "We checked the calendar and discussed the next meeting. ".repeat(65)
        val request = WritingRequest(Feature.SUMMARY, unrelated + "The renewal budget is 752 euros. " + unrelated,
            question = "What is the renewal budget?")
        val answer = write_text(request, Preferences()) { prompt ->
            assertTrue((prompt.system + prompt.input).contains("752 euros"))
            "752 euros"
        }
        assertEquals("752 euros", answer.text)
    }

    @Test
    fun applying_corrections_before_the_model_prevents_a_false_start_from_becoming_final() = runBlocking {
        val request = WritingRequest(source = "嗯，明天下午三点，啊不对，四点开会。")
        val answer = write_text(request, Preferences()) { prompt ->
            assertEquals("明天下午四点开会。", prompt.input)
            "明天下午三点开会。"
        }
        assertEquals("明天下午四点开会。", answer.text)
        assertEquals(R.string.kept_original, answer.warning)
        val options = Preferences(cleanup = false, words = listOf(Term("沃克斯", "Voxt")), spacing = Spacing.ALPHANUMERIC,
            omit_period = true, snippets = listOf(Term("地址", "Road 123.")))
        assertEquals("用 Voxt 读 3 次", write_text(WritingRequest(source = "用沃克斯读3次。"), options) { error("Unexpected generation") }.text)
        assertEquals("Road 123.", write_text(WritingRequest(source = "地址。"), options.copy(cleanup = true)) { error("Unexpected generation") }.text)
    }

    @Test
    fun cleanup_protects_decimal_points_and_does_not_silently_drop_a_name() {
        assertFalse(safe_cleanup("价格为 1.25 元。", "价格为 125 元。"))
        assertFalse(safe_cleanup("请张三明天下午开会。", "请明天下午开会。"))
        assertFalse(safe_cleanup("Do not call Kim.", "Do call Kim."))
        assertTrue(safe_cleanup("明天，嗯，下午开会。", "明天下午开会。"))
    }

    @Test
    fun only_a_word_replacement_can_be_suggested_for_the_dictionary() {
        assertEquals(Term("沃克斯", "Voxt"), changed_term("请使用沃克斯。", "请使用Voxt。"))
        assertEquals(null, changed_term("您好。", "您好！"))
        assertEquals(null, changed_term("您好", "您好李先生"))
    }

    @Test
    fun cleanup_keeps_the_last_corrected_time_and_rejects_an_invented_time() {
        val speech = "嗯，那个，我们明天下午三点，啊不对，四点开会吧。"
        val prepared = prepare_speech(speech)
        assertEquals("我们明天下午四点开会吧。", prepared)
        assertFalse(safe_cleanup(prepared, "明天下午三点，开会吧。"))
        assertTrue(safe_cleanup(prepared, "我们明天下午四点开会吧。"))
        assertEquals("明天 4:30 见", prepare_speech("明天 3:15，改成 4:30 见"))
        assertEquals("我觉得不对，四点开会。", prepare_speech("我觉得不对，四点开会。"))
    }

    @Test
    fun explicit_corrections_survive_a_rejected_cleanup_but_raw_dictation_stays_verbatim() = runBlocking {
        val corrections = listOf(
            "我们下周二，呃不对，下周三下午三点开个会，讨论一下预算。帮我订一张明天去上海的机票。不是上海，是杭州，是上午的航班。" to
                "我们下周三下午三点开个会，讨论一下预算。帮我订一张明天去杭州的机票，是上午的航班。",
            "嗯，那个，我们下周二，呃，不对，下周三开会。去上海的机票。不，不是上海，是杭州。上午的航班。" to
                "我们下周三开会。去杭州的机票。上午的航班。",
            "订一张去广州的火车票，呃，不是广州，是深圳。" to "订一张去深圳的火车票。",
            "周二，不对，周四，不对，周五上午三点，呃，不对，四点。" to "周五上午四点。",
            "下周一，改成周二上午。" to "下周二上午。",
            "下周一，改成本周五。" to "本周五。",
            "Let's ship the release on Friday. No wait, on Thursday morning." to "Let's ship the release on Thursday morning.",
        )
        for ((speech, expected) in corrections) {
            val request = WritingRequest(source = speech)
            val edited = write_text(request, Preferences()) { "改为明年。" }
            assertEquals(expected, edited.text)
            assertEquals(R.string.kept_original, edited.warning)
            val raw = write_text(request, Preferences(cleanup = false)) { error("Unexpected cleanup") }
            assertEquals(speech, raw.text)
        }
    }

    @Test
    fun cleanup_keeps_negation_unrelated_places_and_alternatives() {
        for (sentence in listOf(
            "周二不对外开放，周三也不开放。", "下周二不对，改天再说。", "不是上海，是杭州。",
            "我去上海开会。不是上海，是杭州负责预算。", "去上海的机票。不是北京，是杭州。",
            "去上海的机票不是上海，是杭州出发的。", "去上海的机票。不是上海，是杭州出发。",
            "周一应该是周二的前一天。", "下周二不对外，周三照常。", "去上海的机票。不是上海，是杭州负责。",
            "Friday or Thursday morning?", "On Friday. No waiting on Thursday.",
        )) assertEquals(sentence, prepare_speech(sentence))
    }

    @Test
    fun cleanup_cannot_drop_identifiers_change_negation_or_repeat_the_prompt() {
        val source = "本次上线 Voxt，版本为 0.2.0，请不要修改 API。"
        assertFalse(safe_cleanup(source, "本次上线，版本为 0.2.0，请不要修改 API。"))
        assertFalse(safe_cleanup(source, "本次上线 Voxt，版本为 0.2.0，请修改 API。"))
        assertFalse(safe_cleanup(source, "本次上线 Voxt，版本为 0.3.0，请不要修改 API。"))
        assertFalse(safe_cleanup(source, "<think>analysis</think>$source"))
        assertTrue(safe_cleanup(source, source))
    }

    @Test
    fun replacements_are_literal_longest_first_and_a_standalone_snippet_skips_formatting() {
        val words = listOf(Term("沃克", "Walker"), Term("沃克斯", "Voxt"), Term("Voxt", "V"), Term("api", "API"))
        assertEquals("Voxt API capital", apply_terms("沃克斯 api capital", words))
        assertEquals("$5\\orders", apply_terms("五美金", listOf(Term("五美金", "$5\\orders"))))
        assertEquals("住址", match_snippet("我的地址。", listOf(Term("我的地址", "住址"))))
        assertEquals(null, match_snippet("这是我的地址。", listOf(Term("我的地址", "住址"))))
    }

    @Test
    fun dictated_snippets_expand_inside_sentences_without_disclosing_the_saved_text_to_cleanup() = runBlocking {
        val snippets = listOf(Term("我的邮箱", "me@example.com"), Term("我的邮箱签名", "谢谢。"),
            Term("my email address", "me@example.com"), Term("mail", "private"), Term("地址", "legacy"))
        val options = Preferences(snippets = snippets, vocabulary = false)
        val request = WritingRequest(source = "发到我的邮箱，然后附上我的邮箱签名。")
        val expanded = "发到 me@example.com，然后附上谢谢。"
        assertEquals(expanded, write_text(request, options) { prompt ->
            assertFalse(prompt.input.contains("example.com") || prompt.system.contains("example.com"))
            prompt.input
        }.text)
        assertEquals(expanded, write_text(request, options.copy(cleanup = false)) { error("Unexpected generation") }.text)
        assertEquals("send it to me@example.com please", write_text(WritingRequest(source = "send it to MY e-mail address please"), options) { it.input }.text)
        assertEquals("me@example.com", write_text(WritingRequest(source = "My e-mail address!"), options) { error("Unexpected generation") }.text)
        for (text in listOf("这是收货地址。", "我的。邮箱", "my email. Address", "emailbox", "my email\naddress")) {
            assertEquals(text, write_text(WritingRequest(source = text), options) { it.input }.text)
        }
        val translated = write_text(request.copy(feature = Feature.TRANSLATE, source = "my email address", target = "zh-Hans"), options) { "我的邮箱" }
        assertEquals("我的邮箱", translated.text)
    }

    @Test
    fun divided_prompts_preserve_the_whole_transcript_and_emoji() {
        val source = "Hello. ✨ 很好！\nabc😀".repeat(112)
        val parts = text_parts(source, 113)
        assertEquals(source, parts.joinToString(""))
        assertTrue(parts.all { it.length <= 113 && !it.last().isHighSurrogate() })
    }
}
