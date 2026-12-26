import Foundation
import Testing
import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

@Suite("ResolvedASRPlan, Hardware AAC Compression, Streamer O(1) & Safe Aliases")
struct ResolvedASRPlanAndAACTests {

    // MARK: - 1. Go speech.plan RPC -> Swift ResolvedASRPlan decoding & secret safety

    @Test func resolveASRPlanDecodesAllProvidersAndContainsNoSecrets() async throws {
        let core = VoxtCore()
        let secret = "sk-live-never-leak-w2a-987654321"

        // Soniox with custom relay -> restBaseURL, asyncModel, context, languageHints, m4a
        let soniox = try await core.resolveASRPlan(SpeechPlanRequest(
            preset: "soniox",
            endpoint: "wss://relay.example.com/transcribe-websocket",
            model: "stt-rt-v6",
            language: "zh-Hans",
            languageHints: ["en", "yue"],
            prompt: "Speech dictation context",
            terms: [Term(term: "Voxt"), Term(term: "SGLang")],
            key: secret
        ))
        #expect(soniox.preset == "soniox")
        #expect(soniox.transport == "ws_soniox")
        #expect(soniox.stream == true)
        #expect(soniox.restBaseURL == "https://relay.example.com/v1")
        #expect(soniox.asyncModel == "stt-async-v6")
        #expect(soniox.batchCodec == "m4a")
        #expect(soniox.supportsContext == true)
        #expect(soniox.languageHints == ["zh", "en"])
        #expect(soniox.context?.terms == ["Voxt", "SGLang"])
        #expect(soniox.context?.text == "Speech dictation context")
        #expect(soniox.headers?["Authorization"] == "Bearer ${API_KEY}")
        let sonioxJSON = String(decoding: try JSONEncoder().encode(soniox), as: UTF8.self)
        #expect(!sonioxJSON.contains(secret))

        // Zhipu -> basicMultipart == true, omits response_format & language form fields
        let zhipu = try await core.resolveASRPlan(SpeechPlanRequest(
            preset: "zhipu",
            language: "zh-Hans",
            key: secret
        ))
        #expect(zhipu.basicMultipart == true)
        #expect(zhipu.transport == "http_multipart")
        #expect(zhipu.batchCodec == "m4a")
        #expect(zhipu.formFields?["response_format"] == nil)
        #expect(zhipu.formFields?["language"] == nil)
        #expect(!String(decoding: try JSONEncoder().encode(zhipu), as: UTF8.self).contains(secret))

        // MiniMax -> languageHeader == "language", headers["language"] == "zh", no language/prompt form fields
        let minimax = try await core.resolveASRPlan(SpeechPlanRequest(
            preset: "minimax",
            language: "zh-Hans",
            prompt: "ignored",
            terms: [Term(term: "Voxt")],
            key: secret
        ))
        #expect(minimax.languageHeader == "language")
        #expect(minimax.headers?["language"] == "zh")
        #expect(minimax.formFields?["language"] == nil)
        #expect(minimax.formFields?["prompt"] == nil)
        #expect(minimax.batchCodec == "m4a")

        // MOSS -> postStripRegex strips [S01] and [0.11] tags
        let moss = try await core.resolveASRPlan(SpeechPlanRequest(
            preset: "moss",
            model: "moss-transcribe-diarize",
            key: secret
        ))
        let mossPattern = try #require(moss.postStripRegex)
        #expect(!mossPattern.isEmpty)
        let mossRegex = try NSRegularExpression(pattern: mossPattern)
        let sample = "[0.11] [S01] 今天测试 vLLM [1.03]"
        let stripped = mossRegex.stringByReplacingMatches(
            in: sample,
            range: NSRange(sample.startIndex..<sample.endIndex, in: sample),
            withTemplate: " "
        ).split(whereSeparator: \.isWhitespace).joined(separator: " ")
        #expect(stripped == "今天测试 vLLM")

        // StepFun -> silenceSubstrings includes "no speech"
        let stepfun = try await core.resolveASRPlan(SpeechPlanRequest(
            preset: "stepfun",
            key: secret
        ))
        #expect(stepfun.silenceSubstrings?.contains("no speech") == true)
        #expect(stepfun.batchCodec == "m4a")

        // Aliyun -> qwen3-asr-flash (chat-audio HTTP) vs qwen3-asr-flash-realtime (WS)
        let aliyunHTTP = try await core.resolveASRPlan(SpeechPlanRequest(
            preset: "aliyun",
            endpoint: "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
            model: "qwen3-asr-flash",
            language: "zh",
            terms: [Term(term: "vLLM")],
            key: secret
        ))
        #expect(aliyunHTTP.transport == "http_chat_audio")
        #expect(aliyunHTTP.stream == false)
        #expect(aliyunHTTP.endpoint == "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions")
        #expect(aliyunHTTP.batchCodec == "wav")
        #expect(aliyunHTTP.asrOptions?["enable_itn"] == .bool(true))
        #expect(aliyunHTTP.asrOptions?["language"] == .string("zh"))

        let aliyunWS = try await core.resolveASRPlan(SpeechPlanRequest(
            preset: "aliyun",
            model: "qwen3-asr-flash-realtime",
            key: secret
        ))
        #expect(aliyunWS.transport == "ws_aliyun_realtime")
        #expect(aliyunWS.stream == true)
        #expect(aliyunWS.endpoint.hasPrefix("wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen3-asr-flash-realtime"))

        // OpenRouter -> batchCodec == "m4a", supportsContext == false
        let openrouter = try await core.resolveASRPlan(SpeechPlanRequest(
            preset: "openrouter",
            endpoint: "https://openrouter.ai/api/v1",
            model: "qwen/qwen-audio-3.1-asr-flash",
            key: secret
        ))
        #expect(openrouter.transport == "http_multipart")
        #expect(openrouter.batchCodec == "m4a")
        #expect(openrouter.supportsContext == false)

        // ExperimentalKeyboardMicConfig carries optional asrPlan with 100% backward compatibility
        let cfgWithPlan = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "soniox",
            asrPlan: soniox
        )
        let encodedCfg = try JSONEncoder().encode(cfgWithPlan)
        let decodedCfg = try JSONDecoder().decode(ExperimentalKeyboardMicConfig.self, from: encodedCfg)
        #expect(decodedCfg.asrPlan == soniox)

        let legacyJSON = #"{"enabled":true,"speechEngine":"remote","speechPreset":"openai"}"#
        let legacyCfg = try JSONDecoder().decode(ExperimentalKeyboardMicConfig.self, from: Data(legacyJSON.utf8))
        #expect(legacyCfg.asrPlan == nil)
    }

    // MARK: - 2. Hardware AudioToolbox AAC .m4a compression (>15s clips)

    @Test func audioCompressorEncodes20sRealPCMToCompactM4AAndFallsBackForShortClips() throws {
        // Empty & short (<15s) clips return nil for WAV fallback
        #expect(AudioCompressor.compressPCM16ToM4A(pcm16: Data()) == nil)
        let fiveSecPCM = Data(count: 5 * 16_000 * 2)
        #expect(AudioCompressor.compressPCM16ToM4A(pcm16: fiveSecPCM) == nil)
        let fourteenSecPCM = Data(count: 14 * 16_000 * 2)
        #expect(AudioCompressor.compressPCM16ToM4A(pcm16: fourteenSecPCM) == nil)

        // Build a real 20s 16 kHz mono PCM16 clip from Voxt/testdata/eval WAV fixtures
        let pcm20s = loadEvalPCM16(minSeconds: 20.0)
        #expect(pcm20s.count >= 20 * 16_000 * 2)

        let m4a = try #require(
            AudioCompressor.compressPCM16ToM4A(pcm16: pcm20s),
            "Expected AudioCompressor to encode 20s PCM16 into valid .m4a"
        )
        #expect(m4a.count >= 12)
        // ISO BMFF / MP4 container signature: bytes 4..7 == "ftyp"
        let boxType = String(data: m4a[4..<8], encoding: .ascii)
        #expect(boxType == "ftyp", "Expected MP4 ftyp header, got \(boxType ?? "nil")")

        let wavSize = 44 + pcm20s.count
        let ratio = Double(wavSize) / Double(m4a.count)
        #expect(ratio >= 5.0, "Expected >= 5x compression vs WAV, got \(String(format: "%.2fx", ratio)) (wav=\(wavSize)B m4a=\(m4a.count)B)")
    }

    // MARK: - 3. KeyboardRealtimeStreamer O(1) incremental committedPrefix

    @Test func realtimeStreamerIncrementalCommittedPrefixIsExactAndFast() throws {
        let cfg = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "openai",
            speechEndpoint: "https://api.openai.com/v1/audio/transcriptions",
            speechModel: "gpt-4o-mini-transcribe",
            liveStreamingEnabled: true
        )
        let maybeStreamer = KeyboardRealtimeStreamer(
            config: cfg,
            apiKey: "sk-test",
            overrideURL: URL(string: "ws://127.0.0.1:1/ws")!,
            onPartial: { _, _ in }
        )
        let streamer = try #require(maybeStreamer)

        // 100 finalized turns + 200 partial deltas -> verify exactness
        var expectedParts: [String] = []
        let chunk = String(repeating: "hello ", count: 16).trimmingCharacters(in: .whitespaces)
        for i in 0..<100 {
            let itemID = "item_\(i)"
            let d1 = "{\"type\":\"conversation.item.input_audio_transcription.delta\",\"item_id\":\"\(itemID)\",\"delta\":\"\(chunk) \"}"
            let d2 = "{\"type\":\"conversation.item.input_audio_transcription.delta\",\"item_id\":\"\(itemID)\",\"delta\":\"turn\(i).\"}"
            let final = "\(chunk) turn\(i)."
            let done = "{\"type\":\"conversation.item.input_audio_transcription.completed\",\"item_id\":\"\(itemID)\",\"transcript\":\"\(final)\"}"
            streamer.ingestServerEventForTesting(Data(d1.utf8))
            streamer.ingestServerEventForTesting(Data(d2.utf8))
            streamer.ingestServerEventForTesting(Data(done.utf8))
            expectedParts.append(final)
        }
        let expected = expectedParts.joined(separator: " ")
        #expect(streamer.latestText == expected)
        #expect(streamer.completedText == expected)

        // Performance benchmark: 200 turns x 100 chars + partial delta per turn must stay < 50 ms
        let maybePerfStreamer = KeyboardRealtimeStreamer(
            config: cfg,
            apiKey: "sk-test",
            overrideURL: URL(string: "ws://127.0.0.1:1/ws")!,
            onPartial: { _, _ in }
        )
        let perfStreamer = try #require(maybePerfStreamer)
        let seg100 = String(repeating: "a", count: 96)
        let clock = ContinuousClock()
        let elapsed = clock.measure {
            for i in 0..<200 {
                let id = "p_\(i)"
                let deltaMsg = Data("{\"type\":\"conversation.item.input_audio_transcription.delta\",\"item_id\":\"\(id)\",\"delta\":\"\(seg100)\"}".utf8)
                let doneMsg = Data("{\"type\":\"conversation.item.input_audio_transcription.completed\",\"item_id\":\"\(id)\",\"transcript\":\"\(seg100)_\(i)\"}".utf8)
                perfStreamer.ingestServerEventForTesting(deltaMsg)
                perfStreamer.ingestServerEventForTesting(doneMsg)
            }
        }
        #expect(elapsed < .milliseconds(50), "200 turns x 100 chars took \(elapsed), expected < 50 ms (O(1) incremental prefix)")
        #expect(perfStreamer.completedText.hasPrefix("\(seg100)_0 \(seg100)_1"))
        #expect(perfStreamer.completedText.hasSuffix("\(seg100)_199"))
    }

    // MARK: - 4. Word-boundary-safe, idempotent alias replacement

    @Test func dictionaryAliasReplacerRespectsWordBoundariesAndIsIdempotent() {
        let entries: [DictionaryAliasEntry] = [
            DictionaryAliasEntry(term: "AI", aliases: ["ai"]),
            DictionaryAliasEntry(term: "VoxtNew", aliases: ["奥拉链接", "aura link"]),
            DictionaryAliasEntry(term: "Beta", aliases: ["alpha"]),
            DictionaryAliasEntry(term: "Gamma", aliases: ["beta"]),
            DictionaryAliasEntry(term: "C++", aliases: ["c++"]),
        ]

        // Must NOT corrupt "said", "mail", "detail", "daily", or "openai"
        let english = "I said check your mail for every detail on daily openai and ai tools."
        let replacedEn = DictionaryAliasReplacer.apply(english, entries: entries)
        #expect(replacedEn == "I said check your mail for every detail on daily openai and AI tools.")
        // Idempotent on second pass
        #expect(DictionaryAliasReplacer.apply(replacedEn, entries: entries) == replacedEn)

        // Mixed CJK + standalone Latin alias + CJK alias
        let mixed = "我用ai和奥拉链接写c++代码"
        let replacedMixed = DictionaryAliasReplacer.apply(mixed, entries: entries)
        #expect(replacedMixed == "我用AI和VoxtNew写C++代码")
        #expect(DictionaryAliasReplacer.apply(replacedMixed, entries: entries) == replacedMixed)

        // Single-pass: must NOT double-chain "alpha" -> "Beta" -> "Gamma"
        let chained = DictionaryAliasReplacer.apply("alpha", entries: entries)
        #expect(chained == "Beta")
    }

    // MARK: - 5. Aliyun Inference init frame & OpenAI/Aliyun Realtime VAD alignment

    @Test func aliyunInferenceInitFrameAndRealtimeVADMatchGoPlan() async throws {
        // 5a. Aliyun Inference (qwen-audio-3.0-asr-flash-streaming): vocabulary + input.context + 3-letter "yue"
        let aliyunInfCfg = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "aliyun",
            speechEndpoint: "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
            speechModel: "qwen-audio-3.0-asr-flash-streaming",
            speechLanguage: "yue",
            dictionaryTerms: ["Voxt", "SGLang"],
            dictionaryNotes: "Voice dictation benchmark notes",
            liveStreamingEnabled: true
        )
        let maybeAliyunInf = KeyboardRealtimeStreamer(
            config: aliyunInfCfg,
            apiKey: "sk-test",
            overrideURL: URL(string: "ws://127.0.0.1:1/ws")!,
            onPartial: { _, _ in }
        )
        let aliyunInf = try #require(maybeAliyunInf)
        let infJSON = try #require(aliyunInf.buildInitialHandshakeJSONForTesting())
        let infObj = try #require(try JSONSerialization.jsonObject(with: Data(infJSON.utf8)) as? [String: Any])
        let payload = try #require(infObj["payload"] as? [String: Any])
        let params = try #require(payload["parameters"] as? [String: Any])
        let hints = try #require(params["language_hints"] as? [String])
        #expect(hints == ["yue"], "Must preserve 3-letter Cantonese code yue, got \(hints)")
        let vocab = try #require(params["vocabulary"] as? [String: Int])
        #expect(vocab["Voxt"] == 4)
        #expect(vocab["SGLang"] == 4)
        let input = try #require(payload["input"] as? [String: Any])
        let context = try #require(input["context"] as? [[String: Any]])
        #expect(!context.isEmpty)
        let firstContent = try #require((context.first?["content"] as? [[String: Any]])?.first)
        #expect(firstContent["type"] as? String == "input_text")
        let ctxText = try #require(firstContent["text"] as? String)
        #expect(ctxText.contains("Voice dictation benchmark notes"))

        // 5b. OpenAI Realtime VAD matches Go (threshold 0.45, prefix_padding_ms 250, silence_duration_ms 450)
        let openaiCfg = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "openai",
            speechEndpoint: "https://api.openai.com/v1/audio/transcriptions",
            speechModel: "gpt-4o-mini-transcribe",
            liveStreamingEnabled: true
        )
        let maybeOpenAI = KeyboardRealtimeStreamer(
            config: openaiCfg,
            apiKey: "sk-test",
            overrideURL: URL(string: "ws://127.0.0.1:1/ws")!,
            onPartial: { _, _ in }
        )
        let openai = try #require(maybeOpenAI)
        let openaiJSON = try #require(openai.buildInitialHandshakeJSONForTesting())
        let openaiObj = try #require(try JSONSerialization.jsonObject(with: Data(openaiJSON.utf8)) as? [String: Any])
        let oSession = try #require(openaiObj["session"] as? [String: Any])
        let oAudio = try #require(oSession["audio"] as? [String: Any])
        let oInput = try #require(oAudio["input"] as? [String: Any])
        let oVAD = try #require(oInput["turn_detection"] as? [String: Any])
        #expect(abs(((oVAD["threshold"] as? Double) ?? 0) - 0.45) < 0.001)
        #expect((oVAD["prefix_padding_ms"] as? Int) == 250)
        #expect((oVAD["silence_duration_ms"] as? Int) == 450)

        // 5c. Aliyun Realtime VAD & yue language match Go (threshold 0.35, silence_duration_ms 800, language yue)
        let aliyunRTCfg = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "aliyun",
            speechEndpoint: "wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
            speechModel: "qwen3-asr-flash-realtime",
            speechLanguage: "yue",
            liveStreamingEnabled: true
        )
        let maybeAliyunRT = KeyboardRealtimeStreamer(
            config: aliyunRTCfg,
            apiKey: "sk-test",
            overrideURL: URL(string: "ws://127.0.0.1:1/ws")!,
            onPartial: { _, _ in }
        )
        let aliyunRT = try #require(maybeAliyunRT)
        let rtJSON = try #require(aliyunRT.buildInitialHandshakeJSONForTesting())
        let rtObj = try #require(try JSONSerialization.jsonObject(with: Data(rtJSON.utf8)) as? [String: Any])
        let rtSession = try #require(rtObj["session"] as? [String: Any])
        let rtVAD = try #require(rtSession["turn_detection"] as? [String: Any])
        #expect(abs(((rtVAD["threshold"] as? Double) ?? 0) - 0.35) < 0.001)
        #expect((rtVAD["silence_duration_ms"] as? Int) == 800)
        let rtTx = try #require(rtSession["input_audio_transcription"] as? [String: Any])
        #expect(rtTx["language"] as? String == "yue")

        // 5d. ResolvedASRPlan drives KeyboardRealtimeStreamer target selection cleanly
        let core = VoxtCore()
        let aliyunHTTPPlan = try await core.resolveASRPlan(SpeechPlanRequest(
            preset: "aliyun",
            model: "qwen3-asr-flash",
            language: "zh"
        ))
        let httpCfg = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "aliyun",
            speechEndpoint: "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
            speechModel: "qwen3-asr-flash",
            liveStreamingEnabled: true,
            asrPlan: aliyunHTTPPlan
        )
        #expect(KeyboardRealtimeStreamer(config: httpCfg, apiKey: "sk-test", onPartial: { _, _ in }) == nil)

        let funPlan = try await core.resolveASRPlan(SpeechPlanRequest(
            preset: "aliyun",
            model: "fun-asr-realtime",
            language: "yue",
            prompt: "Technical discussion",
            terms: [Term(term: "Voxt"), Term(term: "SGLang")]
        ))
        let funCfg = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "aliyun",
            speechModel: "fun-asr-realtime",
            speechLanguage: "yue",
            dictionaryTerms: ["Voxt", "SGLang"],
            liveStreamingEnabled: true,
            asrPlan: funPlan
        )
        let maybeFun = KeyboardRealtimeStreamer(config: funCfg, apiKey: "sk-test", onPartial: { _, _ in })
        let funStreamer = try #require(maybeFun)
        #expect(funStreamer.protocolMode == .aliyunInference)
        let funJSON = try #require(funStreamer.buildInitialHandshakeJSONForTesting())
        let funObj = try #require(try JSONSerialization.jsonObject(with: Data(funJSON.utf8)) as? [String: Any])
        let funPayload = try #require(funObj["payload"] as? [String: Any])
        let funParams = try #require(funPayload["parameters"] as? [String: Any])
        #expect((funParams["language_hints"] as? [String]) == ["yue"])
        let funInput = try #require(funPayload["input"] as? [String: Any])
        let funCtx = try #require(funInput["context"] as? [[String: Any]])
        let funCtxText = try #require(((funCtx.first?["content"] as? [[String: Any]])?.first)?["text"] as? String)
        #expect(funCtxText.contains("Voxt"))
        #expect(funCtxText.contains("SGLang"))
    }

    // MARK: - 6. KeyboardDirectPipeline off-MainActor DSP, AAC, Plan & Window invariants

    @Test func keyboardDirectPipelineEnforcesOffMainActorDSPPlanAACAndBoundedWindow() throws {
        let pipelineURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .deletingLastPathComponent() // ios
            .appendingPathComponent("App/Keyboard/ExperimentalWebKit/KeyboardDirectPipeline.swift")
        let source = try String(contentsOf: pipelineURL, encoding: .utf8)

        // 1. finish() must dispatch via Task.detached (never inherit @MainActor via `self.inFlight = Task {`)
        #expect(source.contains("self.inFlight = Task.detached(priority: .userInitiated)"))
        #expect(!source.contains("self.inFlight = Task {"))

        // 2. Consumes ResolvedASRPlan fields across all providers
        #expect(source.contains("plan?.basic") || source.contains("plan.basic"))
        #expect(source.contains("plan?.languageHeader"))
        #expect(source.contains("plan?.postStripRegex"))
        #expect(source.contains("plan?.silenceSubstrings"))
        #expect(source.contains("plan?.restBaseURL"))
        #expect(source.contains("plan?.asrOptions"))
        #expect(source.contains("plan.batchCodec"))

        // 3. Uses hardware AudioCompressor & word-boundary-safe DictionaryAliasReplacer
        #expect(source.contains("AudioCompressor.compressPCM16ToM4A"))
        #expect(source.contains("DictionaryAliasReplacer.apply"))

        // 4. Bounds incremental LLM window to <= 600 chars
        #expect(source.contains("maxIncrementalWindowChars = 600"))
    }

    // MARK: - Helpers

    private func loadEvalPCM16(minSeconds: Double) -> Data {
        let targetBytes = Int(minSeconds * 16_000.0) * 2
        // Locate Voxt/testdata/eval relative to this test file:
        // Voxt/ios/VoxtKit/Tests/VoxtKitTests/ResolvedASRPlanAndAACTests.swift
        let evalDir = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .deletingLastPathComponent() // ios
            .deletingLastPathComponent() // Voxt
            .appendingPathComponent("testdata/eval", isDirectory: true)

        var seed = Data()
        if let files = try? FileManager.default.contentsOfDirectory(at: evalDir, includingPropertiesForKeys: nil) {
            for url in files.filter({ $0.pathExtension.lowercased() == "wav" }).sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                if let wav = try? Data(contentsOf: url), let pcm = extractWAVPCM16(wav), !pcm.isEmpty {
                    seed.append(pcm)
                    if seed.count >= targetBytes { break }
                }
            }
        }
        if seed.isEmpty {
            // Fallback synthetic speech-like 16 kHz PCM16 if eval directory is absent
            let totalSamples = targetBytes / 2
            var out = Data(count: totalSamples * 2)
            out.withUnsafeMutableBytes { raw in
                let ptr = raw.bindMemory(to: Int16.self)
                for i in 0..<totalSamples {
                    let t = Double(i) / 16_000.0
                    let s = 0.25 * sin(2 * .pi * 220 * t) + 0.15 * sin(2 * .pi * 440 * t)
                    ptr[i] = Int16(s * 32767.0).littleEndian
                }
            }
            return out
        }
        var repeated = Data(capacity: targetBytes + seed.count)
        while repeated.count < targetBytes {
            repeated.append(seed)
        }
        return repeated.prefix(targetBytes)
    }

    private func extractWAVPCM16(_ wav: Data) -> Data? {
        guard wav.count > 44, String(data: wav[0..<4], encoding: .ascii) == "RIFF" else { return nil }
        var offset = 12
        while offset + 8 <= wav.count {
            let chunkID = String(data: wav[offset..<(offset + 4)], encoding: .ascii)
            let size = Int(wav[offset + 4])
                | (Int(wav[offset + 5]) << 8)
                | (Int(wav[offset + 6]) << 16)
                | (Int(wav[offset + 7]) << 24)
            let dataStart = offset + 8
            if chunkID == "data", dataStart + size <= wav.count {
                return wav[dataStart..<(dataStart + size)]
            }
            offset = dataStart + max(0, size) + (size & 1)
        }
        return nil
    }
}
