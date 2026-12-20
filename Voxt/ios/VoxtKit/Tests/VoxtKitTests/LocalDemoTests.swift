#if canImport(VoxtLocal)
import Foundation
import Testing
import CryptoKit
@testable import VoxtKit
import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtLocal

/// The Go core, counting what the app asks of it.
final class CountingCore: CoreService, LocalProcessing, @unchecked Sendable {
    let base = VoxtCore()
    private let lock = NSLock()
    private(set) var methods: [String] = []
    private func note(_ m: String) { lock.withLock { methods.append(m) } }

    func prepare(_ r: ProcessRequest) async throws -> PrepareResult { note("process.prepare"); return try await base.prepare(r) }
    func finalize(_ r: FinalizeRequest) async throws -> ProcessResult { note("process.finalize"); return try await base.finalize(r) }
    func process(_ r: ProcessRequest) async throws -> ProcessResult { note("process"); return try await base.process(r) }
    func transcribe(_ r: SpeechRequest) async throws -> SpeechResult { note("speech.transcribe"); return try await base.transcribe(r) }
    func testProvider(_ p: CoreProvider) async throws -> TestResult { note("provider.test"); return try await base.testProvider(p) }
    func testSpeech(_ p: SpeechProvider) async throws -> TestResult { note("speech.test"); return try await base.testSpeech(p) }
    func presets() async throws -> [Preset] { try await base.presets() }
    func speechPresets() async throws -> [SpeechPreset] { try await base.speechPresets() }
    func languages() async throws -> [Language] { try await base.languages() }
    func cleanAudio(_ r: AudioCleanRequest) async throws -> AudioCleanResult { note("audio.clean"); return try await base.cleanAudio(r) }
    func warmup(_ r: WarmupRequest) async throws -> WarmupResult { note("warmup"); return try await base.warmup(r) }
    func streamStart(_ r: StreamStartRequest) async throws -> StreamStartResult { note("stream.start"); return try await base.streamStart(r) }
    func streamPush(_ r: StreamPushRequest) async throws -> StreamPushResult { note("stream.push"); return try await base.streamPush(r) }
    func streamFinish(_ r: StreamFinishRequest) async throws -> SpeechResult { note("stream.finish"); return try await base.streamFinish(r) }
    func streamCancel(_ r: StreamCancelRequest) async throws -> StreamCancelResult { note("stream.cancel"); return try await base.streamCancel(r) }
}

/// The demo's settings, from the JSON file VOXT_LOCAL_DEMO names (ios/day4/keyboard/demo.sh writes it).
struct DemoConfig: Decodable {
    var asr: String, clean: String, vocab: String, wav: String, out: String
    var id: String
    var cleanDecode: Bool?  // D1: load the 4B decode function too
    var verifySizes: [Int]?  // D1: verify on q8/q16/q32 graphs when the folder has them
    var expectOverflow: Bool?  // D2: the prompt is longer than the KV; the session must finish degraded and type the transcript
    var earlyCursor: Bool?  // M5 dual cursor: the early draft keeps its own cursor
    var earlyEvery: Double?  // M5: seconds between early transcripts (default 4)
    var earlyLater: Double?, earlyAfter: Double?  // ENG-018: wider spacing from `earlyAfter` seconds on
    var draftTokens: Int?  // M5: drafts per verify (default 16); 15 plus the current token fills a q16 graph
    var fitOutputToKV: Bool?  // D2: shrink the output to the KV left instead of refusing
    var asrDrafts: Bool?  // ASR drafts from earlier passes of a segment (default on)
    var waitForLiveStream: Bool?  // M2: a stop before the stream is ready waits for it (default off)
    var asrVerifySizes: [Int]?  // ENG-012: verify shapes the ASR package has besides q64 (e.g. [8])
    var switchesFile: String?  // ENG-014: with viaSettings, the app's switches.json for this run
    var earlyGate: [Double]?  // D: [minNewChars, quietSeconds, quietRMS, maxBacklog (ENG-008, optional)]; early clean-up only after a pause with new text
    var finalFirst: Bool?  // M2: skip early ASR passes still queued once the finish is asked for (default off)
    var systemPrompts: [String: String]?  // M4: "zh"/"en" -> a local file whose text replaces that template set's system prompt
    var dumpSystem: String?  // M4: write the system prompt the core built here (local only)
    var maxPromptTokens: Int?  // M4: every clean-up's prompt must be at most this long
    var eventDir: String?  // E2: app.jsonl and keyboard.jsonl event streams go here
    var insertDelayMs: Int?  // E2: the host takes this long per insert
    var viaSettings: Bool?
    var asrPrefillOnly: Bool?  // ENG-013: recognition through the prefill function only
    var stopBeforeCJK: Bool?  // B/C: the Settings switch, carried by the app's own requests
    var fixedTemplate: Bool?  // B/C: one template set for a mixed recording
    var partLanguage: Bool?  // C: each part with the template of its own language
    var rulesFile: String?  // B/C: the user's rules ("Your rules"), from a local file  // B2: load through LocalInstall's factory, keepMeaning from the settings
    var mainLanguage: String?, cleanup: Bool?, realTime: Bool?, keepMeaning: Bool?
    var chunkMs: Int?
    var decodeCap: Int?  // J2.4: ASR stops after this many tokens (no EOS), to drive the incomplete path end to end  // J2.4: the recorder hands out at most this much per read; -1: a random 10–300 ms each read
    var earlyPass: Bool?, reuseKV: Bool?, draft: Bool?, parts: Bool?
    var expectReused: Bool?  // relay.parts with one prompt language: some final part must come from a part cleaned while recording
    var repeats: Int?  // dictations in one process; the report times each, so the later ones run warm
    var cancelAfter: Double?  // C1: a cancelled cycle records this many seconds first (real time), so parts kept while recording exist
    var cycle: [String]?, cycles: Int?, cancelEvery: Int?  // J7.3: one process, many dictations over these files; every Nth cancelled mid-recording
    var cancelFirst: String?  // "recording" or "processing": one dictation cancelled there before the timed ones; it must type nothing
}

/// J3 without weights: the Go core's real parts, a fixed 4B answer, the release rules in between.
@Suite struct LocalReleaseTests {
    func run(_ speech: String, answer: String, keepMeaning: Bool) async throws -> ProcessResult {
        let core = VoxtCore()
        let req = ProcessRequest(task: "transcribe", text: speech, mainLanguage: "zh", feature: CoreFeature(cleanup: true), provider: CoreProvider(preset: "custom"))
        let prep = try await core.prepare(req)
        let parts = try #require(prep.parts)
        let answers = parts.map { LocalCleanupModel.release(LocalAnswer(text: answer, finishReason: "stop"), user: $0[1].content, keepMeaning: keepMeaning) }
        return try await core.finalize(FinalizeRequest(request: req, digest: prep.digest!, answers: answers))
    }

    // The old path inserts the model's pick between two options; with keepMeaning the part is kept as recognised.
    @Test func aDroppedQuestionKeepsThePart() async throws {
        let speech = "哎，对了，这家店在共和路还是南京路哈？我想想啊，是在岔口那边三层吧。"
        let picked = "<output>这家店在南京路，岔口那边三层。</output>"
        let old = try await run(speech, answer: picked, keepMeaning: false)
        #expect(old.text == "这家店在南京路，岔口那边三层。" && old.degraded != true)
        let new = try await run(speech, answer: picked, keepMeaning: true)
        #expect(new.text == speech && new.degraded == true && (new.warning ?? "").contains("question dropped"))
    }

    // A filler question the answer rightly drops must not fall back.
    // B4 436: a correction spoken right after a segment cut must reopen the previous segment; a bare "oh no" must not.
    @Test func aSpokenCorrectionAfterACutIsSeen() {
        #expect(DictationCleanup.hasCue("Oh no, it was fifteen dollars.") && DictationCleanup.hasCue("no, that's Tuesday"))
        #expect(!DictationCleanup.hasCue("Oh no.") && !DictationCleanup.hasCue("there is no way it was late"))
    }

    @Test func aDroppedFillerQuestionIsKept() async throws {
        let speech = "我觉得预算得再加一点，怎么说呢？增加十个百分点吧。"
        let new = try await run(speech, answer: "<output>我觉得预算得再加一点，增加十个百分点。</output>", keepMeaning: true)
        #expect(new.text == "我觉得预算得再加一点，增加十个百分点。" && new.degraded != true)
    }

    // The release rules run with keepMeaning off too: a changed card number keeps its part.
    @Test func changedDigitsKeepThePart() async throws {
        let speech = "卡号是六二二九七四六幺零三五。"
        let new = try await run(speech, answer: "<output>卡号是6229746103。</output>", keepMeaning: false)
        #expect(new.text == speech && new.degraded == true)
    }

    /// MEAS-05 through the real Go core: an answer of the same length with one digit changed is refused and reads as
    /// rejected; the same answer with the digits kept reads as adopted. Length alone never decides.
    @Test func aSameLengthAnswerWithOtherDigitsIsNotAdopted() async throws {
        struct Released: LocalLanguageModel {
            let text: String
            func answer(_ m: [CoreMessage]) async throws -> LocalAnswer {
                LocalCleanupModel.release(LocalAnswer(text: text, finishReason: "stop"), user: m[1].content, keepMeaning: true)
            }
        }
        let speech = "卡号是6229746103。"
        let req = ProcessRequest(task: "transcribe", text: speech, mainLanguage: "zh", feature: CoreFeature(cleanup: true), provider: CoreProvider(preset: "custom"))
        let changed = "<output>卡号是6229746104。</output>", kept = "<output>卡号是6229746103。</output>"
        #expect(changed.count == kept.count)
        let bad = try await LocalProcessCore(base: VoxtCore(), model: Released(text: changed)).process(req)
        let good = try await LocalProcessCore(base: VoxtCore(), model: Released(text: kept)).process(req)
        #expect(bad.local?.source == "rejected" && bad.text == speech, "\(bad)")
        #expect(good.local?.source == "adopted", "\(good)")
    }
}

/// One dictation through the local path, with real models: the keyboard presses and releases, the app's
/// keyboard session records a WAV at its own speed, the on-device ASR transcribes it while it plays, the Go core
/// prepares the clean-up, the 4B answers, the Go core finishes it, and the keyboard types the result into a test field.
/// Skipped unless VOXT_LOCAL_DEMO is set.
@MainActor @Suite(.serialized) struct LocalDemoTests {
    @Test func dictationThroughLocalModels() async throws {
        guard let path = ProcessInfo.processInfo.environment["VOXT_LOCAL_DEMO"] else { return }
        let config = try JSONDecoder().decode(DemoConfig.self, from: Data(contentsOf: URL(fileURLWithPath: path)))
        let loadStart = Date()
        var partLoads: [[String: Any]] = []  // MEM-02: each Core ML part's load time and the footprint after it
        var stream: [[String: Any]] = []  // ENG-015: each early recognition and early clean-up, against the audio so far
        CoreMLDecoder.trace = { line in
            let w = line.split(separator: " ")
            if w.first == "stream", w.count == 4, let upto = Int(w[2].dropFirst(5)), let fed = Int(w[3].dropFirst(4)) {
                stream.append(["kind": String(w[1]), "upto_s": Double(upto) / 16_000, "fed_s": Double(fed) / 16_000])
                return
            }
            guard w.first == "load", w.count >= 5, let ms = Int(w[3]) else { return }
            partLoads.append(["part": String(w[1]), "function": String(w[2]), "ms": ms, "footprint_mb": footprintMB()])
        }
        defer { CoreMLDecoder.trace = nil }
        var viaFactory: LocalCleanupModel?, viaModels: LocalModels?
        if config.viaSettings == true {
            // The app's path: a Models folder, LocalInstall.register, the settings' switch read by the factory.
            let folder = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-models-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            for (name, path) in [("qasr06am", config.asr), ("coreml-4b-am", config.clean), ("q4b.gguf", config.vocab)] {
                try FileManager.default.createSymbolicLink(at: folder.appendingPathComponent(name), withDestinationURL: URL(fileURLWithPath: path))
            }
            if let f = config.switchesFile {
                try FileManager.default.createSymbolicLink(at: folder.appendingPathComponent("switches.json"), withDestinationURL: URL(fileURLWithPath: f))
            }
            LocalInstall.register(models: folder)
            var speech = AppSettings.Speech()
            speech.engine = .local
            speech.localKeepMeaning = config.keepMeaning ?? false
            speech.localCleanup = config.cleanup ?? true  // D6: off loads recognition only
            let loaded = try LocalEngines.factory!(speech)
            viaModels = (loaded.speech as? LocalSpeechEngine)?.models
            viaFactory = loaded.cleanup as? LocalCleanupModel
        }
        let models = try viaModels ?? LocalModels(asr: URL(fileURLWithPath: config.asr), clean: URL(fileURLWithPath: config.clean), vocab: config.vocab,
                                     draftTokens: config.draftTokens ?? 16, cleanDecode: config.cleanDecode ?? false, verifySizes: config.verifySizes ?? [], fitOutputToKV: config.fitOutputToKV ?? false, asrPrefillOnly: config.asrPrefillOnly ?? false)
        models.asrDrafts = config.asrDrafts ?? true
        models.clean?.earlyCursor = config.earlyCursor ?? false
        if config.viaSettings != true {  // ENG-017: through the app, switches.json sets these; the run must not override them
            models.earlyEverySeconds = config.earlyEvery ?? 4
            models.earlyLaterSeconds = config.earlyLater ?? 0; models.earlyAfterSeconds = config.earlyAfter ?? 0
            models.finalFirst = config.finalFirst ?? false
            if let g = config.earlyGate, g.count >= 3 { models.earlyGate = (Int(g[0]), g[1], Float(g[2]), g.count > 3 ? Int(g[3]) : 0) }
        }
        if config.viaSettings == true, let s = LocalInstall.effective {
            #expect(models.earlyEverySeconds == s.earlyEverySeconds && models.finalFirst == s.finalFirst, "the app's switches reach the run")
        }
        if let v = config.asrVerifySizes { models.asr.decoder.verifySizes = v }  // ENG-012: small ASR verify shapes
        if config.systemPrompts != nil || config.dumpSystem != nil {
            let files = (config.systemPrompts ?? [:]).compactMapValues { try? String(contentsOfFile: $0, encoding: .utf8) }
            let dump = config.dumpSystem
            models.systemPrompt = { original in
                let zh = original.unicodeScalars.contains { (0x4E00...0x9FFF).contains($0.value) }
                if let dump { try? original.write(toFile: dump + (zh ? ".zh" : ".en"), atomically: true, encoding: .utf8) }
                return files[zh ? "zh" : "en"] ?? original
            }
        }
        CoreMLDecoder.calls = []
        defer { CoreMLDecoder.calls = nil }
        if config.viaSettings == true, config.cleanup ?? true {  // the app attaches the 4B after recognition (APP-02): measure once it is there
            let until = Date().addingTimeInterval(600)
            while models.clean == nil, Date() < until { try await Task.sleep(for: .milliseconds(50)) }
            #expect(models.clean != nil, "the 4B did not attach within 600 s")
        }
        let loadS = Date().timeIntervalSince(loadStart)
        let afterLoadMB = footprintMB(), loadPeakMB = footprintMB(peak: true)  // M4: what loading left, then the peak (read last, so it covers the first)
        #expect(afterLoadMB > 0 && loadPeakMB >= afterLoadMB, "the load peak \(loadPeakMB) MB is below the footprint after loading \(afterLoadMB) MB")
        if config.viaSettings != true { models.relay = .init(earlyPass: config.earlyPass ?? false, reuseKV: config.reuseKV ?? false, draft: config.draft ?? false, parts: config.parts ?? false) }
        let base = CountingCore()
        let recorder = FileAudioRecorder(url: URL(fileURLWithPath: config.wav))
        recorder.realTime = config.realTime ?? true
        QwenASR.decodeCap = config.decodeCap ?? Int.max
        defer { QwenASR.decodeCap = .max }
        if let ms = config.chunkMs { recorder.chunk = ms < 0 ? { Int.random(in: 160...4_800) } : { ms * 16 } }
        var model = viaFactory ?? LocalCleanupModel(models: models)
        if viaFactory == nil { model.keepMeaning = config.keepMeaning ?? false }
        let keys = MemoryKeyStore([:])
        var env = SessionEnvironment(core: LocalProcessCore(base: base, model: model),
                                     recorder: recorder, keys: keys, history: HistoryStore(directory: scratchDirectory()),
                                     speech: { _, _ in LocalSpeechEngine(models: models) }, microphoneAllowed: { true })
        let takes = config.decodeCap == nil ? nil : TakeStore(directory: scratchDirectory())
        env.takes = takes
        env.waitForLiveStream = config.waitForLiveStream ?? false
        var settings = AppSettings()
        settings.general.mainLanguage = config.mainLanguage ?? ""
        settings.transcribe.cleanup = config.cleanup ?? true
        if let stop = config.stopBeforeCJK {
            settings.speech.engine = .local  // the switch is read with the local engine only
            settings.speech.localStopBeforeCJK = stop
        }
        if let fixed = config.fixedTemplate {
            settings.speech.engine = .local
            settings.speech.localFixedTemplate = fixed
        }
        if let part = config.partLanguage {
            settings.speech.engine = .local
            settings.speech.localPartLanguage = part
        }
        if let rules = config.rulesFile { settings.transcribe.prompt = try String(contentsOfFile: rules, encoding: .utf8) }
        let fixed = settings
        // The app's own request for the text so far, so the early pass sends what the final clean-up will.
        if config.viaSettings == true { _ = LocalSwitchCore(base: base, settings: { fixed }) } else {
        models.earlyMessages = { text in
            let req = VoiceSession.request(feature: .transcribe, speech: text, source: "", turns: [], settings: fixed, keys: keys)
            // with relay.parts the other parts are cleaned and kept apart, so the early pass works on the last one
            guard let parts = try? await base.base.prepare(req).parts, parts.count == 1 || models.relay.parts else { return nil }
            return parts.last
        }
        }
        if config.viaSettings != true {  // with viaSettings the app's own parts request (LocalSwitchCore) is used
        models.earlyParts = { text in
            let req = VoiceSession.request(feature: .transcribe, speech: text, source: "", turns: [], settings: fixed, keys: keys)
            return try? await base.base.prepare(req).parts
        }
        }
        let session = VoiceSession(environment: env, feature: .transcribe, settings: { settings })
        let channel = testChannel()
        let host = DictationHost(channel: channel, session: session, microphone: recorder, microphoneAllowed: { true },
                                 describe: { "\($0)" })
        await host.activate()
        defer { host.end() }
        let input = FakeInput()
        let keyboard = KeyboardModel(channel: channel, input: input, openApp: { _ in })
        if let d = config.eventDir {
            host.eventStream = EventStream(url: URL(fileURLWithPath: d).appendingPathComponent("app.jsonl"))
            keyboard.eventStream = EventStream(url: URL(fileURLWithPath: d).appendingPathComponent("keyboard.jsonl"))
        }
        input.insertDelay = Double(config.insertDelayMs ?? 0) / 1000

        let seconds = Double(try FileAudioRecorder.loadPCM16MonoWAV(from: URL(fileURLWithPath: config.wav)).count) / 16_000
        var cancelled: [String: Any] = [:]
        if let at = config.cancelFirst {
            keyboard.press()
            host.handleCommand()
            await waitUntil(seconds: 10) { session.state == .recording }
            keyboard.release()
            try await Task.sleep(for: .seconds(recorder.realTime ? seconds / 2 : 0.2))
            if at == "processing" {
                keyboard.release()
                host.handleCommand()
                await waitUntil(seconds: 30) { session.state != .recording }
                keyboard.cancelProcessing()
            } else {
                keyboard.cancel()
            }
            host.handleCommand()
            let t0 = Date()
            await waitUntil(seconds: 60) { !session.isBusy }
            cancelled = ["at": at, "state": "\(session.state)", "settle_s": Date().timeIntervalSince(t0), "typed": input.typed.count]
            #expect(input.typed.isEmpty, "a cancelled dictation typed text")
            keyboard.refresh()
        }
        var waits: [Double] = []
        for _ in 0..<max(1, config.repeats ?? 1) {
            keyboard.press()
            host.handleCommand()
            await waitUntil(seconds: 10) { session.state == .recording }
            keyboard.release()
            if recorder.realTime { try await Task.sleep(for: .seconds(seconds + 0.25)) }
            let stop = Date()
            keyboard.release() // the tap that finishes
            host.handleCommand()
            await waitUntil(seconds: 300) { !session.isBusy }
            waits.append(Date().timeIntervalSince(stop))
            keyboard.refresh()
        }
        var cycleReport: [String: Any] = [:]
        if let files = config.cycle, !files.isEmpty {
            var first: [String: [String]] = [:], diffs: [[String: Any]] = [], stale = 0, asrOnly = 0, done = 0, cancels = 0, footprints: [Double] = [], cycleWaits: [Double] = []
            var marks: [[String: Any]] = []
            let loopStart = Date()
            for i in 0..<(config.cycles ?? 100) {
                recorder.url = URL(fileURLWithPath: files[i % files.count])
                let typedBefore = input.typed.count
                var cycleWait = -1.0
                keyboard.press()
                host.handleCommand()
                await waitUntil(seconds: 10) { session.state == .recording }
                keyboard.release()
                if let k = config.cancelEvery, i % k == k - 1 {
                    if let wait = config.cancelAfter { try await Task.sleep(nanoseconds: UInt64(wait * 1e9)) }
                    keyboard.cancel()
                    host.handleCommand()
                    await waitUntil(seconds: 60) { !session.isBusy }
                    #expect(input.typed.count == typedBefore, "cycle \(i): a cancelled dictation typed text")
                    cancels += 1
                } else {
                    if recorder.realTime {  // speak the whole file before the finishing tap
                        let n = try FileAudioRecorder.loadPCM16MonoWAV(from: recorder.url).count
                        try await Task.sleep(for: .seconds(Double(n) / 16_000 + 0.25))
                    }
                    let t0 = Date()
                    keyboard.release()
                    host.handleCommand()
                    await waitUntil(seconds: 300) { !session.isBusy }
                    cycleWait = Date().timeIntervalSince(t0)
                    cycleWaits.append(cycleWait)
                    #expect(session.state == .done, "cycle \(i): \(session.state)")
                    done += 1
                }
                keyboard.refresh()  // the keyboard inserts on refresh
                if session.state == .done, input.typed.count > typedBefore {  // M2: ASR, clean-up and typed text, each on its own
                    let f = files[i % files.count], now = [session.speech, session.result, input.typed.last!]
                    if let r = first[f] {
                        if var d = Self.roundDiff(first: r, now: now) {
                            if d["result_same"] as? Bool == false { stale += 1 } else if d["asr_same"] as? Bool == false { asrOnly += 1 }
                            d["cycle"] = i; d["file"] = i % files.count
                            diffs.append(d)
                            // texts go to a local file next to the report, never into the report
                            try? ([String(i)] + r + now).joined(separator: "\n").write(toFile: config.out + ".diff\(i)", atomically: true, encoding: .utf8)
                        }
                    } else { first[f] = now }
                }
                #expect(input.typed.count == typedBefore + (session.state == .done && i % (config.cancelEvery ?? Int.max) != (config.cancelEvery ?? 0) - 1 ? 1 : 0), "cycle \(i)")
                footprints.append(footprintMB())
                marks.append(["cycle": i, "file": i % files.count, "wait": cycleWait, "cancelled": config.cancelEvery.map { i % $0 == $0 - 1 } ?? false,
                              "footprint_mb": footprints.last!, "t": Date().timeIntervalSince(loopStart), "final_input": models.lastFinal])
                models.lastFinal = [:]  // a cycle that skips both final paths shows up empty, not with the cycle before
            }
            let sorted = cycleWaits.sorted()
            cycleReport = ["cycles": config.cycles ?? 100, "done": done, "cancelled": cancels, "differs_from_first_of_same_file": stale, "asr_differs_result_same": asrOnly, "diffs": diffs, "marks": marks,
                           "result_sha": first.mapValues { String(SHA256.hash(data: Data($0[1].utf8)).map { String(format: "%02x", $0) }.joined().prefix(12)) }
                               .reduce(into: [String: String]()) { $0[String(files.firstIndex(of: $1.key)!)] = $1.value },
                           "footprint_mb_first_last_max": [footprints.first!, footprints.last!, footprints.max()!],
                           "footprint_mb_by_10": stride(from: 0, to: footprints.count, by: 10).map { footprints[$0] },
                           "wait_p50_max": [sorted[sorted.count / 2], sorted.last!]]
            // M2: each cycle names the recognition path its final text took, so a changed result can be traced to it
            #expect(marks.allSatisfy { $0["cancelled"] as? Bool == true || ($0["final_input"] as? [String: Any])?["path"] != nil }, "a cycle without its final path")
            if config.waitForLiveStream == true {
                #expect(marks.allSatisfy { ($0["final_input"] as? [String: Any])?["path"] as? String == "stream" }, "waitForLiveStream: a cycle took the whole-recording path")
            }
            #expect(stale == 0, "a result changed for the same file: stale text or state carried over")
        }
        let doneS = waits.last!
        let calls = await models.callCounts()

        let report: [String: Any] = [
            "id": config.id, "audio_s": seconds, "real_time": recorder.realTime, "chunk_ms": config.chunkMs ?? 0, "load_s": loadS, "part_loads": partLoads, "stream": stream, "memory_mb": ["load_peak": loadPeakMB, "after_load": afterLoadMB, "run_peak": footprintMB(peak: true), "end": footprintMB()],
            "state": "\(session.state)", "wait_after_stop_s": doneS, "waits": waits,
            "speech_chars": session.speech.count, "result_chars": session.result.count,
            "typed": input.typed.count, "field_matches_result": input.typed.last == session.result,
            "keep_meaning": model.keepMeaning, "degraded": session.warning.isEmpty ? NSNull() : session.warning as Any,
            "asr_early": calls.early, "prompt_tokens": models.promptTokens, "drafts": ["drafted": models.drafts.drafted, "accepted": models.drafts.accepted], "part_misses": models.partMisses, "early_gate": models.earlyGateCounts, "late_early": ["ran": models.lateEarly.ran, "skipped": models.lateEarly.skipped], "asr_final": calls.final, "clean_calls": calls.clean, "early_cleans": calls.earlyClean,
            "relay": [models.relay.earlyPass, models.relay.reuseKV, models.relay.draft, models.relay.parts],
            "reused_parts": await models.reusedCount(),
            "live_config_requested": models.liveConfig.requested, "live_config_effective": models.liveConfig.effective,
            "core_methods": base.methods, "result_id": channel.state()?.resultID ?? -1,
            "clean_loaded": models.clean != nil,
            "decoder_calls": decoderCallSummary(CoreMLDecoder.calls ?? []),
            "cancelled_first": cancelled.isEmpty ? NSNull() : cancelled as Any,
            "cycle": cycleReport.isEmpty ? NSNull() : cycleReport as Any,
            "kept_takes": takes.map { $0.takes().map { [$0.status.rawValue, (try? takes!.recording($0.id).samples.count) ?? -1] as [Any] } } as Any? ?? NSNull(),
        ]
        let line = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
        try line.write(to: URL(fileURLWithPath: config.out))
        // Text stays out of the report; it goes to a separate local file the demo prints and never commits.
        try "\(session.speech)\n---\n\(input.text)\n".write(toFile: config.out + ".text", atomically: true, encoding: .utf8)

        if config.decodeCap != nil {  // J2.4: an incomplete transcript inserts nothing, cleans nothing, and the recording is kept whole
            #expect(input.typed.isEmpty && calls.clean == 0, "typed \(input.typed.count), clean-ups \(calls.clean)")
            let kept = takes!.takes()
            #expect(kept.count == 1 && kept[0].status == .failed)
            #expect(Double(kept.first.flatMap { try? takes!.recording($0.id).samples.count } ?? 0) >= (seconds - 0.5) * 16_000, "the kept recording is short")
            return
        }
        #expect(session.state == .done)
        if config.cycle == nil { #expect(input.typed == Array(repeating: session.result, count: waits.count)) }
        let local: Set = ["process.prepare", "process.finalize", "audio.clean"]
        #expect(Set(base.methods).isSubset(of: local), "a call that may reach the network: \(base.methods)")
        #expect(settings.transcribe.cleanup ? calls.clean >= 1 : calls.clean == 0)
        if config.expectOverflow == true {
            #expect(session.state == .done && session.warning.contains("TooLong") && session.result == session.speech && input.typed.last == session.result,
                    "over-long prompt: \(session.state), warning \(session.warning)")
        } else if config.cleanDecode == true, config.draft != false {
            #expect(Self.draftsOK(drafted: models.drafts.drafted, accepted: models.drafts.accepted, audioSeconds: seconds), "drafts \(models.drafts), audio_s \(seconds)")
        }
        if config.draftTokens == 15, config.verifySizes?.contains(16) == true {
            #expect((CoreMLDecoder.calls ?? []).contains { $0.asked == "verify" && $0.rows == 16 }, "K=15 with q16 loaded: no verify ran on the q16 graph")
        }
        if let cap = config.maxPromptTokens {
            #expect(!models.promptTokens.isEmpty && models.promptTokens.allSatisfy { $0 <= cap }, "a clean-up prompt over \(cap) tokens: \(models.promptTokens)")
        }
        #expect(!(models.finalFirst) || models.lateEarly.ran == 0, "finalFirst: an early pass ran after the finish was asked for")
        if !models.liveConfig.effective.isEmpty {
            #expect(models.liveConfig.effective["every_s"] as? Double == models.earlyEverySeconds, "early transcripts every \(models.liveConfig.effective["every_s"] ?? "-") s")
        }
        #expect(models.liveConfig.effective["asr_spec"] as? Bool == models.asrDrafts, "the live ASR runs the asrDrafts choice")
        #expect(NSDictionary(dictionary: models.liveConfig.requested) == NSDictionary(dictionary: models.liveConfig.effective)
                && !models.liveConfig.effective.isEmpty, "live transcript config: asked \(models.liveConfig.requested), ran \(models.liveConfig.effective)")
        if config.chunkMs != nil && recorder.realTime && config.cycle == nil {  // J2.4: small reads keep up, early transcripts every ~4 s
            #expect(Double(calls.early) >= seconds / 8, "only \(calls.early) early transcripts in \(seconds) s of audio")
        }
        if config.expectReused == true { #expect(await models.reusedCount() > 0, "no final part reused a part cleaned while recording") }
        // the early pass cleans while recording on any long take; relay.parts only when the request has several parts
        if models.relay.earlyPass { #expect(calls.earlyClean > 0 || seconds < 8, "early clean-ups: \(calls.earlyClean)") }
        if !models.relay.earlyPass && !models.relay.parts { #expect(calls.earlyClean == 0, "early clean-ups: \(calls.earlyClean)") }
    }
}
/// Physical footprint of this process in MB (what iOS counts against the app's limit).
func footprintMB(peak: Bool = false) -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) } }
    guard kr == KERN_SUCCESS else { return -1 }
    return (peak ? Double(info.ledger_phys_footprint_peak) : Double(info.phys_footprint)) / 1e6
}
/// D1: model calls grouped by what was asked, the function that ran, its physical rows and the rows that carried tokens.
func decoderCallSummary(_ calls: [CoreMLDecoder.Call]) -> [[String: Any]] {
    var groups: [String: (n: Int, ms: Double, prep: Double, predict: Double, c: CoreMLDecoder.Call)] = [:]
    for c in calls {
        let k = "\(c.model)|\(c.asked)|\(c.function)|\(c.rows)|\(c.valid)"
        let g = groups[k] ?? (0, 0, 0, 0, c)
        groups[k] = (g.n + 1, g.ms + c.ms, g.prep + c.prepMs, g.predict + c.predictMs, c)
    }
    return groups.keys.sorted().map { k in
        let g = groups[k]!
        return ["model": g.c.model, "asked": g.c.asked, "function": g.c.function, "rows": g.c.rows, "valid": g.c.valid, "calls": g.n, "ms": (g.ms * 10).rounded() / 10,
                "prep_ms": (g.prep * 10).rounded() / 10, "predict_ms": (g.predict * 10).rounded() / 10]
    }
}

extension LocalDemoTests {
    /// M2: which of [ASR, clean-up, typed] differ from the first take of the same file; nil when none does.
    nonisolated static func roundDiff(first: [String], now: [String]) -> [String: Any]? {
        guard first != now else { return nil }
        return ["asr_same": first[0] == now[0], "result_same": first[1] == now[1], "typed_same": first[2] == now[2]]
    }

    /// Very short clips (< 4 s with < 16 drafted tokens) may accept 0 drafts; longer clips with drafting enabled must accept >= 1.
    nonisolated static func draftsOK(drafted: Int, accepted: Int, audioSeconds: Double) -> Bool {
        guard accepted >= 0, accepted <= drafted else { return false }
        if audioSeconds < 4, drafted < 16 { return true }
        return accepted > 0
    }
}

struct DraftsAssertionTests {
    /// Very short clips (e.g. 3 s C2 item 0 with drafted=2/8, accepted=0) pass; broken drafting on longer clips fails.
    @Test func shortOutputsAllowZeroAcceptedDrafts() {
        #expect(LocalDemoTests.draftsOK(drafted: 0, accepted: 0, audioSeconds: 3.0))
        #expect(LocalDemoTests.draftsOK(drafted: 2, accepted: 0, audioSeconds: 3.04))
        #expect(LocalDemoTests.draftsOK(drafted: 8, accepted: 0, audioSeconds: 3.04))
        #expect(!LocalDemoTests.draftsOK(drafted: 0, accepted: 0, audioSeconds: 10.0))
        #expect(!LocalDemoTests.draftsOK(drafted: 20, accepted: 0, audioSeconds: 10.0))
        #expect(!LocalDemoTests.draftsOK(drafted: 10, accepted: 11, audioSeconds: 10.0))
        #expect(LocalDemoTests.draftsOK(drafted: 40, accepted: 15, audioSeconds: 5.05))
    }
}

struct RoundDiffTests {
    /// The counterexample the old loop missed: the transcript changes, the clean-up and the typed text do not.
    @Test func asrChangesFinalDoesNot() {
        #expect(LocalDemoTests.roundDiff(first: ["a", "X", "X"], now: ["a", "X", "X"]) == nil)
        let d = LocalDemoTests.roundDiff(first: ["a", "X", "X"], now: ["b", "X", "X"])
        #expect(d?["asr_same"] as? Bool == false && d?["result_same"] as? Bool == true && d?["typed_same"] as? Bool == true)
        let t = LocalDemoTests.roundDiff(first: ["a", "X", "X"], now: ["a", "X", "Y"])
        #expect(t?["result_same"] as? Bool == true && t?["typed_same"] as? Bool == false)
    }
}
/// B2 (QUAL-03): what the product guard types for each pair {id, input, output} in VOXT_FALLBACK_PAIRS, written as
/// JSON lines to VOXT_FALLBACK_OUT, built from the current sources (a saved binary went stale). Skipped unless set.
@Test func fallbackCheckOverPairs() throws {
    let env = ProcessInfo.processInfo.environment
    guard let pairs = env["VOXT_FALLBACK_PAIRS"], let out = env["VOXT_FALLBACK_OUT"] else { return }
    var lines: [String] = []
    for line in try String(contentsOfFile: pairs, encoding: .utf8).split(separator: "\n") {
        let j = try JSONSerialization.jsonObject(with: Data(line.utf8)) as! [String: Any]
        let i = j["input"] as! String, o = j["output"] as! String
        let (ans, why) = Dictation.insertText(o, input: i, keepMeaning: true)
        let plain = DigitRuns.written(i)
        let (_, plainWhy) = Dictation.insertText(plain, input: i, keepMeaning: true)
        let row: [String: Any] = ["id": j["id"]!, "refused": why ?? NSNull(), "typed": ans == nil ? "plain" : "answer",
                                  "plain_refused": plainWhy ?? NSNull(), "plain_same_as_answer": ans == plain]
        lines.append(String(decoding: try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys]), as: UTF8.self))
    }
    try (lines.joined(separator: "\n") + "\n").write(toFile: out, atomically: true, encoding: .utf8)
}
#endif
