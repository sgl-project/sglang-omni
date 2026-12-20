import Foundation
import Testing
import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

/// A core that records which path Dictation took: the remote model call (process) or the local one (prepare and
/// finalize, with the answers the local model gave).
final class RoutingCore: CoreService, LocalProcessing, @unchecked Sendable {
    private let lock = NSLock()
    private var log: [String] = []
    private var finalized: [[LocalAnswer]] = []
    var degraded = false  // the Go core kept a part as recognised
    var noModel = false  // prepare answers without parts
    var calls: [String] { lock.withLock { log } }
    var answers: [[LocalAnswer]] { lock.withLock { finalized } }

    func process(_ request: ProcessRequest) async throws -> ProcessResult {
        lock.withLock { log.append("process") }
        return ProcessResult(text: "remote", latencyMillis: 1)
    }
    func prepare(_ request: ProcessRequest) async throws -> PrepareResult {
        lock.withLock { log.append("prepare") }
        if noModel { return PrepareResult(result: ProcessResult(text: "x", latencyMillis: 1)) }
        return try JSONDecoder().decode(PrepareResult.self, from: Data(#"{"parts": [[{"role": "user", "content": "x"}]], "digest": "d"}"#.utf8))
    }
    func finalize(_ request: FinalizeRequest) async throws -> ProcessResult {
        lock.withLock { log.append("finalize"); finalized.append(request.answers) }
        return ProcessResult(text: request.answers.first?.text ?? "", degraded: degraded ? true : nil, latencyMillis: 1)
    }
    func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { SpeechResult(text: "remote", latencyMillis: 1) }
    func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func presets() async throws -> [Preset] { [] }
    func speechPresets() async throws -> [SpeechPreset] { [] }
    func languages() async throws -> [Language] { [] }
}

struct CountingModel: LocalLanguageModel {
    let count = Counter()
    func answer(_ messages: [CoreMessage]) async throws -> LocalAnswer {
        count.add()
        return LocalAnswer(text: "cleaned", finishReason: "stop")
    }
}

final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var n = 0
    func add() { lock.withLock { n += 1 } }
    var value: Int { lock.withLock { n } }
}

struct NamedSpeech: SpeechEngine {
    let name: String
    func transcribe(_ input: SpeechInput) async throws -> String { name }
}

@Suite(.serialized) struct LocalEnginesTests {
    func settings(_ engine: SpeechEngineKind, cleanup: Bool = true) -> AppSettings {
        var s = AppSettings()
        s.speech.engine = engine
        s.speech.localCleanup = cleanup
        return s
    }
    func request() throws -> ProcessRequest {
        ProcessRequest(task: "transcribe", text: "hi", mainLanguage: "en", feature: CoreFeature(cleanup: true), provider: CoreProvider(preset: "custom"))
    }

    /// ENG-014: the switch core offers the app's own early request, the part the core prepares for the text so far.
    @Test func theSwitchCoreOffersTheEarlyRequest() async throws {
        let core = RoutingCore()
        _ = LocalSwitchCore(base: core, settings: { self.settings(.local) })
        let parts = await LocalEngines.earlyParts?("so far")
        #expect(parts?.last?.first?.content == "x" && core.calls == ["prepare"])
    }

    /// APP-05: the route is the session's snapshot; switching to local (or back) while a request processes does not move it.
    @Test func aSwitchWhileProcessingDoesNotRerouteTheRequest() async throws {
        LocalEngines.factory = nil
        let core = RoutingCore()
        let routed = LocalSwitchCore(base: core, settings: { self.settings(.local) })  // the user switched to local meanwhile
        let out = try await LocalSwitchCore.$speech.withValue(self.settings(.remote).speech) { try await routed.process(try request()) }
        #expect(out.text == "remote" && core.calls == ["process"])
        await #expect(throws: LocalEngineError.notInThisBuild) {
            try await LocalSwitchCore.$speech.withValue(self.settings(.local).speech) { try await routed.process(try request()) }
        }
    }

    @Test func withoutTheLocalBuildTheLocalChoiceFailsAndNothingGoesRemote() async throws {
        LocalEngines.factory = nil
        let core = RoutingCore()
        let routed = LocalSwitchCore(base: core, settings: { self.settings(.local) })
        await #expect(throws: LocalEngineError.notInThisBuild) { try await routed.process(try request()) }
        #expect(core.calls.isEmpty)
        let engine = SessionEnvironment.speechEngine(core: core, scratch: scratchDirectory())(settings(.local), MemoryKeyStore([:]))
        let input = SpeechInput(recording: Recording(samples: [0]), language: nil, terms: [])
        await #expect(throws: LocalEngineError.notInThisBuild) { try await engine.transcribe(input) }
    }

    /// On a phone the first load takes minutes; starting a recording must not wait for it on the main thread.
    @MainActor @Test func choosingTheEngineDoesNotWaitForTheLoad() async throws {
        LocalEngines.factory = { _ in
            Thread.sleep(forTimeInterval: 1)
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil)
        }
        defer { LocalEngines.factory = nil }
        let start = Date()
        let engine = LocalEngines.speech(settings(.local).speech)
        #expect(Date().timeIntervalSince(start) < 0.5, "the caller waited for the load")
        let input = SpeechInput(recording: Recording(samples: [0]), language: nil, terms: [])
        #expect(try await engine.transcribe(input) == "local")
        #expect(Date().timeIntervalSince(start) >= 1)
    }

    /// Choosing the local models (or opening the app with them chosen) starts the load; other engines load nothing.
    @Test func preloadLoadsOnlyForTheLocalEngine() async throws {
        final class Count: @unchecked Sendable { let lock = NSLock(); var n = 0 }
        let count = Count()
        LocalEngines.factory = { _ in
            count.lock.withLock { count.n += 1 }
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil)
        }
        defer { LocalEngines.factory = nil }
        LocalEngines.preload(settings(.onDevice).speech)
        LocalEngines.preload(settings(.remote).speech)
        LocalEngines.preload(settings(.local).speech)
        for _ in 0..<100 where count.lock.withLock({ count.n }) == 0 { try await Task.sleep(nanoseconds: 10_000_000) }
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(count.lock.withLock { count.n } == 1)
    }

    /// H2: coming back to the foreground starts the load again (after an idle release the models are gone), so the first
    /// dictation after it does not wait for them; with another engine chosen nothing loads.
    @MainActor @Test func comingToTheForegroundLoadsTheLocalModels() async throws {
        final class Count: @unchecked Sendable { let lock = NSLock(); var n = 0 }
        let count = Count()
        let m = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(),
                         saveDelay: .zero, channel: nil, microphoneAllowed: { true })
        LocalEngines.factory = { _ in
            count.lock.withLock { count.n += 1 }
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil)
        }
        defer { LocalEngines.factory = nil }
        m.settings.speech.engine = .remote
        await m.cameToForeground()
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(count.lock.withLock { count.n } == 0)
        m.settings.speech.engine = .local  // the choice itself preloads once
        for _ in 0..<100 where count.lock.withLock({ count.n }) < 1 || LocalEngines.loading { try await Task.sleep(nanoseconds: 10_000_000) }
        await m.cameToForeground()
        for _ in 0..<100 where count.lock.withLock({ count.n }) < 2 { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(count.lock.withLock { count.n } == 2)
    }

    /// Item 2: a foreground, a settings change, a keyboard recording and the final processing that ask together share one
    /// load; a preload while a load runs (even for other settings) starts none.
    @Test func triggersThatComeTogetherShareOneLoad() async throws {
        final class Count: @unchecked Sendable { let lock = NSLock(); var n = 0 }
        let count = Count(), gate = DispatchSemaphore(value: 0)
        LocalEngines.factory = { _ in
            count.lock.withLock { count.n += 1 }
            gate.wait()
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil)
        }
        defer { LocalEngines.factory = nil }
        let s = settings(.local).speech
        LocalEngines.preload(s)  // foreground
        let engines = [LocalEngines.speech(s), LocalEngines.speech(s)]  // keyboard and app recordings
        var other = s
        other.localASR = "qasr17x"
        LocalEngines.preload(other)  // a settings change while the load runs
        LocalEngines.preload(s)
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(count.lock.withLock { count.n } == 1)
        gate.signal()
        for e in engines { #expect(try await e.transcribe(SpeechInput(recording: Recording(samples: [0]), language: nil, terms: [])) == "local") }
        #expect(count.lock.withLock { count.n } == 1)
        for _ in 0..<100 where LocalEngines.loading { try await Task.sleep(nanoseconds: 10_000_000) }
        _ = LocalEngines.speech(s)  // done: the next request asks the loader again (its cache answers at once)
        gate.signal()
        for _ in 0..<100 where count.lock.withLock({ count.n }) < 2 { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(count.lock.withLock { count.n } == 2)
    }

    /// Item 2: while a take records, neither the foreground nor a speech-settings change loads (the take has its models;
    /// a reload under it would hold two sets). After it, the foreground loads again.
    @MainActor @Test func noReloadWhileADictationIsInProgress() async throws {
        final class Count: @unchecked Sendable { let lock = NSLock(); var n = 0 }
        let count = Count(), dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let m = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir,
                         saveDelay: .zero, channel: nil, microphoneAllowed: { true })
        LocalEngines.factory = { _ in
            count.lock.withLock { count.n += 1 }
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil)
        }
        defer { LocalEngines.factory = nil }
        m.settings.speech.engine = .local
        func settle(_ n: Int) async throws {
            for _ in 0..<100 where count.lock.withLock({ count.n }) < n || LocalEngines.loading { try await Task.sleep(nanoseconds: 10_000_000) }
        }
        try await settle(1)
        await m.session.start()
        #expect(m.session.state == .recording)
        try await settle(1)
        let before = count.lock.withLock { count.n }
        await m.cameToForeground()
        m.settings.speech.localASR = "qasr17x"
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(count.lock.withLock { count.n } == before, "nothing loads under the take")
        m.session.cancel()
        await m.cameToForeground()
        try await settle(before + 1)
        #expect(count.lock.withLock { count.n } == before + 1)
    }

    /// The settings screen shows the load: loading while the factory runs, then ready, or the error.
    @Test func loadStateFollowsTheLoad() async throws {
        let gate = DispatchSemaphore(value: 0)
        LocalEngines.factory = { _ in
            gate.wait()
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil)
        }
        defer { LocalEngines.factory = nil }
        let engine = LocalEngines.speech(settings(.local).speech)
        for _ in 0..<100 where LocalEngines.loadState != .loading { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(LocalEngines.loadState == .loading)
        gate.signal()
        _ = try await engine.transcribe(SpeechInput(recording: Recording(samples: [0]), language: nil, terms: []))
        #expect(LocalEngines.loadState == .ready(cleanup: false))  // section 6: no cleanup came with the models
        LocalEngines.factory = { _ in throw LocalEngineError.unavailable("missing q4b.gguf") }
        _ = LocalEngines.speech(settings(.local).speech)
        for _ in 0..<100 where [.ready(cleanup: false), .loading].contains(LocalEngines.loadState) { try await Task.sleep(nanoseconds: 10_000_000) }  // wait past the load, not only its start
        #expect(LocalEngines.loadState == .failed(LocalEngineError.unavailable("missing q4b.gguf").localizedDescription))
    }

    /// M2 item 3: two loads interleave (a settings change while the first runs). The older one ends last and fails; the
    /// settings page keeps the newer load's state instead of taking the late failure.
    @Test func aLateLoadDoesNotOverwriteANewerOne() async throws {
        let entered = Counter(), older = DispatchSemaphore(value: 0), newer = DispatchSemaphore(value: 0)
        LocalEngines.factory = { s in
            entered.add()
            if s.localCleanup { older.wait(); throw LocalEngineError.unavailable("missing coreml-4b-am") }
            newer.wait()
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil)
        }
        defer { LocalEngines.factory = nil }
        let first = LocalEngines.shared(settings(.local).speech)
        for _ in 0..<100 where entered.value < 1 { try await Task.sleep(nanoseconds: 10_000_000) }
        let second = LocalEngines.shared(settings(.local, cleanup: false).speech)
        for _ in 0..<100 where entered.value < 2 { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(entered.value == 2)
        newer.signal()
        _ = try await second.value
        #expect(LocalEngines.loadState == .loading, "the older load still runs")
        older.signal()
        await #expect(throws: LocalEngineError.self) { try await first.value }
        #expect(LocalEngines.loadState == .ready(cleanup: false), "the newer load's state stays")
    }

    /// M2: a memory warning lets go of the models at once when no take runs; during a take it waits for the take's
    /// final processing to end, then lets go once.
    @Test func aMemoryWarningNeverReleasesUnderATake() async throws {
        let relieved = Counter()
        LocalEngines.relieveMemory = { relieved.add() }
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: CountingModel()) }
        defer { LocalEngines.relieveMemory = nil; LocalEngines.factory = nil }
        let core = LocalSwitchCore(base: RoutingCore(), settings: { self.settings(.local) })
        LocalEngines.memoryWarning(busy: true)
        #expect(relieved.value == 0, "nothing goes under the take")
        _ = try await core.process(try request())
        #expect(relieved.value == 1, "the take's end lets go")
        _ = try await core.process(try request())
        #expect(relieved.value == 1, "once")
        LocalEngines.memoryWarning(busy: false)
        #expect(relieved.value == 2)
    }

    /// Item 3: Try again forgets the loader's past failures and loads at once.
    @MainActor @Test func tryAgainForgetsFailuresAndLoads() async throws {
        final class Count: @unchecked Sendable { let lock = NSLock(); var loads = 0, forgets = 0 }
        let count = Count(), dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let m = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir,
                         saveDelay: .zero, channel: nil, microphoneAllowed: { true })
        LocalEngines.factory = { _ in
            count.lock.withLock { count.loads += 1 }
            throw LocalEngineError.unavailable("missing qasr06am")
        }
        LocalEngines.forgetFailures = { count.lock.withLock { count.forgets += 1 } }
        defer { LocalEngines.factory = nil; LocalEngines.forgetFailures = nil }
        m.settings.speech.engine = .local
        for _ in 0..<100 where count.lock.withLock({ count.loads }) < 1 { try await Task.sleep(nanoseconds: 10_000_000) }
        for _ in 0..<100 where count.lock.withLock({ count.loads }) < 2 {  // a tap while the failed load winds down starts none
            m.retryLocalModels()
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        #expect(count.lock.withLock { count.loads } == 2 && count.lock.withLock { count.forgets } >= 1)
    }

    @Test func otherEnginesKeepTheRemoteModelCall() async throws {
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: CountingModel()) }
        defer { LocalEngines.factory = nil }
        let core = RoutingCore()
        _ = try await LocalSwitchCore(base: core, settings: { self.settings(.onDevice) }).process(try request())
        #expect(core.calls == ["process"])
    }

    @Test func theLocalChoiceCleansUpOnTheDevice() async throws {
        let model = CountingModel()
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: model) }
        defer { LocalEngines.factory = nil }
        let core = RoutingCore()
        let out = try await LocalSwitchCore(base: core, settings: { self.settings(.local) }).process(try request())
        #expect(core.calls == ["prepare", "finalize"] && model.count.value == 1 && out.text == "cleaned")
        let engine = SessionEnvironment.speechEngine(core: core, scratch: scratchDirectory())(settings(.local), MemoryKeyStore([:]))
        let input = SpeechInput(recording: Recording(samples: [0]), language: nil, terms: [])
        #expect(try await engine.transcribe(input) == "local")
    }

    /// P0-D: cleanup chosen while the 4B is still loading types what was recognised and says so, not "cleanup off".
    @Test func cleanupChosenWhileThe4BLoadsSaysItIsStillLoading() async throws {
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil) }
        LocalEngines.report(.preparing)
        defer { LocalEngines.factory = nil; LocalEngines.report(.none) }
        let core = RoutingCore()
        _ = try await LocalSwitchCore(base: core, settings: { self.settings(.local) }).process(try request())
        #expect(core.answers.first?.first?.error == "4B still loading", "\(core.answers)")
        #expect(LocalSwitchCore.noCleanup(.none) == "4B missing" && LocalSwitchCore.noCleanup(.failed("x")).hasPrefix("4B failed"))
    }

    @Test func cleanupOffRunsNoModelAndKeepsWhatWasRecognised() async throws {
        let model = CountingModel()
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: model) }
        defer { LocalEngines.factory = nil }
        let core = RoutingCore()
        _ = try await LocalSwitchCore(base: core, settings: { self.settings(.local, cleanup: false) }).process(try request())
        #expect(core.calls == ["prepare", "finalize"] && model.count.value == 0)
        #expect(core.answers.first?.first?.error != nil)  // the part is kept as recognised
    }

    /// MEAS-05: each request says where its final text came from. Only a 4B answer the release rules and the Go core
    /// both kept reads as adopted; attached-but-not-called, refused, failed, cut and kept-by-core never do.
    @Test func eachLocalRequestSaysWhereItsTextCameFrom() async throws {
        struct Fixed: LocalLanguageModel {
            let a: LocalAnswer
            func answer(_ messages: [CoreMessage]) async throws -> LocalAnswer { a }
        }
        func source(_ model: LocalLanguageModel?, cleanup: Bool = true, degraded: Bool = false, noModel: Bool = false) async throws -> LocalOutcome? {
            LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: model) }
            let core = RoutingCore()
            core.degraded = degraded
            core.noModel = noModel
            return try await LocalSwitchCore(base: core, settings: { self.settings(.local, cleanup: cleanup) }).process(try request()).local
        }
        defer { LocalEngines.factory = nil }
        let ok = LocalAnswer(text: "cleaned", finishReason: "stop")
        let adopted = try await source(Fixed(a: ok))
        #expect(adopted?.source == "adopted")
        #expect(adopted.map { $0.cleanStart! <= $0.cleanDone! } == true)
        #expect(try await source(Fixed(a: .failed("refused: digits changed")))?.source == "rejected")
        #expect(try await source(Fixed(a: .failed("timeout")))?.source == "fallback")
        #expect(try await source(Fixed(a: LocalAnswer(text: "cleaned", finishReason: "length")))?.source == "fallback")
        #expect(try await source(Fixed(a: ok), degraded: true)?.source == "fallback", "the core kept the part: same answer, not adopted")
        #expect(try await source(Fixed(a: ok), noModel: true)?.source == "not_called")
        #expect(try await source(nil)?.source == "not_attached")
        #expect(try await source(Fixed(a: ok), cleanup: false)?.source == "raw_only")
        #expect(try await LocalSwitchCore(base: RoutingCore(), settings: { self.settings(.remote) }).process(try request()).local == nil)
    }

    /// MEAS-05: the session keeps the last answer's outcome for the host to log, and forgets it with the answer.
    @MainActor @Test func theSessionKeepsTheAnswersOutcome() async throws {
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: CountingModel()) }
        defer { LocalEngines.factory = nil }
        let h = Harness()
        var env = SessionEnvironment(core: LocalSwitchCore(base: RoutingCore(), settings: { self.settings(.local) }), recorder: h.recorder, keys: h.keys,
                                     history: h.history, speech: { [speech = h.speech] _, _ in speech }, microphoneAllowed: { true })
        env.flushInterval = .milliseconds(20)
        let session = VoiceSession(environment: env, feature: .transcribe, settings: { self.settings(.local) })
        await session.start()
        session.stop()
        await session.settled()
        #expect(session.state == .done && session.local?.source == "adopted", "\(session.state) \(String(describing: session.local))")
        await session.start()
        #expect(session.local == nil)
        session.cancel()
    }

    @Test func aSettingsFileFromBeforeKeepsTheLocalDefaults() throws {
        let dir = scratchDirectory()
        try Data(#"{"speech": {"engine": "remote"}}"#.utf8).write(to: dir.appendingPathComponent("settings.json"))
        let s = SettingsStore(directory: dir).load()
        #expect(s.speech.engine == .remote && s.speech.localASR == "qasr06am" && s.speech.localCleanup && s.speech.localKeepMeaning && !s.speech.localStopBeforeCJK && !s.speech.localFixedTemplate && !s.speech.localPartLanguage)
    }

    /// B/C: the full-stop-before-Chinese cut reaches the core's request with the local engine and its switch on, only.
    @Test func stopBeforeCJKReachesTheLocalRequestOnly() {
        var s = AppSettings()
        s.speech.engine = .local
        let keys = MemoryKeyStore([:])
        func asked() -> Bool? { VoiceSession.request(feature: .transcribe, speech: "a", source: "", turns: [], settings: s, keys: keys).stopBeforeCJK }
        #expect(asked() == nil)
        s.speech.localStopBeforeCJK = true
        #expect(asked() == true)
        let json = try! JSONEncoder().encode(VoiceSession.request(feature: .transcribe, speech: "a", source: "", turns: [], settings: s, keys: keys))
        #expect(String(decoding: json, as: UTF8.self).contains("\"stopBeforeCJK\":true"))  // the Go core's JSON name
        s.speech.engine = .onDevice
        #expect(asked() == nil)
    }

    /// B/C: the one-template switch reaches the core's request with the local engine and its switch on, only.
    @Test func fixedTemplateReachesTheLocalRequestOnly() throws {
        var s = AppSettings()
        s.speech.engine = .local
        let keys = MemoryKeyStore([:])
        func request() -> ProcessRequest { VoiceSession.request(feature: .transcribe, speech: "a", source: "", turns: [], settings: s, keys: keys) }
        #expect(request().fixedTemplate == nil)
        s.speech.localFixedTemplate = true
        #expect(request().fixedTemplate == true)
        #expect(String(decoding: try JSONEncoder().encode(request()), as: UTF8.self).contains("\"fixedTemplate\":true"))
        s.speech.engine = .onDevice
        #expect(request().fixedTemplate == nil)
    }

    /// C: the per-part template switch reaches the core's request with the local engine and its switch on, only.
    @Test func partLanguageReachesTheLocalRequestOnly() throws {
        var s = AppSettings()
        s.speech.engine = .local
        let keys = MemoryKeyStore([:])
        func request() -> ProcessRequest { VoiceSession.request(feature: .transcribe, speech: "a", source: "", turns: [], settings: s, keys: keys) }
        #expect(request().partLanguage == nil)
        s.speech.localPartLanguage = true
        #expect(String(decoding: try JSONEncoder().encode(request()), as: UTF8.self).contains("\"partLanguage\":true"))
        s.speech.engine = .onDevice
        #expect(request().partLanguage == nil)
    }

    /// M3: a memory warning and a dictation's end each write one memory line: the process's footprint and resident
    /// size, the models held and their bytes on disk, and nothing of what was said.
    @Test func memoryLinesOnWarningAndDictationEnd() async throws {
        let dir = scratchDirectory(), url = dir.appendingPathComponent("events-app.jsonl")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        LocalEngines.events = EventStream(url: url)
        LocalEngines.held = { ["models": "qasr06am+4b", "asr_disk": 7] }
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: CountingModel()) }
        defer { LocalEngines.events = nil; LocalEngines.held = nil; LocalEngines.factory = nil; try? FileManager.default.removeItem(at: dir) }
        let core = LocalSwitchCore(base: RoutingCore(), settings: { self.settings(.local) })
        LocalEngines.memoryWarning(busy: true)
        _ = try await core.process(try request())
        await MainActor.run {}  // the lines are appended on the main queue
        let lines = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
            .map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
        #expect(lines.map { $0["why"] as? String } == ["warning", "dictation_end"])
        #expect(lines[0]["busy"] as? Bool == true)
        for l in lines {
            #expect(l["e"] as? String == "memory")
            #expect((l["footprint"] as? Int ?? 0) > 0 && (l["resident"] as? Int ?? 0) > 0)
            #expect(l["models"] as? String == "qasr06am+4b" && l["asr_disk"] as? Int == 7)
            #expect(l["available"] == nil, "os_proc_available_memory is iOS only")
        }
    }
}

/// APP-02: with cleanup chosen, the settings page tells recognition-only-for-now from missing and from both ready.
@Test func settingsSayWhileCleanupLoadsAfterRecognition() {
    let ready = LocalEngines.LoadState.ready(cleanup: false)
    #expect(SpeechSettings.text(ready, cleanup: true, phase: .preparing).hasPrefix("Recognition ready; preparing cleanup"))
    #expect(SpeechSettings.text(ready, cleanup: true, phase: .ready) == "Recognition and cleanup ready")
    #expect(SpeechSettings.text(ready, cleanup: true, phase: .none).hasPrefix("Recognition only: the cleanup model is missing"))
    #expect(SpeechSettings.text(ready, cleanup: false, phase: .preparing) == "Recognition ready")
}

/// Item 3: a failed load, or a wanted cleanup model that failed, offers Try again; nothing else does.
@Test func aFailedLoadOffersTryAgain() {
    #expect(SpeechSettings.canRetry(.failed("x"), cleanup: false, phase: .none))
    #expect(SpeechSettings.canRetry(.ready(cleanup: false), cleanup: true, phase: .failed("x")))
    #expect(!SpeechSettings.canRetry(.ready(cleanup: false), cleanup: false, phase: .failed("x")))
    #expect(!SpeechSettings.canRetry(.loading, cleanup: true, phase: .preparing))
    #expect(!SpeechSettings.canRetry(.ready(cleanup: true), cleanup: true, phase: .ready))
}

/// MEM-01: after an idle release the settings page says the models are installed and not loaded, never "missing", and
/// not "ready" either, whichever load state the last recording left.
@Test func settingsSayAReleasedModelIsInstalledNotMissing() {
    for state in [LocalEngines.LoadState.ready(cleanup: false), .ready(cleanup: true)] {
        #expect(SpeechSettings.text(state, cleanup: true, phase: .released).hasPrefix("Recognition ready; the cleanup model is installed, not loaded"))
    }
    #expect(SpeechSettings.text(.notLoaded, cleanup: true, phase: .released).hasPrefix("Installed, not loaded"))
    #expect(SpeechSettings.text(.notLoaded, cleanup: true, phase: .none) == "Not loaded yet")
    #expect(LocalSwitchCore.noCleanup(.released) == "4B released while idle")
}

/// M2: a 4B let go for low memory reads as such on the settings page and in the trace, not as missing or idle.
@Test func settingsSayTheCleanupModelWentForLowMemory() {
    for state in [LocalEngines.LoadState.ready(cleanup: false), .ready(cleanup: true)] {
        #expect(SpeechSettings.text(state, cleanup: true, phase: .lowMemory).hasPrefix("Recognition only: the cleanup model was let go because the phone was low on memory"))
    }
    #expect(SpeechSettings.text(.notLoaded, cleanup: true, phase: .lowMemory).hasPrefix("Not loaded: the phone was low on memory"))
    #expect(LocalSwitchCore.noCleanup(.lowMemory) == "4B released: low memory")
}

/// Item 1: a local model failure reaches the keyboard and the settings page as what to do, in the app's words; the raw
/// reason (file names, byte counts) does not.
@Test func aLocalModelFailureSaysWhatToDoNotTheRawReason() {
    let raw = "qasr06am: dec_14-21.mlmodelc/weights/weight.bin is 1 of 3 bytes (cut short)"
    let e = LocalEngineError.unavailable(raw)
    #expect(VoiceSession.problem(speech: e) == .localModels(.incomplete))
    #expect(VoiceSession.problem(core: e) == .localModels(.incomplete))
    let shown = [SessionProblem.localModels(.incomplete).message, SpeechSettings.text(.failed(e.localizedDescription), cleanup: true),
                 SpeechSettings.text(.ready(cleanup: false), cleanup: true, phase: .failed("\(e)")),
                 SpeechSettings.row("qasr06am", raw), SpeechSettings.row("in use", "previous models; the changed package failed: \(e)")]
    for text in shown { #expect(!text.contains("weight.bin") && !text.contains("bytes"), "\(text)") }
    #expect(shown[1].hasPrefix("The models were not copied completely"))
    #expect(SpeechSettings.row("qasr06am", "ready") == "ready" && SpeechSettings.row("switch draftTokens", "16") == "16")
    let kinds: [PackageProblem] = [.manifestCorrupt, .missing, .incomplete, .versionMismatch, .loadFailed]
    #expect(Set(kinds.map(\.message)).count == kinds.count && Set(kinds.map(\.label)).count == kinds.count, "each kind says something else")
    #expect(PackageProblem("missing coreml-4b-am, q4b.gguf") == .missing)
    #expect(PackageProblem("load failed: Error Domain=com.apple.CoreML missing weights") == .loadFailed)
}

#if canImport(VoxtLocal)
@testable import VoxtLocal

/// A stand-in ASR package that LocalInstall.check reads as complete: an encoder and a decoder with spec, program and
/// weights, and the prompt, vocabulary and mel filters (one byte each).
func makeASRPackage(_ asr: URL) throws {
    let fm = FileManager.default
    for m in ["enc.mlmodelc", "dec_0-14.mlmodelc"] {
        let d = asr.appendingPathComponent(m)
        try fm.createDirectory(at: d.appendingPathComponent("weights"), withIntermediateDirectories: true)
        for f in ["coremldata.bin", "model.mil"] { try Data([1]).write(to: d.appendingPathComponent(f)) }
    }
    for f in ["prompt.json", "vocab.bin", "mel_filters.f32"] { try Data([1]).write(to: asr.appendingPathComponent(f)) }
}

/// A stand-in 4B that LocalInstall.check reads as complete: six decoder chunks, the embeddings and the tokenizer.
func makeCleanupPackage(_ folder: URL) throws {
    let fm = FileManager.default, b = folder.appendingPathComponent("coreml-4b-am")
    for c in ["0-6", "6-12", "12-18", "18-24", "24-30", "30-36"] {
        let d = b.appendingPathComponent("dec_\(c).mlmodelc")
        try fm.createDirectory(at: d.appendingPathComponent("weights"), withIntermediateDirectories: true)
        for f in ["coremldata.bin", "model.mil"] { try Data([1]).write(to: d.appendingPathComponent(f)) }
    }
    try Data([1]).write(to: b.appendingPathComponent("embed.f16"))
    try Data([1]).write(to: folder.appendingPathComponent("q4b.gguf"))
}

// In LocalEnginesTests' serialized suite: LocalEngines.factory is global.
extension LocalEnginesTests {
    /// D6: with cleanup off a load needs only the chosen ASR, so a folder without the 4B still loads.
    @Test func recognitionOnlyDoesNotNeedThe4B() throws {
        let dir = scratchDirectory()
        try makeASRPackage(dir.appendingPathComponent("qasr06am"))
        #expect(LocalInstall.missing(dir, asr: "qasr06am", cleanup: false).isEmpty)
        #expect(LocalInstall.missing(dir, asr: "qasr06am", cleanup: true) == ["coreml-4b-am", "q4b.gguf"])
        #expect(LocalInstall.missing(dir, asr: "qasr17x", cleanup: false) == ["qasr17x"])
    }

    /// M5: the zero-config switch loads recognition only when the 4B is missing; a missing ASR stays an error.
    @Test func recognitionOnlyWhenTheCleanupModelIsMissing() throws {
        let dir = scratchDirectory()
        try makeASRPackage(dir.appendingPathComponent("qasr06am"))
        #expect(throws: LocalEngineError.unavailable("missing coreml-4b-am, q4b.gguf")) {
            try LocalInstall.plan(dir, asr: "qasr06am", cleanup: true, recognizeOnly: false)
        }
        #expect(try LocalInstall.plan(dir, asr: "qasr06am", cleanup: true, recognizeOnly: true) == false)
        #expect(try LocalInstall.plan(dir, asr: "qasr06am", cleanup: false, recognizeOnly: true) == false)
        #expect(throws: LocalEngineError.unavailable("missing qasr17x, coreml-4b-am, q4b.gguf")) {
            try LocalInstall.plan(dir, asr: "qasr17x", cleanup: true, recognizeOnly: true)
        }
        try makeCleanupPackage(dir)
        #expect(try LocalInstall.plan(dir, asr: "qasr06am", cleanup: true, recognizeOnly: true) == true)
    }

    /// M5: a failed load leaves the failed state with its reason.
    @Test func aFailedLoadReportsWhy() async throws {
        let dir = scratchDirectory()
        LocalInstall.register(models: dir)
        defer { LocalEngines.factory = nil; LocalEngines.status = nil }
        var s = AppSettings().speech
        s.engine = .local
        let input = SpeechInput(recording: Recording(samples: [0]), language: nil, terms: [])
        _ = try? await LocalEngines.speech(s).transcribe(input)
        #expect(LocalInstall.state == .failed("unavailable(\"missing qasr06am, coreml-4b-am, q4b.gguf\")"))
    }

    @Test func aMissingPackageIsAnErrorNotAFallback() async throws {
        let dir = scratchDirectory()
        try makeASRPackage(dir.appendingPathComponent("qasr06am"))
        LocalInstall.register(models: dir)
        defer { LocalEngines.factory = nil; LocalEngines.status = nil }
        #expect(LocalEngines.status?().first { $0.0 == "qasr17x" }?.1 == "missing")
        var s = AppSettings().speech
        s.engine = .local
        let input = SpeechInput(recording: Recording(samples: [0]), language: nil, terms: [])
        LocalInstall.recognizeWhenCleanupMissing = false  // the strict mode; the default falls back to recognition
        defer { LocalInstall.recognizeWhenCleanupMissing = true }
        await #expect(throws: LocalEngineError.unavailable("missing coreml-4b-am, q4b.gguf")) {
            try await LocalEngines.speech(s).transcribe(input)
        }
        s.localASR = "other"
        await #expect(throws: LocalEngineError.unavailable("unknown speech model other")) {
            try await LocalEngines.speech(s).transcribe(input)
        }
    }
}
#endif

#if canImport(VoxtLocal)
/// B2: an answer that drops a negation or a hedge the speaker said is refused; a dropped correction or contrast is not.
struct MeaningTests {
    @Test(arguments: [
        ("这个日志先不要删，下周再看。", "这个日志先删，下周再看。", "negation dropped"),
        ("Do not merge this before Friday.", "Merge this before Friday.", "negation dropped"),
        ("这个可能是缓存的问题。", "这是缓存的问题。", "hedge dropped"),
        ("I think the cache is stale.", "The cache is stale.", "hedge dropped"),
        ("这个版本先别发，我们周五再看看测试结果，然后决定要不要上线。",
         "Hold this version; we will look at the test results on Friday and then decide whether to go live.", "Chinese translated"),
    ])
    func refused(_ input: String, _ answer: String, _ why: String) {
        #expect(Meaning.lost(input: input, answer: answer) == why)
    }

    @Test(arguments: [
        ("发给财务三号哦，不是五号。", "发给财务3号。"),
        ("Oh wait, not four one. It is four two.", "It is 42."),
        ("I'm used to Spotify prices, not fancy dinners.", "I'm used to Spotify prices."),
        ("消息发给财务了没？", "消息发给财务了吗？"),
        ("这个问题不少，不过不急。", "这个问题不少，不过不急。"),
        ("嗯那个就是我们这个版本呢先不发吧，然后周五的时候再看一下那个测试结果。", "这个版本先不发，周五再看测试结果。"),
        ("我这外卖快超时一小时了，下单地址填的是公司楼下那个门口。", "<output> <output> 我这外卖快超时一小时了 </output>"),
    ])
    func kept(_ input: String, _ answer: String) {
        #expect(Meaning.lost(input: input, answer: answer) == nil)
    }
}

/// C6: a comma goes after 不 only where the ASR nearly wrote one (a pause), read from the logits; otherwise the ids stay.
@Suite(.serialized) struct CommaAfterNoTests {
    // 三 点 ， 不 改成 四 点 。 (the ids around 不 are QwenASR's; the others only need to differ from them)
    let ids = [1, 2, QwenASR.comma, QwenASR.no, 116893, 3, 2, 1773]

    @Test func pauseGetsComma() {
        var asked: [Int] = []
        let out = QwenASR.commaAfterNo(ids) { asked.append($0); return 2 }
        #expect(asked == [3])
        #expect(out == [1, 2, QwenASR.comma, QwenASR.no, QwenASR.comma, 116893, 3, 2, 1773])
    }

    @Test func fluentNoStays() {
        #expect(QwenASR.commaAfterNo(ids) { _ in 14 } == ids)  // a spoken negation: the comma was far behind
        #expect(QwenASR.commaAfterNo(ids) { _ in nil } == ids)  // no logits (prefill-only head)
    }

    @Test func onlyBeforeAChange() {
        let other = [QwenASR.no, 4, QwenASR.no]  // 不 before anything but 改成/换成/改为/改/换, and a final 不
        #expect(QwenASR.commaAfterNo(other) { _ in Issue.record("asked"); return 0 } == other)
    }
}

/// QUAL-03 lane C: "不改成 X" keeps the old value. It is a negation the answer must keep, not a correction toward X.
struct NegatedChangeTests {
    @Test(arguments: [
        ("下午五点见不改成六点，就五点。", "下午六点见。"),
        ("预算八十万不改成八十五万，还是八十万。", "预算改成八十五万。"),
        ("颜色先别换成红色，还是用蓝色。", "颜色换成红色。"),
    ])
    func refused(_ input: String, _ answer: String) {
        #expect(Dictation.insertText(answer, input: input, keepMeaning: true).0 == nil)
    }

    @Test(arguments: [
        ("预算八十万不改成八十五万，还是八十万。", "预算八十万不变。"),
        ("明天下午三点不改成四点了，还是三点。", "明天下午三点不变，还是三点。"),
        ("预算写八十万，不，改成八十五万。", "预算写八十五万。"),
        ("价格是一百二，不，一百五。", "价格是一百五。"),
        ("周五交报告，不，改成周四。", "周五交报告，改成周四。"),
    ])
    func kept(_ input: String, _ answer: String) {
        #expect(Dictation.insertText(answer, input: input, keepMeaning: true).1 == nil)
    }
}

@Test func aPartCleanedWhileRecordingNamesWhyTheFinalCannotTakeIt() {
    #expect(LocalModels.missCause(LlamaClean.Cancelled(), eos: false) == "cancelled")
    #expect(LocalModels.missCause(LlamaClean.TooLong(promptTokens: 3000, maxTokens: 512, capacity: 2048), eos: false) == "too_long")
    #expect(LocalModels.missCause(nil, eos: false) == "no_eos")
    #expect(LocalModels.missCause(nil, eos: true) == nil)
}

/// 2.1: one test build reads the candidate switches from switches.json; keys it leaves out, or a bad file, keep the defaults.
@Test func switchesFileSetsOnlyTheKeysItNames() {
    let s = LocalInstall.Switches(json: Data(#"{"draftTokens": 15, "verifySizes": [16], "finalFirst": true, "asrPrefillOnly": true}"#.utf8))
    #expect(s.draftTokens == 15 && s.verifySizes == [16] && s.finalFirst && s.asrPrefillOnly)
    #expect(!LocalInstall.Switches().asrPrefillOnly)
    #expect(s.tailDraft == 2 && s.earlyEverySeconds == 4 && !s.fitOutputToKV)
    #expect(LocalInstall.Switches(json: Data("not json".utf8)) == LocalInstall.Switches())
    #expect(LocalInstall.Switches(json: nil).rows.first! == ("draftTokens", "16"))
}

/// ENG-010 / ENG-008: a test build can point at the K16 package and turn on the gate; defaults stay the shipped ones.
@Test func switchesPickTheCleanupPackageAndGate() {
    let s = LocalInstall.Switches(json: Data(#"{"cleanFolder": "coreml-4b-am-k1536-q16", "cleanDecode": true, "earlyGate": [12, 0.5, 0.01, 120]}"#.utf8))
    #expect(s.cleanFolder == "coreml-4b-am-k1536-q16" && s.cleanDecode && s.earlyGate == [12, 0.5, 0.01, 120])
    #expect(LocalInstall.Switches(json: Data(#"{"earlyPass": true}"#.utf8)).earlyPass && !s.earlyPass, "ENG-014: off unless set")
    #expect(LocalInstall.Switches(json: Data(#"{"earlyParts": true}"#.utf8)).earlyParts && !s.earlyParts, "ENG-015: off unless set")
    #expect(LocalInstall.Switches(json: Data(#"{"releaseEncoder": true}"#.utf8)).releaseEncoder && !s.releaseEncoder, "M2 item 4: off unless set")
    #expect(LocalInstall.Switches().rows.contains { $0 == ("releaseEncoder", "false") }, "MEAS-01: the trace names it")
    #expect(LocalInstall.Switches(json: Data(#"{"earlyDraft": true}"#.utf8)).earlyDraft && !s.earlyDraft, "MEAS-05: off unless set")
    // ENG-018: every 8 s up to 60 s (last at 56), then every 12 s from there
    let due = { (t: Double) in Double(LiveASRSession.due(Int(t * 16000), every: 8 * 16000, later: 12 * 16000, after: 60 * 16000)) / 16000 }
    #expect([7.9, 8, 55, 56, 67.9, 68, 80, 81].map(due) == [0, 8, 48, 56, 56, 68, 80, 80], "ENG-018: 8 s grid, then 12 s from 56 s")
    #expect(LiveASRSession.due(100 * 16000, every: 8 * 16000, later: 0, after: 0) == 96 * 16000, "off: the 8 s grid")
    #expect(LocalInstall.Switches(json: Data(#"{"earlyLaterSeconds": 12, "earlyAfterSeconds": 60}"#.utf8)).earlyLaterSeconds == 12)
    let user = "<input>ab 504 cd</input>"
    #expect(LocalCleanupModel.outcome(LocalAnswer(text: "xyz", finishReason: "stop"), user: user) == "final clean in=9 out=3 stop=stop")
    #expect(LocalCleanupModel.outcome(.failed("refused: digits changed: 504"), user: user) == "final plain:digits_changed in=9", "APP-01: rule name only")
    #expect(LocalCleanupModel.outcome(.failed("timeout"), user: user) == "final plain:error in=9")
    let g = LocalModels.gate(s.earlyGate)
    #expect(g?.minNewChars == 12 && g?.maxBacklog == 120 && g?.quietSeconds == 0.5)
    let d = LocalInstall.Switches()
    #expect(d.cleanFolder == "coreml-4b-am" && !d.cleanDecode && LocalModels.gate(d.earlyGate) == nil)
    // a folder name only: no paths out of the models folder; a gate needs all four numbers
    #expect(LocalInstall.Switches(json: Data(#"{"cleanFolder": "../x", "earlyGate": [12, 0.5]}"#.utf8)) == d)
}

/// D: an early transcript is cleaned only after a pause and with enough new text.
@Test func earlyCleanWaitsForAPauseWithNewText() {
    let quiet = Array(repeating: Float(0.001), count: 8000)[...], loud = Array(repeating: Float(0.2), count: 8000)[...]
    #expect(LocalModels.gateDrop(chars: 40, lastCleaned: 10, tail: quiet, minNewChars: 12, quietRMS: 0.01) == nil)
    #expect(LocalModels.gateDrop(chars: 40, lastCleaned: 10, tail: loud, minNewChars: 12, quietRMS: 0.01) == "no_pause")
    #expect(LocalModels.gateDrop(chars: 15, lastCleaned: 10, tail: quiet, minNewChars: 12, quietRMS: 0.01) == "little_new")
}

/// RES-01: the vectorised argmax picks what the scalar loop picked, the first index on ties.
@Test func decoderArgmaxMatchesTheScalarLoop() {
    var g = SystemRandomNumberGenerator()
    for n in [1, 7, 151_936] {
        var v = (0..<n).map { _ in Float16(Float.random(in: -20...20, using: &g)) }
        if n > 7 { v[5] = 30; v[n - 1] = 30 }  // a tie: the first one wins
        var best = 0
        for i in 1..<n where v[i] > v[best] { best = i }
        #expect(v.withUnsafeBufferPointer { CoreMLDecoder.argmax($0.baseAddress!, n) } == best)
    }
}

/// ENG-008: with a backlog cap, a long stretch spoken without a pause is cleaned once enough text waits.
@Test func earlyCleanRunsWithoutAPauseOnceTheBacklogIsLong() {
    let loud = Array(repeating: Float(0.2), count: 8000)[...]
    #expect(LocalModels.gateDrop(chars: 90, lastCleaned: 10, tail: loud, minNewChars: 12, quietRMS: 0.01, maxBacklog: 60) == nil)
    #expect(LocalModels.gateDrop(chars: 50, lastCleaned: 10, tail: loud, minNewChars: 12, quietRMS: 0.01, maxBacklog: 60) == "no_pause")
    #expect(LocalModels.gateDrop(chars: 90, lastCleaned: 10, tail: loud, minNewChars: 12, quietRMS: 0.01) == "no_pause")
}

/// Section 6: a half-copied package reads "incomplete", not "ready"; a 4B that arrives changes the fingerprint.
@Test func halfPackagesAreIncompleteAndArrivalsChangeTheFingerprint() throws {
    let fm = FileManager.default, root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? fm.removeItem(at: root) }
    let asr = root.appendingPathComponent("qasr06am")
    try makeASRPackage(asr)
    #expect(LocalInstall.check(asr) == "ready")
    try fm.removeItem(at: asr.appendingPathComponent("dec_0-14.mlmodelc/model.mil"))
    #expect(LocalInstall.check(asr) == "incomplete")
    #expect(LocalInstall.check(root.appendingPathComponent("coreml-4b-am")) == "missing")
    let before = LocalInstall.fingerprint(root)
    try Data([1]).write(to: root.appendingPathComponent("q4b.gguf"))
    #expect(LocalInstall.fingerprint(root) != before)
}

/// Real-model runs (env VOXT_STAGED); one at a time, as they share the process-wide cleanup phase.
@Suite(.serialized) struct StagedModels {
    /// APP-02 on real models (env VOXT_STAGED=<models folder with qasr06am, coreml-4b-am, q4b.gguf>): the first load returns
    /// with recognition only and cleanup preparing; the 4B is attached later and the next load brings it.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func recognitionIsReadyBeforeTheCleanupModel() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let cache = LocalInstall.Cache()
        final class Lines: @unchecked Sendable { let lock = NSLock(); var all: [String] = [] }
        let lines = Lines()
        CoreMLDecoder.trace = { line in lines.lock.withLock { lines.all.append(line) } }
        defer { CoreMLDecoder.trace = nil }
        let t0 = Date()
        let first = try cache.models(folder: folder, asr: "qasr06am", cleanup: true)
        #expect(lines.lock.withLock { lines.all }.contains { $0.hasPrefix("switches ") && $0.contains("asrPrefillOnly=") }, "MEAS-01: the load traces its switches")
        print("STAGED recognition_ready_s", Date().timeIntervalSince(t0))
        #expect(first.clean == nil && LocalEngines.cleanupPhase == .preparing)
        for _ in 0..<1200 where LocalEngines.cleanupPhase == .preparing { try await Task.sleep(nanoseconds: 100_000_000) }
        print("STAGED cleanup_ready_s", Date().timeIntervalSince(t0))
        #expect(LocalEngines.cleanupPhase == .ready)
        let again = try cache.models(folder: folder, asr: "qasr06am", cleanup: true)
        #expect(again === first && again.clean != nil)
    }

    /// QUAL-03: markdown line breaks (two spaces before a newline) are not typed; the paragraphs stay.
@Test func trailingLineBreakSpacesAreNotTyped() {
    let input = "周一整理文档。周二做压力测试。"
    #expect(Dictation.insertText("周一整理文档。  \n周二做压力测试。\t", input: input, keepMeaning: false).0 == "周一整理文档。\n周二做压力测试。")
}

    /// QUAL-03: an answer that keeps a taken-back value and drops the cue is refused; one that drops it, or shows the
    /// correction, is not.
@Test func anAnswerThatKeepsWhatWasTakenBackIsRefused() {
    let input = "然后下午约了徐子涵去深夜食堂，哦不是，是去喝下午茶。"
    #expect(Dictation.insertText("然后下午约了徐子涵去深夜食堂，是去喝下午茶。", input: input, keepMeaning: false).1 == "taken-back words kept")
    #expect(Dictation.insertText("然后下午约了徐子涵去喝下午茶。", input: input, keepMeaning: false).0 != nil)
    #expect(Dictation.insertText("然后下午约了徐子涵去深夜食堂，不是，是去喝下午茶。", input: input, keepMeaning: false).0 != nil)
    #expect(Dictation.insertText("然后下午约了徐子涵去深夜食堂，去喝下午茶。", input: input, keepMeaning: false).1 == "taken-back words kept")
    // the cue corrects an earlier value, so the clause before it stays: mid-text, and at the end of a part
    let clause = "明天下午三点开会，地点在三楼的大会议室。不对，改成四点。会议室要提前订好。"
    #expect(Dictation.insertText("明天下午四点开会，地点在三楼的大会议室。会议室要提前订好。", input: clause, keepMeaning: false).0 != nil)
    #expect(Dictation.insertText("明天下午四点开会，地点在三楼的大会议室。", input: "明天下午三点开会，地点在三楼的大会议室。不对，改成四点。", keepMeaning: false).0 != nil)
    #expect(Dictation.insertText("明天下午三点开会，地点在三楼的大会议室，改成四点。会议室要提前订好。", input: clause, keepMeaning: false).1 == "taken-back words kept")
}

    /// QUAL-03: an answer that retells the speaker's words to them is refused; dropping fillers or keeping "help me" is not.
@Test func anAnswerThatFlipsThePersonIsRefused() {
    let input = "My lead told me the ingress is fine, and I already ran the update. Can you help me check it?"
    #expect(Dictation.insertText("Your lead told you the ingress is fine, and you already ran the update. Can you help me check it?", input: input, keepMeaning: false).1 == "person flipped")
    #expect(Dictation.insertText("My lead told me the ingress is fine, and I ran the update. Can you help me check it?", input: input, keepMeaning: false).0 != nil)
    #expect(Dictation.insertText("你觉得你们可以先试。", input: "我觉得我们可以先试。", keepMeaning: false).1 == "person flipped")
    #expect(Dictation.insertText("我觉得可以先试。", input: "嗯，我觉得我们可以先试。", keepMeaning: false).0 != nil)
}

    /// QUAL-01: an answer that leaves out a whole name or expansion is refused; respacing one or keeping most of it is not.
@Test func anAnswerThatDropsAWholeNameIsRefused() {
    let input = "我们用DPO，也就是Direct Preference Optimization，解决这个问题。"
    #expect(Dictation.insertText("我们用DPO解决这个问题。", input: input, keepMeaning: false).1 == "name dropped: Direct Preference Optimization")
    #expect(Dictation.insertText("Store it in DynamoDB.", input: "Store it in Dynamo DB, um.", keepMeaning: false).0 != nil)
    #expect(Dictation.insertText("Meet me on North Tryon Street.", input: "Meet me on North Tryon Street, uh, yeah.", keepMeaning: false).0 != nil)
    #expect(Dictation.insertText("Meet me downtown.", input: "Meet me on North Tryon Street downtown.", keepMeaning: false).0 == nil)
    // QUAL-03: a name the speaker took back may go
    #expect(Dictation.insertText("搜一下宜家拍的广告。", input: "搜一下那个 DJI Mini四 Pro，不对，我想找宜家拍的广告。", keepMeaning: false).0 != nil)
    #expect(Dictation.insertText("Meet at 5 Main Road.", input: "Meet at 100 North Tryon Street, Charlotte. Wait, address is 5 Main Road.", keepMeaning: false).0 != nil)
}

/// QUAL-01: an answer that translated the speaker's English into Chinese is refused even with keepMeaning off, so the
    /// part is kept as recognised; trimming a mixed sentence is not a translation.
    @Test func anEnglishRequestTranslatedIntoChineseIsRefused() {
        let (kept, why) = Dictation.insertText("在我的手机上打开设置页面。", input: "Open the settings page on my phone.", keepMeaning: false)
        #expect(kept == nil && why == "English translated")
        #expect(Dictation.insertText("我们下周 review 一下这个 PR。", input: "嗯我们下周 review 一下这个 PR 吧。", keepMeaning: false).0 != nil)
        #expect(Dictation.insertText("Open the settings page on my phone.", input: "Open the settings page on my phone, um.", keepMeaning: false).0 != nil)
    }

    /// MEM-01 on real models (env VOXT_STAGED, as above): release frees the models, the next load brings them back
    /// (recognition first, then cleanup). Prints resident memory and reload times for the record.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func releasedModelsLoadAgainOnTheNextRecording() async throws {
        func rssMB() -> Double {  // phys_footprint: what the iOS memory limit counts, mapped Core ML weights included
            var info = task_vm_info_data_t(), n = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
            _ = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &n) } }
            return Double(info.phys_footprint) / 1_048_576
        }
        func waitCleanup() async throws { for _ in 0..<1200 where LocalEngines.cleanupPhase == .preparing { try await Task.sleep(nanoseconds: 50_000_000) } }
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let cache = LocalInstall.Cache()
        weak var gone: LocalModels?
        do {
            let first = try cache.models(folder: folder, asr: "qasr06am", cleanup: true)
            try await waitCleanup()
            gone = first
        }
        print("MEM loaded_rss_mb", rssMB())
        cache.release()
        try await Task.sleep(nanoseconds: 200_000_000)
        print("MEM released_rss_mb", rssMB())
        #expect(gone == nil && LocalEngines.cleanupPhase == .released)
        let t0 = Date()
        let again = try cache.models(folder: folder, asr: "qasr06am", cleanup: true)
        print("MEM reload_recognition_s", Date().timeIntervalSince(t0))
        try await waitCleanup()
        print("MEM reload_cleanup_s", Date().timeIntervalSince(t0), "rss_mb", rssMB())
        #expect(again.clean != nil)
    }

    /// MEM-01: with idleReleaseSeconds set, the models are let go once no recording asked for them that long, and a
    /// request in between restarts the clock (real models, env VOXT_STAGED).
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func idleModelsAreReleasedAfterTheSetTime() async throws {
        let src = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("idle-\(UUID())")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for name in ["qasr06am", "coreml-4b-am", "q4b.gguf"] {
            try FileManager.default.createSymbolicLink(at: folder.appendingPathComponent(name), withDestinationURL: src.appendingPathComponent(name).resolvingSymlinksInPath())
        }
        try Data(#"{"idleReleaseSeconds": 1.0}"#.utf8).write(to: folder.appendingPathComponent("switches.json"))
        let cache = LocalInstall.Cache()
        weak var held: LocalModels?
        func waitCleanup() async throws { for _ in 0..<600 where LocalEngines.cleanupPhase == .preparing { try await Task.sleep(nanoseconds: 20_000_000) } }
        do { held = try cache.models(folder: folder, asr: "qasr06am", cleanup: true) }
        try await waitCleanup()
        #expect(held?.clean != nil)
        try await Task.sleep(nanoseconds: 600_000_000)
        do { #expect(try cache.models(folder: folder, asr: "qasr06am", cleanup: true) === held) }  // restarts the clock
        try await Task.sleep(nanoseconds: 700_000_000)
        #expect(held?.clean != nil)  // 1.3 s since the first request, 0.7 s since the last
        try await Task.sleep(nanoseconds: 600_000_000)
        #expect(held != nil && held?.clean == nil)  // first idle period: only the 4B goes
        #expect(LocalEngines.cleanupPhase == .released, "an unloaded 4B is installed, not missing")
        do { #expect(try cache.models(folder: folder, asr: "qasr06am", cleanup: true) === held) }  // recognition kept
        try await waitCleanup()
        #expect(held?.clean != nil)  // and the 4B comes back on the next request
        try await Task.sleep(nanoseconds: 2_300_000_000)
        #expect(held == nil)  // two idle periods: everything released
        #expect(LocalEngines.cleanupPhase == .released)
    }

    /// H2: a version swap to a half-copied 4B or ASR keeps the models in use (the 4B included) and says why; the same
    /// files are not checked again on each recording, and a good package afterwards is taken (real models).
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func aBadVersionSwapKeepsTheModelsInUse() async throws {
        let fm = FileManager.default
        let src = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let folder = fm.temporaryDirectory.appendingPathComponent("swap-\(UUID())"), bad = folder.appendingPathComponent("bad")
        try fm.createDirectory(at: bad, withIntermediateDirectories: true)
        try makeCleanupPackage(bad)
        try fm.removeItem(at: bad.appendingPathComponent("coreml-4b-am/embed.f16"))  // half-copied: a part still to come
        try fm.createDirectory(at: bad.appendingPathComponent("qasr06am"), withIntermediateDirectories: true)
        func link(_ name: String, to target: URL) throws {
            try? fm.removeItem(at: folder.appendingPathComponent(name))
            try fm.createSymbolicLink(at: folder.appendingPathComponent(name), withDestinationURL: target)
        }
        for name in ["qasr06am", "coreml-4b-am", "q4b.gguf"] { try link(name, to: src.appendingPathComponent(name).resolvingSymlinksInPath()) }
        let cache = LocalInstall.Cache()
        let first = try cache.models(folder: folder, asr: "qasr06am", cleanup: true)
        for _ in 0..<1200 where LocalEngines.cleanupPhase == .preparing { try await Task.sleep(nanoseconds: 50_000_000) }
        #expect(first.clean != nil)
        final class Lines: @unchecked Sendable { let lock = NSLock(); var all: [String] = [] }
        let lines = Lines()
        CoreMLDecoder.trace = { line in lines.lock.withLock { lines.all.append(line) } }
        defer { CoreMLDecoder.trace = nil }
        for name in ["coreml-4b-am", "qasr06am"] {
            try link(name, to: bad.appendingPathComponent(name))
            for _ in 0..<2 {
                let now = try cache.models(folder: folder, asr: "qasr06am", cleanup: true)
                #expect(now === first && now.clean != nil, "swap to a bad \(name) dropped the models in use")
            }
            #expect(cache.notice.first?.1.contains(name) == true, "\(cache.notice)")
        }
        #expect(lines.lock.withLock { lines.all }.filter { $0.hasPrefix("package rejected") }.count == 2, "each bad set is checked once")
        for name in ["qasr06am", "coreml-4b-am"] { try link(name, to: src.appendingPathComponent(name).resolvingSymlinksInPath()) }
        let back = try cache.models(folder: folder, asr: "qasr06am", cleanup: true)  // a good package again: taken
        #expect(cache.notice.isEmpty)
        for _ in 0..<1200 where LocalEngines.cleanupPhase == .preparing { try await Task.sleep(nanoseconds: 50_000_000) }
        #expect(back.clean != nil)
    }

    /// M2 items 2 and 3 on real models: a memory warning while the first 4B still loads lets it go; Try again starts a
    /// second 4B load while the first runs. The first ends late and is dropped; the second attaches; the phase follows
    /// the newest step only. A second warning inside the backoff keeps the 4B out (recognition only).
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func aLate4BLoadDoesNotOverwriteANewerOne() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let cache = LocalInstall.Cache()
        final class Lines: @unchecked Sendable { let lock = NSLock(); var all: [String] = [] }
        let lines = Lines()
        CoreMLDecoder.trace = { line in lines.lock.withLock { lines.all.append(line) } }
        defer { CoreMLDecoder.trace = nil }
        func count(_ prefix: String) -> Int { lines.lock.withLock { lines.all.filter { $0.hasPrefix(prefix) }.count } }
        let models = try cache.models(folder: folder, asr: "qasr06am", cleanup: true)
        #expect(LocalEngines.cleanupPhase == .preparing)
        cache.shed(.lowMemory)  // the first 4B load is in flight
        #expect(LocalEngines.cleanupPhase == .lowMemory && models.clean == nil)
        #expect(try cache.models(folder: folder, asr: "qasr06am", cleanup: true) === models)
        #expect(LocalEngines.cleanupPhase == .lowMemory, "inside the backoff the 4B stays out")
        cache.forgetFailures()  // Try again
        #expect(try cache.models(folder: folder, asr: "qasr06am", cleanup: true) === models)
        #expect(LocalEngines.cleanupPhase == .preparing)
        for _ in 0..<2400 where count("4B load dropped") < 1 || LocalEngines.cleanupPhase == .preparing { try await Task.sleep(nanoseconds: 50_000_000) }
        #expect(count("4B load dropped") == 1, "the first load ends after a newer state")
        #expect(LocalEngines.cleanupPhase == .ready && models.clean != nil)
        cache.shed(.lowMemory)
        #expect(models.clean == nil && LocalEngines.cleanupPhase == .lowMemory)
        cache.shed(.lowMemory)  // no 4B left: every model goes
        #expect(LocalEngines.loadState == .notLoaded && LocalEngines.cleanupPhase == .lowMemory)
    }

    /// M2 item 4 on real models: with releaseEncoder on, the encoder goes after each take's final transcript and the
    /// next take loads it again with the same transcript; the decoder stays. Off (the default), it stays.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func theEncoderGoesAfterATakeOnlyWithItsSwitch() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let models = try LocalModels(asr: folder.appendingPathComponent("qasr06am"), clean: nil, vocab: folder.appendingPathComponent("q4b.gguf").path)
        let engine = LocalSpeechEngine(models: models)
        let tone = (0..<48_000).map { Float(sin(Double($0) * 0.05)) * 0.1 }
        let input = SpeechInput(recording: Recording(samples: tone), language: nil, terms: [])
        let first = try? await engine.transcribe(input)
        #expect(models.queue.sync { models.asr.encoderLoaded }, "off by default")
        models.releaseEncoder = true
        let second = try? await engine.transcribe(input)
        #expect(!models.queue.sync { models.asr.encoderLoaded })
        let third = try? await engine.transcribe(input)
        #expect(!models.queue.sync { models.asr.encoderLoaded })
        #expect(first == second && second == third, "the reloaded encoder gives the same transcript")
    }

    @Test func idleReleaseWaitsForTheLastUse() {
        // MEM-01: 30 s idle release; a 45 s recording touched 5 s ago keeps its models 25 s more, one idle 30 s goes.
        #expect(LocalInstall.Cache.idleWait(idle: 5, after: 30) == 25)
        #expect(LocalInstall.Cache.idleWait(idle: 30, after: 30) == nil)
        #expect(LocalInstall.Cache.idleWait(idle: 31.5, after: 30) == nil)
    }
}

@Test func aMissingCleanupModelFallsBackToRecognitionByDefault() {
    #expect(LocalInstall.recognizeWhenCleanupMissing)
}

/// ENG-015 D2: the early pass fires when the speaker pauses after new speech; the interval stays as a ceiling.
@Test func earlyPassFiresOnPauseWithTheIntervalAsCeiling() {
    let sr = 16000.0
    func speech(_ s: Double) -> [Float] { (0..<Int(s * sr)).map { Float(0.1 * sin(Double($0) * 0.2)) } }
    func quiet(_ s: Double) -> [Float] { [Float](repeating: 0.001, count: Int(s * sr)) }
    let every = 4 * 16000, pause = Int(0.4 * sr)
    let t = { (x: [Float], last: Int, pause: Int) in LiveASRSession.trigger(x, last: last, interval: every, pause: pause, quietRMS: 0.01) }

    // a 2.5 s sentence and a pause: a pass at once, where the 4 s timer alone gives this sentence none
    let said = speech(2.5) + quiet(0.5)
    #expect(t(said, 0, pause).map { [$0.at, $0.byPause ? 1 : 0] } == [said.count, 1])
    #expect(t(speech(2.5) + quiet(0.3), 0, pause) == nil, "a pause shorter than 0.4 s is not one")
    // no new speech since that pass: more silence never fires again
    #expect(t(said + quiet(1.5), said.count, pause) == nil)
    #expect(t(quiet(3), 0, pause) == nil, "silence alone is no new text")
    // continuous speech: the ceiling still fires every 4 s, counted from the last pass
    #expect(t(speech(3.9), 0, pause) == nil)
    #expect(t(speech(4.1), 0, pause).map { [$0.at, $0.byPause ? 1 : 0] } == [every, 0])
    #expect(t(said + speech(4.2), said.count, pause).map { [$0.at, $0.byPause ? 1 : 0] } == [said.count + every, 0])
    // finishing (pause 0): the ceiling only, never a pause pass during the take's final
    #expect(t(said, 0, 0) == nil)
    #expect(t(speech(4.1), 0, 0)?.at == every)

    #expect(LocalModels.pause([0.4, 0.01, 8])! == (0.4, Float(0.01), 8))
    #expect(LocalModels.pause([]) == nil && LocalInstall.Switches().earlyPause.isEmpty, "off unless set")
    #expect(LocalInstall.Switches(json: Data(#"{"earlyPause": [0.4, 0.01, 8]}"#.utf8)).earlyPause == [0.4, 0.01, 8])
    #expect(LocalInstall.Switches(json: Data(#"{"earlyPause": [0.4]}"#.utf8)).earlyPause.isEmpty, "needs all three numbers")
}

/// M3: adaptiveIdle is off unless all three numbers are set, and the trace names it.
@Test func adaptiveIdleSwitchIsOffByDefault() {
    #expect(LocalInstall.Switches().adaptiveIdle.isEmpty)
    #expect(LocalInstall.Switches(json: Data(#"{"adaptiveIdle": [20, 300, 30]}"#.utf8)).adaptiveIdle == [20, 300, 30])
    #expect(LocalInstall.Switches(json: Data(#"{"adaptiveIdle": [20, 300]}"#.utf8)).adaptiveIdle.isEmpty, "needs all three")
    #expect(LocalInstall.Switches().rows.contains { $0 == ("adaptiveIdle", "") })
}

/// M3: the idle time follows the usual gap (75th percentile): just past the base it holds longer, never under the base,
/// never past the cap; long gaps let go at the floor; too few gaps keep the base.
@Test func adaptiveIdleFollowsTheUsualGap() {
    let f = { (gaps: [Double]) in IdleGaps.seconds(base: 60, gaps: gaps, floor: 20, cap: 300, margin: 30) }
    #expect(f([80, 80, 80, 80]) == 60, "four gaps are not enough")
    #expect(f([70, 80, 70, 80, 75]) == 110, "back after about 80 s: hold 80 + 30")
    #expect(f([5, 10, 10, 10, 10]) == 60, "short gaps never shorten it")
    #expect(IdleGaps.seconds(base: 60, gaps: [85, 85, 85, 85, 85], floor: 20, cap: 100, margin: 30) == 100, "capped")
    #expect(f([600, 900, 30, 1200, 700]) == 20, "usually away longer: the floor")
}

/// M3: the cache records each dictation's end on its clock into the history (end to end, the last 20), and its idle
/// time uses that history only with the switch on.
@Test func adaptiveIdleUsesTheRecordedGaps() {
    final class Clock: @unchecked Sendable { var t = Date(timeIntervalSince1970: 1_000_000) }
    let suite = "m3-gaps-\(UUID().uuidString)", defaults = UserDefaults(suiteName: suite)!
    defer { defaults.removePersistentDomain(forName: suite) }
    let clock = Clock(), cache = LocalInstall.Cache()
    cache.now = { clock.t }
    cache.gaps = IdleGaps(defaults: defaults)
    for gap in [0.0, 70, 80, 70, 80, 75] { clock.t += gap; cache.dictationEnded() }
    #expect(cache.gaps?.gaps == [70, 80, 70, 80, 75], "the first end has no gap before it")
    var s = LocalInstall.Switches(json: Data(#"{"idleReleaseSeconds": 60}"#.utf8))
    #expect(cache.idleSeconds(s) == 60, "off: the fixed time")
    s.adaptiveIdle = [20, 300, 30]
    #expect(cache.idleSeconds(s) == 110)
    s.idleReleaseSeconds = 0
    #expect(cache.idleSeconds(s) == 0, "no idle release: nothing to adapt")
    for _ in 0..<25 { clock.t += 1000; cache.dictationEnded() }
    #expect(cache.gaps?.gaps.count == IdleGaps.keep)
    s.idleReleaseSeconds = 60
    #expect(cache.idleSeconds(s) == 20, "long gaps: the floor")
    #expect(LocalInstall.Cache().idleSeconds(s) == 60, "no history store: the fixed time")
}

/// M3: the memory line's disk sizes add every file of a package folder, or the one file; nothing loaded names nothing.
@Test func memoryLinesCountModelBytesOnDisk() throws {
    let dir = scratchDirectory()
    defer { try? FileManager.default.removeItem(at: dir) }
    try FileManager.default.createDirectory(at: dir.appendingPathComponent("p/a.mlmodelc"), withIntermediateDirectories: true)
    try Data(count: 3).write(to: dir.appendingPathComponent("p/a.mlmodelc/weights.bin"))
    try Data(count: 4).write(to: dir.appendingPathComponent("p/vocab.bin"))
    #expect(LocalInstall.diskBytes(dir.appendingPathComponent("p")) == 7)
    #expect(LocalInstall.diskBytes(dir.appendingPathComponent("p/vocab.bin")) == 4)
    #expect(LocalInstall.diskBytes(dir.appendingPathComponent("none")) == 0)
    #expect(LocalInstall.Cache().held(dir)["models"] as? String == "")
}
#endif

/// H3: while the model files install from Import the settings page shows how far; a ready recognition still says so.
@Test func settingsShowTheInstallProgress() {
    #expect(SpeechSettings.text(.notLoaded, cleanup: true, installing: 0.42) == "Installing the model files… 42%")
    #expect(SpeechSettings.text(.ready(cleanup: false), cleanup: false, installing: 0.5) == "Recognition ready. Installing the model files… 50%")
    #expect(SpeechSettings.text(.ready(cleanup: false), cleanup: false) == "Recognition ready")
}

extension LocalEnginesTests {
    /// H3: a preload whose ASR is still being installed loads nothing (the install loads it when done); one whose ASR
    /// is there loads at once, so dictation never waits for an install of the 4B.
    @Test func aPreloadWaitsOnlyForAnASRBeingInstalled() async throws {
        final class Count: @unchecked Sendable { let lock = NSLock(); var n = 0 }
        let count = Count()
        LocalEngines.factory = { _ in
            count.lock.withLock { count.n += 1 }
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil)
        }
        defer { LocalEngines.factory = nil; LocalEngines.prepare = nil }
        let s = settings(.local).speech
        LocalEngines.prepare = { _ in true }
        LocalEngines.preload(s)
        try await Task.sleep(nanoseconds: 50_000_000)
        #expect(count.lock.withLock { count.n } == 0)
        LocalEngines.prepare = { _ in false }
        LocalEngines.preload(s)
        for _ in 0..<100 where count.lock.withLock({ count.n }) == 0 { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(count.lock.withLock { count.n } == 1)
    }
}

/// H4: a cleanup model that gives one fixed answer.
struct FixedAnswer: LocalLanguageModel {
    let answer: LocalAnswer
    func answer(_ messages: [CoreMessage]) async throws -> LocalAnswer { answer }
}

extension LocalEnginesTests {
    /// H4: each way a local result falls short of the full clean-up gets its reason: the 4B not loaded (or its install
    /// held back by Low Power Mode or heat), a guard that refused the answer, an answer cut at its limit, a failure.
    @Test func aLocalResultSaysWhyItIsNotTheFullCleanup() async throws {
        defer { LocalEngines.factory = nil; LocalEngines.installHeld = nil }
        func skip(_ cleanup: LocalLanguageModel?, cleanupOn: Bool = true, degraded: Bool = false, noModel: Bool = false) async throws -> CleanupSkip? {
            LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: cleanup) }
            let core = RoutingCore()
            core.degraded = degraded
            core.noModel = noModel
            let out = try await LocalSwitchCore(base: core, settings: { self.settings(.local, cleanup: cleanupOn) }).process(try request())
            #expect(out.local != nil)
            return out.local?.skip
        }
        #expect(try await skip(FixedAnswer(answer: LocalAnswer(text: "ok", finishReason: "stop"))) == nil)
        #expect(try await skip(FixedAnswer(answer: .failed("refused: digits changed: 12")), degraded: true) == .refused(.number))
        #expect(try await skip(FixedAnswer(answer: LocalAnswer(text: "ok", finishReason: "length")), degraded: true) == .cut)
        #expect(try await skip(FixedAnswer(answer: .failed("TooLong(promptTokens: 900, maxTokens: 512, capacity: 1024)"))) == .cut)
        #expect(try await skip(FixedAnswer(answer: .failed("refused: empty answer"))) == .failed)
        #expect(try await skip(FixedAnswer(answer: .failed("coreml error"))) == .failed)
        #expect(try await skip(nil, degraded: true) == .notLoaded)
        #expect(try await skip(nil, noModel: true) == nil, "the core needed no model: nothing was lost")
        #expect(try await skip(nil, cleanupOn: false, degraded: true) == nil, "cleanup off is the user's choice")
        LocalEngines.installHeld = .lowPower
        #expect(try await skip(nil, degraded: true) == .held(.lowPower))
        LocalEngines.installHeld = .hot
        #expect(try await skip(nil, degraded: true) == .held(.hot))
    }

    /// H4: every reason Dictation.insertText gives falls in a guard family (the reason strings are pinned here).
    @Test func aRefusedCleanupNamesItsGuard() {
        let families: [(String, CleanupSkip.Guard?)] = [
            ("digits changed: 12", .number), ("number nobody said: 3", .number), ("value changed: 5%", .number),
            ("unit changed: km", .number), ("Chinese translated", .language), ("English translated", .language),
            ("term translated: POST", .language), ("term changed: GitHub", .term), ("name dropped: Ann", .name),
            ("correction reversed: wrote 3, said 4", .correction), ("taken-back words kept", .correction),
            ("question dropped", .meaning), ("uncertainty dropped", .meaning), ("negation dropped", .meaning),
            ("hedge dropped", .meaning), ("person flipped", .meaning), ("answer too short", .omission),
            ("last sentence dropped", .omission), ("empty answer", nil), ("no </output>", nil),
        ]
        for (why, family) in families { #expect(CleanupSkip.Guard(reason: "refused: " + why) == family, "\(why)") }
    }

    /// H4: Low Power Mode and a serious or critical thermal state hold things back; the saveEnergy switch off holds nothing.
    @Test func lowPowerOrHeatHoldsBackOnlyWithTheSwitchOn() {
        let real = LocalEngines.deviceStrain
        defer { LocalEngines.deviceStrain = real }
        for strain in [LocalEngines.Strain.lowPower, .hot] {
            LocalEngines.deviceStrain = { strain }
            #expect(LocalEngines.strain() == strain)
            #expect(LocalEngines.strain(saveEnergy: false) == nil)
        }
        LocalEngines.deviceStrain = { nil }
        #expect(LocalEngines.strain() == nil)
    }

    /// H4: each reason reads as one short sentence in English and Chinese.
    @Test func everyCleanupSkipHasItsMessage() {
        let previous = UILanguage.current
        defer { UILanguage.current = previous }
        UILanguage.current = "en"
        #expect(SessionProblem.cleanupSkipped(.refused(.number)).message == "Kept your wording: a number changed.")
        #expect(SessionProblem.cleanupSkipped(.held(.lowPower)).message == "Recognition only: cleanup waits while Low Power Mode is on.")
        UILanguage.current = "zh-Hans"
        #expect(SessionProblem.cleanupSkipped(.notLoaded).message == "仅识别结果：整理模型未加载。")
        #expect(SessionProblem.cleanupSkipped(.cut).message == "保留了原话：整理超时。")
    }
}
