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

/// A factory that acts as the loader: it gives these models and, as LocalInstall's does, says whether the 4B is ready.
func fakeLoader(_ speech: SpeechEngine = NamedSpeech(name: "local"), cleanup: LocalLanguageModel?) -> @Sendable (AppSettings.Speech) throws -> LocalEngines.Loaded {
    { _ in
        LocalEngines.update { $0.cleanup = cleanup == nil ? .released(.idle) : .ready }
        return LocalEngines.Loaded(speech: speech, cleanup: cleanup)
    }
}

@Suite(.serialized) struct LocalEnginesTests {
    /// The 1.7B has its own download: once it is compiled, the clean-up chosen with it loads too, not at the next launch.
    @Test @MainActor func theCleanupFollowsACompiled17B() async throws {
        let before = LocalEngines.readiness, factory = LocalEngines.factory, dir = scratchDirectory(), asked = Counter()
        LocalEngines.factory = { s in
            if s.localRecognition == .qwen3_17B, s.localCleanup { asked.add() }
            throw LocalEngineError.unavailable("test")
        }
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, microphoneAllowed: { true })
        defer { LocalEngines.factory = factory; LocalEngines.readinessChanged = nil; LocalEngines.update { $0 = before }; try? FileManager.default.removeItem(at: dir) }
        app.settings.speech.engine = .local
        app.settings.speech.localRecognition = .qwen3_17B
        app.settings.speech.localCleanup = true
        try await require { !LocalEngines.loading }
        let start = asked.value
        app.aneModelManager.phase = .ready(compileSeconds: 1)
        try await require { asked.value > start }
    }

    /// A locked screen suspends the app, and with it the minute the 4B compiles.
    @Test @MainActor func theScreenStaysOnWhileModelsPrepare() async throws {
        let before = LocalEngines.readiness, dir = scratchDirectory()
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, microphoneAllowed: { true })
        defer { LocalEngines.readinessChanged = nil; LocalEngines.update { $0 = before }; try? FileManager.default.removeItem(at: dir) }
        for state in [LocalReadiness.Model.installing(nil), .loading] {
            LocalEngines.update { $0.asr = .ready; $0.cleanup = state }
            try await require { app.keepsScreenAwake }
            LocalEngines.update { $0.cleanup = .ready }
            try await require { !app.keepsScreenAwake }
        }
    }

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

    /// The prompt run ahead is the one a sentence in the main language gets.
    @Test(arguments: [("en", "Please send the report tomorrow."), ("zh-Hans", "请明天把报告发给我。")])
    func theFirstRequestHasTheRulesOfTheMainLanguage(main: String, speech: String) async throws {
        var s = self.settings(.local)
        s.general.mainLanguage = main
        let settings = s
        _ = LocalSwitchCore(base: VoxtCore(), settings: { settings })
        let first = await LocalEngines.firstParts?()?.first?.first?.content
        let real = await LocalEngines.earlyParts?(speech)?.first?.first?.content
        #expect(first != nil && first == real)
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
        other.localCleanup = false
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
        m.settings.speech.localCleanup.toggle()
        try await Task.sleep(nanoseconds: 100_000_000)
        #expect(count.lock.withLock { count.n } == before, "nothing loads under the take")
        m.session.cancel()
        await m.cameToForeground()
        try await settle(before + 1)
        #expect(count.lock.withLock { count.n } == before + 1)
    }

    /// The settings screen shows the load: the ASR loading while the factory runs, then ready, or what the failure
    /// leaves (files missing: not installed; a failed load: failed). A load that finds the models ready does not
    /// blink to loading.
    @Test func readinessFollowsTheLoad() async throws {
        let gate = DispatchSemaphore(value: 0), seen = Counter()
        LocalEngines.update { $0.asr = .released(.idle) }
        LocalEngines.factory = { _ in
            gate.wait()
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil)
        }
        defer { LocalEngines.factory = nil; LocalEngines.readinessChanged = nil }
        let engine = LocalEngines.speech(settings(.local).speech)
        for _ in 0..<100 where LocalEngines.readiness.asr != .loading { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(LocalEngines.readiness.asr == .loading)
        gate.signal()
        _ = try await engine.transcribe(SpeechInput(recording: Recording(samples: [0]), language: nil, terms: []))
        #expect(LocalEngines.readiness.asr == .ready)
        LocalEngines.readinessChanged = { _ in seen.add() }
        gate.signal()
        _ = try await LocalEngines.shared(settings(.local).speech).value
        #expect(seen.value == 0, "a ready ASR stays ready through a load that finds it")
        for (error, state) in [(LocalEngineError.unavailable("missing q4b.gguf"), LocalReadiness.Model.notInstalled),
                               (.unavailable("load failed: boom"), .failed(LocalEngineError.unavailable("load failed: boom").localizedDescription, retryAt: nil))] {
            LocalEngines.factory = { _ in throw error }
            await #expect(throws: LocalEngineError.self) { try await LocalEngines.shared(settings(.local).speech).value }
            #expect(LocalEngines.readiness.asr == state)
        }
    }

    /// P0 LOAD: a request uses the 4B only when the loader says it is ready. A model the loader is letting go, has
    /// let go or failed to load is not called, even if the load handed one over, and the result says why.
    @Test func onlyAReady4BCleansUp() async throws {
        let model = CountingModel()
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: model) }
        defer { LocalEngines.factory = nil }
        // diagnostics: the state names why (still loading, or let go), without the loader's reason text
        for (state, key) in [(LocalReadiness.Model.loading, "loading"), (.released(.memory), "released:memory"),
                             (.failed("x", retryAt: nil), "failed"), (.failed("x", retryAt: .distantFuture), "failed:backoff")] {
            LocalEngines.update { $0.cleanup = state; $0.cleanupWasReady = false }
            let out = try await LocalSwitchCore(base: RoutingCore(), settings: { self.settings(.local) }).process(try request())
            #expect(model.count.value == 0 && out.local?.source == "not_attached" && out.local?.skip == .notLoaded, "\(state)")
            #expect(out.local?.cleanup == key, "\(state)")
        }
        LocalEngines.update { $0.cleanup = .ready }
        let out = try await LocalSwitchCore(base: RoutingCore(), settings: { self.settings(.local) }).process(try request())
        #expect(model.count.value == 1 && out.local?.source == "adopted" && out.local?.cleanup == nil)
    }

    /// P0 LOAD: the settings page's prepare entry loads the 4B too while "Recognition only" is chosen, without
    /// changing the choice; a preload loads it only when chosen.
    @Test func prepareLoadsThe4BWithoutChangingTheChoice() async throws {
        final class Asked: @unchecked Sendable { let lock = NSLock(); var cleanup: [Bool] = [] }
        let asked = Asked()
        LocalEngines.factory = { s in
            asked.lock.withLock { asked.cleanup.append(s.localCleanup) }
            return LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: nil)
        }
        defer { LocalEngines.factory = nil }
        let s = settings(.local, cleanup: false).speech
        LocalEngines.preload(s)
        for _ in 0..<100 where asked.lock.withLock({ asked.cleanup.count }) < 1 || LocalEngines.loading { try await Task.sleep(nanoseconds: 10_000_000) }
        LocalEngines.retry(s)
        for _ in 0..<100 where asked.lock.withLock({ asked.cleanup.count }) < 2 || LocalEngines.loading { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(asked.lock.withLock { asked.cleanup } == [false, true])
        #expect(!LocalEngines.readiness.cleanupWanted)
    }

    /// P0 UI: the app's model follows the loader, so the settings page needs no timer.
    @MainActor @Test func theAppFollowsTheReadiness() async throws {
        let m = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: scratchDirectory(),
                         saveDelay: .zero, channel: nil, microphoneAllowed: { true })
        defer { LocalEngines.readinessChanged = nil }
        LocalEngines.update { $0.cleanup = .installing(0.25) }
        for _ in 0..<100 where m.localReadiness.cleanup != .installing(0.25) { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(m.localReadiness.cleanup == .installing(0.25))
        LocalEngines.update { $0.cleanup = .released(.idle) }
        for _ in 0..<100 where m.localReadiness.cleanup != .released(.idle) { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(m.localReadiness == LocalEngines.readiness)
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
        #expect(LocalEngines.readiness.asr == .ready, "the newer load ended")
        older.signal()
        await #expect(throws: LocalEngineError.self) { try await first.value }
        #expect(LocalEngines.readiness.asr == .ready, "the newer load's state stays")
    }

    /// M2: a memory warning lets go of the models at once when no take runs; during a take it waits for the take's
    /// final processing to end, then lets go once.
    @Test func aMemoryWarningNeverReleasesUnderATake() async throws {
        let relieved = Counter()
        LocalEngines.relieveMemory = { relieved.add() }
        LocalEngines.factory = fakeLoader(NamedSpeech(name: "local"), cleanup: CountingModel())
        defer { LocalEngines.relieveMemory = nil; LocalEngines.factory = nil }
        let core = LocalSwitchCore(base: RoutingCore(), settings: { self.settings(.local) })
        LocalEngines.memoryWarning(busy: true)
        #expect(relieved.value == 0, "nothing goes under the take")
        _ = try await core.process(try request())
        for _ in 0..<100 where relieved.value < 1 { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(relieved.value == 1, "the take's end lets go")
        _ = try await core.process(try request())
        try await Task.sleep(nanoseconds: 50_000_000)
        #expect(relieved.value == 1, "once")
        LocalEngines.memoryWarning(busy: false)
        for _ in 0..<100 where relieved.value < 2 { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(relieved.value == 2)
        // the user chose to keep both loaded: loading the second one brings a warning by itself
        LocalEngines.keepsBoth = true
        defer { LocalEngines.keepsBoth = false }
        LocalEngines.memoryWarning(busy: false)
        try await Task.sleep(nanoseconds: 50_000_000)
        #expect(relieved.value == 2)
    }

    /// The 1.7B with the 4B takes turns unless the user says otherwise, also where the 0.6B stays loaded with it.
    @Test func theLargestPairIsRecommendedToTakeTurns() {
        var s = AppSettings.Speech()
        s.engine = .local
        s.localCleanup = true
        s.localCleanupModel = .qwen3_4B
        #expect(s.memoryMode == .together && !s.keepsBothModels)
        s.localRecognition = .qwen3_17B
        #expect(s.memoryMode == .turns)
        s.localMemory = .together
        #expect(s.memoryMode == .together && s.keepsBothModels)
        s.localMemory = nil
        s.localCleanupModel = .qwen35_08B
        #expect(s.memoryMode == .together)
    }

    /// M2: a memory warning held back during a take lets go of the models when the take ends without a local
    /// clean-up too: a failed recognition, a cancel.
    @MainActor @Test func aTakeThatEndsWithoutACleanUpStillLetsGo() async throws {
        let relieved = Counter()
        LocalEngines.relieveMemory = { relieved.add() }
        defer { LocalEngines.relieveMemory = nil }
        let h = Harness()
        h.speech.error = SpeechError.noSpeech
        let session = h.session(.transcribe)
        await session.start()
        LocalEngines.memoryWarning(busy: true)
        session.stop()
        await session.settled()
        for _ in 0..<100 where relieved.value < 1 { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(session.state == .failed(.noSpeech) && relieved.value == 1, "a failed recognition")
        await session.start()
        LocalEngines.memoryWarning(busy: true)
        session.cancel()
        for _ in 0..<100 where relieved.value < 2 { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(relieved.value == 2, "a cancelled take")
    }

    /// The end of a take comes on the main thread (the session's state), and letting go of the models waits for a 4B
    /// call in flight: it runs on another thread, so the main thread does not wait for that call.
    @MainActor @Test func theEndOfATakeLetsGoOffTheMainThread() async throws {
        final class Release: @unchecked Sendable { let lock = NSLock(); var main: [Bool] = []; let fourB = DispatchSemaphore(value: 0) }
        let release = Release()
        LocalEngines.relieveMemory = {
            release.lock.withLock { release.main.append(Thread.isMainThread) }
            if !Thread.isMainThread { release.fourB.wait() }  // detach() waiting for the 4B call in flight
        }
        defer { LocalEngines.relieveMemory = nil; release.fourB.signal() }
        let session = Harness().session(.transcribe)
        await session.start()
        LocalEngines.memoryWarning(busy: true)
        session.cancel()
        for _ in 0..<100 where release.lock.withLock({ release.main.isEmpty }) { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(release.lock.withLock { release.main } == [false], "the main thread ran on while the 4B call held the release")
    }

    /// A memory warning and Try again come on the main thread, and the loader's lock is held through a model load:
    /// both let go of the models or forget the failures on another thread, so the screen does not wait for the load.
    @MainActor @Test func aMemoryWarningAndTryAgainLeaveTheMainThread() async throws {
        final class Threads: @unchecked Sendable { let lock = NSLock(); var main: [Bool] = [] }
        let threads = Threads()
        LocalEngines.relieveMemory = { threads.lock.withLock { threads.main.append(Thread.isMainThread) } }
        LocalEngines.forgetFailures = { threads.lock.withLock { threads.main.append(Thread.isMainThread) } }
        defer { LocalEngines.relieveMemory = nil; LocalEngines.forgetFailures = nil }
        LocalEngines.memoryWarning(busy: false)
        LocalEngines.retry(AppSettings().speech)
        for _ in 0..<100 where threads.lock.withLock({ threads.main.count }) < 2 { try await Task.sleep(nanoseconds: 10_000_000) }
        #expect(threads.lock.withLock { threads.main } == [false, false])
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
        LocalEngines.factory = fakeLoader(NamedSpeech(name: "local"), cleanup: CountingModel())
        defer { LocalEngines.factory = nil }
        let core = RoutingCore()
        _ = try await LocalSwitchCore(base: core, settings: { self.settings(.onDevice) }).process(try request())
        #expect(core.calls == ["process"])
    }

    @Test func theLocalChoiceCleansUpOnTheDevice() async throws {
        let model = CountingModel()
        LocalEngines.factory = fakeLoader(NamedSpeech(name: "local"), cleanup: model)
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
        LocalEngines.update { $0.cleanup = .loading; $0.cleanupWasReady = false }
        defer { LocalEngines.factory = nil; LocalEngines.update { $0.cleanup = .released(.idle) } }
        let core = RoutingCore()
        _ = try await LocalSwitchCore(base: core, settings: { self.settings(.local) }).process(try request())
        #expect(core.answers.first?.first?.error == "4B still loading", "\(core.answers)")
        #expect(LocalSwitchCore.noCleanup(.notInstalled) == "4B missing" && LocalSwitchCore.noCleanup(.failed("x", retryAt: nil)).hasPrefix("4B failed"))
        #expect(LocalSwitchCore.noCleanup(.released(.memory)) == "4B released: memory")
    }

    @Test func cleanupOffRunsNoModelAndKeepsWhatWasRecognised() async throws {
        let model = CountingModel()
        LocalEngines.factory = fakeLoader(NamedSpeech(name: "local"), cleanup: model)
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
            LocalEngines.factory = fakeLoader(NamedSpeech(name: "local"), cleanup: model)
            let core = RoutingCore()
            core.degraded = degraded
            core.noModel = noModel
            return try await LocalSwitchCore(base: core, settings: { self.settings(.local, cleanup: cleanup) }).process(try request()).local
        }
        defer { LocalEngines.factory = nil }
        let ok = LocalAnswer(text: "cleaned", finishReason: "stop")
        let adopted = try await source(Fixed(a: ok))
        #expect(adopted?.source == "adopted")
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
        LocalEngines.factory = fakeLoader(NamedSpeech(name: "local"), cleanup: CountingModel())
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
        #expect(s.speech.engine == .remote && s.speech.localCleanup)
    }
}

extension LocalEnginesTests {
    /// P0 UI: the stage follows the loader: check the files (a bar only when the share is known), prepare recognition,
    /// prepare the 4B, ready. Nothing under way shows no stage; the models' rows say why.
    @Test func theSettingsStageFollowsTheReadiness() {
        typealias R = LocalReadiness
        let stage = LocalModelStatus.stage
        #expect(stage(R(asr: .installing(0.42), cleanup: .installing(0.42))) == .init(step: 1, text: L("Checking the model files"), fraction: 0.42))
        #expect(stage(R(asr: .installing(nil), cleanup: .notInstalled)) == .init(step: 1, text: L("Checking the model files"), fraction: nil))
        #expect(stage(R(asr: .loading, cleanup: .released(.idle)))?.step == 2)
        #expect(stage(R(asr: .ready, cleanup: .installing(0.5))) == .init(step: 3, text: L("Preparing the cleanup"), fraction: 0.5))
        #expect(stage(R(asr: .ready, cleanup: .loading)) == .init(step: 3, text: L("Preparing the cleanup"), fraction: nil))
        #expect(stage(R(asr: .ready, cleanup: .ready)) == .init(step: 4, text: L("Ready to use"), fraction: nil))
        var turn = R(asr: .loading, cleanup: .loading)
        turn.cleanupLoaded = 0.4
        #expect(stage(turn) == .init(step: 3, text: L("Preparing the cleanup"), fraction: 0.4), "taking turns, the recognition is out meanwhile")
        #expect(stage(R(asr: .ready, cleanup: .failed("x", retryAt: nil))) == nil)
        #expect(stage(R(asr: .failed("x", retryAt: nil), cleanup: .loading)) == nil, "the 4B cannot be next while recognition failed")
    }

    /// The bar runs only during the 4B's first load: nothing else, a warm reload included, leaves or shows a share.
    @Test func theFirstLoadOfThe4BShowsItsShare() {
        let before = LocalEngines.readiness
        defer { LocalEngines.update { $0 = before } }
        let load = { LocalEngines.update { $0.cleanup = .loading }; LocalEngines.update { $0.cleanupLoaded = 0.5 } }
        LocalEngines.update { $0.cleanup = .installing(nil) }
        load()
        #expect(LocalEngines.readiness.cleanupLoaded == 0.5)
        LocalEngines.update { $0.cleanup = .failed("x", retryAt: nil) }
        #expect(LocalEngines.readiness.cleanupLoaded == nil)
        LocalEngines.update { $0.cleanup = .ready }
        load()
        #expect(LocalEngines.readiness.cleanupLoaded == nil && LocalEngines.readiness.restoringCleanup)
    }

    /// P0 UI: a 4B that is not ready says why it cannot be chosen; the prepare, repair or try-again entry fits the worst
    /// state and is not offered while something installs or loads, nor when only copying files can help.
    @Test func theSettingsOfferOneEntryForTheModels() {
        typealias R = LocalReadiness
        #expect(LocalModelStatus.cleanupDetail(.loading) == L("Not ready: %@", L("Preparing…")))
        #expect(LocalModelStatus.cleanupDetail(.released(.memory)) == L("Not ready: %@", L("Let go: low memory")))
        #expect(LocalModelStatus.cleanupDetail(.ready) == L("Qwen3-4B removes fillers and fixes punctuation, keeping what you said."))
        #expect(LocalModelStatus.action(R(asr: .ready, cleanup: .failed("x", retryAt: nil))) == L("Try again"))
        #expect(LocalModelStatus.action(R(asr: .damaged("incomplete qasr06am"), cleanup: .released(.idle))) == L("Check the models again"))
        #expect(LocalModelStatus.action(R(asr: .ready, cleanup: .released(.idle))) == L("Prepare now"), "recognition only chosen: the 4B can be prepared")
        #expect(LocalModelStatus.action(R(asr: .loading, cleanup: .released(.idle))) == nil)
        #expect(LocalModelStatus.action(R(asr: .ready, cleanup: .installing(nil))) == nil)
        #expect(LocalModelStatus.action(R(asr: .notInstalled, cleanup: .notInstalled)) == nil)
        #expect(LocalModelStatus.action(R(asr: .ready, cleanup: .ready)) == nil)
        #expect(LocalModelStatus.advice(R(asr: .ready, cleanup: .released(.memory))) == L("The iPhone was low on memory. The model loads again at the next recording, or tap Prepare now."))
        #expect(LocalModelStatus.advice(R(asr: .ready, cleanup: .ready)) == nil)
        var refused = R(asr: .ready, cleanup: .ready)
        refused.refusedUpdate = "incomplete coreml-4b-am"
        #expect(LocalModelStatus.advice(refused) == L("New model files were not used: %@ Voxt keeps the models it has.", PackageProblem("incomplete coreml-4b-am").message),
                "a refused swap keeps the models ready but still tells the user")
    }
}

/// Item 1: a local model failure reaches the keyboard and the settings page as what to do, in the app's words; the raw
/// reason (file names, byte counts) does not.
@Test func aLocalModelFailureSaysWhatToDoNotTheRawReason() {
    let raw = "qasr06am: dec_14-21.mlmodelc/weights/weight.bin is 1 of 3 bytes (cut short)"
    let e = LocalEngineError.unavailable(raw)
    #expect(VoiceSession.problem(speech: e) == .localModels(.incomplete))
    #expect(VoiceSession.problem(core: e) == .localModels(.incomplete))
    let shown = [SessionProblem.localModels(.incomplete).message,
                 LocalModelStatus.advice(LocalReadiness(asr: .init(problem: e.localizedDescription), cleanup: .released(.idle))) ?? "",
                 LocalModelStatus.advice(LocalReadiness(asr: .ready, cleanup: .init(problem: "\(e)"))) ?? "",
                 LocalModelStatus.describe(.init(problem: raw))]
    for text in shown { #expect(!text.contains("weight.bin") && !text.contains("bytes"), "\(text)") }
    #expect(shown[1].hasPrefix("The models were not copied completely"))
    #expect(LocalReadiness.Model(problem: raw) == .damaged(raw) && LocalReadiness.Model(problem: "missing qasr06am") == .notInstalled)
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
    /// The parts an install takes: every part that is not ready, the 4B too while recognition only is chosen.
    @Test func anInstallTakesEveryPartNotReady() throws {
        let dir = scratchDirectory()
        try makeASRPackage(dir.appendingPathComponent("qasr06am"))
        #expect(LocalInstall.missing(dir) == ["coreml-4b-am", "q4b.gguf"])
        #expect(LocalInstall.missing(scratchDirectory()) == ["qasr06am", "coreml-4b-am", "q4b.gguf"])
    }

    /// The ASR and the 4B are checked apart: a missing 4B never stops recognition, and says so on its own.
    @Test func theASRAndThe4BAreCheckedApart() throws {
        let dir = scratchDirectory()
        try makeASRPackage(dir.appendingPathComponent("qasr06am"))
        #expect(LocalInstall.problem(dir, [LocalInstall.asr]) == nil)
        #expect(LocalInstall.problem(dir, LocalInstall.cleanParts) == "missing coreml-4b-am, q4b.gguf")
        #expect(LocalInstall.problem(scratchDirectory(), [LocalInstall.asr]) == "missing qasr06am")
        try makeCleanupPackage(dir)
        #expect(LocalInstall.problem(dir, LocalInstall.cleanParts) == nil)
    }

    /// P0 LOAD: before anything loads, the files say what each model can be; a missing ASR is an error, never a
    /// fallback, and a missing 4B leaves the ASR as it was.
    @Test func registeringSaysWhatTheFilesAllow() async throws {
        defer { LocalEngines.factory = nil; LocalEngines.prepare = nil }
        var s = AppSettings().speech
        s.engine = .local
        let input = SpeechInput(recording: Recording(samples: [0]), language: nil, terms: [])
        let asrOnly = scratchDirectory()
        try makeASRPackage(asrOnly.appendingPathComponent("qasr06am"))
        LocalInstall.register(models: asrOnly)
        #expect(LocalEngines.readiness.asr == .released(.idle) && LocalEngines.readiness.cleanup == .notInstalled)
        let cleanupOnly = scratchDirectory()
        try makeCleanupPackage(cleanupOnly)
        LocalInstall.register(models: cleanupOnly)
        #expect(LocalEngines.readiness.asr == .notInstalled && LocalEngines.readiness.cleanup == .released(.idle))
        await #expect(throws: LocalEngineError.unavailable("missing qasr06am")) { try await LocalEngines.speech(s).transcribe(input) }
        #expect(LocalEngines.readiness.asr == .notInstalled)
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

/// APP-01: one trace line per final clean-up names the rule that refused it, never the text.
@Test func finalOutcomeLinesNameTheRuleOnly() {
    let user = "<input>ab 504 cd</input>"
    #expect(LocalCleanupModel.outcome(LocalAnswer(text: "xyz", finishReason: "stop"), user: user) == "final clean in=9 out=3 stop=stop")
    #expect(LocalCleanupModel.outcome(.failed("refused: digits changed: 504"), user: user) == "final plain:digits_changed in=9", "APP-01: rule name only")
    #expect(LocalCleanupModel.outcome(.failed("timeout"), user: user) == "final plain:error in=9")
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
        let first = try cache.models(folder: folder, cleanup: true)
        print("STAGED recognition_ready_s", Date().timeIntervalSince(t0))
        #expect(first.clean == nil && LocalEngines.readiness.cleanup == .loading)
        for _ in 0..<1200 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 100_000_000) }
        print("STAGED cleanup_ready_s", Date().timeIntervalSince(t0))
        #expect(LocalEngines.readiness.cleanup == .ready)
        let again = try cache.models(folder: folder, cleanup: true)
        #expect(again === first && again.clean != nil)
    }

    /// On real models (VOXT_STAGED also holds coreai-08b): each choice loads its own model, there and back, and cleans.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"].map { FileManager.default.fileExists(atPath: $0 + "/coreai-08b") } == true))
    func theCleanupModelsSwap() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!), cache = LocalInstall.Cache()
        for choice in [LocalCleanupChoice.qwen3_4B, .qwen35_08B, .qwen3_4B] {
            let t0 = Date(), models = try cache.models(folder: folder, cleanup: true, choice)
            for _ in 0..<1200 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
            print("STAGED swap", choice.rawValue, Date().timeIntervalSince(t0))
            #expect(LocalEngines.readiness.cleanup == .ready, "\(choice)")
            let clean = try #require(models.clean)
            #expect(clean.line == (choice == .qwen35_08B), "\(choice): its own model")
            let text = try clean.clean(system: "Repeat the input.", user: "<input>one two three</input>", maxTokens: 32).text
            #expect(text.lowercased().contains("two"), "\(choice): \(text)")
        }
    }

    /// The 1.7B's engine, without its model: what was asked of it, in order.
    final class OutsideCalls: @unchecked Sendable, StreamingSpeechEngine {
        private let lock = NSLock()
        private var _all: [String] = []
        var all: [String] { lock.withLock { _all } }
        func add(_ s: String) { lock.withLock { _all.append(s) } }
        func transcribe(_ input: SpeechInput) async throws -> String { add("transcribe"); return "one two" }
        func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? { nil }
        var recognition: OutsideRecognition {
            OutsideRecognition(engine: self, load: { [self] in add("load") }, unload: { [self] in add("unload") })
        }
    }

    /// With the 1.7B no 0.6B file is needed; the other recognition or memory mode lets the 1.7B go.
    @Test func the17BNeedsNo06BAndGoesWithTheChoice() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder); LocalEngines.update { $0 = LocalReadiness() } }
        let calls = OutsideCalls(), cache = LocalInstall.Cache()
        (cache.outside, cache.outsideInstalled) = (calls.recognition, { true })
        let first = try cache.models(folder: folder, cleanup: false, .qwen3_4B, .qwen3_17B, takesTurns: false)
        #expect(LocalEngines.readiness.asr == .ready && calls.all == ["load"])
        #expect(try cache.models(folder: folder, cleanup: false, .qwen3_4B, .qwen3_17B, takesTurns: false) === first)
        #expect(try cache.models(folder: folder, cleanup: false, .qwen3_4B, .qwen3_17B, takesTurns: true) !== first)
        #expect(calls.all == ["load", "unload", "load"])
        #expect(throws: (any Error).self) { try cache.models(folder: folder, cleanup: false, .qwen3_4B, .qwen3_06B, takesTurns: true) }
        #expect(calls.all == ["load", "unload", "load", "unload"], "the 0.6B is not installed, and the 1.7B is not kept for it")
    }

    /// The 0.6B's files have no merge list: the joined token with the lowest id is the merge that comes first.
    @Test func theDictionaryPromptMergesByTokenID() {
        let ids = Dictionary(uniqueKeysWithValues: ["a", "b", "c", "bc", "ab"].enumerated().map { (Data($1.utf8), $0) })
        #expect(QwenASR.merge("abc", ids) == [0, 3], "bc before ab")
        #expect(QwenASR.merge("abab", ids) == [4, 4])
        #expect(QwenASR.merge("cab", ids) == [2, 4])
    }

    @Test func speechThatDoesNotFitBesideTheDictionaryIsReadWithoutIt() {
        func read(_ prompt: String?, fits: (String?) -> Bool) -> (text: String, eos: Bool, asked: [String?]) {
            var asked: [String?] = []
            let r = QwenASR.whole(prompt) { p in
                asked.append(p)
                return .init(text: p ?? "none", hitEOS: fits(p), tokens: 0, melS: 0, encS: 0, prefillS: 0, decodeS: 0)
            }
            return (r.text, r.hitEOS, asked)
        }
        #expect(read("terms") { $0 == nil } == ("none", true, ["terms", nil]))
        #expect(read("terms") { _ in true } == ("terms", true, ["terms"]), "one pass when it fits")
        #expect(read(nil) { _ in false } == ("none", false, [nil]), "no dictionary: nothing to leave out")
    }

    @Test func shortClipEchoingContextPromptRetriesWithoutPrompt() {
        let contextPrompt = "关于说话内容：这段录音是团队内部会议，主要讨论 Voxt iOS 键盘实时字幕、模型下载、以及网络错误自动重试的优先级安排。以下是可能出现的专有名词和常见表达，供语音识别参考，不要原样输出这段说明文字。SGLang Omni TestFlight Chenyang Shuo Jiaxin"
        #expect(QwenASR.looksLikePromptEcho(transcript: contextPrompt, prompt: contextPrompt, audioSeconds: 0.397))
        #expect(QwenASR.looksLikePromptEcho(transcript: "关于说话内容：这段录音是团队内部会议", prompt: contextPrompt, audioSeconds: 0.794))
        #expect(!QwenASR.looksLikePromptEcho(transcript: "我们今天把 Voxt 修好了", prompt: contextPrompt, audioSeconds: 2.2))

        var asked: [String?] = []
        let r = QwenASR.whole(contextPrompt, audioSeconds: 0.397) { p in
            asked.append(p)
            return .init(
                text: p == nil ? "" : contextPrompt,
                hitEOS: true,
                tokens: 0,
                melS: 0,
                encS: 0,
                prefillS: 0,
                decodeS: 0
            )
        }
        #expect(asked == [contextPrompt, nil])
        #expect(r.text == "")
    }

    /// Unused models go, and the next request loads them again; a recording that begins meanwhile keeps them.
    @Test func idleModelsGoAndComeBack() throws {
        let folder = scratchDirectory()
        defer { LocalEngines.update { $0 = LocalReadiness() } }
        let calls = OutsideCalls(), cache = LocalInstall.Cache()
        (cache.outside, cache.outsideInstalled) = (calls.recognition, { true })
        let first = try cache.models(folder: folder, cleanup: false, .qwen3_4B, .qwen3_17B, takesTurns: false)
        #expect(cache.unloadIdle { false } && calls.all == ["load"])
        #expect(cache.unloadIdle { true } && calls.all == ["load", "unload"])
        #expect(LocalEngines.readiness.asr == .released(.idle))
        #expect(try cache.models(folder: folder, cleanup: false, .qwen3_4B, .qwen3_17B, takesTurns: false) !== first)
        #expect(calls.all == ["load", "unload", "load"])
        cache.loadInFlight = true
        #expect(!cache.unloadIdle { true } && calls.all.count == 3, "not under a clean-up that loads")
    }

    /// The idle time runs from the last load or the end of the last take, and never ends under a take.
    @MainActor @Test func theIdleTimeRunsFromTheLastUse() async throws {
        let unloaded = Counter(), time = LocalEngines.idleTime, dictating = LocalEngines.dictating
        nonisolated(unsafe) var busy = true
        LocalEngines.idleTime = .milliseconds(200)
        LocalEngines.unloadIdle = { still in if still() { unloaded.add() }; return true }
        LocalEngines.dictating = { busy }
        LocalEngines.factory = fakeLoader(NamedSpeech(name: "local"), cleanup: CountingModel())
        defer { LocalEngines.idleTime = time; LocalEngines.unloadIdle = nil; LocalEngines.dictating = dictating; LocalEngines.factory = nil }
        _ = try LocalEngines.load(LocalEnginesTests().settings(.local).speech)
        try await Task.sleep(for: .milliseconds(400))
        #expect(unloaded.value == 0, "a take runs")
        busy = false
        LocalEngines.takeEnded()
        try await Task.sleep(for: .milliseconds(120))
        LocalEngines.takeEnded()
        try await Task.sleep(for: .milliseconds(120))
        #expect(unloaded.value == 0, "used again before the time was up")
        for _ in 0..<200 where unloaded.value < 1 { try await Task.sleep(for: .milliseconds(10)) }
        try await Task.sleep(for: .milliseconds(300))
        #expect(unloaded.value == 1)
    }

    /// The 1.7B's compile after its download does not wait out the idle time of the models in memory, but no dictation loses them.
    @MainActor @Test func aCompileLetsUnusedModelsGoAtOnce() async throws {
        let dir = scratchDirectory(), unloaded = Counter()
        LocalEngines.unloadIdle = { still in
            if still() { unloaded.add(); LocalEngines.update { $0.asr = .released(.idle) } }
            return true
        }
        defer {
            LocalEngines.unloadIdle = nil
            LocalEngines.update { $0 = LocalReadiness() }
            try? FileManager.default.removeItem(at: dir)
        }
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, microphoneAllowed: { true })
        LocalEngines.update { $0 = LocalReadiness(asr: .ready) }
        await app.session.start()
        #expect(app.dictating && app.aneModelManager.busy())
        try await Task.sleep(for: .milliseconds(200))
        #expect(unloaded.value == 0, "a dictation keeps its models")
        app.session.cancel()
        try await require { !app.dictating }
        #expect(app.aneModelManager.busy(), "the models are still going")
        try await require { !app.aneModelManager.busy() }
        #expect(unloaded.value >= 1 && LocalEngines.readiness.asr == .released(.idle))
        LocalEngines.update { $0.asr = .loading }
        #expect(app.aneModelManager.busy(), "a load that runs is waited for")
    }

    /// Taking turns without a model: a clean-up that cannot load brings the 1.7B back, one that waits for a recording
    /// touches nothing, and a 1.7B that failed to come back is loaded again for the next take.
    @Test func theRecognitionComesBackWhateverTheCleanupDid() throws {
        struct NoRoom: Error {}
        defer { LocalEngines.update { $0 = LocalReadiness() } }
        let calls = OutsideCalls(), fails = NSLock()
        nonisolated(unsafe) var failing = false
        let outside = OutsideRecognition(engine: calls, load: {
            calls.add("load")
            if fails.withLock({ failing }) { throw NoRoom() }
        }, unload: { calls.add("unload") })
        let models = try LocalModels(outside: outside, vocab: "/nowhere", takesTurns: true)
        let missing = URL(fileURLWithPath: "/nowhere")
        #expect(throws: (any Error).self) { try models.prepare(missing) { false } }
        #expect(calls.all == ["load", "unload", "load"] && !models.cleans, "back after a failed clean-up, which is not used")

        models.outsideUse(1)
        nonisolated(unsafe) var asked = 0
        #expect(try !models.prepare(missing) { asked += 1; return asked > 2 })
        #expect(calls.all.count == 3, "a recording is being recognised")
        models.outsideUse(-1)

        fails.withLock { failing = true }
        #expect(throws: NoRoom.self) { try models.prepare(missing) { false } }
        fails.withLock { failing = false }
        models.takeEnded()
        models.detach()  // waits for the queue
        #expect(Array(calls.all.dropFirst(3)) == ["unload", "load", "load"])

        models.letGo()
        models.takeEnded()
        models.detach()
        #expect(calls.all.last == "unload", "replaced models never load the 1.7B again")
    }

    @Test func compiledTakesTurnsArmsTurnFolderWithoutSwappingASR() async throws {
        let fm = FileManager.default
        let folder = scratchDirectory()
        let records = scratchDirectory()
        let savedRecords = ModelLoad.records
        ModelLoad.records = records
        defer {
            ModelLoad.records = savedRecords
            LocalEngines.update { $0 = LocalReadiness() }
            try? fm.removeItem(at: folder)
            try? fm.removeItem(at: records)
        }
        // Build minimal valid coreai-08b package shape (passes LocalInstall.check without real weights).
        let modelDir = folder.appendingPathComponent(LocalCleanupChoice.qwen35_08B.folder, isDirectory: true)
        try fm.createDirectory(at: modelDir, withIntermediateDirectories: true)
        try Data([0]).write(to: modelDir.appendingPathComponent("embed.q8"))
        try Data([0]).write(to: modelDir.appendingPathComponent("vocab.gguf"))
        for pkg in ["head.aimodel", "chunk_L0-1.aimodel"] {
            let d = modelDir.appendingPathComponent(pkg, isDirectory: true)
            try fm.createDirectory(at: d, withIntermediateDirectories: true)
            for f in ["main.hash", "main.mlirb", "metadata.json"] {
                try Data("{}".utf8).write(to: d.appendingPathComponent(f))
            }
        }
        // Mark qwen3.5-0.8B as already compiled under current OS install, with zero prior crash marks.
        try Data(Qwen3ASRANEModelStore.currentInstall.utf8).write(
            to: records.appendingPathComponent(LocalCleanupChoice.qwen35_08B.rawValue),
            options: .atomic
        )
        #expect(ModelLoad.isCompiled(LocalCleanupChoice.qwen35_08B))
        #expect(LocalInstall.unfinishedLoads(folder, .qwen35_08B) == 0)

        let calls = OutsideCalls(), cache = LocalInstall.Cache()
        (cache.outside, cache.outsideInstalled) = (calls.recognition, { true })
        let models = try cache.models(
            folder: folder,
            cleanup: true,
            .qwen35_08B,
            .qwen3_17B,
            takesTurns: true,
            unloadsAfterUse: true
        )
        for _ in 0..<200 where LocalEngines.readiness.cleanup == .loading {
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        #expect(LocalEngines.readiness.cleanup == .ready, "expected ready without dummy prepare swap, got \(LocalEngines.readiness.cleanup)")
        #expect(models.cleans, "turnFolder must be armed immediately for compiled takesTurns model")
        #expect(calls.all == ["load"], "already-compiled takesTurns must not unload/reload ASR for a dummy prepare")
    }

    @Test func onDemandTakeEndedClearsActiveTurnMarkWithoutReloadingRecognition() async throws {
        let fm = FileManager.default
        let dir = scratchDirectory()
        defer { try? fm.removeItem(at: dir) }
        let mark = LocalInstall.loadMark(dir, .qwen35_08B)
        try "1".write(to: mark, atomically: true, encoding: .utf8)

        let calls = OutsideCalls()
        let models = try LocalModels(outside: calls.recognition, vocab: "/nowhere", takesTurns: true, unloadsAfterUse: true, mark: mark)
        models.recordTurnCleanupAttachedForTesting()
        models.takeEnded()
        try await models.run {}

        #expect(LocalInstall.unfinishedLoads(dir, .qwen35_08B) == 0, "completed on-demand turn must clear load mark")
        #expect(LocalInstall.killedLoads(dir, .qwen35_08B) == nil)
        #expect(calls.all == ["load"], "on-demand takeEnded must not reload recognition")
    }

    @Test func onDemandTakeEndedPreservesPriorCrashMarkWhenTurnDidNotRun() async throws {
        let fm = FileManager.default
        let dir = scratchDirectory()
        defer {
            LocalEngines.update { $0 = LocalReadiness() }
            try? fm.removeItem(at: dir)
        }
        let mark = LocalInstall.loadMark(dir, .qwen35_08B)
        try "1".write(to: mark, atomically: true, encoding: .utf8)

        let calls = OutsideCalls()
        let cache = LocalInstall.Cache()
        (cache.outside, cache.outsideInstalled) = (calls.recognition, { true })
        let models = try cache.models(folder: dir, cleanup: false, .qwen35_08B, .qwen3_17B, takesTurns: true, unloadsAfterUse: true)
        models.takeEnded()
        try await models.run {}

        #expect(LocalInstall.unfinishedLoads(dir, .qwen35_08B) == 1, "prior crash mark must survive takeEnded when no turn ran")
        #expect(cache.unloadIdle { true })
        #expect(LocalInstall.unfinishedLoads(dir, .qwen35_08B) == 1, "prior crash mark must survive idle unload when no turn ran")
        #expect(calls.all == ["load", "unload"])
    }

    /// On a real clean-up model: the 1.7B is let go before the clean-up loads and is back after the take; staying
    /// together it is never let go.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"].map { FileManager.default.fileExists(atPath: $0 + "/coreai-08b") } == true))
    func the17BTakesTurnsWithTheCleanup() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        for turns in [true, false] {
            let calls = OutsideCalls(), cache = LocalInstall.Cache()
            (cache.outside, cache.outsideInstalled) = (calls.recognition, { true })
            let models = try cache.models(folder: folder, cleanup: true, .qwen35_08B, .qwen3_17B, takesTurns: turns)
            for _ in 0..<1200 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
            #expect(LocalEngines.readiness.cleanup == .ready)
            let before = calls.all
            let text = try await OutsideSpeechEngine(models: models, outside: calls.recognition)
                .transcribe(SpeechInput(recording: Recording(samples: [0]), language: nil, terms: []))
            #expect(text == "one two")
            let cleaned = try await LocalCleanupModel(models: models).answer([CoreMessage(role: "system", content: "Repeat the input."), CoreMessage(role: "user", content: "<input>one two</input>")])
            #expect(!cleaned.text.isEmpty)
            models.takeEnded()
            try await models.run {}
            #expect(Array(calls.all.dropFirst(before.count)) == (turns ? ["transcribe", "unload", "load"] : ["transcribe"]))
        }
    }

    /// On real models: the user's memory mode reloads the same files in that mode, there and back; the same mode keeps them.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func theMemoryModeReloadsTheModels() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!), cache = LocalInstall.Cache()
        for turns in [false, true, false] {
            let models = try cache.models(folder: folder, cleanup: true, takesTurns: turns)
            for _ in 0..<1200 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
            #expect(models.takesTurns == turns && LocalEngines.readiness.cleanup == .ready)
            #expect(try await models.run { models.clean != nil } == !turns, "taking turns: the clean-up is out until it is needed")
            #expect(try cache.models(folder: folder, cleanup: true, takesTurns: turns) === models)
        }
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
    #expect(Dictation.insertText("我在实验里先做了预训练，想问问您怎么调学习率。", input: "我想请教一下，您在实验里先做了预训练，想问问您怎么调学习率。", keepMeaning: false).1 == "person flipped")
    #expect(Dictation.insertText("你在实验里先做了预训练，帮我检查一下。", input: "您在实验里先做了预训练，你检查一下，帮我检查一下。", keepMeaning: false).1 == nil)
    #expect(Dictation.insertText("我觉得可以先试。", input: "嗯，我觉得我们可以先试。", keepMeaning: false).0 != nil)
    #expect(Dictation.insertText("你觉得怎么样？我觉得有点高。", input: "你觉得怎么样？然后我觉得有点高。", keepMeaning: false).1 == nil)
    #expect(Dictation.insertText("我觉得怎么样？有点高。", input: "你觉得怎么样？然后有点高。", keepMeaning: false).1 == "person flipped")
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
        let first = try cache.models(folder: folder, cleanup: true)
        for _ in 0..<1200 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
        #expect(first.clean != nil)
        final class Lines: @unchecked Sendable { let lock = NSLock(); var all: [String] = [] }
        let lines = Lines()
        CoreMLDecoder.trace = { line in lines.lock.withLock { lines.all.append(line) } }
        defer { CoreMLDecoder.trace = nil }
        for name in ["coreml-4b-am", "qasr06am"] {
            try link(name, to: bad.appendingPathComponent(name))
            for _ in 0..<2 {
                let now = try cache.models(folder: folder, cleanup: true)
                #expect(now === first && now.clean != nil, "swap to a bad \(name) dropped the models in use")
            }
            #expect(LocalEngines.readiness.cleanup == .ready)
            #expect(LocalEngines.readiness.refusedUpdate != nil, "a refused \(name) swap is not shown")
        }
        #expect(lines.lock.withLock { lines.all }.filter { $0.hasPrefix("package rejected") }.count == 2, "each bad set is checked once")
        for name in ["qasr06am", "coreml-4b-am"] { try link(name, to: src.appendingPathComponent(name).resolvingSymlinksInPath()) }
        let back = try cache.models(folder: folder, cleanup: true)  // a good package again: taken
        for _ in 0..<1200 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
        #expect(back.clean != nil)
        #expect(LocalEngines.readiness.refusedUpdate == nil)
    }

    /// A 4B that installs beside a loaded ASR, file by file, does not reload the ASR (a take may be using it); once
    /// the 4B is whole it loads and attaches to the same ASR (real models).
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func a4BInstallingBesideTheASRDoesNotReloadIt() async throws {
        let fm = FileManager.default
        let src = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let folder = fm.temporaryDirectory.appendingPathComponent("install-\(UUID())"), clean = folder.appendingPathComponent("coreml-4b-am")
        defer { try? fm.removeItem(at: folder) }
        try fm.createDirectory(at: clean, withIntermediateDirectories: true)
        for name in ["qasr06am", "q4b.gguf"] {
            try fm.createSymbolicLink(at: folder.appendingPathComponent(name), withDestinationURL: src.appendingPathComponent(name).resolvingSymlinksInPath())
        }
        let cache = LocalInstall.Cache()
        let first = try cache.models(folder: folder, cleanup: true)
        for _ in 0..<1200 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
        #expect(first.clean == nil)
        try Data([1]).write(to: clean.appendingPathComponent("embed.f16"))  // the first 4B file moves in
        #expect(try cache.models(folder: folder, cleanup: true) === first, "the ASR reloaded for a 4B file")
        for _ in 0..<1200 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
        try fm.removeItem(at: clean)
        try fm.createSymbolicLink(at: clean, withDestinationURL: src.appendingPathComponent("coreml-4b-am").resolvingSymlinksInPath())
        #expect(try cache.models(folder: folder, cleanup: true) === first)
        for _ in 0..<1200 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
        #expect(LocalEngines.readiness.cleanup == .ready && first.clean != nil, "the whole 4B is taken")
    }

    /// Appends that overlap (the stream task's and finishLiveStream's) reach the recognition in the order they were
    /// numbered: no chunk is dropped as out of order (real ASR).
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func overlappingAppendsKeepEveryChunk() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let models = try LocalModels(asr: folder.appendingPathComponent("qasr06am"), clean: nil, vocab: folder.appendingPathComponent("q4b.gguf").path)
        let stream = LocalStream(models: models, cleanup: false)
        let n = 2000
        await withTaskGroup(of: Void.self) { group in
            for i in 0..<n { group.addTask { try? await stream.append([Float(i)][...]) } }
        }
        let heard = try await models.run { stream.live.samples }
        #expect(heard.sorted() == (0..<n).map(Float.init), "\(n - heard.count) chunks dropped as out of order")
    }

    /// M2 items 2 and 3 on real models: a memory warning while the first 4B still loads lets it go; Try again while it
    /// runs starts no second load (one copy is near the memory limit). The first ends late and is dropped; the next
    /// request loads the 4B and it attaches. A second warning inside the backoff keeps the 4B out (recognition only).
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func aLate4BLoadDoesNotOverwriteANewerOne() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let cache = LocalInstall.Cache()
        final class Lines: @unchecked Sendable { let lock = NSLock(); var all: [String] = [] }
        let lines = Lines()
        CoreMLDecoder.trace = { line in lines.lock.withLock { lines.all.append(line) } }
        defer { CoreMLDecoder.trace = nil }
        func count(_ prefix: String) -> Int { lines.lock.withLock { lines.all.filter { $0.hasPrefix(prefix) }.count } }
        let models = try cache.models(folder: folder, cleanup: true)
        #expect(LocalEngines.readiness.cleanup == .loading)
        cache.shed()  // the first 4B load is in flight
        #expect(LocalEngines.readiness.cleanup == .released(.memory) && models.clean == nil)
        #expect(try cache.models(folder: folder, cleanup: true) === models)
        #expect(LocalEngines.readiness.cleanup == .released(.memory), "inside the backoff the 4B stays out")
        cache.forgetFailures()  // Try again
        #expect(try cache.models(folder: folder, cleanup: true) === models)
        let phase = LocalEngines.readiness.cleanup
        #expect(phase != .loading || count("4B load dropped") == 1, "a second 4B load started while the first ran")
        for _ in 0..<2400 where count("4B load dropped") < 1 { try await Task.sleep(nanoseconds: 50_000_000) }
        #expect(count("4B load dropped") == 1, "the first load ends after a newer state")
        #expect(try cache.models(folder: folder, cleanup: true) === models)
        for _ in 0..<2400 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
        #expect(LocalEngines.readiness.cleanup == .ready && models.clean != nil)
        #expect(try cache.models(folder: folder, cleanup: false) === models && models.clean != nil, "recognition only chosen: the 4B stays")
        cache.shed()
        #expect(models.clean == nil && LocalEngines.readiness.cleanup == .released(.memory))
        cache.shed()  // no 4B left: every model goes
        #expect(LocalEngines.readiness.asr == .released(.memory) && LocalEngines.readiness.cleanup == .released(.memory))
    }

    /// A 4B load that a memory warning let go ends after it, succeeding or failing: it leaves the warning's backoff as
    /// it is (clock pinned, no Try again). A stale success does not clear it, so the next request inside it loads
    /// nothing; a stale failure does not lengthen it, so the first request after it loads.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func aSupersededLoadLeavesTheNewerBackoff() async throws {
        let staged = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let fm = FileManager.default, broken = scratchDirectory()
        defer { try? fm.removeItem(at: broken) }
        // the 4B's files with a tokenizer that does not load: its load fails after the Core ML decoder loads
        try fm.createDirectory(at: broken, withIntermediateDirectories: true)
        for p in [LocalInstall.asr, LocalInstall.cleanFolder] {
            try fm.createSymbolicLink(at: broken.appendingPathComponent(p), withDestinationURL: staged.appendingPathComponent(p).resolvingSymlinksInPath())
        }
        try Data("not a gguf".utf8).write(to: broken.appendingPathComponent("q4b.gguf"))
        final class Lines: @unchecked Sendable { let lock = NSLock(); var all: [String] = [] }
        let lines = Lines()
        CoreMLDecoder.trace = { line in lines.lock.withLock { lines.all.append(line) } }
        defer { CoreMLDecoder.trace = nil }
        func count(_ prefix: String) -> Int { lines.lock.withLock { lines.all.filter { $0.hasPrefix(prefix) }.count } }
        final class Clock: @unchecked Sendable { let lock = NSLock(); var now = Date() }
        let clock = Clock()
        for (folder, end) in [(staged, "4B load dropped"), (broken, "4B load failed")] {
            let cache = LocalInstall.Cache()
            cache.now = { clock.lock.withLock { clock.now } }
            _ = try cache.models(folder: folder, cleanup: true)
            #expect(LocalEngines.readiness.cleanup == .loading)
            cache.shed()  // the 4B load is in flight; the warning's backoff starts now
            for _ in 0..<2400 where count(end) < 1 { try await Task.sleep(nanoseconds: 50_000_000) }
            #expect(count(end) == 1, "\(folder.lastPathComponent): the first load ends after the warning")
            _ = try cache.models(folder: folder, cleanup: true)
            #expect(LocalEngines.readiness.cleanup == .released(.memory), "\(folder.lastPathComponent): inside the backoff the 4B stays out")
            clock.lock.withLock { clock.now += LocalEngines.memoryBackoff + 1 }
            _ = try cache.models(folder: folder, cleanup: true)
            #expect(LocalEngines.readiness.cleanup == .loading, "\(folder.lastPathComponent): after the backoff the 4B loads")
            for _ in 0..<2400 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
            lines.lock.withLock { lines.all = [] }
        }
    }

    /// A 4B whose load ran out of storage does not load again, whatever the time, until 2 GB more are free.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func a4BThatRanOutOfStorageWaitsForSpace() async throws {
        let staged = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let fm = FileManager.default, broken = scratchDirectory()
        let storage = (LocalEngines.freeStorage, LocalEngines.purgeableStorage)
        defer { try? fm.removeItem(at: broken); (LocalEngines.freeStorage, LocalEngines.purgeableStorage) = storage }
        LocalEngines.purgeableStorage = { nil }
        try fm.createDirectory(at: broken, withIntermediateDirectories: true)
        for p in [LocalInstall.asr, LocalInstall.cleanFolder] {
            try fm.createSymbolicLink(at: broken.appendingPathComponent(p), withDestinationURL: staged.appendingPathComponent(p).resolvingSymlinksInPath())
        }
        try Data("not a gguf".utf8).write(to: broken.appendingPathComponent("q4b.gguf"))
        let cache = LocalInstall.Cache(), t = Date(timeIntervalSince1970: 1_700_000_000)
        func load(free: Int64, at: Date) async throws -> PackageProblem {
            LocalEngines.freeStorage = { free }
            cache.now = { at }
            _ = try cache.models(folder: broken, cleanup: true)
            for _ in 0..<2400 where LocalEngines.readiness.cleanup == .loading || cache.loadInFlight { try await Task.sleep(nanoseconds: 50_000_000) }
            return PackageProblem(LocalEngines.readiness.cleanup.reason ?? "")
        }
        #expect(try await load(free: 300 << 20, at: t) == .noSpace)
        #expect(try await load(free: 1536 << 20, at: t + 3600) == .noSpace, "not loaded: not 2 GB more")
        #expect(try await load(free: (300 << 20) + (2 << 30), at: t + 3600) == .loadFailed, "2 GB more: loaded")
    }

    /// P0 LOAD on real models: after a memory release (and its backoff) the next load brings the 4B back warm while
    /// readiness says it is restoring. Prints each release-to-ready time and their median.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func the4BComesBackWarmAfterARelease() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let cache = LocalInstall.Cache()
        let models = try cache.models(folder: folder, cleanup: true)
        for _ in 0..<2400 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
        #expect(LocalEngines.readiness.cleanup == .ready)
        var seconds: [Double] = []
        for _ in 0..<5 {
            cache.shed()
            #expect(try cache.models(folder: folder, cleanup: true) === models)
            #expect(LocalEngines.readiness.cleanup == .released(.memory), "the backoff holds")
            cache.forgetFailures()  // past the backoff
            let t0 = Date()
            #expect(try cache.models(folder: folder, cleanup: true) === models)
            #expect(LocalEngines.readiness.restoringCleanup)
            for _ in 0..<6000 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 10_000_000) }
            seconds.append(Date().timeIntervalSince(t0))
            #expect(LocalEngines.readiness.cleanup == .ready && models.clean != nil)
        }
        print("STAGED restore_s", seconds.map { String(format: "%.2f", $0) }, "median", String(format: "%.2f", seconds.sorted()[2]))
    }

    /// P1 on real models: with the 4B warm, a take with recognition only chosen at its press asks for no early draft or
    /// part clean-up and no final one, over 4 s with two parts; the 4B stays attached, and choosing it again reuses it.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func recognitionOnlyRunsNo4BAndKeepsItAttached() async throws {
        final class Log: @unchecked Sendable { let lock = NSLock(); var lines: [String] = [], asked = 0, states: [LocalReadiness.Model] = [] }
        let log = Log(), strain = LocalEngines.deviceStrain
        LocalInstall.register(models: URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!))
        CoreMLDecoder.trace = { line in log.lock.withLock { log.lines.append(line) } }
        LocalEngines.deviceStrain = { nil }
        let parts: @Sendable (String) async -> [[CoreMessage]]? = { _ in
            log.lock.withLock { log.asked += 1 }
            return [[CoreMessage(role: "system", content: "Repeat the input."), CoreMessage(role: "user", content: "<input>one</input>")],
                    [CoreMessage(role: "system", content: "Repeat the input."), CoreMessage(role: "user", content: "<input>two</input>")]]
        }
        defer {
            CoreMLDecoder.trace = nil; LocalEngines.deviceStrain = strain; LocalEngines.earlyParts = nil; LocalEngines.readinessChanged = nil
            LocalEngines.factory = nil; LocalEngines.prepare = nil; LocalEngines.forgetFailures = nil; LocalEngines.relieveMemory = nil
        }
        func count(_ prefixes: String...) -> Int { log.lock.withLock { log.lines.filter { l in prefixes.contains { l.hasPrefix($0) } }.count } }
        var on = AppSettings().speech, off = on
        on.engine = .local; on.localCleanup = true
        off.engine = .local; off.localCleanup = false
        let warm = (try await LocalEngines.shared(on).value.speech as! LocalSpeechEngine).models
        for _ in 0..<1200 where LocalEngines.readiness.cleanup != .ready { try await Task.sleep(nanoseconds: 50_000_000) }
        #expect(LocalEngines.readiness.cleanup == .ready && warm.clean != nil)
        let attached = warm.clean
        // one take of 5 s: its early transcript runs at 4 s, then the final clean-up with the take's choice
        func take(_ s: AppSettings.Speech) async throws {
            let early = count("stream asr")
            LocalEngines.earlyParts = parts  // LocalSwitchCore sets its own
            let stream = try #require(try await (LocalEngines.speech(s) as! StreamingSpeechEngine).startStreaming(language: "en", terms: []))
            for _ in 0..<25 {  // 200 ms chunks, each heard before the next, as the recorder sends them
                try await stream.append(ArraySlice([Float](repeating: 0, count: 3200)))
                try await warm.run {}
            }
            for _ in 0..<600 where count("stream asr") == early { try await Task.sleep(nanoseconds: 50_000_000) }
            #expect(count("stream asr") > early, "the early transcript ran")
            try await warm.run {}  // the relay decides on the queue, right after the early transcript
            if s.localCleanup { for _ in 0..<600 where log.lock.withLock({ log.asked }) == 0 { try await Task.sleep(nanoseconds: 50_000_000) } }
            _ = try? await stream.finish()
            var settings = AppSettings()
            settings.speech = s
            _ = try await LocalSwitchCore(base: RoutingCore(), settings: { settings }).process(
                ProcessRequest(task: "transcribe", text: "one two", mainLanguage: "en", feature: CoreFeature(cleanup: true), provider: CoreProvider(preset: "custom")))
        }
        try await take(off)
        #expect(log.lock.withLock { log.asked } == 0, "no early draft or part clean-up")
        #expect(count("stream clean", "stream fail", "final clean", "final plain") == 0, "no 4B call")
        #expect(warm.clean === attached, "the 4B stays attached")
        LocalEngines.readinessChanged = { r in log.lock.withLock { log.states.append(r.cleanup) } }
        try await take(on)
        #expect(log.lock.withLock { log.asked } > 0, "the 4B take relays")
        #expect((try await LocalEngines.shared(on).value.speech as! LocalSpeechEngine).models === warm && warm.clean === attached)
        #expect(!log.lock.withLock { log.states }.contains(.loading), "reused, not reloaded")
    }

    /// S1 on real models, through the Go core's prompt (main zh) and the release rules: the hold before 改成, the
    /// excluded value and the closing 可以吗 stay, so the 4B's answer is adopted, with POST and PUT in capitals where
    /// the recogniser wrote "改成post"; a real self-correction still keeps only the last value.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func aHoldAndAClosingRequestForApprovalAreKept() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let cache = LocalInstall.Cache()
        _ = try cache.models(folder: folder, cleanup: true)
        for _ in 0..<2400 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
        let models = try cache.models(folder: folder, cleanup: true)
        #expect(models.clean != nil)
        func clean(_ speech: String) async throws -> ProcessResult {
            let req = ProcessRequest(task: "transcribe", text: speech, mainLanguage: "zh", feature: CoreFeature(cleanup: true), provider: CoreProvider(preset: "custom"))
            return try await LocalProcessCore(base: VoxtCore(), model: LocalCleanupModel(models: models)).process(req)
        }
        for speech in ["先别发，改成 POST，不是 PUT，可以吗？", "先别发，改成POST，不是PUT，可以吗？", "先不要合并，改成 squash，可以吗？"] {
            let r = try await clean(speech)
            #expect(r.local?.source == "adopted" && r.text.hasPrefix("先") && r.text.hasSuffix("可以吗？"), "\(speech) -> \(r)")
        }
        for (speech, words) in [("先别发，改成post，不是put，可以吗？", ["POST", "PUT"]), ("这个ios的api改完提个pr，url发我。", ["iOS", "API", "PR", "URL"])] {
            let r = try await clean(speech)
            #expect(r.local?.source == "adopted" && words.allSatisfy(r.text.contains), "\(speech) -> \(r)")
        }
        let fixed = try await clean("明天下午三点，不，改成四点，会议室 B。")
        #expect(fixed.local?.source == "adopted" && !fixed.text.contains("三") && !fixed.text.contains("3"), "\(fixed)")
    }

}

#endif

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
    /// H4: each way a local result falls short of the full clean-up gets its reason: the 4B not loaded, a guard that refused the answer, an answer cut at its limit, a failure.
    @Test func aLocalResultSaysWhyItIsNotTheFullCleanup() async throws {
        defer { LocalEngines.factory = nil }
        func skip(_ cleanup: LocalLanguageModel?, cleanupOn: Bool = true, degraded: Bool = false, noModel: Bool = false) async throws -> CleanupSkip? {
            LocalEngines.factory = fakeLoader(NamedSpeech(name: "local"), cleanup: cleanup)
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
    }

    /// H4: every reason Dictation.insertText gives falls in a guard family (the reason strings are pinned here).
    @Test func aRefusedCleanupNamesItsGuard() {
        let families: [(String, CleanupSkip.Guard?)] = [
            ("digits changed: 12", .number), ("number nobody said: 3", .number), ("value changed: 5%", .number),
            ("unit changed: km", .number), ("Chinese translated", .language), ("English translated", .language),
            ("term translated: POST", .language), ("term changed: GitHub", .term), ("name dropped: Ann", .name),
            ("correction reversed: wrote 3, said 4", .correction), ("taken-back words kept", .correction),
            ("correction repeats one value", .correction), ("correction dropped: 李园", .correction), ("code prefix dropped: ship", .number),
            ("question dropped", .meaning), ("uncertainty dropped", .meaning), ("negation dropped", .meaning),
            ("negation added", .meaning), ("exclusion dropped: put", .meaning), ("designator dropped: B", .meaning), ("hedge dropped", .meaning), ("person flipped", .meaning), ("answer too short", .omission),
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

    /// H4: the Voice page and the History detail show the reason, in place of the core's raw warning.
    @Test func aKeptResultShowsItsReasonOnTheVoicePageAndInHistory() throws {
        #expect(SessionProblem.cleanupSkipped(.refused(.number)).keptMessage == CleanupSkip.refused(.number).message)
        #expect(SessionProblem.other("no network").keptMessage == L("Kept as recognised: %@", "no network"))
        let raw = "piece 1 of 1 kept as recognised: refused: digits changed: 12"
        #expect(HistoryEntry(feature: .transcribe, speech: "a", result: "a", warning: raw, cleanupSkip: .refused(.number)).keptMessage
            == CleanupSkip.refused(.number).message)
        #expect(HistoryEntry(feature: .transcribe, speech: "a", result: "a", cleanupSkip: .notLoaded).keptMessage
            == CleanupSkip.notLoaded.message)
        #expect(HistoryEntry(feature: .transcribe, speech: "a", result: "a", warning: "no network").keptMessage == VoxtErrorDisplay.message(for: "no network"))
        #expect(HistoryEntry(feature: .transcribe, speech: "a", result: "a").keptMessage == nil)
        // The history screen reads entries back from disk: the reason must survive an insert, an update and JSON.
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        var saved = HistoryEntry(feature: .transcribe, speech: "a", result: "a", warning: raw, cleanupSkip: .refused(.number))
        try HistoryStore(directory: folder).add(saved)
        #expect(HistoryStore(directory: folder).entries().first?.cleanupSkip == .refused(.number))
        // a history written before the reason was saved opens and gets the column
        do { try SQLiteDatabase(url: folder.appendingPathComponent("history.sqlite3")).exec("ALTER TABLE history DROP COLUMN cleanup_skip;") }
        #expect(HistoryStore(directory: folder).entries().map(\.warning) == [raw])
        saved.cleanupSkip = .notLoaded
        try HistoryStore(directory: folder).replace(saved)
        #expect(HistoryStore(directory: folder).entries().first?.cleanupSkip == .notLoaded)
        #expect(try JSONDecoder().decode(HistoryEntry.self, from: JSONEncoder().encode(saved)) == saved)
        // The views are not rendered in tests: they must read the reason.
        let ui = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../Sources/VoxtUI")
        #expect(try String(contentsOf: ui.appendingPathComponent("VoiceView.swift"), encoding: .utf8).contains("message: problem.keptMessage"))
        #expect(try String(contentsOf: ui.appendingPathComponent("HistoryView.swift"), encoding: .utf8).contains("entry.keptMessage"))
    }
}

extension LocalEnginesTests {
    /// The readiness a memory warning and the next press leave: the 4B was ready, was let go, and loads back.
    func restoring() {
        LocalEngines.update { $0.cleanup = .ready }
        LocalEngines.update { $0.cleanup = .released(.memory) }
        LocalEngines.update { $0.cleanup = .loading }
    }

    func resetCleanup() { LocalEngines.update { $0.cleanup = .released(.idle); $0.cleanupWasReady = false } }

    /// P0 LOAD: the readiness says when the 4B comes back after a release, and the settings stage names it; a first
    /// load and a load of newly installed files are not a restore.
    @Test func theReadinessSaysWhenThe4BComesBack() {
        let previous = UILanguage.current
        defer { resetCleanup(); UILanguage.current = previous }
        resetCleanup()
        LocalEngines.update { $0.cleanup = .loading }
        #expect(!LocalEngines.readiness.restoringCleanup, "a first load")
        restoring()
        #expect(LocalEngines.readiness.restoringCleanup)
        var r = LocalEngines.readiness
        r.asr = .ready
        UILanguage.current = "zh-Hans"
        #expect(LocalModelStatus.stage(r) == .init(step: 3, text: "正在恢复整理", fraction: nil))
        var speech = AppSettings().speech
        #expect(LocalModelStatus.waiting(r, speech) == "", "another engine waits for no local model")
        speech.engine = .local
        #expect(LocalModelStatus.waiting(r, speech) == "正在恢复整理")
        speech.localCleanup = false
        #expect(LocalModelStatus.waiting(r, speech) == "")
        r.asr = .loading
        #expect(LocalModelStatus.waiting(r, speech) == "准备识别")
        #expect(SessionProblem.cleanupSkipped(.restoring).message == "仅识别结果：整理还在恢复。")
        LocalEngines.update { $0.cleanup = .installing(0.5) }
        LocalEngines.update { $0.cleanup = .loading }
        #expect(!LocalEngines.readiness.restoringCleanup, "new files")
    }

    /// P0 LOAD: a take that chose the 4B while it comes back waits for it at its clean-up and goes on as soon as it is
    /// ready, well before the wait's limit.
    @Test func aTakeWaitsForThe4BComingBack() async throws {
        let model = CountingModel(), wait = LocalEngines.restoreWait
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: model) }
        LocalEngines.restoreWait = .seconds(30)
        defer { LocalEngines.factory = nil; LocalEngines.restoreWait = wait; resetCleanup() }
        restoring()
        let core = RoutingCore(), request = try request()
        let take = Task { try await LocalSwitchCore(base: core, settings: { self.settings(.local) }).process(request) }
        for _ in 0..<100 where core.calls.isEmpty { try await Task.sleep(nanoseconds: 10_000_000) }
        try await Task.sleep(nanoseconds: 50_000_000)
        #expect(model.count.value == 0 && core.calls == ["prepare"], "the clean-up waits for the 4B")
        let t0 = ContinuousClock.now
        LocalEngines.update { $0.cleanup = .ready }
        let out = try await take.value
        #expect(ContinuousClock.now - t0 < .seconds(5), "no fixed wait")
        #expect(model.count.value == 1 && out.local?.source == "adopted" && out.local?.skip == nil)
        #expect(core.calls == ["prepare", "finalize"])
    }

    /// P0 LOAD: a 4B not back within the wait: the take keeps the whole transcript, says why, sends nothing to a server,
    /// and the 4B arriving afterwards cleans or types nothing more.
    @Test func aTakeWhose4BIsNotBackInTimeIsTypedAsRecognised() async throws {
        let model = CountingModel(), wait = LocalEngines.restoreWait
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: model) }
        LocalEngines.restoreWait = .milliseconds(200)
        defer { LocalEngines.factory = nil; LocalEngines.restoreWait = wait; resetCleanup() }
        restoring()
        let core = RoutingCore(), t0 = ContinuousClock.now
        let out = try await LocalSwitchCore(base: core, settings: { self.settings(.local) }).process(try request())
        #expect(ContinuousClock.now - t0 >= .milliseconds(200))
        #expect(out.local?.source == "not_attached" && out.local?.skip == .restoring && model.count.value == 0)
        #expect(core.calls == ["prepare", "finalize"] && core.answers.first?.first?.error == "4B still restoring")
        LocalEngines.update { $0.cleanup = .ready }
        try await Task.sleep(nanoseconds: 50_000_000)
        #expect(model.count.value == 0 && core.calls.count == 2, "nothing later")
    }

    /// P0 LOAD: only a restore is waited for. A first load, recognition only chosen at the press, and a 4B the memory
    /// backoff keeps out (let go, no load) go on at once.
    @Test func onlyARestoreIsWaitedFor() async throws {
        let wait = LocalEngines.restoreWait
        LocalEngines.factory = { _ in LocalEngines.Loaded(speech: NamedSpeech(name: "local"), cleanup: CountingModel()) }
        LocalEngines.restoreWait = .seconds(30)
        defer { LocalEngines.factory = nil; LocalEngines.restoreWait = wait; resetCleanup() }
        let cases: [(LocalReadiness.Model, Bool, Bool)] = [(.loading, false, true), (.loading, true, false), (.released(.memory), true, true)]
        for (state, wasReady, chosen) in cases {
            LocalEngines.update { $0.cleanup = state; $0.cleanupWasReady = wasReady }
            let t0 = ContinuousClock.now
            let out = try await LocalSwitchCore(base: RoutingCore(), settings: { self.settings(.local, cleanup: chosen) }).process(try request())
            #expect(ContinuousClock.now - t0 < .seconds(5), "\(state) \(wasReady) \(chosen)")
            #expect(out.local?.skip == (chosen ? .notLoaded : nil))
        }
    }
}

#if canImport(VoxtLocal)
extension LocalEnginesTests {
    /// Each clean-up model has its own folder, readiness and count of loads that ended the app: a missing or failing one
    /// says nothing about the other.
    @Test func eachCleanupModelIsJudgedApart() throws {
        let dir = scratchDirectory()
        try makeASRPackage(dir.appendingPathComponent("qasr06am"))
        try makeCleanupPackage(dir)
        #expect(LocalInstall.missing(dir) == [])
        #expect(LocalInstall.missing(dir, .qwen35_08B) == ["coreai-08b"])
        #expect(LocalInstall.problem(dir, LocalCleanupChoice.qwen35_08B.parts, .qwen35_08B) == "missing coreai-08b")
        try "2".write(to: LocalInstall.loadMark(dir), atomically: true, encoding: .utf8)
        #expect(LocalInstall.killedLoads(dir) != nil && LocalInstall.killedLoads(dir, .qwen35_08B) == nil)
    }

    /// Choosing the other model drops the one in use's state at once, even when nothing can load.
    @Test func choosingTheOtherCleanupModelStartsOver() throws {
        let dir = scratchDirectory()
        try makeCleanupPackage(dir)  // no recognition: every load throws
        let before = LocalEngines.readiness
        defer { LocalEngines.update { $0 = before } }
        let cache = LocalInstall.Cache()
        LocalEngines.update { $0.cleanup = .ready }
        _ = try? cache.models(folder: dir, cleanup: true, .qwen35_08B)
        #expect(LocalEngines.readiness.cleanup == .notInstalled)
        _ = try? cache.models(folder: dir, cleanup: true, .qwen3_4B)
        #expect(LocalEngines.readiness.cleanup == .released(.idle))
    }

    @Test func preloadCleanupOnlyInstallsFromDownloadedStagingAndTransitionsState() async throws {
        let fm = FileManager.default
        let root = scratchDirectory()
        let models = root.appendingPathComponent("Models")
        let downloaded = root.appendingPathComponent("v1")
        let before = LocalEngines.readiness
        let savedChanged = LocalEngines.readinessChanged
        let savedPrepare = LocalEngines.prepare
        let savedLoadCleanupOnly = LocalEngines.loadCleanupOnly
        let savedForget = LocalEngines.forgetFailures
        defer {
            LocalEngines.readinessChanged = savedChanged
            LocalEngines.prepare = savedPrepare
            LocalEngines.loadCleanupOnly = savedLoadCleanupOnly
            LocalEngines.forgetFailures = savedForget
            LocalEngines.update { $0 = before }
            try? fm.removeItem(at: root)
        }

        let files = try makeDownloadableModels(root.appendingPathComponent("pkg"))
        try writeSet(models, files, [LocalInstall.asr])
        try "v1".write(to: models.appendingPathComponent(".\(LocalInstall.asr).release"), atomically: true, encoding: .utf8)
        try writeSet(downloaded, files, LocalCleanupChoice.qwen3_4B.parts)

        let lock = NSLock()
        nonisolated(unsafe) var observedInstallingWithChoice = false
        LocalEngines.readinessChanged = { r in
            if case .installing = r.cleanup, r.loadedCleanup == .qwen3_4B {
                lock.withLock { observedInstallingWithChoice = true }
            }
        }
        LocalInstall.register(models: models, downloaded: downloaded)
        LocalEngines.preloadCleanupOnly(.qwen3_4B, busy: false)

        await waitUntil(seconds: 5) {
            fm.fileExists(atPath: models.appendingPathComponent(LocalCleanupChoice.qwen3_4B.folder).path)
                && fm.fileExists(atPath: models.appendingPathComponent(LocalCleanupChoice.qwen3_4B.vocab).path)
        }
        #expect(fm.fileExists(atPath: models.appendingPathComponent(LocalCleanupChoice.qwen3_4B.folder).path))
        #expect(fm.fileExists(atPath: models.appendingPathComponent(LocalCleanupChoice.qwen3_4B.vocab).path))
        #expect(lock.withLock { observedInstallingWithChoice })
    }

    @Test func preloadCleanupOnlySurfacesExplicitMissingFailureWithLoadedCleanupChoice() async throws {
        let fm = FileManager.default
        let root = scratchDirectory()
        let models = root.appendingPathComponent("Models")
        try fm.createDirectory(at: models, withIntermediateDirectories: true)
        let before = LocalEngines.readiness
        let savedLoadCleanupOnly = LocalEngines.loadCleanupOnly
        let savedForget = LocalEngines.forgetFailures
        defer {
            LocalEngines.loadCleanupOnly = savedLoadCleanupOnly
            LocalEngines.forgetFailures = savedForget
            LocalEngines.update { $0 = before }
            try? fm.removeItem(at: root)
        }

        LocalInstall.register(models: models)
        LocalEngines.preloadCleanupOnly(.qwen3_4B, busy: false)
        await waitUntil(seconds: 3) {
            let state = LocalEngines.readiness
            return state.loadedCleanup == .qwen3_4B && state.cleanup != .loading
        }

        let state = LocalEngines.readiness
        var isExplicitFailure = false
        switch state.cleanup {
        case .failed, .damaged: isExplicitFailure = true
        default: isExplicitFailure = false
        }
        #expect(isExplicitFailure, "expected explicit failed/damaged on tap, got \(state.cleanup)")
        #expect(state.loadedCleanup == .qwen3_4B, "loadedCleanup must stay set on failure so UI displays it, got \(String(describing: state.loadedCleanup))")
    }

    @Test func preloadCleanupOnlyRefusedSurfacesFailureWithLoadedCleanupChoice() async throws {
        let fm = FileManager.default
        let root = scratchDirectory()
        let models = root.appendingPathComponent("Models")
        try fm.createDirectory(at: models, withIntermediateDirectories: true)
        let before = LocalEngines.readiness
        let savedLoadCleanupOnly = LocalEngines.loadCleanupOnly
        let savedForget = LocalEngines.forgetFailures
        defer {
            LocalEngines.loadCleanupOnly = savedLoadCleanupOnly
            LocalEngines.forgetFailures = savedForget
            LocalEngines.update { $0 = before }
            try? fm.removeItem(at: root)
        }

        LocalInstall.register(models: models, refused: { .notInstalled })
        LocalEngines.preloadCleanupOnly(.qwen3_4B, busy: false)
        await waitUntil(seconds: 3) { LocalEngines.readiness.loadedCleanup == .qwen3_4B }

        let state = LocalEngines.readiness
        var isFailed = false
        if case .failed = state.cleanup { isFailed = true }
        #expect(isFailed, "expected explicit failed when catalog refuses 4B on user tap, got \(state.cleanup)")
        #expect(state.loadedCleanup == .qwen3_4B)
    }

    @Test func preloadCleanupOnlyWithLoadedASRRecoversFromUnusableAndKeepsLoadedCleanup() async throws {
        let fm = FileManager.default
        let folder = scratchDirectory()
        let before = LocalEngines.readiness
        defer {
            LocalEngines.update { $0 = before }
            try? fm.removeItem(at: folder)
        }
        final class StubOutside: @unchecked Sendable, StreamingSpeechEngine {
            func transcribe(_ input: SpeechInput) async throws -> String { "ok" }
            func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? { nil }
            var recognition: OutsideRecognition { OutsideRecognition(engine: self, load: {}, unload: {}) }
        }
        let calls = StubOutside(), cache = LocalInstall.Cache()
        (cache.outside, cache.outsideInstalled) = (calls.recognition, { true })
        _ = try cache.models(folder: folder, cleanup: false, .qwen3_4B, .qwen3_17B, takesTurns: false)

        cache.preloadCleanupOnly(.qwen3_4B, folder: folder, busy: false)
        await waitUntil(seconds: 3) { !cache.loadInFlight && LocalEngines.readiness.cleanup != .loading }
        let first = LocalEngines.readiness
        var firstIsFailure = false
        switch first.cleanup {
        case .failed, .damaged: firstIsFailure = true
        default: firstIsFailure = false
        }
        #expect(firstIsFailure, "expected explicit failure when 4B missing with ASR loaded, got \(first.cleanup)")
        #expect(first.loadedCleanup == .qwen3_4B)

        // Second explicit tap after .unusable must retry and report failure again (not silently return).
        LocalEngines.update { $0.cleanup = .released(.idle) }
        cache.forgetFailures()
        cache.preloadCleanupOnly(.qwen3_4B, folder: folder, busy: false)
        await waitUntil(seconds: 3) { !cache.loadInFlight && LocalEngines.readiness.cleanup != .loading && LocalEngines.readiness.cleanup != .released(.idle) }
        #expect(LocalEngines.readiness.loadedCleanup == .qwen3_4B)
    }

    @Test func localInstallPrepareSetsLoadedASRAndLoadedCleanupDuringInstall() async throws {
        let fm = FileManager.default
        let root = scratchDirectory()
        let models = root.appendingPathComponent("Models")
        let downloaded = root.appendingPathComponent("v1")
        let before = LocalEngines.readiness
        let savedChanged = LocalEngines.readinessChanged
        let savedPrepare = LocalEngines.prepare
        defer {
            LocalEngines.readinessChanged = savedChanged
            LocalEngines.prepare = savedPrepare
            LocalEngines.update { $0 = before }
            try? fm.removeItem(at: root)
        }

        let files = try makeDownloadableModels(root.appendingPathComponent("pkg"))
        try writeSet(downloaded, files, [LocalInstall.asr] + LocalCleanupChoice.qwen3_4B.parts)

        let lock = NSLock()
        nonisolated(unsafe) var sawASR = false
        nonisolated(unsafe) var sawCleanup = false
        LocalEngines.readinessChanged = { r in
            lock.withLock {
                if case .installing = r.asr, r.loadedASR == .qwen3_06B { sawASR = true }
                if case .installing = r.cleanup, r.loadedCleanup == .qwen3_4B { sawCleanup = true }
            }
        }
        LocalInstall.register(models: models, downloaded: downloaded)
        var s = AppSettings().speech
        s.engine = .local
        s.localRecognition = .qwen3_06B
        s.localCleanup = true
        s.localCleanupModel = .qwen3_4B
        _ = LocalEngines.prepare?(s)

        await waitUntil(seconds: 5) {
            fm.fileExists(atPath: models.appendingPathComponent(LocalInstall.asr).path)
                && fm.fileExists(atPath: models.appendingPathComponent(LocalCleanupChoice.qwen3_4B.folder).path)
        }
        #expect(lock.withLock { sawASR }, "prepare must set loadedASR during install")
        #expect(lock.withLock { sawCleanup }, "prepare must set loadedCleanup during install")
    }
}
#endif

/// The recognition choice survives a save; settings without it, or with one this build does not know, take the 0.6B.
@Test func theRecognitionChoiceIsSaved() throws {
    var speech = AppSettings().speech
    speech.engine = .local
    #expect(!speech.uses17B)
    speech.localRecognition = .qwen3_17B
    #expect(speech.uses17B)
    #expect(try JSONDecoder().decode(AppSettings.Speech.self, from: JSONEncoder().encode(speech)).localRecognition == .qwen3_17B)
    for json in ["{}", #"{"localRecognition": "later"}"#] {
        #expect(try JSONDecoder().decode(AppSettings.Speech.self, from: Data(json.utf8)).localRecognition == .qwen3_06B)
    }
}

/// The clean-up choice survives a save; settings without it, or with one this build does not know, take the 4B.
@Test func theCleanupChoiceIsSaved() throws {
    var speech = AppSettings().speech
    speech.localCleanupModel = .qwen35_08B
    let saved = try JSONEncoder().encode(speech)
    #expect(try JSONDecoder().decode(AppSettings.Speech.self, from: saved).localCleanupModel == .qwen35_08B)
    for json in ["{}", #"{"localCleanupModel": "later"}"#] {
        #expect(try JSONDecoder().decode(AppSettings.Speech.self, from: Data(json.utf8)).localCleanupModel == .qwen3_4B)
    }
}

extension LocalEnginesTests {
    /// The memory this iPhone gives only recommends a mode: a choice of either one stays, also after a relaunch.
    @Test func theMemoryModeIsTheUsersChoice() throws {
        defer { LocalEngines.littleMemory = false }
        var speech = AppSettings().speech
        speech.engine = .local
        speech.localCleanup = true
        for little in [false, true] {
            LocalEngines.littleMemory = little
            speech.localMemory = nil
            #expect(speech.memoryMode == (little ? .turns : .together), "not chosen: the recommendation")
            for mode in LocalMemoryMode.allCases {
                speech.localMemory = mode
                #expect(try JSONDecoder().decode(AppSettings.Speech.self, from: JSONEncoder().encode(speech)).memoryMode == mode)
            }
        }
        #expect(try JSONDecoder().decode(AppSettings.Speech.self, from: Data(#"{"localMemory": "later"}"#.utf8)).localMemory == nil)
    }

    /// Models compiled before the one-copy mode go once; an entry compiled in it stays.
    @Test func aNewCompileModeDropsTheOldCompiledModels() throws {
        let fm = FileManager.default, dir = scratchDirectory(), name = "coreai-\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: name)), cache = dir.appendingPathComponent("coreai-cache")
        unsetenv(CoreAICompile.variable)
        defer { unsetenv(CoreAICompile.variable); defaults.removePersistentDomain(forName: name); try? fm.removeItem(at: dir) }
        for (kept, why) in [(false, "compiled before"), (true, "compiled in this mode")] {
            try fm.createDirectory(at: cache, withIntermediateDirectories: true)
            CoreAICompile.useOneCopy(defaults: defaults, caches: [cache])
            #expect(fm.fileExists(atPath: cache.path) == kept, "\(why)")
        }
        #expect(String(cString: getenv(CoreAICompile.variable)) == "2")
        setenv(CoreAICompile.variable, "0", 1)  // a test launch in another mode
        CoreAICompile.useOneCopy(defaults: defaults, caches: [cache])
        #expect(!fm.fileExists(atPath: cache.path) && String(cString: getenv(CoreAICompile.variable)) == "0")
    }
}
