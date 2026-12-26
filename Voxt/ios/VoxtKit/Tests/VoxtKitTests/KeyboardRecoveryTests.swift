import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

/// APP-01/02/03/05: the keyboard and the app's DictationHost on one channel, each command handled as it comes, with
/// the races a phone shows: an answer that lands next to a cancel or the next press, a lost acknowledgement, the
/// field changing while the app works, the app process rebuilt, and a settings switch between dictations.
@MainActor
struct KeyboardAndHost {
    let channel = testChannel()
    let recorder: FakeRecorder
    let core: FakeCore
    let session: VoiceSession
    let host: DictationHost
    let input = FakeInput()
    let keyboard: KeyboardModel

    /// core and speech default to the fakes; settings is read the way the app's snapshot is, on every use.
    /// diagnostics: the app's switch, on before either side starts (as after a relaunch with it on).
    init(core: (CoreService)? = nil, speech: (@Sendable (AppSettings, KeyStore) -> SpeechEngine)? = nil,
         settings: @escaping () -> AppSettings = { AppSettings() }, transcript: String = "hello there",
         microphone: MicrophoneHolder? = nil, diagnostics: Bool = false) async {
        channel.diagnostics = diagnostics
        let harness = Harness(speech: transcript)
        let fake = harness.core
        recorder = harness.recorder
        self.core = fake
        let words = harness.speech
        var env = SessionEnvironment(core: core ?? fake, recorder: recorder, keys: harness.keys, history: harness.history,
                                     speech: speech ?? { _, _ in words }, microphoneAllowed: { true })
        env.flushInterval = .milliseconds(20)
        session = VoiceSession(environment: env, feature: .transcribe, settings: settings)
        host = DictationHost(channel: channel, session: session, microphone: microphone ?? recorder, microphoneAllowed: { true },
                             describe: { "problem: \($0)" })
        host.beat = .seconds(3600)  // the tests read and write the state themselves
        host.beatLife = 30
        host.appDictating = { false }  // this host is the whole app: no AppModel of another test makes it busy
        await host.activate()
        keyboard = testKeyboard(channel: channel, input: input, openApp: { _ in })
    }

    /// Press, the finger lifts, the tap that finishes; the app takes each command at once. The keyboard has not read
    /// the answer yet.
    func record(_ answer: String) async {
        core.answer = ProcessResult(text: answer, latencyMillis: 1)
        keyboard.press()
        host.handleCommand()
        await waitUntil(seconds: 10) { session.state == .recording }
        keyboard.refresh()
        keyboard.release()
        keyboard.finish()
        host.handleCommand()
    }

    /// A whole dictation, read by the keyboard once the app published its answer.
    func dictate(_ answer: String) async {
        await record(answer)
        await session.settled()
        keyboard.refresh()
    }
}

@MainActor
@Suite struct KeyboardRecoveryTests {
    /// RC3: a take that ends in failure leaves a take_failed line naming its press and why, so a phone's log shows it.
    @Test func aFailedTakeIsLogged() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("app-failed-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: url) }
        let k = await KeyboardAndHost()
        defer { k.host.end() }
        k.host.eventStream = EventStream(url: url)
        k.core.error = LocalEngineError.unavailable("load failed: not enough free storage (300 MB free): x")
        await k.dictate("unused")
        #expect(k.channel.state()?.phase == .failed)
        let lines = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
            .map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
        let failed = lines.filter { $0["e"] as? String == "take_failed" }
        #expect(failed.count == 1 && failed[0]["request"] as? String == k.channel.command()?.request, "\(lines)")
        #expect(failed.first?["why"] as? String == "\(SessionProblem.localModels(.noSpace))", "\(failed)")
    }

    /// APP-01 cancel while processing: the answer was published a moment before the app took the Cancel the user
    /// tapped on "processing"; nothing is typed, and the next dictation types its own answer once.
    @Test func anAnswerFinishedJustBeforeACancelIsNotTyped() async {
        let k = await KeyboardAndHost()
        await k.record("Cancelled one.")
        await k.session.settled()
        #expect(k.channel.state()?.phase == .done)
        k.keyboard.cancelProcessing()  // still shown as processing: the keyboard has not read the answer
        k.host.handleCommand()
        k.keyboard.refresh()
        #expect(k.input.typed == [] && k.keyboard.recoveryText == nil && k.keyboard.status == .ready)
        #expect(k.keyboard.events.isEmpty, "the cancel named that answer: the app dropped it before the keyboard read it")
        await k.dictate("Next one.")
        #expect(k.input.typed == ["Next one."])
    }

    /// The same, with the keyboard reading the app's state only after the next press: the cancelled answer is still
    /// on disk (never acknowledged) while the next recording runs, and must not go into it.
    @Test func aCancelledAnswerReadAfterTheNextPressIsNotTypedIntoIt() async {
        let k = await KeyboardAndHost()
        await k.record("Cancelled one.")
        await k.session.settled()
        k.keyboard.cancelProcessing()
        k.host.handleCommand()
        k.core.answer = ProcessResult(text: "Second.", latencyMillis: 1)
        k.keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        k.keyboard.refresh()
        #expect(k.input.typed == [] && k.keyboard.isRecording)
        k.keyboard.release()
        k.keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        k.keyboard.refresh()
        #expect(k.input.typed == ["Second."] && k.keyboard.recoveryText == nil)
    }

    /// The keyboard had read "processing", then the answer landed unread and the user tapped Cancel: nothing typed.
    @Test func aCancelTappedOverAnUnreadAnswerTypesNothing() async {
        let k = await KeyboardAndHost()
        await k.record("Cancelled one.")
        k.keyboard.refresh()
        #expect(k.keyboard.status == .processing(translating: false))
        await k.session.settled()
        k.keyboard.cancelProcessing()
        #expect(k.input.typed == [] && k.keyboard.recoveryText == nil && k.keyboard.status == .ready)
        await k.dictate("Next one.")
        #expect(k.input.typed == ["Next one."])
    }

    /// D7: a cancel over an unread answer sends no command, yet the keyboard logs it with the press it cancels, so a
    /// tool can call that answer late.
    @Test func aCancelOverAnUnreadAnswerIsLoggedWithItsPress() async throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("kb-cancel-\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: url) }
        let k = await KeyboardAndHost()
        k.keyboard.eventStream = EventStream(url: url)
        await k.record("Cancelled one.")
        k.keyboard.refresh()
        await k.session.settled()
        k.keyboard.cancelProcessing()
        let lines = try String(contentsOf: url, encoding: .utf8).split(separator: "\n")
            .map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
        let press = try #require(lines.first { $0["e"] as? String == "pressed" }?["request"] as? String)
        let cancelled = lines.filter { $0["e"] as? String == "cancelled" }
        #expect(cancelled.count == 1 && cancelled[0]["for"] as? String == press, "\(lines)")
    }

    /// A cancelled recording the app has not taken yet: a state read before it does is not a recording to re-attach.
    @Test func aCancelledRecordingIsNotReattachedFromAStaleState() async {
        let k = await KeyboardAndHost()
        k.keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        k.keyboard.refresh()
        k.keyboard.release()
        k.keyboard.cancel()
        k.keyboard.refresh()  // the app still says recording
        #expect(!k.keyboard.isRecording && k.keyboard.status == .ready)
        k.host.handleCommand()
        await k.dictate("After cancel.")
        #expect(k.input.typed == ["After cancel."])
    }

    /// INSERT, keyboard rebuilt while the app worked (the extension reloaded): the request it waited for is on disk, so
    /// its answer goes into the field the dictation started in, once, even when the keyboard not yet gone reads it too.
    @Test func aRebuiltKeyboardTypesItsOwnAnswerOnce() async {
        let k = await KeyboardAndHost()
        await k.record("Earlier.")
        let rebuilt = testKeyboard(channel: k.channel, input: k.input, openApp: { _ in })
        rebuilt.refresh()
        await k.session.settled()
        rebuilt.refresh()
        k.keyboard.refresh()  // the old keyboard reads the same answer (a duplicate notification)
        rebuilt.refresh()
        #expect(k.input.typed == ["Earlier."] && rebuilt.recoveryText == nil)
        #expect(k.channel.acknowledgedResultID() == k.channel.state()?.resultID)
    }

    /// The same, with the answer already on disk when the rebuilt keyboard comes up: it is still its own, never taken.
    @Test func aKeyboardRebuiltAfterItsAnswerLandedTypesItOnce() async {
        let k = await KeyboardAndHost()
        await k.record("Landed.")
        await k.session.settled()
        let rebuilt = testKeyboard(channel: k.channel, input: k.input, openApp: { _ in })
        rebuilt.refresh()
        rebuilt.refresh()
        #expect(k.input.typed == ["Landed."] && rebuilt.recoveryText == nil)
    }

    /// A late answer: the app finishes a dictation no keyboard here waits for (one from before the request was kept on
    /// disk). Which field it was for cannot be known, so it is offered, not typed, and not acknowledged: the keyboard
    /// that asked may still read it, so the app keeps it until then or until it expires.
    @Test func anAnswerThisKeyboardDidNotAskForIsOfferedNotTyped() async throws {
        let k = await KeyboardAndHost()
        await k.record("Earlier.")
        try FileManager.default.removeItem(at: k.channel.directory.appendingPathComponent("requests"))
        let rebuilt = testKeyboard(channel: k.channel, input: k.input, openApp: { _ in })
        rebuilt.refresh()
        await k.session.settled()
        rebuilt.refresh()
        #expect(k.input.typed == [] && rebuilt.recoveryText == "Earlier.")
        #expect(k.channel.acknowledgedResultID() < k.channel.state()?.resultID ?? 0)
    }

    /// The user inserts or dismisses that offer: it is acknowledged, so a keyboard rebuilt before the app clears it
    /// (an app switch) does not offer it again and cannot insert it twice.
    @Test(arguments: [true, false])
    func anOfferTheUserActedOnIsNotOfferedAgain(insert: Bool) async throws {
        let k = await KeyboardAndHost()
        await k.record("Earlier.")
        try FileManager.default.removeItem(at: k.channel.directory.appendingPathComponent("requests"))
        let offered = testKeyboard(channel: k.channel, input: k.input, openApp: { _ in })
        await k.session.settled()
        offered.refresh()
        #expect(offered.recoveryText == "Earlier.")
        if insert { offered.insertRecovery() } else { offered.dismissRecovery() }
        let rebuilt = testKeyboard(channel: k.channel, input: k.input, openApp: { _ in })
        rebuilt.refresh()
        #expect(rebuilt.recoveryText == nil)
        #expect(k.input.typed == (insert ? ["Earlier."] : []))
    }

    /// The same answer published twice (the heartbeat writes the state again, the keyboard leaves and comes back):
    /// typed once.
    @Test func theSameAnswerPublishedTwiceIsTypedOnce() async throws {
        let k = await KeyboardAndHost()
        k.keyboard.appear()
        await k.dictate("Once.")
        try k.channel.publish(try #require(k.channel.state()))
        k.keyboard.refresh()
        k.keyboard.disappear()
        k.keyboard.appear()
        k.keyboard.refresh()
        #expect(k.input.typed == ["Once."])
    }

    /// A lost acknowledgement: the app never learns the answer was typed and keeps it. The keyboard does not type it
    /// again; a rebuilt keyboard only offers it; the next dictation types its own answer once.
    @Test func aLostAcknowledgementTypesNothingTwice() async throws {
        let k = await KeyboardAndHost()
        let ack = k.channel.directory.appendingPathComponent("ack.json")
        try FileManager.default.createDirectory(at: ack, withIntermediateDirectories: true)  // every acknowledge fails
        await k.dictate("Typed.")
        #expect(k.input.typed == ["Typed."] && k.channel.acknowledgedResultID() == 0)
        k.host.handleCommand()
        k.keyboard.refresh()
        let rebuilt = testKeyboard(channel: k.channel, input: k.input, openApp: { _ in })
        rebuilt.refresh()
        #expect(k.input.typed == ["Typed."] && rebuilt.recoveryText == "Typed.")
        try FileManager.default.removeItem(at: ack)
        await k.dictate("Next.")
        #expect(k.input.typed == ["Typed.", " Next."])
    }

    /// APP-03 field switch: the user moved to another field while the app worked. The answer goes only into the
    /// field the dictation started in; anywhere else it is held as the recovery pill, and Insert puts it here once.
    @Test func anAnswerForAFieldTheUserLeftIsHeldForRecovery() async {
        let k = await KeyboardAndHost()
        await k.record("For the first field.")
        k.input.id = UUID()
        await k.session.settled()
        k.keyboard.refresh()
        #expect(k.input.typed == [] && k.keyboard.recoveryText == "For the first field.")
        #expect(k.channel.acknowledgedResultID() == k.channel.state()?.resultID)
        k.keyboard.insertRecovery()
        #expect(k.input.typed == ["For the first field."] && k.keyboard.recoveryText == nil)
        await k.dictate("Second field.")
        #expect(k.input.typed == ["For the first field.", " Second field."])
    }

    /// The app's main thread stalls past its heartbeat mid-recording (a model load): the keyboard shows off. The beats
    /// come back, the user taps done, and the answer for that recording is offered, not dropped as late.
    @Test func anAnswerAfterAStalledHeartbeatIsOffered() async throws {
        let k = await KeyboardAndHost()
        k.core.answer = ProcessResult(text: "After the stall.", latencyMillis: 1)
        k.keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        k.keyboard.refresh()
        var state = try #require(k.channel.state())
        state.aliveUntil = Date().addingTimeInterval(-7)
        try k.channel.publish(state)
        k.keyboard.refresh()
        #expect(k.keyboard.status == .off)
        state.aliveUntil = Date().addingTimeInterval(6)
        try k.channel.publish(state)
        k.keyboard.refresh()
        #expect(k.keyboard.isRecording)
        k.keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        k.keyboard.refresh()
        #expect(k.keyboard.recoveryText == "After the stall.", "\(k.keyboard.events.map(\.kind))")
    }

    /// APP-02 the app process is rebuilt mid-recording: the keyboard stops showing a recording, says to open Voxt,
    /// and once the new process is on, the next dictation types once and the cut one never.
    @Test func theKeyboardRecoversWhenTheAppProcessIsRebuilt() async throws {
        let k = await KeyboardAndHost()
        k.core.answer = ProcessResult(text: "Cut.", latencyMillis: 1)
        let opened = KeyboardModelTests.Setup.Opened()
        let keyboard = testKeyboard(channel: k.channel, input: k.input, openApp: { opened.urls.append($0) })
        keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        keyboard.refresh()
        var last = try #require(k.channel.state())
        k.host.end()  // the process is gone: what it left on disk is its last state, past its heartbeat
        last.aliveUntil = Date().addingTimeInterval(-60)
        try k.channel.publish(last)
        keyboard.refresh()
        #expect(!keyboard.isRecording && keyboard.status == .off)
        let sent = k.channel.command()
        keyboard.press()
        #expect(opened.urls.isEmpty && k.channel.command() == sent)
        keyboard.activateApp()
        #expect(opened.urls == [DictationChannel.startURL] && k.channel.command() == sent)

        let harness = Harness()
        harness.core.answer = ProcessResult(text: "After relaunch.", latencyMillis: 1)
        let session = harness.session(.transcribe)
        let host = DictationHost(channel: k.channel, session: session, microphone: harness.recorder, microphoneAllowed: { true },
                                 describe: { "\($0)" })
        host.beat = .seconds(3600)
        await host.activate()
        defer { host.end() }
        keyboard.refresh()
        #expect(keyboard.status == .ready)
        keyboard.press()
        host.handleCommand()
        await waitUntil(seconds: 10) { session.state == .recording }
        keyboard.refresh()
        keyboard.release()
        keyboard.finish()
        host.handleCommand()
        await session.settled()
        keyboard.refresh()
        #expect(k.input.typed == ["After relaunch."])
    }
}

/// Logs every call that could reach the network (the remote model, remote speech, warmup, streaming) and the two
/// local Go core steps.
final class NetworkLogCore: CoreService, LocalProcessing, @unchecked Sendable {
    private let lock = NSLock()
    private var log: [String] = []
    var calls: [String] { lock.withLock { log } }
    private func note(_ s: String) { lock.withLock { log.append(s) } }

    func process(_ request: ProcessRequest) async throws -> ProcessResult { note("process"); return ProcessResult(text: "remote", latencyMillis: 1) }
    func prepare(_ request: ProcessRequest) async throws -> PrepareResult {
        note("prepare")
        return try JSONDecoder().decode(PrepareResult.self, from: Data(#"{"parts": [[{"role": "user", "content": "x"}]], "digest": "d"}"#.utf8))
    }
    func finalize(_ request: FinalizeRequest) async throws -> ProcessResult {
        note("finalize")
        return ProcessResult(text: request.answers.first?.text ?? "", latencyMillis: 1)
    }
    func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { note("transcribe"); return SpeechResult(text: "remote", latencyMillis: 1) }
    func testProvider(_ provider: CoreProvider) async throws -> TestResult { note("testProvider"); return TestResult(latencyMillis: 1) }
    func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { note("testSpeech"); return TestResult(latencyMillis: 1) }
    func presets() async throws -> [Preset] { note("presets"); return [] }
    func speechPresets() async throws -> [SpeechPreset] { note("speechPresets"); return [] }
    func languages() async throws -> [Language] { note("languages"); return [] }
    func cleanAudio(_ request: AudioCleanRequest) async throws -> AudioCleanResult { note("cleanAudio"); return AudioCleanResult(pcmBase64: request.pcmBase64) }
    func warmup(_ request: WarmupRequest) async throws -> WarmupResult { note("warmup"); return WarmupResult(warmed: false, latencyMillis: 0) }
    func streamStart(_ request: StreamStartRequest) async throws -> StreamStartResult { note("streamStart"); return StreamStartResult(streaming: false, streamID: nil) }
    func streamPush(_ request: StreamPushRequest) async throws -> StreamPushResult { note("streamPush"); return StreamPushResult(bytesSent: 0, partial: nil) }
    func streamFinish(_ request: StreamFinishRequest) async throws -> SpeechResult { note("streamFinish"); return SpeechResult(text: "", latencyMillis: 1) }
    func streamCancel(_ request: StreamCancelRequest) async throws -> StreamCancelResult { note("streamCancel"); return StreamCancelResult(closed: true) }
}

/// In LocalEnginesTests' serialized suite: these set LocalEngines.factory, which is global.
extension LocalEnginesTests {
    /// The Go core steps that run on the device: the local request's prepare and finalize, and the sound filter.
    static let onDevice: Set = ["prepare", "finalize", "cleanAudio"]

    /// Offline: with the local engine chosen, a keyboard dictation through the app's host makes no call that could
    /// reach the network, only the two local core steps, and types the local model's answer.
    @MainActor @Test func theLocalEngineDictatesWithoutTheNetwork() async {
        LocalEngines.factory = fakeLoader(NamedSpeech(name: "heard"), cleanup: CountingModel())
        defer { LocalEngines.factory = nil }
        let base = NetworkLogCore()
        let local = settings(.local)
        let k = await KeyboardAndHost(core: LocalSwitchCore(base: base, settings: { local }),
                                      speech: SessionEnvironment.speechEngine(core: base, scratch: scratchDirectory()),
                                      settings: { local })
        defer { k.host.end() }
        await k.dictate("unused")
        #expect(k.input.typed == ["cleaned"])
        #expect(base.calls.filter { !Self.onDevice.contains($0) } == [] && base.calls.contains("finalize"), "\(base.calls)")
    }

    /// RC3: Core ML that cannot build its compile cache on a full phone fails with an unrelated functionName message. The
    /// take ends with the plain no-space reason (the free amount goes to the readiness reason, for the log), never the
    /// system's text; once the load works again, the next press types its answer.
    @MainActor @Test func aLoadThatFailsForStorageEndsTheTakeWithAPlainReason() async {
        let coreML = NSError(domain: "com.apple.CoreML", code: 0, userInfo: [NSLocalizedDescriptionKey:
            "`MLModelConfiguration`'s `.functionName` property must be `nil` unless the model type is ML Program."])
        LocalEngines.freeStorage = { 300 << 20 }
        LocalEngines.factory = { _ in throw coreML }
        defer { LocalEngines.factory = nil; LocalEngines.freeStorage = { nil } }
        let base = NetworkLogCore()
        let local = settings(.local)
        let k = await KeyboardAndHost(core: LocalSwitchCore(base: base, settings: { local }),
                                      speech: { s, _ in LocalEngines.speech(s.speech) }, settings: { local })
        defer { k.host.end() }
        await k.dictate("unused")
        #expect(k.channel.state()?.phase == .failed)
        #expect(k.channel.state()?.message == "problem: \(SessionProblem.localModels(.noSpace))")
        #expect(LocalEngines.readiness.asr.reason?.contains("300 MB free") == true, "\(LocalEngines.readiness.asr)")
        #expect(PackageProblem(LocalEngines.readiness.asr.reason ?? "") == .noSpace)

        LocalEngines.factory = fakeLoader(NamedSpeech(name: "heard"), cleanup: CountingModel())
        await k.dictate("unused")
        #expect(k.input.typed == ["cleaned"], "the load recovered: the next press works")

        LocalEngines.freeStorage = { 5 << 30 }
        #expect(PackageProblem("\(LocalEngines.loadFailure(CocoaError(.fileReadCorruptFile)))") == .loadFailed)
        LocalEngines.freeStorage = { 100 << 20 }
        #expect(PackageProblem("\(LocalEngines.loadFailure(CocoaError(.fileReadCorruptFile)))") == .noSpace)
        for (free, problem) in [(3 << 30, .noSpace), (60 << 30, .loadFailed), (nil, .loadFailed)] as [(Int64?, PackageProblem)] {
            LocalEngines.freeStorage = { free }
            #expect(PackageProblem("\(LocalEngines.loadFailure(coreML))") == problem, "functionName with \(free.map { "\($0 >> 30) GB" } ?? "unknown") free")
        }
    }

    /// Device 12-21: each retry on a full phone compiled again, and each compile leaves ~1.3 GB of system data. A load
    /// the loader refuses after a noSpace failure (a keyboard appearance, a foreground) keeps the no-space reason on
    /// screen: the readiness never blinks to loading.
    @MainActor @Test func aRefusedRetryAfterNoSpaceDoesNotShowLoading() async {
        let noSpace = LocalEngineError.unavailable("load failed: not enough free storage (300 MB free): functionName")
        LocalEngines.update { $0.asr = LocalReadiness.Model(problem: "\(noSpace)") }
        final class Seen: @unchecked Sendable { let lock = NSLock(); var asr: [LocalReadiness.Model] = [] }
        let seen = Seen()
        LocalEngines.readinessChanged = { r in seen.lock.withLock { seen.asr.append(r.asr) } }
        LocalEngines.factory = { _ in throw noSpace }
        defer { LocalEngines.factory = nil; LocalEngines.readinessChanged = nil; LocalEngines.update { $0.asr = .released(.idle) } }
        _ = try? await LocalEngines.preload(settings(.local).speech)?.value
        #expect(!seen.lock.withLock { seen.asr }.contains(.loading), "\(seen.asr)")
        #expect(PackageProblem(LocalEngines.readiness.asr.reason ?? "") == .noSpace)
    }

    /// APP-05: switching the engine between two dictations moves the next one only; each answer is typed once.
    @MainActor @Test func aSettingsSwitchBetweenDictationsTakesTheNextOne() async {
        LocalEngines.factory = fakeLoader(NamedSpeech(name: "heard"), cleanup: CountingModel())
        defer { LocalEngines.factory = nil }
        let base = NetworkLogCore()
        let snapshot = SettingsSnapshot(settings(.local))
        let k = await KeyboardAndHost(core: LocalSwitchCore(base: base, settings: { snapshot.current }),
                                      speech: { s, _ in s.speech.engine == .local ? LocalEngines.speech(s.speech) : NamedSpeech(name: "heard") },
                                      settings: { snapshot.current })
        defer { k.host.end() }
        await k.dictate("unused")
        snapshot.current = settings(.remote)
        await k.dictate("unused")
        snapshot.current = settings(.local)
        await k.dictate("unused")
        #expect(k.input.typed == ["cleaned", " remote", " cleaned"])
        #expect(base.calls.filter { !Self.onDevice.contains($0) } == ["warmup", "process"], "\(base.calls)")
    }

    /// APP-05: the route is fixed when the recording stops; switching to the local models while it is processed does not
    /// move it (here the local models are not in this build, so a moved request would fail).
    /// Moved from VoiceSessionTests into this serialized suite: it sets the global factory too.
    @MainActor @Test func switchingToLocalWhileProcessingKeepsTheRoute() async {
        LocalEngines.factory = nil
        let h = Harness()
        final class Live: @unchecked Sendable { var s = AppSettings() }
        let live = Live()
        live.s.speech.engine = .remote
        var env = SessionEnvironment(core: LocalSwitchCore(base: RoutingCore(), settings: { live.s }), recorder: h.recorder, keys: h.keys,
                                     history: h.history, speech: { [speech = h.speech] _, _ in speech }, microphoneAllowed: { true })
        env.flushInterval = .milliseconds(20)
        let session = VoiceSession(environment: env, feature: .transcribe, settings: { live.s })
        await session.start()
        session.stop()
        live.s.speech.engine = .local  // switched as soon as the recording stopped, before the clean-up request
        await session.settled()
        #expect(session.state == .done, "\(session.state)")
    }
}

/// AU2: a microphone that does not start, on the hold, the held microphone lost (onLost) and the explicit start: the
/// keyboard shows the retry prompt, never ready or the system's error, and its tap tries again in the keyboard.
@MainActor
@Suite struct MicrophoneRetryTests {
    final class Opened { var urls: [URL] = [] }

    @Test func aLostMicrophoneIsRetriedFromTheKeyboardAndTypesOnce() async {
        let k = await KeyboardAndHost()
        let opened = Opened()
        let keyboard = testKeyboard(channel: k.channel, input: k.input, openApp: { opened.urls.append($0) })
        k.recorder.loseMicrophone(RecorderError.noInput)
        await waitUntil { k.channel.state()?.phase == .failed }
        keyboard.refresh()
        #expect(keyboard.status == .failed("problem: microphoneUnavailable"))
        keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        #expect(k.recorder.heldCount == 2 && k.recorder.started == 1, "held again (mixable) before it records")
        keyboard.refresh()
        keyboard.release()
        keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        keyboard.refresh()
        #expect(k.input.typed.count == 1 && opened.urls.isEmpty)
    }

    /// APP-03, a call: it takes the ready microphone and a press during it says so; neither turns the session off,
    /// so the first press after the call records without opening Voxt and types once.
    @Test func theFirstDictationAfterACallRecordsWithoutOpeningVoxt() async {
        let k = await KeyboardAndHost()
        let opened = Opened()
        let keyboard = testKeyboard(channel: k.channel, input: k.input, openApp: { opened.urls.append($0) })
        let call = NSError(domain: NSOSStatusErrorDomain, code: 561_017_449)
        k.recorder.loseMicrophone(call)
        await waitUntil { k.channel.state()?.phase == .failed }
        keyboard.refresh()
        #expect(keyboard.status == .failed("problem: microphoneInUse"))
        k.recorder.holdError = call
        keyboard.press()
        k.host.handleCommand()
        await waitUntil { k.channel.state()?.phase == .failed }
        keyboard.refresh()
        #expect(k.host.active && keyboard.status == .failed("problem: microphoneInUse") && k.recorder.started == 0)
        k.recorder.holdError = nil  // the call ended
        k.core.answer = ProcessResult(text: "After the call.", latencyMillis: 1)
        keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 10) { k.session.state == .recording }
        keyboard.refresh()
        keyboard.release()
        keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        keyboard.refresh()
        #expect(k.input.typed == ["After the call."] && opened.urls.isEmpty)
    }

    @Test func aStartThatFailsShowsThePromptNotTheSystemError() async {
        let k = await KeyboardAndHost()
        let error = NSError(domain: "com.apple.coreaudio.avfaudio", code: -10868)
        k.recorder.startError = error
        k.keyboard.press()
        k.host.handleCommand()
        await waitUntil { k.channel.state()?.phase == .failed }
        k.recorder.loseMicrophone(error)  // MicRecorder's failHeld closes the hold and calls onLost
        await waitUntil { k.channel.state()?.message != "" }
        k.keyboard.refresh()
        #expect(k.keyboard.status == .failed("problem: microphoneUnavailable"))
        k.recorder.startError = nil
        await k.dictate("Works again.")
        #expect(k.input.typed == ["Works again."] && k.recorder.heldCount == 2)
    }

    @Test func aRetryThatNeedsVoxtOnScreenOffersToOpenIt() async {
        let k = await KeyboardAndHost()
        let opened = Opened()
        let keyboard = testKeyboard(channel: k.channel, input: k.input, openApp: { opened.urls.append($0) })
        k.recorder.loseMicrophone(RecorderError.noInput)
        await waitUntil { k.channel.state()?.phase == .failed }
        k.recorder.holdError = RecorderError.noInput  // reopening in the background fails too
        keyboard.press()
        k.host.handleCommand()
        await waitUntil { !k.host.active }
        keyboard.refresh()
        #expect(keyboard.status == .off && keyboard.offMessage == "problem: microphoneNeedsApp" && k.recorder.started == 0)
        #expect(k.channel.state()?.offReason == .refused)
        keyboard.press()
        #expect(opened.urls.isEmpty, "a press never switches apps")
        keyboard.activateApp()
        #expect(opened.urls == [DictationChannel.startURL])
    }

    @Test func aCancelWhileReopeningDoesNotRecord() async throws {
        let k = await KeyboardAndHost()
        k.recorder.loseMicrophone(RecorderError.noInput)
        await waitUntil { k.channel.state()?.phase == .failed }
        k.keyboard.press()
        k.host.handleCommand()
        k.keyboard.cancel()
        k.host.handleCommand()
        try await Task.sleep(for: .milliseconds(50))
        #expect(k.recorder.started == 0 && k.session.state != .recording && k.input.typed.isEmpty)
    }
}
