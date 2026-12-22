import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

/// A loader whose first load waits for open(); later calls find the models in memory and return at once, as
/// LocalInstall's cache does. `loads`: the settings each real load asked for; `calls`: every call.
final class GatedLoader: @unchecked Sendable {
    private let lock = NSLock()
    private var asked: [AppSettings.Speech] = []
    private var called = 0, loaded = false
    private let gate = DispatchSemaphore(value: 0)
    let speech: SpeechEngine
    let cleanup = CountingModel()

    init(speech: SpeechEngine = NamedSpeech(name: "heard")) { self.speech = speech }

    var loads: [AppSettings.Speech] { lock.withLock { asked } }
    var calls: Int { lock.withLock { called } }
    func open(_ n: Int = 1) { for _ in 0..<n { gate.signal() } }

    var factory: @Sendable (AppSettings.Speech) throws -> LocalEngines.Loaded {
        { [self] s in
            if lock.withLock({ called += 1; if !loaded { asked.append(s) }; return !loaded }) {
                gate.wait()
                lock.withLock { loaded = true }
            }
            if s.localCleanup { LocalEngines.update { $0.cleanup = .ready } }
            return LocalEngines.Loaded(speech: speech, cleanup: s.localCleanup ? cleanup : nil)
        }
    }
}

/// A streaming ASR that keeps every sample it is given, so a test can see whether the head of an utterance reached it.
final class HeadASR: StreamingSpeechEngine, @unchecked Sendable {
    private let lock = NSLock()
    private var heard: [Float] = []
    var audio: [Float] { lock.withLock { heard } }
    fileprivate func add(_ s: ArraySlice<Float>) { lock.withLock { heard += s } }

    func transcribe(_ input: SpeechInput) async throws -> String { "heard" }
    func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? { Stream(asr: self) }

    struct Stream: StreamingSpeechSession {
        let asr: HeadASR
        func append(_ samples: ArraySlice<Float>) async throws { asr.add(samples) }
        func finish() async throws -> String { "heard" }
        func cancel() async {}
    }
}

/// P0 "keyboard appears, models come back; press, speak": the keyboard on screen asks the app to restore what a release
/// let go, through the foreground's preload, once; a press during the restore records at once and keeps its head.
extension LocalEnginesTests {
    /// Both models were ready and a memory warning let them go, longer ago than the memory backoff unless `lately`.
    func releasedByMemory(lately: Bool = false) {
        LocalEngines.update { $0.asr = .ready; $0.cleanup = .ready }
        LocalEngines.update { $0.asr = .released(.memory); $0.cleanup = .released(.memory) }
        if !lately { LocalEngines.asrMemoryReleaseAt! -= LocalEngines.memoryBackoff }
    }

    func resetModels() {
        LocalEngines.update { $0.asr = .released(.idle); $0.cleanup = .released(.idle); $0.cleanupWasReady = false }
    }

    @MainActor func appear(_ k: KeyboardAndHost) {
        k.keyboard.disappear()
        k.keyboard.appear()
        k.host.handleCommand()
    }

    @MainActor func appEvents(_ k: KeyboardAndHost, _ e: String, process: String = "app") throws -> [[String: Any]] {
        let raw = try String(contentsOf: k.channel.directory.appendingPathComponent("events-\(process).jsonl"), encoding: .utf8)
        return try raw.split(separator: "\n").map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
            .filter { $0["e"] as? String == e }
    }

    /// Released, the keyboard appears three times: one load, the 4B with it, nothing recorded. Once ready, more
    /// appearances load nothing and record nothing.
    @MainActor @Test func theKeyboardAppearingRestoresReleasedModelsOnce() async throws {
        let loader = GatedLoader()
        LocalEngines.factory = loader.factory
        LocalEngines.prepare = nil
        releasedByMemory()
        defer { loader.open(5); LocalEngines.factory = nil; resetModels() }
        let local = settings(.local)
        let k = await KeyboardAndHost(settings: { local }, diagnostics: true)
        defer { k.host.end() }
        for _ in 0..<3 { appear(k) }
        await waitUntil(seconds: 5) { loader.loads.count == 1 }
        try await Task.sleep(for: .milliseconds(50))
        #expect(loader.loads.count == 1 && loader.loads.first?.localCleanup == true)
        #expect(k.recorder.started == 0 && k.session.state == .idle && k.channel.state()?.phase == .ready)
        loader.open()
        await waitUntil(seconds: 5) { LocalEngines.readiness.asr == .ready && LocalEngines.readiness.cleanup == .ready }
        k.host.localReadinessChanged(LocalEngines.readiness)  // as AppModel passes each change on
        for _ in 0..<2 { appear(k) }
        try await Task.sleep(for: .milliseconds(50))
        #expect(loader.calls == 1, "ready: the loader is not even asked")
        #expect(k.recorder.started == 0 && k.channel.state()?.phase == .ready && k.keyboard.status == .ready)
        let seen = try appEvents(k, "kb_appear")
        let started = seen.filter { $0["restore"] as? String == "started" }
        #expect(started.count == 1 && started.first?["asr"] as? String == "released:memory" && started.first?["mic"] as? String == "held")
        #expect(seen.count == 5 && seen.last?["restore"] as? String == "none")
        #expect(try appEvents(k, "appeared", process: "keyboard").first?["host"] as? String == "ready")
        #expect(try appEvents(k, "readiness").contains { $0["since_appear_ms"] != nil && $0["cleanup"] as? String == "ready" })
    }

    /// The keyboard appears with the ASR ready and the 4B let go, and the loader starts nothing (as inside the 4B's
    /// memory backoff): the line says the restore was skipped and why, and later readiness lines carry no
    /// since_appear_ms.
    @MainActor @Test func anAppearanceWhosePreloadLoadsNothingSaysSkipped() async throws {
        LocalEngines.factory = { s in LocalEngines.Loaded(speech: NamedSpeech(name: "heard"), cleanup: nil) }
        LocalEngines.prepare = nil
        LocalEngines.update { $0.asr = .ready; $0.cleanup = .released(.memory) }
        defer { LocalEngines.factory = nil; resetModels() }
        let local = settings(.local)
        let k = await KeyboardAndHost(settings: { local }, diagnostics: true)
        defer { k.host.end() }
        appear(k)
        await waitUntil(seconds: 5) { (try? appEvents(k, "kb_appear").isEmpty) == false }
        k.host.localReadinessChanged(LocalEngines.readiness)
        let seen = try appEvents(k, "kb_appear")
        #expect(seen.count == 1 && seen.first?["restore"] as? String == "skipped", "\(seen)")
        #expect(seen.first?["why"] as? String == "cleanup released:memory")
        #expect(try appEvents(k, "readiness").allSatisfy { $0["since_appear_ms"] == nil })
    }

    /// Let go for low memory just now, the keyboard appearing loads nothing back into the same pressure: the press
    /// does. Once the memory backoff has passed, an appearance restores.
    @MainActor @Test func anAppearanceRightAfterAMemoryReleaseLeavesTheLoadToThePress() async throws {
        let loader = GatedLoader()
        LocalEngines.factory = loader.factory
        LocalEngines.prepare = nil
        releasedByMemory(lately: true)
        defer { loader.open(5); LocalEngines.factory = nil; resetModels() }
        let local = settings(.local)
        let k = await KeyboardAndHost(settings: { local }, diagnostics: true)
        defer { k.host.end() }
        appear(k)
        try await Task.sleep(for: .milliseconds(50))
        #expect(loader.loads.isEmpty)
        let seen = try appEvents(k, "kb_appear")
        #expect(seen.first?["restore"] as? String == "skipped" && seen.first?["why"] as? String == "asr released:memory", "\(seen)")
        LocalEngines.asrMemoryReleaseAt! -= LocalEngines.memoryBackoff
        appear(k)
        await waitUntil(seconds: 5) { loader.loads.count == 1 }
        #expect(loader.loads.count == 1)
    }

    /// The ASR ready and the 4B let go for low memory, the keyboard appears once inside the 4B's backoff and stays: the
    /// 4B comes back when the backoff ends, with no press or other appearance, and never before. A remote engine chosen
    /// meanwhile restores nothing, and neither does a backoff that ends after the host's restore window.
    @MainActor @Test func anAppearanceInsideThe4BBackoffRestoresItWhenTheBackoffEnds() async throws {
        final class Count: @unchecked Sendable { let lock = NSLock(); var early = 0, loads = 0 }
        let count = Count()
        LocalEngines.factory = { s in  // the loader's backoff: the 4B loads only after its retry time
            let r = LocalEngines.readiness
            if s.localCleanup && r.cleanup != .ready {
                if r.cleanup == .released(.memory), let at = r.cleanupRetryAt, at > Date() {
                    count.lock.withLock { count.early += 1 }
                } else {
                    count.lock.withLock { count.loads += 1 }
                    LocalEngines.update { $0.cleanup = .ready }
                }
            }
            return LocalEngines.Loaded(speech: NamedSpeech(name: "heard"), cleanup: nil)
        }
        LocalEngines.prepare = nil
        defer { LocalEngines.factory = nil; resetModels() }
        func letGo() { LocalEngines.update { $0.asr = .ready; $0.cleanup = .released(.memory); $0.cleanupRetryAt = Date() + 0.3 } }
        letGo()
        let snapshot = SettingsSnapshot(settings(.local))
        let k = await KeyboardAndHost(settings: { snapshot.current }, diagnostics: true)
        defer { k.host.end() }
        appear(k)
        try await Task.sleep(for: .milliseconds(100))
        #expect(LocalEngines.readiness.cleanup == .released(.memory) && count.lock.withLock { count.loads } == 0)
        await waitUntil(seconds: 3) { LocalEngines.readiness.cleanup == .ready }
        #expect(LocalEngines.readiness.cleanup == .ready && count.lock.withLock { count.loads } == 1, "restored once the backoff ended")

        letGo()
        appear(k)
        snapshot.current = settings(.remote)
        try await Task.sleep(for: .milliseconds(600))
        #expect(LocalEngines.readiness.cleanup == .released(.memory) && count.lock.withLock { count.loads } == 1, "remote chosen: nothing")

        snapshot.current = settings(.local)
        k.host.restoreWindow = 0.1  // the backoff ends after the window: the keyboard may be long gone by then
        letGo()
        appear(k)
        try await Task.sleep(for: .milliseconds(600))
        #expect(LocalEngines.readiness.cleanup == .released(.memory) && count.lock.withLock { count.loads } == 1, "long backoff: no timer")
    }

    /// A remote choice restores nothing; recognition only restores the ASR and never the 4B.
    @MainActor @Test func aRemoteOrRecognitionOnlyChoiceRestoresNo4B() async throws {
        let loader = GatedLoader()
        LocalEngines.factory = loader.factory
        LocalEngines.prepare = nil
        releasedByMemory()
        defer { loader.open(5); LocalEngines.factory = nil; resetModels() }
        let snapshot = SettingsSnapshot(settings(.remote))
        let k = await KeyboardAndHost(settings: { snapshot.current })
        defer { k.host.end() }
        appear(k)
        try await Task.sleep(for: .milliseconds(50))
        #expect(loader.loads.isEmpty, "remote")
        snapshot.current = settings(.local, cleanup: false)
        appear(k)
        await waitUntil(seconds: 5) { loader.loads.count == 1 }
        #expect(loader.loads.first?.localCleanup == false)
        loader.open()
        await waitUntil(seconds: 5) { LocalEngines.readiness.asr == .ready }
        appear(k)  // the ASR is back, the 4B stays let go: nothing more to restore
        try await Task.sleep(for: .milliseconds(50))
        #expect(loader.loads.count == 1 && LocalEngines.readiness.cleanup == .released(.memory))
    }

    /// A press while the restore runs records at once; the ASR, once loaded, gets the utterance from its first sample;
    /// the 4B's answer is typed once and nothing goes to a server.
    @MainActor @Test func aPressDuringTheRestoreKeepsTheHeadOfTheUtterance() async throws {
        let asr = HeadASR(), loader = GatedLoader(speech: asr)
        LocalEngines.factory = loader.factory
        LocalEngines.prepare = nil
        releasedByMemory()
        defer { loader.open(5); LocalEngines.factory = nil; resetModels() }
        let base = NetworkLogCore(), local = settings(.local)
        let k = await KeyboardAndHost(core: LocalSwitchCore(base: base, settings: { local }),
                                      speech: SessionEnvironment.speechEngine(core: base, scratch: scratchDirectory()), settings: { local })
        defer { k.host.end() }
        let head: [Float] = [0.5, -0.25, 0.125]
        k.recorder.recordedSoFar = head + [Float](repeating: 0.1, count: 2 * Recording.sampleRate)
        appear(k)
        await waitUntil(seconds: 5) { loader.loads.count == 1 }
        k.keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 5) { k.session.state == .recording }
        #expect(k.recorder.started == 1 && asr.audio.isEmpty, "recording while the ASR still loads")
        #expect(k.channel.state()?.listening != nil)
        loader.open()
        await waitUntil(seconds: 5) { asr.audio.count >= head.count }
        #expect(Array(asr.audio.prefix(head.count)) == head, "the head of the utterance reached the ASR")
        k.keyboard.refresh()
        k.keyboard.release()
        k.keyboard.finish()
        k.host.handleCommand()
        await k.session.settled()
        k.keyboard.refresh()
        #expect(k.input.typed == ["cleaned"] && loader.cleanup.count.value == 1, "\(k.input.typed) \(k.session.state) \(k.session.result)")
        #expect(base.calls.allSatisfy(Self.onDevice.contains), "\(base.calls)")
        #expect(loader.loads.count == 1, "the press shares the restore's load")
    }

    /// A cancel while the restore runs: the load finishing afterwards types nothing and cleans nothing.
    @MainActor @Test func aCancelDuringTheRestoreTypesNothing() async throws {
        let loader = GatedLoader()
        LocalEngines.factory = loader.factory
        LocalEngines.prepare = nil
        releasedByMemory()
        defer { loader.open(5); LocalEngines.factory = nil; resetModels() }
        let base = NetworkLogCore(), local = settings(.local)
        let k = await KeyboardAndHost(core: LocalSwitchCore(base: base, settings: { local }),
                                      speech: SessionEnvironment.speechEngine(core: base, scratch: scratchDirectory()), settings: { local })
        defer { k.host.end() }
        appear(k)
        await waitUntil(seconds: 5) { loader.loads.count == 1 }
        k.keyboard.press()
        k.host.handleCommand()
        await waitUntil(seconds: 5) { k.session.state == .recording }
        k.keyboard.refresh()
        k.keyboard.release()
        k.keyboard.finish()
        k.host.handleCommand()
        k.keyboard.cancelProcessing()  // the take waits for the ASR's load
        k.host.handleCommand()
        loader.open()
        await waitUntil(seconds: 5) { LocalEngines.readiness.cleanup == .ready }
        await k.session.settled()
        try await Task.sleep(for: .milliseconds(100))
        k.keyboard.refresh()
        #expect(k.input.typed == [] && loader.cleanup.count.value == 0, "\(k.input.typed)")
        #expect(!base.calls.contains("process"))
    }
}
