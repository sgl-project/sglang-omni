import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI

/// Regression tests covering real-device crash & hang paths discovered in WANG-309:
/// - DarwinObservation concurrent deallocation safety
/// - VoiceSession stale-start recorderOwner release, startup interruption, slice bounds, retry cancel
/// - DictationHost fast start->stop/cancel races, missed Darwin notification heartbeat recovery, activate/end race
/// - KeyboardModel recovery from orphaned recording
/// - SettingsStore protection against wiping settings on transient I/O errors
/// - AppleSpeechEngine locale fallback for unsupported region pairs
@Suite struct RegressionBehaviorTests {
    private static func makeEnv(
        recorder: AudioRecorder,
        speech: FakeSpeech,
        takes: TakeStore? = nil,
        flushInterval: Duration = .seconds(2)
    ) -> SessionEnvironment {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-reg-\(UUID().uuidString)")
        var env = SessionEnvironment(
            core: FakeCore(),
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speech },
            microphoneAllowed: { true }
        )
        env.minimumSeconds = 0.1
        env.takes = takes
        env.flushInterval = flushInterval
        return env
    }

    @Test func darwinObservationDeallocationDuringConcurrentPostsDoesNotCrash() async {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-darwin-\(UUID().uuidString)")
        let channel = DictationChannel(directory: dir, name: "voxt.uaf.\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        for _ in 0..<40 {
            var obs: DarwinObservation? = channel.observe(.state) {}
            try? channel.publish(DictationState(phase: .ready))
            obs = nil
            _ = obs
            try? channel.publish(DictationState(phase: .off))
        }
        try? await Task.sleep(for: .milliseconds(30))
    }

    @Test @MainActor func cancelledSlowStartFollowedByRestartDoesNotPermanentlyLockRecorder() async {
        let recorder = SlowMultiStartRecorder()
        let speech = FakeSpeech("recovered")
        let session = VoiceSession(
            environment: Self.makeEnv(recorder: recorder, speech: speech),
            settings: { AppSettings() }
        )

        // Start #1 suspends inside recorder.start().
        let first = Task { await session.start() }
        await recorder.waitUntilPendingStarts(1)
        // Cancel while still starting, then immediately start #2.
        session.cancel()
        let second = Task { await session.start() }
        await recorder.waitUntilPendingStarts(2)

        // Complete start #1 first: it MUST cancel its acquired recorder instead of leaving MicRecorder stuck busy.
        recorder.resumeNextStart()
        await first.value
        recorder.resumeNextStart()
        await second.value

        #expect(session.state == .recording)
        #expect(recorder.cancelCount >= 1)
        session.cancel()
        #expect(session.state == .idle)
        #expect(!session.isUsingMicrophone)
    }

    @Test @MainActor func interruptionDuringStartingTransitionsCleanlyInsteadOfStickingOnListening() async {
        let recorder = InterruptOnStartRecorder()
        let speech = FakeSpeech("short speech")
        let session = VoiceSession(
            environment: Self.makeEnv(recorder: recorder, speech: speech),
            settings: { AppSettings() }
        )

        await session.start()
        // Allow the queued onInterrupted MainActor task to run and stop the session.
        for _ in 0..<20 where session.state == .recording || session.state == .recognizing || session.state == .composing {
            try? await Task.sleep(for: .milliseconds(15))
        }
        // Must NOT stay stuck on .recording ("Listening… tap to stop").
        #expect(session.state != .recording)
    }

    @Test @MainActor func stopAndCancelGuardAgainstShortSampleBufferWithoutRangeTrap() async {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-slice-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let takes = TakeStore(directory: dir)
        let recorder = ShrinkingRecorder()
        let speech = FakeSpeech("")
        let session = VoiceSession(
            environment: Self.makeEnv(recorder: recorder, speech: speech, takes: takes, flushInterval: .milliseconds(15)),
            settings: { AppSettings() }
        )

        await session.start()
        // Wait for at least one periodic flush so `written` advances to 4000 samples.
        try? await Task.sleep(for: .milliseconds(45))
        // Now recorder returns fewer samples than `written` on stop() (simulating reset/corruption):
        // must NOT fatalError with "Range requires lowerBound <= upperBound".
        session.stop()
        #expect(session.state == .failed(.noSpeech))
    }

    @Test @MainActor func dictationHostHeartbeatRecoversDroppedCommandNotification() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-hb-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let channel = DictationChannel(directory: dir, name: "voxt.hb.\(UUID().uuidString)")
        let recorder = FakeRecorder()
        let speech = FakeSpeech("hello from heartbeat")
        let session = VoiceSession(
            environment: Self.makeEnv(recorder: recorder, speech: speech),
            settings: { AppSettings() }
        )
        let host = DictationHost(channel: channel, session: session, microphone: recorder, microphoneAllowed: { true }, describe: { "\($0)" })
        host.beat = .milliseconds(30)
        await host.activate()

        // Write a .start command directly to command.json WITHOUT posting a Darwin notification.
        let cmd = DictationCommand(id: 1, action: .start, feature: .transcribe)
        try JSONEncoder().encode(cmd).write(to: dir.appendingPathComponent("command.json"), options: .atomic)

        for _ in 0..<25 where session.state != .recording {
            try? await Task.sleep(for: .milliseconds(20))
        }
        #expect(session.state == .recording)

        // Write a .stop command directly without Darwin notification: heartbeat must pick it up.
        let stopCmd = DictationCommand(id: 2, action: .stop, feature: .transcribe)
        try JSONEncoder().encode(stopCmd).write(to: dir.appendingPathComponent("command.json"), options: .atomic)

        for _ in 0..<30 where channel.state()?.phase != .done {
            try? await Task.sleep(for: .milliseconds(20))
        }
        #expect(channel.state()?.phase == .done)
        #expect(channel.state()?.result == "done")
        #expect(speech.inputs.count == 1)
        host.end()
    }

    @Test @MainActor func dictationHostEndDuringActivateDoesNotLeaveZombieActiveSession() async {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-race-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let channel = DictationChannel(directory: dir, name: "voxt.race.\(UUID().uuidString)")
        let recorder = FakeRecorder()
        let speech = FakeSpeech("unused")
        let session = VoiceSession(
            environment: Self.makeEnv(recorder: recorder, speech: speech),
            settings: { AppSettings() }
        )
        let host = DictationHost(
            channel: channel,
            session: session,
            microphone: recorder,
            microphoneAllowed: {
                try? await Task.sleep(for: .milliseconds(30))
                return true
            },
            describe: { "\($0)" }
        )
        let activation = Task { await host.activate() }
        try? await Task.sleep(for: .milliseconds(5))
        host.end()
        await activation.value
        #expect(!host.active)
        #expect(channel.state()?.phase == .off)
    }

    @Test func settingsStoreDoesNotOverwriteUnreadableSettingsFileWithDefaults() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-settings-\(UUID().uuidString)")
        defer {
            try? FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: dir.appendingPathComponent("settings.json").path)
            try? FileManager.default.removeItem(at: dir)
        }
        let store = SettingsStore(directory: dir)
        var saved = AppSettings()
        saved.languageModel.preset = "anthropic"
        saved.languageModel.model = "claude-test"
        try store.save(saved)

        // Simulate unreadable file (e.g. Data Protection locked before first unlock).
        let file = dir.appendingPathComponent("settings.json")
        try FileManager.default.setAttributes([.posixPermissions: 0o000], ofItemAtPath: file.path)
        let loaded = store.load()
        #expect(loaded.languageModel.preset == AppSettings().languageModel.preset)

        // Attempting to save defaults after a non-ENOENT read error MUST NOT clobber settings.json.
        try store.save(AppSettings())

        // Restore permissions and confirm original user settings are still intact.
        try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: file.path)
        let recovered = store.load()
        #expect(recovered.languageModel.preset == "anthropic")
        #expect(recovered.languageModel.model == "claude-test")
    }

    @Test func appleSpeechLocaleFallbackHandlesUnsupportedLanguageRegionPairs() {
        let supported: Set<Locale> = [
            Locale(identifier: "en-US"),
            Locale(identifier: "zh-CN"),
            Locale(identifier: "ja-JP"),
        ]
        let enInJapan = AppleSpeechEngine.resolveLocale("en", current: Locale(identifier: "en_JP"), supported: supported)
        #expect(enInJapan.identifier == "en-US")

        let autoEnInChina = AppleSpeechEngine.resolveLocale(nil, current: Locale(identifier: "en_CN"), supported: supported)
        #expect(autoEnInChina.identifier == "en-US")

        let zhInUS = AppleSpeechEngine.resolveLocale("zh", current: Locale(identifier: "zh_US"), supported: supported)
        #expect(zhInUS.identifier == "zh-CN")
    }

    @Test func fileAudioRecorderRoundTripsEncodedWAVAndRejectsInvalidInput() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-file-rec-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let wavURL = dir.appendingPathComponent("sample.wav")
        let source = (0..<1600).map { Float(sin(Double($0) * 0.1)) * 0.5 }
        try WAV.encode(source, sampleRate: Recording.sampleRate).write(to: wavURL)

        let recorder = FileAudioRecorder(url: wavURL)
        final class Box: @unchecked Sendable { var level: Float = 0 }
        let box = Box()
        try await recorder.start(onLevel: { box.level = $0 }, onInterrupted: {})
        #expect(box.level > 0)
        #expect(recorder.samples(from: 800).count == 800)
        let recording = recorder.stop()
        #expect(recording.samples.count == 1600)

        let badURL = dir.appendingPathComponent("bad.wav")
        try Data("not-a-wav".utf8).write(to: badURL)
        let badRecorder = FileAudioRecorder(url: badURL)
        await #expect(throws: RecorderError.self) {
            try await badRecorder.start(onLevel: { _ in }, onInterrupted: {})
        }
    }

    @Test func appleSpeechSplitsLongRecordingsAtQuietPausesWithoutSampleLoss() {
        let rate = Recording.sampleRate
        // Build a 100-second recording with a 0.5s quiet pause around 42.0s and 85.0s.
        var samples = Array(repeating: Float(0.35), count: 100 * rate)
        for i in (42 * rate)..<(42 * rate + rate / 2) { samples[i] = 0.001 }
        for i in (85 * rate)..<(85 * rate + rate / 2) { samples[i] = 0.001 }

        let chunks = AppleSpeechEngine.splitChunks(Recording(samples: samples))
        #expect(chunks.count == 3)
        #expect(chunks.allSatisfy { $0.duration <= AppleSpeechEngine.maxChunkSeconds + 0.01 })
        #expect(chunks.map(\.samples.count).reduce(0, +) == samples.count)
        // First cut should land inside the 42.0..42.5s quiet window rather than slicing mid-speech at 45s.
        #expect(chunks[0].duration >= 41.9 && chunks[0].duration <= 42.6)

        // Short recordings stay untouched as a single chunk.
        let short = Recording(samples: Array(repeating: 0.2, count: 10 * rate))
        #expect(AppleSpeechEngine.splitChunks(short).count == 1)

        // Joining respects CJK vs space-delimited languages.
        #expect(AppleSpeechEngine.joinTranscriptParts(["第一段。", "第二段。"], language: "zh") == "第一段。第二段。")
        #expect(AppleSpeechEngine.joinTranscriptParts(["First part.", "Second part."], language: "en") == "First part. Second part.")
    }

    @MainActor @Test func archivedAudioSurvivesDeliverySupportsRetranscribeAndDeletesWithHistory() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-archive-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let core = FakeCore()
        core.answer = ProcessResult(text: "initial clean", title: "Initial", latencyMillis: 1)
        let recorder = FakeRecorder()
        let model = AppModel(
            core: core,
            keys: MemoryKeyStore(),
            recorder: recorder,
            directory: dir,
            microphoneAllowed: { true }
        )
        // Use remote speech engine via FakeCore so retranscribeHistory exercises the full pipeline.
        model.settings.speech.engine = .remote
        core.speechText = "first pass transcript"

        await model.session.start()
        model.session.stop()
        await model.session.settled()

        let first = try #require(model.history.first)
        let audioID = try #require(first.audioID)
        #expect(model.hasAudio(for: first))
        #expect(model.unsent.isEmpty, "archived audio must not appear in Not sent")
        let wav = try #require(model.exportAudioWAV(for: first))
        defer { try? FileManager.default.removeItem(at: wav) }
        #expect((try Data(contentsOf: wav)).count > 44)

        // Switch models and re-transcribe the exact saved audio.
        core.speechText = "better model transcript"
        core.answer = ProcessResult(text: "upgraded summary", title: "Upgraded", latencyMillis: 1)
        let updated = try await model.retranscribeHistory(first)
        #expect(updated.id == first.id && updated.speech == "better model transcript" && updated.result == "upgraded summary")
        #expect(model.history.first?.result == "upgraded summary")

        // Re-process existing text with a different LLM answer without touching audio.
        core.answer = ProcessResult(text: "reprocessed llm text", title: "LLM", latencyMillis: 1)
        let llmUpdated = try await model.reprocessHistoryText(updated)
        #expect(llmUpdated.result == "reprocessed llm text" && llmUpdated.speech == "better model transcript")

        // Deleting the history entry cleans up the archived PCM file from disk.
        model.deleteHistory([first.id])
        #expect(model.history.isEmpty)
        #expect(!model.takes.hasAudio(audioID))
    }
}

// MARK: - Targeted test doubles

private final class SlowMultiStartRecorder: AudioRecorder, @unchecked Sendable {
    private let lock = NSLock()
    private var running = false
    private var continuations: [CheckedContinuation<Void, Error>] = []
    private var _cancelCount = 0

    var cancelCount: Int { lock.withLock { _cancelCount } }

    func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {
        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            lock.withLock { continuations.append(cont) }
        }
        try lock.withLock {
            if running { throw RecorderError.busy }
            running = true
        }
    }

    func waitUntilPendingStarts(_ count: Int) async {
        for _ in 0..<50 {
            if lock.withLock({ continuations.count }) >= count { return }
            try? await Task.sleep(for: .milliseconds(5))
        }
    }

    func resumeNextStart() {
        let next: CheckedContinuation<Void, Error>? = lock.withLock {
            continuations.isEmpty ? nil : continuations.removeFirst()
        }
        next?.resume()
    }

    func samples(from index: Int) -> [Float] { [] }

    func stop() -> Recording {
        lock.withLock { running = false }
        return Recording(samples: Array(repeating: 0.1, count: Recording.sampleRate))
    }

    func cancel() {
        lock.withLock {
            running = false
            _cancelCount += 1
        }
    }
}

private final class InterruptOnStartRecorder: AudioRecorder, @unchecked Sendable {
    func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {
        // Fire interruption immediately before start() even resumes on @MainActor.
        onInterrupted()
    }
    func samples(from index: Int) -> [Float] { [] }
    func stop() -> Recording { Recording(samples: Array(repeating: 0.05, count: Recording.sampleRate)) }
    func cancel() {}
}

private final class ShrinkingRecorder: AudioRecorder, @unchecked Sendable {
    func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {}
    func samples(from index: Int) -> [Float] {
        index < 4000 ? Array(repeating: 0.1, count: 4000 - index) : []
    }
    func stop() -> Recording { Recording(samples: Array(repeating: 0.1, count: 100)) }
    func cancel() {}
}

@MainActor
private final class FakeTextInput: TextInput {
    var documentIdentifier: UUID? = UUID()
    var documentContextBeforeInput: String? = ""
    var documentContextAfterInput: String? = ""
    var selectedText: String? = nil
    func insertText(_ text: String) {}
    func deleteBackward() {}
}
