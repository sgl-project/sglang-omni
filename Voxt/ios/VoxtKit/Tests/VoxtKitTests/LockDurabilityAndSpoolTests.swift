import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKit

/// Red-Green TDD suite verifying lock-screen durability, O(1) disk spooling & WAV export,
/// ASR dictionary-notes isolation (Eval 1), and main-thread hot-path reductions.
@Suite struct LockDurabilityAndSpoolTests {
    // MARK: - 1. TakeStore.recoverStaleRecordings(excluding:)

    @Test func recoverStaleRecordingsPromotesOrphansAndPreservesActiveTake() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = TakeStore(directory: dir)

        let orphaned = try store.begin(feature: .transcribe, source: "")
        let active = try store.begin(feature: .translate, source: "keep me")
        let emptyGhost = try store.begin(feature: .rewrite, source: "")

        // Write 1.5s of PCM to orphaned and 1.0s to active; leave emptyGhost at 0 bytes.
        let orphanSamples = [Float](repeating: 0.25, count: Recording.sampleRate * 3 / 2)
        let activeSamples = [Float](repeating: -0.25, count: Recording.sampleRate)
        try store.append(orphanSamples[...], to: orphaned.id)
        try store.append(activeSamples[...], to: active.id)

        // Before runtime recovery, none are listed as unsent (all are `.recording`).
        #expect(store.takes().isEmpty)

        // Runtime recovery (without recreating TakeStore) promotes orphaned -> .interrupted,
        // deletes emptyGhost, and leaves active untouched.
        store.recoverStaleRecordings(excluding: active.id)

        let unsent = store.takes()
        #expect(unsent.count == 1)
        let recovered = try #require(unsent.first)
        #expect(recovered.id == orphaned.id)
        #expect(recovered.status == .interrupted)
        #expect(abs(recovered.seconds - 1.5) < 0.01)

        // Empty ghost file must be deleted, while active + orphaned PCM files remain.
        let pcmFiles = try FileManager.default.contentsOfDirectory(atPath: dir.path)
            .filter { $0.hasSuffix(".pcm") }
        #expect(Set(pcmFiles) == ["\(orphaned.id).pcm", "\(active.id).pcm"])

        // Active take is still `.recording` and can still be appended and marked later.
        try store.append(activeSamples[...], to: active.id)
        try store.mark(active.id, .cancelled, feature: .translate, source: "keep me", turns: [])
        #expect(Set(store.takes().map(\.id)) == [orphaned.id, active.id])
    }

    // MARK: - 2. VoiceSession invokes onHistoryChange when saving unsent takes

    @MainActor
    @Test func voiceSessionFinishProblemAndCancelNotifyOnHistoryChange() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = TakeStore(directory: dir)
        let h = Harness(takes: store)
        let session = h.session(.transcribe)

        var notifications = 0
        session.onHistoryChange = { notifications += 1 }

        // Failure path: finish(problem:) marks take `.failed` and notifies UI immediately.
        h.speech.error = CoreError(code: CoreError.speech, message: "network lost")
        await session.start()
        session.stop()
        await session.settled()
        #expect(session.kept != nil)
        #expect(store.takes().count == 1)
        #expect(notifications == 1, "finish(problem:) must notify onHistoryChange when keeping a failed take")

        // Cancel path: cancel() marks take `.cancelled` and notifies UI immediately.
        h.speech.error = nil
        await session.start()
        session.cancel()
        #expect(session.kept != nil)
        #expect(store.takes().count == 2)
        #expect(notifications == 2, "cancel() must notify onHistoryChange when keeping a cancelled take")
    }

    // MARK: - 3. Screen awake + background task protection across .recording / .recognizing / .composing

    @MainActor
    @Test func voiceSessionKeepsScreenAwakeAndRunsBackgroundTaskAcrossRecognizingAndComposing() async throws {
        final class GateSpeech: SpeechEngine, @unchecked Sendable {
            private let lock = NSLock()
            private var waiting: CheckedContinuation<String, Error>?
            private var _entered = false
            var entered: Bool { lock.withLock { _entered } }

            func reset() {
                lock.withLock {
                    _entered = false
                    waiting = nil
                }
            }

            func transcribe(_ input: SpeechInput) async throws -> String {
                try await withCheckedThrowingContinuation { cont in
                    lock.withLock {
                        _entered = true
                        waiting = cont
                    }
                }
            }

            func resume(with result: Result<String, Error>) {
                let cont: CheckedContinuation<String, Error>? = lock.withLock {
                    let c = waiting
                    waiting = nil
                    return c
                }
                cont?.resume(with: result)
            }
        }

        final class GateCore: CoreService, @unchecked Sendable {
            private let lock = NSLock()
            private var waiting: CheckedContinuation<ProcessResult, Error>?
            var entered = false

            func process(_ request: ProcessRequest) async throws -> ProcessResult {
                try await withCheckedThrowingContinuation { cont in
                    lock.withLock {
                        entered = true
                        waiting = cont
                    }
                }
            }

            func resume(with result: Result<ProcessResult, Error>) {
                let cont: CheckedContinuation<ProcessResult, Error>? = lock.withLock {
                    let c = waiting
                    waiting = nil
                    return c
                }
                cont?.resume(with: result)
            }

            func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { SpeechResult(text: "", latencyMillis: 1) }
            func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
            func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
            func presets() async throws -> [Preset] { [] }
            func speechPresets() async throws -> [SpeechPreset] { [] }
            func languages() async throws -> [Language] { [] }
        }

        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }

        var awakeTransitions: [Bool] = []
        var bgStarts: [String] = []
        var bgEnds = 0

        let speech = GateSpeech()
        let core = GateCore()
        let recorder = FakeRecorder()
        var env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in speech },
            microphoneAllowed: { true },
            setScreenAwake: { awakeTransitions.append($0) }
        )
        env.beginBackgroundTask = { name, _ in
            bgStarts.append(name)
            return {
                bgEnds += 1
            }
        }

        let session = VoiceSession(environment: env, settings: { AppSettings() })
        await session.start()
        #expect(session.state == .recording)
        #expect(awakeTransitions == [true])
        #expect(bgStarts.isEmpty)

        // Transition to .recognizing: screen MUST stay awake (no false flip!), background task starts.
        session.stop()
        await waitUntil { speech.entered }
        #expect(session.state == .recognizing)
        #expect(awakeTransitions == [true], "screen must remain awake during .recognizing")
        #expect(bgStarts.count == 1, "beginBackgroundTask must start on .recognizing")
        #expect(bgEnds == 0)

        // Transition to .composing: screen MUST stay awake, background task remains active.
        speech.resume(with: .success("hello world"))
        await waitUntil { core.entered }
        #expect(session.state == .composing)
        #expect(awakeTransitions == [true], "screen must remain awake during .composing")
        #expect(bgEnds == 0, "background task must remain active during .composing")

        // Transition to .done: screen awake turns off and background task ends.
        core.resume(with: .success(ProcessResult(text: "Hello world.", latencyMillis: 1)))
        await session.settled()
        #expect(session.state == .done)
        #expect(awakeTransitions == [true, false])
        #expect(bgEnds == 1, "background task must end when session completes")

        // Failure path: entering .recognizing then failing must also end background task and turn off awake.
        speech.reset()
        await session.start()
        #expect(awakeTransitions == [true, false, true])
        session.stop()
        await waitUntil { speech.entered }
        #expect(session.state == .recognizing)
        #expect(bgStarts.count == 2)
        #expect(bgEnds == 1)
        speech.resume(with: .failure(CoreError(code: CoreError.speech, message: "timeout")))
        await session.settled()
        #expect(session.state == .failed(.speech("timeout")))
        #expect(awakeTransitions == [true, false, true, false])
        #expect(bgEnds == 2, "background task must end when session fails")
    }

    // MARK: - 4. DictationHost.end() does NOT cancel .recognizing / .composing

    @MainActor
    @Test func dictationHostEndDuringRecognizingOrComposingPreservesTranscriptionAndHistory() async throws {
        final class ControlledCore: CoreService, @unchecked Sendable {
            private let lock = NSLock()
            private var waiting: CheckedContinuation<ProcessResult, Error>?
            var entered = false

            func process(_ request: ProcessRequest) async throws -> ProcessResult {
                try await withCheckedThrowingContinuation { cont in
                    lock.withLock {
                        entered = true
                        waiting = cont
                    }
                }
            }

            func finish(text: String) {
                let cont: CheckedContinuation<ProcessResult, Error>? = lock.withLock {
                    let c = waiting
                    waiting = nil
                    return c
                }
                cont?.resume(returning: ProcessResult(text: text, latencyMillis: 1))
            }

            func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { SpeechResult(text: "", latencyMillis: 1) }
            func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
            func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
            func presets() async throws -> [Preset] { [] }
            func speechPresets() async throws -> [SpeechPreset] { [] }
            func languages() async throws -> [Language] { [] }
        }

        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let history = HistoryStore(directory: dir)
        let recorder = FakeRecorder()
        let core = ControlledCore()
        let channel = testChannel()
        defer { try? FileManager.default.removeItem(at: channel.directory) }

        let env = SessionEnvironment(
            core: core,
            recorder: recorder,
            keys: MemoryKeyStore([KeyAccount.languageModel("openai"): "sk-test"]),
            history: history,
            speech: { _, _ in FakeSpeech("spoken before lock") },
            microphoneAllowed: { true }
        )
        let session = VoiceSession(environment: env, feature: .transcribe, settings: { AppSettings() })
        let host = DictationHost(
            channel: channel,
            session: session,
            microphone: recorder,
            microphoneAllowed: { true },
            describe: { "\($0)" }
        )

        await host.activate()
        try channel.send(DictationCommand(id: 1, action: .start))
        host.handleCommand()
        await waitUntil { session.state == .recording }

        try channel.send(DictationCommand(id: 2, action: .stop, feature: .transcribe))
        host.handleCommand()
        await waitUntil { core.entered && session.state == .composing }

        // Auto-lock / mic loss ends the host while session is in `.composing`.
        host.end()
        #expect(!host.active)
        #expect(channel.state()?.phase == .off)
        #expect(recorder.releases == 1)
        #expect(session.state == .composing, "host.end() must NOT cancel an in-flight composing session")

        // Complete the LLM call and confirm result saves cleanly to History.
        core.finish(text: "Spoken before lock.")
        await session.settled()
        #expect(session.state == .done)
        #expect(history.entries().first?.result == "Spoken before lock.")
    }

    // MARK: - 5. TakeStore streaming exportWAV + appendPCM16

    @Test func takeStoreExportWAVStreamsExactRIFFHeaderAndPCMPayload() throws {
        let dir = scratchDirectory()
        let outDir = scratchDirectory()
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: outDir)
        }
        let store = TakeStore(directory: dir)
        let take = try store.begin(feature: .transcribe, source: "")

        // Build 5 seconds (80,000 samples = 160,000 bytes, > 2× 64 KB chunks) of distinct PCM16 pattern.
        let sampleCount = Recording.sampleRate * 5
        var rawPCM = Data(capacity: sampleCount * 2)
        for i in 0..<sampleCount {
            let v = Int16(truncatingIfNeeded: (i * 37) &- 16_384).littleEndian
            withUnsafeBytes(of: v) { rawPCM.append(contentsOf: $0) }
        }
        // Stream via appendPCM16 in two parts to test the zero-Float streaming path as well.
        let split = rawPCM.count / 2
        try store.appendPCM16(rawPCM.subdata(in: 0..<split), to: take.id)
        try store.appendPCM16(rawPCM.subdata(in: split..<rawPCM.count), to: take.id)
        try store.mark(take.id, .archived, feature: .transcribe, source: "", turns: [])

        let wavURL = try store.exportWAV(take.id, to: outDir)
        let wavData = try Data(contentsOf: wavURL)

        #expect(wavData.count == 44 + rawPCM.count)
        #expect(String(decoding: wavData[0..<4], as: UTF8.self) == "RIFF")
        #expect(String(decoding: wavData[8..<16], as: UTF8.self) == "WAVEfmt ")
        #expect(String(decoding: wavData[36..<40], as: UTF8.self) == "data")

        let riffSize = wavData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self).littleEndian }
        let sampleRate = wavData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 24, as: UInt32.self).littleEndian }
        let byteRate = wavData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 28, as: UInt32.self).littleEndian }
        let dataSize = wavData.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 40, as: UInt32.self).littleEndian }

        #expect(riffSize == UInt32(36 + rawPCM.count))
        #expect(sampleRate == UInt32(Recording.sampleRate))
        #expect(byteRate == UInt32(Recording.sampleRate * 2))
        #expect(dataSize == UInt32(rawPCM.count))
        #expect(wavData[44...] == rawPCM, "exported WAV payload must match .pcm byte-for-byte without Float round-trip")
    }

    // MARK: - 6. VoiceSession.speechPrompt NEVER includes dictionary.notes (Eval 1)

    @Test func speechPromptNeverIncludesDictionaryNotes() {
        var settings = AppSettings()
        settings.speech.engine = .remote
        settings.general.mainLanguage = "zh-Hans"
        settings.dictionary.notes = """
        ## Personal Rules
        | Spoken | Output |
        |---|---|
        | Bay Area highways | US-101, I-280 |
        | 401k | 401(k) |
        """

        // Pinned single-language mode: must be nil (zero notes leakage).
        let pinned = VoiceSession.speechPrompt(for: settings, resolvedLanguage: "zh-Hans")
        #expect(pinned == nil, "speechPrompt must not leak dictionary.notes when language is pinned")

        // Multilingual mode: only concise language script anchor, NEVER dictionary.notes!
        settings.general.otherLanguages = ["en"]
        let multilingual = VoiceSession.speechPrompt(for: settings, resolvedLanguage: nil)
        #expect(multilingual == "Spoken languages: 简体中文, English.")
        #expect(multilingual?.contains("Bay Area highways") != true)
        #expect(multilingual?.contains("401(k)") != true)
    }

    // MARK: - 7. VoiceSession stops mutating dead @Published levels on 20 Hz ticks

    @MainActor
    @Test func voiceSessionDoesNotMutateDeadLevelsArrayOnLevelTicks() async {
        final class LevelTickRecorder: AudioRecorder, @unchecked Sendable {
            private let lock = NSLock()
            private var onLevel: (@Sendable (Float) -> Void)?

            func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {
                lock.withLock { self.onLevel = onLevel }
            }

            func emitLevel(_ value: Float) {
                let cb = lock.withLock { onLevel }
                cb?(value)
            }

            func samples(from index: Int) -> [Float] { [] }
            func stop() -> Recording { Recording(samples: []) }
            func cancel() {}
        }

        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let recorder = LevelTickRecorder()
        let env = SessionEnvironment(
            core: FakeCore(),
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in FakeSpeech("ok") },
            microphoneAllowed: { true }
        )
        let session = VoiceSession(environment: env, settings: { AppSettings() })
        await session.start()

        for i in 1...25 {
            recorder.emitLevel(Float(i) / 25.0)
        }
        await waitUntil { session.level >= 0.95 }

        #expect(session.level >= 0.95)
        #expect(session.levels.isEmpty, "dead @Published levels array must not mutate on 20 Hz ticks")
        session.cancel()
    }

    // MARK: - 8. MicRecorder paged blocks (> 60s) & incremental PCM16 chunk sink

    @Test func micRecorderPagedStoragePreservesOver60SecondsAndEmitsPCM16Chunks() {
        let recorder = MicRecorder(clock: { 100.0 })
        final class SinkBox: @unchecked Sendable {
            let lock = NSLock()
            var data = Data()
            func append(_ chunk: Data) { lock.withLock { data.append(chunk) } }
            func snapshot() -> Data { lock.withLock { data } }
        }
        let sink = SinkBox()
        recorder.onPCM16Chunk = { chunk in sink.append(chunk) }
        recorder.record(onLevel: { _ in }, onInterrupted: {})

        // Feed 65 seconds (1,040,000 samples) in 1,000-sample chunks (> initial 60s threshold).
        let chunkSize = 1_000
        let totalChunks = 1_040
        var chunk = [Float](repeating: 0, count: chunkSize)
        for c in 0..<totalChunks {
            let value = Float((c % 200) - 100) / 100.0
            for i in 0..<chunkSize { chunk[i] = value }
            chunk.withUnsafeBufferPointer { ptr in
                _ = recorder.append(ptr)
            }
        }

        // Verify mid-recording slice near the end works across chunk boundaries.
        let tail = recorder.samples(from: 1_039_500)
        #expect(tail.count == 500)

        let recording = recorder.stop()
        #expect(recording.samples.count == chunkSize * totalChunks)
        #expect(abs(recording.samples.first! - (-1.0)) < 0.001)
        #expect(sink.snapshot().count == recording.samples.count * 2)
    }

    // MARK: - 9. DictationHost caps state.partial to 240 chars & throttles level publishes >= 150ms

    @MainActor
    @Test func dictationHostCapsPartialLengthTo240Chars() async throws {
        final class StreamingFakeSpeech: StreamingSpeechEngine, @unchecked Sendable {
            final class Session: StreamingSpeechSession, @unchecked Sendable {
                private let lock = NSLock()
                private var onPartial: (@Sendable (String) -> Void)?
                var hasHandler: Bool { lock.withLock { onPartial != nil } }
                func setPartialHandler(_ onPartial: @escaping @Sendable (String) -> Void) { lock.withLock { self.onPartial = onPartial } }
                func emitPartial(_ text: String) { let cb = lock.withLock { onPartial }; cb?(text) }
                func append(_ samples: ArraySlice<Float>) async throws {}
                func finish() async throws -> String { "done" }
                func cancel() async {}
            }
            let session = Session()
            func transcribe(_ input: SpeechInput) async throws -> String { "done" }
            func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? {
                session
            }
            func startStreaming(language: String?, languageHints: [String]?, terms: [Term], prompt: String?) async throws -> (any StreamingSpeechSession)? {
                session
            }
        }

        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let channel = testChannel()
        defer { try? FileManager.default.removeItem(at: channel.directory) }
        let recorder = FakeRecorder()
        let streaming = StreamingFakeSpeech()
        let env = SessionEnvironment(
            core: FakeCore(),
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in streaming },
            microphoneAllowed: { true }
        )
        var settings = AppSettings()
        settings.developer.liveStreamingEnabled = true
        let session = VoiceSession(environment: env, feature: .transcribe, settings: { settings })
        let host = DictationHost(
            channel: channel,
            session: session,
            microphone: recorder,
            microphoneAllowed: { true },
            describe: { "\($0)" }
        )

        await host.activate()
        try channel.send(DictationCommand(id: 1, action: .start))
        host.handleCommand()
        await waitUntil { session.state == .recording && streaming.session.hasHandler }

        let longPartial = String(repeating: "a", count: 400) + "TAIL_END"
        streaming.session.emitPartial(longPartial)
        await waitUntil { channel.state()?.partial != nil }

        let publishedPartial = try #require(channel.state()?.partial)
        #expect(publishedPartial.count <= 240, "state.partial must be capped at <= 240 chars, got \(publishedPartial.count)")
        #expect(publishedPartial.hasSuffix("TAIL_END"), "capped state.partial must keep trailing characters")
        host.end()
    }

    // MARK: - 10. HistoryStore incremental cache consistency (no full-table scan on add/replace/delete)

    @Test func historyStoreIncrementalCacheMatchesSQLiteAcrossAddReplaceDelete() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = HistoryStore(directory: dir, limit: 3)

        // Cold cache: add works cleanly without forcing an upfront full-table scan.
        let e1 = HistoryEntry(feature: .transcribe, speech: "one", result: "One")
        let e2 = HistoryEntry(feature: .translate, speech: "two", result: "Two")
        try store.add(e1)
        try store.add(e2)
        #expect(store.entries().map(\.result) == ["Two", "One"])

        // Warm cache: add, replace, trim, and delete update cache incrementally and stay identical to a fresh reader.
        let e3 = HistoryEntry(feature: .rewrite, speech: "three", result: "Three")
        let e4 = HistoryEntry(feature: .transcribe, speech: "four", result: "Four")
        try store.add(e3)
        try store.add(e4) // trims e1 due to limit = 3
        #expect(store.entries().map(\.result) == ["Four", "Three", "Two"])

        var edited = e3
        edited.result = "Three (edited)"
        try store.replace(edited)
        #expect(store.entries().map(\.result) == ["Four", "Three (edited)", "Two"])

        try store.delete([e2.id])
        #expect(store.entries().map(\.result) == ["Four", "Three (edited)"])

        let freshReader = HistoryStore(directory: dir, limit: 3)
        #expect(freshReader.entries().map(\.result) == store.entries().map(\.result))
    }

    // MARK: - 11. TakeStore multi-active recovery & terminal status regression guard

    @Test func recoverStaleRecordingsExcludingSetPreservesMainAppAndKeyboardActiveTakes() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = TakeStore(directory: dir)

        let mainAppActive = try store.begin(feature: .transcribe, source: "main")
        let keyboardActive = try store.begin(feature: .transcribe, source: "keyboard")
        let orphaned = try store.begin(feature: .translate, source: "stale")
        let ghost = try store.begin(feature: .rewrite, source: "ghost")

        let oneSecond = [Float](repeating: 0.2, count: Recording.sampleRate)
        try store.append(oneSecond[...], to: mainAppActive.id)
        try store.append(oneSecond[...], to: keyboardActive.id)
        try store.append(oneSecond[...], to: orphaned.id)
        _ = ghost // 0 bytes

        let promoted = store.recoverStaleRecordings(excluding: [mainAppActive.id, keyboardActive.id])
        #expect(promoted.count == 1)
        #expect(promoted.first?.id == orphaned.id)
        #expect(promoted.first?.status == .interrupted)

        let unsent = store.takes()
        #expect(unsent.map(\.id) == [orphaned.id])

        // Both Main App and Keyboard active takes remain `.recording` and writable.
        try store.append(oneSecond[...], to: mainAppActive.id)
        try store.append(oneSecond[...], to: keyboardActive.id)
        try store.mark(mainAppActive.id, .archived, feature: .transcribe, source: "main", turns: [])
        try store.mark(keyboardActive.id, .archived, feature: .transcribe, source: "keyboard", turns: [])
        #expect(store.pcmByteCount(mainAppActive.id) == Int64(Recording.sampleRate * 4))
        #expect(store.pcmByteCount(keyboardActive.id) == Int64(Recording.sampleRate * 4))
    }

    @Test func takeStoreMarkNeverRegressesTerminalStatusBackToRecording() throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = TakeStore(directory: dir)

        let cancelled = try store.begin(feature: .transcribe, source: "")
        let archived = try store.begin(feature: .transcribe, source: "")
        let failed = try store.begin(feature: .transcribe, source: "")
        let samples = [Float](repeating: 0.15, count: Recording.sampleRate / 2)
        try store.append(samples[...], to: cancelled.id)
        try store.append(samples[...], to: archived.id)
        try store.append(samples[...], to: failed.id)

        try store.mark(cancelled.id, .cancelled, feature: .transcribe, source: "", turns: [])
        try store.mark(archived.id, .archived, feature: .transcribe, source: "", turns: [])
        try store.mark(failed.id, .failed, feature: .transcribe, source: "", turns: [])

        // Late background flush attempts to mark them `.recording` again -> MUST be ignored.
        try store.mark(cancelled.id, .recording, feature: .transcribe, source: "", turns: [])
        try store.mark(archived.id, .recording, feature: .transcribe, source: "", turns: [])
        try store.mark(failed.id, .recording, feature: .transcribe, source: "", turns: [])

        let unsent = Dictionary(uniqueKeysWithValues: store.takes().map { ($0.id, $0.status) })
        #expect(unsent[cancelled.id] == .cancelled)
        #expect(unsent[failed.id] == .failed)
        #expect(unsent[archived.id] == nil) // archived stays archived (not resurfaced or regressed)

        // Fresh store recovery must NOT turn any of them into `.interrupted`.
        let fresh = TakeStore(directory: dir)
        let newlyPromoted = fresh.recoverStaleRecordings(excluding: Set<UUID>())
        #expect(newlyPromoted.isEmpty)
    }

    @Test func diagnosticsLogRedactsEmbeddedOAuthSecretsAndCapsLongValues() {
        let log = DiagnosticsLog(maxEvents: 16)
        log.setConfig(DiagnosticsConfig(enabled: true))

        let hugeBody = String(repeating: "x", count: 900)
        log.record(.connector, "mcp.send.error", fields: [
            "errBearer": "HTTP 401 Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.secret",
            "errSK": "Invalid API key " + "sk-" + "proj-abc123456789xyz",
            "errRefresh": #"{"error":"invalid_grant","refresh_token":"rt_secret_99"}"#,
            "errAccess": #"{"access_token":"at_secret_99"}"#,
            "errClientSecret": "client_secret=cs_123",
            "safeHyphen": "disk-full task-1",
            "longDetail": hugeBody,
        ])

        let fields = log.events().first?.fields ?? [:]
        #expect(fields["errBearer"] == "[REDACTED]")
        #expect(fields["errSK"] == "[REDACTED]")
        #expect(fields["errRefresh"] == "[REDACTED]")
        #expect(fields["errAccess"] == "[REDACTED]")
        #expect(fields["errClientSecret"] == "[REDACTED]")
        #expect(fields["safeHyphen"] == "disk-full task-1")
        #expect((fields["longDetail"]?.count ?? 0) <= 512)
        #expect(fields["longDetail"]?.hasSuffix("...") == true)
    }
}
