import Combine
import Foundation
import Testing
import VoxtBridge
@testable import VoxtKeyboard

@MainActor
private final class LockTestBackend: InKeyboardVoiceBackend {
    var isAvailable = false
    var startReturnValue = true
    var startCount = 0
    var finishCount = 0
    var transcribeInterruptedCount = 0
    var transcribeInterruptedReturnValue = true
    var lastInterruptedPCM = Data()
    var lastInterruptedFeature: DictationFeature?
    var lastInterruptedLiveTranscript = ""
    var completeHandler: (@MainActor (Result<String, Error>) -> Void)?
    var cancelCount = 0
    var levelHandler: (@MainActor (Float) -> Void)?
    var failureHandler: (@MainActor (String) -> Void)?
    var availabilityHandler: (@MainActor () -> Void)?
    var polishDegradedHandler: (@MainActor (String) -> Void)?
    var capturedPCM = Data()
    var prependedPCM = Data()
    var prependedTranscript = ""

    func setAvailabilityChangeHandler(_ handler: (@MainActor () -> Void)?) {
        availabilityHandler = handler
    }

    func setPolishDegradedHandler(_ handler: (@MainActor (String) -> Void)?) {
        polishDegradedHandler = handler
    }

    func snapshotCapturedPCM() -> Data { capturedPCM }
    func prependPrefixPCM(_ pcm: Data) { prependedPCM = pcm }
    func prependPrefixTranscript(_ text: String) { prependedTranscript = text }

    func start(
        onLevel: @escaping @MainActor (Float) -> Void,
        onFailure: @escaping @MainActor (String) -> Void
    ) -> Bool {
        startCount += 1
        guard startReturnValue else { return false }
        levelHandler = onLevel
        failureHandler = onFailure
        return true
    }

    func finish(
        feature: DictationFeature,
        onComplete: @escaping @MainActor (Result<String, Error>) -> Void
    ) {
        finishCount += 1
        completeHandler = onComplete
    }

    func transcribeInterruptedPCM(
        _ pcm16: Data,
        feature: DictationFeature,
        liveTranscript: String,
        onComplete: @escaping @MainActor (Result<String, Error>) -> Void
    ) -> Bool {
        transcribeInterruptedCount += 1
        lastInterruptedPCM = pcm16
        lastInterruptedFeature = feature
        lastInterruptedLiveTranscript = liveTranscript
        guard transcribeInterruptedReturnValue else { return false }
        completeHandler = onComplete
        return true
    }

    func cancel() {
        cancelCount += 1
        levelHandler = nil
        failureHandler = nil
    }

    func teardown() {}
}

@MainActor
@Suite("Keyboard Route B Auto-Lock Durability & O(1) Spool")
struct KeyboardLockDurabilityTests {
    /// Case 1a (expired > 60s): Main App calling default `drainPendingHistory()` MUST rescue
    /// expired `interrupted_in_keyboard.pcm` (>= 0.5s) even if the user never reopened the keyboard.
    @Test func expiredInterruptedRecordingIsRescuedByDrainPendingHistory() {
        let dir = scratchDirectory()
        let kbChannel = DictationChannel(directory: dir, name: "test.lock.expired.\(UUID().uuidString)")
        let appChannel = DictationChannel(directory: dir, name: "test.lock.expired.app.\(UUID().uuidString)")

        let oldDate = Date().addingTimeInterval(-120)
        let pcm = Data(repeating: 0x33, count: 24_000) // 0.75s @ 16 kHz PCM16
        let record = InterruptedInKeyboardRecording(
            feature: .transcribe,
            documentID: UUID().uuidString,
            startedAt: oldDate.addingTimeInterval(-10),
            interruptedAt: oldDate,
            liveTranscript: "locked screen note"
        )
        kbChannel.saveInterruptedInKeyboardRecording(record, pcm16: pcm)

        let drained = appChannel.drainPendingHistory()
        #expect(drained.count == 1)
        #expect(drained.first?.pcm16 == pcm)
        #expect(drained.first?.item.speech == "locked screen note")
        #expect(drained.first?.item.failedError != nil)
    }

    /// Case 1b (fresh <= 60s): Opening Main App History calls `drainPendingHistory(rescueInterrupted: true)`,
    /// which MUST immediately rescue even a fresh interrupted keyboard recording, while default
    /// `drainPendingHistory()` leaves fresh (<= 60s) interrupted recordings intact for keyboard auto-resume.
    @Test func freshInterruptedRecordingRescuedWhenExplicitlyRequestedByMainAppHistory() {
        let dir = scratchDirectory()
        let kbChannel = DictationChannel(directory: dir, name: "test.lock.fresh.\(UUID().uuidString)")
        let appChannel = DictationChannel(directory: dir, name: "test.lock.fresh.app.\(UUID().uuidString)")

        let now = Date()
        let pcm = Data(repeating: 0x44, count: 16_000) // exactly 0.5s minimum threshold
        let record = InterruptedInKeyboardRecording(
            feature: .translate,
            documentID: UUID().uuidString,
            startedAt: now.addingTimeInterval(-4),
            interruptedAt: now,
            liveTranscript: "fresh interrupted speech"
        )
        kbChannel.saveInterruptedInKeyboardRecording(record, pcm16: pcm)

        // Default drain does NOT steal a fresh (<= 60s) recording meant for keyboard auto-resume.
        let defaultDrain = appChannel.drainPendingHistory(now: now.addingTimeInterval(5))
        #expect(defaultDrain.isEmpty)
        #expect(kbChannel.peekInterruptedInKeyboardRecording(now: now.addingTimeInterval(5)) != nil)

        // Explicit History rescue immediately surfaces it!
        let rescued = appChannel.drainPendingHistory(rescueInterrupted: true, now: now.addingTimeInterval(5))
        #expect(rescued.count == 1)
        #expect(rescued.first?.pcm16 == pcm)
        #expect(rescued.first?.item.feature == .translate)
        #expect(rescued.first?.item.speech == "fresh interrupted speech")
        #expect(rescued.first?.item.failedError != nil)
        #expect(kbChannel.peekInterruptedInKeyboardRecording(now: now.addingTimeInterval(5)) == nil)
    }

    /// Case 2: Cold extension restart after keyboard dismiss while Keychain loads (`backend.isAvailable == false`)
    /// MUST NOT delete `interrupted_in_keyboard.pcm` from disk, and once available MUST auto-resume
    /// and stitch the pre-dismiss PCM + transcript into ONE continuous recording with an honest pause notice.
    @Test func appearWithUnavailableBackendPreservesAndAutoResumesOnceReady() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.lock.unavail.\(UUID().uuidString)")
        let docID = UUID()
        let input = FakeInput()
        input.id = docID
        let pcm = Data(repeating: 0x5A, count: 32_000) // 1.0s
        let started = Date().addingTimeInterval(-125) // > 2 minutes ago — no short/long cutoff!
        let record = InterruptedInKeyboardRecording(
            feature: .translate,
            documentID: docID.uuidString,
            startedAt: started,
            interruptedAt: Date().addingTimeInterval(-120),
            liveTranscript: "hello before dismiss"
        )
        ch.saveInterruptedInKeyboardRecording(record, pcm16: pcm)

        let backend = LockTestBackend()
        backend.isAvailable = false
        let model = KeyboardModel(channel: ch, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()

        #expect(backend.startCount == 0)
        #expect(!model.isRecording)

        // Disk files MUST still be intact so once Keychain finishes loading, auto-resume succeeds!
        let audioPath = dir.appendingPathComponent("interrupted_in_keyboard.pcm")
        #expect(FileManager.default.fileExists(atPath: audioPath.path))

        backend.isAvailable = true
        model.appear()
        #expect(backend.startCount == 1)
        #expect(model.isRecording)
        #expect(backend.prependedPCM == pcm)
        #expect(backend.prependedTranscript == "hello before dismiss")
        #expect(model.choice == .translate)
        #expect(!model.note.isEmpty)
        #expect(!FileManager.default.fileExists(atPath: audioPath.path))
    }

    /// Case 2b: When Keychain finishes loading asynchronously while the keyboard is already on screen,
    /// `availabilityHandler` auto-resumes and stitches the preserved pre-dismiss audio into the same recording.
    @Test func availabilityChangeAutoResumesAndStitchesPreservedAudio() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.lock.availresume.\(UUID().uuidString)")
        let docID = UUID()
        let input = FakeInput()
        input.id = docID
        let pcm = Data(repeating: 0x61, count: 24_000)
        let record = InterruptedInKeyboardRecording(
            feature: .transcribe,
            documentID: docID.uuidString,
            startedAt: Date().addingTimeInterval(-3),
            interruptedAt: Date(),
            liveTranscript: "async keychain"
        )
        ch.saveInterruptedInKeyboardRecording(record, pcm16: pcm)

        let backend = LockTestBackend()
        backend.isAvailable = false
        let model = KeyboardModel(channel: ch, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        #expect(!model.isRecording)
        #expect(backend.startCount == 0)

        backend.isAvailable = true
        backend.availabilityHandler?()
        #expect(backend.startCount == 1)
        #expect(model.isRecording)
        #expect(backend.prependedPCM == pcm)
        #expect(backend.prependedTranscript == "async keychain")
        #expect(!model.note.isEmpty)
    }

    /// Case 3: When `backend.isAvailable == true` on `appear()` but `start()` refuses (returns `false`),
    /// it falls back cleanly to transcribing or rescuing the interrupted audio into `pending_history.json`
    /// so zero pre-dismiss speech is ever lost.
    @Test func appearAutoResumeStartFailureFallsBackAndRescuesAudio() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.lock.startfail.\(UUID().uuidString)")
        let pcm = Data(repeating: 0x7E, count: 48_000) // 1.5s
        let record = InterruptedInKeyboardRecording(
            feature: .transcribe,
            documentID: UUID().uuidString,
            startedAt: Date().addingTimeInterval(-8),
            interruptedAt: Date(),
            liveTranscript: "important speech"
        )
        ch.saveInterruptedInKeyboardRecording(record, pcm16: pcm)

        let backend = LockTestBackend()
        backend.isAvailable = true
        backend.startReturnValue = false
        backend.transcribeInterruptedReturnValue = false
        let model = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()

        #expect(backend.startCount == 1)
        #expect(backend.transcribeInterruptedCount == 1)
        #expect(!model.isRecording)
        #expect(!model.note.isEmpty)

        let rescued = ch.drainPendingHistory()
        #expect(rescued.count == 1)
        #expect(rescued.first?.pcm16 == pcm)
        #expect(rescued.first?.item.speech == "important speech")
        #expect(rescued.first?.item.failedError != nil)
    }

    /// Case 3b: When `start()` refuses on a different field and falls back to `transcribeInterruptedPCM`,
    /// it surfaces the pre-dismiss text via `recoveryText` instead of inserting into the wrong app.
    @Test func interruptedFallbackTranscribeOnDifferentFieldUsesRecoveryBanner() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.lock.difffield.\(UUID().uuidString)")
        let originalDoc = UUID()
        let newDoc = UUID()
        let input = FakeInput()
        input.id = newDoc
        let pcm = Data(repeating: 0x55, count: 32_000)
        let record = InterruptedInKeyboardRecording(
            feature: .transcribe,
            documentID: originalDoc.uuidString,
            startedAt: Date().addingTimeInterval(-6),
            interruptedAt: Date(),
            liveTranscript: "wrong field test"
        )
        ch.saveInterruptedInKeyboardRecording(record, pcm16: pcm)

        let backend = LockTestBackend()
        backend.isAvailable = true
        backend.startReturnValue = false
        let model = KeyboardModel(channel: ch, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        #expect(backend.startCount == 1)
        #expect(backend.transcribeInterruptedCount == 1)

        backend.completeHandler?(.success("Text from previous app"))
        #expect(input.typed.isEmpty)
        #expect(model.recoveryText == "Text from previous app")
        #expect(model.status == .ready)
    }

    /// Case 3c: Dismissing keyboard mid-recording pauses capture and persists prefix PCM (without prematurely
    /// ending the recording), and reopening the keyboard automatically resumes and stitches pre-dismiss + post-reopen
    /// audio into ONE continuous recording until the user explicitly taps Finish or Cancel.
    @Test func dismissPausesAndReopenAutoResumesIntoSingleStitchedRecording() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.lock.dismissresume.\(UUID().uuidString)")
        let docID = UUID()
        let input = FakeInput()
        input.id = docID
        let backend = LockTestBackend()
        backend.isAvailable = true
        let prefixPCM = Data(repeating: 0x22, count: 32_000) // 1.0s spoken before dismiss
        backend.capturedPCM = prefixPCM

        let model = KeyboardModel(channel: ch, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        model.press()
        model.release() // listening
        #expect(model.isRecording)
        #expect(backend.startCount == 1)

        // Dismiss keyboard -> pauses cleanly, releases mic, saves prefix PCM (does NOT call finish!).
        model.disappear()
        #expect(!model.isRecording)
        #expect(backend.cancelCount == 1)
        #expect(backend.finishCount == 0)
        let audioPath = dir.appendingPathComponent("interrupted_in_keyboard.pcm")
        #expect(FileManager.default.fileExists(atPath: audioPath.path))

        // Brand-new keyboard extension reopens -> auto-resumes with prefix PCM & honest notice!
        let backend2 = LockTestBackend()
        backend2.isAvailable = true
        let model2 = KeyboardModel(channel: ch, input: input, openApp: { _ in }, inKeyboardBackend: backend2)
        model2.appear()
        #expect(backend2.startCount == 1)
        #expect(backend2.prependedPCM == prefixPCM)
        #expect(model2.isRecording)
        #expect(model2.stage == .listening)
        #expect(!model2.note.isEmpty)
        #expect(!FileManager.default.fileExists(atPath: audioPath.path))

        // User explicitly finishes -> delivers ONE combined transcript!
        model2.finish()
        #expect(backend2.finishCount == 1)
        backend2.completeHandler?(.success("Before and after dismiss combined."))
        #expect(input.typed == ["Before and after dismiss combined."])
        #expect(model2.status == .ready)
    }

    /// Case 3d: When `transcribeInterruptedPCM` fails asynchronously (e.g. network drop),
    /// the audio MUST be rescued into `pending_history.json` and removed from `interrupted_in_keyboard.*`
    /// so reopening again never loops or restarts the mic.
    @Test func interruptedTranscribeAsyncFailureRescuesToHistoryAndDoesNotLoop() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.lock.asyncfail.\(UUID().uuidString)")
        let pcm = Data(repeating: 0x3C, count: 40_000) // 1.25s
        let record = InterruptedInKeyboardRecording(
            feature: .transcribe,
            documentID: UUID().uuidString,
            startedAt: Date().addingTimeInterval(-7),
            interruptedAt: Date(),
            liveTranscript: "offline subway speech"
        )
        ch.saveInterruptedInKeyboardRecording(record, pcm16: pcm)

        let backend = LockTestBackend()
        backend.isAvailable = true
        backend.startReturnValue = false
        let model = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        #expect(backend.startCount == 1)
        #expect(backend.transcribeInterruptedCount == 1)

        backend.completeHandler?(.failure(NSError(domain: "test", code: -1009, userInfo: [NSLocalizedDescriptionKey: "The Internet connection appears to be offline."])))
        #expect(!model.isRecording)
        #expect(!model.note.isEmpty)
        let audioPath = dir.appendingPathComponent("interrupted_in_keyboard.pcm")
        #expect(!FileManager.default.fileExists(atPath: audioPath.path))

        let rescued = ch.drainPendingHistory()
        #expect(rescued.count == 1)
        #expect(rescued.first?.pcm16 == pcm)
        #expect(rescued.first?.item.speech == "offline subway speech")
        #expect(rescued.first?.item.failedError != nil)

        // Reopening again must NOT loop or restart mic.
        let backend2 = LockTestBackend()
        backend2.isAvailable = true
        let model2 = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: backend2)
        model2.appear()
        #expect(backend2.startCount == 0)
        #expect(backend2.transcribeInterruptedCount == 0)
    }

    /// Case 3e: Dismissing keyboard after < 0.5s of audio cancels cleanly without transcribing
    /// or leaving stale interrupted files on disk.
    @Test func shortDismissCancelsCleanlyWithoutTranscribingOrAutoResuming() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.lock.shortdismiss.\(UUID().uuidString)")
        let backend = LockTestBackend()
        backend.isAvailable = true
        backend.capturedPCM = Data(repeating: 0x11, count: 8_000) // 0.25s < 0.5s threshold

        let model = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        model.press()
        model.release()
        #expect(model.isRecording)

        model.disappear()
        #expect(!model.isRecording)
        #expect(backend.cancelCount == 1)
        #expect(backend.finishCount == 0)
        let audioPath = dir.appendingPathComponent("interrupted_in_keyboard.pcm")
        #expect(!FileManager.default.fileExists(atPath: audioPath.path))

        let backend2 = LockTestBackend()
        backend2.isAvailable = true
        let model2 = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: backend2)
        model2.appear()
        #expect(backend2.startCount == 0)
        #expect(backend2.transcribeInterruptedCount == 0)
        #expect(!model2.isRecording)
    }

    /// Case 4: Active incremental disk spool survives sudden extension kill (no `disappear()` called!)
    /// and is rescued by both `drainPendingHistory(rescueInterrupted: true)` AND default
    /// `drainPendingHistory()` once untouched for > 5 seconds.
    @Test func activeIncrementalDiskSpoolSurvivesSuddenKillAndRescuesIntoHistory() {
        let dir = scratchDirectory()
        let kbChannel = DictationChannel(directory: dir, name: "test.lock.spool.kb.\(UUID().uuidString)")
        let appChannel = DictationChannel(directory: dir, name: "test.lock.spool.app.\(UUID().uuidString)")

        let started = Date()
        let meta = InterruptedInKeyboardRecording(
            feature: .transcribe,
            documentID: UUID().uuidString,
            startedAt: started,
            interruptedAt: started,
            liveTranscript: "incremental spool"
        )
        kbChannel.beginActiveInKeyboardSpool(metadata: meta)

        // Append 10 chunks of 2,560 bytes each (800 ms = 25,600 bytes >= 16,000 bytes).
        var expected = Data()
        for i in 0..<10 {
            let chunk = Data(repeating: UInt8(i + 1), count: 2_560)
            expected.append(chunk)
            kbChannel.appendActiveInKeyboardSpool(chunk)
        }

        // Simulate sudden extension Jetsam kill: NO disappear(), NO finishActiveInKeyboardSpool()!
        // Main App calls drainPendingHistory(rescueInterrupted: true):
        let rescued = appChannel.drainPendingHistory(rescueInterrupted: true)
        #expect(rescued.count == 1)
        #expect(rescued.first?.pcm16 == expected)
        #expect(rescued.first?.item.speech == "incremental spool")
        #expect(rescued.first?.item.failedError != nil)

        // Second drain is empty (no duplicate rescue).
        #expect(appChannel.drainPendingHistory(rescueInterrupted: true).isEmpty)

        // Also verify stale (> 5s untouched) spool is auto-rescued even by default `drainPendingHistory()`.
        kbChannel.beginActiveInKeyboardSpool(metadata: meta)
        kbChannel.appendActiveInKeyboardSpool(expected)
        let staleDrain = appChannel.drainPendingHistory(now: Date().addingTimeInterval(10))
        #expect(staleDrain.count == 1)
        #expect(staleDrain.first?.pcm16 == expected)

        // Verify tiny (< 0.5s / < 16,000 bytes) orphaned spool does NOT create a junk History entry.
        kbChannel.beginActiveInKeyboardSpool(metadata: meta)
        kbChannel.appendActiveInKeyboardSpool(Data(repeating: 0x01, count: 8_000))
        #expect(appChannel.drainPendingHistory(rescueInterrupted: true).isEmpty)

        // Verify normal `finishActiveInKeyboardSpool()` returns exact bytes and cleans up.
        kbChannel.beginActiveInKeyboardSpool(metadata: meta)
        kbChannel.appendActiveInKeyboardSpool(Data(repeating: 0x0A, count: 10_000))
        kbChannel.appendActiveInKeyboardSpool(Data(repeating: 0x0B, count: 10_000))
        let finished = kbChannel.finishActiveInKeyboardSpool()
        #expect(finished.count == 20_000)
        #expect(finished.prefix(10_000) == Data(repeating: 0x0A, count: 10_000))
        #expect(finished.suffix(10_000) == Data(repeating: 0x0B, count: 10_000))
        #expect(appChannel.drainPendingHistory(rescueInterrupted: true).isEmpty)
    }

    /// Case 5: In-keyboard level ticks (15-30x/sec) MUST NOT mutate the dead `@Published levels` array,
    /// while keeping the `levels` property signature intact for compile compatibility.
    @Test func inKeyboardLevelTicksDoNotMutatePublishedLevelsArray() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.lock.levels.\(UUID().uuidString)")
        let backend = LockTestBackend()
        backend.isAvailable = true
        let model = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        model.press()

        var levelsEmissions = 0
        let cancellable = model.$levels.dropFirst().sink { _ in
            levelsEmissions += 1
        }
        defer { cancellable.cancel() }

        for i in 1...30 {
            backend.levelHandler?(Float(i) / 30.0)
        }

        #expect(model.status == .recording(1.0))
        #expect(model.levels.isEmpty)
        #expect(levelsEmissions == 0)
    }

    @Test func willResignActiveFlushesWithoutCancellingRecording() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.lock.resign.\(UUID().uuidString)")
        let backend = LockTestBackend()
        backend.isAvailable = true
        let model = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        model.press()
        backend.capturedPCM = Data(repeating: 0x55, count: 20_000)

        model.willResignActive()

        #expect(backend.cancelCount == 0)
        #expect(model.stage != nil)
        #expect(ch.peekInterruptedInKeyboardRecording()?.pcm16.count == 20_000)
    }

    @Test func persistedInKeyboardProcessingShowsOnReopenAndRefreshPicksUpResult() {
        let dir = scratchDirectory()
        let name = "test.lock.inflight.\(UUID().uuidString)"
        let ch = DictationChannel(directory: dir, name: name)
        let state = InKeyboardProcessingState(
            feature: .transcribe,
            documentID: UUID().uuidString,
            startedAt: Date(),
            rawSpeech: ""
        )
        ch.saveInKeyboardProcessing(state)

        let reopened = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in })
        reopened.appear()
        #expect(reopened.status == .processing(translating: false))
        #expect(reopened.waitingMessage == "Finishing previous…")

        var statePostCount = 0
        let obs = ch.observe(.state) { statePostCount += 1 }
        defer { _ = obs }

        ch.clearInKeyboardProcessing()
        ch.savePendingInKeyboardResult(PendingInKeyboardResult(
            text: "finished in background",
            documentID: nil,
            note: nil
        ))
        reopened.refresh()
        #expect(reopened.recoveryText == "finished in background")
        #expect(reopened.status == .ready)
    }

    @Test func cancelProcessingClearsPersistedInKeyboardProcessingOnReopenedModel() {
        let dir = scratchDirectory()
        let name = "test.lock.cancel.stuck.\(UUID().uuidString)"
        let ch = DictationChannel(directory: dir, name: name)
        ch.saveInKeyboardProcessing(InKeyboardProcessingState(
            feature: .transcribe,
            documentID: UUID().uuidString,
            startedAt: Date(),
            rawSpeech: "old partial"
        ))

        let reopened = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in })
        reopened.appear()
        #expect(reopened.status == .processing(translating: false))
        #expect(reopened.waitingMessage == "Finishing previous…")

        // User taps X on the stuck "Finishing previous…" screen after lock screen.
        reopened.cancelProcessing()
        #expect(ch.peekInKeyboardProcessing() == nil)
        #expect(reopened.waitingMessage == "")
        #expect(reopened.rawSpeech == "")
        #expect(reopened.status != .processing(translating: false))
    }

    @Test func peekInKeyboardProcessingAutoClearsDeadProcessState() {
        let dir = scratchDirectory()
        let name = "test.lock.deadpid.\(UUID().uuidString)"
        let ch = DictationChannel(directory: dir, name: name)
        ch.saveInKeyboardProcessing(InKeyboardProcessingState(
            feature: .transcribe,
            documentID: UUID().uuidString,
            startedAt: Date(),
            rawSpeech: "stale",
            processID: 99_999
        ))

        #expect(ch.peekInKeyboardProcessing(currentProcessID: 12_345) == nil)
        // Verify file was physically removed so subsequent peeks also return nil.
        #expect(ch.peekInKeyboardProcessing(currentProcessID: 99_999) == nil)
    }

    @Test func routeAAppearPreservesPendingReturnCheckWhileProcessing() throws {
        let dir = scratchDirectory()
        let name = "test.lock.returncheck.\(UUID().uuidString)"
        let ch = DictationChannel(directory: dir, name: name)
        var s = DictationState(phase: .processing)
        s.feature = .transcribe
        s.command = 1
        s.resultID = 0
        s.aliveUntil = Date().addingTimeInterval(60)
        try ch.publish(s)

        let fieldA = FakeInput()
        let docA = UUID()
        fieldA.id = docA
        let model = KeyboardModel(channel: ch, input: fieldA, openApp: { _ in })
        model.appear()
        model.press()
        model.disappear()

        let fieldB = FakeInput()
        fieldB.id = UUID()
        let modelB = KeyboardModel(channel: ch, input: fieldB, openApp: { _ in })
        // Simulate returning to field B while Route A is still .processing, then result arrives.
        modelB.appear()
        var done = s
        done.phase = .done
        done.resultID = 1
        done.result = "should not hijack field B"
        done.aliveUntil = Date().addingTimeInterval(60)
        try ch.publish(done)
        modelB.refresh()
        #expect(fieldB.typed.isEmpty)
        #expect(modelB.recoveryText == "should not hijack field B")
    }

    @Test func polishFailureStashesRawWithoutAutoInsert() {
        let dir = scratchDirectory()
        let ch = DictationChannel(directory: dir, name: "test.lock.polishfail.\(UUID().uuidString)")
        let backend = LockTestBackend()
        backend.isAvailable = true
        let input = FakeInput()
        input.id = UUID()
        let model = KeyboardModel(channel: ch, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        model.press()
        model.finish()
        backend.polishDegradedHandler?("LLM timeout")
        backend.completeHandler?(.success("raw transcript text"))

        #expect(input.typed.isEmpty)
        #expect(model.recoveryText == "raw transcript text")
        #expect(model.failedPolishRawText == "raw transcript text")
        #expect(!model.canUndo)
    }
}
