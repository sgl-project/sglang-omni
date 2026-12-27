import Foundation
import Testing
import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

@MainActor
private final class FakeInKeyboardBackend: InKeyboardVoiceBackend {
    var isAvailable = false
    var startReturnValue = true
    var startCount = 0
    var finishCount = 0
    var transcribeInterruptedCount = 0
    var lastInterruptedPCM = Data()
    var lastInterruptedFeature: DictationFeature?
    var cancelCount = 0
    var teardownCount = 0
    var dismissCount = 0
    var lastFeature: DictationFeature?
    var levelHandler: (@MainActor (Float) -> Void)?
    var failureHandler: (@MainActor (String) -> Void)?
    var completeHandler: (@MainActor (Result<String, Error>) -> Void)?
    var availabilityHandler: (@MainActor () -> Void)?
    var inputDeviceHandler: (@MainActor (String?) -> Void)?
    var startedHandler: (@MainActor () -> Void)?
    var partialHandler: (@MainActor (String) -> Void)?
    var rawSpeechHandler: (@MainActor (String) -> Void)?
    var noisyEnvironmentHandler: (@MainActor () -> Void)?
    var capturedPCM = Data()
    var prependedPCM = Data()

    func setAvailabilityChangeHandler(_ handler: (@MainActor () -> Void)?) {
        availabilityHandler = handler
    }
    func setInputDeviceHandler(_ handler: (@MainActor (String?) -> Void)?) {
        inputDeviceHandler = handler
    }
    func setStartedHandler(_ handler: (@MainActor () -> Void)?) {
        startedHandler = handler
    }
    func setPartialHandler(_ handler: (@MainActor (String) -> Void)?) {
        partialHandler = handler
    }
    func setRawSpeechHandler(_ handler: (@MainActor (String) -> Void)?) {
        rawSpeechHandler = handler
    }
    func setNoisyEnvironmentHandler(_ handler: (@MainActor () -> Void)?) {
        noisyEnvironmentHandler = handler
    }
    func onKeyboardDismiss() {
        dismissCount += 1
    }
    func snapshotCapturedPCM() -> Data { capturedPCM }
    func prependPrefixPCM(_ pcm: Data) { prependedPCM = pcm }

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
        lastFeature = feature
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
        completeHandler = onComplete
        return true
    }

    func cancel() {
        cancelCount += 1
        levelHandler = nil
        failureHandler = nil
        completeHandler = nil
    }

    func teardown() {
        teardownCount += 1
    }
}

@MainActor
@Suite("Experimental In-Keyboard Mic Seam & Auto-Fallback")
struct InKeyboardFallbackTests {
    @Test func developerToggleDefaultsOffAndResetRestoresOff() {
        var settings = AppSettings()
        #expect(settings.developer.experimentalInKeyboardMic == false)
        settings.developer.enabled = true
        settings.developer.experimentalInKeyboardMic = true
        settings.resetDeveloperDefaults()
        #expect(settings.developer.enabled == true)
        #expect(settings.developer.experimentalInKeyboardMic == false)
    }

    @Test func standaloneSupportMatrixOnlyEnablesRemoteHTTPServicesWhenToggleIsOn() {
        let off = ExperimentalKeyboardMicConfig(
            enabled: false,
            speechEngine: "remote",
            speechPreset: "openai",
            speechEndpoint: "https://api.openai.com/v1/audio/transcriptions"
        )
        #expect(!off.supportsStandaloneCapture)

        let onDevice = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "onDevice",
            speechPreset: "openai",
            speechEndpoint: "https://api.openai.com/v1/audio/transcriptions"
        )
        #expect(!onDevice.supportsStandaloneCapture)

        let doubao = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "doubao",
            speechEndpoint: "https://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"
        )
        #expect(!doubao.supportsStandaloneCapture)

        let openai = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "openai",
            speechEndpoint: "https://api.openai.com/v1/audio/transcriptions"
        )
        #expect(openai.supportsStandaloneCapture)

        let aliyun = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "aliyun",
            speechEndpoint: "wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
            speechModel: "qwen3-asr-flash-realtime"
        )
        #expect(aliyun.supportsStandaloneCapture)

        let soniox = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "soniox",
            speechEndpoint: "wss://stt-rt.soniox.com/transcribe-websocket",
            speechModel: "stt-rt-v6"
        )
        #expect(soniox.supportsStandaloneCapture)

        let qwenHTTP = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "aliyun",
            speechEndpoint: "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
            speechModel: "qwen3-asr-flash"
        )
        #expect(qwenHTTP.supportsStandaloneCapture)
        #expect(KeyboardRealtimeStreamer(config: qwenHTTP, apiKey: "sk-test", onPartial: { _, _ in }) == nil)

        let minimax = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "minimax",
            speechEndpoint: "https://api.minimax.io/v1/speech_to_text",
            speechModel: "asr-1.0"
        )
        #expect(minimax.supportsStandaloneCapture)

        let moss = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "moss",
            speechEndpoint: "https://api.mosi.cn/v1/audio/transcriptions",
            speechModel: "moss-transcribe-diarize"
        )
        #expect(moss.supportsStandaloneCapture)
    }

    @Test func unavailableBackendStaysPureRouteAAndCallsTeardown() {
        let channel = DictationChannel(directory: scratchDirectory(), name: "test.ikb.off.\(UUID().uuidString)")
        let input = FakeInput()
        var opened: [URL] = []
        let backend = FakeInKeyboardBackend()
        backend.isAvailable = false

        let model = KeyboardModel(channel: channel, input: input, openApp: { opened.append($0) }, inKeyboardBackend: backend)
        #expect(model.status == .off)
        #expect(backend.teardownCount >= 1)

        model.press()
        #expect(backend.startCount == 0)
        #expect(opened == [DictationChannel.startURL])
    }

    @Test func availableBackendRecordsTranscriptionsWithoutOpeningHostApp() {
        let channel = DictationChannel(directory: scratchDirectory(), name: "test.ikb.on.\(UUID().uuidString)")
        let input = FakeInput()
        var opened: [URL] = []
        let backend = FakeInKeyboardBackend()
        backend.isAvailable = true

        let model = KeyboardModel(channel: channel, input: input, openApp: { opened.append($0) }, inKeyboardBackend: backend)
        model.appear()
        #expect(model.status == .ready)

        model.press()
        #expect(backend.startCount == 1)
        #expect(opened.isEmpty)
        backend.levelHandler?(0.45)
        #expect(model.status == .recording(0.45))

        model.release()
        model.finish()
        #expect(backend.finishCount == 1 && backend.lastFeature == .transcribe)
        #expect(model.status == .processing(translating: false))

        backend.completeHandler?(.success("Direct from keyboard."))
        #expect(input.typed == ["Direct from keyboard."])
        #expect(model.status == .ready && model.canUndo)
        #expect(opened.isEmpty)
    }

    @Test func syncAndAsyncCaptureFailuresAutomaticallyFallBackToRouteA() {
        // 1) Synchronous start refusal -> immediately opens Voxt (Route A).
        let ch1 = DictationChannel(directory: scratchDirectory(), name: "test.ikb.syncfail.\(UUID().uuidString)")
        var opened1: [URL] = []
        let b1 = FakeInKeyboardBackend()
        b1.isAvailable = true
        b1.startReturnValue = false
        let m1 = KeyboardModel(channel: ch1, input: FakeInput(), openApp: { opened1.append($0) }, inKeyboardBackend: b1)
        m1.appear()
        m1.press()
        #expect(b1.startCount == 1)
        #expect(opened1 == [DictationChannel.startURL])
        #expect(!m1.isRecording)

        // 2) Asynchronous WebKit failure after start -> cleans up and opens Voxt (Route A).
        let ch2 = DictationChannel(directory: scratchDirectory(), name: "test.ikb.asyncfail.\(UUID().uuidString)")
        var opened2: [URL] = []
        let b2 = FakeInKeyboardBackend()
        b2.isAvailable = true
        let m2 = KeyboardModel(channel: ch2, input: FakeInput(), openApp: { opened2.append($0) }, inKeyboardBackend: b2)
        m2.appear()
        m2.press()
        #expect(m2.isRecording)
        b2.failureHandler?("getUserMedia blocked")
        #expect(!m2.isRecording)
        #expect(m2.status == .off)
        #expect(opened2 == [DictationChannel.startURL])
    }

    @Test func keyboardDisappearCancelsInKeyboardCaptureCleanly() {
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.dismiss.\(UUID().uuidString)")
        let b = FakeInKeyboardBackend()
        b.isAvailable = true
        let m = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: b)
        m.appear()
        m.press()
        #expect(m.isRecording)
        m.disappear()
        #expect(b.cancelCount == 1)
        #expect(!m.isRecording)
    }

    @Test func keyboardDiagnosticsTrackErrorsAcrossProcessesAndHandOffToLiveRouteA() throws {
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.diag.\(UUID().uuidString)")
        try ch.setDiagnosticsEnabled(true)
        // Host IS alive in background (Route A ready).
        try ch.publish(DictationState(phase: .ready, aliveUntil: Date().addingTimeInterval(60)))

        let b = FakeInKeyboardBackend()
        b.isAvailable = true
        let m = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: b)
        m.appear()
        m.press()
        #expect(m.isRecording)

        // Simulate WebKit failure: must log kb.webkit.error AND immediately start Route A recording.
        b.failureHandler?("simulated webkit error")
        #expect(m.isRecording)
        #expect(ch.command()?.action == .start)

        let events = ch.keyboardDiagnostics()
        #expect(events.contains { $0.event == "kb.webkit.error" && $0.detail.contains("simulated webkit error") })
        #expect(events.contains { $0.event == "kb.webkit.fallback_route_a" && $0.detail == "host_alive" })

        // Disabling diagnostics clears keyboard diagnostic events.
        try ch.setDiagnosticsEnabled(false)
        #expect(ch.keyboardDiagnostics().isEmpty)
    }

    @Test func keyboardDismissDuringProcessingResumesAndDeliversOnReopen() {
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.resume.\(UUID().uuidString)")
        let docID = UUID()
        let input = FakeInput()
        input.id = docID
        let b = FakeInKeyboardBackend()
        b.isAvailable = true
        let m = KeyboardModel(channel: ch, input: input, openApp: { _ in }, inKeyboardBackend: b)
        m.appear()
        m.press()
        m.release() // listening
        m.release() // finish -> processing
        #expect(m.status == .processing(translating: false))

        // Dismissing keyboard while processing must NOT cancel in-flight ASR/LLM.
        m.disappear()
        #expect(b.cancelCount == 0)

        // Reopening while still processing resumes the processing indicator.
        m.appear()
        #expect(m.status == .processing(translating: false))

        // Dismiss again, complete while away, then reopen on same field -> auto-inserts!
        m.disappear()
        b.completeHandler?(.success("Recovered after dismiss."))
        #expect(input.typed.isEmpty)
        m.appear()
        #expect(input.typed == ["Recovered after dismiss."])
    }

    @Test func inKeyboardFailureRemainsVisibleAcrossRefreshPolls() {
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.stickyerr.\(UUID().uuidString)")
        let b = FakeInKeyboardBackend()
        b.isAvailable = true
        let m = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: b)
        m.appear()
        m.press()
        m.release()
        m.release()
        b.completeHandler?(.failure(NSError(domain: "test", code: -1005, userInfo: [NSLocalizedDescriptionKey: "Network lost"])))
        #expect(m.status == .failed("Network lost"))

        // Subsequent 1s refresh polls must NOT erase the failure message back to .ready.
        m.refresh()
        #expect(m.status == .failed("Network lost"))
    }

    @Test func keyboardDismissWhileRecordingPausesAndAutoResumesIntoSingleRecording() {
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.dismissresume.\(UUID().uuidString)")
        let docID = UUID()
        let input = FakeInput()
        input.id = docID
        let b1 = FakeInKeyboardBackend()
        b1.isAvailable = true
        let prefix = Data(repeating: 0x2A, count: 16_000)
        b1.capturedPCM = prefix

        let m1 = KeyboardModel(channel: ch, input: input, openApp: { _ in }, inKeyboardBackend: b1)
        m1.appear()
        m1.select(.translate)
        m1.press()
        m1.release() // listening
        #expect(m1.isRecording)
        #expect(m1.choice == .translate)

        // Dismissing keyboard while recording pauses cleanly and persists prefix PCM without calling finish().
        m1.disappear()
        #expect(b1.finishCount == 0)
        #expect(b1.cancelCount == 1)
        #expect(!m1.isRecording)

        // Brand new KeyboardModel & backend reopen -> automatically resumes & stitches prefix PCM into
        // ONE continuous recording with an explicit notice that mic pauses while dismissed.
        let b2 = FakeInKeyboardBackend()
        b2.isAvailable = true
        let m2 = KeyboardModel(channel: ch, input: input, openApp: { _ in }, inKeyboardBackend: b2)
        m2.appear()
        #expect(m2.isRecording)
        #expect(m2.stage == .listening)
        #expect(b2.startCount == 1)
        #expect(b2.prependedPCM == prefix)
        #expect(m2.choice == .translate)
        #expect(!m2.note.isEmpty)

        m2.finish()
        #expect(b2.finishCount == 1)
        b2.completeHandler?(.success("Translated across dismiss as one take."))
        #expect(input.typed == ["Translated across dismiss as one take."])
        #expect(m2.status == .ready)
    }

    @Test func keyboardDismissDuringProcessingSurvivesExtensionReload() {
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.reload.\(UUID().uuidString)")
        let docID = UUID()
        let input = FakeInput()
        input.id = docID
        let b1 = FakeInKeyboardBackend()
        b1.isAvailable = true
        let m1 = KeyboardModel(channel: ch, input: input, openApp: { _ in }, inKeyboardBackend: b1)
        m1.appear()
        m1.press()
        m1.release()
        m1.release() // processing
        m1.disappear()
        b1.completeHandler?(.success("Persisted across extension reload."))

        // Brand-new KeyboardModel on same field auto-inserts immediately from App Group.
        let b2 = FakeInKeyboardBackend()
        b2.isAvailable = true
        let m2 = KeyboardModel(channel: ch, input: input, openApp: { _ in }, inKeyboardBackend: b2)
        m2.appear()
        #expect(input.typed == ["Persisted across extension reload."])
    }

    @Test func emptyFieldAsyncInsertStillTriggersEditToDictionary() {
        final class AsyncEmptyFieldInput: TextInput {
            var isReadyForInput = true
            var documentIdentifier: UUID? = UUID()
            var documentContextBeforeInput: String? = nil
            var documentContextAfterInput: String? = nil
            var selectedText: String? = nil
            var typed: [String] = []
            func insertText(_ text: String) {
                // Simulate Slack/WeChat host that does NOT synchronously update read-back.
                typed.append(text)
            }
            func deleteBackward() {}
        }

        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.dict.\(UUID().uuidString)")
        let input = AsyncEmptyFieldInput()
        let b = FakeInKeyboardBackend()
        b.isAvailable = true
        let m = KeyboardModel(channel: ch, input: input, openApp: { _ in }, inKeyboardBackend: b)
        m.appear()
        m.press()
        m.release()
        m.release()
        b.completeHandler?(.success("我现在在用 Worx 语音输入"))
        #expect(input.typed == ["我现在在用 Worx 语音输入"])

        // Host asynchronously reflects text, then user fixes "Worx" -> "Voxt".
        input.documentContextBeforeInput = "我现在在用 Voxt 语音输入"
        m.fieldChanged()
        #expect(m.dictionarySuggestion?.term == "Voxt")
    }

    @Test func openMainAppShortcutOpensAppURL() {
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.openapp.\(UUID().uuidString)")
        var opened: [URL] = []
        let m = KeyboardModel(channel: ch, input: FakeInput(), openApp: { opened.append($0) })
        m.openMainApp()
        #expect(opened == [DictationChannel.appURL])
    }

    @Test func availabilityChangeCallbackRefreshesKeyboardImmediately() {
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.avail.\(UUID().uuidString)")
        let b = FakeInKeyboardBackend()
        b.isAvailable = false
        let m = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: b)
        m.appear()
        #expect(m.status == .off)

        b.isAvailable = true
        b.availabilityHandler?()
        #expect(m.status == .ready)
    }

    @Test func memoryWarningTearsDownOnlyIdleBackend() {
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.mem.\(UUID().uuidString)")
        let b = FakeInKeyboardBackend()
        b.isAvailable = true
        let m = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: b)
        m.appear()
        let beforeIdle = b.teardownCount
        m.handleMemoryWarning()
        #expect(b.teardownCount == beforeIdle + 1)

        // While actively capturing, memory warning must not tear down mid-recording.
        m.press()
        let duringRec = b.teardownCount
        m.handleMemoryWarning()
        #expect(b.teardownCount == duringRec)
    }

    @Test func experimentalMicConfigStampTracksChanges() throws {
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.stamp.\(UUID().uuidString)")
        #expect(ch.experimentalMicConfigStamp() == nil)

        try ch.setExperimentalMicConfig(ExperimentalKeyboardMicConfig(enabled: false, speechEngine: "remote", speechPreset: "openai"))
        let stamp1 = ch.experimentalMicConfigStamp()
        #expect(stamp1 != nil)

        try ch.setExperimentalMicConfig(ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "soniox",
            speechEndpoint: "wss://stt-rt.soniox.com/transcribe-websocket"
        ))
        let stamp2 = ch.experimentalMicConfigStamp()
        #expect(stamp2 != nil && stamp2 != stamp1)
    }

    @Test func activeInputDeviceTracksInKeyboardAndRouteAAndFormatsBadges() throws {
        // Formatting helper checks (AirPods, headphones, built-in iPhone mic).
        #expect(AudioInputDisplay.symbolName(for: "Alex's AirPods Pro") == "airpodspro")
        #expect(AudioInputDisplay.shortLabel(for: "Alex's AirPods Pro") == "AirPods Pro")
        #expect(AudioInputDisplay.symbolName(for: "iPhone Microphone") == "iphone")
        #expect(AudioInputDisplay.shortLabel(for: "iPhone Microphone") == "iPhone")
        #expect(AudioInputDisplay.symbolName(for: "Wired Headset") == "headphones")

        // In-keyboard backend reports mic device while recording and clears on finish.
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.mic.\(UUID().uuidString)")
        let b = FakeInKeyboardBackend()
        b.isAvailable = true
        let m = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: b)
        m.appear()
        #expect(m.activeInputDevice == nil)
        m.press()
        b.inputDeviceHandler?("AirPods Pro")
        #expect(m.activeInputDevice == "AirPods Pro")
        m.release()
        m.finish()
        #expect(m.activeInputDevice == nil)

        // Route A mirrors DictationState.inputDevice while recording.
        let ch2 = DictationChannel(directory: scratchDirectory(), name: "test.routea.mic.\(UUID().uuidString)")
        try ch2.publish(DictationState(
            phase: .recording,
            feature: .transcribe,
            level: 0.4,
            aliveUntil: Date().addingTimeInterval(15),
            inputDevice: "iPhone Microphone"
        ))
        let m2 = KeyboardModel(channel: ch2, input: FakeInput(), openApp: { _ in })
        m2.appear()
        #expect(m2.activeInputDevice == "iPhone Microphone")
    }

    @Test func highPassFilterAttenuatesRumblePreservesSpeechAndMatchesChunkedStreaming() {
        let sampleRate = 16_000.0
        let count = 3200 // 200 ms

        func makeSine(freq: Double, amplitude: Double = 16_000) -> Data {
            var data = Data(count: count * 2)
            data.withUnsafeMutableBytes { raw in
                let dst = raw.bindMemory(to: Int16.self)
                for i in 0..<count {
                    let s = sin(2.0 * Double.pi * freq * Double(i) / sampleRate) * amplitude
                    dst[i] = Int16(max(-32768.0, min(32767.0, s.rounded()))).littleEndian
                }
            }
            return data
        }

        func rms(_ data: Data, skipInitial: Int = 320) -> Double {
            let total = data.count / 2
            guard total > skipInitial else { return 0 }
            var sq = 0.0
            data.withUnsafeBytes { raw in
                let src = raw.bindMemory(to: Int16.self)
                for i in skipInitial..<total {
                    let v = Double(Int16(littleEndian: src[i]))
                    sq += v * v
                }
            }
            return sqrt(sq / Double(total - skipInitial))
        }

        // 30 Hz vehicle rumble must be strongly attenuated (> 8 dB cut).
        let rumble = makeSine(freq: 30)
        let filteredRumble = PCM16HighPassFilter.filter(rumble)
        let rumbleRatio = rms(filteredRumble) / rms(rumble)
        #expect(rumbleRatio < 0.36, "Expected 30 Hz rumble ratio < 0.36, got \(rumbleRatio)")

        // 1000 Hz & 2500 Hz speech tones must preserve > 95% amplitude.
        let speech1k = makeSine(freq: 1000)
        let speech1kRatio = rms(PCM16HighPassFilter.filter(speech1k)) / rms(speech1k)
        #expect(speech1kRatio > 0.96, "Expected 1 kHz speech ratio > 0.96, got \(speech1kRatio)")

        let speech2500 = makeSine(freq: 2500)
        let speech2500Ratio = rms(PCM16HighPassFilter.filter(speech2500)) / rms(speech2500)
        #expect(speech2500Ratio > 0.98, "Expected 2.5 kHz speech ratio > 0.98, got \(speech2500Ratio)")

        // Stateful chunked filtering (streaming) must be bit-identical to single-pass filtering.
        let singlePass = PCM16HighPassFilter.filter(speech1k)
        var streaming = PCM16HighPassFilter()
        var chunked = Data()
        let chunkBytes = 640 // 20 ms chunks
        var offset = 0
        while offset < speech1k.count {
            let end = min(offset + chunkBytes, speech1k.count)
            chunked.append(streaming.process(speech1k.subdata(in: offset..<end)))
            offset = end
        }
        #expect(chunked == singlePass)

        // Empty data edge case must never crash.
        #expect(PCM16HighPassFilter.filter(Data()).isEmpty)
    }

    @Test func connectingHintOnlyAppearsOnSlowColdStartAndDismissClosesIdleContext() async throws {
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.connect.\(UUID().uuidString)")
        let b = FakeInKeyboardBackend()
        b.isAvailable = true
        let m = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: b)
        m.connectingHintDelay = .milliseconds(30)
        m.appear()

        // Slow cold start (> 30 ms): connecting hint appears, then clears immediately on started.
        m.press()
        #expect(!m.isConnectingMic)
        await waitUntil(seconds: 10) { m.isConnectingMic }
        #expect(m.isConnectingMic)
        b.startedHandler?()
        #expect(!m.isConnectingMic)

        m.release()
        m.cancel()

        // Idle keyboard disappear must still notify backend so AudioContext closes cleanly.
        let dismissBefore = b.dismissCount
        m.disappear()
        #expect(b.dismissCount == dismissBefore + 1)
    }

    @Test func liveNoiseMonitorDetectsSubwayRoarAtOneSecondAndIgnoresModulatedSpeech() {
        func makePCM(seconds: Double, frameDB: (Int) -> Double) -> Data {
            let frames = Int((seconds * 50.0).rounded())
            var data = Data(capacity: frames * 320 * 2)
            for f in 0..<frames {
                let amp = pow(10.0, frameDB(f) / 20.0) * 32767.0
                for s in 0..<320 {
                    // 400 Hz tone at exact target RMS (peak = rms * sqrt(2))
                    let sample = sin(2.0 * .pi * 400.0 * Double(s) / 16_000.0) * amp * 1.41421356
                    let clamped = Int16(max(-32767.0, min(32767.0, sample)))
                    var le = clamped.littleEndian
                    withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
                }
            }
            return data
        }

        // 1) Continuous loud modulated speech (zero pauses, 120ms syllables, -16 dB vowels / -30 dB consonants): 0 FP.
        var speechMon = LiveNoiseMonitor()
        let loudSpeech = makePCM(seconds: 2.0) { f in (f % 6 < 4) ? -16.0 : -30.0 }
        var speechTriggered = false
        for offset in stride(from: 0, to: loudSpeech.count, by: 2560) {
            let chunk = loudSpeech.subdata(in: offset..<min(offset + 2560, loudSpeech.count))
            if speechMon.ingest(pcm16: chunk) { speechTriggered = true }
        }
        #expect(!speechTriggered && !speechMon.isNoisy)

        // 2) Mild subway background (-35.5 dBFS, like diag-005845 where Build 83 ASR succeeded): 0 FP.
        var mildMon = LiveNoiseMonitor()
        let mildNoise = makePCM(seconds: 2.0) { f in -35.5 + (f % 2 == 0 ? 0.8 : -0.8) }
        #expect(!mildMon.ingest(pcm16: mildNoise) && !mildMon.isNoisy)

        // 3) Severe stationary subway roar (-26.5 ± 0.9 dBFS, like diag-011839): triggers at ~1.0s (80ms chunks).
        var roarMon = LiveNoiseMonitor()
        let roar = makePCM(seconds: 1.6) { f in -26.5 + (f % 2 == 0 ? 0.9 : -0.9) }
        var triggerAtChunk: Int?
        for (idx, offset) in stride(from: 0, to: roar.count, by: 2560).enumerated() {
            let chunk = roar.subdata(in: offset..<min(offset + 2560, roar.count))
            if roarMon.ingest(pcm16: chunk) && triggerAtChunk == nil {
                triggerAtChunk = idx + 1
            }
        }
        #expect(roarMon.isNoisy)
        // 50 x 20ms frames = 1.00s -> lands in 13th 80ms chunk (1.04s)
        #expect(triggerAtChunk == 13)
    }

    @Test func noisyEnvironmentAutoEscalatesToRouteAWithoutUserChoice() throws {
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.autonoise.\(UUID().uuidString)")
        var opened: [URL] = []
        let b = FakeInKeyboardBackend()
        b.isAvailable = true
        let m = KeyboardModel(channel: ch, input: FakeInput(), openApp: { opened.append($0) }, inKeyboardBackend: b)
        m.appear()

        // 1) If live transcript is already flowing, noisy acoustic alert is suppressed (never interrupt working ASR).
        m.press()
        m.release()
        b.partialHandler?("你好")
        b.noisyEnvironmentHandler?()
        #expect(opened.isEmpty)
        #expect(b.cancelCount == 0)
        #expect(m.isRecording)
        m.cancel()

        // 2) Host alive + severe roar with no transcript -> silent auto-handoff to Route A (ZERO app switch, ZERO prompt).
        try ch.publish(DictationState(phase: .ready, aliveUntil: Date().addingTimeInterval(60)))
        m.press()
        m.release()
        let cancelsBefore = b.cancelCount
        let dismissBefore = b.dismissCount
        b.noisyEnvironmentHandler?()
        #expect(b.cancelCount == cancelsBefore + 1)
        #expect(b.dismissCount == dismissBefore + 1)
        #expect(opened.isEmpty)
        #expect(ch.command()?.action == .start)
        #expect(m.isRecording)
        m.cancel()

        // 3) Host offline + severe roar with no transcript -> NEVER hijacks screen to jump out of host app;
        //    instead shows an early nudge while recording, which auto-clears if speech starts transcribing.
        try ch.publish(DictationState(phase: .off, aliveUntil: Date().addingTimeInterval(-10)))
        m.press()
        m.release()
        b.noisyEnvironmentHandler?()
        #expect(opened.isEmpty)
        #expect(m.isRecording)
        #expect(m.noisyEnvironmentNudge)
        // If live transcript arrives after the nudge, the nudge clears automatically.
        b.partialHandler?("听得清")
        #expect(!m.noisyEnvironmentNudge)
        m.cancel()

        // 4) Host offline + user taps the nudge -> stops doomed stream, saves preferHostMic intent, and opens Voxt.
        m.press()
        m.release()
        b.noisyEnvironmentHandler?()
        #expect(m.noisyEnvironmentNudge)
        #expect(opened.isEmpty)
        m.acceptNoisyNudge()
        #expect(!m.noisyEnvironmentNudge)
        #expect(opened == [DictationChannel.startURL])
        let pending = ch.consumePendingAutoRecord(now: Date())
        #expect(pending?.preferHostMic == true)

        // 5) After returning to a freshly reloaded keyboard while host is alive, auto-start uses Route A
        //    and keeps using Route A for subsequent taps until host expires, then returns to in-keyboard.
        ch.setPendingAutoRecord(PendingAutoRecord(feature: .transcribe, preferHostMic: true))
        try ch.publish(DictationState(phase: .ready, aliveUntil: Date().addingTimeInterval(60)))
        let b2 = FakeInKeyboardBackend()
        b2.isAvailable = true
        let m2 = KeyboardModel(channel: ch, input: FakeInput(), openApp: { opened.append($0) }, inKeyboardBackend: b2)
        m2.appear()
        #expect(b2.startCount == 0)
        #expect(ch.command()?.action == .start)
        m2.cancel()

        // Next tap while host alive still uses Route A without asking the user.
        m2.press()
        #expect(b2.startCount == 0)
        #expect(ch.command()?.action == .start)
        m2.cancel()

        // Once host expires, automatically returns to instant in-keyboard capture.
        try ch.publish(DictationState(phase: .off, aliveUntil: Date().addingTimeInterval(-10)))
        m2.press()
        #expect(b2.startCount == 1)
    }

    @Test func orbGestureDistinguishesShortTapFromHoldToTalk() throws {
        let ch = DictationChannel(directory: scratchDirectory(), name: "test.ikb.hold.\(UUID().uuidString)")
        let b = FakeInKeyboardBackend()
        b.isAvailable = true
        let m = KeyboardModel(channel: ch, input: FakeInput(), openApp: { _ in }, inKeyboardBackend: b)
        m.appear()

        let t0 = Date(timeIntervalSince1970: 1_700_000_000)

        // 1) Short tap (< 0.55s): releasing stays in .listening (tap-to-start, tap-again-to-stop).
        m.press(at: t0)
        #expect(m.stage == .choosing)
        m.release(at: t0.addingTimeInterval(0.18))
        #expect(m.stage == .listening)
        #expect(b.finishCount == 0)
        // Boundary: 549ms is still tap, second tap finishes.
        m.press(at: t0.addingTimeInterval(1.0))
        m.release(at: t0.addingTimeInterval(1.1))
        #expect(b.finishCount == 1)
        b.completeHandler?(.success("short tap"))

        // 2) Long hold (>= 0.55s): WeChat-style hold-to-talk — releasing finishes immediately!
        m.press(at: t0.addingTimeInterval(5.0))
        #expect(m.stage == .choosing)
        m.release(at: t0.addingTimeInterval(5.65))
        #expect(!m.isRecording)
        #expect(b.finishCount == 2)
        b.completeHandler?(.success("hold to talk"))

        // 3) Exact boundary (0.549s -> tap, 0.550s -> hold) on Route A as well.
        b.isAvailable = false
        try ch.publish(DictationState(phase: .ready, aliveUntil: Date().addingTimeInterval(60)))
        m.press(at: t0.addingTimeInterval(10.0))
        m.release(at: t0.addingTimeInterval(10.549))
        #expect(m.stage == .listening)
        m.cancel()

        m.press(at: t0.addingTimeInterval(12.0))
        m.release(at: t0.addingTimeInterval(12.550))
        #expect(!m.isRecording)
        #expect(ch.command()?.action == .stop)
    }

    @Test func realtimeStreamerNeverDeadlocksMainThreadAcrossAllFourProviders() async throws {
        // Runtime anti-freeze regression test covering all 4 streaming protocols
        // (OpenAI Realtime, Soniox Realtime, Aliyun Qwen Realtime, Aliyun Fun-ASR Inference).
        // Build 68-75 froze Thread 0 because Soniox's start() acquired NSLock twice via
        // sendInitialHandshake() -> enqueueFrame(); running every provider's real start(),
        // append(), completedText, latestText, cancel(), and finish() on @MainActor against
        // a closed loopback URL guarantees any re-entrant lock bug immediately fails CI.
        let loopback = URL(string: "ws://127.0.0.1:1/ws")!
        let cases: [(name: String, expected: KeyboardRealtimeStreamer.ProtocolMode, config: ExperimentalKeyboardMicConfig)] = [
            (
                "openaiRealtime",
                .openaiRealtime,
                ExperimentalKeyboardMicConfig(
                    enabled: true,
                    speechEngine: "remote",
                    speechPreset: "openai",
                    speechEndpoint: "https://api.openai.com/v1/audio/transcriptions",
                    speechModel: "gpt-4o-mini-transcribe",
                    liveStreamingEnabled: true
                )
            ),
            (
                "sonioxRealtime",
                .sonioxRealtime,
                ExperimentalKeyboardMicConfig(
                    enabled: true,
                    speechEngine: "remote",
                    speechPreset: "soniox",
                    speechEndpoint: "wss://stt-rt.soniox.com/transcribe-websocket",
                    speechModel: "stt-rt-v6",
                    dictionaryTerms: ["Voxt", "Soniox"],
                    liveStreamingEnabled: true
                )
            ),
            (
                "aliyunRealtime",
                .aliyunRealtime,
                ExperimentalKeyboardMicConfig(
                    enabled: true,
                    speechEngine: "remote",
                    speechPreset: "aliyun",
                    speechEndpoint: "wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
                    speechModel: "qwen3-asr-flash-realtime",
                    liveStreamingEnabled: true
                )
            ),
            (
                "aliyunInference",
                .aliyunInference,
                ExperimentalKeyboardMicConfig(
                    enabled: true,
                    speechEngine: "remote",
                    speechPreset: "aliyun",
                    speechEndpoint: "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
                    speechModel: "fun-asr-realtime",
                    liveStreamingEnabled: true
                )
            ),
        ]

        let chunk = Data(repeating: 0x05, count: 2560) // 80 ms @ 16 kHz PCM16
        let clock = ContinuousClock()

        for tc in cases {
            // Pass 1: start -> append -> read -> cancel strictly on @MainActor within < 200 ms.
            let s1 = try #require(
                KeyboardRealtimeStreamer(
                    config: tc.config,
                    apiKey: "test-key",
                    overrideURL: loopback,
                    onPartial: { _, _ in }
                ),
                "\(tc.name) failed to initialize"
            )
            #expect(s1.protocolMode == tc.expected)
            let elapsed = clock.measure {
                s1.start()
                s1.append(pcm16: chunk)
                _ = s1.completedText
                _ = s1.latestText
                s1.cancel()
            }
            #expect(elapsed < .milliseconds(200), "\(tc.name) main-thread lifecycle took \(elapsed)")

            // Pass 2: concurrent background append + main-thread finish() must resolve cleanly without deadlock.
            let s2 = try #require(
                KeyboardRealtimeStreamer(
                    config: tc.config,
                    apiKey: "test-key",
                    overrideURL: loopback,
                    onPartial: { _, _ in }
                )
            )
            s2.start()
            let stressTask = Task.detached {
                for _ in 0..<10 {
                    s2.append(pcm16: chunk)
                    _ = s2.completedText
                }
            }
            await stressTask.value
            let outcome = await s2.finish(trailingPCM: chunk)
            #expect(outcome.text == nil)
        }
    }

    @Test func experimentalMicConfigResolvesMultilingualSonioxLanguageHints() throws {
        // Multilingual user: mainLanguage="zh", otherLanguages=["yue", "en", "ja"], speechLanguage=nil.
        // Cantonese ("yue") maps to "zh" and deduplicates cleanly so Soniox receives ["zh", "en", "ja"].
        let cfg = ExperimentalKeyboardMicConfig(
            enabled: true,
            speechEngine: "remote",
            speechPreset: "soniox",
            speechLanguage: nil,
            mainLanguage: "zh-Hans",
            otherLanguages: ["yue", "en-US", "ja", "zh"]
        )
        #expect(cfg.resolvedLanguageHints == ["zh", "en", "ja"])

        // Round-trips through JSON without losing otherLanguages, and legacy JSON without
        // otherLanguages decodes cleanly with [].
        let encoded = try JSONEncoder().encode(cfg)
        let decoded = try JSONDecoder().decode(ExperimentalKeyboardMicConfig.self, from: encoded)
        #expect(decoded.otherLanguages == ["yue", "en-US", "ja", "zh"])
        #expect(decoded.resolvedLanguageHints == ["zh", "en", "ja"])

        let legacyJSON = #"{"enabled":true,"speechEngine":"remote","speechPreset":"soniox","mainLanguage":"zh"}"#
        let legacy = try JSONDecoder().decode(ExperimentalKeyboardMicConfig.self, from: Data(legacyJSON.utf8))
        #expect(legacy.otherLanguages.isEmpty)
        #expect(legacy.resolvedLanguageHints == ["zh"])
    }

    @Test func inKeyboardFailurePersistsRetryableTakeAcrossReloadAndRetriesInKeyboard() {
        let channel = DictationChannel(directory: scratchDirectory(), name: "test.ikb.retry.\(UUID().uuidString)")
        let input = FakeInput()
        let pcm = Data(repeating: 0x12, count: 24_000)

        let backend1 = FakeInKeyboardBackend()
        backend1.isAvailable = true
        backend1.capturedPCM = pcm

        let m1 = KeyboardModel(channel: channel, input: input, openApp: { _ in }, inKeyboardBackend: backend1)
        m1.appear()
        m1.press()
        m1.release()
        m1.finish()
        backend1.completeHandler?(.failure(NSError(domain: "test", code: 504, userInfo: [NSLocalizedDescriptionKey: "MOSS timeout"])))

        #expect(m1.status == .failed("MOSS timeout"))
        #expect(m1.saved != nil)
        let persisted = channel.peekRetryableInKeyboardTake()
        #expect(persisted != nil)
        #expect(persisted?.pcm16 == pcm)
        #expect(persisted?.take.errorMessage == "MOSS timeout")

        // Simulate extension kill & reload: Retry button stays visible via persisted take!
        let backend2 = FakeInKeyboardBackend()
        backend2.isAvailable = true
        let m2 = KeyboardModel(channel: channel, input: input, openApp: { _ in }, inKeyboardBackend: backend2)
        m2.appear()
        #expect(m2.saved != nil)
        #expect(m2.status == .failed("MOSS timeout"))

        // Tapping Retry re-runs in-keyboard transcribeInterruptedPCM (NOT Route A .retry command).
        m2.retry()
        #expect(backend2.transcribeInterruptedCount == 1)
        #expect(backend2.lastInterruptedPCM == pcm)
        #expect(channel.command() == nil)
        #expect(m2.status == .processing(translating: false))

        // On retry success, text is delivered and persisted retryable take is cleared.
        backend2.completeHandler?(.success("Recovered from MOSS retry."))
        #expect(input.typed == ["Recovered from MOSS retry."])
        #expect(m2.saved == nil)
        #expect(m2.status == .ready)
        #expect(channel.peekRetryableInKeyboardTake() == nil)

        // Pressing mic after another failure starts a fresh recording without blocking and clears retryable take.
        backend2.capturedPCM = pcm
        m2.press()
        #expect(backend2.startCount == 1)
        m2.release()
        m2.finish()
        backend2.completeHandler?(.failure(NSError(domain: "test", code: 500, userInfo: [NSLocalizedDescriptionKey: "Temporary error"])))
        #expect(m2.saved != nil)
        #expect(channel.peekRetryableInKeyboardTake() != nil)

        m2.press()
        #expect(m2.isRecording)
        #expect(m2.saved == nil)
        #expect(channel.peekRetryableInKeyboardTake() == nil)
    }

    @Test func processingStageStreamsPartialDeltasAndTransitionsToPolishingOnRawSpeech() {
        let channel = DictationChannel(directory: scratchDirectory(), name: "test.ikb.stream.\(UUID().uuidString)")
        let input = FakeInput()
        let backend = FakeInKeyboardBackend()
        backend.isAvailable = true
        let model = KeyboardModel(channel: channel, input: input, openApp: { _ in }, inKeyboardBackend: backend)
        model.appear()
        model.press()
        model.release()
        model.finish()
        #expect(model.status == .processing(translating: false))

        // While ASR is streaming SSE deltas, liveTranscript updates and rawSpeech stays empty.
        backend.partialHandler?("现在应该可以了")
        #expect(model.liveTranscript == "现在应该可以了")
        #expect(model.rawSpeech.isEmpty)
        #expect(!model.canUseRawNow)

        // When ASR finishes and LLM cleanup starts, rawSpeech populates.
        backend.rawSpeechHandler?("现在应该可以了，我来试一试。")
        #expect(model.rawSpeech == "现在应该可以了，我来试一试。")
        #expect(model.canUseRawNow)

        // On completion both clear cleanly.
        backend.completeHandler?(.success("现在应该可以了，我来试一试。"))
        #expect(model.liveTranscript.isEmpty)
        #expect(model.rawSpeech.isEmpty)
        #expect(model.status == .ready)
    }
}
