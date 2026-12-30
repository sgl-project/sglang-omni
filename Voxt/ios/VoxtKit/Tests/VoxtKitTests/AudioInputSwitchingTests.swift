import AVFoundation
import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

private final class SwitchMockSessionDriver: AudioSessionDriver, @unchecked Sendable {
    private let lock = NSLock()
    var recordPermissionGranted: Bool = true
    var inputs: [AudioInputOption]
    var activeInputNameValue: String?
    var configureHistory: [(mixWithOthers: Bool, preferredInputUID: String?)] = []
    var setPreferredHistory: [String?] = []
    var currentPreferredUID: String?
    private var routeChangeHandler: (@Sendable () -> Void)?

    init(inputs: [AudioInputOption], activeInputName: String?) {
        self.inputs = inputs
        self.activeInputNameValue = activeInputName
    }

    func configure(mixWithOthers: Bool) throws {
        try configure(mixWithOthers: mixWithOthers, preferredInputUID: currentPreferredUID)
    }

    func configure(mixWithOthers: Bool, preferredInputUID: String?) throws {
        lock.withLock {
            configureHistory.append((mixWithOthers, preferredInputUID))
        }
    }

    func setActive(_ active: Bool) throws {}

    func availableAudioInputs() -> [AudioInputOption] {
        lock.withLock { inputs }
    }

    func currentAudioInputName() -> String? {
        lock.withLock { activeInputNameValue }
    }

    func setPreferredAudioInput(uid: String?) throws {
        try lock.withLock {
            setPreferredHistory.append(uid)
            guard let uid else {
                currentPreferredUID = nil
                activeInputNameValue = inputs.first(where: { $0.isBuiltIn })?.name ?? inputs.first?.name
                return
            }
            guard let matched = inputs.first(where: { $0.id == uid || (uid == "__builtin__" && $0.isBuiltIn) }) else {
                throw RecorderError.inputUnavailable(uid)
            }
            currentPreferredUID = matched.id
            activeInputNameValue = matched.name
        }
    }

    func observe(
        onInterruption: @escaping @Sendable (_ began: Bool, _ shouldResume: Bool) -> Void,
        onMediaReset: @escaping @Sendable () -> Void
    ) -> [NSObjectProtocol] {
        []
    }

    func observeRouteChange(_ handler: @escaping @Sendable () -> Void) -> NSObjectProtocol? {
        lock.withLock { routeChangeHandler = handler }
        return nil
    }

    func removeObservers(_ observers: [NSObjectProtocol]) {
        lock.withLock { routeChangeHandler = nil }
    }

    func fireRouteChange() {
        let cb = lock.withLock { routeChangeHandler }
        cb?()
    }
}

private final class SwitchMockEngineDriver: AudioEngineDriver, @unchecked Sendable {
    private let lock = NSLock()
    private var _running = false
    private var _vpio = "off"
    private var _activePortType: String?
    private var session: SwitchMockSessionDriver
    var startTapCount = 0
    var lastProfile: AudioCaptureProfile?

    init(session: SwitchMockSessionDriver) {
        self.session = session
    }

    var isRunning: Bool { lock.withLock { _running } }
    var voiceProcessingStatus: String { lock.withLock { _vpio } }
    var activeInputPortType: String? { lock.withLock { _activePortType } }

    func startTap(onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws {
        try startTap(profile: .closeFieldDictation, onBuffer: onBuffer)
    }

    func startTap(profile: AudioCaptureProfile, onBuffer: @escaping @Sendable (AVAudioPCMBuffer) -> Void) throws {
        lock.withLock {
            startTapCount += 1
            lastProfile = profile
            _running = true
            let currentName = session.currentAudioInputName()
            let portType = session.inputs.first(where: { $0.name == currentName })?.portType ?? "MicrophoneBuiltIn"
            _activePortType = portType
            let wantVP = MicRecorder.shouldEnableVoiceProcessing(
                portType: portType,
                isBluetoothHighQualityRecordingEnabled: false,
                profile: profile
            )
            _vpio = wantVP ? "enabled" : "off(\(portType))"
        }
    }

    func stopAndReset() {
        lock.withLock { _running = false }
    }

    func rebuild() {
        lock.withLock { _running = false }
    }

    func observeConfigurationChange(_ handler: @escaping @Sendable () -> Void) -> NSObjectProtocol {
        NotificationCenter.default.addObserver(forName: .init("voxt.test.noop.cfg"), object: nil, queue: nil) { _ in }
    }

    func removeObserver(_ observer: NSObjectProtocol) {
        NotificationCenter.default.removeObserver(observer)
    }
}

private final class SwitchMockBackend: InKeyboardVoiceBackend {
    var isAvailable: Bool = true
    var inputs: [AudioInputOption] = []
    var switchResult: Result<String?, Error> = .success("AirPods Pro")
    var switchedTo: [AudioInputOption?] = []
    private var partialHandler: (@MainActor (String) -> Void)?
    private var deviceHandler: (@MainActor (String?) -> Void)?
    private var availableInputsHandler: (@MainActor ([AudioInputOption]) -> Void)?

    func availableAudioInputs() -> [AudioInputOption] { inputs }

    func setAvailableInputsHandler(_ handler: (@MainActor ([AudioInputOption]) -> Void)?) {
        availableInputsHandler = handler
    }

    func setPartialHandler(_ handler: (@MainActor (String) -> Void)?) {
        partialHandler = handler
    }

    func setInputDeviceHandler(_ handler: (@MainActor (String?) -> Void)?) {
        deviceHandler = handler
    }

    func start(
        onLevel: @escaping @MainActor (Float) -> Void,
        onFailure: @escaping @MainActor (String) -> Void
    ) -> Bool {
        deviceHandler?("iPhone Microphone")
        onLevel(0.4)
        return true
    }

    func finish(
        feature: DictationFeature,
        onComplete: @escaping @MainActor (Result<String, Error>) -> Void
    ) {
        onComplete(.success("done"))
    }

    func transcribeInterruptedPCM(
        _ pcm16: Data,
        feature: DictationFeature,
        liveTranscript: String,
        onComplete: @escaping @MainActor (Result<String, Error>) -> Void
    ) -> Bool { false }

    func cancel() {}
    func teardown() {}
    func onKeyboardDismiss() {}
    func snapshotCapturedPCM() -> Data { Data() }
    func prependPrefixPCM(_ pcm: Data) {}
    func prependPrefixTranscript(_ text: String) {}

    func emitPartial(_ text: String) {
        partialHandler?(text)
    }

    func switchAudioInput(
        to option: AudioInputOption?,
        completion: @escaping @MainActor (Result<String?, Error>) -> Void
    ) {
        switchedTo.append(option)
        if case .success(let label) = switchResult {
            deviceHandler?(label)
        }
        completion(switchResult)
    }
}

@MainActor
private final class SwitchMockTextInput: TextInput {
    var isReadyForInput: Bool = true
    var documentIdentifier: UUID? = UUID()
    var documentContextBeforeInput: String? = ""
    var documentContextAfterInput: String?
    var selectedText: String?
    func insertText(_ text: String) { documentContextBeforeInput = (documentContextBeforeInput ?? "") + text }
    func deleteBackward() {}
}

@Suite struct AudioInputSwitchingTests {
    private static let builtIn = AudioInputOption(
        id: "built-in-uid",
        name: "iPhone Microphone",
        portType: "MicrophoneBuiltIn",
        isBuiltIn: true
    )
    private static let airPods = AudioInputOption(
        id: "bt-airpods",
        name: "Alex's AirPods Pro",
        portType: "BluetoothHFP",
        isBuiltIn: false
    )

    @Test func bridgeModelsDecodeBackwardsCompatiblyAndRoundTripPreference() throws {
        // Legacy DictationState JSON without availableInputs / preferredInputID
        let legacyJSON = """
        {"phase":"ready","feature":"transcribe","level":0,"result":"","resultID":0,"message":"","command":0,"aliveUntil":0}
        """.data(using: .utf8)!
        let decoded = try JSONDecoder().decode(DictationState.self, from: legacyJSON)
        #expect(decoded.availableInputs.isEmpty)
        #expect(decoded.preferredInputID == nil)

        // New selectInput command encodes/decodes cleanly
        let cmd = DictationCommand(id: 7, action: .selectInput, inputID: "bt-airpods")
        let cmdDecoded = try JSONDecoder().decode(DictationCommand.self, from: JSONEncoder().encode(cmd))
        #expect(cmdDecoded.action == .selectInput)
        #expect(cmdDecoded.inputID == "bt-airpods")

        // App Group preference round-trip + nil clear
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-mic-pref-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let channel = DictationChannel(directory: tmp, name: "voxt.test.micpref.\(UUID().uuidString)")
        #expect(channel.preferredAudioInput() == nil)
        let pref = PreferredAudioInput(uid: "bt-airpods", name: "Alex's AirPods Pro", isBuiltIn: false)
        try channel.setPreferredAudioInput(pref)
        #expect(channel.preferredAudioInput() == pref)
        try channel.setPreferredAudioInput(nil)
        #expect(channel.preferredAudioInput() == nil)
    }

    @Test func micRecorderHotSwapsMidRecordingPreservesSamplesAndAdaptsVPIO() async throws {
        let session = SwitchMockSessionDriver(inputs: [Self.builtIn, Self.airPods], activeInputName: Self.builtIn.name)
        let engine = SwitchMockEngineDriver(session: session)
        let recorder = MicRecorder(session: session, engine: engine, clock: { 1.0 }, activationRetryDelays: [])

        try await recorder.start(profile: .closeFieldDictation, onLevel: { _ in }, onInterrupted: {})
        #expect(recorder.isVoiceProcessingActive == true)
        #expect(recorder.activeInputPortType == "MicrophoneBuiltIn")

        // Append samples before hot-swap
        recorder.appendForTesting([0.1, 0.2, 0.3])

        // Hot-swap mid-recording to Bluetooth AirPods Pro
        let switchedName = try await recorder.switchInput(to: Self.airPods.id)
        #expect(switchedName == Self.airPods.name)
        #expect(recorder.preferredInputUID == Self.airPods.id)
        #expect(recorder.isVoiceProcessingActive == false)
        #expect(recorder.activeInputPortType == "BluetoothHFP")
        #expect(session.setPreferredHistory.contains(Self.airPods.id))

        // Append samples after hot-swap
        recorder.appendForTesting([0.4, 0.5])

        // Missing device throws inputUnavailable and leaves active recording alive
        do {
            _ = try await recorder.switchInput(to: "disconnected-uid")
            Issue.record("Expected inputUnavailable error for missing UID")
        } catch let error as RecorderError {
            #expect(error == .inputUnavailable("disconnected-uid"))
        }
        #expect(recorder.preferredInputUID == Self.airPods.id)
        #expect(engine.isRunning == true)

        // Hot-swap back to built-in mic re-enables VoiceProcessingIO
        let backName = try await recorder.switchInput(to: Self.builtIn.id)
        #expect(backName == Self.builtIn.name)
        #expect(recorder.isVoiceProcessingActive == true)
        #expect(recorder.activeInputPortType == "MicrophoneBuiltIn")

        let recorded = recorder.stop()
        #expect(recorded.samples.count == 5)
        #expect(recorded.samples.first == 0.1)
        #expect(recorded.samples.last == 0.5)
    }

    @Test func explicitExternalPreferredInputBypassesA2DPGuardWhileAutoPreservesIt() {
        // Automatic (nil) preserves existing 6d1e9aa59 A2DP guard
        #expect(MicRecorder.shouldPreferBuiltInOverHFP(
            isOtherAudioPlaying: true,
            outputPortTypes: ["BluetoothA2DPOutput"],
            inputPortTypes: ["MicrophoneBuiltIn"],
            preferredInputUID: nil
        ) == true)
        // Explicit user-chosen Bluetooth input overrides A2DP guard
        #expect(MicRecorder.shouldPreferBuiltInOverHFP(
            isOtherAudioPlaying: true,
            outputPortTypes: ["BluetoothA2DPOutput"],
            inputPortTypes: ["MicrophoneBuiltIn"],
            preferredInputUID: "bt-airpods"
        ) == false)
    }

    @Test @MainActor func keyboardModelSwitchesMicMidRecordingWithoutDroppingStream() async throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-kb-mic-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let channel = DictationChannel(directory: tmp, name: "voxt.test.kbmic.\(UUID().uuidString)")
        let backend = SwitchMockBackend()
        backend.inputs = [Self.builtIn, Self.airPods]
        let model = KeyboardModel(
            channel: channel,
            input: SwitchMockTextInput(),
            openApp: { _ in },
            inKeyboardBackend: backend
        )
        model.appear()
        #expect(model.availableInputs == [Self.builtIn, Self.airPods])

        model.press()
        model.release()
        backend.emitPartial("hello world")
        #expect(model.stage == .listening)
        #expect(model.liveTranscript == "hello world")

        // Successful mid-recording Route B hot-swap
        model.selectAudioInput(Self.airPods)
        #expect(model.stage == .listening)
        #expect(model.liveTranscript == "hello world")
        #expect(model.preferredInputID == Self.airPods.id)
        #expect(model.activeInputDevice == "AirPods Pro")
        #expect(channel.preferredAudioInput()?.uid == Self.airPods.id)

        // Failed mid-recording switch keeps recording alive
        backend.switchResult = .failure(RecorderError.inputUnavailable("gone"))
        model.selectAudioInput(Self.builtIn)
        #expect(model.stage == .listening)
        #expect(model.liveTranscript == "hello world")
    }

    @Test @MainActor func streamerResetAudioFrontEndClearsSoftAGCState() {
        var agc = StreamingSoftAGC(sampleRate: 16_000)
        // Drive AGC with quiet speech samples so gain adapts non-zero
        let quietSamples = [Int16](repeating: 400, count: 16_000)
        let pcm = quietSamples.withUnsafeBufferPointer { Data(buffer: $0) }
        _ = agc.processWithLevel(pcm)
        agc.reset()
        #expect(agc.meanAppliedGainDB == 0)
        #expect(agc.lastAppliedGainDB == 0)

        let streamer = KeyboardRealtimeStreamer(
            config: ExperimentalKeyboardMicConfig(),
            apiKey: "test-key",
            onPartial: { _, _ in }
        )
        streamer?.resetAudioFrontEnd()
    }
}
