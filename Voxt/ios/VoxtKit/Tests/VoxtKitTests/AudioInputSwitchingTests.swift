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
    private var liveOnBuffer: (@Sendable (AVAudioPCMBuffer) -> Void)?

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
            liveOnBuffer = onBuffer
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

    func emitBuffer(_ buffer: AVAudioPCMBuffer) {
        let cb = lock.withLock { liveOnBuffer }
        cb?(buffer)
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
        #expect(channel.resolvedPreferredAudioInput(for: [Self.builtIn, Self.airPods])?.uid == Self.airPods.id)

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

    private static let tesla = AudioInputOption(
        id: "bt-tesla-model-3",
        name: "Tesla Model 3 Hands-Free",
        portType: "BluetoothHFP",
        isBuiltIn: false
    )

    private static func makeSineBuffer(sampleRate: Double, durationSec: Double, frequencyHz: Double, amplitude: Float) throws -> AVAudioPCMBuffer {
        let format = try #require(AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 1, interleaved: false))
        let frameCount = AVAudioFrameCount((sampleRate * durationSec).rounded())
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount))
        buffer.frameLength = frameCount
        let dst = try #require(buffer.floatChannelData?[0])
        for i in 0..<Int(frameCount) {
            dst[i] = amplitude * sin(Float(2.0 * .pi * frequencyHz * (Double(i) / sampleRate)))
        }
        return buffer
    }

    private static func estimateFrequencyHz(_ samples: ArraySlice<Float>, sampleRate: Double) -> Double {
        let items = Array(samples)
        guard items.count > 4 else { return 0 }
        var crossings = 0
        for i in 1..<items.count {
            if (items[i - 1] < 0 && items[i] >= 0) || (items[i - 1] >= 0 && items[i] < 0) {
                crossings += 1
            }
        }
        return (Double(crossings) / 2.0) / (Double(items.count) / sampleRate)
    }

    private static func rms(_ samples: ArraySlice<Float>) -> Float {
        guard !samples.isEmpty else { return 0 }
        let sumSq = samples.reduce(Float(0)) { $0 + $1 * $1 }
        return sqrt(sumSq / Float(samples.count))
    }

    private static func loadMonoWAVFloatSamples(url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        #expect(data.count > 44)
        var cursor = 12
        var pcmOffset = 0
        var pcmBytes = 0
        while cursor + 8 <= data.count {
            let chunkID = String(decoding: data[cursor..<(cursor + 4)], as: UTF8.self)
            let chunkSize = Int(data[(cursor + 4)..<(cursor + 8)].withUnsafeBytes {
                UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self))
            })
            if chunkID == "data" {
                pcmOffset = cursor + 8
                pcmBytes = min(chunkSize, data.count - pcmOffset)
                break
            }
            cursor += 8 + chunkSize + (chunkSize & 1)
        }
        #expect(pcmBytes > 0)
        return WAV.decodePCM16(data[pcmOffset..<(pcmOffset + pcmBytes)])
    }

    @Test func multiRatePCMBufferHotSwapPreservesDurationPitchAndStreamChunks() async throws {
        let session = SwitchMockSessionDriver(inputs: [Self.builtIn, Self.tesla, Self.airPods], activeInputName: Self.tesla.name)
        let engine = SwitchMockEngineDriver(session: session)
        let recorder = MicRecorder(session: session, engine: engine, clock: { 1.0 }, activationRetryDelays: [])

        final class ChunkCollector: @unchecked Sendable {
            private let lock = NSLock()
            var data = Data()
            func append(_ chunk: Data) { lock.withLock { data.append(chunk) } }
            func snapshot() -> Data { lock.withLock { data } }
        }
        let chunks = ChunkCollector()
        recorder.onPCM16Chunk = { chunks.append($0) }

        try await recorder.start(profile: .closeFieldDictation, onLevel: { _ in }, onInterrupted: {})

        // Segment 1: 16 kHz Tesla HFP (440 Hz)
        engine.emitBuffer(try Self.makeSineBuffer(sampleRate: 16_000, durationSec: 0.5, frequencyHz: 440, amplitude: 0.25))
        // Hot-swap to 48 kHz iPhone built-in mic (880 Hz)
        let toBuiltIn = try await recorder.switchInput(to: Self.builtIn.id)
        #expect(toBuiltIn == Self.builtIn.name)
        engine.emitBuffer(try Self.makeSineBuffer(sampleRate: 48_000, durationSec: 0.5, frequencyHz: 880, amplitude: 0.50))
        // Hot-swap to 24 kHz AirPods Pro (660 Hz)
        let toAirPods = try await recorder.switchInput(to: Self.airPods.id)
        #expect(toAirPods == Self.airPods.name)
        engine.emitBuffer(try Self.makeSineBuffer(sampleRate: 24_000, durationSec: 0.5, frequencyHz: 660, amplitude: 0.35))

        let recorded = recorder.stop()
        let samples = recorded.samples
        #expect(samples.count >= 23_500 && samples.count <= 24_500, "got samples.count=\(samples.count)")
        #expect(samples.allSatisfy { $0.isFinite })
        #expect(chunks.snapshot().count == samples.count * 2, "chunks.bytes=\(chunks.snapshot().count) expected=\(samples.count * 2)")
        guard samples.count >= 23_500 else { return }

        let seg1 = samples[1_000..<7_000]
        let seg2 = samples[9_000..<15_000]
        let seg3 = samples[17_000..<23_000]
        #expect(Self.rms(seg1) > 0.10)
        #expect(Self.rms(seg2) > 0.10)
        #expect(Self.rms(seg3) > 0.10)

        #expect(abs(Self.estimateFrequencyHz(seg1, sampleRate: 16_000) - 440) < 20)
        #expect(abs(Self.estimateFrequencyHz(seg2, sampleRate: 16_000) - 880) < 20)
        #expect(abs(Self.estimateFrequencyHz(seg3, sampleRate: 16_000) - 660) < 20)

        let wav = WAV.encode(samples, sampleRate: Recording.sampleRate)
        #expect(wav.count == 44 + samples.count * 2)
    }

    @Test func realSpeechFixtureAcrossNoisyHFPToBuiltInSwitchPassesDSPAndSilenceGate() throws {
        let fixtureURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .deletingLastPathComponent() // ios
            .appendingPathComponent("BenchFixtures/u4_long_zh.wav")
        let speech = try Self.loadMonoWAVFloatSamples(url: fixtureURL)
        #expect(speech.count >= 32_000)

        let mid = speech.count / 2
        // Half 1: quiet Tesla HFP speech (0.08) + 55 Hz car rumble (0.15)
        let half1 = speech[0..<mid].enumerated().map { idx, s -> Float in
            s * 0.08 + 0.15 * sin(Float(2.0 * .pi * 55.0 * (Double(idx) / 16_000.0)))
        }
        // Half 2: clean close-field iPhone built-in speech (0.55)
        let half2 = speech[mid..<speech.count].map { $0 * 0.55 }

        var hpf = PCM16ButterworthHPF(sampleRate: 16_000, cutoffHz: 140)
        var agc = StreamingSoftAGC(sampleRate: 16_000)

        let pcm1 = hpf.process(WAV.encodePCM16(half1[...]))
        let (out1, _) = agc.processWithLevel(pcm1)
        let appliedGain1DB = agc.meanAppliedGainDB
        #expect(appliedGain1DB > 2.0, "expected quiet HFP half to lift AGC gain, got \(appliedGain1DB) dB")

        // Route switch resets stateful front-end so Half 2 never inherits Half 1's boosted gain
        hpf.reset()
        agc.reset()
        #expect(agc.lastAppliedGainDB == 0)

        let pcm2 = hpf.process(WAV.encodePCM16(half2[...]))
        let (out2, _) = agc.processWithLevel(pcm2)

        let combined = WAV.decodePCM16(out1 + out2)
        #expect(combined.allSatisfy { $0.isFinite })
        let peak = combined.map { abs($0) }.max() ?? 0
        #expect(peak <= 1.0)

        let decoded2 = WAV.decodePCM16(out2)
        let head200ms = decoded2.prefix(3_200)
        let headPeak = head200ms.map { abs($0) }.max() ?? 0
        #expect(headPeak <= 0.98, "expected no post-switch AGC blast spike, got \(headPeak)")
        #expect(!AudioSilenceGate.isDigitalSilence(samples: combined))
    }

    @Test func contextScopedRoutePreferencesIsolateTeslaFromAirPods() throws {
        var prefs = AudioInputRoutePreferences()
        let withTesla = [Self.builtIn, Self.tesla]
        let withAirPods = [Self.builtIn, Self.airPods]
        let builtInOnly = [Self.builtIn]

        // Override Tesla -> iPhone Mic
        prefs.set(PreferredAudioInput(uid: Self.builtIn.id, name: Self.builtIn.name, isBuiltIn: true), for: withTesla)
        #expect(prefs.resolve(for: withTesla)?.uid == Self.builtIn.id)
        // Leaving car and connecting AirPods MUST resolve to Automatic (nil)
        #expect(prefs.resolve(for: withAirPods) == nil)
        // Built-in alone always resolves to nil
        #expect(prefs.resolve(for: builtInOnly) == nil)
        // Returning to Tesla automatically restores iPhone Mic override
        #expect(prefs.resolve(for: withTesla)?.uid == Self.builtIn.id)
        // Clearing override in Tesla resets back to Automatic
        prefs.set(nil, for: withTesla)
        #expect(prefs.resolve(for: withTesla) == nil)
    }

    @Test @MainActor func voiceSessionAndDictationHostReconcileStrategyAAcrossRouteChanges() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let channel = DictationChannel(directory: dir, name: "dev.voxt.tests.route.\(UUID().uuidString)")
        let sessionDriver = SwitchMockSessionDriver(inputs: [Self.builtIn, Self.tesla], activeInputName: Self.tesla.name)
        let engineDriver = SwitchMockEngineDriver(session: sessionDriver)
        let recorder = MicRecorder(session: sessionDriver, engine: engineDriver, clock: { 1.0 }, activationRetryDelays: [])

        let env = SessionEnvironment(
            core: FakeCore(),
            recorder: recorder,
            keys: MemoryKeyStore(),
            history: HistoryStore(directory: dir),
            speech: { _, _ in FakeSpeech("hello") },
            microphoneAllowed: { true }
        )
        let session = VoiceSession(environment: env, feature: .transcribe, settings: { AppSettings() })
        session.resolvePreferredAudioInput = { channel.resolvedPreferredAudioInput(for: $0) }
        session.onPreferredAudioInputChanged = { pref, inputs in
            try? channel.setPreferredAudioInput(pref, for: inputs)
        }
        let host = DictationHost(channel: channel, session: session, microphone: recorder, microphoneAllowed: { true }, describe: { "\($0)" })
        await host.activate()
        defer { host.end() }

        // Start recording in Tesla context and switch to iPhone Mic from keyboard via DictationCommand
        try channel.send(DictationCommand(id: 1, action: .start))
        host.handleCommand()
        await waitUntil(seconds: 2) { session.state == .recording }

        try channel.send(DictationCommand(id: 2, action: .selectInput, inputID: Self.builtIn.id))
        host.handleCommand()
        await waitUntil(seconds: 2) { session.preferredInputID == Self.builtIn.id }
        #expect(channel.resolvedPreferredAudioInput(for: [Self.builtIn, Self.tesla])?.uid == Self.builtIn.id)
        #expect(channel.state()?.preferredInputID == Self.builtIn.id)
        #expect(channel.state()?.inputDevice == Self.builtIn.name)

        // Stop recording so session is idle, then leave Tesla and connect AirPods
        try channel.send(DictationCommand(id: 3, action: .cancel))
        host.handleCommand()
        await waitUntil(seconds: 2) { session.state == .idle }

        sessionDriver.inputs = [Self.builtIn, Self.airPods]
        sessionDriver.activeInputNameValue = Self.airPods.name
        sessionDriver.fireRouteChange()
        await waitUntil(seconds: 2) { session.preferredInputID == nil }
        #expect(session.preferredInputID == nil)
        #expect(channel.state()?.preferredInputID == nil)
        #expect(recorder.preferredInputUID == nil)

        // Return to Tesla: saved override automatically re-applies
        sessionDriver.inputs = [Self.builtIn, Self.tesla]
        sessionDriver.activeInputNameValue = Self.tesla.name
        sessionDriver.fireRouteChange()
        await waitUntil(seconds: 2) { session.preferredInputID == Self.builtIn.id }
        #expect(session.preferredInputID == Self.builtIn.id)
        #expect(recorder.preferredInputUID == Self.builtIn.id)
    }
}
