import Foundation
import Testing
@testable import VoxtKit
@testable import VoxtUI

@Suite("Route-Aware Capture & Denoise Profiles")
struct AudioProfileDenoiseTests {
    @Test func resolvedAudioCleanProfileMatchesCaptureIntentAndVPIOState() {
        #expect(VoiceSession.resolvedAudioCleanProfile(captureProfile: .closeFieldDictation, isVoiceProcessingActive: true, inputPortType: "MicrophoneBuiltIn") == "default")
        #expect(VoiceSession.resolvedAudioCleanProfile(captureProfile: .closeFieldDictation, isVoiceProcessingActive: false, inputPortType: "BluetoothHFP") == "no_vpio_close")
        #expect(VoiceSession.resolvedAudioCleanProfile(captureProfile: .ambientMeeting, isVoiceProcessingActive: false, inputPortType: "MicrophoneBuiltIn") == "ambient_meeting")
        #expect(VoiceSession.resolvedAudioCleanProfile(captureProfile: .ambientMeeting, isVoiceProcessingActive: false, inputPortType: "BluetoothHFP") == "no_vpio_close")
        #expect(VoiceSession.resolvedAudioCleanProfile(captureProfile: .ambientMeeting, isVoiceProcessingActive: false, inputPortType: "HeadsetMic") == "no_vpio_close")
        #expect(VoiceSession.resolvedAudioCleanProfile(captureProfile: .ambientMeeting, isVoiceProcessingActive: false, inputPortType: nil) == "ambient_meeting")
    }

    @Test func bluetoothHFPStillDisablesHostVoiceProcessing() {
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "BluetoothHFP",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: true,
            profile: .closeFieldDictation
        ) == false)
        #expect(MicRecorder.shouldEnableVoiceProcessing(
            portType: "MicrophoneBuiltIn",
            isBluetoothHighQualityRecordingEnabled: false,
            hasHardwareVoiceCallProcessing: false,
            profile: .closeFieldDictation
        ) == true)
    }

    @MainActor
    @Test func appModelMainAppSessionPreservesAmbientMeetingForBuiltInMic() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let suite = "voxt.profile.default.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }

        let recorder = ProfileRecordingRecorder()
        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: recorder,
            directory: dir,
            defaults: defaults,
            microphoneAllowed: { true }
        )

        await model.session.start()
        #expect(recorder.startedProfiles == [.ambientMeeting])
        model.session.cancel()
    }

    @MainActor
    @Test func voiceSessionPassesRouteAwareCleanProfileToCore() async throws {
        for (portType, expected) in [("BluetoothHFP", "no_vpio_close"), ("MicrophoneBuiltIn", "ambient_meeting")] {
            let core = CleanCapturingCore()
            let recorder = ProfileRecordingRecorder()
            recorder.voiceProcessingActive = false
            recorder.inputPortType = portType
            recorder.samples = (0..<8000).map { sin(Float($0) * 0.1) * 0.05 }
            var settings = AppSettings()
            settings.speech.engine = .remote
            settings.speech.preset = "openai"
            settings.transcribe.cleanup = false

            var env = SessionEnvironment(
                core: core,
                recorder: recorder,
                keys: MemoryKeyStore(),
                history: HistoryStore(directory: scratchDirectory()),
                speech: { _, _ in FakeSpeech("hello") },
                microphoneAllowed: { true }
            )
            env.captureProfile = .ambientMeeting
            let session = VoiceSession(environment: env, feature: .transcribe, settings: { settings })

            await session.start()
            session.stop()
            await session.settled()

            let profiles = core.cleanRequests.compactMap(\.profile)
            #expect(profiles == [expected])
        }
    }

    @Test func aneChunkCleanerForwardsRouteAwareProfileProvider() async {
        let core = CleanCapturingCore()
        let cleaner = SessionEnvironment.makeANEChunkCleaner(core: core) {
            VoiceSession.resolvedAudioCleanProfile(
                captureProfile: .ambientMeeting,
                isVoiceProcessingActive: false,
                inputPortType: "BluetoothHFP"
            )
        }
        _ = await cleaner([Float](repeating: 0.05, count: 1600))
        let profiles = core.cleanRequests.compactMap(\.profile)
        #expect(profiles == ["no_vpio_close"])
    }
}

private final class ProfileRecordingRecorder: AudioRecorder, MicrophoneHolder, @unchecked Sendable {
    private let lock = NSLock()
    var samples: [Float] = [0.01, -0.01]
    var voiceProcessingActive = true
    var inputPortType: String?
    private(set) var startedProfiles: [AudioCaptureProfile] = []

    var isVoiceProcessingActive: Bool {
        lock.withLock { voiceProcessingActive }
    }

    var activeInputPortType: String? {
        lock.withLock { inputPortType }
    }

    func hold(onLost: @escaping @Sendable () -> Void) async throws {}
    func release() {}

    func start(onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {
        try await start(profile: .closeFieldDictation, onLevel: onLevel, onInterrupted: onInterrupted)
    }

    func start(profile: AudioCaptureProfile, onLevel: @escaping @Sendable (Float) -> Void, onInterrupted: @escaping @Sendable () -> Void) async throws {
        lock.withLock { startedProfiles.append(profile) }
    }

    func samples(from index: Int) -> [Float] {
        Array(samples.dropFirst(max(0, index)))
    }

    func stop() -> Recording { Recording(samples: samples) }
    func cancel() {}
}

private final class CleanCapturingCore: CoreService, @unchecked Sendable {
    private let lock = NSLock()
    private var _cleanRequests: [AudioCleanRequest] = []
    var cleanRequests: [AudioCleanRequest] { lock.withLock { _cleanRequests } }

    func cleanAudio(_ request: AudioCleanRequest) async throws -> AudioCleanResult {
        lock.withLock { _cleanRequests.append(request) }
        return AudioCleanResult(pcmBase64: request.pcmBase64)
    }

    func process(_ request: ProcessRequest) async throws -> ProcessResult {
        ProcessResult(text: request.text, latencyMillis: 1)
    }

    func transcribe(_ request: SpeechRequest) async throws -> SpeechResult {
        SpeechResult(text: "remote", latencyMillis: 1)
    }
    func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func presets() async throws -> [Preset] { [] }
    func speechPresets() async throws -> [SpeechPreset] { [] }
    func languages() async throws -> [Language] { [] }
}
