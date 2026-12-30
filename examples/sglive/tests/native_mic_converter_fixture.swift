import AVFoundation
import Foundation

struct ConversionResult: Codable {
    let peak: Int
    let frames: Int
    let channelMap: [Int]

    enum CodingKeys: String, CodingKey {
        case peak, frames
        case channelMap = "channel_map"
    }
}

// Note (Jinyan): Numeric buffers keep this regression independent of microphone permissions and audio devices.
struct ConverterFixture {
    static func convert(_ values: [Float], voiceProcessing: Bool) -> ConversionResult {
        let layout = AVAudioChannelLayout(layoutTag: values.count == 2
            ? kAudioChannelLayoutTag_Stereo
            : kAudioChannelLayoutTag_DiscreteInOrder | UInt32(values.count))!
        let inputFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: 48_000,
            interleaved: false, channelLayout: layout
        )
        let outputFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16, sampleRate: 16_000, channels: 1, interleaved: true
        )!
        let converter = AVAudioConverter(from: inputFormat, to: outputFormat)!
        configureMicrophoneConverter(converter, voiceProcessing: voiceProcessing)
        var peak = 0
        var frames = 0
        for _ in 0..<4 {
            let input = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: 4_800)!
            input.frameLength = 4_800
            for channel in values.indices {
                input.floatChannelData![channel].initialize(repeating: values[channel], count: 4_800)
            }
            let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: 1_856)!
            var supplied = false
            var error: NSError?
            let status = converter.convert(to: output, error: &error) { _, state in
                guard !supplied else { state.pointee = .noDataNow; return nil }
                supplied = true
                state.pointee = .haveData
                return input
            }
            precondition(status != .error && error == nil)
            frames += Int(output.frameLength)
            for frame in 0..<Int(output.frameLength) {
                peak = max(peak, abs(Int(output.int16ChannelData![0][frame])))
            }
        }
        return ConversionResult(peak: peak, frames: frames, channelMap: converter.channelMap.map(\.intValue))
    }

    static func main() throws {
        let results: [String: ConversionResult] = [
            "processed_microphone": convert([0.25] + Array(repeating: 0, count: 8), voiceProcessing: true),
            "reference_channels_only": convert([0] + Array(repeating: 0.5, count: 8), voiceProcessing: true),
            "raw_stereo_right": convert([0, 0.25], voiceProcessing: false),
        ]
        let routes = [
            "physical_input": shouldEnableVoiceProcessing(
                requested: true, inputTransportType: kAudioDeviceTransportTypeBuiltIn
            ),
            "raw_requested": shouldEnableVoiceProcessing(
                requested: false, inputTransportType: kAudioDeviceTransportTypeBuiltIn
            ),
            "unknown_input": shouldEnableVoiceProcessing(requested: true, inputTransportType: nil),
            "virtual_input": shouldEnableVoiceProcessing(
                requested: true, inputTransportType: kAudioDeviceTransportTypeVirtual
            ),
        ]
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        let encoded = try encoder.encode(results)
        print(String(data: encoded, encoding: .utf8)!)
        let encodedRoutes = try encoder.encode(routes)
        print(String(data: encodedRoutes, encoding: .utf8)!)
        let inputResults = NativeInputFixture.run()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        let encodedInputs = try encoder.encode(inputResults)
        print(String(data: encodedInputs, encoding: .utf8)!)
    }
}

// MARK: Native input stubs

/// An engine that never opens an input or output device. NativeMicrophone gets
/// a separate input stub, so its real conversion and configuration code runs.
final class NativeEngineStub: AVAudioEngine, @unchecked Sendable {
    override func prepare() {}
    override func start() throws {}
    override func stop() {}
}

final class NativeInputStub: NativeMicrophoneInput {
    var format: AVAudioFormat
    var voiceProcessingRequests: [Bool] = []
    var ducking: AVAudioVoiceProcessingOtherAudioDuckingConfiguration?
    private(set) var tapInstalled = false
    private var tap: AVAudioNodeTapBlock?
    private var captures = 1

    init(format: AVAudioFormat) {
        self.format = format
    }

    var isVoiceProcessingEnabled: Bool { voiceProcessingRequests.last ?? false }

    var voiceProcessingOtherAudioDuckingConfiguration: AVAudioVoiceProcessingOtherAudioDuckingConfiguration {
        get { ducking ?? AVAudioVoiceProcessingOtherAudioDuckingConfiguration() }
        set { ducking = newValue }
    }

    func setVoiceProcessingEnabled(_ enabled: Bool) throws {
        voiceProcessingRequests.append(enabled)
    }

    func outputFormat(forBus bus: AVAudioNodeBus) -> AVAudioFormat { format }

    func installTap(onBus bus: AVAudioNodeBus, bufferSize: AVAudioFrameCount, format: AVAudioFormat?,
                    block tapBlock: @escaping AVAudioNodeTapBlock) {
        tap = tapBlock
        tapInstalled = true
    }

    func removeTap(onBus bus: AVAudioNodeBus) {
        tap = nil
        tapInstalled = false
    }

    func startSecondCapture() {
        captures += 1
    }

    func emitSpeech() {
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 1_024)!
        buffer.frameLength = 1_024
        for channel in 0 ..< Int(format.channelCount) {
            let value: Float = channel == 0 && captures == 1 ? 0.25 : 0
            buffer.floatChannelData![channel].initialize(repeating: value, count: 1_024)
        }
        tap?(buffer, AVAudioTime(hostTime: 0))
    }
}

final class NativePCMRecorder {
    var frames: [Data] = []
    var errorCodes: [Int32] = []
    private let output = DispatchSemaphore(value: 0)

    func write(_ data: Data) throws {
        frames.append(data)
        output.signal()
    }

    func terminate(_ code: Int32) {
        if code != 0 { errorCodes.append(code) }
    }

    func waitForOutput() -> Bool {
        output.wait(timeout: .now() + 2) == .success
    }
}

struct NativeInputFixture {
    struct InputCase: Codable {
        var voiceProcessing: Bool?
        var advancedDucking: Bool?
        var minimumDucking: Bool?
        var nonzeroPCM: Bool?
        var allZeroPCM: Bool?
        var pcmFrames = 0
        var exitCodes: [Int32] = []
        var tapInstalled = false
    }

    static func inputFormat(channels: UInt32) -> AVAudioFormat {
        let layout = AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_DiscreteInOrder | channels)!
        return AVAudioFormat(
            commonFormat: .pcmFormatFloat32, sampleRate: 48_000,
            interleaved: false, channelLayout: layout
        )
    }

    static func microphone(input: NativeInputStub, recorder: NativePCMRecorder) -> NativeMicrophone {
        NativeMicrophone(
            engine: NativeEngineStub(), input: input,
            voiceProcessing: shouldEnableVoiceProcessing(
                requested: true, inputTransportType: kAudioDeviceTransportTypeBuiltIn
            ),
            write: recorder.write, terminate: recorder.terminate
        )
    }

    static func physicalVPIO() -> InputCase {
        let input = NativeInputStub(format: inputFormat(channels: 9))
        let recorder = NativePCMRecorder()
        let microphone = microphone(input: input, recorder: recorder)
        microphone.start()
        for _ in 0..<8 { input.emitSpeech() }
        let gotOutput = recorder.waitForOutput()
        let tapInstalled = input.tapInstalled
        let ducking = input.ducking
        microphone.finish()

        var result = InputCase()
        result.voiceProcessing = input.voiceProcessingRequests == [true]
        result.advancedDucking = ducking.map { $0.enableAdvancedDucking.boolValue }
        result.minimumDucking = ducking.map { $0.duckingLevel == .min }
        result.nonzeroPCM = recorder.frames.contains { $0.contains { $0 != 0 } }
        result.pcmFrames = recorder.frames.count
        result.exitCodes = recorder.errorCodes
        result.tapInstalled = tapInstalled
        precondition(gotOutput && result.nonzeroPCM == true, "physical VPIO buffers must convert to nonzero PCM")
        precondition(result.voiceProcessing == true && result.advancedDucking == true && result.minimumDucking == true,
                     "physical input must retain VPIO echo cancellation and minimum ducking")
        precondition(result.exitCodes.isEmpty, "a working physical input must not stop capture")
        return result
    }

    static func contendingCapture() -> InputCase {
        let input = NativeInputStub(format: inputFormat(channels: 9))
        let recorder = NativePCMRecorder()
        let microphone = microphone(input: input, recorder: recorder)
        microphone.start()
        // The second capture takes over the input: callbacks continue, but the
        // PCM is digital zero. This is the contention signature to look for in
        // the Voxt noSpeech log; it is not a substitute for a hardware retest.
        input.startSecondCapture()
        for _ in 0..<8 { input.emitSpeech() }
        let gotOutput = recorder.waitForOutput()
        let tapInstalled = input.tapInstalled
        microphone.finish()

        var result = InputCase()
        result.allZeroPCM = !recorder.frames.isEmpty && recorder.frames.allSatisfy { frame in
            frame.allSatisfy { $0 == 0 }
        }
        result.pcmFrames = recorder.frames.count
        result.exitCodes = recorder.errorCodes
        result.tapInstalled = tapInstalled
        precondition(gotOutput && result.allZeroPCM == true, "the contention stub must deliver zeroed PCM frames")
        precondition(result.exitCodes.isEmpty, "zeroed buffers do not currently produce a capture error")
        return result
    }

    static func vpioFormatChange() -> InputCase {
        let input = NativeInputStub(format: inputFormat(channels: 9))
        let engine = NativeEngineStub()
        let recorder = NativePCMRecorder()
        let microphone = NativeMicrophone(
            engine: engine, input: input,
            voiceProcessing: shouldEnableVoiceProcessing(
                requested: true, inputTransportType: kAudioDeviceTransportTypeBuiltIn
            ),
            write: recorder.write, terminate: recorder.terminate
        )
        microphone.start()
        input.format = inputFormat(channels: 2)
        NotificationCenter.default.post(name: .AVAudioEngineConfigurationChange, object: engine)
        RunLoop.current.run(until: Date().addingTimeInterval(0.05))
        microphone.finish()

        var result = InputCase()
        result.pcmFrames = recorder.frames.count
        result.exitCodes = recorder.errorCodes
        result.tapInstalled = input.tapInstalled
        precondition(result.exitCodes == [3] && result.pcmFrames == 0 && !result.tapInstalled,
                     "a VPIO format/channel change must stop with the configuration-change log line")
        return result
    }

    static func run() -> [String: InputCase] {
        [
            "physical_vpio": physicalVPIO(),
            "capture_contention": contendingCapture(),
            "vpio_format_change": vpioFormatChange(),
        ]
    }
}
