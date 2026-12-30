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
    }
}
