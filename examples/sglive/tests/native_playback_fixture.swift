import AVFoundation
import Foundation

enum PlaybackFixture {
    static func main() throws {
        let playback = NativePlayback()
        let format = AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 2)!
        let frames: AVAudioFrameCount = 256
        let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
        try playback.engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: frames)
        while let line = readLine() {
            if line != "render" {
                playback.receive(line)
            } else if !playback.engine.isRunning {
                print("idle")
            } else {
                let status = try playback.engine.renderOffline(frames, to: output)
                precondition(status == .success && output.frameLength == frames)
                let channels = output.floatChannelData!
                print(channels[0][128], channels[1][128])
            }
        }
    }
}
