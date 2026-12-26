import AVFoundation
import Darwin
import Foundation

let sampleRate: Double = 16_000
let frameBytes = 2_048 * MemoryLayout<Int16>.size
let tapFrames: AVAudioFrameCount = 1_024
let maximumQueuedBuffers = 8
let startupTimeoutSeconds: Double = 4
let voiceProcessingEnabled = !CommandLine.arguments.contains("--no-voice-processing")

func report(_ message: String) {
    _ = try? FileHandle.standardError.write(contentsOf: Data((message + "\n").utf8))
}

func configureMicrophoneConverter(_ converter: AVAudioConverter, voiceProcessing: Bool) {
    if voiceProcessing {
        // Note (Jinyan): VPIO needs explicit uplink selection because downmixing its extra channels can be silent.
        converter.downmix = false
        converter.channelMap = [0]
    } else {
        converter.downmix = true
    }
    converter.sampleRateConverterQuality = AVAudioQuality.medium.rawValue
}

final class NativeMicrophone {
    private let engine = AVAudioEngine()
    private let queue = DispatchQueue(label: "sglive.microphone", qos: .userInitiated)
    private let slots = DispatchSemaphore(value: maximumQueuedBuffers)
    private let stateLock = NSLock()
    private var stopped = false
    private var installedTap = false
    private var receivedAudio = false
    private var announcedReady = false
    private var converter: AVAudioConverter?
    private var outputFormat: AVAudioFormat?
    private var pending = Data()
    private var configurationObserver: NSObjectProtocol?

    func start() {
        let input = engine.inputNode
        if voiceProcessingEnabled {
            do {
                try input.setVoiceProcessingEnabled(true)
                guard input.isVoiceProcessingEnabled else {
                    finish("ERROR voice processing unavailable", code: 3)
                    return
                }
                var ducking = AVAudioVoiceProcessingOtherAudioDuckingConfiguration()
                ducking.enableAdvancedDucking = true
                ducking.duckingLevel = .min
                input.voiceProcessingOtherAudioDuckingConfiguration = ducking
            } catch {
                finish("ERROR voice processing unavailable", code: 3)
                return
            }
        }
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            finish("ERROR microphone has no usable input format", code: 3)
            return
        }
        guard let output = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: sampleRate,
            channels: 1,
            interleaved: true
        ), let converter = AVAudioConverter(from: format, to: output) else {
            finish("ERROR microphone format cannot be converted", code: 3)
            return
        }
        configureMicrophoneConverter(converter, voiceProcessing: voiceProcessingEnabled)
        self.converter = converter
        outputFormat = output
        configurationObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main
        ) { [weak self] _ in
            self?.finish("ERROR microphone configuration changed; start listening again", code: 3)
        }
        input.installTap(onBus: 0, bufferSize: tapFrames, format: format) { [weak self] buffer, _ in
            self?.receive(buffer)
        }
        installedTap = true
        do {
            engine.prepare()
            try engine.start()
        } catch {
            finish("ERROR microphone could not start: \(error.localizedDescription)", code: 3)
            return
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + startupTimeoutSeconds) { [weak self] in
            guard let self else { return }
            self.stateLock.lock()
            let missingAudio = !self.receivedAudio && !self.stopped
            self.stateLock.unlock()
            if missingAudio {
                self.finish("ERROR microphone started without delivering audio", code: 3)
            }
        }
    }

    private func receive(_ buffer: AVAudioPCMBuffer) {
        stateLock.lock()
        let active = !stopped
        stateLock.unlock()
        guard active, buffer.frameLength > 0 else { return }
        guard slots.wait(timeout: .now()) == .success else {
            DispatchQueue.main.async { [weak self] in
                self?.finish("ERROR microphone consumer is not keeping up", code: 3)
            }
            return
        }
        guard let copy = AVAudioPCMBuffer(pcmFormat: buffer.format, frameCapacity: buffer.frameLength) else {
            slots.signal()
            DispatchQueue.main.async { [weak self] in
                self?.finish("ERROR microphone buffer allocation failed", code: 3)
            }
            return
        }
        copy.frameLength = buffer.frameLength
        let source = UnsafeMutableAudioBufferListPointer(UnsafeMutablePointer(mutating: buffer.audioBufferList))
        let destination = UnsafeMutableAudioBufferListPointer(copy.mutableAudioBufferList)
        for index in source.indices {
            guard let sourceBytes = source[index].mData,
                  let destinationBytes = destination[index].mData else {
                slots.signal()
                DispatchQueue.main.async { [weak self] in
                    self?.finish("ERROR microphone supplied an empty buffer", code: 3)
                }
                return
            }
            memcpy(destinationBytes, sourceBytes, Int(source[index].mDataByteSize))
        }
        queue.async { [weak self] in
            guard let self else { return }
            defer { self.slots.signal() }
            self.convert(copy)
        }
    }

    private func convert(_ buffer: AVAudioPCMBuffer) {
        stateLock.lock()
        let active = !stopped
        stateLock.unlock()
        guard active, let converter, let outputFormat else { return }
        let capacity = AVAudioFrameCount(
            ceil(Double(buffer.frameLength) * sampleRate / buffer.format.sampleRate) + 256
        )
        guard let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity) else {
            DispatchQueue.main.async { [weak self] in
                self?.finish("ERROR microphone conversion buffer allocation failed", code: 3)
            }
            return
        }
        var supplied = false
        var error: NSError?
        let status = converter.convert(to: output, error: &error) { _, inputStatus in
            if supplied {
                inputStatus.pointee = .noDataNow
                return nil
            }
            supplied = true
            inputStatus.pointee = .haveData
            return buffer
        }
        guard status != .error, error == nil else {
            DispatchQueue.main.async { [weak self] in
                self?.finish("ERROR microphone audio conversion failed", code: 3)
            }
            return
        }
        guard output.frameLength > 0, let samples = output.int16ChannelData?[0] else { return }
        stateLock.lock()
        receivedAudio = true
        stateLock.unlock()
        if !announcedReady {
            announcedReady = true
            report("READY")
        }
        // macOS uses little-endian PCM; fixed frames preserve the gateway's voice timing.
        pending.append(UnsafeRawPointer(samples).assumingMemoryBound(to: UInt8.self), count: Int(output.frameLength) * MemoryLayout<Int16>.size)
        do {
            while pending.count >= frameBytes {
                try FileHandle.standardOutput.write(contentsOf: pending.prefix(frameBytes))
                pending.removeFirst(frameBytes)
            }
        } catch {
            DispatchQueue.main.async { [weak self] in
                self?.finish("ERROR microphone output closed", code: 3)
            }
        }
    }

    func finish(_ message: String? = nil, code: Int32 = 0) {
        stateLock.lock()
        let alreadyStopped = stopped
        stopped = true
        stateLock.unlock()
        guard !alreadyStopped else { return }
        engine.stop()
        if installedTap {
            engine.inputNode.removeTap(onBus: 0)
            installedTap = false
        }
        if let configurationObserver {
            NotificationCenter.default.removeObserver(configurationObserver)
        }
        if let message {
            report(message.replacingOccurrences(of: "\n", with: " "))
        }
        exit(code)
    }
}

private struct PlaybackEvent: Decodable {
    let type: String
    let speechId: Int?
    let sampleRate: Double?
    let channels: UInt32?
    let pcm: Data?
}

final class NativePlayback {
    let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let queue = DispatchQueue(label: "sglive.playback")
    private let decoder = JSONDecoder()
    private var format: AVAudioFormat?
    private var speechID = 0
    private var stoppedThrough = 0
    private var queuedBuffers = 0
    // Note (Zihao Wang): bound the queued audio if a device stops consuming the gateway's 4 KiB chunks.
    private let maximumPlaybackBuffers = 4096

    init() {
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        engine.attach(player)
    }

    private func stop() {
        stoppedThrough = max(stoppedThrough, speechID)
        player.stop()
        engine.stop()
        queuedBuffers = 0
    }

    func receive(_ line: String) {
        queue.sync {
            do {
                let event = try decoder.decode(PlaybackEvent.self, from: Data(line.utf8))
                guard let identifier = event.speechId, identifier > stoppedThrough,
                      identifier >= speechID else { return }
                if event.type == "tts_stop" {
                    stoppedThrough = identifier
                    stop()
                    return
                }
                guard event.type == "tts_audio" else { return }
                if identifier != speechID {
                    stop()
                    speechID = identifier
                }
                guard let rate = event.sampleRate, (8_000...192_000).contains(rate),
                      let channels = event.channels, channels == 1 || channels == 2,
                      let pcm = event.pcm, !pcm.isEmpty, pcm.count.isMultiple(of: 2 * Int(channels)),
                      let input = AVAudioFormat(standardFormatWithSampleRate: rate, channels: channels)
                else {
                    throw CocoaError(.fileReadCorruptFile)
                }
                if format != input {
                    engine.stop()
                    // Note (Zihao Wang): the mixer can stay silent when switching from a lower to a higher rate.
                    engine.reset()
                    engine.connect(player, to: engine.mainMixerNode, format: input)
                    format = input
                }
                let frames = pcm.count / (2 * Int(channels))
                guard queuedBuffers < maximumPlaybackBuffers,
                      let buffer = AVAudioPCMBuffer(pcmFormat: input, frameCapacity: AVAudioFrameCount(frames)),
                      let output = buffer.floatChannelData else {
                    throw CocoaError(.fileReadTooLarge)
                }
                buffer.frameLength = buffer.frameCapacity
                pcm.withUnsafeBytes { bytes in
                    for frame in 0..<frames {
                        for channel in 0..<Int(channels) {
                            let offset = (frame * Int(channels) + channel) * MemoryLayout<Int16>.size
                            let sample = bytes.loadUnaligned(fromByteOffset: offset, as: Int16.self)
                            output[channel][frame] = Float(sample) / 32768
                        }
                    }
                }
                if !engine.isRunning { try engine.start() }
                queuedBuffers += 1
                player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
                    self?.queue.async { [weak self] in
                        guard let self, self.speechID == identifier, identifier > self.stoppedThrough else { return }
                        self.queuedBuffers -= 1
                        if self.queuedBuffers == 0 { self.engine.pause() }
                    }
                }
                if !player.isPlaying { player.play() }
            } catch {
                stop()
                report("ERROR native speech playback: \(error.localizedDescription)")
            }
        }
    }
}

#if NATIVE_MIC_CONVERTER_TEST
try ConverterFixture.main()
#elseif NATIVE_PLAYBACK_TEST
try PlaybackFixture.main()
#else
if CommandLine.arguments.contains("--playback") {
    let playback = NativePlayback()
    while let line = readLine() {
        playback.receive(line)
    }
    exit(0)
}

let microphone = NativeMicrophone()
signal(SIGPIPE, SIG_IGN)
signal(SIGTERM, SIG_IGN)
signal(SIGINT, SIG_IGN)
let signals = [SIGTERM, SIGINT].map { number -> DispatchSourceSignal in
    let source = DispatchSource.makeSignalSource(signal: number, queue: .main)
    source.setEventHandler { microphone.finish() }
    source.resume()
    return source
}

guard Bundle.main.object(forInfoDictionaryKey: "NSMicrophoneUsageDescription") is String else {
    report("ERROR microphone helper has no usage description")
    exit(2)
}

switch AVCaptureDevice.authorizationStatus(for: .audio) {
case .authorized:
    microphone.start()
case .notDetermined:
    AVCaptureDevice.requestAccess(for: .audio) { allowed in
        DispatchQueue.main.async {
            if allowed {
                microphone.start()
            } else {
                microphone.finish("ERROR microphone permission denied", code: 2)
            }
        }
    }
case .denied, .restricted:
    microphone.finish("ERROR microphone permission denied; enable it in System Settings", code: 2)
@unknown default:
    microphone.finish("ERROR microphone permission unavailable", code: 2)
}

dispatchMain()
#endif
