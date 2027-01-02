import AVFoundation
import CoreAudio
import Darwin
import Foundation

let sampleRate: Double = 16_000
let frameBytes = 2_048 * MemoryLayout<Int16>.size
let tapFrames: AVAudioFrameCount = 1_024
let maximumQueuedBuffers = 8
let startupTimeoutSeconds: Double = 4
let restartDelaySeconds: Double = 0.1
let maximumRestarts = 5
let restartWindowSeconds: Double = 10

func shouldEnableVoiceProcessing(requested: Bool, inputTransportType: UInt32?) -> Bool {
    // VPIO's virtual-device uplink is silent; physical inputs retain echo cancellation.
    requested && inputTransportType != kAudioDeviceTransportTypeVirtual
}

func defaultInputTransportType() -> UInt32? {
    var defaultInputAddress = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDefaultInputDevice,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    var input = AudioDeviceID(kAudioObjectUnknown)
    var size = UInt32(MemoryLayout<AudioDeviceID>.size)
    guard AudioObjectGetPropertyData(
        AudioObjectID(kAudioObjectSystemObject), &defaultInputAddress, 0, nil, &size, &input
    ) == noErr else { return nil }
    var transportAddress = AudioObjectPropertyAddress(
        mSelector: kAudioDevicePropertyTransportType,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain
    )
    var transport = UInt32(0)
    size = UInt32(MemoryLayout<UInt32>.size)
    guard AudioObjectGetPropertyData(input, &transportAddress, 0, nil, &size, &transport) == noErr else {
        return nil
    }
    return transport
}

func inputNeedsVoiceProcessing() -> Bool {
    shouldEnableVoiceProcessing(
        requested: !CommandLine.arguments.contains("--no-voice-processing"),
        inputTransportType: defaultInputTransportType()
    )
}

let voiceProcessingEnabled = inputNeedsVoiceProcessing()

func report(_ message: String) {
    _ = try? FileHandle.standardError.write(contentsOf: Data((message + "\n").utf8))
}

// The input is injectable so native PCM can be tested without opening a device.
protocol NativeMicrophoneInput: AnyObject {
    var isVoiceProcessingEnabled: Bool { get }
    var voiceProcessingOtherAudioDuckingConfiguration: AVAudioVoiceProcessingOtherAudioDuckingConfiguration { get set }
    func setVoiceProcessingEnabled(_ enabled: Bool) throws
    func outputFormat(forBus bus: AVAudioNodeBus) -> AVAudioFormat
    func installTap(onBus bus: AVAudioNodeBus, bufferSize: AVAudioFrameCount, format: AVAudioFormat?,
                    block tapBlock: @escaping AVAudioNodeTapBlock)
    func removeTap(onBus bus: AVAudioNodeBus)
}

extension AVAudioInputNode: NativeMicrophoneInput {}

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
    private let engine: AVAudioEngine
    private let injectedInput: NativeMicrophoneInput?
    private var input: NativeMicrophoneInput { injectedInput ?? engine.inputNode }
    private let voiceProcessing: Bool
    private let write: (Data) throws -> Void
    private let terminate: (Int32) -> Void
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
    private var restarts: [DispatchTime] = []
    private var restartPending = false
    private var attempt = 0

    init(engine: AVAudioEngine = AVAudioEngine(), input: NativeMicrophoneInput? = nil,
         voiceProcessing: Bool = voiceProcessingEnabled,
         write: @escaping (Data) throws -> Void = { try FileHandle.standardOutput.write(contentsOf: $0) },
         terminate: @escaping (Int32) -> Void = { Darwin.exit($0) }) {
        self.engine = engine
        self.injectedInput = input
        self.voiceProcessing = voiceProcessing
        self.write = write
        self.terminate = terminate
    }

    func start() {
        let input = self.input
        if voiceProcessing {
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
        // Note (Jiaxin Deng): the notification's poster waits for this block, so stopping the engine in it could deadlock.
        configurationObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil
        ) { [weak self] _ in
            DispatchQueue.main.async { self?.restart() }
        }
        listen()
    }

    // Note (Jiaxin Deng): macOS stops the engine when the audio route changes, and turning on voice processing can do that too.
    private func restart() {
        stateLock.lock()
        let active = !stopped
        stateLock.unlock()
        guard active, !restartPending else { return }
        let now = DispatchTime.now()
        restarts = restarts.filter { now < $0 + restartWindowSeconds }
        guard restarts.count < maximumRestarts else {
            finish("ERROR microphone configuration keeps changing; start listening again", code: 3)
            return
        }
        restarts.append(now)
        restartPending = true
        engine.stop()
        input.removeTap(onBus: 0)
        installedTap = false
        DispatchQueue.main.asyncAfter(deadline: now + restartDelaySeconds) { [weak self] in
            guard let self else { return }
            self.restartPending = false
            // Note (Jiaxin Deng): between a virtual and a physical input the uplink would be silent or lose echo cancellation.
            guard inputNeedsVoiceProcessing() == voiceProcessing else {
                self.finish("ERROR microphone configuration changed; start listening again", code: 3)
                return
            }
            self.listen()
        }
    }

    private func listen() {
        let input = self.input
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
        configureMicrophoneConverter(converter, voiceProcessing: voiceProcessing)
        // Audio recorded before a restart is still converted from its own format first.
        queue.async { [weak self] in
            self?.converter = converter
            self?.outputFormat = output
            self?.stateLock.lock()
            self?.receivedAudio = false
            self?.stateLock.unlock()
        }
        attempt += 1
        let current = attempt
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
            guard let self, self.attempt == current, !self.restartPending else { return }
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
                try write(Data(pending.prefix(frameBytes)))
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
            input.removeTap(onBus: 0)
            installedTap = false
        }
        if let configurationObserver {
            NotificationCenter.default.removeObserver(configurationObserver)
        }
        if let message {
            report(message.replacingOccurrences(of: "\n", with: " "))
        }
        terminate(code)
    }
}

#if NATIVE_MIC_CONVERTER_TEST
try ConverterFixture.main()
#else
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
