import VoxtNewHelperKit
@preconcurrency import AVFoundation
import CoreAudio
import Foundation

/// A held input (InputHold) read through an IOProc of its own, from init to
/// stop(), as SystemTap reads the system's sound. The device runs already,
/// so the first buffer comes without an engine's start, and the buffers come
/// as the device gives them, not gathered into an engine tap's.
final class DirectInputTap: @unchecked Sendable {
    let deviceID: AudioObjectID
    /// The input's own format: float PCM.
    let format: AVAudioFormat
    private let followsDefault: Bool
    private let nominalRate: Double
    private let queue = DispatchQueue(label: "voxtnew.capture.direct", qos: .userInteractive)
    private let lock = NSLock()
    private var procID: AudioDeviceIOProcID?
    private var rateListener: AudioObjectPropertyListenerBlock?
    private var rateAddress = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyNominalSampleRate,
                                                         mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    private var defaultListener: AudioObjectPropertyListenerBlock?
    private var defaultAddress = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultInputDevice,
                                                            mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)

    /// Fall back to an engine if the input is not float PCM, has several
    /// streams, runs below minimumRate, or a required listener cannot be
    /// installed; the log says which. A chosen input follows only rate changes.
    init?(deviceID: AudioObjectID, followsDefault: Bool, minimumRate: Double = InputHold.minimumRate,
          changed: @escaping @Sendable (DirectInputTap) -> Void) {
        self.deviceID = deviceID
        self.followsDefault = followsDefault
        // Snapshot the nominal rate before reading the stream format. Some
        // devices expose a virtual stream rate different from their nominal rate.
        var rate = 0.0
        var asbd = AudioStreamBasicDescription()
        guard property(deviceID, kAudioDevicePropertyNominalSampleRate, &rate), rate.isFinite else {
            log("capture: input \(deviceID) cannot be read directly: no nominal rate")
            return nil
        }
        guard rate >= minimumRate else {
            log("capture: input \(deviceID) cannot be read directly: it runs at \(Int(rate)) Hz")
            return nil
        }
        guard property(deviceID, kAudioDevicePropertyStreamFormat, scope: kAudioObjectPropertyScopeInput, &asbd),
              let f = AVAudioFormat(streamDescription: &asbd),
              f.commonFormat == .pcmFormatFloat32, f.sampleRate > 0, f.channelCount > 0 else {
            log("capture: input \(deviceID) cannot be read directly: its stream is not float PCM "
                + "(format \(asbd.mFormatID), flags \(asbd.mFormatFlags), \(Int(asbd.mSampleRate)) Hz, \(asbd.mChannelsPerFrame) channels)")
            return nil
        }
        // The IOProc gets one buffer per stream, and format describes only the first.
        guard inputBufferCount(deviceID) == 1 else {
            log("capture: input \(deviceID) cannot be read directly: it does not have exactly one stream")
            return nil
        }
        nominalRate = rate
        format = f
        let listener: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            if let self { changed(self) }
        }
        let rateStatus = AudioObjectAddPropertyListenerBlock(deviceID, &rateAddress, queue, listener)
        guard rateStatus == noErr else {
            log("capture: input \(deviceID) cannot watch its rate (\(rateStatus)): recording through an engine")
            return nil
        }
        rateListener = listener
        if followsDefault {
            let status = AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &defaultAddress, queue, listener)
            guard status == noErr else {
                log("capture: input \(deviceID) cannot watch the default input (\(status)): recording through an engine")
                stop()
                return nil
            }
            defaultListener = listener
        }
    }

    /// Read the subscribed properties at startup and when a listener fires.
    var needsRestart: Bool {
        var rate = 0.0
        guard property(deviceID, kAudioDevicePropertyNominalSampleRate, &rate) else { return true }
        var defaultInput = AudioObjectID(0)
        if followsDefault && !property(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultInputDevice, &defaultInput) {
            return true
        }
        return directInputNeedsRestart(device: deviceID, defaultInput: followsDefault ? defaultInput : nil,
                                      initialRate: nominalRate, currentRate: rate)
    }

    /// Starts the IOProc: deliver gets each buffer (valid only during the
    /// call) and its host time.
    func start(_ deliver: @escaping @Sendable (AVAudioPCMBuffer, UInt64?) -> Void) throws {
        // A route or rate change between choosing the input and installing
        // its listeners raised no notification. Check before reading any audio.
        guard !needsRestart else { throw RPCError(Code.deviceUnavailable, "input \(deviceID) changed while opening") }
        let format = format
        var created: AudioDeviceIOProcID?
        let status = AudioDeviceCreateIOProcIDWithBlock(&created, deviceID, queue) { _, input, time, _, _ in
            guard let buffer = AVAudioPCMBuffer(pcmFormat: format, bufferListNoCopy: input, deallocator: nil) else { return }
            deliver(buffer, time.pointee.mFlags.contains(.hostTimeValid) ? time.pointee.mHostTime : nil)
        }
        guard status == noErr, let proc = created else {
            throw RPCError(Code.deviceUnavailable, "input \(deviceID): no IOProc (\(status))")
        }
        // It reads; it plays nothing. A headset that is one device for both keeps its output to the others.
        if let why = ioProcStreamLeftOn(proc, of: deviceID, input: false) {
            // It never ran: an error leaves nothing to undo.
            _ = AudioDeviceDestroyIOProcID(deviceID, proc)
            throw RPCError(Code.deviceUnavailable, "input \(deviceID): \(why)")
        }
        let started = AudioDeviceStart(deviceID, proc)
        guard started == noErr else {
            // It never ran: an error leaves nothing to undo.
            _ = AudioDeviceDestroyIOProcID(deviceID, proc)
            throw RPCError(Code.deviceUnavailable, "input \(deviceID): its IOProc did not start (\(started))")
        }
        lock.withLock { procID = proc }
    }

    func stop() {
        let (proc, listener, moved) = lock.withLock { () -> (AudioDeviceIOProcID?, AudioObjectPropertyListenerBlock?, AudioObjectPropertyListenerBlock?) in
            defer { procID = nil; rateListener = nil; defaultListener = nil }
            return (procID, rateListener, defaultListener)
        }
        // An input that went away has stopped and lost its listeners already: these fail, and nothing is left to do.
        if let listener { _ = AudioObjectRemovePropertyListenerBlock(deviceID, &rateAddress, queue, listener) }
        if let moved { _ = AudioObjectRemovePropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &defaultAddress, queue, moved) }
        if let proc {
            _ = AudioDeviceStop(deviceID, proc)
            _ = AudioDeviceDestroyIOProcID(deviceID, proc)
        }
    }

    deinit { stop() }
}
