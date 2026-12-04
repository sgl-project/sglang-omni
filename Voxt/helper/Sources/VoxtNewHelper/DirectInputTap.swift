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
    private let queue = DispatchQueue(label: "voxtnew.capture.direct", qos: .userInteractive)
    private let lock = NSLock()
    private var procID: AudioDeviceIOProcID?
    private var rateListener: AudioObjectPropertyListenerBlock?
    private var rateAddress = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyNominalSampleRate,
                                                         mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    private var defaultListener: AudioObjectPropertyListenerBlock?
    private var defaultAddress = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDefaultInputDevice,
                                                            mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)

    /// nil when the input's format is not float PCM: the caller records
    /// through an engine, which converts. rateChanged: the input changed
    /// its rate, so the format here no longer holds (a headset going to
    /// its older call mode). defaultChanged: the Mac has another default
    /// input, which an IOProc on one device is not told otherwise.
    init?(deviceID: AudioObjectID, rateChanged: @escaping @Sendable () -> Void, defaultChanged: @escaping @Sendable () -> Void) {
        self.deviceID = deviceID
        var asbd = AudioStreamBasicDescription()
        guard property(deviceID, kAudioDevicePropertyStreamFormat, scope: kAudioObjectPropertyScopeInput, &asbd),
              let f = AVAudioFormat(streamDescription: &asbd),
              f.commonFormat == .pcmFormatFloat32, f.sampleRate > 0, f.channelCount > 0 else { return nil }
        format = f
        let rate = f.sampleRate
        let listener: AudioObjectPropertyListenerBlock = { _, _ in
            var now = 0.0
            if property(deviceID, kAudioDevicePropertyNominalSampleRate, &now), now > 0, abs(now - rate) > 1 { rateChanged() }
        }
        if AudioObjectAddPropertyListenerBlock(deviceID, &rateAddress, queue, listener) == noErr { rateListener = listener }
        let moved: AudioObjectPropertyListenerBlock = { _, _ in defaultChanged() }
        if AudioObjectAddPropertyListenerBlock(AudioObjectID(kAudioObjectSystemObject), &defaultAddress, queue, moved) == noErr { defaultListener = moved }
    }

    /// Starts the IOProc: deliver gets each buffer (valid only during the
    /// call) and its host time.
    func start(_ deliver: @escaping @Sendable (AVAudioPCMBuffer, UInt64?) -> Void) throws {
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
