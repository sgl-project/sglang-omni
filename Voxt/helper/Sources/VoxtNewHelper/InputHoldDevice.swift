import VoxtNewHelperKit
import CoreAudio
import Foundation

/// InputHold's Core Audio: one IOProc on the held input that uses none of
/// its streams, so the device keeps running and nothing is read or played.
/// The log names an input by its Core Audio number: a headset's name may be
/// a person's.
final class CoreAudioInputHold: InputHoldHardware, @unchecked Sendable {
    private let lock = NSLock()
    private var procs: [AudioObjectID: AudioDeviceIOProcID] = [:]

    func holdable(_ device: UInt32) -> Bool {
        var transport = UInt32(0)
        var rate = 0.0
        guard property(device, kAudioDevicePropertyTransportType, &transport),
              transport == kAudioDeviceTransportTypeBluetooth || transport == kAudioDeviceTransportTypeBluetoothLE,
              property(device, kAudioDevicePropertyNominalSampleRate, &rate) else { return false }
        if rate < InputHold.minimumRate { log("capture: input \(device) is not held: it runs at \(Int(rate)) Hz") }
        return rate >= InputHold.minimumRate
    }

    func start(_ device: UInt32) -> Bool {
        var created: AudioDeviceIOProcID?
        let status = AudioDeviceCreateIOProcIDWithBlock(&created, device, nil) { _, _, _, _, _ in }
        guard status == noErr, let proc = created else {
            log("capture: no IOProc to hold input \(device) (\(status))")
            return false
        }
        // An IOProc that keeps a stream would keep the microphone on: no hold then.
        if let why = ioProcStreamLeftOn(proc, of: device, input: true) ?? ioProcStreamLeftOn(proc, of: device, input: false) {
            log("capture: input \(device) is not held: \(why)")
            return destroy(proc, of: device)
        }
        let started = AudioDeviceStart(device, proc)
        guard started == noErr else {
            log("capture: input \(device) is not held: its IOProc did not start (\(started))")
            return destroy(proc, of: device)
        }
        let old = lock.withLock { () -> AudioDeviceIOProcID? in
            defer { procs[device] = proc }
            return procs[device]
        }
        // InputHold stops one before it starts another: an older one here is a mistake, and does not stay.
        if let old { end(old, of: device) }
        return true
    }

    func stop(_ device: UInt32) {
        guard let proc = lock.withLock({ procs.removeValue(forKey: device) }) else { return }
        end(proc, of: device)
    }

    private func end(_ proc: AudioDeviceIOProcID, of device: AudioObjectID) {
        // A device that went away has stopped already: these fail, and nothing is left to do.
        _ = AudioDeviceStop(device, proc)
        _ = AudioDeviceDestroyIOProcID(device, proc)
    }

    /// Removes an IOProc that never ran; false, for start to return.
    private func destroy(_ proc: AudioDeviceIOProcID, of device: AudioObjectID) -> Bool {
        // It never ran: an error leaves nothing to undo.
        _ = AudioDeviceDestroyIOProcID(device, proc)
        return false
    }
}

/// Switches every input (or output) stream of device off for proc
/// (kAudioDevicePropertyIOProcStreamUsage): nil, or why one may be
/// left on. That is when the streams cannot be counted, when Core Audio
/// refuses, and when an input has no input stream: it was just recorded
/// from, so its list was misread. An input with no output stream, or no
/// list of them, has nothing to switch off there (a headset's
/// microphone is a device of its own).
func ioProcStreamLeftOn(_ proc: AudioDeviceIOProcID, of device: AudioObjectID, input: Bool) -> String? {
    let scope = input ? kAudioObjectPropertyScopeInput : kAudioObjectPropertyScopeOutput
    let side = input ? "input" : "output"
    var streams = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams, mScope: scope,
                                             mElement: kAudioObjectPropertyElementMain)
    guard AudioObjectHasProperty(device, &streams) else { return input ? "it lists no input streams" : nil }
    var size = UInt32(0)
    let counted = AudioObjectGetPropertyDataSize(device, &streams, 0, nil, &size)
    guard counted == noErr else { return "its \(side) streams cannot be counted (\(counted))" }
    let count = Int(size) / MemoryLayout<AudioStreamID>.size
    guard count > 0 else { return input ? "it has no input stream" : nil }
    typealias Usage = AudioHardwareIOProcStreamUsage
    guard let countAt = MemoryLayout<Usage>.offset(of: \.mNumberStreams),
          let flagsAt = MemoryLayout<Usage>.offset(of: \.mStreamIsOn) else { return "the stream usage has no layout" }
    let bytes = flagsAt + count * MemoryLayout<UInt32>.size
    let usage = UnsafeMutableRawPointer.allocate(byteCount: bytes, alignment: MemoryLayout<Usage>.alignment)
    defer { usage.deallocate() }
    // Zeroed: every mStreamIsOn is 0.
    usage.initializeMemory(as: UInt8.self, repeating: 0, count: bytes)
    usage.storeBytes(of: proc, as: AudioDeviceIOProcID.self)
    usage.storeBytes(of: UInt32(count), toByteOffset: countAt, as: UInt32.self)
    var address = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyIOProcStreamUsage, mScope: scope,
                                             mElement: kAudioObjectPropertyElementMain)
    let set = AudioObjectSetPropertyData(device, &address, 0, nil, UInt32(bytes), usage)
    return set == noErr ? nil : "its \(count) \(side) stream(s) could not be switched off (\(set))"
}
