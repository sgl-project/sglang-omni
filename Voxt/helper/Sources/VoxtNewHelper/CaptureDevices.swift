import VoxtNewHelperKit
import CoreAudio
import Foundation

// The Mac's audio inputs, from Core Audio: capture.devices lists them
// (the default first, with the transport kind), findDevice finds one by
// its UID for capture.start, isAlive tells a connected one from a gone
// one. cpuSeconds is a recording's CPU use, for its log line.

// MARK: Devices (Core Audio)

func property<T>(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector,
                         scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal, _ value: inout T) -> Bool {
    var address = AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    var size = UInt32(MemoryLayout<T>.size)
    return withUnsafeMutablePointer(to: &value) { AudioObjectGetPropertyData(object, &address, 0, nil, &size, $0) } == noErr
}

func stringProperty(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector) -> String? {
    var address = AudioObjectPropertyAddress(mSelector: selector, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
    let value = UnsafeMutablePointer<Unmanaged<CFString>?>.allocate(capacity: 1)
    defer { value.deallocate() }
    value.initialize(to: nil)
    guard AudioObjectGetPropertyData(object, &address, 0, nil, &size, value) == noErr, let s = value.pointee?.takeRetainedValue() else { return nil }
    return s as String
}

/// How long sound takes between a device's time stamps and the air, in ms:
/// device latency + safety offset + first stream's latency, plus the IO
/// buffer for an output (written a buffer ahead). 0 when unknown or past
/// maxIOLatencyMs. It queries Core Audio: call it outside the locks the IO
/// thread takes.
func ioLatencyMs(_ device: AudioObjectID, input: Bool) -> Double {
    let scope = input ? kAudioDevicePropertyScopeInput : kAudioDevicePropertyScopeOutput
    var rate = 0.0
    guard property(device, kAudioDevicePropertyNominalSampleRate, &rate), rate > 0 else { return 0 }
    var latency: UInt32 = 0, safety: UInt32 = 0, buffer: UInt32 = 0, streamLatency: UInt32 = 0
    _ = property(device, kAudioDevicePropertyLatency, scope: scope, &latency)
    _ = property(device, kAudioDevicePropertySafetyOffset, scope: scope, &safety)
    if !input { _ = property(device, kAudioDevicePropertyBufferFrameSize, &buffer) }
    if let stream = objectList(device, kAudioDevicePropertyStreams, scope: scope).first {
        _ = property(stream, kAudioStreamPropertyLatency, &streamLatency)
    }
    let ms = (Double(latency) + Double(safety) + Double(buffer) + Double(streamLatency)) * 1000 / rate
    return ms <= maxIOLatencyMs ? ms : 0
}

/// Past this a reported latency is a driver's mistake (AirPlay's is about 2 s).
private let maxIOLatencyMs = 5000.0

func objectList(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector, scope: AudioObjectPropertyScope) -> [AudioObjectID] {
    var address = AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(object, &address, 0, nil, &size) == noErr else { return [] }
    var ids = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
    guard !ids.isEmpty, AudioObjectGetPropertyData(object, &address, 0, nil, &size, &ids) == noErr else { return [] }
    return Array(ids.prefix(Int(size) / MemoryLayout<AudioObjectID>.size))
}

private func inputChannelCount(_ device: AudioObjectID) -> Int {
    var address = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreamConfiguration,
                                             mScope: kAudioDevicePropertyScopeInput, mElement: kAudioObjectPropertyElementMain)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(device, &address, 0, nil, &size) == noErr, size > 0 else { return 0 }
    let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(size), alignment: MemoryLayout<AudioBufferList>.alignment)
    defer { raw.deallocate() }
    guard AudioObjectGetPropertyData(device, &address, 0, nil, &size, raw) == noErr else { return 0 }
    let list = UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self))
    return list.reduce(0) { $0 + Int($1.mNumberChannels) }
}

private func transportName(_ t: UInt32) -> String? {
    switch t {
    case kAudioDeviceTransportTypeBuiltIn: "builtin"
    case kAudioDeviceTransportTypeUSB: "usb"
    case kAudioDeviceTransportTypeBluetooth, kAudioDeviceTransportTypeBluetoothLE: "bluetooth"
    case kAudioDeviceTransportTypeAggregate, kAudioDeviceTransportTypeAutoAggregate: "aggregate"
    case kAudioDeviceTransportTypeVirtual: "virtual"
    case kAudioDeviceTransportTypeContinuityCaptureWired, kAudioDeviceTransportTypeContinuityCaptureWireless: "continuity"
    default: nil
    }
}

func inputDeviceIDs() -> (all: [AudioObjectID], defaultID: AudioObjectID) {
    var address = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices,
                                             mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    var size: UInt32 = 0
    var ids: [AudioObjectID] = []
    if AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size) == noErr {
        ids = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
        AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &ids)
    }
    var def = AudioObjectID(0)
    _ = property(AudioObjectID(kAudioObjectSystemObject), kAudioHardwarePropertyDefaultInputDevice, &def)
    return (ids.filter { inputChannelCount($0) > 0 }, def)
}

/// The audio inputs, the default one first.
func captureDevices() -> [CaptureDevice] {
    let (ids, def) = inputDeviceIDs()
    var out: [CaptureDevice] = []
    for id in ids {
        guard let uid = stringProperty(id, kAudioDevicePropertyDeviceUID) else { continue }
        var rate = Float64(0)
        _ = property(id, kAudioDevicePropertyNominalSampleRate, &rate)
        var transport = UInt32(0)
        _ = property(id, kAudioDevicePropertyTransportType, &transport)
        out.append(CaptureDevice(id: uid, name: stringProperty(id, kAudioObjectPropertyName) ?? uid,
                                 channels: inputChannelCount(id), sampleRate: Int(rate), default: id == def,
                                 transport: transportName(transport)))
    }
    return out.sorted { $0.default && !$1.default }
}

func findDevice(uid: String) -> AudioObjectID? {
    inputDeviceIDs().all.first { stringProperty($0, kAudioDevicePropertyDeviceUID) == uid }
}

func isBluetoothDevice(_ device: AudioObjectID) -> Bool {
    var transport = UInt32(0)
    return property(device, kAudioDevicePropertyTransportType, &transport) && transportName(transport) == "bluetooth"
}

func nominalSampleRate(_ device: AudioObjectID) -> Double {
    var rate = 0.0
    return property(device, kAudioDevicePropertyNominalSampleRate, &rate) ? rate : 0
}

// The default engine can open call audio on both Bluetooth devices and deliver silence.
func trySplitBluetoothInput(_ device: AudioObjectID, chosenUID: String?, defaultInput: AudioObjectID,
                            restarting: Bool, isBluetooth: (AudioObjectID) -> Bool = isBluetoothDevice,
                            sampleRate: (AudioObjectID) -> Double = nominalSampleRate,
                            output: () -> (id: AudioObjectID, uid: String)? = defaultOutput,
                            start: () -> Bool) -> Bool {
    guard !restarting, device == defaultInput, let chosenUID, chosenUID.hasSuffix(":input"), isBluetooth(device),
          (8000..<InputHold.minimumRate).contains(sampleRate(device)),
          let speaker = output(), speaker.id != device, isBluetooth(speaker.id),
          speaker.uid.hasSuffix(":output") else { return false }
    let source = chosenUID.dropLast(":input".count)
    let sink = speaker.uid.dropLast(":output".count)
    return !source.isEmpty && !sink.isEmpty && source != sink && start()
}

func deviceName(_ id: AudioObjectID) -> String {
    stringProperty(id, kAudioObjectPropertyName) ?? stringProperty(id, kAudioDevicePropertyDeviceUID) ?? "input \(id)"
}

func isAlive(_ id: AudioObjectID) -> Bool {
    var alive = UInt32(0)
    return property(id, kAudioDevicePropertyDeviceIsAlive, &alive) && alive != 0
}

/// CPU time of the process, in seconds.
func cpuSeconds() -> Double {
    var u = rusage()
    getrusage(RUSAGE_SELF, &u)
    func s(_ tv: timeval) -> Double { Double(tv.tv_sec) + Double(tv.tv_usec) / 1e6 }
    return s(u.ru_utime) + s(u.ru_stime)
}
