import VoxtNewHelperKit
@preconcurrency import AVFoundation
import CoreAudio
import Foundation

// Core Audio implementation for Stereo HFP warm-hold and low-latency direct
// HAL input capture. Mirrors SystemTap (SystemCapture.swift): uses
// AudioDeviceCreateIOProcIDWithBlock directly so buffers arrive every ~10 ms
// without AVAudioEngine's 100 ms tap batching or format-mismatch exceptions
// when AirPods transition between 24 kHz and 48 kHz.
//
// Logs identify Bluetooth devices by numeric AudioObjectID only, since a
// Bluetooth device name or UID may contain a person's name.

private enum BTSelector {
    static let stereoHFPSupported: AudioObjectPropertySelector = 0x7368_7370 // 'shsp'
    static let stereoHFPEnabled: AudioObjectPropertySelector = 0x7368_656E   // 'shen'
    static let bluetoothFormat: AudioObjectPropertySelector = 0x6274_666F    // 'btfo'
    static let currentProfile: AudioObjectPropertySelector = 0x6176_6370     // 'avcp'
    static let profileSCO: UInt32 = 0x7473_636F                              // 'tsco'
}

private let bluetoothFormatKey = "kBluetoothAudioDevicePropertyFormat"

/// Real Core Audio backend for `BluetoothWarmHold`.
final class CoreAudioBluetoothWarmHold: BluetoothWarmHoldHardware, @unchecked Sendable {
    private let lock = NSLock()
    private let listenerQueue = DispatchQueue(label: "voxtnew.bluetooth.alive", qos: .utility)
    private var holds: [AudioObjectID: ActiveHold] = [:]

    private struct ActiveHold {
        let procID: AudioDeviceIOProcID
        let aliveListener: AudioObjectPropertyListenerBlock?
    }

    func stereoHFPDevice(for inputID: UInt32) -> StereoHFPDevice? {
        let devID = AudioObjectID(inputID)
        var transport: UInt32 = 0
        guard property(devID, kAudioDevicePropertyTransportType, &transport),
              transport == kAudioDeviceTransportTypeBluetooth || transport == kAudioDeviceTransportTypeBluetoothLE,
              let uid = stringProperty(devID, kAudioDevicePropertyDeviceUID) else {
            return nil
        }

        // Split AirPods expose Stereo HFP capability on the paired `:output` device;
        // unified Bluetooth devices expose it directly on `devID`.
        let controlID: AudioObjectID
        if let pairedUID = pairedBluetoothOutputUID(for: uid),
           let outID = findAudioDevice(uid: pairedUID) {
            controlID = outID
        } else {
            controlID = devID
        }

        var supported: UInt32 = 0
        var enabled: UInt32 = 0
        guard property(controlID, BTSelector.stereoHFPSupported, &supported), supported == 1,
              property(controlID, BTSelector.stereoHFPEnabled, &enabled), enabled == 1,
              isPropertySettable(controlID, BTSelector.bluetoothFormat) else {
            return nil
        }

        // Never hold a device that is stuck in a degraded (<44.1 kHz) legacy HFP profile.
        var sampleRate: Float64 = 0
        if property(controlID, kAudioDevicePropertyNominalSampleRate, &sampleRate),
           sampleRate > 0, sampleRate < BluetoothWarmHold.minHighQualitySampleRate {
            return nil
        }

        return StereoHFPDevice(inputID: inputID, outputID: UInt32(controlID), uid: uid)
    }

    func isAlive(_ deviceID: UInt32) -> Bool {
        VoxtNewHelper.isAlive(AudioObjectID(deviceID))
    }

    func setBluetoothFormat(_ format: Int, on outputID: UInt32) -> Bool {
        let devID = AudioObjectID(outputID)
        let savedVolume = format == 1 ? outputVolumeBeforeSCOSwitch(devID) : nil

        var addr = AudioObjectPropertyAddress(mSelector: BTSelector.bluetoothFormat,
                                              mScope: kAudioObjectPropertyScopeGlobal,
                                              mElement: kAudioObjectPropertyElementMain)
        let dict = [bluetoothFormatKey: NSNumber(value: format)] as CFDictionary
        var ref: Unmanaged<CFDictionary>? = Unmanaged.passUnretained(dict)
        let status = withUnsafeMutablePointer(to: &ref) {
            AudioObjectSetPropertyData(devID, &addr, 0, nil, UInt32(MemoryLayout<CFDictionary>.size), $0)
        }
        if status != noErr {
            log("bluetooth: set btfo=\(format) on device \(outputID) failed (\(status))")
            return false
        }
        if let savedVolume {
            syncOutputVolumeIfNeeded(devID, target: savedVolume)
        }
        return true
    }

    func startZeroStreamHold(on inputID: UInt32, onDeviceGone: @escaping @Sendable () -> Void) -> Bool {
        let devID = AudioObjectID(inputID)
        var procID: AudioDeviceIOProcID?
        let createStatus = AudioDeviceCreateIOProcIDWithBlock(&procID, devID, nil) { _, _, _, _, _ in }
        guard createStatus == noErr, let proc = procID else {
            log("bluetooth: warm-hold CreateIOProc failed on device \(inputID) (\(createStatus))")
            return false
        }

        // Disable every stream in this IOProc's stream usage so Core Audio keeps
        // the transport warm while audiomxd reports isRecording = false (no orange indicator).
        disableAllStreams(proc, on: devID, scope: kAudioObjectPropertyScopeInput)
        disableAllStreams(proc, on: devID, scope: kAudioObjectPropertyScopeOutput)

        let startStatus = AudioDeviceStart(devID, proc)
        guard startStatus == noErr else {
            log("bluetooth: warm-hold AudioDeviceStart failed on device \(inputID) (\(startStatus))")
            AudioDeviceDestroyIOProcID(devID, proc)
            return false
        }

        var aliveAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyDeviceIsAlive,
                                                   mScope: kAudioObjectPropertyScopeGlobal,
                                                   mElement: kAudioObjectPropertyElementMain)
        let listener: AudioObjectPropertyListenerBlock = { _, _ in
            if !VoxtNewHelper.isAlive(devID) {
                DispatchQueue.global(qos: .utility).async { onDeviceGone() }
            }
        }
        let listenStatus = AudioObjectAddPropertyListenerBlock(devID, &aliveAddr, listenerQueue, listener)
        let registered: AudioObjectPropertyListenerBlock? = listenStatus == noErr ? listener : nil

        let previous = lock.withLock { () -> ActiveHold? in
            let old = holds[devID]
            holds[devID] = ActiveHold(procID: proc, aliveListener: registered)
            return old
        }
        if let previous { teardownHold(previous, on: devID) }
        return true
    }

    func stopZeroStreamHold(on inputID: UInt32) {
        let devID = AudioObjectID(inputID)
        guard let active = lock.withLock({ holds.removeValue(forKey: devID) }) else { return }
        teardownHold(active, on: devID)
    }

    func setSleepingIsAllowed(_ allowed: Bool) {
        var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertySleepingIsAllowed,
                                              mScope: kAudioObjectPropertyScopeGlobal,
                                              mElement: kAudioObjectPropertyElementMain)
        var value: UInt32 = allowed ? 1 : 0
        let status = AudioObjectSetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr,
                                                0, nil, UInt32(MemoryLayout<UInt32>.size), &value)
        if status != noErr {
            log("bluetooth: set SleepingIsAllowed=\(allowed) failed (\(status))")
        }
    }

    private func teardownHold(_ hold: ActiveHold, on devID: AudioObjectID) {
        if let listener = hold.aliveListener {
            var aliveAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyDeviceIsAlive,
                                                       mScope: kAudioObjectPropertyScopeGlobal,
                                                       mElement: kAudioObjectPropertyElementMain)
            AudioObjectRemovePropertyListenerBlock(devID, &aliveAddr, listenerQueue, listener)
        }
        AudioDeviceStop(devID, hold.procID)
        AudioDeviceDestroyIOProcID(devID, hold.procID)
    }

    private func disableAllStreams(_ proc: AudioDeviceIOProcID, on devID: AudioObjectID, scope: AudioObjectPropertyScope) {
        var streamsAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyStreams,
                                                     mScope: scope,
                                                     mElement: kAudioObjectPropertyElementMain)
        var size: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(devID, &streamsAddr, 0, nil, &size) == noErr,
              size >= UInt32(MemoryLayout<AudioStreamID>.size) else { return }
        let count = Int(size) / MemoryLayout<AudioStreamID>.size
        guard let streamIsOnOffset = MemoryLayout<AudioHardwareIOProcStreamUsage>.offset(of: \.mStreamIsOn) else { return }
        let totalBytes = streamIsOnOffset + count * MemoryLayout<UInt32>.size
        let raw = UnsafeMutableRawPointer.allocate(byteCount: totalBytes,
                                                   alignment: MemoryLayout<AudioHardwareIOProcStreamUsage>.alignment)
        defer { raw.deallocate() }
        raw.initializeMemory(as: UInt8.self, repeating: 0, count: totalBytes)
        raw.storeBytes(of: proc, as: AudioDeviceIOProcID.self)
        raw.storeBytes(of: UInt32(count), toByteOffset: MemoryLayout<AudioDeviceIOProcID>.size, as: UInt32.self)
        var usageAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyIOProcStreamUsage,
                                                   mScope: scope,
                                                   mElement: kAudioObjectPropertyElementMain)
        let status = AudioObjectSetPropertyData(devID, &usageAddr, 0, nil, UInt32(totalBytes), raw)
        if status != noErr {
            log("bluetooth: set IOProcStreamUsage failed on device \(devID) (\(status))")
        }
    }

    private func outputVolumeBeforeSCOSwitch(_ devID: AudioObjectID) -> Float32? {
        var profile: UInt32 = 0
        guard property(devID, BTSelector.currentProfile, &profile),
              profile != BTSelector.profileSCO else { return nil }
        return readOutputScalarVolume(devID)
    }

    private func syncOutputVolumeIfNeeded(_ devID: AudioObjectID, target: Float32) {
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 0.15) {
            guard VoxtNewHelper.isAlive(devID),
                  let current = readOutputScalarVolume(devID),
                  abs(current - target) > 0.05 else { return }
            var addr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyVolumeScalar,
                                                  mScope: kAudioObjectPropertyScopeOutput,
                                                  mElement: kAudioObjectPropertyElementMain)
            var settable: DarwinBoolean = false
            guard AudioObjectHasProperty(devID, &addr),
                  AudioObjectIsPropertySettable(devID, &addr, &settable) == noErr,
                  settable.boolValue else { return }
            var v = target
            _ = AudioObjectSetPropertyData(devID, &addr, 0, nil, UInt32(MemoryLayout<Float32>.size), &v)
        }
    }
}

/// Low-latency Core Audio HAL input tap for Stereo HFP Bluetooth devices.
/// Delivers device buffers directly to `CaptureRun.receive`, avoiding both
/// `AVAudioEngine.installTap`'s 100 ms batching and its format-mismatch
/// exception during 24 kHz -> 48 kHz transitions.
final class DirectInputTap: @unchecked Sendable {
    let deviceID: AudioObjectID
    let format: AVAudioFormat
    private let queue = DispatchQueue(label: "voxtnew.capture.bluetooth", qos: .userInteractive)
    private let lock = NSLock()
    private var procID: AudioDeviceIOProcID?
    private var rateListener: AudioObjectPropertyListenerBlock?
    private var rateAddress = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyNominalSampleRate,
                                                         mScope: kAudioObjectPropertyScopeGlobal,
                                                         mElement: kAudioObjectPropertyElementMain)

    /// Opens a direct HAL input tap on `deviceID`. Returns nil when the device's
    /// virtual input format is not Float32 PCM (caller falls back to AVAudioEngine).
    init?(deviceID: AudioObjectID, waitForHighRate: Bool, rateChanged: @escaping @Sendable () -> Void) {
        self.deviceID = deviceID
        if waitForHighRate {
            Self.waitForStereoHFPRate(on: deviceID, timeout: 0.25)
        }
        var asbd = AudioStreamBasicDescription()
        guard property(deviceID, kAudioDevicePropertyStreamFormat, scope: kAudioObjectPropertyScopeInput, &asbd),
              let fmt = AVAudioFormat(streamDescription: &asbd),
              fmt.commonFormat == .pcmFormatFloat32,
              fmt.sampleRate > 0, fmt.channelCount > 0 else {
            return nil
        }
        format = fmt
        let expectedRate = fmt.sampleRate
        let listener: AudioObjectPropertyListenerBlock = { [weak self] _, _ in
            guard self != nil else { return }
            var now = 0.0
            if property(deviceID, kAudioDevicePropertyNominalSampleRate, &now),
               now > 0, abs(now - expectedRate) > 1.0 {
                rateChanged()
            }
        }
        if AudioObjectAddPropertyListenerBlock(deviceID, &rateAddress, queue, listener) == noErr {
            rateListener = listener
        }
    }

    func start(_ deliver: @escaping @Sendable (AVAudioPCMBuffer, UInt64?) -> Void) throws {
        let fmt = format
        var id: AudioDeviceIOProcID?
        let createStatus = AudioDeviceCreateIOProcIDWithBlock(&id, deviceID, queue) { _, input, inputTime, _, _ in
            let host = inputTime.pointee.mFlags.contains(.hostTimeValid) ? inputTime.pointee.mHostTime : nil
            if let buffer = AVAudioPCMBuffer(pcmFormat: fmt, bufferListNoCopy: input, deallocator: nil) {
                deliver(buffer, host)
            }
        }
        guard createStatus == noErr, let proc = id else {
            throw RPCError(Code.deviceUnavailable, "\(deviceName(deviceID)) could not create IOProc (\(createStatus))")
        }
        lock.withLock { procID = proc }
        let startStatus = AudioDeviceStart(deviceID, proc)
        guard startStatus == noErr else {
            lock.withLock { procID = nil }
            AudioDeviceDestroyIOProcID(deviceID, proc)
            throw RPCError(Code.deviceUnavailable, "\(deviceName(deviceID)) did not start (\(startStatus))")
        }
    }

    func stop() {
        let (proc, listener) = lock.withLock { () -> (AudioDeviceIOProcID?, AudioObjectPropertyListenerBlock?) in
            let p = procID
            let l = rateListener
            procID = nil
            rateListener = nil
            return (p, l)
        }
        if let listener {
            AudioObjectRemovePropertyListenerBlock(deviceID, &rateAddress, queue, listener)
        }
        if let proc {
            AudioDeviceStop(deviceID, proc)
            AudioDeviceDestroyIOProcID(deviceID, proc)
        }
    }

    deinit { stop() }

    /// After requesting `btfo = 1` from A2DP (`tacl`), macOS switches the input
    /// sample rate from 24 kHz to 48 kHz in ~100 ms. Waiting briefly lets us
    /// configure the resampler directly at 48 kHz with no mid-stream restart.
    private static func waitForStereoHFPRate(on deviceID: AudioObjectID, timeout: TimeInterval) {
        var rate = 0.0
        guard property(deviceID, kAudioDevicePropertyNominalSampleRate, &rate),
              rate < BluetoothWarmHold.minHighQualitySampleRate else { return }

        let sem = DispatchSemaphore(value: 0)
        let q = DispatchQueue(label: "voxtnew.bluetooth.ratewait", qos: .userInteractive)
        var addr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyNominalSampleRate,
                                              mScope: kAudioObjectPropertyScopeGlobal,
                                              mElement: kAudioObjectPropertyElementMain)
        let listener: AudioObjectPropertyListenerBlock = { _, _ in
            var now = 0.0
            if property(deviceID, kAudioDevicePropertyNominalSampleRate, &now),
               now >= BluetoothWarmHold.minHighQualitySampleRate {
                sem.signal()
            }
        }
        let added = AudioObjectAddPropertyListenerBlock(deviceID, &addr, q, listener) == noErr
        defer {
            if added { AudioObjectRemovePropertyListenerBlock(deviceID, &addr, q, listener) }
        }
        if property(deviceID, kAudioDevicePropertyNominalSampleRate, &rate),
           rate >= BluetoothWarmHold.minHighQualitySampleRate {
            return
        }
        _ = sem.wait(timeout: .now() + timeout)
    }
}

private func findAudioDevice(uid: String) -> AudioObjectID? {
    var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices,
                                          mScope: kAudioObjectPropertyScopeGlobal,
                                          mElement: kAudioObjectPropertyElementMain)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size) == noErr,
          size > 0 else { return nil }
    var ids = [AudioObjectID](repeating: 0, count: Int(size) / MemoryLayout<AudioObjectID>.size)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &ids) == noErr else { return nil }
    return ids.first { stringProperty($0, kAudioDevicePropertyDeviceUID) == uid }
}

private func isPropertySettable(_ object: AudioObjectID, _ selector: AudioObjectPropertySelector,
                                scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal) -> Bool {
    var addr = AudioObjectPropertyAddress(mSelector: selector, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    guard AudioObjectHasProperty(object, &addr) else { return false }
    var settable: DarwinBoolean = false
    return AudioObjectIsPropertySettable(object, &addr, &settable) == noErr && settable.boolValue
}

private func readOutputScalarVolume(_ devID: AudioObjectID) -> Float32? {
    var v: Float32 = 0
    var mainAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyVolumeScalar,
                                              mScope: kAudioObjectPropertyScopeOutput,
                                              mElement: kAudioObjectPropertyElementMain)
    var sz = UInt32(MemoryLayout<Float32>.size)
    if AudioObjectGetPropertyData(devID, &mainAddr, 0, nil, &sz, &v) == noErr {
        return v
    }
    var sum: Float32 = 0
    var count = 0
    for ch: UInt32 in [1, 2] {
        var chAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyVolumeScalar,
                                                mScope: kAudioObjectPropertyScopeOutput,
                                                mElement: ch)
        sz = UInt32(MemoryLayout<Float32>.size)
        if AudioObjectGetPropertyData(devID, &chAddr, 0, nil, &sz, &v) == noErr {
            sum += v
            count += 1
        }
    }
    return count > 0 ? sum / Float32(count) : nil
}
