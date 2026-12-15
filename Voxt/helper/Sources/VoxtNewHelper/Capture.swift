import AppKit
import VoxtNewHelperKit
@preconcurrency import AVFoundation
import CoreAudio
import Foundation

// Microphone capture for a session: AVAudioEngine's input, downmixed to
// mono, resampled (AVAudioConverter, one per engine so the resampler's
// state carries over) to the asked rate and cut into capture.pcm frames
// (PCM16 LE) with capture.level about 20 times a second (PCMFramer).
//
// capture.start is a job: capture.started at the first audio, then the
// frames, and its answer when it ends; capture.stop flushes the queued
// audio and the partial last frame before the job answers.
//
// - Devices are tried in the user's order (Core Audio UIDs), then the
//   default input (fellBack).
// - Engines that deliver no audio are limited (Voxt's lesson: Bluetooth
//   and some USB inputs start without a single callback; a chosen input
//   can also keep reconfiguring itself before any buffer arrives): the
//   watchdog rebuilds an engine silent for 1.2 s, and a rebuilt engine
//   that was silent counts the same (NoAudioEscalation). The second
//   silent engine starts on the default input, a third ends the job (an
//   error when no audio came at all); an engine with audio resets it.
// - A configuration change rebuilds a stopped engine or follows a new
//   default input. An input going away moves the recording to the
//   next of devices still connected, else the default input (deviceLost;
//   the default input follows the new default); none left ends it.
// - Tests only: VOXTNEW_HELPER_CAPTURE_FILE names an audio file that
//   stands in for the microphone (CaptureFileConfig): the same conversion,
//   framing, notifications and endings, at a microphone's pace, without
//   asking for the microphone. capture.system: SystemCapture.swift.

// MARK: Capture

/// Runs one capture.start and one capture.system at a time.
final class CaptureManager: @unchecked Sendable {
    let out: Writer
    /// The test-only file inputs (VOXTNEW_HELPER_CAPTURE_FILE,
    /// VOXTNEW_HELPER_SYSTEM_FILE), else nil.
    let file: CaptureFileConfig?
    let systemFile: CaptureFileConfig?
    private let lock = NSLock()
    private var runs = CaptureSlots<CaptureRun>()
    /// The input the last recording left running (ParkedInput).
    private let warm = WarmInput()
    /// The Bluetooth input kept running after a recording (holdSeconds).
    private let hold = InputHold(hardware: CoreAudioInputHold())

    init(out: Writer, environment env: [String: String] = ProcessInfo.processInfo.environment) {
        self.out = out
        file = CaptureFileConfig.from(environment: env)
        systemFile = CaptureFileConfig.system(from: env)
        if let file { log("capture reads \(file.path) at \(file.speed)× instead of the microphone (\(CaptureFileConfig.fileVariable): tests only)") }
        if let systemFile { log("capture.system reads \(systemFile.path) instead of the system's sound (\(CaptureFileConfig.systemFileVariable): tests only)") }
        // Nothing is held through a sleep: the next recording starts as the first one does.
        let hold = hold
        DispatchQueue.main.async {
            NSWorkspace.shared.notificationCenter.addObserver(forName: NSWorkspace.willSleepNotification, object: nil, queue: nil) { _ in
                hold.release()
            }
        }
    }

    /// Starts the capture.start job, or capture.system's (system): the run
    /// answers it when it ends.
    /// exclude (capture.others): the bundle ids whose sound the tap leaves
    /// out; the run then sends levels only.
    func start(job: String, _ p: CaptureParams, system: Bool = false, exclude: [String] = [], clock: RequestClock) async throws {
        if file == nil && !system {
            switch AVCaptureDevice.authorizationStatus(for: .audio) {
            case .authorized: break
            case .notDetermined:
                if !(await AVCaptureDevice.requestAccess(for: .audio)) {
                    throw RPCError.denied(PermissionName.microphone, "VoxtNew may not use the microphone")
                }
            default:
                throw RPCError.denied(PermissionName.microphone, "VoxtNew may not use the microphone")
            }
        }
        let r: CaptureRun = try lock.withLock {
            let others = system && !exclude.isEmpty
            let r = CaptureRun(out: out, job: job, params: p, system: system, exclude: others ? exclude : [],
                               file: others ? nil : system ? systemFile : file, warm: warm, hold: hold, t0: clock.received) { [weak self] ended in
                self?.lock.withLock { self?.runs.release(ended) }
            }
            try runs.claim(others ? Method.captureOthers : system ? Method.captureSystem : Method.captureStart, job: job, r)
            return r
        }
        do {
            try r.begin()
        } catch {
            // A concurrent stop or cancel already owns the job's answer.
            guard r.markEnded() else { return }
            lock.withLock { runs.release(r) }
            throw error
        }
    }

    /// Ends the job's recording (it answers first); false when not running.
    func stop(job: String) -> Bool {
        guard let r = lock.withLock({ runs.run(job: job) }) else { return false }
        return r.finish(reason: CaptureReason.stopped)
    }

    /// Discards the job's recording (it answers cancelled first).
    func cancel(job: String) -> Bool {
        guard let r = lock.withLock({ runs.run(job: job) }) else { return false }
        return r.cancel()
    }

    /// The helper exits: nothing is kept for a next recording.
    func cancelAll() {
        for r in lock.withLock({ runs.all }) { _ = r.cancel(park: false) }
        hold.release()
    }
}

/// Holds the engine kept ready for the next recording (ParkedInput):
/// stopped and prepared, so the microphone is off until it starts.
final class WarmInput: @unchecked Sendable {
    private let lock = NSLock()
    private var engine: AVAudioEngine?
    private var parked: ParkedInput?
    private var observer: NSObjectProtocol?

    /// Stops e (the input closes) and keeps it prepared for device.
    func park(_ e: AVAudioEngine, device: AudioObjectID, bound: Bool) {
        e.stop()
        e.prepare()
        let o = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: e, queue: nil) { [weak self] _ in
            self?.drop(e)
            // Not released inside its own notification (AVAudioEngine.h): retire keeps it.
            WarmInput.retire(e)
        }
        let (old, oldObserver): (AVAudioEngine?, NSObjectProtocol?) = lock.withLock {
            let r = (engine, observer)
            engine = e
            parked = ParkedInput(device: device, bound: bound)
            observer = o
            return r
        }
        if let oldObserver { NotificationCenter.default.removeObserver(oldObserver) }
        if let old, old !== e { WarmInput.retire(old) }
    }

    /// The ready engine for device, bound or not, else nil (and the
    /// parked one, if any, is let go).
    func take(device: AudioObjectID, bound: Bool) -> AVAudioEngine? {
        let (e, p, o): (AVAudioEngine?, ParkedInput?, NSObjectProtocol?) = lock.withLock {
            let r = (engine, parked, observer)
            engine = nil
            parked = nil
            observer = nil
            return r
        }
        if let o { NotificationCenter.default.removeObserver(o) }
        guard let e, let p else { return nil }
        if p.serves(device: device, bound: bound) { return e }
        WarmInput.retire(e)
        return nil
    }

    /// Lets go of an engine that is no longer kept: released 3 s later on
    /// another queue, not reset. A kept engine follows the default input, so
    /// it goes stale exactly when the inputs change. Resetting or releasing it
    /// then, on the capture queue while the next source opens, held the next
    /// engine's inputNode for more than 20 s (AirPods: the default input
    /// changed during a direct read, docs/manual-test.md 9.3c), and releasing it
    /// inside its own configuration-change notification can deadlock
    /// (AVAudioEngine.h). The release is not waited for.
    static func retire(_ e: AVAudioEngine) {
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 3) { withExtendedLifetime(e) {} }
    }

    /// A configuration change (a new default input, a device gone) makes
    /// the prepared engine stale.
    private func drop(_ e: AVAudioEngine) {
        let o: NSObjectProtocol? = lock.withLock {
            guard engine === e else { return nil }
            let o = observer
            engine = nil
            parked = nil
            observer = nil
            return o
        }
        if let o { NotificationCenter.default.removeObserver(o) }
    }
}

/// An input to try: a chosen device, or the default input (id nil).
private struct Candidate {
    var uid: String?
}

/// One recording, possibly over several engines (restarts).
final class CaptureRun: @unchecked Sendable {
    let out: Writer
    let job: String
    let params: CaptureParams
    /// capture.system: the default output's tap (SystemTap) instead of an engine.
    let system: Bool
    /// capture.others: the apps the tap leaves out (non-empty only then);
    /// the run sends capture.level and no capture.pcm.
    let exclude: [String]
    let file: CaptureFileConfig?
    /// Where a stopped microphone engine stays ready for the next one.
    let warm: WarmInput?
    /// Where a Bluetooth input stays running after a stop (holdSeconds).
    let hold: InputHold?
    let onEnd: (CaptureRun) -> Void
    private let rate: Int
    private let maxSamples: Int?
    private let queue = DispatchQueue(label: "voxtnew.capture", qos: .userInteractive)
    private let lock = NSLock()

    private var engine: AVAudioEngine?
    /// A held input read through its own IOProc, instead of an engine.
    private var directTap: DirectInputTap?
    /// Whether directTap reads a held input (InputHold.claim) rather than one taken over after a change.
    private var directHeld = false
    private var tap: SystemTap?
    private var deviceID: AudioObjectID = 0
    private var deviceUID = ""
    private var usingDefault = true
    /// The engine is bound to deviceID (CurrentDevice); an unbound one
    /// follows the default input.
    private var bound = false
    private var fellBack = false
    private var fallbackReason: String?
    private var resampler: MonoResampler?
    private var inputFormat: AVAudioFormat?
    private var framer: PCMFramer
    /// The converted stream's (framer's count) capture times, from the
    /// buffers' time stamps. On the queue.
    private var host: HostAnchor
    /// Added to the device's host times so they say when the sound was in
    /// the air: minus the input's latency, plus the output's for the tap.
    /// Under lock.
    private var hostShiftMs = 0.0
    // The native system tap may produce no callbacks while the output is idle.
    // Both are owned by the capture queue.
    private var systemClock: SystemCaptureClock?
    private var systemSilenceTimer: DispatchSourceTimer?
    private static let silence = [Float](repeating: 0, count: 1024)
    /// The file input's name and its pacing timer (tests only).
    private var sourceName: String?
    private var fileTimer: DispatchSourceTimer?
    private var generation = 0
    private var callbacksThisEngine = 0
    private var restarts = 0
    private var escalation = NoAudioEscalation()
    private var ended = false
    private var startedSent = false
    private var frames = 0
    private var peak: Double = -120
    private let t0: Double
    private var firstFrameMs: Double?
    private let cpu0 = cpuSeconds()
    private var configObserver: NSObjectProtocol?
    private var watcher: DispatchSourceTimer?
    /// capture.others: the excluded apps' PIDs the current tap leaves out.
    /// Under lock.
    private var excludedPIDs: [Int32] = []

    init(out: Writer, job: String, params: CaptureParams, system: Bool, exclude: [String] = [], file: CaptureFileConfig?, warm: WarmInput? = nil, hold: InputHold? = nil, t0: Double,
         onEnd: @escaping (CaptureRun) -> Void) {
        self.out = out
        self.job = job
        self.params = params
        self.system = system
        self.exclude = exclude
        self.file = file
        self.warm = system || file != nil ? nil : warm
        self.hold = system || file != nil ? nil : hold
        self.t0 = t0
        self.onEnd = onEnd
        rate = max(8000, params.sampleRate ?? 16000)
        framer = PCMFramer(sampleRate: rate, frameMs: params.frameMs ?? 100, levelHz: params.levelHz ?? 20)
        host = HostAnchor(sampleRate: rate)
        if let m = params.maxSeconds, m > 0 { maxSamples = Int(m * Double(rate)) } else { maxSamples = nil }
    }

    /// Starts on the first device that starts, else the default input.
    func begin() throws {
        if let file {
            return try queue.sync {
                guard !isEnded else { return }
                try startFile(file)
            }
        }
        if system {
            return try queue.sync {
                guard !isEnded else { return }
                try startSystem()
                let now = monotonicMs()
                systemClock = SystemCaptureClock(sampleRate: rate, startedAt: now)
                // The silence padded before the tap's first buffer is timed from here.
                host.set(AVAudioTime.seconds(forHostTime: mach_absolute_time()) * 1000 + lock.withLock { hostShiftMs }, at: 0)
                sendStarted(at: now)
                startSystemSilenceTimer()
            }
        }
        try beginMicrophone(open: { try self.startEngine(uid: $0) })
    }

    private var isEnded: Bool { lock.withLock { ended } }

    /// Opens each preferred input in turn, then the default. Source changes and
    /// teardown share the queue so a stopped job cannot open a mic for the next job.
    func beginMicrophone(open: (String?) throws -> Void) throws {
        try queue.sync {
            var reasons: [String] = []
            let chosen = (params.devices ?? []).filter { !$0.isEmpty }.map(Optional.some)
            for uid in chosen + [nil] {
                guard !isEnded else { return }
                if uid == nil && !reasons.isEmpty {
                    lock.withLock {
                        fellBack = true
                        fallbackReason = reasons.joined(separator: "; ")
                    }
                }
                do {
                    try open(uid)
                } catch {
                    reasons.append(errorMessage(error))
                    continue
                }
                guard !isEnded else { return }
                if uid == nil && !reasons.isEmpty {
                    out.logLine("warning", "capture: \(reasons.joined(separator: "; ")): recording from the default input", job: job)
                }
                startWatchers()
                return
            }
            hold?.release()
            guard !isEnded else { return }
            throw RPCError(Code.deviceUnavailable, "No input could start: " + reasons.joined(separator: "; "),
                           data: .object(["device": .string(params.devices?.first ?? "default")]))
        }
    }

    /// Builds and starts an engine on uid (nil: the default input), or reads
    /// it directly: a held input, or any input right after one was let go.
    /// directNext: a direct read was just stopped by a change of input.
    private func startEngine(uid: String?, directNext: Bool = false) throws {
        guard !isEnded else {
            // A configuration change may have kept a hold for this rebuild.
            hold?.release()
            return
        }
        let (ids, def) = inputDeviceIDs()
        let device: AudioObjectID
        if let uid {
            guard let id = findDevice(uid: uid) else { throw RPCError(Code.deviceUnavailable, "input \(uid) not found") }
            device = id
        } else {
            guard def != 0, ids.contains(def) else { throw RPCError(Code.deviceUnavailable, "no default input") }
            device = def
        }
        let bind = uid != nil && bindsChosenInput(device, defaultInput: def)
        // Inputs are still changing right after a hold or a direct read is let go. An engine built
        // then stayed in inputNode for more than 20 s, or raised in installTap (AirPods, default
        // input switched during a direct read, docs/manual-test.md 9.3c), so the next input is read
        // through an IOProc as well when it allows.
        let leaving = directNext || hold?.held != nil
        if let hold, hold.claim(UInt32(device)) {
            if startDirect(device, onDefault: uid == nil, bind: bind, held: true) { return }
            // Release before building any engine: a held AirPods IOProc can stall inputNode.
            // Resolve the input again in case the default changed while the direct open failed.
            hold.release()
            return try startEngine(uid: uid)
        }
        guard !isEnded else { return }
        if leaving {
            if startDirect(device, onDefault: uid == nil, bind: bind, held: false) { return }
            log("capture: input \(device) cannot be read directly after a change: recording through an engine")
        }
        let reused = warm?.take(device: device, bound: bind)
        let engine = reused ?? AVAudioEngine()
        let input = engine.inputNode
        if reused == nil, bind, let unit = input.audioUnit {
            var id = device
            let status = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                              &id, UInt32(MemoryLayout<AudioObjectID>.size))
            if status != noErr { throw RPCError(Code.deviceUnavailable, "\(deviceName(device)) cannot be selected (\(status))") }
        }
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw RPCError(Code.deviceUnavailable, "\(deviceName(device)) has no usable format")
        }
        guard let res = MonoResampler(inputRate: format.sampleRate, rate: rate) else {
            throw RPCError(Code.deviceUnavailable, "cannot convert \(Int(format.sampleRate)) Hz")
        }
        let shift = -ioLatencyMs(device, input: true)
        let gen: Int = lock.withLock {
            generation += 1
            callbacksThisEngine = 0
            self.engine = engine
            deviceID = device
            deviceUID = stringProperty(device, kAudioDevicePropertyDeviceUID) ?? ""
            usingDefault = uid == nil
            bound = bind
            hostShiftMs = shift
            resampler = res
            inputFormat = format
            return generation
        }
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, when in
            self?.receive(buffer, generation: gen, host: when.isHostTimeValid ? when.hostTime : nil)
        }
        do {
            if reused == nil { engine.prepare() }
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)
            lock.withLock { if self.engine === engine { self.engine = nil } }
            // A kept engine that went stale: a new one (take emptied WarmInput).
            if reused != nil { return try startEngine(uid: uid) }
            throw RPCError(Code.deviceUnavailable, "\(deviceName(device)) did not start (\((error as NSError).code))")
        }
        armWatchdog(generation: gen)
    }

    /// Records device through an IOProc of its own: a held input (held,
    /// InputHold), or one taken over right after an input was let go. False
    /// when it cannot be read that way, and an engine records.
    private func startDirect(_ device: AudioObjectID, onDefault: Bool, bind: Bool, held: Bool) -> Bool {
        // A held input must run at InputHold.minimumRate (the hold keeps it there); a recording that
        // takes an input over after a change needs only a rate the resampler converts from.
        guard let dt = DirectInputTap(deviceID: device, followsDefault: onDefault, minimumRate: held ? InputHold.minimumRate : 8000, changed: { [weak self] tap in
            self?.directConfigurationChanged(tap)
        }), let res = MonoResampler(inputRate: dt.format.sampleRate, rate: rate) else { return false }
        let shift = -ioLatencyMs(device, input: true)
        let gen: Int? = lock.withLock {
            guard !ended else { return nil }
            generation += 1
            callbacksThisEngine = 0
            directTap = dt
            directHeld = held
            deviceID = device
            deviceUID = stringProperty(device, kAudioDevicePropertyDeviceUID) ?? ""
            usingDefault = onDefault
            bound = bind
            hostShiftMs = shift
            resampler = res
            inputFormat = dt.format
            return generation
        }
        guard let gen else {
            // No source will park the hold claimed for this recording.
            dt.stop()
            hold?.release()
            return true
        }
        do {
            try dt.start { [weak self] buffer, host in
                self?.receive(buffer, generation: gen, host: host)
            }
        } catch {
            lock.withLock { if directTap === dt { directTap = nil } }
            dt.stop()
            log("capture: \(errorMessage(error)): recording through an engine")
            return false
        }
        armWatchdog(generation: gen)
        return true
    }

    private func directConfigurationChanged(_ tap: DirectInputTap) {
        queue.async { [weak self] in
            guard let self, self.lock.withLock({ !self.ended && self.directTap === tap }), tap.needsRestart else { return }
            self.restart(reason: CaptureReason.configurationChange)
        }
    }

    private func startSystemSilenceTimer() {
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + .milliseconds(100), repeating: .milliseconds(100))
        timer.setEventHandler { [weak self] in
            guard let self, !self.lock.withLock({ self.ended }), let clock = self.systemClock else { return }
            self.padSystemSilence(clock.silenceWhileIdle(at: monotonicMs(), written: self.framer.samplesSeen))
            if let limit = self.maxSamples, self.framer.samplesSeen >= limit {
                self.endAsync(reason: CaptureReason.maxSeconds)
            }
        }
        systemSilenceTimer = timer
        timer.resume()
    }

    func padSystemSilence(_ samples: Int) {
        let capacity = maxSamples.map { max(0, $0 - framer.samplesSeen) } ?? samples
        var remaining = min(samples, capacity)
        Self.silence.withUnsafeBufferPointer { silence in
            while remaining > 0 {
                let count = min(remaining, silence.count)
                let (frames, levels) = framer.push(UnsafeBufferPointer(rebasing: silence[..<count]))
                emit(frames, levels)
                remaining -= count
            }
        }
    }

    /// capture.others: restarts on a tap that leaves out the excluded apps'
    /// processes as they are now, if they changed. On the queue.
    private func restartIfExcludedChanged(_ apps: [String]) {
        let now = processPIDs(belongingTo: apps)
        if now != lock.withLock({ excludedPIDs }) { restart(reason: CaptureReason.configurationChange) }
    }

    /// capture.system: a tap on the default output, whose buffers go
    /// through receive() like the engine's; a new default output restarts it.
    private func startSystem() throws {
        let apps = exclude
        let excluded: [Int32] = processPIDs(belongingTo: apps)
        let outputChanged: @Sendable () -> Void = { [weak self] in
            guard let self else { return }
            self.queue.async { self.restart(reason: CaptureReason.configurationChange) }
        }
        // capture.others: a new helper of the meeting app would play into
        // this tap; a new tap leaves it out too.
        var processesChanged: (@Sendable () -> Void)?
        if !apps.isEmpty {
            processesChanged = { @Sendable [weak self] in
                guard let self else { return }
                self.queue.async { self.restartIfExcludedChanged(apps) }
            }
        }
        let tap = try SystemTap(systemTapPlan(ownPIDs: [getpid(), getppid()] + excluded), outputChanged: outputChanged, processesChanged: processesChanged)
        guard let res = MonoResampler(inputRate: tap.format.sampleRate, rate: rate) else {
            tap.stop()
            throw RPCError(Code.deviceUnavailable, "cannot convert \(Int(tap.format.sampleRate)) Hz")
        }
        let shift = ioLatencyMs(tap.deviceID, input: false)
        let gen: Int = lock.withLock {
            generation += 1
            callbacksThisEngine = 0
            self.tap = tap
            excludedPIDs = excluded
            deviceID = tap.deviceID
            deviceUID = tap.outputUID
            usingDefault = true
            hostShiftMs = shift
            resampler = res
            inputFormat = tap.format
            return generation
        }
        do {
            try tap.start { [weak self] b, host in self?.receive(b, generation: gen, host: host) }
        } catch {
            lock.withLock { if self.tap === tap { self.tap = nil } }
            tap.stop()
            throw error
        }
    }

    /// The test-only file input: the file's buffers go through receive()
    /// like the tap's, paced by a timer; no watchdog or device watcher.
    private func startFile(_ fc: CaptureFileConfig) throws {
        let player: CaptureFilePlayer
        do {
            player = try CaptureFilePlayer(path: fc.path, speed: fc.speed)
        } catch {
            throw RPCError(Code.deviceUnavailable, "\(fc.name) cannot be read: \(errorMessage(error))",
                           data: .object(["device": .string("file:" + fc.name)]))
        }
        guard let res = MonoResampler(inputRate: player.format.sampleRate, rate: rate) else {
            throw RPCError(Code.deviceUnavailable, "cannot convert \(Int(player.format.sampleRate)) Hz")
        }
        let gen: Int = lock.withLock {
            generation += 1
            deviceID = 0
            deviceUID = "file:" + fc.name
            sourceName = fc.name
            usingDefault = false
            resampler = res
            inputFormat = player.format
            return generation
        }
        let t = DispatchSource.makeTimerSource(queue: DispatchQueue(label: "voxtnew.capture.file", qos: .userInteractive))
        t.schedule(deadline: .now(), repeating: .milliseconds(10), leeway: .milliseconds(2))
        t.setEventHandler { [weak self] in
            for b in player.due(now: monotonicMs()) { self?.receive(b, generation: gen) }
        }
        lock.withLock { fileTimer = t }
        t.resume()
    }

    private func armWatchdog(generation gen: Int) {
        queue.asyncAfter(deadline: .now() + 1.2) { [weak self] in
            self?.restart(reason: CaptureReason.noCallback, silentGeneration: gen)
        }
    }

    /// Rebuilds the engine (on the queue), on the inputs of restartOrder in
    /// turn. A chosen input that went away makes it deviceLost; when no
    /// other input starts, that recording ends with what it has.
    private func restart(reason: String, silentGeneration: Int? = nil) {
        let restart = lock.withLock { () -> (attempt: Int, preferred: String?, wasDefault: Bool, step: NoAudioEscalation.Step?)? in
            guard !ended else { return nil }
            if let silentGeneration {
                guard generation == silentGeneration, callbacksThisEngine == 0 else { return nil }
            }
            // A microphone rebuild before the first buffer counts like a watchdog timeout.
            // For system audio only the watchdog counts, as output changes can happen before playback begins.
            let silent = callbacksThisEngine == 0 && (!system || silentGeneration != nil)
            restarts += 1
            let step = silent ? escalation.silentEngine() : nil
            return (restarts, usingDefault ? nil : deviceUID, usingDefault, step)
        }
        guard let (attempt, preferred, wasDefault, step) = restart else { return }
        if silentGeneration != nil, let id = lock.withLock({ directTap != nil && directHeld ? deviceID : nil }) {
            // The direct read of a held input gave nothing for 1.2 s: an engine takes over, and this
            // input is not held again, so that a repeat dictation does not wait for the watchdog each time.
            hold?.gaveNothing(UInt32(id))
        }
        if step == .end {
            let id = lock.withLock { deviceID }
            if system {
                return endAsync(noAudio: "No input gave audio: \(deviceName(id)) delivered nothing within 1.2 s, 2 times")
            }
            return endAsync(noAudio: "No input gave audio: \(deviceName(id)) delivered nothing on three consecutive starts")
        }
        // A direct read moved by a change of input hands over to a direct read of the next input;
        // a watchdog restart (no audio) goes to an engine.
        let directNext = reason == CaptureReason.configurationChange && lock.withLock { directTap != nil }
        stopEngine(keepHold: reason == CaptureReason.configurationChange)
        let gone = !system && preferred.map { findDevice(uid: $0).map(isAlive) != true } ?? false
        var failure: Error?
        for uid in system ? [nil] : restartOrder(devices: params.devices ?? [], current: preferred, gone: gone, toDefault: step == .default) {
            do {
                try system ? startSystem() : startEngine(uid: uid, directNext: directNext)
                failure = nil
                break
            } catch {
                failure = error
            }
        }
        if let failure {
            // No source runs: nothing would end a hold kept for the rebuild.
            hold?.release()
            return gone ? endAsync(reason: CaptureReason.deviceLost) : endAsync(noAudio: "restart failed: \(errorMessage(failure))")
        }
        guard !isEnded else { return }
        let (uid, id) = lock.withLock { () -> (String, AudioObjectID) in
            if !wasDefault && !startedSent && (usingDefault || deviceUID != preferred) {
                fellBack = true
                fallbackReason = "\(preferred ?? "the input") " + (gone ? "went away" : "gave no audio")
            }
            return (deviceUID, deviceID)
        }
        out.notify(Method.captureRestarted, RestartedParams(job: job, reason: gone ? CaptureReason.deviceLost : reason, attempt: attempt,
                                                            device: uid, deviceName: system ? nil : deviceName(id)))
    }

    private func startWatchers() {
        configObserver = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: nil, queue: nil) { [weak self] n in
            guard let self, let notifiedEngine = n.object as? AVAudioEngine else { return }
            let notifiedGeneration: Int? = self.lock.withLock {
                notifiedEngine === self.engine && !self.ended ? self.generation : nil
            }
            guard let notifiedGeneration else { return }
            self.queue.async {
                let (engine, bound, deviceID) = self.lock.withLock {
                    (self.generation == notifiedGeneration && !self.ended ? self.engine : nil, self.bound, self.deviceID)
                }
                guard let engine else { return }
                // Setting CurrentDevice can report a configuration change after the engine is already running on that device.
                // An unbound engine on a chosen input that stopped being the default is rebuilt, and then bound to it.
                if engine.isRunning && (bound || inputDeviceIDs().defaultID == deviceID) { return }
                self.restart(reason: CaptureReason.configurationChange)
            }
        }
        let t = DispatchSource.makeTimerSource(queue: queue)
        t.schedule(deadline: .now() + 0.25, repeating: 0.25)
        t.setEventHandler { [weak self] in
            guard let self else { return }
            let (id, done) = self.lock.withLock { (self.deviceID, self.ended) }
            // The tap's own listener follows the default output.
            if done || id == 0 || self.system || isAlive(id) { return }
            self.restart(reason: CaptureReason.deviceLost)
        }
        t.resume()
        watcher = t
    }

    /// Stops the source; park keeps a microphone engine ready (WarmInput)
    /// and the input held (InputHold). keepHold: the source is rebuilt on
    /// the same recording, which reads a held input as before.
    private func stopEngine(park: Bool = false, keepHold: Bool = false) {
        let (e, dt, t, tp, device, bound): (AVAudioEngine?, DirectInputTap?, DispatchSourceTimer?, SystemTap?, AudioObjectID, Bool) = lock.withLock {
            let r = (engine, directTap, fileTimer, tap, deviceID, self.bound)
            engine = nil
            directTap = nil
            fileTimer = nil
            tap = nil
            return r
        }
        t?.cancel()
        tp?.stop()
        if let dt {
            // No engine to keep: the hold alone stays, set to end anew.
            if park, let hold {
                hold.parked(on: device, seconds: params.holdSeconds ?? 0, stop: dt.stop)
            } else {
                if !keepHold { hold?.release() }
                dt.stop()
            }
            return
        }
        guard let e else { return }
        e.inputNode.removeTap(onBus: 0)
        if park, let warm {
            let stop = { warm.park(e, device: device, bound: bound) }
            // The hold starts before the engine stops (InputHold.parked).
            if let hold { hold.parked(on: device, seconds: params.holdSeconds ?? 0, stop: stop) } else { stop() }
            return
        }
        if !keepHold { hold?.release() }
        e.stop()
        e.reset()
    }

    private func stopSource(park: Bool = false) {
        queue.sync {
            watcher?.cancel()
            if let o = configObserver { NotificationCenter.default.removeObserver(o) }
            systemSilenceTimer?.cancel()
            systemSilenceTimer = nil
            stopEngine(park: park)
        }
    }

    /// The tap (or the file input): downmix to mono at the input's rate,
    /// then convert on the queue.
    private func receive(_ buffer: AVAudioPCMBuffer, generation gen: Int, host: UInt64? = nil) {
        let (mono, shift): (AVAudioFormat?, Double) = lock.withLock {
            guard gen == generation, !ended else { return (nil, 0) }
            callbacksThisEngine += 1
            if !system && callbacksThisEngine == 1 { escalation.engineHeard() }
            return (resampler?.mono, hostShiftMs)
        }
        guard let mono, let copy = MonoResampler.downmix(buffer, into: mono) else { return }
        let at = monotonicMs()
        let hostMs = host.map { AVAudioTime.seconds(forHostTime: $0) * 1000 + shift }
        queue.async { [weak self] in self?.process(copy, generation: gen, at: at, hostMs: hostMs) }
    }

    /// On the queue: convert and frame the audio. For the mic and file
    /// inputs, the first buffer also marks the start.
    private func process(_ buffer: AVAudioPCMBuffer, generation gen: Int, at: Double, hostMs: Double?) {
        // Not "ended": finish() lets the buffers already queued through, except past maxSeconds.
        guard let res = lock.withLock({ gen == generation ? resampler : nil }) else { return }
        sendStarted(at: at)
        if let maxSamples, framer.samplesSeen >= maxSamples { return endAsync(reason: CaptureReason.maxSeconds) }
        guard let converted = res.convert(buffer), let samples = converted.floatChannelData?[0] else { return }
        let room = hostMs.flatMap { host.room(before: $0, at: framer.samplesSeen) }
        if let missing = systemClock?.silenceBeforeBuffer(at: at, samples: Int(converted.frameLength), written: framer.samplesSeen, limit: room) {
            padSystemSilence(missing)
        }
        if let hostMs {
            // After a restart or a dropout, the samples before it go out on their own times.
            if host.breaks(hostMs, at: framer.samplesSeen), let last = framer.flush() { emit([last], []) }
            host.set(hostMs, at: framer.samplesSeen)
        }
        // The buffer that reaches maxSeconds is cut there.
        let samplesKept = min(Int(converted.frameLength), maxSamples.map { $0 - framer.samplesSeen } ?? Int.max)
        let (fs, levels) = framer.push(UnsafeBufferPointer(start: samples, count: samplesKept))
        emit(fs, levels)
        if let maxSamples, framer.samplesSeen >= maxSamples {
            endAsync(reason: CaptureReason.maxSeconds)
        }
    }

    private func sendStarted(at: Double) {
        let started: CaptureStartedParams? = lock.withLock {
            guard !startedSent else { return nil }
            startedSent = true
            // capture.system never names the output (a Bluetooth name may be a person's) and reports the mono mix.
            return CaptureStartedParams(job: job, device: deviceUID, deviceName: system ? "" : sourceName ?? deviceName(deviceID), fellBack: fellBack,
                                        fallbackReason: fellBack ? fallbackReason : nil,
                                        deviceSampleRate: Int(inputFormat?.sampleRate ?? 0), deviceChannels: system ? 1 : Int(inputFormat?.channelCount ?? 0),
                                        sampleRate: rate, startMs: ((at - t0) * 10).rounded() / 10)
        }
        if let started { out.notify(Method.captureStarted, started) }
    }

    private func emit(_ fs: [PCMFramer.Frame], _ levels: [PCMFramer.Level]) {
        for l in levels {
            peak = max(peak, l.peak)
            out.notify(Method.captureLevel, LevelParams(job: job, seconds: l.seconds, rms: l.rms, peak: l.peak))
        }
        for f in fs {
            if firstFrameMs == nil { firstFrameMs = ((monotonicMs() - t0) * 10).rounded() / 10 }
            if !exclude.isEmpty { continue } // capture.others: levels only
            frames += 1
            let hostMs = host.ms(at: f.offset)
            out.notify(Method.capturePCM, PCMParams(job: job, seq: f.seq, offset: f.offset, data: f.pcm, hostMs: hostMs))
        }
    }

    fileprivate func markEnded() -> Bool {
        lock.withLock {
            if ended { return false }
            ended = true
            return true
        }
    }

    private func teardown(park: Bool = false) {
        stopSource(park: park)
        onEnd(self)
    }

    /// Ends from the queue's own work (watchdog, device watcher, maxSeconds):
    /// finish() waits on the queue, so it runs off it.
    private func endAsync(reason: String) {
        DispatchQueue.global(qos: .userInitiated).async { _ = self.finish(reason: reason) }
    }

    /// Ends because no audio came: an error when none came at all, else
    /// the recording so far (noCallback).
    private func endAsync(noAudio message: String) {
        DispatchQueue.global(qos: .userInitiated).async {
            if self.lock.withLock({ self.startedSent }) {
                _ = self.finish(reason: CaptureReason.noCallback)
            } else if self.markEnded() {
                self.teardown()
                self.out.fail(self.job, RPCError(Code.deviceUnavailable, message, data: .object(["device": .string(self.lock.withLock { self.deviceUID })])))
            }
        }
    }

    /// Stops and answers the job: the frames already converted (and the
    /// partial last one) are sent first. False when it had ended.
    func finish(reason: String) -> Bool {
        guard markEnded() else { return false }
        let stoppedAt = monotonicMs()
        // The input stops here; a stop keeps the engine ready for the next recording.
        stopSource(park: parksInput(after: reason))
        // Buffers already queued still convert: queue.sync runs after them.
        let result: CaptureResult = queue.sync {
            if let clock = systemClock {
                padSystemSilence(clock.silenceWhileIdle(at: stoppedAt, written: framer.samplesSeen, stopping: true))
            }
            if let last = framer.flush() {
                emit([last], [])
            }
            return CaptureResult(device: lock.withLock { deviceUID }, reason: reason, frames: frames, samples: exclude.isEmpty ? framer.samplesSeen : 0,
                                 seconds: Double(framer.samplesSeen) / Double(rate), restarts: lock.withLock { restarts }, peak: peak,
                                 firstFrameMs: firstFrameMs, cpuSeconds: ((cpuSeconds() - cpu0) * 1000).rounded() / 1000)
        }
        onEnd(self)
        out.result(job, result)
        return true
    }

    /// Discards the recording and answers the job cancelled. park: the
    /// input stays ready for the next recording, as after a stop.
    func cancel(park: Bool = true) -> Bool {
        guard markEnded() else { return false }
        teardown(park: park)
        out.fail(job, RPCError(Code.cancelled, "The recording was cancelled"))
        return true
    }
}
