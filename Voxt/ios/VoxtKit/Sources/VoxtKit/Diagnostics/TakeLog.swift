import Foundation
#if os(iOS)
import UIKit
#endif

/// One JSON line per dictation, for comparing models and their frameworks on an unplugged iPhone: what ran where, how
/// long each phase took, and what it cost in CPU, GPU, memory, heat and battery. Never any text or audio.
public final class TakeLog: @unchecked Sendable {
    /// The file moves to dictations.old.jsonl at this size, so both together stay below twice it.
    public static let maxBytes: UInt64 = 5_000_000

    /// Set at launch by a build with the local models; nil records nothing.
    nonisolated(unsafe) public static var shared: TakeLog?

    /// What the process has used since it started.
    struct Usage {
        var at = Date(), cpuMs = 0, gpuMs = 0, energyMJ = 0, footprintMB = 0

        static func now() -> Usage {
            var u = Usage(), r = rusage()
            getrusage(RUSAGE_SELF, &r)
            u.cpuMs = (Int(r.ru_utime.tv_sec) + Int(r.ru_stime.tv_sec)) * 1000 + (Int(r.ru_utime.tv_usec) + Int(r.ru_stime.tv_usec)) / 1000
            var p = task_power_info_v2_data_t()
            var n = mach_msg_type_number_t(MemoryLayout<task_power_info_v2_data_t>.size / MemoryLayout<natural_t>.size)
            let ok = withUnsafeMutablePointer(to: &p) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { task_info(mach_task_self_, task_flavor_t(TASK_POWER_INFO_V2), $0, &n) }
            }
            if ok == KERN_SUCCESS {
                u.gpuMs = Int(p.gpu_energy.task_gpu_utilisation / 1_000_000)
                #if arch(arm64) // the Intel simulator's struct has no energy field
                u.energyMJ = Int(p.task_energy / 1_000_000)
                #endif
            }
            u.footprintMB = Int(Qwen3ASRANEMemory.residentFootprintMB())
            return u
        }
    }

    /// Gate controlling whether `TakeLog` writes to disk; app instances follow `DiagnosticsLog.shared`.
    public var isEnabled: @Sendable () -> Bool = { true }
    private let file: URL, facts: [String: Any], maxBytes: UInt64
    private let lock = NSLock()
    /// Dedicated serial utility queue so `@MainActor` callers never block on formatting or FileHandle disk I/O.
    private let ioQueue = DispatchQueue(label: "voxt.takelog.io", qos: .utility)
    private let isoFormatter = ISO8601DateFormatter()
    /// The take being recorded. Under lock.
    private var fields: [String: Any]?
    private var phase: (name: String, start: Usage, peakMB: Int)?
    private var sampler: DispatchSourceTimer?

    /// `facts`: the same on every line (the build, the compile mode, the memory iOS gives).
    public init(file: URL, facts: [String: Any], maxBytes: UInt64 = TakeLog.maxBytes) { (self.file, self.facts, self.maxBytes) = (file, facts, maxBytes) }

    /// For the app: Documents/dictations.jsonl, copied off the phone or read in the Files app.
    public static func forApp(documents: URL) -> TakeLog {
        let info = Bundle.main.infoDictionary ?? [:]
        // the memory iOS gives the app, which shows whether the larger limit is really in force
        let limit = Int(Double(LocalEngines.launchMemory) / 1_048_576 + Qwen3ASRANEMemory.residentFootprintMB())
        let profile = Bundle.main.url(forResource: "embedded", withExtension: "mobileprovision").flatMap { try? Data(contentsOf: $0) }
        let log = TakeLog(file: documents.appendingPathComponent("dictations.jsonl"), facts: [
            "build": info["CFBundleVersion"] as? String ?? "", "commit": info["VoxtBuildCommit"] as? String ?? "",
            "aneCompileMode": getenv(CoreAICompile.variable).map { String(cString: $0) } ?? "default",
            "memoryLimitMB": limit,
            "moreMemorySigned": profile?.range(of: Data("com.apple.developer.kernel.increased-memory-limit".utf8)) != nil,
        ])
        log.isEnabled = { DiagnosticsLog.shared.currentConfig().enabled }
        return log
    }

    /// The models of these settings and what runs each of them.
    static func models(_ s: AppSettings.Speech, feature: Feature) -> [String: Any] {
        var f: [String: Any] = [:]
        if s.uses17B {
            f["asr"] = LocalRecognitionChoice.qwen3_17B.name
            f["asrFramework"] = "Core ML encoder + Core AI decoder"
            f["asrEncoderUnits"] = LocalEngines.encoderUnits == .cpuAndGPU ? "cpuAndGPU" : "cpuAndNeuralEngine"
        } else if s.engine == .local {
            f["asr"] = s.localRecognition.name
            f["asrFramework"] = "Core ML"
            f["asrEncoderUnits"] = LocalEngines.encoderUnits == .cpuAndGPU ? "cpuAndGPU" : "cpuAndNeuralEngine"
        } else {
            f["asr"] = s.engine == .onDevice ? "Apple Speech" : "remote"
        }
        if let model = s.localCleanupName(for: feature) {
            f["cleanup"] = model
            f["cleanupFramework"] = !s.localCleanup ? "none" : s.localCleanupModel == .qwen35_08B ? "Core AI" : "Core ML"
            let modeLabel: String = {
                guard s.localCleanup else { return "recognition only" }
                switch s.memoryMode {
                case .onDemand: return "on_demand"
                case .turns: return "turns"
                case .together: return "together"
                }
            }()
            f["memoryMode"] = modeLabel
        } else {
            f["cleanup"] = "remote"
        }
        return f
    }

    /// The session's state changed: a take begins, enters its next phase, or ends (then its line is written).
    @MainActor
    func moved(to state: SessionState, speech: AppSettings.Speech, feature: Feature, seconds: Double?, outcome: LocalOutcome?) {
        switch state {
        case .starting, .recording, .paused:
            enter("record") {
                var f = Self.models(speech, feature: feature)
                f["feature"] = feature.rawValue
                f["thermalStart"] = Qwen3ASRANEMemory.thermalStateLabel()
                f["lowPower"] = Qwen3ASRANEMemory.isLowPowerModeEnabled()
                (f["batteryStart"], f["power"]) = Self.battery()
                return f
            }
        case .recognizing: enter("recognize")
        case .composing: enter("cleanup")
        case .done, .failed, .idle:
            var f: [String: Any] = ["thermalEnd": Qwen3ASRANEMemory.thermalStateLabel(), "background": Self.inBackground]
            (f["batteryEnd"], f["power"]) = Self.battery()
            if let seconds { f["audioSeconds"] = (seconds * 10).rounded() / 10 }
            if let outcome {
                f["kept"] = outcome.source
                f["skip"] = outcome.skip?.logKey
                f["skipWhy"] = outcome.why
                f["cleanupState"] = outcome.cleanup
            }
            if state == .done, speech.uses17B, let run = Qwen3ASRANESpeechEngine.shared.latestRunSummary() {
                f["asrChunks"] = run.chunks
                f["asrTokPerSec"] = run.tokPerSec.map { ($0 * 10).rounded() / 10 }
            }
            switch state {
            case .done: f["result"] = "done"
            case .failed(let problem): f["result"] = "failed: \(String(describing: problem).prefix(120))"
            default: f["result"] = "cancelled"
            }
            end(f)
        }
    }

    /// Something a model did, e.g. a load: part of the take's line, or a line of its own between takes.
    public func event(_ name: String, _ values: [String: Int]) {
        lock.withLock {
            guard fields != nil else { return write(["event": name].merging(values) { $1 }) }
            for (k, v) in values { fields?["\(name).\(k)"] = v }
        }
    }

    /// A line of its own, also during a take: the battery, the heat and what the process has used since it started. Two of
    /// them give what the time between cost, so the battery's fall can be split into dictating and waiting.
    @MainActor public func status(_ why: String) {
        let u = Usage.now(), (battery, power) = Self.battery()
        lock.withLock {
            write(["event": "status", "why": why, "battery": battery, "power": power, "thermal": Qwen3ASRANEMemory.thermalStateLabel(),
                   "lowPower": Qwen3ASRANEMemory.isLowPowerModeEnabled(), "background": Self.inBackground, "taking": fields != nil,
                   "pid": Int(getpid()), "cpuMs": u.cpuMs, "gpuMs": u.gpuMs, "energyMJ": u.energyMJ, "footprintMB": u.footprintMB])
        }
    }

    /// Ends the current phase and starts this one. `begin` gives a new take's first fields; without a take only it starts one.
    func enter(_ name: String, begin: (() -> [String: Any])? = nil) {
        lock.withLock {
            if fields == nil {
                guard let begin else { return }
                fields = begin()
                let t = DispatchSource.makeTimerSource(queue: .global(qos: .utility))
                let interval: TimeInterval = (name == "record") ? 1.0 : 0.2
                t.schedule(deadline: .now() + interval, repeating: interval)
                t.setEventHandler { [weak self] in self?.sample() }
                t.resume()
                sampler = t
            }
            guard phase?.name != name else { return }
            if let t = sampler {
                let interval: TimeInterval = (name == "record") ? 1.0 : 0.2
                t.schedule(deadline: .now() + interval, repeating: interval)
            }
            closePhase()
            let u = Usage.now()
            phase = (name, u, u.footprintMB)
        }
    }

    func end(_ more: [String: Any]) {
        lock.withLock {
            guard fields != nil else { return }
            closePhase()
            write((fields ?? [:]).merging(more) { $1 })
            fields = nil
            sampler?.cancel()
            sampler = nil
        }
    }

    private func sample() {
        let mb = Int(Qwen3ASRANEMemory.residentFootprintMB())
        lock.withLock { if let p = phase { phase?.peakMB = max(p.peakMB, mb) } }
    }

    private func closePhase() {
        guard let p = phase else { return }
        let u = Usage.now()
        let values = ["Ms": Int(u.at.timeIntervalSince(p.start.at) * 1000), "CpuMs": u.cpuMs - p.start.cpuMs, "GpuMs": u.gpuMs - p.start.gpuMs,
                      "EnergyMJ": u.energyMJ - p.start.energyMJ, "EndMB": u.footprintMB, "PeakMB": max(p.peakMB, u.footprintMB)]
        for (k, v) in values { fields?[p.name + k] = v }
        phase = nil
    }

    /// Synchronously drains pending disk writes (used by tests and clean shutdown).
    public func flush() {
        ioQueue.sync {}
    }

    /// Deletes current and rotated JSONL log files on the utility I/O queue.
    public func clearFiles() {
        let file = self.file
        ioQueue.async {
            let old = file.deletingPathExtension().appendingPathExtension("old.jsonl")
            try? FileManager.default.removeItem(at: file)
            try? FileManager.default.removeItem(at: old)
        }
    }

    private func write(_ line: [String: Any]) {
        guard isEnabled() else { return }
        let base = facts.merging(line) { $1 }
        let file = self.file
        let maxBytes = self.maxBytes
        ioQueue.async {
            var enriched = base
            enriched["at"] = self.isoFormatter.string(from: Date())
            guard var data = try? JSONSerialization.data(withJSONObject: enriched, options: .sortedKeys) else { return }
            data.append(10)
            if let h = try? FileHandle(forWritingTo: file) {
                defer { try? h.close() }
                let size = (try? h.seekToEnd()) ?? 0
                try? h.write(contentsOf: data)
                if size > maxBytes {
                    let old = file.deletingPathExtension().appendingPathExtension("old.jsonl")
                    try? FileManager.default.removeItem(at: old)
                    try? FileManager.default.moveItem(at: file, to: old)
                }
            } else {
                // readable while the iPhone is locked, as a keyboard dictation may end then
                #if os(iOS)
                try? data.write(to: file, options: .completeFileProtectionUntilFirstUserAuthentication)
                #else
                try? data.write(to: file)
                #endif
            }
        }
    }

    @MainActor private static var inBackground: Bool {
        #if os(iOS)
        UIApplication.shared.applicationState == .background
        #else
        false
        #endif
    }

    /// Percent (-1: unknown) and whether the iPhone charges.
    @MainActor private static func battery() -> (Int, String) {
        let b = Qwen3ASRANESpeechEngine.sampleBatteryState()
        return (b.percent ?? -1, b.state)
    }
}
