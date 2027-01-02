import Foundation
import VoxtBridge

/// A local model as the user chose it: its name in messages, and the storage its compile takes.
public protocol LocalModelChoice: Sendable {
    var rawValue: String { get }
    var name: String { get }
    /// The most its first load took from the free storage of an iPhone, measured each second.
    var compilePeak: Int64 { get }
}
extension LocalModelChoice {
    /// What must be free before its compile starts: `ModelLoad.spaceLeft` stays free at its peak.
    public var compileSpace: Int64 { compilePeak + ModelLoad.spaceLeft }
}
extension LocalCleanupChoice: LocalModelChoice {
    public var compilePeak: Int64 { self == .qwen3_4B ? 3400 << 20 : 800 << 20 }
}
extension LocalRecognitionChoice: LocalModelChoice {
    public var compilePeak: Int64 { self == .qwen3_17B ? 3900 << 20 : 3200 << 20 }
}

/// One load of a local model. iOS compiles the model at its first load after an install or a system update, and again
/// when it threw the result away. The compiler writes into the storage that is free at that moment, and iOS deletes
/// purgeable files only in reaction (5 to 15 s later on a full iPhone), so a compile can fail for want of space that is
/// there a moment later.
/// So a compile that cannot fit even with everything purgeable deleted does not start; one that fits only then
/// makes iOS delete first. A load that runs out of storage all the same waits for room and runs once more.
/// A model that worked here before an app or system update asks for less, so that an update rarely takes it away.
public final class ModelLoad: @unchecked Sendable {
    /// Runs `work`, the load of `choice`. Running out of storage throws a LocalEngineError that names the model and what
    /// is missing (`PackageProblem.shortage`); any other error passes through.
    public static func run<T>(_ choice: some LocalModelChoice, _ work: () throws -> T) throws -> T {
        let load = try ModelLoad(choice)
        do {
            while !load.compiledBefore, load.waitsForRoom() { Thread.sleep(forTimeInterval: pause) }
            load.release()
            do { return load.ready(try work()) } catch where load.ranOut(error) {
                load.pausesLeft = pauses
                while load.waitsForRoom() { Thread.sleep(forTimeInterval: pause) }
                guard load.hasRoom else { throw error }
                load.release()
                load.retried = true
                return load.ready(try work())
            }
        } catch { throw load.failed(error) }
    }

    public static func run<T>(_ choice: some LocalModelChoice, isolation: isolated (any Actor)? = #isolation, _ work: () async throws -> T) async throws -> T {
        let load = try ModelLoad(choice)
        do {
            while !load.compiledBefore, load.waitsForRoom() { try await Task.sleep(for: .seconds(pause)) }
            load.release()
            do { return load.ready(try await work()) } catch where load.ranOut(error) {
                load.pausesLeft = pauses
                while load.waitsForRoom() { try await Task.sleep(for: .seconds(pause)) }
                guard load.hasRoom else { throw error }
                load.release()
                load.retried = true
                return load.ready(try await work())
            }
        } catch { throw load.failed(error) }
    }

    /// What a compile leaves free for iOS and the other apps.
    public static let spaceLeft: Int64 = 2 << 30
    /// The same for a model that this app has compiled before.
    private static let spaceLeftAgain: Int64 = 1 << 30
    /// iOS deleted purgeable files when an iPhone had 1.0 to 1.5 GB free, and left them alone at 2 GB.
    private static let heldDownTo: Int64 = 1 << 30
    private static let pauses = 60

    /// A file for each model compiled here, with the install that did it. Not in the settings, which a backup brings to
    /// another iPhone: these files go when the app is deleted, and are in no backup.
    nonisolated(unsafe) static var records = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("CompiledModels")
    nonisolated(unsafe) static var caches = CoreAICompile.caches
    nonisolated(unsafe) static var pause = 0.5
    /// A model that was compiled loads in 2 s; one still loading after this is being compiled again.
    nonisolated(unsafe) static var again = 3.0

    private let choice: any LocalModelChoice
    private let started = Date()
    /// Before the load: a failed compile frees what it wrote, and iOS may have made room since.
    private let free = LocalEngines.freeStorage(), withPurgeable = LocalEngines.purgeableStorage()
    private var pausesLeft = ModelLoad.pauses, retried = false
    private var file: Int32 = -1, claimed: Int64 = 0
    private let lock = NSLock()
    private var over = false

    /// This install compiled it under this system. iOS may have thrown the result away since, which nothing tells us, so
    /// such a model is always tried.
    private let compiledBefore: Bool
    /// What must be free before the compile starts.
    private let space: Int64

    /// The model's files were deleted: its next compile is a first one.
    public static func forget(_ choice: some LocalModelChoice) {
        try? FileManager.default.removeItem(at: records.appendingPathComponent(choice.rawValue))
    }

    /// True when this app install has already compiled `choice` under the current OS build.
    public static func isCompiled(_ choice: some LocalModelChoice) -> Bool {
        let install = try? String(contentsOf: Self.records.appendingPathComponent(choice.rawValue), encoding: .utf8)
        return install == Qwen3ASRANEModelStore.currentInstall
    }

    private init(_ choice: any LocalModelChoice) throws {
        self.choice = choice
        let install = try? String(contentsOf: Self.records.appendingPathComponent(choice.rawValue), encoding: .utf8)
        compiledBefore = install == Qwen3ASRANEModelStore.currentInstall
        space = install == nil ? choice.compileSpace : choice.compilePeak + Self.spaceLeftAgain
        if compiledBefore {
            DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + Self.again) { [weak self] in
                self?.lock.withLock { if self?.over == false { LocalEngines.update { $0.preparingAgain = true } } }
            }
        } else if let withPurgeable, withPurgeable < space {
            log(failed: true)
            throw Self.full(choice, free: free, missing: space - withPurgeable, "not started")
        }
    }

    deinit { release() }

    private var hasRoom: Bool { LocalEngines.freeStorage().map { $0 + claimed >= space } == true }

    /// Removed the legacy 1 GiB disk-fill preallocation loop that starved SQLite WAL and CoreAudio.
    private func waitsForRoom() -> Bool {
        false
    }

    private func release() {
        if file >= 0 { close(file) }
        (file, claimed) = (-1, 0)
    }

    private func ranOut(_ error: Error) -> Bool {
        if error is LocalEngineError || error is CancellationError { return false }
        guard let least = [free, LocalEngines.freeStorage()].compactMap({ $0 }).min() else { return false }
        return LocalEngines.outOfStorage(error, free: least) || (!compiledBefore && least < choice.compilePeak)
    }

    private func ready<T>(_ model: T) -> T {
        end(failed: false)
        var folder = Self.records, values = URLResourceValues()
        values.isExcludedFromBackup = true
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try? folder.setResourceValues(values)
        try? Data(Qwen3ASRANEModelStore.currentInstall.utf8).write(to: folder.appendingPathComponent(choice.rawValue), options: .atomic)
        return model
    }

    private func failed(_ error: Error) -> Error {
        end(failed: true)
        guard !hasRoom, ranOut(error) else { return error }  // failed with room for it: not the storage
        let now = LocalEngines.freeStorage()
        return Self.full(choice, free: now, missing: space - (now ?? 0), "\(error)")
    }

    private static func full(_ choice: any LocalModelChoice, free: Int64?, missing: Int64, _ why: String) -> LocalEngineError {
        let more = missing > 0 ? "; \(choice.name) needs \((missing + (1 << 20) - 1) >> 20) MB more" : ""
        return .unavailable("load failed: not enough free storage (\((free ?? 0) >> 20) MB free\(more)): \(why)")
    }

    private func end(failed: Bool) {
        lock.withLock {
            over = true
            LocalEngines.update { $0.preparingAgain = false }
        }
        log(failed: failed)
    }

    private func log(failed: Bool) {
        let ms = Int(Date().timeIntervalSince(started) * 1000)
        // Avoid walking e5bundlecache on fast warm loads (compiledBefore && < Self.again):
        // only check disk timestamps when a compile could actually have occurred.
        let didCompile = (compiledBefore && ms < Int(Self.again * 1000)) ? false : compiled
        let resident = TelemetryAnalytics.currentResidentMB()
        let thermal = TelemetryAnalytics.currentThermalState()
        DiagnosticsLog.shared.recordTelemetryRun(DiagnosticsStore.TelemetryRun(
            source: "app",
            stage: didCompile ? "ane_compile" : "model_load",
            speechProvider: choice.name,
            totalMs: ms,
            success: !failed,
            errorCategory: failed ? (didCompile ? "ane_compile" : "model_load") : nil,
            residentMB: resident,
            peakResidentMB: resident,
            thermalState: thermal,
            modelLoadMs: ms,
            wasColdLoad: true,
            wasCompiled: didCompile,
            detail: "retried=\(retried ? 1 : 0) freeMB=\(free.map { String($0 >> 20) } ?? "unknown")"
        ))
        guard let log = TakeLog.shared else { return }
        var values = ["ms": ms, "compiled": didCompile ? 1 : 0, "retried": retried ? 1 : 0, "failed": failed ? 1 : 0]
        values["freeMB"] = free.map { Int($0 >> 20) }
        values["withPurgeableMB"] = withPurgeable.map { Int($0 >> 20) }
        log.event("load.\(choice.rawValue)", values)
    }

    /// The system wrote a compiled model since the load began: a warm load changes nothing in these folders (measured).
    private var compiled: Bool {
        let key = URLResourceKey.contentModificationDateKey
        return Self.caches.contains { folder in
            FileManager.default.enumerator(at: folder, includingPropertiesForKeys: [key])?.contains {
                (try? ($0 as? URL)?.resourceValues(forKeys: [key]).contentModificationDate).map { $0 >= started } == true
            } == true
        }
    }
}

extension PackageProblem {
    /// Which model ran out of storage and how many bytes it lacks, from the loader's reason (`ModelLoad.full`).
    public static func shortage(_ why: String) -> (model: String, bytes: Int64)? {
        guard let m = why.firstMatch(of: #/MB free; (.+?) needs (\d+) MB more\)/#), let mb = Int64(m.2) else { return nil }
        return (String(m.1), mb << 20)
    }
}
