import Foundation

/// A local model as the user chose it: its name in messages, and the storage its compile needs.
public protocol LocalModelChoice: Sendable {
    var rawValue: String { get }
    var name: String { get }
    var compileSpace: Int64 { get }
}
extension LocalCleanupChoice: LocalModelChoice {
    /// What compiling it took on an iPhone, with room to spare: 3.3 GB for the 4B, 2.7 GB of it kept; 0.4 GB for the 0.8B.
    public var compileSpace: Int64 { self == .qwen3_4B ? 3584 << 20 : 1 << 30 }
}
extension LocalRecognitionChoice: LocalModelChoice {
    public var compileSpace: Int64 { 2 << 30 }  // up to 1.8 GB on an iPhone
}

/// One load of a local model. iOS compiles the model at its first load after an install or a system update, and again
/// when it threw the result away. The compiler writes into the storage that is free at that moment, and iOS deletes
/// purgeable files only in reaction (5 to 15 s later on a full iPhone), so a compile can fail for want of space that is
/// there a moment later.
/// So a first compile that cannot fit even with everything purgeable deleted does not start; any other load that runs
/// out of storage waits for iOS to make room and runs once more.
public final class ModelLoad: @unchecked Sendable {
    /// Runs `work`, the load of `choice`. Running out of storage throws a LocalEngineError that names the model and what
    /// is missing (`PackageProblem.shortage`); any other error passes through.
    public static func run<T>(_ choice: some LocalModelChoice, _ work: () throws -> T) throws -> T {
        let load = try ModelLoad(choice)
        do {
            do { return load.ready(try work()) } catch where load.ranOut(error) {
                while load.waitsForRoom() { Thread.sleep(forTimeInterval: pause) }
                guard load.hasRoom else { throw error }
                load.retried = true
                return load.ready(try work())
            }
        } catch { throw load.failed(error) }
    }

    public static func run<T>(_ choice: some LocalModelChoice, isolation: isolated (any Actor)? = #isolation, _ work: () async throws -> T) async throws -> T {
        let load = try ModelLoad(choice)
        do {
            do { return load.ready(try await work()) } catch where load.ranOut(error) {
                while load.waitsForRoom() { try await Task.sleep(for: .seconds(pause)) }
                guard load.hasRoom else { throw error }
                load.retried = true
                return load.ready(try await work())
            }
        } catch { throw load.failed(error) }
    }

    /// Tests inject their own.
    nonisolated(unsafe) static var defaults = UserDefaults.standard
    nonisolated(unsafe) static var caches = CoreAICompile.caches
    nonisolated(unsafe) static var pause = 0.5
    /// A model that was compiled loads in 2 s; one still loading after this is being compiled again.
    nonisolated(unsafe) static var again = 3.0

    private let choice: any LocalModelChoice
    private let started = Date()
    /// Before the load: a failed compile frees what it wrote, and iOS may have made room since.
    private let free = LocalEngines.freeStorage(), withPurgeable = LocalEngines.purgeableStorage()
    private var pausesLeft = 30, retried = false
    private let lock = NSLock()
    private var over = false

    private var key: String { "modelLoad.compiled.\(choice.rawValue)" }
    /// This install compiled it under this system. iOS may have thrown the result away since, which nothing tells us, so
    /// such a model is always tried.
    private var compiledBefore: Bool { Self.defaults.string(forKey: key) == Qwen3ASRANEModelStore.currentInstall }

    private init(_ choice: any LocalModelChoice) throws {
        self.choice = choice
        if compiledBefore {
            DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + Self.again) { [weak self] in
                self?.lock.withLock { if self?.over == false { LocalEngines.update { $0.preparingAgain = true } } }
            }
        } else if let withPurgeable, withPurgeable < choice.compileSpace {
            log(failed: true)
            throw Self.full(choice, free: free, missing: choice.compileSpace - withPurgeable, "not started")
        }
    }

    private var hasRoom: Bool { LocalEngines.freeStorage().map { $0 >= choice.compileSpace } == true }

    private func waitsForRoom() -> Bool {
        pausesLeft -= 1
        return pausesLeft >= 0 && !hasRoom && withPurgeable.map { $0 >= choice.compileSpace } == true
    }

    private func ranOut(_ error: Error) -> Bool {
        if error is LocalEngineError || error is CancellationError { return false }
        guard let least = [free, LocalEngines.freeStorage()].compactMap({ $0 }).min() else { return false }
        return LocalEngines.outOfStorage(error, free: least) || (!compiledBefore && least < choice.compileSpace)
    }

    private func ready<T>(_ model: T) -> T {
        end(failed: false)
        Self.defaults.set(Qwen3ASRANEModelStore.currentInstall, forKey: key)
        return model
    }

    private func failed(_ error: Error) -> Error {
        end(failed: true)
        guard !hasRoom, ranOut(error) else { return error }  // failed with room for it: not the storage
        let now = LocalEngines.freeStorage()
        return Self.full(choice, free: now, missing: choice.compileSpace - (now ?? 0), "\(error)")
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
        var values = ["ms": Int(Date().timeIntervalSince(started) * 1000), "compiled": compiled ? 1 : 0, "retried": retried ? 1 : 0, "failed": failed ? 1 : 0]
        values["freeMB"] = free.map { Int($0 >> 20) }
        values["withPurgeableMB"] = withPurgeable.map { Int($0 >> 20) }
        TakeLog.shared?.event("load.\(choice.rawValue)", values)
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
