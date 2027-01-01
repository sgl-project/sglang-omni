import Foundation

/// How the system compiles Core AI models for the Neural Engine. By default it builds a bonded and a non-bonded
/// program, each with its own copy of the weights; mode 2 builds one (185 MB down to 102 MB for an 82 MB model, measured
/// on an iPhone).
public enum CoreAICompile {
    static let variable = "MPSGRAPH_ANE_BONDED_COMPILE_MODE", key = "coreai.compileMode"

    /// Where compiled models are kept. An entry compiled in another mode is used as it is, so they go when the mode changes.
    static var caches: [URL] {
        let fm = FileManager.default, caches = fm.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        return ["coreai-cache", "com.apple.CoreAI", "com.apple.e5rt"].map { caches.appendingPathComponent($0) }
            + [fm.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("coreai-cache")]
            + (Bundle.main.bundleIdentifier.map { [caches.appendingPathComponent($0).appendingPathComponent("com.apple.e5rt.e5bundlecache")] } ?? [])
    }

    /// At launch, before any model loads. A mode already in the environment stays (a test launch).
    public static func useOneCopy(defaults: UserDefaults = .standard) { useOneCopy(defaults: defaults, caches: caches) }

    static func useOneCopy(defaults: UserDefaults, caches: [URL]) {
        setenv(variable, "2", 0)
        let mode = String(cString: getenv(variable))
        guard defaults.string(forKey: key) != mode else { return }
        let fm = FileManager.default
        caches.forEach { try? fm.removeItem(at: $0) }
        // what could not be deleted is tried again at the next launch
        if !caches.contains(where: { fm.fileExists(atPath: $0.path) }) { defaults.set(mode, forKey: key) }
    }
}
