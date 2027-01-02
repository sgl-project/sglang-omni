import CryptoKit
import Foundation

/// The fixed prompt's KV of the 4B on disk (about 120 MB for 800 tokens), so a model loaded again, as each turn does,
/// reads it instead of computing it. In Caches: iOS may drop it, and then it is computed and written again.
struct PromptStore {
    static var folder: URL { FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("clean-prompts") }
    static let kept = 2  // files, newest first: part requests and whole ones have their own fixed prompt
    let folder: URL, model: String

    /// The names, sizes and dates of the model's files, and the system: a KV of another build is never read.
    init(folder: URL = Self.folder, models: URL) {
        self.folder = folder
        let fm = FileManager.default, root = models.resolvingSymlinksInPath()
        let files = ((try? fm.subpathsOfDirectory(atPath: root.path)) ?? []).sorted().map { p -> String in
            let a = try? fm.attributesOfItem(atPath: root.appendingPathComponent(p).path)
            return "\(p) \(a?[.size] ?? 0) \((a?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0)"
        }
        model = (files + [LocalInstall.osBuild()]).joined(separator: "\n")
    }

    private func file(_ prompt: [Int32]) -> URL {
        let hash = SHA256.hash(data: Data("\(model)\n\(prompt)".utf8)).map { String(format: "%02x", $0) }.joined()
        return folder.appendingPathComponent(hash + ".kv")
    }

    func has(_ prompt: [Int32]) -> Bool { FileManager.default.fileExists(atPath: file(prompt).path) }

    /// Fills the decoder's first `prompt.count` positions; false when they are not stored whole, and the KV is then not usable.
    func read(_ prompt: [Int32], into decoder: any CleanDecoder) -> Bool {
        let url = file(prompt), fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        _ = fcntl(fd, F_NOCACHE, 1)
        var whole = true
        let did = try? decoder.history(prompt.count, filling: true) { p in
            whole = whole && Foundation.read(fd, p.baseAddress!, p.count) == p.count
        }
        var end: UInt8 = 0
        if did == true, whole, Foundation.read(fd, &end, 1) == 0 { return true }
        try? FileManager.default.removeItem(at: url)
        return false
    }

    /// Writes the decoder's first `prompt.count` positions; a failure (no space) leaves nothing behind.
    func write(_ prompt: [Int32], from decoder: any CleanDecoder) {
        let fm = FileManager.default, url = file(prompt), part = folder.appendingPathComponent("part")
        do {
            try fm.createDirectory(at: folder, withIntermediateDirectories: true)
            guard fm.createFile(atPath: part.path, contents: nil) else { return }
            let out = try FileHandle(forWritingTo: part)
            defer { try? out.close() }
            _ = fcntl(out.fileDescriptor, F_NOCACHE, 1)
            guard try decoder.history(prompt.count, filling: false, { try out.write(contentsOf: UnsafeRawBufferPointer($0)) }) else {
                return try fm.removeItem(at: part)
            }
            try? fm.removeItem(at: url)
            try fm.moveItem(at: part, to: url)
            let files = try fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.contentModificationDateKey])
            func date(_ u: URL) -> Date { (try? u.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast }
            for old in files.sorted(by: { date($0) > date($1) }).dropFirst(Self.kept) { try? fm.removeItem(at: old) }
        } catch { try? fm.removeItem(at: part) }
    }
}
