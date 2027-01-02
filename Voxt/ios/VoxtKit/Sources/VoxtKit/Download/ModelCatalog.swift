import CryptoKit
import Foundation

/// Why a model download stopped. The UI shows it and offers resume, which retries.
public enum DownloadFailure: Error, Equatable, Sendable {
    case badCatalog(String)
    /// A catalog path that would leave the staging folder (.., absolute, or through a symlink on disk).
    case unsafePath(String)
    case insufficientSpace(neededBytes: Int64, availableBytes: Int64)
    /// The server answered a chunk with this HTTP status, one that retrying does not fix.
    case server(statusCode: Int)
    /// The same chunk arrived damaged several times in a row.
    case corruptChunk(String)
    /// Every chunk of a file verified but the assembled file does not match the catalog's SHA-256.
    case fileMismatch(String)
    case storage(String)
}

/// The model catalog that ships inside the app (catalog.json, written by the release's pack_beta.py): each file's size,
/// SHA-256 and the SHA-256 of each chunk in order. Chunks are served content-addressed at <base URL>/<chunk sha256>;
/// the build's base URL names the folder (a release's download folder, or <host>/chunks).
public struct ModelCatalog: Sendable {
    public struct File: Equatable, Sendable {
        public let path: String
        public let bytes: Int64
        public let sha256: String
        public let chunks: [String]
        /// The first path component: qasr06am, coreml-4b-am, q4b.gguf, coreai-08b.
        public var part: String { String(path.split(separator: "/")[0]) }
    }

    /// Downloaded before every other part so that dictation works before the 4B arrives (LocalInstall.asr).
    public static let firstPart = "qasr06am"

    /// SHA-256 of the catalog's raw bytes: names the staging folder of this version.
    public let version: String
    public let chunkBytes: Int64
    /// The host serves the files themselves, at <base URL>/<path>: a chunk is a byte range of one.
    let wholeFiles: Bool
    /// In download order: the first part, then the rest by path.
    public private(set) var files: [File]

    private struct Wire: Decodable {
        struct Entry: Decodable {
            let bytes: Int64
            let sha256: String
            let chunks: [String]
        }
        let version: Int
        let chunkBytes: Int64
        let wholeFiles: Bool?
        let files: [String: Entry]
    }

    /// Parses and checks catalog.json; every path, size and hash is checked here, before anything is fetched.
    public init(data: Data) throws {
        let wire: Wire
        do { wire = try JSONDecoder().decode(Wire.self, from: data) } catch { throw DownloadFailure.badCatalog("catalog.json does not decode: \(error)") }
        guard wire.version == 1 else { throw DownloadFailure.badCatalog("catalog version \(wire.version) is not 1") }
        guard wire.chunkBytes > 0 else { throw DownloadFailure.badCatalog("chunkBytes must be positive") }
        guard !wire.files.isEmpty else { throw DownloadFailure.badCatalog("catalog lists no files") }
        var files: [File] = []
        for (path, entry) in wire.files {
            guard Self.isSafe(path) else { throw DownloadFailure.unsafePath(path) }
            let expectedChunks = (entry.bytes + wire.chunkBytes - 1) / wire.chunkBytes
            guard entry.bytes >= 0, Self.isHash(entry.sha256), entry.chunks.allSatisfy(Self.isHash), entry.chunks.count == expectedChunks else {
                throw DownloadFailure.badCatalog("\(path): size, hash or chunk list is inconsistent")
            }
            files.append(File(path: path, bytes: entry.bytes, sha256: entry.sha256, chunks: entry.chunks))
        }
        self.version = Self.hex(SHA256.hash(data: data))
        self.chunkBytes = wire.chunkBytes
        self.wholeFiles = wire.wholeFiles == true
        self.files = files.sorted { ($0.part == Self.firstPart ? 0 : 1, $0.path) < ($1.part == Self.firstPart ? 0 : 1, $1.path) }
    }

    /// This version without the clean-up models other than `choice`: the app downloads only the one in use.
    func cleaning(with choice: LocalCleanupChoice) -> ModelCatalog {
        var catalog = self
        let others = LocalCleanupChoice.allCases.filter { $0 != choice }.flatMap(\.parts)
        catalog.files.removeAll { others.contains($0.part) }
        return catalog
    }

    /// This version without the clean-up's files, which the user adds apart (ModelDownloader.addCleanup).
    var recognitionOnly: ModelCatalog {
        var catalog = self
        catalog.files.removeAll { $0.part != Self.firstPart }
        return catalog
    }

    /// Filters this catalog to ONLY the requested model parts (e.g. `["qasr06am"]`, `["coreai-08b"]`, or `["coreml-4b-am", "q4b.gguf"]`).
    public func filtering(parts: Set<String>) -> ModelCatalog {
        var catalog = self
        catalog.files.removeAll { !parts.contains($0.part) }
        return catalog
    }

    /// A relative path of plain components (no hidden ones, as pack_beta.py); manifest.json is the local manifest's own name.
    static func isSafe(_ path: String) -> Bool {
        let components = path.split(separator: "/", omittingEmptySubsequences: false)
        let plain = components.allSatisfy { !$0.isEmpty && !$0.hasPrefix(".") && !$0.contains("\\") && !$0.contains("\0") }
        return plain && path != "manifest.json"
    }

    static func isHash(_ text: String) -> Bool {
        text.count == 64 && text.allSatisfy { ("0"..."9").contains($0) || ("a"..."f").contains($0) }
    }

    static func hex(_ digest: SHA256.Digest) -> String { digest.map { String(format: "%02x", $0) }.joined() }

    /// Whether `folder`'s manifest.json (the installed Models) lists every file of this catalog with its size and SHA-256
    /// and each file is there with that size: this version is installed and nothing needs downloading. The contents are
    /// checked when they load.
    public func isInstalled(in folder: URL) -> Bool {
        let listed = Self.listed(folder)
        return files.allSatisfy { file in
            let size = try? FileManager.default.attributesOfItem(atPath: folder.appendingPathComponent(file.path).path)[.size] as? NSNumber
            return Self.lists(listed, file) && size?.int64Value == file.bytes
        }
    }

    /// `folder`'s manifest.json, read once per scan.
    static func listed(_ folder: URL) -> [String: [Any]]? {
        (try? Data(contentsOf: folder.appendingPathComponent("manifest.json")))
            .flatMap { (try? JSONSerialization.jsonObject(with: $0)) as? [String: [Any]] }
    }

    /// Whether a manifest (`listed`) lists `file` with its size and SHA-256.
    static func lists(_ listed: [String: [Any]]?, _ file: File) -> Bool {
        guard let entry = listed?[file.path], entry.count == 2 else { return false }
        return (entry[0] as? NSNumber)?.int64Value == file.bytes && entry[1] as? String == file.sha256
    }

    /// The files in today's Models/manifest.json format ("<part>/<file>" -> [bytes, sha256]), which LocalInstall verifies.
    static func manifest(_ files: [File]) throws -> Data {
        try JSONSerialization.data(withJSONObject: Dictionary(uniqueKeysWithValues: files.map { ($0.path, [$0.bytes, $0.sha256] as [Any]) }),
                                   options: [.sortedKeys, .prettyPrinted])
    }
}
