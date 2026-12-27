import Foundation

/// The token embeddings, memory-mapped: embed.q8 ([vocab] rows of a float16 scale and [hidden] int8, half the size) when
/// the folder holds it, else embed.f16 ([vocab x hidden] float16).
struct EmbedTable {
    static let files = ["embed.q8", "embed.f16"]
    let hidden: Int, count: Int
    private let data: Data, small: Bool
    private var stride: Int { small ? hidden + 2 : hidden * 2 }

    init(_ folder: URL, hidden: Int) throws {
        let small = FileManager.default.fileExists(atPath: folder.appendingPathComponent(Self.files[0]).path)
        let file = Self.files[small ? 0 : 1]
        data = try Data(contentsOf: folder.appendingPathComponent(file), options: .alwaysMapped)
        self.hidden = hidden
        self.small = small
        let row = small ? hidden + 2 : hidden * 2
        guard !data.isEmpty, data.count % row == 0 else { throw LlamaClean.fail("\(file) has \(data.count) bytes, want rows of \(row)") }
        count = data.count / row
    }

    func row(_ id: Int) -> [Float16] {
        data.withUnsafeBytes { all in
            let r = UnsafeRawBufferPointer(rebasing: all[id * stride..<(id + 1) * stride])
            guard small else { return Array(r.bindMemory(to: Float16.self)) }
            let scale = Float(r.loadUnaligned(as: Float16.self))
            return r.dropFirst(2).map { Float16(scale * Float(Int8(bitPattern: $0))) }
        }
    }
}
