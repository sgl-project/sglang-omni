import AppKit
import VoxtNewHelperKit

/// clipboard.image reads the user's picture for Rewrite. Keep access to
/// the live pasteboard on the main thread and decode the picture off it.
struct ClipboardImage {
    let types: [String]
    let file: URL?
    let data: @Sendable (String) async -> Data?

    static func read(_ p: ClipboardImageParams, from clipboard: PasteClipboard) async -> ClipboardImageResult {
        let source = await onMain { Self.source(from: clipboard) }
        let result = await ClipboardPicture.image(types: source.types, file: source.file,
                                                  maxSide: screenSide(p.maxSide), dataForType: source.data)
        return ClipboardImageResult(jpeg: result.image.flatMap(ScreenWindow.jpeg), tooLarge: result.tooLarge ? true : nil)
    }

    @MainActor private static func source(from clipboard: PasteClipboard) -> ClipboardImage {
        let pb = clipboard.board
        let snapshot = clipboard.ownedSnapshot
        let changeCount = pb.changeCount
        let types: [[NSPasteboard.PasteboardType]]
        let file: URL?
        if let snapshot {
            types = snapshot.map { Array($0.keys) }
            file = snapshot.lazy.compactMap { item -> URL? in
                guard let data = item[.fileURL], let url = URL(dataRepresentation: data, relativeTo: nil),
                      url.isFileURL else { return nil }
                return url
            }.first
        } else {
            types = (pb.pasteboardItems ?? []).map(\.types)
            file = (pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL])?.first
        }
        let data: @Sendable (Int, String) async -> Data? = { index, type in
            let format = NSPasteboard.PasteboardType(type)
            if let saved = snapshot?[index] { return saved[format] }
            return await onMain {
                let pb = clipboard.board
                guard pb.changeCount == changeCount, let items = pb.pasteboardItems, items.indices.contains(index) else {
                    return nil
                }
                let data = items[index].data(forType: format)
                return pb.changeCount == changeCount ? data : nil
            }
        }
        if types.contains(where: { $0.contains(.string) }) {
            return ClipboardImage(types: types.flatMap { $0.map(\.rawValue) }, file: file) { _ in nil }
        }
        if let file {
            // A file and its image fallback must come from the same item.
            for index in types.indices where types[index].contains(.fileURL) {
                return ClipboardImage(types: types[index].map(\.rawValue), file: file) { type in
                    await data(index, type)
                }
            }
            return ClipboardImage(types: [], file: file) { _ in nil }
        }
        // All alternative formats must come from the same item.
        for type in ClipboardPicture.imageTypes {
            let format = NSPasteboard.PasteboardType(type)
            guard let index = types.firstIndex(where: { $0.contains(format) }) else { continue }
            return ClipboardImage(types: types[index].map(\.rawValue), file: nil) { type in
                await data(index, type)
            }
        }
        return ClipboardImage(types: [], file: nil) { _ in nil }
    }
}
