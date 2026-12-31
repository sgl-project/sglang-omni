import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest

@testable import VoxtNewHelperKit

final class ClipboardPictureTests: XCTestCase {
    func imageData(_ w: Int, _ h: Int, type: UTType = .png) -> Data {
        let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.setFillColor(red: 1, green: 0, blue: 0, alpha: 1)
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
        let data = NSMutableData()
        let dest = CGImageDestinationCreateWithData(data, type.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        return data as Data
    }

    let png = UTType.png.identifier, text = UTType.utf8PlainText.identifier

    private func decode(types: [String], data: [String: Data], file: URL?, maxSide: Int) async -> CGImage? {
        await ClipboardPicture.image(types: types, file: file, maxSide: maxSide) { data[$0] }.image
    }

    func testCopiedImage() async {
        let img = await decode(types: [png], data: [png: imageData(40, 20)], file: nil, maxSide: 1600)
        XCTAssertEqual(img.map { [$0.width, $0.height] }, [40, 20], "a small picture keeps its size")
        let big = await decode(types: [png], data: [png: imageData(3200, 100)], file: nil, maxSide: 1600)
        XCTAssertEqual(big.map { [$0.width, $0.height] }, [1600, 50], "a big one shrinks to maxSide")
    }

    func testFallsBackFromUnreadablePNGToTIFF() async {
        let tiff = UTType.tiff.identifier
        let validTIFF = imageData(30, 60, type: .tiff)
        let types = [png, tiff]
        let validPNG = imageData(40, 20)
        let unreadablePNG = Data(validPNG.prefix(8)) // PNG signature with no pixels.
        let fallback = await decode(types: types, data: [png: unreadablePNG, tiff: validTIFF], file: nil, maxSide: 1600)
        XCTAssertEqual(fallback.map { [$0.width, $0.height] }, [30, 60])

        let preferred = await decode(types: types, data: [png: validPNG, tiff: validTIFF], file: nil, maxSide: 1600)
        XCTAssertEqual(preferred.map { [$0.width, $0.height] }, [40, 20])
    }

    func testFallsBackFromOversizePNGToTIFF() async {
        let tiff = UTType.tiff.identifier
        let oversizedPNG = imageData(40001, 1000)
        let validTIFF = imageData(30, 60, type: .tiff)
        let result = await ClipboardPicture.image(types: [png, tiff], file: nil, maxSide: 1600) { type in
            type == UTType.png.identifier ? oversizedPNG : validTIFF
        }
        XCTAssertEqual(result.image.map { [$0.width, $0.height] }, [30, 60])
        XCTAssertFalse(result.tooLarge)
        let selection = ClipboardPicture.imageForCopiedSelection(
            types: [text, png, tiff],
            data: [png: imageData(40001, 1000), tiff: imageData(30, 60, type: .tiff)],
            file: nil, maxSide: 1600, text: "caption [Image]"
        )
        XCTAssertEqual(selection.map { [$0.width, $0.height] }, [30, 60])
    }

    func testFallsBackFromByteOversizeTIFFToWebP() async {
        let tiff = UTType.tiff.identifier, webp = UTType.webP.identifier
        let oversizedTIFF = imageData(6000, 4000, type: .tiff)
        XCTAssertGreaterThan(oversizedTIFF.count, 32 << 20)
        let validWebP = Data(base64Encoded: "UklGRhoAAABXRUJQVlA4TA0AAAAvAAAAEAcQERGIiP4HAA==")!
        let result = await ClipboardPicture.image(types: [tiff, webp], file: nil, maxSide: 1600) { type in
            type == tiff ? oversizedTIFF : validWebP
        }
        XCTAssertEqual(result.image.map { [$0.width, $0.height] }, [1, 1])
        XCTAssertFalse(result.tooLarge)
        let selection = ClipboardPicture.imageForCopiedSelection(
            types: [text, tiff, webp], data: [tiff: oversizedTIFF, webp: validWebP],
            file: nil, maxSide: 1600, text: "caption [Image]"
        )
        XCTAssertEqual(selection.map { [$0.width, $0.height] }, [1, 1])
    }

    func testImageSelectionPlaceholderUsesCopiedImageOnlyWhenPresent() {
        let image = ClipboardPicture.imageForCopiedSelection(types: [text, png], data: [png: imageData(12, 8)], file: nil, maxSide: 1600, text: "[Image]")
        XCTAssertEqual(image.map { [$0.width, $0.height] }, [12, 8])
        let mixed = ClipboardPicture.imageForCopiedSelection(types: [text, png], data: [png: imageData(12, 8)], file: nil, maxSide: 1600, text: "caption [Image]")
        XCTAssertEqual(mixed.map { [$0.width, $0.height] }, [12, 8])
        XCTAssertNil(ClipboardPicture.imageForCopiedSelection(types: [text], data: [:], file: nil, maxSide: 1600, text: "[Image]"),
                     "literal placeholder text without an image stays text")
        XCTAssertNil(ClipboardPicture.imageForCopiedSelection(types: [text, png], data: [png: imageData(12, 8)], file: nil, maxSide: 1600, text: "caption"),
                     "ordinary selected text does not opt into an image")
    }

    func testPlainTextSelectionSkipsTheImageRead() {
        let tiff = UTType.tiff.identifier
        var read: [String] = []
        let collect = { (text: String?) in
            ClipboardPicture.copiedSelectionImageData(types: [self.text, tiff], text: text) { type in
                read.append(type)
                return self.imageData(12, 8, type: .tiff)
            }
        }
        XCTAssertTrue(collect("caption").isEmpty)
        XCTAssertTrue(collect(nil).isEmpty)
        XCTAssertTrue(read.isEmpty, "plain text never reads the pasteboard's image bytes")
        let optedIn = collect("caption [Image]")
        XCTAssertEqual(read, [tiff], "an [Image] placeholder reads its image representation")
        XCTAssertNotNil(optedIn[tiff])
    }

    func testImageSelectionFallsBackFromUnreadablePNGToTIFF() {
        let tiff = UTType.tiff.identifier
        let validPNG = imageData(40, 20)
        let unreadablePNG = Data(validPNG.prefix(8))
        let validTIFF = imageData(30, 60, type: .tiff)
        let image = ClipboardPicture.imageForCopiedSelection(types: [text, png, tiff], data: [png: unreadablePNG, tiff: validTIFF], file: nil, maxSide: 1600, text: "caption [Image]")
        XCTAssertEqual(image.map { [$0.width, $0.height] }, [30, 60])
    }

    func testReadsLaterFormatOnlyWhenNeeded() async {
        let tiff = UTType.tiff.identifier
        let validPNG = imageData(40, 20)
        let validTIFF = imageData(30, 60, type: .tiff)
        let types = [png, tiff]
        let preferred = await ClipboardPicture.image(types: types, file: nil, maxSide: 1600) { type in
            XCTAssertEqual(type, UTType.png.identifier)
            return validPNG
        }
        XCTAssertEqual(preferred.image?.width, 40)
        let fallback = await ClipboardPicture.image(types: types, file: nil, maxSide: 1600) { type in
            type == tiff ? validTIFF : nil
        }
        XCTAssertEqual(fallback.image?.width, 30)
    }

    func testRejectsSourceBytesAbove32MiB() async {
        let bytes = imageData(6000, 4000, type: .tiff)
        XCTAssertGreaterThan(bytes.count, 32 << 20)
        let result = await ClipboardPicture.image(types: [UTType.tiff.identifier], file: nil, maxSide: 1600) { _ in bytes }
        XCTAssertNil(result.image, "a valid image over the source byte limit is rejected before decoding")
        XCTAssertTrue(result.tooLarge)
    }

    func testRejectsSourcePixelsAbove40MP() async {
        let bytes = imageData(40001, 1000)
        let result = await ClipboardPicture.image(types: [png], file: nil, maxSide: 1600) { _ in bytes }
        XCTAssertNil(result.image, "a valid image over the source pixel limit is rejected before decoding")
        XCTAssertTrue(result.tooLarge)
    }

    func testRejectsCopiedFileAbove32MiB() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let pic = dir.appendingPathComponent("huge.tiff")
        try imageData(6000, 4000, type: .tiff).write(to: pic)
        let result = await ClipboardPicture.image(types: [UTType.fileURL.identifier], file: pic, maxSide: 1600) { _ in nil }
        XCTAssertNil(result.image, "a copied file over the source byte limit is rejected before decoding")
        XCTAssertTrue(result.tooLarge)
    }

    func testCopiedSelectionRejectsOversizeSources() async throws {
        let tiff = UTType.tiff.identifier
        let bytes = imageData(6000, 4000, type: .tiff)
        XCTAssertGreaterThan(bytes.count, 32 << 20)
        XCTAssertNil(ClipboardPicture.imageForCopiedSelection(types: [text, tiff], data: [tiff: bytes], file: nil, maxSide: 1600, text: "[Image]"))

        let pixels = imageData(40001, 1000)
        XCTAssertNil(ClipboardPicture.imageForCopiedSelection(types: [text, png], data: [png: pixels], file: nil, maxSide: 1600, text: "[Image]"))

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let pic = dir.appendingPathComponent("huge.tiff")
        try bytes.write(to: pic)
        XCTAssertNil(ClipboardPicture.imageForCopiedSelection(types: [UTType.fileURL.identifier], data: [:], file: pic, maxSide: 1600, text: "[Image]"))
    }

    func testCopiedWebPOnly() async {
        // A 1x1 lossless WebP: ImageIO decodes WebP but cannot write it.
        let webp = UTType.webP.identifier
        let bytes = Data(base64Encoded: "UklGRhoAAABXRUJQVlA4TA0AAAAvAAAAEAcQERGIiP4HAA==")!
        let img = await decode(types: [webp], data: [webp: bytes], file: nil, maxSide: 1600)
        XCTAssertEqual(img.map { [$0.width, $0.height] }, [1, 1], "a clipboard whose only picture is WebP still sends it")
    }

    private func expectNoImage(types: [String], data: [String: Data], file: URL?, maxSide: Int, _ message: String,
                               line: UInt = #line) async {
        let image = await decode(types: types, data: data, file: file, maxSide: maxSide)
        XCTAssertNil(image, message, line: line)
    }

    func testNoPicture() async {
        await expectNoImage(types: [], data: [:], file: nil, maxSide: 1600, "empty clipboard")
        await expectNoImage(types: [text], data: [:], file: nil, maxSide: 1600, "text")
        await expectNoImage(types: [text, png], data: [png: imageData(10, 10)], file: nil, maxSide: 1600,
                     "text with a picture of itself (a spreadsheet range)")
        let broken = await ClipboardPicture.image(types: [png], file: nil, maxSide: 1600) { _ in Data("not a png".utf8) }
        XCTAssertNil(broken.image, "broken data")
        XCTAssertFalse(broken.tooLarge, "an unreadable image is not an oversized image")
    }

    func testCopiedFile() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let pic = dir.appendingPathComponent("photo.png"), doc = dir.appendingPathComponent("notes.txt")
        try imageData(30, 60).write(to: pic)
        try Data("hello".utf8).write(to: doc)
        // Finder puts the file, its name as text and its icon.
        let finder = [UTType.fileURL.identifier, text, UTType.tiff.identifier]
        let img = await decode(types: finder, data: [:], file: pic, maxSide: 1600)
        XCTAssertEqual(img.map { [$0.width, $0.height] }, [30, 60], "an image file")
        let unreadable = await ClipboardPicture.image(types: finder, file: doc, maxSide: 1600) { _ in nil }
        XCTAssertNil(unreadable.image, "a text file: not its icon")
        XCTAssertFalse(unreadable.tooLarge, "a non-image file is not an oversized image")
    }

    func testUnreadableImageFileFallsBackToClipboardTIFF() async throws {
        let tiff = UTType.tiff.identifier
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let pic = dir.appendingPathComponent("copied.tiff")
        try imageData(10, 10, type: .tiff).write(to: pic)
        try FileManager.default.setAttributes([.posixPermissions: 0], ofItemAtPath: pic.path)
        XCTAssertThrowsError(try Data(contentsOf: pic), "the fixture must really be unreadable")

        let clipboard = imageData(30, 60, type: .tiff)
        let types = [UTType.fileURL.identifier, tiff]
        let result = await ClipboardPicture.image(types: types, file: pic, maxSide: 1600) { type in
            type == tiff ? clipboard : nil
        }
        XCTAssertEqual(result.image.map { [$0.width, $0.height] }, [30, 60])
        XCTAssertFalse(result.tooLarge)

        let selection = ClipboardPicture.imageForCopiedSelection(
            types: [text, tiff], data: [tiff: clipboard], file: pic, maxSide: 1600, text: "[Image]"
        )
        XCTAssertEqual(selection.map { [$0.width, $0.height] }, [30, 60])
    }

    func testReadableImageFileStillWinsOverClipboardData() async throws {
        let tiff = UTType.tiff.identifier
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let pic = dir.appendingPathComponent("copied.png")
        try imageData(40, 20).write(to: pic)
        let clipboard = imageData(30, 60, type: .tiff)
        let types = [UTType.fileURL.identifier, tiff]
        let result = await ClipboardPicture.image(types: types, file: pic, maxSide: 1600) { type in
            type == tiff ? clipboard : nil
        }
        XCTAssertEqual(result.image.map { [$0.width, $0.height] }, [40, 20])
        let selection = ClipboardPicture.imageForCopiedSelection(
            types: [text, tiff], data: [tiff: clipboard], file: pic, maxSide: 1600, text: "[Image]"
        )
        XCTAssertEqual(selection.map { [$0.width, $0.height] }, [40, 20])
    }
}
