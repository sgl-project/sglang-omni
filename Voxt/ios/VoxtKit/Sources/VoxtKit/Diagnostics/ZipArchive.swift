import Foundation

public enum ZipArchiveError: Error, Equatable, Sendable {
    case invalidEntryName(String)
    case entryNameTooLong(String)
    case tooManyEntries(Int)
    case entryTooLarge(String)
    case archiveTooLarge
}

/// Pure-Swift, zero-dependency PKZIP archive writer using Store (method 0)
/// and standard IEEE 802.3 CRC-32 checksums.
public enum ZipArchive {
    private static let localFileHeaderSignature: UInt32 = 0x0403_4B50
    private static let centralDirectoryHeaderSignature: UInt32 = 0x0201_4B50
    private static let endOfCentralDirectorySignature: UInt32 = 0x0605_4B50

    /// Version made by: Unix (3) + ZIP 2.0 (20).
    private static let versionMadeBy: UInt16 = (3 << 8) | 20
    /// Version needed to extract: ZIP 2.0 (20).
    private static let versionNeeded: UInt16 = 20
    /// Bit 11: Language encoding flag (UTF-8 filenames).
    private static let utf8Flag: UInt16 = 0x0800
    /// Method 0: Store (no compression).
    private static let storeMethod: UInt16 = 0
    /// Regular file permissions rw-r--r-- (0100644) in upper 16 bits for Unix.
    private static let regularFileExternalAttributes: UInt32 = UInt32(0o100644) << 16

    private static let crc32Table: [UInt32] = {
        (0..<256).map { index in
            var c = UInt32(index)
            for _ in 0..<8 {
                if (c & 1) != 0 {
                    c = 0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >>= 1
                }
            }
            return c
        }
    }()

    /// Computes standard IEEE 802.3 CRC-32 for `data`.
    public static func crc32(_ data: Data) -> UInt32 {
        var crc: UInt32 = 0xFFFF_FFFF
        data.withUnsafeBytes { rawBuffer in
            for byte in rawBuffer {
                let tableIndex = Int((crc ^ UInt32(byte)) & 0xFF)
                crc = crc32Table[tableIndex] ^ (crc >> 8)
            }
        }
        return crc ^ 0xFFFF_FFFF
    }

    /// Builds a valid PKZIP archive in memory from the provided `(name, data)` entries.
    public static func archive(
        entries: [(name: String, data: Data)],
        modified: Date = Date()
    ) throws -> Data {
        guard entries.count <= Int(UInt16.max) else {
            throw ZipArchiveError.tooManyEntries(entries.count)
        }

        let (dosTime, dosDate) = dosDateTime(from: modified)

        var output = Data()
        let estimatedSize = entries.reduce(into: 22) { acc, entry in
            acc += 30 + 46 + (entry.name.utf8.count * 2) + entry.data.count
        }
        output.reserveCapacity(estimatedSize)

        struct CentralRecord {
            let nameData: Data
            let crc: UInt32
            let size: UInt32
            let localHeaderOffset: UInt32
        }

        var centralRecords: [CentralRecord] = []
        centralRecords.reserveCapacity(entries.count)

        for entry in entries {
            let normalizedName = normalizeEntryName(entry.name)
            guard !normalizedName.isEmpty else {
                throw ZipArchiveError.invalidEntryName(entry.name)
            }
            let nameData = Data(normalizedName.utf8)
            guard nameData.count <= Int(UInt16.max) else {
                throw ZipArchiveError.entryNameTooLong(entry.name)
            }
            guard entry.data.count <= Int(UInt32.max) else {
                throw ZipArchiveError.entryTooLarge(entry.name)
            }
            guard output.count <= Int(UInt32.max) else {
                throw ZipArchiveError.archiveTooLarge
            }

            let offset = UInt32(output.count)
            let checksum = crc32(entry.data)
            let size = UInt32(entry.data.count)
            let nameLength = UInt16(nameData.count)

            // Local file header (30 bytes + filename)
            output.appendLittleEndian(localFileHeaderSignature)
            output.appendLittleEndian(versionNeeded)
            output.appendLittleEndian(utf8Flag)
            output.appendLittleEndian(storeMethod)
            output.appendLittleEndian(dosTime)
            output.appendLittleEndian(dosDate)
            output.appendLittleEndian(checksum)
            output.appendLittleEndian(size) // compressed size
            output.appendLittleEndian(size) // uncompressed size
            output.appendLittleEndian(nameLength)
            output.appendLittleEndian(UInt16(0)) // extra field length
            output.append(nameData)
            output.append(entry.data)

            centralRecords.append(CentralRecord(
                nameData: nameData,
                crc: checksum,
                size: size,
                localHeaderOffset: offset
            ))
        }

        guard output.count <= Int(UInt32.max) else {
            throw ZipArchiveError.archiveTooLarge
        }
        let centralDirectoryOffset = UInt32(output.count)

        // Central directory file headers (46 bytes + filename each)
        for record in centralRecords {
            let nameLength = UInt16(record.nameData.count)
            output.appendLittleEndian(centralDirectoryHeaderSignature)
            output.appendLittleEndian(versionMadeBy)
            output.appendLittleEndian(versionNeeded)
            output.appendLittleEndian(utf8Flag)
            output.appendLittleEndian(storeMethod)
            output.appendLittleEndian(dosTime)
            output.appendLittleEndian(dosDate)
            output.appendLittleEndian(record.crc)
            output.appendLittleEndian(record.size) // compressed size
            output.appendLittleEndian(record.size) // uncompressed size
            output.appendLittleEndian(nameLength)
            output.appendLittleEndian(UInt16(0)) // extra field length
            output.appendLittleEndian(UInt16(0)) // file comment length
            output.appendLittleEndian(UInt16(0)) // disk number start
            output.appendLittleEndian(UInt16(0)) // internal file attributes
            output.appendLittleEndian(regularFileExternalAttributes)
            output.appendLittleEndian(record.localHeaderOffset)
            output.append(record.nameData)
        }

        let centralDirectorySizeInt = output.count - Int(centralDirectoryOffset)
        guard centralDirectorySizeInt <= Int(UInt32.max) else {
            throw ZipArchiveError.archiveTooLarge
        }
        let centralDirectorySize = UInt32(centralDirectorySizeInt)
        let entryCount = UInt16(centralRecords.count)

        // End of central directory record (22 bytes)
        output.appendLittleEndian(endOfCentralDirectorySignature)
        output.appendLittleEndian(UInt16(0)) // number of this disk
        output.appendLittleEndian(UInt16(0)) // disk where central directory starts
        output.appendLittleEndian(entryCount)
        output.appendLittleEndian(entryCount)
        output.appendLittleEndian(centralDirectorySize)
        output.appendLittleEndian(centralDirectoryOffset)
        output.appendLittleEndian(UInt16(0)) // comment length

        return output
    }

    /// Writes a PKZIP archive containing `entries` atomically to `url`.
    public static func write(
        entries: [(name: String, data: Data)],
        to url: URL,
        modified: Date = Date()
    ) throws {
        let data = try archive(entries: entries, modified: modified)
        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }

    private static func normalizeEntryName(_ name: String) -> String {
        var trimmed = name.replacingOccurrences(of: "\\", with: "/")
        while trimmed.hasPrefix("/") {
            trimmed.removeFirst()
        }
        return trimmed
    }

    private static func dosDateTime(from date: Date) -> (time: UInt16, date: UInt16) {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(secondsFromGMT: 0) ?? .current
        let components = calendar.dateComponents([.year, .month, .day, .hour, .minute, .second], from: date)

        let year = min(max(components.year ?? 1980, 1980), 2107)
        let month = min(max(components.month ?? 1, 1), 12)
        let day = min(max(components.day ?? 1, 1), 31)
        let hour = min(max(components.hour ?? 0, 0), 23)
        let minute = min(max(components.minute ?? 0, 0), 59)
        let second = min(max(components.second ?? 0, 0), 59)

        let dosTime = UInt16((hour << 11) | (minute << 5) | (second / 2))
        let dosDate = UInt16(((year - 1980) << 9) | (month << 5) | day)
        return (dosTime, dosDate)
    }
}

private extension Data {
    mutating func appendLittleEndian<T: FixedWidthInteger>(_ value: T) {
        var le = value.littleEndian
        Swift.withUnsafeBytes(of: &le) { bytes in
            append(contentsOf: bytes)
        }
    }
}
