import Foundation
import VoxtKit

/// Shared decimal byte formatting for local model sizes and failure messages.
enum LocalSetup {
    static func bytes(_ n: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.countStyle = .file
        formatter.allowsNonnumericFormatting = false  // "0 bytes", not "Zero KB"
        return formatter.string(fromByteCount: n)
    }
}

extension DownloadFailure {
    /// Why the download stopped; retry continues from what was verified.
    var message: String {
        switch self {
        case .insufficientSpace(let needed, let available):
            L("Not enough space: free up %@ more, then try again.", LocalSetup.bytes(needed - available))
        case .server(let status): L("The download server answered with error %d. Try again later.", status)
        case .corruptChunk: L("Part of the download kept arriving damaged. Try again.")
        case .badCatalog, .unsafePath, .fileMismatch: L("The download does not match this build's model list. Try again later.")
        case .storage(let why): L("The download could not be saved: %@", why)
        }
    }
}
