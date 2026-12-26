import AppKit
import CoreGraphics
import Foundation
import ImageIO
@preconcurrency import ScreenCaptureKit
import UniformTypeIdentifiers
import VoxtNewHelperKit

/// screen.window: a JPEG of an app's front window, for a language model
/// that takes images. ScreenCaptureKit draws the window alone (no
/// overlay, nothing on top of it); macOS checks Screen Recording against
/// Voxt.app.
enum ScreenWindow {
    static func capture(_ p: ScreenWindowParams) async throws -> ScreenWindowResult {
        guard CGPreflightScreenCaptureAccess() else {
            throw RPCError.denied(PermissionName.screenRecording, "Voxt may not record the screen")
        }
        guard let id = frontWindow(pid: pid_t(p.pid)) else { return ScreenWindowResult() }
        let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
        guard let window = content.windows.first(where: { $0.windowID == id }) else { return ScreenWindowResult() }
        let filter = SCContentFilter(desktopIndependentWindow: window)
        let config = SCStreamConfiguration()
        let pixelScale = CGFloat(filter.pointPixelScale)
        let w = filter.contentRect.width * pixelScale, h = filter.contentRect.height * pixelScale
        let scale = min(1, CGFloat(screenSide(p.maxSide)) / max(w, h, 1))
        config.width = max(1, Int(w * scale))
        config.height = max(1, Int(h * scale))
        config.showsCursor = false
        let image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: config)
        return ScreenWindowResult(jpeg: jpeg(image))
    }

    /// screen.look: a JPEG of the whole display that target is on (a menu
    /// is a window of its own), without the windows of the process hidden.
    static func display(_ target: ScreenTarget, hiding hidden: pid_t) async throws -> Data {
        let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
        guard let display = content.displays.first(where: { $0.displayID == target.displayID }) else {
            throw RPCError(Code.internal, "The display went away during the capture")
        }
        let windows = content.windows.filter { $0.owningApplication?.processID == hidden }
        let config = SCStreamConfiguration()
        let size = target.imageSize
        config.width = size.width
        config.height = size.height
        config.showsCursor = false
        let image = try await SCScreenshotManager.captureImage(contentFilter: SCContentFilter(display: display, excludingWindows: windows),
                                                               configuration: config)
        guard let data = jpeg(image) else { throw RPCError(Code.internal, "The picture of the screen could not be encoded") }
        return data
    }

    /// The window on top of pid's at the normal level, on screen.
    static func frontWindow(pid: pid_t) -> CGWindowID? { windows(pid: pid).first?.id }

    /// pid's windows on screen at the normal level, front to back (as
    /// CGWindowList lists them), with their places in global points.
    static func windows(pid: pid_t) -> [(id: UInt32, bounds: CGRect)] {
        let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
        var found: [(id: UInt32, bounds: CGRect)] = []
        for w in list where (w[kCGWindowOwnerPID as String] as? pid_t) == pid && (w[kCGWindowLayer as String] as? Int) == 0 {
            guard let id = w[kCGWindowNumber as String] as? CGWindowID, let place = w[kCGWindowBounds as String] as? NSDictionary,
                  let bounds = CGRect(dictionaryRepresentation: place as CFDictionary) else { continue }
            found.append((id: id, bounds: bounds))
        }
        return found
    }

    /// Whether macOS shows a dialog that only the user may answer, on any display.
    static func systemAsks(front: App?) -> Bool {
        let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
        var ids: [pid_t: String?] = [:]
        return SystemPrompts.ask(front: front?.bundleId, windows: list.compactMap { w in
            guard let pid = w[kCGWindowOwnerPID as String] as? pid_t, let place = w[kCGWindowBounds as String] as? NSDictionary,
                  let bounds = CGRect(dictionaryRepresentation: place as CFDictionary) else { return nil }
            let id = ids[pid] ?? NSRunningApplication(processIdentifier: pid)?.bundleIdentifier
            ids[pid] = .some(id)
            return SystemPrompts.Window(bundleId: id, alpha: w[kCGWindowAlpha as String] as? Double ?? 1, bounds: bounds)
        })
    }

    static func jpeg(_ image: CGImage) -> Data? {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dest, image, [kCGImageDestinationLossyCompressionQuality: 0.7] as CFDictionary)
        return CGImageDestinationFinalize(dest) ? data as Data : nil
    }
}
