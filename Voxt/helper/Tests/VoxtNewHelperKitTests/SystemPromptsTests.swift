import CoreGraphics
import Foundation
import XCTest
@testable import VoxtNewHelperKit

/// Which windows say that macOS asks the user something, on made-up window lists.
final class SystemPromptsTests: XCTestCase {
    private func window(_ id: String?, alpha: Double = 1, side: CGFloat = 300) -> SystemPrompts.Window {
        SystemPrompts.Window(bundleId: id, alpha: alpha, bounds: CGRect(x: 0, y: 0, width: side, height: side))
    }

    func testADialogNeedNotBeInFront() {
        let prompt = "com.apple.SecurityAgent", editor = "com.apple.TextEdit"
        XCTAssertTrue(SystemPrompts.ask(front: prompt, windows: []))
        XCTAssertTrue(SystemPrompts.ask(front: editor, windows: [window(editor), window(prompt)]))
        XCTAssertFalse(SystemPrompts.ask(front: editor, windows: [window(editor), window(nil)]))
        XCTAssertFalse(SystemPrompts.ask(front: nil, windows: []))
    }

    func testAWindowThatNobodySeesDoesNotCount() {
        for hidden in [window("com.apple.UserNotificationCenter", alpha: 0), window("com.apple.UserNotificationCenter", side: 1)] {
            XCTAssertFalse(SystemPrompts.ask(front: nil, windows: [hidden]))
        }
    }

    /// Their windows are always on screen, so SGLive would never work.
    func testTheRestOfMacOSDoesNotCount() {
        for id in ["com.apple.loginwindow", "com.apple.controlcenter", "com.apple.dock", "com.apple.notificationcenterui",
                   "com.apple.systempreferences"] {
            XCTAssertFalse(SystemPrompts.ask(front: id, windows: [window(id)]), id)
        }
    }

    func testTheFocusTellsToo() {
        let prompt = App(pid: 8, bundleId: "com.apple.SecurityAgent", name: nil), editor = App(pid: 7, bundleId: "com.apple.TextEdit", name: nil)
        XCTAssertEqual(SystemPrompts.own(editor, prompt), true)
        XCTAssertNil(SystemPrompts.own(editor, nil))
    }

    /// The gateway on the Mac's own desktop refuses for the same apps.
    func testTheGatewayHasTheSameApps() throws {
        let file = URL(fileURLWithPath: #filePath).appendingPathComponent("../../../../../examples/sglive/gateway/desktop/system_prompts.py").standardized
        let text = try String(contentsOf: file, encoding: .utf8)
        let ids = text.matches(of: /"(com\.apple\.[A-Za-z.]+)"/).map { String($0.1) }
        XCTAssertEqual(Set(ids), SystemPrompts.apps)
        XCTAssertEqual(ids.count, SystemPrompts.apps.count)
    }
}
