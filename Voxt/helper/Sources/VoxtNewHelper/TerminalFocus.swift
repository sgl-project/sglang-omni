import ApplicationServices
import Foundation

/// The terminal output may be selected while its input has only a caret.
/// Keep the original AX element across the wait for shortcut keys to lift.
/// AXUIElement may be used on any thread.
struct TerminalFocus: @unchecked Sendable {
    private let element: AXUIElement
    private let owner: pid_t

    init?(_ element: AXUIElement, pid: Int, mode: String, allowCopy: Bool, role: String?) {
        guard role == "AXTextArea" || role == "AXTextField" else { return nil }
        var owner: pid_t = 0
        guard AXUIElementGetPid(element, &owner) == .success, owner > 0, owner == pid,
              Browser.attribute(element, kAXSubroleAttribute) as? String != "AXSecureTextField" else { return nil }
        switch mode {
        case "app":
            guard allowCopy, role == "AXTextArea" else { return nil }
        case "xterm":
            // A code editor and its terminal have the same process. Never
            // treat an arbitrary editor caret as permission to copy a line.
            let classes = Browser.attribute(element, "AXDOMClassList") as? [String] ?? []
            let label = Browser.attribute(element, kAXDescriptionAttribute) as? String
            guard Self.isTerminalInput(classes: classes, label: label) else { return nil }
        default:
            return nil
        }
        self.element = element
        self.owner = owner
    }

    static func isTerminalInput(classes: [String], label: String?) -> Bool {
        if !classes.isEmpty { return classes.contains("xterm-helper-textarea") }
        // Chromium may expose only the accessible label. VS Code adds
        // the terminal number, title and sometimes shortcut instructions.
        guard let first = label?.split(separator: "\n").first else { return false }
        if first == "Terminal input" || first == "终端输入" { return true }
        let name = first.prefix { $0 != "," && $0 != "，" }
        for prefix in ["Terminal ", "终端 "] where name.hasPrefix(prefix) {
            let number = name.dropFirst(prefix.count)
            return !number.isEmpty && number.allSatisfy(\.isNumber)
        }
        return false
    }

    func matches(front: pid_t?, focused: (pid_t) -> AXUIElement?) -> Bool {
        // The system-wide AX focus can be unavailable even when the front
        // app reports its focused element. Use the same fallback as the read.
        guard front == owner, let current = focused(owner) else { return false }
        return CFEqual(element, current)
    }
}
