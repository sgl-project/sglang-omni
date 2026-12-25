import Carbon
import CoreGraphics
import Foundation
import VoxtNewHelperKit

/// Check the original field before sending the key events to its process.
enum TaskPaste {
    /// Remember the Accessibility element and selection without storing its contents.
    final class Field {
        let pid: Int
        let element: CFTypeRef
        let range: CFRange

        private let selectionDigest: Int?

        init(pid: Int, element: CFTypeRef, range: CFRange, selection: String?) {
            self.pid = pid
            self.element = element
            self.range = range
            selectionDigest = selection.flatMap { $0.utf16.count == range.length ? PasteChecker.digest($0) : nil }
        }

        func matchesSelection(_ text: String?) -> Bool {
            if range.length == 0 { return text?.isEmpty ?? true }
            guard let text else { return false }
            return selectionDigest == PasteChecker.digest(text)
        }

        func matches(_ current: Field?) -> Bool {
            guard let current else { return false }
            return current.pid == pid && CFEqual(current.element, element)
                && current.range.location == range.location && current.range.length == range.length
                && (range.length == 0 || (selectionDigest != nil && selectionDigest == current.selectionDigest))
        }
    }

    /// Returns the refusal, or nil once both key events have been sent.
    @MainActor static func send(target: Int?, front: App, original: Field?, focused: Field?, ready: Bool, asks: Bool = false,
                                start: Double, post: (pid_t) -> Bool, putBack: () -> (Bool, Bool)) -> PasteResult? {
        guard ready, !asks, let target, let pid = pid_t(exactly: target), pid > 0,
              let original, original.pid == target, original.matches(focused), post(pid) else {
            let (restored, taken) = putBack()
            return PasteResult(posted: false, restored: restored, clipboardTaken: taken,
                               ms: round1(monotonicMs() - start), front: front, systemPrompt: asks ? true : nil)
        }
        return nil
    }

    /// Never retry a failed directed paste through the global keyboard.
    static func post(to pid: pid_t) -> Bool {
        let events = events()
        for event in events { event.postToPid(pid) }
        return !events.isEmpty
    }

    /// ⌘V down and up; empty when macOS made none.
    static func events() -> [CGEvent] {
        let source = CGEventSource(stateID: .hidSystemState)
        let key = CGKeyCode(kVK_ANSI_V)
        guard let down = CGEvent(keyboardEventSource: source, virtualKey: key, keyDown: true),
              let up = CGEvent(keyboardEventSource: source, virtualKey: key, keyDown: false) else { return [] }
        for event in [down, up] {
            event.flags = .maskCommand
            event.setIntegerValueField(.eventSourceUserData, value: InjectedEvent.marker)
        }
        return [down, up]
    }
}
