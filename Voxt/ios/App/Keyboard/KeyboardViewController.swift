import SwiftUI
import UIKit
import VoxtBridge
import VoxtKeyboard

/// The Voxt keyboard extension: VoxtKeyboard's view over the other app's
/// text field. It records nothing itself (a keyboard cannot): the Voxt
/// app does, with its session turned on from here (VoxtKit's DictationHost).
final class KeyboardViewController: UIInputViewController {
    private var model: KeyboardModel?
    private var hostingController: UIHostingController<KeyboardView>?
    private var lastFullAccess = false
    fileprivate private(set) var isKeyboardVisible = false

    override func viewDidLoad() {
        super.viewDidLoad()
        hasDictationKey = true
        installKeyboard()
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        isKeyboardVisible = true
        hasDictationKey = true
        if hasFullAccess != lastFullAccess {
            reinstallKeyboard()
        } else if let model, let host = hostingController {
            host.rootView = makeRootView(model: model)
        }
        model?.appear()
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        isKeyboardVisible = true
        hasDictationKey = true
        // Re-run appear() once view.window is guaranteed non-nil so any result
        // that arrived before or during viewWillAppear inserts immediately.
        model?.appear()
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        isKeyboardVisible = false
        model?.disappear()
    }

    override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        guard isKeyboardVisible, viewIfLoaded?.window != nil else { return }
        model?.fieldChanged()
    }

    override func selectionDidChange(_ textInput: UITextInput?) {
        super.selectionDidChange(textInput)
        guard isKeyboardVisible, viewIfLoaded?.window != nil else { return }
        model?.fieldChanged()
    }

    private func installKeyboard() {
        lastFullAccess = hasFullAccess
        let input = ProxyInput(controller: self)
        // Without full access the keyboard has no shared container.
        let channel = hasFullAccess ? DictationChannel.shared() : nil
        let model = KeyboardModel(channel: channel, input: input, openApp: { [weak self] in self?.openApp($0) })
        model.eventStream = channel?.events("keyboard")  // nil unless a local test build turned events on
        let host = UIHostingController(rootView: makeRootView(model: model))
        host.view.backgroundColor = .clear
        host.view.translatesAutoresizingMaskIntoConstraints = false
        addChild(host)
        view.addSubview(host.view)
        let height = view.heightAnchor.constraint(equalToConstant: 270)
        height.priority = UILayoutPriority(999)
        NSLayoutConstraint.activate([
            host.view.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            host.view.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            host.view.topAnchor.constraint(equalTo: view.topAnchor),
            host.view.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            height,
        ])
        host.didMove(toParent: self)
        self.model = model
        self.hostingController = host
    }

    private func reinstallKeyboard() {
        model?.disappear()
        if let host = hostingController {
            host.willMove(toParent: nil)
            host.view.removeFromSuperview()
            host.removeFromParent()
        }
        hostingController = nil
        model = nil
        installKeyboard()
    }

    private func makeRootView(model: KeyboardModel) -> KeyboardView {
        KeyboardView(
            model: model,
            showsNextKeyboard: needsInputModeSwitchKey,
            nextKeyboard: { [weak self] in self?.advanceToNextInputMode() }
        )
    }

    /// Opens the Voxt app. An extension has no UIApplication.shared, so the
    /// application is found on the responder chain.
    private func openApp(_ url: URL) {
        let selector = NSSelectorFromString("openURL:options:completionHandler:")
        var responder: UIResponder? = self
        while let current = responder {
            if current is UIApplication, current.responds(to: selector), let imp = current.method(for: selector) {
                typealias Open = @convention(c) (AnyObject, Selector, NSURL, NSDictionary, (@convention(block) (Bool) -> Void)?) -> Void
                unsafeBitCast(imp, to: Open.self)(current, selector, url as NSURL, NSDictionary(), nil)
                return
            }
            responder = current.next
        }
        extensionContext?.open(url, completionHandler: nil)
    }
}

/// The other app's text field, dynamically reading the controller's current
/// `textDocumentProxy` so proxy swaps across field changes never target a stale proxy.
@MainActor
private final class ProxyInput: TextInput {
    private weak var controller: KeyboardViewController?

    init(controller: KeyboardViewController) {
        self.controller = controller
    }

    private var proxy: UITextDocumentProxy? {
        guard let controller, controller.isKeyboardVisible, controller.viewIfLoaded?.window != nil else {
            return nil
        }
        return controller.textDocumentProxy
    }

    var isReadyForInput: Bool { proxy != nil }
    var documentIdentifier: UUID? { proxyDocumentIdentifier(proxy) }
    var documentContextBeforeInput: String? { proxy?.documentContextBeforeInput }
    var documentContextAfterInput: String? { proxy?.documentContextAfterInput }
    var selectedText: String? { proxy?.selectedText }

    func insertText(_ text: String) {
        guard let proxy, !text.isEmpty else { return }
        // Some third-party iOS hosts silently drop large single-shot insertText
        // payloads over XPC; chunk long passages into safe slices.
        let chunkLimit = 120
        guard text.count > 160 else {
            proxy.insertText(text)
            return
        }
        var start = text.startIndex
        while start < text.endIndex {
            let end = text.index(start, offsetBy: chunkLimit, limitedBy: text.endIndex) ?? text.endIndex
            proxy.insertText(String(text[start..<end]))
            start = end
        }
    }

    func deleteBackward() {
        proxy?.deleteBackward()
    }
}
