import SwiftUI
import UIKit
import VoxtBridge
import VoxtKeyboard

/// The Voxt keyboard extension: VoxtKeyboard's view over the other app's
/// text field. It records nothing itself (a keyboard cannot): the Voxt
/// app does, with its session turned on from here (VoxtKit's DictationHost).
final class KeyboardViewController: UIInputViewController {
    private var model: KeyboardModel?

    override func viewDidLoad() {
        super.viewDidLoad()
        let input = ProxyInput(proxy: textDocumentProxy)
        // Without full access the keyboard has no shared container.
        let channel = hasFullAccess ? DictationChannel.shared() : nil
        let model = KeyboardModel(channel: channel, input: input, openApp: { [weak self] in self?.openApp($0) })
        let host = UIHostingController(rootView: KeyboardView(model: model, showsNextKeyboard: needsInputModeSwitchKey,
                                                              nextKeyboard: { [weak self] in self?.advanceToNextInputMode() }))
        host.view.backgroundColor = .clear
        host.view.translatesAutoresizingMaskIntoConstraints = false
        addChild(host)
        view.addSubview(host.view)
        NSLayoutConstraint.activate([
            host.view.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            host.view.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            host.view.topAnchor.constraint(equalTo: view.topAnchor),
            host.view.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            view.heightAnchor.constraint(equalToConstant: 270),
        ])
        host.didMove(toParent: self)
        self.model = model
    }

    override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        model?.fieldChanged()
    }

    override func selectionDidChange(_ textInput: UITextInput?) {
        super.selectionDidChange(textInput)
        model?.fieldChanged()
    }

    /// Opens the Voxt app. An extension has no UIApplication.shared, so the
    /// application is found on the responder chain.
    private func openApp(_ url: URL) {
        let selector = NSSelectorFromString("openURL:options:completionHandler:")
        var responder: UIResponder? = self
        while let current = responder {
            if current is UIApplication, current.responds(to: selector) {
                typealias Open = @convention(c) (AnyObject, Selector, NSURL, NSDictionary, AnyObject?) -> Void
                unsafeBitCast(current.method(for: selector), to: Open.self)(current, selector, url as NSURL, NSDictionary(), nil)
                return
            }
            responder = current.next
        }
    }
}

/// The other app's text field, as VoxtKeyboard's TextInput.
@MainActor
private final class ProxyInput: TextInput {
    private let proxy: UITextDocumentProxy

    init(proxy: UITextDocumentProxy) {
        self.proxy = proxy
    }

    var documentIdentifier: UUID? { proxy.documentIdentifier }
    var documentContextBeforeInput: String? { proxy.documentContextBeforeInput }
    var documentContextAfterInput: String? { proxy.documentContextAfterInput }
    var selectedText: String? { proxy.selectedText }

    func insertText(_ text: String) {
        proxy.insertText(text)
    }

    func deleteBackward() {
        proxy.deleteBackward()
    }
}
