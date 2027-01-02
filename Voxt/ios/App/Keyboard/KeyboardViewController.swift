import Combine
import SwiftUI
import UIKit
import VoxtBridge
import VoxtKeyboard

/// Custom `UIInputView` enabling native iOS keyboard click sounds (`UIDevice.current.playInputClick()`).
private final class KeyboardInputView: UIInputView, UIInputViewAudioFeedback {
    var enableInputClicksWhenVisible: Bool { true }
}

/// The Voxt keyboard extension: VoxtKeyboard's view over the other app's
/// text field. Supports native long-press globe switching (`handleInputModeList`),
/// contextual return-key labels, system key clicks, and clean lifecycle teardown.
final class KeyboardViewController: UIInputViewController {
    private var model: KeyboardModel?
    private var hostingController: UIHostingController<KeyboardView>?
    private var lastFullAccess = false
    private var lastNeedsInputModeSwitchKey = false
    private var lastReturnKeyTitle: String?
    private var lastReturnKeyProminent = false
    private var deferredPrewarmTask: Task<Void, Never>?
    private var hostLifecycleObservers: [NSObjectProtocol] = []
    private var languageObserver: AnyCancellable?
    fileprivate private(set) var isKeyboardVisible = false

    override func loadView() {
        inputView = KeyboardInputView(frame: .zero, inputViewStyle: .keyboard)
        hasDictationKey = true
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        lastFullAccess = hasFullAccess
        let input = ProxyInput(controller: self)
        let channel = hasFullAccess ? DictationChannel.shared() : nil
        channel?.appendKeyboardDiagnostic(event: "kb.lifecycle", detail: "viewDidLoad fullAccess=\(hasFullAccess)")
        let backend = hasFullAccess ? KeyboardDirectPipeline(channel: channel, hostView: view) : nil
        let model = KeyboardModel(
            channel: channel,
            input: input,
            openApp: { [weak self] in self?.openApp($0) },
            inKeyboardBackend: backend
        )
        self.model = model
        observeLanguage(on: model)

        let returnKey = resolvedReturnKey()
        lastReturnKeyTitle = returnKey.title
        lastReturnKeyProminent = returnKey.prominent
        // Defer reading `needsInputModeSwitchKey` until `viewWillAppear` once UIKit has
        // connected the view service to the host app (avoids pre-connection UIKit error).
        lastNeedsInputModeSwitchKey = false
        let host = UIHostingController(rootView: makeRootView(model: model, returnKey: returnKey, showsNextKeyboard: false))
        host.view.backgroundColor = .clear
        host.view.translatesAutoresizingMaskIntoConstraints = false
        addChild(host)
        view.addSubview(host.view)

        let keyboardHeight: CGFloat = UIDevice.current.userInterfaceIdiom == .pad ? 284 : 248
        let height = view.heightAnchor.constraint(equalToConstant: keyboardHeight)
        height.priority = UILayoutPriority(999)
        NSLayoutConstraint.activate([
            host.view.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            host.view.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            host.view.topAnchor.constraint(equalTo: view.topAnchor),
            host.view.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            height,
        ])
        host.didMove(toParent: self)
        hostingController = host

        // Screen lock / transient overlays (screenshots, Control Center) fire
        // NSExtensionHostWillResignActive before/without viewWillDisappear. Synchronously
        // flush any active Route B PCM on WillResignActive without killing the recording,
        // and pair with DidBecomeActive so the keyboard never stays stranded.
        let center = NotificationCenter.default
        hostLifecycleObservers = [
            center.addObserver(forName: .NSExtensionHostWillResignActive, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated {
                    self?.model?.willResignActive()
                }
            },
            center.addObserver(forName: .NSExtensionHostDidBecomeActive, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated {
                    self?.model?.didBecomeActive()
                }
            },
            center.addObserver(forName: .NSExtensionHostDidEnterBackground, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated {
                    self?.model?.disappear()
                }
            },
        ]
    }

    deinit {
        for obs in hostLifecycleObservers {
            NotificationCenter.default.removeObserver(obs)
        }
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        isKeyboardVisible = true
        hasDictationKey = true
        refreshHostView(force: false)
        // Always re-attach observers and polling on every viewWillAppear:
        // iOS reuses the UIHostingController across keyboard show/hide cycles,
        // so SwiftUI's .onAppear does not fire again after the first presentation.
        model?.appear()
    }

    override func viewDidAppear(_ animated: Bool) {
        super.viewDidAppear(animated)
        isKeyboardVisible = true
        hasDictationKey = true
        refreshHostView(force: false, allowInputModeSwitchKeyQuery: true)
        // Re-run appear() once view.window is guaranteed non-nil so any result
        // that arrived before or during viewWillAppear inserts immediately.
        model?.appear()
        // Pre-warm hidden WKWebView asynchronously AFTER the first frame has appeared
        // with a valid window/bounds (never in viewDidLoad), eliminating cold-start
        // clipping on the first Speak tap without blocking keyboard presentation.
        deferredPrewarmTask?.cancel()
        deferredPrewarmTask = Task { @MainActor [weak self] in
            await Task.yield()
            guard let self, !Task.isCancelled, self.isKeyboardVisible, self.viewIfLoaded?.window != nil else { return }
            self.model?.prewarmInKeyboardIfNeeded()
        }
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        isKeyboardVisible = false
        deferredPrewarmTask?.cancel()
        deferredPrewarmTask = nil
        model?.disappear()
    }

    override func didReceiveMemoryWarning() {
        super.didReceiveMemoryWarning()
        model?.handleMemoryWarning()
    }

    override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        guard isKeyboardVisible, viewIfLoaded?.window != nil else { return }
        model?.fieldChanged()
        refreshHostView(force: false)
    }

    override func selectionDidChange(_ textInput: UITextInput?) {
        super.selectionDidChange(textInput)
        guard isKeyboardVisible, viewIfLoaded?.window != nil else { return }
        model?.fieldChanged()
    }

    private func refreshHostView(force: Bool, allowInputModeSwitchKeyQuery: Bool = false) {
        var modelReplaced = false
        if hasFullAccess != lastFullAccess, let oldModel = model {
            lastFullAccess = hasFullAccess
            oldModel.disappear()
            let input = ProxyInput(controller: self)
            let channel = hasFullAccess ? DictationChannel.shared() : nil
            let backend = hasFullAccess ? KeyboardDirectPipeline(channel: channel, hostView: view) : nil
            model = KeyboardModel(
                channel: channel,
                input: input,
                openApp: { [weak self] in self?.openApp($0) },
                inKeyboardBackend: backend
            )
            if let model {
                observeLanguage(on: model)
            }
            modelReplaced = true
        }
        guard let model else { return }
        let returnKey = resolvedReturnKey()
        let showsNext = allowInputModeSwitchKeyQuery ? needsInputModeSwitchKey : lastNeedsInputModeSwitchKey
        guard force || modelReplaced || showsNext != lastNeedsInputModeSwitchKey || returnKey.title != lastReturnKeyTitle || returnKey.prominent != lastReturnKeyProminent else {
            return
        }
        lastNeedsInputModeSwitchKey = showsNext
        lastReturnKeyTitle = returnKey.title
        lastReturnKeyProminent = returnKey.prominent
        hostingController?.rootView = makeRootView(model: model, returnKey: returnKey, showsNextKeyboard: showsNext)
    }

    private func makeRootView(model: KeyboardModel, returnKey: (title: String?, prominent: Bool), showsNextKeyboard: Bool) -> KeyboardView {
        return KeyboardView(
            model: model,
            showsNextKeyboard: showsNextKeyboard,
            nextKeyboard: { [weak self] in self?.advanceToNextInputMode() },
            returnKeyTitle: returnKey.title,
            returnKeyProminent: returnKey.prominent,
            makeNextKeyboardButton: { [weak self] in
                let button = UIButton(type: .system)
                if let self {
                    button.addTarget(self, action: #selector(UIInputViewController.handleInputModeList(from:with:)), for: .allTouchEvents)
                }
                return button
            }
        )
    }

    private func observeLanguage(on model: KeyboardModel) {
        languageObserver = model.$language
            .removeDuplicates()
            .dropFirst()
            .sink { [weak self] _ in
                self?.refreshHostView(force: false)
            }
    }

    private func resolvedReturnKey() -> (title: String?, prominent: Bool) {
        let lang = model?.language ?? ""
        switch textDocumentProxy.returnKeyType {
        case .send:
            return (KeyboardModel.returnKeyTitle(for: .send, language: lang), true)
        case .search:
            return (KeyboardModel.returnKeyTitle(for: .search, language: lang), true)
        case .go:
            return (KeyboardModel.returnKeyTitle(for: .go, language: lang), true)
        case .done:
            return (KeyboardModel.returnKeyTitle(for: .done, language: lang), true)
        case .next:
            return (KeyboardModel.returnKeyTitle(for: .next, language: lang), false)
        default:
            return (nil, false)
        }
    }

    /// Opens the Voxt app from the keyboard extension.
    private func openApp(_ url: URL) {
        var responder: UIResponder? = self
        while let current = responder {
            if let application = current as? UIApplication {
                application.open(url, options: [:], completionHandler: nil)
                return
            }
            responder = current.next
        }
        extensionContext?.open(url, completionHandler: nil)
    }
}

/// Dynamic proxy adapter that always reads the controller's live `textDocumentProxy`.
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
    var documentIdentifier: UUID? { SafeDocumentIdentifier.read(from: proxy) }
    var documentContextBeforeInput: String? { proxy?.documentContextBeforeInput }
    var documentContextAfterInput: String? { proxy?.documentContextAfterInput }
    var selectedText: String? { proxy?.selectedText }

    func insertText(_ text: String) {
        guard let proxy, !text.isEmpty else { return }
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
