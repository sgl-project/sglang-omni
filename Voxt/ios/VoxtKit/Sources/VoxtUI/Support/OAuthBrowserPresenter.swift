import Foundation

#if canImport(UIKit) && canImport(SafariServices)
import AuthenticationServices
import SafariServices
import UIKit

/// Presents an in-app browser for RFC 8252 loopback OAuth flows (OpenAI Sign-In,
/// Notion, Feishu, Lark, Linear) so Voxt stays active in the foreground and the
/// local Go loopback server receives the redirect immediately.
///
/// Supports both standard `SFSafariViewController` (1st sign-in, shares Safari
/// cookies for frictionless login) and cookie-isolated ephemeral
/// `ASWebAuthenticationSession` (`prefersEphemeralWebBrowserSession = true`,
/// used when adding a 2nd ChatGPT account so Safari cookies never silently
/// re-authorize Account #1).
@MainActor
final class OAuthBrowserPresenter: NSObject, SFSafariViewControllerDelegate, ASWebAuthenticationPresentationContextProviding {
    static let shared = OAuthBrowserPresenter()

    private weak var activeSafari: SFSafariViewController?
    private var activeAuthSession: ASWebAuthenticationSession?
    private var onUserDismiss: (() -> Void)?

    func present(url: URL, ephemeral: Bool = false, onDismiss: @escaping () -> Void) -> Bool {
        guard let scheme = url.scheme?.lowercased(), scheme == "https" || scheme == "http" else {
            return false
        }
        if ephemeral {
            return presentEphemeral(url: url, onDismiss: onDismiss)
        }
        dismiss(notify: false)
        guard let root = Self.topViewController(), !root.isBeingDismissed else {
            return false
        }
        let config = SFSafariViewController.Configuration()
        config.entersReaderIfAvailable = false
        config.barCollapsingEnabled = true
        let safari = SFSafariViewController(url: url, configuration: config)
        safari.modalPresentationStyle = .pageSheet
        safari.dismissButtonStyle = .cancel
        safari.delegate = self
        activeSafari = safari
        onUserDismiss = onDismiss
        root.present(safari, animated: true)
        return true
    }

    private func presentEphemeral(url: URL, onDismiss: @escaping () -> Void) -> Bool {
        guard Self.keyWindow() != nil else {
            return false
        }
        dismiss(notify: false)
        onUserDismiss = onDismiss
        let session = ASWebAuthenticationSession(
            url: url,
            callbackURLScheme: "voxt-loopback-ephemeral"
        ) { [weak self] _, _ in
            Task { @MainActor [weak self] in
                guard let self, self.activeAuthSession != nil else { return }
                self.activeAuthSession = nil
                let cb = self.onUserDismiss
                self.onUserDismiss = nil
                cb?()
            }
        }
        session.presentationContextProvider = self
        session.prefersEphemeralWebBrowserSession = true
        activeAuthSession = session
        let started = session.start()
        if !started {
            activeAuthSession = nil
            onUserDismiss = nil
            return false
        }
        return true
    }

    func dismiss(notify: Bool = false) {
        let cb = notify ? onUserDismiss : nil
        onUserDismiss = nil
        if let auth = activeAuthSession {
            activeAuthSession = nil
            auth.cancel()
            cb?()
            return
        }
        if let safari = activeSafari {
            activeSafari = nil
            safari.dismiss(animated: true) {
                cb?()
            }
        } else {
            cb?()
        }
    }

    nonisolated func safariViewControllerDidFinish(_ controller: SFSafariViewController) {
        Task { @MainActor in
            guard self.activeSafari === controller else { return }
            self.activeSafari = nil
            let cb = self.onUserDismiss
            self.onUserDismiss = nil
            cb?()
        }
    }

    nonisolated func presentationAnchor(for session: ASWebAuthenticationSession) -> ASPresentationAnchor {
        MainActor.assumeIsolated {
            Self.keyWindow() ?? ASPresentationAnchor()
        }
    }

    private static func keyWindow() -> UIWindow? {
        let scenes = UIApplication.shared.connectedScenes
            .compactMap { $0 as? UIWindowScene }
            .filter { $0.activationState == .foregroundActive || $0.activationState == .foregroundInactive }
        return scenes.flatMap(\.windows).first(where: \.isKeyWindow) ?? scenes.flatMap(\.windows).first
    }

    private static func topViewController() -> UIViewController? {
        var top = keyWindow()?.rootViewController
        while let presented = top?.presentedViewController {
            top = presented
        }
        return top
    }
}
#else
/// Headless macOS stub for SwiftPM unit tests.
@MainActor
final class OAuthBrowserPresenter {
    static let shared = OAuthBrowserPresenter()
    func present(url: URL, ephemeral: Bool = false, onDismiss: @escaping () -> Void) -> Bool { false }
    func dismiss(notify: Bool = false) {}
}
#endif
