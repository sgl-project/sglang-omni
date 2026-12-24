import CoreGraphics

/// The dialogs in which macOS asks the user for a permission, a password or
/// the keychain. They are for the user alone: while one shows, SGLive neither
/// looks at the screen nor acts on it.
public enum SystemPrompts {
    /// The processes that show them, by bundle id: the names and the buttons depend on the language and the version.
    /// examples/sglive/gateway/desktop/system_prompts.py has the same ids.
    // Note (Jiaxin Deng): not loginwindow, whose windows stay on screen behind a locked screen.
    public static let apps: Set<String> = [
        "com.apple.SecurityAgent", // passwords and the keychain
        "com.apple.UserNotificationCenter", // privacy permissions
        "com.apple.accessibility.universalAccessAuthWarn", // Accessibility
        "com.apple.CoreLocationAgent", // location
        "com.apple.LocalAuthentication.UIAgent", // Touch ID
        "com.apple.LocalAuthenticationRemoteService",
        "com.apple.AuthenticationServicesCore.AuthenticationServicesAgent", // passkeys
        "com.apple.NetAuthAgent", // the password of a server
        "com.apple.wifi.WiFiAgent", // the password of a network
        "com.apple.BluetoothUIServer", // pairing a device
        "com.apple.coreservices.uiagent", // opening a downloaded app
    ]

    /// A window that is on screen. bundleId: of the process that owns it.
    public struct Window: Sendable {
        var bundleId: String?
        var alpha: Double
        var bounds: CGRect

        public init(bundleId: String?, alpha: Double, bounds: CGRect) {
            self.bundleId = bundleId
            self.alpha = alpha
            self.bounds = bounds
        }

        var visible: Bool { alpha > 0 && bounds.width > 1 && bounds.height > 1 }
    }

    /// Whether macOS asks the user something. front: the bundle id of the app in front, which such a dialog need not be.
    public static func ask(front: String?, windows: [Window]) -> Bool {
        front.map(apps.contains) == true || windows.contains { $0.visible && $0.bundleId.map(apps.contains) == true }
    }

    /// true if one of these apps shows such dialogs, else nil.
    public static func own(_ found: App?...) -> Bool? {
        found.contains { $0?.bundleId.map(apps.contains) == true } ? true : nil
    }

    static let message = "macOS is asking the user something in a system dialog, which only the user may answer"
    public static let refusal = RPCError(Code.internal, message, data: .object(["reason": .string(ScreenReason.systemPrompt)]))
}
