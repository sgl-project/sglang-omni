import Foundation

// screen.look on the wire: internal/helper/proto/screen_act.go field for field.

public struct ScreenLookParams: Codable, Sendable {
    /// Voxt's process: the picture leaves its windows out.
    public var hide: Int
}

/// A control as the model sees it: entry N-1 of the list is number N.
public struct ScreenControl: Codable, Sendable, Hashable {
    public var role: String
    public var name: String
    /// "checked" or "unchecked" for a checkbox or a radio button, else empty.
    public var state: String
    /// Left, top, right, bottom: points on the display.
    public var rect: [Double]

    public init(role: String, name: String, state: String = "", rect: [Double]) {
        self.role = role
        self.name = name
        self.state = state
        self.rect = rect
    }
}

public struct ScreenLookResult: Codable, Sendable {
    public var view: String
    public var window: String
    public var app: String
    public var title: String
    /// The display, in points.
    public var size: [Double]
    /// The JPEG, in pixels.
    public var imageSize: [Int]
    public var controls: [ScreenControl]
    public var cut: Bool
    /// base64 on the wire.
    public var jpeg: Data

    enum CodingKeys: String, CodingKey {
        case view, window, app, title, size
        case imageSize = "image_size"
        case controls, cut, jpeg
    }

    public init(view: String, window: String, app: String, title: String, size: [Double], imageSize: [Int],
                controls: [ScreenControl], cut: Bool, jpeg: Data) {
        self.view = view
        self.window = window
        self.app = app
        self.title = title
        self.size = size
        self.imageSize = imageSize
        self.controls = controls
        self.cut = cut
        self.jpeg = jpeg
    }
}
