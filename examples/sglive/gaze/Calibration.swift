import Cocoa

// Only the transform and its hardware context survive an app restart.
struct Calibration: Codable {
  static let key = "sglive.gaze.calibration.v1"
  let camera: String
  let display: String
  let size: Point
  let rotation: Double
  let fit: Fit

  init?(camera: String, displayID: CGDirectDisplayID, fit: Fit) {
    guard let uuid = CGDisplayCreateUUIDFromDisplayID(displayID)?.takeRetainedValue() else {
      return nil
    }
    self.camera = camera
    display = CFUUIDCreateString(nil, uuid) as String
    size = Point(Double(CGDisplayPixelsWide(displayID)), Double(CGDisplayPixelsHigh(displayID)))
    rotation = CGDisplayRotation(displayID)
    self.fit = fit
  }

  static func load(camera: String, displayID: CGDirectDisplayID, defaults: UserDefaults = .standard)
    -> Fit?
  {
    guard let data = defaults.data(forKey: key),
      let old = try? JSONDecoder().decode(Self.self, from: data),
      let current = Self(camera: camera, displayID: displayID, fit: old.fit),
      old.camera == current.camera, old.display == current.display,
      old.size == current.size, old.rotation == current.rotation,
      min(length(old.fit.dx), length(old.fit.dy)) > 0.004,
      abs(det(old.fit.dx, old.fit.dy)) > 0.2 * length(old.fit.dx) * length(old.fit.dy)
    else { return nil }
    return old.fit
  }

  func save(_ defaults: UserDefaults = .standard) {
    if let data = try? JSONEncoder().encode(self) { defaults.set(data, forKey: Self.key) }
  }
}
