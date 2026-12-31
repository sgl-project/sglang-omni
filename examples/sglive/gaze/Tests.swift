import Cocoa

func compareFilters() {
  let center = Point(0.35, 0.48)
  let end = Point(0.76, 0.32)
  var history = [Point]()
  var old = center
  var filter = MotionFilter()
  var a = 0.0
  var b = 0.0
  var legacy = 0
  var current = 0
  for i in 0..<330 {
    let t = Double(i)
    let noise = Point(sin(1.1 * t) + cos(0.37 * t), cos(0.88 * t) - sin(0.43 * t)) * 0.008
    let p = i < 300 ? center + noise : end
    history.append(p)
    if history.count > 5 { history.removeFirst() }
    let q = median(history)
    old += (q - old) * (length(q - old) > 0.10 ? 0.72 : 0.24)
    filter.update(p, at: t / 30)
    guard let live = filter.cursor else { continue }
    if i >= 30 && i < 300 {
      a += pow(length(old - center), 2)
      b += pow(length(live - center), 2)
    }
    if i >= 300 {
      if length(old - end) < length(end - center) * 0.1 && legacy == 0 { legacy = i - 299 }
      if length(live - end) < length(end - center) * 0.1 && current == 0 { current = i - 299 }
    }
  }
  print(
    String(
      format:
        "Synthetic 30 Hz, old/new: fixation RMS %.5f / %.5f normalized units. 90%% step response %d / %d samples.",
      sqrt(a / 270), sqrt(b / 270), legacy, current))
  precondition(b < a && current > 0 && current < legacy)
  var feedback = RegionFeedback()
  feedback.update(center, at: 0)
  precondition(feedback.visible == center && !feedback.settled)
  feedback.update(center, at: 0.25)
  precondition(feedback.settled)
  for i in 1...30 {
    feedback.update(i % 2 == 0 ? center : end, at: 0.25 + Double(i) / 30)
    precondition(feedback.visible != nil)
  }
  feedback.update(nil, at: 1.32)
  precondition(feedback.visible == nil)
  print(
    "PASS visible on first valid point and all 30 moving samples, stronger at rest, clear on loss")
}

func preview() throws {
  let app = NSApplication.shared
  app.setActivationPolicy(.prohibited)
  let mainDisplay = primaryDisplay()!
  precondition(mainDisplay == NSScreen.screens[0])
  print(
    "PASS actual primary display matches CGMainDisplayID and origin (0,0), display count",
    NSScreen.screens.count)
  let panel = Panel(frame: NSRect(x: 0, y: 0, width: 272, height: 124))
  panel.setup()
  panel.attachDesktop(NSRect(x: 0, y: 0, width: 860, height: 480))
  precondition(panel.display.state == .off && panel.camera == nil)
  precondition(panel.overlay!.ignoresMouseEvents && !panel.overlay!.isVisible)
  func save(_ view: NSView, _ name: String) throws {
    view.layoutSubtreeIfNeeded()
    let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds)!
    view.cacheDisplay(in: view.bounds, to: bitmap)
    try bitmap.representation(using: .png, properties: [:])!.write(
      to: URL(fileURLWithPath: name + ".png"))
  }
  precondition(!panel.channel.active)
  try save(panel, "Idle")
  precondition(panel.subviews.compactMap { $0 as? NSButton }.count == 3)
  panel.display.performClick(nil)
  precondition(panel.display.state == .on && panel.camera == nil && !panel.channel.active)
  try save(panel, "Checked")
  panel.toggle.title = "关闭相机"
  panel.reset.isEnabled = true
  panel.startCalibration()
  precondition(panel.status.stringValue.isEmpty && !panel.channel.active)
  print("PASS one display option, no calibration copy, no sharing before successful calibration")
  try save(panel, "Settings")
  try save(panel.surface, "Calibration")
  panel.surface.guide(nil)
  panel.surface.show(Point(0.57, 0.43), settled: true, immediately: true)
  try save(panel.surface, "Region")
  panel.display.performClick(nil)
  precondition(panel.display.state == .off)
  print("PASS default off, native checkbox on/off, camera and channel remain idle")
  precondition(panel.surface.wash.alphaValue == 0)
  panel.off()
  precondition(!panel.channel.active)
  precondition(!panel.overlay!.isVisible && panel.surface.dot.isHidden)
  print("PASS offscreen desktop panel, camera idle, click-through overlay, hide and shutdown")
}

func testVoice() throws {
  let a = Point(0.25, 0.4)
  let b = Point(0.7, 0.8)
  var f = VoiceFixations()
  for i in 0...7 { f.observe(a, at: Double(i) * 0.05) }
  precondition(f.current?.point == a && f.previous == nil)
  f.observe(b, at: 0.40)
  f.observe(a, at: 0.45)
  for i in 10...17 { f.observe(b, at: Double(i) * 0.05) }
  for i in 18...40 { f.observe(b + Point(i % 2 == 0 ? 0.02 : -0.02, 0), at: Double(i) * 0.05) }
  precondition(f.previous?.point == a)
  for i in 41...180 { f.observe(b, at: Double(i) * 0.05) }
  precondition(f.previous == nil && f.current != nil)
  f.expire(10.6)
  precondition(f.current == nil)
  print("PASS 250 ms fixation, transient glance, jitter, previous 8s and current 1.5s expiry")

  for outside in [Point(-0.01, 0.3), Point(1.03, 0.4), Point(0.1, 1.15), Point(0.5, -0.1)] {
    var filter = MotionFilter()
    for i in 0...5 { filter.update(i < 3 ? a : outside, at: Double(i) / 30) }
    precondition(filter.cursor == nil && filter.outsidePrimary)
  }
  print("PASS simulated gaze outside all four primary edges is rejected, never clipped to an edge")
  let dir = FileManager.default.temporaryDirectory.appendingPathComponent("gv-\(getpid())")
  try FileManager.default.createDirectory(
    at: dir, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
  defer { try? FileManager.default.removeItem(at: dir) }
  let path = dir.appendingPathComponent("sglive-gaze-\(getuid()).sock").path
  let server = VoiceChannel(path: path)
  let now = ProcessInfo.processInfo.systemUptime
  func update(_ on: Bool, _ valid: Bool, _ q: Point?, _ t: Double) {
    precondition(server.update(enabled: on, calibrated: valid, point: q, now: t))
  }
  func fetch() throws -> [String: Any] {
    let fd = socket(AF_UNIX, SOCK_STREAM, 0)
    defer { close(fd) }
    precondition(withUnixAddress(path, { connect(fd, $0, $1) }) == 0)
    var data = Data()
    let end = Date().addingTimeInterval(1)
    var bytes = [UInt8](repeating: 0, count: 256)
    while true {
      _ = RunLoop.main.run(mode: .default, before: Date().addingTimeInterval(0.005))
      let n = recv(fd, &bytes, bytes.count, MSG_DONTWAIT)
      if n == 0 { break }
      if n > 0 { data.append(contentsOf: bytes.prefix(n)) }
      precondition(Date() < end)
    }
    precondition(data.last == 10 && data.filter { $0 == 10 }.count == 1)
    return try JSONSerialization.jsonObject(with: data) as! [String: Any]
  }
  update(false, true, a, now)
  update(true, false, a, now)
  precondition(!server.active && !FileManager.default.fileExists(atPath: path))
  update(true, true, nil, now - 1.1)
  var info = stat()
  precondition(lstat(path, &info) == 0 && info.st_mode & 0o777 == 0o600 && info.st_uid == getuid())
  let empty = try fetch()
  precondition(empty["current"] is NSNull && empty["previous"] is NSNull)
  for i in 0...7 { update(true, true, a, now - 1 + Double(i) * 0.05) }
  for i in 0...7 { update(true, true, b, now - 0.4 + Double(i) * 0.05) }
  let response = try fetch()
  let c = response["current"] as! [String: Any]
  let p = response["previous"] as! [String: Any]
  precondition(c["x"] as? Double == b.x && p["y"] as? Double == a.y)
  precondition((c["age_ms"] as! Int) < (p["age_ms"] as! Int))
  precondition(
    Set(c.keys) == ["x", "y", "age_ms"] && Set(response.keys) == ["current", "previous"])
  server.clearPositions()
  let cleared = try fetch()
  precondition(cleared["current"] is NSNull && cleared["previous"] is NSNull)
  update(false, true, nil, now)
  precondition(!FileManager.default.fileExists(atPath: path))
  update(true, true, nil, now)
  let again = try fetch()
  precondition(again["current"] is NSNull && again["previous"] is NSNull)
  update(true, false, nil, now)
  precondition(!FileManager.default.fileExists(atPath: path))
  print(
    "PASS real Unix socket 0600, consent/calibration gates, JSON line + EOF, timestamps, opt-out, restart and recalibration"
  )
}

func testCalibration(_ fit: Fit) throws {
  let name = "gaze-test-\(UUID().uuidString)"
  let store = UserDefaults(suiteName: name)!
  defer { store.removePersistentDomain(forName: name) }
  let screen = CGMainDisplayID()
  func load(_ camera: String) -> Fit? {
    Calibration.load(camera: camera, displayID: screen, defaults: store)
  }
  precondition(load("a") == nil)
  let saved = Calibration(camera: "a", displayID: screen, fit: fit)!
  saved.save(store)
  let restored = Tracker(saved: load("a"))
  precondition(restored.ready && restored.target == nil && restored.cursor == nil)
  precondition(restored.fit?.center == fit.center && load("b") == nil)
  var changed =
    try JSONSerialization.jsonObject(with: store.data(forKey: Calibration.key)!) as! [String: Any]
  changed["display"] = "other"
  store.set(try JSONSerialization.data(withJSONObject: changed), forKey: Calibration.key)
  precondition(load("a") == nil)
  store.set(Data([1]), forKey: Calibration.key)
  precondition(load("a") == nil)
  print("PASS reuse calibration, reject changed camera, display and corrupt profile")
}
