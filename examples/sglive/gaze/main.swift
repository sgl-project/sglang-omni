import AVFoundation
import Cocoa
import Vision

typealias Point = SIMD2<Double>
func eye(_ rim: [Point], _ pupil: Point) -> Point? {
  guard let l = rim.min(by: { $0.x < $1.x }), let r = rim.max(by: { $0.x < $1.x }),
    r.x - l.x > 0.01, let top = rim.map(\.y).max(), let bottom = rim.map(\.y).min(),
    top - bottom > 0.09 * (r.x - l.x)
  else { return nil }
  let axis = r - l
  let delta = pupil - (l + r) / 2
  let p =
    Point(axis.x * delta.x + axis.y * delta.y, det(axis, delta))
    / (axis.x * axis.x + axis.y * axis.y)
  return abs(p.x) < 0.5 && abs(p.y) < 0.35 ? p : nil
}

func feature(_ buffer: CVPixelBuffer) -> Point? {
  let req = VNDetectFaceLandmarksRequest()
  do { try VNImageRequestHandler(cvPixelBuffer: buffer).perform([req]) } catch { return nil }
  guard let faces = req.results, faces.count == 1, let f = faces.first,
    let m = f.landmarks
  else { return nil }
  func points(_ region: VNFaceLandmarkRegion2D?) -> [Point] {
    (region?.normalizedPoints ?? []).map {
      Point(
        Double($0.x) * f.boundingBox.width * Double(CVPixelBufferGetWidth(buffer)),
        Double($0.y) * f.boundingBox.height * Double(CVPixelBufferGetHeight(buffer)))
    }
  }
  let left = points(m.leftEye)
  let right = points(m.rightEye)
  var lp = points(m.leftPupil).first
  var rp = points(m.rightPupil).first
  if lp == nil || rp == nil {
    guard CVPixelBufferGetPlaneCount(buffer) == 2,
      CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess
    else { return nil }
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    guard let ptr = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return nil }
    let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
    let width = CVPixelBufferGetWidth(buffer)
    let height = CVPixelBufferGetHeight(buffer)
    let offset = Point(f.boundingBox.minX * Double(width), f.boundingBox.minY * Double(height))
    func estimate(_ rim: [Point]) -> Point? {
      darkCenter(rim.map { $0 + offset }, width: width, height: height) { x, y in
        Double(ptr.load(fromByteOffset: y * stride + x, as: UInt8.self))
      }.map { $0 - offset }
    }
    lp = lp ?? estimate(left)
    rp = rp ?? estimate(right)
  }
  guard let lp, let rp, let l = eye(left, lp), let r = eye(right, rp) else { return nil }
  return (l + r) / 2
}

enum Action { case idle, ask, start, blocked }
func gate(_ enabled: Bool, _ status: AVAuthorizationStatus) -> Action {
  guard enabled else { return .idle }
  switch status {
  case .authorized: return .start
  case .notDetermined: return .ask
  default: return .blocked
  }
}

final class Camera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
  let session = AVCaptureSession()
  let queue = DispatchQueue(label: "local.gaze")
  var deliver: ((Point?) -> Void)?
  private var last = 0.0
  let device = AVCaptureDevice.default(for: .video)
  func start() {
    queue.async { [self] in
      guard let device,
        let input = try? AVCaptureDeviceInput(device: device), session.canAddInput(input)
      else { return }
      session.addInput(input)
      if session.canSetSessionPreset(.hd1920x1080) {
        session.sessionPreset = .hd1920x1080
      } else if session.canSetSessionPreset(.hd1280x720) {
        session.sessionPreset = .hd1280x720
      }
      let output = AVCaptureVideoDataOutput()
      output.videoSettings = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
      ]
      output.alwaysDiscardsLateVideoFrames = true
      guard session.canAddOutput(output) else { return }
      session.addOutput(output)
      output.setSampleBufferDelegate(self, queue: queue)
      session.startRunning()
    }
  }
  func stop() {
    deliver = nil
    queue.async { [self] in session.stopRunning() }
  }
  func captureOutput(
    _ output: AVCaptureOutput, didOutput sample: CMSampleBuffer,
    from connection: AVCaptureConnection
  ) {
    let now = ProcessInfo.processInfo.systemUptime
    guard now - last > 0.030, let buffer = CMSampleBufferGetImageBuffer(sample) else { return }
    last = now
    let p = feature(buffer)
    DispatchQueue.main.async { [weak self] in self?.deliver?(p) }
  }
}

func primaryDisplay() -> NSScreen? {
  guard let first = NSScreen.screens.first,
    let id = first.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber,
    id.uint32Value == CGMainDisplayID(), CGDisplayBounds(id.uint32Value).origin == .zero,
    first.frame.origin == .zero
  else { return nil }
  return first
}

final class Panel: NSView, NSWindowDelegate {
  let status = NSTextField(labelWithString: "")
  let toggle = IceButton(title: "开启相机", target: nil, action: nil)
  let reset = NSButton(title: "重新校准", target: nil, action: nil)
  let surface = Surface()
  var overlay: NSPanel?
  let heading = NSTextField(labelWithString: "视线定位")
  func attachDesktop(_ frame: NSRect) {
    let layer = NSPanel(
      contentRect: frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered,
      defer: false)
    layer.sharingType = .none
    layer.backgroundColor = .clear
    layer.isOpaque = false
    layer.hasShadow = false
    layer.ignoresMouseEvents = true
    layer.hidesOnDeactivate = false
    layer.level = .floating
    layer.collectionBehavior = [
      .canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle, .stationary,
    ]
    layer.contentView = surface
    surface.frame = NSRect(origin: .zero, size: frame.size)
    overlay = layer
  }
  var channelUnavailable = false
  let channel = VoiceChannel()
  let display = IceButton(title: "显示注视区域", target: nil, action: nil)
  var feedback = RegionFeedback()
  var lastValid = 0.0
  var camera: Camera?
  var generation = 0
  var tracker = Tracker()
  var timer: Timer?
  var monitor: Any?
  func setup() {
    toggle.target = self
    toggle.action = #selector(begin)
    reset.target = self
    reset.action = #selector(calibrate)
    reset.isEnabled = UserDefaults.standard.data(forKey: Calibration.key) != nil
    surface.setup()
    heading.alignment = .center
    heading.font = .systemFont(ofSize: 16, weight: .semibold)
    heading.textColor = ink
    addSubview(heading)
    appearance = NSAppearance(named: .aqua)
    NSWorkspace.shared.notificationCenter.addObserver(
      self, selector: #selector(stopForSleep(_:)), name: NSWorkspace.screensDidSleepNotification,
      object: nil)
    NSWorkspace.shared.notificationCenter.addObserver(
      self, selector: #selector(stopForSleep(_:)),
      name: NSWorkspace.sessionDidResignActiveNotification, object: nil)
    NotificationCenter.default.addObserver(
      self, selector: #selector(stopForSleep(_:)),
      name: NSApplication.didChangeScreenParametersNotification, object: nil)
    display.setButtonType(.switch)
    display.isOption = true
    display.controlSize = .small
    display.font = .systemFont(ofSize: 12)
    let labelWidth = (display.title as NSString).size(withAttributes: [.font: display.font!]).width
    display.setFrameSize(NSSize(width: ceil(labelWidth) + 21, height: 20))
    toggle.toolTip = "校准后，当前与上一处注视位置可能随语音发给所选模型。切换应用时继续采集，关闭相机即停止。"
    toggle.setAccessibilityHelp(toggle.toolTip)
    display.target = self
    display.action = #selector(changeDisplay)
    display.state = .off
    display.toolTip = "仅控制蓝圈显示，不影响语音使用注视位置。"
    status.font = .systemFont(ofSize: 11)
    status.textColor = ink.withAlphaComponent(0.82)
    status.alignment = .center
    status.lineBreakMode = .byTruncatingTail
    for v in [status, toggle, reset, display] { addSubview(v) }
    monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] e in
      guard let s = self else { return e }
      if e.keyCode == 53 {
        s.off()
        return nil
      }
      return e
    }
  }
  override func draw(_ dirtyRect: NSRect) {
    let alpha: CGFloat = NSWorkspace.shared.accessibilityDisplayShouldReduceTransparency ? 1 : 0.92
    ice.blended(withFraction: 0.30, of: .white)?.withAlphaComponent(alpha).setFill()
    NSBezierPath(roundedRect: bounds, xRadius: 16, yRadius: 16).fill()
  }
  override func layout() {
    super.layout()
    heading.frame = NSRect(x: 0, y: bounds.height - 33, width: bounds.width, height: 23)
    status.frame = NSRect(x: 6, y: 43, width: bounds.width - 12, height: 16)
    display.setFrameOrigin(
      NSPoint(
        x: round((bounds.width - display.frame.width) / 2),
        y: bounds.height - 56))
    toggle.frame = NSRect(x: 13, y: 9, width: 116, height: 36)
    reset.frame = NSRect(x: bounds.width - 129, y: 9, width: 116, height: 36)
  }
  @objc func stopForSleep(_ note: Notification) {
    if camera != nil || toggle.action == #selector(off) { off() }
  }
  @objc func changeDisplay() {
    feedback = RegionFeedback()
    let point = display.state == .on ? tracker.cursor : nil
    surface.show(point, immediately: true)
  }
  @objc func begin() {
    generation += 1
    let id = generation
    toggle.title = "关闭相机"
    toggle.action = #selector(off)
    status.stringValue = "等待相机授权"
    func resolve(_ auth: AVAuthorizationStatus) {
      switch gate(id == generation, auth) {
      case .idle: return
      case .ask:
        AVCaptureDevice.requestAccess(for: .video) { granted in
          DispatchQueue.main.async { resolve(granted ? .authorized : .denied) }
        }
      case .blocked:
        off()
        status.stringValue = "相机权限不可用 · 已关闭"
      case .start:
        guard let primary = primaryDisplay(), let overlay else {
          off()
          status.stringValue = "无法识别主显示器，已关闭"
          return
        }
        overlay.setFrame(primary.frame, display: false)
        surface.frame = NSRect(origin: .zero, size: primary.frame.size)
        let c = Camera()
        camera = c
        heading.stringValue = "视线定位"
        overlay.orderFrontRegardless()
        c.deliver = { [weak self] p in self?.receive(p) }
        reset.isEnabled = true
        if let id = c.device?.uniqueID,
          let saved = Calibration.load(camera: id, displayID: CGMainDisplayID())
        {
          tracker = Tracker(saved: saved)
          lastValid = ProcessInfo.processInfo.systemUptime
          status.stringValue = "已沿用本机校准"
        } else {
          startCalibration()
        }
        watchdog(6)
        window?.orderOut(nil)
        c.start()
      }
    }
    resolve(AVCaptureDevice.authorizationStatus(for: .video))
  }
  func watchdog(_ delay: Double) {
    timer?.invalidate()
    timer = Timer.scheduledTimer(withTimeInterval: delay, repeats: false) { [weak self] _ in
      self?.off()
      self?.status.stringValue = "未收到相机画面 · 已关闭"
    }
  }
  @objc func off() {
    generation += 1
    timer?.invalidate()
    channel.stop()
    channelUnavailable = false
    camera?.stop()
    camera = nil
    status.toolTip = nil
    tracker = Tracker()
    surface.clear()
    changeDisplay()
    overlay?.orderOut(nil)
    window?.orderFrontRegardless()
    heading.stringValue = "视线定位"
    reset.isEnabled = UserDefaults.standard.data(forKey: Calibration.key) != nil
    toggle.title = "开启相机"
    toggle.action = #selector(begin)
    status.stringValue = ""
  }

  func windowWillClose(_ notification: Notification) {
    off()
    NSApp.terminate(nil)
  }
  @objc func calibrate() {
    UserDefaults.standard.removeObject(forKey: Calibration.key)
    guard camera != nil else {
      reset.isEnabled = false
      status.stringValue = "校准已清除，请开启相机重新校准"
      return
    }
    window?.orderOut(nil)
    startCalibration()
  }
  func startCalibration() {
    channel.stop()
    tracker = Tracker()
    status.toolTip = nil
    surface.clear()
    changeDisplay()
    surface.guide(tracker.target)
    lastValid = ProcessInfo.processInfo.systemUptime
    status.stringValue = ""
    channelUnavailable = false
  }
  func receive(_ p: Point?) {
    watchdog(2)
    let now = ProcessInfo.processInfo.systemUptime
    let wasReady = tracker.ready
    tracker.feed(p, at: now)
    if !wasReady, tracker.ready, let fit = tracker.fit, let id = camera?.device?.uniqueID {
      Calibration(camera: id, displayID: CGMainDisplayID(), fit: fit)?.save()
    }
    if tracker.filter.outsidePrimary { channel.clearPositions() }
    if !channelUnavailable {
      channelUnavailable = !channel.update(
        enabled: camera != nil,
        calibrated: tracker.ready && tracker.fit != nil && tracker.failure == nil,
        point: tracker.cursor, now: now)
    }
    if p != nil { lastValid = now }
    surface.guide(tracker.target)
    feedback.update(display.state == .on ? tracker.cursor : nil, at: now)
    surface.show(feedback.visible, settled: feedback.settled)
    if now - lastValid > 30 {
      off()
      status.stringValue = "长时间未检测到双眼，已关闭相机"
    } else if let failure = tracker.failure {
      if window?.isVisible == false { window?.orderFrontRegardless() }
      status.stringValue = failure
    } else if now - lastValid > 0.75 {
      status.stringValue = "请正对镜头，确保双眼清晰可见"
    } else if channelUnavailable {
      status.stringValue = "语音位置不可用，请重新校准"
    } else {
      status.stringValue = ""
    }
  }
}

if CommandLine.arguments.contains("--preview") {
  try preview()
  exit(0)
}
if CommandLine.arguments.contains("--test") {
  compareFilters()
  try testVoice()
  for auth in [AVAuthorizationStatus.denied, .restricted, .notDetermined, .authorized] {
    precondition(gate(false, auth) == .idle)
  }
  precondition(gate(true, .denied) == .blocked && gate(true, .restricted) == .blocked)
  precondition(gate(true, .notDetermined) == .ask && gate(true, .authorized) == .start)
  print("PASS simulated permission routing, disabled and stale callbacks")
  let rim = [Point(0, 0), Point(10, 3), Point(20, 0), Point(10, -3)]
  precondition(eye(rim, Point(12, 1)) == Point(0.1, 0.05))
  precondition(eye([rim[0], rim[2]], Point(10, 0)) == nil)
  let box = [Point(2, 2), Point(32, 2), Point(32, 16), Point(2, 16)]
  let iris = darkCenter(box, width: 36, height: 20) { x, y in
    (19..<25).contains(x) && (7..<13).contains(y) ? 35 : 180
  }
  precondition(length(iris! - Point(22, 10)) < 0.00001)
  precondition(darkCenter(box, width: 36, height: 20) { _, _ in 100 } == nil)
  print("PASS synthetic dark-center fallback, image Y orientation and low contrast rejection")
  let x = Point(-0.07, 0.01)
  let y = Point(0.01, -0.035)
  let c = Point(0.02, 0.01)
  func signal(_ q: Point) -> Point { c + x * (q.x - 0.5) + y * (q.y - 0.5) }
  func dwell(_ t: inout Tracker, _ q: Point, _ clock: inout Double) {
    let target = t.target
    for j in 0..<40 {
      clock += 0.055
      let noise = Double(j % 3 - 1) * 0.0002
      let sample = j == 10 ? nil : signal(q) + Point(noise, -noise)
      t.feed(sample, at: clock)
      if t.target != target { return }
    }
    preconditionFailure("did not advance")
  }
  var t = Tracker()
  var clock = 0.0
  for (i, q) in targets.enumerated() {
    dwell(&t, i == 3 ? targets[1] : q, &clock)
  }
  precondition(t.retry == 3)
  dwell(&t, targets[3], &clock)
  for q in checks { dwell(&t, q, &clock) }
  precondition(t.ready && t.errors.allSatisfy { length($0) < 0.015 })
  try testCalibration(t.fit!)
  var inaccurate = Tracker()
  for q in targets { dwell(&inaccurate, q, &clock) }
  dwell(&inaccurate, targets[4], &clock)
  precondition(!inaccurate.ready && inaccurate.failure != nil)
  print("PASS poor validation does not enable gaze")
  let between = Point(0.37, 0.62)
  for _ in 0..<6 {
    clock += 0.05
    t.feed(signal(between), at: clock)
  }
  precondition(length(t.cursor! - between) < 0.015)
  t.feed(nil, at: clock + 0.1)
  precondition(t.cursor == nil)
  print(
    "PASS simulated automatic 7-point calibration, blink, single-target retry, 2 independent checks, continuous position and loss"
  )
  var still = Tracker()
  for _ in targets { dwell(&still, targets[0], &clock) }
  precondition(still.failure != nil && !still.ready)
  print("PASS indistinguishable directions rejected")
  var frame: CVPixelBuffer?
  precondition(
    CVPixelBufferCreate(nil, 640, 480, kCVPixelFormatType_32BGRA, nil, &frame) == kCVReturnSuccess)
  let blank = frame!
  CVPixelBufferLockBaseAddress(blank, [])
  memset(CVPixelBufferGetBaseAddress(blank)!, 0, CVPixelBufferGetDataSize(blank))
  CVPixelBufferUnlockBaseAddress(blank, [])
  let check = VNDetectFaceLandmarksRequest()
  try VNImageRequestHandler(cvPixelBuffer: blank).perform([check])
  precondition(check.results?.isEmpty == true && feature(blank) == nil)
  print("PASS local Vision on synthetic 640x480 blank frame: zero faces, no gaze")
  exit(0)
}
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
guard let screen = primaryDisplay() else { exit(1) }
let area = screen.visibleFrame
let window = NSPanel(
  contentRect: NSRect(x: area.maxX - 292, y: area.maxY - 146, width: 272, height: 124),
  styleMask: [.nonactivatingPanel, .titled, .closable, .fullSizeContentView], backing: .buffered, defer: false)
window.sharingType = .none
window.backgroundColor = .clear
window.isOpaque = false
window.titleVisibility = .hidden
window.titlebarAppearsTransparent = true
window.isMovableByWindowBackground = true
window.hidesOnDeactivate = false
window.level = .floating
window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
window.appearance = NSAppearance(named: .aqua)
let panel = Panel(frame: window.contentView!.bounds)
window.contentView = panel
window.delegate = panel
NotificationCenter.default.addObserver(
  panel, selector: #selector(Panel.stopForSleep(_:)), name: NSApplication.willTerminateNotification,
  object: nil)
window.title = "SGLive · 视线定位"
panel.setup()
panel.attachDesktop(screen.frame)
let controls = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
controls.button?.title = "视线"
controls.button?.toolTip = "停止相机并显示视线定位设置"
controls.button?.target = panel
controls.button?.action = #selector(Panel.off)
if CommandLine.arguments.contains("--voxt") {
  window.orderFrontRegardless()
  FileHandle.standardInput.readabilityHandler = { handle in
    if handle.availableData.isEmpty {
      handle.readabilityHandler = nil
      DispatchQueue.main.async { NSApp.terminate(nil) }
    }
  }
  panel.begin()
} else {
  window.orderFrontRegardless()
}
app.run()
