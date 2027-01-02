import Cocoa

// Same sRGB values as SGLive's ice capsule and speaking state.
let ice = NSColor(srgbRed: 203 / 255, green: 227 / 255, blue: 250 / 255, alpha: 1)
let iceActive = NSColor(srgbRed: 186 / 255, green: 220 / 255, blue: 252 / 255, alpha: 1)
let ink = NSColor(srgbRed: 17 / 255, green: 41 / 255, blue: 65 / 255, alpha: 1)
let iphoneBlue = NSColor(srgbRed: 0, green: 122 / 255, blue: 1, alpha: 1)

final class Marker: NSView {
  var region = false
  override func draw(_ dirtyRect: NSRect) {
    let blue = iphoneBlue
    let r = bounds.width / 2
    if region {
      let wash = NSGradient(
        colors: [
          iceActive.withAlphaComponent(0.12), ice.withAlphaComponent(0.33),
          ice.withAlphaComponent(0),
        ],
        atLocations: [0, 0.53, 1], colorSpace: .sRGB)
      let center = NSPoint(x: r, y: r)
      wash?.draw(fromCenter: center, radius: 0, toCenter: center, radius: r, options: [])
      let ring = NSBezierPath(ovalIn: bounds.insetBy(dx: r * 0.52, dy: r * 0.52))
      blue.withAlphaComponent(0.075).setFill()
      ring.fill()
      blue.withAlphaComponent(0.50).setStroke()
      ring.lineWidth = 1.4
      ring.stroke()
    } else {
      ice.withAlphaComponent(0.90).setFill()
      NSBezierPath(ovalIn: bounds.insetBy(dx: 2, dy: 2)).fill()
      blue.withAlphaComponent(0.24).setStroke()
      NSBezierPath(ovalIn: bounds.insetBy(dx: 8, dy: 8)).stroke()
      blue.setFill()
      NSBezierPath(ovalIn: bounds.insetBy(dx: r - 5, dy: r - 5)).fill()
    }
  }
}

final class Surface: NSView {
  let dot = Marker(frame: NSRect(x: 0, y: 0, width: 42, height: 42))
  let wash = Marker(frame: NSRect(x: 0, y: 0, width: 242, height: 242))
  var destination: Point?
  var highlight: Point?
  var steady = false
  var reduced: Bool { NSWorkspace.shared.accessibilityDisplayShouldReduceMotion }
  func setup() {
    wantsLayer = true
    wash.region = true
    addSubview(wash)
    addSubview(dot)
    clear()
  }
  func clear() {
    dot.layer?.removeAllAnimations()
    wash.layer?.removeAllAnimations()
    wash.alphaValue = 0
    dot.isHidden = true
    destination = nil
    highlight = nil
    steady = false
  }
  func origin(_ p: Point, _ view: NSView) -> NSPoint {
    NSPoint(
      x: p.x * bounds.width - view.bounds.midX, y: (1 - p.y) * bounds.height - view.bounds.midY)
  }
  func guide(_ p: Point?) {
    guard p != destination else { return }
    let move = destination != nil && !reduced
    destination = p
    dot.isHidden = p == nil
    guard let p else { return }
    let end = origin(p, dot)
    if move {
      NSAnimationContext.runAnimationGroup { context in
        context.duration = 0.28
        context.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
        dot.animator().setFrameOrigin(end)
      }
    } else {
      dot.setFrameOrigin(end)
    }
  }
  func show(_ p: Point?, settled: Bool = false, immediately: Bool = false) {
    let changed = (highlight == nil) != (p == nil) || steady != settled
    if let p, highlight != p { wash.setFrameOrigin(origin(p, wash)) }
    highlight = p
    steady = settled
    guard changed || immediately else { return }
    let opacity: CGFloat = p == nil ? 0 : (settled ? 1 : 0.77)
    if reduced || immediately {
      wash.layer?.removeAllAnimations()
      wash.alphaValue = opacity
    } else {
      NSAnimationContext.runAnimationGroup { context in
        context.duration = 0.13
        wash.animator().alphaValue = opacity
      }
    }
  }
}

// Native button tracking and accessibility, with a translucent shared blue bezel.
final class IceButton: NSButton {
  var isOption = false
  override func draw(_ dirtyRect: NSRect) {
    let solid = NSWorkspace.shared.accessibilityDisplayShouldReduceTransparency
    let contrast = NSWorkspace.shared.accessibilityDisplayShouldIncreaseContrast
    let selected = !isOption || state == .on
    let b =
      isOption
      ? NSRect(x: 1, y: bounds.midY - 7, width: 14, height: 14) : bounds.insetBy(dx: 2, dy: 4)
    let radius: CGFloat = isOption ? 4.5 : 9
    let bezel = NSBezierPath(roundedRect: b, xRadius: radius, yRadius: radius)
    let fill = selected ? iphoneBlue : NSColor.white
    let opacity: CGFloat = solid || contrast ? 1 : (selected ? 0.88 : 0.75)
    fill.withAlphaComponent(opacity).setFill()
    bezel.fill()
    if cell?.isHighlighted == true || (contrast && selected) {
      ink.withAlphaComponent(0.25).setFill()
      bezel.fill()
    }
    if isOption && selected {
      let check = NSBezierPath()
      let sign: CGFloat = isFlipped ? 1 : -1
      check.move(to: NSPoint(x: b.midX - 3.6, y: b.midY))
      check.line(to: NSPoint(x: b.midX - 0.9, y: b.midY + 2.7 * sign))
      check.line(to: NSPoint(x: b.midX + 3.8, y: b.midY - 3 * sign))
      check.lineWidth = 1.8
      check.lineCapStyle = .round
      check.lineJoinStyle = .round
      NSColor.white.setStroke()
      check.stroke()
    }
    let attrs: [NSAttributedString.Key: Any] = [
      .font: NSFont.systemFont(ofSize: isOption ? 12 : 13, weight: isOption ? .regular : .medium),
      .foregroundColor: isOption ? ink : NSColor.white,
    ]
    let size = (title as NSString).size(withAttributes: attrs)
    let x = isOption ? b.maxX + 5 : round(bounds.midX - size.width / 2)
    (title as NSString).draw(
      at: NSPoint(x: x, y: round(bounds.midY - size.height / 2)), withAttributes: attrs)
  }
}
