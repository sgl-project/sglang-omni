import Foundation

// Coordinates are fractions of the tracking surface, measured from the upper left.
let targets = [
  Point(0.5, 0.5), Point(0.16, 0.5), Point(0.30, 0.17), Point(0.70, 0.17),
  Point(0.84, 0.5), Point(0.70, 0.83), Point(0.30, 0.83),
]
let checks = [Point(0.32, 0.61), Point(0.68, 0.39)]
func length(_ p: Point) -> Double { hypot(p.x, p.y) }
func median(_ values: [Point]) -> Point {
  let i = values.count / 2
  return Point(values.map(\.x).sorted()[i], values.map(\.y).sorted()[i])
}
func det(_ a: Point, _ b: Point) -> Double { a.x * b.y - a.y * b.x }

struct Fit: Codable {
  let center, dx, dy: Point
  // Fit both axes jointly, allowing mirrored cameras and a tilted head.
  init?(_ points: [Point], omit: Int? = nil) {
    let ids = targets.indices.filter { $0 != omit }
    var a = 0.0
    var b = 0.0
    var d = 0.0
    var u = Point.zero
    var v = Point.zero
    let origin = ids.reduce(Point.zero) { $0 + targets[$1] } / Double(ids.count)
    let avg = ids.reduce(Point.zero) { $0 + points[$1] } / Double(ids.count)
    for i in ids {
      let q = targets[i] - origin
      a += q.x * q.x
      b += q.x * q.y
      d += q.y * q.y
      u += (points[i] - avg) * q.x
      v += (points[i] - avg) * q.y
    }
    let h = (u * d - v * b) / (a * d - b * b)
    let k = (v * a - u * b) / (a * d - b * b)
    guard min(length(h), length(k)) > 0.004,
      abs(det(h, k)) > 0.2 * length(h) * length(k)
    else { return nil }
    dx = h
    dy = k
    center = avg - h * origin.x - k * origin.y
  }
  func predict(_ p: Point) -> Point {
    Point(det(p - center, dy), det(dx, p - center)) / det(dx, dy)
  }
}

// Average the middle half of each fixation to limit eyelid and reflection outliers.
func fixation(_ samples: [Point]) -> Point {
  let trim = samples.count / 4
  func average(_ values: [Double]) -> Double {
    values.sorted().dropFirst(trim).dropLast(trim).reduce(0, +) / Double(values.count - 2 * trim)
  }
  return Point(average(samples.map(\.x)), average(samples.map(\.y)))
}

struct MotionFilter {
  var recent = [Point]()
  var cursor: Point?
  var outsidePrimary = false
  var previousTime: Double?
  mutating func update(_ q: Point, at time: Double) {
    recent.append(q)
    if recent.count > 3 { recent.removeFirst() }
    guard recent.count == 3 else { return }
    let p = median(recent)
    outsidePrimary = !(0...1).contains(p.x) || !(0...1).contains(p.y)
    guard !outsidePrimary else {
      cursor = nil
      return
    }
    let next = p
    let old = cursor ?? next
    let distance = length(next - old)
    let dt = min(0.1, max(0.008, time - (previousTime ?? time)))
    previousTime = time
    // A fast response needs two frames supporting the same movement.
    let agreement = length(next - q) < max(0.035, distance * 0.55)
    let speed = agreement ? min(1, max(0, (distance - 0.018) / 0.095)) : 0
    let gain = 1 - exp(-dt * (4.2 + speed * 60))
    cursor = old + (next - old) * gain
  }
}

struct Tracker {
  var points = [Point]()
  var frames = [Point]()
  var start: Double?
  var last: Double?
  var retry: Int?
  var attempts = 0
  var fit: Fit?
  var errors = [Point]()
  var failure: String?
  var filter = MotionFilter()
  var cursor: Point? { filter.cursor }
  var ready = false
  init(saved: Fit? = nil) {
    fit = saved
    ready = saved != nil
  }
  var target: Point? {
    if failure != nil || ready { return nil }
    if let i = retry { return targets[i] }
    if fit == nil { return targets[points.count] }
    return checks[errors.count]
  }
  mutating func feed(_ p: Point?, at time: Double) {
    guard failure == nil else { return }
    if let last, time - last > 0.55 {
      frames = []
      start = nil
      filter = MotionFilter()
    }
    guard let p else {
      filter = MotionFilter()
      return
    }
    last = time
    if ready, let fit {
      filter.update(fit.predict(p), at: time)
      return
    }
    if start == nil { start = time }
    guard time - start! >= 0.42 else { return }
    frames.append(p)
    guard frames.count >= 8, time - start! >= 0.73 else { return }
    let sample = fixation(frames)
    frames = []
    start = nil
    if let fit {
      let diff = fit.predict(sample) - checks[errors.count]
      guard length(diff) <= 0.20 else {
        failure = "验证偏差较大，请重新校准"
        return
      }
      errors.append(diff)
      ready = errors.count == checks.count
      return
    }
    if let i = retry {
      points[i] = sample
      retry = nil
    } else {
      points.append(sample)
    }
    guard points.count == targets.count else { return }
    // Choose the omission that leaves the most consistent remaining fixations.
    func error(_ f: Fit, _ i: Int) -> Double {
      length(f.predict(points[i]) - targets[i])
    }
    var best: (id: Int, rms: Double, omitted: Double)?
    for i in targets.indices {
      guard let candidate = Fit(points, omit: i) else { continue }
      var sum = 0.0
      for j in targets.indices where i != j {
        let e = error(candidate, j)
        sum += e * e
      }
      let rms = sqrt(sum / Double(targets.count - 1))
      if rms < (best?.rms ?? .infinity) { best = (i, rms, error(candidate, i)) }
    }
    if let b = best, b.rms < 0.23, b.omitted > max(0.22, b.rms * 2.5), attempts < 2 {
      retry = b.id
      attempts += 1
      return
    }
    guard let f = Fit(points),
      targets.indices.map({ error(f, $0) }).sorted()[targets.count / 2] < 0.25
    else {
      failure = "请靠近镜头，改善光线后重新校准"
      return
    }
    fit = f
  }
}

// Fallback only when Vision returns an eye outline without a pupil.
// Integrate dark pixels inside the eyelids, excluding the lid edges.
func darkCenter(
  _ rim: [Point], width: Int, height: Int,
  luma: (Int, Int) -> Double
) -> Point? {
  guard rim.count >= 4, let low = rim.map(\.y).min(), let high = rim.map(\.y).max(),
    low >= 0, high < Double(height), high - low >= 4
  else { return nil }
  var pixels = [(Point, Double)]()
  for y in Int(low)...Int(high) {
    let row = Double(y) + 0.5
    guard row > low + (high - low) * 0.14, row < high - (high - low) * 0.14 else { continue }
    var hits = [Double]()
    for i in rim.indices {
      let a = rim[i]
      let b = rim[(i + 1) % rim.count]
      if (a.y > row) != (b.y > row) {
        hits.append(a.x + (row - a.y) * (b.x - a.x) / (b.y - a.y))
      }
    }
    guard let left = hits.min(), let right = hits.max(), left >= 0,
      right < Double(width), right - left > 3
    else { continue }
    for x in Int(left + 1)..<Int(right) {
      pixels.append((Point(Double(x) + 0.5, row), luma(x, height - 1 - y)))
    }
  }
  guard pixels.count >= 25 else { return nil }
  let levels = pixels.map { $0.1 }.sorted()
  let dark = levels[levels.count / 10]
  let light = levels[levels.count * 8 / 10]
  guard light - dark >= 18 else { return nil }
  var sum = Point.zero
  var total = 0.0
  for (pos, level) in pixels {
    let w = max(0, 0.65 - (level - dark) / (light - dark))
    sum += pos * w
    total += w
  }
  return total > 1 ? sum / total : nil
}

// Visual feedback can lag slightly without delaying the coordinates used for interaction.
struct RegionFeedback {
  var visible: Point?
  var anchor: Point?
  var since = 0.0
  var settled = false
  mutating func update(_ p: Point?, at time: Double) {
    guard let p else {
      self = RegionFeedback()
      return
    }
    let old = visible ?? p
    let d = length(p - old)
    if d > 0.012 || visible == nil {
      visible = old + (p - old) * (d > 0.13 ? 0.8 : 0.38)
    }
    if let anchor, length(anchor - p) < 0.085 {
      settled = time - since >= 0.2
    } else {
      anchor = p
      since = time
      settled = false
    }
  }
}
