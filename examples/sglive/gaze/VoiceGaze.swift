import Darwin
import Foundation

struct VoiceFixations {
  struct Fix {
    var point: Point
    var time: Double
    func json(_ now: Double) -> [String: Any] {
      ["x": point.x, "y": point.y, "age_ms": Int((max(0, now - time) * 1000).rounded())]
    }
  }
  private(set) var current: Fix?
  private(set) var previous: Fix?
  private var candidate: Fix?
  private var count = 0
  private var last = -1.0

  mutating func expire(_ now: Double) {
    if let c = current, now - c.time >= 1.5 {
      current = nil
      previous = nil
    }
    if let p = previous, now - p.time >= 8 { previous = nil }
    if now - last > 0.18 { candidate = nil }
  }
  mutating func observe(_ p: Point?, at now: Double) {
    expire(now)
    guard let p, (0...1).contains(p.x), (0...1).contains(p.y) else {
      candidate = nil
      return
    }
    last = now
    if let c = current, length(c.point - p) < 0.085 {
      current = Fix(point: c.point + (p - c.point) * 0.12, time: now)
      candidate = nil
      return
    }
    guard var a = candidate, length(a.point - p) < 0.045 else {
      candidate = Fix(point: p, time: now)
      count = 1
      return
    }
    count += 1
    a.point += (p - a.point) / Double(count)
    candidate = a
    guard count >= 4, now - a.time >= 0.25 else { return }
    if let c = current, length(c.point - a.point) < 0.10 { return }
    previous = current
    current = Fix(point: a.point, time: now)
    candidate = nil
  }
  mutating func line(at now: Double) -> Data {
    expire(now)
    let obj: [String: Any] = [
      "current": current?.json(now) as Any? ?? NSNull(),
      "previous": previous?.json(now) as Any? ?? NSNull(),
    ]
    var bytes = (try? JSONSerialization.data(withJSONObject: obj)) ?? Data()
    bytes.append(10)
    return bytes
  }
}

func withUnixAddress(_ path: String, _ action: (UnsafePointer<sockaddr>, socklen_t) -> Int32)
  -> Int32
{
  var address = sockaddr_un()
  let len = MemoryLayout<sockaddr_un>.size
  address.sun_family = sa_family_t(AF_UNIX)
  address.sun_len = UInt8(len)
  let bytes = Array(path.utf8) + [UInt8(0)]
  guard bytes.count <= MemoryLayout.size(ofValue: address.sun_path) else { return -1 }
  withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: bytes) }
  return withUnsafePointer(to: &address) {
    $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { action($0, socklen_t(len)) }
  }
}

// All state and nonblocking I/O run on the main queue. No file contains gaze data.
final class VoiceChannel {
  static let standardPath = URL(fileURLWithPath: NSTemporaryDirectory())
    .appendingPathComponent("sglive-gaze-\(getuid()).sock").path
  let path: String
  private var source: DispatchSourceRead?
  private var inode: ino_t = 0
  private var samples = VoiceFixations()
  var active: Bool { source != nil }
  init(path: String = VoiceChannel.standardPath) { self.path = path }

  func update(enabled: Bool, calibrated: Bool, point: Point?, now: Double) -> Bool {
    guard enabled && calibrated else {
      if active { stop() }
      return true
    }
    if !active && !start() { return false }
    samples.observe(point, at: now)
    return true
  }
  private func start() -> Bool {
    var info = stat()
    let parent = (path as NSString).deletingLastPathComponent
    guard lstat(parent, &info) == 0, info.st_uid == getuid(),
      info.st_mode & S_IFMT == S_IFDIR, info.st_mode & 0o077 == 0
    else { return false }
    if lstat(path, &info) == 0 {
      guard info.st_uid == getuid(), info.st_mode & S_IFMT == S_IFSOCK else { return false }
      let probe = socket(AF_UNIX, SOCK_STREAM, 0)
      guard probe >= 0 else { return false }
      defer { close(probe) }
      guard fcntl(probe, F_SETFL, O_NONBLOCK) == 0,
        withUnixAddress(path, { connect(probe, $0, $1) }) < 0, errno == ECONNREFUSED
      else { return false }
      let old = info.st_ino
      guard lstat(path, &info) == 0, info.st_ino == old, unlink(path) == 0 else { return false }
    }
    let fd = socket(AF_UNIX, SOCK_STREAM, 0)
    guard fd >= 0 else { return false }
    guard fcntl(fd, F_SETFL, O_NONBLOCK) == 0, fcntl(fd, F_SETFD, FD_CLOEXEC) == 0,
      withUnixAddress(path, { Darwin.bind(fd, $0, $1) }) == 0
    else {
      close(fd)
      return false
    }
    guard chmod(path, 0o600) == 0, lstat(path, &info) == 0, listen(fd, 4) == 0 else {
      close(fd)
      unlink(path)
      return false
    }
    inode = info.st_ino
    let listener = DispatchSource.makeReadSource(fileDescriptor: fd, queue: .main)
    listener.setCancelHandler { close(fd) }
    listener.setEventHandler { [weak self] in
      guard let self, self.source?.handle == UInt(fd) else { return }
      self.reply(fd)
    }
    source = listener
    listener.resume()
    return true
  }
  private func reply(_ fd: Int32) {
    let peer = accept(fd, nil, nil)
    guard peer >= 0 else { return }
    defer { close(peer) }
    var uid: uid_t = 0
    var gid: gid_t = 0
    var yes: Int32 = 1
    guard getpeereid(peer, &uid, &gid) == 0, uid == getuid(),
      setsockopt(peer, SOL_SOCKET, SO_NOSIGPIPE, &yes, socklen_t(MemoryLayout.size(ofValue: yes)))
        == 0
    else { return }
    let data = samples.line(at: ProcessInfo.processInfo.systemUptime)
    data.withUnsafeBytes { buf in
      var sent = 0
      while sent < buf.count {
        let n = send(peer, buf.baseAddress!.advanced(by: sent), buf.count - sent, MSG_DONTWAIT)
        guard n > 0 else { return }
        sent += n
      }
    }
  }
  func clearPositions() { samples = VoiceFixations() }
  func stop() {
    samples = VoiceFixations()
    guard let source else { return }
    self.source = nil
    source.cancel()
    var info = stat()
    if lstat(path, &info) == 0 && info.st_ino == inode && info.st_uid == getuid() { unlink(path) }
  }
  deinit { stop() }
}
