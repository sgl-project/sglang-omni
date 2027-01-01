import Foundation
import Testing
@testable import VoxtKit

/// Waits for done() however long a busy machine takes: there is no deadline to miss, and the suite's
/// time limit bounds a run where it never holds. The 1 ms pause only keeps the loop from spinning.
@MainActor
func eventually(_ done: () -> Bool) async {
    while !done() && !Task.isCancelled {
        try? await Task.sleep(for: .milliseconds(1))
    }
}

/// Waits up to seconds for done(), then requires it: a step that never comes fails the test instead of hanging it.
@MainActor
func require(within seconds: Double = 10, _ done: () -> Bool, sourceLocation: SourceLocation = #_sourceLocation) async throws {
    await waitUntil(seconds: seconds, done)
    try #require(done(), sourceLocation: sourceLocation)
}

/// This process's memory footprint in MB; nil when the
/// kernel does not say.
func memoryFootprintMB() -> Double? {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    return result == KERN_SUCCESS ? (Double(info.phys_footprint) / 104_857.6).rounded() / 10 : nil
}
