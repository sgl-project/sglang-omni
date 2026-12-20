import Darwin
#if os(iOS)
import os
#endif

/// M3: this process's memory at one moment. `available`: what iOS still lets the app take before jetsam
/// (os_proc_available_memory; nil off iOS). `footprint`: phys_footprint, the number jetsam judges. `resident`: the
/// pages in RAM, which also counts clean mapped pages (model weights read from disk) that the footprint leaves out.
public struct MemoryUse: Equatable, Sendable {
    public var available: Int?
    public var footprint: Int
    public var resident: Int

    public static func now() -> MemoryUse {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        #if os(iOS)
        let available: Int? = Int(os_proc_available_memory())
        #else
        let available: Int? = nil
        #endif
        guard kr == KERN_SUCCESS else { return MemoryUse(available: available, footprint: -1, resident: -1) }
        return MemoryUse(available: available, footprint: Int(info.phys_footprint), resident: Int(info.resident_size))
    }

    /// Bytes, as the event line carries them.
    var fields: [String: Any] {
        var f: [String: Any] = ["footprint": footprint, "resident": resident]
        if let available { f["available"] = available }
        return f
    }
}
