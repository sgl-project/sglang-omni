/// Which models to hold before each stage of a dictation, decided from the process's free memory alone, so the same
/// rule runs in the app and in a replay. Sizes are measured peak footprints in MB; a stage that cannot fit even after
/// freeing everything else is skipped (cleanup: the user gets the transcript).
struct Residency {
    struct Sizes { var asr: Double; var clean: Double; var slot: Double; var margin: Double }
    enum Stage { case asr, clean }
    struct Held: Equatable { var asr = false, clean = false, slot2 = false }
    struct Step: Equatable { var load: [String] = [], free: [String] = [], skip = false }

    static func next(_ stage: Stage, held h: Held, freeMB: Double, _ z: Sizes) -> (Held, Step) {
        var h = h, st = Step(), free = freeMB
        func drop(_ name: String, _ mb: Double, _ on: WritableKeyPath<Held, Bool>) { if h[keyPath: on] { h[keyPath: on] = false; free += mb; st.free.append(name) } }
        let (need, have): (Double, WritableKeyPath<Held, Bool>) = stage == .asr ? (z.asr, \.asr) : (z.clean, \.clean)
        let order: [(String, Double, WritableKeyPath<Held, Bool>)] = [("slot2", z.slot, \.slot2), stage == .asr ? ("clean", z.clean, \.clean) : ("asr", z.asr, \.asr)]
        let want = h[keyPath: have] ? 0 : need
        if free + order.reduce(0, { $0 + (h[keyPath: $1.2] ? $1.1 : 0) }) < want + z.margin {  // this stage cannot run
            for (name, mb, k) in order where free < z.margin { drop(name, mb, k) }  // still shed what pushes us under the margin
            if free < z.margin { drop(stage == .asr ? "asr" : "clean", need, have) }
            st.skip = true
            return (h, st)
        }
        for (name, mb, k) in order where free < want + z.margin { drop(name, mb, k) }
        if want > 0 { h[keyPath: have] = true; free -= need; st.load.append(stage == .asr ? "asr" : "clean") }
        if stage == .clean && !h.slot2 && free >= z.slot + z.margin { h.slot2 = true; st.load.append("slot2") }
        if h.slot2 && free < z.margin { drop("slot2", z.slot, \.slot2) }
        return (h, st)
    }
}
