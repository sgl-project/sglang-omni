package proto

// ---- hotkey.pause / hotkey.record / hotkey.cancelRecord ----

// HotkeyPauseParams stops the bindings from firing, or lets them again once
// every key is up. Sequence orders the requests: an older one changes nothing.
type HotkeyPauseParams struct {
	Paused   bool `json:"paused"`
	Sequence int  `json:"sequence"`
}

// HotkeyRecordParams starts a one-shot chord capture in the helper event tap.
type HotkeyRecordParams struct {
	TimeoutSeconds float64 `json:"timeoutSeconds,omitempty"` // default 15
}

// HotkeyRecordResult is the grammar string the app parses with hotkey.Parse.
type HotkeyRecordResult struct {
	Keys string `json:"keys"`
}
