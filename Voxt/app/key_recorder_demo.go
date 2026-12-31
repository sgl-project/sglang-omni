package main

// The key button's demo actions (key_recorder.go), for the fixture demo.

func (host *meetingDemoHost) restoreScaleKeys()    { host.record("restoreScaleKeys") }
func (host *meetingDemoHost) recordKeys(id string) { host.record("recordKeys %s", id) }
func (host *meetingDemoHost) stopKeys()            { host.record("stopKeys") }
func (host *meetingDemoHost) keysShown()           {}
func (host *meetingDemoHost) pressKeys(keys string, known bool) {
	host.record("pressKeys %q %t", keys, known)
}
func (host *meetingDemoHost) setShortcutTrigger(id string, trigger int) {
	host.record("setShortcutTrigger %s %d", id, trigger)
}
func (host *meetingDemoHost) removeShortcut(id string) { host.record("removeShortcut %s", id) }
