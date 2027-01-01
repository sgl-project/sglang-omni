package icons

// The muted microphone has no Solar counterpart.
func line(name, path string) Icon {
	s := parse(`<path fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" d="` + path + `"/>`)
	return Icon{Name: "line-" + name, Linear: s, Bold: s}
}

var LineMicOff = line("microphone-off", "M9 6a3 3 0 0 1 6 0v5a3 3 0 0 1-6 0zM5 11a7 7 0 0 0 14 0M12 18v3M4 4l16 16")
