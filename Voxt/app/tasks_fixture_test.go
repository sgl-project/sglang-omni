package main

import (
	"encoding/json"
	"time"
)

// lastEnded is the end endedNow gave last.
var lastEnded time.Time

// endedNow is now for a task that ends, after any ended before it: two
// answers in a row can read the same time from Windows' coarser clock.
func endedNow() time.Time {
	now := time.Now()
	if !now.After(lastEnded) {
		now = lastEnded.Add(time.Millisecond)
	}
	lastEnded = now
	return now
}

// toolInput is a tool call's JSON input of key and value pairs: a native
// path stays a path, its backslashes escaped.
func toolInput(pairs ...string) string {
	fields := map[string]string{}
	for i := 0; i+1 < len(pairs); i += 2 {
		fields[pairs[i]] = pairs[i+1]
	}
	data, _ := json.Marshal(fields)
	return string(data)
}
