package sglive

import (
	"bytes"
	"io"
	"testing"
)

func TestMeetingCommandWire(t *testing.T) {
	var pipe bytes.Buffer
	run := Run{input: struct {
		io.Writer
		io.Closer
	}{Writer: &pipe}}
	run.MeetingCommand("打开字幕")
	if got := pipe.String(); got != "{\"meeting_command\":\"打开字幕\"}\n" {
		t.Fatalf("unexpected control line %q", got)
	}
}
