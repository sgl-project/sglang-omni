package main

import (
	"context"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meetdetect"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
)

// nativeMeetingApp is the native meeting app a meeting is held in, for its
// video zones: key's when the detected meeting's app is one, else the one
// native meeting app recording now, if exactly one is. A browser meeting,
// or two meeting apps at once, is "": no zones.
func (a *app) nativeMeetingApp(key string) string {
	if key != "" {
		return meetdetect.NativeApp(key)
	}
	found := ""
	for _, u := range a.micUsers {
		if app := meetdetect.NativeApp(u.BundleID); app != "" && app != found {
			if found != "" {
				return ""
			}
			found = app
		}
	}
	return found
}

// meetingOthers measures every app's sound but the meeting app's
// (capture.others), or nil with a helper without it.
func (a *app) meetingOthers(app string) session.Audio {
	if app == "" || a.host == nil || a.host.sup == nil || !a.host.sup.Status().Has(proto.MethodCaptureOthers) {
		return nil
	}
	return session.HelperAudio{H: a.host.sup, Method: proto.MethodCaptureOthers, Exclude: []string{app}}
}

// dismissMeetingZone takes back a video zone ("Not a video"), then shows
// the meeting again with its new summary.
func (a *app) dismissMeetingZone(id string, startMS int64) {
	if a.meetMgr == nil {
		return
	}
	a.async(func() {
		err := a.meetMgr.DismissZone(context.Background(), id, startMS)
		a.post(func() {
			if err != nil {
				a.logs.Append(core.LogEntry{Time: time.Now(), Source: meetingLogSource, Level: core.SeverityWarning, Message: "video zone: " + err.Error()})
			}
			a.openMeetingDetail(id)
			a.loadMeetings()
		})
	})
}

func (a *app) confirmMeetingZone(id string, startMS int64) {
	if a.meetMgr == nil {
		return
	}
	a.async(func() {
		err := a.meetMgr.ConfirmZone(context.Background(), id, startMS)
		a.post(func() {
			if err != nil {
				a.logs.Append(core.LogEntry{Time: time.Now(), Source: meetingLogSource, Level: core.SeverityWarning, Message: "confirm video: " + err.Error()})
			}
			a.openMeetingDetail(id)
			a.loadMeetings()
		})
	})
}
