package main

import (
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// A meeting's video zone shows as one block: closed, its header only;
// open, its lines speak as the video (an ad as an ad), never as a speaker.
func TestMeetingVideoZoneRows(t *testing.T) {
	translator := i18n.NewTranslator("en")
	state := buildMeetingDetailViewState(translator, meetingDetailStateInput{
		Meeting: store.Meeting{ID: "m1", Status: store.MeetingDone, Mode: store.MeetingModeMeeting,
			Media: `{"zones":[{"start":10000,"end":60000}],"ads":[{"start":30000,"end":34000}]}`},
		Segments: []store.MeetingSegment{
			{Idx: 0, Source: store.SegmentSystem, Speaker: "s1", StartMS: 5_000, EndMS: 8_000, Text: "Shall we watch it?"},
			{Idx: 1, Source: store.SegmentSystem, Speaker: "s2", StartMS: 12_000, EndMS: 15_000, Text: "Children who skip school"},
			{Idx: 2, Source: store.SegmentSystem, Speaker: "s4", StartMS: 30_000, EndMS: 34_000, Text: "J.P. Morgan Chase Bank"},
			{Idx: 3, Source: store.SegmentMic, Speaker: "me", StartMS: 40_000, EndMS: 42_000, Text: "Pause it"},
			{Idx: 4, Source: store.SegmentSystem, Speaker: "s3", StartMS: 50_000, EndMS: 54_000, Text: "Medicine helps some"},
		},
	})
	if len(state.Zones) != 1 || state.Zones[0].Title != "Video 00:10–01:00" || state.Zones[0].Lines != 3 {
		t.Fatalf("zones %+v", state.Zones)
	}
	if s := state.Segments[1]; s.Zone != 1 || s.Speaker != "Video" || s.Ad {
		t.Errorf("video line %+v", s)
	}
	if s := state.Segments[2]; s.Zone != 1 || s.Speaker != "Ad" || !s.Ad {
		t.Errorf("ad line %+v", s)
	}
	if s := state.Segments[3]; s.Zone != 0 || !s.Me || s.Block != 1 {
		t.Errorf("the microphone is never the video's: %+v", s)
	}
	closed := meetingTranscriptRows(state, nil)
	want := []meetingTranscriptRow{{seg: 0}, {zone: 1, seg: -1}, {seg: 3}}
	if !equalRows(closed, want) {
		t.Errorf("closed rows %+v, want %+v", closed, want)
	}
	open := meetingTranscriptRows(state, map[string]bool{meetingZoneKey("m1", 10000): true})
	want = []meetingTranscriptRow{{seg: 0}, {zone: 1, seg: -1}, {seg: 1}, {seg: 2}, {seg: 3}, {seg: 4}}
	if !equalRows(open, want) {
		t.Errorf("open rows %+v, want %+v", open, want)
	}
}

func equalRows(a, b []meetingTranscriptRow) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func TestMeetingVideoCandidateKeepsSpeaker(t *testing.T) {
	state := buildMeetingDetailViewState(i18n.NewTranslator("en"), meetingDetailStateInput{
		Meeting:  store.Meeting{ID: "m1", Status: store.MeetingDone, Media: `{"candidates":[{"start":10000,"end":60000}]}`},
		Segments: []store.MeetingSegment{{Idx: 0, Source: store.SegmentSystem, Speaker: "s2", StartMS: 12000, EndMS: 15000, Text: "Send the report"}},
	})
	if len(state.Zones) != 1 || state.Zones[0].Confirmed || state.Segments[0].Zone != 0 || state.Segments[0].Speaker == "Video" {
		t.Fatalf("candidate applied automatically: %+v", state)
	}
	rows := meetingTranscriptRows(state, nil)
	if len(rows) != 2 || rows[1].seg != 0 {
		t.Fatalf("candidate hid the participant: %+v", rows)
	}
}

func TestMeetingVideoCandidateControls(t *testing.T) {
	for _, tc := range []struct{ label, action string }{{"Mark as video", "confirmMeetingZone detail-1 10000"}, {"Not a video", "dismissMeetingZone detail-1 10000"}} {
		t.Run(tc.label, func(t *testing.T) {
			host, err := loadMeetingDemoHost("testdata/meeting")
			if err != nil {
				t.Fatal(err)
			}
			selectMeetingDemoFixture(t, host, "en/detail-video-candidate")
			tester := newMeetingDemoTester(t, host)
			tester.SetSize(windowWidth, 2400)
			frames(tester)
			if err := tester.ClickControl(tc.label); err != nil {
				t.Fatal(err)
			}
			frames(tester)
			if !slices.Equal(host.calls, []string{tc.action}) {
				t.Fatalf("calls %v, want %s", host.calls, tc.action)
			}
		})
	}
}
