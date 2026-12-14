package main

import (
	"math"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

func TestMeetingSpeakerIdentitySurvivesNaming(t *testing.T) {
	snapshot := meeting.Snapshot{State: meeting.StateRecording, Mode: meeting.ModeMeeting, Segments: []meeting.Segment{
		{ID: "1", Source: meeting.SourceSystem, Speaker: "s1", Text: "First speaker.", End: time.Second},
		{ID: "2", Source: meeting.SourceSystem, Speaker: "s2", Text: "Second speaker.", Start: time.Second, End: 2 * time.Second},
	}}
	translator := i18n.NewTranslator("en")
	before := meetingOverlayTranscriptRows(translator, snapshot)
	snapshot.Speakers = map[string]string{"s1": "Alice", "s2": "Bob"}
	after := meetingOverlayTranscriptRows(translator, snapshot)
	for i := range before {
		if before[i].SpeakerID != after[i].SpeakerID || before[i].Key != after[i].Key {
			t.Fatalf("naming replaced identity: %+v %+v", before, after)
		}
		if before[i].Who == after[i].Who {
			t.Fatal("name was not updated")
		}
	}
	if after[0].Who != "Alice" || after[1].Who != "Bob" {
		t.Fatalf("names: %+v", after)
	}
	if speakerColor(after[0].SpeakerID, true) == speakerColor(after[1].SpeakerID, true) {
		t.Fatal("two speakers share a color")
	}
}

func TestLiveSpeakerDoesNotCrossPhraseBoundary(t *testing.T) {
	translator := i18n.NewTranslator("en")
	s := meeting.Snapshot{
		State: meeting.StateRecording, Mode: meeting.ModeMeeting,
		Live:         map[meeting.Source]string{meeting.SourceSystem: "New reply"},
		LiveSpeakers: map[meeting.Source]string{meeting.SourceSystem: "s1"},
		Speakers:     map[string]string{"s1": "First"},
		Segments:     []meeting.Segment{{ID: "a", Source: meeting.SourceSystem, End: time.Second, Text: "Previous."}},
		SpeakerAt:    time.Second, Elapsed: 1500 * time.Millisecond,
		LiveSystemEnd: 1500 * time.Millisecond,
	}
	check := func(want string) {
		t.Helper()
		rows := meetingOverlayTranscriptRows(translator, s)
		if got := rows[len(rows)-1]; !got.Live || got.Who != want {
			t.Fatalf("live row: %+v, want %q", got, want)
		}
	}
	check("Others")
	s.SpeakerAt = s.Elapsed
	s.LiveSpeakers[meeting.SourceSystem] = "~2"
	check("Speaker 2")
	s.SpeakerAt += time.Millisecond
	check("Others") // the classifier has already heard the next reply
	s.LiveSystemEnd = s.SpeakerAt
	check("Speaker 2")
	s.LiveSystemStart = s.SpeakerAt
	s.LiveSystemEnd += time.Second
	check("Others") // silence advanced the phrase without a committed line
	s.SpeakerAt += time.Millisecond
	s.Elapsed = s.SpeakerAt + 3*time.Second
	check("Speaker 2")
	s.Elapsed += time.Nanosecond
	check("Others")
}

func TestMeetingSpeakerColorsReadable(t *testing.T) {
	for _, dark := range []bool{false, true} {
		seen := map[ui.Color]bool{}
		surface := defaultLightTokens.Bg
		if dark {
			surface = defaultDarkTokens.Bg
		}
		for _, id := range []string{"me", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13"} {
			color := speakerColor(id, dark)
			if seen[color] {
				t.Fatalf("duplicate color: %s, dark=%t", id, dark)
			}
			seen[color] = true
			if ratio := contrastRatio(color, surface); ratio < 4.5 {
				t.Fatalf("%s dark=%t contrast %.2f", id, dark, ratio)
			}
			if dark && contrastRatio(color, ui.RGB(22, 22, 26)) < 4.5 {
				t.Fatalf("%s: unreadable overlay label", id)
			}
		}
	}
}

// The local microphone and the eight remote voices the model tells apart
// must not look alike, even when no two are the same color.
func TestMeetingSpeakerColorsDistinct(t *testing.T) {
	ids := []string{"me", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"}
	for _, dark := range []bool{false, true} {
		for i := range ids {
			for j := i + 1; j < len(ids); j++ {
				if d := oklabDistance(speakerColor(ids[i], dark), speakerColor(ids[j], dark)); d < 8 {
					t.Errorf("dark=%t: %s and %s look alike (OKLab ΔE %.1f)", dark, ids[i], ids[j], d)
				}
			}
		}
	}
}

func oklabDistance(a, b ui.Color) float64 {
	la, aa, ba := oklab(a)
	lb, ab, bb := oklab(b)
	return 100 * math.Sqrt((la-lb)*(la-lb)+(aa-ab)*(aa-ab)+(ba-bb)*(ba-bb))
}

func oklab(c ui.Color) (float64, float64, float64) {
	lin := func(v uint8) float64 {
		x := float64(v) / 255
		if x <= 0.04045 {
			return x / 12.92
		}
		return math.Pow((x+0.055)/1.055, 2.4)
	}
	r, g, b := lin(c.R), lin(c.G), lin(c.B)
	l := math.Cbrt(0.4122214708*r + 0.5363325363*g + 0.0514459929*b)
	m := math.Cbrt(0.2119034982*r + 0.6806995451*g + 0.1073969566*b)
	s := math.Cbrt(0.0883024619*r + 0.2817188376*g + 0.6299787005*b)
	return 0.2104542553*l + 0.7936177850*m - 0.0040720468*s,
		1.9779984951*l - 2.4285922050*m + 0.4505937099*s,
		0.0259040371*l + 0.7827717662*m - 0.8086757660*s
}
