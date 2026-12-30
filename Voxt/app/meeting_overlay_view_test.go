package main

import (
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

func (a *app) meetingOverlayView(c *ui.Context) {
	model := a.meetingOverlayModel()
	style := a.meetingOverlayStyle()
	animation := meetingOverlayAnimation{motion: a.overlayMotion(), phase: a.overlayPhase()}
	meetingOverlayView(c, a.meetOvView, model, a, &a.meetOvUI, animation, style)
}

func (a *app) meetingOverlayBenchmarkView(c *ui.Context) {
	model := a.meetOvModel
	style := a.meetingOverlayStyle()
	animation := meetingOverlayAnimation{motion: a.overlayMotion(), phase: a.overlayPhase()}
	meetingOverlayView(c, a.meetOvView, model, a, &a.meetOvUI, animation, style)
}

func meetingOverlayRows(snapshot meeting.Snapshot) []meetingOverlayTranscriptRow {
	return meetingOverlayTranscriptRows(i18n.NewTranslator(i18n.Locale()), snapshot)
}

func meetingOverlayProblemText(key string) string {
	return meetingOverlayStateProblemText(i18n.NewTranslator(i18n.Locale()), key)
}

func formatMeetingElapsed(duration time.Duration) string {
	return formatMeetingOverlayElapsed(duration)
}

func TestMeetingProblemMessageKeys(t *testing.T) {
	for _, tc := range []struct {
		key  string
		want string
	}{
		{meeting.ProblemKeyLiveBacklog, "Live captions are falling behind. The final transcript will catch up after you end the meeting."},
		{meeting.ProblemKeySpeakerStopped, "Live speaker labels are unavailable. Recording continues. Check the speaker model in Meeting settings before your next meeting."},
		{meeting.ProblemKeyDiskLow, "Disk space is running low. End the meeting soon or free space on this Mac."},
		{meeting.ProblemKeyHelperOld, "Recording system audio needs a newer Voxt helper. Update Voxt, or record the microphone only."},
		{"meeting.track.degraded.system", "One audio track stopped. Voxt switched to a simpler capture mode."},
	} {
		if got := meetingOverlayProblemText(tc.key); got != platformText(tc.want) {
			t.Errorf("key %q: got %q want %q", tc.key, got, tc.want)
		}
	}
}

// Rows: the speaker's name on the first of their lines only; a sentence
// the recogniser split is one row; the sentence still heard follows.
func TestMeetingOverlayRows(t *testing.T) {
	sec := func(n float64) time.Duration { return time.Duration(n * float64(time.Second)) }
	s := meeting.Snapshot{
		Segments: []meeting.Segment{
			{ID: "a", Source: meeting.SourceSystem, Start: sec(0), End: sec(1), Text: "Sounds"},
			{ID: "b", Source: meeting.SourceSystem, Start: sec(1.4), End: sec(4), Text: "good. I will test it."},
			{ID: "c", Source: meeting.SourceSystem, Start: sec(4.2), End: sec(6), Text: "Then ship."},
			{ID: "d", Source: meeting.SourceMic, Speaker: "me", Start: sec(7), End: sec(8), Text: "好的"},
			{ID: "e", Source: meeting.SourceMic, Speaker: "me", Start: sec(8.5), End: sec(9), Text: "我来跟进。"},
		},
		Live: map[meeting.Source]string{meeting.SourceMic: "还有"},
	}
	var got []string
	for _, r := range meetingOverlayRows(s) {
		who := ""
		if r.First {
			who = r.Who + ": "
		}
		got = append(got, who+r.Text)
	}
	want := []string{": Sounds good. I will test it.", "Then ship.", "You: 好的我来跟进。", "还有"}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("rows %q\nwant %q", got, want)
	}
}

// TestMeetingOverlayRowsOfOtherScripts: a finished sentence is a row of its
// own whatever its full stop; one that goes on takes the next with it.
func TestMeetingOverlayRowsOfOtherScripts(t *testing.T) {
	for _, c := range []struct{ first, second, want string }{
		{"हम कल मिलेंगे।", "ठीक है।", "हम कल मिलेंगे।|ठीक है।"},
		{"ہم کل ملیں گے۔", "ٹھیک ہے۔", "ہم کل ملیں گے۔|ٹھیک ہے۔"},
		{"هل أنت هنا؟", "نعم.", "هل أنت هنا؟|نعم."},
		{"قال: «هل أنت هنا؟»", "نعم.", "قال: «هل أنت هنا؟»|نعم."},
		{"မနက်ဖြန် တွေ့မယ်။", "ဟုတ်ကဲ့။", "မနက်ဖြန် တွေ့မယ်။|ဟုတ်ကဲ့။"},
		{"نعم،", "أنا هنا.", "نعم، أنا هنا."},
	} {
		rows := meetingOverlayRows(meeting.Snapshot{Segments: []meeting.Segment{
			{ID: "a", Source: meeting.SourceSystem, End: time.Second, Text: c.first},
			{ID: "b", Source: meeting.SourceSystem, Start: time.Second, End: 2 * time.Second, Text: c.second},
		}})
		var got []string
		for _, r := range rows {
			got = append(got, r.Text)
		}
		if strings.Join(got, "|") != c.want {
			t.Errorf("rows %q, want %q", got, c.want)
		}
	}
}

// TestMeetingOverlayLiveSpeaker: in a merged stream, the live line shows
// under its speaker label, like committed lines, not under "Others".
func TestMeetingOverlayLiveSpeaker(t *testing.T) {
	s := meeting.Snapshot{
		Segments:     []meeting.Segment{{ID: "a", Source: meeting.SourceSystem, Speaker: "s2", End: time.Second, Text: "Sounds good."}},
		Live:         map[meeting.Source]string{meeting.SourceSystem: "and then"},
		LiveSpeakers: map[meeting.Source]string{meeting.SourceSystem: "s2"},
	}
	if rows := meetingOverlayRows(s); rows[1].SpeakerID == rows[0].SpeakerID {
		t.Fatalf("rows %+v: the classifier's label shows without its timing", rows)
	}
	s.StreamSpeakers = true // a merged stream's label comes with its text
	rows := meetingOverlayRows(s)
	if len(rows) != 2 || rows[1].SpeakerID != rows[0].SpeakerID || rows[1].First {
		t.Fatalf("rows %+v, want the live line under the same speaker", rows)
	}
}

func TestFormatMeetingElapsed(t *testing.T) {
	for d, want := range map[time.Duration]string{7 * time.Second: "0:07", 754 * time.Second: "12:34", time.Hour + 62*time.Second: "1:01:02"} {
		if got := formatMeetingElapsed(d); got != want {
			t.Errorf("%v: %q, want %q", d, got, want)
		}
	}
}

// TestMeetingOverlayTranslation: with live translation on, each line has
// its translation under it (joined like the lines); off, none shows.
func TestMeetingOverlayTranslation(t *testing.T) {
	sec := func(n float64) time.Duration { return time.Duration(n * float64(time.Second)) }
	s := meeting.Snapshot{
		Translate: "zh-Hans",
		Segments: []meeting.Segment{
			{ID: "a", Source: meeting.SourceSystem, Start: sec(0), End: sec(1), Text: "Sounds", Translation: "听起来"},
			{ID: "b", Source: meeting.SourceSystem, Start: sec(1.4), End: sec(4), Text: "good.", Translation: "不错。"},
			{ID: "c", Source: meeting.SourceMic, Speaker: "me", Start: sec(5), End: sec(6), Text: "好的。"},
		},
	}
	var got []string
	for _, r := range meetingOverlayRows(s) {
		got = append(got, r.Text+" / "+r.Translation)
	}
	if want := []string{"Sounds good. / 听起来不错。", "好的。 / "}; strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("rows %q\nwant %q", got, want)
	}
	s.Translate = ""
	rows := meetingOverlayRows(s)
	for _, r := range rows {
		if r.Translation != "" {
			t.Fatalf("translation off, but %q shows %q", r.Text, r.Translation)
		}
	}
}
