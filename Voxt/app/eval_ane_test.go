package main

// TestEvalANE evaluates meetings on the Neural Engine (meeting_ane.go). It
// needs VOXTNEW_ANE_MODEL and voxtnew-ane beside the helper.
// Live: the two long clips play at once, one per track, in real time through
// meeting.Live. It scores the pieces' text, each piece's delay after its
// audio, and the Neural Engine's duty per stream.
// File: the final pass's file mode runs on every clip.
// Quick mode runs only the file mode, on one clip of each kind.
// The report is ane.md.

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr/ane"
	"github.com/sgl-project/sglang-omni/Voxt/internal/eval"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

// aneTrack is one track of the meeting run.
type aneTrack struct {
	clip   eval.Clip
	pieces []string
	lags   []time.Duration // each piece's arrival after the end of its audio
	finish time.Duration   // Finish to the last piece
	duty   string
}

func TestEvalANE(t *testing.T) {
	e := evalSetup(t)
	dir := os.Getenv(aneModelEnv)
	if dir == "" {
		t.Skip("set " + aneModelEnv + " to the Core ML models")
	}
	bin := filepath.Join(filepath.Dir(helper.Find("resources")), ane.BinName)
	var mu sync.Mutex
	var logs []string
	eng := &ane.Engine{Bin: bin, Dir: dir, Log: func(s string) { mu.Lock(); logs = append(logs, s); mu.Unlock() }}
	defer eng.Close()
	start := time.Now()
	if err := eng.Start(context.Background()); err != nil {
		t.Fatalf("%s: %v", bin, err)
	}
	var md strings.Builder
	fmt.Fprintf(&md, "# Meetings on the Neural Engine\n\n%s, models loaded in %v.\n\n", dir, time.Since(start).Round(time.Millisecond))

	if !e.quick {
		var tracks []*aneTrack
		for _, c := range e.set.All() {
			if c.Set == "long" {
				tracks = append(tracks, &aneTrack{clip: c})
			}
		}
		var wg sync.WaitGroup
		for i, tr := range tracks {
			wg.Go(func() { aneMeetingTrack(t, eng, []meeting.Source{meeting.SourceMic, meeting.SourceSystem}[i%2], tr) })
		}
		wg.Wait()
		duty := regexp.MustCompile(`^stream (\d+): .*duty=([\d.]+%)`)
		for _, l := range logs {
			if m := duty.FindStringSubmatch(l); m != nil {
				for i, tr := range tracks {
					if m[1] == fmt.Sprint(i+1) && tr.duty == "" {
						tr.duty = m[2]
					}
				}
			}
		}
		md.WriteString("## A meeting: two tracks at once, in real time\n\n| track | audio | error rate | pieces | piece after its audio, median / max | Finish to the last piece | duty |\n|---|---|---|---|---|---|---|\n")
		for _, tr := range tracks {
			s := eval.Compare(tr.clip.Text, strings.Join(tr.pieces, " "))
			slices.Sort(tr.lags)
			med, most := time.Duration(0), time.Duration(0)
			if n := len(tr.lags); n > 0 {
				med, most = tr.lags[n/2], tr.lags[n-1]
			}
			fmt.Fprintf(&md, "| %s | %v | %.1f%% | %d | %v / %v | %v | %s |\n", tr.clip.ID, tr.clip.Duration().Round(time.Second), 100*s.Rate(), len(tr.pieces),
				med.Round(10*time.Millisecond), most.Round(10*time.Millisecond), tr.finish.Round(10*time.Millisecond), tr.duty)
			t.Logf("%s: %s", tr.clip.ID, strings.Join(tr.pieces, " | "))
		}
		md.WriteString("\n")
	}

	md.WriteString("## The final pass's file mode\n\n| set | clips | error rate | time per clip, median |\n|---|---|---|---|\n")
	type set struct {
		score eval.Score
		times []time.Duration
	}
	sets := map[string]*set{}
	var order []string
	for _, c := range e.clips() {
		t0 := time.Now()
		res, err := eng.Transcribe(context.Background(), asr.FileRequest{Audio: c.PCM, Format: "pcm", Lang: c.Lang})
		if err != nil {
			t.Fatalf("%s: %v", c.ID, err)
		}
		s := sets[c.Set]
		if s == nil {
			s = &set{}
			sets[c.Set] = s
			order = append(order, c.Set)
		}
		s.score = s.score.Add(eval.Compare(c.Text, res.Text))
		s.times = append(s.times, time.Since(t0))
		t.Logf("%s: %s", c.ID, res.Text)
	}
	var all eval.Score
	for _, name := range order {
		s := sets[name]
		all = all.Add(s.score)
		slices.Sort(s.times)
		fmt.Fprintf(&md, "| %s | %d | %.1f%% | %v |\n", name, len(s.times), 100*s.score.Rate(), s.times[len(s.times)/2].Round(time.Millisecond))
	}
	fmt.Fprintf(&md, "| all | | %.1f%% | |\n", 100*all.Rate())
	e.report(t, "ane.md", md.String())
}

// aneMeetingTrack sends tr's clip through a meeting track's Live in real
// time, 100 ms at a time, and keeps its pieces.
func aneMeetingTrack(t *testing.T, eng *ane.Engine, src meeting.Source, tr *aneTrack) {
	ctx := context.Background()
	began := time.Now()
	var mu sync.Mutex
	var finished time.Time
	live := &meeting.Live{Streamer: eng, Req: asr.StreamRequest{Lang: tr.clip.Lang}, Source: src, OnPiece: func(seg meeting.Segment) {
		mu.Lock()
		defer mu.Unlock()
		if seg.Text == "" {
			return
		}
		tr.pieces = append(tr.pieces, seg.Text)
		if lag := time.Since(began) - seg.End; finished.IsZero() {
			tr.lags = append(tr.lags, lag)
		}
	}}
	if err := live.Open(ctx); err != nil {
		t.Errorf("%s: %v", tr.clip.ID, err)
		return
	}
	const step = 3200 // 100 ms
	tick := time.NewTicker(100 * time.Millisecond)
	defer tick.Stop()
	for at := 0; at < len(tr.clip.PCM); at += step {
		<-tick.C
		if err := live.Push(ctx, tr.clip.PCM[at:min(at+step, len(tr.clip.PCM))]); err != nil {
			t.Errorf("%s: %v", tr.clip.ID, err)
			return
		}
	}
	mu.Lock()
	finished = time.Now()
	mu.Unlock()
	if err := live.Finish(ctx); err != nil {
		t.Errorf("%s: %v", tr.clip.ID, err)
	}
	tr.finish = time.Since(finished)
}
