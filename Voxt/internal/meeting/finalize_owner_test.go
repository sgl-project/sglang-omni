package meeting

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestReprocessRejectsCurrentRecording(t *testing.T) {
	ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 2, nil, nil)
	mt.Status = store.MeetingRecording
	if err := repo.UpdateMeeting(ctx, mt); err != nil {
		t.Fatal(err)
	}
	m := NewManager(cfg)
	m.id, m.state = mt.ID, StateRecording
	if err := m.Reprocess(ctx, mt.ID); !errors.Is(err, ErrBusy) {
		t.Fatalf("reprocess while recording: %v", err)
	}
}

func TestContinueDuringFinalPass(t *testing.T) {
	for _, owner := range []string{"automatic", "continue"} {
		t.Run(owner, func(t *testing.T) {
			ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 5, []string{"original", "duplicate", "retry"}, nil)
			mt.Status = store.MeetingFinishing
			if err := repo.UpdateMeeting(ctx, mt); err != nil {
				t.Fatal(err)
			}
			other := store.Meeting{ID: "other", CreatedAt: mt.CreatedAt, Status: store.MeetingInterrupted, Mode: mt.Mode}
			if _, err := repo.CreateMeeting(ctx, other); err != nil {
				t.Fatal(err)
			}
			cfg.Privacy = func() settings.Privacy { return settings.Privacy{KeepHistory: true, KeepAudio: true} }
			cfg.Settings = func() settings.Meeting { return settings.Meeting{Speakers: true, NoAutoSummary: true} }
			cfg.VoiceModel = func() *VoiceModel { return &VoiceModel{consent: ctx} }
			var m *Manager
			calls := 0
			cfg.Diarizer = func(context.Context) (asr.Diarizer, error) {
				calls++
				// Continue arrives after the first pass read its rows but before it saves.
				if calls == 1 {
					if err := m.Reprocess(ctx, mt.ID); err != nil {
						t.Errorf("duplicate Continue: %v", err)
					}
					if err := m.Reprocess(ctx, other.ID); err != nil {
						t.Errorf("other meeting: %v", err)
					}
					if got, _, err := repo.Meeting(ctx, other.ID); err != nil || got.Status != store.MeetingDone {
						t.Errorf("other meeting blocked: %s, %v", got.Status, err)
					}
				}
				return &seqDiarizer{results: []asr.Result{{Segments: []asr.SpeakerSegment{
					{Speaker: "S01", End: 2 * time.Second, Text: "remote"},
				}}}}, nil
			}
			compress := make(chan struct{}, 1)
			cfg.Compress = func(context.Context, string, string) error {
				select {
				case compress <- struct{}{}:
				default:
				}
				return context.Canceled // keep the WAV for the retry
			}
			m = NewManager(cfg)
			m.resetIdle()
			if owner == "automatic" {
				m.id, m.seq, m.mode, m.state = mt.ID, mt.Seq, ModeMeeting, StateAsking
				m.snap = Snapshot{ID: mt.ID, State: StateAsking, Mistake: true, Started: mt.CreatedAt, Elapsed: 7 * time.Second}
				if err := m.Save(ctx, mt.ID); err != nil {
					t.Fatal(err)
				}
				select {
				case <-compress:
				case <-time.After(10 * time.Second):
					t.Fatal("final pass did not finish")
				}
			} else if err := m.Reprocess(ctx, mt.ID); err != nil {
				t.Errorf("first Continue: %v", err)
			}
			m.compressing.Wait()
			saved, rows, err := repo.Meeting(ctx, mt.ID)
			if err != nil || saved.Status != store.MeetingDone || m.Current().State != StateIdle ||
				calls != 1 || len(rows) != 2 || rows[0].Text != "original" || rows[1].Speaker != "s1" {
				t.Fatalf("calls=%d manager=%s store=%s rows=%+v err=%v", calls, m.Current().State, saved.Status, rows, err)
			}
			if err := m.Reprocess(ctx, mt.ID); err != nil || calls != 2 {
				t.Fatalf("later retry: calls=%d err=%v", calls, err)
			}
			m.compressing.Wait()
		})
	}
}

type canceledFinalSave struct{ store.Meetings }

func (r canceledFinalSave) UpdateMeeting(ctx context.Context, mt store.Meeting) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	return r.Meetings.UpdateMeeting(ctx, mt)
}

func TestCanceledFinalSaveAllowsRetry(t *testing.T) {
	ctx, cfg, repo, mt, _ := overlapFixture(t, 2, 2, []string{"retry"}, []string{"remote"})
	cfg.Store = canceledFinalSave{repo}
	m := NewManager(cfg)
	m.id, m.seq, m.mode, m.state = mt.ID, mt.Seq, ModeMeeting, StateAsking
	m.snap = Snapshot{ID: mt.ID, State: StateAsking, Mistake: true, Started: mt.CreatedAt}
	canceled, cancel := context.WithCancel(ctx)
	cancel()
	if err := m.Save(canceled, mt.ID); !errors.Is(err, context.Canceled) || m.Current().State != StateInterrupted {
		t.Fatalf("save: state=%s err=%v", m.Current().State, err)
	}
	if err := m.Reprocess(ctx, mt.ID); err != nil {
		t.Fatal(err)
	}
	m.compressing.Wait()
	saved, rows, err := repo.Meeting(ctx, mt.ID)
	if err != nil || saved.Status != store.MeetingDone || len(rows) != 2 || rows[0].Text != "retry" {
		t.Fatalf("retry: status=%s rows=%+v err=%v", saved.Status, rows, err)
	}
}
