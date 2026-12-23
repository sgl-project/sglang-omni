package main

import (
	"context"
	"testing"

	"github.com/hehehai/actnowkit/conformance"
	kitmodels "github.com/hehehai/actnowkit/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
)

func TestMeetingLiveSpeakersIndependentOfFinalLabels(t *testing.T) {
	a, _, _ := newTestApp(t)
	seedModels(t, a, models.SpeakerDiarization)
	a.setMeetingSpeakers(true)
	if a.liveMeetingSpeakers(meeting.ModeMeeting) {
		t.Fatal("an existing MOSS preference enabled the live classifier")
	}
	a.setMeetingLiveSpeakers(true)
	if !a.prefs.Features.Meeting.Speakers || !a.liveMeetingSpeakers(meeting.ModeMeeting) {
		t.Fatal("turning on live labels changed the final pass")
	}
	a.setMeetingSpeakers(false)
	if !a.liveMeetingSpeakers(meeting.ModeMeeting) {
		t.Fatal("turning off the final pass disabled live labels")
	}
}

func TestMeetingSpeakerDownloadIntent(t *testing.T) {
	for _, action := range []string{"enable", "download only", "failure", "disable", "reuse", "disable reuse"} {
		t.Run(action, func(t *testing.T) {
			fx := conformance.New(t)
			repo := conformance.TestRepo("example/speaker", "4444444444444444444444444444444444444444", 1024)
			reuse := action == "reuse" || action == "disable reuse"
			if reuse {
				fx.Install(repo)
				if err := fx.Peer(conformance.PeerSmith).Claim(context.Background(), kitmodels.Claim{Repo: repo.Ref.Repo, Revision: repo.Ref.Revision}); err != nil {
					t.Fatal(err)
				}
			}
			hub := conformance.NewFakeHub(repo)
			defer hub.Close()
			a, _, _ := newTestApp(t)
			drain := queuePosts(a)
			a.models.Close()
			mod, _ := models.Lookup(models.SpeakerDiarization)
			mod.Repo, mod.Revision, mod.Files = repo.Ref.Repo, repo.Ref.Revision, nil
			if action == "failure" {
				mod.Repo = "example/missing"
			}
			a.models = models.Open(models.Options{
				Store: fx.Peer(conformance.AppUnderTest), Catalog: []models.Model{mod},
				Network: models.Network{Endpoints: []string{hub.URL}}, ReserveBytes: -1,
				OnChange: func() { a.post(a.modelsChanged) },
			})
			if s := a.models.Status(mod.ID); reuse && (!s.OnDisk || s.Installed) {
				t.Fatalf("expected a shared model not yet claimed by Voxt: %+v", s)
			}
			if action == "download only" {
				a.downloadModel(mod.ID)
			} else {
				a.setMeetingLiveSpeakers(true)
			}
			if action == "disable" || action == "disable reuse" {
				a.setMeetingLiveSpeakers(false)
			}
			waitFor(t, drain, func() bool { return !a.models.Status(mod.ID).Downloading })
			drain()
			status := a.models.Status(mod.ID)
			if status.Installed != (action != "failure") || (status.Err != nil) != (action == "failure") {
				t.Fatalf("unexpected download: %+v", status)
			}
			if reuse && (hub.Served() != 0 || !status.Mine) {
				t.Fatalf("expected a local claim without download: %+v, served %d", status, hub.Served())
			}
			if got := a.prefs.Features.Meeting.LiveSpeakers; got != (action == "enable" || action == "reuse") {
				t.Fatalf("%s: speaker labels enabled = %v", action, got)
			}
		})
	}
}
