package main

// Import a recording file as a meeting (the Meetings page's Import
// recording…). The file is decoded by transcribe's decoder into the
// meeting's one track; the meeting manager then owns the speaker pass,
// correction and summary exactly as it does after recording.

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/meeting"
)

// meetingImportTimeout leaves a stalled import ready for Continue processing
// instead of keeping the Meetings page busy indefinitely.
const meetingImportTimeout = 30 * time.Minute

// meetingImport is the import currently running from the Meetings page.
type meetingImport struct {
	name     string
	progress float64
	cancel   context.CancelFunc
}

// Test seams: the file dialog and the shared decoder (afconvert on macOS).
var (
	chooseRecordingFile = func(a *app, then func(string)) {
		go func() {
			files, err := mygo.Dialog.Open(mygo.OpenDialogOptions{
				Parent: a.win, Title: i18n.T("Import recording"),
				Filters: []mygo.FileFilter{{Name: i18n.T("Audio or video"), Extensions: []string{"m4a", "mp3", "wav", "aiff", "caf", "mp4", "mov"}}},
			})
			if err != nil || len(files) == 0 {
				return
			}
			a.post(func() { then(files[0]) })
		}()
	}
	decodeRecording = decodeAudioToWAV
)

// meetingImport picks a recording. The live speaker setting is irrelevant:
// an import is explicitly for a meeting with speaker labels.
func (a *app) meetingImport() {
	if a.meetMgr == nil || a.mvUI.importing != nil || a.meetingActive() {
		return
	}
	if !a.meetingDiarizerAvailable() {
		if a.meetingMTDInstalled() {
			a.mvUI.importNoLanguage = true
		} else {
			a.mvUI.importNoMTD = true
		}
		return
	}
	if !a.prefs.Privacy.KeepHistory {
		a.mvUI.importNoHistory = true
		return
	}
	chooseRecordingFile(a, a.importRecording)
}

func (a *app) importRecording(path string) {
	n := &a.mvUI
	if n.importing != nil || a.meetingActive() {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), meetingImportTimeout)
	imp := &meetingImport{name: filepath.Base(path), cancel: cancel}
	n.importing = imp
	a.async(func() {
		id, err := a.runImport(ctx, imp, path)
		a.post(func() {
			cancel()
			n.importing = nil
			switch {
			case err == nil:
				a.openMeetingDetail(id)
			case errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) && id != "":
				// The meeting stays interrupted; Continue processing finishes it.
			case errors.Is(err, meeting.ErrNoDiarizer):
				if a.meetingMTDInstalled() && !a.meetingDiarizerAvailable() {
					n.importNoLanguage = true
				} else {
					n.importNoMTD = true
				}
			case errors.Is(err, meeting.ErrNoHistory):
				n.importNoHistory = true
			default:
				a.meetingFailed("import", i18n.T("Could not import the recording: %v", err), err)
			}
			a.loadMeetings()
		})
	})
}

func (a *app) runImport(ctx context.Context, imp *meetingImport, path string) (string, error) {
	if !a.meetingDiarizerAvailable() {
		return "", meeting.ErrNoDiarizer
	}
	req := meeting.ImportRequest{
		Name:      strings.TrimSuffix(filepath.Base(path), filepath.Ext(path)),
		CreatedAt: time.Now(),
		Decode: func(ctx context.Context, wavPath string) error {
			return decodeRecording(ctx, path, wavPath)
		},
	}
	if st, err := os.Stat(path); err == nil {
		req.CreatedAt = st.ModTime()
	}
	return a.meetMgr.Import(ctx, req, func(p float64) {
		a.post(func() {
			if a.mvUI.importing == imp {
				imp.progress = p
			}
		})
	})
}
