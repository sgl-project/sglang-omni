//go:build linux

package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

type outputManager struct {
	srv      *server
	mu       sync.Mutex
	watching bool
	stopCh   chan struct{}
	claims   map[string]proto.OutputDevice
	journal  string
}

type muteJournalFile struct {
	PID     int                  `json:"pid"`
	Devices []proto.OutputDevice `json:"devices"`
}

func newOutputManager(srv *server) *outputManager {
	return &outputManager{
		srv:    srv,
		claims: map[string]proto.OutputDevice{},
	}
}

func (s *server) handleOutputWatch(m proto.Message) {
	var p proto.OutputWatchParams
	if err := m.DecodeParams(&p); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "bad output.watch params: %v", err))
		return
	}
	s.reply(m.ID, s.output.watch(p.On))
}

func (s *server) handleOutputMute(m proto.Message) {
	var p proto.OutputMuteParams
	if err := m.DecodeParams(&p); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "bad output.mute params: %v", err))
		return
	}
	res, perr := s.output.mute(p)
	if perr != nil {
		s.replyErr(m.ID, perr)
		return
	}
	s.reply(m.ID, res)
}

func (s *server) handleOutputRelease(m proto.Message) {
	var p proto.OutputReleaseParams
	if err := m.DecodeParams(&p); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "bad output.release params: %v", err))
		return
	}
	s.reply(m.ID, proto.OutputReleaseResult{Unmuted: s.output.release(p.Device.UID, p.Unmute)})
}

func (s *server) handleOutputRecover(m proto.Message) {
	var p proto.OutputRecoverParams
	if err := m.DecodeParams(&p); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "bad output.recover params: %v", err))
		return
	}
	s.reply(m.ID, proto.OutputRecoverResult{Restored: s.output.recover(p.Journal)})
}

func (o *outputManager) currentState() proto.OutputState {
	sink := defaultPulseSink()
	if sink == "" {
		return proto.OutputState{}
	}
	muted, ok := getSinkMute(sink)
	st := proto.OutputState{
		Device:   &proto.OutputDevice{ID: 1, UID: sink, Name: sink},
		Settable: ok,
	}
	if ok {
		st.Muted = &muted
	}
	return st
}

func (o *outputManager) watch(on bool) proto.OutputState {
	o.mu.Lock()
	if !on && o.watching {
		close(o.stopCh)
		o.watching = false
	} else if on && !o.watching {
		o.watching = true
		o.stopCh = make(chan struct{})
		ch := o.stopCh
		go o.pollLoop(ch)
	}
	o.mu.Unlock()
	return o.currentState()
}

func (o *outputManager) pollLoop(stop chan struct{}) {
	last := o.currentState()
	t := time.NewTicker(1 * time.Second)
	defer t.Stop()
	for {
		select {
		case <-stop:
			return
		case <-t.C:
			cur := o.currentState()
			if outputStateChanged(last, cur) {
				last = cur
				o.srv.notify(proto.MethodOutputChanged, cur)
			}
		}
	}
}

func outputStateChanged(a, b proto.OutputState) bool {
	au, bu := "", ""
	if a.Device != nil {
		au = a.Device.UID
	}
	if b.Device != nil {
		bu = b.Device.UID
	}
	return au != bu || a.IsMuted() != b.IsMuted() || a.Settable != b.Settable
}

func (o *outputManager) mute(p proto.OutputMuteParams) (proto.OutputMuteResult, *proto.Error) {
	uid := p.Device.UID
	if uid == "" {
		uid = defaultPulseSink()
	}
	if uid == "" {
		return proto.OutputMuteResult{}, proto.Errorf(proto.CodeDeviceUnavailable, "no output device")
	}
	muted, ok := getSinkMute(uid)
	if !ok {
		return proto.OutputMuteResult{}, proto.Errorf(proto.CodeDeviceUnavailable, "sink %s unavailable", uid)
	}
	if muted {
		m := true
		return proto.OutputMuteResult{
			Took:  false,
			State: proto.OutputState{Device: &p.Device, Muted: &m, Settable: true},
		}, nil
	}
	o.mu.Lock()
	if p.Journal != "" {
		o.journal = p.Journal
	}
	o.claims[uid] = p.Device
	if err := o.writeJournalLocked(); err != nil {
		delete(o.claims, uid)
		o.mu.Unlock()
		return proto.OutputMuteResult{}, proto.Errorf(proto.CodeInternal, "write mute journal: %v", err)
	}
	o.mu.Unlock()

	if err := setSinkMute(uid, true); err != nil {
		o.mu.Lock()
		delete(o.claims, uid)
		_ = o.writeJournalLocked()
		o.mu.Unlock()
		return proto.OutputMuteResult{}, proto.Errorf(proto.CodeInternal, "mute failed: %v", err)
	}
	m := true
	return proto.OutputMuteResult{
		Took:  true,
		State: proto.OutputState{Device: &p.Device, Muted: &m, Settable: true},
	}, nil
}

func (o *outputManager) release(uid string, unmute bool) bool {
	o.mu.Lock()
	_, ok := o.claims[uid]
	if ok {
		delete(o.claims, uid)
		_ = o.writeJournalLocked()
	}
	o.mu.Unlock()
	if !ok || !unmute {
		return false
	}
	if muted, ok := getSinkMute(uid); ok && muted {
		return setSinkMute(uid, false) == nil
	}
	return false
}

func (o *outputManager) releaseAll() {
	o.mu.Lock()
	if o.watching {
		close(o.stopCh)
		o.watching = false
	}
	devs := make([]proto.OutputDevice, 0, len(o.claims))
	for _, d := range o.claims {
		devs = append(devs, d)
	}
	o.claims = map[string]proto.OutputDevice{}
	_ = o.writeJournalLocked()
	o.mu.Unlock()

	for _, d := range devs {
		if muted, ok := getSinkMute(d.UID); ok && muted {
			_ = setSinkMute(d.UID, false)
		}
	}
}

func (o *outputManager) recover(dir string) []proto.OutputDevice {
	if dir == "" {
		return nil
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var restored []proto.OutputDevice
	for _, e := range entries {
		name := e.Name()
		if !strings.HasSuffix(name, ".json") {
			continue
		}
		pidStr := strings.TrimSuffix(name, ".json")
		pid, err := strconv.Atoi(pidStr)
		if err != nil || pid <= 0 {
			continue
		}
		if processAlive(pid) {
			continue
		}
		full := filepath.Join(dir, name)
		raw, err := os.ReadFile(full)
		if err == nil {
			var jf muteJournalFile
			if json.Unmarshal(raw, &jf) == nil {
				for _, d := range jf.Devices {
					if muted, ok := getSinkMute(d.UID); ok && muted {
						if setSinkMute(d.UID, false) == nil {
							restored = append(restored, d)
						}
					}
				}
			}
		}
		_ = os.Remove(full)
	}
	return restored
}

func (o *outputManager) writeJournalLocked() error {
	if o.journal == "" {
		return nil
	}
	path := filepath.Join(o.journal, fmt.Sprintf("%d.json", os.Getpid()))
	if len(o.claims) == 0 {
		_ = os.Remove(path)
		return nil
	}
	if err := os.MkdirAll(o.journal, 0o755); err != nil {
		return err
	}
	devs := make([]proto.OutputDevice, 0, len(o.claims))
	for _, d := range o.claims {
		devs = append(devs, d)
	}
	raw, err := json.Marshal(muteJournalFile{PID: os.Getpid(), Devices: devs})
	if err != nil {
		return err
	}
	return os.WriteFile(path, raw, 0o600)
}

func (o *outputManager) playing() proto.OutputPlayingResult {
	// Check if another app is simultaneously using both audio input and output.
	outIn, err1 := exec.Command("pactl", "list", "short", "source-outputs").Output()
	outOut, err2 := exec.Command("pactl", "list", "short", "sink-inputs").Output()
	if err1 != nil || err2 != nil {
		return proto.OutputPlayingResult{}
	}
	return proto.OutputPlayingResult{
		Others: len(strings.TrimSpace(string(outIn))) > 0 && len(strings.TrimSpace(string(outOut))) > 0,
	}
}

func getSinkMute(sink string) (bool, bool) {
	out, err := exec.Command("pactl", "get-sink-mute", sink).Output()
	if err != nil {
		return false, false
	}
	s := strings.ToLower(string(out))
	if strings.Contains(s, "yes") {
		return true, true
	}
	if strings.Contains(s, "no") {
		return false, true
	}
	return false, false
}

func setSinkMute(sink string, mute bool) error {
	val := "0"
	if mute {
		val = "1"
	}
	return exec.Command("pactl", "set-sink-mute", sink, val).Run()
}

func processAlive(pid int) bool {
	return syscall.Kill(pid, 0) == nil
}
