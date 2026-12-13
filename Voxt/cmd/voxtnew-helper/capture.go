//go:build linux

package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

type captureJob struct {
	id        string
	system    bool
	ctx       context.Context
	stop      context.CancelFunc
	mu        sync.Mutex
	cancelled bool
	done      chan struct{}
}

func (j *captureJob) stopGraceful() {
	j.stop()
	<-j.done
}

func (j *captureJob) cancelJob() {
	j.mu.Lock()
	j.cancelled = true
	j.mu.Unlock()
	j.stop()
	<-j.done
}

func (j *captureJob) cancel() { j.cancelJob() }

func (j *captureJob) isCancelled() bool {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.cancelled
}

func (s *server) handleCaptureDevices(m proto.Message) {
	devs := listPipeWireSources()
	s.reply(m.ID, proto.DevicesResult{Devices: devs})
}

type pactlSourceJSON struct {
	Name        string            `json:"name"`
	Description string            `json:"description"`
	Properties  map[string]string `json:"properties"`
	SampleSpec  struct {
		Channels int `json:"channels"`
		Rate     int `json:"rate"`
	} `json:"sample_specification"`
}

func defaultPulseSource() string {
	out, err := exec.Command("pactl", "get-default-source").Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func defaultPulseSink() string {
	out, err := exec.Command("pactl", "get-default-sink").Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(out))
}

func listPipeWireSources() []proto.CaptureDevice {
	def := defaultPulseSource()
	var devs []proto.CaptureDevice
	if out, err := exec.Command("pactl", "-f", "json", "list", "sources").Output(); err == nil {
		var raw []pactlSourceJSON
		if json.Unmarshal(out, &raw) == nil {
			for _, src := range raw {
				if strings.HasSuffix(src.Name, ".monitor") {
					continue
				}
				ch := src.SampleSpec.Channels
				if ch <= 0 {
					ch = 1
				}
				sr := src.SampleSpec.Rate
				if sr <= 0 {
					sr = 48000
				}
				name := src.Description
				if name == "" {
					name = src.Name
				}
				devs = append(devs, proto.CaptureDevice{
					ID:         src.Name,
					Name:       name,
					Channels:   ch,
					SampleRate: sr,
					Default:    src.Name == def,
					Transport:  guessTransport(src.Name, src.Properties),
				})
			}
		}
	}
	if len(devs) == 0 {
		devs = append(devs, proto.CaptureDevice{
			ID:         "default",
			Name:       "Default Microphone",
			Channels:   1,
			SampleRate: 48000,
			Default:    true,
			Transport:  "builtin",
		})
	}
	return devs
}

func guessTransport(name string, props map[string]string) string {
	bus := strings.ToLower(props["device.bus"])
	low := strings.ToLower(name)
	switch {
	case strings.Contains(bus, "bluetooth") || strings.Contains(low, "bluez"):
		return "bluetooth"
	case strings.Contains(bus, "usb") || strings.Contains(low, "usb"):
		return "usb"
	case strings.Contains(low, "virtual") || strings.Contains(low, "null"):
		return "virtual"
	default:
		return "builtin"
	}
}

func (s *server) handleCaptureStart(m proto.Message) {
	var p proto.CaptureParams
	if err := m.DecodeParams(&p); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "bad capture.start params: %v", err))
		return
	}
	s.runCapture(m.ID, false, p.Devices, p.SampleRate, p.FrameMS, p.LevelHz, p.MaxSeconds)
}

func (s *server) handleCaptureSystem(m proto.Message) {
	var p proto.SystemParams
	if err := m.DecodeParams(&p); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "bad capture.system params: %v", err))
		return
	}
	sink := defaultPulseSink()
	if sink == "" {
		s.replyErr(m.ID, proto.Errorf(proto.CodeDeviceUnavailable, "no default audio output"))
		return
	}
	s.runCapture(m.ID, true, []string{sink + ".monitor"}, p.SampleRate, p.FrameMS, p.LevelHz, p.MaxSeconds)
}

func (s *server) handleCaptureStop(m proto.Message) {
	var p proto.CaptureStopParams
	if err := m.DecodeParams(&p); err != nil || p.Job == "" {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "capture.stop requires job"))
		return
	}
	s.mu.Lock()
	job := s.jobs[p.Job]
	s.mu.Unlock()
	if job == nil {
		s.reply(m.ID, proto.CaptureStopResult{Stopped: false})
		return
	}
	job.stopGraceful()
	s.reply(m.ID, proto.CaptureStopResult{Stopped: true})
}

func (s *server) handleJobCancel(m proto.Message) {
	var p proto.CancelParams
	if err := m.DecodeParams(&p); err != nil || p.Job == "" {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "job.cancel requires job"))
		return
	}
	s.mu.Lock()
	job := s.jobs[p.Job]
	s.mu.Unlock()
	if job == nil {
		s.reply(m.ID, proto.CancelResult{Cancelled: false})
		return
	}
	job.cancelJob()
	s.reply(m.ID, proto.CancelResult{Cancelled: true})
}

func (s *server) runCapture(jobID string, system bool, devices []string, sampleRate, frameMS, levelHz int, maxSeconds float64) {
	if sampleRate <= 0 {
		sampleRate = 16000
	}
	if frameMS <= 0 {
		frameMS = 100
	}
	if levelHz <= 0 {
		levelHz = 20
	}

	s.mu.Lock()
	for _, existing := range s.jobs {
		if existing.system == system {
			s.mu.Unlock()
			s.replyErr(jobID, proto.Errorf(proto.CodeBusy, "capture already running"))
			return
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	job := &captureJob{id: jobID, system: system, ctx: ctx, stop: cancel, done: make(chan struct{})}
	s.jobs[jobID] = job
	s.mu.Unlock()

	defer func() {
		cancel()
		s.mu.Lock()
		delete(s.jobs, jobID)
		s.mu.Unlock()
		close(job.done)
	}()

	startTime := time.Now()
	devID, devName, fellBack, fallbackReason := pickCaptureDevice(system, devices)

	cmd, stdout, err := startCaptureCommand(ctx, system, devID, sampleRate)
	if err != nil {
		s.replyErr(jobID, proto.Errorf(proto.CodeDeviceUnavailable, "start audio capture: %v", err))
		return
	}
	defer func() {
		if cmd.Process != nil {
			_ = cmd.Process.Kill()
		}
		_ = cmd.Wait()
	}()

	frameSamples := (sampleRate * frameMS) / 1000
	if frameSamples < 160 {
		frameSamples = 160
	}
	frameBytes := frameSamples * 2
	maxSamples := 0
	if maxSeconds > 0 {
		maxSamples = int(math.Round(maxSeconds * float64(sampleRate)))
	}

	reader := bufio.NewReaderSize(stdout, frameBytes*4)
	buf := make([]byte, frameBytes)
	startedSent := false
	seq := 0
	totalSamples := 0
	overallPeak := -120.0
	firstFrameMS := 0.0
	reason := proto.CaptureStopped
	levelInterval := time.Second / time.Duration(levelHz)
	lastLevel := time.Time{}

	for {
		n, readErr := io.ReadFull(reader, buf)
		if n > 0 {
			n -= n % 2 // keep whole PCM16 samples
		}
		if n > 0 {
			chunk := make([]byte, n)
			copy(chunk, buf[:n])
			samples := n / 2
			if maxSamples > 0 && totalSamples+samples > maxSamples {
				samples = maxSamples - totalSamples
				chunk = chunk[:samples*2]
				reason = proto.CaptureMaxSeconds
			}
			nowMS := s.monoMS()
			if !startedSent {
				startedSent = true
				firstFrameMS = float64(time.Since(startTime).Microseconds()) / 1000.0
				startedName := devName
				if system {
					startedName = ""
				}
				s.notify(proto.MethodCaptureStarted, proto.CaptureStartedParams{
					Job:              jobID,
					Device:           devID,
					DeviceName:       startedName,
					FellBack:         fellBack,
					FallbackReason:   fallbackReason,
					DeviceSampleRate: sampleRate,
					DeviceChannels:   1,
					SampleRate:       sampleRate,
					StartMS:          firstFrameMS,
				})
			}
			rms, peak := pcmLevels(chunk)
			if peak > overallPeak {
				overallPeak = peak
			}
			s.notify(proto.MethodCapturePCM, proto.PCMParams{
				Job:    jobID,
				Seq:    seq,
				Offset: totalSamples,
				Data:   chunk,
				HostMS: nowMS,
			})
			seq++
			totalSamples += samples
			if time.Since(lastLevel) >= levelInterval {
				lastLevel = time.Now()
				s.notify(proto.MethodCaptureLevel, proto.LevelParams{
					Job:     jobID,
					Seconds: float64(totalSamples) / float64(sampleRate),
					RMS:     rms,
					Peak:    peak,
				})
			}
			if reason == proto.CaptureMaxSeconds {
				break
			}
		}
		if readErr != nil {
			if ctx.Err() != nil {
				break
			}
			if readErr == io.EOF || readErr == io.ErrUnexpectedEOF {
				if totalSamples == 0 {
					s.replyErr(jobID, proto.Errorf(proto.CodeDeviceUnavailable, "audio capture produced no samples"))
					return
				}
				break
			}
			break
		}
	}

	if job.isCancelled() {
		s.replyErr(jobID, proto.Errorf(proto.CodeCancelled, "capture cancelled"))
		return
	}
	if !startedSent {
		s.replyErr(jobID, proto.Errorf(proto.CodeDeviceUnavailable, "microphone produced no audio"))
		return
	}
	s.reply(jobID, proto.CaptureResult{
		Device:       devID,
		Reason:       reason,
		Frames:       seq,
		Samples:      totalSamples,
		Seconds:      float64(totalSamples) / float64(sampleRate),
		Peak:         overallPeak,
		FirstFrameMS: firstFrameMS,
	})
}

func pickCaptureDevice(system bool, preferred []string) (id, name string, fellBack bool, reason string) {
	if system {
		if len(preferred) > 0 && preferred[0] != "" {
			return preferred[0], "", false, ""
		}
		return defaultPulseSink() + ".monitor", "", false, ""
	}
	devs := listPipeWireSources()
	byID := map[string]proto.CaptureDevice{}
	var def proto.CaptureDevice
	for _, d := range devs {
		byID[d.ID] = d
		if d.Default {
			def = d
		}
	}
	if def.ID == "" && len(devs) > 0 {
		def = devs[0]
	}
	for i, want := range preferred {
		if d, ok := byID[want]; ok {
			return d.ID, d.Name, i > 0, ""
		}
	}
	if len(preferred) > 0 {
		return def.ID, def.Name, true, "preferred input unavailable"
	}
	return def.ID, def.Name, false, ""
}

func startCaptureCommand(ctx context.Context, system bool, devID string, rate int) (*exec.Cmd, io.ReadCloser, error) {
	envKey := "VOXTNEW_HELPER_CAPTURE_FILE"
	if system {
		envKey = "VOXTNEW_HELPER_SYSTEM_FILE"
	}
	if file := strings.TrimSpace(os.Getenv(envKey)); file != "" {
		fmt.Fprintf(os.Stderr, "capture using test file %s\n", filepath.Base(file))
		cmd := exec.CommandContext(ctx, "ffmpeg", "-re", "-v", "error", "-i", file, "-ac", "1", "-ar", fmt.Sprint(rate), "-f", "s16le", "pipe:1")
		stdout, err := cmd.StdoutPipe()
		if err != nil {
			return nil, nil, err
		}
		if err := cmd.Start(); err != nil {
			return nil, nil, err
		}
		return cmd, stdout, nil
	}

	if pw, err := exec.LookPath("pw-record"); err == nil {
		args := []string{"--rate", fmt.Sprint(rate), "--channels", "1", "--format", "s16", "--raw"}
		if devID != "" && devID != "default" {
			args = append(args, "--target", devID)
		}
		args = append(args, "-")
		cmd := exec.CommandContext(ctx, pw, args...)
		stdout, err := cmd.StdoutPipe()
		if err != nil {
			return nil, nil, err
		}
		if err := cmd.Start(); err != nil {
			return nil, nil, err
		}
		return cmd, stdout, nil
	}
	if arec, err := exec.LookPath("arecord"); err == nil {
		cmd := exec.CommandContext(ctx, arec, "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", fmt.Sprint(rate))
		stdout, err := cmd.StdoutPipe()
		if err != nil {
			return nil, nil, err
		}
		if err := cmd.Start(); err != nil {
			return nil, nil, err
		}
		return cmd, stdout, nil
	}
	return nil, nil, fmt.Errorf("neither pw-record nor arecord found")
}

func pcmLevels(pcm []byte) (rmsDB, peakDB float64) {
	n := len(pcm) / 2
	if n == 0 {
		return -120, -120
	}
	var sumSq float64
	var peak float64
	for i := range n {
		s := float64(int16(binary.LittleEndian.Uint16(pcm[i*2:]))) / 32768.0
		sumSq += s * s
		if a := math.Abs(s); a > peak {
			peak = a
		}
	}
	rms := math.Sqrt(sumSq / float64(n))
	return linearToDB(rms), linearToDB(peak)
}

func linearToDB(v float64) float64 {
	if v <= 1e-6 {
		return -120
	}
	db := 20 * math.Log10(v)
	if db < -120 {
		return -120
	}
	return db
}
