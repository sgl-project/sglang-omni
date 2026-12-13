//go:build linux

// Command voxtnew-helper is the Fedora/Linux helper process for Voxt.
// It speaks Helper Protocol 1 (docs/helper-protocol.md) over stdin/stdout JSON lines.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/signal"
	"runtime"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

const helperVersion = "2.2.0-fedora"

var supportedMethods = []string{
	proto.MethodHello,
	proto.MethodShutdown,
	proto.MethodJobCancel,
	proto.MethodPermissionsStatus,
	proto.MethodPermissionsRequest,
	proto.MethodCaptureDevices,
	proto.MethodCaptureStart,
	proto.MethodCaptureStop,
	proto.MethodCaptureSystem,
	proto.MethodHotkeyConfigure,
	proto.MethodHotkeyStatus,
	proto.MethodHotkeyRecord,
	proto.MethodHotkeyCancelRecord,
	proto.MethodAppFrontmost,
	proto.MethodAppList,
	proto.MethodAppConfigure,
	proto.MethodAppIcons,
	proto.MethodTextFocus,
	proto.MethodTextSelection,
	proto.MethodTextPaste,
	proto.MethodTextRead,
	proto.MethodBrowserURL,
	proto.MethodClipboardImage,
	proto.MethodOutputWatch,
	proto.MethodOutputMute,
	proto.MethodOutputRelease,
	proto.MethodOutputRecover,
	proto.MethodOutputPlaying,
	proto.MethodMicWatch,
}

type server struct {
	writeMu     sync.Mutex
	clipboardMu sync.Mutex
	out         io.Writer
	started     time.Time

	mu          sync.Mutex
	initialized bool
	shutdown    bool
	jobs        map[string]*captureJob

	hotkeys *hotkeyMonitor
	uinput  *virtualKeyboard
	output  *outputManager
	apps    *appTracker
}

func newServer(out io.Writer) *server {
	s := &server{
		out:     out,
		started: time.Now(),
		jobs:    map[string]*captureJob{},
	}
	s.apps = newAppTracker(s)
	s.uinput = newVirtualKeyboard()
	s.output = newOutputManager(s)
	s.hotkeys = newHotkeyMonitor(s)
	return s
}

func (s *server) monoMS() float64 {
	return float64(time.Since(s.started).Microseconds()) / 1000.0
}

func (s *server) send(m proto.Message) {
	line, err := proto.Encode(m)
	if err != nil {
		fmt.Fprintf(os.Stderr, "encode error: %v\n", err)
		return
	}
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	_, _ = s.out.Write(line)
}

func (s *server) reply(id string, res any) {
	m, err := proto.NewResult(id, res)
	if err != nil {
		s.replyErr(id, proto.Errorf(proto.CodeInternal, "marshal result: %v", err))
		return
	}
	s.send(m)
}

func (s *server) replyErr(id string, e *proto.Error) {
	s.send(proto.NewError(id, e))
}

func (s *server) notify(method string, params any) {
	m, err := proto.NewNotification(method, params)
	if err != nil {
		return
	}
	s.send(m)
}

func (s *server) cleanup() {
	s.mu.Lock()
	if s.shutdown {
		s.mu.Unlock()
		return
	}
	s.shutdown = true
	jobs := make([]*captureJob, 0, len(s.jobs))
	for _, j := range s.jobs {
		jobs = append(jobs, j)
	}
	s.mu.Unlock()

	for _, j := range jobs {
		j.cancel()
	}
	s.hotkeys.close()
	s.output.releaseAll()
	s.uinput.close()
}

func (s *server) handle(m proto.Message) bool {
	if m.Method == proto.MethodHello {
		return s.handleHello(m)
	}
	s.mu.Lock()
	init := s.initialized
	s.mu.Unlock()
	if !init {
		s.replyErr(m.ID, proto.Errorf(proto.CodeNotInitialized, "send helper.hello first"))
		return false
	}
	if m.Method == proto.MethodShutdown {
		s.cleanup()
		s.reply(m.ID, proto.Empty{})
		return true
	}
	go s.dispatch(m)
	return false
}

func (s *server) handleHello(m proto.Message) bool {
	var p proto.HelloParams
	if err := m.DecodeParams(&p); err != nil {
		s.replyErr(m.ID, proto.Errorf(proto.CodeBadRequest, "bad hello params: %v", err))
		return false
	}
	if p.Protocol != proto.Version {
		data, _ := json.Marshal(map[string]any{"supported": []int{proto.Version}})
		s.replyErr(m.ID, &proto.Error{
			Code:    proto.CodeProtocolMismatch,
			Message: fmt.Sprintf("unsupported protocol %d", p.Protocol),
			Data:    data,
		})
		return false
	}
	s.mu.Lock()
	s.initialized = true
	s.mu.Unlock()

	host, _ := os.Hostname()
	s.reply(m.ID, proto.HelloResult{
		Protocol: proto.Version,
		Version:  helperVersion,
		PID:      os.Getpid(),
		Methods:  supportedMethods,
		Device: proto.Device{
			Name: host,
			OS:   linuxOSName(),
		},
	})
	return false
}

func (s *server) dispatch(m proto.Message) {
	switch m.Method {
	case proto.MethodJobCancel:
		s.handleJobCancel(m)
	case proto.MethodPermissionsStatus:
		s.reply(m.ID, s.permissionsStatus())
	case proto.MethodPermissionsRequest:
		s.handlePermissionsRequest(m)
	case proto.MethodCaptureDevices:
		s.handleCaptureDevices(m)
	case proto.MethodCaptureStart:
		s.handleCaptureStart(m)
	case proto.MethodCaptureSystem:
		s.handleCaptureSystem(m)
	case proto.MethodCaptureStop:
		s.handleCaptureStop(m)
	case proto.MethodHotkeyConfigure:
		s.handleHotkeyConfigure(m)
	case proto.MethodHotkeyStatus:
		s.reply(m.ID, s.hotkeys.status())
	case proto.MethodHotkeyRecord:
		s.handleHotkeyRecord(m)
	case proto.MethodHotkeyCancelRecord:
		s.hotkeys.cancelRecord()
		s.reply(m.ID, proto.Empty{})
	case proto.MethodAppFrontmost:
		s.reply(m.ID, s.apps.frontmost())
	case proto.MethodAppList:
		s.handleAppList(m)
	case proto.MethodAppConfigure:
		s.reply(m.ID, proto.Empty{})
	case proto.MethodAppIcons:
		s.handleAppIcons(m)
	case proto.MethodTextFocus:
		s.handleTextFocus(m)
	case proto.MethodTextSelection:
		s.handleTextSelection(m)
	case proto.MethodTextPaste:
		s.handleTextPaste(m)
	case proto.MethodTextRead:
		s.reply(m.ID, proto.ReadResult{Error: proto.ReadUnreadable})
	case proto.MethodBrowserURL:
		s.handleBrowserURL(m)
	case proto.MethodClipboardImage:
		s.handleClipboardImage(m)
	case proto.MethodOutputWatch:
		s.handleOutputWatch(m)
	case proto.MethodOutputMute:
		s.handleOutputMute(m)
	case proto.MethodOutputRelease:
		s.handleOutputRelease(m)
	case proto.MethodOutputRecover:
		s.handleOutputRecover(m)
	case proto.MethodOutputPlaying:
		s.reply(m.ID, s.output.playing())
	case proto.MethodMicWatch:
		s.handleMicWatch(m)
	default:
		s.replyErr(m.ID, proto.Errorf(proto.CodeMethodNotFound, "unknown method %s", m.Method))
	}
}

func linuxOSName() string {
	raw, err := os.ReadFile("/etc/os-release")
	if err == nil {
		for _, line := range strings.Split(string(raw), "\n") {
			if val, ok := strings.CutPrefix(line, "PRETTY_NAME="); ok {
				return strings.Trim(val, "\"")
			}
		}
	}
	return fmt.Sprintf("Linux %s", runtime.GOARCH)
}

func main() {
	srv := newServer(os.Stdout)

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGTERM, syscall.SIGINT, syscall.SIGHUP)
	defer stop()
	go func() {
		<-ctx.Done()
		srv.cleanup()
		os.Exit(0)
	}()

	sc := bufio.NewScanner(os.Stdin)
	sc.Buffer(make([]byte, 64<<10), proto.MaxLine)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		m, err := proto.Decode([]byte(line))
		if err != nil {
			fmt.Fprintf(os.Stderr, "bad input line (%d bytes): %v\n", len(line), err)
			continue
		}
		if m.Kind() != proto.KindRequest {
			continue
		}
		if srv.handle(m) {
			return
		}
	}
	srv.cleanup()
}
