//go:build windows

package main

// mic.watch on Windows: which apps record from a microphone now, for
// Settings → Meetings → Detect meetings, as the Mac helper reads Core
// Audio's processes. WASAPI lists the audio sessions of every capture
// endpoint with the process of each; a session whose state is active is a
// recording (what Windows's own microphone indicator shows). No audio is
// read. With slides, the result also names the slide app that presents:
// one with a window as large as its monitor.

import (
	"fmt"
	"os"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"
	"unsafe"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"golang.org/x/sys/windows"
)

// micPollInterval is how often the watch reads the sessions while on:
// meetdetect.Hold is a second, and WASAPI's session notices would need a
// listener per endpoint and session.
const micPollInterval = time.Second

const (
	audioSessionManagerGetEnumerator = 5
	audioSessionEnumeratorGetCount   = 3
	audioSessionEnumeratorGetSession = 4
	audioSessionControlGetState      = 3
	audioSessionControl2GetProcessID = 14
	audioSessionStateActive          = 1
	monitorDefaultToNearest          = 2
)

var (
	interfaceAudioSessionManager2 = windows.GUID{Data1: 0x77aa99a0, Data2: 0x1bd6, Data3: 0x484f, Data4: [8]byte{0x8b, 0xc7, 0x2c, 0x65, 0x4c, 0x9a, 0x9b, 0x6f}}
	interfaceAudioSessionControl2 = windows.GUID{Data1: 0xbfb7ff88, Data2: 0x7239, Data3: 0x4fc9, Data4: [8]byte{0x8f, 0xa2, 0x07, 0xc9, 0x50, 0xbe, 0x9c, 0x6d}}

	procMicGetWindowRect     = user32.NewProc("GetWindowRect")
	procMicMonitorFromWindow = user32.NewProc("MonitorFromWindow")
	procMicGetMonitorInfo    = user32.NewProc("GetMonitorInfoW")
)

// micWatch is the helper's watch: on or off, what it was asked for, and the
// last result sent.
type micWatch struct {
	server *helperServer

	mu       sync.Mutex
	on       bool
	params   proto.MicWatchParams
	last     proto.MicUsers
	running  bool
	generate func(proto.MicWatchParams) proto.MicUsers // tests replace it
	// ticks are the reads' clock: micPollInterval, or a test's.
	ticks func() (<-chan time.Time, func())
}

func newMicWatch(server *helperServer) *micWatch {
	return &micWatch{server: server, generate: micUsersNow, ticks: func() (<-chan time.Time, func()) {
		ticker := time.NewTicker(micPollInterval)
		return ticker.C, ticker.Stop
	}}
}

func (server *helperServer) serveMicWatch(message proto.Message) {
	var params proto.MicWatchParams
	if err := message.DecodeParams(&params); err != nil {
		server.fail(message.ID, proto.CodeBadRequest, "Bad params: %v", err)
		return
	}
	server.result(message.ID, server.mic.set(params))
}

// set turns the watch on or off and answers the apps recording now.
func (watch *micWatch) set(params proto.MicWatchParams) proto.MicUsers {
	users := proto.MicUsers{Apps: []proto.App{}}
	if params.On {
		_ = inMTA(func() { users = watch.generate(params) }) // nothing read: none recording
	}
	watch.mu.Lock()
	defer watch.mu.Unlock()
	watch.on, watch.params, watch.last = params.On, params, users
	if params.On && !watch.running {
		watch.running = true
		go watch.loop()
	}
	return users
}

// loop reads the sessions every micPollInterval while the watch is on and
// sends mic.changed when the result differs from the last one sent; it ends
// when the watch is off.
func (watch *micWatch) loop() {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if err := windows.CoInitializeEx(0, windows.COINIT_MULTITHREADED); err != nil {
		fmt.Fprintln(os.Stderr, "mic watch COM initialization:", err)
		watch.mu.Lock()
		watch.running = false
		watch.mu.Unlock()
		return
	}
	defer windows.CoUninitialize()
	ticks, stop := watch.ticks()
	defer stop()
	for {
		select {
		case <-watch.server.shutdown:
			return
		case <-ticks:
		}
		watch.mu.Lock()
		on, params := watch.on, watch.params
		if !on {
			watch.running = false
			watch.mu.Unlock()
			return
		}
		watch.mu.Unlock()
		users := watch.generate(params)
		watch.mu.Lock()
		changed := watch.on && !reflect.DeepEqual(users, watch.last)
		if changed {
			watch.last = users
		}
		watch.mu.Unlock()
		if changed {
			watch.server.notify(proto.MethodMicChanged, users)
		}
	}
}

// micUsersNow are the apps recording now, without the helper and the app
// (Voxt, its parent): a dictation or Voxt's own meeting is no other app's.
// Hosts stay nil: Windows's Zoom runs no process only in a meeting that the
// helper knows of, so meetdetect counts every recording app.
func micUsersNow(params proto.MicWatchParams) proto.MicUsers {
	users := proto.MicUsers{Apps: []proto.App{}}
	recording, err := activeSessionProcesses(dataFlowCapture)
	if err != nil || len(recording) == 0 && len(params.Slides) == 0 {
		return users
	}
	table := processTable()
	self := uint32(os.Getpid())
	skip := map[uint32]bool{self: true, table[self].parent: true}
	seen := map[uint32]bool{}
	for _, pid := range recording {
		owner := owningApp(pid, table)
		if skip[pid] || skip[owner] || seen[owner] {
			continue
		}
		seen[owner] = true
		users.Apps = append(users.Apps, appForProcess(owner))
	}
	slices.SortFunc(users.Apps, func(a, b proto.App) int { return a.PID - b.PID })
	if len(params.Slides) > 0 {
		users.Presenting = presentingApp(params.Slides, table)
	}
	return users
}

// activeSessionProcesses are the processes with an active audio session
// on an active endpoint of flow (dataFlowCapture: recording).
func activeSessionProcesses(flow uintptr) ([]uint32, error) {
	enumerator, err := newMMDeviceEnumerator()
	if err != nil {
		return nil, err
	}
	defer enumerator.release()
	collection, err := enumerator.output(mmDeviceEnumEndpoints, flow, deviceStateActive)
	if err != nil {
		return nil, err
	}
	defer collection.release()
	var count uint32
	if result := collection.call(mmDeviceCollectionCount, uintptr(unsafe.Pointer(&count))); int32(result) < 0 {
		return nil, hresultError("IMMDeviceCollection.GetCount", result)
	}
	var pids []uint32
	for index := uint32(0); index < count; index++ {
		device, err := collection.output(mmDeviceCollectionItem, uintptr(index))
		if err != nil {
			continue
		}
		pids = append(pids, deviceSessionProcesses(device)...)
		device.release()
	}
	return pids, nil
}

// deviceSessionProcesses are the processes of device's active sessions.
func deviceSessionProcesses(device *comObject) []uint32 {
	manager, err := device.output(mmDeviceActivate, uintptr(unsafe.Pointer(&interfaceAudioSessionManager2)), comClassContextAll, 0)
	if err != nil {
		return nil
	}
	defer manager.release()
	sessions, err := manager.output(audioSessionManagerGetEnumerator)
	if err != nil {
		return nil
	}
	defer sessions.release()
	var count int32
	if result := sessions.call(audioSessionEnumeratorGetCount, uintptr(unsafe.Pointer(&count))); int32(result) < 0 {
		return nil
	}
	var pids []uint32
	for index := int32(0); index < count; index++ {
		control, err := sessions.output(audioSessionEnumeratorGetSession, uintptr(index))
		if err != nil {
			continue
		}
		var state int32
		active := int32(control.call(audioSessionControlGetState, uintptr(unsafe.Pointer(&state)))) >= 0 && state == audioSessionStateActive
		if active {
			if control2, err := control.output(comQueryInterface, uintptr(unsafe.Pointer(&interfaceAudioSessionControl2))); err == nil {
				var pid uint32
				if int32(control2.call(audioSessionControl2GetProcessID, uintptr(unsafe.Pointer(&pid)))) >= 0 && pid != 0 {
					pids = append(pids, pid)
				}
				control2.release()
			}
		}
		control.release()
	}
	return pids
}

// processEntry is a process's parent and program (lower case, without .exe).
type processEntry struct {
	parent  uint32
	program string
}

// processTable are the running processes by pid.
func processTable() map[uint32]processEntry {
	table := map[uint32]processEntry{}
	snapshot, err := windows.CreateToolhelp32Snapshot(windows.TH32CS_SNAPPROCESS, 0)
	if err != nil {
		return table
	}
	defer windows.CloseHandle(snapshot)
	entry := windows.ProcessEntry32{Size: uint32(unsafe.Sizeof(windows.ProcessEntry32{}))}
	for err = windows.Process32First(snapshot, &entry); err == nil; err = windows.Process32Next(snapshot, &entry) {
		table[entry.ProcessID] = processEntry{parent: entry.ParentProcessID, program: programName(windows.UTF16ToString(entry.ExeFile[:]))}
	}
	return table
}

// programName is a program's file name in lower case, without .exe.
func programName(file string) string {
	return strings.TrimSuffix(strings.ToLower(file), ".exe")
}

// owningApp is the app a recording process records for. A browser records
// in a child of the same program (Chrome's and Edge's audio service), and
// an app may record in a WebView2 child (msedgewebview2: the new Teams):
// up the parents through those, as the Mac's app matches a browser's
// helper process to its app.
func owningApp(pid uint32, table map[uint32]processEntry) uint32 {
	for range 16 { // a cycle of reused pids ends here
		entry, ok := table[pid]
		if !ok {
			return pid
		}
		parent, ok := table[entry.parent]
		if !ok || entry.parent == 0 || entry.parent == pid {
			return pid
		}
		if parent.program != entry.program && entry.program != "msedgewebview2" {
			return pid
		}
		pid = entry.parent
	}
	return pid
}

// presentingApp is the slide app (by program name, as meetdetect names it
// for Windows: powerpnt) with a visible window as large as its monitor.
func presentingApp(slides []string, table map[uint32]processEntry) string {
	want := map[string]bool{}
	for _, slide := range slides {
		want[strings.ToLower(slide)] = true
	}
	if !runsAny(table, want) {
		return "" // no window to look at
	}
	presentMu.Lock()
	defer presentMu.Unlock()
	presentWant, presentTable, presentFound = want, table, ""
	presentOnce.Do(func() { presentCallback = windows.NewCallback(presentWindow) })
	_ = windows.EnumWindows(presentCallback, nil) // an error means the callback stopped it
	return presentFound
}

// runsAny reports whether a program of want runs.
func runsAny(table map[uint32]processEntry, want map[string]bool) bool {
	for _, entry := range table {
		if want[entry.program] {
			return true
		}
	}
	return false
}

// The EnumWindows callback is made once: Windows callbacks are a limited
// number per process, and the watch reads every second. presentMu guards
// what it reads and finds.
var (
	presentOnce     sync.Once
	presentCallback uintptr
	presentMu       sync.Mutex
	presentWant     map[string]bool
	presentTable    map[uint32]processEntry
	presentFound    string
)

func presentWindow(window uintptr, _ uintptr) uintptr {
	var pid uint32
	if _, err := windows.GetWindowThreadProcessId(windows.HWND(window), &pid); err != nil {
		return 1
	}
	program := presentTable[pid].program
	if !presentWant[program] {
		return 1
	}
	if !windows.IsWindowVisible(windows.HWND(window)) || !fillsMonitor(window) {
		return 1
	}
	presentFound = program
	return 0
}

// fillsMonitor reports whether window covers its whole monitor.
func fillsMonitor(window uintptr) bool {
	var rect windows.Rect
	if ok, _, _ := procMicGetWindowRect.Call(window, uintptr(unsafe.Pointer(&rect))); ok == 0 {
		return false
	}
	monitor, _, _ := procMicMonitorFromWindow.Call(window, monitorDefaultToNearest) // the nearest: never none
	info := struct {
		size    uint32
		monitor windows.Rect
		work    windows.Rect
		flags   uint32
	}{size: 40}
	if ok, _, _ := procMicGetMonitorInfo.Call(monitor, uintptr(unsafe.Pointer(&info))); ok == 0 {
		return false
	}
	return rect.Left <= info.monitor.Left && rect.Top <= info.monitor.Top && rect.Right >= info.monitor.Right && rect.Bottom >= info.monitor.Bottom
}
