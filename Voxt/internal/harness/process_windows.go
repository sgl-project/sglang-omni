package harness

import (
	"errors"
	"fmt"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"time"
	"unsafe"

	"golang.org/x/sys/windows"
)

// On Windows a job object stands in for dsh's POSIX session: dsh starts in
// one before it runs, and all it starts is in it too, with no way out, so
// the job's list is what belongs to the task. A session is named by the PID
// of the dsh that leads it, as a POSIX session is.

var jobs = struct {
	sync.Mutex
	of map[int]windows.Handle // by the PID of the dsh it holds
}{of: make(map[int]windows.Handle)}

// The calls x/sys/windows has no wrapper for.
var (
	kernel32            = windows.NewLazySystemDLL("kernel32.dll")
	ntdll               = windows.NewLazySystemDLL("ntdll.dll")
	procNtResumeProcess = ntdll.NewProc("NtResumeProcess")
	procIsProcessInJob  = kernel32.NewProc("IsProcessInJob")
)

// newSession starts dsh suspended, for adopt to put it in its job before
// it can start anything; with no console window, as Voxt has no console.
func newSession() *syscall.SysProcAttr {
	return &syscall.SysProcAttr{CreationFlags: windows.CREATE_SUSPENDED | windows.CREATE_NEW_PROCESS_GROUP | windows.CREATE_NO_WINDOW, HideWindow: true}
}

// adopt puts the started dsh in a job of its own and lets it run.
func adopt(cmd *exec.Cmd) error {
	pid := cmd.Process.Pid
	h, err := windows.OpenProcess(windows.PROCESS_SET_QUOTA|windows.PROCESS_TERMINATE|windows.PROCESS_SUSPEND_RESUME, false, uint32(pid))
	if err != nil {
		return err
	}
	defer windows.CloseHandle(h)
	job, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		return err
	}
	if err := windows.AssignProcessToJobObject(job, h); err != nil {
		_ = windows.CloseHandle(job)
		return err
	}
	jobs.Lock()
	jobs.of[pid] = job
	jobs.Unlock()
	if status, _, _ := procNtResumeProcess.Call(uintptr(h)); status != 0 {
		return fmt.Errorf("resume DeepSeek Harness: NTSTATUS %#x", status)
	}
	return nil
}

// forget closes the job of a dsh whose services were stopped.
func forget(pid int) {
	jobs.Lock()
	defer jobs.Unlock()
	if job, ok := jobs.of[pid]; ok {
		_ = windows.CloseHandle(job)
		delete(jobs.of, pid)
	}
}

func alive(h windows.Handle) bool {
	var code uint32
	return windows.GetExitCodeProcess(h, &code) == nil && code == 259 // STILL_ACTIVE
}

// sessionID is the dsh whose job pid is in, or 0 for none of them.
func sessionID(pid int) (int, error) {
	h, err := windows.OpenProcess(windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(pid))
	if err != nil {
		return 0, syscall.ESRCH
	}
	defer windows.CloseHandle(h)
	if !alive(h) {
		return 0, syscall.ESRCH
	}
	jobs.Lock()
	defer jobs.Unlock()
	for root, job := range jobs.of {
		var in int32
		if ok, _, _ := procIsProcessInJob.Call(uintptr(h), uintptr(job), uintptr(unsafe.Pointer(&in))); ok != 0 && in != 0 {
			return root, nil
		}
	}
	return 0, nil
}

// signal with 0 tells whether pid runs; any other ends it: Windows has no
// signal a program without a console can be asked to end by.
func signal(pid int, sig syscall.Signal) error {
	access := uint32(windows.PROCESS_QUERY_LIMITED_INFORMATION)
	if sig != 0 {
		access |= windows.PROCESS_TERMINATE
	}
	h, err := windows.OpenProcess(access, false, uint32(pid))
	if errors.Is(err, windows.ERROR_INVALID_PARAMETER) {
		return syscall.ESRCH
	}
	if err != nil {
		return err
	}
	defer windows.CloseHandle(h)
	if !alive(h) {
		return syscall.ESRCH
	}
	if sig == 0 {
		return nil
	}
	return windows.TerminateProcess(h, 1)
}

// signalGroup ends dsh. What it started stays in its job, for
// stopServices.
func signalGroup(pid int, sig syscall.Signal) error { return signal(pid, sig) }

// scan lists what runs in the job of p, without dsh.
func (p *process) scan(map[int]bool) (children, error) {
	if p.existing == nil {
		p.existing = make(map[int]bool) // the first scan was made
	}
	root := p.cmd.Process.Pid
	jobs.Lock()
	job, ok := jobs.of[root]
	jobs.Unlock()
	if !ok {
		return children{}, nil
	}
	pids, err := jobProcesses(job)
	if err != nil {
		return nil, fmt.Errorf("check task services: %w", err)
	}
	table, err := processParents()
	if err != nil {
		return nil, fmt.Errorf("check task services: %w", err)
	}
	found := children{}
	for _, pid := range pids {
		entry, ok := table[pid]
		// The console host of a console program ends with it: no service.
		if pid == root || !ok || strings.EqualFold(entry.name, "conhost.exe") {
			continue
		}
		start, err := started(pid)
		if err != nil {
			continue // it ended
		}
		found[pid] = child{parent: entry.parent, group: pid, session: root, start: start, name: entry.name}
	}
	return found, nil
}

func jobProcesses(job windows.Handle) ([]int, error) {
	for room := 256; ; room *= 4 {
		buf := make([]uintptr, 1+room) // two counts, then the list
		var n uint32
		err := windows.QueryInformationJobObject(job, windows.JobObjectBasicProcessIdList, uintptr(unsafe.Pointer(&buf[0])), uint32(len(buf))*uint32(unsafe.Sizeof(buf[0])), &n)
		if errors.Is(err, windows.ERROR_MORE_DATA) {
			continue
		}
		if err != nil {
			return nil, err
		}
		counts := (*[2]uint32)(unsafe.Pointer(&buf[0]))
		pids := make([]int, 0, counts[1])
		for _, pid := range buf[1 : 1+counts[1]] {
			pids = append(pids, int(pid))
		}
		return pids, nil
	}
}

type processEntry struct {
	parent int
	name   string
}

func processParents() (map[int]processEntry, error) {
	snap, err := windows.CreateToolhelp32Snapshot(windows.TH32CS_SNAPPROCESS, 0)
	if err != nil {
		return nil, err
	}
	defer windows.CloseHandle(snap)
	table := make(map[int]processEntry)
	entry := windows.ProcessEntry32{Size: uint32(unsafe.Sizeof(windows.ProcessEntry32{}))}
	for err = windows.Process32First(snap, &entry); err == nil; err = windows.Process32Next(snap, &entry) {
		table[int(entry.ProcessID)] = processEntry{int(entry.ParentProcessID), filepath.Base(windows.UTF16ToString(entry.ExeFile[:]))}
	}
	if !errors.Is(err, windows.ERROR_NO_MORE_FILES) {
		return nil, err
	}
	return table, nil
}

// started is when pid started: with its PID, what tells one process from
// a later one that has the PID again.
func started(pid int) (string, error) {
	h, err := windows.OpenProcess(windows.PROCESS_QUERY_LIMITED_INFORMATION, false, uint32(pid))
	if err != nil {
		return "", err
	}
	defer windows.CloseHandle(h)
	var created, exited, kernel, user windows.Filetime
	if err := windows.GetProcessTimes(h, &created, &exited, &kernel, &user); err != nil {
		return "", err
	}
	return time.Unix(0, created.Nanoseconds()).UTC().Format(time.RFC3339Nano), nil
}
