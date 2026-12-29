package harness

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"unsafe"

	"golang.org/x/sys/windows"
)

// An unnamed job per conversation. Its sole handle is not inheritable.
// Closing it also reaps descendants if Voxt exits during a task.
type windowsJob struct {
	mu     sync.Mutex
	handle windows.Handle
	root   int
}

func attachJob(pid int) (processJob, error) {
	h, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		return nil, err
	}
	limits := windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION{}
	limits.BasicLimitInformation.LimitFlags = windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	if _, err = windows.SetInformationJobObject(h, windows.JobObjectExtendedLimitInformation, uintptr(unsafe.Pointer(&limits)), uint32(unsafe.Sizeof(limits))); err != nil {
		windows.CloseHandle(h)
		return nil, err
	}
	proc, err := windows.OpenProcess(windows.PROCESS_SET_QUOTA|windows.PROCESS_TERMINATE, false, uint32(pid))
	if err == nil {
		err = windows.AssignProcessToJobObject(h, proc)
		windows.CloseHandle(proc)
	}
	if err != nil {
		windows.CloseHandle(h)
		return nil, err
	}
	return &windowsJob{handle: h, root: pid}, nil
}

func (j *windowsJob) close() {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.handle != 0 {
		windows.CloseHandle(j.handle)
		j.handle = 0
	}
}

func (j *windowsJob) terminate() {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.handle != 0 {
		_ = windows.TerminateJobObject(j.handle, 1)
	}
}

var isProcessInJob = windows.NewLazySystemDLL("kernel32.dll").NewProc("IsProcessInJob")

// Membership and creation time must still match on the handle we are
// about to use. A stale service card must not signal a reused PID.
func (j *windowsJob) inspect(pid int, stop *child) (child, error) {
	access := uint32(windows.PROCESS_QUERY_LIMITED_INFORMATION)
	if stop != nil {
		access |= windows.PROCESS_TERMINATE
	}
	h, err := windows.OpenProcess(access, false, uint32(pid))
	if errors.Is(err, windows.ERROR_INVALID_PARAMETER) {
		return child{}, nil // exited between query and open
	}
	if err != nil {
		return child{}, err
	}
	defer windows.CloseHandle(h)
	var member int32
	ok, _, err := isProcessInJob.Call(uintptr(h), uintptr(j.handle), uintptr(unsafe.Pointer(&member)))
	if ok == 0 {
		return child{}, err
	}
	if member == 0 {
		return child{}, nil
	}
	var creation, exit, kernel, user windows.Filetime
	if err := windows.GetProcessTimes(h, &creation, &exit, &kernel, &user); err != nil {
		return child{}, err
	}
	if exit != (windows.Filetime{}) {
		return child{}, nil
	}
	start := strconv.FormatUint(uint64(creation.HighDateTime)<<32|uint64(creation.LowDateTime), 10)
	if stop != nil {
		if stop.session != j.root || start != stop.start || pid == j.root {
			return child{}, os.ErrPermission
		}
		return child{}, windows.TerminateProcess(h, 1)
	}
	c := child{session: j.root, group: j.root, start: start, name: "task"}
	var info windows.PROCESS_BASIC_INFORMATION
	if windows.NtQueryInformationProcess(h, windows.ProcessBasicInformation, unsafe.Pointer(&info), uint32(unsafe.Sizeof(info)), nil) == nil {
		c.parent = int(info.InheritedFromUniqueProcessId)
	}
	var path [512]uint16
	n := uint32(len(path))
	if windows.QueryFullProcessImageName(h, 0, &path[0], &n) == nil {
		c.name = filepath.Base(windows.UTF16ToString(path[:n]))
	}
	return c, nil
}

func (j *windowsJob) stop(pid int, expected child) error {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.handle == 0 {
		return nil
	}
	_, err := j.inspect(pid, &expected)
	return err
}

func (j *windowsJob) children() (children, error) {
	j.mu.Lock()
	defer j.mu.Unlock()
	result := children{}
	if j.handle == 0 {
		return result, nil
	}
	// Two DWORD counts followed by an array of ULONG_PTR process IDs.
	var list struct {
		Assigned, Count uint32
		PIDs            [4096]uintptr
	}
	if err := windows.QueryInformationJobObject(j.handle, windows.JobObjectBasicProcessIdList, uintptr(unsafe.Pointer(&list)), uint32(unsafe.Sizeof(list)), nil); err != nil {
		return nil, err
	}
	if list.Count > uint32(len(list.PIDs)) || list.Assigned > list.Count {
		return nil, windows.ERROR_MORE_DATA
	}
	for _, id := range list.PIDs[:list.Count] {
		pid := int(id)
		if pid <= 1 || pid == j.root {
			continue
		}
		c, err := j.inspect(pid, nil)
		if err != nil {
			return nil, err
		}
		if c.start != "" {
			result[pid] = c
		}
	}
	return result, nil
}
