package taskcommand

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"unsafe"

	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/registry"
)

// The calls x/sys/windows has no wrapper for.
var (
	userenv           = windows.NewLazySystemDLL("userenv.dll")
	procCreateProfile = userenv.NewProc("CreateAppContainerProfile")
	procDeriveSID     = userenv.NewProc("DeriveAppContainerSidFromAppContainerName")
	procContainer     = windows.NewLazySystemDLL("kernelbase.dll").NewProc("CreateAppContainerToken")
	procImpersonate   = windows.NewLazySystemDLL("advapi32.dll").NewProc("ImpersonateLoggedOnUser")
	user32            = windows.NewLazySystemDLL("user32.dll")
	procCreateStation = user32.NewProc("CreateWindowStationW")
	procSetStation    = user32.NewProc("SetProcessWindowStation")
	procCreateDesktop = user32.NewProc("CreateDesktopW")
	procObjectName    = user32.NewProc("GetUserObjectInformationW")
)

const (
	containerName = "Voxt.TaskCommand"
	// Everything in the task folder but its permissions.
	useFolder = windows.FILE_GENERIC_READ | windows.FILE_GENERIC_WRITE | windows.FILE_GENERIC_EXECUTE | windows.DELETE

	securityCapabilities = 0x20009 // PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES
	alreadyExists        = 0x800700B7
	maximumAllowed       = 0x2000000
	objectName           = 2 // UOI_NAME
)

func run(o options) (int, error) {
	system, err := systemFolders()
	if err != nil {
		return 0, fmt.Errorf("find the system's folders: %w", err)
	}
	private, err := privateFolders(o.private, system)
	if err != nil {
		return 0, err
	}
	// Before anything changes: what the task folder lets in, all that is in it lets in.
	if path := within(private, o.workspace); path != "" {
		return 0, fmt.Errorf("the task folder holds the private folder %s, or is in it", path)
	}
	if err := enter(o.drive, o.workspace); err != nil {
		return 0, err
	}
	folder, err := folderSID(o.workspace)
	if err != nil {
		return 0, err
	}
	if err := allowFolder(o.workspace, folder); err != nil {
		return 0, fmt.Errorf("open %s to the command: %w", o.workspace, err)
	}
	c, err := newContainer(folder)
	if err != nil {
		return 0, fmt.Errorf("make a container for the command: %w", err)
	}
	if err := c.check(private); err != nil {
		return 0, err
	}
	if err := setEnvironment(); err != nil {
		return 0, err
	}
	return start(prepare(o.command, o.drive), c)
}

// systemFolders asks Windows, as the environment here lacks some of them.
func systemFolders() ([]string, error) {
	var folders []string
	for _, id := range []*windows.KNOWNFOLDERID{windows.FOLDERID_Windows, windows.FOLDERID_ProgramData, windows.FOLDERID_ProgramFiles, windows.FOLDERID_ProgramFilesX86} {
		folder, err := windows.KnownFolderPath(id, windows.KF_FLAG_DEFAULT)
		if err != nil {
			return nil, err
		}
		folders = append(folders, folder)
	}
	return folders, nil
}

// enter goes to the same place in the task folder, by way of drive. Most
// programs look at each folder on the way to a file, and a container may not
// open those above the task folder. The drive begins at the task folder. Voxt
// makes it while a task is open.
func enter(drive, workspace string) error {
	start, err := os.Stat(drive + `\`)
	if err != nil {
		return fmt.Errorf("find the task's drive: %w", err)
	}
	if folder, err := os.Stat(workspace); err != nil || !os.SameFile(start, folder) {
		return fmt.Errorf("the drive %s is not the task folder", drive)
	}
	dir, err := os.Getwd()
	if err != nil {
		return err
	}
	rel, err := filepath.Rel(workspace, dir)
	if err != nil || !filepath.IsLocal(rel) {
		return fmt.Errorf("the command would start outside the task folder, in %s", dir)
	}
	return os.Chdir(filepath.Join(drive+`\`, rel))
}

// folderSID is the identity that opens one task folder and no other. It is a
// capability: a folder that lets in a container itself is closed to DeepSeek
// Harness's own sandbox, which the user may run there too.
func folderSID(dir string) (*windows.SID, error) {
	sum := sha256.Sum256([]byte("Voxt task folder " + strings.ToLower(dir)))
	sid := "S-1-15-3-1024"
	for i := 0; i < len(sum); i += 4 {
		sid += fmt.Sprintf("-%d", binary.LittleEndian.Uint32(sum[i:]))
	}
	return windows.StringToSid(sid)
}

// allowFolder lets sid use dir and what is in it. The entry stays, as those
// of DeepSeek Harness do: adding one visits every file of the folder.
func allowFolder(dir string, sid *windows.SID) error {
	sd, err := windows.GetNamedSecurityInfo(dir, windows.SE_FILE_OBJECT, windows.DACL_SECURITY_INFORMATION)
	if err != nil {
		return err
	}
	if strings.Contains(sd.String(), fmt.Sprintf("(A;OICI;%#x;;;%s)", useFolder, sid)) {
		return nil
	}
	old, _, err := sd.DACL()
	if err != nil {
		return err
	}
	acl, err := windows.ACLFromEntries([]windows.EXPLICIT_ACCESS{{
		AccessPermissions: useFolder, AccessMode: windows.GRANT_ACCESS, Inheritance: windows.SUB_CONTAINERS_AND_OBJECTS_INHERIT,
		Trustee: windows.TRUSTEE{TrusteeForm: windows.TRUSTEE_IS_SID, TrusteeValue: windows.TrusteeValueFromSID(sid)},
	}}, old)
	if err != nil {
		return err
	}
	return windows.SetNamedSecurityInfo(dir, windows.SE_FILE_OBJECT, windows.DACL_SECURITY_INFORMATION, nil, nil, acl, nil)
}

// setEnvironment adds what DeepSeek Harness does not pass on.
func setEnvironment() error {
	// Voxt gives DeepSeek Harness only the system's folders. The programs for
	// all users, such as Git, are in the computer's own PATH.
	key, err := registry.OpenKey(registry.LOCAL_MACHINE, `SYSTEM\CurrentControlSet\Control\Session Manager\Environment`, registry.QUERY_VALUE)
	if err != nil {
		return err
	}
	defer key.Close()
	path, _, err := key.GetStringValue("Path")
	if err != nil {
		return err
	}
	if path, err = registry.ExpandString(path); err != nil {
		return err
	}
	for name, value := range map[string]string{
		"PATH": os.Getenv("PATH") + ";" + path,
		// Git's settings in the profile do not open, and it would warn about each.
		"GIT_CONFIG_GLOBAL": "NUL", "XDG_CONFIG_HOME": "NUL",
	} {
		if err := os.Setenv(name, value); err != nil {
			return err
		}
	}
	return nil
}

// container is what the app container of a command may do: SECURITY_CAPABILITIES.
type container struct {
	id           *windows.SID
	capabilities *windows.SIDAndAttributes
	count        uint32
	_            uint32
}

// newContainer describes a container that opens folder, the internet and the
// local network, as commands on a Mac do.
func newContainer(folder *windows.SID) (*container, error) {
	name, err := windows.UTF16PtrFromString(containerName)
	if err != nil {
		return nil, err
	}
	// While another command makes it, Windows says that it exists but cannot
	// start a program in it yet.
	mutex, err := windows.CreateMutex(nil, false, name)
	if err != nil && !errors.Is(err, windows.ERROR_ALREADY_EXISTS) {
		return nil, err
	}
	defer windows.CloseHandle(mutex)
	runtime.LockOSThread() // the mutex is this thread's
	defer runtime.UnlockOSThread()
	if _, err := windows.WaitForSingleObject(mutex, windows.INFINITE); err != nil {
		return nil, err
	}
	defer windows.ReleaseMutex(mutex)
	c := new(container)
	at := uintptr(unsafe.Pointer(name))
	// Windows also keeps a folder and a registry key for the name.
	result, _, _ := procCreateProfile.Call(at, at, at, 0, 0, uintptr(unsafe.Pointer(&c.id)))
	if uint32(result) == alreadyExists {
		result, _, _ = procDeriveSID.Call(at, uintptr(unsafe.Pointer(&c.id)))
	}
	if result != 0 {
		return nil, fmt.Errorf("error %#x", uint32(result))
	}
	allowed := []windows.SIDAndAttributes{{Sid: folder, Attributes: windows.SE_GROUP_ENABLED}}
	for _, kind := range []windows.WELL_KNOWN_SID_TYPE{windows.WinCapabilityInternetClientSid, windows.WinCapabilityPrivateNetworkClientServerSid} {
		sid, err := windows.CreateWellKnownSid(kind)
		if err != nil {
			return nil, err
		}
		allowed = append(allowed, windows.SIDAndAttributes{Sid: sid, Attributes: windows.SE_GROUP_ENABLED})
	}
	c.capabilities, c.count = &allowed[0], uint32(len(allowed))
	return c, nil
}

// check tries the private folders as the command will. One that is open to
// every container refuses the command.
func (c *container) check(private []string) error {
	var token windows.Token
	if ok, _, err := procContainer.Call(0, uintptr(unsafe.Pointer(c)), uintptr(unsafe.Pointer(&token))); ok == 0 {
		return err
	}
	defer token.Close()
	runtime.LockOSThread()
	if ok, _, err := procImpersonate.Call(uintptr(token)); ok == 0 {
		runtime.UnlockOSThread()
		return err
	}
	err := checkFolders(private)
	if back := windows.RevertToSelf(); back != nil {
		return back // the thread stays locked: nothing else may run on it
	}
	runtime.UnlockOSThread()
	return err
}

func checkFolders(private []string) error {
	for _, path := range private {
		name, err := windows.UTF16PtrFromString(path)
		if err != nil {
			return err
		}
		h, err := windows.CreateFile(name, windows.GENERIC_READ, windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE|windows.FILE_SHARE_DELETE,
			nil, windows.OPEN_EXISTING, windows.FILE_FLAG_BACKUP_SEMANTICS, 0)
		switch {
		case err == nil:
			_ = windows.CloseHandle(h) // opened for this check only
			return fmt.Errorf("commands could read the private folder %s", path)
		case !errors.Is(err, windows.ERROR_ACCESS_DENIED) && !errors.Is(err, windows.ERROR_FILE_NOT_FOUND) && !errors.Is(err, windows.ERROR_PATH_NOT_FOUND):
			return fmt.Errorf("check the private folder %s: %w", path, err)
		}
	}
	return nil
}

// ownDesktop makes a desktop that nobody sees, and names it. On the user's, a
// command could read the clipboard and the screen.
func ownDesktop(container *windows.SID) (*uint16, error) {
	sd, err := windows.SecurityDescriptorFromString("D:(A;;GA;;;OW)(A;;GA;;;" + container.String() + ")S:(ML;;NW;;;LW)")
	if err != nil {
		return nil, err
	}
	attributes := windows.SecurityAttributes{SecurityDescriptor: sd}
	attributes.Length = uint32(unsafe.Sizeof(attributes))
	security := uintptr(unsafe.Pointer(&attributes))
	// Both last as long as this process.
	station, _, err := procCreateStation.Call(0, 0, maximumAllowed, security)
	if station == 0 {
		return nil, err
	}
	if ok, _, err := procSetStation.Call(station); ok == 0 {
		return nil, err
	}
	const desktop = "task"
	name, err := windows.UTF16PtrFromString(desktop)
	if err != nil {
		return nil, err
	}
	if made, _, err := procCreateDesktop.Call(uintptr(unsafe.Pointer(name)), 0, 0, 0, maximumAllowed, security); made == 0 {
		return nil, err
	}
	var buf [256]uint16
	var size uint32
	if ok, _, err := procObjectName.Call(station, objectName, uintptr(unsafe.Pointer(&buf[0])), unsafe.Sizeof(buf), uintptr(unsafe.Pointer(&size))); ok == 0 {
		return nil, err
	}
	return windows.UTF16PtrFromString(windows.UTF16ToString(buf[:]) + `\` + desktop)
}

// start runs command in c, with this process's standard streams, and waits
// for it. All it starts ends with this process.
func start(command []string, c *container) (int, error) {
	attributes, err := windows.NewProcThreadAttributeList(1)
	if err != nil {
		return 0, err
	}
	defer attributes.Delete()
	if err := attributes.Update(securityCapabilities, unsafe.Pointer(c), unsafe.Sizeof(*c)); err != nil {
		return 0, err
	}
	job, err := windows.CreateJobObject(nil, nil)
	if err != nil {
		return 0, err
	}
	defer windows.CloseHandle(job)
	limits := windows.JOBOBJECT_EXTENDED_LIMIT_INFORMATION{}
	limits.BasicLimitInformation.LimitFlags = windows.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
	if _, err := windows.SetInformationJobObject(job, windows.JobObjectExtendedLimitInformation, uintptr(unsafe.Pointer(&limits)), uint32(unsafe.Sizeof(limits))); err != nil {
		return 0, err
	}
	line, err := windows.UTF16PtrFromString(windows.ComposeCommandLine(command))
	if err != nil {
		return 0, err
	}
	signal.Ignore(os.Interrupt) // the command's to answer
	// This process's own: its streams, and the control pipe that DeepSeek
	// Harness passes in the reserved fields.
	startup := windows.StartupInfoEx{ProcThreadAttributeList: attributes.List()}
	if err := windows.GetStartupInfo(&startup.StartupInfo); err != nil {
		return 0, err
	}
	startup.Cb = uint32(unsafe.Sizeof(startup))
	if startup.Desktop, err = ownDesktop(c.id); err != nil {
		return 0, fmt.Errorf("make a desktop for the command: %w", err)
	}
	var p windows.ProcessInformation
	if err := windows.CreateProcess(nil, line, nil, nil, true, windows.CREATE_SUSPENDED|windows.EXTENDED_STARTUPINFO_PRESENT, nil, nil, &startup.StartupInfo, &p); err != nil {
		return 0, fmt.Errorf("start %s: %w", command[0], err)
	}
	defer windows.CloseHandle(p.Process)
	defer windows.CloseHandle(p.Thread)
	if err := windows.AssignProcessToJobObject(job, p.Process); err != nil {
		return 0, errors.Join(err, windows.TerminateProcess(p.Process, failed))
	}
	if _, err := windows.ResumeThread(p.Thread); err != nil {
		return 0, err // closing the job ends it
	}
	if _, err := windows.WaitForSingleObject(p.Process, windows.INFINITE); err != nil {
		return 0, err
	}
	var code uint32
	if err := windows.GetExitCodeProcess(p.Process, &code); err != nil {
		return 0, err
	}
	return int(code), nil
}
