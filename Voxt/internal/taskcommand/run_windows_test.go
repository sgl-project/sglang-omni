package taskcommand

import (
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/registry"
)

const secret = "the private text"

// The test binary stands in for Voxt.
func TestMain(m *testing.M) {
	if len(os.Args) > 1 && os.Args[1] == Arg {
		os.Exit(Run(os.Args[2:]))
	}
	os.Exit(m.Run())
}

type fixture struct {
	dir, work, temp, private, file string
	drive                          string
	args                           []string
}

// newFixture makes a task folder and a private one in the user's folder, so
// that both have the permissions a real one gets there. Nothing else in the
// user's folder is touched.
func newFixture(t *testing.T) fixture {
	t.Helper()
	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatal(err)
	}
	// A task folder directly in the user's folder, as Voxt's own.
	work, err := os.MkdirTemp(home, "voxt-task-test-")
	if err != nil {
		t.Fatal(err)
	}
	dir, err := os.MkdirTemp(home, "voxt-private-test-")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		for _, path := range []string{work, dir} {
			if err := os.RemoveAll(path); err != nil {
				t.Error(err)
			}
		}
	})
	f := fixture{dir: dir, work: work, temp: filepath.Join(dir, "temp"), private: filepath.Join(dir, ".ssh")}
	f.file = filepath.Join(f.private, "key")
	for _, path := range []string{f.temp, f.private} {
		if err := os.Mkdir(path, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	list := filepath.Join(dir, "private.json")
	data, err := json.Marshal([]string{os.Getenv("SystemRoot"), os.Getenv("ProgramData"), os.Getenv("ProgramFiles"), os.Getenv("ProgramFiles(x86)"), f.private, filepath.Join(dir, "not there")})
	if err != nil {
		t.Fatal(err)
	}
	for path, text := range map[string]string{list: string(data), f.file: secret, filepath.Join(work, "in.txt"): "inside"} {
		if err := os.WriteFile(path, []byte(text), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	// What DeepSeek Harness does before it starts its runner.
	id := rand.IntN(1 << 29)
	writeSID, tempSID := fmt.Sprintf("S-1-4-%d-7", id), fmt.Sprintf("S-1-4-%d-8-1", id)
	allowRunner(t, work, writeSID)
	f.drive = makeDrive(t, work)
	f.args = []string{Arg, "--workspace", work, "--temp", f.temp, "--mode", "workspace-write",
		"--write-sid", writeSID, "--temp-write-sid", tempSID, "--private", list, "--drive", f.drive, "--"}
	return f
}

// makeDrive does what Voxt does when a task opens.
func makeDrive(t *testing.T, dir string) string {
	t.Helper()
	used, err := windows.GetLogicalDrives()
	if err != nil {
		t.Fatal(err)
	}
	for letter := 'Z'; letter > 'C'; letter-- {
		if used&(1<<(letter-'A')) != 0 {
			continue
		}
		drive := string(letter) + ":"
		name, err := windows.UTF16PtrFromString(drive)
		if err != nil {
			t.Fatal(err)
		}
		target, err := windows.UTF16PtrFromString(dir)
		if err != nil {
			t.Fatal(err)
		}
		if err := windows.DefineDosDevice(0, name, target); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			if err := windows.DefineDosDevice(windows.DDD_REMOVE_DEFINITION|windows.DDD_EXACT_MATCH_ON_REMOVE, name, target); err != nil {
				t.Error(err)
			}
		})
		return drive
	}
	t.Fatal("no drive letter is free")
	return ""
}

func allowRunner(t *testing.T, dir, sid string) {
	t.Helper()
	id, err := windows.StringToSid(sid)
	if err != nil {
		t.Fatal(err)
	}
	sd, err := windows.GetNamedSecurityInfo(dir, windows.SE_FILE_OBJECT, windows.DACL_SECURITY_INFORMATION)
	if err != nil {
		t.Fatal(err)
	}
	old, _, err := sd.DACL()
	if err != nil {
		t.Fatal(err)
	}
	acl, err := windows.ACLFromEntries([]windows.EXPLICIT_ACCESS{{
		AccessPermissions: windows.FILE_GENERIC_WRITE | windows.DELETE, AccessMode: windows.GRANT_ACCESS, Inheritance: windows.SUB_CONTAINERS_AND_OBJECTS_INHERIT,
		Trustee: windows.TRUSTEE{TrusteeForm: windows.TRUSTEE_IS_SID, TrusteeValue: windows.TrusteeValueFromSID(id)},
	}}, old)
	if err != nil {
		t.Fatal(err)
	}
	low, err := windows.SecurityDescriptorFromString("S:(ML;OICI;NW;;;LW)")
	if err != nil {
		t.Fatal(err)
	}
	label, _, err := low.SACL()
	if err != nil {
		t.Fatal(err)
	}
	if err := windows.SetNamedSecurityInfo(dir, windows.SE_FILE_OBJECT, windows.DACL_SECURITY_INFORMATION|windows.LABEL_SECURITY_INFORMATION, nil, nil, acl, label); err != nil {
		t.Fatal(err)
	}
}

func (f fixture) command(t *testing.T, command ...string) *exec.Cmd {
	t.Helper()
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command(self, append(append([]string{}, f.args...), command...)...)
	cmd.Dir = f.work
	cmd.Env = slices.DeleteFunc(os.Environ(), func(v string) bool { // DeepSeek Harness does not pass it on
		return strings.HasPrefix(strings.ToLower(v), "programfiles(x86)=")
	})
	return cmd
}

func powershell(script string) []string {
	path := filepath.Join(os.Getenv("SystemRoot"), "System32", "WindowsPowerShell", "v1.0", "powershell.exe")
	return []string{path, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script}
}

func permissions(t *testing.T, path string) string {
	t.Helper()
	sd, err := windows.GetNamedSecurityInfo(path, windows.SE_FILE_OBJECT, windows.OWNER_SECURITY_INFORMATION|windows.DACL_SECURITY_INFORMATION|windows.LABEL_SECURITY_INFORMATION)
	if err != nil {
		t.Fatal(err)
	}
	return sd.String()
}

func TestCommandCannotReadPrivateFiles(t *testing.T) {
	f := newFixture(t)
	link := filepath.Join(f.work, "link")
	if out, err := exec.Command("cmd", "/c", "mklink", "/J", link, f.private).CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	before := []string{permissions(t, f.private), permissions(t, f.file), permissions(t, f.dir), permissions(t, filepath.Dir(f.dir))}
	for name, command := range map[string][]string{
		"cmd":           {"cmd", "/c", "type", f.file},
		"PowerShell":    powershell("Get-Content -LiteralPath '" + f.file + "'"),
		"a link":        {"cmd", "/c", "type", filepath.Join(link, "key")},
		"a program's":   powershell("cmd /c type '" + f.file + "'"),
		"the long path": powershell(`[IO.File]::ReadAllText('\\?\` + f.file + "')"),
		"a copy":        {"cmd", "/c", "copy", f.file, "copy.txt", "&", "type", "copy.txt"},
	} {
		// The same command does read it without the protection.
		plain := exec.Command(command[0], command[1:]...)
		plain.Dir = f.work
		// The text tells whether it was read. Programs differ in what they return.
		if out, _ := plain.CombinedOutput(); !strings.Contains(string(out), secret) {
			t.Errorf("%s: the check itself does not read the file: %s", name, out)
		}
		_ = os.Remove(filepath.Join(f.work, "copy.txt"))    // made by "a copy" only
		out, _ := f.command(t, command...).CombinedOutput() // it fails: only the text counts
		if strings.Contains(string(out), secret) {
			t.Errorf("%s read the private file", name)
		}
	}
	for _, name := range []string{"key", "copy.txt"} {
		if data, err := os.ReadFile(filepath.Join(f.work, name)); err == nil && strings.Contains(string(data), secret) {
			t.Errorf("%s holds the private text", name)
		}
	}
	for i, path := range []string{f.private, f.file, f.dir, filepath.Dir(f.dir)} {
		if now := permissions(t, path); now != before[i] {
			t.Errorf("the permissions of %s changed:\n%s\n%s", path, before[i], now)
		}
	}
}

// What the user can open and a private folder does not cover.
func TestCommandCannotReachTheUsersThings(t *testing.T) {
	f, other := newFixture(t), newFixture(t)
	if out, err := other.command(t, "cmd", "/c", "echo ran").CombinedOutput(); err != nil { // its folder lets its commands in
		t.Fatalf("%v: %s", err, out)
	}
	notes := filepath.Join(other.work, "notes.txt")
	shared := filepath.Join(f.dir, "shared.txt") // every user may read it, as most files on another drive
	for _, path := range []string{notes, shared} {
		if err := os.WriteFile(path, []byte(secret), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if out, err := exec.Command("icacls", shared, "/grant", "*S-1-5-32-545:(R)").CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	const path = `Software\VoxtTaskCommandTest`
	key, _, err := registry.CreateKey(registry.CURRENT_USER, path, registry.ALL_ACCESS)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := errors.Join(key.Close(), registry.DeleteKey(registry.CURRENT_USER, path)); err != nil {
			t.Error(err)
		}
	})
	if err := key.SetStringValue("password", secret); err != nil {
		t.Fatal(err)
	}
	for name, command := range map[string][]string{
		"another task's file":     {"cmd", "/c", "type", notes},
		"a file all users read":   {"cmd", "/c", "type", shared},
		"the user's registry":     {"reg", "query", `HKCU\` + path},
		"the same, by PowerShell": powershell(`(Get-ItemProperty 'HKCU:\` + path + `').password`),
	} {
		if out, err := exec.Command(command[0], command[1:]...).CombinedOutput(); err != nil || !strings.Contains(string(out), secret) {
			t.Errorf("%s: the check itself does not read it: %v: %s", name, err, out)
		}
		out, _ := f.command(t, command...).CombinedOutput() // it fails: only the text counts
		if strings.Contains(string(out), secret) {
			t.Errorf("the command read %s", name)
		}
	}
	_ = f.command(t, "reg", "add", `HKCU\`+path, "/v", "written", "/d", "x", "/f").Run() // the value tells
	if _, _, err := key.GetStringValue("written"); !errors.Is(err, registry.ErrNotExist) {
		t.Errorf("the command wrote the user's registry: %v", err)
	}
	// The clipboard and the screen belong to the window station.
	script := `Add-Type -Name U -Namespace W -MemberDefinition '[DllImport("user32.dll")] public static extern IntPtr GetProcessWindowStation();` +
		` [DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern bool GetUserObjectInformation(IntPtr h, int i, System.Text.StringBuilder s, int n, out int m);';` +
		` $s = New-Object Text.StringBuilder 256; $n = 0; [W.U]::GetUserObjectInformation([W.U]::GetProcessWindowStation(), 2, $s, 512, [ref]$n); "station=$s"`
	if out, err := f.command(t, powershell(script)...).CombinedOutput(); err != nil || !strings.Contains(string(out), "True") || strings.Contains(string(out), "WinSta0") {
		t.Errorf("the command's window station: %v: %s", err, out)
	}
}

func TestCommandWorksInItsFolder(t *testing.T) {
	f := newFixture(t)
	works := func(f fixture) {
		t.Helper()
		out, err := f.command(t, powershell("$ErrorActionPreference = 'Stop'; Get-Content in.txt; Get-Content '"+filepath.Join(f.work, "in.txt")+"'; "+
			"New-Item -ItemType Directory sub | Out-Null; Set-Location sub; 'made' > new.txt; Get-Content ..\\sub\\new.txt; "+
			"$t = New-TemporaryFile; 'kept' > $t; cmd /c type $t; Split-Path $t; Remove-Item $t; "+
			"Compress-Archive new.txt a.zip; Test-Path a.zip; "+
			"powershell -NoProfile -Command '(Get-Location).Path'; Set-Location ..; Remove-Item -Recurse -Force sub; Test-Path sub")...).CombinedOutput()
		want := strings.Join([]string{"inside", "inside", "made", "kept", f.drive + `\`, "True", f.drive + `\sub`, "False"}, "\r\n")
		if err != nil || strings.TrimSpace(strings.TrimPrefix(string(out), "\ufeff")) != want {
			t.Fatalf("%v: %q, want %q", err, out, want)
		}
	}
	works(f)
	once := permissions(t, f.work)
	err := f.command(t, "cmd", "/c", "exit", "3").Run()
	if exit, ok := err.(*exec.ExitError); !ok || exit.ExitCode() != 3 {
		t.Errorf("exit code 3 became %v", err)
	}
	if now := permissions(t, f.work); now != once {
		t.Errorf("a second command changed the task folder's permissions:\n%s\n%s", once, now)
	}
	shared, err := os.MkdirTemp(os.Getenv("ProgramData"), "voxt-shared-test-") // every user may add files there
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(shared) }) // at worst an empty folder
	for _, dir := range []string{f.dir, shared} {
		outside := filepath.Join(dir, "outside.txt")
		_ = f.command(t, "cmd", "/c", "echo x>"+outside).Run() // the file tells
		if _, err := os.Stat(outside); err == nil {
			t.Errorf("the command wrote %s", outside)
		}
	}
	// A folder deeper in the user's, such as one in Documents.
	deep := newFixture(t)
	id := deep.args[8]
	deep.work = filepath.Join(deep.dir, "documents", "it's a task")
	if err := os.MkdirAll(deep.work, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(deep.work, "in.txt"), []byte("inside"), 0o600); err != nil {
		t.Fatal(err)
	}
	allowRunner(t, deep.work, id)
	deep.drive = makeDrive(t, deep.work)
	deep.args[2], deep.args[14] = deep.work, deep.drive
	out, err := deep.command(t, powershell("Get-Content in.txt; (Get-Location).Path; 'x' > made.txt; Test-Path made.txt")...).CombinedOutput()
	if got := strings.Fields(string(out)); err != nil || strings.Join(got, " ") != "inside "+deep.drive+`\ True` {
		t.Errorf("in %s: %v: %s", deep.work, err, out)
	}
}

func TestCommandDoesNotRunInDoubt(t *testing.T) {
	refused := func(t *testing.T, f fixture, want string) {
		t.Helper()
		out, err := f.command(t, "cmd", "/c", "echo ran").CombinedOutput()
		exit, ok := err.(*exec.ExitError)
		if !ok || exit.ExitCode() != failed || !strings.HasPrefix(string(out), "windows-acl-run: ") || !strings.Contains(string(out), want) || strings.Contains(string(out), "ran\r") {
			t.Errorf("%v: %s", err, out)
		}
	}
	t.Run("every container may read a private folder", func(t *testing.T) {
		f := newFixture(t)
		if out, err := exec.Command("icacls", f.private, "/grant", "*S-1-15-2-1:(RX)").CombinedOutput(); err != nil {
			t.Fatalf("%v: %s", err, out)
		}
		refused(t, f, "could read the private folder")
	})
	t.Run("the drive is another folder", func(t *testing.T) {
		f := newFixture(t)
		f.args[14] = makeDrive(t, f.dir)
		refused(t, f, "is not the task folder")
	})
	t.Run("the command starts outside the task folder", func(t *testing.T) {
		f := newFixture(t)
		f.work = f.dir
		refused(t, f, "outside the task folder")
	})
	t.Run("the task folder holds a private folder", func(t *testing.T) {
		f := newFixture(t)
		before := permissions(t, f.file)
		f.args[2], f.work = strings.ToUpper(f.dir), f.dir
		refused(t, f, "holds the private folder")
		if now := permissions(t, f.file); now != before {
			t.Errorf("the private file's permissions changed:\n%s\n%s", before, now)
		}
	})
	t.Run("no list of private folders", func(t *testing.T) {
		f := newFixture(t)
		f.args[12] = filepath.Join(f.dir, "missing.json")
		refused(t, f, "missing.json")
	})
}

func TestStopEndsTheCommand(t *testing.T) {
	f := newFixture(t)
	cmd := f.command(t, powershell("$PID; Start-Sleep 60")...)
	out, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 32)
	n, err := out.Read(buf)
	if err != nil {
		t.Fatal(err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(buf[:n])))
	if err != nil {
		t.Fatal(err)
	}
	h, err := windows.OpenProcess(windows.SYNCHRONIZE, false, uint32(pid))
	if err != nil {
		t.Fatal(err)
	}
	defer windows.CloseHandle(h)
	if err := cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	if event, err := windows.WaitForSingleObject(h, 5000); err != nil || event != windows.WAIT_OBJECT_0 {
		t.Errorf("the command still runs: %v %v", event, err)
	}
	_ = cmd.Wait() // it was killed
}
