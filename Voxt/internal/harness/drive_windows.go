package harness

import (
	"path/filepath"
	"strings"
	"sync"

	"golang.org/x/sys/windows"
	"golang.org/x/sys/windows/registry"
)

// Commands of a task see its folder as a drive (internal/taskcommand).
// Conversations in one folder share it.
var drives struct {
	sync.Mutex
	open map[string]*taskDrive // by folder
}

type taskDrive struct {
	letter string
	uses   int
}

// openDrive returns the drive of dir, such as "V:", and what gives it back.
// If no letter is free, it is "", and the plugin refuses commands.
func openDrive(dir string) (string, func()) {
	dir = filepath.Clean(dir)
	key := strings.ToLower(dir)
	drives.Lock()
	defer drives.Unlock()
	d := drives.open[key]
	if d == nil {
		letter, mine := makeDrive(dir)
		if !mine {
			return letter, func() {}
		}
		d = &taskDrive{letter: letter}
		if drives.open == nil {
			drives.open = make(map[string]*taskDrive)
		}
		drives.open[key] = d
	}
	d.uses++
	return d.letter, sync.OnceFunc(func() {
		drives.Lock()
		defer drives.Unlock()
		if d.uses--; d.uses == 0 {
			delete(drives.open, key)
			// A drive that stays is found again below. It ends when the user signs out.
			_ = defineDrive(windows.DDD_REMOVE_DEFINITION|windows.DDD_EXACT_MATCH_ON_REMOVE, d.letter, dir)
		}
	})
}

// makeDrive finds or makes a drive that begins at dir. One that is there was
// left by a Voxt that was killed, or is the user's: mine is false.
func makeDrive(dir string) (letter string, mine bool) {
	free := ""
	for c := 'Z'; c > 'C'; c-- {
		letter := string(c) + ":"
		name, err := windows.UTF16PtrFromString(letter)
		if err != nil {
			return "", false
		}
		var target [windows.MAX_LONG_PATH]uint16
		if _, err := windows.QueryDosDevice(name, &target[0], uint32(len(target))); err == nil {
			if strings.EqualFold(windows.UTF16ToString(target[:]), `\??\`+dir) {
				return letter, false
			}
			continue
		}
		// A network drive that is not connected now keeps its letter.
		if k, err := registry.OpenKey(registry.CURRENT_USER, `Network\`+string(c), registry.QUERY_VALUE); err == nil {
			_ = k.Close()
			continue
		}
		if free == "" {
			free = letter
		}
	}
	if free == "" || defineDrive(0, free, dir) != nil {
		return "", false
	}
	return free, true
}

func defineDrive(flags uint32, letter, dir string) error {
	name, err := windows.UTF16PtrFromString(letter)
	if err != nil {
		return err
	}
	target, err := windows.UTF16PtrFromString(dir)
	if err != nil {
		return err
	}
	return windows.DefineDosDevice(flags|windows.DDD_NO_BROADCAST_SYSTEM, name, target)
}
