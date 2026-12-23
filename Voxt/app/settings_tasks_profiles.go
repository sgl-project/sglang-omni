package main

import (
	"os"
	"path/filepath"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// Keep website storage outside the movable/exportable task library.
func (a *app) taskMailRoot() string {
	if !a.prefs.Features.TaskComputer || !a.prefs.Features.TaskMailProfile || !filepath.IsAbs(a.homeDir) {
		return ""
	}
	return filepath.Join(a.homeDir, "Library", "Application Support", "Voxt Mail Profiles")
}

func (a *app) setMailProfile(on bool) {
	if a.tasksBusy() || !a.prefs.Features.TaskComputer || a.prefs.Features.TaskMailProfile == on {
		return
	}
	a.updateSettings(func(s *settings.Settings) { s.Features.TaskMailProfile = on })
	a.closeIdleTaskRuns()
}

func (a *app) clearMailProfiles() {
	if a.tasksBusy() || a.prefs.Features.TaskMailProfile || !filepath.IsAbs(a.homeDir) {
		return
	}
	a.clearingMailProfiles = true
	root := filepath.Join(a.homeDir, "Library", "Application Support", "Voxt Mail Profiles")
	a.async(func() {
		err := removeMailProfiles(root)
		a.post(func() {
			a.clearingMailProfiles = false
			if err != nil {
				a.showNotice(sessionNotice{text: i18n.T("Couldn’t remove mailbox data. Close task browser windows and try again.")})
				return
			}
			a.showNotice(sessionNotice{text: i18n.T("Voxt mailbox data removed."), info: true})
		})
	})
}

func removeMailProfiles(root string) error {
	return removeBrowserProfiles(root, []string{"chrome-gmail", "chrome-outlook", "edge-gmail", "edge-outlook"})
}

func removeBrowserProfiles(root string, names []string) error {
	st, err := os.Lstat(root)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	if !st.IsDir() {
		return os.ErrInvalid
	}
	var dirs []string
	for _, name := range names {
		dir := filepath.Join(root, name)
		st, err := os.Lstat(dir)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil || !st.IsDir() {
			return os.ErrInvalid
		}
		if _, err := os.Lstat(filepath.Join(dir, "SingletonLock")); !os.IsNotExist(err) {
			return os.ErrExist
		}
		dirs = append(dirs, dir)
	}
	for _, dir := range dirs {
		if err := os.RemoveAll(dir); err != nil {
			return err
		}
	}
	return nil
}
