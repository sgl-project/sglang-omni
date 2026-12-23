package main

import (
	"os"
	"os/exec"
	"path/filepath"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

var taskSites = map[string]string{
	"YouTube": "www.youtube.com", "GitHub": "github.com", "X": "x.com", "LinkedIn": "www.linkedin.com",
}

func (a *app) taskSiteRoot() string {
	if !a.prefs.Features.TaskComputer || !filepath.IsAbs(a.homeDir) {
		return ""
	}
	return filepath.Join(a.homeDir, "Library", "Application Support", "Voxt Site Profiles")
}

func savedTaskSitesAt(root string) map[string]bool {
	if root == "" {
		return nil
	}
	sites := map[string]bool{}
	for name, host := range taskSites {
		for _, prefix := range []string{"chrome-", "edge-"} {
			if st, err := os.Lstat(filepath.Join(root, prefix+host)); err == nil && st.IsDir() {
				sites[name] = true
			}
		}
	}
	return sites
}

// Only Settings can create these profiles. Manual login has no debugging pipe.
func (a *app) manageTaskSite(name string, remove bool) {
	root := a.taskSiteRoot()
	host := taskSites[name]
	if root == "" || host == "" || a.tasksBusy() {
		return
	}
	a.clearingMailProfiles = true
	a.async(func() {
		err := manageSiteProfile(root, host, remove)
		sites := savedTaskSitesAt(root)
		a.post(func() {
			a.clearingMailProfiles = false
			a.savedTaskSites = sites
			if err != nil {
				a.showNotice(sessionNotice{text: i18n.T("Couldn’t update the %s profile. Check that Chrome or Edge is installed and close any Voxt window for this site.", name)})
			} else if remove {
				a.showNotice(sessionNotice{text: i18n.T("Removed local Voxt data for %s.", name), info: true})
			}
		})
	})
}

func manageSiteProfile(root, host string, remove bool) error {
	if remove {
		return removeBrowserProfiles(root, []string{"chrome-" + host, "edge-" + host})
	}
	for _, browser := range []struct{ app, engine string }{{"Google Chrome", "chrome"}, {"Microsoft Edge", "edge"}} {
		program := filepath.Join("/Applications", browser.app+".app", "Contents", "MacOS", browser.app)
		if st, err := os.Lstat(program); err != nil || !st.Mode().IsRegular() || st.Mode()&0111 == 0 {
			continue
		}
		dir := filepath.Join(root, browser.engine+"-"+host)
		for _, path := range []string{root, dir} {
			if err := os.Mkdir(path, 0700); err != nil && !os.IsExist(err) {
				return err
			}
			if st, err := os.Lstat(path); err != nil || !st.IsDir() || st.Mode().Perm()&0077 != 0 {
				return os.ErrPermission
			}
		}
		if _, err := os.Lstat(filepath.Join(dir, "SingletonLock")); !os.IsNotExist(err) {
			return os.ErrExist
		}
		cmd := exec.Command(program, "--user-data-dir="+dir, "--no-first-run", "--no-default-browser-check", "--disable-sync", "--disable-extensions", "--disable-background-mode", "https://"+host+"/")
		if err := cmd.Start(); err != nil {
			return err
		}
		go func() { _ = cmd.Wait() /* The user owns the sign-in window after launch. */ }()
		return nil
	}
	return os.ErrNotExist
}
