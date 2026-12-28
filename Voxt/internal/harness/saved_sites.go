package harness

import (
	"encoding/json"
	"errors"
	"log"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"
)

// SavedSite is a sign-in kept in a Chrome profile of its own. One without an
// ID was left by an earlier Voxt: no task uses it, but it can be forgotten.
type SavedSite struct {
	Name  string   `json:"-"`
	ID    string   `json:"id"`
	Hosts []string `json:"hosts"`
}

// ErrSiteBusy: a task's Chrome has the profile open.
var ErrSiteBusy = errors.New("the saved sign-in is in use")

const siteFile = "voxt-site.json"

var (
	siteName = regexp.MustCompile(`^[a-z0-9-]+(\.[a-z0-9-]+)+$`)
	siteID   = regexp.MustCompile(`^[\w-]{8,64}$`)
)

func openTaskBrowser() (*os.Root, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return nil, err
	}
	return os.OpenRoot(filepath.Join(home, "Library", "Application Support", "Voxt", "TaskBrowser"))
}

func readSite(root *os.Root, name string) (site SavedSite) {
	site.Name = name
	if data, err := root.ReadFile(filepath.Join(name, siteFile)); err != nil || json.Unmarshal(data, &site) != nil || !siteID.MatchString(site.ID) {
		return SavedSite{Name: name}
	}
	return site
}

// SavedSites are the profiles on this Mac, by name.
func SavedSites() ([]SavedSite, error) {
	root, err := openTaskBrowser()
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	} else if err != nil {
		return nil, err
	}
	defer root.Close()
	dir, err := root.Open(".")
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	entries, err := dir.ReadDir(-1)
	var sites []SavedSite
	for _, e := range entries {
		if e.IsDir() && siteName.MatchString(e.Name()) {
			sites = append(sites, readSite(root, e.Name()))
		}
	}
	slices.SortFunc(sites, func(a, b SavedSite) int { return strings.Compare(a.Name, b.Name) })
	return sites, err
}

// RememberSite lets later tasks use the profile name for hosts, besides those
// it has. A host stays with the site that had it first.
func RememberSite(name, id string, hosts []string) error {
	if !siteName.MatchString(name) || !siteID.MatchString(id) {
		return errors.New("not a site that can be saved")
	}
	sites, err := SavedSites()
	if err != nil {
		return err
	}
	site, others := SavedSite{ID: id}, map[string]bool{}
	for _, s := range sites {
		if s.Name != name {
			for _, host := range s.Hosts {
				others[host] = true
			}
		} else if s.ID != "" && s.ID != id {
			return errors.New("another sign-in is saved for this site")
		} else {
			site.Hosts = s.Hosts
		}
	}
	for _, host := range hosts {
		if siteName.MatchString(host) && !others[host] && !slices.Contains(site.Hosts, host) {
			site.Hosts = append(site.Hosts, host)
		}
	}
	data, err := json.Marshal(site)
	if err != nil {
		return err
	}
	root, err := openTaskBrowser()
	if err != nil {
		return err
	}
	defer root.Close()
	path := filepath.Join(name, siteFile)
	if err := root.WriteFile(path+".new", data, 0o600); err != nil {
		return err
	}
	return root.Rename(path+".new", path)
}

// ForgetSite removes the profile name with all it holds. The site itself does
// not learn of it. The plugin takes the same lock for as long as Chrome runs.
func ForgetSite(name string) error {
	if !siteName.MatchString(name) {
		return errors.New("not a saved site")
	}
	root, err := openTaskBrowser()
	if err != nil {
		return err
	}
	defer root.Close()
	lock, err := root.OpenFile(name+".lock", os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return err
	}
	defer lock.Close()
	if tryLock(lock) != nil {
		return ErrSiteBusy
	}
	// Chrome can outlive the task that started it. Its lock names the process.
	owner, _ := root.Readlink(filepath.Join(name, "SingletonLock"))
	if pid, _ := strconv.Atoi(owner[strings.LastIndex(owner, "-")+1:]); pid > 0 {
		if err := signal(pid, 0); err == nil || errors.Is(err, os.ErrPermission) {
			return ErrSiteBusy
		}
	}
	// Without this file no task uses what a failure below would leave.
	if err := root.Remove(filepath.Join(name, siteFile)); err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if err := root.RemoveAll(name); err != nil {
		return err
	}
	return root.Remove(name + ".lock")
}

// signIn is a sign-in that the user wants kept, until its step ends.
type signIn struct {
	step Step
	site SavedSite
}

const notKept = "once:" // before the ID of a profile that goes with the browser

// offersToKeep reports whether the ask starts a sign-in that is not saved yet.
func (a Ask) offersToKeep() bool {
	return a.Op == "sign_in" && a.Stage == "ask" && strings.HasPrefix(a.Account, notKept)
}

func (a Ask) host() string {
	u, err := url.Parse(a.Origin)
	if err != nil {
		return "" // takeFacts lets none through
	}
	return u.Hostname()
}

// remember tells the plugin to keep the profile of the sign-in step asks for.
func (s *Session) remember(step Step) bool {
	got, err := s.p.send(time.Second, map[string]string{"method": "remember", "agent": step.sessionID, "call": step.ID})
	return err == nil && got.OK
}

// endSignIn saves a sign-in once its step has worked.
func (s *Session) endSignIn(step Step) {
	in := s.signIn
	if in == nil || step.ID == "" || step.ID != in.step.ID || step.sessionID != in.step.sessionID {
		return
	}
	s.signIn = nil
	if !step.Failed {
		keepSite(in.site)
	}
}

// keepHost lets later tasks use a saved sign-in at another site of the same
// service: the user saw that this one uses it, and allowed more than a step.
func (s *Session) keepHost(a Ask) {
	if a.Op != "open" && a.Op != "read" || a.Account == "" || strings.HasPrefix(a.Account, notKept) {
		return
	}
	sites, _ := SavedSites() // none: nothing to add to
	for _, site := range sites {
		if site.ID == a.Account {
			site.Hosts = []string{a.host()}
			keepSite(site)
		}
	}
}

// keepSite saves what the user agreed to. A failure costs only another sign-in.
func keepSite(site SavedSite) {
	if err := RememberSite(site.Name, site.ID, site.Hosts); err != nil {
		log.Printf("tasks: could not save a sign-in: %v", err)
	}
}
