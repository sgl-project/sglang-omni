package chromebridge

import (
	"encoding/json"
	"errors"
	"net"
	"os"
	"path/filepath"
	"time"
)

// Account is the name of the Chrome that is connected, which stays the same
// as long as the extension is installed. It says nothing about who is signed
// in there.
func Account() (string, error) {
	r, err := control(order{Method: "status"})
	return r.Account, err
}

// Grant lets the session use pages of origin in the Chrome account until End,
// for a minute at most. The plugin must be connected already.
func Grant(session, origin, account string) error {
	_, err := control(order{Method: "grant", Session: session, Origin: origin, Account: account})
	return err
}

// End ends the grants of a session. Its pages stay open.
func End(session string) error {
	_, err := control(order{Method: "end", Session: session})
	return err
}

// Revoke ends all that a session does in Chrome, also what runs now.
func Revoke(session string) error {
	_, err := control(order{Method: "revoke", Session: session})
	return err
}

func control(o order) (r reply, err error) {
	dir, err := Dir()
	if err != nil {
		return r, err
	}
	token, err := os.ReadFile(filepath.Join(dir, controlFile))
	if err != nil {
		return r, err
	}
	o.Token = string(token)
	c, err := net.DialTimeout("unix", filepath.Join(dir, socketFile), time.Second)
	if err != nil {
		return r, err
	}
	defer c.Close()
	if err := errors.Join(c.SetDeadline(time.Now().Add(2*time.Second)), json.NewEncoder(c).Encode(o), json.NewDecoder(c).Decode(&r)); err != nil {
		return r, err
	}
	if !r.OK {
		return r, errors.New(r.Error)
	}
	return r, nil
}
