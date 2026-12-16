package main

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"log"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/coder/websocket"
	"github.com/coder/websocket/wsjson"
)

const (
	retryEvery = 2 * time.Second
	sendWait   = 10 * time.Second
	maxMessage = 16 << 20
)

// pingEvery finds a connection that went without a word, as when the
// network changes.
var pingEvery = 10 * time.Second

// line is something said in the conversation. At counts them, and only
// grows.
type line struct {
	At   int    `json:"at"`
	Role string `json:"role"` // "user" or "assistant"
	Text string `json:"text"`
}

// A start_review order requires screen confirmation even after a reconnect.
// Orders with a Mid are sent again until "got" comes back.
// "running" names a task the server believes in: one that is not known here
// gets its "end", and nothing happens to one that is.
type order struct {
	Type         string `json:"type"`
	Mid          string `json:"mid,omitempty"`
	ID           string `json:"id"`
	Conversation string `json:"conversation"`
	Chat         []line `json:"chat"`
	PriorChat    []line `json:"prior_chat"`
	Task         string `json:"task"`
	Text         string `json:"text"`
	Question     string `json:"question"`
}

func (o order) same(other order) bool { return o.ID == other.ID }

// A cleanup report covers only processes started during this turn.
type stoppedPlan struct {
	Done  int `json:"done"`
	Total int `json:"total"`
}

// news is a message to the server: "progress", "ask", "end" or "got".
type news struct {
	Type     string       `json:"type"`
	Mid      string       `json:"mid,omitempty"`   // got: the order's
	Taken    *bool        `json:"taken,omitempty"` // got: false when the words came too late for dsh
	ID       string       `json:"id,omitempty"`
	Text     string       `json:"text"`
	Reply    bool         `json:"reply,omitempty"`    // progress: an answer to the user
	Question string       `json:"question,omitempty"` // ask
	Options  []string     `json:"options,omitempty"`  // ask
	State    string       `json:"state,omitempty"`    // end
	Shown    bool         `json:"shown,omitempty"`    // end: the page has more to read, which stays on this computer
	Cleanup  *stoppedPlan `json:"cleanup,omitempty"`
}

// Only the paired certificate is trusted, even for a connection forwarded over SSH.
func taskClient(path string) (*http.Client, error) {
	if path == "" {
		return nil, errors.New("set SGLANG_TASK_PEM to the private task pairing file")
	}
	pair, err := tls.LoadX509KeyPair(path, path)
	if err != nil {
		return nil, err
	}
	leaf, err := x509.ParseCertificate(pair.Certificate[0])
	if err != nil {
		return nil, err
	}
	roots := x509.NewCertPool()
	roots.AddCert(leaf)
	transport := &http.Transport{TLSClientConfig: &tls.Config{
		RootCAs: roots, Certificates: []tls.Certificate{pair},
	}}
	return &http.Client{Transport: transport, CheckRedirect: func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}}, nil
}

// connect keeps a connection to the server until ctx ends.
func (t *tasks) connect(ctx context.Context, address string, client *http.Client) {
	first := true // a server that stays away is told of once
	for ctx.Err() == nil {
		err := t.serve(ctx, address, client)
		if was := t.setLink(nil); was || first {
			log.Printf("not connected: %v", err)
		}
		first = false
		select {
		case <-time.After(retryEvery):
		case <-ctx.Done():
		}
	}
}

// serve takes the server's orders until the connection ends.
func (t *tasks) serve(ctx context.Context, address string, client *http.Client) error {
	raw, err := os.ReadFile(address)
	if err != nil {
		return err
	}
	server, err := parse(string(raw))
	if err != nil {
		return err
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	dialing, dialed := context.WithTimeout(ctx, 15*time.Second)
	defer dialed()
	c, _, err := websocket.Dial(dialing, server.String(), &websocket.DialOptions{HTTPClient: client})
	if err != nil {
		return hide(err, server)
	}
	defer c.CloseNow()
	c.SetReadLimit(maxMessage)
	log.Print("connected")
	out := make(chan news, 256)
	go func() {
		defer cancel()
		ping := time.NewTicker(pingEvery)
		defer ping.Stop()
		for {
			send := c.Ping
			select {
			case n := <-out:
				send = func(ctx context.Context) error { return wsjson.Write(ctx, c, n) }
			case <-ping.C:
			case <-ctx.Done():
				return
			}
			sending, sent := context.WithTimeout(ctx, sendWait)
			err := send(sending)
			sent()
			if err != nil {
				return
			}
		}
	}()
	t.setLink(out)
	for {
		var o order
		if err := wsjson.Read(ctx, c, &o); err != nil {
			return hide(err, server)
		}
		t.take(o)
	}
}

// parse requires TLS even on a forwarded loopback connection.
func parse(address string) (*url.URL, error) {
	u, err := url.Parse(strings.TrimRight(strings.TrimSpace(address), "/") + "/tasks")
	if err != nil {
		return nil, errors.New("the server's address cannot be read")
	}
	if u.Host == "" || u.Scheme != "https" && u.Scheme != "wss" {
		return nil, errors.New("the server's address must begin with https:// or wss://")
	}
	return u, nil
}

// hide is err without the server's address.
func hide(err error, server *url.URL) error {
	text := err.Error()
	for _, secret := range []string{server.String(), server.EscapedPath(), server.Path, server.Host} {
		text = strings.ReplaceAll(text, secret, "…")
	}
	return errors.New(text)
}
