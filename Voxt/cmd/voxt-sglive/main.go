// Command voxt-sglive sends requests to an SGLive gateway on this computer
// and prints what it does. The app uses the same client (docs/sglive.md).
package main

import (
	"bufio"
	"context"
	"crypto/rand"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive"
)

func main() {
	url := flag.String("url", "ws://127.0.0.1:8900/ws", "the gateway's WebSocket")
	flag.Usage = func() {
		fmt.Fprintln(flag.CommandLine.Output(), "voxt-sglive [-url ws://127.0.0.1:8900/ws]\nOne request a line. y or n answers the confirmation of your request, a line answers a question, stop or Ctrl-C stops the task.")
		flag.PrintDefaults()
	}
	flag.Parse()
	interrupts := make(chan os.Signal, 1)
	signal.Notify(interrupts, os.Interrupt)
	if err := run(context.Background(), *url, os.Stdin, os.Stdout, interrupts); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// run reads commands until the input ends and the last request is over. A
// request sent while a task runs replaces it. An interrupt stops the task and
// quits.
func run(ctx context.Context, url string, in io.Reader, out io.Writer, interrupts <-chan os.Signal) error {
	client, err := sglive.Dial(ctx, url, false)
	if err != nil {
		return err
	}
	defer client.Close()
	quit := make(chan struct{})
	defer close(quit)
	lines := make(chan string)
	go func() {
		defer close(lines)
		for scan := bufio.NewScanner(in); scan.Scan(); {
			select {
			case lines <- strings.TrimSpace(scan.Text()):
			case <-quit:
				return
			}
		}
	}()
	quitting := false
	var turn sglive.Turn
	for {
		if (lines == nil || quitting) && turn.Over() {
			return nil
		}
		if ask := turn.Ask; lines == nil && ask.ID != 0 { // nobody is left to answer
			turn.Ask = sglive.Ask{}
			if ask.Question {
				err = client.Stop(ctx)
			} else {
				err = client.Confirm(ctx, ask.ID, false)
			}
			if err != nil {
				return err
			}
		}
		select {
		case line, ok := <-lines:
			if !ok {
				lines = nil
				continue
			}
			if turn.Ask.Confirms() && line != "" && line != "y" && line != "n" && line != "stop" {
				// A request would decline the action.
				fmt.Fprintln(out, "answer y or n, or stop")
			} else if turn.Ask.ID == 0 && (line == "y" || line == "n") {
				// Note (Jiaxin Deng): as a request it would decline the confirmation of another client.
				fmt.Fprintln(out, "no confirmation of your request is open")
			} else if err := command(ctx, client, &turn, line); err != nil {
				return err
			}
		case <-interrupts:
			quitting = true
			if err := client.Stop(ctx); err != nil {
				return err
			}
		case e, ok := <-client.Events():
			if !ok {
				return fmt.Errorf("the gateway closed the connection: %w", client.Err())
			}
			own := turn.Live(e.Request)
			turn.Apply(e)
			print(out, e, own)
			if own && e.Type == "ended" {
				fmt.Fprintln(out, "-- ended")
			}
		}
	}
}

func command(ctx context.Context, client *sglive.Client, turn *sglive.Turn, line string) error {
	ask := turn.Ask
	switch {
	case line == "":
		return nil
	case line == "stop":
		return client.Stop(ctx)
	case ask.Confirms():
		turn.Ask = sglive.Ask{} // one answer is enough
		return client.Confirm(ctx, ask.ID, line == "y")
	case ask.Question:
		turn.Ask = sglive.Ask{}
		id := rand.Text()
		turn.Answered(id)
		return client.Answer(ctx, ask.ID, id, line)
	default:
		if turn.Over() {
			*turn = sglive.Turn{}
		}
		id := rand.Text()
		turn.Sent(id)
		return client.SendText(ctx, id, line, "", "")
	}
}

// print shows one event. own: it belongs to a request of this program.
func print(out io.Writer, e sglive.Event, own bool) {
	var detail string
	switch e.Type {
	case "task":
		detail = e.Route + ": " + e.Text
	case "action", "declined":
		detail = e.ActionText()
	case "confirm_request":
		if detail = e.ActionText(); own {
			detail += "? y or n"
		}
	case "done":
		detail = e.Answer
	case "error":
		detail = e.Message
	case "stopped":
		detail = e.Reason
	case "dictation":
		detail = map[bool]string{true: "on", false: "off"}[e.On]
	default:
		if e.Text == "" {
			return // for the page: phase, action_started and others
		}
		detail = e.Text
	}
	fmt.Fprintf(out, "%s %s\n", e.Type, detail)
}
