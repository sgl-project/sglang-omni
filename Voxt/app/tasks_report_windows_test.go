package main

import (
	"net"
	"os"
	"slices"
	"strconv"
	"testing"
)

// A service's listener is found by its process, as lsof finds it on a Mac,
// so an answer's localhost link names it.
func TestListeningSocketsOnWindows(t *testing.T) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	port := strconv.Itoa(l.Addr().(*net.TCPAddr).Port)
	listeners, err := listeningSockets(t.Context(), []int{os.Getpid()})
	if err != nil || !slices.Contains(listeners, tcpListener{pid: os.Getpid(), host: "127.0.0.1", port: port}) {
		t.Fatalf("%+v, %v", listeners, err)
	}
	if urls := reportedServiceURLs("Open http://localhost:"+port+"/ now", listeners); urls[os.Getpid()] != "http://localhost:"+port {
		t.Fatalf("%v", urls)
	}
	if listeners, _ := listeningSockets(t.Context(), []int{999999}); len(listeners) != 0 {
		t.Fatalf("another process: %+v", listeners)
	}
}
