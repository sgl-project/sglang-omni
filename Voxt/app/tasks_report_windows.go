package main

import (
	"context"
	"encoding/binary"
	"net"
	"slices"
	"strconv"
	"unsafe"

	"golang.org/x/sys/windows"
)

var procGetExtendedTcpTable = windows.NewLazySystemDLL("iphlpapi.dll").NewProc("GetExtendedTcpTable")

// listeningSockets are the TCP listeners of pids, from Windows' TCP
// tables, IPv4's and IPv6's.
func listeningSockets(_ context.Context, pids []int) ([]tcpListener, error) {
	var listeners []tcpListener
	for _, family := range []uint32{windows.AF_INET, windows.AF_INET6} {
		table, err := tcpListeners(family)
		if err != nil {
			return nil, err
		}
		for _, l := range table {
			if slices.Contains(pids, l.pid) {
				listeners = append(listeners, l)
			}
		}
	}
	return listeners, nil
}

// tcpListeners reads TCP_TABLE_OWNER_PID_LISTENER of one family.
func tcpListeners(family uint32) ([]tcpListener, error) {
	const ownerPIDListener = 3 // TCP_TABLE_OWNER_PID_LISTENER
	size := uint32(16 << 10)
	for {
		buf := make([]byte, size)
		r, _, _ := procGetExtendedTcpTable.Call(uintptr(unsafe.Pointer(&buf[0])), uintptr(unsafe.Pointer(&size)), 0, uintptr(family), ownerPIDListener, 0)
		if r == uintptr(windows.ERROR_INSUFFICIENT_BUFFER) {
			continue
		}
		if r != 0 {
			return nil, windows.Errno(r)
		}
		return parseTCPTable(buf, family), nil
	}
}

// parseTCPTable reads MIB_TCPTABLE_OWNER_PID (rows of state, local address
// and port, remote address and port, pid) or its IPv6 form.
func parseTCPTable(buf []byte, family uint32) []tcpListener {
	count := int(binary.LittleEndian.Uint32(buf))
	rowSize, offset := 24, 4
	if family == windows.AF_INET6 {
		rowSize = 56
	}
	var out []tcpListener
	for i := 0; i < count && offset+(i+1)*rowSize <= len(buf); i++ {
		row := buf[offset+i*rowSize : offset+(i+1)*rowSize]
		var addr net.IP
		var portAt, pidAt int
		if family == windows.AF_INET {
			// state, local addr, local port, remote addr, remote port, pid
			addr, portAt, pidAt = net.IP(row[4:8]), 8, 20
		} else {
			// local addr, scope, local port, remote addr, scope, remote port, state, pid
			addr, portAt, pidAt = net.IP(row[0:16]), 20, 52
		}
		port := int(row[portAt])<<8 | int(row[portAt+1]) // network order in the low two bytes
		host := addr.String()
		switch {
		case addr.IsUnspecified():
			host = "*"
		case family == windows.AF_INET6:
			host = "[" + host + "]"
		}
		out = append(out, tcpListener{pid: int(binary.LittleEndian.Uint32(row[pidAt:])), host: host, port: strconv.Itoa(port)})
	}
	return out
}
