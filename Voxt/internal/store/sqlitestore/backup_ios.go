//go:build ios && cgo

package sqlitestore

/*
#cgo CFLAGS: -O2 -std=c11
#cgo LDFLAGS: -lsqlite3

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sqlite3.h>

static uintptr_t voxt_ios_sqlite_backup_symbol(const char *name) {
	static const struct {
		const char *name;
		uintptr_t addr;
	} table[] = {
		{"sqlite3_open_v2", (uintptr_t)sqlite3_open_v2},
		{"sqlite3_close_v2", (uintptr_t)sqlite3_close_v2},
		{"sqlite3_backup_init", (uintptr_t)sqlite3_backup_init},
		{"sqlite3_backup_step", (uintptr_t)sqlite3_backup_step},
		{"sqlite3_backup_finish", (uintptr_t)sqlite3_backup_finish},
	};
	for (size_t i = 0; i < sizeof(table) / sizeof(table[0]); i++) {
		if (strcmp(table[i].name, name) == 0) {
			return table[i].addr;
		}
	}
	return 0;
}
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// openBackupSymbols resolves SQLite's backup entry points from the statically linked
// Apple SDK -lsqlite3 table, matching third_party/mygo/plugins/sqlite/ffi_ios.go
// with zero dlopen calls and no bundled dynamic library.
func openBackupSymbols() (func(string) (uintptr, error), func(), error) {
	sym := func(name string) (uintptr, error) {
		cs := C.CString(name)
		defer C.free(unsafe.Pointer(cs))
		addr := uintptr(C.voxt_ios_sqlite_backup_symbol(cs))
		if addr == 0 {
			return 0, fmt.Errorf("missing static sqlite backup symbol %q", name)
		}
		return addr, nil
	}
	return sym, func() {}, nil
}
