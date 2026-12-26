//go:build ios && cgo && (arm64 || amd64)

package sqlite

/*
#cgo CFLAGS: -O2 -std=c11
#cgo LDFLAGS: -lsqlite3

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "native/sqlite.c"

static uintptr_t mygo_sqlite_static_symbol(const char *name) {
	static const struct {
		const char *name;
		uintptr_t addr;
	} table[] = {
		{"mygo_sqlite_abi_version", (uintptr_t)mygo_sqlite_abi_version},
		{"sqlite3_open_v2", (uintptr_t)sqlite3_open_v2},
		{"sqlite3_close_v2", (uintptr_t)sqlite3_close_v2},
		{"sqlite3_errmsg", (uintptr_t)sqlite3_errmsg},
		{"sqlite3_extended_errcode", (uintptr_t)sqlite3_extended_errcode},
		{"sqlite3_extended_result_codes", (uintptr_t)sqlite3_extended_result_codes},
		{"sqlite3_libversion", (uintptr_t)sqlite3_libversion},
		{"sqlite3_threadsafe", (uintptr_t)sqlite3_threadsafe},
		{"mygo_sqlite_prepare", (uintptr_t)mygo_sqlite_prepare},
		{"sqlite3_prepare_v2", (uintptr_t)sqlite3_prepare_v2},
		{"sqlite3_step", (uintptr_t)sqlite3_step},
		{"sqlite3_finalize", (uintptr_t)sqlite3_finalize},
		{"sqlite3_bind_parameter_count", (uintptr_t)sqlite3_bind_parameter_count},
		{"sqlite3_bind_null", (uintptr_t)sqlite3_bind_null},
		{"sqlite3_bind_int64", (uintptr_t)sqlite3_bind_int64},
		{"mygo_sqlite_bind_double_bits", (uintptr_t)mygo_sqlite_bind_double_bits},
		{"sqlite3_bind_text", (uintptr_t)sqlite3_bind_text},
		{"sqlite3_bind_blob", (uintptr_t)sqlite3_bind_blob},
		{"sqlite3_column_count", (uintptr_t)sqlite3_column_count},
		{"sqlite3_column_name", (uintptr_t)sqlite3_column_name},
		{"sqlite3_column_type", (uintptr_t)sqlite3_column_type},
		{"sqlite3_column_int64", (uintptr_t)sqlite3_column_int64},
		{"mygo_sqlite_column_double_bits", (uintptr_t)mygo_sqlite_column_double_bits},
		{"sqlite3_column_text", (uintptr_t)sqlite3_column_text},
		{"sqlite3_column_blob", (uintptr_t)sqlite3_column_blob},
		{"sqlite3_column_bytes", (uintptr_t)sqlite3_column_bytes},
		{"sqlite3_changes64", (uintptr_t)sqlite3_changes64},
		{"sqlite3_total_changes64", (uintptr_t)sqlite3_total_changes64},
		{"sqlite3_last_insert_rowid", (uintptr_t)sqlite3_last_insert_rowid},
		{"sqlite3_get_autocommit", (uintptr_t)sqlite3_get_autocommit},
		{"mygo_sqlite_operation_new", (uintptr_t)mygo_sqlite_operation_new},
		{"mygo_sqlite_operation_cancel", (uintptr_t)mygo_sqlite_operation_cancel},
		{"mygo_sqlite_operation_start", (uintptr_t)mygo_sqlite_operation_start},
		{"mygo_sqlite_operation_end", (uintptr_t)mygo_sqlite_operation_end},
		{"sqlite3_free", (uintptr_t)sqlite3_free},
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

	"github.com/ebitengine/purego"
)

const (
	supported      = true
	builtinLibrary = true
)

func openLibrary(string) (uintptr, error) { return 1, nil }

func librarySymbol(_ uintptr, name string) (uintptr, error) {
	cs := C.CString(name)
	defer C.free(unsafe.Pointer(cs))
	addr := uintptr(C.mygo_sqlite_static_symbol(cs))
	if addr == 0 {
		return 0, fmt.Errorf("missing static sqlite symbol %q", name)
	}
	return addr, nil
}

func closeLibrary(uintptr) {}

//go:uintptrescapes
func call(fn uintptr, args ...uintptr) uintptr {
	r, _, _ := purego.SyscallN(fn, args...)
	return r
}
