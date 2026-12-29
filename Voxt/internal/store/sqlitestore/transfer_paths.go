package sqlitestore

import (
	"bytes"
	"context"
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"strings"

	"github.com/egoist/mygo/plugins/sqlite"
)

func rewriteJSONPaths(ctx context.Context, db *sqlite.DB, from, to, oldSep, newSep string) ([]sqlite.Statement, error) {
	rows, err := db.Query(ctx, "SELECT key,doc FROM documents")
	if err != nil {
		return nil, err
	}
	var out []sqlite.Statement
	for _, row := range rows.Values {
		var val any
		data := asBytes(row[1])
		if !jsontext.Value(data).IsValid() {
			return nil, errors.New("cannot safely rewrite malformed JSON")
		}
		dec := json.NewDecoder(bytes.NewReader(data))
		dec.UseNumber()
		if err := dec.Decode(&val); err != nil {
			return nil, err
		}
		changed := false
		var walk func(any) any
		walk = func(x any) any {
			switch v := x.(type) {
			case string:
				if v == from {
					changed = true
					return to
				}
				// Windows accepts either separator, and strings composed by
				// older clients often contain both in the same absolute path.
				if rest, ok := strings.CutPrefix(v, from); ok && (strings.HasPrefix(rest, oldSep) ||
					oldSep == "\\" && strings.HasPrefix(rest, "/")) {
					changed = true
					if oldSep == "\\" {
						rest = strings.ReplaceAll(rest, "\\", "/")
					}
					return to + strings.ReplaceAll(rest, "/", newSep)
				}
			case []any:
				for i, w := range v {
					v[i] = walk(w)
				}
			case map[string]any:
				for k, w := range v {
					v[k] = walk(w)
				}
			}
			return x
		}
		val = walk(val)
		if !changed {
			continue
		}
		doc, err := json.Marshal(val)
		if err != nil {
			return nil, err
		}
		out = append(out, sqlite.Statement{SQL: "UPDATE documents SET doc=? WHERE key=?", Args: []any{string(doc), row[0]}})
	}
	return out, nil
}
