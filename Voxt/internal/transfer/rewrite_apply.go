package transfer

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"path/filepath"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

const undoKey = "settings:rewrite-undo"

type RewriteReview struct {
	Local        string `json:"local"`
	Incoming     string `json:"incoming"`
	Token        string `json:"token"`
	ReplacesUndo bool   `json:"replacesUndo"`
}

type undoPrompt struct {
	Version int
	Before  string
	Applied string
}

func previousPrompt(data, password []byte, current string) (string, error) {
	var sealed []byte
	if len(data) > 6*maxFile || json.Unmarshal(data, &sealed) != nil {
		return "", errors.New("invalid undo record")
	}
	raw, err := unseal(sealed, password)
	if err != nil {
		return "", err
	}
	defer clear(raw)
	var u undoPrompt
	if json.Unmarshal(raw, &u, json.RejectUnknownMembers(true)) != nil || u.Version != 1 || u.Applied != current || len(u.Before) > maxPrompt || strings.ContainsRune(u.Before, 0) {
		return "", errors.New("the prompt changed after import or the undo record is invalid")
	}
	return u.Before, nil
}

// Patch the one leaf without dropping unknown settings, including numbers
// that cannot be represented as float64.
func editPrompt(raw []byte, value string) ([]byte, error) {
	type object map[string]jsontext.Value
	var root, features, rewrite object
	if json.Unmarshal(raw, &root) != nil || json.Unmarshal(root["features"], &features) != nil || json.Unmarshal(features["rewrite"], &rewrite) != nil || rewrite == nil {
		return nil, errors.New("invalid Rewrite settings")
	}
	if value == "" {
		delete(rewrite, "prompt")
	} else {
		encoded, err := json.Marshal(value)
		if err != nil {
			return nil, err
		}
		rewrite["prompt"] = encoded
	}
	var err error
	features["rewrite"], err = json.Marshal(rewrite)
	if err != nil {
		return nil, err
	}
	root["features"], err = json.Marshal(features)
	if err != nil {
		return nil, err
	}
	return json.Marshal(root)
}

// ChangeRewrite returns a review when expect is empty. The same request
// with its review token writes once. A blank path selects the local undo.
func ChangeRewrite(ctx context.Context, db, path string, password []byte, expect string) (RewriteReview, error) {
	var review RewriteReview
	local, err := ReadRewrite(ctx, db)
	if err != nil {
		return review, err
	}
	if local.databaseVersion != sqlitestore.Version() || local.settingsVersion != settings.Version || local.raw == nil {
		return review, errors.New("open this library in the current app and save settings first")
	}
	undo, _, err := sqlitestore.ReadDocument(ctx, db, undoKey)
	if err != nil {
		return review, err
	}
	review.Local = local.Prompt
	var data []byte
	if path == "" {
		if undo == nil {
			return review, errors.New("no saved Rewrite change")
		}
		review.Incoming, err = previousPrompt(undo, password, local.Prompt)
	} else {
		data, err = readRewriteFile(path)
		if err == nil {
			review.Incoming, err = decodeRewrite(data, password)
		}
		review.ReplacesUndo = undo != nil && review.Incoming != review.Local
	}
	if err != nil {
		return review, err
	}
	target, err := filepath.Abs(db)
	if err != nil {
		return review, err
	}
	// Bind both document preconditions, the destination and the exact
	// encrypted input. Re-exporting identical text requires a new review.
	h := sha256.New()
	for _, v := range [][]byte{[]byte(target), local.raw, undo, data} {
		sum := sha256.Sum256(v)
		h.Write(sum[:])
	}
	review.Token = hex.EncodeToString(h.Sum(nil))
	if expect == "" {
		return review, nil
	}
	if review.Token != expect {
		return review, errors.New("review is stale")
	}
	if review.Local == review.Incoming {
		return review, nil
	}
	after, err := editPrompt(local.raw, review.Incoming)
	if err != nil {
		return review, err
	}
	var next []byte
	if path != "" {
		raw, err := json.Marshal(undoPrompt{1, review.Local, review.Incoming})
		if err != nil {
			return review, err
		}
		defer clear(raw)
		encrypted, err := seal(raw, password)
		if err != nil {
			return review, err
		}
		next, err = json.Marshal(encrypted)
		if err != nil {
			return review, err
		}
	}
	err = sqlitestore.ChangeDocuments(ctx, db,
		sqlitestore.DocumentChange{Key: settings.Key, Before: local.raw, After: after},
		sqlitestore.DocumentChange{Key: undoKey, Before: undo, After: next})
	return review, err
}
