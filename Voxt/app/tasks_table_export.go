package main

import (
	"encoding/csv"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

func (a *app) copyTaskTable(rows [][]string) { a.copyFeatureText(taskTableText(rows)) }

func (a *app) exportTaskTable(rows [][]string) {
	chooseHistoryFile(a, "voxt-table.csv", func(dst string) {
		if !strings.EqualFold(filepath.Ext(dst), ".csv") {
			a.toast(i18n.T("Choose a .csv file."))
			return
		}
		a.async(func() {
			err := writeTaskTable(dst, rows)
			a.post(func() {
				if err != nil {
					a.toast(i18n.T("Could not export CSV: %v", err))
					return
				}
				a.toast(i18n.T("Exported table to %s", filepath.Base(dst)))
			})
		})
	})
}

// Save the entire table, including offscreen rows. Never let a spreadsheet
// interpret model-provided expressions as formulas.
func writeTaskTable(dst string, rows [][]string) error {
	f, err := os.CreateTemp(filepath.Dir(dst), ".voxt-table-*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, err = f.WriteString("\uFEFF")
	w := csv.NewWriter(f)
	w.UseCRLF = true
	for _, row := range rows {
		if err != nil {
			break
		}
		err = w.Write(taskTableCells(row))
	}
	w.Flush()
	if err == nil {
		err = w.Error()
	}
	if e := f.Close(); err == nil {
		err = e
	}
	if err != nil {
		return err
	}
	return os.Rename(f.Name(), dst)
}

var safeSignedDecimal = regexp.MustCompile(`^[+-][0-9]+(?:\.[0-9]+)?%?$`)

func taskTableCells(row []string) []string {
	cells := make([]string, len(row))
	for i, v := range row {
		s := strings.TrimSpace(strings.TrimLeft(v, "\uFEFF"))
		if strings.IndexAny(s, "=+-@＝＋－＠") == 0 && !safeSignedDecimal.MatchString(s) {
			v = "'" + v
		}
		cells[i] = v
	}
	return cells
}

func taskTableText(rows [][]string) string {
	var out strings.Builder
	w := csv.NewWriter(&out)
	w.Comma = '\t'
	for _, row := range rows {
		_ = w.Write(taskTableCells(row))
	}
	w.Flush()
	return strings.TrimSuffix(out.String(), "\n")
}
