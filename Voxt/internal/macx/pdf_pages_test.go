package macx

import (
	"slices"
	"testing"
)

func TestPDFPictures(t *testing.T) {
	const page = "A page with a normal text layer."
	for name, tc := range map[string]struct {
		texts []string
		want  []bool
	}{
		"text":                  {[]string{page, page}, []bool{false, false}},
		"text with a cover":     {[]string{"Annual Report", page, page}, []bool{false, false, false}},
		"cover and one page":    {[]string{"Annual Report", page}, []bool{false, false}},
		"text with a scan":      {[]string{page, "", page}, []bool{false, true, false}},
		"scan":                  {[]string{"", ""}, []bool{true, true}},
		"scan with its numbers": {[]string{"1", "2", "3"}, []bool{true, true, true}},
		"one short page":        {[]string{"Hello"}, []bool{false}},
	} {
		if got := pdfPictures(tc.texts); !slices.Equal(got, tc.want) {
			t.Errorf("%s: %v, want %v", name, got, tc.want)
		}
	}
}
