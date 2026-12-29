package compose

import (
	"embed"
	"fmt"
	"io/fs"
	"strings"
)

//go:embed templates
var templates embed.FS

func template(set, name string) string {
	b, err := templates.ReadFile("templates/" + set + "/" + name + ".txt")
	if err != nil {
		panic(fmt.Sprintf("compose: no template %s/%s", set, name))
	}
	return strings.TrimRight(string(b), "\n")
}

// template is the request's own rules: with OnDevice, templates/local's where it has them.
func (in Input) template(set, name string) string {
	if _, err := fs.Stat(templates, "templates/local/"+set+"/"+name+".txt"); in.OnDevice && err == nil {
		return template("local/"+set, name)
	}
	return template(set, name)
}
