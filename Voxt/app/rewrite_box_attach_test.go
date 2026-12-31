package main

// PDFs are read on macOS only; the tests go through that path everywhere,
// with a reader of their own.
func init() { boxTextFileExtensions = boxTextFiles(true) }

// boxAttach adds a picture that was read, as boxTake does.
func (a *app) boxAttach(data []byte, source ...string) {
	a.boxAddPicture(testBoxPicture(data, append(source, "Pasted image")[0]))
	a.boxSync()
}

func testBoxPicture(data []byte, source string) boxPicture {
	if len(data) == 0 {
		return boxPicture{}
	}
	picture, err := readBoxPicture(data, source)
	if err != nil {
		panic(err)
	}
	return picture
}
