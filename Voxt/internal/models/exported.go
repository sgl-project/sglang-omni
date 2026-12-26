package models

import (
	"slices"
	"strings"
)

// withExported is catalog for system (runtime.GOOS): on Windows and Linux with
// exportedModels in place of the MLX weights of the same id. The programs
// include the draft, so there is none to add. The weights are retired, and so
// are their drafts that no other model uses, so that a user who has them can
// delete them.
func withExported(catalog []Model, system string) []Model {
	if system != "windows" && system != "linux" {
		return catalog
	}
	var out, retired []Model
	drafts := map[string]bool{}
	for _, m := range catalog {
		e, ok := exportedModels[m.ID]
		if !ok {
			out = append(out, m)
			continue
		}
		old := m
		old.ID, old.Name, old.Default, old.Needs, old.Retired = m.ID+".mlx", m.Name+" MLX", false, nil, true
		retired, drafts[m.Draft] = append(retired, old), true
		m.Name, m.Quant, m.Repo, m.Revision, m.Draft = e.Name, e.Quant, e.Repo, e.Revision, ""
		m.Files = slices.DeleteFunc(slices.Clone(e.Files), func(f File) bool {
			folder, _, nested := strings.Cut(f.Path, "/")
			return nested && folder != system
		})
		out = append(out, m)
	}
	for _, m := range out {
		if !m.Retired {
			delete(drafts, m.Draft)
		}
	}
	for i := range out {
		out[i].Retired = out[i].Retired || drafts[out[i].ID]
	}
	return append(out, retired...)
}

// exportedRepo has a branch for each of exportedModels: a model is downloaded
// and deleted by its commit, so two in the same one would go together.
const exportedRepo = "XXXXRT/executorch-asr-cuda"

// exportedModels are the speech models that NVIDIA GPUs run as ExecuTorch
// programs (examples/executorch_asr/export.py), by the id of the MLX model they
// replace. The weights are the same for every system; the programs of a system
// are in the folder of its name.
var exportedModels = map[string]Model{
	ASRAccurate: {
		Name: "Qwen3-ASR 1.7B", Quant: "6bit",
		Repo: exportedRepo, Revision: "ed615213317380feeefff4244fa0cabd309a2360",
		Files: []File{
			{"decoder.ptd", 1960628096, "29054e70c7d717ae6b6172a2f0e0a26b2d99d52af99fa2364092fba2135ef476", true},
			{"encoder.ptd", 635047680, "adf8de04ba0a7717bb8b3da65d516d7961410429b8f8eb71a11202b922b8d142", true},
			{"linux/decoder.pte", 82182024, "ad0df81638579dfd2db27f4365f7ef91748c6017dff26f289930826ac8144b76", true},
			{"linux/encoder.pte", 37864840, "c060e3bdb857bfcd83a080e39efbe22346ca7bd48e1a6d4a93091254f4e22891", true},
			{"settings.json", 193, "b453f390d87eae2f44529b2151d39c46a6fae3f9b49a95ea217b8fafdfaa690f", false},
			{"tokenizer.json", 11429653, "fe1fad59be22a41ee293363fcf95fdedbc7c93f3b49270b1d2e18bd1399a7a05", true},
			{"windows/decoder.pte", 117667405, "2b7a95c3314c7975e66501b1a504b530d6dbccd62417c48570bb9b0a515c0082", true},
			{"windows/encoder.pte", 50426272, "6c3602ec57c8b659e19c7c7d7e9430603a81971aa8e026f35702e05126bc243a", true},
		},
	},
	ASRFast: {
		Name: "Qwen3-ASR 0.6B (4bit)", Quant: "4bit",
		Repo: exportedRepo, Revision: "b1bc116bcdff31e01d2815408c33c9f33b63ecd1",
		Files: []File{
			{"decoder.ptd", 604277120, "5eb1db70b181861c0b13af4a520582570341edf984ea0cd82fe3ca23244b1097", true},
			{"encoder.ptd", 372825856, "ed1a77dcf51905948e41bd29dc3edd301e185ddca10b5e9aec8951d193cae7a5", true},
			{"linux/decoder.pte", 78797768, "927284b28ca632df6041819a9d19144ea15190b6021784e63bf6a5b90e160830", true},
			{"linux/encoder.pte", 36485760, "af0c2aca1abf600e6c6e48dd8755244aec53d745b853599bec784bb0bc204794", true},
			{"settings.json", 193, "df3bcf218b65baeb5ed8828d4c3dbb243fdafadd5619c3fe44c9f14f3032871e", false},
			{"tokenizer.json", 11429653, "fe1fad59be22a41ee293363fcf95fdedbc7c93f3b49270b1d2e18bd1399a7a05", true},
			{"windows/decoder.pte", 115631038, "d4ee1f224c228cdb9a56858cf006341c3b2773b189db574f25643ac46d4677ff", true},
			{"windows/encoder.pte", 49345696, "d20d7fc5e2373cf58b111532b400803f0704d3461e7c9922a0f0522c5d9cf29f", true},
		},
	},
	ASRMoss: {
		Name: "MOSS-Transcribe-Diarize", Quant: "6bit",
		Repo: exportedRepo, Revision: "ffb499a604c9db1d7ba8ab531d3093e5031437ec",
		Files: []File{
			{"decoder.ptd", 839735680, "8c5b497e4d1adcce9811263003c843651d700fcb2c4bc17331fac319ef8cd841", true},
			{"encoder.ptd", 624988416, "b798ae90c5e97a44a9a169cb86958367e76e9908a6d1c306cf197a151f6a8f2a", true},
			{"linux/decoder.pte", 80286280, "554a18d784e932e1890478c1fa4a076126a736393018ad0c35f5145579207c07", true},
			{"linux/encoder.pte", 91626240, "8f5c4804c6be19cd692e4abe8635fb1353f4856864720842471371597f84d5cc", true},
			{"processor_config.json", 292, "a978c2dd54a65b576c3dae4b654fe9bcbac1184c6db2df0afb2c90fcdc872ae7", false},
			{"settings.json", 280, "10f142a175f931c8591c6e5109047c7d1f334cd0c0349d447eae31a98a8335e9", false},
			{"tokenizer.json", 11423222, "bcf03774334462d6e34b5005cb11120a62275f146ee2953e68731ecdbce84fbb", true},
			{"windows/decoder.pte", 116357623, "5f6704f84d657008168d0bcf94d32eb9b2a6dd929b313f51f22e231261340b95", true},
			{"windows/encoder.pte", 135638915, "52af7218756f470dd4249aa8124e8dfa6b8d604fee202941d4c811feccf52264", true},
		},
	},
}
