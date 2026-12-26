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
		old.ID, old.Name, old.Default, old.Needs, old.Retired = m.ID+replacedSuffix, m.Name+" MLX", false, nil, true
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

// replacedSuffix marks the MLX weights that exported programs replace.
const replacedSuffix = ".mlx"

// Current is the id that settings keep for model id: of MLX weights that
// exported programs replace, the programs'.
func Current(id string) string { return strings.TrimSuffix(id, replacedSuffix) }

// UseSystem makes the catalogue another system's (a runtime.GOOS), for tests.
func UseSystem(system string) { catalog = withExported(macCatalog, system) }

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
		Repo: exportedRepo, Revision: "49fd06d87f713e53aa8536dacf0304f2a3196150",
		Files: []File{
			{"decoder.ptd", 1960628096, "29054e70c7d717ae6b6172a2f0e0a26b2d99d52af99fa2364092fba2135ef476", true},
			{"encoder.ptd", 635047680, "adf8de04ba0a7717bb8b3da65d516d7961410429b8f8eb71a11202b922b8d142", true},
			{"linux/decoder.pte", 106451160, "62d40ad4c0af05724cbc7068f5e7f04587c47769f95ffb9a29362a8d0ea5e751", true},
			{"linux/encoder.pte", 48514640, "662604519b57ba42f540f77ddd3db86494db7e2779e3003352571b70ee77cdf1", true},
			{"settings.json", 193, "b453f390d87eae2f44529b2151d39c46a6fae3f9b49a95ea217b8fafdfaa690f", false},
			{"tokenizer.json", 11429653, "fe1fad59be22a41ee293363fcf95fdedbc7c93f3b49270b1d2e18bd1399a7a05", true},
			{"windows/decoder.pte", 160782993, "80ef5531e509c9c7482aedf389636b8f1ddb75151a11e045c6b769306f39bbd6", true},
			{"windows/encoder.pte", 68464160, "38a376b3ff823b33bdbc217945fce1dc92f6bad677e4943635a82d40d2f1dfb1", true},
		},
	},
	ASRFast: {
		Name: "Qwen3-ASR 0.6B (4bit)", Quant: "4bit",
		Repo: exportedRepo, Revision: "0cab5bddd575143d1e69469138ffbd17216f592f",
		Files: []File{
			{"decoder.ptd", 604277120, "5eb1db70b181861c0b13af4a520582570341edf984ea0cd82fe3ca23244b1097", true},
			{"encoder.ptd", 372825856, "ed1a77dcf51905948e41bd29dc3edd301e185ddca10b5e9aec8951d193cae7a5", true},
			{"linux/decoder.pte", 102360456, "e958ac72fe333cfa8ab58b816b4e2eac4d8c710819588a1a610ec1535cd9703c", true},
			{"linux/encoder.pte", 46836552, "7102e56543d16a3d23a236e7e91f961aeb8d696b02148c0e845bff0c65b3abfb", true},
			{"settings.json", 193, "df3bcf218b65baeb5ed8828d4c3dbb243fdafadd5619c3fe44c9f14f3032871e", false},
			{"tokenizer.json", 11429653, "fe1fad59be22a41ee293363fcf95fdedbc7c93f3b49270b1d2e18bd1399a7a05", true},
			{"windows/decoder.pte", 157816316, "5c18632ae39fc5b0dcefe7bf385633eb15fbc53ef767832faa959ee74f57031e", true},
			{"windows/encoder.pte", 67061024, "cc24d158323eca25b9586175b7fed244d59651c9358b53e009becf93ca5f6ce9", true},
		},
	},
	ASRMoss: {
		Name: "MOSS-Transcribe-Diarize", Quant: "6bit",
		Repo: exportedRepo, Revision: "4fa53fd4594b0732eaa9eba6ddd3b51b6615f71a",
		Files: []File{
			{"decoder.ptd", 839735680, "8c5b497e4d1adcce9811263003c843651d700fcb2c4bc17331fac319ef8cd841", true},
			{"encoder.ptd", 624988416, "b798ae90c5e97a44a9a169cb86958367e76e9908a6d1c306cf197a151f6a8f2a", true},
			{"linux/decoder.pte", 103323584, "b65a320b47f2f11ca78cfdf747740a47b8010a323a74aaf1c058fab2a997e2ee", true},
			{"linux/encoder.pte", 119589576, "0cf543b1e22b62cd52b661cc885176f671f31a12a5246f9f7beaf707ecdfc3ce", true},
			{"processor_config.json", 292, "a978c2dd54a65b576c3dae4b654fe9bcbac1184c6db2df0afb2c90fcdc872ae7", false},
			{"settings.json", 280, "10f142a175f931c8591c6e5109047c7d1f334cd0c0349d447eae31a98a8335e9", false},
			{"tokenizer.json", 11423222, "bcf03774334462d6e34b5005cb11120a62275f146ee2953e68731ecdbce84fbb", true},
			{"windows/decoder.pte", 158010487, "ceaf7e0b4870015a3bc7cfb7f4901c6fcb0ce48bc45c29a9f5e89ed29aa2f51a", true},
			{"windows/encoder.pte", 185787651, "631d361bb234962dd6e7add147b2bc07ad3afe8b2a368b62dc08d827a07f3021", true},
		},
	},
}
