package models

import (
	"slices"
	"strings"
)

// withExported is catalog for system (runtime.GOOS): on Windows and Linux with
// exportedModels in place of the MLX weights of the same id. The programs
// include the draft and the tokenizer, so there is none to add. The weights are
// retired, and so are Qwen3-ASR 1.7B's of 6 bits, which its programs have as
// well, and the drafts that no other model uses, so that a user who has them
// can delete them.
func withExported(catalog []Model, system string) []Model {
	if system != "windows" && system != "linux" {
		return catalog
	}
	var out, retired []Model
	drafts := map[string]bool{}
	for _, m := range catalog {
		e, ok := exportedModels[m.ID]
		if !ok {
			if m.ID == ASRQwen6bit {
				m.Retired, drafts[m.Draft] = true, true
			}
			out = append(out, m)
			continue
		}
		old := m
		old.ID, old.Name, old.Default, old.Needs, old.Retired = m.ID+replacedSuffix, m.Name+" MLX", false, nil, true
		retired, drafts[m.Draft] = append(retired, old), true
		m.Name, m.Quant, m.Repo, m.Revision, m.Draft = e.Name, e.Quant, e.Repo, e.Revision, ""
		m.Needs = slices.DeleteFunc(slices.Clone(m.Needs), func(id string) bool { return id == AuxWhisperLarge })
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
	ASRWhisperTurbo: {
		Name: "Whisper Large v3 Turbo", Quant: "bf16",
		Repo: exportedRepo, Revision: "59ea554d1c7a0329751edb352a438f44b02faeb7",
		Files: []File{
			{"generation_config.json", 3772, "cce11bfe3aaa6ae9e072ea2637caaec8795e68d9b67e655a5af16ee509681a4c", false},
			{"linux/model.pte", 51148768, "3112c1a457d52f72a2c59d3e6ee6f6e7ff13b21ad206e6d19397b0af4c619b00", true},
			{"merges.txt", 493869, "2df2990a395e35e8dfbc7511e08c12d56018d8d04691e0133e5d63b21e154dc6", false},
			{"model.ptd", 1624130432, "5b640c870b0638b631598945d171513c59ca85c49fb38b1652bc6a6c386a8965", true},
			{"settings.json", 56, "4821d16a9667465a26f48b4393615389a6f053e0e1f966156931316cb23d8d41", false},
			{"tokenizer_config.json", 282843, "844b642c73a91359722f47b35705f7174686df33d252695d8572cf9ac03a6389", false},
			{"vocab.json", 1036558, "e2aa043ef015641d363d8288e7c241c85e36a5c761fb303598e0710233344387", false},
			{"windows/model.pte", 95284487, "fdec7c45909130cee9d33ff944826c8e9eb424c18c750447c787aceaf0831055", true},
		},
	},
	ASRParakeet: {
		Name: "Parakeet TDT 0.6B v3", Quant: "bf16",
		Repo: exportedRepo, Revision: "ea5669aad89576ded1f17365c281a790d4488782",
		Files: []File{
			{"linux/model.pte", 33920824, "cf799be4aae0e37606214e2e22e9ebc6db79fc5ae5f7c9bdb59f8a4dd1e9fbcf", true},
			{"model.ptd", 1290567520, "7517633c60c524ec4cc478274351df7d1203a6d5ef91181bcd0e9be710849901", true},
			{"settings.json", 115808, "c487917991f86980f2a63aea4125f37b96b583f2f4c120b930d490baab3ed157", false},
			{"windows/model.pte", 63504050, "c9f449860bbbecea1e5dedeec49440464448b368ba4231ba481f19a4cfdcc473", true},
		},
	},
	ASRSenseVoice: {
		Name: "SenseVoice Small", Quant: "bf16",
		Repo: exportedRepo, Revision: "bff1325facc3f1c632670b0ef39916dce84b2e12",
		Files: []File{
			{"chn_jpn_yue_eng_ko_spectok.bpe.model", 377341, "aa87f86064c3730d799ddf7af3c04659151102cba548bce325cf06ba4da4e6a8", true},
			{"linux/model.pte", 19408416, "4393fb47032b486471f6444b7de90e5b059809aa8b92e9b29686df29a4820ab8", true},
			{"model.ptd", 473546816, "1710bf7e21e440b8dc0bde9af02297aa2bb39899761433bc23e2753bca34fa7f", true},
			{"settings.json", 47, "cfa8fdea1428ddf136602f3c7f183adbef0b3d6f76bc221048acb43874a4ca86", false},
			{"windows/model.pte", 34535785, "17806d5bcdb9858476d47e41c3b8b5b14cdb4569aaef8e4ad93993a10d4c35be", true},
		},
	},
	ASRCohere: {
		Name: "Cohere Transcribe 03-2026", Quant: "bf16",
		Repo: exportedRepo, Revision: "eecff263143829b28d98badc399fd5aa45875710",
		Files: []File{
			{"linux/model.pte", 61061416, "43c813db451b7cad2a58d896e7da6a917f833a7be521a1c2db34939ee1d43073", true},
			{"model.ptd", 4107148288, "740b9e5c4de6e60ddf4bc9a728a18354fdb13d3ad16720341025ae68e3d0b628", true},
			{"settings.json", 77, "66953b1e7f6a54ed5b43056c5637e3191ccba0f239e24de26fcb23832f95eda2", false},
			{"tokenizer.model", 492827, "6d21e6a83b2d0d3e1241a7817e4bef8eb63bcb7cfe4a2675af9a35ff3bbf0e14", true},
			{"tokenizer_config.json", 48141, "0dfeb3eeba07bccaa1b4bf78f3135ad3059acf8d18f681675832b285ac0035b0", false},
			{"windows/model.pte", 106232571, "d305c20e91b14540c0b8c79ec665fcfc4bf43b39bdc302b56d563323e9553df8", true},
		},
	},
	ASRNemotron: {
		Name: "Nemotron 3.5 ASR 0.6B", Quant: "bf16",
		Repo: exportedRepo, Revision: "87ae55ef64f6b5f846449eaf85adb15da6a356be",
		Files: []File{
			{"linux/model.pte", 59321832, "69390da36c9e36cbca1e0f9c5dcb946071c5790668cee51321419943d21dd2c1", true},
			{"model.ptd", 1278268744, "9b1567105e83e8f65bdc70f2132e3fd0cd673e3428398e7fc35036179c68f77d", true},
			{"settings.json", 153745, "d366e1b02f732f54246cfc6865058d258e7d4a51dfe3c16abdb761aaddafb5e3", false},
			{"windows/model.pte", 103831951, "fa352d4f0d1af3118f8c5c1e29f20030de48b519fec095cdcda81f0ffb93b40a", true},
		},
	},
}
