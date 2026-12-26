import Foundation

extension Qwen3ASRANEModelStore {
    /// The commit of `repoID` that `catalog` lists.
    static let revision = "73db16ecd286293f35a1233117b4cd4886b84735"

    /// Its files as ModelDownloader reads them: size, SHA-256, and the SHA-256 of each 32 MiB range.
    static let catalog = try! ModelCatalog(data: Data(#"""
    {"version": 1, "chunkBytes": 33554432, "wholeFiles": true, "files": {
    "cai_q4m/build.json": {"bytes": 159, "sha256": "f38fc200866a6af36b5a525637c56258ab2cb477e0fb80b4682fc1c730980a3d", "chunks": ["f38fc200866a6af36b5a525637c56258ab2cb477e0fb80b4682fc1c730980a3d"]},
    "cai_q4m/chunk0.aimodel/main.hash": {"bytes": 32, "sha256": "a7dc120a65085b747a3770c928b5346ce7ef962dd695017b3e0ab1ef1e13db86", "chunks": ["a7dc120a65085b747a3770c928b5346ce7ef962dd695017b3e0ab1ef1e13db86"]},
    "cai_q4m/chunk0.aimodel/main.mlirb": {"bytes": 228221483, "sha256": "7f0ce38bbde59c8724349ded3fb56906333a638dd7e768d10748bac5b92fccc1", "chunks": [
        "478d625c4b08b795287fda9d61499e5c36343d73462348bbd91141052c97f529",
        "45310cd619aa95fb573d40c76330af10b4ed772199ebdfe7f5056db5ba57013b",
        "e9fae6bbe6437fe66e92631c7dd1042b7a43ee3e95f641ffef8247c328f4ca7f",
        "8ee01d96193c56b79461218b790f8fc108ee6410d5155b473f67d5fe8cc87a29",
        "43275274de0b8cd612f67db26cc98bcba7906b6121d6e53c5e00cf9d0a713311",
        "e16399b8e213d76ecf3572fc186af1b6918310fa71df220b39cc81bf9b633c3e",
        "9642dd151fcec8dd09c1cda18b1b84da4a800d7b279387b3ec6b5f913c941893"]},
    "cai_q4m/chunk0.aimodel/metadata.json": {"bytes": 105, "sha256": "500f1ed24c051a61e8853c5be8d0691ccaf216bb0c075f1a6648172b89ffe4d4", "chunks": ["500f1ed24c051a61e8853c5be8d0691ccaf216bb0c075f1a6648172b89ffe4d4"]},
    "cai_q4m/chunk1.aimodel/main.hash": {"bytes": 32, "sha256": "9a3feb672dd7ca8be4d9bd5384115d53a06141d83b6be81ccd8df98bff3c7d3a", "chunks": ["9a3feb672dd7ca8be4d9bd5384115d53a06141d83b6be81ccd8df98bff3c7d3a"]},
    "cai_q4m/chunk1.aimodel/main.mlirb": {"bytes": 228221492, "sha256": "d8b45001ab787d05a2cf9ded8fdcad2f3accd3a18ea2aee8a377595d95d6c6ad", "chunks": [
        "5f9d56371141d08e9deb1927ec9ad6cccf197aedeb93f1764612a3cf1fbe549e",
        "b3c01e060bc621f5aad377107c7ada101ea998726b14ad16304c38457e3377b5",
        "28c9a76d8b6280b8607dadebb4089ddf689a7163f6d9dadac6e2bcbbb07c54c3",
        "024d911a687581a81c59d4918d5bdc4ebb1fc04f35ab26c41513a86a0f0abe3e",
        "0d13446b0fa1d1f0ccdc5c01b3566d379059189d6568fc9882d9d34feb7cda1b",
        "9538b22b6da803c74951a2b3dc0084a152c3b498e0125e2b4a9b40e7c0ba02d5",
        "487db0fec2e66d09b42f0a72b250928d18c5f524b714bfc4aefc7973e5b169c4"]},
    "cai_q4m/chunk1.aimodel/metadata.json": {"bytes": 105, "sha256": "ccb6ab956c06facfaf9900fffd97dcdf79b06e4be53dec251f82b8d946931ff3", "chunks": ["ccb6ab956c06facfaf9900fffd97dcdf79b06e4be53dec251f82b8d946931ff3"]},
    "cai_q4m/chunk2.aimodel/main.hash": {"bytes": 32, "sha256": "d2fc50d4d5acb543236194ae1936af799534103f8dab5d249a8a0556fa53b173", "chunks": ["d2fc50d4d5acb543236194ae1936af799534103f8dab5d249a8a0556fa53b173"]},
    "cai_q4m/chunk2.aimodel/main.mlirb": {"bytes": 228221471, "sha256": "5ee8f771a039981519b66a421ff52d161fe6f6f5ba8d2d4fa98d5d3f203da6ac", "chunks": [
        "8db5f7bfe62c1996a36666d7f9a5fbaafe90f235ba1ed5b944d163fafca57c40",
        "ba59e3c7c71c0988d8a7322da40d7ab8d3163136933af96b7fcb51769dba2146",
        "47d10a6e22f21d84f50d3aec8f7e4101d74318532e1af792913ea420c50b00fe",
        "7e695fdc4f3aa1da9b7985fcde83a48c000860a66a6777336ca1399ef9ed1741",
        "464a1b94fd470e30ab8aee275806465b9fd09d68c557430e0bbd08186da351e3",
        "9dd95409d509145bbcfcfa9f360d077eca832f7e9f98590589b52acf28e9a0df",
        "87231551436b08f91a1be96bb40fd8625a42b9fe6a7359d6f01d7d80d0252a82"]},
    "cai_q4m/chunk2.aimodel/metadata.json": {"bytes": 105, "sha256": "5f6d631a7b34b9f4ed0978fe4932abcd8c5bb521e7ab2300afc2cc4ed19a2661", "chunks": ["5f6d631a7b34b9f4ed0978fe4932abcd8c5bb521e7ab2300afc2cc4ed19a2661"]},
    "cai_q4m/chunk3.aimodel/main.hash": {"bytes": 32, "sha256": "83071e322a78954d3cf39c0cbd5d89b387a6523175466cc1cbba71d01bd510dc", "chunks": ["83071e322a78954d3cf39c0cbd5d89b387a6523175466cc1cbba71d01bd510dc"]},
    "cai_q4m/chunk3.aimodel/main.mlirb": {"bytes": 228221478, "sha256": "0ac6855de2a4094bd375966b550a9e6f64640cd3919890091695315a276320bf", "chunks": [
        "c1864bf18dc9a97ca8d29e19382b0083b6efe0541d7acad7d6ed2ff2f85aaaf4",
        "85ba3e8c158682da7e29f9ec9bd16a318dd2c2f8749311dcd9f0b1d097281e95",
        "cc349338507d6988e29c7581482ad6dbd334385b3d33911213a8bc78ca865ed0",
        "642673a15ff36de66ebd14af63cd8b0dd48cddc44ca457c6774a9bf6a666819b",
        "6adaa2c0e3fa58d245c9c4f57548990858ca51af075645c85ee8e3e625f54346",
        "31daa25f18e850d91cc4f43362c5a5fc6ab627b5a427440114fecf31c947d8af",
        "b107fef2915dc0619bdc61552b817bf6a927db74780364fcc0d9231071b75d27"]},
    "cai_q4m/chunk3.aimodel/metadata.json": {"bytes": 105, "sha256": "78c5fa4935793c9d71ecb3a35a8b065b11f7a1e3c7183d9830f409aabe2dec9e", "chunks": ["78c5fa4935793c9d71ecb3a35a8b065b11f7a1e3c7183d9830f409aabe2dec9e"]},
    "cai_q4m/head.aimodel/main.hash": {"bytes": 32, "sha256": "38966d75b5952a3d2e6397b6f40c7a830a8883fece224a240825f14363ab138a", "chunks": ["38966d75b5952a3d2e6397b6f40c7a830a8883fece224a240825f14363ab138a"]},
    "cai_q4m/head.aimodel/main.mlirb": {"bytes": 156201366, "sha256": "20cb49202afe765641bcdd228ed612d77f35260fccf0a655d7112af08b4b99ca", "chunks": [
        "807b8bb5b36ae0a865de94d7c0196711a750e1e2585eae116a044eb2d158e2b0",
        "516daa57fef26db5c26be1100316fec1fc90a250441c261d90eebfd2f3b465af",
        "5626312036a1753d1a639a3ad391209bfbe558ed2edac8af7117a588b4530579",
        "c8c33352e22afef770d61fe780c488a6a7b6101d4bba04dc837e1cc024adcb1c",
        "d1092f2e73a0ecd62650b8a5be8b65866bdcfd5bac658c86058193e8012458fe"]},
    "cai_q4m/head.aimodel/metadata.json": {"bytes": 105, "sha256": "db5fd32669e4ebeebcd260b1829a78a59fd0e6f949c10222dc2906b470a1c6ce", "chunks": ["db5fd32669e4ebeebcd260b1829a78a59fd0e6f949c10222dc2906b470a1c6ce"]},
    "chat_template.json": {"bytes": 1161, "sha256": "75a8cfca24f00de72d796fbfed6858fc9614ef3dabd8696684cc3bc03a9c58ff", "chunks": ["75a8cfca24f00de72d796fbfed6858fc9614ef3dabd8696684cc3bc03a9c58ff"]},
    "config.json": {"bytes": 7188, "sha256": "1b76b3b6c655fc54595da025f7a96474ad9fa86363303fbdd61a7d8483ccfaf7", "chunks": ["1b76b3b6c655fc54595da025f7a96474ad9fa86363303fbdd61a7d8483ccfaf7"]},
    "e17m.aimodel/main.hash": {"bytes": 32, "sha256": "4173cdbd683570af85a4151548d0d85daec97da2ec63f9f8513282340eeaa660", "chunks": ["4173cdbd683570af85a4151548d0d85daec97da2ec63f9f8513282340eeaa660"]},
    "e17m.aimodel/main.mlirb": {"bytes": 229273483, "sha256": "9231282e6fa740a7cf1ba0d909fd0091c59e93fce16aaf2a8f1b08c262296a2f", "chunks": [
        "9053a291673a298feb70842cb3e67b47fa0243548eef0df705ef1c6ac51a2b27",
        "70e9fff2eb6dc76bf7c7b29822f2280edec704b90a441b908617ca674fb3da56",
        "3ddcbac9571b09dc12fa901b008dd0dd2a11ba35304c6dade94b8ec0e813368f",
        "377b2175545fce74301493a65534b4fff6e8be5673291e74552c8d743a1511c2",
        "84708698d8a46933381c6672d1098d2e5db3468b74397d5248f09bdbd45896da",
        "98364cd2a9016ff4fdae1f22ee3d1931216185d4120f441a3c5b1709a34c88bc",
        "99b9ce7e7a9f23d524ee44f28c29b7ba7fd687f599680f2b0234970b5a1d7af2"]},
    "e17m.aimodel/metadata.json": {"bytes": 105, "sha256": "db3efa31839b4086086e62544b38f5b6f0a6ec5ebaedcef7a415002bf889f8fa", "chunks": ["db3efa31839b4086086e62544b38f5b6f0a6ec5ebaedcef7a415002bf889f8fa"]},
    "embed.f16": {"bytes": 622329856, "sha256": "dd3ee448e5ed791fdc97385b2c68a2fc9d7d338ef1d5fa736819d591f32ff8a8", "chunks": [
        "4d039256c5ac2fd3aa9f0aa0830f0230db07c3ba802097db2ce1ba4e950efa15",
        "37c093daf7aab0d5721304066744582c6069e50dd615a087c9e3a4d3f7800cb9",
        "b164f8684a1652dc83b540e6d897593dc81af19ba3b86d2efd67bc5b284f5e62",
        "97facbe093932888edd02d4ff6b1cb2a89acdaa23d78ff2b2f8ee34b3e541530",
        "051cecbd49d16292c84b2f4bd25f0581dbc20b380b95b03a090a96e57f9f120b",
        "94f6181bf0d0fdefc8158712f9130702483b5417abcaa854c59e3f83120ccf52",
        "86f323c9036300a6097158bb1bcac2d9259c0f73e9d6dbe2fb12feaadc10fd8e",
        "bd70ab8e04ce994300f96e090216440c4fe8cfe7124425f9e737c3d21a46c3ab",
        "68124990d5c115d3d5e2bcfe505ec183ca654673034b3fa7076f19d94a8d9f35",
        "f0c3c0613a0b9832df727b7e72d63cadc9ab4bfce96495f9b5526270ffc49c28",
        "3221ee2ae1e2af512279288cdee09118fd3a8a72ded286d714feb2e0a7787408",
        "941a3330aa509695ffc93455548626cf6341e0c936faba14f55dd97800c5ec02",
        "27d009a48a6f9e46d501633c2bd0ba5dbf3efa9df4cf27e1bc54891fbc1ffe7c",
        "4ebdb7af03d9f8a957a2cc0a204fbd3624f3b00148d0d32175538d2c3327aff2",
        "f76a44a50f1b7f79a7afe0e7bce201db5e15448ef08960882b01e278cf297b82",
        "e295afd6e2ec78b5a2fa9ba017ebc304c3e72bddd045b04a19add867e398546c",
        "b41c6e22641df6fd08aa85683ed3ee9bc4c9aa44a866c3689bd7a79e609525a3",
        "0ac779b6b311a8bccb55abeb57a287a559d95d753acbb78973aa44765744291e",
        "662f13788d070babadb48390bd9c933de1f6409b2dc3409e011268f19a8133f8"]},
    "generation_config.json": {"bytes": 142, "sha256": "1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c", "chunks": ["1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c"]},
    "merges.txt": {"bytes": 1671853, "sha256": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5", "chunks": ["8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"]},
    "preprocessor_config.json": {"bytes": 330, "sha256": "45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d", "chunks": ["45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d"]},
    "tokenizer_config.json": {"bytes": 12487, "sha256": "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c", "chunks": ["4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c"]},
    "vocab.json": {"bytes": 2776833, "sha256": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910", "chunks": ["ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"]}
    }}
    """#.utf8))

    /// The version before this one (commit 68c839bf): the files of the same size are `manifest`'s. It has a Core ML encoder.
    public static let olderManifest: [FileEntry] = manifest.filter { !$0.path.hasPrefix("e17m.aimodel/") && olderSizes[$0.path] == nil }
        + olderSizes.map { FileEntry(path: $0.key, bytes: $0.value) }
    private static let olderSizes: [String: Int64] = [
        "cai_q4m/build.json": 156,
        "cai_q4m/chunk0.aimodel/main.mlirb": 220896332,
        "cai_q4m/chunk1.aimodel/main.mlirb": 220896331,
        "cai_q4m/chunk2.aimodel/main.mlirb": 220896345,
        "cai_q4m/chunk3.aimodel/main.mlirb": 220896339,
        "cai_q4m/head.aimodel/main.mlirb": 156201391,
        "e17m.mlmodelc/analytics/coremldata.bin": 243,
        "e17m.mlmodelc/coremldata.bin": 389,
        "e17m.mlmodelc/metadata.json": 2172,
        "e17m.mlmodelc/model.mil": 278170,
        "e17m.mlmodelc/weights/weight.bin": 635009280,
    ]
}
