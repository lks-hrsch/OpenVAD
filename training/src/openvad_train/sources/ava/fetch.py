# Copyright (c) 2026 Lukas Hirsch
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""AVA-Speech labels, and the labelled audio span cut from the AVA S3 mirror with ffmpeg."""

import concurrent.futures
import csv
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

from openvad_train.raw import TIMEOUT_S, check_hashes, download, file_hash, raw_dir, write_manifest


# ffmpeg and ffprobe take the network read/write timeout in microseconds.
RW_TIMEOUT_US = str(TIMEOUT_S * 1_000_000)

AVA_LABELS = "https://research.google.com/ava/download/ava_speech_labels_v1.csv"
AVA_FILE_LIST = "https://s3.amazonaws.com/ava-dataset/annotations/ava_file_names_trainval_v2.1.txt"
AVA_LABELS_SHA256 = "9936403f9abcb9e768d1b6889ceeadb6d6797d70c39cf9cf1062cdc2f3577377"
AVA_FILE_LIST_SHA256 = "3cc1cd1262ce727ef367c692a5505ee643bcf32dc930be90d663514fb52bbec2"
AVA_VIDEOS = "https://s3.amazonaws.com/ava-dataset/trainval"
# The labels cover the 900 s to 1800 s span of each video.
AVA_START_S = 900
AVA_DURATION_S = 900
AVA_JOBS = 4
# SHA-256 of each cut FLAC by video id. The mirror publishes none, so the first fetch records them in the manifest and
# prints them to be committed here; they then check every later fetch (as the pins of `musan` and `rirs`). The bytes
# come from ffmpeg's FLAC encoder, so a pin holds for the ffmpeg version the manifest records: another version may write
# other bytes and then fails the check, and the fix is to re-pin deliberately, not to loosen the check: delete the cut
# files and the table entries, re-run, and commit the printed block. The pins are the SHA-256 of the cuts of the first
# fetch (2026-10-31, ffmpeg 9.0.1), so valid for that ffmpeg.
AVA_AUDIO_SHA256: dict[str, str] = {
    "-5KQ66BBWC4": "d6ebbeaf9cf5e04533d6778461fab16423ace6b3fd436a60fe5b4b31b2448c48",
    "-FaXLcSFjUI": "a00d064936f9311b67cb6e8db3e2ab107757cf34fa91669f233ba268974cea28",
    "-IELREHX_js": "391c0b23526868f1d1eb6ad6db5c8afe6c02f92200b947286349f829921d1405",
    "053oq2xB3oU": "0e14ddd984a4856c4029de9131babe8c3f038c1745c40d80a4b70105d20d1ae2",
    "0f39OWEqJ24": "36d3c2ce97f5bd938597d1515b130f74d4151f4f7e7298ea387d4bbb1be4e43a",
    "1j20qq1JyX4": "51445735b9c2404f7bc5632953c405b1daae99b2078def058d826700d8b02e7c",
    "26V9UzqSguo": "2c15d6707ab71a3866f168915bea60507dcaa0930ea6d4055b2479d855a7f32d",
    "2DUITARAsWQ": "e6c24ec993e19e7530e6562a18c7d724578862c60f5bd8892eb6fd6c41d24538",
    "2PpxiG0WU18": "70c2104500cdec2e8d525c999f59d184a338c760e628bc8c3cb2014b66d2133c",
    "2bxKkUgcqpk": "d9d89fd8be2a7c83c5f42654b957e63e731715a5ab6c263d91c0faa95851df45",
    "2fwni_Kjf2M": "2294f6198732868d3c3e2f1a0a56111320494c78727759b18e882232a6a04974",
    "2qQs3Y9OJX0": "3028038e3888e5f50475ad5ac4e480373b5bb2be38ac74baa88dee8598cec1bc",
    "32HR3MnDZ8g": "d20e32ad18109102626fb74d6b18c764e9292228c11d2bf7dc249dfd971dc60f",
    "4ZpjKfu6Cl8": "f077226107fb9d30e9fac1b7f12adf4952cef59896a82532046643659ad65e98",
    "4gVsDd8PV9U": "b6b4d8fec75ff99c095d3c3e21330682209a4336badd2d2b0653b897dd0e1147",
    "55Ihr6uVIDA": "2f0c9b0c66b37959b7fafd043531c5f40c0266bdf4d5aa87c75e16d99178caee",
    "5BDj0ow5hnA": "987e38053501c36d2a258eb6c41d3acd060fbd294183390823aee3c24e7866f1",
    "5YPjcdLbs5g": "b61b9620d8c28e341e78f002052d03fbecad783fdf07a7dd00ab0f30ff1fc259",
    "5milLu-6bWI": "712492161bf7c7c816b041250a36eba44597ee736f78f88968730cabcd906514",
    "6d5u6FHvz7Q": "2ed239a69c129c2aeb2f7da7395da9857b37910018d3517b49cd76faa3e4cb01",
    "7YpF6DntOYw": "93e56402cba4954de1599bf2f6fe118ecf074c6dc6973b4a99bfb8bcee62c658",
    "7nHkh4sP5Ks": "caa154349945bb22743c481a2cf9575c67cc6c2b0831378bd0fd08d0f87d41a1",
    "8VZEwOCQ8bc": "d8495e22fb01af17fd20668aa178b9cb25cecdb5f78700543ae09e3dcd9cd7e4",
    "8aMv-ZGD4ic": "162df33b3369da2a1ce2c3f5e273fe60de6984947e250076d263eb2add19e66d",
    "8nO5FFbIAog": "d6ff9d2a602e81dc32ac93401ecef0c3e86a4592103270f4652a901e63dd38bc",
    "914yZXz-iRs": "b0a65f5346b678d10eb9e0e33a03144bf950b0dae0dbaeec020ca832b32eece9",
    "9F2voT6QWvQ": "48b699ad39709d5eeb31fd0e39012b2a940122fe3bca768df15256eef4d61681",
    "9Y_l9NsnYE0": "11d82c53d96f7c63200278f269aca80708c6c601d9075a80010ad81765f1f2ec",
    "9bK05eBt1GM": "1dc3317f48339bc7456c0e1681eca44b5d5c441fde699d9ed1ed1674b5c00c98",
    "9mLYmkonWZQ": "27ede491af183578194e90a9d98bbba54dda7cccbd2a4a4f41ccf669f07b6b42",
    "AN07xQokfiE": "84a453b22bab1a5fcd1f3bc49d5eb6956f9fecacb988aea598168e4866d0dbf0",
    "AYebXQ8eUkM": "56ca39e85e3ad7e106ffbca2d8c5d6f893562eacea8bd564e43ae5953030ffb4",
    "Ag-pXiLrd48": "fce3e2e410c517fe6bbf99d910ba16ef58958d851f1281b5a204e6b9c1f1f1a0",
    "B1MAUxpKaV8": "6d17a084defa787f86b0d9e4a49e868a9a866cadf16d5225d41c082ee30b091a",
    "BCiuXAuCKAU": "22f2ddf6b6ae99705e93b4a209baa3d194b017ea52cca62bcc07ec9f0674af2e",
    "BY3sZmvUp-0": "15feeae939fbe8c34d4998ee804c6c290daf926170cd34bbb258e9637e094e9d",
    "C25wkwAMB-w": "07a24a6dece68e72c0d05ade503d877c697e8286640fda079313b2f764974416",
    "CZ2NP8UsPuE": "3b9e0e6c41b810b2f5541a9a6babb1c3fd9d34168503157a0455d1510d5f680a",
    "CrlfWnsS7ac": "d9d656eada0540bfc6f6970c21338afa143bab5b348e4011fd7bef6092713465",
    "Db19rWN5BGo": "fff395b0147d20d26cce4841246f7fea647e68af2619e108a1322cc3286823d7",
    "Di1MG6auDYo": "469601c60629c1fea3b13dbc48bdcafce3f6731db2ca13bfc3bbb133756d1626",
    "E7JcKooKVsM": "a86c6100abe29c824e2b6af8ed852b0b7692771dd8e27834598f026c6064d193",
    "Ekwy7wzLfjc": "3b13451212eada4936994f956b484d9de67d3d0993e030c9fe1ef598f250bc81",
    "F3dPH6Xqf5M": "9eac6ee8fd3fdd7208b659ac67e243b6ac6f2e9b7530cfbfad14ce2f7bd6268c",
    "G5Yr20A5z_Q": "220ddc15a82c8e79f6bb9d8c06814b4f6f7202cc2ac1e48583bfe157d36fdd51",
    "Gvp-cj3bmIY": "c6e40feac5535b7f9e44b8895ce81c1283ee6cb36703f808270159cac3f04753",
    "HKjR70GCRPE": "4b1acb31f43b9ab93765fb2de1a0be70ff30dbedde5db33d060f0c4c64d19851",
    "HV0H6oc4Kvs": "d75cddc6a71f4cf294729ac78d1110daca00e69b9a967ab8b9f7c9d95bea7b24",
    "Hi8QeP_VPu0": "9d38f52e0a4e43750822706971eca2b3209a675385ea4f3893aad5c620303043",
    "HymKCzQJbB8": "37d3e812d9cb67b4e7813782c92c83ee737b59768d28d8f8308569f628a79bcd",
    "IKdBLciu_-A": "61311859a7dc8ce27a0bc51e72dfafceac161d667469195f0f07993f6a672265",
    "IzvOYVMltkI": "8b7ebfc02b9820fa341334d68eebe015e6f613f8446a644849f2ddb68ece0fd9",
    "J1jDc2rTJlg": "d8abd8462a3ea867eff95fa647ff1cd6159bf3c2828fc3651a622b7d12a3dada",
    "J4bt4y9ShTA": "45507a2e4468e65b3866a340578e91afc301493ed671e2b637f1f263d66c6f05",
    "JNb4nWexD0I": "97a2df08c78ef2bdef5b391b74836a845c619284ed72ea2a170e49ce7b4df979",
    "KHHgQ_Pe4cI": "6613cf28022694f68860ca611f0f076e690caa66e7d08a52024fc5111a7a773d",
    "KVq6If6ozMY": "487c634f9eb95f5bc37dc1e18b24f3d293b30bd48f0ff839c37b912d0e9e61d9",
    "KWoSGtglCms": "3faf2ae2977747c13c6e681e4c380edc8ab7b97ccfa849bc14c1ffb8e9962e63",
    "K_SpqDJnlps": "497caedbc1ac588a5e35824374fd6ab6e3eb8ed393539168fc4f9826346a32d6",
    "Kb1fduj-jdY": "b2b26fd3fe51f7be46e0333ef5570961b8418d02677af8c10f59c9f9b4634681",
    "Ksd1JQFHYWA": "f0c7d558983a066e93e9d20f9e39be704adc4b79cbe68c8ebaceea37108764cc",
    "Ma2hgTmveKQ": "2271d7da6324092b8aaffd462c8ea46f69f42a2d8dee65ed772d5783ca568e20",
    "N0Dt9i9IUNg": "66b008bb1c5325bec41abc80f04280d15471379a46ebc8f409e4a86081b5109b",
    "N1K2bEZLL_A": "f67081105b7ae025af773ad08c6f091fdf245962307c2a73281d1fc6792f07d7",
    "N5UD8FGzDek": "fdc744f603f689ebde2ae0b999cbcfcd25b73a50e85a88499596406881153850",
    "NEQ7Wpf-EtI": "689e1b4a42fadcd685ab767bc8c452a14c85384fc28d93e8eec14a070ee10ce0",
    "OGNnUvJq9RI": "c903fc0c735b906d35f9147927a94f5b72f657e69a5581f5980b45df89d8cfc7",
    "O_NYCUhZ9zw": "04da8a30ee7e4ba9c55c3848aecac32461514c1c61ef6eb13570c2429d42406a",
    "OfMdakd4bHI": "9a21664c3b2e734ee7bb36f7884bb4213937a6e9bd15b6ed0980e175a1e34664",
    "Ov0za6Xb1LM": "71d819541e9374af993d88ed4c3971a0aa89f36ef1029630d635e7bf9ffef017",
    "P60OxWahxBQ": "0c0753c1b3516a76192a92b39cd8d7695240064d60f4fee9aca2317df6f14d63",
    "P90hF2S1JzA": "7177e2da50370f586bb4d0288940fc15856ae675e8a9cf9d255b93fee3dd76f8",
    "PNZQ2UJfyQE": "7ea4db8c7afb5655da9ed1f5cab00f22d23cd45f74b786d6f9104b5c132c0ae7",
    "PmElx9ZVByw": "b2efb80b2dae241e69a041ede03e1eabdbc6b57a6ba94196e78b2db576c66ec1",
    "QCLQYnt3aMo": "054d42b33f0cdcf4503c36e22c586b1e711bd0f17c319351d2c39a318fbf0d09",
    "QMwT7DFA5O4": "5f5d4b84a9b92011150f7304f6ab1672b44dd27beacff35aed83070d0b42eff7",
    "Riu4ZKk4YdQ": "ff6e6c8685fd466fcca81ba3ae6fab98091a499993f8abc4a495155485a4043a",
    "S0tkhGJjwLA": "7bcdeb1ce33615e04f63ac62b250e9041efe27b6c59d83e25d3a439078b278bc",
    "T-Fc9ctuNVI": "d76da85b115421523da74cac1d5b9adec2dea82a98a1990388c00c820dac8795",
    "TzaVHtLXOzY": "aedc78d1fecb042dee13dd4af0b8c373b23ad25a8a368a1a7f53f2dcd85d8913",
    "UOyyTUX5Vo4": "cbca9cd3921be676d24c8c772bf28d1481a1aeeef607ccd2af430603bb6ffcf2",
    "U_WzY2k8IBM": "310fdbf78af38c9786b97282da7c7c86cc3bbb19b31affc5560d7f09ac05807c",
    "UgZFdrNT6W0": "858af06520e0597a1f20a1306ece725f6c61979f41f33f1e3837b0488fd43989",
    "UrsCy6qIGoo": "1f07d70c46b66cdba62f27ee8eecf4ffd582ba36a41ed331378aad3a7b9e785d",
    "Vmef_8MY46w": "b047f38cdfd1ec5e699b658b5077995f8d7db24dd9e185d8738f1fc48b7c1651",
    "VsYPP2I0aUQ": "6479b03f87e2879188ba82dc2c63064d6598d09d96e73400f3aaa9362e9ea987",
    "WVde9pyaHg4": "d5a300013052812df434b7c838921cb1b4f29fc6c3c74abcb936fb40d4587daa",
    "WlgxRNCHQzw": "1f0767679e5f684f4905a9e7c19c19cf3d7e974e7d6dc5a4bc64e55e9625ed3a",
    "XV_FF3WC7kA": "6cb4b517fa6014eb4756cfde5cbae76bbefa87d0409045073cbfb34d678a940b",
    "_7oWZq_s_Sk": "9c6a7e7a9d275bf69dc261ef76a4335fa623475f2e1b95cf3440c7ea31de7618",
    "_a9SWtcaNj8": "e8011cc0c9768d142f941a01cf3d094f9617dc0d2323f55fe14954fd67dfe29f",
    "_mAfwH6i90E": "928f3f03fc55f4e43cf6a3a69b6abba204776a85fc82331bb2d7e08c0b9c1c9a",
    "ax3q-RkVIt4": "0ce88741c91d1727d8fba9ae99bdecb150efea07fa1de53ff88c0db6fef3a3a3",
    "b5pRYl_djbs": "3cdb815118b54f9b1a07761b7d7c5be92b7789db25c3ff9fccfb7b85a8bb1755",
    "bhlFavrh7WU": "fcf238fd2ed00bbd43671bc4c96bcd0b1893b574473ee9f669020d414c2cf796",
    "c9pEMjPT16M": "0d7971401925e4cb3005d17594990ff928ea5c1ef3ea2c7ba5261f336da940c1",
    "cKA-qeZuH_w": "c5a3d4aec5b825a2836311cfcf279cd88f2918f4e75bb81792b86b3f6894d6c8",
    "cWYJHb25EVs": "f71b67c088b616e1ecffebe0ac1d8197f460c28ddae002078ebea8d4670aa802",
    "fD6VkIRlIRI": "2717f91993514a902d9f362bd9d9c81dd0d4e4103fc9b782f2f0412b22b8f3bf",
    "fNcxxBjEOgw": "8fce95a5e8f47fa4a2570b7700d0d92bd9f4204275cb15cadfc8e480f40683f3",
    "fpprSy6AzKk": "215167ba4bd02fb4384db87313019444498848c1eb84d746cdadb361ed39af0f",
    "g1wyIcLPbq0": "1a0ddac69431cdd4151818aea2da7a971db7f1e681dee49fe4c42f3360c09333",
    "gjdgj04FzR0": "91123c06ca54851bf004bef40fbdad7d543b9d96fa990954758b1f142995810e",
    "hHgg9WI8dTk": "56d6e63474831d5bc3f511cec8c95d65fea9cf7c5a806adf4324c7bd895774dc",
    "iSlDMboCSao": "6348fd1ff23700729790d841266bf175ac0e72be620dbd0b34d4a7c15da1f090",
    "j5jmjhGBW44": "93228f267baf0ea5d4b492ff89765f1f981301f3e6b7350d0e30f89bc5d57140",
    "jgAwJ0RqmYg": "ab4b24100d1580348ea1afa98a584d15c3d7bb03292b714500f46d1e8857b4a0",
    "jqZpiHlJUig": "62c4f95ed75c340fd5a9a6f0b86c9f6fc8431f6e2a5aa6242119bd9666901d04",
    "kMy-6RtoOVU": "8b7ad081d8bb1d696e73ced0f8df69526aef95d3fd6dac08ffd3b8eacb05586b",
    "l-jxh8gpxuY": "e27d012780a75eee5f0176211be1b6cc3b2f530df4dbf21a38f15c242c552440",
    "l2XO3tQk8lI": "b1880f8897e0af21577d3d7d36432aa73a21e4ac16feae998fd792797d9dd59a",
    "lDmLcWWBp1E": "ba449e5eebbe4d6a0d6c89413abb3da923fad3b31c436af516880f8087c35017",
    "lWXhqIAvarw": "f9fff75f8584c6c12857163555b84a7f08ea5266b91459813506f20a4f08b77b",
    "o4xQ-BEa3Ss": "7afa44aefa47ed6b669dde28fb9c558116cb580645898ee1aa8e586030129257",
    "oD_wxyTHJ2I": "3f267948790d206963e2cc5eb4368f6560434e4348f3828b29897ee0603b09c3",
    "oq_bufAhyl8": "f78c482ef326f265d8f4ae7236032919342f55cc24f0f8e8f03dd64e032de913",
    "phVLLTMzmKk": "5a6ff2dfe34c4de6a232eeb4c5050d29dc12fe780a6687f24bacd070d62b6eea",
    "phrYEKv0rmw": "bddd3864db9f70e74ac9f92ff3a5676c4ac1ffa2fb90379c9488eaad672aa08b",
    "plkJ45_-pMk": "d4150070aac6f752b6fce07fded59fcf2fe5aab607254b4d8856bd925c05f5a1",
    "qrkff49p4E4": "f82f06f9351d9628e0911ed657efd359bdf7c948ccaf81bb58aeb3085ae2fa7b",
    "qx2vAO5ofmo": "f7799262f75031a118a74a4d422ab72e20fb02629925d4875204018150acbcf5",
    "rFgb2ECMcrY": "98203d8285362e627c0eb7eb10d9b7aa0b9e497d433b79f3529b108d805e59fb",
    "rJKeqfTlAeY": "80650a3ef47e5ddec4ddcdbd19f92ce207b14b45ee5ae25a8c0ed2df1c23c0bb",
    "rUYsoIIE37A": "3afdf69da37b240fa0961621578b7afd3b7036a2ecf7ca94d22e4118f072acfe",
    "rXFlJbXyZyc": "a762c62a1b6a5fee9f2884678030de30cc008147c31a911ca36533fa334daa02",
    "rk8Xm0EAOWs": "b7fd40e9fead5997db1136ab1e90a6ba0379136f785ea890dd72daf8a9f06096",
    "sADELCyj10I": "7f42af5e6120c60de61e5433a5cbafb18eb58f22abd7925e4b51322f8923dcd2",
    "sUVhd0YTKgw": "9cb05c5ca67f6728439f4b556ade1dcddb40b0050765e608ab964d46c5d132d9",
    "skiZueh4lfY": "81336507e548a4e3d0fb5bef045abf4c265365dca4e00d2e233bec6663e30f3c",
    "t1LXrJOvPDg": "e1e4bf91c046d3d8a89634753108aedb54a4c86240320dce970e094bafc8abb9",
    "tNpZtigMc4g": "3e0f427b6935ffa522dc5e02f70044fc1b01de22eeda54bde9beb8d516ea24c9",
    "tghXjom3120": "05736e595949e232509d1d69bfe1b75d247fecef0e346fb131d9d873cf71715d",
    "tjqCzVjojCo": "3d4b6a6d795a0513f79600eb5514cea9f100999cb27767c210217972ff9db0ba",
    "tt0t_a1EDCE": "228c74d76fd2bff93c32b6bc6a0e103d13773e0929e4a043af9f92fd5ede30ee",
    "u1ltv6r14KQ": "6372fda7392f1ba06344a4868d9a38a8884c1911315ad639322768fdb4520225",
    "uNT6HrrnqPU": "e31a5fee9a2351bb9cfb95bff6e22b17d5db1d4e775b51af0f3a9b7e3091ffcb",
    "uwW0ejeosmk": "dbce22d678d0c798c85c0ad20d06b6610a9be16ae7c460c03b819c5a8d724288",
    "uzPI7FcF79U": "8152f8f09cababcdad1de23ed8aba91df2fb5236fa14c45818f125cc3e5c55ad",
    "vfjywN5CN0Y": "31ba196b9cd3f4cd1c722ae097a4f4707fd6260ff422e000da98f4865e4a0010",
    "x-6CtPWVi6E": "7743a939099301faa22c1ee88a9e672d48c8af65734353bccc4280b4bb893ecb",
    "xJmRNZVDDCY": "926dfc0426b31dcc3cf7bcd07c593704e75102d8db57c690c5f4b135a67c811d",
    "xO4ABy2iOQA": "3baa2e1ba7c36b33d90c64f7e2b26caedce9f515f8af8db18185a85d2ef50a92",
    "xmqSaQPzL1E": "2431e5909741df2b4fef0e9e94a488c954012d2d8899ef9d90532ab60ed41435",
    "xp67EC-Hvwk": "99df47393e86ef2a97d0d0fe145d897f454ad9790aaa2d91851a9b5b4cd3ab20",
    "y7ncweROe9U": "2638443f67ad1719591e58af5672b992e69e7adcf99128747043dbb84e33c2b0",
    "yMtGmGa8KZ0": "8eb28f4579b66310493591e54cffd7aee5aa475d53c099974232864b3734bef9",
    "yn9WN9lsHRE": "1bcc22bdf94c94a1e6d02893c99cf3ae8919c7ebf4459505ad45b7674a5ed03a",
    "yo-Kg2YxlZs": "7b698503c88b9b6daff59fbbc7a043f4abca28233d9e8486651bbdd171851ca2",
    "z-fsLpGHq6o": "520f1a704ab39daa12f80d7e64a388e6b782d28acffb911a002e081776dae45b",
    "zC5Fh2tTS1U": "f679de9c200f6331e16489019dc237bce04c8fc2bce4ba8b6b1df94d915070ea",
    "zR725veL-DI": "308fb4119372d8e126e4144b1e81bb902cda171c6d5bc8d3c6ca6d3dba92a0bf",
}


def ava_video_ids(labels_csv: str) -> list[str]:
    return sorted({row[0] for row in csv.reader(labels_csv.splitlines()) if row})


def ava_mirror_map(ids: list[str], file_list: str) -> tuple[dict[str, str], list[str]]:
    by_id = {name.rpartition(".")[0]: name for name in file_list.split()}
    return {i: by_id[i] for i in ids if i in by_id}, sorted(i for i in ids if i not in by_id)


def ava_ffmpeg_cmd(url: str, out: Path) -> list[str]:
    """Cut the labelled span as FLAC, keeping the source sample rate and channels."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-rw_timeout", RW_TIMEOUT_US]
    cmd = [*cmd, "-ss", str(AVA_START_S), "-i", url]
    return [*cmd, "-t", str(AVA_DURATION_S), "-vn", "-c:a", "flac", str(out)]


def require_ffmpeg() -> None:
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise RuntimeError("ffmpeg not found on PATH (need both ffmpeg and ffprobe); install it and retry")


class ShortOutputError(Exception):
    """An AVA cut that is shorter than the labelled span."""


class PinMismatchError(Exception):
    """An AVA cut whose SHA-256 differs from its pin."""


def _cause(exc: Exception) -> str:
    if isinstance(exc, ShortOutputError | PinMismatchError):
        return str(exc)
    if isinstance(exc, subprocess.CalledProcessError):
        return f"{exc.cmd[0]} exited {exc.returncode}: {' '.join((exc.stderr or '').split())}"
    return repr(exc)


def _require_full(path: Path) -> None:
    """ffmpeg exits 0 when the HTTP input ends early, so check the local file's duration."""
    probe = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]
    text = subprocess.run(probe, check=True, capture_output=True, text=True).stdout.strip()
    seconds = float(text) if text not in ("", "N/A") else 0.0
    if seconds < AVA_DURATION_S - 1:
        raise ShortOutputError(f"short output: {seconds:.1f} s")


def _ava_cut(video_id: str, name: str, audio: Path) -> tuple[str, float]:
    """Cut one video; return its audio sha256 and the container start_time."""
    url = f"{AVA_VIDEOS}/{name}"
    probe = ["ffprobe", "-v", "error", "-rw_timeout", RW_TIMEOUT_US]
    probe = [*probe, "-show_entries", "format=start_time", "-of", "csv=p=0", url]
    start = subprocess.run(probe, check=True, capture_output=True, text=True).stdout.strip()
    final = audio / f"{video_id}.flac"
    if final.exists():
        _require_full(final)  # never deleted: a short finished file is reported, not removed
    else:
        part = audio / f"{video_id}.part.flac"
        try:
            subprocess.run(ava_ffmpeg_cmd(url, part), check=True, capture_output=True, text=True)
            _require_full(part)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        part.rename(final)
    start_time = float(start) if start not in ("", "N/A") else 0.0
    if video_id in AVA_AUDIO_SHA256:
        pin = AVA_AUDIO_SHA256[video_id]
        try:
            check_hashes(final, None, pin)
        except ValueError as exc:  # the file stays: a re-cut by the same ffmpeg gives the same bytes
            raise PinMismatchError(str(exc)) from exc
        return pin, start_time
    return file_hash(final, "sha256"), start_time


def _lines(failed: Mapping[str, Exception]) -> str:
    return "\n".join(f"  {i}: {_cause(exc)}" for i, exc in failed.items())


def fetch_ava() -> None:
    require_ffmpeg()
    out = raw_dir("ava-speech")
    audio = out / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    # Leftovers of a failed run would be counted into the manifest.
    for part in audio.glob("*.part.flac"):
        part.unlink()
    labels = download(AVA_LABELS, out / Path(AVA_LABELS).name, sha256=AVA_LABELS_SHA256)
    file_list = download(AVA_FILE_LIST, out / Path(AVA_FILE_LIST).name, sha256=AVA_FILE_LIST_SHA256)
    found, missing = ava_mirror_map(ava_video_ids(labels.read_text()), file_list.read_text())
    (out / "missing.txt").write_text("".join(f"{i}\n" for i in missing))
    with concurrent.futures.ThreadPoolExecutor(AVA_JOBS) as pool:
        futures = {i: pool.submit(_ava_cut, i, name, audio) for i, name in found.items()}
        try:
            concurrent.futures.wait(futures.values())
        except KeyboardInterrupt:
            pool.shutdown(cancel_futures=True)
            raise
    results: dict[str, tuple[str, float]] = {}
    failed: dict[str, Exception] = {}
    for video_id, future in futures.items():
        try:
            results[video_id] = future.result()
        except (subprocess.CalledProcessError, OSError, ShortOutputError, PinMismatchError) as exc:
            failed[video_id] = exc
    if failed:
        missed = {i: e for i, e in failed.items() if isinstance(e, PinMismatchError)}
        broken = {i: e for i, e in failed.items() if i not in missed}
        blocks = []
        if broken:
            blocks.append(f"AVA-Speech: ffmpeg/ffprobe failed for {len(broken)} videos:\n{_lines(broken)}")
        if missed:
            hint = (
                f"To re-pin deliberately (another ffmpeg may write other bytes), delete these files in {audio} "
                "and their entries in AVA_AUDIO_SHA256, re-run and commit the printed block."
            )
            blocks.append(f"AVA-Speech: {len(missed)} cuts do not match their pin:\n{_lines(missed)}\n{hint}")
        raise RuntimeError("\n".join(blocks))
    unpinned = sorted(i for i in results if i not in AVA_AUDIO_SHA256)
    ffmpeg_version = subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True)
    info = {
        "dataset": "ava-speech",
        "use": "benchmark only (ADR 0020)",
        "ffmpeg": ffmpeg_version.stdout.splitlines()[0],
        "licence": "labels CC BY 4.0; audio copyright of the YouTube uploaders, not redistributable",
        "offset_s": AVA_START_S,
        "offset_note": f"t_audio = t_label - {AVA_START_S}",
        "videos": len(found),
        "unpinned": len(unpinned),  # their hashes are those of the first fetch, not yet checked against a pin
        "missing": len(missing),
        "sources": [
            {"url": AVA_LABELS, "sha256": file_hash(labels, "sha256")},
            {"url": AVA_FILE_LIST, "sha256": file_hash(file_list, "sha256")},
        ],
        "audio": {
            i: {"sha256": sha, **({"start_time": start} if start else {})} for i, (sha, start) in results.items()
        },
    }
    write_manifest(out, info)
    if unpinned:
        print(
            f"AVA-Speech: {len(unpinned)} of {len(found)} videos have no pin yet; commit the first fetch's SHA-256 "
            "hashes to AVA_AUDIO_SHA256 in sources/ava/fetch.py:"
        )
        print("\n".join(f'    "{i}": "{results[i][0]}",' for i in unpinned))
