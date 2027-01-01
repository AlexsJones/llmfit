# Changelog

## [1.1.29](https://github.com/AlexsJones/llmfit/compare/v1.1.28...v1.1.29) (2027-01-01)


### Features

* catch uncensored models by Hugging Face tag and more name markers ([#1442](https://github.com/AlexsJones/llmfit/issues/1442)) ([173960e](https://github.com/AlexsJones/llmfit/commit/173960e573d427eeec591b7b85abcc68ddb0c52c))
* **tui:** export the shown list as CSV ([#1529](https://github.com/AlexsJones/llmfit/issues/1529)) ([28ca2e6](https://github.com/AlexsJones/llmfit/commit/28ca2e61c5d7414e3f265fdfb0f0a53afa009267))
* **tui:** show Hugging Face downloads in the model list ([#1497](https://github.com/AlexsJones/llmfit/issues/1497)) ([7e01d7c](https://github.com/AlexsJones/llmfit/commit/7e01d7c92eebeab8cd460c63003f2eec167e85f8)), closes [#1473](https://github.com/AlexsJones/llmfit/issues/1473)


### Bug Fixes

* **cli:** size fit concurrency for the requested agent workload ([#1534](https://github.com/AlexsJones/llmfit/issues/1534)) ([0b97da8](https://github.com/AlexsJones/llmfit/commit/0b97da80e98d6d8e1a39d25d018c835d4d745d6d))
* **concurrency:** check inactive MoE experts against RAM at the requested quant ([#1512](https://github.com/AlexsJones/llmfit/issues/1512)) ([dafce18](https://github.com/AlexsJones/llmfit/commit/dafce18f0c030dcf5c75057989f39558a378ecee))
* **concurrency:** size each instance for the agent's full transcript ([#1513](https://github.com/AlexsJones/llmfit/issues/1513)) ([afb3cf4](https://github.com/AlexsJones/llmfit/commit/afb3cf4551d5932e69338ea62d4d9e42beeb6e52))
* **fit:** bound unrecognized unified-memory GPUs by system RAM bandwidth ([#1502](https://github.com/AlexsJones/llmfit/issues/1502)) ([0fbb1ae](https://github.com/AlexsJones/llmfit/commit/0fbb1ae1d521610623933f7fca3463d361024629))
* **hardware:** do not report the core index as the CPU name on ARM and RISC-V ([#1509](https://github.com/AlexsJones/llmfit/issues/1509)) ([4186d27](https://github.com/AlexsJones/llmfit/commit/4186d2783c6086c061b46432875b2b27aaca5675))
* **hardware:** don't take a T400 for a T4 or a Quadro M4000 for an Apple M4 ([#1514](https://github.com/AlexsJones/llmfit/issues/1514)) ([cc29f85](https://github.com/AlexsJones/llmfit/commit/cc29f85744e6ab5e64381f453fb1ea7da3f8d586))
* **hardware:** hide the RAM bandwidth source from the compiler so the copy is not a memset ([#1522](https://github.com/AlexsJones/llmfit/issues/1522)) ([224e3a6](https://github.com/AlexsJones/llmfit/commit/224e3a64fa1dd1f93b05ec78d96560a5dde86495))
* **kube:** exclude MIG slices with NVIDIA profile attributes from whole GPU counts ([#1540](https://github.com/AlexsJones/llmfit/issues/1540)) ([9f75b1a](https://github.com/AlexsJones/llmfit/commit/9f75b1a3392b0403c2e95e235cae132f2dbd5073))
* **providers:** find llama.cpp in LLAMA_CPP_PATH on Windows ([#1515](https://github.com/AlexsJones/llmfit/issues/1515)) ([65ab97c](https://github.com/AlexsJones/llmfit/commit/65ab97c78cbcaaeab1696c06c39f04ee50639981))
* **providers:** preserve scheme and path for wildcard OLLAMA_HOST ([#1545](https://github.com/AlexsJones/llmfit/issues/1545)) ([681852c](https://github.com/AlexsJones/llmfit/commit/681852c2cb3caa5c68b139edde902d8d8aa5f7ef))
* **providers:** read the port of OLLAMA_HOST as Ollama does ([#1518](https://github.com/AlexsJones/llmfit/issues/1518)) ([fe73216](https://github.com/AlexsJones/llmfit/commit/fe732161b4a3645988cc543eadeef233431ed0a7))
* **storage:** avoid float overshoot on exact SSD headroom boundaries ([#1544](https://github.com/AlexsJones/llmfit/issues/1544)) ([2281dea](https://github.com/AlexsJones/llmfit/commit/2281dea18312f6b9a04b9284f006d830016cf5eb))
* **tui:** download the GGUF quant the fit chose for llama.cpp ([#1493](https://github.com/AlexsJones/llmfit/issues/1493)) ([a9b8e62](https://github.com/AlexsJones/llmfit/commit/a9b8e621e598776d283ec3668d04e7d2351828f2))
* **tui:** only override hardware fields edited in the simulation popup ([#1520](https://github.com/AlexsJones/llmfit/issues/1520)) ([cd3b8a1](https://github.com/AlexsJones/llmfit/commit/cd3b8a1cfa915292b99a105b2766cd907ed424ef))
* **update:** don't label a model as coding for its custom_code tag ([#1519](https://github.com/AlexsJones/llmfit/issues/1519)) ([dffdd18](https://github.com/AlexsJones/llmfit/commit/dffdd18f1f2b70d761eddb9dce584d03497e45be))
* **update:** size shared experts from the expert width ([#1543](https://github.com/AlexsJones/llmfit/issues/1543)) ([2a00e62](https://github.com/AlexsJones/llmfit/commit/2a00e621cf80b38887a09e04abde6849d016699e))
* **update:** skip repos with no parameter count instead of assuming 7B ([#1526](https://github.com/AlexsJones/llmfit/issues/1526)) ([a034376](https://github.com/AlexsJones/llmfit/commit/a034376fea5c8b52f4dab95e85f261a21a9d57ae))
* use requested context for CPU-offload throughput estimates ([#1332](https://github.com/AlexsJones/llmfit/issues/1332)) ([a5692c2](https://github.com/AlexsJones/llmfit/commit/a5692c243c80f566a02ec204e6ee0da923f7c2db))

## [1.1.28](https://github.com/AlexsJones/llmfit/compare/v1.1.27...v1.1.28) (2026-12-27)


### Features

* **bench:** benchmark engines llmfit does not detect as openai_compat ([#1268](https://github.com/AlexsJones/llmfit/issues/1268)) ([50658ba](https://github.com/AlexsJones/llmfit/commit/50658babf9e3348883727e78b3a30bbd0d32a910))
* **catalog:** read weight precision and MLA KV width from model metadata ([#1477](https://github.com/AlexsJones/llmfit/issues/1477)) ([6d55e49](https://github.com/AlexsJones/llmfit/commit/6d55e49f162ee455927e0c2e3b40d3c85d2c83f2))
* **cli:** add --codes to plan and storage JSON output ([#1447](https://github.com/AlexsJones/llmfit/issues/1447)) ([1a05b85](https://github.com/AlexsJones/llmfit/commit/1a05b85f350eb9eadb96d60a0e68a447bc53503e))
* **hardware:** discrete GPUs in profiles; keep host benchmarks out of them ([#1476](https://github.com/AlexsJones/llmfit/issues/1476)) ([6246195](https://github.com/AlexsJones/llmfit/commit/6246195c417c209c11307d43adcb5bdcc01f30bd))
* **models:** add five Tenet Compact-MoE checkpoints (6–9 GB VRAM) ([#1474](https://github.com/AlexsJones/llmfit/issues/1474)) ([99d5fb1](https://github.com/AlexsJones/llmfit/commit/99d5fb155c233400f57609d9d59f5fdaf2944a58))
* **models:** add IQ4_XS and IQ3_M rungs with CPU speed handling ([#1467](https://github.com/AlexsJones/llmfit/issues/1467)) ([971dcb3](https://github.com/AlexsJones/llmfit/commit/971dcb3f626bafbb53dc847c5af275f6abd2b1d6))
* **tui:** forget a bench model that is not running with x ([#1432](https://github.com/AlexsJones/llmfit/issues/1432)) ([4a64af9](https://github.com/AlexsJones/llmfit/commit/4a64af9e55976b9a68a46d4f003eebfa0d0c1a56))
* **tui:** switch filter lists with one click ([#1501](https://github.com/AlexsJones/llmfit/issues/1501)) ([599362a](https://github.com/AlexsJones/llmfit/commit/599362a3aea17ae887f1bae967f11ef3e82b1516))


### Bug Fixes

* **bench:** correct the community submission review from [#1478](https://github.com/AlexsJones/llmfit/issues/1478) ([#1492](https://github.com/AlexsJones/llmfit/issues/1492)) ([537bcc7](https://github.com/AlexsJones/llmfit/commit/537bcc7db87e4f7ae48d3afcada32164e54e0381))
* **cluster:** size GLM-5.x KV as MLA and note pending pods, taints and unadvertised GPUs ([#1470](https://github.com/AlexsJones/llmfit/issues/1470)) ([92cd2f6](https://github.com/AlexsJones/llmfit/commit/92cd2f6798560363854d19df0aba90c157147bbd))
* **concurrency:** avoid counting a cluster split the model cannot use ([#1508](https://github.com/AlexsJones/llmfit/issues/1508)) ([63b755e](https://github.com/AlexsJones/llmfit/commit/63b755efd229c20301f873844bd41e4edaf1fbb1))
* **fit:** enforce CUDA compute capability floor for vLLM ([#1461](https://github.com/AlexsJones/llmfit/issues/1461)) ([af55b34](https://github.com/AlexsJones/llmfit/commit/af55b347d4743ab4d0143db0f6a239c95d55fad2))
* **fit:** ignore incompatible runtime overrides for native FP4 weights ([#1505](https://github.com/AlexsJones/llmfit/issues/1505)) ([6d7ca7a](https://github.com/AlexsJones/llmfit/commit/6d7ca7afea5015baee85fc25204e1810cb336c46))
* **hardware:** count identical AMD and Intel cards on Windows ([#1510](https://github.com/AlexsJones/llmfit/issues/1510)) ([055221a](https://github.com/AlexsJones/llmfit/commit/055221ae6cadc70e3a9dd513eef2ebc544cf7073))
* **hardware:** do not count an AMD integrated GPU twice when RADV has no name for it ([#1489](https://github.com/AlexsJones/llmfit/issues/1489)) ([94718c9](https://github.com/AlexsJones/llmfit/commit/94718c9fef09c33d754c427cf51f2b3eb4ef4512))
* **hardware:** keep secondary VRAM when overriding the primary GPU ([#1511](https://github.com/AlexsJones/llmfit/issues/1511)) ([9f617e7](https://github.com/AlexsJones/llmfit/commit/9f617e78c42af52521ee99d53ab0a7a45f3da742))
* **hardware:** size AMD integrated GPUs on Linux from the GTT ([#1472](https://github.com/AlexsJones/llmfit/issues/1472)) ([bdc8c3b](https://github.com/AlexsJones/llmfit/commit/bdc8c3b13132d1ec3b3622fe3187730864fae9b5))
* **hardware:** treat the Panther Lake Arc B390/B370 as an integrated GPU ([#1460](https://github.com/AlexsJones/llmfit/issues/1460)) ([dcc8fd2](https://github.com/AlexsJones/llmfit/commit/dcc8fd237246d297c8c31298ed361d29dbf16787)), closes [#1449](https://github.com/AlexsJones/llmfit/issues/1449)
* **models:** score Qwen4 and qwen4_exp checkpoints in generation parsing ([#1481](https://github.com/AlexsJones/llmfit/issues/1481)) ([b5eac19](https://github.com/AlexsJones/llmfit/commit/b5eac19909c579d7da5b40220b571e71727452fc))
* **providers:** read dot-separated and MXFP4 quant suffixes in GGUF file names ([#1490](https://github.com/AlexsJones/llmfit/issues/1490)) ([711f14b](https://github.com/AlexsJones/llmfit/commit/711f14bd611f96df6396c3f2a4ca1b24f86cc3a2))
* **runtime:** estimate Apple Silicon rows for llama.cpp under the llamacpp filter ([#1506](https://github.com/AlexsJones/llmfit/issues/1506)) ([f056852](https://github.com/AlexsJones/llmfit/commit/f05685245336c71a5704f090f89bdee9d2a62467))
* **scoring:** guard task benchmark family matching against parameter-size suffixes ([#1499](https://github.com/AlexsJones/llmfit/issues/1499)) ([8b3762a](https://github.com/AlexsJones/llmfit/commit/8b3762af1af99f42bead8554b87b50db4b736cb6))
* **scraper:** support text_config GGUF sizing, cap multi-file gguf.total, and guard hybrid SSMs ([#1466](https://github.com/AlexsJones/llmfit/issues/1466)) ([e9ca496](https://github.com/AlexsJones/llmfit/commit/e9ca496724252f3a46d55c0c8421c552b3d74eda))
* **scraper:** unblock the weekly refresh: curated targets that never land ([#1479](https://github.com/AlexsJones/llmfit/issues/1479)) ([28a429d](https://github.com/AlexsJones/llmfit/commit/28a429df5c884ea6b5607f083be74d8148c57b6a))
* **serve:** plan and storage REST/MCP send machine codes (cpu_offload, not CpuOffload) ([#1485](https://github.com/AlexsJones/llmfit/issues/1485)) ([0db5572](https://github.com/AlexsJones/llmfit/commit/0db55728f09ab986371c692cb33e72fbeffb60b5)), closes [#1444](https://github.com/AlexsJones/llmfit/issues/1444)
* **tui:** delete completed downloads via the pulled identifier and shard set ([#1498](https://github.com/AlexsJones/llmfit/issues/1498)) ([96a0093](https://github.com/AlexsJones/llmfit/commit/96a0093c638b9fd3ddf10d2c070d22f8ebed10c1))
* **tui:** dismiss filter popups when clicking outside ([#1385](https://github.com/AlexsJones/llmfit/issues/1385)) ([e03ba9d](https://github.com/AlexsJones/llmfit/commit/e03ba9db5d666ee0508cb97c52fe55e8c8d4f706))
* **tui:** keep unit tests off the user's saved state ([#1463](https://github.com/AlexsJones/llmfit/issues/1463)) ([0fa3686](https://github.com/AlexsJones/llmfit/commit/0fa3686ff9856975560f9ae2a7df3356ef564c4a))

## [1.1.27](https://github.com/AlexsJones/llmfit/compare/v1.1.26...v1.1.27) (2026-12-21)


### Features

* add uncensored model filter to fit and the TUI Filter popup ([#1390](https://github.com/AlexsJones/llmfit/issues/1390)) ([230a223](https://github.com/AlexsJones/llmfit/commit/230a2237ba1c0779884d9ba005f9b84ee94a20e4))
* **bench:** cluster context and layout-aware matching for benchmarks ([#1367](https://github.com/AlexsJones/llmfit/issues/1367)) ([3637068](https://github.com/AlexsJones/llmfit/commit/36370682325245e12b76f0c875f04b87fed13430))
* **cluster:** leave out MIG and shared GPUs in Kubernetes discovery ([#1404](https://github.com/AlexsJones/llmfit/issues/1404)) ([4539878](https://github.com/AlexsJones/llmfit/commit/4539878c10fb26acde2e3fd0ed883dd1c07e4341))
* **data:** add Whisper Tiny, Base and Small to the weekly refresh ([#1412](https://github.com/AlexsJones/llmfit/issues/1412)) ([ce21234](https://github.com/AlexsJones/llmfit/commit/ce2123427f2ac9081a04ffdae25d77109fdc9f95))
* **doctor:** show the latest release and the upgrade command ([#1440](https://github.com/AlexsJones/llmfit/issues/1440)) ([656c9a8](https://github.com/AlexsJones/llmfit/commit/656c9a8607265622b95d7158daf1da0f063023c1))
* **fit:** size memory for an agent loop with --agent-turns and --agent-turn-tokens ([#1251](https://github.com/AlexsJones/llmfit/issues/1251)) ([dc9cc6b](https://github.com/AlexsJones/llmfit/commit/dc9cc6b4a34cf28a6e8e48f81dbb854557780e11))
* **mcp:** expose kv_quant on plan_hardware ([#1445](https://github.com/AlexsJones/llmfit/issues/1445)) ([9fbcfdf](https://github.com/AlexsJones/llmfit/commit/9fbcfdfcb67557e9703fdeeef45a99831eb59e8f))
* **models:** expose vision projector availability per GGUF source ([#1408](https://github.com/AlexsJones/llmfit/issues/1408)) ([7db2777](https://github.com/AlexsJones/llmfit/commit/7db2777e2bce20d3bd5d953a4ac42d7990599043))
* **providers:** detect Rapid-MLX as an MLX runtime ([#1427](https://github.com/AlexsJones/llmfit/issues/1427)) ([1ccbe61](https://github.com/AlexsJones/llmfit/commit/1ccbe61be41e7d1df3e78b49001e38c945468b30))
* **recommend:** rank only the models a caller lists ([#1399](https://github.com/AlexsJones/llmfit/issues/1399)) ([3c73c4f](https://github.com/AlexsJones/llmfit/commit/3c73c4f8152e522850e5758372ac412332ca29b0))
* **tui:** bench models of every running provider in Inference Bench ([#1426](https://github.com/AlexsJones/llmfit/issues/1426)) ([1b4560a](https://github.com/AlexsJones/llmfit/commit/1b4560a565da49770ab65f15cb2832ae2647a0f6))
* **tui:** best trade-off marker, Trade-off filter and ranking presets ([#1458](https://github.com/AlexsJones/llmfit/issues/1458)) ([c13fe3d](https://github.com/AlexsJones/llmfit/commit/c13fe3d631ec5d31566cba3bcf4e50e968ae8627))
* **tui:** make search and filter controls responsive to terminal width ([#1421](https://github.com/AlexsJones/llmfit/issues/1421)) ([3417a62](https://github.com/AlexsJones/llmfit/commit/3417a62aede4dcb306fae97ccdf1acb1b6acd068))
* **tui:** say that cluster planning counts in entire GPUs ([#1402](https://github.com/AlexsJones/llmfit/issues/1402)) ([222f581](https://github.com/AlexsJones/llmfit/commit/222f5819736ad9b96071193e16b2b65bc7c40fb8))
* **tui:** wrap the system header to the terminal width ([#1400](https://github.com/AlexsJones/llmfit/issues/1400)) ([6b5dde2](https://github.com/AlexsJones/llmfit/commit/6b5dde2fa9f1e8fe31b6b5655e58a0f61b305377)), closes [#1379](https://github.com/AlexsJones/llmfit/issues/1379)


### Bug Fixes

* **bench:** honor explicitly supplied CLI benchmark options ([#1446](https://github.com/AlexsJones/llmfit/issues/1446)) ([e9630d6](https://github.com/AlexsJones/llmfit/commit/e9630d62420c2e54bb90d21d00ae187654f9e225))
* **bench:** request non-thinking answers for llama.cpp quality tests ([#1438](https://github.com/AlexsJones/llmfit/issues/1438)) ([63f5d1c](https://github.com/AlexsJones/llmfit/commit/63f5d1cc6a273c6b4a7453ccbc4513692c8c8fe8))
* **cli:** end the classic table quietly on a closed pipe ([#1389](https://github.com/AlexsJones/llmfit/issues/1389)) ([16cb09a](https://github.com/AlexsJones/llmfit/commit/16cb09aa6fcede08e36ad1bc1bd09ffcc1c9d175))
* **cli:** refuse --csv and --json on commands that cannot print them ([#1388](https://github.com/AlexsJones/llmfit/issues/1388)) ([c1baa5a](https://github.com/AlexsJones/llmfit/commit/c1baa5a3d17776ae63228c3fbda710e4658dd01d))
* **concurrency:** use the selected TP and PP layout for session estimates ([#1431](https://github.com/AlexsJones/llmfit/issues/1431)) ([1c92021](https://github.com/AlexsJones/llmfit/commit/1c9202138ac26ec4ca579ae86721b336e4687c6b))
* **dashboard:** try every resolved address when checking reachability ([#1223](https://github.com/AlexsJones/llmfit/issues/1223)) ([3d5dd0a](https://github.com/AlexsJones/llmfit/commit/3d5dd0a1433574eeb03aca57a030213dcea972ee))
* **download:** choose the smallest GGUF model when none fits ([#1441](https://github.com/AlexsJones/llmfit/issues/1441)) ([2be0380](https://github.com/AlexsJones/llmfit/commit/2be03802da7dab81fff0deacee893fb2b89a34be))
* **fit:** do not ask for a GPU in the MoE CPU note when there is one ([#1401](https://github.com/AlexsJones/llmfit/issues/1401)) ([ada2cc9](https://github.com/AlexsJones/llmfit/commit/ada2cc925193e6ed9afeb903cdcdf9adcea0cda8))
* **fit:** keep untied input embeddings out of the llama.cpp GPU budget ([#1428](https://github.com/AlexsJones/llmfit/issues/1428)) ([1dcdf83](https://github.com/AlexsJones/llmfit/commit/1dcdf837a3be56f122b3e16284fb50088a94f654))
* **mcp:** reject unknown recommend_models filters as tool errors ([#1397](https://github.com/AlexsJones/llmfit/issues/1397)) ([7cf4577](https://github.com/AlexsJones/llmfit/commit/7cf4577f142b071a35a489be54553e1d226b3340))
* **models:** correct Whisper Medium parameter count and F16 estimates ([#1409](https://github.com/AlexsJones/llmfit/issues/1409)) ([4f1b6ae](https://github.com/AlexsJones/llmfit/commit/4f1b6aedc903bda7033b2f30eaf351dde50cc45d))
* **models:** keep language codes declared on Hugging Face model cards ([#1410](https://github.com/AlexsJones/llmfit/issues/1410)) ([7bee58a](https://github.com/AlexsJones/llmfit/commit/7bee58a778fd5d897d64232c5eb69b337ecd787b))
* **models:** preserve catalog identity parameter count and release date ([#1350](https://github.com/AlexsJones/llmfit/issues/1350)) ([0a0524f](https://github.com/AlexsJones/llmfit/commit/0a0524f5eeef1126034054e4d272d035dd9f21a0))
* **models:** size dense weights in GiB; some verdicts move up a grade (TooTight to Marginal, Marginal to Good) ([#1450](https://github.com/AlexsJones/llmfit/issues/1450)) ([4988d50](https://github.com/AlexsJones/llmfit/commit/4988d5030241b228c66c26bf249d10d8a23659f8)), closes [#1339](https://github.com/AlexsJones/llmfit/issues/1339)
* **nix:** update flake inputs for the current Rust toolchain ([#1340](https://github.com/AlexsJones/llmfit/issues/1340)) ([6009653](https://github.com/AlexsJones/llmfit/commit/60096533dbc07f7688556cdb421bf39f19e094b8))
* **plan:** accept the quantization labels the estimator sizes ([#1418](https://github.com/AlexsJones/llmfit/issues/1418)) ([b355b4f](https://github.com/AlexsJones/llmfit/commit/b355b4f82f1c47392f836b75f33463d0898895e6))
* **plan:** check --target-tps against the speed the path reports ([#1254](https://github.com/AlexsJones/llmfit/issues/1254)) ([87cd727](https://github.com/AlexsJones/llmfit/commit/87cd7272ac508b3fbcbdaca27aadfd84bae31a45)), closes [#1253](https://github.com/AlexsJones/llmfit/issues/1253)
* **plan:** leave an untied model's input embedding out of GPU-path VRAM ([#1343](https://github.com/AlexsJones/llmfit/issues/1343)) ([bb52faa](https://github.com/AlexsJones/llmfit/commit/bb52faabb8d77af8ff503715562676bb86014579)), closes [#1339](https://github.com/AlexsJones/llmfit/issues/1339)
* **plan:** reject non-finite target TPS ([#1358](https://github.com/AlexsJones/llmfit/issues/1358)) ([cab727c](https://github.com/AlexsJones/llmfit/commit/cab727ceb8b81e62c4e8d21610504af0f239f0b5))
* **python:** locate the binary from installed package metadata ([#1386](https://github.com/AlexsJones/llmfit/issues/1386)) ([8bf9d15](https://github.com/AlexsJones/llmfit/commit/8bf9d15d8fb820e846628faf8571ddac68107ed4))
* **scraper:** keep published checkpoints free of GGUF sources ([3144e86](https://github.com/AlexsJones/llmfit/commit/3144e86c36c59e24c4c74284c240490912baab09))
* **scraper:** prevent incomplete curated catalog refreshes (carries [#1070](https://github.com/AlexsJones/llmfit/issues/1070)) ([#1248](https://github.com/AlexsJones/llmfit/issues/1248)) ([31c7231](https://github.com/AlexsJones/llmfit/commit/31c7231bd59cfe00fe6a8565e509048b2ef34765))
* **tui:** advance the animation tick on elapsed time, not event bursts ([#1407](https://github.com/AlexsJones/llmfit/issues/1407)) ([9c15fac](https://github.com/AlexsJones/llmfit/commit/9c15fac7996baafdc6471a5024e7a6ffb6209d15))
* **tui:** bench only installed Ollama tags ([#1321](https://github.com/AlexsJones/llmfit/issues/1321)) ([7a316a9](https://github.com/AlexsJones/llmfit/commit/7a316a9a56440246b1e9d384d466c2071a81b0f1))
* **tui:** use the GPU footprint in VRAM by Context ([#1429](https://github.com/AlexsJones/llmfit/issues/1429)) ([02c2866](https://github.com/AlexsJones/llmfit/commit/02c2866d474a8dc59ffc007eef70b612f57021cf))

## [1.1.26](https://github.com/AlexsJones/llmfit/compare/v1.1.25...v1.1.26) (2026-12-14)


### Features

* **cluster:** place several different models on one cluster ([#1380](https://github.com/AlexsJones/llmfit/issues/1380)) ([0f89d40](https://github.com/AlexsJones/llmfit/commit/0f89d40c83fe91223753b9d3e34841de4b829fe3))
* **tui:** Cluster Plan model picker, Tab focus and add/remove models ([#1383](https://github.com/AlexsJones/llmfit/issues/1383)) ([c9e5e0a](https://github.com/AlexsJones/llmfit/commit/c9e5e0a30913916bd3539c1f7cf15173a57c22b6))

## [1.1.25](https://github.com/AlexsJones/llmfit/compare/v1.1.24...v1.1.25) (2026-12-14)


### Features

* **cluster:** lay out replicas with --tp, --pp, --replicas and named --nodes ([#1378](https://github.com/AlexsJones/llmfit/issues/1378)) ([3febd05](https://github.com/AlexsJones/llmfit/commit/3febd05741897025d905fdc09deee32d1f1b107f))


### Bug Fixes

* **bench:** clarify prompt eval and TTFT labels ([#1290](https://github.com/AlexsJones/llmfit/issues/1290)) ([90885ee](https://github.com/AlexsJones/llmfit/commit/90885eed895efb3238752f0f02b562e353598e02))
* **download:** reject NaN, infinite and non-positive --budget values ([#1359](https://github.com/AlexsJones/llmfit/issues/1359)) ([6820c1c](https://github.com/AlexsJones/llmfit/commit/6820c1cc698018e73908f4bdd153ec77b81357e3))
* **fit:** ignore a forced runtime that cannot load MLX weights ([#1344](https://github.com/AlexsJones/llmfit/issues/1344)) ([4fe53f7](https://github.com/AlexsJones/llmfit/commit/4fe53f7ef652cb9370c5fe5c398f862b10e8b30a))
* **models:** size AutoRound-6bit and NVFP4 quants and score uncovered catalog labels ([#1328](https://github.com/AlexsJones/llmfit/issues/1328)) ([d6669ad](https://github.com/AlexsJones/llmfit/commit/d6669ad61a6d570c67c7e613d5a98b067c21b8dd))
* **ollama:** validate tags before accepting endpoint ([#1354](https://github.com/AlexsJones/llmfit/issues/1354)) ([fb7aea5](https://github.com/AlexsJones/llmfit/commit/fb7aea5ccaf9603d680e56801ed1e6b9bd7167f7))
* **providers:** keep shard sets apart when one prefix extends another ([#1369](https://github.com/AlexsJones/llmfit/issues/1369)) ([c48e5e2](https://github.com/AlexsJones/llmfit/commit/c48e5e29fe823ccd65a6fab5be1b3f83b0cd256e))
* **providers:** rank _L, _XL and IQ4_NL quants in select_best_gguf ([#1360](https://github.com/AlexsJones/llmfit/issues/1360)) ([e008d62](https://github.com/AlexsJones/llmfit/commit/e008d6248c289b1d90b23ed37567366642854091))
* **providers:** skip mmproj vision projectors when picking a GGUF to download ([#1346](https://github.com/AlexsJones/llmfit/issues/1346)) ([e1ec121](https://github.com/AlexsJones/llmfit/commit/e1ec121ff5f09f796ed135675e8229ebb77c5eff))
* **share:** keep unidentified-hardware submissions pending after a share ([#1363](https://github.com/AlexsJones/llmfit/issues/1363)) ([1a94e57](https://github.com/AlexsJones/llmfit/commit/1a94e57bffbc7c53d6f74842399e5a866c0fd2b3)), closes [#1362](https://github.com/AlexsJones/llmfit/issues/1362)
* **update:** round parsed parameter counts instead of truncating ([#1361](https://github.com/AlexsJones/llmfit/issues/1361)) ([3a20321](https://github.com/AlexsJones/llmfit/commit/3a2032174fd92d4c92765ac6255949cb1c3f3ef8))

## [1.1.24](https://github.com/AlexsJones/llmfit/compare/v1.1.23...v1.1.24) (2026-12-13)


### Bug Fixes

* **cluster:** Blackwell bandwidth, Kubernetes wording in VRAM refusal and snapshot note ([#1366](https://github.com/AlexsJones/llmfit/issues/1366)) ([7cd0b5f](https://github.com/AlexsJones/llmfit/commit/7cd0b5fb6ee259cff2d7a3787a0d5ee6e7b8086e))

## [1.1.23](https://github.com/AlexsJones/llmfit/compare/v1.1.22...v1.1.23) (2026-12-12)


### Features

* **cli:** add --codes to concurrency JSON and deprecate variant names ([#1317](https://github.com/AlexsJones/llmfit/issues/1317)) ([967114d](https://github.com/AlexsJones/llmfit/commit/967114d9afe3a0ffaefe5079147459cd6a40c426))
* **cluster:** Kubernetes GPU discovery, cluster plan, and Cluster Plan TUI page ([#1357](https://github.com/AlexsJones/llmfit/issues/1357)) ([49f1115](https://github.com/AlexsJones/llmfit/commit/49f11156a523b64f8dd26e97ea9cd54a7cd3e648))
* **concurrency:** count separate instances with --instances ([#1347](https://github.com/AlexsJones/llmfit/issues/1347)) ([e8ab50f](https://github.com/AlexsJones/llmfit/commit/e8ab50fb116a7d427904cd468fd7ea58d10e4365))
* **mcp:** add estimate_storage tool ([#1311](https://github.com/AlexsJones/llmfit/issues/1311)) ([71d8283](https://github.com/AlexsJones/llmfit/commit/71d828375fcb557ff7611c14cd04cb5bad4b5f15))
* **mcp:** add get_model_info tool ([#1320](https://github.com/AlexsJones/llmfit/issues/1320)) ([1006d11](https://github.com/AlexsJones/llmfit/commit/1006d11129dbb926dcfdc38dbaacdc634f194197))
* **models:** expose catalog pipeline tags to Rust callers ([#1318](https://github.com/AlexsJones/llmfit/issues/1318)) ([a1c9924](https://github.com/AlexsJones/llmfit/commit/a1c99243cbd3c21d1510c3d498c26b9bc459f8e2))
* **tui:** choose which models the inference bench runs ([#1313](https://github.com/AlexsJones/llmfit/issues/1313)) ([9eb544e](https://github.com/AlexsJones/llmfit/commit/9eb544ed8d1d056a59b082d1b860abeb57ed896e)), closes [#909](https://github.com/AlexsJones/llmfit/issues/909)
* **tui:** show the model's responses in the inference bench detail ([#1324](https://github.com/AlexsJones/llmfit/issues/1324)) ([4b6109f](https://github.com/AlexsJones/llmfit/commit/4b6109fde51b1132526f88872eb3319f6072d662)), closes [#909](https://github.com/AlexsJones/llmfit/issues/909)


### Bug Fixes

* **benchmarks:** match hardware presets on whole tokens, not substrings ([#1323](https://github.com/AlexsJones/llmfit/issues/1323)) ([faab10e](https://github.com/AlexsJones/llmfit/commit/faab10e2491b69d3fc11d5eff63f68c247068256))
* **bench:** read VLLM_HOST like the vLLM provider does ([#1285](https://github.com/AlexsJones/llmfit/issues/1285)) ([ef928c7](https://github.com/AlexsJones/llmfit/commit/ef928c722fa639cdb5b9a0c54e3a052281ca56fc))
* **claim:** reject NaN and infinite --min-tps ([#1322](https://github.com/AlexsJones/llmfit/issues/1322)) ([b8dc9d1](https://github.com/AlexsJones/llmfit/commit/b8dc9d104f654bbccfe025a373944f68855f9d37))
* **hardware:** treat Windows integrated GPUs as unified memory ([#1307](https://github.com/AlexsJones/llmfit/issues/1307)) ([a15a8aa](https://github.com/AlexsJones/llmfit/commit/a15a8aa62c8292ea4018e6da161f745c4643c8a0))
* **providers:** reject malformed model-list responses before identity checks ([#1352](https://github.com/AlexsJones/llmfit/issues/1352)) ([3729b1e](https://github.com/AlexsJones/llmfit/commit/3729b1e7898de3064a480375541c53fe95891071))
* **scraper:** cap packed estimates at the base model count ([#1341](https://github.com/AlexsJones/llmfit/issues/1341)) ([07797c0](https://github.com/AlexsJones/llmfit/commit/07797c0bfd098e46bdfa1c21f505f368ce23bc0a))
* **update:** classify GGUF-only MoE repos via base_model and the GGUF header ([#1330](https://github.com/AlexsJones/llmfit/issues/1330)) ([8b3013a](https://github.com/AlexsJones/llmfit/commit/8b3013aca0b56df503322999913125c449dafaea))

## [1.1.22](https://github.com/AlexsJones/llmfit/compare/v1.1.21...v1.1.22) (2026-12-02)


### Features

* **cli:** add --codes and deprecate display strings in fit JSON ([#1299](https://github.com/AlexsJones/llmfit/issues/1299)) ([93ed83f](https://github.com/AlexsJones/llmfit/commit/93ed83f082c3946833e7f52453c3ad381cfe1429))
* **cluster:** pipeline parallelism across nodes (TP within a node, PP across) ([#1241](https://github.com/AlexsJones/llmfit/issues/1241)) ([5f071ff](https://github.com/AlexsJones/llmfit/commit/5f071ff855c5e49198b0e1974b4376e60e6012c5))
* **hardware:** detect the PCIe link of discrete Intel GPUs ([#1292](https://github.com/AlexsJones/llmfit/issues/1292)) ([f80afe2](https://github.com/AlexsJones/llmfit/commit/f80afe2b7cc9de25ae3f2d775055da6e13b6daba)), closes [#1090](https://github.com/AlexsJones/llmfit/issues/1090)
* **mcp:** add estimate_concurrency tool ([#1309](https://github.com/AlexsJones/llmfit/issues/1309)) ([6e5ef81](https://github.com/AlexsJones/llmfit/commit/6e5ef816a896efed7854e154bf343394d08b3806))
* **tui:** keep inference bench results when installed models change ([#1288](https://github.com/AlexsJones/llmfit/issues/1288)) ([56ee743](https://github.com/AlexsJones/llmfit/commit/56ee74319e8d5f3666a086a12b5d7cb92dfee9f2))
* **tui:** resumable inference bench run ([#1282](https://github.com/AlexsJones/llmfit/issues/1282)) ([ec7ccde](https://github.com/AlexsJones/llmfit/commit/ec7ccde050f5b1ca23e15a99057ebb7ebb6ce223))


### Bug Fixes

* **claim:** size the memory floor from the fit estimate, KV cache included ([#1269](https://github.com/AlexsJones/llmfit/issues/1269)) ([e472447](https://github.com/AlexsJones/llmfit/commit/e472447c24040cfed37ce14ff3f9b3e717b60a07))
* **cluster:** keep the Ray Dashboard port when init falls back to manual entry ([#1286](https://github.com/AlexsJones/llmfit/issues/1286)) ([57048e7](https://github.com/AlexsJones/llmfit/commit/57048e7f888082da0e6b24cbbf4013feebfcef1a))
* drop duplicate Dozen D3D12 entry when the native Vulkan GPU is listed ([#1305](https://github.com/AlexsJones/llmfit/issues/1305)) ([4f9aae8](https://github.com/AlexsJones/llmfit/commit/4f9aae8ebaf8952b86f4aca05bb42195fafef97f))
* **fit:** size CPU-only MoE models at the quant they are rated at ([#1289](https://github.com/AlexsJones/llmfit/issues/1289)) ([7681389](https://github.com/AlexsJones/llmfit/commit/76813892f17b706905c27f7cd4379864213d9697))
* **hardware:** detect the Apple Silicon GPU under Asahi Linux ([#1298](https://github.com/AlexsJones/llmfit/issues/1298)) ([680bb12](https://github.com/AlexsJones/llmfit/commit/680bb124bbaf6dc10c8ed3a9dc727b4ca7811380))
* **hardware:** read the AMD PCIe link below the root port ([#1291](https://github.com/AlexsJones/llmfit/issues/1291)) ([b498c9d](https://github.com/AlexsJones/llmfit/commit/b498c9d471c80affd88acfd92aae9cf7220915dc)), closes [#1090](https://github.com/AlexsJones/llmfit/issues/1090)
* **models:** include ggml block scales in q8_0/q4_0 KV cache sizes ([#1270](https://github.com/AlexsJones/llmfit/issues/1270)) ([0b2792f](https://github.com/AlexsJones/llmfit/commit/0b2792f7ce79c1f1e63d1be3b6af772fb3939805))
* **quality:** match --roles names case-insensitively in quality runs ([#1278](https://github.com/AlexsJones/llmfit/issues/1278)) ([1b0d35e](https://github.com/AlexsJones/llmfit/commit/1b0d35e7a6d7c6c744cb69fd0c16d26fc53c40dd))
* **tui:** explain the GGUF provider marker and its MLX quant ([#1300](https://github.com/AlexsJones/llmfit/issues/1300)) ([7bc5401](https://github.com/AlexsJones/llmfit/commit/7bc5401de39071e3d83e0b2987244abc4bed73e8))
* **tui:** show download feedback when no runtime is available ([#1310](https://github.com/AlexsJones/llmfit/issues/1310)) ([baf130a](https://github.com/AlexsJones/llmfit/commit/baf130a72aa1f31a71fec619afdb51a1c4633630))


### Performance Improvements

* **tui:** apply queued wheel events before redrawing ([#1303](https://github.com/AlexsJones/llmfit/issues/1303)) ([ccd6df0](https://github.com/AlexsJones/llmfit/commit/ccd6df006c46145edbc99cc935a1796e8f8eaa36))

## [1.1.21](https://github.com/AlexsJones/llmfit/compare/v1.1.20...v1.1.21) (2026-11-23)


### Features

* **bench:** --tool-calls probes whether a model returns tool calls ([#1173](https://github.com/AlexsJones/llmfit/issues/1173)) ([df07f51](https://github.com/AlexsJones/llmfit/commit/df07f5146bfc06dad5472993fcc12dfe04a67f38))
* **i18n:** add German translations for web, desktop, and README ([#1144](https://github.com/AlexsJones/llmfit/issues/1144)) ([d03b89a](https://github.com/AlexsJones/llmfit/commit/d03b89ad34148b0f8a7792784209684ff9afb75a))


### Bug Fixes

* **cli:** report gpu_available_gb, free_vram_gb and memory_bandwidth_gbps in system --json ([#1258](https://github.com/AlexsJones/llmfit/issues/1258)) ([463c4b9](https://github.com/AlexsJones/llmfit/commit/463c4b96e7ae956a97f4ff3d3b9e55e331842f9e))
* **hardware:** filter Microsoft Basic Render Driver from Vulkan GPUs ([#1250](https://github.com/AlexsJones/llmfit/issues/1250)) ([72e93bb](https://github.com/AlexsJones/llmfit/commit/72e93bbf4129cf9f8240536703a7381a761b949f))
* **hardware:** preserve AMD sysfs PCIe lane widths ([#1213](https://github.com/AlexsJones/llmfit/issues/1213)) ([d5260c0](https://github.com/AlexsJones/llmfit/commit/d5260c0413074bf1bd71cfbd24315a7a402f9f4f))
* match benchmark GPU counts ([#1237](https://github.com/AlexsJones/llmfit/issues/1237)) ([20e94cf](https://github.com/AlexsJones/llmfit/commit/20e94cf454bde4e8d2637eb1d34bf677915138d0))
* **providers:** rank IQ4_XS and IQ3_M by bit width in select_best_gguf ([#1263](https://github.com/AlexsJones/llmfit/issues/1263)) ([4d412ab](https://github.com/AlexsJones/llmfit/commit/4d412abaaa0cd58b6e920261cdc30fc79ea061aa))
* **scraper:** keep inferred context lengths within u32 ([#1247](https://github.com/AlexsJones/llmfit/issues/1247)) ([5067396](https://github.com/AlexsJones/llmfit/commit/5067396ee2d4ab10df079aaa3fb642173f685d26))
* **serve:** match every word of a multi-word search in the API and MCP server ([#1264](https://github.com/AlexsJones/llmfit/issues/1264)) ([22c2422](https://github.com/AlexsJones/llmfit/commit/22c2422792bf46abd198e97e1d636aa7d0abf8dc))
* **share:** time out GitHub requests instead of hanging forever ([#1265](https://github.com/AlexsJones/llmfit/issues/1265)) ([87a2f6b](https://github.com/AlexsJones/llmfit/commit/87a2f6b891d2f7cc2ba15ff1e465701c422c0cc2))
* show Vulkan memory heaps in doctor report ([#1238](https://github.com/AlexsJones/llmfit/issues/1238)) ([bd64622](https://github.com/AlexsJones/llmfit/commit/bd64622a8a05a956eb5808560d6557ba2905f458))
* **update:** let config.json expert counts win over the 17B-16E name rule ([#1249](https://github.com/AlexsJones/llmfit/issues/1249)) ([6f44b29](https://github.com/AlexsJones/llmfit/commit/6f44b293f59b718efb27754af57d95c5cd3abd78))

## [1.1.20](https://github.com/AlexsJones/llmfit/compare/v1.1.19...v1.1.20) (2026-11-03)


### Bug Fixes

* NVFP4 and MXFP4 safetensors repos are no longer offered as llama.cpp fits, so they don't top the list on ROCm and CPU machines ([#1230](https://github.com/AlexsJones/llmfit/issues/1230))
* 39 large models now have real attention-head counts from their `config.json` (including Llama-3.1-405B and MiniMax-M1), so `--cluster` can check their tensor-parallel splits ([#1230](https://github.com/AlexsJones/llmfit/issues/1230))
* `diff` and the TUI compare view no longer put a model that doesn't fit, or whose cluster split is refused, ahead of one that fits ([#1230](https://github.com/AlexsJones/llmfit/issues/1230))
* **cluster:** the banner shows the VRAM pool actually used when `--memory` is set ([#1230](https://github.com/AlexsJones/llmfit/issues/1230))
* **cluster:** Ray discovery sets `backend` from the GPU vendor where Ray reports it, and otherwise names the nodes that need `backend` set instead of assuming CUDA ([#1230](https://github.com/AlexsJones/llmfit/issues/1230))
* **cluster:** `--json` errors from `cluster init`, `cluster status`, `cluster clear` and `--cluster`; "1 node" instead of "1 nodes"; `cpu_cores` taken from the machine's core count, not Ray's `CPU` resource ([#1230](https://github.com/AlexsJones/llmfit/issues/1230))

## [1.1.19](https://github.com/AlexsJones/llmfit/compare/v1.1.18...v1.1.19) (2026-11-03)


### Features

* cluster mode (preview): find models that fit a Ray or multi-node GPU cluster — see [docs/cluster.md](https://github.com/AlexsJones/llmfit/blob/main/docs/cluster.md) ([#1224](https://github.com/AlexsJones/llmfit/issues/1224), [#1225](https://github.com/AlexsJones/llmfit/issues/1225), [#1228](https://github.com/AlexsJones/llmfit/issues/1228); takes over [#279](https://github.com/AlexsJones/llmfit/issues/279) by [@michaeljabbour](https://github.com/michaeljabbour))
* distinguish exact and legacy PCIe benchmark matches ([#1211](https://github.com/AlexsJones/llmfit/issues/1211)) ([52a6f49](https://github.com/AlexsJones/llmfit/commit/52a6f49c3851ab0146d2a78277bd233af87399b8))


### Bug Fixes

* exclude NVFP4 on ROCm GPUs ([#1203](https://github.com/AlexsJones/llmfit/issues/1203)) ([e3d5fe5](https://github.com/AlexsJones/llmfit/commit/e3d5fe56ae35bb344dca8ee348b935f9ea294da0))
* **hardware:** avoid collecting unrelated process information ([#1200](https://github.com/AlexsJones/llmfit/issues/1200)) ([a560b35](https://github.com/AlexsJones/llmfit/commit/a560b353a1fd1132fabe3b9da2844a540ecb6080))
* match benchmark calibration by PCIe link width ([#1202](https://github.com/AlexsJones/llmfit/issues/1202)) ([ad2859b](https://github.com/AlexsJones/llmfit/commit/ad2859bf60d63d9c9c70d6ea6a90d44f1a801c6f))
* **models:** keep the most-downloaded repo as a deduped model's identity ([#1205](https://github.com/AlexsJones/llmfit/issues/1205)) ([242407f](https://github.com/AlexsJones/llmfit/commit/242407f236930d4d5b73e35a03ed8db56f47b6dc))
* **models:** `supports_tp` now allows GQA KV-head replication like vLLM (TP larger than the KV-head count), which changes the TUI tensor-parallel filter and API results for all users ([f01092f](https://github.com/AlexsJones/llmfit/commit/f01092f9fa8c9f3e68ac266fa4a6981647524683))
* **models:** stop flagging non-chat models as tool-capable ([#1207](https://github.com/AlexsJones/llmfit/issues/1207)) ([012eba4](https://github.com/AlexsJones/llmfit/commit/012eba41940cc10abccf41da916e8c06f2c20de5))
* **providers:** prevent false MLX installed matches ([#1206](https://github.com/AlexsJones/llmfit/issues/1206)) ([6a4f070](https://github.com/AlexsJones/llmfit/commit/6a4f07000b192bda8346c1736d594b1b0d1cb829))
* **scraper:** read the HF migration createdAt as no release date ([#1194](https://github.com/AlexsJones/llmfit/issues/1194)) ([1b3c707](https://github.com/AlexsJones/llmfit/commit/1b3c707401b06e0e2f0a5922200cd1d25df399c2)), closes [#176](https://github.com/AlexsJones/llmfit/issues/176)
* **scraper:** use the GGUF header count when the config estimate is lower ([#1166](https://github.com/AlexsJones/llmfit/issues/1166)) ([7c88807](https://github.com/AlexsJones/llmfit/commit/7c8880719880916b62fc756d36e8010f3721500b))
* **tui:** align simulation popup cursor with the wider VRAM/GPU label ([855c75c](https://github.com/AlexsJones/llmfit/commit/855c75c62ebb1e349b73995df61606a9cd635108))
* **web:** restore jsdom localStorage in tests on Node 25+ ([#1222](https://github.com/AlexsJones/llmfit/issues/1222)) ([1068476](https://github.com/AlexsJones/llmfit/commit/10684767b3d8b41074788de719fa820a86c46efb))

## [1.1.18](https://github.com/AlexsJones/llmfit/compare/v1.1.17...v1.1.18) (2026-10-28)


### Features

* **bench:** discover and benchmark models loaded in LM Studio ([#1129](https://github.com/AlexsJones/llmfit/issues/1129)) ([ccc1390](https://github.com/AlexsJones/llmfit/commit/ccc1390757b23398b3e81964debeef75e41a2be4))
* **cli:** show backend-incompatible models on request ([#1143](https://github.com/AlexsJones/llmfit/issues/1143)) ([eb8db38](https://github.com/AlexsJones/llmfit/commit/eb8db3835157d1c300ffa9050ac58f63df11617c))
* **hardware:** detect and show the PCIe link of NVIDIA GPUs ([#1153](https://github.com/AlexsJones/llmfit/issues/1153)) ([b8124fb](https://github.com/AlexsJones/llmfit/commit/b8124fb6c4ae9a943dac86440020dc0bdefdada1))
* **scraper:** backfill release_date for catalog entries without one ([#1060](https://github.com/AlexsJones/llmfit/issues/1060)) ([31a90a4](https://github.com/AlexsJones/llmfit/commit/31a90a4465f2f5658589bdfd2eedd2e77aaa28d4)), closes [#176](https://github.com/AlexsJones/llmfit/issues/176)
* **web:** catch the dashboard up with estimate confidence, concurrency, storage and TUI filters ([#1094](https://github.com/AlexsJones/llmfit/issues/1094)) ([363b683](https://github.com/AlexsJones/llmfit/commit/363b683f73b6abf2ed496810460ba54ffd31eaf2))


### Bug Fixes

* **bench:** read OLLAMA_HOST like the Ollama provider does ([#1171](https://github.com/AlexsJones/llmfit/issues/1171)) ([ea1ceb9](https://github.com/AlexsJones/llmfit/commit/ea1ceb946e53587af77694de744ffd54e35e5441))
* **build:** give the Windows binary an 8 MB main-thread stack ([#1198](https://github.com/AlexsJones/llmfit/issues/1198)) ([f2f07d4](https://github.com/AlexsJones/llmfit/commit/f2f07d46c4ce867ff86bdafbd91442873e3d9c8d))
* **claim:** reject --quant labels it does not recognize ([#1162](https://github.com/AlexsJones/llmfit/issues/1162)) ([628184e](https://github.com/AlexsJones/llmfit/commit/628184eb5c6391fad4770cc9e0836eceb2f60e93))
* **claim:** size the MoE bandwidth floor from active parameters ([#1150](https://github.com/AlexsJones/llmfit/issues/1150)) ([2491243](https://github.com/AlexsJones/llmfit/commit/2491243295b91eb927f1d12e25711e1a4806f7d5))
* **cli:** accept the sizing flags after the subcommand ([#1172](https://github.com/AlexsJones/llmfit/issues/1172)) ([fdc859d](https://github.com/AlexsJones/llmfit/commit/fdc859d5e8af2fc93bcf5b5412d4e6862c56e3cc))
* **cli:** exit quietly when stdout is a closed pipe ([#1185](https://github.com/AlexsJones/llmfit/issues/1185)) ([9245299](https://github.com/AlexsJones/llmfit/commit/9245299bb1f26ea58914f9216b7151b102169765))
* **cli:** match every word of a multi-word search ([#1188](https://github.com/AlexsJones/llmfit/issues/1188)) ([b7c4812](https://github.com/AlexsJones/llmfit/commit/b7c4812e57084df9adb2e6c4b9e5b962d2416768))
* **cli:** reject --memory and --ram values that do not parse ([#1160](https://github.com/AlexsJones/llmfit/issues/1160)) ([42f2395](https://github.com/AlexsJones/llmfit/commit/42f2395fde13d289825ae80b73893127659342f9))
* **cli:** return structured JSON errors from plan, concurrency and claim ([#1191](https://github.com/AlexsJones/llmfit/issues/1191)) ([a552271](https://github.com/AlexsJones/llmfit/commit/a5522715950586df6c8ee24ec02a6e093f3264dd))
* **diff:** compare named models whatever their fit ([#1190](https://github.com/AlexsJones/llmfit/issues/1190)) ([3b4dff2](https://github.com/AlexsJones/llmfit/commit/3b4dff260272d64df597a8eac4d5befcbca9ea23))
* **fit:** gate pre-quantized FP4 repos on the GPU's kernel support, not the catalog quant ([#1127](https://github.com/AlexsJones/llmfit/issues/1127)) ([781e76a](https://github.com/AlexsJones/llmfit/commit/781e76a5d0f6ffe10476347fa06a6d83ecc414da))
* **fit:** report the quant the MoE offload path chose ([#1121](https://github.com/AlexsJones/llmfit/issues/1121)) ([bb92661](https://github.com/AlexsJones/llmfit/commit/bb92661dd21c639c064a99baadabf840bbdf91bb)), closes [#1119](https://github.com/AlexsJones/llmfit/issues/1119)
* **fit:** size GPU-loaded MoE models at the quant they are rated at ([#1141](https://github.com/AlexsJones/llmfit/issues/1141)) ([0490df0](https://github.com/AlexsJones/llmfit/commit/0490df0fca459dea77630258f4459941a59fae10))
* **fit:** size MoE offload for pre-quantized models at their own quant ([#1131](https://github.com/AlexsJones/llmfit/issues/1131)) ([06e236b](https://github.com/AlexsJones/llmfit/commit/06e236bd1b64f14ab6e820008e02f634bb77f307))
* **fit:** size usable context from the active experts under MoE offload ([#1169](https://github.com/AlexsJones/llmfit/issues/1169)) ([6ee2785](https://github.com/AlexsJones/llmfit/commit/6ee278555bbf6dc374138c821e70270edf52979c))
* **fit:** size usable context within the Marginal ceiling ([#1126](https://github.com/AlexsJones/llmfit/issues/1126)) ([a680dd7](https://github.com/AlexsJones/llmfit/commit/a680dd755e6c6f4c4b6e89e7a0663387b5da1995))
* **fit:** treat mlx-community repos as Apple-only ([#1130](https://github.com/AlexsJones/llmfit/issues/1130)) ([399b7e9](https://github.com/AlexsJones/llmfit/commit/399b7e9a86b04c5b083c6b574c7dcf88c5ee649a))
* **hardware:** drop the detected free VRAM when --memory overrides it ([#1195](https://github.com/AlexsJones/llmfit/issues/1195)) ([e293250](https://github.com/AlexsJones/llmfit/commit/e2932505802097e75fe94d2185a54115679728b1))
* **hardware:** keep registry VRAM when PowerShell exits non-zero ([#1183](https://github.com/AlexsJones/llmfit/issues/1183)) ([d47b38b](https://github.com/AlexsJones/llmfit/commit/d47b38bbad0f7872bbce2b210168e18e70f8c53d)), closes [#1180](https://github.com/AlexsJones/llmfit/issues/1180)
* **hardware:** skip legacy Intel iGPUs with lspci controller names ([#1148](https://github.com/AlexsJones/llmfit/issues/1148)) ([bffd1b6](https://github.com/AlexsJones/llmfit/commit/bffd1b66b28cb50a7c1e231c5dd5ef84b65bb5dc))
* **mcp:** report plan_hardware failures as tool errors ([#1193](https://github.com/AlexsJones/llmfit/issues/1193)) ([d202d9d](https://github.com/AlexsJones/llmfit/commit/d202d9dd28578532e19e872bc97136ac8df428ca))
* **models:** score F32 like F16 instead of a 4-bit quant ([#1186](https://github.com/AlexsJones/llmfit/issues/1186)) ([21bed2c](https://github.com/AlexsJones/llmfit/commit/21bed2c2db33fbc77d6fa4d88cd9d7114c008008))
* **models:** size MLA KV cache from the compressed latent ([#1145](https://github.com/AlexsJones/llmfit/issues/1145)) ([85ae435](https://github.com/AlexsJones/llmfit/commit/85ae43569e1e2eb81ceb3951fd4f547ce0fb783d))
* **models:** stop sanitization hiding sub-260M and decimal-size models ([#1104](https://github.com/AlexsJones/llmfit/issues/1104)) ([3e53c5c](https://github.com/AlexsJones/llmfit/commit/3e53c5ca851bbc8082bd7bb8fe87b9d1ca4680aa))
* **plan:** estimate F32 speed from 4 bytes per parameter ([#1170](https://github.com/AlexsJones/llmfit/issues/1170)) ([8423800](https://github.com/AlexsJones/llmfit/commit/842380095b7a07c9347c7096b33dfc78bdb94d2d))
* **plan:** grade paths and upgrade deltas with fit's thresholds ([#1125](https://github.com/AlexsJones/llmfit/issues/1125)) ([4b9fdd9](https://github.com/AlexsJones/llmfit/commit/4b9fdd9c5d1da3aa38ee5f7de872a5555c029a3e))
* **providers:** detect llama.cpp installed as single llama binary ([#1136](https://github.com/AlexsJones/llmfit/issues/1136)) ([2cc11f7](https://github.com/AlexsJones/llmfit/commit/2cc11f7a5bfd2f7c67cb9457b0be52d6355f2b72))
* **scraper:** keep a rate-limited base lookup out of the params cache ([#1071](https://github.com/AlexsJones/llmfit/issues/1071)) ([29bab4d](https://github.com/AlexsJones/llmfit/commit/29bab4d109dcdeebb4e3c1c62d78f67b24a1024a)), closes [#1067](https://github.com/AlexsJones/llmfit/issues/1067)
* **scraper:** keep the stated context window for llama3 rope scaling ([#1167](https://github.com/AlexsJones/llmfit/issues/1167)) ([65ddd28](https://github.com/AlexsJones/llmfit/commit/65ddd28f77f82fdd3f6c62a93cc06da135c3fa03))
* **serve:** accept localhost-only routes over --unix-socket ([#1146](https://github.com/AlexsJones/llmfit/issues/1146)) ([1c0b6bd](https://github.com/AlexsJones/llmfit/commit/1c0b6bde53b06e5c4dbafc529b52aa5a732c6003))
* **serve:** answer unparsable query strings and bodies with JSON errors ([#1192](https://github.com/AlexsJones/llmfit/issues/1192)) ([176289d](https://github.com/AlexsJones/llmfit/commit/176289d8b097e9591ee582712962b14948203bed))
* **serve:** only replace a stale socket at the --unix-socket path ([#1152](https://github.com/AlexsJones/llmfit/issues/1152)) ([e915091](https://github.com/AlexsJones/llmfit/commit/e915091dd58f7fefaa9814d2d34ee61bd754fdc0))
* **tui:** keep inference bench selection visible ([#1177](https://github.com/AlexsJones/llmfit/issues/1177)) ([687399b](https://github.com/AlexsJones/llmfit/commit/687399b7592c719df6a1d8d644b1baa708b1497d))
* **tui:** replace CPR-dependent Terminal::clear() with same-size fullscreen resize() ([#1196](https://github.com/AlexsJones/llmfit/issues/1196)) ([56d4174](https://github.com/AlexsJones/llmfit/commit/56d4174e977f329c4c77461ee5dc131519b4281b))
* **update:** detect MoE models from config.json expert counts ([#1142](https://github.com/AlexsJones/llmfit/issues/1142)) ([fa80482](https://github.com/AlexsJones/llmfit/commit/fa80482e0fff5187dd28919d8badb9ed7bfe1937))

## [1.1.17](https://github.com/AlexsJones/llmfit/compare/v1.1.16...v1.1.17) (2026-10-08)


### Features

* **cli:** add --memory-percent and --ram-percent overrides ([#1089](https://github.com/AlexsJones/llmfit/issues/1089)) ([17d45bd](https://github.com/AlexsJones/llmfit/commit/17d45bd667bb9cca95008182e07852d2208087c1))
* **tui:** add mouse support to existing controls ([#1110](https://github.com/AlexsJones/llmfit/issues/1110)) ([8caf925](https://github.com/AlexsJones/llmfit/commit/8caf9256739d8d3e4f5359462990f8cf18f1856c))


### Bug Fixes

* **api:** make include_too_tight=true return too_tight rows ([#1087](https://github.com/AlexsJones/llmfit/issues/1087)) ([cbd30d7](https://github.com/AlexsJones/llmfit/commit/cbd30d7d512885c1eff2e545da37c09f2768963c))
* **cli:** honor --json in search ([#1113](https://github.com/AlexsJones/llmfit/issues/1113)) ([f89395b](https://github.com/AlexsJones/llmfit/commit/f89395bed72a3d4905e792688d8119141f3b792e)), closes [#901](https://github.com/AlexsJones/llmfit/issues/901)
* **cli:** reject unknown recommend filter values ([#1114](https://github.com/AlexsJones/llmfit/issues/1114)) ([35fdd4f](https://github.com/AlexsJones/llmfit/commit/35fdd4f941f75e991a6a53a02efaae73a6e04582))
* **fit:** dense CpuOffload TPS uses measured DDR bandwidth and the GPU/RAM split ([#1108](https://github.com/AlexsJones/llmfit/issues/1108)) ([b3a5974](https://github.com/AlexsJones/llmfit/commit/b3a5974325e3a312605de1caeb8ba2c6e9677dc9))
* **fit:** make ranking deterministic across runs ([#1066](https://github.com/AlexsJones/llmfit/issues/1066)) ([f2eafd0](https://github.com/AlexsJones/llmfit/commit/f2eafd0797ac5424c9663c03fbd218f1c3679364))
* **fit:** pick the best quant within the Marginal ceiling ([#1120](https://github.com/AlexsJones/llmfit/issues/1120)) ([449fe95](https://github.com/AlexsJones/llmfit/commit/449fe9555231036ba77e2a0c5caa7a43be6cae71)), closes [#1118](https://github.com/AlexsJones/llmfit/issues/1118)
* **hardware:** treat an Intel adapter with no series name as integrated ([#1100](https://github.com/AlexsJones/llmfit/issues/1100)) ([c299bc5](https://github.com/AlexsJones/llmfit/commit/c299bc5f891d2b57e5f79aa8915fe1406876ddaa))
* **models:** prefer name-declared size when scraped params are implausible ([#925](https://github.com/AlexsJones/llmfit/issues/925)) ([f433cf6](https://github.com/AlexsJones/llmfit/commit/f433cf6737e8ffd34f23201f3a8d39d90e09e158))


### Performance Improvements

* **hardware:** run lspci once per process ([#1065](https://github.com/AlexsJones/llmfit/issues/1065)) ([0728894](https://github.com/AlexsJones/llmfit/commit/0728894b93e0ec0dd2b3e6aff178e34268b42cda))
* **tui:** optimize model search filtering in apply_filters for 40%+ speedup ([#934](https://github.com/AlexsJones/llmfit/issues/934)) ([ca864d0](https://github.com/AlexsJones/llmfit/commit/ca864d0977460042dd08831659f21b8463514e8b))

## [1.1.16](https://github.com/AlexsJones/llmfit/compare/v1.1.15...v1.1.16) (2026-09-19)


### Features

* **concurrency:** concurrent-session capacity estimator ([#140](https://github.com/AlexsJones/llmfit/issues/140)) ([#999](https://github.com/AlexsJones/llmfit/issues/999)) ([1936acc](https://github.com/AlexsJones/llmfit/commit/1936acc7fbd2fad0a5e7a2fe7510f4004d4007e4))
* **models:** Sept 2026 model refresh (GLM-5.3, Qwen3.8-Flash-Next, DeepSeek-V4.1, Kimi-K3 and more) ([#1055](https://github.com/AlexsJones/llmfit/issues/1055)) ([6dd1f3c](https://github.com/AlexsJones/llmfit/commit/6dd1f3cd3098cc0e2abe9e4a1ccdaa518e614aeb))
* recognize native ternary (1.58-bit) models ([#886](https://github.com/AlexsJones/llmfit/issues/886)) ([569a9ac](https://github.com/AlexsJones/llmfit/commit/569a9ac6cf80679631fb4a12830f1b832c4f5f30))
* **storage:** add disk planning for model libraries ([#1023](https://github.com/AlexsJones/llmfit/issues/1023)) ([42c2641](https://github.com/AlexsJones/llmfit/commit/42c2641b75ba610997718b90231ef2a412b66bf3))


### Bug Fixes

* **bench:** error when the requested model is not available ([#1041](https://github.com/AlexsJones/llmfit/issues/1041)) ([f66aad9](https://github.com/AlexsJones/llmfit/commit/f66aad9a416c8d8f199dd19fd44298a433dc4e61))
* **bench:** ignore implausible tok/s from degenerate Ollama timings ([#1042](https://github.com/AlexsJones/llmfit/issues/1042)) ([86a0d08](https://github.com/AlexsJones/llmfit/commit/86a0d08a9fe98ad35fc9ec11e90f627aeb1e864e))
* **bench:** stop wall timer after body read in OpenAI and Ollama paths ([#1037](https://github.com/AlexsJones/llmfit/issues/1037)) ([63753e9](https://github.com/AlexsJones/llmfit/commit/63753e9ab2a95f14896512a5a566fb0c37e8271f)), closes [#1028](https://github.com/AlexsJones/llmfit/issues/1028)
* **fit:** size and price MXFP4-native models at MXFP4 ([#1059](https://github.com/AlexsJones/llmfit/issues/1059)) ([650cd1e](https://github.com/AlexsJones/llmfit/commit/650cd1e86b7b21c217b1e75d3ef2384b3be8bb5d))
* **hardware:** recognize A-series Apple Silicon unified memory ([#1044](https://github.com/AlexsJones/llmfit/issues/1044)) ([e138964](https://github.com/AlexsJones/llmfit/commit/e1389649a2ba311b5124605978bdb381235a21bd))
* **plan:** grade GPU paths against free VRAM, not total capacity ([#1058](https://github.com/AlexsJones/llmfit/issues/1058)) ([0d48118](https://github.com/AlexsJones/llmfit/commit/0d48118b29c86cb59653001f394f4a98d18f9626)), closes [#835](https://github.com/AlexsJones/llmfit/issues/835)
* **providers:** find HF models in HF_HUB_CACHE and XDG_CACHE_HOME ([#1051](https://github.com/AlexsJones/llmfit/issues/1051)) ([83d4963](https://github.com/AlexsJones/llmfit/commit/83d49632abcfb77d74d3ca9e2f923543c070158c))
* **providers:** map Gemma 4 instruct models to their Ollama tags ([#1043](https://github.com/AlexsJones/llmfit/issues/1043)) ([a172f2a](https://github.com/AlexsJones/llmfit/commit/a172f2ae580a5c082c2b6267315273177958257d)), closes [#1024](https://github.com/AlexsJones/llmfit/issues/1024)
* **providers:** map gemma4:12b and other Sept 2026 catalog additions to Ollama tags ([#1056](https://github.com/AlexsJones/llmfit/issues/1056)) ([01c805c](https://github.com/AlexsJones/llmfit/commit/01c805c3cb537c10cf052165c0d35662734bb647)), closes [#1024](https://github.com/AlexsJones/llmfit/issues/1024)
* **scraper:** budget GGUF source probing so the weekly run can finish ([#1061](https://github.com/AlexsJones/llmfit/issues/1061)) ([44de365](https://github.com/AlexsJones/llmfit/commit/44de3655e0a680c1c6ab1896317645432f7b2e57))
* **scraper:** coerce list-valued expert counts; a failed estimate cannot abort a scrape ([#1064](https://github.com/AlexsJones/llmfit/issues/1064)) ([84007d5](https://github.com/AlexsJones/llmfit/commit/84007d5d684cf4721cd7eee7eedb8e961812e33a))
* **scraper:** never size hybrid SSM models by the estimator; cap by declared size ([#1063](https://github.com/AlexsJones/llmfit/issues/1063)) ([2dd0628](https://github.com/AlexsJones/llmfit/commit/2dd06281bc20bae908d2fe9c8d5e1d1b8c8344eb))
* **scraper:** pace HuggingFace requests on the ratelimit headers ([#1047](https://github.com/AlexsJones/llmfit/issues/1047)) ([c0fd811](https://github.com/AlexsJones/llmfit/commit/c0fd8118063d723cd10e95ea69a8b63996c738a2))
* **scraper:** revalidate retained catalog entries (fixes packed AWQ/GPTQ/INT4 parameter counts) ([#1057](https://github.com/AlexsJones/llmfit/issues/1057)) ([a4b669c](https://github.com/AlexsJones/llmfit/commit/a4b669c814430ab751cffe9857de9ff0aabd0260))
* **update:** read the context window from config.json ([#1054](https://github.com/AlexsJones/llmfit/issues/1054)) ([9db4a4c](https://github.com/AlexsJones/llmfit/commit/9db4a4cbd466971aba9763130eee5f4caed152f8)), closes [#1021](https://github.com/AlexsJones/llmfit/issues/1021)
* **update:** request every mapped field in the HuggingFace list expand[] ([#1048](https://github.com/AlexsJones/llmfit/issues/1048)) ([b662f4d](https://github.com/AlexsJones/llmfit/commit/b662f4d1e549a882e9fdb90b3decc8bd00d2cf01)), closes [#1021](https://github.com/AlexsJones/llmfit/issues/1021)

## [1.1.15](https://github.com/AlexsJones/llmfit/compare/v1.1.14...v1.1.15) (2026-09-10)


### Bug Fixes

* **bench:** identify Ferrum and vLLM by endpoint owner ([#994](https://github.com/AlexsJones/llmfit/issues/994)) ([b3e09fd](https://github.com/AlexsJones/llmfit/commit/b3e09fd2d8141acedd0987fb73c4a4778a3c8332))
* **bench:** normalize latency formatting ([#1001](https://github.com/AlexsJones/llmfit/issues/1001)) ([1e7bdb3](https://github.com/AlexsJones/llmfit/commit/1e7bdb3ecf43071597ffd2eb2305dfac35e22a40))
* **tui:** render only visible model rows ([#1017](https://github.com/AlexsJones/llmfit/issues/1017)) ([ff7a70b](https://github.com/AlexsJones/llmfit/commit/ff7a70bafa925daf28f348b5a2b4573ab0e8e75d))

## [1.1.14](https://github.com/AlexsJones/llmfit/compare/v1.1.13...v1.1.14) (2026-09-03)


### Bug Fixes

* **docker:** build each platform natively instead of cross-compiling under QEMU ([#996](https://github.com/AlexsJones/llmfit/issues/996)) ([1e1638c](https://github.com/AlexsJones/llmfit/commit/1e1638c3ac08cc704f601d77ae6a021e886a677b))

## [1.1.13](https://github.com/AlexsJones/llmfit/compare/v1.1.12...v1.1.13) (2026-09-03)


### Features

* add --llama-cpp-path global CLI flag mirroring LLAMA_CPP_PATH env var ([#583](https://github.com/AlexsJones/llmfit/issues/583)) ([3222da5](https://github.com/AlexsJones/llmfit/commit/3222da59b816bdd6bdf5c2522dd08eccb8967a8e))
* **docker:** add multi-stage build ([#911](https://github.com/AlexsJones/llmfit/issues/911)) ([ed8c184](https://github.com/AlexsJones/llmfit/commit/ed8c1847aa3719d7bc2915fa68ed5bf5713335ea))
* **docker:** add web frontend service and multi-stage container support ([ed8c184](https://github.com/AlexsJones/llmfit/commit/ed8c1847aa3719d7bc2915fa68ed5bf5713335ea))
* hardware profiles, MoE Tier-2 fixes, and estimate confidence ([#969](https://github.com/AlexsJones/llmfit/issues/969)) ([#971](https://github.com/AlexsJones/llmfit/issues/971)) ([a8a1a93](https://github.com/AlexsJones/llmfit/commit/a8a1a93f7f742295ca98cb865a8671687c6cd6e2))


### Bug Fixes

* **cli:** return JSON errors for missing models ([#966](https://github.com/AlexsJones/llmfit/issues/966)) ([1a147ed](https://github.com/AlexsJones/llmfit/commit/1a147ed26e413d8c299282ef18acf50a2d173982))
* **hardware:** recover BIOS UMA carveout on Linux APUs and drop legacy Intel iGPUs ([#964](https://github.com/AlexsJones/llmfit/issues/964)) ([#995](https://github.com/AlexsJones/llmfit/issues/995)) ([bb01690](https://github.com/AlexsJones/llmfit/commit/bb016906fd4744e124ece56dca361919b25b1505))
* **models:** keep architecture metadata when config.json fetch misses ([#963](https://github.com/AlexsJones/llmfit/issues/963)) ([ec652ba](https://github.com/AlexsJones/llmfit/commit/ec652ba1c32c5092cbbc0b6b1bb63fcdbe9ee90d))
* **plan:** honor hardware profile bandwidth ([f9d8e48](https://github.com/AlexsJones/llmfit/commit/f9d8e48d08ede41618e7901cbcd89787fc428e56))
* **providers:** find LM Studio models on disk, not just loaded ones ([#902](https://github.com/AlexsJones/llmfit/issues/902)) ([413246f](https://github.com/AlexsJones/llmfit/commit/413246ff41116c6f42a174d5dd7e961585f48248))
* **providers:** identify vLLM, LM Studio and Docker Model Runner by evidence ([#984](https://github.com/AlexsJones/llmfit/issues/984)) ([b624527](https://github.com/AlexsJones/llmfit/commit/b624527f1903991bf41a1d496c9b5b1f3931291a)), closes [#791](https://github.com/AlexsJones/llmfit/issues/791) [#790](https://github.com/AlexsJones/llmfit/issues/790)
* **providers:** unify the two MLX quant-suffix strippers ([#895](https://github.com/AlexsJones/llmfit/issues/895)) ([02c2fa5](https://github.com/AlexsJones/llmfit/commit/02c2fa56691883320ac812a9f0c9975c6c955fc1)), closes [#869](https://github.com/AlexsJones/llmfit/issues/869)
* **providers:** verify server identity before importing models ([#791](https://github.com/AlexsJones/llmfit/issues/791)) ([#938](https://github.com/AlexsJones/llmfit/issues/938)) ([9319453](https://github.com/AlexsJones/llmfit/commit/93194537f298f1312ea1af806c27085addd1389c)), closes [#790](https://github.com/AlexsJones/llmfit/issues/790)
* **quality:** disable Ollama thinking for benchmarks ([#975](https://github.com/AlexsJones/llmfit/issues/975)) ([eb11c9e](https://github.com/AlexsJones/llmfit/commit/eb11c9e366e00b4c65c4dad04cdd729cd1bd6839))
* **quality:** preserve benchmark regex escapes ([#967](https://github.com/AlexsJones/llmfit/issues/967)) ([4f8b489](https://github.com/AlexsJones/llmfit/commit/4f8b48978bf5094a085aaf8dc99fee5901707d02))
* **share:** explain a refused write to the user's own fork ([#865](https://github.com/AlexsJones/llmfit/issues/865)) ([d6bfa10](https://github.com/AlexsJones/llmfit/commit/d6bfa1094f6e1cc83749c408ec5c490c9935d709)), closes [#862](https://github.com/AlexsJones/llmfit/issues/862)

## [1.1.12](https://github.com/AlexsJones/llmfit/compare/v1.1.11...v1.1.12) (2026-08-27)


### Bug Fixes

* **hardware:** stop mobile GPUs inheriting desktop specs ([#919](https://github.com/AlexsJones/llmfit/issues/919)) ([#922](https://github.com/AlexsJones/llmfit/issues/922)) ([0eb997a](https://github.com/AlexsJones/llmfit/commit/0eb997ad2df9cf2e3b5e39b8d9e7286292765816))
* **ollama:** map the gemma3 family sizes to their catalog ids ([#950](https://github.com/AlexsJones/llmfit/issues/950)) ([38dea9f](https://github.com/AlexsJones/llmfit/commit/38dea9fbd4764bc66660bfef4b0796bc97c1ae74)), closes [#866](https://github.com/AlexsJones/llmfit/issues/866)
* **providers:** map the four Gemma 4 models to their Bartowski GGUF repos ([#332](https://github.com/AlexsJones/llmfit/issues/332)) ([#955](https://github.com/AlexsJones/llmfit/issues/955)) ([66f2846](https://github.com/AlexsJones/llmfit/commit/66f284616f0363ee1fe7188f1cf10a8deef4c0c3))
* use trendingScore when searching the HF Hub for GGUF repos ([#952](https://github.com/AlexsJones/llmfit/issues/952)) ([be8d8d7](https://github.com/AlexsJones/llmfit/commit/be8d8d7e502585695dc61f9bd059fbfffee55971))

## [1.1.11](https://github.com/AlexsJones/llmfit/compare/v1.1.10...v1.1.11) (2026-08-25)


### Bug Fixes

* account for hybrid attention in KV cache ([#953](https://github.com/AlexsJones/llmfit/issues/953)) ([76ad75d](https://github.com/AlexsJones/llmfit/commit/76ad75dc92dfcc4fd67f6e12e5d6d34b61468d79))
* **fit:** stop flagging pre-quantized models that fit as insufficient ([#898](https://github.com/AlexsJones/llmfit/issues/898)) ([e1379a9](https://github.com/AlexsJones/llmfit/commit/e1379a96df718b033d86fa93b385da8a9d4e707a))
* **ollama:** stop a size-less family tag claiming a much larger model ([#899](https://github.com/AlexsJones/llmfit/issues/899)) ([fabb63b](https://github.com/AlexsJones/llmfit/commit/fabb63bb114a41476768dfc24ebddde1608326c0))
* **plan:** use active MoE params in fallback estimates ([#924](https://github.com/AlexsJones/llmfit/issues/924)) ([e11c6e1](https://github.com/AlexsJones/llmfit/commit/e11c6e1925118423ce20aeb8bc20c2ffcc07081b))
* **providers:** match every K-quant and I-quant GGUF variant ([#873](https://github.com/AlexsJones/llmfit/issues/873)) ([2042c3a](https://github.com/AlexsJones/llmfit/commit/2042c3a9da65c08b32d5ae81e46a343fd28964b4))

## [1.1.10](https://github.com/AlexsJones/llmfit/compare/v1.1.9...v1.1.10) (2026-08-17)


### Features

* **mcp:** add RamaLama runtime discovery ([#875](https://github.com/AlexsJones/llmfit/issues/875)) ([b9d5f57](https://github.com/AlexsJones/llmfit/commit/b9d5f578f6ee96dd551969feb6b0eb61ad0527c9))
* **models:** add the Qwen3.8 family and fix Qwen generation parsing ([#893](https://github.com/AlexsJones/llmfit/issues/893)) ([6e024b2](https://github.com/AlexsJones/llmfit/commit/6e024b2e512677d6912ef95ac8bfedbf3224d583))


### Bug Fixes

* **bench:** align 7900 XT hardwareName with the existing slug entries ([c25754a](https://github.com/AlexsJones/llmfit/commit/c25754ac029f35b8a59037096c1b6e4e70fc86e2))
* expose MiniMax M3 vision capability ([#793](https://github.com/AlexsJones/llmfit/issues/793)) ([4801d4a](https://github.com/AlexsJones/llmfit/commit/4801d4a75b175aeab264806b3bb82ff7436f54ce))
* **ollama:** stop one sized install marking a whole model family installed ([#863](https://github.com/AlexsJones/llmfit/issues/863)) ([c9a5678](https://github.com/AlexsJones/llmfit/commit/c9a567883e7827dcaa2230af027a5e8cc4b400ae))
* **providers:** resolve MLX community tags to catalog ids ([#854](https://github.com/AlexsJones/llmfit/issues/854)) ([#860](https://github.com/AlexsJones/llmfit/issues/860)) ([b79f2df](https://github.com/AlexsJones/llmfit/commit/b79f2dfd2e2020bd9f8dc4b3781fd017286a21d5))

## [1.1.9](https://github.com/AlexsJones/llmfit/compare/v1.1.8...v1.1.9) (2026-08-09)


### Bug Fixes

* **cli:** don't auto-spawn dashboard for read-only subcommands ([#838](https://github.com/AlexsJones/llmfit/issues/838)) ([e638ced](https://github.com/AlexsJones/llmfit/commit/e638ced5255a40a9fa0b00ac94e0f43e251d5ca9))
* **hardware:** match adapter names through OEM-mangled trademark symbols ([edf7af2](https://github.com/AlexsJones/llmfit/commit/edf7af2c56421f9e4ccf0a057df4e3496bf3a0e2))
* **hardware:** read 64-bit registry VRAM and full DIMM total for AMD APU UMA carveouts ([#817](https://github.com/AlexsJones/llmfit/issues/817)) ([c57afd3](https://github.com/AlexsJones/llmfit/commit/c57afd3e2dace008cc0fc6d5c913be25b83ba90f)), closes [#810](https://github.com/AlexsJones/llmfit/issues/810)
* **hardware:** read true Windows VRAM from the display driver registry ([#831](https://github.com/AlexsJones/llmfit/issues/831)) ([bd7f07a](https://github.com/AlexsJones/llmfit/commit/bd7f07a554f5a17e47513a3b544f1e08a96cd25f)), closes [#830](https://github.com/AlexsJones/llmfit/issues/830)
* **hardware:** skip legacy Intel HD GPUs ([#841](https://github.com/AlexsJones/llmfit/issues/841)) ([0943a50](https://github.com/AlexsJones/llmfit/commit/0943a505eef636f9e3c97e2ffec0705bfc0aabe2))
* normalize llama.cpp GGUF model IDs ([#833](https://github.com/AlexsJones/llmfit/issues/833)) ([03c487d](https://github.com/AlexsJones/llmfit/commit/03c487d802754d59eb7eafc14bc69e1a4f0cc22b))
* **plan:** grade run_paths fit_level against the machine's real memory pools ([#813](https://github.com/AlexsJones/llmfit/issues/813)) ([6e72c22](https://github.com/AlexsJones/llmfit/commit/6e72c2204f253c666d70277d20856b90bbae274e))
* **plan:** honour CalcConfig so plan and fit agree under tuned settings ([#834](https://github.com/AlexsJones/llmfit/issues/834)) ([db72ff9](https://github.com/AlexsJones/llmfit/commit/db72ff98ab34b998f519e03e584e47b866cdeb88))
* **plan:** route speed estimates through fit.rs so MoE models aren't 4x underestimated ([#807](https://github.com/AlexsJones/llmfit/issues/807)) ([e7683c1](https://github.com/AlexsJones/llmfit/commit/e7683c17e4cce700f86b3e7e67ffaa9a87538dcd))
* resolve generic AMD/ATI APU identity ([#842](https://github.com/AlexsJones/llmfit/issues/842)) ([0474cd7](https://github.com/AlexsJones/llmfit/commit/0474cd7bc8a754ef38df82a04ddf6651e959c974))
* **share:** give the declared memory tier a floor below 8 GB ([#818](https://github.com/AlexsJones/llmfit/issues/818)) ([34b050a](https://github.com/AlexsJones/llmfit/commit/34b050a9a2c4039fca07188b46fe128ac0ec4161)), closes [#816](https://github.com/AlexsJones/llmfit/issues/816)
* **share:** strip absolute GGUF paths from the pending store model field ([#820](https://github.com/AlexsJones/llmfit/issues/820)) ([777f2c4](https://github.com/AlexsJones/llmfit/commit/777f2c48a7d036ddb6bee43fe9578b7a67c474fd))

## [1.1.8](https://github.com/AlexsJones/llmfit/compare/v1.1.7...v1.1.8) (2026-08-04)


### Features

* **tui:** show per-preset benchmark counts in the hardware picker ([16663ae](https://github.com/AlexsJones/llmfit/commit/16663ae36b19e1d81ea13f51879d578ece089442))


### Bug Fixes

* **scraper:** drop catalog entries carrying credential-shaped strings ([de79d9a](https://github.com/AlexsJones/llmfit/commit/de79d9a7206504a9d0a5edc5d10f1f08b8ae2ff5))
* **tui:** keep UI responsive while fetching the benchmark leaderboard ([6056794](https://github.com/AlexsJones/llmfit/commit/6056794baf8fa0f0348b2bc7fca4dda849f6a18d))

## [1.1.7](https://github.com/AlexsJones/llmfit/compare/v1.1.6...v1.1.7) (2026-08-02)


### Features

* **cli:** add provider filter to fit ([#823](https://github.com/AlexsJones/llmfit/issues/823)) ([bb5a341](https://github.com/AlexsJones/llmfit/commit/bb5a341e525f2d73230162ea1f35a0cbe9183250))
* detect RamaLama store models via `ramalama ls` when no server is running ([#744](https://github.com/AlexsJones/llmfit/issues/744)) ([850e809](https://github.com/AlexsJones/llmfit/commit/850e80900a583ebb07f8efeab07589dcfd444d92))
* **tui:** mark list rows matched through a GGUF source ([#814](https://github.com/AlexsJones/llmfit/issues/814)) ([ba1db79](https://github.com/AlexsJones/llmfit/commit/ba1db7906c99046277d10e24a6f38dd12b3225e1))
* **tui:** spell out active advanced range filters instead of cryptic R/M markers ([8aee7ce](https://github.com/AlexsJones/llmfit/commit/8aee7cefb95a24c9b5179eb9ad5a07e72b1c2141))


### Bug Fixes

* **hardware:** detect Jetson/Tegra Orin iGPU as unified memory ([#792](https://github.com/AlexsJones/llmfit/issues/792)) ([0e37d07](https://github.com/AlexsJones/llmfit/commit/0e37d07d9e7f3d9a056049b4decd8186401107ee))
* poll LM Studio's real download status endpoint (/api/v1/models/download/status/:job_id) and correct stale docs ([f744292](https://github.com/AlexsJones/llmfit/commit/f744292f86f559acefd9d91adb435e5bd23f93b8))
* send HF repo URLs to LM Studio downloads and parse single-object POST responses ([b7fe566](https://github.com/AlexsJones/llmfit/commit/b7fe5660739ed4a38e8ff8a68887564649b6c65f))

## [1.1.6](https://github.com/AlexsJones/llmfit/compare/v1.1.5...v1.1.6) (2026-07-21)


### Features

* **tui:** [SIMULATED] GPU indicator and / search in the community leaderboard ([7584ce8](https://github.com/AlexsJones/llmfit/commit/7584ce803539dba79c8cb640079ee5bb26490420))
* **tui:** [SIMULATED] GPU indicator and / search in the community leaderboard ([c3bcb14](https://github.com/AlexsJones/llmfit/commit/c3bcb1414543fbffe06ea67669de76491da3c548))


### Bug Fixes

* **tui:** let plan-mode text fields accept q/j/k instead of treating them as bindings ([7b8491f](https://github.com/AlexsJones/llmfit/commit/7b8491f6d6c3c2238dcb0ddda4bcf798a2f13b2a)), closes [#781](https://github.com/AlexsJones/llmfit/issues/781)
* **tui:** plan-mode text fields no longer treat q/j/k as bindings ([cac6b58](https://github.com/AlexsJones/llmfit/commit/cac6b5894670ecfb9f1d9b5b0c1e9d69c32e88f6))

## [1.1.5](https://github.com/AlexsJones/llmfit/compare/v1.1.4...v1.1.5) (2026-07-20)


### Bug Fixes

* don't offer MLX downloads for AWQ/GPTQ repos; verify the mlx-community fallback exists before pulling ([1cc50ff](https://github.com/AlexsJones/llmfit/commit/1cc50ffc122c8d77eeb85916884005b29daef4a1))
* **providers,tui:** stop offering MLX downloads for AWQ/GPTQ repos and verify the mlx-community fallback exists ([e36d832](https://github.com/AlexsJones/llmfit/commit/e36d8325b873c68d8cd2f2d35765cca157e6ba26)), closes [#294](https://github.com/AlexsJones/llmfit/issues/294)

## [1.1.4](https://github.com/AlexsJones/llmfit/compare/v1.1.3...v1.1.4) (2026-07-19)


### Features

* **api:** expose usable_context and effective_context_length in the models envelope ([086def6](https://github.com/AlexsJones/llmfit/commit/086def6858a654bcad13ad2cd151b5b0690e2e34))
* **api:** unify fit envelope serializers, exposing parity fields on REST/MCP ([2fb0a1c](https://github.com/AlexsJones/llmfit/commit/2fb0a1ca958286bfa28d56b2f1f9be5521857844))
* **api:** unify fit envelope serializers, exposing parity fields on REST/MCP ([c6bdccc](https://github.com/AlexsJones/llmfit/commit/c6bdccc2cb501ea63ad9936d3281c4e6237ab609))
* **cli:** expose usable_context and effective_context_length in JSON ([edcd6ef](https://github.com/AlexsJones/llmfit/commit/edcd6efebe0315d44b98753483c94a28f718c552))
* **core:** report macOS GPU-available unified memory ([2e845e7](https://github.com/AlexsJones/llmfit/commit/2e845e73ffc5564214be4d4deac690f855af098a))
* **core:** report macOS GPU-available unified memory ([f082483](https://github.com/AlexsJones/llmfit/commit/f082483c77e58c2015b7de303c7c4c88d7cf0627))


### Bug Fixes

* **ci:** list Cargo.lock/Cargo.toml separately in workflow path filters ([1af2174](https://github.com/AlexsJones/llmfit/commit/1af21740a95fca88cd8ebcad3342cfde868324db))
* **ci:** list Cargo.lock/Cargo.toml separately in workflow path filters ([6d1cb1c](https://github.com/AlexsJones/llmfit/commit/6d1cb1cf3684d5c96ba4d6c71026aa00366c9e10))
* **core:** clamp GPU-available display to the shared pool ([7d188b5](https://github.com/AlexsJones/llmfit/commit/7d188b5683b6f3de524d5a4af4771caee80293b2))
* **core:** clear gpu_available_gb on overrides; drop redundant sysctl check ([c67a4eb](https://github.com/AlexsJones/llmfit/commit/c67a4eb4357e7f1054881c216b7e90af47839cdb))
* **tui:** force a full clear after entering the alternate screen ([34df3dc](https://github.com/AlexsJones/llmfit/commit/34df3dc6ff1377108bb6892fca5e69fc384a59c1))
* **tui:** force a full clear after entering the alternate screen ([ebf045c](https://github.com/AlexsJones/llmfit/commit/ebf045cf5ddb40b1d13a3689f41b376c45de6fc4)), closes [#732](https://github.com/AlexsJones/llmfit/issues/732)

## [1.1.3](https://github.com/AlexsJones/llmfit/compare/v1.1.2...v1.1.3) (2026-07-14)


### Features

* add NCAI VAETKI model to curated model database ([bdbf338](https://github.com/AlexsJones/llmfit/commit/bdbf338010ebeac9d5797beb42993b8c31845bcd))
* add RamaLama as a detection provider ([5bef0b2](https://github.com/AlexsJones/llmfit/commit/5bef0b2e49920acee70a354e802f8656097106fb))


### Bug Fixes

* **hardware:** read discrete Intel Arc VRAM from sysfs (xe/i915) ([9bbaa8d](https://github.com/AlexsJones/llmfit/commit/9bbaa8d0542ab2e5ad4ee5691e95b6ddf37667d6))
* **hardware:** read discrete Intel Arc VRAM from sysfs (xe/i915) ([9fbbcb8](https://github.com/AlexsJones/llmfit/commit/9fbbcb8312e6989d7b35f7ae24c7b36562ccce68)), closes [#609](https://github.com/AlexsJones/llmfit/issues/609)
* match Unsloth `-UD` dynamic GGUFs to catalog models ([b3de39d](https://github.com/AlexsJones/llmfit/commit/b3de39dac4339df45f4ddff9ac71a6dbbf9fdc10))
* match Unsloth `-UD` dynamic GGUFs to catalog models ([e9b66be](https://github.com/AlexsJones/llmfit/commit/e9b66be1506095fbd905fbe3d9b9c2d1c13a7f03))
* name AMD unified APUs when rocm-smi reports "N/A", gate junk shares ([ba96f4c](https://github.com/AlexsJones/llmfit/commit/ba96f4c3cbdb6e1cc2dcbb8db7f390e625b02193))
* name AMD unified APUs when rocm-smi reports "N/A", gate junk shares ([e282011](https://github.com/AlexsJones/llmfit/commit/e282011f58bf0582ad606a907d51c9b743ea0b6e))
* **providers:** detect oMLX as an MLX runtime ([f649952](https://github.com/AlexsJones/llmfit/commit/f649952c39028dd2da06c3461efe8b43b9fdbe3b))
* **providers:** show LM Studio/Docker Desktop as installed when idle ([bca491e](https://github.com/AlexsJones/llmfit/commit/bca491e380fbeb37719a80b6f2f94838750078b9))
* **providers:** show LM Studio/Docker Desktop as installed when idle ([5a22add](https://github.com/AlexsJones/llmfit/commit/5a22add2266e9079e6853f187de1fff3904ff6b1)), closes [#731](https://github.com/AlexsJones/llmfit/issues/731)
* **serve:** include per-GPU memory_bandwidth_gbps in /api/v1/system ([ce3f7bf](https://github.com/AlexsJones/llmfit/commit/ce3f7bfcccd56567a1c5b75c5770347d1acd668b))
* **serve:** include per-GPU memory_bandwidth_gbps in /api/v1/system ([8b9b7aa](https://github.com/AlexsJones/llmfit/commit/8b9b7aa3c2cbf05028cfbd44a636d512bb87e687)), closes [#747](https://github.com/AlexsJones/llmfit/issues/747)

## [1.1.2](https://github.com/AlexsJones/llmfit/compare/v1.1.1...v1.1.2) (2026-07-10)


### Features

* **share:** ship the registered OAuth App client id — interactive login enabled ([a94ffcb](https://github.com/AlexsJones/llmfit/commit/a94ffcbe9412f0974224c87290ae01f89d01e009))
* **share:** ship the registered OAuth App client id — interactive login enabled ([325f8a3](https://github.com/AlexsJones/llmfit/commit/325f8a3ff34adf0772990335e93f1efad212d735))

## [1.1.1](https://github.com/AlexsJones/llmfit/compare/v1.1.0...v1.1.1) (2026-07-10)


### Features

* **bench:** ship merged community benchmarks to every user in the next release ([f2fd476](https://github.com/AlexsJones/llmfit/commit/f2fd47672ff1b81bacdba3169e163f235a32070a))
* **bench:** ship merged community benchmarks to every user in the next release ([5c46f92](https://github.com/AlexsJones/llmfit/commit/5c46f92a2411edbfa7a829cc0e4c92f355189d76))

## [1.1.0](https://github.com/AlexsJones/llmfit/compare/v1.0.1...v1.1.0) (2026-07-10)


### Features

* bench --share — contribute benchmarks as PRs without the gh CLI (RFC [#710](https://github.com/AlexsJones/llmfit/issues/710)) ([5114694](https://github.com/AlexsJones/llmfit/commit/51146943d75d09faeb7cc7412f32984638679ee7))
* **bench:** add --share to contribute benchmarks via PR without gh CLI ([721eb66](https://github.com/AlexsJones/llmfit/commit/721eb666ab4c0fc15e3ea75a510aacb127d04a5d))
* **bench:** detect llama-server as a first-class provider ([6dc367b](https://github.com/AlexsJones/llmfit/commit/6dc367be97329be00301a8aeeb63fc753d0c9ac2))
* **bench:** local benchmark store — save runs, share the backlog later ([0e22a75](https://github.com/AlexsJones/llmfit/commit/0e22a75abc2da4da0f8c51797f79f391fc74cd3c))
* **bench:** local store follow-ups — share backlog, dedup PRs, local-measurement overrides + calibration ([390cbf1](https://github.com/AlexsJones/llmfit/commit/390cbf1c6726580c308cc9113df0eede7ae7dba1))
* **fit:** local benchmark runs override estimated tok/s ([274c048](https://github.com/AlexsJones/llmfit/commit/274c048bc3366bc74851128062cce27e81287d88))
* **fit:** purge test-stub catalog entries; calibrate estimates from local benchmarks ([fb049c2](https://github.com/AlexsJones/llmfit/commit/fb049c210c13f65c0d77ac8da0ce50aec7c0b332))
* **share:** reuse open benchmark PR and make submissions idempotent ([52f3afb](https://github.com/AlexsJones/llmfit/commit/52f3afb10b6fb521d880bae896cae15b117d9c69))
* **tui:** expose installed/GGUF availability filter in the Filter modal ([dd940d5](https://github.com/AlexsJones/llmfit/commit/dd940d5288980c8ee9cac5724d4a75318d4be9d3))
* **tui:** filter by installed models in the Filter modal ([75f4f1e](https://github.com/AlexsJones/llmfit/commit/75f4f1ec773435288b59ff83e699091bef253820))
* **tui:** offer to benchmark the selected model on entering leaderboard ([61f6a47](https://github.com/AlexsJones/llmfit/commit/61f6a4705c5b72e0838aa957ef4507efde86bfaa))


### Bug Fixes

* **data:** verify GGUF source provenance; unlink wrong-model quants ([63b2d3a](https://github.com/AlexsJones/llmfit/commit/63b2d3aada13d87b276666497074c8c816d8805b))
* **providers:** stop marking whole model families as installed for llama.cpp ([f839633](https://github.com/AlexsJones/llmfit/commit/f8396335b0fe748555e0764f0386ab7e17fac73e))
* **tests:** pin GitHub-credential state in bench-offer toggle test ([618ba16](https://github.com/AlexsJones/llmfit/commit/618ba162a146b623711202264a3405695be1a037))
* **tests:** pin GitHub-credential state in bench-offer toggle test ([fb5caff](https://github.com/AlexsJones/llmfit/commit/fb5caffc371907d53578c1919bf6ffa5a1616b11))

## [1.0.1](https://github.com/AlexsJones/llmfit/compare/v1.0.0...v1.0.1) (2026-07-09)


### Bug Fixes

* bump internal llmfit-core version requirement to 1.0.0 ([7274a45](https://github.com/AlexsJones/llmfit/commit/7274a450a04107b3272cf958a5f20e18a516a406))

## [1.0.0](https://github.com/AlexsJones/llmfit/compare/v0.9.38...v1.0.0) (2026-07-09)


### Features

* add global --tui flag to force interactive TUI ([749b22f](https://github.com/AlexsJones/llmfit/commit/749b22fcd30d72fb2c57a1b1c91af3d834c68c3f))
* add global --tui flag to force interactive TUI ([#547](https://github.com/AlexsJones/llmfit/issues/547)) ([f0146b1](https://github.com/AlexsJones/llmfit/commit/f0146b1b4e3d1233fe9a3dc4dcbcc84f5aa6ca83))
* add model language metadata ([784af4d](https://github.com/AlexsJones/llmfit/commit/784af4d8c17c6c16762c0ca9fb1f0a19072916a3))
* add TTS model discovery ([40a69f6](https://github.com/AlexsJones/llmfit/commit/40a69f62697a5d92af38f8f24d337b3b2eac648f))
* auto-detect system RAM bandwidth for MoE-offload estimates ([c10f567](https://github.com/AlexsJones/llmfit/commit/c10f567a7c355e5d52586a44d778b7553fed2bfd))
* auto-detect system RAM bandwidth for MoE-offload estimates ([f469543](https://github.com/AlexsJones/llmfit/commit/f469543c9c13b762748af20c60ec9fb9ea971c3d))
* discover TTS language metadata in scraper ([74cd130](https://github.com/AlexsJones/llmfit/commit/74cd1306197000a8573cb102a51e4ca47262d923))
* estimate basis + measured tok/s provenance ([#292](https://github.com/AlexsJones/llmfit/issues/292)) ([93f6806](https://github.com/AlexsJones/llmfit/commit/93f6806fb0cd50fec555ab0166acc71f1d483231))
* expose estimate basis and local verification commands ([#292](https://github.com/AlexsJones/llmfit/issues/292)) ([af54caf](https://github.com/AlexsJones/llmfit/commit/af54caf3a35c85f394df2c22ba26c9c6b6b5a98c))
* pin Huihui-Qwen3.6-35B-A3B-abliterated and add GGUF source ([d048900](https://github.com/AlexsJones/llmfit/commit/d048900953dc4196a5bf59a4af692558cb5cc282))
* pin Huihui-Qwen3.6-35B-A3B-abliterated and add GGUF source ([#656](https://github.com/AlexsJones/llmfit/issues/656)) ([e0a5654](https://github.com/AlexsJones/llmfit/commit/e0a56545387b05f4f966a0e8e5d07c0c66a14276))
* surface community-measured tok/s when hardware matches benchmark data ([34eca7e](https://github.com/AlexsJones/llmfit/commit/34eca7e8432c42ccf0fb20a36b1e839f827dfb80))
* surface community-measured tok/s when hardware matches benchmark data ([730cc5d](https://github.com/AlexsJones/llmfit/commit/730cc5d1e404a672671c9d2633866d1557c38002))


### Bug Fixes

* harden AMD sysfs GPU detection against silent card drops ([#303](https://github.com/AlexsJones/llmfit/issues/303), [#638](https://github.com/AlexsJones/llmfit/issues/638)) ([84a6cfa](https://github.com/AlexsJones/llmfit/commit/84a6cfa7c430906d77b8803fec28e5c362461a3c))
* harden AMD sysfs GPU detection against silent card drops ([#303](https://github.com/AlexsJones/llmfit/issues/303), [#638](https://github.com/AlexsJones/llmfit/issues/638)) ([4dc94ca](https://github.com/AlexsJones/llmfit/commit/4dc94ca3fca3601dcbf040128ae4ed9b699875e3))
* keep text generation discovery budget ([5b55e2c](https://github.com/AlexsJones/llmfit/commit/5b55e2c5710f28b2ff79e9cde4ba4f94df6f9fd2))
* mark TTS models as unsupported runtime ([5ca524e](https://github.com/AlexsJones/llmfit/commit/5ca524e6ea8a23d93c4a130971f99f837c82226d))
* **ollama:** don't mark cloud models as locally installed (closes [#619](https://github.com/AlexsJones/llmfit/issues/619)) ([580afee](https://github.com/AlexsJones/llmfit/commit/580afee47da41837d27f51cadfba99e1cbed4022))
* preserve popularity metadata through scraper merge and discovery ([b2b35d6](https://github.com/AlexsJones/llmfit/commit/b2b35d60d15e93953e73061a336ad0368c04572c))
* resolve [#171](https://github.com/AlexsJones/llmfit/issues/171) — Include ONNX models. ([9939e67](https://github.com/AlexsJones/llmfit/commit/9939e67b309b24252e1838bdc231d3a1d0885704))
* support TTS catalog metadata ([c98b3d5](https://github.com/AlexsJones/llmfit/commit/c98b3d5fa72418b65a1e84c5cb5d1eb8a310b857))
* use cross-platform which crate for binary detection in TUI ([55d77ec](https://github.com/AlexsJones/llmfit/commit/55d77ecd0f66f670641ead6da19ffd8fec2bcf3c))
* use cross-platform which crate for binary detection in TUI ([d450daa](https://github.com/AlexsJones/llmfit/commit/d450daac08313145687d366d1cc6dc4db57046fe))
* wire onnx catalog into model database ([f2e7dba](https://github.com/AlexsJones/llmfit/commit/f2e7dbafce1aba08e76d18494c1e556141ac2a13))


### Miscellaneous Chores

* cut 1.0.0 ([21ebc84](https://github.com/AlexsJones/llmfit/commit/21ebc847dede0eb05b214296c075d8d2f21c51c5))

## [0.9.38](https://github.com/AlexsJones/llmfit/compare/v0.9.37...v0.9.38) (2026-07-04)


### Bug Fixes

* **docker:** drop COPY of removed root data/ directory ([a4445c7](https://github.com/AlexsJones/llmfit/commit/a4445c70885ee399a5b8e39b4ded938a09230064))
* **docker:** drop COPY of removed root data/ directory ([5bb514d](https://github.com/AlexsJones/llmfit/commit/5bb514d130964311617269b0cffd4663a31522e3))

## [0.9.37](https://github.com/AlexsJones/llmfit/compare/v0.9.36...v0.9.37) (2026-07-03)


### Features

* **calibration:** weekly benchmark refresh + estimate-accuracy audit ([#112](https://github.com/AlexsJones/llmfit/issues/112)/[#119](https://github.com/AlexsJones/llmfit/issues/119)) ([5548723](https://github.com/AlexsJones/llmfit/commit/55487236685fde60a2be09580fe892daeb6a9b8b))
* **calibration:** weekly benchmark refresh + estimate-accuracy audit against measured data ([6c40dcf](https://github.com/AlexsJones/llmfit/commit/6c40dcf3127ada85a47cb4023c41fee28d33ec3e))
* **claim:** JSON output for programmatic consumers (llmfit-dra M0) ([f469c22](https://github.com/AlexsJones/llmfit/commit/f469c22cb48cc8e15b33119cd7cf166474ab50a7))
* **claim:** machine-readable JSON output via the global --json flag ([1636e51](https://github.com/AlexsJones/llmfit/commit/1636e51bb8b452b6c9ab8e47f38e0ac764f25f2f))


### Bug Fixes

* **calibration:** exclude speculative-decoding/MTP runs from the accuracy audit ([1c058aa](https://github.com/AlexsJones/llmfit/commit/1c058aa22bd57456487a15aa618155fd1340ef26))

## [0.9.36](https://github.com/AlexsJones/llmfit/compare/v0.9.35...v0.9.36) (2026-07-03)


### Features

* add 'llmfit doctor' hardware diagnostic report for bug reports ([53663bc](https://github.com/AlexsJones/llmfit/commit/53663bcb9935d79c6f959b357d99d622d6cbcef1))
* add `llmfit doctor` hardware diagnostic report ([bcd7dc0](https://github.com/AlexsJones/llmfit/commit/bcd7dc0c89b48909cfdd0ce20813bd58a2e84aeb))
* add issue templates for bug reports ([bab1fe9](https://github.com/AlexsJones/llmfit/commit/bab1fe9166a037aac1e3d4da10484e0f91812bc1))
* request 'llmfit doctor' output in the bug report template ([b4069d9](https://github.com/AlexsJones/llmfit/commit/b4069d927b9f7d271664d9e24324b3fe5716fa29))
* **scoring:** benchmark-informed task alignment per use case ([ce6d37e](https://github.com/AlexsJones/llmfit/commit/ce6d37e034b3978e687a00589ac7ce10e81ae7e9))
* **scoring:** benchmark-informed task alignment per use case (issue [#150](https://github.com/AlexsJones/llmfit/issues/150)) ([c994615](https://github.com/AlexsJones/llmfit/commit/c994615357f1b2577ba5096d7d176cf928f27a56))
* serve over a Unix domain socket (--unix-socket) ([de62c2b](https://github.com/AlexsJones/llmfit/commit/de62c2bc7e2af432771e0036b35e5fb76a50ed7e))
* serve over a Unix domain socket (--unix-socket) ([03d6ca5](https://github.com/AlexsJones/llmfit/commit/03d6ca5170df4f924b3bf24e94f27035fa26bb6a))
* show usable context per model (native→achievable) in TUI, CLI, and JSON ([e33a3a3](https://github.com/AlexsJones/llmfit/commit/e33a3a31be5a7a7b3953c4f33a02732c1790353c)), closes [#621](https://github.com/AlexsJones/llmfit/issues/621)
* usable-context display — native→achievable (closes [#621](https://github.com/AlexsJones/llmfit/issues/621)) ([1706929](https://github.com/AlexsJones/llmfit/commit/1706929ea367fd137117173f56827640bc04404c))
* user-local custom model overlay (closes [#451](https://github.com/AlexsJones/llmfit/issues/451)) ([decef82](https://github.com/AlexsJones/llmfit/commit/decef827b3785df9a5c785b49ed128f98d5c3aaa))
* user-local custom model overlay (custom_models.json) ([e55c8de](https://github.com/AlexsJones/llmfit/commit/e55c8dec388a1788b6093e0ef4c1091149cfe3d9)), closes [#451](https://github.com/AlexsJones/llmfit/issues/451)


### Bug Fixes

* guard optional attribute lookups in generated claim CEL ([c6f481f](https://github.com/AlexsJones/llmfit/commit/c6f481f27557d3e0fd6fc584fd1b1fa008ff95a4))
* guard optional attribute lookups in generated claim CEL ([a6f3c6a](https://github.com/AlexsJones/llmfit/commit/a6f3c6a6bc11e3a4c141dc7e0c3891263958a712))
* **hardware:** correct Intel GPU detection — iGPUs get the unified RAM pool, dGPUs get Vulkan VRAM ([4834767](https://github.com/AlexsJones/llmfit/commit/4834767462a7ac939ddb0306796e9661913f8310))
* **hardware:** detect generic-named MI50-class accelerators (issue [#638](https://github.com/AlexsJones/llmfit/issues/638)) ([180f484](https://github.com/AlexsJones/llmfit/commit/180f4844630e4ca08e8971482a615564d5be64f8))
* **hardware:** don't drop large-VRAM AMD accelerators with generic ROCm names ([bf16eb8](https://github.com/AlexsJones/llmfit/commit/bf16eb8e87b31e1c0f5c6154e82f7b8967d54085))
* **hardware:** Intel iGPU unified-memory pool + discrete Arc VRAM via Vulkan (issue [#609](https://github.com/AlexsJones/llmfit/issues/609)) ([a120aa3](https://github.com/AlexsJones/llmfit/commit/a120aa38d9410b2d874bbe7c70653b4f2c1920b7))
* **schema:** add 'audio' to capability enum ([a812232](https://github.com/AlexsJones/llmfit/commit/a812232f0eb02dc66544e508fe6e5e587acbd1f0))

## [0.9.35](https://github.com/AlexsJones/llmfit/compare/v0.9.34...v0.9.35) (2026-07-02)


### Features

* add claim subcommand generating Kubernetes DRA ResourceClaims ([08547ef](https://github.com/AlexsJones/llmfit/commit/08547efa277dd3f733ecdf72312a3376fbc2a01b))
* add claim subcommand generating Kubernetes DRA ResourceClaims ([3369a49](https://github.com/AlexsJones/llmfit/commit/3369a492630f357c65e2344de18b5a2e35ed4950))
* expose GPU memory bandwidth in system JSON and add Strix Halo entries ([3bfd334](https://github.com/AlexsJones/llmfit/commit/3bfd33406b071f48fddc7fb6e99fe62e55096511))


### Bug Fixes

* reset list cursor to top when the search query changes ([5e4dc7b](https://github.com/AlexsJones/llmfit/commit/5e4dc7b1e578c5a2366a8f7b94220d68178e2fae))
* reset list cursor to top when the search query changes ([43884f5](https://github.com/AlexsJones/llmfit/commit/43884f500a9b392b03bc2d2bc539ba6430d954fd)), closes [#657](https://github.com/AlexsJones/llmfit/issues/657)

## [0.9.34](https://github.com/AlexsJones/llmfit/compare/v0.9.33...v0.9.34) (2026-06-28)


### Bug Fixes

* pin Docker builder to bookworm to match runtime glibc ([f13a633](https://github.com/AlexsJones/llmfit/commit/f13a6332e62713b22bf96b7a26b551f43caed831))
* pin Docker builder to bookworm to match runtime glibc ([48caf17](https://github.com/AlexsJones/llmfit/commit/48caf178baaf7e7c0f81bfd30f4972b404528cf7)), closes [#655](https://github.com/AlexsJones/llmfit/issues/655)

## [0.9.33](https://github.com/AlexsJones/llmfit/compare/v0.9.32...v0.9.33) (2026-06-23)


### Bug Fixes

* **docker:** bump builder image to rust 1.95 (sysinfo MSRV) ([b63a142](https://github.com/AlexsJones/llmfit/commit/b63a14244d93fb1fdd50b2f49c96abaac872b977))
* **docker:** bump builder image to rust 1.95 (sysinfo MSRV) ([b943f3a](https://github.com/AlexsJones/llmfit/commit/b943f3a84a63e77a740acacd38a09c69774dda8c))

## [0.9.32](https://github.com/AlexsJones/llmfit/compare/v0.9.31...v0.9.32) (2026-06-23)


### Features

* add NCAI VAETKI models to curated model database ([b3c04a8](https://github.com/AlexsJones/llmfit/commit/b3c04a82055875b27a8808131df8f41e544ca759))
* **analysis:** add InstalledIndex and build_model_fits to consolidate provider detection ([33dce8b](https://github.com/AlexsJones/llmfit/commit/33dce8bbb9f8a527c48fec07152fa2c3a0983784))
* **data:** add Whisper/ASR model entries + audio support roadmap ([27bae48](https://github.com/AlexsJones/llmfit/commit/27bae4878f798c7069f936de6fa9ed5b1dcc3312))
* **python:** add riscv64 wheel build ([e12bb85](https://github.com/AlexsJones/llmfit/commit/e12bb85abdd752e632930c3086a4afc935e9a4a6))
* **python:** add riscv64 wheel build ([cb377f4](https://github.com/AlexsJones/llmfit/commit/cb377f45595b745d7bf0963ab1c86b807c210b01))


### Bug Fixes

* bundle WebView2 bootstrapper for Windows desktop app ([c72103b](https://github.com/AlexsJones/llmfit/commit/c72103b784134b8cc66725d4e8e9c36b0d01e64d))
* **fit:** CPU-only models that fit with headroom reach Good, not Marginal ([aad4c37](https://github.com/AlexsJones/llmfit/commit/aad4c373285e328bcbab72577ee49d62cca1515d))
* **fit:** CPU-only models that fit with headroom reach Good, not Marginal ([0ced1b7](https://github.com/AlexsJones/llmfit/commit/0ced1b775cb39f783cabf4411d25e1e1aa188015))
* **hardware:** detect all GPUs across sysfs, ROCm tabular, and fit pool ([0989ca2](https://github.com/AlexsJones/llmfit/commit/0989ca2dc443f782cf34cec709e989c23f234178))
* **hardware:** ROCm tabular multi-GPU parsing + summed fit VRAM pool ([4e27617](https://github.com/AlexsJones/llmfit/commit/4e27617baaeaf1902131f59c71763de360ef6837))
* **scoring:** MoE active-param quality, recency bonus, smooth fit curve ([c499c00](https://github.com/AlexsJones/llmfit/commit/c499c000948cb620564d9c8433df5b8b5d36880d))
* **scoring:** MoE active-param quality, recency bonus, smooth fit curve ([2db3e55](https://github.com/AlexsJones/llmfit/commit/2db3e552ad637437589e692bf91bc9ca69350925))
* **scoring:** treat headroom as a perfect fit (one-sided fit curve) ([235be33](https://github.com/AlexsJones/llmfit/commit/235be33b1d8ada30693f72b48b48d50bd48df5a9))
* **tui:** make provider filter input cursor-aware and ASCII-only ([933644e](https://github.com/AlexsJones/llmfit/commit/933644e4d1a80969cb7bfc1c5386423291a50132))


### Performance Improvements

* **analysis:** parallelize provider detection in detect_all with thread::scope ([d0660bc](https://github.com/AlexsJones/llmfit/commit/d0660bc72e601a7707caabb2f4e042a0701c491e))

## [0.9.31](https://github.com/AlexsJones/llmfit/compare/v0.9.30...v0.9.31) (2026-06-09)


### Features

* **lmstudio:** Add LMSTUDIO_API_KEY support for authenticated instances ([0dc2712](https://github.com/AlexsJones/llmfit/commit/0dc2712df4b4d947e0db371c98bf376d4da16c85))
* **lmstudio:** Add LMSTUDIO_API_KEY support for authenticated instances ([302cb53](https://github.com/AlexsJones/llmfit/commit/302cb535830e7e001c0735596d0c06da96fdc467))
* speed up provider navigation when holding shift (gh-571) ([f0d4783](https://github.com/AlexsJones/llmfit/commit/f0d4783dd99f4c12a0fe15d564d8bc787ef7c755))
* speed up provider navigation when holding shift (gh-571) ([7d74d7d](https://github.com/AlexsJones/llmfit/commit/7d74d7d4a93cb8c229868b00d8bc3385005e3551))
* upgrade MiniMax default model to M3 ([d45a546](https://github.com/AlexsJones/llmfit/commit/d45a546ebd9eca78cb5e09f191321e67807112d2))
* upgrade MiniMax default model to M3 ([7407d10](https://github.com/AlexsJones/llmfit/commit/7407d1035ef7dd7b14ed50a1dc1f3f6e21a08a44))


### Bug Fixes

* add Gemma 4 QAT models and fallback HF search ([e40d3b8](https://github.com/AlexsJones/llmfit/commit/e40d3b8e00b1db1fae9234e34fadde8a8a3945a2))
* add Gemma 4 QAT models and fallback HF search ([9b4582f](https://github.com/AlexsJones/llmfit/commit/9b4582f0e45c02ffb09abaef649cc45e01344f63)), closes [#613](https://github.com/AlexsJones/llmfit/issues/613)
* **lmstudio:** empty string guard, README docs, and unit test for LMSTUDIO_API_KEY ([46f70b7](https://github.com/AlexsJones/llmfit/commit/46f70b790e3bd177e001469d04456ce1e20193c5))
* replace unsafe env mutation in tests with pure logic tests ([33047d8](https://github.com/AlexsJones/llmfit/commit/33047d85fab2913d09905922df9a3daef6b5a314))
* **tui:** handle search input cursor and overflow ([66f4c88](https://github.com/AlexsJones/llmfit/commit/66f4c887b37c617944a8bc14a1d0a20aedac9767))
* **tui:** handle search input cursor and overflow ([8596005](https://github.com/AlexsJones/llmfit/commit/85960054bbb88c961ffa4797006dd3475a8b4699))
* **tui:** handle unicode download directory input ([b34d164](https://github.com/AlexsJones/llmfit/commit/b34d164cb9f5baf60f3b14058599d0d13755e212))
* **tui:** handle unicode download directory input ([da120f8](https://github.com/AlexsJones/llmfit/commit/da120f8d6993dd2e6cfed899478b6796b1992221))
* **tui:** ignore modified key input in search ([6c0b697](https://github.com/AlexsJones/llmfit/commit/6c0b69701e8ec9be28a7a98bd0e94812f64a037c))
* **tui:** ignore modified key input in search ([8de0a1b](https://github.com/AlexsJones/llmfit/commit/8de0a1b5a0627327f82360f9c9ced2ca71cfc4a7))
* use GGUF metadata for param counts in GGUF-only repos ([3f9b22b](https://github.com/AlexsJones/llmfit/commit/3f9b22bb032a3b4444750ddfca12acfdf96e27df))
* use GGUF metadata for parameter counts in GGUF-only repos ([ff28cdd](https://github.com/AlexsJones/llmfit/commit/ff28cdd002f4777ab1857b0c6e669c3c7789a1cd)), closes [#622](https://github.com/AlexsJones/llmfit/issues/622)
* wrap env::set_var/remove_var in unsafe blocks for Rust 2024 edition ([55b7979](https://github.com/AlexsJones/llmfit/commit/55b79793d1aa8bd3ca6e6ab7d4f11c5f20f897f6))

## [0.9.30](https://github.com/AlexsJones/llmfit/compare/v0.9.29...v0.9.30) (2026-06-01)


### Features

* **tui:** fuzzy search in provider filter popup ([#600](https://github.com/AlexsJones/llmfit/issues/600)) ([b055a04](https://github.com/AlexsJones/llmfit/commit/b055a04beb50008c3d868aa7f43598ad6b614d33))

## [0.9.29](https://github.com/AlexsJones/llmfit/compare/v0.9.28...v0.9.29) (2026-05-27)


### Features

* open TUI with best-fit model preselected ([#582](https://github.com/AlexsJones/llmfit/issues/582)) ([834ee20](https://github.com/AlexsJones/llmfit/commit/834ee20ca2d3cb18fa10292afce6f9ba75acb9e5))
* rescrape model catalog and expand Ollama mappings ([#573](https://github.com/AlexsJones/llmfit/issues/573)) ([c3e3f0d](https://github.com/AlexsJones/llmfit/commit/c3e3f0d03fb9a83ced7a4c4ff0ba2ad6926db153))


### Bug Fixes

* align SortColumn::next with display order of columns in TUI ([#576](https://github.com/AlexsJones/llmfit/issues/576)) ([9e3477e](https://github.com/AlexsJones/llmfit/commit/9e3477e2165f0b379a003c64a9651fcfd54de6db))
* **core:** scan XDG cache path for HF models on macOS ([#568](https://github.com/AlexsJones/llmfit/issues/568)) ([#575](https://github.com/AlexsJones/llmfit/issues/575)) ([9ec7dd3](https://github.com/AlexsJones/llmfit/commit/9ec7dd35f7ab603e16caee163ed396f02a30a3ee))
* **release:** unblock downstream publish jobs when sign-windows fails ([18b581f](https://github.com/AlexsJones/llmfit/commit/18b581fcf2fd26b50bd0b559a71c2adc86f953f3)), closes [#581](https://github.com/AlexsJones/llmfit/issues/581)
* **release:** use always() to actually override transitive skip ([0d6aeb3](https://github.com/AlexsJones/llmfit/commit/0d6aeb3e245ec0574929717c8954f74a26120996))

## [0.9.28](https://github.com/AlexsJones/llmfit/compare/v0.9.27...v0.9.28) (2026-05-22)


### Features

* **tui:** add ollama_name field to JSON output ([#566](https://github.com/AlexsJones/llmfit/issues/566)) ([36b3181](https://github.com/AlexsJones/llmfit/commit/36b3181ccd8d6343d06a0de05f3a3838cc055e50))


### Bug Fixes

* **core:** detect GGUF models in HuggingFace cache for llama.cpp ([#568](https://github.com/AlexsJones/llmfit/issues/568)) ([6093bcc](https://github.com/AlexsJones/llmfit/commit/6093bcc952eee0b5a64141809665c8bc823e21d8))
* **tui:** include GGUF source providers in search and provider filter ([#569](https://github.com/AlexsJones/llmfit/issues/569)) ([8698b99](https://github.com/AlexsJones/llmfit/commit/8698b990aa73622e124c87ad2257fa32cae87e34))

## [0.9.27](https://github.com/AlexsJones/llmfit/compare/v0.9.26...v0.9.27) (2026-05-20)


### Bug Fixes

* **tui:** correct live-bench keybinding label from B to I ([7aae532](https://github.com/AlexsJones/llmfit/commit/7aae5326ef15018fccb9d1d9605252f75739a749))

## [0.9.26](https://github.com/AlexsJones/llmfit/compare/v0.9.25...v0.9.26) (2026-05-19)


### Bug Fixes

* **hardware:** detect distinct AMD GPU models in multi-GPU ROCm systems ([#559](https://github.com/AlexsJones/llmfit/issues/559)) ([a100552](https://github.com/AlexsJones/llmfit/commit/a100552a60876ad84ee3b092704a1f4b4dadc143)), closes [#550](https://github.com/AlexsJones/llmfit/issues/550)

## [0.9.25](https://github.com/AlexsJones/llmfit/compare/v0.9.24...v0.9.25) (2026-05-17)


### Features

* **scoring:** add generation-aware quality scoring ([#553](https://github.com/AlexsJones/llmfit/issues/553)) ([a3e0eb2](https://github.com/AlexsJones/llmfit/commit/a3e0eb27c57fe05298292f4c61699b9aed2824ea))
* **tui:** move provider detection to background threads for faster startup ([#554](https://github.com/AlexsJones/llmfit/issues/554)) ([9e8308d](https://github.com/AlexsJones/llmfit/commit/9e8308d3e6dccf83da35694233a53261902ebbf2))


### Bug Fixes

* **docker:** skip HTTP probe on Linux when Docker Desktop is not running ([#548](https://github.com/AlexsJones/llmfit/issues/548)) ([ce735c9](https://github.com/AlexsJones/llmfit/commit/ce735c95c39ab10bd936238b7ab611d336a13c12))

## [0.9.24](https://github.com/AlexsJones/llmfit/compare/v0.9.23...v0.9.24) (2026-05-12)


### Features

* add MCP server mode and NATS event publishing to llmfit serve ([#545](https://github.com/AlexsJones/llmfit/issues/545)) ([c4958f7](https://github.com/AlexsJones/llmfit/commit/c4958f7edb59225ffd569779fd8442915720bf03))


### Bug Fixes

* **hardware:** fix iGPU filtering on Ryzen 9 9950X where 2 GB iGPU passes the &gt;= 2 GB discrete GPU threshold ([#543](https://github.com/AlexsJones/llmfit/issues/543)) ([c655bc1](https://github.com/AlexsJones/llmfit/commit/c655bc1b2e10b5b0a13a123344755e450832a06d))
* MoE offload speed overestimate for Qwen3-Coder-Next ([#544](https://github.com/AlexsJones/llmfit/issues/544)) ([5bdc9df](https://github.com/AlexsJones/llmfit/commit/5bdc9df9d8e28168fdc4650741be71b715a11fc6))

## [0.9.23](https://github.com/AlexsJones/llmfit/compare/v0.9.22...v0.9.23) (2026-05-10)


### Features

* populate architecture metadata for precise KV cache and MoE speed estimation ([#539](https://github.com/AlexsJones/llmfit/issues/539)) ([bab8c01](https://github.com/AlexsJones/llmfit/commit/bab8c012771acec3bbd4a051fd3720379bb01e5d))


### Bug Fixes

* **bench:** implement 5 follow-up improvements to PR [#278](https://github.com/AlexsJones/llmfit/issues/278) ([#523](https://github.com/AlexsJones/llmfit/issues/523)) ([91fee77](https://github.com/AlexsJones/llmfit/commit/91fee7702a5728fd1b0b64459c8be024fc82051a))

## [0.9.22](https://github.com/AlexsJones/llmfit/compare/v0.9.21...v0.9.22) (2026-05-06)


### Features

* overhaul model discovery with cursor pagination, trending, and additive DB ([#537](https://github.com/AlexsJones/llmfit/issues/537)) ([93e9d67](https://github.com/AlexsJones/llmfit/commit/93e9d673cf54bde62dc7b24a1400c1cd89f70c1c))

## [0.9.21](https://github.com/AlexsJones/llmfit/compare/v0.9.20...v0.9.21) (2026-05-05)


### Bug Fixes

* add AutoRound format detection to prevent misclassification as GGUF ([#532](https://github.com/AlexsJones/llmfit/issues/532)) ([8214b1f](https://github.com/AlexsJones/llmfit/commit/8214b1f19bad2ed8e5b9e9ae98d203447c09fd36))

## [0.9.20](https://github.com/AlexsJones/llmfit/compare/v0.9.19...v0.9.20) (2026-05-04)


### Bug Fixes

* **lmstudio:** resolve HF repo IDs to direct GGUF file URLs for download ([#530](https://github.com/AlexsJones/llmfit/issues/530)) ([115a01d](https://github.com/AlexsJones/llmfit/commit/115a01d66e1a1689715dc1266d98a5887cc3d687))

## [0.9.19](https://github.com/AlexsJones/llmfit/compare/v0.9.18...v0.9.19) (2026-05-03)


### Features

* add llmfit bench for live inference benchmarking with quality metrics ([#278](https://github.com/AlexsJones/llmfit/issues/278)) ([8896fdb](https://github.com/AlexsJones/llmfit/commit/8896fdb861fa6950081c144ddf23d9eb24aef7ed))


### Bug Fixes

* **lmstudio:** wrap HuggingFace repo IDs in canonical URL for download ([#520](https://github.com/AlexsJones/llmfit/issues/520)) ([3399c70](https://github.com/AlexsJones/llmfit/commit/3399c70b6b2237c2285d92efe3ac1ebb2178b80e)), closes [#519](https://github.com/AlexsJones/llmfit/issues/519)
* **ollama:** treat OLLAMA_HOST=0.0.0.0 as a bind address and fall back to localhost ([#521](https://github.com/AlexsJones/llmfit/issues/521)) ([3a7bcf5](https://github.com/AlexsJones/llmfit/commit/3a7bcf52628161f142c9eed6151c9408f5af8ef4)), closes [#516](https://github.com/AlexsJones/llmfit/issues/516)

## [0.9.18](https://github.com/AlexsJones/llmfit/compare/v0.9.17...v0.9.18) (2026-04-30)


### Features

* **recommend:** add --output-llamacpp flag  ([#508](https://github.com/AlexsJones/llmfit/issues/508)) ([7c5925c](https://github.com/AlexsJones/llmfit/commit/7c5925c949878fe1015d815a1245734c75db1aca))


### Bug Fixes

* filter CPU Vulkan devices and suppress ROCm+Vulkan duplicates (fixes [#271](https://github.com/AlexsJones/llmfit/issues/271)) ([#328](https://github.com/AlexsJones/llmfit/issues/328)) ([fe8d3f0](https://github.com/AlexsJones/llmfit/commit/fe8d3f050a69b04589bf872e41001187fdd469ca))

## [0.9.17](https://github.com/AlexsJones/llmfit/compare/v0.9.16...v0.9.17) (2026-04-29)


### Features

* add benchmark cache with offline fallback ([928390b](https://github.com/AlexsJones/llmfit/commit/928390b467a78e9bf7b1f73f819acdea8044184b))
* add RWKV v7 G1f models (1.5B, 2.9B, 7.2B, 13.3B) ([#517](https://github.com/AlexsJones/llmfit/issues/517)) ([fab2bec](https://github.com/AlexsJones/llmfit/commit/fab2bec907db77ca63866a6c980bf8418d804b88)), closes [#515](https://github.com/AlexsJones/llmfit/issues/515)

## [0.9.16](https://github.com/AlexsJones/llmfit/compare/v0.9.15...v0.9.16) (2026-04-27)


### Features

* add community benchmarks view from localmaxxing.com ([4d0ffa7](https://github.com/AlexsJones/llmfit/commit/4d0ffa79d8f332b51d5fbc990815612bf03b5069))
* add hardware picker to benchmarks view (H key) ([21661b2](https://github.com/AlexsJones/llmfit/commit/21661b21fb28261502f915b62eb9691a5f837dcf))
* add vLLM inference provider ([bfb0bb2](https://github.com/AlexsJones/llmfit/commit/bfb0bb202b97bc0fc97973b3688e54e83397a195)), closes [#501](https://github.com/AlexsJones/llmfit/issues/501)
* **download:** add --output-dir flag to override cache path ([#499](https://github.com/AlexsJones/llmfit/issues/499)) ([f70409f](https://github.com/AlexsJones/llmfit/commit/f70409fc1c904100bc941c89aeea62b4fa8594b2))


### Bug Fixes

* add debug warning when util &gt; 1.0 in GPU-mode VRAM pressure calculation ([#513](https://github.com/AlexsJones/llmfit/issues/513)) ([92d0f63](https://github.com/AlexsJones/llmfit/commit/92d0f63c54669f4381be32c75c2b86532b1b0618)), closes [#496](https://github.com/AlexsJones/llmfit/issues/496)
* deduplicate AMD GPUs detected by both ROCm and Vulkan (fixes [#139](https://github.com/AlexsJones/llmfit/issues/139)) ([#314](https://github.com/AlexsJones/llmfit/issues/314)) ([43dd9fc](https://github.com/AlexsJones/llmfit/commit/43dd9fc075ec20fca1fcd1598c9bf98df32ad9de))
* match leaderboard API nested response schema ([4282eb4](https://github.com/AlexsJones/llmfit/commit/4282eb46331c8d14454baafe1af1760f28e80f48))

## [0.9.15](https://github.com/AlexsJones/llmfit/compare/v0.9.14...v0.9.15) (2026-04-25)


### Features

* add DeepSeek V4 model family ([#502](https://github.com/AlexsJones/llmfit/issues/502)) ([0fd800f](https://github.com/AlexsJones/llmfit/commit/0fd800fa1b6bbd7c3280c84b0c384e12ddf55539)), closes [#500](https://github.com/AlexsJones/llmfit/issues/500)
* make key 'g' cycle top/bottom ([#454](https://github.com/AlexsJones/llmfit/issues/454)) ([2ccb9bc](https://github.com/AlexsJones/llmfit/commit/2ccb9bc29c71ea333cde4ca99c6dbbf8cd29c6d4))


### Bug Fixes

* MoE min_vram regression — all experts must be in memory ([#497](https://github.com/AlexsJones/llmfit/issues/497)) ([b8f37fd](https://github.com/AlexsJones/llmfit/commit/b8f37fd8131d1cccc23f114634afd1b49cc89cfc))
* resolve a build warning for an unused variable ([#331](https://github.com/AlexsJones/llmfit/issues/331)) ([1e68d80](https://github.com/AlexsJones/llmfit/commit/1e68d8081140fa4303fb608180c19b0825f9a760))

## [0.9.14](https://github.com/AlexsJones/llmfit/compare/v0.9.13...v0.9.14) (2026-04-23)


### Features

* add Qwen3.6 models and refresh model database with discovery ([5397a8a](https://github.com/AlexsJones/llmfit/commit/5397a8ab43819f9c371588be06c3e2165118d78c))


### Bug Fixes

* MoE GPU-mode uses active params + UD-quant support ([#475](https://github.com/AlexsJones/llmfit/issues/475)) ([2768c0f](https://github.com/AlexsJones/llmfit/commit/2768c0f6dfc20bb90e9289188b7aa468f6c6e369))
* populate fit.installed in llmfit fit CLI command ([#491](https://github.com/AlexsJones/llmfit/issues/491)) ([2b67d2e](https://github.com/AlexsJones/llmfit/commit/2b67d2ee5e24a5dc2ad2ff84b2c954a8832d5070))

## [0.9.13](https://github.com/AlexsJones/llmfit/compare/v0.9.12...v0.9.13) (2026-04-22)


### Bug Fixes

* installed flag always false for models without explicit mapping ([#481](https://github.com/AlexsJones/llmfit/issues/481)) ([#492](https://github.com/AlexsJones/llmfit/issues/492)) ([7d4937f](https://github.com/AlexsJones/llmfit/commit/7d4937fc2564b7c9466fce060e09bd1b66d9a959))

## [0.9.12](https://github.com/AlexsJones/llmfit/compare/v0.9.11...v0.9.12) (2026-04-22)


### Features

* add --tool-use filter flag to fit command ([#465](https://github.com/AlexsJones/llmfit/issues/465)) ([0ffd8cd](https://github.com/AlexsJones/llmfit/commit/0ffd8cd010e013000c4147d5b99d22418ad41633))
* add Filter Popup (F key) with range filters, sort direction, and fit ([#458](https://github.com/AlexsJones/llmfit/issues/458)) ([d182cc3](https://github.com/AlexsJones/llmfit/commit/d182cc34b097dea79887cf30de690d4e39206814))


### Bug Fixes

* **ci:** pass crates.io token via env, not argv ([#487](https://github.com/AlexsJones/llmfit/issues/487)) ([7be5edb](https://github.com/AlexsJones/llmfit/commit/7be5edb3448e4a809ebe7a342189d762e09b1af7))
* fall back to 127.0.0.1 when localhost Ollama detection fails (fixes [#57](https://github.com/AlexsJones/llmfit/issues/57)) ([#319](https://github.com/AlexsJones/llmfit/issues/319)) ([126f81a](https://github.com/AlexsJones/llmfit/commit/126f81a141237808bb2db7e60bce3db02025f9f5))
* parse GPU name from rocm-smi output correctly ([#479](https://github.com/AlexsJones/llmfit/issues/479)) ([fca1984](https://github.com/AlexsJones/llmfit/commit/fca1984bc3bb8c8f4cac9e1965283a5071212aed))
* **providers:** prevent argument injection in hf and docker subprocess calls ([#329](https://github.com/AlexsJones/llmfit/issues/329)) ([319c0fe](https://github.com/AlexsJones/llmfit/commit/319c0fe5b2d0845f1279e4440772be17ed8e1de3))
* synchronize Cargo.lock and update release workflow to keep it in sync ([#477](https://github.com/AlexsJones/llmfit/issues/477)) ([9a99e69](https://github.com/AlexsJones/llmfit/commit/9a99e699af529c14577b12addd64b4492312c1f8)), closes [#476](https://github.com/AlexsJones/llmfit/issues/476)
* **tui:** bind auto-spawned dashboard to loopback by default ([#330](https://github.com/AlexsJones/llmfit/issues/330)) ([6513a69](https://github.com/AlexsJones/llmfit/commit/6513a697d1ba4fb52a0103ff56a5790c631978c5))
* **tui:** fix filter popup Esc-revert, cursor alignment, and code cleanup ([5591b90](https://github.com/AlexsJones/llmfit/commit/5591b90946526713e852dec6f5123034051fec7f))
* **tui:** use theme background for popups and wrap GGUF source URLs ([#407](https://github.com/AlexsJones/llmfit/issues/407)) ([eb5c9bf](https://github.com/AlexsJones/llmfit/commit/eb5c9bfc5c24f7c38428c830adbd11168d96e1b3)), closes [#344](https://github.com/AlexsJones/llmfit/issues/344)

## [0.9.11](https://github.com/AlexsJones/llmfit/compare/v0.9.10...v0.9.11) (2026-04-19)


### Bug Fixes

* MoE GPU-mode TPS uses full model size + expert-count-scaled overhead ([#464](https://github.com/AlexsJones/llmfit/issues/464)) ([e1f3245](https://github.com/AlexsJones/llmfit/commit/e1f32459ee6d2f486064cbda045b9a4faaabbc69))
* read LM Studio download progress from streaming POST response ([#467](https://github.com/AlexsJones/llmfit/issues/467)) ([3b90e2c](https://github.com/AlexsJones/llmfit/commit/3b90e2cf0f4044d556eb3235b8bd0fbbdc905008)), closes [#463](https://github.com/AlexsJones/llmfit/issues/463)
* replace unreachable!() with graceful fallback in estimate_tps_with_gpu ([#459](https://github.com/AlexsJones/llmfit/issues/459)) ([fd1b233](https://github.com/AlexsJones/llmfit/commit/fd1b233de7f52c4d33592a6a2b511da232e5e7d4))

## [0.9.10](https://github.com/AlexsJones/llmfit/compare/v0.9.9...v0.9.10) (2026-04-18)


### Features

* add --csv flag for spreadsheet-compatible model fit export ([#456](https://github.com/AlexsJones/llmfit/issues/456)) ([48227e6](https://github.com/AlexsJones/llmfit/commit/48227e6032aaa9448d14283f4cab3ba1fb5eb099))
* **tui:** add Download Manager view (D) ([c86dbb4](https://github.com/AlexsJones/llmfit/commit/c86dbb491496ff62c3fe2e338fe90a86cba7622e))
* **tui:** show VRAM estimate at common context sizes in detail view ([#320](https://github.com/AlexsJones/llmfit/issues/320)) ([3e6f1ab](https://github.com/AlexsJones/llmfit/commit/3e6f1abc0cf5d64520973709d5652075d1e55ac5))


### Bug Fixes

* use Win32_PhysicalMemory to detect AMD APU VRAM on Windows (fixes [#194](https://github.com/AlexsJones/llmfit/issues/194)) ([#452](https://github.com/AlexsJones/llmfit/issues/452)) ([1da9aac](https://github.com/AlexsJones/llmfit/commit/1da9aac210c554a287998bfe8500f790eba4b782))

## [0.9.9](https://github.com/AlexsJones/llmfit/compare/v0.9.8...v0.9.9) (2026-04-17)


### Bug Fixes

* correct Llama 4 Maverick metadata (expert count, context length) ([#446](https://github.com/AlexsJones/llmfit/issues/446)) ([ac5b115](https://github.com/AlexsJones/llmfit/commit/ac5b115988369de21cdef91b00ea28076dce7c4a))
* improve CPU-only TPS accuracy & add cross-platform Advanced Config modal ([#455](https://github.com/AlexsJones/llmfit/issues/455)) ([7e0918b](https://github.com/AlexsJones/llmfit/commit/7e0918b9baeb677f679f13ea754e43d244fe81c3))

## [0.9.8](https://github.com/AlexsJones/llmfit/compare/v0.9.7...v0.9.8) (2026-04-13)


### Bug Fixes

* **ci:** use RELEASE_TOKEN in release-please to trigger downstream workflows ([f216779](https://github.com/AlexsJones/llmfit/commit/f21677927b9d05a348a6ed33da6faaf832f9d82c))
* prefer discrete GPU over integrated on hybrid systems ([#303](https://github.com/AlexsJones/llmfit/issues/303)) ([2707b54](https://github.com/AlexsJones/llmfit/commit/2707b54b2ee60ee2132512a4534c1db082701b83))

## [0.9.7](https://github.com/AlexsJones/llmfit/compare/v0.9.6...v0.9.7) (2026-04-13)


### Features

* add --force-runtime flag to override automatic runtime selection ([c31099f](https://github.com/AlexsJones/llmfit/commit/c31099f7de99091f3a5c5593a453df89d3feafbc))
* add --memory flag to override GPU VRAM autodetection ([9a35a76](https://github.com/AlexsJones/llmfit/commit/9a35a76470b02f51f572fb88e674974f86329b08))
* add --memory flag to override GPU VRAM autodetection ([b6e323d](https://github.com/AlexsJones/llmfit/commit/b6e323d72816f8f5920943c573c3897b12ce5b49))
* add "Sort by Release Date" to TUI ([f371cd8](https://github.com/AlexsJones/llmfit/commit/f371cd88f6bf2eae61b0fbbc6c3d4b3454ea0fb2))
* add "Sort by Release Date" to TUI ([d55670a](https://github.com/AlexsJones/llmfit/commit/d55670aba8ae0f359f8ee0c85444a5bab16d383d))
* add 15 popular models from HuggingFace ([eb886d6](https://github.com/AlexsJones/llmfit/commit/eb886d643dcef083650d980ef8c36114310f5110))
* Add 15 popular models from HuggingFace (33→48 models) ([e0c0b52](https://github.com/AlexsJones/llmfit/commit/e0c0b528b5e6bed070c2f2f4123f6cddc70b5125))
* add 18 new models to database (Feb 2026) ([8612c0e](https://github.com/AlexsJones/llmfit/commit/8612c0e4feaa072eadaa44ca492d4c1e226fe091))
* add 18 new models to database (Feb 2026) ([1c040f2](https://github.com/AlexsJones/llmfit/commit/1c040f280fe2a790211c1b6a4d302a3f7edfd00b))
* add 18 new models to database (Feb 2026) — conflict-resolved ([0970845](https://github.com/AlexsJones/llmfit/commit/097084568841b5c2a8c7f17f65042612e7e5b68c))
* add AWQ/GPTQ support with vLLM inference runtime ([e398490](https://github.com/AlexsJones/llmfit/commit/e3984901f9d5eadff02c3683f8ebd646aededf4c))
* add AWQ/GPTQ support with vLLM inference runtime ([d7f2f11](https://github.com/AlexsJones/llmfit/commit/d7f2f11bb29efb56f500669c2e4e820ce6e93d4e))
* add Catppuccin color themes to TUI ([f05d299](https://github.com/AlexsJones/llmfit/commit/f05d299f541866721f061ed8599fd9e3072b4f60))
* add Catppuccin color themes to TUI ([104b281](https://github.com/AlexsJones/llmfit/commit/104b28130ba246167fb6019d531548090128b189))
* add CLI/TUI model diff compare workflow ([3cab068](https://github.com/AlexsJones/llmfit/commit/3cab068f83fda006988631fe4134501db42edde1))
* add context-length cap for memory estimation (--max-context) ([0d9a0ef](https://github.com/AlexsJones/llmfit/commit/0d9a0ef8ec7f2d200671ebbb9207b9e1d7bf25a2))
* Add Docker containerization support ([42ff7d3](https://github.com/AlexsJones/llmfit/commit/42ff7d35177397c0b95556873b600505e7555032))
* Add Docker containerization support ([fbb483c](https://github.com/AlexsJones/llmfit/commit/fbb483cf4c3db735eac8248cd16413dd67c31810))
* add Docker Model Runner as a runtime provider ([2a84138](https://github.com/AlexsJones/llmfit/commit/2a84138b001ec02768ebb9afc69274b023c29344))
* add fuzzy search with space-separated terms ([89bbe3d](https://github.com/AlexsJones/llmfit/commit/89bbe3df09b40dfee195c5dde4974f36f19d6598))
* add fuzzy search with space-separated terms ([3d967f4](https://github.com/AlexsJones/llmfit/commit/3d967f4ec72f3126863dc27b43d49000fd0686fa)), closes [#65](https://github.com/AlexsJones/llmfit/issues/65)
* add GGUF download source enrichment for models ([967253b](https://github.com/AlexsJones/llmfit/commit/967253b6098dbb45596999eca5e4a1483d70a8c9))
* add Google Gemma 4 models and fix Gemma 3 capabilities ([2cb21c3](https://github.com/AlexsJones/llmfit/commit/2cb21c36b97a64546eb8cc6b49318d42f672a1fb))
* add homebrew tap support and update release workflow ([67b6fcf](https://github.com/AlexsJones/llmfit/commit/67b6fcf371255a72538b9aca2912f666b8627978))
* add InferenceRuntime enum and MLX quantization support ([186b95e](https://github.com/AlexsJones/llmfit/commit/186b95ef1a76ea3ddb6b6b27d7ae0046ba38fe96))
* add license filter for models ([5bb4b1e](https://github.com/AlexsJones/llmfit/commit/5bb4b1e6ea6d9bcd426760090459e301bb38206c))
* add license filter for models ([#186](https://github.com/AlexsJones/llmfit/issues/186)) ([33bd708](https://github.com/AlexsJones/llmfit/commit/33bd70870f682d760cdc8d1d3dc7aed9ea2cd978))
* add Liquid AI LFM2/LFM2.5 models ([83d038a](https://github.com/AlexsJones/llmfit/commit/83d038a54e7c62d740a4423261959b9c5c49dd33))
* add max-context cap for memory estimation ([afba24a](https://github.com/AlexsJones/llmfit/commit/afba24a2a0abb71f8ce7005ed3dcfcccdeb64f0e))
* add MiniMax-M2.7 to curated model database ([a5cda9b](https://github.com/AlexsJones/llmfit/commit/a5cda9bbc23e3b494bf67677f7a123601ecff1e3))
* add MiniMax-M2.7 to curated model database ([7c16b9d](https://github.com/AlexsJones/llmfit/commit/7c16b9d5ee70b321257d74cb8ca4d5b76cda0c55))
* add MlxProvider for MLX model detection and downloads ([7f0ee24](https://github.com/AlexsJones/llmfit/commit/7f0ee2447d1062e5b737ed80777e14d4d207aa5f))
* add model comparison workflow (llmfit diff) and TUI compare mode ([76a8a9c](https://github.com/AlexsJones/llmfit/commit/76a8a9c80debad9c2b6df140dc7191778615ff39))
* add Ollama mappings for new models ([5c97e75](https://github.com/AlexsJones/llmfit/commit/5c97e75df38a5ba429c3a6ab60dd37b560514d9d))
* add Qwen 3.5 series (397B/122B/35B/27B) to model database ([0d550f3](https://github.com/AlexsJones/llmfit/commit/0d550f3ae5415e8e84eb40941fef32cfaa9cd0ab))
* add Qwen3-Coder-Next (80B MoE) and Qwen 3.5 Ollama mappings ([5f8a640](https://github.com/AlexsJones/llmfit/commit/5f8a640924e505cc889eb7a4afc70f45c2614474))
* add Qwen3.5 small model series (0.8B, 2B, 4B, 9B) ([21cc8ac](https://github.com/AlexsJones/llmfit/commit/21cc8ac2585ac0a5bf4b6ceab99f27c07e51acde))
* add Qwen3.5 small model series (0.8B, 2B, 4B, 9B) ([226c5c2](https://github.com/AlexsJones/llmfit/commit/226c5c2d805caa2418992a1a6076f1a2125b6082))
* add runtime model database updates from HuggingFace ([d465fb9](https://github.com/AlexsJones/llmfit/commit/d465fb9ddce782ff094b3f462aee71852b02c807))
* add runtime model database updates from HuggingFace ([1e20ec3](https://github.com/AlexsJones/llmfit/commit/1e20ec3f13711d7fd7538619fe5347f209c6ec46))
* add tensor parallelism awareness for multi-GPU model fitting ([e8a6001](https://github.com/AlexsJones/llmfit/commit/e8a60011d751bffebe65a22ef164a11f8c22a691))
* add tensor parallelism awareness for multi-GPU model fitting ([5d99ec2](https://github.com/AlexsJones/llmfit/commit/5d99ec2274ef8e18f2cbf0960bd525f0cf480a05))
* add theme switcher with 6 color schemes for TUI ([317c44a](https://github.com/AlexsJones/llmfit/commit/317c44a8b06067938117b4ad7b60e7e3298ab08c))
* add theme switcher with 6 color schemes for TUI ([89bd63f](https://github.com/AlexsJones/llmfit/commit/89bd63f0166f7af4c00efd643fe956c58f824f4f))
* add tok/s column sorting in TUI ([41b7358](https://github.com/AlexsJones/llmfit/commit/41b73580e7d16c6a318256ae1bd1bc704b457608))
* add tok/s sort option to TUI sort cycle and table header highlighting ([82bb526](https://github.com/AlexsJones/llmfit/commit/82bb526b00f19affb7a53edac56f4d4fd73311da))
* add use-case popup filter and use-case search matching to TUI ([4b1aeab](https://github.com/AlexsJones/llmfit/commit/4b1aeabb1f3961e4e749714ef6d00b2b41d76a27))
* add use-case popup filter to TUI ([4b0f452](https://github.com/AlexsJones/llmfit/commit/4b0f452fa89974aa16a1c311d23890660e1eb74f))
* added arc support ([0d5e991](https://github.com/AlexsJones/llmfit/commit/0d5e991a53c3b9ec3639e32318ca74ef70fba5d0))
* added in vim like bindings ([a3df62f](https://github.com/AlexsJones/llmfit/commit/a3df62f5654f3e681597266b4f29c7f6c7ac005e))
* added LM studio ([70e60cc](https://github.com/AlexsJones/llmfit/commit/70e60ccd03a02d11cdc5aa818a168934530ee44d))
* added logo ([86dd737](https://github.com/AlexsJones/llmfit/commit/86dd7379ae62e74df477f70287b24587d144a09c))
* added moe ([4723782](https://github.com/AlexsJones/llmfit/commit/47237826f1cd4428a8ebe0fac1a8b5369796882a))
* added Rest API ([2adb593](https://github.com/AlexsJones/llmfit/commit/2adb593f44137b479b6fc986b9083d373afad530))
* adding ollama as supported provider ([e198c17](https://github.com/AlexsJones/llmfit/commit/e198c17687ee5560384655df52e6bb9dcd5ba014))
* adding release please ([c68914a](https://github.com/AlexsJones/llmfit/commit/c68914a5cd51c270585d74c2ffe8fdddc157c34a))
* adding serve capabilities ([503229e](https://github.com/AlexsJones/llmfit/commit/503229e5664d7bdd065ff84a30a36dae27a55e90))
* **api:** add capabilities, license, supports_tp to model response and new endpoints ([c02e189](https://github.com/AlexsJones/llmfit/commit/c02e189f676a44714bddaff1348495d7863a860d))
* append (WSL) to RAM label in tui when running under WSL ([aa30f57](https://github.com/AlexsJones/llmfit/commit/aa30f57276535c84bf835c2b87576644cc69af81))
* availability filter [a] in TUI (All / GGUF Avail / Installed) ([9356150](https://github.com/AlexsJones/llmfit/commit/935615088a05b779d0e762603d994bed6f20c246))
* bandwidth-based tok/s estimation for known GPUs ([0c552b4](https://github.com/AlexsJones/llmfit/commit/0c552b470316b05976f42c85f7f1472194395a66))
* bandwidth-based tok/s estimation for known GPUs ([1c34600](https://github.com/AlexsJones/llmfit/commit/1c34600e9d5388badbdcd5f72e4848ef094e08a8))
* cargo fmt ([cde77e3](https://github.com/AlexsJones/llmfit/commit/cde77e35019e1e0e998dcaf2a6fc4b228918a909))
* caught some unavailable models on ollama ([1d68bba](https://github.com/AlexsJones/llmfit/commit/1d68bbabf6a0416cf8e619ad38cc56be95f58a32))
* caught some unavailable models on ollama ([6aaba9f](https://github.com/AlexsJones/llmfit/commit/6aaba9fd77abda41e6867d4d4018843f875bada7))
* **cli:** add --sort for fit output ([8114446](https://github.com/AlexsJones/llmfit/commit/8114446eafbfcad27e3ae097a4a42f4d20aa9e7a))
* **cli:** add `--sort` option for fit output ([3a06877](https://github.com/AlexsJones/llmfit/commit/3a06877ce2908bec4c39b5164a1d5a0c908b9d7a))
* crate version yank skip rebuild ([b1b0628](https://github.com/AlexsJones/llmfit/commit/b1b06286723f4e21bea81ce7f2602f12ca0fe5bb))
* **dashboard:** ship embedded web UI and auto-start from CLI ([96bd53c](https://github.com/AlexsJones/llmfit/commit/96bd53c9c9cee7cbe1d1f1ee08559b6fc4b9aa2e))
* **dashboard:** ship embedded web UI and auto-start it from CLI ([37dd0db](https://github.com/AlexsJones/llmfit/commit/37dd0dbca4b9dab1fc96597a64751a4267128fa6))
* detect installed Ollama models and support pulling from TUI ([dc05d5a](https://github.com/AlexsJones/llmfit/commit/dc05d5a41222f5961ac544c22e43b7398431c901))
* expand mlx-community model mappings ([7a9e917](https://github.com/AlexsJones/llmfit/commit/7a9e9171b10776186f9a259450d0ebfc8d0b2f40))
* expand mlx-community model mappings and improve fallback heuristic ([5e8a676](https://github.com/AlexsJones/llmfit/commit/5e8a6769ccf3ae0754b80b91fb39e35144553b74)), closes [#260](https://github.com/AlexsJones/llmfit/issues/260)
* fix for qwen3_5moe ([455709f](https://github.com/AlexsJones/llmfit/commit/455709f2fb7524b2c62b455c56454ce3897669c6))
* fixed regression in LM studio model list ([cbeccfa](https://github.com/AlexsJones/llmfit/commit/cbeccfa60546b1c150d103621470bf5b2b32bb23))
* fixed regression in LM studio model list ([734f556](https://github.com/AlexsJones/llmfit/commit/734f55620114d3b14d17bf24e399b7ace4f7e4c3))
* fixed up skill ([38c8350](https://github.com/AlexsJones/llmfit/commit/38c8350e2f78c3207a2c40e1079267db6b707809))
* fixed up skill ([368fa47](https://github.com/AlexsJones/llmfit/commit/368fa4728064238c377fb0632c7fc83a5688c504))
* fixing vram on apple bug ([bd59767](https://github.com/AlexsJones/llmfit/commit/bd59767f2b6fdc7dfd1352cbb12f7dff17e18d8b))
* fixing vram on apple bug ([db666b6](https://github.com/AlexsJones/llmfit/commit/db666b66d4087ecf1b62c1c9f582e765007eb30b))
* fixing vram on apple bug ([c26d13b](https://github.com/AlexsJones/llmfit/commit/c26d13bde0990549c6bc1c3f090d1935c23ec036))
* fixing vram on apple bug ([085cd25](https://github.com/AlexsJones/llmfit/commit/085cd25a3730c762ed21e9e0c4570ecb6a17323c))
* GGUF download source enrichment (unsloth & bartowski) ([6e3c828](https://github.com/AlexsJones/llmfit/commit/6e3c828123009f76088265a11143e8d5e7474ed0))
* hardware simulation mode and CLI hardware overrides ([002eeff](https://github.com/AlexsJones/llmfit/commit/002eeff6acf61970c2d3bf471a3b2a1afc3f82ba)), closes [#322](https://github.com/AlexsJones/llmfit/issues/322)
* **hardware:** detect NVIDIA Tegra/Grace Blackwell unified memory via ATS (rebased [#93](https://github.com/AlexsJones/llmfit/issues/93)) ([b454697](https://github.com/AlexsJones/llmfit/commit/b45469797c502d76e2b904ccf50cdb7d5781a648))
* **hardware:** detect NVIDIA Tegra/Grace Blackwell unified memory via ATS addressing mode ([dd1caa6](https://github.com/AlexsJones/llmfit/commit/dd1caa60d4ffec36605f7fed9c2cb77ed3b1a23e))
* improvements based on [#12](https://github.com/AlexsJones/llmfit/issues/12) ([7997525](https://github.com/AlexsJones/llmfit/commit/7997525fc248e3cff845b47a14afac9694401cd0))
* increased model count ([5be634f](https://github.com/AlexsJones/llmfit/commit/5be634f3455f68db82aedc21357df243b60c8688))
* increment version ([d88bd3f](https://github.com/AlexsJones/llmfit/commit/d88bd3fecd7e11cca97c6426fa4aee9ec18df760))
* installed status for lm studio ([a1cad30](https://github.com/AlexsJones/llmfit/commit/a1cad30d1cf6cf08f70833347487c480d5650350))
* mlx disablement on non-apple hw ([c26bb49](https://github.com/AlexsJones/llmfit/commit/c26bb4927ab54dde78fab827125c5901ea6f238f))
* MLX-native inference support for Apple Silicon ([993599e](https://github.com/AlexsJones/llmfit/commit/993599e873141a6676ce5ce428cec15fb5201c46))
* model detail modal + Ollama download in desktop app ([c92053f](https://github.com/AlexsJones/llmfit/commit/c92053f38e6980a6c0865d0637a49deeb9c0ce52))
* model detail modal + Ollama download in desktop app ([dacae77](https://github.com/AlexsJones/llmfit/commit/dacae77a01739ef50084e3ab6847b7bf5850f290))
* overall to the scoring system ([e689f95](https://github.com/AlexsJones/llmfit/commit/e689f95e90bda56a417067cfe7033c7b0b865ad1))
* overall to the scoring system ([d411a8d](https://github.com/AlexsJones/llmfit/commit/d411a8dd773fa2fdd813f3c5026074e76b85b51e))
* overall to the scoring system ([5ca2467](https://github.com/AlexsJones/llmfit/commit/5ca24672985c7a1dfc02334a537dce6f4c8502c4))
* persist filter state across sessions ([#430](https://github.com/AlexsJones/llmfit/issues/430)) ([c3962e4](https://github.com/AlexsJones/llmfit/commit/c3962e4645ccd11bb6a5e5cf23a222e30c98af93))
* persist theme selection to ~/.config/llmfit/theme ([765c87b](https://github.com/AlexsJones/llmfit/commit/765c87b4ea8352855fc3774f8af06dee70ae63ed))
* **plan:** KV cache fidelity + KV quant flag + TurboQuant gating ([1f1b6fc](https://github.com/AlexsJones/llmfit/commit/1f1b6fc25a04ee1cd7881f4e33becf7d24b95588))
* plumbing 2 ([209f9d4](https://github.com/AlexsJones/llmfit/commit/209f9d4b1814923b88bf928d78fdc193fb37af9b))
* plumbing 2 ([ef18920](https://github.com/AlexsJones/llmfit/commit/ef1892077c9bbd66bf47b20153ff6f5afff688fa))
* pull functionality ([e193d56](https://github.com/AlexsJones/llmfit/commit/e193d5678f954cc56c6a7d1aefad1616b29d5607))
* rebased ([ac6639d](https://github.com/AlexsJones/llmfit/commit/ac6639d1b44e8f100fadd2044d571c66c9988d06))
* release plumbing ([648a8c1](https://github.com/AlexsJones/llmfit/commit/648a8c179cf174f69a207bc7683e5f6be1a037da))
* release plumbing ([8215ba8](https://github.com/AlexsJones/llmfit/commit/8215ba80304b77765faac85dba3525434f2f3b9b))
* removed exact model count as it increases so often ([1a19c42](https://github.com/AlexsJones/llmfit/commit/1a19c4258f9435b2d3eddaaade7fd008b49919eb))
* reworked available models for download ([6d56b03](https://github.com/AlexsJones/llmfit/commit/6d56b03c128ba720787e9562270dae6c722fae2c))
* show approximate disk space usage ([#134](https://github.com/AlexsJones/llmfit/issues/134)) ([#304](https://github.com/AlexsJones/llmfit/issues/304)) ([32c835b](https://github.com/AlexsJones/llmfit/commit/32c835bf421a6b0727b32e5c2cddba8bf5c581e7))
* split-pane TUI detail view for GGUF downloads ([de5c53b](https://github.com/AlexsJones/llmfit/commit/de5c53bd6426d51292421460923ea4a478f2da94))
* support for windows vulkan ([5a76a8f](https://github.com/AlexsJones/llmfit/commit/5a76a8f956e4732fe4fe9a12020d34f476aa9f0b))
* supporting 94 models ([c68d7aa](https://github.com/AlexsJones/llmfit/commit/c68d7aad0c0a00cbf12ae49c7325d74bf0142fce))
* surface runtime info in TUI, CLI, and JSON output ([4bdb4c4](https://github.com/AlexsJones/llmfit/commit/4bdb4c487eeb4e2fdd1943bfe21c38081a1a1091))
* This PR is to add the ability for capabilities to be described ([d09b8fe](https://github.com/AlexsJones/llmfit/commit/d09b8febedd0a00e1ddf10fe72db2ab8ffa07210))
* This PR is to add the ability for capabilities to be described ([05768af](https://github.com/AlexsJones/llmfit/commit/05768af09db6323c38f2ac5b27a6214a8133caf1))
* TUI GGUF downloads section, default enrichment, caching ([e7dc0b2](https://github.com/AlexsJones/llmfit/commit/e7dc0b216cc2c22af1478fd91cfd0a711009ad9c))
* **tui:** add runtime/backend filter and help popup (v0.9.2) ([ad28138](https://github.com/AlexsJones/llmfit/commit/ad28138aa1362f74caae9c6e3abaf49ba68b7480))
* update key bindings and add Catppuccin themes to README files ([c41567b](https://github.com/AlexsJones/llmfit/commit/c41567b5caa7bf6ad49a27bd5e4e895861038e74))
* updated build actions ([59a8af4](https://github.com/AlexsJones/llmfit/commit/59a8af4ced8492da2fbcd954ec4b300ba40cf954))
* updated demo ([6c32985](https://github.com/AlexsJones/llmfit/commit/6c32985afc222c000a5644ffaaf4e92d16612900))
* updated demo ([42fbeeb](https://github.com/AlexsJones/llmfit/commit/42fbeeb114753045ab10af8e1e6c9d0d201dd1ef))
* updated images ([20205bd](https://github.com/AlexsJones/llmfit/commit/20205bd4a715f3c65337836fbb507774fae47123))
* updated models ([dfb9afb](https://github.com/AlexsJones/llmfit/commit/dfb9afb743d7af348e86f50892584822d85b3ce5))
* updated sorting and new models ([744465d](https://github.com/AlexsJones/llmfit/commit/744465d2a88b04ea737feec75dd000d9347cf9ab))
* updated tui to support multiple providers better and also multiple GPU suppor ([df338e8](https://github.com/AlexsJones/llmfit/commit/df338e821b7b411b30b6be87b6a4202ced68dabb))
* updated urls ([ce14772](https://github.com/AlexsJones/llmfit/commit/ce14772ea18da3d7b0d6554ed678295fd97d5480))
* updated version ([4d1542b](https://github.com/AlexsJones/llmfit/commit/4d1542b582d0af0a7bdb22f9d89573cc703d5f36))
* updating models ([d4f0a0e](https://github.com/AlexsJones/llmfit/commit/d4f0a0e19a880d95e500bf524bf52c39b56c0bf1))
* version bump llama.cpp added ([1643214](https://github.com/AlexsJones/llmfit/commit/1643214e6547e8ea98a84f56101079ed6c737b18))
* version bump llama.cpp added ([319fb90](https://github.com/AlexsJones/llmfit/commit/319fb9065f88480d12ba9a3d15c3d323c1f448d4))
* **web:** add 10 color themes from TUI theme.rs ([ab14a06](https://github.com/AlexsJones/llmfit/commit/ab14a0699e6765b8cb5c03a4a16a105064c296c7))
* **web:** add side-by-side model comparison view ([ccb56e9](https://github.com/AlexsJones/llmfit/commit/ccb56e964b875c8db31946d5021bd646dc194ac6))
* **web:** replace freeform limit input with preset options ([96981ec](https://github.com/AlexsJones/llmfit/commit/96981ec65e2642dd8acc91ff7d512d2b4cb3b90f))
* **web:** split App.jsx into Header, SystemPanel, FilterBar, ModelTable, DetailPanel ([950e620](https://github.com/AlexsJones/llmfit/commit/950e6208bfd14673820f5acbeb7ed193f9af7a1d))
* working on v0.8.1 ([696107d](https://github.com/AlexsJones/llmfit/commit/696107d7650fd6351dc53c7f00bef7c6065a1172))
* workspace restructure + Tauri desktop app ([83ded27](https://github.com/AlexsJones/llmfit/commit/83ded27beac5b1772dc9aeec7638d44a4b6e5fb1))
* workspace restructure + Tauri desktop app ([3fb10d0](https://github.com/AlexsJones/llmfit/commit/3fb10d019f828662a21619d282570cf32f0ff833))


### Bug Fixes

* accept OLLAMA_HOST values without URL scheme ([#166](https://github.com/AlexsJones/llmfit/issues/166)) ([c647b13](https://github.com/AlexsJones/llmfit/commit/c647b13787edd4031713196d42d42543139bae51))
* add --local flag to install script and improve fallback logic ([1e5cda1](https://github.com/AlexsJones/llmfit/commit/1e5cda1a0d4bd7ca2bf50abd553599f57efdbb78))
* add --local flag to install script and improve fallback logic ([23b500e](https://github.com/AlexsJones/llmfit/commit/23b500e8bccd25b0bf7ee61a5181147f67e4ca39)), closes [#56](https://github.com/AlexsJones/llmfit/issues/56)
* add AMD RX 9060 series to VRAM estimation database ([1c02da8](https://github.com/AlexsJones/llmfit/commit/1c02da8b74af828d7f1386a261073063647efd88))
* add AMD RX 9060 series to VRAM estimation database ([9305810](https://github.com/AlexsJones/llmfit/commit/9305810ad7f226abb8f2513e04c45250f827b8e6)), closes [#55](https://github.com/AlexsJones/llmfit/issues/55)
* add download confirmation to prevent accidental pulls ([9e4e881](https://github.com/AlexsJones/llmfit/commit/9e4e881c78fae4e9bd5f5adbdb9dfbf8302ed56c))
* add download confirmation to prevent accidental pulls ([#95](https://github.com/AlexsJones/llmfit/issues/95)) ([5b56d74](https://github.com/AlexsJones/llmfit/commit/5b56d74e422130718e635e4d82533d8e34f7670d))
* address AlexsJones review comments ([587252b](https://github.com/AlexsJones/llmfit/commit/587252b0124e3e7f8dbcdce4ac1ccaed7c7345de))
* address Copilot review comments ([74384c9](https://github.com/AlexsJones/llmfit/commit/74384c9ea7d1215aa38c455b20d5005bbc8fa361))
* AMD Ryzen AI unified memory detection and --memory override ([174fc10](https://github.com/AlexsJones/llmfit/commit/174fc10bb93cccdfdfd1441cc9bc60d1682d1088))
* AMD unified memory detection and --memory override ([c763717](https://github.com/AlexsJones/llmfit/commit/c76371785ef93761eb411b67acc3202832ab9ce5)), closes [#89](https://github.com/AlexsJones/llmfit/issues/89) [#91](https://github.com/AlexsJones/llmfit/issues/91)
* bump Dockerfile Rust version to 1.88 for dependency compatibility ([c25c02e](https://github.com/AlexsJones/llmfit/commit/c25c02e00b2709df869fff8fd72c9419303d504a))
* bump Dockerfile Rust version to 1.88 for dependency compatibility ([6304ba0](https://github.com/AlexsJones/llmfit/commit/6304ba0c19f804353afc4c6e79c29cee8a51ae70))
* cap default estimation context at 8192 tokens ([#311](https://github.com/AlexsJones/llmfit/issues/311)) ([4699ecb](https://github.com/AlexsJones/llmfit/commit/4699ecbf787a89ae4fbb246896b0c9711f893a12))
* **ci:** switch release-please to simple type for workspace version inheritance ([48be41a](https://github.com/AlexsJones/llmfit/commit/48be41aad22582a5921f0e1b3db2918aaad92950))
* **cli:** default auto dashboard host to 0.0.0.0 ([4553fbf](https://github.com/AlexsJones/llmfit/commit/4553fbfa2a00b36626b3feef49b2fbfe9d888ae0))
* **cli:** make dashboard auto-start controllable and self-cleaning ([0c51ad6](https://github.com/AlexsJones/llmfit/commit/0c51ad6ea192da24641aade2c7d22aec0db0d5db))
* correct crates.io metadata and prepare for publishing ([f8b08a0](https://github.com/AlexsJones/llmfit/commit/f8b08a0dd6f433bf9bdc7d93288ff653f263f03d))
* correct crates.io metadata and prepare for publishing ([2ce5858](https://github.com/AlexsJones/llmfit/commit/2ce5858ca4ae4514f95204c8b696d8173c5e9415)), closes [#58](https://github.com/AlexsJones/llmfit/issues/58)
* correct PCI ID reading on Linux and improve AMD GPU identification ([dcfde57](https://github.com/AlexsJones/llmfit/commit/dcfde579e5d3c3df6da3d2f7e152cf13e6a06fb8))
* correctly estimate VRAM for APU integrated GPUs ([2df3298](https://github.com/AlexsJones/llmfit/commit/2df329823597b057f3151ead64bbee38be393916))
* correctly estimate VRAM for APU integrated GPUs (Radeon Graphics) ([5797f10](https://github.com/AlexsJones/llmfit/commit/5797f10dbc43dafb0346be4d411c91b16025a5a2)), closes [#25](https://github.com/AlexsJones/llmfit/issues/25)
* Default theme uses terminal colors for light/dark compat ([72a6d8d](https://github.com/AlexsJones/llmfit/commit/72a6d8d7678ac90c7f3fafeb6a3cbd1ab25bb830)), closes [#67](https://github.com/AlexsJones/llmfit/issues/67)
* **desktop:** prevent XSS via inline onclick handler in modal ([#323](https://github.com/AlexsJones/llmfit/issues/323)) ([d20dbee](https://github.com/AlexsJones/llmfit/commit/d20dbeec9f8c3e7378aa2a386d684edda9432523))
* detect installed Ollama tag variants with suffixes ([#165](https://github.com/AlexsJones/llmfit/issues/165)) ([7092fa6](https://github.com/AlexsJones/llmfit/commit/7092fa63036a4cb04e5d0315665968f85268ac05))
* detect NVIDIA GB10/GB20 as unified memory GPUs ([a77cf36](https://github.com/AlexsJones/llmfit/commit/a77cf3631aa21339e215418cdeb9a8fab90891a1))
* detect NVIDIA GB10/GB20 as unified memory GPUs ([#83](https://github.com/AlexsJones/llmfit/issues/83), [#17](https://github.com/AlexsJones/llmfit/issues/17)) ([c0a584a](https://github.com/AlexsJones/llmfit/commit/c0a584a13d14bf71d03d12cc6f0bcd2c71f3d044))
* discover GGUF files in HuggingFace subdirectories ([#291](https://github.com/AlexsJones/llmfit/issues/291)) ([4e8a596](https://github.com/AlexsJones/llmfit/commit/4e8a5964d731f8ea39dcc25a474970b83f48b966))
* docker action version ([7a38a25](https://github.com/AlexsJones/llmfit/commit/7a38a25423d3841d3fec200815e55f1afc56e62d))
* docker action version pin ([da96503](https://github.com/AlexsJones/llmfit/commit/da965030a022c422232560259a053ec3d54ab620))
* **download:** fetch all shards of multi-part GGUF models ([b7494d9](https://github.com/AlexsJones/llmfit/commit/b7494d9910dff9e515337a6af9fc2acad59a2628))
* filter AWQ/GPTQ models by GPU compute capability ([e720a0e](https://github.com/AlexsJones/llmfit/commit/e720a0e9ebf43a1a2ec8630869c15dc9b827084e)), closes [#257](https://github.com/AlexsJones/llmfit/issues/257)
* find Tauri bundle in correct target directory ([19c0ac3](https://github.com/AlexsJones/llmfit/commit/19c0ac315f9376fbb9b2ff882720d6971c405951))
* **fmt:** align providers formatting and enrich TUI compare metrics ([a65e4c5](https://github.com/AlexsJones/llmfit/commit/a65e4c53a38f5a582a259801dcdc47ab7cf15f7a))
* hide MLX models on non-Apple-Silicon hardware ([#113](https://github.com/AlexsJones/llmfit/issues/113)) ([1e3cf8a](https://github.com/AlexsJones/llmfit/commit/1e3cf8a6a25f3f2e84a29a5becd01317e04a6e4b))
* hide MLX models on non-Apple-Silicon hardware ([#113](https://github.com/AlexsJones/llmfit/issues/113)) ([1052819](https://github.com/AlexsJones/llmfit/commit/1052819f40c8cc96efa1d46429f2e09a73c5e1fd))
* hide MLX-only models on non-Apple Silicon systems ([ab54fa9](https://github.com/AlexsJones/llmfit/commit/ab54fa927b79c0335e931a1989fa67b15eb1c8a3))
* ignore GGUF tests that require network access ([#306](https://github.com/AlexsJones/llmfit/issues/306)) ([8fd8f4d](https://github.com/AlexsJones/llmfit/commit/8fd8f4d9acc27506f78117029f3b540e6028ee6b))
* iGPU inflating GPU count and force-runtime being ignored ([#271](https://github.com/AlexsJones/llmfit/issues/271)) ([f584d7e](https://github.com/AlexsJones/llmfit/commit/f584d7edf7c42836441e3dcd0d5e911ca2bc4a2e))
* improve Android CPU and Vulkan GPU detection ([0ebb92a](https://github.com/AlexsJones/llmfit/commit/0ebb92a42960cdf4e5154616d5b1925d27f34a3b))
* improve download error messages for incompatible model formats ([0e2f9cc](https://github.com/AlexsJones/llmfit/commit/0e2f9ccc42a4ea3954e0320bce16d3500306fa46)), closes [#123](https://github.com/AlexsJones/llmfit/issues/123) [#198](https://github.com/AlexsJones/llmfit/issues/198)
* improve MoE tok/s estimate and clarify baseline speed labels ([81f88c4](https://github.com/AlexsJones/llmfit/commit/81f88c4ee78ab686fc47cefa72115025ca9e0154))
* incorrect installed model count in TUI status bar ([307c74f](https://github.com/AlexsJones/llmfit/commit/307c74f265b6e55f3c803eedf0a2e90bf8a499f3))
* invoke hf instead of huggingface-cli ([752680f](https://github.com/AlexsJones/llmfit/commit/752680f740540ae5f6e1c40a1f924fd6197a6634))
* invoke hf instead of huggingface-cli ([78f8268](https://github.com/AlexsJones/llmfit/commit/78f8268070f58c1c2647cfc0ceffa7ffab8a2e1e))
* pr review fixes ([25952da](https://github.com/AlexsJones/llmfit/commit/25952da6a6f707ad16fac33bdea0c17d38c5c064))
* prefer discrete GPU over integrated on Windows ([#303](https://github.com/AlexsJones/llmfit/issues/303)) ([3312a40](https://github.com/AlexsJones/llmfit/commit/3312a407901392806a623e653fa2b9bd20155b2a))
* prefer exact matches in info selection ([68272d4](https://github.com/AlexsJones/llmfit/commit/68272d40aeea33c482cc5e211902339ae6b72009))
* prefer exact matches in info selection ([883ea1f](https://github.com/AlexsJones/llmfit/commit/883ea1f90901f5020b655691588cdc70329c2adc))
* query local providers in `recommend` CLI command ([2477d1d](https://github.com/AlexsJones/llmfit/commit/2477d1dfa285a2eb3a46209c1f5487eaca20aeb8))
* regression in json only mode ([36e8503](https://github.com/AlexsJones/llmfit/commit/36e8503e6c21e40a11185fba0c84badd53f039a8))
* remove unused function to eliminate build-time warning ([4406582](https://github.com/AlexsJones/llmfit/commit/44065822115469d52bbd1afb5b8fe44f73c8756b))
* remove unused function to eliminate build-time warning ([289c8b8](https://github.com/AlexsJones/llmfit/commit/289c8b8fc6c9872f4c2ae20373e5c42c23ab0aa8))
* Runtimes are installed but no downloadable artifact exist ([9424204](https://github.com/AlexsJones/llmfit/commit/9424204e7364586889c0714b316433e3b5f63ea0))
* support owner-scoped MLX pulls and robust tag normalization ([7a9e476](https://github.com/AlexsJones/llmfit/commit/7a9e476e3b5b7926ccc7ee671aa538fffd5f05c8))
* support owner-scoped MLX repos and normalize MLX pull tags ([f0e516c](https://github.com/AlexsJones/llmfit/commit/f0e516c5c474228d86eb2bf86ff1caa1d5668f41))
* support sudo in piped install script ([9fa1960](https://github.com/AlexsJones/llmfit/commit/9fa19609064bb93585b2cf7a8af04ca07cb83de7))
* support sudo in piped install script ([cf61557](https://github.com/AlexsJones/llmfit/commit/cf615573acd329a6b4e525d4085b5cab301680f3)), closes [#158](https://github.com/AlexsJones/llmfit/issues/158)
* surface MoE offloaded RAM in JSON output ([96b73ff](https://github.com/AlexsJones/llmfit/commit/96b73ff7bc85b98ece85ea61f3c0d8acc5dd3559))
* surface MoE offloaded RAM in JSON output ([929eaad](https://github.com/AlexsJones/llmfit/commit/929eaad2aae7be9a8dd1fe962b5617fb10b0142e)), closes [#230](https://github.com/AlexsJones/llmfit/issues/230)
* **tui:** avoid borrow conflict when marking compare model ([ae60aa5](https://github.com/AlexsJones/llmfit/commit/ae60aa56ab0f4f9b039d309686c3d7ae714ea6f9))
* **tui:** write dashboard pid file under ~/.llmfit, not /tmp ([#324](https://github.com/AlexsJones/llmfit/issues/324)) ([00967f1](https://github.com/AlexsJones/llmfit/commit/00967f128d2606b84ba33e056c42ce78d265ef48))
* typo in CHANGELOG.md (suppor -&gt; support) ([1e26ec2](https://github.com/AlexsJones/llmfit/commit/1e26ec22f4d0bcbe071312c453fb01c5df8db926))
* typo in CHANGELOG.md (suppor -&gt; support) ([aa6cd00](https://github.com/AlexsJones/llmfit/commit/aa6cd00d8241b6391b575af408a1070db89dda66))
* update ([2b6767d](https://github.com/AlexsJones/llmfit/commit/2b6767dc15e8b40b52251c3a42e3f4a73694e2b0))
* update OpenClaw skill to match actual CLI output ([df585a7](https://github.com/AlexsJones/llmfit/commit/df585a759c8f24942f5ddfa2a15819cd7b35c540))
* update OpenClaw skill to match actual CLI output ([d53c192](https://github.com/AlexsJones/llmfit/commit/d53c1926a65f20baf9571e4ff73ae7d4207961fe))
* use accurate model counts instead of len()/2 for installed display ([7a273cc](https://github.com/AlexsJones/llmfit/commit/7a273cc3b42629106c818211d76ded1b2b06f316)), closes [#189](https://github.com/AlexsJones/llmfit/issues/189)
* use aggregated VRAM for multi-GPU fit scoring ([dc3db39](https://github.com/AlexsJones/llmfit/commit/dc3db39dafb62b7a41c045928ec0e08dd17ab66b))
* use aggregated VRAM for multi-GPU fit scoring ([f55882d](https://github.com/AlexsJones/llmfit/commit/f55882d9f664df98c6058fe7662cb95a20db35e9)), closes [#68](https://github.com/AlexsJones/llmfit/issues/68)
* use MoE active parameters for tok/s estimation and clarify baseline speed labels ([47e70a1](https://github.com/AlexsJones/llmfit/commit/47e70a17433fbd79b8a93be84a429b918dfd6661))
* use per-card VRAM instead of summed for multi-GPU systems ([2f1f9f4](https://github.com/AlexsJones/llmfit/commit/2f1f9f4e0ddac364e0a1ba4894adf9a6161926fc))
* use per-card VRAM instead of summed for multi-GPU systems ([f80b4b0](https://github.com/AlexsJones/llmfit/commit/f80b4b049173fa818019dc657b4bd8849d87e2d6))
* use quantization in path selection for both dense and MoE models ([#49](https://github.com/AlexsJones/llmfit/issues/49)) ([8703d43](https://github.com/AlexsJones/llmfit/commit/8703d431b971d95071cec40c66d514df7c995249))
* **web:** align dashboard hero with project tagline ([d4e77c1](https://github.com/AlexsJones/llmfit/commit/d4e77c167e835c9123b89c340b7c0d3579e2d26f))


### Performance Improvements

* **api:** optimize embedded asset serving and cache policy ([4d8c0cc](https://github.com/AlexsJones/llmfit/commit/4d8c0cc08384bcc1d3e50dc379014f8b3a31bf56))

## [0.9.6](https://github.com/AlexsJones/llmfit/compare/v0.9.5...v0.9.6) (2026-04-13)


### Features

* persist filter state across sessions ([#430](https://github.com/AlexsJones/llmfit/issues/430)) ([c3962e4](https://github.com/AlexsJones/llmfit/commit/c3962e4645ccd11bb6a5e5cf23a222e30c98af93))

## [0.9.5](https://github.com/AlexsJones/llmfit/compare/v0.9.4...v0.9.5) (2026-04-11)


### Features

* **plan:** KV cache fidelity + KV quant flag + TurboQuant gating ([1f1b6fc](https://github.com/AlexsJones/llmfit/commit/1f1b6fc25a04ee1cd7881f4e33becf7d24b95588))

## [0.9.4](https://github.com/AlexsJones/llmfit/compare/v0.9.3...v0.9.4) (2026-04-11)


### Bug Fixes

* **download:** fetch all shards of multi-part GGUF models ([b7494d9](https://github.com/AlexsJones/llmfit/commit/b7494d9910dff9e515337a6af9fc2acad59a2628))

## [0.9.3](https://github.com/AlexsJones/llmfit/compare/v0.9.2...v0.9.3) (2026-04-09)


### Features

* hardware simulation mode and CLI hardware overrides ([002eeff](https://github.com/AlexsJones/llmfit/commit/002eeff6acf61970c2d3bf471a3b2a1afc3f82ba)), closes [#322](https://github.com/AlexsJones/llmfit/issues/322)
* show approximate disk space usage ([#134](https://github.com/AlexsJones/llmfit/issues/134)) ([#304](https://github.com/AlexsJones/llmfit/issues/304)) ([32c835b](https://github.com/AlexsJones/llmfit/commit/32c835bf421a6b0727b32e5c2cddba8bf5c581e7))


### Bug Fixes

* **ci:** switch release-please to simple type for workspace version inheritance ([48be41a](https://github.com/AlexsJones/llmfit/commit/48be41aad22582a5921f0e1b3db2918aaad92950))
* **desktop:** prevent XSS via inline onclick handler in modal ([#323](https://github.com/AlexsJones/llmfit/issues/323)) ([d20dbee](https://github.com/AlexsJones/llmfit/commit/d20dbeec9f8c3e7378aa2a386d684edda9432523))
* **tui:** write dashboard pid file under ~/.llmfit, not /tmp ([#324](https://github.com/AlexsJones/llmfit/issues/324)) ([00967f1](https://github.com/AlexsJones/llmfit/commit/00967f128d2606b84ba33e056c42ce78d265ef48))

## [0.3.7](https://github.com/AlexsJones/llmfit/compare/v0.3.6...v0.3.7) (2026-02-21)


### Features

* add --memory flag to override GPU VRAM autodetection ([9a02f6e](https://github.com/AlexsJones/llmfit/commit/9a02f6e1616f59783ccff5b007c25213854f63b9))
* add --memory flag to override GPU VRAM autodetection ([39c5486](https://github.com/AlexsJones/llmfit/commit/39c5486aa3d94f9b9ef36e29642b64d848d0d2b0))
* add 15 popular models from HuggingFace ([128a020](https://github.com/AlexsJones/llmfit/commit/128a020323897a67ed5d12dd397bcf4924a6bf51))
* Add 15 popular models from HuggingFace (33→48 models) ([c45606b](https://github.com/AlexsJones/llmfit/commit/c45606bdb235b6bfe616bb616b1364a97e76f0c1))
* add homebrew tap support and update release workflow ([db09473](https://github.com/AlexsJones/llmfit/commit/db094734288d17a49d9c3c5c99859fe0d7dc976d))
* added arc support ([b5892fc](https://github.com/AlexsJones/llmfit/commit/b5892fc2ff313e71f57b7d793c7444d2aaadc0bd))
* added logo ([c21d416](https://github.com/AlexsJones/llmfit/commit/c21d4168f2bcd6da878848f9a6f97179d558606b))
* added moe ([ac7ffe4](https://github.com/AlexsJones/llmfit/commit/ac7ffe4ed79eb22ec43cf7bc20e8cd8d102d16a9))
* adding release please ([f2bfc7f](https://github.com/AlexsJones/llmfit/commit/f2bfc7fcf2587b74e05d8ad9d1041be6de456e69))
* append (WSL) to RAM label in tui when running under WSL ([e0397cf](https://github.com/AlexsJones/llmfit/commit/e0397cf51025b393b0d4024c4ae67200ee206390))
* caught some unavailable models on ollama ([b9f38da](https://github.com/AlexsJones/llmfit/commit/b9f38da9579040a7c2bada55838c5541474883ca))
* caught some unavailable models on ollama ([c0f7c20](https://github.com/AlexsJones/llmfit/commit/c0f7c20f61cdd9ae692de6ca66344befba2fafa9))
* detect installed Ollama models and support pulling from TUI ([4159aaf](https://github.com/AlexsJones/llmfit/commit/4159aaf304b3b421679f8231cf574465783d5b41))
* first pass ([855ad3d](https://github.com/AlexsJones/llmfit/commit/855ad3d34160cce6200c0ff128c34bcdcb0b922b))
* fixed up skill ([fcb712a](https://github.com/AlexsJones/llmfit/commit/fcb712a98ac785ad83ad689d5300f17cb80a3f1c))
* fixed up skill ([1f7d1de](https://github.com/AlexsJones/llmfit/commit/1f7d1de547a31202b9d34dd62bf543f5a22b2de7))
* fixing vram on apple bug ([5e08754](https://github.com/AlexsJones/llmfit/commit/5e087549c7c1523f4d5df72bd8a915330498a795))
* fixing vram on apple bug ([b3deca1](https://github.com/AlexsJones/llmfit/commit/b3deca1d9eac16283d0e9269c68a1af1dfc871ab))
* fixing vram on apple bug ([92ddb0e](https://github.com/AlexsJones/llmfit/commit/92ddb0e82579c6018d1acb4e3dfbe1df7d582605))
* fixing vram on apple bug ([42b2081](https://github.com/AlexsJones/llmfit/commit/42b2081577bed23176c0f87d1ad0b142cce23872))
* improvements based on [#12](https://github.com/AlexsJones/llmfit/issues/12) ([5428ef8](https://github.com/AlexsJones/llmfit/commit/5428ef8cdd42e88bced1459b55b480aab767637c))
* increased model count ([156b29d](https://github.com/AlexsJones/llmfit/commit/156b29deb077a1d66948254b370597a118fd5daf))
* increment version ([283bebb](https://github.com/AlexsJones/llmfit/commit/283bebb8eca5da2fc7124b665ae773fda48aed93))
* overall to the scoring system ([f475938](https://github.com/AlexsJones/llmfit/commit/f4759381d23b834e0a42a4699d23fb3f858fe677))
* overall to the scoring system ([b0696cf](https://github.com/AlexsJones/llmfit/commit/b0696cf297f1cb11247493355406d8b9c56510db))
* overall to the scoring system ([37e2e10](https://github.com/AlexsJones/llmfit/commit/37e2e10076f450f79165d92541baf04957ec2fe9))
* plumbing 2 ([1c615bb](https://github.com/AlexsJones/llmfit/commit/1c615bb57b7395f9be888245f8157dec2bab8bb4))
* plumbing 2 ([dd6a3ec](https://github.com/AlexsJones/llmfit/commit/dd6a3ec20e09ae72eada1fada73a6392c9673221))
* pull functionality ([923e7e7](https://github.com/AlexsJones/llmfit/commit/923e7e7463dd2bd53b6438ad3c8f2eb1f7a45af4))
* release plumbing ([7d21719](https://github.com/AlexsJones/llmfit/commit/7d217192bc1638f7ff69a22c2467d7d86da96641))
* release plumbing ([3accbb4](https://github.com/AlexsJones/llmfit/commit/3accbb42c99321fb6f8ade9d2f07af0fee93ed9e))
* reworked available models for download ([9adc84f](https://github.com/AlexsJones/llmfit/commit/9adc84f3041dca14fdcdc4437409b2b81eaca5a3))
* support for windows vulkan ([cc0fd61](https://github.com/AlexsJones/llmfit/commit/cc0fd619fa31e01c398c3c23f45aa915005670c8))
* supporting 94 models ([a652be3](https://github.com/AlexsJones/llmfit/commit/a652be31dd0cbe36f89572de7022e2a145fb3788))
* updated build actions ([1e65fdd](https://github.com/AlexsJones/llmfit/commit/1e65fddecb5f183870ddf1aa865dcaddba47523a))
* updated images ([9141109](https://github.com/AlexsJones/llmfit/commit/9141109f753ef38eb2b2eb5c604edb6ee0d7e371))
* updated models ([2d6c1d6](https://github.com/AlexsJones/llmfit/commit/2d6c1d66708186c0a21cb2f082a5b4e2fb03db90))
* updated tui to support multiple providers better and also multiple GPU support ([a3ca0bd](https://github.com/AlexsJones/llmfit/commit/a3ca0bd64647fa958c15bb7038a9e02df175fe67))
* updated urls ([f75ec27](https://github.com/AlexsJones/llmfit/commit/f75ec2750f325ff73725e5b8b194ba854c8579e9))
* updated version ([2cfc73e](https://github.com/AlexsJones/llmfit/commit/2cfc73ebdb6214f801e32880ff6451b2809bbb45))


### Bug Fixes

* correctly estimate VRAM for APU integrated GPUs ([72c8cb0](https://github.com/AlexsJones/llmfit/commit/72c8cb0e7873e0a8bcf4a10aee877bc38555299c))
* correctly estimate VRAM for APU integrated GPUs (Radeon Graphics) ([8da5c2a](https://github.com/AlexsJones/llmfit/commit/8da5c2a0443b73a3ac78ac087b0f08acdba6aaa9)), closes [#25](https://github.com/AlexsJones/llmfit/issues/25)
* update OpenClaw skill to match actual CLI output ([f38a0e5](https://github.com/AlexsJones/llmfit/commit/f38a0e56ef332bde8f3b03f8b06b5982fe90c1cc))
* update OpenClaw skill to match actual CLI output ([e1adbfd](https://github.com/AlexsJones/llmfit/commit/e1adbfd0abd786bc7a99496f20a7f81070bc8fe3))

## [0.3.6](https://github.com/AlexsJones/llmfit/compare/llmfit-v0.3.5...llmfit-v0.3.6) (2026-02-21)


### Features

* release plumbing ([7d21719](https://github.com/AlexsJones/llmfit/commit/7d217192bc1638f7ff69a22c2467d7d86da96641))
* release plumbing ([3accbb4](https://github.com/AlexsJones/llmfit/commit/3accbb42c99321fb6f8ade9d2f07af0fee93ed9e))

## [0.3.5](https://github.com/AlexsJones/llmfit/compare/llmfit-v0.3.4...llmfit-v0.3.5) (2026-02-21)


### Features

* add --memory flag to override GPU VRAM autodetection ([9a02f6e](https://github.com/AlexsJones/llmfit/commit/9a02f6e1616f59783ccff5b007c25213854f63b9))
* add --memory flag to override GPU VRAM autodetection ([39c5486](https://github.com/AlexsJones/llmfit/commit/39c5486aa3d94f9b9ef36e29642b64d848d0d2b0))
* add 15 popular models from HuggingFace ([128a020](https://github.com/AlexsJones/llmfit/commit/128a020323897a67ed5d12dd397bcf4924a6bf51))
* Add 15 popular models from HuggingFace (33→48 models) ([c45606b](https://github.com/AlexsJones/llmfit/commit/c45606bdb235b6bfe616bb616b1364a97e76f0c1))
* add homebrew tap support and update release workflow ([db09473](https://github.com/AlexsJones/llmfit/commit/db094734288d17a49d9c3c5c99859fe0d7dc976d))
* added arc support ([b5892fc](https://github.com/AlexsJones/llmfit/commit/b5892fc2ff313e71f57b7d793c7444d2aaadc0bd))
* added logo ([c21d416](https://github.com/AlexsJones/llmfit/commit/c21d4168f2bcd6da878848f9a6f97179d558606b))
* added moe ([ac7ffe4](https://github.com/AlexsJones/llmfit/commit/ac7ffe4ed79eb22ec43cf7bc20e8cd8d102d16a9))
* adding release please ([f2bfc7f](https://github.com/AlexsJones/llmfit/commit/f2bfc7fcf2587b74e05d8ad9d1041be6de456e69))
* append (WSL) to RAM label in tui when running under WSL ([e0397cf](https://github.com/AlexsJones/llmfit/commit/e0397cf51025b393b0d4024c4ae67200ee206390))
* caught some unavailable models on ollama ([b9f38da](https://github.com/AlexsJones/llmfit/commit/b9f38da9579040a7c2bada55838c5541474883ca))
* caught some unavailable models on ollama ([c0f7c20](https://github.com/AlexsJones/llmfit/commit/c0f7c20f61cdd9ae692de6ca66344befba2fafa9))
* detect installed Ollama models and support pulling from TUI ([4159aaf](https://github.com/AlexsJones/llmfit/commit/4159aaf304b3b421679f8231cf574465783d5b41))
* first pass ([855ad3d](https://github.com/AlexsJones/llmfit/commit/855ad3d34160cce6200c0ff128c34bcdcb0b922b))
* fixed up skill ([fcb712a](https://github.com/AlexsJones/llmfit/commit/fcb712a98ac785ad83ad689d5300f17cb80a3f1c))
* fixed up skill ([1f7d1de](https://github.com/AlexsJones/llmfit/commit/1f7d1de547a31202b9d34dd62bf543f5a22b2de7))
* fixing vram on apple bug ([5e08754](https://github.com/AlexsJones/llmfit/commit/5e087549c7c1523f4d5df72bd8a915330498a795))
* fixing vram on apple bug ([b3deca1](https://github.com/AlexsJones/llmfit/commit/b3deca1d9eac16283d0e9269c68a1af1dfc871ab))
* fixing vram on apple bug ([92ddb0e](https://github.com/AlexsJones/llmfit/commit/92ddb0e82579c6018d1acb4e3dfbe1df7d582605))
* fixing vram on apple bug ([42b2081](https://github.com/AlexsJones/llmfit/commit/42b2081577bed23176c0f87d1ad0b142cce23872))
* improvements based on [#12](https://github.com/AlexsJones/llmfit/issues/12) ([5428ef8](https://github.com/AlexsJones/llmfit/commit/5428ef8cdd42e88bced1459b55b480aab767637c))
* increased model count ([156b29d](https://github.com/AlexsJones/llmfit/commit/156b29deb077a1d66948254b370597a118fd5daf))
* increment version ([283bebb](https://github.com/AlexsJones/llmfit/commit/283bebb8eca5da2fc7124b665ae773fda48aed93))
* overall to the scoring system ([f475938](https://github.com/AlexsJones/llmfit/commit/f4759381d23b834e0a42a4699d23fb3f858fe677))
* overall to the scoring system ([b0696cf](https://github.com/AlexsJones/llmfit/commit/b0696cf297f1cb11247493355406d8b9c56510db))
* overall to the scoring system ([37e2e10](https://github.com/AlexsJones/llmfit/commit/37e2e10076f450f79165d92541baf04957ec2fe9))
* pull functionality ([923e7e7](https://github.com/AlexsJones/llmfit/commit/923e7e7463dd2bd53b6438ad3c8f2eb1f7a45af4))
* reworked available models for download ([9adc84f](https://github.com/AlexsJones/llmfit/commit/9adc84f3041dca14fdcdc4437409b2b81eaca5a3))
* support for windows vulkan ([cc0fd61](https://github.com/AlexsJones/llmfit/commit/cc0fd619fa31e01c398c3c23f45aa915005670c8))
* supporting 94 models ([a652be3](https://github.com/AlexsJones/llmfit/commit/a652be31dd0cbe36f89572de7022e2a145fb3788))
* updated build actions ([1e65fdd](https://github.com/AlexsJones/llmfit/commit/1e65fddecb5f183870ddf1aa865dcaddba47523a))
* updated images ([9141109](https://github.com/AlexsJones/llmfit/commit/9141109f753ef38eb2b2eb5c604edb6ee0d7e371))
* updated models ([2d6c1d6](https://github.com/AlexsJones/llmfit/commit/2d6c1d66708186c0a21cb2f082a5b4e2fb03db90))
* updated tui to support multiple providers better and also multiple GPU support ([a3ca0bd](https://github.com/AlexsJones/llmfit/commit/a3ca0bd64647fa958c15bb7038a9e02df175fe67))
* updated urls ([f75ec27](https://github.com/AlexsJones/llmfit/commit/f75ec2750f325ff73725e5b8b194ba854c8579e9))
* updated version ([2cfc73e](https://github.com/AlexsJones/llmfit/commit/2cfc73ebdb6214f801e32880ff6451b2809bbb45))


### Bug Fixes

* correctly estimate VRAM for APU integrated GPUs ([72c8cb0](https://github.com/AlexsJones/llmfit/commit/72c8cb0e7873e0a8bcf4a10aee877bc38555299c))
* correctly estimate VRAM for APU integrated GPUs (Radeon Graphics) ([8da5c2a](https://github.com/AlexsJones/llmfit/commit/8da5c2a0443b73a3ac78ac087b0f08acdba6aaa9)), closes [#25](https://github.com/AlexsJones/llmfit/issues/25)
* update OpenClaw skill to match actual CLI output ([f38a0e5](https://github.com/AlexsJones/llmfit/commit/f38a0e56ef332bde8f3b03f8b06b5982fe90c1cc))
* update OpenClaw skill to match actual CLI output ([e1adbfd](https://github.com/AlexsJones/llmfit/commit/e1adbfd0abd786bc7a99496f20a7f81070bc8fe3))
