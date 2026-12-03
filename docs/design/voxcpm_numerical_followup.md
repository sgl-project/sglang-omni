# VoxCPM numerical-path follow-up

## Decision boundary

M0 remains unaccepted. The default and deterministic full evaluations retain their original failed/open quality gates. Seven supported version/mode combinations now have one frozen English sample with exact same-process paired latent histories under isolated fully eager interventions, not a production candidate. Do not promote this result to default-Graph, bilingual quality, concurrency or waveform acceptance.

## Established diagnostic boundaries

- Official-only requests exhibit repeatable cold/warm reference-encoder and waveform differences under default TorchScript optimization. Disabling optimized execution makes three repeated requests exact for each version but changes the numerical policy and cannot replace frozen official outputs.
- Actual shared CFM noise is exact in measured paired generation. Eager/scripted Snake, packed/separate GEMMs and continuous/noncontiguous local-feature projection layouts explain measured independent numerical differences.
- Post-build Python hooks do not replace captured AR Graph decode. Earlier official-shape subset generation therefore exercised substituted prefill but original captured decode; its score failures are retained, not evidence about a fully substituted path.
- A fresh native V1.5 full VAE strictly loaded from checkpoint decodes actual official latent input exactly. Stateful chunked decoding is repeatable but differs from full decode in FP32. FP64 and independent TF32 controls identify a cuDNN TF32 contribution for the measured input; this is not a universal tolerance or state-correctness proof.

## Existing graph ownership boundary

The shared builder calls model-specific setup_model after deferred infrastructure creation and before validate_after_model_setup, compile_model and init_sglang_cuda_graphs. VoxCPM post_cuda_graph_setup subsequently captures diffusion graphs. See sglang_omni/scheduling/engine_factory.py and sglang_omni/models/voxcpm_common/engine_builder.py. Numerical implementations that affect AR capture must be installed at construction or model-specific setup, not after build returns. No shared builder change is required merely to establish this ordering.

## Next bounded experiment

1. Keep production defaults unchanged. Build an isolated static-buffer cached-attention comparison using scheduler-owned native KV addresses and actual sequence lengths. Do not fabricate ForwardBatch, mutate the allocator, read CUDA tensors into Python during capture or allocate sequence-dependent temporary cache tensors inside replay.
2. Compare that implementation eagerly against the existing diagnostic on actual frozen prompt/decode inputs before capture. Preserve full input/output tensors and the exact noise sequence. Include variable prompt lengths and both first and later decode steps.
3. Capture batch sizes one and two only after all static buffers and numerical modules are installed. Verify actual graph replay coverage separately from eager hook invocation, including padded inactive rows and repeated replay. Default/custom CFM routing remains independently testable.
4. Reject the proposed path if static attention requires an excessive full-capacity per-layer cache duplicate or bypasses native scheduling ownership. Do not solve this by disabling Graph in production or changing a shared global precision policy.
5. Only after this experiment passes, define the smallest model-local implementation and regressions. Any change to the production numerical policy requires affected service, concurrent/retraction, formal quality, power and performance validation on a newly frozen candidate. A passing single-sample paired diagnostic is not permission to transfer previous acceptance results.

## Static attention probe result

The isolated static-buffer SDPA probe replays all 448 captured official V1.5 decode attention inputs at batch sizes one and two, for 896 comparisons. Graph/eager output is exact in every comparison and the first row matches the original official output in all comparisons. Evidence is static-sdpa-graph/{report,summary}.json and raw telemetry under .voxcpm-runs/m0-continuation. Batch two duplicates each input; it is not two distinct live requests or a scheduler concurrency test. This probe uses preassembled dense K/V and does not implement native paged-KV gathering, update lengths, padded admission, or full-model Graph integration. It establishes only operator-level capture feasibility; the next experiment must preserve native KV ownership and measure the cost of any dense static gather buffers.

## Mapped gather probe result and working-set bound

The next isolated probe scatters recorded K/V into rolled physical-token layouts and captures mapping-based gather plus length-derived mask plus SDPA. It updates mappings and effective lengths between replays; batch two uses different captured inputs. All 896 comparisons match captured official outputs exactly. Evidence is paged-sdpa-graph/{report,summary}.json. The physical pool is simulated and has no native allocator/request ownership; empty/padded rows are not tested. It must not be described as native scheduler integration.

For BF16 dense K/V at checkpoint max_length, the pair of attention-input buffers costs 2 MiB per request/layer for V1, 4 MiB for V1.5 and 8 MiB for V2. If retained per layer, their 30/32/36 Base-plus-Residual layers cost 60/128/288 MiB per request before graph-bucket duplication, intermediate gather outputs, masks and alignment. A reusable scratch design could reduce residency, but must prove sequential graph-node safety and distinct graph-bucket lifetime ownership. Avoid claiming the small batch-one operator probe establishes acceptable max-concurrency memory or latency.

## Padding-row control

Alternating the second Graph row between a real recorded input and zero effective length preserves exact output in all 896 mapped-gather comparisons. Empty-row output is exactly zero and the active row remains exact. Evidence is paged-sdpa-padding/{report,summary}.json. This tests zero-length masking with valid simulated mapping addresses, not native scheduler padding conventions, invalid sentinel addresses or NaN-filled unused KV. Native integration must sanitize mapping indices before gather rather than assuming an attention mask prevents out-of-bounds memory access.

The dirty-padding follow-up sets unused logical mapping entries to -1 and their physical K/V contents to NaN. Before gather it maps invalid positions to address zero; afterward it explicitly zeros masked K/V positions. With alternating empty rows, all 896 comparisons still match official active-row/zero inactive-row expectations exactly. Evidence is paged-sdpa-dirty/{report,summary}.json. Valid simulated indices are controlled; native request mappings, allocation/reuse and valid-length bounds remain untested. The probe does not permit clamping corrupt valid indices or silently hiding an allocator error.

## Live native-pool probe

A first-Base-layer sidecar diagnostic on V1.5 reads the real MHATokenToKVPool and scheduler req_to_token mapping after native attention has written KV. It captures static mapping gather, sanitization, mask and SDPA once, then updates static query/request-row/length buffers for actual decode steps. Across two sequential continuation requests (frozen EN indices 8 and 9), all 41 actual decode comparisons match the same-input eager SDPA exactly. Both requests finish successfully. Evidence is native-pool-v15-graph/native-pool-graph.json, records.jsonl and raw telemetry. The graph does not replace native attention output, does not allocate or mutate KV slots, and is not the model's AR Graph; no full-model official parity or concurrent-request claim follows. Native mapping table width is 32772 whereas checkpoint capacity is 8192, so production design must bound context explicitly and slice before gathering rows to avoid needless full-table intermediates. Retraction, allocator reuse with retained cache, multi-request Graph capture and shared scratch ownership remain separate gates.

The live-pool sidecar extends to V1 and V2 on the same two sequential continuation indices: 69 and 42 actual decode comparisons respectively, all graph/eager exact, with four successful requests. These versions slice the mapping table to checkpoint capacity before index_select. Recorded capture memory_allocated deltas are 2048/4096 bytes; these are raw retained-allocation counters, not total Graph working-set or private-pool residency measurements and must not supersede dense-buffer bounds. Evidence is native-pool-{v1,v2}-graph/native-pool-graph.json with generation records/telemetry. Including V1.5, live-pool sidecars cover 152 decode comparisons, still only first Base layer, serial requests and separate attention Graphs.

## Current implementation checkpoint

The operator probes above are historical feasibility evidence, not the current delivery state. Candidate version-decoder-candidate-9370e126733b integrates explicit request-span prefill/static-row decode arithmetic, native-owned KV SDPA, per-request diffusion and transactional per-stream audio output behind SGLANG_VOXCPM_ENABLE_REQUEST_LOCAL_NUMERICS=1. Native attention still executes for KV bookkeeping, so duplicate computation remains. Natural feature layouts, request-span prefill FSQ and per-instance scripted VAE selection replace development hooks; the fixed three-pass one-second zero-audio encoder initialization is part of startup, not hidden sample exclusion.

Decoder policy is version-specific: V1.0 bounded rolling prefix windows, V1.5 stateful reference-context decode, V2 stateful zero-reference-context decode. Request history participates in rollback/release/clear. Both complete/stream service paths use the same candidate policy, while quality comparisons retain separate pinned official complete and streaming baselines. This is a numerical correctness candidate, not a performance optimization or global precision change.

The one frozen candidate passes all 22 frozen streaming quality point/interval gates with 448 outputs and zero generation/scoring failures, bounded three-version HTTP concurrency PCM and seven actual-GPU replay cases. Full 21644-output bilingual complete evaluation now passes all 22 point/interval gates with zero generation/scoring failures; all 448 candidate complete/stream subset pairs are exact. Twelve final same-source steady performance phases also complete with valid telemetry. The scoring subprocess succeeds but its separate power wrapper rejects a 15.55-second sampling gap, so scoring energy is not accepted evidence. Final reproducible-tool delivery and same-source review remain open. Do not combine these passing subgates with older candidate results to claim M0 accepted. Exact evidence and failed/intermediate measurements remain in the chronological status and evaluation report.

## Reproducibility constraints

Retain cold requests and failed attempts. State exact TorchScript warmup/execution policy rather than silently warming until outputs match. Preserve the pinned official baseline and scorer. Do not widen numerical or quality thresholds to observed errors. No commit, push, online Issue change, M1 scenario expansion or GPU power/frequency change is authorized by this follow-up.

Independent read-only exploration was attempted but failed with a provider API error; no independent-agent verification is claimed. This proposal rests on inline source inspection and the recorded diagnostic evidence in voxcpm_m0_status.md.
