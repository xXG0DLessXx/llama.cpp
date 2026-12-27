# Branch `vega7-local-llm`: llama.cpp on AMD GCN iGPUs (Radeon Vega, gfx90c)

Changes made for a home server with a Ryzen 7430U APU (Radeon Vega 7, wave64 GCN, no matrix cores, Mesa RADV),
running Gemma 4 26B-A4B / E4B and Qwen3.6-35B-A3B in `llama-server` router mode. Developed on a Vega 8 laptop
(same gfx90c family), verified on the server. Every commit message carries its measurements. Most changes only
change behaviour on AMD GCN; other GPUs keep upstream behaviour unless noted.

## Commits (oldest first)

| Commit | What | Effect (measured) |
|---|---|---|
| vulkan: wave64-aware MoE gate+up fusion | K split over 128 lanes per row; dense gate+up unfused on wave64 | gemma-4 26B tg 13.8 -> 14.4 t/s |
| vulkan: 8 rows per subgroup for the fused MoE down+sum | more work per subgroup on wave64 | generation |
| vulkan: KSTEP for the q4_0 mat-vec on GCN | more work per invocation | generation |
| gemma4-assistant: optional d2t draft-vocab trim | MTP drafter with a trimmed output layer (`d2t` tensor) | +3.4 % generation |
| vulkan: expert dedup for small MUL_MAT_ID mat-vec batches | 2-4 token verify batches read each shared expert once | +3 %, greedy output identical |
| common, server: list-valued --logit-bias | comma-separated `--logit-bias` (usable in presets); request `logit_bias` keeps server defaults | anti-slop biases |
| vulkan: GCN scalar FA layouts for large heads | head size 512: d_split 16 (old layout spilled ~1100 VGPRs **and computed wrong results**, KLD 0.04); 256: 8 rows | FA 112 -> 432 GFLOPS; prompt reading at 20-46K context ~3x |
| server: --slot-persist | slot 0 saved on sleep/exit, restored on load (streamed, little RAM); since 2027-01-01 only into the same model files and settings (fingerprint in the file name), owner-only files | 27K-token prompt back in ~1 s instead of ~7 min |
| vulkan: 24-row FA tile for 17-24 rows at head size 512 | 3-token MTP verify x GQA 8 in one tile | verify FA -24 %, +19-31 % from 2K context |
| vulkan: GGML_VK_F32ACC | opt-in full f32 accumulation in mul_mm | KLD vs f32 0.080 -> 0.033, prompt -20..-29 % |
| vulkan: GCN FA layouts for head sizes 128 and 64 | diffusion-model attention shapes | +47 % / +12 % kernel |
| vulkan: chunked accumulation in the f16acc mul_mm path | f16 per K block, f32 across blocks (all non-coopmat GPUs) | KLD 0.037 at ~fp16 speed |
| speculative: --spec-draft-global-window | MTP drafter's full-attention layer only reads the last N cached positions (row list, not just the mask); the target still verifies every token | drafter global FA 5.1 -> 0.5 ms/step at 22K; server +1.5 % at 28K, +3.6 % at 58K (N = 2048), ±0 short |
| vulkan: GCN iGPU matmul tiles for prompt processing | medium quant tile 64x64 on 128 invocations (2x4 per sub-tile); 64x32 MUL_MAT_ID tile for Q4_0/Q4_1/Q5_x/Q8_0/IQ4_NL | pp512 26B +19 %, E4B +13 %, results unchanged (same KLD) |
| vulkan: fuse GATED_DELTA_NET with the CPY of its state | delta-net decode/verify (< 64 tokens): the shader writes the final state straight into the state cache, no 2 MiB copy per layer (all GPUs) | Qwen4-35B-A3B decode +3..5 %, MTP +3 %, output bit-identical |
| vulkan: MUL_MAT_ID tile by rows per expert on GCN iGPUs (part of upstream #35757) | prompt batches of many-expert MoE (top-8 of 256: 16 rows per expert at ubatch 512) pick the tile by rows per expert, not batch size; k-quant/IQ experts only (Q4_0 etc. keep the 64x32 tile) | Qwen4-35B-A3B pp512 +7.7 %, logits unchanged; Gemma unaffected |
| vulkan: K-quant mat-vec: skip the rows a row-group call does not own | upstream #35859 made short-row (k <= 256) K-quant mat-vec calls recompute a clamped row up to NUM_ROWS times; a uniform early exit restores the old work (all GPUs) | q6_K k=256 15.8 -> 7.0 ms/token, Qwen4-35B-A3B tg +9.7 % vs plain rebase |
| vulkan: mat-vec shaders: straight-line code for a single column chunk | upstream #35859 wrapped the K-quant/IQ/TQ2_0 mat-vec loops in a column-chunk loop that compiles to slower code on GCN even when it runs once; one chunk now gets straight-line code (all GPUs, same arithmetic) | q5_K m=12288 k=2048 529 -> 406 us, iq4_xs MoE 568 -> 358 us; Qwen4 decode back to the b13713 fork speed |
| gemma4-assistant: validate the d2t ids | a drafter with out-of-range d2t ids fails to load instead of writing outside the logits | no speed change |
| vulkan: GCN scalar FA: split the softmax over the d_split lanes | head size 128, no mask: the 16 lanes sharing KV columns reduce-scatter the scores, compute max/exp once and gather P (was: every lane all of the softmax) | Anima DiT self-attention 562 -> 800 GFLOPS (+42 %), output NMSE unchanged |
| vulkan: large matmul tile for f16 weights on GCN iGPUs, chosen by work per tile (f16 x f32 only) | 128x128 mul_mm tile (was 64x64) for f16 weights x f32 activations on uma GCN where it is faster: k % 128 == 0 and 128x128 tiles * k >= 672 Ki, or >= 128 tiles at k >= 4096, >= 80 at k >= 5120 (selector gets k); fitted on 1423 shapes, run twice; f16 x f16 (im2col convs) and quants keep their tiles; BK unchanged | Anima DiT linears -1..-24 % time at k 2048 (varies by run), -39 % at k 8192; f16 LLM linears at ubatch 512 -3..-45 %; SDXL GEGLU -1..-10 %; sweep total within 1.2 % of the best tile per shape (the earlier m, n >= 1024, k >= 2048 gate: 17-18 % above); where chosen at most ~5 % slower than 64x64; convs not slowed (large tile 2.2x slower there), outputs bit-identical |

## How changes were checked

- `test-backend-ops` for the touched ops (FLASH_ATTN_EXT 6421/6421, MUL_MAT 3703/3703, MUL_MAT_ID 1816/1816).
- **KLD against exact references** with `llama-perplexity --kl-divergence`: a `-fa off` run, and a full-f32 run
  (`GGML_VK_DISABLE_F16=1`, `-fa off`). The test suite's tolerances missed both precision problems above.
- Interleaved A/B timings with repetitions (laptop clocks vary ~20 % between runs), final numbers on the server.
- Note: on kernel 7.0 the amdgpu compute watchdog is ~2 s; long single dispatches (prompt processing at large
  context and ubatch) reset the GPU on the laptop, not on the server's kernel 6.8.

## Tried and rejected

- 3 drafted tokens instead of 2 for Gemma 4 26B: about equal on short prompts, -2 % at 28K context.
- Vulkan FA: skipping masked-out blocks for single-row masks plus interleaved split-K in the scalar shader. It sped
  up the windowed drafter (1.65 -> 0.64 ms) but slowed the normal case (verify +2 %, drafter +8-18 %); the row-list
  window above gets the gain without touching the kernels.

- Upstream PRs tested on this GPU (Qwen4 / Gemma 4) and not taken: #35618 (GATED_DELTA_NET one reduction per token:
  no change on GCN), #34291 (MMVQ with emulated int dot: Gemma 26B tg -1.9 %, Qwen4 Q5_K -9..-54 %), #34721 (q8_0 more
  rows when n > 1: op +2..13 %, model level within noise), #35757 tile shapes (Gemma Q4_0 -24..-28 %; only its tile
  selection is taken, see above), #34959 (Qwen4 two prompt tokens per row list: pp +6.7 % but changes outputs, KLD
  0.019; the row-list prefill result depends on the group size in general), #35706 (q6_K scales: < 0.2 % of a token),
  #34352 / #34121 (iq4_nl: no such tensors in these models).

## Not in this branch

The branch is based on release b13876 (rebased 2027-01-01 from b13713; Gemma 4 26B/E4B logits identical to the old
base, speed within noise; Qwen4-35B-A3B prompt +4 %, decode +0.4 % after the two mat-vec fixes below, KLD to a CPU
f32 reference 0.089 -> 0.088). The server builds that release plus these commits as patches made
1:1 with `git format-patch` (no hand ports); its deployment files, model presets and measurements live with the
server (README, BENCHMARK, OPTIMIZATION-LOG).
