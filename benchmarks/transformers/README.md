# Four-model eager and CINN comparison

Use PaddleFormers commit `37661f1c716bcb98a7163722430210ddb30576a4` in a clean checkout or git archive (put the commit in `SOURCE_COMMIT` for archives). Activate the platform Paddle environment. From a model directory run:

```bash
export PADDLEFORMERS_DIR=/path/to/PaddleFormers
export RESULTS_DIR=/path/to/new/results/llama4
./benchmark.sh dynamic
./benchmark.sh cinn
python ../benchmarks/transformers/compare.py "$RESULTS_DIR"
```

Both commands accept `train`, `infer` or `all` as their second argument. Set `GPU_ID` to choose a CUDA card. Each case runs in a fresh process. Failed attempts retain their log; use a new result root for retries. Supply two result roots to compare the full logits and loss trajectories for the same mode across accelerators. Hashes of weights and all 24 inputs/labels must match.

All four use native PaddleFormers tiny networks, FP32, batch 1 and AdamW (2e-5). NumPy initializes learned weights deterministically. Inference uses the common initial weights in evaluation mode on the first held-out sample. The benchmark exercises fixed-input prefill. Training cycles over the first 20 samples. Defaults are 5 warmup + 500 measured updates and 10 warmup + 200 measured forwards. Use `TRAIN_WARMUP`, `TRAIN_ITERS`, `INFER_WARMUP` and `INFER_ITERS` to adjust. Device synchronization brackets the entire forward or forward/backward/update. Median latency excludes warmup. Training throughput is samples/s. Speedup percentage uses 100 × (eager_ms/CINN_ms − 1).

| Case | Fixture | CINN boundary |
| --- | --- | --- |
| Llama 4 | Existing two-layer MoE, GSM8K tokens, sequence 64 | Full text forward |
| MiniCPM3 | PaddleFormers two-layer MLA test configuration, 2048-token vocabulary, same GSM8K fixture | Full text forward |
| Llama Guard 4 | Existing tiny vision-language config, ImageNet thumbnails, class-ID text, sequence 64 | Vision encoder and language decoder blocks |
| PaddleOCR-VL | PaddleFormers two-layer vision and text test configuration, vocabulary 256, generated 28×28 digit images with transcription labels | Vision encoder and language decoder blocks |

For the multimodal cases the complete image-and-text forward is timed, including eager image packing and projection. A CINN run is accepted only if the process succeeds and its log contains a compiler marker. These fixtures measure numerical agreement and compiler performance at the stated shapes. Task quality on pretrained checkpoints needs a separate evaluation.

PaddleOCR-VL selects its upstream native Paddle vision RoPE on both platforms. The runner applies the included patch to a temporary source copy because the pinned release imports its optional Triton decorator even when Triton is unavailable.

PaddleOCR-VL CINN training defaults to `FLAGS_deny_cinn_ops=slice` on both platforms. The unrestricted backward graph on the tested MXC500 build hit a device address-translation fault after its first logged update. With `slice` handled by Paddle, both platforms completed all 505 updates. Inference uses the original fusion settings. To measure unrestricted training, use a fresh result directory and run `FLAGS_deny_cinn_ops='' ./benchmark.sh cinn train` from the model directory. Each run records its effective operator exclusions in `data/run.json` and `data/metrics.json`.

MiniCPM3 omits two forward methods’ documentation decorators and expresses two same-device FP32 casts with `astype` in the temporary copy. These edits let dy2static trace the full native forward.
