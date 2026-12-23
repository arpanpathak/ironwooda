# 05 · Roadmap

December 2026

Capability grows in dependency order: execution model, graph, operators, models. Each stage ends with one deliverable. Each deliverable depends only on completed work.

## Stage 0 · Small debts

Owned strings in the IR replace &amp;'static str. A kernel cache keyed on the expression hash ends the per-Pipe recompile. Device-side reductions use workgroup partial sums with atomics. Device-side f16 pack/unpack kernels remove the host round-trips that the benchmarks exclude.

Deliverable: benchmark tables whose f16 rows include the full cost.

## Stage 1 · Execution model

Send + Sync device handles. An asynchronous command queue. A buffer arena. Double-buffered uploads. No allocation and no host synchronization in the hot loop. Backend::dispatch already takes a sync_after flag. The change is local.

Deliverable: pipelined matmul. The upload of batch N+1 overlaps the compute of batch N.

## Stage 2 · Kernel representation

The syn-based kernel! macro from Document 02, with a CPU interpreter. The statement AST becomes the basis of Stage 3.

Deliverable: custom kernels verified against the host reference. The elementwise tier holds this property today. The kernel tier does not.

## Stage 3 · Graph IR and fusion

A tensor DAG over buffers, with fusion passes. Elementwise chains merge. Matmul fuses with bias and activation. Memory planning reuses buffers. Pipe is the prototype. Watch the arithmetic intensity (FLOPs per byte transferred).

Deliverable: a fused transformer block measured against its unfused equivalent.

## Stage 4 · Operators

Fused GEMM variants, layer normalization, softmax, attention, rotary embeddings, convolution. The Stage 0 reductions and the Stage 3 fusion are prerequisites. Each operator ships with a CPU reference and an error bound.

Deliverable: a correct fused attention kernel with published numerics.

## Stage 5 · Models

Weight loading (GGUF, ONNX, safetensors), tokenization, sampling, a serving loop. This work is not GPU work.

Deliverable: a model answering a prompt on the fleet.

## Parallel track · CUDA backend

Start after Stage 1, so that the queue serves both backends. Use the emitter from Document 04. Add FP8 and FP4 quantization. They are the current limit on the Thor tensor cores.

Deliverable: the same fused transformer block, one source, on Mali and on Blackwell.

## Rendering, after

A rendering engine costs five to ten times the inference engine. The resource model (textures, samplers, render passes, vertex and fragment stages, MSAA, depth, window-system integration) does not exist in a headless compute backend. The scene stack is additional work. EGL pbuffer surfaces give a headless interim. Sequence rendering after inference proves the graph IR and the execution model at scale.

## Dependency rule

Each stage depends only on earlier stages.
