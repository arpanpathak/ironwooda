# 05 · Roadmap

December 2026

Capability accretes in dependency order: execution model, graph, operators, models. Each stage ends in a deliverable that depends only on completed work.

## Stage 0 · Small debts

Owned strings in the IR replace `&'static str`; a kernel cache keyed on the expression hash ends the per-`Pipe` recompile; device-side reductions arrive as workgroup partial sums with atomics; device-side f16 pack/unpack kernels remove the host round-trips the benchmarks currently exclude. Deliverable: benchmark tables whose f16 rows include their full cost.

## Stage 1 · Execution model

`Send + Sync` device handles, an asynchronous command queue, a buffer arena, and double-buffered uploads, with no allocation and no host synchronization in the hot loop. `Backend::dispatch` already carries a `sync_after` flag, so the surgery localizes there. Deliverable: pipelined matmul where the upload of batch N+1 overlaps the compute of batch N.

## Stage 2 · Kernel representation

The `syn`-based `kernel!` macro of Document 02, with its CPU interpreter; the statement AST built here becomes the basis of Stage 3. Deliverable: custom kernels verified against the host reference, a property the elementwise tier holds alone today.

## Stage 3 · Graph IR and fusion

A tensor DAG over buffers with fusion passes: elementwise chains merge, matmul fuses with bias and activation, memory planning reuses buffers across the graph. `Pipe` is the prototype, and arithmetic intensity (FLOPs per byte transferred) is the metric that decides the wins. Deliverable: a fused transformer block measured against its unfused equivalent.

## Stage 4 · Operators

Fused GEMM variants, layer normalization, softmax, attention, rotary embeddings, and convolution, standing on the Stage 0 reductions and the Stage 3 fusion, with each operator shipping its CPU reference and error bound. Deliverable: a correct fused attention kernel with published numerics.

## Stage 5 · Models

Weight loading (GGUF, ONNX, safetensors), tokenization, sampling, and a serving loop: the remaining eighty percent, and not GPU work at all. Deliverable: a real model answering a prompt on the fleet.

## Parallel track · CUDA backend

Insert after Stage 1 so the queue serves both backends at once, using the emitter of Document 04, with FP8 and FP4 quantization as the current limit on Thor's tensor cores. Deliverable: the same fused transformer block, one source, on Mali and on Blackwell.

## Rendering, after

A rendering engine costs five to ten times the inference engine: the resource model (textures, samplers, render passes, vertex and fragment stages, MSAA, depth, window-system integration) does not exist in a headless compute backend, the scene stack above it is another project again, and EGL pbuffer surfaces provide the only interim consistent with the project's philosophy. Sequence rendering after inference proves the graph IR and the execution model at scale.

## Dependency rule

Each stage depends only on earlier stages.
