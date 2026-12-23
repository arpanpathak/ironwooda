# 05 · Roadmap

December 2026

Capability accretes in dependency order: the execution model precedes the
graph, the graph precedes the operators, the operators precede the
models. Each stage below ends in a demonstrable artifact, chosen so that
the artifact depends only on completed work.

## Stage 0 · Small debts, paid now

Owned strings in the IR, replacing `&'static str`; a kernel cache keyed
on the expression hash, ending the per-`Pipe` recompile; device-side
reductions, workgroup partial sums with atomics; device-side f16
pack/unpack kernels, removing the host round-trips the benchmarks
currently exclude. Artifact: benchmark tables whose f16 rows include
their full cost.

## Stage 1 · Execution model

`Send + Sync` device handles, an asynchronous command queue, a buffer
arena, and double-buffered uploads. No allocation and no host
synchronization in the hot loop. The `Backend` seam already carries a
`sync_after` flag; the surgery localizes there. Artifact: pipelined
matmul where upload of batch N+1 overlaps compute of batch N.

## Stage 2 · Kernel language

The `syn`-based `kernel!` macro of Document 02, with its CPU
interpreter. The statement AST built here becomes the seed of the next
stage. Artifact: custom kernels verified against the host oracle, a
property the elementwise tier has held alone.

## Stage 3 · Graph IR and fusion

A tensor DAG over buffers, with fusion passes: elementwise chains merge,
matmul fuses with bias and activation, memory planning reuses buffers
across the graph. `Pipe` is the prototype; this stage is where inference
engines are won, and the arithmetic intensity of the fused kernels,
FLOPs per byte transferred, is the metric to watch. Artifact: a fused
transformer block measured against its unfused equivalent.

## Stage 4 · The operator library

Fused GEMM variants, layer normalization, softmax, attention, rotary
embeddings, convolution. The Stage 0 reductions and Stage 3 fusion pay
off here; each operator ships with its CPU reference and error bound,
continuing the verification discipline. Artifact: a correct, fused
attention kernel with published numerics.

## Stage 5 · Models

Weight loading (GGUF, ONNX, safetensors), tokenization, sampling, and a
serving loop. The unglamorous eighty percent, and not GPU work at all.
Artifact: a real model answering a prompt, end to end, on the fleet.

## Parallel track · The CUDA backend

Insertion point after Stage 1, so the queue benefits both backends at
once. The emitter of Document 04, plus FP8/FP4 quantization work, which
becomes the frontier on Thor's tensor cores. Artifact: the same fused
transformer block, one source, on Mali and on Blackwell.

## Rendering, after

A rendering engine costs five to ten times the inference engine. The
resource model, textures, samplers, render passes, vertex and fragment
stages, MSAA, depth, window-system integration, does not exist in a
headless compute backend, and the scene stack above it is another
project again. EGL pbuffer surfaces provide a headless interim for
offscreen rendering consistent with the project's philosophy. Sequence
rendering only after inference proves the graph IR and the execution
model at scale.

## The ordering principle

Every stage multiplies the value of the previous one, and no stage
requires an unbuilt predecessor. The queue makes the kernels fast, the
language makes the kernels honest, the graph makes them compose, the
operators make them useful, the models make them undeniable.
