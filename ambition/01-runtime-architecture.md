# 01 · Runtime Architecture

December 2026

Ironwooda 0.2.0 spans roughly eight thousand lines across six layers:
`sci` (Array, Matrix, MatrixF16), `dsl` (Expr, KernelBody, KernelSpec),
`runtime` (Gpu, Buf, Kernel), `backend` (Linux GLES, Metal, CPU), `drm`
(direct Panfrost submission), and `core` (launch geometry). The
assessment: the architecture is good at the layer where it exists,
unusually disciplined by hobby standards, and structurally unprepared for
the workloads it names as goals.

## What the design gets right

`Expr`, in `src/dsl/expr.rs`, is a closed algebraic sum type with three
lowering targets: GLSL ES 3.1, Metal Shading Language, and direct host
evaluation. The third target does double duty. It powers the CPU
fallback, and it serves as a test oracle: every GPU kernel can be checked
against the same tree evaluated on the host. The reported error bounds
(`rel_l2 = 2.3e-7` for `f32`, `4.7e-3` for packed `f16x2`, at
`1024 × 1024`) owe their credibility to this property, which most
parallel runtimes bolt on afterward, if at all.

`Pipe`, in `src/ops/pipe.rs`, accumulates an expression tree and emits
one kernel dispatch per chain, eliminating intermediate DRAM
round-trips. Building the graph, then lowering once, is precisely how
XLA and MLIR earn their performance; the project contains the seed of a
fusion pass without yet knowing it.

The `kernel!` macro admits what the IR cannot express. Loops, shared
memory, and register tiling lie beyond `Expr`; rather than pretend
otherwise, the macro provides a typed named-binding layer over raw kernel
bodies. That honesty will save the project from its own abstraction.

The backends deserve the most respect. Both load their driver libraries
with `dlopen` at runtime: libgbm, libEGL, and libGLESv2 on Linux; Metal,
Foundation, and the Objective-C runtime on macOS. Headless execution,
zero build-time dependencies, no X11. The `drm` module goes further,
submitting jobs directly to the Panfrost kernel driver and splitting
large dispatches into row stripes that respect the 500 ms hardware
watchdog. Few hobby runtimes reach ioctl-level submission; fewer still
document the journey in a companion book.

Verification and telemetry are first-class. Benchmarks report measured
clocks, voltages, temperatures, and utilization against theoretical
peak: 32% of FP32 peak, or 8.2 GF/s, on the Mali-G52. Deterministic
teardown through `Rc<GpuInner>` resolves the classic OpenGL
object-lifetime trap.

## What ambition will break

Three gaps separate the current design from an inference engine; a
fourth separates it from a rendering engine.

**Execution: synchronous and single-threaded.** `Gpu` is `Rc<GpuInner>`
with a `RefCell` kernel cache; the device is neither `Send` nor `Sync`,
and every operation dispatches then synchronizes. The quickstart's
five-step chain runs as five dispatches and five syncs: the binary
operator accounts for one, and each `Pipe` stage compiles a fresh program
and runs it to completion. Fusion holds only within a single chain.
`softmax` performs two host round-trips, `max` and `sum`, between three
GPU dispatches, because reductions exist nowhere on the device. An
inference engine lives or dies by asynchronous queues, buffer reuse, and
zero host synchronization in the hot loop. Execution, not ergonomics, is
the first rework. The seam already exists: `Backend::dispatch` carries a
`sync_after` flag, and the `enqueue`/`sync` pair is in place; the queue
abstraction and `Send + Sync` handles remain to be built.

**The IR stops where the FLOPs begin.** `Expr` covers scalar elementwise
arithmetic. Matrix multiplication, the arithmetic that matters, lives as
eight hand-written strings in `src/ops/matmul_shaders.rs`: four kernels
in GLSL, the same four in MSL. Every future operator (convolution, layer
normalization, attention, rotary embeddings) doubles the inventory. At
an inference library's thirty to fifty operators, hand-maintained
dialects become untenable, and correctness suffers precisely where the
`Expr` oracle cannot see. The constraint driving this state is GLES 3.1
itself: no fp16 storage, hence the `f16x2`-packed-in-`u32` workaround
with its host-side pack/unpack round-trips that the benchmarks exclude;
no subgroup operations; no int8 dot products. An inference engine needs
those instructions, and OpenGL ES will never offer them.

**Rendering demands a resource model that does not exist.** Textures,
samplers, render passes, vertex and fragment stages, MSAA, depth, and
window-system integration are absent from a compute-only, headless
backend. The `Expr` DSL transfers: shader math remains shader math. The
backend surface area, however, is a different animal. EGL pbuffer
surfaces offer a headless interim consistent with the project's
philosophy.

## Small debts, worth paying now

`Expr::Var(&'static str)` and the hardcoded binding names in
`KernelSpec::map_1d` and `zip_1d` block runtime graph construction; an
inference engine builds graphs from model files at runtime, not compile
time. `Pipe::run` compiles a new GLSL program on every call, with no
cache keyed on the expression: built-in kernels are cached, ad-hoc chains
are not, and repeated inference steps pay a constant recompile tax. Both
repairs cost little today and a great deal tomorrow.

## The verdict

The design's greatest strength is honesty. The `MatmulAlgo` tier enum
declares when the fast path applies, the `kernel!` macro declares when
the IR does not, and the verification harness declares whether the result
is right. The next phase requires three decisions, not features: an
asynchronous execution model, a single intermediate representation for
heavy kernels, and a position on Vulkan, before or after the inference
engine. Document 05 sequences them.
