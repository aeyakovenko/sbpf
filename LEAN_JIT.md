# Testing `lean-svm-jit` in Agave (`aeyakovenko/sbpf`)

This fork of `anza-xyz/sbpf` integrates the formally verified, zero-dependency
[`lean-svm-jit`](https://github.com/aeyakovenko/lean-svm-jit) x86-64 JIT compiler alongside
stock `solana-sbpf` (`src/jit.rs`) with **100% drop-in API compatibility** (`Executable`,
`JitProgram`, `EbpfVm`, `JitCompiler`, `declare_builtin_function!`).

## 1. Drop-In Patch for Agave

Add one `[patch.crates-io]` line to Agave's workspace `Cargo.toml` — no feature flag edits
needed across Agave crates:

```toml
[patch.crates-io]
solana-sbpf = { git = "https://github.com/aeyakovenko/sbpf", branch = "main" }
```

## 2. Runtime Backend Switch (`SBPF_JIT_BACKEND`)

Both `lean-svm-jit` and the stock `solana-sbpf` JIT are compiled in by default
(`default = ["jit", "lean-jit"]`). Switch backends at runtime with **zero recompilation**
(parsed once via `OnceLock`, 0 ns per-tx overhead):

| `SBPF_JIT_BACKEND` | Backend | Notes |
|---|---|---|
| `lean` *(default)* | `lean-svm-jit` eager x86-64 JIT | Verified zero-dep x86-64 backend (`V0..=V4`), inline 4-region fast path + `MemoryMapping` / `AccessViolationHandler` slow path |
| `lean-lazy` *(or `lazy`)* | `lean-svm-jit` on-the-fly lazy basic-block JIT | Zero upfront x86-64 codegen in `jit_compile()`; compiles executed basic blocks on demand |
| `agave` *(or `legacy`)* | Stock `solana-sbpf` `src/jit.rs` | Instant A/B comparison against upstream Agave JIT |

Example A/B run on Agave replay / benchmarks:

```bash
SBPF_JIT_BACKEND=agave     cargo test --release ...
SBPF_JIT_BACKEND=lean      cargo test --release ...
SBPF_JIT_BACKEND=lean-lazy cargo test --release ...
```

## 3. Explicit Rust APIs (for Benchmarks & Differential Tests)

`Executable<C>` also exposes explicit per-backend entry points in addition to `jit_compile()`:

- `executable.jit_compile_lean()` — eager `lean-svm-jit`
- `executable.jit_compile_lean_lazy()` — on-the-fly lazy `lean-svm-jit`
- `executable.jit_compile_agave()` — stock `solana-sbpf` (`x86_64` Unix)
- `solana_sbpf::lean_jit::active_backend() -> JitBackend`

## 4. Compatibility Verification

All official `solana-sbpf` JIT-vs-interpreter compatibility tests pass across `V0..=V4`
(exact `ProgramResult` / `EbpfError`, exact `instruction_count`, exact `due_insn_count`,
exact `final_pc`, exact mutated memory):

```bash
SBPF_JIT_BACKEND=lean      cargo test --release
SBPF_JIT_BACKEND=lean-lazy cargo test --release
SBPF_JIT_BACKEND=agave     cargo test --release
```

Includes:
- `tests/execution.rs` (149 tests including `test_total_chaos` 2,000,000-program random fuzzer)
- `tests/exercise_instructions.rs` (`fuzz_alu` exhaustive register-pair / opcode matrix)
- `tests/jit.rs`, `tests/verifier.rs`, `tests/static_analysis.rs`, `tests/elf.rs`, `tests/vm.rs`, unit tests & doc tests.
