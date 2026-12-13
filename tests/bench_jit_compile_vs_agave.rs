//! Head-to-head `Executable::jit_compile()` benchmark:
//! Agave `solana-sbpf` (`jit_compile_agave`) vs `lean-svm-jit` Eager (`jit_compile_lean`)
//! vs `lean-svm-jit` Lazy (`jit_compile_lean_lazy`) on the exact same `Executable`.
//!
//! Covers all official `benches/jit_compile.rs` workloads plus `tests/elfs/*.so` ELFs
//! (`relative_call_sbpfv0`, `relative_call`, `straight_line`, `many_functions`,
//! `many_relocations`, `large`, `10mib_empty`, `10mib_smallest`, `10mib_largest`).

#![allow(clippy::arithmetic_side_effects)]
#![cfg(feature = "lean-jit")]

use std::{
    convert::TryInto,
    fs::File,
    io::Read,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use solana_sbpf::{
    assembler::assemble,
    elf::Executable,
    program::{BuiltinProgram, FunctionRegistry, SBPFVersion},
    test_syscalls::SyscallString,
    test_utils::TestContextObject,
    verifier::RequisiteVerifier,
    vm::Config,
};

/// `mov64 r1, r1` (can be codegen'd to nothing).
const EMPTY_INSN: [u8; 8] = [0xbf, 0x11, 0, 0, 0, 0, 0, 0];
/// Small instruction: `mov32 r1, 1`.
const SMALLEST_INSN: [u8; 8] = [0xb4, 0x01, 0, 0, 1, 0, 0, 0];
/// Instruction that produces a lot of code: `jsle64 r1, 1, -1`.
const LARGEST_INSN: [u8; 8] = [0xd5, 0x01, 0xff, 0xff, 1, 0, 0, 0];

fn elf_executable(path: &str) -> Executable<TestContextObject> {
    let mut file = File::open(path).unwrap_or_else(|e| panic!("open {}: {}", path, e));
    let mut elf = Vec::new();
    file.read_to_end(&mut elf).unwrap();
    let executable =
        Executable::<TestContextObject>::from_elf(&elf, Arc::new(BuiltinProgram::new_mock()))
            .unwrap_or_else(|e| panic!("from_elf {}: {:?}", path, e));
    executable
        .verify::<RequisiteVerifier>()
        .unwrap_or_else(|e| panic!("verify {}: {:?}", path, e));
    executable
}

fn sbpfv3_text(repeat: usize) -> Vec<u8> {
    let executable = elf_executable("tests/elfs/relative_call.so");
    executable.get_text_bytes().1.repeat(repeat)
}

fn filled_text(insn: [u8; 8], mib: usize) -> Vec<u8> {
    insn.repeat((mib << 20) >> 3)
}

fn mixed_realistic_text(repeat: usize) -> Vec<u8> {
    // 32-instruction realistic Solana mix: ~35% mem loads/stores, ~45% ALU, ~15% branches, ~5% call/exit.
    let src = "
        mov64 r2, r1
        ldxdw r3, [r1+0]
        ldxdw r4, [r1+8]
        add64 r3, r4
        xor64 r3, 0x1234
        stxdw [r10-8], r3
        ldxw r5, [r1+16]
        lsh64 r5, 3
        sub64 r3, r5
        stxw [r10-16], r3
        jeq r3, 0, +4
        ldxdw r6, [r10-8]
        mul64 r6, r4
        add64 r6, 7
        stxdw [r1+24], r6
        jgt r6, r5, +2
        or64 r6, 0xff
        rsh64 r6, 1
        ldxh r7, [r1+32]
        ldxb r8, [r1+34]
        add64 r7, r8
        stxh [r10-24], r7
        stxb [r10-26], r8
        jne r7, r8, +2
        and64 r6, r7
        mov64 r0, r6
        call +2
        add64 r0, r7
        exit
        mov64 r0, r6
        add64 r0, 42
        exit
    ";
    let config = Config {
        noop_instruction_rate: 0,
        ..Config::default()
    };
    let exe = assemble::<TestContextObject>(
        src,
        Arc::new(BuiltinProgram::new_loader(config)),
    )
    .expect("assemble mixed realistic function");
    exe.verify::<RequisiteVerifier>()
        .expect("verify mixed realistic function");
    exe.get_text_bytes().1.repeat(repeat)
}

fn sbpfv3_executable(text: &[u8]) -> Executable<TestContextObject> {
    let config = Config {
        noop_instruction_rate: 0,
        ..Config::default()
    };
    Executable::<TestContextObject>::from_text_bytes(
        text,
        Arc::new(BuiltinProgram::new_loader(config)),
        SBPFVersion::V3,
        FunctionRegistry::default(),
    )
    .unwrap()
}

/// Measure median pure compile latency (excluding previous program drop/munmap) and
/// return `(median_duration, machine_code_bytes, mem_size_bytes)`.
fn measure_compile<F>(
    executable: &Executable<TestContextObject>,
    warmup: usize,
    iters: usize,
    mut compile_fn: F,
) -> (Duration, usize, usize)
where
    F: FnMut(&Executable<TestContextObject>),
{
    for _ in 0..warmup {
        let _ = executable.take_compiled_program();
        compile_fn(executable);
    }

    let mut samples = Vec::with_capacity(iters);
    let mut code_len = 0usize;
    let mut mem_sz = 0usize;
    for _ in 0..iters {
        // Drop previous compiled program outside the timed region so we measure pure jit_compile().
        let _ = executable.take_compiled_program();
        let t0 = Instant::now();
        compile_fn(executable);
        let dt = t0.elapsed();
        samples.push(dt);
        if let Some(prog) = executable.get_compiled_program() {
            code_len = prog.machine_code_length();
            mem_sz = prog.mem_size();
        }
    }
    let _ = executable.take_compiled_program();
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    (median, code_len, mem_sz)
}

fn fmt_dur(d: Duration) -> String {
    let ns = d.as_nanos();
    if ns < 1_000 {
        format!("{ns} ns")
    } else if ns < 1_000_000 {
        format!("{:.2} µs", ns as f64 / 1_000.0)
    } else {
        format!("{:.2} ms", ns as f64 / 1_000_000.0)
    }
}

fn mib_per_sec(text_bytes: usize, d: Duration) -> f64 {
    let secs = d.as_secs_f64();
    if secs <= 0.0 {
        return 0.0;
    }
    (text_bytes as f64 / (1024.0 * 1024.0)) / secs
}

fn run_case(name: &str, executable: &Executable<TestContextObject>, warmup: usize, iters: usize) {
    let text_len = executable.get_text_bytes().1.len();
    let num_insns = text_len / 8;

    // trjitt is loaded at runtime; it joins the comparison when its library is named.
    #[cfg(feature = "trjitt-jit")]
    if std::env::var_os("TRJITT_LIB").is_some() {
        let (trjitt_dt, trjitt_code, _) =
            measure_compile(executable, warmup.min(1), iters.min(3), |e| {
                e.jit_compile_trjitt().unwrap()
            });
        println!(
            "[JIT_COMPILE] {:<22} | text={:>7}B ({:>7} insns) | trjitt={:>9} ({:>7.2} MiB/s, code={:>9}B)",
            name,
            text_len,
            num_insns,
            fmt_dur(trjitt_dt),
            mib_per_sec(text_len, trjitt_dt),
            trjitt_code,
        );
    }

    let (lean_eager_dt, lean_eager_code, _lean_eager_mem) =
        measure_compile(executable, warmup, iters, |e| e.jit_compile_lean().unwrap());
    let (lean_lazy_dt, _lean_lazy_code, lean_lazy_mem) =
        measure_compile(executable, warmup, iters, |e| {
            e.jit_compile_lean_lazy().unwrap()
        });

    #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
    {
        let (agave_dt, agave_code, _agave_mem) =
            measure_compile(executable, warmup, iters, |e| e.jit_compile_agave().unwrap());
        let eager_ratio = agave_dt.as_secs_f64() / lean_eager_dt.as_secs_f64().max(1e-12);
        let lazy_ratio = agave_dt.as_secs_f64() / lean_lazy_dt.as_secs_f64().max(1e-12);
        println!(
            "[JIT_COMPILE] {:<22} | text={:>7}B ({:>7} insns) | Agave={:>9} ({:>7.1} MiB/s, code={:>8}B) | Lean-Eager={:>9} ({:>7.1} MiB/s, {:>5.2}x, code={:>8}B) | Lean-Lazy={:>9} ({:>8.1} MiB/s, {:>6.2}x, mem={:>7}B)",
            name,
            text_len,
            num_insns,
            fmt_dur(agave_dt),
            mib_per_sec(text_len, agave_dt),
            agave_code,
            fmt_dur(lean_eager_dt),
            mib_per_sec(text_len, lean_eager_dt),
            eager_ratio,
            lean_eager_code,
            fmt_dur(lean_lazy_dt),
            mib_per_sec(text_len, lean_lazy_dt),
            lazy_ratio,
            lean_lazy_mem,
        );
    }

    #[cfg(not(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64")))]
    {
        println!(
            "[JIT_COMPILE] {:<22} | text={:>7}B ({:>7} insns) | Agave=N/A (non-x86_64) | Lean-Eager={:>9} ({:>7.1} MiB/s, code={:>8}B) | Lean-Lazy={:>9} ({:>8.1} MiB/s, mem={:>7}B)",
            name,
            text_len,
            num_insns,
            fmt_dur(lean_eager_dt),
            mib_per_sec(text_len, lean_eager_dt),
            lean_eager_code,
            fmt_dur(lean_lazy_dt),
            mib_per_sec(text_len, lean_lazy_dt),
            lean_lazy_mem,
        );
    }
}

#[test]
fn bench_executable_jit_compile_agave_vs_lean() {
    println!();
    println!("================================================================================");
    println!(
        "HEAD-TO-HEAD `executable.jit_compile()` BENCHMARK (arch={})",
        std::env::consts::ARCH
    );
    println!("Agave `solana-sbpf` (`src/jit.rs`) vs `lean-svm-jit` Eager vs `lean-svm-jit` Lazy");
    println!("================================================================================");

    run_case(
        "relative_call_sbpfv0",
        &elf_executable("tests/elfs/relative_call_sbpfv0.so"),
        10,
        200,
    );
    run_case(
        "relative_call_sbpfv3",
        &elf_executable("tests/elfs/relative_call.so"),
        10,
        200,
    );
    run_case(
        "straight_line",
        &elf_executable("tests/elfs/straight_line.so"),
        3,
        15,
    );
    run_case(
        "many_functions",
        &elf_executable("tests/elfs/many_functions.so"),
        3,
        15,
    );
    run_case(
        "many_relocations",
        &elf_executable("tests/elfs/many_relocations.so"),
        3,
        15,
    );
    run_case("large_4096x", &sbpfv3_executable(&sbpfv3_text(4096)), 2, 10);
    run_case(
        "mixed_2mib_realistic",
        &sbpfv3_executable(&mixed_realistic_text(8192)),
        2,
        5,
    );
    run_case(
        "10mib_empty",
        &sbpfv3_executable(&filled_text(EMPTY_INSN, 10)),
        1,
        3,
    );
    run_case(
        "10mib_smallest",
        &sbpfv3_executable(&filled_text(SMALLEST_INSN, 10)),
        1,
        3,
    );
    run_case(
        "10mib_largest",
        &sbpfv3_executable(&filled_text(LARGEST_INSN, 10)),
        1,
        3,
    );

    let dir = std::env::var("MAINNET_FIXTURE_DIR").unwrap_or_else(|_| "/tmp".to_string());
    bench_mainnet_fixture_elfs(&format!("{}/pump.bin", dir), &[
        ("mainnet_pump_fun", 0),
        ("mainnet_ata", 1),
        ("mainnet_spl_token", 2),
    ]);
    bench_mainnet_fixture_elfs(&format!("{}/jup6.bin", dir), &[
        ("mainnet_jupiter_v6", 0),
        ("mainnet_manifest_v3", 3),
        ("mainnet_token_2022", 4),
        ("mainnet_pumpswap", 5),
    ]);
    println!("================================================================================");
}

fn mainnet_loader() -> Arc<BuiltinProgram<TestContextObject>> {
    let config = Config {
        noop_instruction_rate: 0,
        ..Config::default()
    };
    let mut loader = BuiltinProgram::<TestContextObject>::new_loader(config);
    for name in [
        "abort",
        "sol_panic_",
        "sol_log_",
        "sol_log_64_",
        "sol_log_compute_units_",
        "sol_log_pubkey",
        "sol_log_data",
        "sol_create_program_address",
        "sol_try_find_program_address",
        "sol_sha256",
        "sol_keccak256",
        "sol_secp256k1_recover",
        "sol_blake3",
        "sol_poseidon",
        "sol_memcpy_",
        "sol_memmove_",
        "sol_memcmp_",
        "sol_memset_",
        "sol_alloc_free_",
        "sol_invoke_signed_c",
        "sol_invoke_signed_rust",
        "sol_set_return_data",
        "sol_get_return_data",
        "sol_get_stack_height",
        "sol_get_clock_sysvar",
        "sol_get_epoch_schedule_sysvar",
        "sol_get_fees_sysvar",
        "sol_get_rent_sysvar",
        "sol_get_last_restart_slot",
        "sol_get_epoch_rewards_sysvar",
        "sol_get_sysvar",
        "sol_remaining_compute_units",
        "sol_get_processed_sibling_instruction",
        "sol_curve_validate_point",
        "sol_curve_group_op",
        "sol_curve_multiscalar_mul",
        "sol_alt_bn128_group_op",
        "sol_alt_bn128_compression",
        "sol_big_mod_exp",
    ] {
        let _ = loader.register_definition::<SyscallString>(name);
    }
    Arc::new(loader)
}

fn bench_mainnet_fixture_elfs(path: &str, selected: &[(&str, usize)]) {
    if !Path::new(path).exists() {
        return;
    }
    let buf = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {}", path, e));
    let mut off = 8 + 8 + 8 + 32; // slot, block_time, mainnet_cu, payer
    let n_progs = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
    off += 4;
    let mut elfs = Vec::with_capacity(n_progs);
    for _ in 0..n_progs {
        off += 32; // program_id
        let sz = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        elfs.push(&buf[off..off + sz]);
        off += sz;
    }
    let loader = mainnet_loader();
    for &(label, idx) in selected {
        if idx >= elfs.len() {
            continue;
        }
        let executable = Executable::<TestContextObject>::from_elf(elfs[idx], loader.clone())
            .unwrap_or_else(|e| panic!("from_elf {}: {:?}", label, e));
        executable
            .verify::<RequisiteVerifier>()
            .unwrap_or_else(|e| panic!("verify {}: {:?}", label, e));
        run_case(label, &executable, 2, 10);
    }
}
