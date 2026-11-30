//! Head-to-head `executable.jit_compile()` vs `executable.parrot_compile()` AND
//! 10x1MiB / 10x165B unaligned Direct Mapping execution benchmark on `anza-xyz/sbpf` (`parrot/perf`).
//!
//! Designed to run on the exact same `x86_64` CI runner as `bench_jit_compile_vs_agave.rs`
//! and `bench_direct_mapping_10x1mb.rs` in `aeyakovenko/sbpf` so Agave, Parrot, Lean-Eager,
//! and Lean-Lazy are directly comparable on identical hardware and workloads.

#![allow(clippy::arithmetic_side_effects)]

use std::{
    convert::TryInto,
    fs::File,
    io::Read,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use solana_sbpf::{
    aligned_memory::AlignedMemory,
    assembler::assemble,
    ebpf,
    elf::Executable,
    error::ProgramResult,
    memory_region::MemoryRegion,
    program::{BuiltinProgram, FunctionRegistry, SBPFVersion},
    test_syscalls::SyscallString,
    test_utils::TestContextObject,
    verifier::RequisiteVerifier,
    vm::{Config, EbpfVm, ExecutionMode},
};

const EMPTY_INSN: [u8; 8] = [0xbf, 0x11, 0, 0, 0, 0, 0, 0];
const SMALLEST_INSN: [u8; 8] = [0xb4, 0x01, 0, 0, 1, 0, 0, 0];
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
    let exe = assemble::<TestContextObject>(src, Arc::new(BuiltinProgram::new_loader(config)))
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

fn run_compile_case(
    name: &str,
    executable: &Executable<TestContextObject>,
    warmup: usize,
    iters: usize,
) {
    let text_len = executable.get_text_bytes().1.len();
    let num_insns = text_len / 8;

    let (agave_dt, agave_code, _agave_mem) =
        measure_compile(executable, warmup, iters, |e| e.jit_compile().unwrap());
    let (parrot_dt, parrot_code, parrot_mem) =
        measure_compile(executable, warmup, iters, |e| e.parrot_compile().unwrap());
    let ratio = agave_dt.as_secs_f64() / parrot_dt.as_secs_f64().max(1e-12);
    println!(
        "[PARROT_COMPILE] {:<22} | text={:>7}B ({:>7} insns) | Agave={:>9} ({:>7.1} MiB/s, code={:>8}B) | Parrot={:>9} ({:>7.1} MiB/s, {:>5.2}x, code={:>8}B, mem={:>8}B)",
        name,
        text_len,
        num_insns,
        fmt_dur(agave_dt),
        mib_per_sec(text_len, agave_dt),
        agave_code,
        fmt_dur(parrot_dt),
        mib_per_sec(text_len, parrot_dt),
        ratio,
        parrot_code,
        parrot_mem,
    );
}

#[test]
fn bench_parrot_compile_and_direct_mapping() {
    println!();
    println!("================================================================================");
    println!(
        "PARROT (`anza-xyz/sbpf` parrot/perf) vs AGAVE `jit_compile()` (arch={})",
        std::env::consts::ARCH
    );
    println!("================================================================================");

    // Measure one-time cold template initialization for V0 and V3 before steady-state runs.
    let t_v0 = Instant::now();
    let _ = solana_sbpf::codegen::jit_templates(SBPFVersion::V0);
    let cold_v0 = t_v0.elapsed();
    let t_v3 = Instant::now();
    let _ = solana_sbpf::codegen::jit_templates(SBPFVersion::V3);
    let cold_v3 = t_v3.elapsed();
    println!(
        "[PARROT_INIT] one-time LazyLock jit_templates build: V0={}, V3={}",
        fmt_dur(cold_v0),
        fmt_dur(cold_v3)
    );

    run_compile_case(
        "relative_call_sbpfv0",
        &elf_executable("tests/elfs/relative_call_sbpfv0.so"),
        10,
        200,
    );
    run_compile_case(
        "relative_call_sbpfv3",
        &elf_executable("tests/elfs/relative_call.so"),
        10,
        200,
    );
    run_compile_case(
        "straight_line",
        &elf_executable("tests/elfs/straight_line.so"),
        3,
        15,
    );
    run_compile_case(
        "many_functions",
        &elf_executable("tests/elfs/many_functions.so"),
        3,
        15,
    );
    run_compile_case(
        "many_relocations",
        &elf_executable("tests/elfs/many_relocations.so"),
        3,
        15,
    );
    run_compile_case("large_4096x", &sbpfv3_executable(&sbpfv3_text(4096)), 2, 10);
    run_compile_case(
        "mixed_2mib_realistic",
        &sbpfv3_executable(&mixed_realistic_text(8192)),
        2,
        5,
    );
    run_compile_case(
        "10mib_empty",
        &sbpfv3_executable(&filled_text(EMPTY_INSN, 10)),
        1,
        3,
    );
    run_compile_case(
        "10mib_smallest",
        &sbpfv3_executable(&filled_text(SMALLEST_INSN, 10)),
        1,
        3,
    );
    run_compile_case(
        "10mib_largest",
        &sbpfv3_executable(&filled_text(LARGEST_INSN, 10)),
        1,
        3,
    );

    bench_mainnet_fixture_elfs(
        "/tmp/pump.bin",
        &[
            ("mainnet_pump_fun", 0),
            ("mainnet_ata", 1),
            ("mainnet_spl_token", 2),
        ],
    );
    bench_mainnet_fixture_elfs(
        "/tmp/jup6.bin",
        &[
            ("mainnet_jupiter_v6", 0),
            ("mainnet_manifest_v3", 3),
            ("mainnet_token_2022", 4),
            ("mainnet_pumpswap", 5),
        ],
    );

    // Also run the exact same 10x1MiB unaligned ping-pong Direct Mapping + ALU/call loop
    // execution workloads to compare Parrot execution speed vs Agave on the exact same CPU!
    run_direct_map_pingpong_parrot();
    run_compute_and_call_loops_parrot();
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
    let mut off = 8 + 8 + 8 + 32;
    let n_progs = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
    off += 4;
    let mut elfs = Vec::with_capacity(n_progs);
    for _ in 0..n_progs {
        off += 32;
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
        run_compile_case(label, &executable, 2, 10);
    }
}

const NUM_ACCOUNTS: usize = 10;
const LARGE_ACCT_SIZE: usize = 1024 * 1024;
const UNALIGNED_META_SIZES: [usize; NUM_ACCOUNTS] =
    [137, 149, 163, 173, 181, 191, 197, 211, 223, 229];

fn run_direct_map_pingpong_parrot() {
    let mut acct_ptrs_buf = vec![0u8; NUM_ACCOUNTS * 8];
    let mut meta_bufs = Vec::with_capacity(NUM_ACCOUNTS);
    let mut data_bufs = Vec::with_capacity(NUM_ACCOUNTS);
    let mut cursor = ebpf::MM_INPUT_START + (NUM_ACCOUNTS as u64) * 8;
    for i in 0..NUM_ACCOUNTS {
        let meta_len = UNALIGNED_META_SIZES[i];
        let mut meta = vec![0u8; meta_len];
        meta[0] = i as u8;
        meta_bufs.push(meta);
        cursor += meta_len as u64;
        acct_ptrs_buf[i * 8..(i + 1) * 8].copy_from_slice(&cursor.to_le_bytes());
        let mut data = vec![0u8; LARGE_ACCT_SIZE];
        for off in (0..LARGE_ACCT_SIZE.saturating_sub(7)).step_by(8) {
            let val = ((i as u64 + 1) << 40) ^ (off as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            data[off..off + 8].copy_from_slice(&val.to_le_bytes());
        }
        data_bufs.push(data);
        cursor += LARGE_ACCT_SIZE as u64;
    }

    let mut asm = String::new();
    for i in 0..NUM_ACCOUNTS {
        let slot_off = (i as i64) * 8;
        let stack_off = -8 - (i as i64) * 8;
        asm.push_str(&format!("ldxdw r2, [r1+{slot_off}]\n"));
        asm.push_str(&format!("stxdw [r10{stack_off}], r2\n"));
    }
    asm.push_str("mov64 r0, 0\nmov64 r6, 0\nmov64 r7, 1048576\n");
    asm.push_str("loop:\n");
    for i in 0..NUM_ACCOUNTS {
        let stack_off = -8 - (i as i64) * 8;
        asm.push_str(&format!(
            "ldxdw r2, [r10{stack_off}]\nadd64 r2, r6\nldxdw r3, [r2+0]\nxor64 r0, r3\nadd64 r3, 1\nstxdw [r2+0], r3\n"
        ));
    }
    asm.push_str("add64 r6, 256\njlt r6, r7, loop\nexit\n");

    let config = Config {
        aligned_memory_mapping: false,
        noop_instruction_rate: 0,
        enabled_sbpf_versions: SBPFVersion::V0..=SBPFVersion::V3,
        ..Config::default()
    };
    let stack_size = config.stack_size();
    let loader = Arc::new(BuiltinProgram::<TestContextObject>::new_loader(config));
    let executable = assemble::<TestContextObject>(&asm, loader.clone()).unwrap();
    executable.verify::<RequisiteVerifier>().unwrap();

    let mut run_mode = |use_parrot: bool| -> (u64, u64, Duration) {
        let _ = executable.take_compiled_program();
        if use_parrot {
            executable.parrot_compile().unwrap();
        } else {
            executable.jit_compile().unwrap();
        }
        let mut stack = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(stack_size);
        let mut heap = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(32 * 1024);
        let mut additional_regions = Vec::with_capacity(1 + NUM_ACCOUNTS * 2);
        additional_regions.push(MemoryRegion::new(
            &raw const acct_ptrs_buf[..],
            ebpf::MM_INPUT_START,
        ));
        let mut c = ebpf::MM_INPUT_START + (NUM_ACCOUNTS as u64) * 8;
        for i in 0..NUM_ACCOUNTS {
            additional_regions.push(MemoryRegion::new(&raw const meta_bufs[i][..], c));
            c += UNALIGNED_META_SIZES[i] as u64;
            additional_regions.push(MemoryRegion::new(&raw mut data_bufs[i][..], c));
            c += LARGE_ACCT_SIZE as u64;
        }
        let mapping = solana_sbpf::test_utils::create_memory_mapping(
            &executable,
            &mut stack,
            &mut heap,
            additional_regions,
            None,
        )
        .unwrap();
        let mut ctx = TestContextObject {
            remaining: 200_000_000,
            memory_mapping: mapping,
        };
        let mut vm = EbpfVm::new(
            loader.clone(),
            executable.get_sbpf_version(),
            &mut ctx,
            stack_size,
        );
        vm.registers[1] = ebpf::MM_INPUT_START;
        // Warmup
        let _ = vm.execute_program(&executable, &mut ExecutionMode::Jit, &mut []);
        let iters = 25u32;
        let t0 = Instant::now();
        let mut last_cu = 0u64;
        let mut last_ret = 0u64;
        for _ in 0..iters {
            vm.registers[1] = ebpf::MM_INPUT_START;
            let (cu, res) = vm.execute_program(&executable, &mut ExecutionMode::Jit, &mut []);
            last_cu = cu;
            match res {
                ProgramResult::Ok(v) => last_ret = v,
                ProgramResult::Err(e) => panic!("exec failed: {:?}", e),
            }
        }
        (last_cu, last_ret, t0.elapsed() / iters)
    };

    let (cu_agave, ret_agave, dt_agave) = run_mode(false);
    let (cu_parrot, ret_parrot, dt_parrot) = run_mode(true);
    assert_eq!(cu_agave, cu_parrot);
    let _ = (ret_agave, ret_parrot);
    println!(
        "[PARROT_DIRECT_MAP] 10x1MiB unaligned ping-pong (24 regions) | CUs={} | Agave={} | Parrot={} ({:.2}x vs Agave)",
        cu_agave,
        fmt_dur(dt_agave),
        fmt_dur(dt_parrot),
        dt_agave.as_secs_f64() / dt_parrot.as_secs_f64().max(1e-12),
    );
}

const ASM_ALU_LOOP: &str = "
    mov64 r0, 1
    mov64 r2, 30000
    mov64 r3, 0x9e37
loop:
    add64 r0, r2
    xor64 r0, r3
    lsh64 r3, 1
    xor64 r3, r0
    sub64 r2, 1
    jne r2, 0, loop
    exit
";

const ASM_CALL_LOOP: &str = "
    mov64 r0, 7
    mov64 r6, 8000
loop:
    mov64 r1, r0
    mov64 r2, r6
    call helper
    sub64 r6, 1
    jne r6, 0, loop
    exit
helper:
    add64 r0, r1
    xor64 r0, r2
    add64 r0, 13
    exit
";

fn run_compute_and_call_loops_parrot() {
    let cases = [
        ("ALU self-loop (30k iters)", ASM_ALU_LOOP),
        ("Call+return loop (8k iters)", ASM_CALL_LOOP),
    ];
    for &(name, asm) in &cases {
        let config = Config {
            noop_instruction_rate: 0,
            enabled_sbpf_versions: SBPFVersion::V0..=SBPFVersion::V3,
            ..Config::default()
        };
        let stack_size = config.stack_size();
        let loader = Arc::new(BuiltinProgram::<TestContextObject>::new_loader(config));
        let exe = assemble::<TestContextObject>(asm, loader.clone()).unwrap();
        exe.verify::<RequisiteVerifier>().unwrap();

        let mut run_mode = |use_parrot: bool| -> (u64, u64, Duration) {
            let _ = exe.take_compiled_program();
            if use_parrot {
                exe.parrot_compile().unwrap();
            } else {
                exe.jit_compile().unwrap();
            }
            let mut stack = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(stack_size);
            let mut heap = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(32 * 1024);
            let mapping = solana_sbpf::test_utils::create_memory_mapping(
                &exe,
                &mut stack,
                &mut heap,
                Vec::new(),
                None,
            )
            .unwrap();
            let mut ctx = TestContextObject {
                remaining: 500_000_000,
                memory_mapping: mapping,
            };
            let mut vm = EbpfVm::new(loader.clone(), exe.get_sbpf_version(), &mut ctx, stack_size);
            let _ = vm.execute_program(&exe, &mut ExecutionMode::Jit, &mut []);
            let iters = 50u32;
            let t0 = Instant::now();
            let mut last_cu = 0u64;
            let mut last_ret = 0u64;
            for _ in 0..iters {
                let (cu, res) = vm.execute_program(&exe, &mut ExecutionMode::Jit, &mut []);
                last_cu = cu;
                match res {
                    ProgramResult::Ok(v) => last_ret = v,
                    ProgramResult::Err(e) => panic!("exec failed: {:?}", e),
                }
            }
            (last_cu, last_ret, t0.elapsed() / iters)
        };

        let (cu_a, ret_a, dt_a) = run_mode(false);
        let (cu_p, ret_p, dt_p) = run_mode(true);
        assert_eq!((cu_a, ret_a), (cu_p, ret_p));
        println!(
            "[PARROT_EXEC_LOOP] {:<28} | CUs={} | Agave={} | Parrot={} ({:.2}x vs Agave)",
            name,
            cu_a,
            fmt_dur(dt_a),
            fmt_dur(dt_p),
            dt_a.as_secs_f64() / dt_p.as_secs_f64().max(1e-12),
        );
    }
}
