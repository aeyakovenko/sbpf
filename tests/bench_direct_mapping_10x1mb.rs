//! Apples-to-Apples Direct-Mapping Benchmark & Correctness Test:
//! 10 Accounts × 1 MiB Each + 10 Small Unaligned Accounts (165 B) in `UnalignedMemoryMapping`.
//!
//! Specifically addresses Anza's critique:
//! - Uses **actual `UnalignedMemoryMapping`** (`aligned_memory_mapping = false`, 24 separate
//!   `MemoryRegion`s: rodata, stack, heap, input table, 10 unaligned prime-sized metadata regions,
//!   and 10 independent account host allocations).
//! - Places EVERY account at **completely unaligned odd/prime virtual addresses** (no 8B, 4KiB,
//!   or 1MiB alignment assumptions whatsoever!).
//! - Tests BOTH 10 × 1 MiB large accounts AND 10 × 165-byte small accounts packed inside the
//!   same 1 MiB window, PLUS Copy-On-Write (`AccessViolationHandler`) RO→RW redirection.
//! - Reports exact `slow_mem_calls` (host `MemoryMapping` fallback count) alongside apples-to-apples
//!   execution time against stock Agave `solana-sbpf` (`jit_compile_agave`) on the exact same VM!

#![allow(clippy::arithmetic_side_effects)]
#![cfg(feature = "lean-jit")]

use std::{cell::RefCell, rc::Rc, sync::Arc, time::Instant};

use solana_sbpf::{
    aligned_memory::AlignedMemory,
    assembler::assemble,
    ebpf,
    error::ProgramResult,
    lean_jit::last_slow_mem_calls,
    memory_region::{AccessType, MemoryMapping, MemoryRegion},
    program::{BuiltinProgram, SBPFVersion},
    test_utils::TestContextObject,
    verifier::RequisiteVerifier,
    vm::{CallFrame, Config, EbpfVm, ExecutionMode},
};

const NUM_ACCOUNTS: usize = 10;
const LARGE_ACCT_SIZE: usize = 1024 * 1024; // 1 MiB per account (10 MiB total)
const SMALL_ACCT_SIZE: usize = 165; // SPL Token account size (all 10 inside 1 MiB!)
/// Intentionally odd prime metadata sizes so EVERY account starts at an unaligned address!
const UNALIGNED_META_SIZES: [usize; NUM_ACCOUNTS] =
    [137, 149, 163, 173, 181, 191, 197, 211, 223, 229];

struct DirectMapEnv {
    acct_size: usize,
    acct_ptrs_buf: Vec<u8>,
    meta_bufs: Vec<Vec<u8>>,
    data_bufs: Vec<Vec<u8>>,
    acct_vaddrs: [u64; NUM_ACCOUNTS],
}

impl DirectMapEnv {
    fn new(acct_size: usize) -> Self {
        let mut acct_ptrs_buf = vec![0u8; NUM_ACCOUNTS * 8];
        let mut meta_bufs = Vec::with_capacity(NUM_ACCOUNTS);
        let mut data_bufs = Vec::with_capacity(NUM_ACCOUNTS);
        let mut acct_vaddrs = [0u64; NUM_ACCOUNTS];

        let mut cursor = ebpf::MM_INPUT_START + (NUM_ACCOUNTS as u64) * 8;
        for i in 0..NUM_ACCOUNTS {
            let meta_len = UNALIGNED_META_SIZES[i];
            let mut meta = vec![0u8; meta_len];
            meta[0] = i as u8;
            meta_bufs.push(meta);
            cursor += meta_len as u64;

            acct_vaddrs[i] = cursor;
            acct_ptrs_buf[i * 8..(i + 1) * 8].copy_from_slice(&cursor.to_le_bytes());

            let mut data = vec![0u8; acct_size];
            for off in (0..acct_size.saturating_sub(7)).step_by(8) {
                let val = ((i as u64 + 1) << 40) ^ (off as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                data[off..off + 8].copy_from_slice(&val.to_le_bytes());
            }
            data_bufs.push(data);
            cursor += acct_size as u64;
        }

        Self {
            acct_size,
            acct_ptrs_buf,
            meta_bufs,
            data_bufs,
            acct_vaddrs,
        }
    }

    fn build_regions(
        &mut self,
        ro_region: MemoryRegion,
        stack: &mut AlignedMemory<{ ebpf::HOST_ALIGN }>,
        heap: &mut AlignedMemory<{ ebpf::HOST_ALIGN }>,
        accounts_ro: bool,
    ) -> Vec<MemoryRegion> {
        // 4 base regions + 20 per-account regions = 24 separate unaligned MemoryRegions!
        let mut regions = Vec::with_capacity(4 + NUM_ACCOUNTS * 2);
        regions.push(ro_region);
        regions.push(MemoryRegion::new(stack, ebpf::MM_STACK_START));
        regions.push(MemoryRegion::new(heap, ebpf::MM_HEAP_START));
        regions.push(MemoryRegion::new(
            &raw const self.acct_ptrs_buf[..],
            ebpf::MM_INPUT_START,
        ));

        let mut cursor = ebpf::MM_INPUT_START + (NUM_ACCOUNTS as u64) * 8;
        for i in 0..NUM_ACCOUNTS {
            let meta_len = UNALIGNED_META_SIZES[i];
            regions.push(MemoryRegion::new(&raw const self.meta_bufs[i][..], cursor));
            cursor += meta_len as u64;
            debug_assert_eq!(cursor, self.acct_vaddrs[i]);
            let mut data_region = if accounts_ro {
                MemoryRegion::new(&raw const self.data_bufs[i][..], cursor)
            } else {
                MemoryRegion::new(&raw mut self.data_bufs[i][..], cursor)
            };
            data_region.access_violation_handler_payload = Some(i as u16);
            regions.push(data_region);
            cursor += self.acct_size as u64;
        }
        assert_eq!(regions.len(), 24);
        regions
    }
}

fn direct_map_config() -> Config {
    Config {
        enabled_sbpf_versions: SBPFVersion::V3..=SBPFVersion::V3,
        aligned_memory_mapping: false,
        ..Config::default()
    }
}

/// Workload 1: 10-way interleaved ping-pong across ALL 10 separate unaligned 1 MiB accounts.
/// 4,096 iters * 10 accts = 40,960 loads + 40,960 stores + 40,960 stack loads = 122,880 mem ops.
const ASM_10WAY_PINGPONG: &str = r#"
    ldxdw r2, [r1+0]
    stxdw [r10-8], r2
    ldxdw r2, [r1+8]
    stxdw [r10-16], r2
    ldxdw r2, [r1+16]
    stxdw [r10-24], r2
    ldxdw r2, [r1+24]
    stxdw [r10-32], r2
    ldxdw r2, [r1+32]
    stxdw [r10-40], r2
    ldxdw r2, [r1+40]
    stxdw [r10-48], r2
    ldxdw r2, [r1+48]
    stxdw [r10-56], r2
    ldxdw r2, [r1+56]
    stxdw [r10-64], r2
    ldxdw r2, [r1+64]
    stxdw [r10-72], r2
    ldxdw r2, [r1+72]
    stxdw [r10-80], r2

    mov64 r0, 0
    mov64 r6, 0
    lddw  r7, 1048576

loop:
    ldxdw r2, [r10-8]
    add64 r2, r6
    ldxdw r3, [r2+0]
    xor64 r0, r3
    add64 r3, 1
    stxdw [r2+0], r3

    ldxdw r2, [r10-16]
    add64 r2, r6
    ldxdw r3, [r2+0]
    xor64 r0, r3
    add64 r3, 2
    stxdw [r2+0], r3

    ldxdw r2, [r10-24]
    add64 r2, r6
    ldxdw r3, [r2+0]
    xor64 r0, r3
    add64 r3, 3
    stxdw [r2+0], r3

    ldxdw r2, [r10-32]
    add64 r2, r6
    ldxdw r3, [r2+0]
    xor64 r0, r3
    add64 r3, 4
    stxdw [r2+0], r3

    ldxdw r2, [r10-40]
    add64 r2, r6
    ldxdw r3, [r2+0]
    xor64 r0, r3
    add64 r3, 5
    stxdw [r2+0], r3

    ldxdw r2, [r10-48]
    add64 r2, r6
    ldxdw r3, [r2+0]
    xor64 r0, r3
    add64 r3, 6
    stxdw [r2+0], r3

    ldxdw r2, [r10-56]
    add64 r2, r6
    ldxdw r3, [r2+0]
    xor64 r0, r3
    add64 r3, 7
    stxdw [r2+0], r3

    ldxdw r2, [r10-64]
    add64 r2, r6
    ldxdw r3, [r2+0]
    xor64 r0, r3
    add64 r3, 8
    stxdw [r2+0], r3

    ldxdw r2, [r10-72]
    add64 r2, r6
    ldxdw r3, [r2+0]
    xor64 r0, r3
    add64 r3, 9
    stxdw [r2+0], r3

    ldxdw r2, [r10-80]
    add64 r2, r6
    ldxdw r3, [r2+0]
    xor64 r0, r3
    add64 r3, 10
    stxdw [r2+0], r3

    add64 r6, 256
    jlt   r6, r7, loop
    exit
"#;

/// Workload 2: Sequential scan + update across all 10 separate unaligned 1 MiB accounts (10 MiB).
const ASM_10X1MB_SEQUENTIAL: &str = r#"
    mov64 r0, 0
    mov64 r6, 0
    lddw  r8, 1048576

acct_loop:
    mov64 r2, r1
    add64 r2, r6
    ldxdw r3, [r2+0]
    mov64 r7, 0

byte_loop:
    mov64 r4, r3
    add64 r4, r7
    ldxdw r5, [r4+0]
    add64 r0, r5
    xor64 r5, r7
    stxdw [r4+0], r5
    add64 r7, 64
    jlt   r7, r8, byte_loop

    add64 r6, 8
    jlt   r6, 80, acct_loop
    exit
"#;

/// Workload 3: Pseudo-random access across all 10 separate unaligned 1 MiB accounts (20,000 iters).
const ASM_10X1MB_RANDOM: &str = r#"
    mov64 r0, 0
    mov64 r6, 0
    lddw  r7, 20000
    lddw  r8, 0x2545f4914f6cdd1d
    lddw  r9, 0x123456789abcdef1

l_rand:
    mov64 r2, r9
    rsh64 r2, 12
    xor64 r9, r2
    mov64 r2, r9
    lsh64 r2, 25
    xor64 r9, r2
    mov64 r2, r9
    rsh64 r2, 27
    xor64 r9, r2
    mov64 r3, r9
    mul64 r3, r8

    mov64 r2, r3
    rsh64 r2, 32
    mod64 r2, 10
    lsh64 r2, 3
    add64 r2, r1
    ldxdw r4, [r2+0]

    mov64 r5, r3
    and64 r5, 1048568
    add64 r4, r5

    ldxdw r2, [r4+0]
    xor64 r0, r2
    add64 r2, r6
    stxdw [r4+0], r2

    add64 r6, 1
    jlt   r6, r7, l_rand
    exit
"#;

/// Workload 4: 10-way ping-pong across 10 small 165-byte unaligned accounts packed inside the
/// SAME 1 MiB page (2,000 iters * 10 accts = 20,000 loads + 20,000 stores + 20,000 stack loads).
const ASM_10X165B_SMALL_PINGPONG: &str = r#"
    ldxdw r2, [r1+0]
    stxdw [r10-8], r2
    ldxdw r2, [r1+8]
    stxdw [r10-16], r2
    ldxdw r2, [r1+16]
    stxdw [r10-24], r2
    ldxdw r2, [r1+24]
    stxdw [r10-32], r2
    ldxdw r2, [r1+32]
    stxdw [r10-40], r2
    ldxdw r2, [r1+40]
    stxdw [r10-48], r2
    ldxdw r2, [r1+48]
    stxdw [r10-56], r2
    ldxdw r2, [r1+56]
    stxdw [r10-64], r2
    ldxdw r2, [r1+64]
    stxdw [r10-72], r2
    ldxdw r2, [r1+72]
    stxdw [r10-80], r2

    mov64 r0, 0
    mov64 r6, 0
    mov64 r7, 2000

l_small:
    ldxdw r2, [r10-8]
    ldxdw r3, [r2+64]
    xor64 r0, r3
    add64 r3, 1
    stxdw [r2+64], r3

    ldxdw r2, [r10-16]
    ldxdw r3, [r2+64]
    xor64 r0, r3
    add64 r3, 2
    stxdw [r2+64], r3

    ldxdw r2, [r10-24]
    ldxdw r3, [r2+64]
    xor64 r0, r3
    add64 r3, 3
    stxdw [r2+64], r3

    ldxdw r2, [r10-32]
    ldxdw r3, [r2+64]
    xor64 r0, r3
    add64 r3, 4
    stxdw [r2+64], r3

    ldxdw r2, [r10-40]
    ldxdw r3, [r2+64]
    xor64 r0, r3
    add64 r3, 5
    stxdw [r2+64], r3

    ldxdw r2, [r10-48]
    ldxdw r3, [r2+64]
    xor64 r0, r3
    add64 r3, 6
    stxdw [r2+64], r3

    ldxdw r2, [r10-56]
    ldxdw r3, [r2+64]
    xor64 r0, r3
    add64 r3, 7
    stxdw [r2+64], r3

    ldxdw r2, [r10-64]
    ldxdw r3, [r2+64]
    xor64 r0, r3
    add64 r3, 8
    stxdw [r2+64], r3

    ldxdw r2, [r10-72]
    ldxdw r3, [r2+64]
    xor64 r0, r3
    add64 r3, 9
    stxdw [r2+64], r3

    ldxdw r2, [r10-80]
    ldxdw r3, [r2+64]
    xor64 r0, r3
    add64 r3, 10
    stxdw [r2+64], r3

    add64 r6, 1
    jlt   r6, r7, l_small
    exit
"#;

fn run_once(
    executable: &solana_sbpf::elf::Executable<TestContextObject>,
    mode: ExecutionMode,
    acct_size: usize,
    budget: u64,
    accounts_ro_cow: bool,
) -> (u64, u64, u64, Vec<u8>, u64) {
    let mut env = DirectMapEnv::new(acct_size);
    let config = executable.get_config();
    let sbpf_version = executable.get_sbpf_version();
    let mut stack = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(config.stack_size());
    let stack_len = stack.len();
    let mut heap = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(32 * 1024);

    let regions = env.build_regions(
        executable.get_ro_region(),
        &mut stack,
        &mut heap,
        accounts_ro_cow,
    );
    let cow_copies: Rc<RefCell<Vec<Vec<u8>>>> = Rc::new(RefCell::new(Vec::new()));
    let cow_copies_cb = Rc::clone(&cow_copies);

    let mut context_object = TestContextObject::new(budget);
    context_object.memory_mapping = unsafe {
        if accounts_ro_cow {
            MemoryMapping::new_with_access_violation_handler(
                regions,
                config,
                sbpf_version,
                Box::new(move |ctx, region, _max_len, access_type, _vm_addr, _len| {
                    if access_type == AccessType::Store {
                        ctx.consume(100);
                        let src = region.host_buffer().ptr().as_ref().unwrap();
                        let mut copy = src.to_vec();
                        let ptr = &raw mut copy[..];
                        cow_copies_cb.borrow_mut().push(copy);
                        region.redirect(ptr);
                    }
                }),
            )
            .unwrap()
        } else {
            MemoryMapping::new(regions, config, sbpf_version).unwrap()
        }
    };

    let mut vm = EbpfVm::new(
        executable.get_loader().clone(),
        sbpf_version,
        &mut context_object,
        stack_len,
    );
    vm.registers[1] = ebpf::MM_INPUT_START;
    let mut call_frames = vec![CallFrame::default(); config.max_call_depth];
    let mut exec_mode = mode;
    let (cus, res) = vm.execute_program(executable, &mut exec_mode, &mut call_frames);
    let ret = match res {
        ProgramResult::Ok(v) => v,
        ProgramResult::Err(e) => panic!("unexpected VM error: {e:?} at pc={}", vm.registers[11]),
    };
    let slow_calls = last_slow_mem_calls();

    let mut sample = Vec::with_capacity(NUM_ACCOUNTS * 16);
    if accounts_ro_cow {
        let copies = cow_copies.borrow();
        assert_eq!(copies.len(), NUM_ACCOUNTS, "all 10 accounts must trigger COW");
        for buf in copies.iter() {
            sample.extend_from_slice(&buf[0..8]);
            sample.extend_from_slice(&buf[64..72]);
        }
    } else {
        for buf in &env.data_bufs {
            sample.extend_from_slice(&buf[0..8]);
            sample.extend_from_slice(&buf[64..72]);
        }
    }
    (cus, ret, vm.registers[11], sample, slow_calls)
}

#[test]
fn test_and_bench_direct_mapping_10_accounts_1mb_each() {
    let workloads: &[(&str, &str, usize, u64, u64, bool)] = &[
        (
            "10x1MiB unaligned ping-pong (24 regions)",
            ASM_10WAY_PINGPONG,
            LARGE_ACCT_SIZE,
            2_000_000,
            122_900,
            false,
        ),
        (
            "10x1MiB unaligned sequential scan+write (24 regions)",
            ASM_10X1MB_SEQUENTIAL,
            LARGE_ACCT_SIZE,
            5_000_000,
            327_690,
            false,
        ),
        (
            "10x1MiB unaligned random load+store (24 regions)",
            ASM_10X1MB_RANDOM,
            LARGE_ACCT_SIZE,
            2_000_000,
            60_000,
            false,
        ),
        (
            "10x165B unaligned small-acct ping-pong (24 regions, same 1MiB page)",
            ASM_10X165B_SMALL_PINGPONG,
            SMALL_ACCT_SIZE,
            2_000_000,
            60_020,
            false,
        ),
        (
            "10x1MiB unaligned ping-pong + RO->RW COW handler (24 regions)",
            ASM_10WAY_PINGPONG,
            LARGE_ACCT_SIZE,
            2_000_000,
            122_900,
            true,
        ),
    ];

    for &(name, asm, acct_size, budget, mem_ops, cow) in workloads {
        let loader = Arc::new(BuiltinProgram::new_loader(direct_map_config()));
        let exe_interp = assemble::<TestContextObject>(asm, loader.clone()).unwrap();
        exe_interp.verify::<RequisiteVerifier>().unwrap();

        let (cus_i, ret_i, pc_i, state_i, _) =
            run_once(&exe_interp, ExecutionMode::Interpreted, acct_size, budget, cow);

        // Lean eager
        let exe_lean = assemble::<TestContextObject>(asm, loader.clone()).unwrap();
        exe_lean.verify::<RequisiteVerifier>().unwrap();
        let t_comp_lean = Instant::now();
        exe_lean.jit_compile_lean().unwrap();
        let comp_lean_us = t_comp_lean.elapsed().as_secs_f64() * 1e6;
        let (cus_l, ret_l, pc_l, state_l, slow_l) =
            run_once(&exe_lean, ExecutionMode::Jit, acct_size, budget, cow);
        assert_eq!(
            (cus_l, ret_l, pc_l, &state_l),
            (cus_i, ret_i, pc_i, &state_i),
            "lean eager mismatch on {name}"
        );

        // Lean lazy
        let exe_lazy = assemble::<TestContextObject>(asm, loader.clone()).unwrap();
        exe_lazy.verify::<RequisiteVerifier>().unwrap();
        let t_comp_lazy = Instant::now();
        exe_lazy.jit_compile_lean_lazy().unwrap();
        let comp_lazy_us = t_comp_lazy.elapsed().as_secs_f64() * 1e6;
        let (cus_z, ret_z, pc_z, state_z, _slow_z) =
            run_once(&exe_lazy, ExecutionMode::Jit, acct_size, budget, cow);
        assert_eq!(
            (cus_z, ret_z, pc_z, &state_z),
            (cus_i, ret_i, pc_i, &state_i),
            "lean lazy mismatch on {name}"
        );

        let hit_pct = 100.0 * (1.0 - (slow_l as f64 / mem_ops as f64));

        let iters: usize = if cfg!(all(target_arch = "x86_64", unix)) {
            25
        } else {
            2
        };
        // Returns `(cold_1st_exec_us, warm_avg_us, code_len_after_cold, code_len_after_warm)`.
        let bench_exec = |exe: &solana_sbpf::elf::Executable<TestContextObject>| -> (f64, f64, usize, usize) {
            let mut env = DirectMapEnv::new(acct_size);
            let config = exe.get_config();
            let ver = exe.get_sbpf_version();
            let mut stack = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(config.stack_size());
            let stack_len = stack.len();
            let mut heap = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(32 * 1024);
            let regions = env.build_regions(exe.get_ro_region(), &mut stack, &mut heap, false);
            let mut ctx_obj = TestContextObject::new(budget);
            ctx_obj.memory_mapping = unsafe { MemoryMapping::new(regions, config, ver).unwrap() };
            let mut call_frames = vec![CallFrame::default(); config.max_call_depth];
            // Cold 1st execution on this executable (compiles lazy blocks on first entry)
            let cold_us = {
                ctx_obj.remaining = budget;
                let mut vm = EbpfVm::new(exe.get_loader().clone(), ver, &mut ctx_obj, stack_len);
                vm.registers[1] = ebpf::MM_INPUT_START;
                let t0 = Instant::now();
                let (_, res) = vm.execute_program(exe, &mut ExecutionMode::Jit, &mut call_frames);
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                res.unwrap();
                dt
            };
            let code_after_cold = exe
                .get_compiled_program()
                .map_or(0, |p| p.machine_code_length());
            let t0 = Instant::now();
            for _ in 0..iters {
                ctx_obj.remaining = budget;
                let mut vm = EbpfVm::new(exe.get_loader().clone(), ver, &mut ctx_obj, stack_len);
                vm.registers[1] = ebpf::MM_INPUT_START;
                let (_, res) = vm.execute_program(exe, &mut ExecutionMode::Jit, &mut call_frames);
                res.unwrap();
            }
            let warm_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            let code_after_warm = exe
                .get_compiled_program()
                .map_or(0, |p| p.machine_code_length());
            (cold_us, warm_us, code_after_cold, code_after_warm)
        };

        let (_, _lean_exec_us, _, _) = if !cow { bench_exec(&exe_lean) } else { (0.0, 0.0, 0, 0) };
        // Measure fresh cold lazy 1st execution vs warm cached lazy execution on a clean Executable
        let (_lazy_cold_us, _lazy_exec_us, _lazy_code_cold, _lazy_code_warm) = if !cow {
            let exe_lazy_fresh = assemble::<TestContextObject>(asm, loader.clone()).unwrap();
            exe_lazy_fresh.verify::<RequisiteVerifier>().unwrap();
            exe_lazy_fresh.jit_compile_lean_lazy().unwrap();
            bench_exec(&exe_lazy_fresh)
        } else {
            (0.0, 0.0, 0, 0)
        };
        if !cow {
            assert_eq!(
                _lazy_code_warm, _lazy_code_cold,
                "lazy warm replay compiled extra bytes on {}",
                name
            );
            #[cfg(all(target_arch = "x86_64", unix))]
            assert!(
                _lazy_exec_us <= _lazy_cold_us * 2.0,
                "sanity check failed on {}: lazy warm ({:.1}us) regressed vs cold 1st exec ({:.1}us)",
                name,
                _lazy_exec_us,
                _lazy_cold_us
            );
        }

        #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
        {
            let lean_exec_us = _lean_exec_us;
            let lazy_cold_us = _lazy_cold_us;
            let lazy_exec_us = _lazy_exec_us;
            let exe_agave = assemble::<TestContextObject>(asm, loader.clone()).unwrap();
            exe_agave.verify::<RequisiteVerifier>().unwrap();
            let t_comp_agave = Instant::now();
            exe_agave.jit_compile_agave().unwrap();
            let comp_agave_us = t_comp_agave.elapsed().as_secs_f64() * 1e6;
            let (cus_a, ret_a, pc_a, state_a, _) =
                run_once(&exe_agave, ExecutionMode::Jit, acct_size, budget, cow);
            assert_eq!(
                (cus_a, ret_a, pc_a, &state_a),
                (cus_i, ret_i, pc_i, &state_i),
                "agave mismatch on {name}"
            );
            let (_, agave_exec_us, _, _) = if !cow { bench_exec(&exe_agave) } else { (0.0, 0.0, 0, 0) };
            #[cfg(feature = "trjitt-jit")]
            let trjitt_info = if std::env::var_os("TRJITT_LIB").is_some() {
                let exe_trjitt = assemble::<TestContextObject>(asm, loader.clone()).unwrap();
                exe_trjitt.verify::<RequisiteVerifier>().unwrap();
                let t_ct = Instant::now();
                exe_trjitt.jit_compile_trjitt().unwrap();
                let comp_trjitt_us = t_ct.elapsed().as_secs_f64() * 1e6;
                let (cus_t, ret_t, pc_t, state_t, _) =
                    run_once(&exe_trjitt, ExecutionMode::Jit, acct_size, budget, cow);
                assert_eq!(
                    (cus_t, ret_t, pc_t, &state_t),
                    (cus_i, ret_i, pc_i, &state_i),
                    "trjitt mismatch on {name}"
                );
                let (_, trjitt_exec_us, _, _) = if !cow { bench_exec(&exe_trjitt) } else { (0.0, 0.0, 0, 0) };
                Some((comp_trjitt_us, trjitt_exec_us))
            } else {
                None
            };
            #[cfg(not(feature = "trjitt-jit"))]
            let trjitt_info: Option<(f64, f64)> = None;
            if !cow {
                let trjitt_str = if let Some((ct, et)) = trjitt_info {
                    format!(" | trjitt_compile={ct:.1}us trjitt_exec={et:.1}us ({:.2}x vs agave)", agave_exec_us / et)
                } else {
                    String::new()
                };
                println!(
                    "[APPLES-TO-APPLES DIRECT-MAP] {name} | CUs={cus_i} | slow_fallbacks={slow_l}/{mem_ops} (inline_hit={hit_pct:.2}%) | compile: agave={comp_agave_us:.1}us lean={comp_lean_us:.1}us lazy={comp_lazy_us:.1}us | exec: agave={agave_exec_us:.1}us lean={lean_exec_us:.1}us ({:.2}x) lazy_cold={lazy_cold_us:.1}us -> lazy_warm={lazy_exec_us:.1}us ({:.2}x vs agave, {:.2}x warm/cold){trjitt_str}",
                    agave_exec_us / lean_exec_us,
                    agave_exec_us / lazy_exec_us,
                    lazy_cold_us / lazy_exec_us,
                );
            } else {
                println!(
                    "[APPLES-TO-APPLES DIRECT-MAP] {name} | CUs={cus_i} | slow_fallbacks={slow_l}/{mem_ops} (inline_hit={hit_pct:.2}%) | 10x1MiB COW bit-exact PASS"
                );
            }
        }
        #[cfg(not(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64")))]
        {
            println!(
                "[APPLES-TO-APPLES DIRECT-MAP] {name} | CUs={cus_i} | slow_fallbacks={slow_l}/{mem_ops} (inline_hit={hit_pct:.2}%) | compile: lean={comp_lean_us:.1}us lazy={comp_lazy_us:.1}us | lazy_cold={_lazy_cold_us:.1}us -> lazy_warm={_lazy_exec_us:.1}us | bit-exact PASS"
            );
        }
    }

    // Also benchmark pure ALU loop & internal function-call loop execution across Agave,
    // Lean-Eager, and Lean-Lazy (paired with Parrot in `bench_parrot_vs_agave.rs`).
    bench_compute_and_call_loops();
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

fn bench_compute_and_call_loops() {
    let cases = [
        ("ALU self-loop (30k iters)", ASM_ALU_LOOP, 500_000u64),
        ("Call+return loop (8k iters)", ASM_CALL_LOOP, 500_000u64),
    ];
    for &(name, asm, budget) in &cases {
        let config = Config {
            noop_instruction_rate: 0,
            enabled_sbpf_versions: SBPFVersion::V0..=SBPFVersion::V3,
            ..Config::default()
        };
        let loader = Arc::new(BuiltinProgram::<TestContextObject>::new_loader(config));
        let run_bench = |mode_tag: u8| -> (u64, u64, f64, f64, usize, usize) {
            let exe = assemble::<TestContextObject>(asm, loader.clone()).unwrap();
            exe.verify::<RequisiteVerifier>().unwrap();
            match mode_tag {
                0 => exe.jit_compile_lean().unwrap(),
                1 => exe.jit_compile_lean_lazy().unwrap(),
                #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
                2 => exe.jit_compile_agave().unwrap(),
                #[cfg(feature = "trjitt-jit")]
                3 => exe.jit_compile_trjitt().unwrap(),
                _ => exe.jit_compile_lean().unwrap(),
            }
            let cfg = exe.get_config();
            let ver = exe.get_sbpf_version();
            let mut stack = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(cfg.stack_size());
            let stack_len = stack.len();
            let mut heap = AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(32 * 1024);
            let regions = vec![
                exe.get_ro_region(),
                MemoryRegion::new(&mut stack, ebpf::MM_STACK_START),
                MemoryRegion::new(&mut heap, ebpf::MM_HEAP_START),
            ];
            let mut ctx_obj = TestContextObject::new(budget);
            ctx_obj.memory_mapping = unsafe { MemoryMapping::new(regions, cfg, ver).unwrap() };
            let mut call_frames = vec![CallFrame::default(); cfg.max_call_depth];
            // Cold 1st execution (compiles lazy blocks on first run)
            let (cu, ret, cold_us) = {
                ctx_obj.remaining = budget;
                let mut vm = EbpfVm::new(loader.clone(), ver, &mut ctx_obj, stack_len);
                let t0 = Instant::now();
                let (c, r) = vm.execute_program(&exe, &mut ExecutionMode::Jit, &mut call_frames);
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                (c, r.unwrap(), dt)
            };
            let code_cold = exe
                .get_compiled_program()
                .map_or(0, |p| p.machine_code_length());
            let iters: usize = if cfg!(all(target_arch = "x86_64", unix)) {
                50
            } else {
                2
            };
            let t0 = Instant::now();
            for _ in 0..iters {
                ctx_obj.remaining = budget;
                let mut vm = EbpfVm::new(loader.clone(), ver, &mut ctx_obj, stack_len);
                let (_, r) = vm.execute_program(&exe, &mut ExecutionMode::Jit, &mut call_frames);
                r.unwrap();
            }
            let warm_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            let code_warm = exe
                .get_compiled_program()
                .map_or(0, |p| p.machine_code_length());
            (cu, ret, cold_us, warm_us, code_cold, code_warm)
        };

        let (cu_e, ret_e, _, us_e, _, _) = run_bench(0);
        let (cu_z, ret_z, cold_z, us_z, code_z_cold, code_z_warm) = run_bench(1);
        assert_eq!(
            (cu_e, ret_e),
            (cu_z, ret_z),
            "eager vs lazy mismatch on {}",
            name
        );
        assert_eq!(
            code_z_warm,
            code_z_cold,
            "warm lazy replay compiled extra code on {}",
            name
        );
        #[cfg(all(target_arch = "x86_64", unix))]
        assert!(
            us_z <= cold_z * 2.0,
            "sanity check failed on {}: lazy warm ({:.1}us) regressed vs cold 1st exec ({:.1}us)",
            name,
            us_z,
            cold_z
        );
        #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
        {
            let (cu_a, ret_a, _, us_a, _, _) = run_bench(2);
            assert_eq!((cu_e, ret_e), (cu_a, ret_a), "lean vs agave mismatch on {name}");
            #[cfg(feature = "trjitt-jit")]
            let trjitt_str = if std::env::var_os("TRJITT_LIB").is_some() {
                let (cu_t, ret_t, _, us_t, _, _) = run_bench(3);
                assert_eq!((cu_t, ret_t), (cu_a, ret_a), "trjitt vs agave mismatch on {name}");
                format!(" | trjitt={us_t:.1}us ({:.2}x vs agave)", us_a / us_t)
            } else {
                String::new()
            };
            #[cfg(not(feature = "trjitt-jit"))]
            let trjitt_str = String::new();
            println!(
                "[EXEC_LOOP] {name:<28} | CUs={cu_a} | Agave={us_a:.1}us | Lean-Eager={us_e:.1}us ({:.2}x) | lazy_cold={cold_z:.1}us -> lazy_warm={us_z:.1}us ({:.2}x vs agave, {:.2}x warm/cold){trjitt_str}",
                us_a / us_e,
                us_a / us_z,
                cold_z / us_z,
            );
        }
        #[cfg(not(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64")))]
        {
            println!(
                "[EXEC_LOOP] {name:<28} | CUs={cu_e} | Lean-Eager={us_e:.1}us | lazy_cold={cold_z:.1}us -> lazy_warm={us_z:.1}us ({:.2}x warm/cold) | bit-exact PASS",
                cold_z / us_z,
            );
        }
    }
}
