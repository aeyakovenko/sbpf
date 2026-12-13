//! Verified `lean-svm-jit` x86-64 JIT backend integration for `solana-sbpf`.
//!
//! Compiles `solana-sbpf` `Executable<C>` bytecode (`V0..=V4`) through `lean-svm-jit`'s
//! formally verified zero-dependency x86-64 JIT compiler and executes it directly against
//! `EbpfVm<C>`, `MemoryMapping`, `ContextObject`, and `BuiltinProgram<C>`.

#![allow(clippy::arithmetic_side_effects)]

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::OnceLock;

use lean_svm_jit::{
    sbpf::Version,
    sbpf_jit::{
        small_tlb_bucket, tlb_bucket, SbpfCompileConfig, SbpfCompileError, SbpfCompiledProgram,
        SbpfExitCode, SbpfJitContext, TlbEntry, CB_KIND_RESOLVE_ADDR, CB_KIND_SLOW_MEM,
        CB_KIND_SYSCALL, TLB_SIZE,
    },
};

thread_local! {
    static LAST_SLOW_MEM_CALLS: Cell<u64> = const { Cell::new(0) };
}

/// Number of host `MemoryMapping` slow-path fallback calls executed by the most recent
/// `lean-svm-jit` invocation on the current thread (diagnostic / benchmark verification).
pub fn last_slow_mem_calls() -> u64 {
    LAST_SLOW_MEM_CALLS.with(Cell::get)
}

use crate::{
    elf::Executable,
    error::{EbpfError, ProgramResult, StableResult},
    memory_region::{AccessType, MemoryMapping, MemoryRegion},
    program::{BuiltinFunction, SBPFVersion},
    vm::{ContextObject, EbpfVm},
};

/// Selectable JIT backend for drop-in A/B testing inside Agave.
///
/// Controlled at runtime via the `SBPF_JIT_BACKEND` environment variable (read once and cached):
/// - `lean` (default when `feature = "lean-jit"` is enabled): formally verified `lean-svm-jit`
///   eager x86-64 JIT compiler.
/// - `lean-lazy` (or `lazy` / `otf`): formally verified `lean-svm-jit` on-the-fly lazy
///   basic-block JIT (zero upfront codegen at `jit_compile()` time).
/// - `agave` (or `legacy` / `stock`): stock `solana-sbpf` x86-64 JIT compiler (`src/jit.rs`).
/// - `trjitt`: the trjitt verified sBPF JIT (AArch64 / x86-64), loaded at runtime from the
///   shared library named by `TRJITT_LIB` (see [`crate::trjitt_jit`]).
/// - `trjitt-sem`: the trjitt executable formal sBPF semantics (`Trjitt.Sbpf.runFuel`) via
///   `TRJITT_LIB` (no native codegen; empirically tests the formal specification).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JitBackend {
    /// Formally verified `lean-svm-jit` eager x86-64 JIT.
    Lean,
    /// Formally verified `lean-svm-jit` on-the-fly lazy basic-block x86-64 JIT.
    LeanLazy,
    /// Stock `solana-sbpf` (`src/jit.rs`) x86-64 JIT.
    Agave,
    /// trjitt verified sBPF JIT (or formal `Sbpf.runFuel` under `trjitt-sem`), loaded from `TRJITT_LIB`.
    Trjitt,
}

static ACTIVE_BACKEND: OnceLock<JitBackend> = OnceLock::new();

/// Returns the active JIT backend selected by `SBPF_JIT_BACKEND` (default: [`JitBackend::Lean`]).
#[inline]
pub fn active_backend() -> JitBackend {
    *ACTIVE_BACKEND.get_or_init(|| match std::env::var("SBPF_JIT_BACKEND") {
        Ok(val) => match val.trim().to_ascii_lowercase().as_str() {
            "lazy" | "lean-lazy" | "lean_lazy" | "otf" | "on-the-fly" => JitBackend::LeanLazy,
            "agave" | "legacy" | "stock" | "sbpf" => JitBackend::Agave,
            "trjitt" | "trjitt-sem" | "trjitt_sem" => JitBackend::Trjitt,
            _ => JitBackend::Lean,
        },
        Err(_) => JitBackend::Lean,
    })
}

/// Compiled program backed by `lean-svm-jit`'s verified x86-64 machine-code emitter.
#[derive(Debug)]
pub struct LeanJitProgram {
    inner: SbpfCompiledProgram,
}

impl PartialEq for LeanJitProgram {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

fn map_version(ver: SBPFVersion) -> Result<Version, EbpfError> {
    match ver {
        SBPFVersion::V0 => Ok(Version::V0),
        SBPFVersion::V1 => Ok(Version::V1),
        SBPFVersion::V2 => Ok(Version::V2),
        SBPFVersion::V3 => Ok(Version::V3),
        SBPFVersion::V4 => Ok(Version::V4),
        SBPFVersion::Reserved => Err(EbpfError::UnsupportedInstruction),
    }
}

/// Insert one non-empty `TlbEntry` into `ctx.tlb` (large / non-input) or `ctx.small_tlb`
/// (small direct-mapped accounts < 64 KiB).
#[inline(always)]
fn insert_tlb_entry(ctx: &mut SbpfJitContext, entry: TlbEntry) {
    let start = entry.vaddr;
    let len = entry.read_len;
    if len >= 65_536 || start < crate::ebpf::MM_INPUT_START {
        let idx = tlb_bucket(start);
        if len >= ctx.tlb[idx].read_len {
            ctx.tlb[idx] = entry;
        }
    } else {
        let mut cursor = start;
        let end = start.saturating_add(len);
        let mut steps = 0usize;
        while cursor < end && steps < 16 {
            let sidx = small_tlb_bucket(cursor);
            if len >= ctx.small_tlb[sidx].read_len {
                ctx.small_tlb[sidx] = entry;
            }
            cursor = (cursor & !127).saturating_add(128);
            steps += 1;
        }
    }
}

/// Single-pass TLB population into an ALREADY-zeroed `SbpfJitContext` (no redundant 4.2 KiB
/// `memset` at invocation start, and 1 pass over `mapping.get_regions()` instead of 2).
#[inline]
fn sync_tlb_into_zeroed(ctx: &mut SbpfJitContext, mapping: &MemoryMapping) {
    let mut slot_counts = [0u32; 4];
    for r in mapping.get_regions() {
        if r.is_empty() {
            continue;
        }
        let hb = r.host_buffer();
        let start = r.vm_addr_range().start;
        let end_incl = r.vm_addr_range().end.saturating_sub(1);
        let len = r.len() as u64;
        let entry = TlbEntry {
            vaddr: start,
            read_len: len,
            write_len: if hb.is_mutable() { len } else { 0 },
            host_ptr: hb.ptr().cast::<u8>() as u64,
        };
        let s0 = (start >> 32) as usize;
        let s1 = (end_incl >> 32) as usize;

        if s0 < 4 && s0 == s1 {
            let c = slot_counts[s0];
            slot_counts[s0] = c.saturating_add(1);
            if c == 0 && r.access_violation_handler_payload.is_none() {
                ctx.fixed_regions[s0] = entry;
                continue;
            }
            // Collision on non-account slot `s0`: evict any prior `fixed_regions[s0]` entry to L1/L2.
            if c == 1 {
                let evicted = ctx.fixed_regions[s0];
                if evicted.read_len != 0 {
                    ctx.fixed_regions[s0] = TlbEntry::default();
                    insert_tlb_entry(ctx, evicted);
                }
            }
            insert_tlb_entry(ctx, entry);
        } else {
            if s0 < 4 {
                let c = slot_counts[s0];
                slot_counts[s0] = c.saturating_add(1);
                if c == 1 {
                    let evicted = ctx.fixed_regions[s0];
                    if evicted.read_len != 0 {
                        ctx.fixed_regions[s0] = TlbEntry::default();
                        insert_tlb_entry(ctx, evicted);
                    }
                }
            }
            if s1 < 4 && s1 != s0 {
                let c = slot_counts[s1];
                slot_counts[s1] = c.saturating_add(1);
                if c == 1 {
                    let evicted = ctx.fixed_regions[s1];
                    if evicted.read_len != 0 {
                        ctx.fixed_regions[s1] = TlbEntry::default();
                        insert_tlb_entry(ctx, evicted);
                    }
                }
            }
            insert_tlb_entry(ctx, entry);
        }
    }
}

/// Full TLB rebuild (clears all 3 tiers then runs single-pass `sync_tlb_into_zeroed`).
#[inline]
fn sync_tlb(ctx: &mut SbpfJitContext, mapping: &MemoryMapping) {
    ctx.fixed_regions = [TlbEntry::default(); 4];
    ctx.tlb = [TlbEntry::default(); TLB_SIZE];
    ctx.small_tlb = [TlbEntry::default(); TLB_SIZE];
    sync_tlb_into_zeroed(ctx, mapping);
}

/// O(1) incremental single-region TLB update after `MemoryMapping::replace_region(idx, r)`
/// (proven sound by `LeanSvmJit.SyscallAndEpochTlbProofs.patchTlbRegion_preserves_sound`):
/// updates or invalidates every slot matching `r.vaddr` across `fixed_regions`, `tlb`, and
/// `small_tlb` (guaranteeing zero stale `host_ptr` even for multi-bucket refilled regions),
/// then inserts `r` into its primary bucket(s) without zeroing or walking all regions!
#[inline]
fn patch_tlb_region(ctx: &mut SbpfJitContext, r: &MemoryRegion) {
    let start = r.vm_addr_range().start;
    let is_empty = r.is_empty();
    let has_cow = r.access_violation_handler_payload.is_some();
    let entry = if is_empty {
        TlbEntry::default()
    } else {
        let hb = r.host_buffer();
        let len = r.len() as u64;
        TlbEntry {
            vaddr: start,
            read_len: len,
            write_len: if hb.is_mutable() { len } else { 0 },
            host_ptr: hb.ptr().cast::<u8>() as u64,
        }
    };
    let fixed_replacement = if is_empty || has_cow {
        TlbEntry::default()
    } else {
        entry
    };
    for slot in &mut ctx.fixed_regions {
        if slot.vaddr == start && slot.read_len != 0 {
            *slot = fixed_replacement;
        }
    }
    for slot in &mut ctx.tlb {
        if slot.vaddr == start && slot.read_len != 0 {
            *slot = entry;
        }
    }
    for slot in &mut ctx.small_tlb {
        if slot.vaddr == start && slot.read_len != 0 {
            *slot = entry;
        }
    }
    if !is_empty {
        insert_tlb_entry(ctx, entry);
    }
}

/// O(1) epoch-tracked TLB coherence check (`LeanSvmJit.SyscallAndEpochTlbProofs.refreshTlbEpoch_preserves_sound`):
/// - Fast path 1 (99%+ of syscalls): `cur_ptr == prev_ptr && cur_ver == prev_ver` → 0 work!
/// - Fast path 2 (single COW / resize `replace_region`): O(1) `patch_tlb_region`!
/// - Fallback (bulk mutation / CPI multi-region change / new `MemoryMapping`): `sync_tlb`.
#[inline(always)]
fn refresh_tlb_epoch(
    ctx: &mut SbpfJitContext,
    mapping: &MemoryMapping,
    prev_ptr: &mut usize,
    prev_ver: &mut (u64, u64),
) {
    let cur_ptr = mapping as *const MemoryMapping as usize;
    let cur_ver = mapping.version();
    if cur_ptr == *prev_ptr && cur_ver == *prev_ver {
        return;
    }
    refresh_tlb_epoch_slow(ctx, mapping, cur_ptr, cur_ver, prev_ptr, prev_ver);
}

#[cold]
#[inline(never)]
fn refresh_tlb_epoch_slow(
    ctx: &mut SbpfJitContext,
    mapping: &MemoryMapping,
    cur_ptr: usize,
    cur_ver: (u64, u64),
    prev_ptr: &mut usize,
    prev_ver: &mut (u64, u64),
) {
    if cur_ptr == *prev_ptr
        && cur_ver.0 == prev_ver.0
        && cur_ver.1 == prev_ver.1.wrapping_add(1)
    {
        if let Some(idx) = mapping.last_replaced_region() {
            if let Some(r) = mapping.get_regions().get(idx) {
                patch_tlb_region(ctx, r);
                *prev_ver = cur_ver;
                return;
            }
        }
    }
    sync_tlb(ctx, mapping);
    *prev_ptr = cur_ptr;
    *prev_ver = cur_ver;
}

/// Refill the appropriate software TLB bucket for `vm_addr` after a slow-path `MemoryMapping` hit.
#[inline]
fn refill_tlb_for_addr(ctx: &mut SbpfJitContext, mapping: &MemoryMapping, vm_addr: u64) {
    if let Some((_, r)) = mapping.find_region(vm_addr) {
        if !r.is_empty() {
            let hb = r.host_buffer();
            let start = r.vm_addr_range().start;
            let len = r.len() as u64;
            let entry = TlbEntry {
                vaddr: start,
                read_len: len,
                write_len: if hb.is_mutable() { len } else { 0 },
                host_ptr: hb.ptr().cast::<u8>() as u64,
            };
            if len >= 65_536 || start < crate::ebpf::MM_INPUT_START {
                ctx.tlb[tlb_bucket(vm_addr)] = entry;
            } else {
                ctx.small_tlb[small_tlb_bucket(vm_addr)] = entry;
            }
        }
    }
}

struct TrampolineState<'a, 'b, C: ContextObject> {
    vm: &'a mut EbpfVm<'b, C>,
    tlb_mapping_ptr: usize,
    tlb_version: (u64, u64),
}

unsafe extern "C" fn host_trampoline<C: ContextObject>(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    let state = &mut *ctx.user_data.cast::<TrampolineState<'_, '_, C>>();

    if ctx.cb_kind == CB_KIND_SYSCALL as u32 {
        let fn_addr = ctx.syscall_or_op as usize;
        if fn_addr == 0 {
            ctx.exit_code = SbpfExitCode::UnsupportedInstruction as u32;
            return 1;
        }
        let due = (state.vm.previous_instruction_meter as i64 - ctx.cu_remaining).max(0) as u64;
        state.vm.due_insn_count = due;
        state.vm.registers[0..6].copy_from_slice(&ctx.regs[0..6]);

        // Compile-time resolved `BuiltinFunction<C>` target — ZERO runtime `FunctionRegistry` lookup!
        let callback: BuiltinFunction<C> = std::mem::transmute::<usize, BuiltinFunction<C>>(fn_addr);

        state.vm.invoke_function(callback);
        state.vm.due_insn_count = 0;
        ctx.cu_remaining = state.vm.previous_instruction_meter as i64;
        refresh_tlb_epoch(
            ctx,
            state.vm.memory(),
            &mut state.tlb_mapping_ptr,
            &mut state.tlb_version,
        );

        match &state.vm.program_result {
            ProgramResult::Ok(val) => {
                ctx.regs[0] = *val;
                0
            }
            ProgramResult::Err(_) => {
                ctx.exit_code = SbpfExitCode::SyscallError as u32;
                1
            }
        }
    } else if ctx.cb_kind == CB_KIND_RESOLVE_ADDR as u32 {
        ctx.slow_mem_calls = ctx.slow_mem_calls.saturating_add(1);
        let packed = ctx.syscall_or_op;
        let width = packed & 0xFF;
        let is_store = ((packed >> 8) & 1) != 0;
        let access = if is_store {
            AccessType::Store
        } else {
            AccessType::Load
        };
        let vm_addr = ctx.slow_mem_addr;
        if let StableResult::Ok(hb) = state.vm.memory().map(access, vm_addr, width) {
            refill_tlb_for_addr(ctx, state.vm.memory(), vm_addr);
            ctx.slow_mem_val = hb.ptr().cast::<u8>() as u64;
            return 0;
        }
        // Genuine AccessViolation or COW AccessViolationHandler: hand `ret_hot_off` back to
        // `run_with_text` to resolve exact `(fault_pc, tail)` and execute `CB_KIND_SLOW_MEM`.
        ctx.exit_code = SbpfExitCode::ResolveMemFault as u32;
        1
    } else if ctx.cb_kind == CB_KIND_SLOW_MEM as u32 {
        ctx.slow_mem_calls = ctx.slow_mem_calls.saturating_add(1);
        let packed = ctx.syscall_or_op;
        let width = packed & 0xFF;
        let is_store = ((packed >> 8) & 1) != 0;
        let dst_reg = ((packed >> 16) & 0xF) as usize;
        let vm_addr = ctx.slow_mem_addr;
        let store_val = ctx.slow_mem_val;
        let tail = ctx.slow_mem_tail as i64;
        let fault_pc = ctx.next_pc;

        if !is_store {
            let first = match width {
                1 => state.vm.memory().load_first_attempt::<u8>(vm_addr),
                2 => state.vm.memory().load_first_attempt::<u16>(vm_addr),
                4 => state.vm.memory().load_first_attempt::<u32>(vm_addr),
                8 => state.vm.memory().load_first_attempt::<u64>(vm_addr),
                _ => None,
            };
            if let Some(val) = first {
                ctx.slow_mem_val = val;
                refill_tlb_for_addr(ctx, state.vm.memory(), vm_addr);
                ctx.cu_remaining -= tail;
                return 0;
            }
            let due =
                (state.vm.previous_instruction_meter as i64 - ctx.cu_remaining).max(0) as u64;
            state.vm.due_insn_count = due;
            let enc = state.vm.encrypted_host_address();
            match width {
                1 => state.vm.memory().load_second_attempt::<u8, C>(vm_addr, enc),
                2 => state.vm.memory().load_second_attempt::<u16, C>(vm_addr, enc),
                4 => state.vm.memory().load_second_attempt::<u32, C>(vm_addr, enc),
                8 => state.vm.memory().load_second_attempt::<u64, C>(vm_addr, enc),
                _ => unreachable!(),
            }
            state.vm.due_insn_count = 0;
            ctx.cu_remaining = state.vm.previous_instruction_meter as i64;
            refresh_tlb_epoch(
                ctx,
                state.vm.memory(),
                &mut state.tlb_mapping_ptr,
                &mut state.tlb_version,
            );
            refill_tlb_for_addr(ctx, state.vm.memory(), vm_addr);
            if let ProgramResult::Ok(val) = &state.vm.program_result {
                let v = *val;
                ctx.slow_mem_val = v;
                if ctx.cu_remaining < tail {
                    // AccessViolationHandler consumed enough CUs that the remaining tail of
                    // this basic block may OOC: commit loaded register and finish in 1-insn mode.
                    if dst_reg < 11 {
                        ctx.regs[dst_reg] = v;
                    }
                    ctx.next_pc = fault_pc + 1;
                    ctx.exit_code = SbpfExitCode::ExactStepOoc as u32;
                    return 1;
                }
                ctx.cu_remaining -= tail;
                0
            } else {
                ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                1
            }
        } else {
            let first = match width {
                1 => state
                    .vm
                    .memory()
                    .store_first_attempt::<u8>(store_val as u8, vm_addr),
                2 => state
                    .vm
                    .memory()
                    .store_first_attempt::<u16>(store_val as u16, vm_addr),
                4 => state
                    .vm
                    .memory()
                    .store_first_attempt::<u32>(store_val as u32, vm_addr),
                8 => state
                    .vm
                    .memory()
                    .store_first_attempt::<u64>(store_val, vm_addr),
                _ => false,
            };
            if first {
                refill_tlb_for_addr(ctx, state.vm.memory(), vm_addr);
                ctx.cu_remaining -= tail;
                return 0;
            }
            let due =
                (state.vm.previous_instruction_meter as i64 - ctx.cu_remaining).max(0) as u64;
            state.vm.due_insn_count = due;
            let enc = state.vm.encrypted_host_address();
            match width {
                1 => state
                    .vm
                    .memory()
                    .store_second_attempt::<u8, C>(store_val as u8, vm_addr, enc),
                2 => state
                    .vm
                    .memory()
                    .store_second_attempt::<u16, C>(store_val as u16, vm_addr, enc),
                4 => state
                    .vm
                    .memory()
                    .store_second_attempt::<u32, C>(store_val as u32, vm_addr, enc),
                8 => state
                    .vm
                    .memory()
                    .store_second_attempt::<u64, C>(store_val, vm_addr, enc),
                _ => unreachable!(),
            }
            state.vm.due_insn_count = 0;
            ctx.cu_remaining = state.vm.previous_instruction_meter as i64;
            refresh_tlb_epoch(
                ctx,
                state.vm.memory(),
                &mut state.tlb_mapping_ptr,
                &mut state.tlb_version,
            );
            refill_tlb_for_addr(ctx, state.vm.memory(), vm_addr);
            if let ProgramResult::Ok(_) = &state.vm.program_result {
                if ctx.cu_remaining < tail {
                    ctx.next_pc = fault_pc + 1;
                    ctx.exit_code = SbpfExitCode::ExactStepOoc as u32;
                    return 1;
                }
                ctx.cu_remaining -= tail;
                0
            } else {
                ctx.exit_code = SbpfExitCode::AccessViolation as u32;
                1
            }
        }
    } else {
        ctx.exit_code = SbpfExitCode::UnsupportedInstruction as u32;
        1
    }
}

impl LeanJitProgram {
    /// Compile an `Executable<C>` into x86-64 machine code using `lean-svm-jit`.
    ///
    /// When `lazy == false`, compiles all basic blocks eagerly in one O(N) pass.
    /// When `lazy == true`, compiles basic blocks lazily on first execution.
    pub fn compile<C: ContextObject>(
        executable: &Executable<C>,
        lazy: bool,
    ) -> Result<Self, EbpfError> {
        let ver = map_version(executable.get_sbpf_version())?;
        let (text_vaddr, text_bytes) = executable.get_text_bytes();
        let config = executable.get_config();
        let cfg = SbpfCompileConfig {
            version: ver,
            text_vaddr,
            max_call_depth: config.max_call_depth,
            stack_frame_size: config.stack_frame_size,
        };
        let loader_reg = executable.get_loader().get_function_registry();
        let func_reg = executable.get_function_registry();
        let inner = SbpfCompiledProgram::compile_borrowed_with_resolved_syscalls(
            cfg,
            text_bytes,
            executable.get_entrypoint_instruction_offset(),
            lazy,
            &|hash| {
                loader_reg
                    .lookup_by_key(hash)
                    .map(|(_, (cb, _))| cb as usize as u64)
            },
            &|hash| func_reg.lookup_by_key(hash).map(|(_, pc)| pc),
        )
        .map_err(|e| match e {
            SbpfCompileError::UnsupportedInstruction => EbpfError::UnsupportedInstruction,
            SbpfCompileError::AllocationFailed(_) => EbpfError::JitNotCompiled,
        })?;
        Ok(Self { inner })
    }

    /// Length of emitted x86-64 machine code in bytes.
    pub fn machine_code_length(&self) -> usize {
        self.inner.machine_code_length()
    }

    /// Raw emitted x86-64 machine code slice (empty when compiled lazily until blocks execute).
    pub fn machine_code_bytes(&self) -> &[u8] {
        self.inner.machine_code_bytes()
    }

    /// Approximate memory retained by this compiled program in bytes.
    pub fn mem_size(&self) -> usize {
        self.inner.mem_size()
    }

    /// Number of monotonic lazy batches (`mprotect` seals) compiled so far (0 for eager).
    pub fn lazy_batch_count(&self) -> usize {
        self.inner.lazy_batch_count()
    }

    /// Execute the compiled x86-64 program against `vm`, updating `vm.registers`,
    /// `vm.call_depth`, `vm.due_insn_count`, and `vm.program_result`.
    pub(crate) fn invoke<C: ContextObject>(
        &self,
        executable: &Executable<C>,
        vm: &mut EbpfVm<C>,
        registers: [u64; 12],
    ) {
        let mut regs11 = [0u64; 11];
        regs11.copy_from_slice(&registers[0..11]);
        let mut ctx = SbpfJitContext::new_for_invoke(
            vm.previous_instruction_meter as i64,
            vm.call_depth as u32,
            &regs11,
        );
        let mem = vm.memory();
        sync_tlb_into_zeroed(&mut ctx, mem);
        let tlb_mapping_ptr = mem as *const MemoryMapping as usize;
        let tlb_version = mem.version();
        let stack_ent = ctx.fixed_regions[2];
        let cfg = executable.get_config();
        let ver = executable.get_sbpf_version();
        if !ver.manual_stack_frame_bump()
            && stack_ent.vaddr == crate::ebpf::MM_STACK_START
            && stack_ent.write_len >= cfg.stack_size() as u64
            && ctx.regs[10] == crate::ebpf::MM_STACK_START + cfg.stack_frame_size as u64
            && ctx.call_depth == 0
        {
            ctx.stack_bias = stack_ent
                .host_ptr
                .wrapping_sub(crate::ebpf::MM_STACK_START);
        }

        let (_, text_bytes) = executable.get_text_bytes();
        let loader_reg = executable.get_loader().get_function_registry();
        let func_reg = executable.get_function_registry();
        let start_pc = registers[11] as usize;
        let mut state = TrampolineState {
            vm,
            tlb_mapping_ptr,
            tlb_version,
        };
        ctx.user_data = (&raw mut state).cast::<c_void>();

        let exit = unsafe {
            self.inner.run_with_text_resolved_syscalls(
                &mut ctx,
                start_pc,
                text_bytes,
                &|hash| {
                    loader_reg
                        .lookup_by_key(hash)
                        .map(|(_, (cb, _))| cb as usize as u64)
                },
                &|hash| func_reg.lookup_by_key(hash).map(|(_, pc)| pc),
                host_trampoline::<C>,
            )
        };

        // Drop `state` borrow cleanly so we can write back directly to `vm`.
        let _ = state;

        LAST_SLOW_MEM_CALLS.with(|c| c.set(ctx.slow_mem_calls));
        vm.registers[0..11].copy_from_slice(&ctx.regs);
        vm.registers[11] = ctx.next_pc;
        vm.call_depth = u64::from(ctx.call_depth);
        vm.due_insn_count = (vm.previous_instruction_meter as i64 - ctx.cu_remaining).max(0) as u64;

        match exit {
            Ok(SbpfExitCode::Ok) => {
                vm.program_result = ProgramResult::Ok(ctx.regs[0]);
            }
            Ok(SbpfExitCode::OutOfCompute) => {
                vm.program_result = ProgramResult::Err(EbpfError::ExceededMaxInstructions);
            }
            Ok(SbpfExitCode::DivideByZero) => {
                vm.program_result = ProgramResult::Err(EbpfError::DivideByZero);
            }
            Ok(SbpfExitCode::DivideOverflow) => {
                vm.program_result = ProgramResult::Err(EbpfError::DivideOverflow);
            }
            Ok(SbpfExitCode::CallDepthExceeded) => {
                vm.program_result = ProgramResult::Err(EbpfError::CallDepthExceeded);
            }
            Ok(SbpfExitCode::CallOutsideTextSegment) => {
                vm.program_result = ProgramResult::Err(EbpfError::CallOutsideTextSegment);
            }
            Ok(SbpfExitCode::ExecutionOverrun) => {
                vm.program_result = ProgramResult::Err(EbpfError::ExecutionOverrun);
            }
            Ok(SbpfExitCode::UnsupportedInstruction) => {
                vm.program_result = ProgramResult::Err(EbpfError::UnsupportedInstruction);
            }
            Ok(SbpfExitCode::InvalidInstruction) => {
                vm.program_result = ProgramResult::Err(EbpfError::InvalidInstruction);
            }
            Ok(SbpfExitCode::AccessViolation) | Ok(SbpfExitCode::SyscallError) => {
                // `vm.program_result` was already populated with the exact `EbpfError`
                // by `load_second_attempt`/`store_second_attempt` or `invoke_function`.
            }
            Ok(SbpfExitCode::ExactStepOoc)
            | Ok(SbpfExitCode::ExactStepOocRip)
            | Ok(SbpfExitCode::ResolveMemFault)
            | Ok(SbpfExitCode::TrapDivZeroRip)
            | Ok(SbpfExitCode::TrapDivOverflowRip)
            | Ok(SbpfExitCode::Continue) => {
                unreachable!("dispatch loop should never return internal exit codes");
            }
            Err(_) => {
                vm.program_result = ProgramResult::Err(EbpfError::UnsupportedInstruction);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ebpf, memory_region::MemoryRegion, vm::Config};

    #[test]
    fn test_epoch_version_and_incremental_patch_no_stale_host_ptr() {
        let cfg = Config::default();
        let ro = vec![0xAAu8; 4096];
        let mut stack = vec![0xBBu8; cfg.stack_size()];
        let mut acc_old = vec![0x11u8; 131_072]; // 128 KiB input region (>= 64 KiB -> L1)
        let mut acc_new = vec![0x22u8; 262_144]; // 256 KiB grown replacement at a DIFFERENT host_ptr!

        let regions = vec![
            MemoryRegion::new(&raw const ro[..], ebpf::MM_RODATA_START),
            MemoryRegion::new(&raw mut stack[..], ebpf::MM_STACK_START),
            MemoryRegion::new(&raw mut acc_old[..], ebpf::MM_INPUT_START),
        ];
        let mut mapping = unsafe { MemoryMapping::new(regions, &cfg, SBPFVersion::V3) }.unwrap();
        let ver0 = mapping.version();

        // Distinct mapping gets a strictly distinct instance_id (even at same stack addr).
        let regions2 = vec![MemoryRegion::new(&raw const ro[..], ebpf::MM_RODATA_START)];
        let mapping2 = unsafe { MemoryMapping::new(regions2, &cfg, SBPFVersion::V3) }.unwrap();
        assert_ne!(mapping.version().0, mapping2.version().0);

        let mut ctx = SbpfJitContext::new_for_invoke(100_000, 0, &[0u64; 11]);
        sync_tlb_into_zeroed(&mut ctx, &mapping);
        // Simulate a refilled secondary bucket for the same 128 KiB input region!
        let alt_bucket = (tlb_bucket(ebpf::MM_INPUT_START) + 7) & (TLB_SIZE - 1);
        ctx.tlb[alt_bucket] = ctx.tlb[tlb_bucket(ebpf::MM_INPUT_START)];
        assert_eq!(ctx.tlb[alt_bucket].host_ptr, acc_old.as_mut_ptr() as u64);

        let mut prev_ptr = &mapping as *const MemoryMapping as usize;
        let mut prev_ver = ver0;

        // 1. No-op syscall: epoch unchanged -> O(1) skip.
        refresh_tlb_epoch(&mut ctx, &mapping, &mut prev_ptr, &mut prev_ver);
        assert_eq!(prev_ver, ver0);
        assert_eq!(ctx.tlb[alt_bucket].host_ptr, acc_old.as_mut_ptr() as u64);

        // 2. Single-region COW/resize replace_region -> incremental patch updates BOTH buckets!
        unsafe {
            mapping
                .replace_region(2, MemoryRegion::new(&raw mut acc_new[..], ebpf::MM_INPUT_START))
                .unwrap();
        }
        assert_eq!(mapping.version(), (ver0.0, ver0.1 + 1));
        assert_eq!(mapping.last_replaced_region(), Some(2));
        refresh_tlb_epoch(&mut ctx, &mapping, &mut prev_ptr, &mut prev_ver);
        assert_eq!(prev_ver, mapping.version());
        assert_eq!(
            ctx.tlb[tlb_bucket(ebpf::MM_INPUT_START)].host_ptr,
            acc_new.as_mut_ptr() as u64
        );
        assert_eq!(
            ctx.tlb[tlb_bucket(ebpf::MM_INPUT_START)].write_len,
            262_144
        );
        assert_eq!(
            ctx.tlb[alt_bucket].host_ptr,
            acc_new.as_mut_ptr() as u64,
            "secondary refilled bucket must never retain stale host_ptr!"
        );

        // 3. Bulk mutation (`get_regions_mut` + `initialize`) clears `last_replaced_region` and triggers full `sync_tlb`.
        let _ = mapping.get_regions_mut();
        assert_eq!(mapping.last_replaced_region(), None);
        mapping.initialize().unwrap();
        assert_eq!(mapping.last_replaced_region(), None);
        refresh_tlb_epoch(&mut ctx, &mapping, &mut prev_ptr, &mut prev_ver);
        assert_eq!(prev_ver, mapping.version());
        assert_eq!(
            ctx.tlb[tlb_bucket(ebpf::MM_INPUT_START)].host_ptr,
            acc_new.as_mut_ptr() as u64
        );
        // After full sync_tlb, the synthetic alt_bucket was cleared.
        assert_eq!(ctx.tlb[alt_bucket].read_len, 0);
        let _ = (ro.as_ptr(), stack.as_ptr());
    }
}

