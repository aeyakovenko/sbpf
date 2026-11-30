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
    memory_region::{AccessType, MemoryMapping},
    program::SBPFVersion,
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JitBackend {
    /// Formally verified `lean-svm-jit` eager x86-64 JIT.
    Lean,
    /// Formally verified `lean-svm-jit` on-the-fly lazy basic-block x86-64 JIT.
    LeanLazy,
    /// Stock `solana-sbpf` (`src/jit.rs`) x86-64 JIT.
    Agave,
}

static ACTIVE_BACKEND: OnceLock<JitBackend> = OnceLock::new();

/// Returns the active JIT backend selected by `SBPF_JIT_BACKEND` (default: [`JitBackend::Lean`]).
#[inline]
pub fn active_backend() -> JitBackend {
    *ACTIVE_BACKEND.get_or_init(|| match std::env::var("SBPF_JIT_BACKEND") {
        Ok(val) => match val.trim().to_ascii_lowercase().as_str() {
            "lazy" | "lean-lazy" | "lean_lazy" | "otf" | "on-the-fly" => JitBackend::LeanLazy,
            "agave" | "legacy" | "stock" | "sbpf" => JitBackend::Agave,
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

/// Pre-populate the direct 4 GiB bit-shift non-account slot table (`ctx.fixed_regions[0..4]`
/// for rodata/stack/heap — skipping BOTH the TLB hash AND `MemoryMapping` entirely via
/// `vm_addr >> 32`!) AND both levels of the inline account software TLB (`ctx.tlb` for large
/// accounts >= 64 KiB, `ctx.small_tlb` for tightly packed small accounts < 64 KiB at arbitrary
/// unaligned offsets).
#[inline]
fn sync_tlb(ctx: &mut SbpfJitContext, mapping: &MemoryMapping) {
    ctx.fixed_regions = [TlbEntry::default(); 4];
    ctx.tlb = [TlbEntry::default(); TLB_SIZE];
    ctx.small_tlb = [TlbEntry::default(); TLB_SIZE];

    // Pass 1: count non-empty regions intersecting each 4 GiB non-account slot (`0..4`).
    // A slot `s < 4` is eligible for direct `vm_addr >> 32` dispatch iff strictly ONE non-empty
    // non-COW region resides wholly within `[s << 32, (s + 1) << 32)` (so V0 stack frame gaps
    // with 64 sub-regions or custom multi-region test slots stay empty and fall through cleanly!).
    let mut slot_counts = [0u32; 4];
    for r in mapping.get_regions() {
        if r.is_empty() {
            continue;
        }
        let start = r.vm_addr_range().start;
        let end_incl = r.vm_addr_range().end.saturating_sub(1);
        let s0 = (start >> 32) as usize;
        let s1 = (end_incl >> 32) as usize;
        if s0 < 4 {
            slot_counts[s0] = slot_counts[s0].saturating_add(1);
        }
        if s1 < 4 && s1 != s0 {
            slot_counts[s1] = slot_counts[s1].saturating_add(1);
        }
    }

    // Pass 2: populate `fixed_regions[0..4]` for single-region non-account slots, and populate
    // `ctx.tlb` / `ctx.small_tlb` for account regions (and multi-region fallback slots).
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
        if s0 < 4 && s0 == s1 && slot_counts[s0] == 1 && r.access_violation_handler_payload.is_none()
        {
            ctx.fixed_regions[s0] = entry;
            continue;
        }
        if len >= 65_536 || start < crate::ebpf::MM_INPUT_START {
            let idx = tlb_bucket(start);
            if len >= ctx.tlb[idx].read_len {
                ctx.tlb[idx] = entry;
            }
        } else {
            // Fill every 128-byte bucket covered by this small account (typically 1..3 buckets)
            // so even unaligned accesses anywhere in a 165-byte account hit L2 inline!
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

#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct RegionSnap {
    vaddr: u64,
    len: u64,
    host_ptr: u64,
    flags: u8, // bit 0: is_mutable, bit 1: has_cow_handler
}

#[inline(always)]
fn snap_region(r: &crate::memory_region::MemoryRegion) -> RegionSnap {
    let hb = r.host_buffer();
    RegionSnap {
        vaddr: r.vm_addr_range().start,
        len: r.len() as u64,
        host_ptr: hb.ptr().cast::<u8>() as u64,
        flags: u8::from(hb.is_mutable())
            | (u8::from(r.access_violation_handler_payload.is_some()) << 1),
    }
}

/// Exact zero-collision `MemoryMapping` region snapshot (proves `tlb_exact_snapshot_no_stale_after_syscall`):
/// stores up to 64 regions inline on the stack (0 heap allocations on standard txs) and compares
/// every region's `(vaddr, len, host_ptr, is_mutable, has_cow_handler)` exactly on syscall return.
enum TlbSnapshot {
    Inline { buf: [RegionSnap; 64], len: usize },
    Heap(Vec<RegionSnap>),
}

impl TlbSnapshot {
    #[inline]
    fn capture(mapping: &MemoryMapping) -> Self {
        let regions = mapping.get_regions();
        if regions.len() <= 64 {
            let mut buf = [RegionSnap::default(); 64];
            for (slot, r) in buf.iter_mut().zip(regions.iter()) {
                *slot = snap_region(r);
            }
            Self::Inline {
                buf,
                len: regions.len(),
            }
        } else {
            let mut v = Vec::with_capacity(regions.len());
            for r in regions {
                v.push(snap_region(r));
            }
            Self::Heap(v)
        }
    }

    #[inline]
    fn matches(&self, mapping: &MemoryMapping) -> bool {
        let regions = mapping.get_regions();
        let slice = match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        };
        if slice.len() != regions.len() {
            return false;
        }
        for (prev, r) in slice.iter().zip(regions.iter()) {
            if *prev != snap_region(r) {
                return false;
            }
        }
        true
    }
}

struct TrampolineState<'a, 'b, C: ContextObject> {
    vm: &'a mut EbpfVm<'b, C>,
    executable: &'a Executable<C>,
    tlb_snapshot: TlbSnapshot,
}

unsafe extern "C" fn host_trampoline<C: ContextObject>(ctx_ptr: u64) -> u32 {
    let ctx = &mut *(ctx_ptr as *mut SbpfJitContext);
    let state = &mut *ctx.user_data.cast::<TrampolineState<'_, '_, C>>();

    if ctx.cb_kind == CB_KIND_SYSCALL as u32 {
        let hash = ctx.syscall_or_op as u32;
        let due = (state.vm.previous_instruction_meter as i64 - ctx.cu_remaining).max(0) as u64;
        state.vm.due_insn_count = due;
        state.vm.registers[0..6].copy_from_slice(&ctx.regs[0..6]);

        let Some((_, (callback, _))) = state
            .executable
            .get_loader()
            .get_function_registry()
            .lookup_by_key(hash)
        else {
            ctx.exit_code = SbpfExitCode::UnsupportedInstruction as u32;
            return 1;
        };

        state.vm.invoke_function(callback);
        state.vm.due_insn_count = 0;
        ctx.cu_remaining = state.vm.previous_instruction_meter as i64;
        if !state.tlb_snapshot.matches(state.vm.memory()) {
            sync_tlb(ctx, state.vm.memory());
            state.tlb_snapshot = TlbSnapshot::capture(state.vm.memory());
        }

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
            sync_tlb(ctx, state.vm.memory());
            state.tlb_snapshot = TlbSnapshot::capture(state.vm.memory());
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
            sync_tlb(ctx, state.vm.memory());
            state.tlb_snapshot = TlbSnapshot::capture(state.vm.memory());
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
        let inner = SbpfCompiledProgram::compile_borrowed_with_mode(
            cfg,
            text_bytes,
            executable.get_entrypoint_instruction_offset(),
            lazy,
            &|hash| loader_reg.lookup_by_key(hash).is_some(),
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
        let mut ctx = SbpfJitContext {
            cu_remaining: vm.previous_instruction_meter as i64,
            call_depth: vm.call_depth as u32,
            ..SbpfJitContext::default()
        };
        ctx.regs.copy_from_slice(&registers[0..11]);
        sync_tlb(&mut ctx, vm.memory());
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
        let tlb_snapshot = TlbSnapshot::capture(vm.memory());
        let mut state = TrampolineState {
            vm,
            executable,
            tlb_snapshot,
        };
        ctx.user_data = (&raw mut state).cast::<c_void>();

        let exit = unsafe {
            self.inner.run_with_text(
                &mut ctx,
                start_pc,
                text_bytes,
                &|hash| loader_reg.lookup_by_key(hash).is_some(),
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

