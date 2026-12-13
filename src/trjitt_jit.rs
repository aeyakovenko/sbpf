//! trjitt JIT backend for `solana-sbpf` (`SBPF_JIT_BACKEND=trjitt`).
//!
//! trjitt is an sBPF JIT written in Lean 4 whose
//! optimizer and native emitters (AArch64, x86-64) are proved against a Lean model of sBPF.
//! This backend loads it at runtime from the shared library named by the `TRJITT_LIB`
//! environment variable (`libleansvm_jit.{dylib,so}`, built by trjitt's `lake build
//! libleansvm_jit`) through its host-embedding C ABI (`include/trjitt_host.h`):
//!
//! - `trjitt_host_compile(code, len, entry_pc, sbpf_ver, &prog)`: verify + optimize + emit;
//! - `trjitt_host_exec(prog, ctx)`: run against a `TrjittNativeCtx` until the code returns;
//! - `trjitt_host_free(prog)`.
//!
//! There is no silent fallback: selecting this backend without a loadable `TRJITT_LIB` panics.
//!
//! # What the native context can express
//!
//! The emitted code addresses exactly four flat regions (rodata, stack at `MM_STACK_START`,
//! heap at `MM_HEAP_START`, input at `MM_INPUT_START`), rodata read-only and stack/heap/input
//! each writable or read-only, a fixed call depth of 64 frames of 4096 bytes, and it reports an exit
//! code, the registers, the remaining compute units and the pc of the halting instruction. It
//! does not report the faulting address of an access violation, or whether exit code 2 was a
//! division by zero or a signed division overflow. Consequences, applied here without guessing:
//!
//! - A [`MemoryMapping`] that does not fit the four flat regions (more regions, a region not at
//!   its slot base, an access-violation handler payload) is not
//!   executed: the result is [`EbpfError::InvalidMemoryRegion`] with the offending index.
//! - The final pc (`registers[11]`) is the native `halt_pc`; it is [`UNKNOWN_PC`] when the
//!   library did not write it or the halt lies in the callx re-basing prefix.
//! - Exit code 3 becomes [`EbpfError::AccessViolation`] with address and length 0 and the
//!   region name `"unknown"`; exit code 2 becomes [`EbpfError::DivideByZero`].

#![allow(clippy::arithmetic_side_effects)]

use std::convert::{TryFrom, TryInto};
use std::ffi::{c_void, CString};
use std::sync::OnceLock;

use crate::{
    ebpf,
    elf::Executable,
    error::{EbpfError, ProgramResult},
    memory_region::{AccessType, MemoryMapping},
    program::{BuiltinFunction, SBPFVersion},
    vm::{ContextObject, EbpfVm},
};

/// Value written to `registers[11]` when a trjitt execution has no halting pc to report.
pub const UNKNOWN_PC: u64 = u64::MAX;

const EXIT_OK: u32 = 0;
const EXIT_OOC: u32 = 1;
const EXIT_DIV: u32 = 2;
const EXIT_ACCESS_VIOLATION: u32 = 3;
const EXIT_CALL_DEPTH: u32 = 4;
const EXIT_INVALID_CALL: u32 = 5;
const EXIT_OVERRUN: u32 = 6;
const EXIT_SYSCALL_ABORT: u32 = 7;

/// The call depth and frame size trjitt's emitted code is built for.
const TRJITT_MAX_CALL_DEPTH: usize = 64;
const TRJITT_STACK_FRAME_SIZE: usize = 4096;

/// `struct TrjittNativeCtx` from `include/trjitt_host.h` (`0xF8` bytes).
#[repr(C)]
struct TrjittNativeCtx {
    regs: [u64; 11],
    cu: i64,
    exit_code: u32,
    syscall_id: u32,
    rodata_ptr: *mut u8,
    rodata_len: u64,
    stack_ptr: *mut u8,
    stack_len: u64,
    heap_ptr: *mut u8,
    heap_len: u64,
    input_ptr: *mut u8,
    input_len: u64,
    rodata_vaddr: u64,
    syscall_trampoline: Option<unsafe extern "C" fn(*mut TrjittNativeCtx) -> i64>,
    user_data: *mut c_void,
    /// Written by the native code on every halt: the pc of the instruction that halted.
    halt_pc: u64,
    /// Store views: the region pointer, and the region length when it is writable, 0 when it is
    /// read-only.
    stack_wptr: *mut u8,
    stack_wlen: u64,
    heap_wptr: *mut u8,
    heap_wlen: u64,
    input_wptr: *mut u8,
    input_wlen: u64,
}

const _: () = assert!(std::mem::size_of::<TrjittNativeCtx>() == 0xF8);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, rodata_ptr) == 0x68);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, rodata_vaddr) == 0xA8);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, syscall_trampoline) == 0xB0);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, user_data) == 0xB8);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, halt_pc) == 0xC0);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, stack_wptr) == 0xC8);
const _: () = assert!(std::mem::offset_of!(TrjittNativeCtx, input_wlen) == 0xF0);

#[repr(C)]
struct TrjittHostProgram {
    _opaque: [u8; 0],
}

type CompileFn = unsafe extern "C" fn(*const u8, u64, u64, u32, *mut *mut TrjittHostProgram) -> i64;
type CodeLenFn = unsafe extern "C" fn(*const TrjittHostProgram) -> u64;
type ExecFn = unsafe extern "C" fn(*const TrjittHostProgram, *mut TrjittNativeCtx) -> i64;
type FreeFn = unsafe extern "C" fn(*mut TrjittHostProgram);
type CtxSizeFn = unsafe extern "C" fn() -> u64;

struct TrjittLib {
    compile: CompileFn,
    code_len: CodeLenFn,
    exec: ExecFn,
    free: FreeFn,
}

static LIB: OnceLock<TrjittLib> = OnceLock::new();

/// `true` when `SBPF_JIT_BACKEND=trjitt`.
pub fn selected_by_env() -> bool {
    static SELECTED: OnceLock<bool> = OnceLock::new();
    *SELECTED.get_or_init(|| {
        std::env::var("SBPF_JIT_BACKEND")
            .map(|v| v.trim().eq_ignore_ascii_case("trjitt"))
            .unwrap_or(false)
    })
}

unsafe fn sym<T: Copy>(handle: *mut c_void, name: &str, path: &str) -> T {
    let cname = CString::new(name).unwrap();
    let p = libc::dlsym(handle, cname.as_ptr());
    if p.is_null() {
        panic!(
            "trjitt backend: symbol `{}` not found in TRJITT_LIB={}",
            name, path
        );
    }
    std::mem::transmute_copy::<*mut c_void, T>(&p)
}

fn lib() -> &'static TrjittLib {
    LIB.get_or_init(|| {
        let path = std::env::var("TRJITT_LIB").unwrap_or_else(|_| {
            panic!(
                "SBPF_JIT_BACKEND=trjitt requires TRJITT_LIB to name trjitt's \
                 libleansvm_jit shared library"
            )
        });
        let cpath = CString::new(path.clone()).unwrap();
        // SAFETY: loading a shared library; its initializers are the Lean runtime's.
        let handle = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let err = unsafe { std::ffi::CStr::from_ptr(libc::dlerror()) };
            panic!(
                "trjitt backend: dlopen(TRJITT_LIB={}) failed: {:?}",
                path, err
            );
        }
        unsafe {
            let ctx_size: CtxSizeFn = sym(handle, "trjitt_host_ctx_size", &path);
            let size = ctx_size();
            if size != std::mem::size_of::<TrjittNativeCtx>() as u64 {
                panic!(
                    "trjitt backend: TrjittNativeCtx is {} bytes in {}, expected {}",
                    size,
                    path,
                    std::mem::size_of::<TrjittNativeCtx>()
                );
            }
            TrjittLib {
                compile: sym(handle, "trjitt_host_compile", &path),
                code_len: sym(handle, "trjitt_host_code_len", &path),
                exec: sym(handle, "trjitt_host_exec", &path),
                free: sym(handle, "trjitt_host_free", &path),
            }
        }
    })
}

/// trjitt's version numbering: 0..3. SBPFv4 differs from v3 only in requiring aligned
/// memory mapping, which is a property of the [`MemoryMapping`], not of the instruction set.
fn map_version(ver: SBPFVersion) -> Option<u32> {
    match ver {
        SBPFVersion::V0 => Some(0),
        SBPFVersion::V1 => Some(1),
        SBPFVersion::V2 => Some(2),
        SBPFVersion::V3 | SBPFVersion::V4 => Some(3),
        SBPFVersion::Reserved => None,
    }
}

/// A program compiled by trjitt to host machine code.
pub struct TrjittJitProgram {
    prog: *mut TrjittHostProgram,
    code_len: usize,
    /// Slots prepended by [`rebase_for_callx`]: trjitt's pcs are the executable's plus this.
    pc_shift: u64,
}

// SAFETY: the compiled program is immutable after compilation and `trjitt_host_exec` only
// reads it; all per-execution state lives in the caller's `TrjittNativeCtx`.
unsafe impl Send for TrjittJitProgram {}
unsafe impl Sync for TrjittJitProgram {}

impl Drop for TrjittJitProgram {
    fn drop(&mut self) {
        // SAFETY: `prog` came from `trjitt_host_compile` and is released exactly once.
        unsafe { (lib().free)(self.prog) }
    }
}

impl std::fmt::Debug for TrjittJitProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrjittJitProgram")
            .field("code_len", &self.code_len)
            .finish()
    }
}

/// Rewrite SBPFv0..v2 `call imm` instructions into trjitt's encoding.
///
/// In v0..v2 the interpreter resolves `call imm` at run time: a key registered in the loader
/// is a syscall, otherwise a key registered in the executable's function registry is an
/// internal call to that pc, otherwise the instruction is unsupported. trjitt decodes
/// `src = 0` as a syscall by hash and `src = 1` as a pc-relative internal call, so every
/// function-registry key that is not also a syscall becomes `src = 1, imm = target - pc - 1`.
/// Syscalls and unresolved keys stay `src = 0` (trjitt then calls the syscall trampoline,
/// which reports unresolved keys as [`EbpfError::UnsupportedInstruction`]).
fn translate_text<C: ContextObject>(executable: &Executable<C>, text: &[u8]) -> Vec<u8> {
    let mut out = text.to_vec();
    let ver = executable.get_sbpf_version();
    if ver.static_syscalls() {
        return out;
    }
    let loader = executable.get_loader().get_function_registry();
    let functions = executable.get_function_registry();
    let slots = text.len() / ebpf::INSN_SIZE;
    let mut pc = 0usize;
    while pc < slots {
        let off = pc * ebpf::INSN_SIZE;
        let opc = out[off];
        if opc == ebpf::CALL_IMM {
            let key = u32::from_le_bytes(out[off + 4..off + 8].try_into().unwrap());
            if loader.lookup_by_key(key).is_some() {
                out[off + 1] &= 0x0f;
            } else if let Some((_, target)) = functions.lookup_by_key(key) {
                let rel = target as i64 - pc as i64 - 1;
                if let Ok(rel) = i32::try_from(rel) {
                    out[off + 1] = (out[off + 1] & 0x0f) | 0x10;
                    out[off + 4..off + 8].copy_from_slice(&rel.to_le_bytes());
                }
            } else {
                out[off + 1] &= 0x0f;
            }
        }
        pc += if opc == ebpf::LD_DW_IMM && !ver.disable_lddw() {
            2
        } else {
            1
        };
    }
    out
}

/// Re-base `text` so trjitt's `callx` arithmetic lands on the right instruction.
///
/// trjitt resolves `callx` as pc `(vaddr - MM_BYTECODE_START) / 8`, i.e. it assumes `.text`
/// starts exactly at `MM_BYTECODE_START`; the interpreter uses `(vaddr - text_vaddr) / 8`.
/// ELF programs place `.text` after the headers (`text_vaddr = MM_BYTECODE_START + 0x120` is
/// typical), so for programs that contain `callx` the text handed to trjitt is prefixed with
/// `k = (text_vaddr - MM_BYTECODE_START) / 8` slots that make every `callx` into
/// `[MM_BYTECODE_START, text_vaddr)` end in `CallOutsideTextSegment`, as in the interpreter:
/// slot 0 `mov64 r0, 0`, slot 1 `callx r0` (rejected: target below `MM_BYTECODE_START`),
/// slots 2.. `ja` back to slot 0.
///
/// Residual difference, only on that always-failing path: trjitt charges the one to three
/// padding instructions it executes before failing, the interpreter charges none.
/// Programs without `callx` are passed unchanged. A program with `callx` whose text offset is
/// not a multiple of 8, is a single slot, or exceeds the reach of `ja` cannot be re-based and
/// is not compiled.
fn rebase_for_callx<C: ContextObject>(
    executable: &Executable<C>,
    text_vaddr: u64,
    text: Vec<u8>,
) -> Result<(Vec<u8>, usize), EbpfError> {
    let ver = executable.get_sbpf_version();
    let slots = text.len() / ebpf::INSN_SIZE;
    let mut has_callx = false;
    let mut pc = 0usize;
    while pc < slots {
        let opc = text[pc * ebpf::INSN_SIZE];
        has_callx |= opc == ebpf::CALL_REG;
        pc += if opc == ebpf::LD_DW_IMM && !ver.disable_lddw() {
            2
        } else {
            1
        };
    }
    let offset = text_vaddr.wrapping_sub(ebpf::MM_BYTECODE_START);
    if !has_callx || offset == 0 {
        return Ok((text, 0));
    }
    if text_vaddr < ebpf::MM_BYTECODE_START
        || offset % ebpf::INSN_SIZE as u64 != 0
        || offset == ebpf::INSN_SIZE as u64
        || offset / ebpf::INSN_SIZE as u64 > i16::MAX as u64
    {
        eprintln!(
            "trjitt backend: cannot re-base callx for .text at {:#x}",
            text_vaddr
        );
        return Err(EbpfError::JitNotCompiled);
    }
    let k = (offset / ebpf::INSN_SIZE as u64) as usize;
    let mut out = Vec::with_capacity(k * ebpf::INSN_SIZE + text.len());
    out.extend_from_slice(&[ebpf::MOV64_IMM, 0, 0, 0, 0, 0, 0, 0]);
    // `callx r0` in every version's encoding: dst, src and imm all name r0.
    out.extend_from_slice(&[ebpf::CALL_REG, 0, 0, 0, 0, 0, 0, 0]);
    for j in 2..k {
        let off = -((j + 1) as i16);
        let off = off.to_le_bytes();
        out.extend_from_slice(&[ebpf::JA, 0, off[0], off[1], 0, 0, 0, 0]);
    }
    out.extend_from_slice(&text);
    Ok((out, k))
}

/// Fill the four flat region slots of `ctx` from `mapping`; `Err(index)` names the first region
/// the native context cannot express.
fn fill_regions(
    ctx: &mut TrjittNativeCtx,
    mapping: &MemoryMapping,
    lower_rodata: bool,
) -> Result<(), usize> {
    ctx.rodata_ptr = std::ptr::null_mut();
    ctx.rodata_len = 0;
    ctx.stack_ptr = std::ptr::null_mut();
    ctx.stack_len = 0;
    ctx.heap_ptr = std::ptr::null_mut();
    ctx.heap_len = 0;
    ctx.input_ptr = std::ptr::null_mut();
    ctx.input_len = 0;
    ctx.stack_wptr = std::ptr::null_mut();
    ctx.stack_wlen = 0;
    ctx.heap_wptr = std::ptr::null_mut();
    ctx.heap_wlen = 0;
    ctx.input_wptr = std::ptr::null_mut();
    ctx.input_wlen = 0;
    ctx.rodata_vaddr = if lower_rodata {
        ebpf::MM_RODATA_START
    } else {
        ebpf::MM_BYTECODE_START
    };
    let mut seen = [false; 5];
    for (i, r) in mapping.get_regions().iter().enumerate() {
        if r.is_empty() {
            continue;
        }
        if r.access_violation_handler_payload.is_some() {
            return Err(i);
        }
        let start = r.vm_addr_range().start;
        let slot = (start >> ebpf::VIRTUAL_ADDRESS_BITS) as usize;
        let hb = r.host_buffer();
        let ptr = hb.ptr().cast::<u8>() as *mut u8;
        let len = r.len() as u64;
        let writable = hb.is_mutable();
        let ro_slot = if lower_rodata { 0 } else { 1 };
        if slot >= seen.len() || seen[slot] {
            return Err(i);
        }
        seen[slot] = true;
        if slot == ro_slot {
            if writable || (lower_rodata && start != ebpf::MM_RODATA_START) {
                return Err(i);
            }
            ctx.rodata_ptr = ptr;
            ctx.rodata_len = len;
            ctx.rodata_vaddr = start;
            continue;
        }
        let (base, p, l, wp, wl) = match slot {
            2 => (
                ebpf::MM_STACK_START,
                &mut ctx.stack_ptr,
                &mut ctx.stack_len,
                &mut ctx.stack_wptr,
                &mut ctx.stack_wlen,
            ),
            3 => (
                ebpf::MM_HEAP_START,
                &mut ctx.heap_ptr,
                &mut ctx.heap_len,
                &mut ctx.heap_wptr,
                &mut ctx.heap_wlen,
            ),
            4 => (
                ebpf::MM_INPUT_START,
                &mut ctx.input_ptr,
                &mut ctx.input_len,
                &mut ctx.input_wptr,
                &mut ctx.input_wlen,
            ),
            _ => return Err(i),
        };
        // One region per 4 GiB slot, starting at the slot base (trjitt's region model).
        if start != base || len > 1u64 << ebpf::VIRTUAL_ADDRESS_BITS {
            return Err(i);
        }
        *p = ptr;
        *l = len;
        *wp = ptr;
        *wl = if writable { len } else { 0 };
    }
    Ok(())
}

struct TrampolineState<'a, 'b, C: ContextObject> {
    vm: &'a mut EbpfVm<'b, C>,
    lower_rodata: bool,
    /// Error the trampoline decided (unresolved syscall, inexpressible remapping).
    pending: Option<EbpfError>,
}

unsafe extern "C" fn syscall_trampoline<C: ContextObject>(ctx_ptr: *mut TrjittNativeCtx) -> i64 {
    let ctx = &mut *ctx_ptr;
    let state = &mut *ctx.user_data.cast::<TrampolineState<'_, '_, C>>();
    let vm = &mut *state.vm;
    let Some((_, (function, _))) = vm
        .loader
        .get_function_registry()
        .lookup_by_key(ctx.syscall_id)
    else {
        state.pending = Some(EbpfError::UnsupportedInstruction);
        ctx.exit_code = EXIT_SYSCALL_ABORT;
        return EXIT_SYSCALL_ABORT as i64;
    };
    let function: BuiltinFunction<C> = function;
    vm.due_insn_count = (vm.previous_instruction_meter as i64 - ctx.cu).max(0) as u64;
    vm.registers[0..11].copy_from_slice(&ctx.regs);
    vm.invoke_function(function);
    vm.due_insn_count = 0;
    ctx.cu = vm.previous_instruction_meter as i64;
    if let Err(index) = fill_regions(ctx, vm.memory(), state.lower_rodata) {
        state.pending = Some(EbpfError::InvalidMemoryRegion(index));
        ctx.exit_code = EXIT_SYSCALL_ABORT;
        return EXIT_SYSCALL_ABORT as i64;
    }
    match &vm.program_result {
        ProgramResult::Ok(value) => {
            ctx.regs[0] = *value;
            0
        }
        ProgramResult::Err(_) => {
            ctx.exit_code = EXIT_SYSCALL_ABORT;
            EXIT_SYSCALL_ABORT as i64
        }
    }
}

impl TrjittJitProgram {
    /// Compile `executable` with trjitt (verify, optimize, emit host machine code).
    pub fn compile<C: ContextObject>(executable: &Executable<C>) -> Result<Self, EbpfError> {
        let lib = lib();
        let ver =
            map_version(executable.get_sbpf_version()).ok_or(EbpfError::UnsupportedInstruction)?;
        let config = executable.get_config();
        if config.max_call_depth != TRJITT_MAX_CALL_DEPTH
            || config.stack_frame_size != TRJITT_STACK_FRAME_SIZE
        {
            eprintln!(
                "trjitt backend: unsupported config max_call_depth={} stack_frame_size={} \
                 (trjitt code is built for {} x {})",
                config.max_call_depth,
                config.stack_frame_size,
                TRJITT_MAX_CALL_DEPTH,
                TRJITT_STACK_FRAME_SIZE
            );
            return Err(EbpfError::JitNotCompiled);
        }
        let (text_vaddr, text) = executable.get_text_bytes();
        let text = translate_text(executable, text);
        let (text, pad_slots) = rebase_for_callx(executable, text_vaddr, text)?;
        let entry_pc = (executable.get_entrypoint_instruction_offset() + pad_slots) as u64;
        let mut prog: *mut TrjittHostProgram = std::ptr::null_mut();
        // SAFETY: `text` outlives the call; `prog` is an out-parameter.
        let status =
            unsafe { (lib.compile)(text.as_ptr(), text.len() as u64, entry_pc, ver, &mut prog) };
        if status != 0 || prog.is_null() {
            eprintln!("trjitt backend: trjitt_host_compile returned {}", status);
            return Err(match status {
                -7..=-2 => EbpfError::UnsupportedInstruction,
                _ => EbpfError::JitNotCompiled,
            });
        }
        let code_len = unsafe { (lib.code_len)(prog) } as usize;
        Ok(Self {
            prog,
            code_len,
            pc_shift: pad_slots as u64,
        })
    }

    /// Length of the emitted host machine code in bytes.
    pub fn machine_code_length(&self) -> usize {
        self.code_len
    }

    /// The emitted machine code is owned by the trjitt library; it is not exposed.
    pub fn machine_code_bytes(&self) -> &[u8] {
        &[]
    }

    /// Bytes of host machine code retained by this program.
    pub fn mem_size(&self) -> usize {
        self.code_len
    }

    /// Execute against `vm`, writing back `vm.registers`, `vm.due_insn_count` and
    /// `vm.program_result`.
    pub(crate) fn invoke<C: ContextObject>(
        &self,
        executable: &Executable<C>,
        vm: &mut EbpfVm<C>,
        registers: [u64; 12],
    ) {
        let lower_rodata = executable.get_sbpf_version().enable_lower_rodata_vaddr();
        let mut ctx = TrjittNativeCtx {
            regs: [0; 11],
            cu: vm.previous_instruction_meter as i64,
            exit_code: 0,
            syscall_id: 0,
            rodata_ptr: std::ptr::null_mut(),
            rodata_len: 0,
            stack_ptr: std::ptr::null_mut(),
            stack_len: 0,
            heap_ptr: std::ptr::null_mut(),
            heap_len: 0,
            input_ptr: std::ptr::null_mut(),
            input_len: 0,
            rodata_vaddr: 0,
            syscall_trampoline: Some(syscall_trampoline::<C>),
            user_data: std::ptr::null_mut(),
            halt_pc: UNKNOWN_PC,
            stack_wptr: std::ptr::null_mut(),
            stack_wlen: 0,
            heap_wptr: std::ptr::null_mut(),
            heap_wlen: 0,
            input_wptr: std::ptr::null_mut(),
            input_wlen: 0,
        };
        ctx.regs.copy_from_slice(&registers[0..11]);
        if let Err(index) = fill_regions(&mut ctx, vm.memory(), lower_rodata) {
            vm.registers[11] = UNKNOWN_PC;
            vm.due_insn_count = 0;
            vm.program_result = ProgramResult::Err(EbpfError::InvalidMemoryRegion(index));
            return;
        }
        let mut state = TrampolineState {
            vm,
            lower_rodata,
            pending: None,
        };
        ctx.user_data = (&raw mut state).cast::<c_void>();
        // SAFETY: `ctx` points at live host buffers of the mapping for the whole call; the
        // trampoline only runs while `state` is alive.
        let rc = unsafe { (lib().exec)(self.prog, &mut ctx) };
        let TrampolineState { vm, pending, .. } = state;
        if rc == -10 {
            panic!("trjitt backend: a guest region or the context lies outside the 47-bit range");
        }

        vm.registers[0..11].copy_from_slice(&ctx.regs);
        // A halt inside the callx re-basing prefix has no pc in the executable.
        vm.registers[11] = match ctx.halt_pc.checked_sub(self.pc_shift) {
            Some(pc) if ctx.halt_pc != UNKNOWN_PC => pc,
            _ => UNKNOWN_PC,
        };
        vm.due_insn_count = (vm.previous_instruction_meter as i64 - ctx.cu).max(0) as u64;
        vm.program_result = match ctx.exit_code {
            EXIT_OK => ProgramResult::Ok(ctx.regs[0]),
            EXIT_OOC => ProgramResult::Err(EbpfError::ExceededMaxInstructions),
            EXIT_DIV => ProgramResult::Err(EbpfError::DivideByZero),
            EXIT_ACCESS_VIOLATION => {
                // The interpreter reaches an access violation through the mapping's second
                // attempt, which settles the due instructions into the context object.
                let due = vm.due_insn_count;
                vm.context().consume(due);
                vm.previous_instruction_meter = vm.context().get_remaining();
                vm.due_insn_count = 0;
                ProgramResult::Err(EbpfError::AccessViolation(
                    AccessType::Load,
                    0,
                    0,
                    "unknown",
                ))
            }
            EXIT_CALL_DEPTH => ProgramResult::Err(EbpfError::CallDepthExceeded),
            EXIT_INVALID_CALL => ProgramResult::Err(EbpfError::CallOutsideTextSegment),
            EXIT_OVERRUN => ProgramResult::Err(EbpfError::ExecutionOverrun),
            EXIT_SYSCALL_ABORT => match pending {
                Some(err) => ProgramResult::Err(err),
                // The builtin already stored its exact `EbpfError::SyscallError`.
                None => std::mem::replace(&mut vm.program_result, ProgramResult::Ok(0)),
            },
            other => panic!("trjitt backend: unknown native exit code {}", other),
        };
    }
}
