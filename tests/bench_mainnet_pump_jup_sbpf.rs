//! Apples-to-apples real Solana mainnet Pump.fun & Jupiter v6 transaction replay benchmark
//! directly on `solana-sbpf 0.28` across:
//!   - Agave (`executable.jit_compile_agave()`)
//!   - Lean-Eager (`executable.jit_compile_lean()`)
//!   - Lean-Lazy (`executable.jit_compile_lean_lazy()`)
//!
//! Paired with `scripts/bench_parrot_pump_jup.rs` (exact same harness + fixtures + syscalls
//! on `anza-xyz/sbpf` `parrot/perf` for `executable.parrot_compile()` vs `executable.jit_compile()`),
//! running on the exact same `x86_64` CI runner for true head-to-head cold & warm numbers!

#![allow(clippy::arithmetic_side_effects)]
#![allow(clippy::too_many_arguments)]

use std::{
    collections::{HashMap, HashSet},
    convert::TryInto,
    path::Path,
    ptr::NonNull,
    sync::Arc,
    time::{Duration, Instant},
};

use lean_svm_jit::{
    builtins::{
        execute_builtin, is_builtin_program, BPF_LOADER_UPGRADEABLE_ID, COMPUTE_BUDGET_PROGRAM_ID,
        SYSTEM_PROGRAM_ID, SYSVAR_CLOCK_ID, SYSVAR_RENT_ID,
    },
    crypto::Sha256,
    jit::{JitContext, JitRegion},
    memory::{
        deserialize_parameters, serialize_parameters_into, InvokeAccount, RuntimeAccount,
        MM_HEAP_START, MM_INPUT_START, MM_STACK_START,
    },
    syscalls::{syscall_trampoline, ClockData, RentData, SyscallState, SYSCALL_HASHES},
};

use solana_sbpf::{
    aligned_memory::AlignedMemory,
    declare_builtin_function,
    ebpf,
    elf::Executable,
    error::ProgramResult,
    memory_region::{MemoryMapping, MemoryRegion},
    program::{BuiltinProgram, SBPFVersion},
    verifier::RequisiteVerifier,
    vm::{CallFrame, Config, ContextObject, EbpfVm, ExecutionMode},
};

const DEFAULT_COMPUTE_BUDGET: u64 = 200_000;
const MAX_COMPUTE_BUDGET: u64 = 1_400_000;
const DEFAULT_HEAP_SIZE: usize = 32 * 1024;

// ============================================================================
// ContextObject & Syscall Adapter bridging `solana-sbpf 0.28` -> `lean_svm_jit::syscalls`
// ============================================================================

struct SvmSbpfCtx {
    remaining: u64,
    memory_mapping: MemoryMapping,
    jit_ctx: *mut JitContext,
}

impl ContextObject for SvmSbpfCtx {
    fn consume(&mut self, amount: u64) {
        self.remaining = self.remaining.saturating_sub(amount);
    }
    fn get_remaining(&self) -> u64 {
        self.remaining
    }
    fn active_mapping_ptr(&mut self) -> NonNull<MemoryMapping> {
        NonNull::from(&mut self.memory_mapping)
    }
}

#[derive(Debug)]
struct SyscallHaltError(&'static str);
impl std::fmt::Display for SyscallHaltError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for SyscallHaltError {}

#[inline(always)]
fn dispatch_lean_syscall(
    vm_ctx: &mut SvmSbpfCtx,
    hash: u32,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
) -> Result<u64, Box<dyn std::error::Error>> {
    unsafe {
        let ctx = &mut *vm_ctx.jit_ctx;
        ctx.cu_remaining = vm_ctx.remaining as i64;
        ctx.syscall_hash = hash as u64;
        ctx.regs[1] = a1;
        ctx.regs[2] = a2;
        ctx.regs[3] = a3;
        ctx.regs[4] = a4;
        ctx.regs[5] = a5;
        let halt = syscall_trampoline(ctx as *mut JitContext as u64);
        if ctx.cu_remaining < 0 {
            vm_ctx.remaining = 0;
            return Err(Box::new(SyscallHaltError("OutOfCompute")));
        }
        vm_ctx.remaining = ctx.cu_remaining as u64;
        if halt != 0 {
            return Err(Box::new(SyscallHaltError("SyscallAbort")));
        }
        Ok(ctx.regs[0])
    }
}

macro_rules! def_svm_syscall {
    ($struct_name:ident, $hash_expr:expr) => {
        declare_builtin_function!(
            $struct_name,
            fn rust(
                vm_ctx: &mut SvmSbpfCtx,
                a1: u64,
                a2: u64,
                a3: u64,
                a4: u64,
                a5: u64,
            ) -> Result<u64, Box<dyn std::error::Error>> {
                dispatch_lean_syscall(vm_ctx, $hash_expr, a1, a2, a3, a4, a5)
            }
        );
    };
}

def_svm_syscall!(ScAbort, SYSCALL_HASHES.abort);
def_svm_syscall!(ScPanic, SYSCALL_HASHES.sol_panic);
def_svm_syscall!(ScLog, SYSCALL_HASHES.sol_log);
def_svm_syscall!(ScLog64, SYSCALL_HASHES.sol_log_64);
def_svm_syscall!(ScLogCu, SYSCALL_HASHES.sol_log_cu);
def_svm_syscall!(ScLogPubkey, SYSCALL_HASHES.sol_log_pubkey);
def_svm_syscall!(ScLogData, SYSCALL_HASHES.sol_log_data);
def_svm_syscall!(ScMemcpy, SYSCALL_HASHES.sol_memcpy);
def_svm_syscall!(ScMemmove, SYSCALL_HASHES.sol_memmove);
def_svm_syscall!(ScMemset, SYSCALL_HASHES.sol_memset);
def_svm_syscall!(ScMemcmp, SYSCALL_HASHES.sol_memcmp);
def_svm_syscall!(ScSha256, SYSCALL_HASHES.sol_sha256);
def_svm_syscall!(ScKeccak256, SYSCALL_HASHES.sol_keccak256);
def_svm_syscall!(ScGetClock, SYSCALL_HASHES.sol_get_clock);
def_svm_syscall!(ScGetRent, SYSCALL_HASHES.sol_get_rent);
def_svm_syscall!(ScGetEpochSchedule, SYSCALL_HASHES.sol_get_epoch_schedule);
def_svm_syscall!(ScGetEpochRewards, SYSCALL_HASHES.sol_get_epoch_rewards);
def_svm_syscall!(ScGetLastRestartSlot, SYSCALL_HASHES.sol_get_last_restart_slot);
def_svm_syscall!(ScGetSysvar, SYSCALL_HASHES.sol_get_sysvar);
def_svm_syscall!(ScGetProcessedSiblingIx, SYSCALL_HASHES.sol_get_processed_sibling_ix);
def_svm_syscall!(ScCreatePda, SYSCALL_HASHES.sol_create_pda);
def_svm_syscall!(ScTryFindPda, SYSCALL_HASHES.sol_try_find_pda);
def_svm_syscall!(ScSetReturnData, SYSCALL_HASHES.sol_set_return_data);
def_svm_syscall!(ScGetReturnData, SYSCALL_HASHES.sol_get_return_data);
def_svm_syscall!(ScGetStackHeight, SYSCALL_HASHES.sol_get_stack_height);
def_svm_syscall!(ScRemainingCu, SYSCALL_HASHES.sol_remaining_cu);
def_svm_syscall!(ScAllocFree, SYSCALL_HASHES.sol_alloc_free);
def_svm_syscall!(ScInvokeSignedC, SYSCALL_HASHES.sol_invoke_signed_c);
def_svm_syscall!(ScInvokeSignedRust, SYSCALL_HASHES.sol_invoke_signed_rust);

declare_builtin_function!(
    ScUnsupportedStub,
    fn rust(
        _vm_ctx: &mut SvmSbpfCtx,
        _a1: u64,
        _a2: u64,
        _a3: u64,
        _a4: u64,
        _a5: u64,
    ) -> Result<u64, Box<dyn std::error::Error>> {
        Err(Box::new(SyscallHaltError("UnsupportedSyscall")))
    }
);

fn build_loader() -> Arc<BuiltinProgram<SvmSbpfCtx>> {
    let config = Config {
        noop_instruction_rate: 0,
        enabled_sbpf_versions: SBPFVersion::V0..=SBPFVersion::V3,
        ..Config::default()
    };
    let mut loader = BuiltinProgram::<SvmSbpfCtx>::new_loader(config);
    loader.register_definition::<ScAbort>("abort").unwrap();
    loader.register_definition::<ScPanic>("sol_panic_").unwrap();
    loader.register_definition::<ScLog>("sol_log_").unwrap();
    loader.register_definition::<ScLog64>("sol_log_64_").unwrap();
    loader.register_definition::<ScLogCu>("sol_log_compute_units_").unwrap();
    loader.register_definition::<ScLogPubkey>("sol_log_pubkey").unwrap();
    loader.register_definition::<ScLogData>("sol_log_data").unwrap();
    loader.register_definition::<ScMemcpy>("sol_memcpy_").unwrap();
    loader.register_definition::<ScMemmove>("sol_memmove_").unwrap();
    loader.register_definition::<ScMemset>("sol_memset_").unwrap();
    loader.register_definition::<ScMemcmp>("sol_memcmp_").unwrap();
    loader.register_definition::<ScSha256>("sol_sha256").unwrap();
    loader.register_definition::<ScKeccak256>("sol_keccak256").unwrap();
    loader.register_definition::<ScGetClock>("sol_get_clock_sysvar").unwrap();
    loader.register_definition::<ScGetRent>("sol_get_rent_sysvar").unwrap();
    loader.register_definition::<ScGetEpochSchedule>("sol_get_epoch_schedule_sysvar").unwrap();
    loader.register_definition::<ScGetEpochRewards>("sol_get_epoch_rewards_sysvar").unwrap();
    loader.register_definition::<ScGetLastRestartSlot>("sol_get_last_restart_slot").unwrap();
    loader.register_definition::<ScGetSysvar>("sol_get_sysvar").unwrap();
    loader
        .register_definition::<ScGetProcessedSiblingIx>("sol_get_processed_sibling_instruction")
        .unwrap();
    loader
        .register_definition::<ScCreatePda>("sol_create_program_address")
        .unwrap();
    loader
        .register_definition::<ScTryFindPda>("sol_try_find_program_address")
        .unwrap();
    loader
        .register_definition::<ScSetReturnData>("sol_set_return_data")
        .unwrap();
    loader
        .register_definition::<ScGetReturnData>("sol_get_return_data")
        .unwrap();
    loader
        .register_definition::<ScGetStackHeight>("sol_get_stack_height")
        .unwrap();
    loader
        .register_definition::<ScRemainingCu>("sol_remaining_compute_units")
        .unwrap();
    loader
        .register_definition::<ScAllocFree>("sol_alloc_free_")
        .unwrap();
    loader
        .register_definition::<ScInvokeSignedC>("sol_invoke_signed_c")
        .unwrap();
    loader
        .register_definition::<ScInvokeSignedRust>("sol_invoke_signed_rust")
        .unwrap();

    for name in [
        "sol_secp256k1_recover",
        "sol_blake3",
        "sol_poseidon",
        "sol_get_fees_sysvar",
        "sol_curve_validate_point",
        "sol_curve_group_op",
        "sol_curve_multiscalar_mul",
        "sol_alt_bn128_group_op",
        "sol_alt_bn128_compression",
        "sol_big_mod_exp",
    ] {
        let _ = loader.register_definition::<ScUnsupportedStub>(name);
    }
    Arc::new(loader)
}

// ============================================================================
// Binary mainnet fixture loader (`pump.bin`, `jup6.bin`)
// ============================================================================

struct IxMeta {
    pubkey: [u8; 32],
    is_signer: bool,
    is_writable: bool,
}

struct FixtureIx {
    program_id: [u8; 32],
    accounts: Vec<IxMeta>,
    data: Vec<u8>,
}

struct MainnetFixture {
    slot: u64,
    block_time: i64,
    mainnet_cu: u64,
    payer: [u8; 32],
    programs: Vec<([u8; 32], Vec<u8>)>,
    accounts: Vec<([u8; 32], RuntimeAccount)>,
    instructions: Vec<FixtureIx>,
    all_non_prog_keys: Vec<[u8; 32]>,
}

fn read_u8(buf: &[u8], off: &mut usize) -> u8 {
    let v = buf[*off];
    *off += 1;
    v
}
fn read_u32(buf: &[u8], off: &mut usize) -> u32 {
    let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
    *off += 4;
    v
}
fn read_u64(buf: &[u8], off: &mut usize) -> u64 {
    let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    v
}
fn read_i64(buf: &[u8], off: &mut usize) -> i64 {
    let v = i64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    v
}
fn read_pk(buf: &[u8], off: &mut usize) -> [u8; 32] {
    let mut b = [0u8; 32];
    b.copy_from_slice(&buf[*off..*off + 32]);
    *off += 32;
    b
}
fn read_bytes(buf: &[u8], off: &mut usize) -> Vec<u8> {
    let len = read_u32(buf, off) as usize;
    let out = buf[*off..*off + len].to_vec();
    *off += len;
    out
}

fn load_fixture(path: &Path) -> MainnetFixture {
    let buf = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {}", path.display(), e));
    let mut off = 0usize;
    let slot = read_u64(&buf, &mut off);
    let block_time = read_i64(&buf, &mut off);
    let mainnet_cu = read_u64(&buf, &mut off);
    let payer = read_pk(&buf, &mut off);

    let n_progs = read_u32(&buf, &mut off) as usize;
    let mut programs = Vec::with_capacity(n_progs);
    let mut prog_set = HashSet::new();
    prog_set.insert([0u8; 32]);
    for _ in 0..n_progs {
        let pk = read_pk(&buf, &mut off);
        let elf = read_bytes(&buf, &mut off);
        prog_set.insert(pk);
        programs.push((pk, elf));
    }

    let n_accts = read_u32(&buf, &mut off) as usize;
    let mut accounts = Vec::with_capacity(n_accts);
    for _ in 0..n_accts {
        let pk = read_pk(&buf, &mut off);
        let lamports = read_u64(&buf, &mut off);
        let owner = read_pk(&buf, &mut off);
        let executable = read_u8(&buf, &mut off) != 0;
        let data = read_bytes(&buf, &mut off);
        accounts.push((
            pk,
            RuntimeAccount {
                lamports,
                data,
                owner,
                executable,
                rent_epoch: 0,
            },
        ));
    }

    let n_ixs = read_u32(&buf, &mut off) as usize;
    let mut instructions = Vec::with_capacity(n_ixs);
    let mut seen_keys = HashSet::new();
    let mut all_non_prog_keys = Vec::new();
    for (pk, _) in &accounts {
        if seen_keys.insert(*pk) {
            all_non_prog_keys.push(*pk);
        }
    }
    for _ in 0..n_ixs {
        let program_id = read_pk(&buf, &mut off);
        let n_metas = read_u32(&buf, &mut off) as usize;
        let mut metas = Vec::with_capacity(n_metas);
        for _ in 0..n_metas {
            let pubkey = read_pk(&buf, &mut off);
            let is_signer = read_u8(&buf, &mut off) != 0;
            let is_writable = read_u8(&buf, &mut off) != 0;
            if !prog_set.contains(&pubkey) && seen_keys.insert(pubkey) {
                all_non_prog_keys.push(pubkey);
            }
            metas.push(IxMeta {
                pubkey,
                is_signer,
                is_writable,
            });
        }
        let data = read_bytes(&buf, &mut off);
        instructions.push(FixtureIx {
            program_id,
            accounts: metas,
            data,
        });
    }
    all_non_prog_keys.sort_unstable();

    MainnetFixture {
        slot,
        block_time,
        mainnet_cu,
        payer,
        programs,
        accounts,
        instructions,
        all_non_prog_keys,
    }
}

// ============================================================================
// Pure `solana-sbpf 0.28` Transaction Replay Engine
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum Backend {
    Interpreted,
    #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
    Agave,
    LeanEager,
    LeanLazy,
    #[cfg(feature = "trjitt-jit")]
    Trjitt,
}

impl Backend {
    fn name(self) -> &'static str {
        match self {
            Backend::Interpreted => "Interpreter",
            #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
            Backend::Agave => "Agave",
            Backend::LeanEager => "Lean-Eager",
            Backend::LeanLazy => "Lean-Lazy",
            #[cfg(feature = "trjitt-jit")]
            Backend::Trjitt => "trjitt",
        }
    }
    fn exec_mode(self) -> ExecutionMode {
        match self {
            Backend::Interpreted => ExecutionMode::Interpreted,
            _ => ExecutionMode::Jit,
        }
    }
}

struct SbpfTxRunner {
    loader: Arc<BuiltinProgram<SvmSbpfCtx>>,
    programs: HashMap<[u8; 32], Arc<Executable<SvmSbpfCtx>>>,
    accounts: HashMap<[u8; 32], RuntimeAccount>,
    clock: ClockData,
    rent: RentData,
    backend: Backend,
    heap_size: usize,
    stack_pool: Vec<AlignedMemory<{ ebpf::HOST_ALIGN }>>,
    heap_pool: Vec<AlignedMemory<{ ebpf::HOST_ALIGN }>>,
    input_pool: Vec<Vec<u8>>,
}

impl SbpfTxRunner {
    fn new(fix: &MainnetFixture, backend: Backend) -> (Self, Duration, Duration) {
        let loader = build_loader();
        let clock = ClockData {
            slot: fix.slot,
            unix_timestamp: fix.block_time,
            ..ClockData::default()
        };
        let rent = RentData::default();

        let t_load0 = Instant::now();
        let mut parsed = Vec::with_capacity(fix.programs.len());
        for (pk, elf) in &fix.programs {
            let exe = Executable::<SvmSbpfCtx>::from_elf(elf, loader.clone())
                .unwrap_or_else(|e| panic!("from_elf failed: {:?}", e));
            exe.verify::<RequisiteVerifier>()
                .unwrap_or_else(|e| panic!("verify failed: {:?}", e));
            parsed.push((*pk, exe));
        }
        let load_verify_dur = t_load0.elapsed();

        let t_comp0 = Instant::now();
        for (_, exe) in &parsed {
            match backend {
                Backend::Interpreted => {}
                #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
                Backend::Agave => exe.jit_compile_agave().expect("agave jit_compile"),
                Backend::LeanEager => exe.jit_compile_lean().expect("lean jit_compile"),
                Backend::LeanLazy => exe.jit_compile_lean_lazy().expect("lean lazy jit_compile"),
                #[cfg(feature = "trjitt-jit")]
                Backend::Trjitt => exe.jit_compile_trjitt().expect("trjitt jit_compile"),
            }
        }
        let compile_dur = t_comp0.elapsed();

        let mut programs = HashMap::with_capacity(parsed.len());
        let mut accounts = HashMap::new();
        for (pk, exe) in parsed {
            programs.insert(pk, Arc::new(exe));
            let mut prog_acc_data = [0u8; 36];
            prog_acc_data[0..4].copy_from_slice(&2u32.to_le_bytes());
            let pd_hash = Sha256::hash_slices(&[b"programdata", &pk]);
            prog_acc_data[4..36].copy_from_slice(&pd_hash);
            accounts.insert(
                pk,
                RuntimeAccount {
                    lamports: rent.minimum_balance(36).max(1),
                    data: prog_acc_data.to_vec(),
                    owner: BPF_LOADER_UPGRADEABLE_ID,
                    executable: true,
                    rent_epoch: 0,
                },
            );
        }

        let mut runner = Self {
            loader,
            programs,
            accounts,
            clock,
            rent,
            backend,
            heap_size: DEFAULT_HEAP_SIZE,
            stack_pool: Vec::new(),
            heap_pool: Vec::new(),
            input_pool: Vec::new(),
        };
        runner.sync_sysvars();
        runner.restore_accounts(fix);
        (runner, load_verify_dur, compile_dur)
    }

    fn sync_sysvars(&mut self) {
        self.accounts.insert(
            SYSTEM_PROGRAM_ID,
            RuntimeAccount {
                lamports: 1,
                data: b"system_program".to_vec(),
                owner: [0xFFu8; 32],
                executable: true,
                rent_epoch: 0,
            },
        );
        self.accounts.insert(
            SYSVAR_CLOCK_ID,
            RuntimeAccount {
                lamports: 1,
                data: self.clock.to_bytes().to_vec(),
                owner: [0u8; 32],
                executable: false,
                rent_epoch: 0,
            },
        );
        self.accounts.insert(
            SYSVAR_RENT_ID,
            RuntimeAccount {
                lamports: 1,
                data: self.rent.to_bytes().to_vec(),
                owner: [0u8; 32],
                executable: false,
                rent_epoch: 0,
            },
        );
    }

    fn restore_accounts(&mut self, fix: &MainnetFixture) {
        let mut present = HashSet::with_capacity(fix.accounts.len());
        for (pk, acc) in &fix.accounts {
            present.insert(*pk);
            self.accounts.insert(*pk, acc.clone());
        }
        for pk in &fix.all_non_prog_keys {
            if !present.contains(pk) {
                self.accounts.remove(pk);
            }
        }
    }

    fn total_code_bytes(&self) -> usize {
        self.programs
            .values()
            .map(|e| e.get_compiled_program().map_or(0, |p| p.machine_code_length()))
            .sum()
    }

    fn total_lazy_batches(&self) -> usize {
        self.programs
            .values()
            .map(|e| e.get_compiled_program().map_or(0, |p| p.lazy_batch_count()))
            .sum()
    }

    fn post_state_digest(&self, fix: &MainnetFixture) -> [u8; 32] {
        let mut raw = Vec::with_capacity(4096);
        for pk in &fix.all_non_prog_keys {
            if let Some(acc) = self.accounts.get(pk) {
                if acc.lamports == 0 || acc.executable {
                    continue;
                }
                raw.extend_from_slice(pk);
                if *pk != fix.payer {
                    raw.extend_from_slice(&acc.lamports.to_le_bytes());
                }
                raw.extend_from_slice(&acc.owner);
                raw.extend_from_slice(&(acc.data.len() as u64).to_le_bytes());
                raw.extend_from_slice(&acc.data);
            }
        }
        Sha256::hash_slices(&[&raw])
    }

    fn execute_tx(&mut self, fix: &MainnetFixture) -> u64 {
        let mut cu_limit = DEFAULT_COMPUTE_BUDGET;
        let mut heap = DEFAULT_HEAP_SIZE;
        for ix in &fix.instructions {
            if ix.program_id == COMPUTE_BUDGET_PROGRAM_ID && !ix.data.is_empty() {
                match ix.data[0] {
                    1 if ix.data.len() >= 5 => {
                        let req = u32::from_le_bytes(ix.data[1..5].try_into().unwrap()) as usize;
                        if req >= 32 * 1024 && req <= 256 * 1024 && req % 1024 == 0 {
                            heap = req;
                        }
                    }
                    2 if ix.data.len() >= 5 => {
                        let req = u32::from_le_bytes(ix.data[1..5].try_into().unwrap()) as u64;
                        cu_limit = req.min(MAX_COMPUTE_BUDGET);
                    }
                    _ => {}
                }
            }
        }
        self.heap_size = heap;

        let mut cu_remaining = cu_limit as i64;
        let mut logs = Vec::new();
        let mut return_data = ([0u8; 32], Vec::new());

        for ix in &fix.instructions {
            let mut invoke_accs = Vec::with_capacity(ix.accounts.len());
            for m in &ix.accounts {
                let acc = self.accounts.get(&m.pubkey).cloned().unwrap_or_default();
                invoke_accs.push(InvokeAccount {
                    key: m.pubkey,
                    is_signer: m.is_signer,
                    is_writable: m.is_writable,
                    account: acc,
                });
            }
            self.invoke_instruction(
                &ix.program_id,
                &ix.data,
                &mut invoke_accs,
                &mut cu_remaining,
                &mut logs,
                &mut return_data,
                1,
            )
            .unwrap_or_else(|e| panic!("[{}] tx failed: {}", self.backend.name(), e));

            for ia in &invoke_accs {
                if ia.is_writable {
                    if ia.account.lamports == 0 && ia.account.data.is_empty() {
                        self.accounts.remove(&ia.key);
                    } else {
                        self.accounts.insert(ia.key, ia.account.clone());
                    }
                }
            }
        }

        (cu_limit as i64 - cu_remaining).max(0) as u64
    }

    fn invoke_instruction(
        &mut self,
        program_id: &[u8; 32],
        ix_data: &[u8],
        accounts: &mut [InvokeAccount],
        cu_remaining: &mut i64,
        logs: &mut Vec<String>,
        return_data: &mut ([u8; 32], Vec<u8>),
        stack_height: usize,
    ) -> Result<(), String> {
        return_data.1.clear();
        if !self.programs.contains_key(program_id) && is_builtin_program(program_id) {
            let cost = execute_builtin(program_id, accounts, ix_data)
                .map_err(|c| format!("builtin err {}", c))?;
            *cu_remaining -= cost as i64;
            if *cu_remaining < 0 {
                return Err("OutOfCompute".to_string());
            }
            return Ok(());
        }

        let exe = self
            .programs
            .get(program_id)
            .cloned()
            .ok_or_else(|| "ProgramNotFound".to_string())?;
        self.run_sbpf_program(
            program_id,
            &exe,
            ix_data,
            accounts,
            cu_remaining,
            logs,
            return_data,
            stack_height,
        )
    }

    fn run_sbpf_program(
        &mut self,
        program_id: &[u8; 32],
        exe: &Executable<SvmSbpfCtx>,
        ix_data: &[u8],
        accounts: &mut [InvokeAccount],
        cu_remaining: &mut i64,
        logs: &mut Vec<String>,
        return_data: &mut ([u8; 32], Vec<u8>),
        stack_height: usize,
    ) -> Result<(), String> {
        let pooled_in = self.input_pool.pop().unwrap_or_default();
        let mut ser = serialize_parameters_into(pooled_in, program_id, accounts, ix_data);

        let stack_bytes = exe.get_config().stack_size();
        let mut stack_buf = match self.stack_pool.pop() {
            Some(mut b) if b.len() == stack_bytes => {
                b.as_slice_mut().fill(0);
                b
            }
            _ => AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(stack_bytes),
        };
        let heap_bytes = self.heap_size;
        let mut heap_buf = match self.heap_pool.pop() {
            Some(mut b) if b.len() == heap_bytes => {
                b.as_slice_mut().fill(0);
                b
            }
            _ => AlignedMemory::<{ ebpf::HOST_ALIGN }>::zero_filled(heap_bytes),
        };

        let ro_region = exe.get_ro_region();
        let mut jit_ctx = JitContext::default();
        jit_ctx.cu_remaining = *cu_remaining;
        jit_ctx.regions = [
            JitRegion {
                vaddr: MM_STACK_START,
                len: stack_buf.len() as u64,
                host_ptr: stack_buf.as_slice_mut().as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: MM_INPUT_START,
                len: ser.buffer.len() as u64,
                host_ptr: ser.buffer.as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: MM_HEAP_START,
                len: heap_buf.len() as u64,
                host_ptr: heap_buf.as_slice_mut().as_mut_ptr() as u64,
                writable: 1,
            },
            JitRegion {
                vaddr: ro_region.vm_addr_range().start,
                len: ro_region.len() as u64,
                host_ptr: ro_region.host_buffer().ptr() as *const u8 as u64,
                writable: 0,
            },
        ];

        let sbpf_version = exe.get_sbpf_version();
        let regions = vec![
            ro_region,
            MemoryRegion::new(stack_buf.as_slice_mut() as *mut [u8], ebpf::MM_STACK_START),
            MemoryRegion::new(heap_buf.as_slice_mut() as *mut [u8], ebpf::MM_HEAP_START),
            MemoryRegion::new(ser.buffer.as_mut_slice() as *mut [u8], ebpf::MM_INPUT_START),
        ];
        let memory_mapping =
            unsafe { MemoryMapping::new(regions, exe.get_config(), sbpf_version).unwrap() };

        let clock = self.clock;
        let rent = self.rent;
        let loader = self.loader.clone();
        let exec_mode_val = self.backend.exec_mode();
        let max_call_depth = exe.get_config().max_call_depth;

        let mut cpi_err: Option<String> = None;
        let mut cpi_closure = |callee_pid: &[u8; 32],
                               callee_data: &[u8],
                               cpi_metas: &[([u8; 32], bool, bool)],
                               pda_signers: &[[u8; 32]],
                               caller_accs: &mut [InvokeAccount],
                               cu_rem: &mut i64,
                               cpi_logs: &mut Vec<String>,
                               cpi_ret: &mut ([u8; 32], Vec<u8>),
                               next_height: usize|
         -> Result<(), u64> {
            let mut callee_accs = Vec::with_capacity(cpi_metas.len());
            let mut back_map: Vec<Option<usize>> = Vec::with_capacity(cpi_metas.len());
            for &(pk, req_signer, req_writable) in cpi_metas {
                if let Some(pos) = caller_accs.iter().position(|a| a.key == pk) {
                    let caller_any_signer = caller_accs.iter().any(|a| a.key == pk && a.is_signer);
                    let caller_any_writable =
                        caller_accs.iter().any(|a| a.key == pk && a.is_writable);
                    let eff_signer = caller_any_signer || pda_signers.contains(&pk);
                    if req_signer && !eff_signer {
                        return Err(8);
                    }
                    if req_writable && !caller_any_writable {
                        return Err(5);
                    }
                    callee_accs.push(InvokeAccount {
                        key: pk,
                        is_signer: req_signer,
                        is_writable: req_writable,
                        account: caller_accs[pos].account.clone(),
                    });
                    back_map.push(Some(pos));
                } else {
                    let acc = self.accounts.get(&pk).cloned().unwrap_or_default();
                    if req_signer || req_writable {
                        return Err(8);
                    }
                    callee_accs.push(InvokeAccount {
                        key: pk,
                        is_signer: false,
                        is_writable: false,
                        account: acc,
                    });
                    back_map.push(None);
                }
            }
            let mut seen_pks: Vec<[u8; 32]> = Vec::with_capacity(callee_accs.len());
            for acc in &callee_accs {
                if !seen_pks.contains(&acc.key) {
                    seen_pks.push(acc.key);
                    let cost = (acc.account.data.len() as i64) / 250;
                    *cu_rem -= cost;
                    if *cu_rem < 0 {
                        return Err(1);
                    }
                }
            }
            match self.invoke_instruction(
                callee_pid,
                callee_data,
                &mut callee_accs,
                cu_rem,
                cpi_logs,
                cpi_ret,
                next_height,
            ) {
                Ok(()) => {
                    for (i, mapped) in back_map.iter().enumerate() {
                        if mapped.is_some() && callee_accs[i].is_writable {
                            let pk = callee_accs[i].key;
                            for ca in caller_accs.iter_mut() {
                                if ca.key == pk {
                                    ca.account = callee_accs[i].account.clone();
                                }
                            }
                        }
                    }
                    Ok(())
                }
                Err(e) => {
                    cpi_err = Some(e);
                    Err(1)
                }
            }
        };

        let mut syscall_state = SyscallState {
            program_id: *program_id,
            stack_height,
            clock,
            rent,
            logs,
            return_data,
            caller_accounts: accounts,
            ser_input: &mut ser,
            cpi_cb: &mut cpi_closure,
            custom_error: None,
            heap_pos: 0,
        };
        jit_ctx.user_data = &mut syscall_state as *mut SyscallState<'_> as *mut std::ffi::c_void;

        let mut vm_ctx = SvmSbpfCtx {
            remaining: (*cu_remaining).max(0) as u64,
            memory_mapping,
            jit_ctx: &mut jit_ctx as *mut JitContext,
        };

        let mut call_frames = if matches!(exec_mode_val, ExecutionMode::Interpreted) {
            vec![CallFrame::default(); max_call_depth]
        } else {
            Vec::new()
        };
        let mut mode = exec_mode_val;
        let (_insns, prog_res) = {
            let mut vm = EbpfVm::new(loader, sbpf_version, &mut vm_ctx, stack_bytes);
            vm.registers[1] = ebpf::MM_INPUT_START;
            vm.execute_program(exe, &mut mode, &mut call_frames)
        };
        *cu_remaining = vm_ctx.remaining as i64;

        drop(vm_ctx);
        drop(syscall_state);
        self.stack_pool.push(stack_buf);
        self.heap_pool.push(heap_buf);

        let res = match prog_res {
            ProgramResult::Ok(0) => {
                deserialize_parameters(program_id, &ser, accounts).map_err(|s| s.to_string())
            }
            ProgramResult::Ok(code) => Err(format!("Custom({})", code)),
            ProgramResult::Err(e) => {
                if let Some(ce) = cpi_err {
                    Err(ce)
                } else {
                    Err(format!("EbpfError({:?})", e))
                }
            }
        };
        self.input_pool.push(ser.buffer);
        res
    }
}

fn bench_backend(
    label: &str,
    fix: &MainnetFixture,
    backend: Backend,
    expected_cu: Option<u64>,
    expected_digest: Option<[u8; 32]>,
    warm_iters: usize,
) -> (u64, [u8; 32], f64, f64, f64, f64, f64, f64, usize, usize) {
    // 1st cold run (process boot / empty slab pools)
    let (mut runner, load_dur, comp_dur) = SbpfTxRunner::new(fix, backend);
    let t_first = Instant::now();
    let cu = runner.execute_tx(fix);
    let first_dur = t_first.elapsed();
    let digest = runner.post_state_digest(fix);
    let code_after_cold = runner.total_code_bytes();
    let batches_after_cold = runner.total_lazy_batches();

    if let Some(exp) = expected_cu {
        assert_eq!(cu, exp, "[{} {}] CU mismatch!", label, backend.name());
    }
    if let Some(exp_d) = expected_digest {
        assert_eq!(
            digest,
            exp_d,
            "[{} {}] post-state digest mismatch!",
            label,
            backend.name()
        );
    }

    let mut samples_us = Vec::with_capacity(warm_iters);
    let mut total_warm_ns = 0u128;
    for _ in 0..warm_iters {
        runner.restore_accounts(fix);
        let t = Instant::now();
        let c = runner.execute_tx(fix);
        let dt = t.elapsed();
        assert_eq!(c, cu);
        total_warm_ns += dt.as_nanos();
        samples_us.push(dt.as_secs_f64() * 1e6);
    }
    samples_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let warm_mean_us = (total_warm_ns as f64 / warm_iters as f64) / 1e3;
    let warm_med_us = samples_us[samples_us.len() / 2];
    let code_after_warm = runner.total_code_bytes();

    if backend == Backend::LeanLazy {
        assert_eq!(
            code_after_warm,
            code_after_cold,
            "[{}] lazy warm replay compiled extra bytes!",
            label
        );
        let first_us = first_dur.as_secs_f64() * 1e6;
        assert!(
            warm_mean_us < first_us,
            "[{}] sanity check failed: lazy warm ({:.1}us) must be faster than cold 1st exec ({:.1}us)",
            label,
            warm_mean_us,
            first_us
        );
    }

    // Drop the compiled runner so all slabs return to pool, then measure steady-state uncached
    // cold `jit_compile + 1st_exec` (0 JIT code cache, fresh ELFs each iteration, median of 3).
    drop(runner);
    let uncached_iters = if backend == Backend::Interpreted {
        0
    } else if cfg!(all(target_arch = "x86_64", unix)) {
        5
    } else {
        1
    };
    let mut uncached_jit_ms_samples = Vec::with_capacity(uncached_iters);
    for _ in 0..uncached_iters {
        let (mut r, _ld, cd) = SbpfTxRunner::new(fix, backend);
        let t0 = Instant::now();
        let c = r.execute_tx(fix);
        let fd = t0.elapsed();
        assert_eq!(c, cu);
        uncached_jit_ms_samples.push((cd + fd).as_secs_f64() * 1e3);
    }
    let steady_uncached_ms = if uncached_jit_ms_samples.is_empty() {
        (comp_dur + first_dur).as_secs_f64() * 1e3
    } else {
        uncached_jit_ms_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        uncached_jit_ms_samples[uncached_jit_ms_samples.len() / 2]
    };

    (
        cu,
        digest,
        load_dur.as_secs_f64() * 1e3,
        comp_dur.as_secs_f64() * 1e3,
        first_dur.as_secs_f64() * 1e6,
        steady_uncached_ms,
        warm_mean_us,
        warm_med_us,
        code_after_warm,
        batches_after_cold,
    )
}

fn run_fixture(label: &str, path: &Path, expected_cu: u64) {
    if !path.exists() {
        eprintln!("Skipping {}: fixture not found at {}", label, path.display());
        return;
    }
    let fix = load_fixture(path);
    let total_elf_kb: usize = fix.programs.iter().map(|(_, e)| e.len()).sum::<usize>() / 1024;
    let warm_iters = std::env::var("MAINNET_WARM_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if cfg!(all(target_arch = "x86_64", unix)) {
            100
        } else {
            3
        });
    println!();
    println!("================================================================================");
    println!(
        "SBPF-0.28 REAL MAINNET TX: {} (arch={}, warm_iters={})",
        label,
        std::env::consts::ARCH,
        warm_iters
    );
    println!(
        "slot={}, mainnet_cu={}, progs={} ({} KiB ELFs), accts={}, ixs={}",
        fix.slot,
        fix.mainnet_cu,
        fix.programs.len(),
        total_elf_kb,
        fix.accounts.len(),
        fix.instructions.len()
    );
    println!("================================================================================");

    // Reference ground truth from the interpreter (also timed, as the baseline row).
    let (cu_ref, digest_ref, _, _, _, _, ref_warm_mean_us, ref_warm_med_us, _, _) =
        bench_backend(label, &fix, Backend::Interpreted, Some(expected_cu), None, warm_iters);
    println!(
        "[MAINNET_SBPF] {:<10} | {:<11} | CUs={} | digest={:02x}{:02x}{:02x}{:02x} | warm_mean={:6.1}us warm_med={:6.1}us",
        label,
        Backend::Interpreted.name(),
        cu_ref,
        digest_ref[0],
        digest_ref[1],
        digest_ref[2],
        digest_ref[3],
        ref_warm_mean_us,
        ref_warm_med_us,
    );

    let mut backends = Vec::new();
    #[cfg(all(feature = "jit", not(target_os = "windows"), target_arch = "x86_64"))]
    backends.push(Backend::Agave);
    backends.push(Backend::LeanEager);
    backends.push(Backend::LeanLazy);
    // trjitt is loaded at runtime; it joins the comparison when its library is named.
    #[cfg(feature = "trjitt-jit")]
    if std::env::var_os("TRJITT_LIB").is_some() {
        backends.push(Backend::Trjitt);
    }

    for b in backends {
        let (
            cu,
            digest,
            load_ms,
            comp_ms,
            first_us,
            steady_uncached_ms,
            warm_mean_us,
            warm_med_us,
            code_bytes,
            batches,
        ) = bench_backend(label, &fix, b, Some(cu_ref), Some(digest_ref), warm_iters);
        let cold_jit_ms = comp_ms + first_us / 1e3;
        let cold_total_ms = load_ms + cold_jit_ms;
        println!(
            "[MAINNET_SBPF] {:<10} | {:<11} | CUs={} | digest={:02x}{:02x}{:02x}{:02x} | cold_total={:6.2}ms (load={:5.2}ms + compile={:6.3}ms + 1st_exec={:7.1}us | jit+1st={:6.2}ms | uncached_med={:6.2}ms) | warm_mean={:6.1}us warm_med={:6.1}us | warm/cold_exec={:5.2}x | code={}B batches={}",
            label,
            b.name(),
            cu,
            digest[0],
            digest[1],
            digest[2],
            digest[3],
            cold_total_ms,
            load_ms,
            comp_ms,
            first_us,
            cold_jit_ms,
            steady_uncached_ms,
            warm_mean_us,
            warm_med_us,
            first_us / warm_mean_us.max(0.001),
            code_bytes,
            batches,
        );
    }
}

#[test]
fn bench_mainnet_pump_and_jup_on_sbpf() {
    let dir = std::env::var("MAINNET_FIXTURE_DIR").unwrap_or_else(|_| "/tmp".to_string());
    run_fixture("Pump.fun", &Path::new(&dir).join("pump.bin"), 61_190);
    run_fixture("Jupiter_v6", &Path::new(&dir).join("jup6.bin"), 97_094);
}
