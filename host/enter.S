// Entering and leaving translated code.
//
// hv_enter(HvCpu *cpu, void *block) saves the host's callee-saved registers,
// loads the guest registers, and jumps to the block. Blocks have no prologue:
// x0 and x1 are already guest values, so a chained block can jump straight in.
// The block leaves through cpu->exit_routine, which is hv_exit below: by then
// the block has stored guest x0, x1 and pc into the HvCpu.
//
// Host x6, x7 and x15 are free scratch: guest x6, x7 and x15 live in the HvCpu
// (they are the least used guest registers), so the translator never spills
// them and hv_exit does not save them.
//
// hv_helper_entry is how a block calls C without leaving: the block stores
// guest x0, x1 and x30, puts a HvHelperInfo pointer in x0 and does `blr` to it.
// Everything else is saved here, hv_helper(cpu, info) runs on the host stack,
// and either every guest register is reloaded and the block resumes (it then
// reloads x0 itself), or the helper asked to leave and we go out through hv_exit.

#define CPU_NZCV 0x108
#define CPU_V 0x140
#define CPU_FPCR 0x340
#define CPU_FPSR 0x348
#define CPU_HELPER_RET 0x358
#define CPU_HELPER_FROM 0x510
#define CPU_SP 0xf8
#define CPU_HOST_SP 0x410
#define CPU_PC 0x100
#define CPU_EXIT 0x110
#define CPU_EXIT_REQ 0x3c0
#define CPU_LAST_STUB 0x3c8
#define CPU_REFILL_RET 0x438
#define CPU_IJC_SALT 0x3d8
#define CPU_IJC_SHARED_SALT 0x518
#define CPU_SLOTS 0x580
#define CPU_SPILL2 0x128
#define CPU_SPILL3 0x130
#define CPU_IJC_TAB 0x440
#define CPU_MISS_SITE 0x3e8
#define CPU_SLOT_INFO 0x5f8
#define IJC_BITS 18

    .text
    .p2align 2
    .globl _hv_enter
    .globl _hv_exit
    .globl _hv_helper_entry
    .globl _hv_helper_thunk
    .globl _hv_chain_thunk
    .globl _hv_ijc_thunk
    .globl _hv_xjump_thunk
    .globl _hv_exit_x15
    .globl _hv_ret_miss_thunk
    .globl _hv_fp_enter
    .globl _hv_fp_leave

// Not x6, x7, x15: guest x6, x7 and x15 live in the HvCpu, the host registers are scratch.
.macro SAVE_X2_X29
    stp x2, x3, [x28, #16]
    stp x4, x5, [x28, #32]
    stp x8, x9, [x28, #64]
    stp x10, x11, [x28, #80]
    stp x12, x13, [x28, #96]
    str x14, [x28, #112]
    stp x16, x17, [x28, #128]
    stp x19, x20, [x28, #152]
    stp x21, x22, [x28, #168]
    stp x23, x24, [x28, #184]
    stp x25, x26, [x28, #200]
    str x27, [x28, #216]
    str x29, [x28, #232]
.endm

// Uses x0 as a temporary, so x0 must already be saved.
.macro SAVE_FLAGS_FP
    mrs x0, nzcv
    str x0, [x28, #CPU_NZCV]
    stp q0, q1, [x28, #320]
    stp q2, q3, [x28, #352]
    stp q4, q5, [x28, #384]
    stp q6, q7, [x28, #416]
    stp q8, q9, [x28, #448]
    stp q10, q11, [x28, #480]
    stp q12, q13, [x28, #512]
    stp q14, q15, [x28, #544]
    stp q16, q17, [x28, #576]
    stp q18, q19, [x28, #608]
    stp q20, q21, [x28, #640]
    stp q22, q23, [x28, #672]
    stp q24, q25, [x28, #704]
    stp q26, q27, [x28, #736]
    stp q28, q29, [x28, #768]
    stp q30, q31, [x28, #800]
.endm

// Uses x0 and x1 as temporaries. FPCR and FPSR are not here: reading or writing
// them stalls the pipeline, so the guest's values simply stay in the host
// registers for as long as hv_run runs (see hv_fp_enter/hv_fp_leave).
.macro LOAD_FLAGS_FP
    ldp q0, q1, [x28, #320]
    ldp q2, q3, [x28, #352]
    ldp q4, q5, [x28, #384]
    ldp q6, q7, [x28, #416]
    ldp q8, q9, [x28, #448]
    ldp q10, q11, [x28, #480]
    ldp q12, q13, [x28, #512]
    ldp q14, q15, [x28, #544]
    ldp q16, q17, [x28, #576]
    ldp q18, q19, [x28, #608]
    ldp q20, q21, [x28, #640]
    ldp q22, q23, [x28, #672]
    ldp q24, q25, [x28, #704]
    ldp q26, q27, [x28, #736]
    ldp q28, q29, [x28, #768]
    ldp q30, q31, [x28, #800]
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
.endm

.macro LOAD_X1_X30
    ldr x1, [x28, #8]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldp x19, x20, [x28, #152]
    ldp x21, x22, [x28, #168]
    ldp x23, x24, [x28, #184]
    ldp x25, x26, [x28, #200]
    ldr x27, [x28, #216]
    ldp x29, x30, [x28, #232]
.endm

_hv_enter:
    stp x29, x30, [sp, #-176]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]
    stp x27, x28, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    str x1, [sp, #160]

    mov x28, x0
    LOAD_FLAGS_FP
    LOAD_X1_X30
    ldr x15, [sp, #160]
    // From here the SP register holds the guest's SP (a guest address: nothing
    // may push onto it). The host's is kept in the HvCpu until the block leaves.
    mov x0, sp
    str x0, [x28, #CPU_HOST_SP]
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #0]
    // Another CPU may have just written the block: its writes and cache
    // invalidation are done, but this core must not run what it fetched before.
    isb
    br x15

_hv_exit:
    // x0, x1 and pc are already in the HvCpu. Back to the host's stack first.
    mov x0, sp
    str x0, [x28, #CPU_SP]
    ldr x0, [x28, #CPU_HOST_SP]
    mov sp, x0
    SAVE_X2_X29
    str x30, [x28, #240]
    SAVE_FLAGS_FP
Lrestore_host:
    ldp d14, d15, [sp, #144]
    ldp d12, d13, [sp, #128]
    ldp d10, d11, [sp, #112]
    ldp d8, d9, [sp, #96]
    ldp x27, x28, [sp, #80]
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #176
    ret

_hv_helper_entry:
    // Guest x0, x1 and x30 are saved; x0 = HvHelperInfo *, x30 = resume address.
    str x30, [x28, #CPU_HELPER_RET]
    str x30, [x28, #CPU_HELPER_FROM]
    mov x1, x0
    SAVE_X2_X29
    // The guest's SP into the HvCpu (C reads and changes it: exceptions, SPSel), the host's stack back.
    mov x2, sp
    str x2, [x28, #CPU_SP]
    ldr x2, [x28, #CPU_HOST_SP]
    mov sp, x2
    SAVE_FLAGS_FP
    mov x0, x28
    bl _hv_helper
    cbnz w0, Lrestore_host
    ldr x15, [x28, #CPU_HELPER_RET]
    ldr x0, [x28, #CPU_HELPER_FROM]
    eor x15, x15, x0
    LOAD_FLAGS_FP
    LOAD_X1_X30
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    // Back into the block, or (after an SVC or ERET) to the start of the next
    // one, which wants guest x0 live as well; host x15 is scratch.
    cbnz x15, 1f
    ldr x15, [x28, #CPU_HELPER_RET]
    ldr x0, [x28]
    ret x15
1:  ldr x15, [x28, #CPU_HELPER_RET]
    ldr x0, [x28]
    isb                           // the next block may be one another CPU just wrote (see hv_enter)
    ret x15

// Shared tails of translated code, so each call site is a few words (the
// stub's data follows its blr; blocks reach these through HvCpu, not BL, since
// the JIT region may be further away than a BL goes).
//
// hv_helper_thunk: a helper call. The site did `str x30, [x28, #x30]`, `ldr x15, ...`
// and `blr x15` followed inline by the 16-byte HvHelperInfo {pc, insn, op}.
// x30 points at HvHelperInfo; we move it to x6 and advance x30 past the 16 bytes
// so returning goes straight to the instruction after HvHelperInfo.
_hv_helper_thunk:
    b Lhelper_normal
    b Lhelper_mem_compact
Lhelper_normal:
    // Shared page-end recheck for OOL_SLOW (<16B accesses in a page's last 15 bytes):
    // fast check left x6 == 1 iff TLB hit in [page + 0x3ff1 .. page + 0x3fff] and x7 = addr.
    // Preserves NZCV and all guest registers; reloads U (x15 = addend) from L1 TLB.
    sub x15, x6, #1
    cbnz x15, Lhelper_slow
    ldr w15, [x30, #12]
    and w6, w15, #0x0f              // OOL_GROUP (op & 0x0f == 0) never uses single-access recheck; preserves NZCV
    cbz w6, Lhelper_slow
    ubfx w6, w15, #4, #4            // recheck_delta = (at + 1) - retry (0 unless thunk-recheck)
    cbz w6, Lhelper_slow
    ubfx x15, x15, #11, #6          // bytes - 1 (from rflags bits 8..3)
    add x15, x7, x15                // addr + (bytes - 1)
    tbz x15, #4, Lhelper_slow       // bit 4 == 0 => crosses 16 KB page => try no-SIMD cross-page fast path in hv_tlb_refill
    str x30, [x28, #CPU_SPILL3]     // save &HvHelperInfo (free scratch slot)
    ldr w15, [x30, #12]
    lsr w15, w15, #19               // back (words from resume = x30+16 to retry veneer / hot_retry)
    add x30, x30, #16               // resume
    sub x15, x30, x15, lsl #2       // retry veneer (split) or hot_retry (flat)
    ldr w30, [x15]
    lsr w30, w30, #26
    sub w30, w30, #5                // unconditional B has top 6 bits == 0b000101 (5)
    cbnz w30, 1f
    ldr w30, [x15]
    sbfx x30, x30, #0, #26
    add x15, x15, x30, lsl #2       // follow veneer to hot_retry
1:  add x6, x15, x6, lsl #2         // x6 = hot_at + 1 (resume right after CBNZ)
    ldr x30, [x28, #CPU_SPILL3]     // &HvHelperInfo
    ldr w15, [x30, #12]
    ubfx x15, x15, #8, #3           // l1_table = el_idx * 2 + store (0..5)
    add x30, x28, #0x201, lsl #12   // &cpu->l1_tlb[0][0] (HV_CPU_L1_TLB)
    add x30, x30, x15, lsl #18      // &cpu->l1_tlb[l1_table][0] (256 KB per table)
    ubfx x15, x7, #14, #14          // slot = (addr >> 14) & 0x3fff
    add x30, x30, x15, lsl #4       // &cpu->l1_tlb[l1_table][slot] (16 B per entry)
    ldr x15, [x30, #8]              // restore U (x15 = addend)
    ldr x30, [x28, #240]            // restore guest x30
    ret x6
Lhelper_mem_compact:
    // Compact OOL_SLOW stub (4 words instead of 8, no per-block page quad):
    //   [x30+0]: insn
    //   [x30+4]: meta0 (va_from_rn[0] | el_idx[2:1] | insn_idx[9:3] | delta_join[13:10] | (back_retry-1)[31:14])
    // Guest x30 is already saved in [x28, #240]; x7 holds the guest VA; NZCV is live.
    stp x0, x1, [x28, #0]
    stp x2, x3, [x28, #16]
    stp x4, x5, [x28, #32]
    stp x8, x9, [x28, #64]
    stp x10, x11, [x28, #80]
    stp x12, x13, [x28, #96]
    str x14, [x28, #112]
    stp x16, x17, [x28, #128]
    mrs x15, nzcv
    str x15, [x28, #CPU_NZCV]
    mov x15, sp
    str x15, [x28, #CPU_SP]
    ldr x15, [x28, #CPU_HOST_SP]
    mov sp, x15
    sub sp, sp, #16
    ldr w6, [x30, #0]               // insn
    ldr w2, [x30, #4]               // meta0
    add x30, x30, #8                // resume = x30 + 8
    lsr w4, w2, #14                 // back_retry - 1 (18 bits)
    add w4, w4, #1                  // back_retry (1..262144)
    sub x4, x30, x4, lsl #2         // hot_retry
    ubfx w5, w2, #10, #4            // delta_join
    add x5, x4, x5, lsl #2          // hot_join
    str x4, [x28, #CPU_SPILL3]
    str x5, [x28, #CPU_REFILL_RET]
    mov x4, x30                     // arg4: resume
    mov w3, w2                      // arg3: meta0
    mov w2, w6                      // arg2: insn
    mov x5, sp                      // arg5: &HvHelperInfo
    mov x0, x28                     // arg0: cpu
    mov x1, x7                      // arg1: va
    bl _hv_tlb_refill_compact
    mov x7, x0
    cbz x7, Lcm_retry
    sub x15, x7, #2
    cbz x15, Lcm_join
    // Fallback to full hv_helper(cpu, sp): NZCV and x0..x17/x30/SP are already saved.
    ldr x15, [x28, #CPU_REFILL_RET]
    str x15, [x28, #CPU_HELPER_RET]
    str x15, [x28, #CPU_HELPER_FROM]
    stp x19, x20, [x28, #152]
    stp x21, x22, [x28, #168]
    stp x23, x24, [x28, #184]
    stp x25, x26, [x28, #200]
    str x27, [x28, #216]
    str x29, [x28, #232]
    stp q0, q1, [x28, #320]
    stp q2, q3, [x28, #352]
    stp q4, q5, [x28, #384]
    stp q6, q7, [x28, #416]
    stp q8, q9, [x28, #448]
    stp q10, q11, [x28, #480]
    stp q12, q13, [x28, #512]
    stp q14, q15, [x28, #544]
    stp q16, q17, [x28, #576]
    stp q18, q19, [x28, #608]
    stp q20, q21, [x28, #640]
    stp q22, q23, [x28, #672]
    stp q24, q25, [x28, #704]
    stp q26, q27, [x28, #736]
    stp q28, q29, [x28, #768]
    stp q30, q31, [x28, #800]
    mov x0, x28
    mov x1, sp
    bl _hv_helper
    add sp, sp, #16
    cbnz w0, Lrestore_host
    ldr x15, [x28, #CPU_HELPER_RET]
    ldr x0, [x28, #CPU_HELPER_FROM]
    eor x15, x15, x0
    LOAD_FLAGS_FP
    LOAD_X1_X30
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    cbnz x15, 1f
    ldr x15, [x28, #CPU_HELPER_RET]
    ldr x0, [x28]
    ret x15
1:  ldr x15, [x28, #CPU_HELPER_RET]
    ldr x0, [x28]
    isb
    ret x15
Lcm_retry:
    ldr x6, [x28, #CPU_SPILL3]
    b Lcm_restore
Lcm_join:
    ldr x6, [x28, #CPU_REFILL_RET]
Lcm_restore:
    add sp, sp, #16
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x28, #0]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldr x30, [x28, #240]
    ret x6

Lhelper_direct:
    mov x6, x30
    add x30, x30, #16
    b 3f
Lhelper_slow:
    mov x6, x30
    add x30, x30, #16
    // op_word bits 18..8 (w15) select a no-SIMD fast path:
    //   0      -> full helper (3:)
    //   1      -> hv_cntv_tval_fast(cpu, val=x7)               (0: resume, 1: full helper)
    //   2      -> hv_svc_fast(cpu, info=x6)                    (non-NULL: jump to target block, NULL: full helper)
    //   3      -> hv_eret_fast(cpu)                            (non-NULL: jump to target block, NULL: full helper)
    //   4..7   -> hv_at_fast(cpu, va=x7, op2=w2-4)             (0: resume, 1: full helper)
    //   8      -> hv_tlbi_vae1is_fast(cpu, xt=x7, info=x6)     (0: resume, 1: full helper)
    //   9      -> hv_ttbr0_fast(cpu, val=x7)                   (0: resume, 1: full helper)
    //   10     -> hv_tlbi_rvale1is_fast(cpu, xt=x7, info=x6)   (0: resume, 1: full helper)
    //   11..12 -> hv_gic_eoir_fast(cpu, val=x7, grp=12-w2)     (0: resume, 1: full helper)
    //   13     -> hv_gic_sgi_fast(cpu, val=x7)                 (0: resume, 1: full helper)
    //   14..15 -> hv_gic_iar_fast(cpu, grp=15-w2)              (val in x7 & resume, or ~0ull -> skip 1 word & full helper)
    //   16..29 -> hv_hle_fast(cpu, id=w2-16)                  (0: skip `b bail` into put_return, 1: resume at `b bail`)
    //   30..   -> hv_hle_fast_fp(cpu, id=w2-16)               (Q0..Q31 saved/restored around call)
    //   >= 512 -> hv_tlb_refill(cpu, va=x7, rflags=w2, info=x6)(0: retry, 2: resume at x30, 1: resume if group else full helper)
    ldr w15, [x6, #12]
    ubfx w15, w15, #8, #11
    cbz w15, 3f
    str x30, [x28, #CPU_REFILL_RET]
    str x6, [x28, #0x130]         // spill[3]: free in a slow path, its registers are back
    stp x0, x1, [x28, #0]
    stp x2, x3, [x28, #16]
    stp x4, x5, [x28, #32]
    stp x8, x9, [x28, #64]
    stp x10, x11, [x28, #80]
    stp x12, x13, [x28, #96]
    str x14, [x28, #112]
    stp x16, x17, [x28, #128]
    mov w2, w15
    mrs x15, nzcv
    str x15, [x28, #CPU_NZCV]
    mov x15, sp
    str x15, [x28, #CPU_SP]
    ldr x15, [x28, #CPU_HOST_SP]
    mov sp, x15
    mov x0, x28
    mov x1, x7
    tbnz w2, #9, Lcall_refill
    cmp w2, #2
    b.eq Lcall_svc
    cmp w2, #3
    b.eq Lcall_eret
    cmp w2, #8
    b.eq Lcall_tlbi
    cmp w2, #9
    b.eq Lcall_ttbr0
    cmp w2, #10
    b.eq Lcall_rtlbi
    cmp w2, #11
    b.eq Lcall_eoir
    cmp w2, #12
    b.eq Lcall_eoir
    cmp w2, #13
    b.eq Lcall_sgi
    cmp w2, #16
    b.ge Lcall_hle
    cmp w2, #14
    b.ge Lcall_iar
    cmp w2, #1
    b.eq Lcall_tval
    sub w2, w2, #4
    bl _hv_at_fast
    b Lfast_ret_status
Lcall_tval:
    bl _hv_cntv_tval_fast
    b Lfast_ret_status
Lcall_tlbi:
    mov x2, x6
    bl _hv_tlbi_vae1is_fast
    b Lfast_ret_status
Lcall_rtlbi:
    mov x2, x6
    bl _hv_tlbi_rvale1is_fast
    b Lfast_ret_status
Lcall_ttbr0:
    bl _hv_ttbr0_fast
    b Lfast_ret_status
Lcall_eoir:
    mov w3, #12
    sub w2, w3, w2
    bl _hv_gic_eoir_fast
    b Lfast_ret_status
Lcall_sgi:
    bl _hv_gic_sgi_fast
    b Lfast_ret_status
Lcall_hle:
    sub w1, w2, #16
    cmp w1, #14
    b.ge Lcall_hle_fp
    bl _hv_hle_fast
    mov x7, x0
    b Lfast_ret_hle
Lcall_hle_fp:
    // Save live guest Q0..Q31 to cpu->v[] (offset 0x140..0x33f; 32 bytes per pair) before calling FP/SIMD C.
    stp q0, q1, [x28, #320]
    stp q2, q3, [x28, #352]
    stp q4, q5, [x28, #384]
    stp q6, q7, [x28, #416]
    stp q8, q9, [x28, #448]
    stp q10, q11, [x28, #480]
    stp q12, q13, [x28, #512]
    stp q14, q15, [x28, #544]
    stp q16, q17, [x28, #576]
    stp q18, q19, [x28, #608]
    stp q20, q21, [x28, #640]
    stp q22, q23, [x28, #672]
    stp q24, q25, [x28, #704]
    stp q26, q27, [x28, #736]
    stp q28, q29, [x28, #768]
    stp q30, q31, [x28, #800]
    bl _hv_hle_fast_fp
    mov x7, x0
    ldp q0, q1, [x28, #320]
    ldp q2, q3, [x28, #352]
    ldp q4, q5, [x28, #384]
    ldp q6, q7, [x28, #416]
    ldp q8, q9, [x28, #448]
    ldp q10, q11, [x28, #480]
    ldp q12, q13, [x28, #512]
    ldp q14, q15, [x28, #544]
    ldp q16, q17, [x28, #576]
    ldp q18, q19, [x28, #608]
    ldp q20, q21, [x28, #640]
    ldp q22, q23, [x28, #672]
    ldp q24, q25, [x28, #704]
    ldp q26, q27, [x28, #736]
    ldp q28, q29, [x28, #768]
    ldp q30, q31, [x28, #800]
Lfast_ret_hle:
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x28, #0]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldr x30, [x28, #CPU_REFILL_RET]
    ldr x6, [x28, #0x130]
    cbnz x7, Lfast_resume_here  // bail: resume at `b bail` with guest state untouched
    add x30, x30, #4            // handled: skip `b bail` straight into put_return
    b Lfast_resume_here
Lcall_iar:
    eor w1, w2, #15
    bl _hv_gic_iar_fast
    mov x7, x0
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x28, #0]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldr x30, [x28, #CPU_REFILL_RET]
    ldr x6, [x28, #0x130]
    add x15, x7, #1               // 0 iff x7 == ~0ull (fallback); preserves NZCV
    cbnz x15, Lfast_resume_here   // fast path: x7 = INTID, resume at `mov Xt, x7`
    add x30, x30, #4              // fallback: skip 1-word `mov Xt, x7`, full helper writes Xt
    b 3f
Lcall_refill:
    mov x3, x6
    bl _hv_tlb_refill
Lfast_ret_status:
    mov x7, x0
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x28, #0]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldr x30, [x28, #CPU_REFILL_RET]
    ldr x6, [x28, #0x130]
    cbz x7, Lfast_ok
    sub x15, x7, #2               // status == 2: page-end/cross-page memop completed in place (preserves NZCV)
    cbz x15, Lfast_resume_here
    // status == 1: OOL_GROUP (op & 0x0f == 0) resumes at x30 when op & 0x10 == 0
    // (legacy HV_GROUP_COPY=1), or leaves straight to run_loop with HV_EXIT_GROUP_SLOW
    // (no SIMD save/restore, no emit_group_copies bloat) when op & 0x10 != 0.
    ldr w15, [x6, #12]
    and w15, w15, #0x0f
    cbnz w15, 3f
    ldr w15, [x6, #12]
    tbz w15, #4, Lfast_resume_here  // preserves NZCV
    stp x0, x1, [x28]
    ldr x0, [x6, #0]
    str x0, [x28, #CPU_PC]
    mov w0, #10                   // HV_EXIT_GROUP_SLOW
    str w0, [x28, #0x138]
    ldr x30, [x28, #240]          // restore guest x30 before _hv_exit saves it back
    ldr x1, [x28, #CPU_EXIT]
    br x1
Lfast_resume_here:
    mov x6, x30
    ldr x30, [x28, #240]
    ret x6
Lfast_ok:
    // Filled/handled: back to the start of the access, (op >> 19) words before resume (0 for tval/at/tlbi/ttbr0).
    ldr w15, [x6, #12]
    lsr w15, w15, #19
    sub x6, x30, x15, lsl #2
    ldr x30, [x28, #240]
    ret x6
Lcall_svc:
    mov x1, x6
    bl _hv_svc_fast
    b Lfast_ret_target
Lcall_eret:
    bl _hv_eret_fast
Lfast_ret_target:
    mov x7, x0
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x28, #0]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldr x30, [x28, #CPU_REFILL_RET]
    ldr x6, [x28, #0x130]
    cbz x7, 3f
    ldr x30, [x28, #240]
    isb
    ret x7
3:  stp x0, x1, [x28]
    mov x0, x6
    b _hv_helper_entry

// hv_chain_thunk: a chainable exit's slow side. The site did `movz w7, #slot; b tramp_chain`;
// w7 is the slot index (bit 31 = xjump via IJC, ~95%+ of calls), and HvMachine.slot_info[slot]
// holds its flags and target. Guest x30 is untouched.
// xjump path sits first so it falls straight through without a taken branch or icache line jump.
// 64B-align so the way-0 hit path fits inside exactly two 64B cache lines (0x00..0x7c).
    .p2align 6
_hv_chain_thunk:
    tbz w7, #31, Lchain_direct
    // w7 = slot_index | (1 << 31): look up slot_info[slot].target via IJC (replaces 5-word put_xjump stub).
    ldr x15, [x28, #CPU_SLOT_INFO]
    ubfiz x7, x7, #3, #31            // clear bit 31 and scale slot_index by 8
    ldr x7, [x15, x7]                // packed: [63:56]=flags, [55:0]=canonical target
    lsr x6, x7, #56                  // x6 = flags (low 8)
    sbfx x7, x7, #0, #56             // x7 = sign-extended canonical target
    tbnz w6, #0, 10f
    lsr x15, x7, #31
    sub x15, x15, #3
    lsr x15, x15, #1
    cbnz x15, 10f
    orr w6, w6, #0x8000
    ldr x15, [x28, #CPU_IJC_SHARED_SALT]
    b 11f
10: and w15, w6, #1
    add x15, x28, x15, lsl #3
    ldr x15, [x15, #CPU_IJC_SALT]
11: str w6, [x28, #CPU_SPILL2]       // single store, no reload on hit
    eor x7, x7, x15                  // tag = target ^ salt
    and w15, w6, #15
    add x15, x28, x15, lsl #3
    ldr x15, [x15, #CPU_IJC_TAB]     // issue independent table load before hash ALU chain
    str x7, [x28, #CPU_SPILL3]
    eor x6, x7, x7, lsr #16
    eor x6, x6, x7, lsr #46
    ubfx x6, x6, #2, #(IJC_BITS - 1)
    add x6, x15, x6, lsl #5
    ldr x15, [x6]                    // way 0 tag
    eor x15, x15, x7                 // d0 = tag0 ^ tag (0 iff way 0 hit)
    neg x7, x15                      // -d0 (tag is already saved in CPU_SPILL3)
    orr x15, x15, x7                 // bit 63 = (d0 != 0), no NZCV clobber
    ldr x7, [x28, #CPU_SPILL3]       // reload tag in parallel with shift/add/ldp
    lsr x15, x15, #63                // 0 if way 0 hit, 1 if way 0 miss
    add x6, x6, x15, lsl #4          // &set[0] or &set[1]
    ldp x15, x6, [x6]                // {tag_sel, code_sel} (same 64B line)
    eor x15, x15, x7                 // 0 iff selected way matched
    cbnz x15, Lijc_resolve           // only taken on full 2-way miss
    br x6

Lchain_direct:
    ldr w15, [x28, #CPU_EXIT_REQ]
    cbnz w15, 1f
    ldr x6, [x28, #CPU_SLOTS]
    add x6, x6, x7, lsl #3
    ldr x15, [x6]
    cbz x15, 2f
    br x15
2:  str x7, [x28, #CPU_REFILL_RET]
    str x30, [x28, #240]
    stp x0, x1, [x28, #0]
    stp x2, x3, [x28, #16]
    stp x4, x5, [x28, #32]
    stp x8, x9, [x28, #64]
    stp x10, x11, [x28, #80]
    stp x12, x13, [x28, #96]
    str x14, [x28, #112]
    stp x16, x17, [x28, #128]
    mrs x15, nzcv
    str x15, [x28, #CPU_NZCV]
    mov x15, sp
    str x15, [x28, #CPU_SP]
    ldr x15, [x28, #CPU_HOST_SP]
    mov sp, x15
    mov x0, x28
    mov w1, w7
    ldr x15, [x28, #CPU_SLOT_INFO]
    add x15, x15, x7, lsl #3
    ldr x2, [x15]
    sbfx x2, x2, #0, #56
    bl _hv_chain_resolve
    mov x6, x0
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x28, #0]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldr x30, [x28, #240]
    ldr x7, [x28, #CPU_REFILL_RET]
    cbz x6, 3f
    isb                           // a block found in the hash may be one another CPU just wrote
    br x6
3:  ldr x6, [x28, #CPU_SLOTS]
    add x6, x6, x7, lsl #3
    str x6, [x28, #CPU_LAST_STUB]
1:  stp x0, x1, [x28]
    ldr x15, [x28, #CPU_SLOT_INFO]
    add x15, x15, x7, lsl #3
    ldr x0, [x15]
    sbfx x0, x0, #0, #56
    str x0, [x28, #CPU_PC]
    ldr x1, [x28, #CPU_EXIT]
    br x1

// hv_ijc_thunk: shared way-1 check + miss resolution + exit tail for put_ijc_jump.
// Entry: x6 = IJC set pointer, w7 = flags | (shared_ijc << 15), [x28, #CPU_SPILL3] = tag.
// Guest x30 is untouched on a way-1 hit.
_hv_ijc_thunk:
    str x7, [x28, #CPU_SPILL2]
    ldr x7, [x28, #CPU_SPILL3]
    ldr x15, [x6, #16]
    eor x15, x15, x7
    cbnz x15, Lijc_resolve
    ldr x6, [x6, #24]
    br x6
Lijc_resolve:
    ldr x15, [x28, #CPU_SPILL2]
    tbz w15, #15, 2f
    ldr x6, [x28, #CPU_IJC_SHARED_SALT]
    eor x6, x6, x7
    lsr x15, x6, #31
    sub x15, x15, #3
    lsr x15, x15, #1
    cbnz x15, 2f
    mov x7, x6
    b 3f
2:  ldr x15, [x28, #CPU_SPILL2]
    and x15, x15, #1
    add x15, x28, x15, lsl #3
    ldr x6, [x15, #CPU_IJC_SALT]
    eor x7, x7, x6
3:  str x30, [x28, #240]
    stp x0, x1, [x28, #0]
    stp x2, x3, [x28, #16]
    stp x4, x5, [x28, #32]
    stp x8, x9, [x28, #64]
    stp x10, x11, [x28, #80]
    stp x12, x13, [x28, #96]
    str x14, [x28, #112]
    stp x16, x17, [x28, #128]
    str x7, [x28, #CPU_SPILL3]
    mrs x15, nzcv
    str x15, [x28, #CPU_NZCV]
    mov x15, sp
    str x15, [x28, #CPU_SP]
    ldr x15, [x28, #CPU_HOST_SP]
    mov sp, x15
    mov x0, x28
    mov x1, x7
    ldr w2, [x28, #CPU_SPILL2]
    and w2, w2, #0x7fff
    bl _hv_ijc_resolve
    mov x6, x0
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x28, #0]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldr x30, [x28, #240]
    cbz x6, 4f
    isb                           // a block found in the hash may be one another CPU just wrote
    br x6
4:  ldr x15, [x28, #CPU_SPILL3]
_hv_exit_x15:
    stp x0, x1, [x28]
    str x15, [x28, #CPU_PC]
    str xzr, [x28, #CPU_MISS_SITE]
    ldr x1, [x28, #CPU_EXIT]
    br x1

// hv_ret_miss_thunk: a return whose return-table lookup missed. x15 = the guest VA,
// w7 = flags | (shared_ijc << 15). Looks the target up in the indirect-branch cache
// (shared/private salt as put_ijc_jump), resolves it on a miss, or leaves for the
// dispatcher with x15 = the VA. Only x6, x7 and x15 are touched on a hit.
_hv_ret_miss_thunk:
    ldr w6, [x28, #CPU_EXIT_REQ]
    cbnz w6, _hv_exit_x15
    str w7, [x28, #CPU_SPILL2]
    tbz w7, #15, 1f
    lsr x6, x15, #31
    sub x6, x6, #3
    lsr x6, x6, #1
    cbnz x6, 1f
    ldr x6, [x28, #CPU_IJC_SHARED_SALT]
    b 2f
1:  and w6, w7, #1
    add x6, x28, x6, lsl #3
    ldr x6, [x6, #CPU_IJC_SALT]
2:  eor x15, x15, x6              // the tag
    str x15, [x28, #CPU_SPILL3]
    eor x6, x15, x15, lsr #16
    eor x6, x6, x15, lsr #46
    ubfx x6, x6, #2, #(IJC_BITS - 1)
    and w7, w7, #15
    add x7, x28, x7, lsl #3
    ldr x7, [x7, #CPU_IJC_TAB]
    add x6, x7, x6, lsl #5        // the set: two entries
    ldr x7, [x6]
    eor x7, x7, x15
    cbnz x7, 3f
    ldr x6, [x6, #8]
    br x6
3:  ldr x7, [x6, #16]
    eor x7, x7, x15
    cbnz x7, 4f
    ldr x6, [x6, #24]
    br x6
4:  ldr x7, [x28, #CPU_SPILL3]
    b Lijc_resolve

// hv_xjump_thunk: a direct branch to another page that is not chained, looked
// up in the indirect-branch cache here instead of in the block (one copy of the
// lookup for all of them). x7 = the site's data: .word flags (bit 31: check
// exit_req first), .quad the target VA (at +4). x30 is still the guest's. A
// cache miss tries hv_ijc_resolve, then leaves for the dispatcher.
_hv_xjump_thunk:
    ldr w15, [x7]
    tbz w15, #31, 2f
    ldr w6, [x28, #CPU_EXIT_REQ]
    cbnz w6, 3f
2:  str x7, [x28, #CPU_REFILL_RET]
    and x6, x15, #1
    add x6, x28, x6, lsl #3
    ldr x6, [x6, #CPU_IJC_SALT]
    tbnz x15, #0, 5f
    ldr x7, [x7, #4]
    lsr x7, x7, #31
    sub x7, x7, #3
    lsr x7, x7, #1
    cbnz x7, 5f
    ldr x6, [x28, #CPU_IJC_SHARED_SALT]
5:  ldr x7, [x28, #CPU_REFILL_RET]
    and x15, x15, #15
    add x15, x28, x15, lsl #3
    ldr x15, [x15, #CPU_IJC_TAB]  // this flags value's table
    ldr x7, [x7, #4]
    eor x7, x7, x6                // the tag
    eor x6, x7, x7, lsr #16
    eor x6, x6, x7, lsr #46
    ubfx x6, x6, #2, #(IJC_BITS - 1)
    add x6, x15, x6, lsl #5       // the set: two entries
    ldr x15, [x6]
    eor x15, x15, x7
    cbnz x15, 6f
    ldr x6, [x6, #8]
    br x6
6:  ldr x15, [x6, #16]
    eor x15, x15, x7
    cbnz x15, 1f
    ldr x6, [x6, #24]
    br x6
1:  // a miss: as hv_ijc_thunk, then leave if the block is not made yet
    ldr x7, [x28, #CPU_REFILL_RET]
    str x30, [x28, #240]
    stp x0, x1, [x28, #0]
    stp x2, x3, [x28, #16]
    stp x4, x5, [x28, #32]
    stp x8, x9, [x28, #64]
    stp x10, x11, [x28, #80]
    stp x12, x13, [x28, #96]
    str x14, [x28, #112]
    stp x16, x17, [x28, #128]
    mrs x15, nzcv
    str x15, [x28, #CPU_NZCV]
    mov x15, sp
    str x15, [x28, #CPU_SP]
    ldr x15, [x28, #CPU_HOST_SP]
    mov sp, x15
    mov x0, x28
    ldr x1, [x7, #4]
    ldr w2, [x7]
    and w2, w2, #0x7fffffff
    bl _hv_ijc_resolve
    mov x6, x0
    ldr x0, [x28, #CPU_SP]
    mov sp, x0
    ldr x0, [x28, #CPU_NZCV]
    msr nzcv, x0
    ldp x0, x1, [x28, #0]
    ldp x2, x3, [x28, #16]
    ldp x4, x5, [x28, #32]
    ldp x8, x9, [x28, #64]
    ldp x10, x11, [x28, #80]
    ldp x12, x13, [x28, #96]
    ldr x14, [x28, #112]
    ldp x16, x17, [x28, #128]
    ldr x30, [x28, #240]
    ldr x7, [x28, #CPU_REFILL_RET]
    cbz x6, 3f
    isb                           // as in hv_ijc_thunk
    br x6
3:  stp x0, x1, [x28]             // leave with pc = the target (and the guest's x30: hv_exit saves it)
    ldr x0, [x7, #4]
    str x0, [x28, #CPU_PC]
    str xzr, [x28, #CPU_MISS_SITE]
    ldr x1, [x28, #CPU_EXIT]
    br x1

// hv_fp_enter(cpu): the guest's FPCR and FPSR into the host registers.
_hv_fp_enter:
    ldr x1, [x0, #CPU_FPCR]
    msr fpcr, x1
    ldr x1, [x0, #CPU_FPSR]
    msr fpsr, x1
    ret

// hv_fp_leave(cpu): and back into the HvCpu.
_hv_fp_leave:
    mrs x1, fpcr
    str x1, [x0, #CPU_FPCR]
    mrs x1, fpsr
    str x1, [x0, #CPU_FPSR]
    ret
