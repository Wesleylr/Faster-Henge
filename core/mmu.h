#ifndef HENGEVM_MMU_H
#define HENGEVM_MMU_H

#include <stdint.h>
#include <stdio.h>

#include "cpu.h"

struct HvRam;

typedef enum { HV_ACC_READ = 0, HV_ACC_WRITE = 1, HV_ACC_EXEC = 2 } HvAccess;

/* Result of a stage 1 translation for the EL1&0 regime. */
typedef struct HvWalk {
    uint64_t pa;
    uint32_t fsc;        /* 0 on success, otherwise the abort's fault status code */
    int s1ptw;           /* the fault happened reading a table */
    uint64_t block_size; /* size of the mapping that was found */
    uint8_t r, w, x;     /* permissions at the EL that was asked about */
    uint8_t attr;        /* MAIR attribute byte */
} HvWalk;

/* Fault status codes (ESR ISS DFSC/IFSC). */
#define HV_FSC_ADDR_SIZE(l)   (0x00 + (l))
#define HV_FSC_TRANSLATION(l) (0x04 + (l))
#define HV_FSC_ACCESS(l)      (0x08 + (l))
#define HV_FSC_PERMISSION(l)  (0x0c + (l))
#define HV_FSC_EXTERNAL       0x10
#define HV_FSC_ALIGNMENT      0x21

/* el is the EL whose permissions apply (0 for LDTR/STTR at EL1). */
void hv_mmu_walk(HvCpu *cpu, uint64_t va, HvAccess acc, int el, HvWalk *out);

void hv_tlb_flush(HvCpu *cpu);
void hv_tlb_flush_va(HvCpu *cpu, uint64_t va);
void hv_tlb_flush_user(HvCpu *cpu);
void hv_kva_hist_dump(FILE *f); /* HV_KVA_HIST, see mmu.c */
/* A big range of kernel VAs: its kernel entries and cached branch targets, not every process's entries. */
void hv_tlb_flush_kernel_range(HvCpu *cpu, uint64_t va, uint64_t len);
void hv_tlb_flush_user_range(HvCpu *cpu, uint64_t va, uint64_t len);
void hv_tlb_switch_user(HvCpu *cpu, uint64_t old_ttbr0, uint64_t new_ttbr0); /* a process switch */
void hv_tlb_stash_drop(HvCpu *cpu, int asid); /* asid -1: all */
/* The same, for npages pages from va: one pass over the stashes, whatever
   npages is -- a range TLBI's pages, not the whole address space. */
void hv_tlb_stash_drop_range(HvCpu *cpu, uint64_t va, uint64_t npages, int asid);
/* Empty the indirect-branch cache for all user (0) or for kernel (1) VAs. */
void hv_ijc_reset(HvCpu *cpu, int kernel);
/* The indirect-branch cache slot of a tag (VA ^ salt); translated code computes the same. */
/* The cache is two-way: a tag's set is two entries, this one (way 0, the one
   filled last) and the next. */
static inline uint32_t hv_ijc_index(uint64_t tag) {
    return (uint32_t)(((tag ^ tag >> 16 ^ tag >> 46) >> 2) & ((1u << (HV_IJC_BITS - 1)) - 1)) << 1;
}
static inline uint32_t hv_ijc_key(uint64_t va, uint64_t salt) {
    return (uint32_t)(((va >> 14) * 0x9e3779b97f4a7c15ull ^ (salt >> 48) * 0xc2b2ae3d27d4eb4full) >> 44);
}
static inline int hv_va_in_shared_ijc(uint64_t va) {
    return ((va >> 31) - 3ull) < 2ull; /* [0x180000000, 0x280000000): full 4 GB dyld shared cache */
}
static inline uint64_t hv_ijc_salt_for(const HvCpu *cpu, uint64_t va, int kernel) {
    if (kernel) return cpu->ijc_salt[1];
    return hv_va_in_shared_ijc(va) ? cpu->ijc_shared_salt : cpu->ijc_salt[0];
}
/* Forget one address space's cached user targets. */
void hv_ijc_drop_asid(HvCpu *cpu, uint16_t asid);
/* TTBR0 changed: use the new address space's user entries. */
void hv_ijc_switch(HvCpu *cpu);
void hv_tlb_flush_va_asid(HvCpu *cpu, uint64_t va, int asid); /* asid -1: every address space */
void hv_tlb_flush_va_page(HvCpu *cpu, uint64_t va, int asid);
int hv_tlb_check_all(HvCpu *cpu); /* one page: stashes lose only its entries */
void hv_ijc_drop_va(HvCpu *cpu, uint64_t va, int asid);
/* Translated code's TLB miss: walk and fill without the full helper (see mmu.c). */
struct HvHelperInfo;
int hv_tlb_refill(HvCpu *cpu, uint64_t va, uint32_t flags, const struct HvHelperInfo *info);
uint32_t hv_mem_rflags_from_insn(uint32_t insn, uint32_t el_idx);
int hv_tlb_refill_compact(HvCpu *cpu, uint64_t va, uint32_t insn, uint32_t meta0, const uint32_t *resume, struct HvHelperInfo *info);
struct HvBlock;
void hv_ijc_fill(HvCpu *cpu, struct HvBlock *b);
int hv_ijc_fill_checked(HvCpu *cpu, struct HvBlock *b); /* only if the TLB still maps it (0: not cached) */
void *hv_ijc_resolve(HvCpu *cpu, uint64_t va, uint32_t flags);
void *hv_chain_resolve(HvCpu *cpu, uint32_t slot_index, uint64_t target);
/* Another CPU's TLBI of one page: drop target's entries for it from here. 1 if
   that is enough (no page walk of target's raced it), 0 if target must do it
   itself and be waited for. Its branch cache is still target's own business. */
/* asid -1: all. 1: done; 0: raced the target's own page walk or cache fill
   (try again); -1: the target has to do it itself. */
int hv_tlbi_drop_remote_va(HvCpu *target, uint64_t va, int asid);       /* just the cached branch targets in the page */
/* The same for npages pages from va in one go (big range TLBIs; HV_RANGE_DROP sets how big). */
int hv_tlbi_drop_remote_range(HvCpu *target, uint64_t va, uint64_t npages, int asid);
void hv_ijc_drop_range(HvCpu *cpu, uint64_t va, uint64_t len, int asid);
void hv_ucode_add(HvCpu *cpu, uint64_t va); /* a user target was cached in this page (current address space) */
void hv_tlb_protect_code(HvCpu *cpu, const uint8_t *host_page);
void hv_tlb_protect_code_page(HvCpu *cpu, struct HvRam *ram, uint64_t pg); /* the same, through the page's write hints */

/* Translates for a C access of `len` bytes that stays inside one 16 KB page,
   filling the TLB when the page is ordinary RAM. Returns 0 and sets *pa, or the
   fault status code. */
uint32_t hv_mmu_access(HvCpu *cpu, uint64_t va, HvAccess acc, int el, uint64_t *pa);

/* For the dispatcher: host pointer to the guest instructions at va and how many
   can be read before the page ends. On a fault, the instruction abort is taken
   and NULL is returned. */
const uint32_t *hv_mmu_fetch(HvCpu *cpu, uint64_t va, uint64_t *pa, uint32_t *avail);

struct HvHelperInfo;

/* No-SIMD fast paths called from hv_helper_thunk (must not use SIMD/libc):
   - hv_cntv_tval_fast / hv_at_fast / hv_tlbi_vae1is_fast / hv_ttbr0_fast:
     return 0 if handled in place, 1 for full helper.
   - hv_svc_fast / hv_eret_fast: return target block host PC on IJC hit, NULL for full helper. */
int hv_cntv_tval_fast(HvCpu *cpu, uint64_t val);
int hv_at_fast(HvCpu *cpu, uint64_t va, uint32_t op2);
int hv_tlbi_vae1is_fast(HvCpu *cpu, uint64_t xt, const struct HvHelperInfo *info);
int hv_tlbi_rvale1is_fast(HvCpu *cpu, uint64_t xt, const struct HvHelperInfo *info);
int hv_ttbr0_fast(HvCpu *cpu, uint64_t val);
uint64_t hv_gic_iar_fast(HvCpu *cpu, uint32_t grp);
int hv_gic_eoir_fast(HvCpu *cpu, uint64_t val, uint32_t grp);
int hv_gic_sgi_fast(HvCpu *cpu, uint64_t val);
void *hv_svc_fast(HvCpu *cpu, const struct HvHelperInfo *info);
void *hv_eret_fast(HvCpu *cpu);

#endif
