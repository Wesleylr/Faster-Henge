// Stage 1 walker: granules, block sizes, TTBR0/TTBR1, TBI, permissions and
// fault codes, checked directly against hv_mmu_walk.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "machine.h"
#include "mmu.h"
#include "sysreg.h"

#define PT_PA 0x80000000ull
#define PT_SIZE (1u << 22)

static uint8_t *pt;
static uint64_t pt_next;
static int failures, checks;

static uint64_t *host(uint64_t pa) {
    return (uint64_t *)(pt + (pa - PT_PA));
}

static uint64_t alloc_table(void) {
    uint64_t pa = PT_PA + pt_next;
    pt_next += 65536; /* big enough and aligned for any granule */
    memset(host(pa), 0, 65536);
    return pa;
}

/* Install a leaf for va at `leaf_level`, creating tables from the start level. */
static uint64_t *map(uint64_t root, int g, int inputsize, uint64_t va, int leaf_level, uint64_t desc,
                     uint64_t table_bits) {
    int stride = g - 3;
    int levels = (inputsize - g + stride - 1) / stride;
    uint64_t table = root;
    for (int level = 4 - levels;; level++) {
        int shift = g + stride * (3 - level);
        int idx_bits = level == 4 - levels ? inputsize - shift : stride;
        uint64_t *e = &host(table)[(va >> shift) & ((1ull << idx_bits) - 1)];
        if (level == leaf_level) {
            *e = desc;
            return e;
        }
        if (!(*e & 1)) *e = alloc_table() | 3 | table_bits;
        table = *e & 0x0000fffffffff000ull & ~((1ull << g) - 1);
    }
}

#define AF (1ull << 10)
#define PAGE 3ull
#define BLOCK 1ull
#define AP(x) ((uint64_t)(x) << 6)
#define PXN (1ull << 53)
#define UXN (1ull << 54)

static void expect(const char *what, HvCpu *cpu, uint64_t va, HvAccess acc, int el, uint64_t want_pa, uint32_t want_fsc) {
    HvWalk w;
    hv_mmu_walk(cpu, va, acc, el, &w);
    checks++;
    if (w.fsc != want_fsc || (!want_fsc && w.pa != want_pa)) {
        printf("  FAIL %s: va %llx -> pa %llx fsc %02x, expected pa %llx fsc %02x\n", what, (unsigned long long)va,
               (unsigned long long)w.pa, w.fsc, (unsigned long long)want_pa, want_fsc);
        failures++;
    }
}

int main(void) {
    static HvMachine m;
    static HvCpu cpu;
    hv_machine_init(&m, 1 << 20);
    pt = aligned_alloc(65536, PT_SIZE);
    hv_machine_add_ram(&m, PT_PA, PT_SIZE, pt, 0);
    hv_cpu_reset(&cpu, &m);

    expect("mmu off", &cpu, 0x12345678, HV_ACC_WRITE, 1, 0x12345678, 0);

    /* 16 KB granule, 48-bit TTBR0 (four levels), 39-bit TTBR1 (three levels). */
    uint64_t r0 = alloc_table(), r1 = alloc_table();
    cpu.ttbr0_el1 = r0 | 0x1234ull << 48; /* an ASID must not leak into the table address */
    cpu.ttbr1_el1 = r1;
    cpu.mair_el1 = 0x00ff;
    cpu.tcr_el1 = 16 | 2u << 14 | 25u << 16 | 1u << 30 | 5ull << 32 | 1ull << 37; /* T0SZ 16, TG0 16K, T1SZ 25, TG1 16K, TBI0 */
    cpu.sctlr_el1 |= 1;

    map(r0, 14, 48, 0x100004000, 3, 0x40008000 | PAGE | AF | AP(0), 0);
    expect("16K page", &cpu, 0x100004abc, HV_ACC_READ, 1, 0x40008abc, 0);
    expect("16K page, next page unmapped", &cpu, 0x100008000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(3));
    expect("16K, no level 1 table", &cpu, 0x7f0000000000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(1));
    expect("16K, VA above T0SZ", &cpu, 0x0001000000000000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(0));
    expect("TBI0 ignores the top byte", &cpu, 0x5a00000100004010, HV_ACC_READ, 1, 0x40008010, 0);
    cpu.tcr_el1 &= ~(1ull << 37);
    expect("without TBI0 a tag faults", &cpu, 0x5a00000100004010, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(0));
    cpu.tcr_el1 |= 1ull << 37;

    map(r0, 14, 48, 0x200000000, 2, 0x82000000 | BLOCK | AF, 0);
    expect("16K: 32 MB block", &cpu, 0x201234560, HV_ACC_WRITE, 1, 0x83234560, 0);
    map(r0, 14, 48, 0x300000000, 3, 0x40010000 | PAGE, 0);
    expect("access flag clear", &cpu, 0x300000000, HV_ACC_READ, 1, 0, HV_FSC_ACCESS(3));

    /* Permissions. */
    map(r0, 14, 48, 0x100010000, 3, 0x40010000 | PAGE | AF | AP(2), 0); /* EL1 RO */
    expect("EL1 RO: read", &cpu, 0x100010000, HV_ACC_READ, 1, 0x40010000, 0);
    expect("EL1 RO: write", &cpu, 0x100010000, HV_ACC_WRITE, 1, 0, HV_FSC_PERMISSION(3));
    expect("EL1 only: EL0 read", &cpu, 0x100004000, HV_ACC_READ, 0, 0, HV_FSC_PERMISSION(3));
    map(r0, 14, 48, 0x100014000, 3, 0x40014000 | PAGE | AF | AP(1), 0); /* EL0 and EL1 RW */
    expect("EL0 RW: EL0 write", &cpu, 0x100014000, HV_ACC_WRITE, 0, 0x40014000, 0);
    expect("EL0 RW: EL1 cannot execute", &cpu, 0x100014000, HV_ACC_EXEC, 1, 0, HV_FSC_PERMISSION(3));
    expect("EL0 RW: EL0 executes", &cpu, 0x100014000, HV_ACC_EXEC, 0, 0x40014000, 0);
    cpu.pstate_extra |= HV_PSTATE_PAN;
    expect("PAN: EL1 read of an EL0 page", &cpu, 0x100014000, HV_ACC_READ, 1, 0, HV_FSC_PERMISSION(3));
    expect("PAN: EL1 page unaffected", &cpu, 0x100004000, HV_ACC_READ, 1, 0x40008000, 0);
    expect("PAN: LDTR uses EL0 rights", &cpu, 0x100014000, HV_ACC_READ, 0, 0x40014000, 0);
    cpu.pstate_extra &= ~(uint64_t)HV_PSTATE_PAN;
    map(r0, 14, 48, 0x100018000, 3, 0x40018000 | PAGE | AF | AP(3) | UXN, 0); /* RO both, EL0 XN */
    expect("UXN: EL0 exec", &cpu, 0x100018000, HV_ACC_EXEC, 0, 0, HV_FSC_PERMISSION(3));
    expect("UXN: EL1 exec", &cpu, 0x100018000, HV_ACC_EXEC, 1, 0x40018000, 0);
    map(r0, 14, 48, 0x10001c000, 3, 0x4001c000 | PAGE | AF | PXN, 0);
    expect("PXN: EL1 exec", &cpu, 0x10001c000, HV_ACC_EXEC, 1, 0, HV_FSC_PERMISSION(3));
    cpu.sctlr_el1 |= 1u << 19;
    expect("WXN: writable is not executable", &cpu, 0x100004000, HV_ACC_EXEC, 1, 0, HV_FSC_PERMISSION(3));
    cpu.sctlr_el1 &= ~(1ull << 19);
    expect("no WXN: executable", &cpu, 0x100004000, HV_ACC_EXEC, 1, 0x40008000, 0);

    /* APTable on a new level 1 table: bit 61 = no EL0, bit 62 = no writes. */
    map(r0, 14, 48, 0x500000000000, 3, 0x40020000 | PAGE | AF | AP(1), 1ull << 61);
    expect("APTable no-EL0", &cpu, 0x500000000000, HV_ACC_READ, 0, 0, HV_FSC_PERMISSION(3));
    map(r0, 14, 48, 0x600000000000, 3, 0x40024000 | PAGE | AF | AP(0), 1ull << 62);
    expect("APTable read-only", &cpu, 0x600000000000, HV_ACC_WRITE, 1, 0, HV_FSC_PERMISSION(3));
    expect("APTable read-only: read", &cpu, 0x600000000000, HV_ACC_READ, 1, 0x40024000, 0);

    /* TTBR1, 39-bit: starts at level 1. */
    map(r1, 14, 39, 0xffffffc012340000, 3, 0x40028000 | PAGE | AF, 0);
    expect("TTBR1 page", &cpu, 0xffffffc012343210, HV_ACC_READ, 1, 0x4002b210, 0);
    expect("TTBR1: hole between ranges", &cpu, 0xffff000012340000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(0));
    cpu.tcr_el1 |= 1u << 23;
    expect("EPD1 disables TTBR1 walks", &cpu, 0xffffffc012343210, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(0));
    cpu.tcr_el1 &= ~(1ull << 23);

    /* The TLB only takes 16 KB or larger mappings. */
    uint64_t pa;
    hv_tlb_flush(&cpu);
    hv_mmu_access(&cpu, 0x100004000, HV_ACC_READ, 1, &pa);
    checks++;
    /* 0x40008000 is not RAM here, so nothing may be filled */
    if ((*hv_tlb_ent(&cpu, (0x100004000 >> 14) & (HV_TLB_SIZE - 1), 1)).read_tag != HV_TLB_INVALID) {
        printf("  FAIL TLB filled for non-RAM\n");
        failures++;
    }

    /* 4 KB granule, 39-bit TTBR0 (levels 1-3): pages, 2 MB and 1 GB blocks. */
    pt_next = 2 * 65536;
    uint64_t r4 = alloc_table();
    cpu.ttbr0_el1 = r4;
    cpu.tcr_el1 = 25 | 0u << 14 | 1u << 23 | 5ull << 32;
    map(r4, 12, 39, 0x12345000, 3, 0x40001000 | PAGE | AF, 0);
    expect("4K page", &cpu, 0x12345678, HV_ACC_READ, 1, 0x40001678, 0);
    map(r4, 12, 39, 0x40200000, 2, 0x80400000 | BLOCK | AF, 0);
    expect("4K: 2 MB block", &cpu, 0x40212345, HV_ACC_READ, 1, 0x80412345, 0);
    map(r4, 12, 39, 0x4000000000 - 0x40000000, 1, 0xc0000000 | BLOCK | AF, 0);
    expect("4K: 1 GB block", &cpu, 0x3fc0123456, HV_ACC_READ, 1, 0xc0123456, 0);
    hv_tlb_flush(&cpu);
    hv_mmu_access(&cpu, 0x12345678, HV_ACC_READ, 1, &pa);
    checks++;
    if ((*hv_tlb_ent(&cpu, (0x12345678 >> 14) & (HV_TLB_SIZE - 1), 1)).read_tag != HV_TLB_INVALID) {
        printf("  FAIL a 4K mapping went into the 16K TLB\n");
        failures++;
    }

    /* 64 KB granule, 42-bit TTBR0 (levels 2-3): pages and 512 MB blocks. */
    uint64_t r6 = alloc_table();
    cpu.ttbr0_el1 = r6;
    cpu.tcr_el1 = 22 | 1u << 14 | 1u << 23 | 5ull << 32;
    map(r6, 16, 42, 0x123450000, 3, 0x40050000 | PAGE | AF, 0);
    expect("64K page", &cpu, 0x12345abcd, HV_ACC_READ, 1, 0x4005abcd, 0);
    map(r6, 16, 42, 0x200000000, 2, 0x60000000 | BLOCK | AF, 0);
    expect("64K: 512 MB block", &cpu, 0x21234abcd, HV_ACC_READ, 1, 0x7234abcd, 0);
    map(r6, 16, 42, 0x300000000, 3, 0x40060000 | BLOCK | AF, 0);
    expect("block descriptor at level 3 is invalid", &cpu, 0x300000000, HV_ACC_READ, 1, 0, HV_FSC_TRANSLATION(3));

    /* TLBI RVAE1IS: 6 pages of 16 KB from the base drop, the ones after stay; also for a kernel range. */
    {
        static const uint64_t bases[2] = {0x100000000ull, 0xfffffe0012340000ull};
        for (int b = 0; b < 2; b++) {
            hv_tlb_flush(&cpu);
            int table = (bases[b] >> 55) & 1 ? 1 : 0;
            for (int k = 0; k < 8; k++) {
                uint64_t va = bases[b] + ((uint64_t)k << 14);
                HvTlbEntry *t = &(*hv_tlb_ent(&cpu, (va >> 14) & (HV_TLB_SIZE - 1), table));
                t->read_tag = va - HV_TLB_ADJ;
                t->addend = 0;
            }
            cpu.el = 1;
            cpu.x[1] = 5ull << 48 | 2ull << 46 | 0ull << 44 | 2ull << 39 | ((bases[b] >> 14) & 0x1fffffffffull);
            hv_sysreg_sys(&cpu, 0xd5088221u, 0); /* tlbi rvae1is, x1 */
            for (int k = 0; k < 8; k++) {
                uint64_t va = bases[b] + ((uint64_t)k << 14);
                int dropped = (*hv_tlb_ent(&cpu, (va >> 14) & (HV_TLB_SIZE - 1), table)).read_tag == HV_TLB_INVALID;
                checks++;
                if (dropped != (k < 6)) {
                    printf("  FAIL range TLBI, base %llx page %d: %s\n", (unsigned long long)bases[b], k,
                           dropped ? "dropped" : "kept");
                    failures++;
                }
            }
        }
    }

    /* A big kernel-range TLBI drops the kernel pages in the range and keeps the rest, the processes' entries included
       (it used to flush everything). 512 pages goes page by page, 6144 pages by a scan. */
    {
        static const struct { uint32_t scale, num, pages; } ranges[2] = {{1, 7, 512}, {2, 2, 6144}};
        const uint64_t base = 0xfffffe0040000000ull;
        for (int r = 0; r < 2; r++) {
            hv_tlb_flush(&cpu);
            const int32_t ks[6] = {0, 1, (int32_t)ranges[r].pages / 2, (int32_t)ranges[r].pages - 1, (int32_t)ranges[r].pages, (int32_t)ranges[r].pages + 300};
            for (int k = 0; k < 6; k++) {
                uint64_t va = base + ((uint64_t)ks[k] << 14);
                HvTlbEntry *t = hv_tlb_ent(&cpu, (va >> 14) & (HV_TLB_SIZE - 1), 1);
                t->read_tag = va - HV_TLB_ADJ;
                t->addend = 0;
            }
            uint64_t uva = 0x100000000ull + ((uint64_t)7000 << 14); /* a process's page, in a slot outside the range's */
            HvTlbEntry *u = hv_tlb_ent(&cpu, (uva >> 14) & (HV_TLB_SIZE - 1), 0);
            u->read_tag = uva - HV_TLB_ADJ;
            u->addend = 0;
            cpu.el = 1;
            cpu.x[1] = 0ull << 48 | 2ull << 46 | (uint64_t)ranges[r].scale << 44 | (uint64_t)ranges[r].num << 39 | ((base >> 14) & 0x1fffffffffull);
            hv_sysreg_sys(&cpu, 0xd5088221u, 0); /* tlbi rvae1is, x1 */
            for (int k = 0; k < 6; k++) {
                uint64_t va = base + ((uint64_t)ks[k] << 14);
                int dropped = hv_tlb_ent(&cpu, (va >> 14) & (HV_TLB_SIZE - 1), 1)->read_tag == HV_TLB_INVALID;
                checks++;
                if (dropped != (ks[k] < (int32_t)ranges[r].pages)) {
                    printf("  FAIL big kernel range %u pages, page %d: %s\n", ranges[r].pages, ks[k], dropped ? "dropped" : "kept");
                    failures++;
                }
            }
            checks++;
            if (hv_tlb_ent(&cpu, (uva >> 14) & (HV_TLB_SIZE - 1), 0)->read_tag == HV_TLB_INVALID) {
                printf("  FAIL big kernel range %u pages dropped a process's entry\n", ranges[r].pages);
                failures++;
            }
        }
    }

    /* A TLBI by VA and ASID forgets the indirect-branch cache entries of that page
       for that address space, and nothing else. Entries are filled the way the dispatcher does it. */
    {
        hv_cpu_reset(&cpu, &m);
        cpu.tcr_el1 = 0;
        cpu.ttbr0_el1 = 7ull << 48;
        hv_ijc_switch(&cpu);
        uint64_t salt = cpu.ijc_salt[0];
        static const uint64_t vas[3] = {0x100004010ull, 0x100007ffcull, 0x100008010ull}; /* page P twice, then page Q */
        uint64_t *ents[3];
        static HvBlock fake[3];
        for (int i = 0; i < 3; i++) {
            fake[i] = (HvBlock){.va = vas[i], .flags = 0, .code_off = 0x1234};
            hv_ijc_fill(&cpu, &fake[i]);
            ents[i] = m.percpu[0].ijc + (size_t)hv_ijc_index(vas[i] ^ salt) * 2;
        }
        hv_tlb_flush_va_asid(&cpu, 0x100004000ull, 7);
        int want[3] = {0, 0, 1};
        for (int i = 0; i < 3; i++) {
            checks++;
            if ((ents[i][0] != 0) != want[i]) {
                printf("  FAIL branch cache after TLBI of page P: entry %d %s\n", i, ents[i][0] ? "kept" : "dropped");
                failures++;
            }
        }
        /* Another address space's TLBI of page Q leaves this one's entry alone. */
        hv_tlb_flush_va_asid(&cpu, 0x100008000ull, 9);
        checks++;
        if (!ents[2][0]) {
            printf("  FAIL another ASID's TLBI dropped our entry\n");
            failures++;
        }
        hv_tlb_flush_va_asid(&cpu, 0x100008000ull, -1); /* all address spaces */
        checks++;
        uint64_t now = vas[2] ^ cpu.ijc_salt[0]; /* what a lookup would compare against now */
        if (m.percpu[0].ijc[(size_t)hv_ijc_index(now) * 2] == now) {
            printf("  FAIL an all-ASID TLBI kept the entry\n");
            failures++;
        }
    }

    /* A big range TLBI (128 MB) of one address space: only the cached targets in it go, found through the 32 MB chunks
       that hold any; the address space keeps its id (and so its other targets). */
    {
        hv_cpu_reset(&cpu, &m);
        cpu.tcr_el1 = 0;
        cpu.ttbr0_el1 = 7ull << 48;
        hv_ijc_switch(&cpu);
        uint64_t salt = cpu.ijc_salt[0];
        uint16_t cid = cpu.asid_cid[7];
        static const uint64_t vas[2] = {0x203004010ull, 0x210000020ull}; /* in the range (its 3rd chunk), past it */
        uint64_t *ents[2];
        static HvBlock fake[2];
        for (int i = 0; i < 2; i++) {
            fake[i] = (HvBlock){.va = vas[i], .flags = 0, .code_off = 0x1234};
            hv_ijc_fill(&cpu, &fake[i]);
            ents[i] = m.percpu[0].ijc + (size_t)hv_ijc_index(vas[i] ^ salt) * 2;
        }
        hv_ijc_drop_range(&cpu, 0x200000000ull, 128ull << 20, 7);
        checks += 3;
        if (ents[0][0] == (vas[0] ^ salt)) printf("  FAIL big range kept a target in it\n"), failures++;
        if (ents[1][0] != (vas[1] ^ salt)) printf("  FAIL big range dropped a target past it\n"), failures++;
        if (cpu.asid_cid[7] != cid) printf("  FAIL big range dropped the whole address space\n"), failures++;
    }

    /* A code change drops the cached branch targets into its page (HV_IJC_PAGES): noted under one VA page when they
       were cached, just that page's; noted under none, none (only the return predictions); under several, all. */
    {
        hv_cpu_reset(&cpu, &m);
        cpu.tcr_el1 = 0;
        cpu.ttbr0_el1 = 7ull << 48;
        hv_ijc_switch(&cpu);
        HvCpu *self = hv_self;
        hv_self = &cpu;
        int knob = hv_knob[HV_K_IJCPAGES];
        hv_knob[HV_K_IJCPAGES] = 1;
        HvRam *r = &m.ram[0];
        const uint64_t P = 0x100004000ull, Q = 0x100008000ull;
        static HvBlock fb[2];
        struct { uint64_t note; int p_kept, q_kept; const char *what; } cases[] = {
            {P | 2, 0, 1, "noted at P"}, {0, 1, 1, "noted nowhere"}, {~0ull, 0, 0, "noted at several"}};
        for (int c = 0; c < 3; c++) {
            uint64_t salt = cpu.ijc_salt[0];
            uint64_t *ents[2];
            for (int i = 0; i < 2; i++) {
                fb[i] = (HvBlock){.va = (i ? Q + 0x20 : P + 0x10), .flags = 0, .code_off = 0x1234};
                hv_ijc_fill(&cpu, &fb[i]);
                ents[i] = m.percpu[0].ijc + (size_t)hv_ijc_index(fb[i].va ^ salt) * 2;
            }
            r->code_pages[10] = 1;
            r->ijc_va[10] = cases[c].note;
            hv_invalidate_code(&m, r->pa + (10ull << 14));
            for (int i = 0; i < 2; i++) {
                int kept = ents[i][0] == (fb[i].va ^ salt) && cpu.ijc_salt[0] == salt;
                checks++;
                if (kept != (i ? cases[c].q_kept : cases[c].p_kept)) {
                    printf("  FAIL code change %s: the target in %s %s\n", cases[c].what, i ? "Q" : "P", kept ? "kept" : "dropped");
                    failures++;
                }
            }
            checks++;
            if (r->ijc_va[10] != 0) printf("  FAIL code change left the page's note\n"), failures++;
        }
        hv_knob[HV_K_IJCPAGES] = knob;
        hv_self = self;
    }

    /* A code change unchains the exits from other pages chained into its page, and only those: each page's are a list
       (HvRam.xhead through slot_xnext), as chain() in dispatch.c makes it. */
    {
        HvRam *r = &m.ram[0];
        uint32_t base = m.nslots + 16, pages[4] = {10, 11, 10, 10}, n0 = m.nxchained;
        for (uint32_t i = 0; i < 4; i++) {
            uint32_t idx = base + i, pg = pages[i];
            m.slots[idx] = 0x1000 + i;
            checks++;
            if (hv_jit_metadata_set(&m, &m.slot_site, idx, NULL) != 0) {
                printf("  FAIL cannot clear the chain site\n");
                failures++;
            }
            if (hv_xslot_set_xa(&m, idx, 1) != 0) {
                printf("  FAIL cannot allocate xslot\n");
                failures++;
            }
            uint32_t xid = 0;
            HvXSlot *xs = hv_xslot_find_locked(&m, idx, &xid);
            if (!xs) {
                printf("  FAIL missing xslot\n");
                failures++;
                continue;
            }
            xs->xpa = (r->pa + ((uint64_t)pg << 14)) | 1;
            hv_xslot_xlist_push(&m, hv_xslot_is_young(&m, idx),
                                (hv_xslot_is_young(&m, idx) && r->young_xhead) ? &r->young_xhead[pg] : &r->xhead[pg],
                                (hv_xslot_is_young(&m, idx) && r->young_xhead) ? &m.nyoung_xchained : &m.nxchained,
                                xid, xs);
        }
        r->code_pages[10] = 1;
        hv_invalidate_code(&m, r->pa + (10ull << 14) + 0x40);
        for (uint32_t i = 0; i < 4; i++) {
            HvXSlot *xs = hv_xslot_find_locked(&m, base + i, NULL);
            int gone = m.slots[base + i] == 0 && xs && xs->xpa == 0;
            checks++;
            if (gone != (pages[i] == 10)) printf("  FAIL code change %s an exit chained into page %u\n", gone ? "unchained" : "kept", pages[i]), failures++;
        }
        checks += 3;
        if (r->xhead[10]) printf("  FAIL the changed page's list is not empty\n"), failures++;
        uint32_t want_xid = 0;
        if (!hv_xslot_find_locked(&m, base + 1, &want_xid) || r->xhead[11] != want_xid + 1)
            printf("  FAIL the other page's list changed\n"), failures++;
        if (m.nxchained != n0 + 1) printf("  FAIL chained count %u, want %u\n", m.nxchained, n0 + 1), failures++;
        r->code_pages[11] = 1;
        hv_invalidate_code(&m, r->pa + (11ull << 14));
        checks++;
        if (m.slots[base + 1] || r->xhead[11] || m.nxchained != n0) printf("  FAIL the second page's exit stayed chained\n"), failures++;
    }

    /* Another CPU's big range TLBI (64 user pages of ASID 5: over the 32 done from here by default). With HV_RANGE_DROP it is done from here in one pass:
       the second CPU's TLB slots and stashed entries in the range go, the rest stay, nothing is queued for it.
       Without, it is queued for that CPU to do (as before) and only happens when it does. */
    {
        static HvCpu cpu2;
        hv_cpu_reset_index(&cpu2, &m, 1);
        cpu2.sctlr_el1 = cpu.sctlr_el1, cpu2.tcr_el1 = cpu.tcr_el1, cpu2.mair_el1 = cpu.mair_el1;
        cpu2.ttbr0_el1 = 5ull << 48 | (cpu.ttbr0_el1 & 0x0000fffffffffffeull); /* running ASID 5: its live entries are that one's */
        HvPerCpu *p2 = cpu2.pc_state;
        const uint64_t base = 0x100000000ull;
        const int32_t ks[6] = {0, 1, 32, 63, 64, 100};
        for (int knob = 1; knob >= 0; knob--) {
            hv_knob[HV_K_RANGEDROP] = knob ? 1024 : 0;
            hv_tlb_flush(&cpu2);
            for (int k = 0; k < 6; k++) {
                uint64_t va = base + ((uint64_t)ks[k] << 14);
                HvTlbEntry *t = hv_tlb_ent(&cpu2, (va >> 14) & (HV_TLB_SIZE - 1), 0);
                t->read_tag = va - HV_TLB_ADJ;
                t->addend = 0;
            }
            /* a stashed (switched-out) address space of ASID 5: one page inside the range, one past it */
            HvTlbStash *st = &p2->stash[0];
            st->ttbr0 = 5ull << 48 | 0x4000;
            st->saved_gen = st->gen;
            st->n = 2;
            p2->stash_active |= 1ull;
            st->ent[0] = (HvTlbEntry){.read_tag = base + (40ull << 14) - HV_TLB_ADJ, .write_tag = HV_TLB_INVALID, .exec_tag = HV_TLB_INVALID};
            st->ent[1] = (HvTlbEntry){.read_tag = base + (200ull << 14) - HV_TLB_ADJ, .write_tag = HV_TLB_INVALID, .exec_tag = HV_TLB_INVALID};
            p2->nreq = 0, p2->req_flags = 0;
            cpu.el = 1;
            cpu.x[1] = 5ull << 48 | 2ull << 46 | 0ull << 44 | 31ull << 39 | ((base >> 14) & 0x1fffffffffull); /* (31+1) << 1 = 64 pages */
            hv_sysreg_sys(&cpu, 0xd5088221u, 0); /* tlbi rvae1is, x1 */
            int queued = p2->nreq != 0 || p2->req_flags != 0;
            checks++;
            if (queued == knob) {
                printf("  FAIL remote range, HV_RANGE_DROP %d: %s\n", knob ? 1024 : 0, queued ? "queued for the other CPU" : "not queued");
                failures++;
            }
            if (!knob) hv_cpu_process_requests(&cpu2); /* what it does when it next runs */
            for (int k = 0; k < 6; k++) {
                uint64_t va = base + ((uint64_t)ks[k] << 14);
                int dropped = hv_tlb_ent(&cpu2, (va >> 14) & (HV_TLB_SIZE - 1), 0)->read_tag == HV_TLB_INVALID;
                checks++;
                if (dropped != (ks[k] < 64)) {
                    printf("  FAIL remote range (knob %d), page %d: %s\n", knob, ks[k], dropped ? "dropped" : "kept");
                    failures++;
                }
            }
            if (knob) { /* the stash is the dropping CPU's job only on this path; the target's own TLBI handles it otherwise */
                checks += 2;
                if (st->ent[0].read_tag != HV_TLB_INVALID) printf("  FAIL remote range kept a stashed page in the range\n"), failures++;
                if (st->ent[1].read_tag == HV_TLB_INVALID) printf("  FAIL remote range dropped a stashed page past the range\n"), failures++;
            }
            st->ttbr0 = 0, st->n = 0;
            p2->stash_active &= ~1ull;
        }
        hv_knob[HV_K_RANGEDROP] = 0;
        /* A target in the middle of a page walk (of a page in the range): raced, so it is queued instead. */
        hv_tlb_flush(&cpu2);
        p2->walk_page[(p2->walk_seq >> 1) & (sizeof p2->walk_page / sizeof p2->walk_page[0] - 1)] = base + (3ull << 14);
        __atomic_store_n(&p2->walk_seq, p2->walk_seq | 1, __ATOMIC_SEQ_CST);
        checks++;
        if (hv_tlbi_drop_remote_range(&cpu2, base, 64, 5) != 0) printf("  FAIL remote range ignored a page walk in progress\n"), failures++;
        __atomic_store_n(&p2->walk_seq, p2->walk_seq + 1, __ATOMIC_SEQ_CST);
    }

    /* HV_WALK_LOG: a drop races only a walk of one of its pages, or a process switch's (any page); a walk of another
       page is let through. Walks under way, set up as walk_begin does (the page logged, then walk_seq odd). */
    {
        static HvCpu cpu3;
        hv_cpu_reset_index(&cpu3, &m, 1);
        HvPerCpu *p3 = cpu3.pc_state;
        const uint64_t P = 0x100004000ull, Q = 0x100008000ull;
        struct { const char *what; uint64_t walked; int knob, range, want; } cases[] = {
            {"a walk of another page", Q, 1, 0, 1},       {"a walk of the page", P + 0x10, 1, 0, 0},
            {"a process switch", ~0ull, 1, 0, 0},         {"a walk of another page, knob off", Q, 0, 0, 0},
            {"a range with the walked page in it", Q, 1, 1, 0}, {"a range without it", Q + (8ull << 14), 1, 1, 1},
            {"a tagged walk of another page", 0x5a00000000000000ull | Q, 1, 0, 1},
            {"a tagged walk of the page", 0x5a00000000000000ull | P, 1, 0, 0},
        };
        for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
            hv_knob[HV_K_WALKLOG] = cases[c].knob;
            uint32_t seq = __atomic_load_n(&p3->walk_seq, __ATOMIC_SEQ_CST) & ~1u;
            uint64_t pg = cases[c].walked == ~0ull ? ~0ull : cases[c].walked & 0x00ffffffffffc000ull;
            p3->walk_page[(seq >> 1) & (sizeof p3->walk_page / sizeof p3->walk_page[0] - 1)] = pg;
            __atomic_store_n(&p3->walk_seq, seq + 1, __ATOMIC_SEQ_CST);
            int r = cases[c].range ? hv_tlbi_drop_remote_range(&cpu3, P, 2, 5) : hv_tlbi_drop_remote_va(&cpu3, P, 5);
            __atomic_store_n(&p3->walk_seq, seq + 2, __ATOMIC_SEQ_CST);
            checks++;
            if ((r == 1) != cases[c].want) {
                printf("  FAIL remote drop during %s: %s\n", cases[c].what, r == 1 ? "done" : "raced");
                failures++;
            }
        }
        hv_knob[HV_K_WALKLOG] = 1;
    }

    /* The stash holds each slot once. A page refilled between switches names its
       slot in the fill log again; the save replaces the entry it already has with
       the fill that is live, instead of adding a copy. A log past its cap -- the
       scan's case -- saves what the tables hold instead of nothing. A page-precise
       stash drop (the range TLBI's pass) takes just its pages from a stashed
       space, and hv_tlb_flush_va_asid takes none: its callers scope the stash. */
    {
        HvRam *ram = &m.ram[0];
        uint64_t a = (13ull << 48) | PT_PA, b = (14ull << 48) | PT_PA;
        hv_cpu_reset(&cpu, &m);
        cpu.ttbr0_el1 = a;
        const uint64_t v[3] = {0x120000000ull, 0x121000000ull, 0x122000000ull};
        uint32_t code[3];
        const uint64_t second = (uintptr_t)(ram->host + (5 << HV_TLB_PAGE_BITS)) - v[0];
        for (int i = 0; i < 3; i++) {
            code[i] = hv_tlb_code((v[i] >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 0);
            HvTlbEntry *e = &cpu.tlb[code[i]];
            e->read_tag = e->write_tag = v[i] - HV_TLB_ADJ;
            e->addend = (int64_t)((uintptr_t)(ram->host + ((i + 2) << HV_TLB_PAGE_BITS)) - v[i]);
        }
        cpu.user_fills[cpu.nuser_fills++] = code[0]; /* filled, then refilled: the log names it twice */
        cpu.user_fills[cpu.nuser_fills++] = code[0];
        cpu.tlb[code[0]].addend = (int64_t)second;
        cpu.user_fills[cpu.nuser_fills++] = code[1];
        cpu.user_fills[cpu.nuser_fills++] = code[2];
        hv_tlb_switch_user(&cpu, a, b);
        const HvTlbStash *st = NULL;
        for (int i = 0; i < HV_STASHES; i++)
            if (cpu.pc_state->stash[i].ttbr0 == a) st = &cpu.pc_state->stash[i];
        checks++;
        if (!st || st->n != 3)
            printf("  FAIL a refilled slot took %s in the stash\n", !st ? "no stash" : "a second copy"), failures++;
        else {
            checks++;
            if (st->ent[0].addend != (int64_t)second)
                printf("  FAIL a refilled slot kept an older fill's mapping\n"), failures++;
        }
        cpu.ttbr0_el1 = a;
        hv_tlb_switch_user(&cpu, b, a);
        checks++;
        if (cpu.tlb[code[0]].addend != (int64_t)second)
            printf("  FAIL the restored slot is not the last fill\n"), failures++;
        for (int i = 1; i < 3; i++) {
            checks++;
            if (cpu.tlb[code[i]].read_tag != v[i] - HV_TLB_ADJ)
                printf("  FAIL page %d did not come back\n", i), failures++;
        }
        /* A log past its cap: the scan decides what is live, and saves it. */
        hv_cpu_reset(&cpu, &m);
        cpu.ttbr0_el1 = a;
        for (int i = 0; i < 3; i++) {
            HvTlbEntry *e = &cpu.tlb[code[i]];
            e->read_tag = e->write_tag = v[i] - HV_TLB_ADJ;
            e->addend = (int64_t)((uintptr_t)(ram->host + ((i + 2) << HV_TLB_PAGE_BITS)) - v[i]);
        }
        cpu.user_fills[0] = code[1];
        cpu.nuser_fills = HV_USER_FILLS + 1; /* the overflow marker: the scan decides */
        hv_tlb_switch_user(&cpu, a, b);
        st = NULL;
        for (int i = 0; i < HV_STASHES; i++)
            if (cpu.pc_state->stash[i].ttbr0 == a) st = &cpu.pc_state->stash[i];
        checks++;
        if (!st || st->n != 3)
            printf("  FAIL the scan's save %s\n", !st ? "found no stash" : "kept the wrong count"), failures++;
        /* One page of the stashed space goes (the range's pass); a single page's
           flush_va_asid takes none of it; the rest come back. */
        hv_tlb_stash_drop_range(&cpu, v[1], 1, 13);
        checks++;
        if (!st || st->n != 3) printf("  FAIL the stash drop changed the count\n"), failures++;
        else {
            int gone = -1;
            for (uint32_t j = 0; j < st->n; j++)
                if (st->ent[j].read_tag == HV_TLB_INVALID && st->ent[j].write_tag == HV_TLB_INVALID &&
                    st->ent[j].exec_tag == HV_TLB_INVALID)
                    gone = (int)j;
            checks++;
            if (gone < 0 || st->slot[gone] != code[1])
                printf("  FAIL the range's page did not go from the stash\n"), failures++;
            checks++;
            int kept = 0;
            for (uint32_t j = 0; j < st->n; j++)
                if ((int)j != gone && st->ent[j].read_tag != HV_TLB_INVALID) kept++;
            if (kept != 2) printf("  FAIL the range's drop took %d other entries\n", 2 - kept), failures++;
        }
        hv_tlb_flush_va_asid(&cpu, v[2], 13);
        checks++;
        int still = 0;
        for (uint32_t j = 0; j < st->n; j++)
            if (st->ent[j].read_tag != HV_TLB_INVALID) still++;
        if (still != 2) printf("  FAIL flush_va_asid took %d stash entries\n", 2 - still), failures++;
        cpu.ttbr0_el1 = a;
        hv_tlb_switch_user(&cpu, b, a);
        checks++;
        if (cpu.tlb[code[1]].read_tag != HV_TLB_INVALID)
            printf("  FAIL the dropped page came back from the stash\n"), failures++;
        for (int i = 0; i < 3; i++) {
            if (i == 1) continue;
            checks++;
            if (cpu.tlb[code[i]].read_tag != v[i] - HV_TLB_ADJ)
                printf("  FAIL page %d did not come back after the drop\n", i), failures++;
        }
    }

    /* HV_SHARED_KEEP: a process switch keeps user entries live in a 32 MB chunk that both address spaces reach through
       the same level 2 entry (xnu's nested shared region), and only there. 16 KB granule, 47-bit user VAs. */
    {
        static HvCpu c4;
        hv_cpu_reset_index(&c4, &m, 2);
        c4.sctlr_el1 = 1, c4.mair_el1 = 0x00ff;
        c4.tcr_el1 = 17 | 2u << 14 | 25u << 16 | 1u << 30 | 1u << 23 | 5ull << 32;
        uint64_t ra = alloc_table(), rb = alloc_table();
        const uint64_t leaf = PT_PA + PT_SIZE - 0x4000; /* RAM, so the TLB takes it */
        const uint64_t shared = 0x180004000ull, other = 0x182004000ull, priv = 0x100008000ull; /* TLB slots 1, 2049, 2 */
        map(ra, 14, 47, shared, 3, leaf | PAGE | AF | AP(1), 0);
        map(ra, 14, 47, other, 3, leaf | PAGE | AF | AP(1), 0);
        map(ra, 14, 47, priv, 3, leaf | PAGE | AF | AP(1), 0);
        map(rb, 14, 47, other, 3, leaf | PAGE | AF | AP(1), 0); /* the same page, through B's own level 3 table */
        map(rb, 14, 47, priv, 3, leaf | PAGE | AF | AP(1), 0);
        /* B's level 2 entry for the shared chunk: a copy of A's, so the same level 3 table */
        uint64_t l2a = host(ra)[0] & 0x0000ffffffffc000ull, l2b = host(rb)[0] & 0x0000ffffffffc000ull;
        host(l2b)[shared >> 25] = host(l2a)[shared >> 25];
        const uint64_t A = 1ull << 48 | ra, B = 2ull << 48 | rb;
        const uint64_t vas[3] = {shared, other, priv};
        for (int knob = 1; knob >= 0; knob--) {
            hv_knob[HV_K_SHAREDKEEP] = knob;
            c4.ttbr0_el1 = A;
            hv_tlb_flush(&c4);
            for (int k = 0; k < 3; k++) hv_mmu_access(&c4, vas[k], HV_ACC_READ, 0, &pa);
            /* Fill shared again (write) to ensure duplicate user_fills entries are deduplicated when kept. */
            hv_mmu_access(&c4, shared, HV_ACC_WRITE, 0, &pa);
            c4.ttbr0_el1 = B;
            hv_tlb_switch_user(&c4, A, B);
            for (int k = 0; k < 3; k++) {
                int live = hv_tlb_ent(&c4, (vas[k] >> 14) & (HV_TLB_SIZE - 1), 0)->read_tag == vas[k] - HV_TLB_ADJ;
                checks++;
                if (live != (knob && k == 0)) printf("  FAIL shared keep %d, va %llx: %s\n", knob, (unsigned long long)vas[k], live ? "live" : "dropped"), failures++;
            }
            if (knob) {
                checks++;
                if (c4.nuser_fills != 1) printf("  FAIL shared keep dedup: nuser_fills %u != 1\n", c4.nuser_fills), failures++;
            }
            /* a kept entry is still on the list a later flush goes by */
            hv_tlb_flush_user(&c4);
            checks++;
            if (hv_tlb_ent(&c4, (shared >> 14) & (HV_TLB_SIZE - 1), 0)->read_tag != HV_TLB_INVALID) printf("  FAIL shared keep %d: a flush left the kept entry\n", knob), failures++;
            for (int i = 0; i < HV_STASHES; i++) c4.pc_state->stash[i].ttbr0 = 0;
            c4.pc_state->stash_active = 0;
        }
        hv_knob[HV_K_SHAREDKEEP] = 0;
    }

    /* HV_SHARED_IJC: processes with identical [0x180000000, 0x280000000) L2 tables share
       ijc_shared_salt; a process with a different L2 table falls back to ijc_salt[0];
       VA drop clears the shared slot while ASID drop preserves it for other processes. */
    {
        static HvCpu c5;
        hv_cpu_reset_index(&c5, &m, 3);
        c5.sctlr_el1 = 1, c5.mair_el1 = 0x00ff;
        c5.tcr_el1 = 17 | 2u << 14 | 25u << 16 | 1u << 30 | 1u << 23 | 5ull << 32;
        uint64_t ra = alloc_table(), rb = alloc_table(), rc = alloc_table();
        const uint64_t leaf = PT_PA + PT_SIZE - 0x4000;
        const uint64_t shared = 0x180004000ull, other = 0x182004000ull;
        map(ra, 14, 47, shared, 3, leaf | PAGE | AF | AP(1), 0);
        map(rb, 14, 47, other, 3, leaf | PAGE | AF | AP(1), 0);
        map(rc, 14, 47, shared, 3, leaf | PAGE | AF | AP(1), 0);
        /* Make B share A's chunk 0 plus lazily map an extra chunk 1; C keeps its own conflicting L3 table. */
        uint64_t l2a = host(ra)[0] & 0x0000ffffffffc000ull, l2b = host(rb)[0] & 0x0000ffffffffc000ull;
        host(l2b)[shared >> 25] = host(l2a)[shared >> 25];
        const uint64_t A = 1ull << 48 | ra, B = 2ull << 48 | rb, C = 3ull << 48 | rc;

        hv_knob[HV_K_SHAREDIJC] = 1;
        c5.ttbr0_el1 = A;
        hv_ijc_reset(&c5, 0);
        uint64_t sa_priv = c5.ijc_salt[0], sa_sh = c5.ijc_shared_salt;
        checks++;
        if (!sa_sh || sa_sh == sa_priv) printf("  FAIL shared ijc A: sh=%llx priv=%llx\n", (unsigned long long)sa_sh, (unsigned long long)sa_priv), failures++;

        /* Fill a shared-region block under A, then switch to B: same shared salt and slot hit. */
        HvBlock blk = {0};
        blk.va = shared;
        blk.pa = leaf;
        blk.flags = 0;
        blk.code_off = 0x12345u;
        hv_ijc_fill(&c5, &blk);

        c5.ttbr0_el1 = B;
        hv_ijc_switch(&c5);
        checks++;
        if (c5.ijc_shared_salt != sa_sh || c5.ijc_salt[0] == sa_priv)
            printf("  FAIL shared ijc B: sh=%llx expected=%llx\n", (unsigned long long)c5.ijc_shared_salt, (unsigned long long)sa_sh), failures++;

        /* Dropping A's ASID (ASIDE1IS) must invalidate shared_ijc (via a new salt/cid)
           so recycled L3 tables cannot alias the old shared entry. */
        hv_ijc_drop_asid(&c5, 1);
        uint64_t *tab0 = c5.pc_state->ijc;
        uint64_t tag = shared ^ sa_sh;
        uint64_t *ent = tab0 + (size_t)hv_ijc_index(tag) * 2;
        uint64_t new_tag = shared ^ c5.ijc_shared_salt;
        uint64_t *new_ent = tab0 + (size_t)hv_ijc_index(new_tag) * 2;
        checks++;
        if (c5.ijc_shared_salt == sa_sh || new_ent[0] == new_tag || ent[0] == new_tag)
            printf("  FAIL shared ijc survived ASID drop (ent=%llx new_ent=%llx sh=%llx old=%llx)\n",
                   (unsigned long long)ent[0], (unsigned long long)new_ent[0],
                   (unsigned long long)c5.ijc_shared_salt, (unsigned long long)sa_sh), failures++;

        /* Re-establish shared group across A and B for isolation/range-drop checks. */
        c5.ttbr0_el1 = A;
        hv_ijc_switch(&c5);
        sa_sh = c5.ijc_shared_salt;
        hv_ijc_fill(&c5, &blk);
        c5.ttbr0_el1 = B;
        hv_ijc_switch(&c5);
        tag = shared ^ c5.ijc_shared_salt;
        ent = tab0 + (size_t)hv_ijc_index(tag) * 2;

        /* C has a different L2 table in shared region: must not share A/B's salt (gets its own group or private salt). */
        c5.ttbr0_el1 = C;
        hv_ijc_switch(&c5);
        checks++;
        if (c5.ijc_shared_salt == sa_sh || !c5.ijc_shared_salt)
            printf("  FAIL shared ijc C isolation: sh=%llx sa_sh=%llx\n", (unsigned long long)c5.ijc_shared_salt, (unsigned long long)sa_sh), failures++;

        /* VA drop on shared address clears the shared slot even when keyed to ASID 2. */
        hv_ijc_drop_va(&c5, shared, 2);
        checks++;
        if (ent[0] != 0) printf("  FAIL shared ijc VA drop left tag=%llx\n", (unsigned long long)ent[0]), failures++;

        /* All-ASID (asid < 0) VA drop on one page must clear only that page and preserve other cached pages. */
        c5.ttbr0_el1 = B;
        hv_ijc_switch(&c5);
        HvBlock blk2 = blk;
        blk2.va = shared + 0x4000;
        hv_ijc_fill(&c5, &blk);
        hv_ijc_fill(&c5, &blk2);
        hv_ijc_drop_va(&c5, shared, -1);
        uint64_t tag2 = blk2.va ^ c5.ijc_shared_salt;
        uint64_t *ent2 = tab0 + (size_t)hv_ijc_index(tag2) * 2;
        checks++;
        if (ent[0] != 0) printf("  FAIL all-ASID VA drop did not clear target page\n"), failures++;
        checks++;
        if (ent2[0] != tag2) printf("  FAIL all-ASID VA drop cleared unrelated shared page\n"), failures++;

        /* Confirmed shared chunk (matched across A and B's distinct L2 tables) survives a per-ASID range TLBI
           from another ASID, while an all-ASID range TLBI (asid < 0) clears it. */
        hv_ijc_fill(&c5, &blk);
        hv_ijc_drop_range(&c5, 0x180000000ull, 0x100000000ull, 99);
        checks++;
        if (ent[0] != tag || c5.ijc_shared_salt != sa_sh)
            printf("  FAIL confirmed shared chunk dropped by other ASID range TLBI\n"), failures++;

        /* Code-chunk conflict protection: D shares chunk 1 (other) with A/B, but has a different L2 for
           chunk 0 (shared) which already has cached code under sa_sh; D must not merge into A/B's group or
           poison priv[0]. */
        uint64_t rd = alloc_table();
        map(rd, 14, 47, shared, 3, leaf | PAGE | AF | AP(1), 0);
        uint64_t l2d = host(rd)[0] & 0x0000ffffffffc000ull;
        host(l2d)[other >> 25] = host(l2b)[other >> 25];
        const uint64_t D = 4ull << 48 | rd;
        c5.ttbr0_el1 = D;
        hv_ijc_switch(&c5);
        checks++;
        if (c5.ijc_shared_salt == sa_sh || (c5.pc_state->shared_ijc[0].priv[0] & 1ull))
            printf("  FAIL code-chunk conflict poisoned group 0 priv\n"), failures++;

        /* Upper half of 4 GB dyld shared cache [0x200000000, 0x280000000) shares salt too; >= 0x280000000 does not. */
        c5.ttbr0_el1 = B;
        hv_ijc_switch(&c5);
        const uint64_t upper = 0x240004000ull, beyond = 0x280004000ull;
        checks++;
        if (!hv_va_in_shared_ijc(upper) || hv_va_in_shared_ijc(beyond))
            printf("  FAIL shared ijc 4 GB bounds check\n"), failures++;
        HvBlock blk_up = blk;
        blk_up.va = upper;
        hv_ijc_fill(&c5, &blk_up);
        uint64_t tag_up = upper ^ c5.ijc_shared_salt;
        uint64_t *ent_up = tab0 + (size_t)hv_ijc_index(tag_up) * 2;
        checks++;
        if (ent_up[0] != tag_up || ent_up[1] != (uint64_t)(uintptr_t)hv_block_code(&m, &blk))
            printf("  FAIL shared ijc upper 2 GB fill\n"), failures++;
        hv_ijc_drop_va(&c5, upper, -1);
        checks++;
        if (ent_up[0] != 0) printf("  FAIL shared ijc upper 2 GB VA drop\n"), failures++;

        /* All-ASID range drop on a pure data range (no cached code pages) preserves shared IJC;
           one overlapping a cached code page clears just that page without nuking unrelated pages. */
        hv_ijc_fill(&c5, &blk_up);
        hv_ijc_drop_range(&c5, 0x300000000ull, 64ull << 20, -1);
        checks++;
        if (ent_up[0] != tag_up || c5.ijc_shared_salt != sa_sh)
            printf("  FAIL all-ASID data range drop cleared shared IJC\n"), failures++;
        hv_ijc_drop_range(&c5, upper, 64ull << 14, -1);
        checks++;
        if (ent_up[0] != 0 || c5.ijc_shared_salt != sa_sh)
            printf("  FAIL all-ASID code range drop did not selectively clear page\n"), failures++;

        /* Self-healing priv + global shared_code_chunks: if a group marked a chunk priv before any
           code executed in it, the first fill in that chunk records shared_code_chunks, retires the
           stale group, caches immediately under private salt, and prevents future groups from marking it priv. */
        const uint64_t chunk2 = 0x184004000ull; /* chunk index 2 */
        c5.ttbr0_el1 = B;
        hv_ijc_switch(&c5);
        int g0 = -1;
        for (int g = 0; g < HV_SHARED_IJC_GROUPS; g++)
            if (c5.pc_state->shared_ijc[g].valid && ((uint64_t)c5.pc_state->shared_ijc[g].cid << 48) == c5.ijc_shared_salt)
                g0 = g;
        checks++;
        if (g0 < 0) printf("  FAIL self-heal setup: no active shared group\n"), failures++;
        else {
            c5.pc_state->shared_ijc[g0].priv[0] |= 1ull << 2;
            HvBlock blk_c2 = blk;
            blk_c2.va = chunk2;
            hv_ijc_fill(&c5, &blk_c2);
            uint64_t tag_c2 = chunk2 ^ c5.ijc_salt[0];
            uint64_t *ent_c2 = tab0 + (size_t)hv_ijc_index(tag_c2) * 2;
            checks++;
            if (!(c5.pc_state->shared_code_chunks[0] & (1ull << 2)) || c5.pc_state->shared_ijc[g0].valid ||
                c5.ijc_shared_salt != c5.ijc_salt[0] || ent_c2[0] != tag_c2)
                printf("  FAIL self-heal priv did not retire group or cache under private salt\n"), failures++;
        }

        hv_knob[HV_K_SHAREDIJC] = 0;
    }

    /* 2-VA ijc_va2 precise code invalidation, 3-VA user-only reset preserving kernel half, and queue dedup. */
    {
        static HvCpu c6;
        hv_cpu_reset_index(&c6, &m, 4);
        c6.sctlr_el1 = 1, c6.mair_el1 = 0x00ff;
        c6.tcr_el1 = 17 | 2u << 14 | 25u << 16 | 1u << 30 | 5ull << 32;
        uint64_t ru = alloc_table(), rk = alloc_table();
        HvRam *ram = &m.ram[0];
        const uint64_t code_pg = ram->npages - 2;
        const uint64_t code_pa = ram->pa + (code_pg << HV_TLB_PAGE_BITS);
        const uint64_t u1 = 0x100004000ull, u2 = 0x100008000ull, u3 = 0x10000c000ull, uother = 0x100010000ull;
        const uint64_t k1 = 0xffffff8000004000ull;
        map(ru, 14, 47, u1, 3, code_pa | PAGE | AF | AP(1), 0);
        map(ru, 14, 47, u2, 3, code_pa | PAGE | AF | AP(1), 0);
        map(ru, 14, 47, u3, 3, code_pa | PAGE | AF | AP(1), 0);
        map(ru, 14, 47, uother, 3, (code_pa - 0x4000) | PAGE | AF | AP(1), 0);
        map(rk, 14, 39, k1, 3, (code_pa - 0x4000) | PAGE | AF | AP(0), 0);
        c6.ttbr0_el1 = (7ull << 48) | ru;
        c6.ttbr1_el1 = rk;
        hv_tlb_flush(&c6);
        hv_ijc_switch(&c6);
        uint32_t avail = 0;
        uint64_t fpa = 0;
        c6.el = 0;
        hv_mmu_fetch(&c6, u1, &fpa, &avail);
        hv_mmu_fetch(&c6, u2, &fpa, &avail);
        hv_mmu_fetch(&c6, u3, &fpa, &avail);
        hv_mmu_fetch(&c6, uother, &fpa, &avail);
        c6.el = 1;
        hv_mmu_fetch(&c6, k1, &fpa, &avail);

        /* Cache 2 user VAs on the same physical page + 1 unrelated user VA + 1 kernel VA. */
        ram->code_pages[code_pg] = 1;
        uint32_t gen = ram->page_gen[code_pg];
        HvBlock bu1 = {.va = u1, .pa = code_pa, .flags = 0, .gen = gen, .pg = (uint32_t)code_pg, .maker = hv_block_maker_pack(0, &m, ram), .code_off = 0x1111u};
        HvBlock bu2 = {.va = u2, .pa = code_pa, .flags = 0, .gen = gen, .pg = (uint32_t)code_pg, .maker = hv_block_maker_pack(0, &m, ram), .code_off = 0x2222u};
        HvBlock bu3 = {.va = u3, .pa = code_pa, .flags = 0, .gen = gen, .pg = (uint32_t)code_pg, .maker = hv_block_maker_pack(0, &m, ram), .code_off = 0x3333u};
        HvBlock buo = {.va = uother, .pa = code_pa - 0x4000, .flags = 0, .gen = ram->page_gen[code_pg - 1], .pg = (uint32_t)(code_pg - 1), .maker = hv_block_maker_pack(0, &m, ram), .code_off = 0x4444u};
        HvBlock bk1 = {.va = k1, .pa = code_pa - 0x4000, .flags = HV_BLOCK_EL1, .gen = ram->page_gen[code_pg - 1], .pg = (uint32_t)(code_pg - 1), .maker = hv_block_maker_pack(0, &m, ram), .code_off = 0x5555u};

        uint64_t usalt0 = c6.ijc_salt[0], ksalt0 = c6.ijc_salt[1];
        checks++;
        if (!hv_ijc_fill_checked(&c6, &bu1) || !hv_ijc_fill_checked(&c6, &bu2) ||
            !hv_ijc_fill_checked(&c6, &buo) || !hv_ijc_fill_checked(&c6, &bk1))
            printf("  FAIL 2-VA ijc_va2 fill_checked setup\n"), failures++;
        hv_invalidate_code(&m, code_pa);
        hv_cpu_process_requests(&c6);
        uint64_t *tab0 = c6.pc_state->ijc;
        uint64_t *tab1 = c6.pc_state->ijc + HV_IJC_TABLE_BYTES / 8;
        checks++;
        if (c6.ijc_salt[0] != usalt0 || c6.ijc_salt[1] != ksalt0)
            printf("  FAIL 2-VA code invalidate reset salt unnecessarily\n"), failures++;
        checks++;
        if (tab0[hv_ijc_index(u1 ^ usalt0) * 2] != 0 || tab0[hv_ijc_index(u2 ^ usalt0) * 2] != 0)
            printf("  FAIL 2-VA code invalidate did not clear both VAs\n"), failures++;
        checks++;
        if (tab0[hv_ijc_index(uother ^ usalt0) * 2] != (uother ^ usalt0) ||
            tab1[hv_ijc_index(k1 ^ ksalt0) * 2] != (k1 ^ ksalt0))
            printf("  FAIL 2-VA code invalidate disturbed unrelated user or kernel entry\n"), failures++;

        /* Now cache 3 distinct user VAs on the same physical page: must reset user half ONLY, preserving kernel half. */
        ram->code_pages[code_pg] = 1;
        bu1.gen = bu2.gen = bu3.gen = ram->page_gen[code_pg];
        hv_ijc_fill_checked(&c6, &bu1);
        hv_ijc_fill_checked(&c6, &bu2);
        hv_ijc_fill_checked(&c6, &bu3);
        hv_invalidate_code(&m, code_pa);
        hv_cpu_process_requests(&c6);
        checks++;
        if (c6.ijc_salt[0] == usalt0 || c6.ijc_salt[1] != ksalt0)
            printf("  FAIL 3-VA user code invalidate: usalt %llx->%llx ksalt %llx->%llx\n",
                   (unsigned long long)usalt0, (unsigned long long)c6.ijc_salt[0],
                   (unsigned long long)ksalt0, (unsigned long long)c6.ijc_salt[1]), failures++;

        /* Queue dedup: posting the same VA page 200 times must not overflow ijc_page[128] into HV_REQ_IJC_RESET. */
        for (int i = 0; i < 200; i++) hv_cpu_post_ijc_page(&c6, u1 | 2);
        checks++;
        if (c6.pc_state->req_flags & HV_REQ_IJC_RESET || c6.pc_state->nijc_page != 1)
            printf("  FAIL ijc_page queue dedup: flags=%u n=%u\n", c6.pc_state->req_flags, c6.pc_state->nijc_page), failures++;
        hv_cpu_process_requests(&c6);

        /* Remote all-ASID user IJC drop: hv_tlbi_drop_remote_va and hv_tlbi_drop_remote_range clear
           cached targets across live ASIDs remotely (returning 1), and report a race (0) when ijc_meta_seq is odd. */
        ram->code_pages[code_pg] = 1;
        bu1.gen = bu2.gen = ram->page_gen[code_pg];
        c6.el = 0;
        hv_mmu_fetch(&c6, u1, &fpa, &avail);
        hv_mmu_fetch(&c6, u2, &fpa, &avail);
        hv_mmu_fetch(&c6, uother, &fpa, &avail);
        hv_ijc_fill_checked(&c6, &bu1);
        hv_ijc_fill_checked(&c6, &bu2);
        hv_ijc_fill_checked(&c6, &buo);
        uint64_t us = c6.ijc_salt[0];
        c6.pc_state->ijc_meta_seq = 1; /* simulate mid-switch */
        int rr_race = hv_tlbi_drop_remote_va(&c6, u1, -1);
        checks++;
        if (rr_race != 0) printf("  FAIL remote all-ASID VA drop did not report race when meta_seq odd: %d\n", rr_race), failures++;
        c6.pc_state->ijc_meta_seq = 2;
        int rr_va = hv_tlbi_drop_remote_va(&c6, u1, -1);
        checks++;
        if (rr_va != 1 || tab0[hv_ijc_index(u1 ^ us) * 2] != 0 || tab0[hv_ijc_index(u2 ^ us) * 2] != (u2 ^ us))
            printf("  FAIL remote all-ASID VA drop: r=%d u1=%llx u2=%llx\n", rr_va,
                   (unsigned long long)tab0[hv_ijc_index(u1 ^ us) * 2], (unsigned long long)tab0[hv_ijc_index(u2 ^ us) * 2]), failures++;
        int rr_rng = hv_tlbi_drop_remote_range(&c6, u2, 2, -1); /* covers u2 and u3, leaves uother */
        checks++;
        if (rr_rng != 1 || tab0[hv_ijc_index(u2 ^ us) * 2] != 0 || tab0[hv_ijc_index(uother ^ us) * 2] != (uother ^ us))
            printf("  FAIL remote all-ASID range drop: r=%d u2=%llx uo=%llx\n", rr_rng,
                   (unsigned long long)tab0[hv_ijc_index(u2 ^ us) * 2], (unsigned long long)tab0[hv_ijc_index(uother ^ us) * 2]), failures++;

        /* L2 Page Walk Cache (PWC): cached L2 entry is populated by hv_mmu_access and invalidated by remote TLBI. */
        uint64_t pwc_pa = 0;
        hv_tlb_flush(&c6);
        checks++;
        if (hv_mmu_access(&c6, u1, HV_ACC_READ, 0, &pwc_pa) != 0 || pwc_pa != code_pa)
            printf("  FAIL PWC initial access: pa=%llx expected=%llx\n", (unsigned long long)pwc_pa, (unsigned long long)code_pa), failures++;
        uint32_t pwc_slot = (uint32_t)(u1 >> 25) & (HV_PWC_SIZE - 1);
        checks++;
        if (c6.pc_state->pwc[pwc_slot].tag_ttbr == 0)
            printf("  FAIL PWC was not populated on 16KB walk\n"), failures++;
        /* Second page in same 32 MB chunk hits PWC; remote VA TLBI clears PWC slot cleanly. */
        checks++;
        if (hv_mmu_access(&c6, u2, HV_ACC_READ, 0, &pwc_pa) != 0 || pwc_pa != code_pa)
            printf("  FAIL PWC hit access on sibling page\n"), failures++;
        hv_tlbi_drop_remote_va(&c6, u1, 7);
        checks++;
        if (c6.pc_state->pwc[pwc_slot].tag_ttbr != 0)
            printf("  FAIL remote VA TLBI did not invalidate PWC slot\n"), failures++;
    }

    /* Regression tests for 771a041 TLB bugs:
       1) SHARED_CHUNKS [128..255] ([0x280000000, 0x380000000)) must not alias keep[1] ([64..127]).
       2) Stash restore must not populate L1 write_tag with stale from->write_tag when page became code. */
    {
        static HvCpu c7;
        hv_cpu_reset_index(&c7, &m, 4);
        c7.sctlr_el1 = 1, c7.mair_el1 = 0x00ff;
        c7.tcr_el1 = 17 | 2u << 14 | 25u << 16 | 1u << 30 | 5ull << 32;
        uint64_t l1a = alloc_table(), l1b = alloc_table();
        uint64_t l2a = alloc_table(), l2b = alloc_table();
        uint64_t l3_shared = alloc_table(), l3_priv_a = alloc_table(), l3_priv_b = alloc_table();
        uint64_t shared_va = 0x200004000ull; /* chunk 64 -> keep[1] bit 0 */
        uint64_t priv_va   = 0x280004000ull; /* chunk 128 -> keep[2] bit 0 (must NOT alias keep[1] bit 0) */
        HvRam *ram = &m.ram[0];
        uint64_t pa_sh = ram->pa + ((ram->npages - 4) << HV_TLB_PAGE_BITS);
        uint64_t pa_a  = ram->pa + ((ram->npages - 5) << HV_TLB_PAGE_BITS);
        uint64_t pa_b  = ram->pa + ((ram->npages - 6) << HV_TLB_PAGE_BITS);
        host(l1a)[0] = l2a | PAGE;
        host(l1b)[0] = l2b | PAGE;
        host(l2a)[shared_va >> 25] = l3_shared | PAGE;
        host(l2b)[shared_va >> 25] = l3_shared | PAGE;
        host(l3_shared)[(shared_va >> 14) & 0x7ff] = pa_sh | PAGE | AF | AP(1);
        host(l2a)[priv_va >> 25] = l3_priv_a | PAGE;
        host(l2b)[priv_va >> 25] = l3_priv_b | PAGE;
        host(l3_priv_a)[(priv_va >> 14) & 0x7ff] = pa_a | PAGE | AF | AP(1);
        host(l3_priv_b)[(priv_va >> 14) & 0x7ff] = pa_b | PAGE | AF | AP(1);
        int saved_sk = hv_knob[HV_K_SHAREDKEEP];
        hv_knob[HV_K_SHAREDKEEP] = 1;
        uint64_t t_a = (1ull << 48) | l1a, t_b = (2ull << 48) | l1b;
        c7.ttbr0_el1 = t_a;
        hv_tlb_flush(&c7);
        uint64_t out_pa = 0;
        hv_mmu_access(&c7, shared_va, HV_ACC_READ, 0, &out_pa);
        hv_mmu_access(&c7, priv_va, HV_ACC_WRITE, 0, &out_pa);
        uint32_t priv_slot = (uint32_t)(priv_va >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1);
        c7.ttbr0_el1 = t_b;
        hv_tlb_switch_user(&c7, t_a, t_b);
        checks++;
        if (hv_tlb_ent(&c7, priv_slot, 0)->write_tag != HV_TLB_INVALID ||
            c7.l1_tlb[1][priv_slot].tag != HV_TLB_INVALID)
            printf("  FAIL keep[2] aliased keep[1] across switch: l2=%llx l1=%llx\n",
                   (unsigned long long)hv_tlb_ent(&c7, priv_slot, 0)->write_tag,
                   (unsigned long long)c7.l1_tlb[1][priv_slot].tag), failures++;
        /* Now mark priv_va's page as code while t_a is stashed, then switch back to t_a. */
        uint64_t pg_a = (pa_a - ram->pa) >> HV_TLB_PAGE_BITS;
        ram->code_pages[pg_a] = 1;
        c7.ttbr0_el1 = t_a;
        hv_tlb_switch_user(&c7, t_b, t_a);
        checks++;
        if (hv_tlb_ent(&c7, priv_slot, 0)->write_tag != HV_TLB_INVALID ||
            c7.l1_tlb[1][priv_slot].tag != HV_TLB_INVALID)
            printf("  FAIL stash restore leaked stale writable L1 entry on code page: l2=%llx l1=%llx\n",
                   (unsigned long long)hv_tlb_ent(&c7, priv_slot, 0)->write_tag,
                   (unsigned long long)c7.l1_tlb[1][priv_slot].tag), failures++;
        ram->code_pages[pg_a] = 0;
        hv_knob[HV_K_SHAREDKEEP] = saved_sk;
    }

    printf("%d checks, %d failures\n", checks, failures);
    return failures != 0;
}
