/* Multi-part ring JIT invariants (stambha ring.rs + code_slots.rs + churn.rs):
   - ring part sizing & alignment (32 MiB -> 8 parts x 4 MiB, young target 2 parts = 8 MiB)
   - first-time blocks land in a YOUNG ring part
   - evicting a part unlinks its blocks from m->hash, records HV_CHURN_RING ghosts, preserves other parts
   - re-translating a ring-evicted block promotes straight to a TENURED ring part
   - SMC-invalidated blocks record HV_CHURN_SMC and do NOT promote to TENURED
   - victim priority: IC IVAU hole (>=75% dead) -> aged tenured -> young FIFO -> least-entered tenured
   - cross-part chaining records in_refs and single-part eviction unchains caller slot_site and slot_cond
   - per-part xslot tracking unlinks only evicted part's xslots and reuses them via xslot_free_head
   - full hv_flush_blocks resets all ring parts, xslots, and churn ghost table */
#include "dispatch.h"
#include "harness.h"
#include "mmu.h"
#include "translate.h"
#include <stdlib.h>

static int checks, failures;

static void check(const char *what, uint64_t got, uint64_t want) {
    checks++;
    if (got != want) {
        fprintf(stderr, "test_jit_ring: FAIL: %s: got %llu (0x%llx), want %llu (0x%llx)\n",
                what, (unsigned long long)got, (unsigned long long)got,
                (unsigned long long)want, (unsigned long long)want);
        failures++;
    }
}

static void el0_setup(HvCpu *cpu) {
    cpu->el = 0;
    cpu->spsel = 0;
}

static uint64_t run_guest_at(HvMachine *m, uint8_t *stack, uint8_t *code, size_t len, uint64_t x0) {
    static HvCpu init, got;
    memset(&init, 0, sizeof init);
    seed_cpu(&init, 1, (uint64_t)(uintptr_t)stack + 32768);
    init.x[0] = x0;
    TestProgram copy = {"ring", NULL, code, code + len};
    int failed = run_jit(m, &copy, &init, &got, el0_setup);
    check("run_jit completed", failed, 0);
    return got.x[0];
}

static HvMachine m;

int main(void) {
    setenv("HV_JIT_GEN", "1", 1);
    setenv("HV_JIT_RING", "1", 1);
    setenv("HV_COMPACT_JIT_METADATA", "1", 1);
    unsetenv("HV_RING_PART_MB");
    unsetenv("HV_JIT_NURSERY_MB");

    if (hv_machine_init(&m, 32 << 20) != 0) {
        fprintf(stderr, "test_jit_ring: hv_machine_init failed\n");
        return 1;
    }

    uint8_t *stack = aligned_alloc(16384, 65536);
    uint8_t *pgA = aligned_alloc(16384, 16384);
    uint8_t *pgC = aligned_alloc(16384, 16384);
    uint8_t *pgS = aligned_alloc(16384, 16384);
    memset(stack, 0, 65536);
    memset(pgA, 0, 16384);
    memset(pgC, 0, 16384);
    memset(pgS, 0, 16384);
    hv_machine_add_ram(&m, (uint64_t)(uintptr_t)stack, 65536, stack, 0);
    hv_machine_add_ram(&m, (uint64_t)(uintptr_t)pgA, 16384, pgA, 0);
    hv_machine_add_ram(&m, (uint64_t)(uintptr_t)pgC, 16384, pgC, 0);
    hv_machine_add_ram(&m, (uint64_t)(uintptr_t)pgS, 16384, pgS, 0);

    HvRam *ramA = hv_ram_lookup(&m, (uint64_t)(uintptr_t)pgA);
    HvRam *ramC = hv_ram_lookup(&m, (uint64_t)(uintptr_t)pgC);
    HvRam *ramS = hv_ram_lookup(&m, (uint64_t)(uintptr_t)pgS);
    uint64_t paA = (uint64_t)(uintptr_t)pgA;
    uint64_t paC = (uint64_t)(uintptr_t)pgC;
    uint64_t paS = (uint64_t)(uintptr_t)pgS;

    /* 1. Sizing checks (32 MiB -> 8 parts x 4 MiB, young target = 2 parts = 8 MiB). */
    check("jit_ring_on", m.jit_ring_on, 1);
    check("jit_gen_on disabled when ring on", m.jit_gen_on, 0);
    check("nparts == 8", m.ring.nparts, 8);
    check("part_chunks == 4", m.ring.part_chunks, 4);
    check("young_parts == 2", m.ring.young_parts, 2);
    check("blk_stride 32-aligned", m.ring.blk_stride % 32, 0);
    check("slot_stride 64-aligned", m.ring.slot_stride % 64, 0);
    check("churn allocated", m.churn != NULL, 1);

    uint32_t progA[] = {
        0xd2800160u, /* movz x0, #11 */
        0x14000002u, /* b +8 */
        0xd503201fu, /* nop */
        0x91000400u, /* add x0, x0, #1 */
        0xd503201fu, /* nop (stop_pc) */
    };
    uint32_t progC[] = {
        0xd2800c60u, /* movz x0, #99 */
        0xd503201fu, /* nop (stop_pc) */
    };
    uint32_t progS[] = {
        0xd2800280u, /* movz x0, #20 */
        0xd503201fu, /* nop (stop_pc) */
    };
    memcpy(pgA, progA, sizeof progA);
    memcpy(pgC, progC, sizeof progC);
    memcpy(pgS, progS, sizeof progS);

    /* 2. First run of A lands in a YOUNG ring part. */
    check("first run A result", run_guest_at(&m, stack, pgA, sizeof progA - 4, 0), 12);
    HvBlock *bA = hv_block_find(&m, hv_block_hash(paA, paA, 0), paA, paA, 0, ramA->page_gen[0]);
    check("bA found", bA != NULL, 1);
    uint32_t pA = bA ? hv_ring_part_of_block(&m, bA) : 99;
    check("bA part valid", pA < m.ring.nparts, 1);
    check("bA landed in YOUNG part", m.ring.parts[pA].gen_kind, HV_RING_YOUNG);

    /* 3. Evict part pA -> A unlinked and churn ghost records HV_CHURN_RING. */
    hv_ring_evict_part(&m, pA);
    check("pA state is FREE", m.ring.parts[pA].state, HV_RING_FREE);
    check("bA evicted from hash", hv_block_find(&m, hv_block_hash(paA, paA, 0), paA, paA, 0, ramA->page_gen[0]) == NULL, 1);
    check("churn promotes A after ring eviction", hv_churn_promotes(&m, paA, paA, 0), 1);

    /* 4. Re-running A promotes it directly into a TENURED ring part. */
    check("second run A result", run_guest_at(&m, stack, pgA, sizeof progA - 4, 0), 12);
    HvBlock *bA2 = hv_block_find(&m, hv_block_hash(paA, paA, 0), paA, paA, 0, ramA->page_gen[0]);
    check("bA2 found", bA2 != NULL, 1);
    uint32_t pA2 = bA2 ? hv_ring_part_of_block(&m, bA2) : 99;
    check("bA2 promoted to TENURED part", m.ring.parts[pA2].gen_kind, HV_RING_TENURED);

    /* 5. SMC invalidation marks HV_CHURN_SMC, which does NOT promote to TENURED. */
    check("first run S result", run_guest_at(&m, stack, pgS, sizeof progS - 4, 0), 20);
    HvBlock *bS = hv_block_find(&m, hv_block_hash(paS, paS, 0), paS, paS, 0, ramS->page_gen[0]);
    uint32_t pS = bS ? hv_ring_part_of_block(&m, bS) : 99;
    uint32_t new_mov_s = 0xd28003c0u; /* movz x0, #30 */
    memcpy(pgS, &new_mov_s, 4);
    hv_invalidate_code(&m, paS);
    /* Evict pS while bS is stale -> ghost must be HV_CHURN_SMC (no promote). */
    hv_ring_evict_part(&m, pS);
    check("SMC-evicted S does NOT promote", hv_churn_promotes(&m, paS, paS, 0), 0);
    check("post-SMC S result", run_guest_at(&m, stack, pgS, sizeof progS - 4, 0), 30);
    HvBlock *bS2 = hv_block_find(&m, hv_block_hash(paS, paS, 0), paS, paS, 0, ramS->page_gen[0]);
    check("post-SMC S stayed in YOUNG part", m.ring.parts[hv_ring_part_of_block(&m, bS2)].gen_kind, HV_RING_YOUNG);

    /* Run C now (lands in the live open YOUNG part alongside bS2). */
    check("first run C result", run_guest_at(&m, stack, pgC, sizeof progC - 4, 0), 99);
    HvBlock *bC = hv_block_find(&m, hv_block_hash(paC, paC, 0), paC, paC, 0, ramC->page_gen[0]);
    check("bC found", bC != NULL, 1);
    uint32_t pC = bC ? hv_ring_part_of_block(&m, bC) : 99;
    check("bC in YOUNG part", m.ring.parts[pC].gen_kind, HV_RING_YOUNG);
    check("pA2 != pC", pA2 != pC, 1);

    /* 6. Cross-part chaining (TENURED pA2 -> YOUNG pC) + single-part eviction unchains caller. */
    uint32_t ten_slot = pA2 * m.ring.slot_stride;
    uint32_t young_slot = hv_ring_part_of_block(&m, bS2) * m.ring.slot_stride;
    m.slots[ten_slot] = 0;
    HvCpu *cpu0 = m.cpus[0];
    cpu0->el = 0;
    cpu0->cpacr_el1 = 3u << 20;
    cpu0->pc_state->irq_line = 0;
    cpu0->pc_state->fiq_line = 0;
    hv_tlb_flush(cpu0);
    HvTlbEntry *te = hv_tlb_ent(cpu0, (paC >> HV_TLB_PAGE_BITS) & (HV_TLB_SIZE - 1), 0);
    te->exec_tag = hv_exec_key(paC, 0);
    te->addend = 0;
    /* Ensure pC is distinct from pA2 (already checked); make bS2 live in a fresh young part. */
    uint32_t pS2 = hv_ring_part_of_block(&m, bS2);
    /* Cross-part chaining must defer from no-SIMD hv_chain_resolve() to chain() (under tr_mu, SIMD saved). */
    check("hv_chain_resolve defers cross-part TENURED->YOUNG to chain()", hv_chain_resolve(cpu0, ten_slot, paC) == NULL, 1);
    hv_ring_record_in_edge(&m, pC, pA2, ten_slot);
    m.slots[ten_slot] = (uint64_t)(uintptr_t)hv_block_code(&m, bC);
    check("target part in_refs records caller pA2", (m.ring.parts[pC].in_refs >> pA2) & 1ull, 1);
    check("target part in_slots records ten_slot", m.ring.parts[pC].n_in_slots >= 1 && m.ring.parts[pC].in_slots[0] == ten_slot, 1);
    check("ten_slot chained into pC", m.slots[ten_slot] != 0, 1);
    /* Verify per-part xslot tracking & reuse. */
    check("set xslot in pA2", hv_xslot_set_xa(&m, ten_slot + 1, 0x1111), 0);
    check("set xslot in pS2", hv_xslot_set_xa(&m, young_slot + 1, 0x2222), 0);
    uint32_t nxs_before = m.nxslots;
    check("pA2 tracks 1 xid", m.ring.parts[pA2].nxids, 1);
    check("pS2 tracks 1 xid", m.ring.parts[pS2].nxids, 1);
    /* Link pA2's xslot as an incoming cross-page chain targeting ramC->page 0 (inside evicted pC),
       plus two sibling xslots (head/tail) to verify O(1) doubly-linked middle unlink. */
    check("set sibling xslot A", hv_xslot_set_xa(&m, ten_slot + 3, 0x4444), 0);
    check("set sibling xslot B", hv_xslot_set_xa(&m, ten_slot + 4, 0x5555), 0);
    uint32_t txid = 0, s1_xid = 0, s2_xid = 0;
    HvXSlot *txs = hv_xslot_find_locked(&m, ten_slot + 1, &txid);
    HvXSlot *s1 = hv_xslot_find_locked(&m, ten_slot + 3, &s1_xid);
    HvXSlot *s2 = hv_xslot_find_locked(&m, ten_slot + 4, &s2_xid);
    s1->xpa = paC | 1; hv_xslot_xlist_push(&m, 0, &ramC->xhead[0], &m.nxchained, s1_xid, s1);
    txs->xpa = paC | 1; hv_xslot_xlist_push(&m, 0, &ramC->xhead[0], &m.nxchained, txid, txs);
    s2->xpa = paC | 1; hv_xslot_xlist_push(&m, 0, &ramC->xhead[0], &m.nxchained, s2_xid, s2);
    hv_ring_record_in_edge(&m, pC, pA2, ten_slot + 1);
    m.slots[ten_slot + 1] = m.slots[ten_slot]; /* points into evicted pC */
    /* Link pS2's xslot into ramA->xhead[0] so eviction unlinks it from xhead. */
    uint32_t yxid = 0;
    HvXSlot *yxs = hv_xslot_find_locked(&m, young_slot + 1, &yxid);
    yxs->xpa = paA | 1; hv_xslot_xlist_push(&m, 0, &ramA->xhead[0], &m.nxchained, yxid, yxs);
    /* Evict pC (which equals pS2 if same open young part): verify ten_slot unchained & pA2 survives. */
    hv_ring_evict_part(&m, pC);
    check("ten_slot unchained after pC evicted", m.slots[ten_slot], 0);
    check("incoming xslot cleared (m->slots)", m.slots[ten_slot + 1], 0);
    check("incoming xslot xpa cleared (re-chainable)", txs->xpa, 0);
    check("middle unlink kept head s2", ramC->xhead[0], s2_xid + 1);
    check("middle unlink linked s2->s1", s2->xnext == s1_xid + 1 && s1->xprev == s2_xid + 1, 1);
    check("middle unlink cleared txs links", txs->xnext == 0 && txs->xprev == 0, 1);
    /* Clean up the two synthetic siblings via O(1) head/tail unlink. */
    hv_xslot_xlist_unlink(&m, 0, &ramC->xhead[0], &m.nxchained, s1);
    hv_xslot_xlist_unlink(&m, 0, &ramC->xhead[0], &m.nxchained, s2);
    check("target xhead empty after sibling unlinks", ramC->xhead[0], 0);
    check("pC in_refs cleared", m.ring.parts[pC].in_refs, 0);
    check("pC in_slots freed", m.ring.parts[pC].in_slots == NULL && m.ring.parts[pC].n_in_slots == 0, 1);
    check("pA2 still live after pC evicted", m.ring.parts[pA2].state != HV_RING_FREE, 1);
    check("bA2 still in hash after pC evicted",
          hv_block_find(&m, hv_block_hash(paA, paA, 0), paA, paA, 0, ramA->page_gen[0]) == bA2, 1);
    if (pS2 == pC) {
        check("pS2 xslot unlinked from xhead", ramA->xhead[0], 0);
        check("nxchained == 0", m.nxchained, 0);
        check("xslot pushed to freelist", m.xslot_free_head != 0, 1);
        check("pA2 xslot still intact", hv_xslot_find_locked(&m, ten_slot + 1, NULL) != NULL, 1);
        check("re-add xslot reuses freelist", hv_xslot_set_xa(&m, ten_slot + 2, 0x3333), 0);
        check("nxslots did not grow on freelist reuse", m.nxslots, nxs_before + 2);
    }

    /* 6b. Verify in_overflow fallback scans in_refs when in_slots is unavailable. */
    uint32_t ov_p = (pA2 + 1u) % m.ring.nparts;
    m.ring.parts[ov_p].state = HV_RING_FULL;
    m.ring.parts[ov_p].nslots = 1;
    m.ring.parts[ov_p].in_refs = 1ull << pA2;
    m.ring.parts[ov_p].in_overflow = 1;
    m.slots[ten_slot] = (uint64_t)(uintptr_t)(m.jit.base + (size_t)ov_p * m.ring.part_words);
    hv_ring_evict_part(&m, ov_p);
    check("in_overflow fallback unchained ten_slot", m.slots[ten_slot], 0);
    check("in_overflow cleared after evict", m.ring.parts[ov_p].in_overflow, 0);

    /* 7. Victim selection priority test on synthetic FULL parts. */
    hv_flush_blocks(&m);
    m.ring.ring_seq = 100;
    /* Set up 4 FULL parts: p0 young old, p1 tenured LRU=50, p2 tenured LRU=5, p3 tenured aged, p4 hole. */
    for (uint32_t p = 0; p < 5; p++) {
        m.ring.parts[p].state = HV_RING_FULL;
        m.ring.parts[p].nblocks = 100;
        m.ring.parts[p].dead_blocks = 0;
        m.ring.parts[p].open_seq = 90 + p;
        m.ring.parts[p].entries = 50;
    }
    m.ring.parts[0].gen_kind = HV_RING_YOUNG;
    m.ring.parts[1].gen_kind = HV_RING_TENURED; m.ring.parts[1].entries = 50;
    m.ring.parts[2].gen_kind = HV_RING_TENURED; m.ring.parts[2].entries = 5;
    m.ring.parts[3].gen_kind = HV_RING_TENURED; m.ring.parts[3].open_seq = 100 - HV_RING_AGE_TURNS * m.ring.nparts;
    m.ring.parts[4].gen_kind = HV_RING_TENURED; m.ring.parts[4].dead_blocks = 80; /* 80% >= 75% */
    check("victim 1: IC IVAU hole part (p4)", hv_ring_pick_victim(&m, 0xff), 4);
    m.ring.parts[4].state = HV_RING_FREE;
    check("victim 2: aged tenured part (p3)", hv_ring_pick_victim(&m, 0xff), 3);
    m.ring.parts[3].state = HV_RING_FREE;
    /* Add 2 more young FULL parts (total 3 > young_parts=2) so young FIFO wins over LRU. */
    m.ring.parts[5].state = HV_RING_FULL; m.ring.parts[5].gen_kind = HV_RING_YOUNG; m.ring.parts[5].open_seq = 88;
    m.ring.parts[6].state = HV_RING_FULL; m.ring.parts[6].gen_kind = HV_RING_YOUNG; m.ring.parts[6].open_seq = 95;
    check("victim 3: oldest young FIFO (p5)", hv_ring_pick_victim(&m, 0xff), 5);
    m.ring.parts[5].state = HV_RING_FREE;
    /* Now young_full == 2 == young_parts, so least-entered tenured (p2) wins. */
    check("victim 4: least-entered tenured (p2)", hv_ring_pick_victim(&m, 0xff), 2);
    check("LRU decay halved p1 entries (50->25)", m.ring.parts[1].entries, 25);

    /* 8. Full flush resets all ring parts, churn table, and xslots. */
    hv_flush_blocks(&m);
    for (uint32_t p = 0; p < m.ring.nparts; p++) {
        check("part FREE after flush", m.ring.parts[p].state, HV_RING_FREE);
        check("part nblocks 0 after flush", m.ring.parts[p].nblocks, 0);
        check("part nxids 0 after flush", m.ring.parts[p].nxids, 0);
    }
    check("xslot_free_head cleared after flush", m.xslot_free_head, 0);
    check("churn cleared after flush", m.churn[0], 0);

    /* 9. Regression: hv_ring_reserve_part_chunk CAS never pushes rp->used past part_words,
       hv_branch_retarget refuses non-branch words, and hv_ring_evict_part zeroes slot metadata. */
    uint8_t rp0 = 0xff;
    uint64_t rg0 = 0;
    check("open fresh part 0", hv_ring_open_part(&m, HV_RING_YOUNG, &rp0, &rg0), 0);
    m.ring.parts[rp0].used = m.ring.part_words - 16u;
    check("reserve exceeding part_words fails", hv_ring_reserve_part_chunk(&m, rp0, rg0, 32u) == NULL, 1);
    check("failed reserve leaves rp->used unchanged", m.ring.parts[rp0].used, m.ring.part_words - 16u);
    uint32_t non_branch = 0x914804c6u; /* add x6, x6, #0x201, lsl #12 */
    check("hv_branch_retarget refuses ADD", hv_branch_retarget(&non_branch, 123), 0);
    check("ADD word untouched", non_branch, 0x914804c6u);
    uint32_t sb = rp0 * m.ring.slot_stride;
    m.ring.parts[rp0].nslots = 64u;
    m.slots[sb + 17] = 0xdeadbeefull;
    hv_jit_metadata_set(&m, &m.slot_cond, sb + 17, m.jit.base + 8);
    hv_ring_evict_part(&m, rp0);
    check("evicted part zeroes m->slots tail", m.slots[sb + 17], 0);
    check("evicted part zeroes slot_cond tail", hv_jit_metadata_get(&m, &m.slot_cond, sb + 17) == NULL, 1);

    hv_machine_free(&m);
    free(stack);
    free(pgA);
    free(pgC);
    free(pgS);

    printf("test_jit_ring: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
