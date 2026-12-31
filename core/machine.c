#include "machine.h"

#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_info.h>
#include <pthread/qos.h>
#include <sched.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <TargetConditionals.h>

#include "hle.h"
#include "mmu.h"
#include "sysreg.h"

extern void hv_exit(void);
extern void hv_helper_entry(void);
extern void hv_helper_thunk(void);
extern void hv_chain_thunk(void);
extern void hv_ijc_thunk(void);
extern void hv_xjump_thunk(void);
extern void hv_exit_x15(void);
extern void hv_ret_miss_thunk(void);

static int init_rest(HvMachine *m);
static uint64_t next_instance_id;

int hv_knob[HV_K_COUNT];
static int host_thermal_pressure;

void hv_set_host_thermal_pressure(int high) {
    __atomic_store_n(&host_thermal_pressure, !!high, __ATOMIC_RELAXED);
}

int hv_get_host_thermal_pressure(void) {
    return __atomic_load_n(&host_thermal_pressure, __ATOMIC_RELAXED);
}
static const char *const hv_knob_names[HV_K_COUNT] = {"HV_NO_RAS", "HV_SUPERBLOCKS", "HV_GROUPS", "HV_WFI_SPIN", "HV_FLUSH", "HV_K1", "HV_K2", "HV_K3", "HV_TLBT", "HV_JIT_CAP", "HV_RECHECK", "HV_SYNC_WAIT", "HV_SWITCH_FLUSH", "HV_RANGE_DROP", "HV_MOVIMM", "HV_PREDSTAT", "HV_WALK_LOG", "HV_HOIST_CHECK", "HV_IJC_PAGES", "HV_DNS_PROXY", "HV_TLB_FLUSH_ALL", "HV_SHARED_KEEP", "HV_SHARED_IJC", "HV_VTDEC", "HV_HLE", "HV_SMC_FINE"};

static void knobs_init(void) {
    for (int i = 0; i < HV_K_COUNT; i++)
        hv_knob[i] = getenv(hv_knob_names[i]) ? atoi(getenv(hv_knob_names[i])) : 0;
    if (getenv("HV_NO_RAS") && !*getenv("HV_NO_RAS")) hv_knob[HV_K_NO_RAS] = 1;
    /* HV_SWITCH_FLUSH (skipping the local TLBI VMALLE1 xnu issues right after a process switch) is off unless asked
       since 2026-11-09: a checked skip on the phone found a kept user entry out of date (a stack page, no mapping),
       the stale state that flush exists to retire (xnu reusing a hardware ASID, which can leave every process's kept
       entries stale, not just the incoming one's). It was worth ~3% on a process-spawn loop; not worth guest memory. */
    if (!getenv("HV_IJC_PAGES")) hv_knob[HV_K_IJCPAGES] = 1;
    if (!getenv("HV_DNS_PROXY")) hv_knob[HV_K_DNSPROXY] = 1;
    if (!getenv("HV_RANGE_DROP")) hv_knob[HV_K_RANGEDROP] = 256;
    if (!getenv("HV_SYNC_WAIT")) hv_knob[HV_K_SYNCWAIT] = 1;
    if (!getenv("HV_VTDEC")) hv_knob[HV_K_VTDEC] = 1;
    if (!getenv("HV_HLE")) hv_knob[HV_K_HLE] = 1;
    hv_hle_init();
}

int hv_knob_set(HvMachine *m, const char *name, int value) {
    for (int i = 0; i < HV_K_COUNT; i++)
        if (!strcmp(name, hv_knob_names[i])) {
            hv_knob[i] = value;
            __atomic_store_n(&m->flush_pending, 1, __ATOMIC_SEQ_CST);
            hv_machine_kick_all(m);
            return 1;
        }
    return 0;
}

int hv_machine_init(HvMachine *m, size_t jit_bytes) {
    memset(m, 0, sizeof *m);
    if (hv_jit_region_open(&m->jit, jit_bytes) != 0) return -1;
    return init_rest(m);
}

int hv_machine_init_jit(HvMachine *m, void *rx, void *rw, size_t jit_bytes) {
    knobs_init();
    memset(m, 0, sizeof *m);
    if (hv_jit_region_attach(&m->jit, rx, rw, jit_bytes) != 0) return -1;
    return init_rest(m);
}

static mach_timebase_info_data_t stall_tb;
static uint64_t stall_start_ns;

static void stall_time_init(void) {
    if (!stall_tb.denom) mach_timebase_info(&stall_tb);
    if (!stall_start_ns) stall_start_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC);
}

double hv_ticks_to_ms(uint64_t ticks) {
    if (!stall_tb.denom) stall_time_init();
    return (double)ticks * (double)stall_tb.numer / (double)stall_tb.denom / 1e6;
}

void hv_stall_log(const char *fmt, ...) {
    static _Atomic int lines;
    static int all = -1;
    if (all < 0) all = getenv("HV_STALL_ALL") != NULL;
    int n = atomic_fetch_add_explicit(&lines, 1, memory_order_relaxed);
    if (!all && n >= 400) {
        if (n == 400) fprintf(stderr, "[stall] engine: quiet after 400 lines (HV_STALL_ALL=1 logs all)\n");
        return;
    }
    if (!stall_start_ns) stall_time_init();
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    double s = (double)(clock_gettime_nsec_np(CLOCK_MONOTONIC) - stall_start_ns) * 1e-9;
    fprintf(stderr, "[stall %7.2fs] %s\n", s, buf);
}

static uint64_t ms_to_ticks(uint64_t ms) {
    if (!ms) return 0;
    if (!stall_tb.denom) stall_time_init();
    return (uint64_t)((__uint128_t)ms * 1000000ull * stall_tb.denom / stall_tb.numer);
}

int hv_qos_base = QOS_CLASS_DEFAULT;

/* Efficiency cores: HV_EFFICIENCY=background|utility, off by default. */
static void qos_init(HvMachine *m) {
    HvQos *q = &m->qos;
    memset(q, 0, sizeof *q);
    const char *e = getenv("HV_EFFICIENCY");
    q->on = 1;
    if (e && !strcmp(e, "background")) q->slow = QOS_CLASS_BACKGROUND;
    else if (e && !strcmp(e, "utility")) q->slow = QOS_CLASS_UTILITY;
    else q->on = 0;
    const char *v;
    q->hold = (uint64_t)((v = getenv("HV_EFFICIENCY_HOLD_MS")) ? atoi(v) : 3000) * 24000;
    q->settle = (uint64_t)((v = getenv("HV_EFFICIENCY_SETTLE_MS")) ? atoi(v) : 2000) * 24000;
    q->period = 100ull * 24000;
    q->up = (v = getenv("HV_EFFICIENCY_UP")) ? atof(v) : 1.0;
    q->down = (v = getenv("HV_EFFICIENCY_DOWN")) ? atof(v) : 0.6;
    q->grace = (uint64_t)((v = getenv("HV_EFFICIENCY_GRACE_S")) ? atoi(v) : 90) * 24000000ull;
    v = getenv("HV_EFFICIENCY_POINTER");
#if TARGET_OS_IPHONE
    if (!v) v = "default";
#endif
    if (v && !strcmp(v, "default")) q->pointer_class = QOS_CLASS_DEFAULT;
    else if (v && !strcmp(v, "utility")) q->pointer_class = QOS_CLASS_UTILITY;
    q->want = q->apply = HV_QOS_FAST;
}

static int hv_qos_decide(HvQos *q, uint64_t now, double busy, int input) {
    if (now < q->grace_until) input = 1;
    if (busy >= q->down) q->low_since = 0;
    else if (!q->low_since) q->low_since = now;
    if (q->want == HV_QOS_SLOW) {
        if (input || busy >= q->up) q->want = HV_QOS_FAST;
    } else if (!input && q->low_since && now - q->low_since >= q->settle) {
        q->want = HV_QOS_SLOW;
    }
    if (q->want == HV_QOS_FAST) q->why = input ? 0 : 1;
    return q->want;
}

void hv_qos_input(HvMachine *m) {
    if (!m || !m->qos.on) return;
    __atomic_store_n(&m->qos.input_at, mach_absolute_time(), __ATOMIC_RELAXED);
    if (__atomic_load_n(&m->qos.want, __ATOMIC_RELAXED) != HV_QOS_FAST ||
        __atomic_load_n(&m->qos.apply, __ATOMIC_RELAXED) != HV_QOS_FAST) {
        m->qos.why = 0;
        __atomic_store_n(&m->qos.want, HV_QOS_FAST, __ATOMIC_RELAXED);
        __atomic_store_n(&m->qos.apply, HV_QOS_FAST, __ATOMIC_RELAXED);
    }
}

void hv_qos_pointer(HvMachine *m) {
    if (!m || !m->qos.on) return;
    if (!m->qos.pointer_class) { hv_qos_input(m); return; }
    __atomic_store_n(&m->qos.pointer_at, mach_absolute_time(), __ATOMIC_RELAXED);
    int slow = HV_QOS_SLOW;
    __atomic_compare_exchange_n(&m->qos.apply, &slow, HV_QOS_POINTER, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
}

void hv_qos_follow(HvCpu *cpu, uint64_t now) {
    HvMachine *m = cpu->m;
    HvQos *q = &m->qos;
    uint64_t due = __atomic_load_n(&q->eval_at, __ATOMIC_RELAXED);
    if (now >= due && __atomic_compare_exchange_n(&q->eval_at, &due, now + q->period, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        uint64_t dt = q->last_eval ? now - q->last_eval : 0;
        double busy_ns = 0;
        for (int i = 0; i < m->ncpus && i < 8; i++) {
            mach_port_t t = m->percpu[i].thread;
            if (!t) continue;
            thread_basic_info_data_t ti;
            mach_msg_type_number_t n = THREAD_BASIC_INFO_COUNT;
            if (thread_info(t, THREAD_BASIC_INFO, (thread_info_t)&ti, &n) != KERN_SUCCESS) continue;
            uint64_t ns = ((uint64_t)ti.user_time.seconds + (uint64_t)ti.system_time.seconds) * 1000000000ull +
                          ((uint64_t)ti.user_time.microseconds + (uint64_t)ti.system_time.microseconds) * 1000ull;
            if (q->cpu_ns[i] && ns >= q->cpu_ns[i]) busy_ns += (double)(ns - q->cpu_ns[i]);
            q->cpu_ns[i] = ns;
        }
        if (!q->last_eval) q->grace_until = now + q->grace;
        q->last_eval = now;
        if (dt) {
            double busy = busy_ns / ((double)dt * 125.0 / 3.0);
            double a = (double)dt / (12000000.0 + (double)dt);
            q->busy += (busy - q->busy) * a;
            int input = now - __atomic_load_n(&q->input_at, __ATOMIC_RELAXED) < q->hold;
            int pointer = q->pointer_class && now - __atomic_load_n(&q->pointer_at, __ATOMIC_RELAXED) < q->hold;
            int before = q->apply, why = q->why;
            q->ticks[before == HV_QOS_SLOW ? 2 : before == HV_QOS_POINTER ? 3 : why] += dt;
            int want = hv_qos_decide(q, now, q->busy, input);
            int apply = want == HV_QOS_SLOW && pointer ? HV_QOS_POINTER : want;
            if (apply != before) q->switches++;
            __atomic_store_n(&q->apply, apply, __ATOMIC_RELAXED);
        }
    }
    int want = __atomic_load_n(&q->apply, __ATOMIC_RELAXED);
    if (want != cpu->pc_state->qos_have) {
        qos_class_t cls = want == HV_QOS_SLOW ? (qos_class_t)q->slow :
                          want == HV_QOS_POINTER ? (qos_class_t)q->pointer_class : (qos_class_t)hv_qos_base;
        pthread_set_qos_class_self_np(cls, 0);
        cpu->pc_state->qos_have = want;
    }
}

static int init_rest(HvMachine *m) {
    m->instance_id = __atomic_add_fetch(&next_instance_id, 1, __ATOMIC_RELAXED);
    stall_time_init();
    qos_init(m);
    pthread_mutex_init(&m->big_mu, NULL);
    pthread_cond_init(&m->big_cv, NULL);
    pthread_mutexattr_t ra;
    pthread_mutexattr_init(&ra);
    pthread_mutexattr_settype(&ra, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&m->dev_mu, &ra);
    pthread_mutexattr_destroy(&ra);
    pthread_mutex_init(&m->tr_mu, NULL);
    pthread_mutex_init(&m->stw_mu, NULL);
    pthread_cond_init(&m->stw_cv, NULL);
    for (int i = 0; i < HV_MAX_CPUS; i++) {
        pthread_mutex_init(&m->percpu[i].wake_mu, NULL);
        pthread_cond_init(&m->percpu[i].wake_cv, NULL);
        pthread_mutex_init(&m->percpu[i].req_mu, NULL);
    }
    m->locks_initialized = 1;
    const char *stall_env = getenv("HV_STALL_MS");
    int stall_ms = stall_env ? atoi(stall_env) : 0;
    m->stall_ticks = stall_ms > 0 ? ms_to_ticks((uint64_t)stall_ms) : 0;
    /* HV_JIT_CAP (testing): MB of the region to use from the start, not only after the first full flush, so a
       device reaches its full flushes in minutes (henge-env.txt on iOS). */
    if (getenv("HV_JIT_CAP")) hv_knob[HV_K_JITCAP] = atoi(getenv("HV_JIT_CAP"));
    m->jit.limit = hv_knob[HV_K_JITCAP] > 0 ? ((size_t)hv_knob[HV_K_JITCAP] << 20) / sizeof(uint32_t) : 0;
    /* The TLB layout (cpu.h): HV_TLBT from the environment here too, so the Mac tool and the tests can pick it. */
    hv_knob[HV_K_TLBT] = getenv("HV_TLBT") ? atoi(getenv("HV_TLBT")) : 1; /* table-major unless asked: 9-20% faster in 5 of 6 paired rounds of the mix */
    hv_tlb_tmajor = hv_knob[HV_K_TLBT] != 0;
    m->hle_rt = getenv("HV_HLE_RT") ? atoi(getenv("HV_HLE_RT")) != 0 : 1;
    m->hle_rt_mem = getenv("HV_HLE_RT_MEM") ? atoi(getenv("HV_HLE_RT_MEM")) != 0 : 1;
    m->hle_rt_stats = getenv("HV_HLE_RT_STATS") != NULL;
    /* HV_MOVIMM=1: constants built in registers instead of loaded from the pool (translate.c put_lit). Off: no
       measured gain (Mac mix 24.1 s either way, 2026-11-08); the tests pass with it on (HV_MOVIMM=1 make test). */
    hv_knob[HV_K_MOVIMM] = getenv("HV_MOVIMM") ? atoi(getenv("HV_MOVIMM")) : 0;
    /* On unless asked: the Mac bench (2026-11-08) posted 130-400 raced remote drops/s with it against 710-1370
       without (most walks a drop met were of other pages), and the phone's login storm waits up to 24% of a CPU. */
    hv_knob[HV_K_WALKLOG] = getenv("HV_WALK_LOG") ? atoi(getenv("HV_WALK_LOG")) : 1;
    /* On unless asked: a loop's conditional branch back tests exit_req in the hot part instead of its exit
       doing so, which lets chaining take the guest's branch straight to the target block (one taken branch an
       iteration instead of two). Mac bench 2026-12-11, 25 rounds, median JIT/native: a two-instruction chained
       loop 2.02x -> 1.12x, a jump-table loop 1.09x -> 0.96x; nothing else moved (see the PR). HV_HOIST_CHECK=0
       turns it off, and HV_EXIT_CHECKS still overrides it either way. */
    hv_knob[HV_K_HOIST] = getenv("HV_HOIST_CHECK") ? atoi(getenv("HV_HOIST_CHECK")) : 1;
    /* On unless asked: a code change used to drop every CPU's whole branch cache (~100/s with JavaScriptCore's JIT
       on the Mac bench, 300-390K refills/s after); now only the page's targets (Mac 2026-11-09: resets 195 -> 2/s,
       a JIT check of 200 recompiled functions correct; bench times the same within noise). */
    hv_knob[HV_K_IJCPAGES] = getenv("HV_IJC_PAGES") ? atoi(getenv("HV_IJC_PAGES")) : 1;
    hv_knob[HV_K_DNSPROXY] = getenv("HV_DNS_PROXY") ? atoi(getenv("HV_DNS_PROXY")) : 1;
    hv_knob[HV_K_RANGEDROP] = getenv("HV_RANGE_DROP") ? atoi(getenv("HV_RANGE_DROP")) : 2048;
    hv_knob[HV_K_SYNCWAIT] = getenv("HV_SYNC_WAIT") ? atoi(getenv("HV_SYNC_WAIT")) : 1;
    /* HV_TLB_FLUSH_ALL=1: a whole-TLB flush clears all four tables instead of the entries logged as filled (issue #75
       measured the logged clear ~2.4-2.9 s slower over a cold boot on a Mac; off until a device A/B says the same). */
    if (getenv("HV_TLB_FLUSH_ALL")) hv_knob[HV_K_FLUSHALL] = atoi(getenv("HV_TLB_FLUSH_ALL"));
    /* So the tests can run the translator these ways too (the iOS and --phone paths read them in knobs_init). */
    if (getenv("HV_SUPERBLOCKS")) hv_knob[HV_K_SUPERBLOCKS] = atoi(getenv("HV_SUPERBLOCKS"));
    if (getenv("HV_GROUPS")) hv_knob[HV_K_GROUPS] = atoi(getenv("HV_GROUPS"));
    if (getenv("HV_SHARED_KEEP")) hv_knob[HV_K_SHAREDKEEP] = atoi(getenv("HV_SHARED_KEEP"));
    if (getenv("HV_SHARED_IJC")) hv_knob[HV_K_SHAREDIJC] = atoi(getenv("HV_SHARED_IJC"));
    hv_knob[HV_K_HLE] = getenv("HV_HLE") ? atoi(getenv("HV_HLE")) : 1;
    /* HV_SMC_FINE: a write into a code page only invalidates its translations when it lands in
       a 256-byte chunk a translation depends on (or a translation of the page is in flight). */
    hv_knob[HV_K_SMCFINE] = getenv("HV_SMC_FINE") ? atoi(getenv("HV_SMC_FINE")) : 1;
    hv_hle_init();
    /* The exact check for an access in a page's last 15 bytes, in the access's out-of-line path (code size only):
       on the phone, Golden Gate's boot and login send 80-240K such accesses a second to the helper without it. It
       costs ~13% of the code (Mac 2026-11-09: 296-300 against 259-261 bytes a block), and the phone's code cache
       fills every 40-60 s: worth a phone A/B (HV_RECHECK 0 vs 1 over a login), not a Mac one (~7K such accesses/s). */
    hv_knob[HV_K_RECHECK] = getenv("HV_RECHECK") ? atoi(getenv("HV_RECHECK")) : 1;
    /* As many blocks as the region holds (a block is at least ~160 bytes of
       code), so the region filling, not this table, is what flushes; two
       chainable exits each at most. Untouched entries cost nothing. */
    const char *compact = getenv("HV_COMPACT_JIT_METADATA");
    m->compact_jit_metadata = compact && atoi(compact) != 0;
    if (m->compact_jit_metadata && !hv_jit_metadata_compact_supported(&m->jit)) {
        fprintf(stderr, "hengevm: compact JIT metadata cannot represent this JIT region\n");
        errno = EOVERFLOW;
        return -1;
    }
    size_t bytes = m->jit.capacity * sizeof(uint32_t);
    m->max_blocks = (uint32_t)(bytes / 160 < 4096 ? 4096 : bytes / 160);
    m->max_slots = m->max_blocks * 2;
    /* Two-generation JIT (nursery + tenured), inspired by stambha's young/tenured ring:
       new blocks enter nursery; live blocks evicted on a minor flush are recorded in a 1 MB
       Bloom filter so blocks needed again promote straight into tenured (zero hot-path counters).
       Tenured slots never chain directly into young blocks, avoiding reverse-edge tables. */
    /* Multi-part ring JIT (inspired by stambha's ring.rs + code_slots.rs + churn.rs):
       splits the JIT region into N equal parts (16 MiB each at 384 MiB -> 24 parts).
       When full, evicts ONE part: IC IVAU hole parts (>=75% dead) -> aged tenured ->
       young FIFO -> least-entered tenured, with a 4 MiB ghost table to tell ring
       evictions apart from SMC invalidations. Falls back to legacy 2-gen (HV_JIT_RING=0)
       or single-gen (HV_JIT_GEN=0). */
    const char *gen_env = getenv("HV_JIT_GEN");
    int want_gen = gen_env ? atoi(gen_env) != 0 : 1;
    const char *ring_env = getenv("HV_JIT_RING");
    int want_ring = ring_env ? atoi(ring_env) != 0 : want_gen;
    size_t eff_words = m->jit.limit && m->jit.limit < m->jit.capacity ? m->jit.limit : m->jit.capacity;
    size_t total_chunks = eff_words / HV_JIT_CHUNK_WORDS;
    m->jit_ring_on = 0;
    memset(&m->ring, 0, sizeof m->ring);
    m->ring.open_part[0] = 0xff;
    m->ring.open_part[1] = 0xff;
    m->churn = NULL;
    m->xslot_free_head = 0;
    if (want_ring && total_chunks >= 12) {
        const char *pmb_env = getenv("HV_RING_PART_MB");
        size_t part_chunks = pmb_env && atoi(pmb_env) > 0 ? (size_t)atoi(pmb_env)
                           : total_chunks >= 128 ? 16 : total_chunks >= 32 ? 4 : 2;
        if (part_chunks < 2) part_chunks = 2;
        if (part_chunks > 64) part_chunks = 64;
        size_t nparts = total_chunks / part_chunks;
        while (nparts > HV_RING_MAX_PARTS) {
            part_chunks *= 2;
            nparts = total_chunks / part_chunks;
        }
        if (nparts >= 4) {
            uint32_t blk_stride = (uint32_t)(m->max_blocks / nparts) & ~31u;
            if (blk_stride >= 128) {
                m->churn = calloc(HV_CHURN_SIZE, sizeof *m->churn);
                if (!m->churn) return -1;
                const char *nmb_env = getenv("HV_JIT_NURSERY_MB");
                size_t yp = nmb_env && atoi(nmb_env) > 0
                                ? ((size_t)atoi(nmb_env) + part_chunks - 1) / part_chunks
                                : (nparts / 4);
                if (yp < 1) yp = 1;
                if (yp > nparts / 2) yp = nparts / 2;
                m->jit_ring_on = 1;
                m->jit_gen_on = 0;
                m->ring.nparts = (uint32_t)nparts;
                m->ring.part_chunks = (uint32_t)part_chunks;
                m->ring.part_words = (uint32_t)(part_chunks * HV_JIT_CHUNK_WORDS);
                m->ring.blk_stride = blk_stride;
                m->ring.slot_stride = blk_stride * 2u;
                m->ring.young_parts = (uint32_t)yp;
                for (uint32_t p = 0; p < m->ring.nparts; p++) {
                    m->ring.parts[p].reuse_blk_hi = blk_stride;
                    m->ring.parts[p].reuse_slot_hi = blk_stride * 2u;
                    m->ring.parts[p].part_gen = 1;
                }
                m->max_blocks = m->ring.blk_stride * m->ring.nparts;
                m->max_slots = m->ring.slot_stride * m->ring.nparts;
                m->young_block_base = m->max_blocks;
                m->young_slot_base = m->max_slots;
                m->young_nslots = m->max_slots;
                if (ring_env || total_chunks >= 64)
                    fprintf(stderr, "hengevm: jit-ring: on (%u parts x %u MiB = %u MiB, young target %u/%u MiB, %u blk/part, 4 MiB churn)\n",
                            m->ring.nparts, m->ring.part_chunks, m->ring.nparts * m->ring.part_chunks,
                            m->ring.young_parts * m->ring.part_chunks, m->ring.nparts * m->ring.part_chunks,
                            m->ring.blk_stride);
            }
        }
    }
    if (!m->jit_ring_on && want_gen && total_chunks >= 4) {
        const char *nmb_env = getenv("HV_JIT_NURSERY_MB");
        size_t nchunks = nmb_env && atoi(nmb_env) > 0 ? (size_t)atoi(nmb_env) : (total_chunks / 4);
        if (nchunks < 2) nchunks = 2;
        if (nchunks > total_chunks / 2) nchunks = total_chunks / 2;
        if (nchunks >= total_chunks - 1) nchunks = total_chunks - 2;
        size_t tchunks = total_chunks - nchunks;
        uint32_t y_base = (uint32_t)((uint64_t)m->max_blocks * tchunks / total_chunks) & ~31u;
        if (y_base >= 128 && y_base + 128 <= m->max_blocks) {
            m->evicted_filter = calloc(HV_EVICTED_FILTER_BYTES, 1);
            if (!m->evicted_filter) return -1;
            m->jit_gen_on = 1;
            m->jit.tenured_cap = tchunks * HV_JIT_CHUNK_WORDS;
            m->jit.nursery_base = m->jit.tenured_cap;
            m->jit.nursery_cap = nchunks * HV_JIT_CHUNK_WORDS;
            m->jit.nursery_used = 0;
            m->young_block_base = y_base;
            m->young_slot_base = y_base * 2;
            m->young_nslots = m->young_slot_base;
            if (gen_env || total_chunks >= 64)
                fprintf(stderr, "hengevm: jit-gen: on (%zu MiB tenured + %zu MiB nursery, %u/%u blocks)\n",
                        tchunks, nchunks, y_base, m->max_blocks - y_base);
        }
    }
    if (!m->jit_ring_on && !m->jit_gen_on) {
        m->young_block_base = m->max_blocks;
        m->young_slot_base = m->max_slots;
        m->young_nslots = m->max_slots;
        if (gen_env && !want_gen) fprintf(stderr, "hengevm: jit-gen: off (HV_JIT_GEN=0)\n");
    }
    m->blocks_reuse_hi = m->young_block_base;
    m->young_blocks_reuse_hi = m->max_blocks;
    m->slots_reuse_hi = m->young_slot_base;
    m->young_slots_reuse_hi = m->max_slots;
    m->blocks = calloc(m->max_blocks, sizeof(HvBlock));
    if (!m->blocks) return -1;
    m->stop_pc = ~0ull;
    m->stop_pc2 = ~0ull;
    m->chain = 1;
    m->slots = calloc(m->max_slots, sizeof *m->slots);
    m->slot_info = calloc(m->max_slots, sizeof *m->slot_info);
    size_t metadata_entry = hv_jit_metadata_entry_bytes(m);
    m->slot_site.entries = calloc(m->max_slots, metadata_entry);
    m->slot_stub.entries = calloc(m->max_slots, metadata_entry);
    m->slot_cond.entries = calloc(m->max_slots, metadata_entry);
    m->slot_xbit = calloc(((size_t)m->max_slots + 63u) / 64u, sizeof *m->slot_xbit);
    m->cold_va_nchunks = (uint32_t)((m->jit.capacity + HV_JIT_CHUNK_WORDS - 1) / HV_JIT_CHUNK_WORDS);
    m->cold_va = calloc(m->cold_va_nchunks ? m->cold_va_nchunks : 1, sizeof *m->cold_va);
    if (!m->slots || !m->slot_info || !m->slot_site.entries || !m->slot_stub.entries || !m->slot_cond.entries || !m->slot_xbit || !m->cold_va) return -1;
    for (int i = 0; i < HV_MAX_CPUS; i++) { /* untouched pages cost nothing, so every CPU gets its tables now */
        HvPerCpu *p = &m->percpu[i];
        p->ijc = calloc(HV_IJC_TABLES * HV_IJC_TABLE_BYTES / 8, 8);
        p->ucode = calloc(1u << HV_UCODE_BITS, 8);
        p->cid_chunks = calloc(65536, sizeof *p->cid_chunks);
        if (!p->ijc || !p->ucode || !p->cid_chunks) return -1;
        for (int k = 0; k < HV_STASHES; k++) {
            p->stash[k].slot = calloc(HV_STASH_CAP, sizeof *p->stash[k].slot);
            p->stash[k].ent = calloc(HV_STASH_CAP, sizeof *p->stash[k].ent);
            if (!p->stash[k].slot || !p->stash[k].ent) return -1;
        }
        for (int g = 0; g < HV_SHARED_TLB_SLOTS; g++) {
            p->shared_tlb[g].slot = calloc(HV_SHARED_TLB_CAP, sizeof *p->shared_tlb[g].slot);
            p->shared_tlb[g].ent = calloc(HV_SHARED_TLB_CAP, sizeof *p->shared_tlb[g].ent);
            if (!p->shared_tlb[g].slot || !p->shared_tlb[g].ent) return -1;
        }
    }
    return 0;
}

__thread HvCpu *hv_self;

void hv_dev_lock_named(HvMachine *m, const char *name) {
    uint64_t stall = m->stall_ticks;
    const char *who = name ? name : "dev";
    if (pthread_mutex_trylock(&m->dev_mu) != 0) {
        uint64_t t0 = (m->stats_interval || stall) ? mach_absolute_time() : 0;
        const char *prev = stall ? __atomic_load_n(&m->dev_last_holder, __ATOMIC_RELAXED) : NULL;
        pthread_mutex_lock(&m->dev_mu);
        if (t0) {
            uint64_t dt = mach_absolute_time() - t0;
            if (m->stats_interval) {
                m->stats.dev_waits++;
                m->stats.dev_wait_ticks += dt;
            }
            if (stall && dt >= stall)
                hv_stall_log("dev_mu wait %.1f ms for %s (cpu %d; held by %s)", hv_ticks_to_ms(dt),
                             who, hv_self ? (int)hv_self->index : -1, prev ? prev : "?");
        }
    }
    if (m->dev_hold_depth++ == 0) {
        m->dev_hold_name = who;
        m->dev_hold_cpu = hv_self ? (int)hv_self->index : -1;
        m->dev_hold_t0 = stall ? mach_absolute_time() : 0;
        if (stall) __atomic_store_n(&m->dev_last_holder, who, __ATOMIC_RELAXED);
    }
}

void hv_dev_lock(HvMachine *m) {
    hv_dev_lock_named(m, "dev");
}

void hv_dev_note_holder(HvMachine *m, const char *name) {
    if (!m || !m->stall_ticks || !name) return;
    m->dev_hold_name = name;
    __atomic_store_n(&m->dev_last_holder, name, __ATOMIC_RELAXED);
}

void hv_dev_unlock(HvMachine *m) {
    uint64_t stall = m->stall_ticks, hold_dt = 0;
    const char *who = NULL;
    int cpu = -1;
    if (--m->dev_hold_depth == 0) {
        if (stall && m->dev_hold_t0) {
            hold_dt = mach_absolute_time() - m->dev_hold_t0;
            who = m->dev_hold_name;
            cpu = m->dev_hold_cpu;
        }
        m->dev_hold_t0 = 0;
        if (stall) __atomic_store_n(&m->dev_last_holder, NULL, __ATOMIC_RELAXED);
    }
    pthread_mutex_unlock(&m->dev_mu);
    if (stall && hold_dt >= stall)
        hv_stall_log("dev_mu hold %.1f ms by %s (cpu %d)", hv_ticks_to_ms(hold_dt),
                     who ? who : "dev", cpu);
}

static uint64_t post_locked_done(HvCpu *target, HvPerCpu *p) {
    uint64_t seq = __atomic_add_fetch(&p->req_seq, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&p->req_mu);
    __atomic_store_n(&target->exit_req, 1, __ATOMIC_SEQ_CST);
    __asm__ volatile("sev" ::: "memory"); /* a WFE waiting in place (wfe() in dispatch.c) sees it now */
    if (target->m->stats_interval) target->m->stats.kick_src[0]++;
    return seq;
}

uint64_t hv_cpu_post_tlbi(HvCpu *target, uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2, uint64_t xt) {
    HvPerCpu *p = target->pc_state;
    pthread_mutex_lock(&p->req_mu);
    if (p->nreq < sizeof p->req / sizeof p->req[0]) {
        p->req[p->nreq].op1 = op1, p->req[p->nreq].crn = crn, p->req[p->nreq].crm = crm, p->req[p->nreq].op2 = op2;
        p->req[p->nreq].xt = xt;
        p->nreq++;
    } else {
        p->req_flags |= HV_REQ_TLB_ALL; /* too many queued: drop everything instead */
    }
    return post_locked_done(target, p);
}

/* Code changed in a page whose blocks were cached as branch targets at VA page v (| 2), or v = 1: only the return
   predictions. Deduplicated in the queue; too many distinct queued pages: the whole branch cache instead. */
uint64_t hv_cpu_post_ijc_page(HvCpu *target, uint64_t v) {
    HvPerCpu *p = target->pc_state;
    pthread_mutex_lock(&p->req_mu);
    if (!(p->req_flags & HV_REQ_IJC_RESET)) {
        int dup = 0;
        for (uint32_t i = 0; i < p->nijc_page; i++)
            if (p->ijc_page[i] == v) { dup = 1; break; }
        if (!dup) {
            if (p->nijc_page < sizeof p->ijc_page / sizeof p->ijc_page[0])
                p->ijc_page[p->nijc_page++] = v;
            else
                p->req_flags |= HV_REQ_IJC_RESET;
        }
    }
    return post_locked_done(target, p);
}

uint64_t hv_cpu_post(HvCpu *target, uint32_t flags) {
    HvPerCpu *p = target->pc_state;
    pthread_mutex_lock(&p->req_mu);
    p->req_flags |= flags;
    return post_locked_done(target, p);
}

/* HV_SYNC_WAIT: a CPU waiting for another's acknowledgement sleeps (after a short spin) instead of
   spinning and yielding, so a host core is free for the CPU it waits on: the phone has two fast cores
   for three guest CPUs, the display and the app. The kernel's compare-and-wait on a 32-bit word. */
extern int __ulock_wait(uint32_t operation, void *addr, uint64_t value, uint32_t timeout_us);
extern int __ulock_wake(uint32_t operation, void *addr, uint64_t wake_value);
#define HV_UL_COMPARE_AND_WAIT 1u
#define HV_ULF_WAKE_ALL 0x100u
#define HV_ULF_NO_ERRNO 0x1000000u

/* Wake whoever sleeps on p's ack_seq (it moved, or p stopped using its TLB). */
static void ack_wake(HvPerCpu *p) {
    if (__atomic_load_n(&p->ack_waiters, __ATOMIC_SEQ_CST))
        __ulock_wake(HV_UL_COMPARE_AND_WAIT | HV_ULF_WAKE_ALL | HV_ULF_NO_ERRNO, &p->ack_seq, 0);
}

void hv_cpu_ack_wake(HvCpu *cpu) {
    if (cpu->pc_state) ack_wake(cpu->pc_state);
}

void hv_cpu_process_requests(HvCpu *cpu) {
    HvPerCpu *p = cpu->pc_state;
    uint64_t seq = __atomic_load_n(&p->req_seq, __ATOMIC_ACQUIRE);
    if (seq == __atomic_load_n(&p->ack_seq, __ATOMIC_RELAXED)) return;
    static __thread struct { uint32_t op1, crn, crm, op2; uint64_t xt; } q[64];
    static __thread uint64_t pages[128];
    pthread_mutex_lock(&p->req_mu);
    seq = p->req_seq;
    uint32_t flags = p->req_flags, n = p->nreq, npages = p->nijc_page;
    memcpy(q, p->req, n * sizeof q[0]);
    memcpy(pages, p->ijc_page, npages * sizeof pages[0]);
    p->req_flags = 0;
    p->nreq = 0;
    p->nijc_page = 0;
    pthread_mutex_unlock(&p->req_mu);
    if (flags & HV_REQ_TLB_ALL) {
        cpu->m->stats.flush_why[7]++;
        hv_tlb_flush(cpu);
    } else {
        for (uint32_t i = 0; i < n; i++) hv_tlbi_apply(cpu, q[i].op1, q[i].crn, q[i].crm, q[i].op2, q[i].xt);
    }
    if (flags & HV_REQ_IJC_RESET) {
        hv_ijc_reset(cpu, 0);
        hv_ijc_reset(cpu, 1);
    } else if (flags & HV_REQ_IJC_USER_RESET) {
        hv_ijc_reset(cpu, 0);
        /* Preserve any queued kernel code-page or return-prediction drops from the same batch. */
        for (uint32_t i = 0; i < npages; i++)
            if (pages[i] == 1 || ((pages[i] >> 55) & 1)) hv_ijc_drop_code_page(cpu, pages[i]);
    } else {
        for (uint32_t i = 0; i < npages; i++) hv_ijc_drop_code_page(cpu, pages[i]);
    }
    __atomic_store_n(&p->ack_seq, seq, __ATOMIC_RELEASE);
    ack_wake(p);
}

void hv_cpu_sync(HvCpu *self, HvCpu *target, uint64_t seq) {
    HvPerCpu *t = target->pc_state, *s = self ? self->pc_state : NULL;
    HvMachine *mm = target->m;
    uint64_t stall = mm->stall_ticks;
    uint64_t t0 = (mm->stats_interval || stall) ? mach_absolute_time() : 0;
    uint64_t ic0 = stall ? __atomic_load_n(&target->icount, __ATOMIC_RELAXED) : 0;
    if (s) {
        __atomic_store_n(&s->tlb_live, 0, __ATOMIC_SEQ_CST); /* others need not wait for this one meanwhile */
        ack_wake(s);
    }
    int mode = hv_knob[HV_K_SYNCWAIT];
    int sleep = mode == 2 ? __atomic_load_n(&host_thermal_pressure, __ATOMIC_RELAXED) : mode;
    int probed = !mm->stats_interval, probed_long = !mm->stats_interval;
    if (s) __atomic_store_n(&s->phase, HV_PHASE_SYNC, __ATOMIC_RELAXED);
    uint32_t spins = 0;
    for (;; spins++) {
        uint64_t ack = __atomic_load_n(&t->ack_seq, __ATOMIC_ACQUIRE);
        if (ack >= seq) break;
        if (!probed && !(spins & 63) && mach_absolute_time() - t0 >= 2400) { /* 100 us: what is it doing? */
            probed = 1;
            thread_basic_info_data_t ti;
            mach_msg_type_number_t cnt = THREAD_BASIC_INFO_COUNT;
            int on = !t->thread || (thread_info(t->thread, THREAD_BASIC_INFO, (thread_info_t)&ti, &cnt) == KERN_SUCCESS && ti.run_state == TH_STATE_RUNNING);
            mm->stats.sync_probe[on ? 1 : 0]++;
            if (__atomic_load_n(&t->walk_seq, __ATOMIC_RELAXED) & 1) mm->stats.sync_probe[2]++;
            if (__atomic_load_n(&t->ijc_seq, __ATOMIC_RELAXED) & 1) mm->stats.sync_probe[3]++;
        }
        if (probed && !probed_long && !(spins & 63) && mach_absolute_time() - t0 >= 24000) { /* 1 ms */
            probed_long = 1;
            thread_basic_info_data_t ti;
            mach_msg_type_number_t cnt = THREAD_BASIC_INFO_COUNT;
            int on = !t->thread || (thread_info(t->thread, THREAD_BASIC_INFO, (thread_info_t)&ti, &cnt) == KERN_SUCCESS && ti.run_state == TH_STATE_RUNNING);
            mm->stats.sync_phase[on ? __atomic_load_n(&t->phase, __ATOMIC_RELAXED) % 5 : 5]++;
        }
        /* A long acknowledgement wait should not keep burning a host core, even
           without thermal pressure: sleep in bounded slices (the halt-poll rule)
           so the CPU being waited on (or the host's UI) gets the core instead. */
        if (probed && mode == 2) sleep = 1;
        if (!__atomic_load_n(&t->tlb_live, __ATOMIC_SEQ_CST)) break; /* parked: it does the work before it runs again */
        if (self) hv_cpu_process_requests(self);
        if (sleep && spins >= 64) {
            __atomic_add_fetch(&t->ack_waiters, 1, __ATOMIC_SEQ_CST);
            /* Asleep until ack_seq's low word moves or 100 us pass (a missed wake costs no more than that). */
            if (__atomic_load_n(&t->ack_seq, __ATOMIC_SEQ_CST) == ack && __atomic_load_n(&t->tlb_live, __ATOMIC_SEQ_CST))
                __ulock_wait(HV_UL_COMPARE_AND_WAIT | HV_ULF_NO_ERRNO, &t->ack_seq, (uint32_t)ack, 100);
            __atomic_sub_fetch(&t->ack_waiters, 1, __ATOMIC_SEQ_CST);
        } else if (spins > 200) {
            sched_yield();
        }
    }
    if (s) {
        __atomic_store_n(&s->tlb_live, 1, __ATOMIC_SEQ_CST);
        hv_cpu_process_requests(self); /* anything that came in while we were not live */
        __atomic_store_n(&s->phase, HV_PHASE_HELPER, __ATOMIC_RELAXED); /* TLBIs are waited for from a helper */
    }
    if (t0) {
        uint64_t dt = mach_absolute_time() - t0;
        if (mm->stats_interval) {
            int b = dt < 240 ? 0 : dt < 2400 ? 1 : dt < 24000 ? 2 : 3; /* 24 MHz ticks */
            mm->stats.syncs++;
            mm->stats.sync_ticks += dt;
            mm->stats.sync_len[b]++;
            mm->stats.sync_len_ticks[b] += dt;
        }
        if (stall && dt >= stall) {
            thread_basic_info_data_t ti;
            mach_msg_type_number_t cnt = THREAD_BASIC_INFO_COUNT;
            int on = !t->thread || (thread_info(t->thread, THREAD_BASIC_INFO, (thread_info_t)&ti, &cnt) == KERN_SUCCESS && ti.run_state == TH_STATE_RUNNING);
            uint64_t ic1 = __atomic_load_n(&target->icount, __ATOMIC_RELAXED);
            hv_stall_log("tlbi-ack %.1f ms cpu %d -> cpu %d (spins %u, target_live %d, target %s phase %u, ic+%llu pc %llx el%u ex=%u req=%llu ack=%llu wait=%llu nreq=%u flags=%#x stw=%d fp=%d)",
                         hv_ticks_to_ms(dt), self ? (int)self->index : -1, (int)target->index,
                         spins, __atomic_load_n(&t->tlb_live, __ATOMIC_RELAXED),
                         on ? "on" : "off", __atomic_load_n(&t->phase, __ATOMIC_RELAXED),
                         (unsigned long long)(ic1 - ic0),
                         (unsigned long long)__atomic_load_n(&target->pc, __ATOMIC_RELAXED),
                         __atomic_load_n(&target->el, __ATOMIC_RELAXED),
                         __atomic_load_n(&target->exit_req, __ATOMIC_RELAXED),
                         (unsigned long long)__atomic_load_n(&t->req_seq, __ATOMIC_RELAXED),
                         (unsigned long long)__atomic_load_n(&t->ack_seq, __ATOMIC_RELAXED),
                         (unsigned long long)seq,
                         __atomic_load_n(&t->nreq, __ATOMIC_RELAXED),
                         __atomic_load_n(&t->req_flags, __ATOMIC_RELAXED),
                         __atomic_load_n(&mm->stw_active, __ATOMIC_RELAXED),
                         __atomic_load_n(&mm->flush_pending, __ATOMIC_RELAXED));
        }
    }
}

void hv_big_lock(HvMachine *m) {
    if (!m->big_lock_on) return;
    pthread_mutex_lock(&m->big_mu);
    uint64_t me = m->big_next++;
    while (m->big_serving != me) pthread_cond_wait(&m->big_cv, &m->big_mu);
    pthread_mutex_unlock(&m->big_mu);
}

void hv_big_unlock(HvMachine *m) {
    if (!m->big_lock_on) return;
    pthread_mutex_lock(&m->big_mu);
    m->big_serving++;
    pthread_cond_broadcast(&m->big_cv);
    pthread_mutex_unlock(&m->big_mu);
}

void hv_big_yield(HvMachine *m) {
    if (!m->big_lock_on) return;
    pthread_mutex_lock(&m->big_mu);
    int waiting = m->big_next - m->big_serving > 1;
    pthread_mutex_unlock(&m->big_mu);
    if (!waiting) return;
    hv_big_unlock(m);
    hv_big_lock(m);
}

/* Make cpu leave its block at its next checked exit (and end an in-place WFE wait). */
void hv_cpu_kick(HvCpu *cpu) {
    __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_SEQ_CST);
    __asm__ volatile("sev" ::: "memory");
}

/* Return tables: nothing to return to. A tag is never 0: salts are not, and no VA has their bits. */
void hv_ret_clear(HvCpu *cpu) {
    memset(cpu->ret_tab, 0, sizeof cpu->ret_tab);
    cpu->ret_salt[0] = cpu->ret_salt[1] = 1ull << 48;
}

void hv_cpu_wake(HvCpu *cpu) {
    __atomic_store_n(&cpu->exit_req, 1, __ATOMIC_SEQ_CST);
    __asm__ volatile("sev" ::: "memory");
    if (cpu->m->stats_interval) cpu->m->stats.kick_src[1]++;
    HvPerCpu *p = cpu->pc_state;
    pthread_mutex_lock(&p->wake_mu);
    p->wake_pending = 1;
    pthread_cond_signal(&p->wake_cv);
    pthread_mutex_unlock(&p->wake_mu);
}

void hv_machine_kick_all(HvMachine *m) {
    if (m->stats_interval) m->stats.kick_src[2]++;
    for (int i = 0; i < m->ncpus; i++)
        if (m->cpus[i]) __atomic_store_n(&m->cpus[i]->exit_req, 1, __ATOMIC_SEQ_CST);
    __asm__ volatile("sev" ::: "memory");
}

void hv_machine_halt(HvMachine *m, enum HvHaltReason reason) {
    for (int i = 0; i < m->ncpus; i++) if (m->cpus[i]) {
        /* CPU_ON resets a parked CPU under this lock. It must not erase a
           terminal halt while another CPU is shutting the machine down. */
        HvPerCpu *p = m->cpus[i]->pc_state;
        pthread_mutex_lock(&p->wake_mu);
        int running = HV_HALT_NONE;
        atomic_compare_exchange_strong(&m->cpus[i]->halted, &running, reason);
        pthread_mutex_unlock(&p->wake_mu);
    }
    /* CPU_OFF sleeps on wake_cv without a timeout. exit_req/SEV alone only
       interrupts translated code and cannot release that condition wait. */
    for (int i = 0; i < m->ncpus; i++)
        if (m->cpus[i]) hv_cpu_wake(m->cpus[i]);
}

/* Device work is for CPU 0, which polls the devices. */
void hv_machine_wake(HvMachine *m) {
    if (m->stats_interval) m->stats.kick_src[3]++;
    if (m->cpu) hv_cpu_wake(m->cpu);
}

void hv_machine_free(HvMachine *m) {
    hv_jit_region_close(&m->jit);
    for (int i = 0; i < m->nram; i++) {
        free(m->ram[i].code_pages);
        free(m->ram[i].tenured_code_pages);
        free(m->ram[i].page_gen);
        free(m->ram[i].smc_mask);
        free(m->ram[i].tenured_smc_mask);
        free(m->ram[i].xlating);
        free(m->ram[i].whint);
        free(m->ram[i].ijc_va);
        free(m->ram[i].ijc_va2);
        free(m->ram[i].xhead);
        free(m->ram[i].young_xhead);
    }
    free(m->blocks);
    free(m->evicted_filter);
    free(m->churn);
    for (uint32_t p = 0; p < HV_RING_MAX_PARTS; p++) {
        free(m->ring.parts[p].xids);
        m->ring.parts[p].xids = NULL;
        free(m->ring.parts[p].in_slots);
        m->ring.parts[p].in_slots = NULL;
    }
    for (int i = 0; i < HV_MAX_CPUS; i++) {
        /* hv_run keeps a thread send right for statistics; CPU workers have ended. */
        if (m->percpu[i].thread) mach_port_deallocate(mach_task_self(), m->percpu[i].thread);
        free(m->percpu[i].ijc);
        free(m->percpu[i].ucode);
        free(m->percpu[i].cid_chunks);
        for (int k = 0; k < HV_STASHES; k++) {
            free(m->percpu[i].stash[k].slot);
            free(m->percpu[i].stash[k].ent);
        }
        for (int g = 0; g < HV_SHARED_TLB_SLOTS; g++) {
            free(m->percpu[i].shared_tlb[g].slot);
            free(m->percpu[i].shared_tlb[g].ent);
        }
        if (m->locks_initialized) {
            pthread_mutex_destroy(&m->percpu[i].wake_mu);
            pthread_cond_destroy(&m->percpu[i].wake_cv);
            pthread_mutex_destroy(&m->percpu[i].req_mu);
        }
    }
    free(m->slots);
    free(m->slot_info);
    free(m->slot_site.entries);
    free(m->slot_stub.entries);
    free(m->slot_cond.entries);
    free(m->slot_xbit);
    free(m->xslot_hash);
    for (uint32_t c = 0; c < HV_XSLOT_MAX_CHUNKS; c++) free(m->xslot_chunks[c]);
    free(m->young_xslot_hash);
    for (uint32_t c = 0; c < HV_XSLOT_MAX_CHUNKS; c++) free(m->young_xslot_chunks[c]);
    if (m->cold_va) {
        for (uint32_t i = 0; i < m->cold_va_nchunks; i++)
            for (uint32_t s = 0; s < HV_COLD_VA_SLABS; s++) free(m->cold_va[i].slabs[s]);
        free(m->cold_va);
    }
    if (m->locks_initialized) {
        pthread_mutex_destroy(&m->big_mu);
        pthread_cond_destroy(&m->big_cv);
        pthread_mutex_destroy(&m->dev_mu);
        pthread_mutex_destroy(&m->tr_mu);
        pthread_mutex_destroy(&m->stw_mu);
        pthread_cond_destroy(&m->stw_cv);
    }
    memset(m, 0, sizeof *m);
}

int hv_machine_add_ram(HvMachine *m, uint64_t pa, uint64_t size, void *host, int readonly) {
    if (m->nram == HV_MAX_RAM) return -1;
    HvRam *r = &m->ram[m->nram++];
    r->pa = pa;
    r->size = size;
    r->host = host;
    r->readonly = readonly;
    size_t pages = (size + (1u << HV_TLB_PAGE_BITS) - 1) >> HV_TLB_PAGE_BITS;
    r->pages_log2 = 0;
    while ((1ull << r->pages_log2) < pages) r->pages_log2++;
    /* A power of two, so translated code bounds-checks a page index with one shift (IC IVAU). */
    r->code_pages = calloc((size_t)1 << r->pages_log2, 1);
    r->tenured_code_pages = m->jit_gen_on ? calloc((size_t)1 << r->pages_log2, 1) : NULL;
    if (!m->main_ram || size > m->main_ram->size) m->main_ram = r;
    r->page_gen = calloc(pages, sizeof *r->page_gen);
    r->smc_mask = calloc(pages, sizeof *r->smc_mask);
    r->tenured_smc_mask = m->jit_gen_on ? calloc(pages, sizeof *r->tenured_smc_mask) : NULL;
    r->xlating = calloc(pages, sizeof *r->xlating);
    r->npages = pages;
    r->whint = calloc(pages * HV_MAX_CPUS, sizeof *r->whint);
    r->ijc_va = calloc(pages, sizeof *r->ijc_va);
    r->ijc_va2 = calloc(pages, sizeof *r->ijc_va2);
    r->xhead = calloc(pages, sizeof *r->xhead);
    r->young_xhead = m->jit_gen_on ? calloc(pages, sizeof *r->young_xhead) : NULL;
    r->code_hash = getenv("HV_CODE_CHECK") ? calloc(pages, sizeof *r->code_hash) : NULL;
    if (m->jit_gen_on && (!r->tenured_code_pages || !r->tenured_smc_mask || !r->young_xhead)) return -1;
    return r->code_pages && r->page_gen && r->smc_mask && r->xlating && r->whint && r->ijc_va && r->ijc_va2 && r->xhead ? 0 : -1;
}

int hv_machine_add_mmio(HvMachine *m, uint64_t pa, uint64_t size, void *opaque,
                        uint64_t (*read)(void *, uint64_t, unsigned),
                        void (*write)(void *, uint64_t, uint64_t, unsigned), const char *name) {
    if (m->nmmio == HV_MAX_MMIO) return -1;
    m->mmio[m->nmmio++] = (HvMmio){pa, size, opaque, read, write, name, 0};
    return 0;
}

HvRam *hv_ram_lookup(HvMachine *m, uint64_t pa) {
    for (int i = 0; i < m->nram; i++) {
        HvRam *r = &m->ram[i];
        if (pa - r->pa < r->size) return r;
    }
    return NULL;
}

uint32_t *hv_smc_counts;
uint64_t *hv_smc_last;
uint64_t hv_smc_pages, hv_smc_cpu, hv_smc_dma;

static int xslot_hash_grow_pool(HvXSlot *const *chunks, uint32_t **hash_p, uint32_t *cap_p,
                                uint32_t count, uint32_t new_cap) {
    uint32_t *nh = calloc(new_cap, sizeof *nh);
    if (!nh) return -1;
    uint32_t mask = new_cap - 1u;
    for (uint32_t xid = 0; xid < count; xid++) {
        HvXSlot *xs = hv_xslot_at_pool(chunks, xid);
        if (xs->slot == ~0u) continue;
        uint32_t h = (xs->slot * 2654435761u) & mask;
        xs->hnext = nh[h];
        nh[h] = xid + 1u;
    }
    free(*hash_p);
    *hash_p = nh;
    *cap_p = new_cap;
    return 0;
}

void hv_ring_record_in_edge(HvMachine *m, uint32_t dst_p, uint32_t src_p, uint32_t slot) {
    if (!m->jit_ring_on || dst_p >= m->ring.nparts || src_p >= m->ring.nparts || src_p == dst_p) return;
    uint64_t dst_lo = (uint64_t)(uintptr_t)(m->jit.base + (size_t)dst_p * m->ring.part_words);
    uint64_t dst_hi = dst_lo + (uint64_t)m->ring.part_words * sizeof(uint32_t);
    uint64_t prev = __atomic_load_n(&m->slots[slot], __ATOMIC_ACQUIRE);
    if (prev >= dst_lo && prev < dst_hi) return;
    HvRingPart *rp = &m->ring.parts[dst_p];
    __atomic_fetch_or(&rp->in_refs, 1ull << src_p, __ATOMIC_RELEASE);
    if (__atomic_load_n(&rp->in_overflow, __ATOMIC_ACQUIRE)) return;
    uint32_t expected = 0;
    while (!__atomic_compare_exchange_n(&rp->in_lock, &expected, 1u, 1, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
        expected = 0;
#if defined(__aarch64__)
        __asm__ volatile("yield");
#endif
    }
    if (!rp->in_overflow) {
        if (rp->n_in_slots == rp->in_slots_cap) {
            if (rp->in_slots_cap >= HV_RING_IN_SLOTS_MAX) {
                __atomic_store_n(&rp->in_overflow, 1, __ATOMIC_RELEASE);
            } else {
                uint32_t nc = rp->in_slots_cap ? rp->in_slots_cap * 2u : 256u;
                if (nc > HV_RING_IN_SLOTS_MAX) nc = HV_RING_IN_SLOTS_MAX;
                uint32_t *ns = realloc(rp->in_slots, (size_t)nc * sizeof *ns);
                if (!ns) {
                    __atomic_store_n(&rp->in_overflow, 1, __ATOMIC_RELEASE);
                } else {
                    rp->in_slots = ns;
                    rp->in_slots_cap = nc;
                }
            }
        }
        if (!rp->in_overflow) rp->in_slots[rp->n_in_slots++] = slot;
    }
    __atomic_store_n(&rp->in_lock, 0u, __ATOMIC_RELEASE);
}

int hv_xslot_set_xa(HvMachine *m, uint32_t slot, uint64_t xa) {
    if (!xa) return 0;
    if (slot >= m->max_slots) return -1;
    int young = hv_xslot_is_young(m, slot);
    HvXSlot **chunks = young ? m->young_xslot_chunks : m->xslot_chunks;
    uint32_t **hash_p = young ? &m->young_xslot_hash : &m->xslot_hash;
    uint32_t *cap_p = young ? &m->young_xslot_hash_cap : &m->xslot_hash_cap;
    uint32_t *count_p = young ? &m->nyoung_xslots : &m->nxslots;
    uint32_t init_cap = young ? (1u << 16) : (1u << 18);
    uint32_t max_cap = young ? (1u << 21) : (1u << 22);
    pthread_mutex_lock(&m->tr_mu);
    HvXSlot *xs = hv_xslot_find_in_pool(chunks, *hash_p, *cap_p, slot, NULL);
    if (xs) {
        xs->xa = xa;
        xs->xpa = 0;
        pthread_mutex_unlock(&m->tr_mu);
        return 0;
    }
    if (!*hash_p) {
        if (xslot_hash_grow_pool(chunks, hash_p, cap_p, *count_p, init_cap) != 0) {
            pthread_mutex_unlock(&m->tr_mu);
            return -1;
        }
    } else if (*count_p >= *cap_p && *cap_p < max_cap) {
        if (xslot_hash_grow_pool(chunks, hash_p, cap_p, *count_p, *cap_p * 2u) != 0) {
            pthread_mutex_unlock(&m->tr_mu);
            return -1;
        }
    }
    uint32_t xid;
    int reused = 0;
    if (!young && m->jit_ring_on && m->xslot_free_head) {
        xid = m->xslot_free_head - 1u;
        HvXSlot *fx = hv_xslot_at_pool(chunks, xid);
        m->xslot_free_head = fx->hnext;
        reused = 1;
    } else {
        xid = *count_p;
        uint32_t ci = xid >> HV_XSLOT_CHUNK_SHIFT;
        if (ci >= HV_XSLOT_MAX_CHUNKS) {
            pthread_mutex_unlock(&m->tr_mu);
            return -1;
        }
        if (!chunks[ci]) {
            chunks[ci] = calloc(HV_XSLOT_CHUNK, sizeof(HvXSlot));
            if (!chunks[ci]) {
                pthread_mutex_unlock(&m->tr_mu);
                return -1;
            }
        }
    }
    if (!young && m->jit_ring_on) {
        uint32_t p = hv_ring_part_of_slot(m, slot);
        if (p < m->ring.nparts) {
            HvRingPart *rp = &m->ring.parts[p];
            if (rp->nxids == rp->xids_cap) {
                uint32_t nc = rp->xids_cap ? rp->xids_cap * 2u : 256u;
                uint32_t *nx = realloc(rp->xids, (size_t)nc * sizeof *nx);
                if (!nx) {
                    if (reused) {
                        HvXSlot *fx = hv_xslot_at_pool(chunks, xid);
                        fx->hnext = m->xslot_free_head;
                        m->xslot_free_head = xid + 1u;
                    }
                    pthread_mutex_unlock(&m->tr_mu);
                    return -1;
                }
                rp->xids = nx;
                rp->xids_cap = nc;
            }
            rp->xids[rp->nxids++] = xid;
        }
    }
    xs = hv_xslot_at_pool(chunks, xid);
    uint32_t h = (slot * 2654435761u) & (*cap_p - 1u);
    xs->xa = xa;
    xs->xpa = 0;
    xs->slot = slot;
    xs->xnext = 0;
    xs->xprev = 0;
    xs->hnext = (*hash_p)[h];
    (*hash_p)[h] = xid + 1u;
    if (!reused) *count_p = xid + 1u;
    __atomic_fetch_or(&m->slot_xbit[slot >> 6], 1ull << (slot & 63u), __ATOMIC_RELEASE);
    pthread_mutex_unlock(&m->tr_mu);
    return 0;
}

void hv_invalidate_code(HvMachine *m, uint64_t pa) {
    HvRam *r = hv_ram_lookup(m, pa);
    if (!r) return;
    uint64_t pg = (pa - r->pa) >> HV_TLB_PAGE_BITS;
    if (!__atomic_load_n(&r->code_pages[pg], __ATOMIC_SEQ_CST)) return;
    /* Blocks remember the generation they were made under; a stale one is
       retranslated the next time it is looked up. The block running now may
       finish with the old code, as it would with a real instruction pipeline. */
    __atomic_store_n(&r->code_pages[pg], 0, __ATOMIC_SEQ_CST);
    if (r->tenured_code_pages) __atomic_store_n(&r->tenured_code_pages[pg], 0, __ATOMIC_SEQ_CST);
    /* Before the generation: a translator that sees the new generation must set its mask bits after
       this clear, or discard its work (see lookup's post-translation generation check). */
    if (r->smc_mask) __atomic_store_n(&r->smc_mask[pg], 0, __ATOMIC_SEQ_CST);
    if (r->tenured_smc_mask) __atomic_store_n(&r->tenured_smc_mask[pg], 0, __ATOMIC_SEQ_CST);
    __atomic_add_fetch(&r->page_gen[pg], 1, __ATOMIC_SEQ_CST);
    m->stats.flush_smc++;
    if (hv_smc_counts && pg < hv_smc_pages) {
        hv_smc_counts[pg]++;
        uint64_t caller = hv_self ? hv_self->pc : 0;
        hv_smc_last[pg] = caller;
        if (hv_self) hv_smc_cpu++;
        else hv_smc_dma++;
    }
    /* Exits from other pages chained into the stale blocks go back to their stub
       (whose next chain finds the new translation). Under the translation lock,
       as chaining them is: one that saw the old generation is done by now. */
    pthread_mutex_lock(&m->tr_mu);
    uint32_t *flush_sites[64];
    size_t nflush = 0;
    for (int pass = 0; pass < 2; pass++) {
        uint32_t *head_p = pass == 0 ? &r->xhead[pg] : (r->young_xhead ? &r->young_xhead[pg] : NULL);
        if (!head_p) continue;
        HvXSlot *const *chunks = pass == 0 ? m->xslot_chunks : m->young_xslot_chunks;
        uint32_t *nchained_p = pass == 0 ? &m->nxchained : &m->nyoung_xchained;
        for (uint32_t k = *head_p; k;) {
            HvXSlot *xs = hv_xslot_at_pool(chunks, k - 1u);
            uint32_t idx = xs->slot;
            k = xs->xnext;
            xs->xnext = 0;
            xs->xprev = 0;
            xs->xpa = 0;
            __atomic_store_n(&m->slots[idx], 0, __ATOMIC_RELEASE);
            uint32_t *site = hv_jit_metadata_get(m, &m->slot_site, idx);
            if (site) {
                uint32_t *stub = hv_jit_metadata_get(m, &m->slot_stub, idx);
                uint32_t insn = 0x14000000u | (uint32_t)((stub - site) & 0x3ffffff); /* back to its stub */
                hv_jit_write(&m->jit, site, &insn, 4);
                flush_sites[nflush++] = site;
                if (nflush == sizeof flush_sites / sizeof flush_sites[0]) {
                    hv_jit_finish_sites(&m->jit, flush_sites, nflush);
                    nflush = 0;
                }
            }
            if (*nchained_p) (*nchained_p)--;
        }
        *head_p = 0;
    }
    pthread_mutex_unlock(&m->tr_mu);
    if (nflush) hv_jit_finish_sites(&m->jit, flush_sites, nflush);
    /* The indirect-branch cache may lead into the stale blocks: drop those entries (or, without HV_IJC_PAGES, the
       whole cache), here at once and on the other CPUs before they next leave a block (their cache lookups and
       chained exits check exit_req first). Which entries: the page's blocks were cached under one VA page (ijc_va,
       read after the generation went up; a fill notes its page before checking the generation, see
       hv_ijc_fill_checked), so only that page's; under none, only the return predictions go; under several, all. */
    uint64_t v1 = __atomic_exchange_n(&r->ijc_va[pg], 0, __ATOMIC_SEQ_CST);
    uint64_t v2 = r->ijc_va2 ? __atomic_exchange_n(&r->ijc_va2[pg], 0, __ATOMIC_SEQ_CST) : 0;
    if (!hv_knob[HV_K_IJCPAGES]) v1 = ~0ull, v2 = 0;
    if (v1 == 3 && v2 && ((v2 >> 55) & 1)) v1 = ~0ull;
    if (m->stats_interval) m->stats.code_ijc[(!v1 && !v2) ? 0 : (v1 == ~0ull || v1 == 3) ? 2 : 1]++;
    for (int i = 0; i < m->ncpus; i++) {
        HvCpu *c = m->cpus[i];
        if (!c) continue;
        /* Only a CPU may reset its own cache; from any other thread (a device,
           or no CPU running yet) it is a request, or a running CPU could read a
           half-written entry and jump into the wrong code. */
        if (c == hv_self) {
            if (v1 == ~0ull) {
                hv_ijc_reset(c, 0);
                hv_ijc_reset(c, 1);
            } else if (v1 == 3) {
                hv_ijc_reset(c, 0);
            } else if (!v1 && !v2) {
                hv_ijc_drop_code_page(c, 1);
            } else {
                if (v1) hv_ijc_drop_code_page(c, v1);
                if (v2 && v2 != v1) hv_ijc_drop_code_page(c, v2);
            }
        } else if (v1 == ~0ull) {
            hv_cpu_post(c, HV_REQ_IJC_RESET);
        } else if (v1 == 3) {
            hv_cpu_post(c, HV_REQ_IJC_USER_RESET);
        } else if (!v1 && !v2) {
            hv_cpu_post_ijc_page(c, 1);
        } else {
            if (v1) hv_cpu_post_ijc_page(c, v1);
            if (v2 && v2 != v1) hv_cpu_post_ijc_page(c, v2);
        }
    }
    m->stats.reset_why[4]++;
    /* Make a running chain leave (chains stay patched: see chain() in dispatch.c). */
    hv_machine_kick_all(m);
}

/* HV_SMC_FINE: bit i covers bytes [i*256, (i+1)*256) of one 16 KB page; lo/hi are a byte range
   inside the page with hi exclusive. */
static inline uint64_t smc_chunk_mask(uint64_t lo, uint64_t hi) {
    uint32_t a = (uint32_t)(lo >> 8), b = (uint32_t)((hi - 1) >> 8);
    return (~0ull << a) & (~0ull >> (63 - b));
}

static int smc_fine_on(HvRam *r) { return hv_knob[HV_K_SMCFINE] && r->smc_mask && r->xlating; }

/* Does a write to [lo, hi) of this page need its translations dropped? Coarse mode: any write to
   a code page does. Fine mode: only a chunk marked as holding translated code, or an in-flight
   translation of the page (its block's chunks are not known until translation ends). */
static int smc_page_dirty(HvMachine *m, HvRam *r, uint64_t pg, uint64_t lo, uint64_t hi, int fine) {
    if (!fine) return __atomic_load_n(&r->code_pages[pg], __ATOMIC_ACQUIRE) != 0;
    if (!__atomic_load_n(&r->code_pages[pg], __ATOMIC_ACQUIRE) &&
        __atomic_load_n(&r->xlating[pg], __ATOMIC_ACQUIRE) == 0) return 0;
    uint64_t wmask = smc_chunk_mask(lo, hi);
    /* Notify any in-flight translator on this page BEFORE checking smc_mask (Dekker pair
       with lookup(): translator ORs bmask into smc_mask before exchanging xlate_wmask).
       Writes to untouched chunks no longer force a whole-page invalidation. */
    if (__atomic_load_n(&r->xlating[pg], __ATOMIC_SEQ_CST) != 0) {
        uint64_t key = (r->pa + (pg << HV_TLB_PAGE_BITS)) | 1ull;
        for (int i = 0; i < m->ncpus; i++) {
            HvCpu *c = m->cpus[i];
            if (c && c->pc_state && __atomic_load_n(&c->pc_state->xlate_page, __ATOMIC_SEQ_CST) == key)
                __atomic_fetch_or(&c->pc_state->xlate_wmask, wmask, __ATOMIC_SEQ_CST);
        }
    }
    return (__atomic_load_n(&r->smc_mask[pg], __ATOMIC_SEQ_CST) & wmask) != 0;
}

static void smc_invalidate_range(HvMachine *m, HvRam *r, uint64_t off, uint64_t len) {
    if (!len) return;
    int fine = smc_fine_on(r);
    uint64_t first = off >> HV_TLB_PAGE_BITS, last = (off + len - 1) >> HV_TLB_PAGE_BITS;
    for (uint64_t pg = first; pg <= last; pg++) {
        uint64_t lo = pg == first ? (off & ((1ull << HV_TLB_PAGE_BITS) - 1)) : 0;
        uint64_t hi = pg == last ? (((off + len - 1) & ((1ull << HV_TLB_PAGE_BITS) - 1)) + 1) : (1ull << HV_TLB_PAGE_BITS);
        if (!smc_page_dirty(m, r, pg, lo, hi, fine)) {
            if (fine && __atomic_load_n(&r->code_pages[pg], __ATOMIC_ACQUIRE)) {
                uint64_t sk = m->stats.smc_fine_skips++;
                if (m->stats_interval && (sk & 255) == 0) {
                    uint64_t chunk = r->pa + (pg << HV_TLB_PAGE_BITS) + (lo & ~0xffull);
                    uint64_t mask = __atomic_load_n(&r->smc_mask[pg], __ATOMIC_RELAXED);
                    uint64_t pc = hv_self ? hv_self->pc : 0;
                    uint8_t el = hv_self ? (uint8_t)hv_self->el : 0xff;
                    for (int i = 0; i < 8; i++) {
                        if (m->stats.smc_skip_at[i].pa_chunk == chunk) {
                            m->stats.smc_skip_at[i].hits++;
                            m->stats.smc_skip_at[i].mask = mask;
                            break;
                        }
                        if (!m->stats.smc_skip_at[i].pa_chunk) {
                            m->stats.smc_skip_at[i].pa_chunk = chunk;
                            m->stats.smc_skip_at[i].pc = pc;
                            m->stats.smc_skip_at[i].mask = mask;
                            m->stats.smc_skip_at[i].el = el;
                            m->stats.smc_skip_at[i].hits = 1;
                            break;
                        }
                    }
                }
            }
            continue;
        }
        if (fine) m->stats.smc_fine_hits++;
        if (__atomic_load_n(&r->code_pages[pg], __ATOMIC_ACQUIRE))
            hv_invalidate_code(m, r->pa + (pg << HV_TLB_PAGE_BITS));
    }
}

void hv_smc_before_write(HvMachine *m, uint64_t pa, uint64_t len) {
    if (!m || !len) return;
    HvRam *r = hv_ram_lookup(m, pa);
    if (!r || pa - r->pa + len > r->size) return;
    smc_invalidate_range(m, r, pa - r->pa, len);
}

void hv_smc_after_write(HvMachine *m, uint64_t pa, uint64_t len) {
    if (!m || !len) return;
    HvRam *r = hv_ram_lookup(m, pa);
    if (!r || pa - r->pa + len > r->size) return;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    smc_invalidate_range(m, r, pa - r->pa, len);
}

void hv_dma_written(HvMachine *m, uint64_t pa, uint64_t len) {
    HvRam *r = hv_ram_lookup(m, pa);
    if (!r || !len || pa + len - r->pa > r->size) return;
    if (smc_fine_on(r)) __atomic_thread_fence(__ATOMIC_SEQ_CST);
    smc_invalidate_range(m, r, pa - r->pa, len);
}

static uint64_t page_hash(const uint8_t *page) {
    const uint64_t *w = (const uint64_t *)page;
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < (1u << HV_TLB_PAGE_BITS) / 8; i++) h = (h ^ w[i]) * 0x100000001b3ull + (h >> 29);
    return h | 1; /* 0: not noted */
}

void hv_code_check_note(HvRam *ram, uint64_t pg) {
    if (ram->code_hash && pg < ram->npages) __atomic_store_n(&ram->code_hash[pg], page_hash(ram->host + (pg << HV_TLB_PAGE_BITS)), __ATOMIC_RELAXED);
}

void hv_code_check_all(HvMachine *m) {
    static int told;
    uint64_t checked = 0;
    for (int i = 0; i < m->nram; i++) {
        HvRam *r = &m->ram[i];
        if (!r->code_hash) continue;
        for (uint64_t pg = 0; pg < r->npages; pg++) {
            if (!r->code_pages[pg] || !r->code_hash[pg]) continue;
            checked++;
            const uint8_t *page = r->host + (pg << HV_TLB_PAGE_BITS);
            uint64_t h = page_hash(page);
            if (h == r->code_hash[pg]) continue;
            r->code_hash[pg] = h;
            if (told++ >= 100) continue;
            const uint32_t *w = (const uint32_t *)page;
            uint32_t ff = 0;
            for (uint32_t k = 0; k < (1u << HV_TLB_PAGE_BITS) / 4; k++) ff += w[k] >> 24 == 0xff;
            fprintf(stderr, "hengevm: code check: page pa %llx changed with its translations kept (flush %llu): %u of 4096 words "
                            "start with ff; at +0:", (unsigned long long)(r->pa + (pg << HV_TLB_PAGE_BITS)),
                    (unsigned long long)m->stats.block_flushes, ff);
            for (int k = 0; k < 8; k++) fprintf(stderr, " %08x", w[k]);
            fprintf(stderr, "\n");
        }
    }
    static uint64_t last_report;
    if (m->stats.block_flushes - last_report >= 20) {
        last_report = m->stats.block_flushes;
        fprintf(stderr, "hengevm: code check: %llu code pages checked at flush %llu\n", (unsigned long long)checked,
                (unsigned long long)m->stats.block_flushes);
    }
}

HvMmio *hv_mmio_lookup(HvMachine *m, uint64_t pa) {
    for (int i = 0; i < m->nmmio; i++) {
        HvMmio *d = &m->mmio[i];
        if (pa - d->pa < d->size) return d;
    }
    return NULL;
}

void *hv_phys_ptr(HvMachine *m, uint64_t pa, uint64_t len) {
    HvRam *r = hv_ram_lookup(m, pa);
    if (!r || pa + len - r->pa > r->size) return NULL;
    return r->host + (pa - r->pa);
}

/* MMIO is accessed in naturally sized pieces of at most 8 bytes. */
int hv_phys_read(HvMachine *m, uint64_t pa, void *buf, unsigned len) {
    void *p = hv_phys_ptr(m, pa, len);
    if (p) {
        memcpy(buf, p, len);
        return 0;
    }
    HvMmio *d = hv_mmio_lookup(m, pa);
    if (!d || len > 8) return -1;
    if (!d->self_locked) hv_dev_lock_named(m, d->name);
    uint64_t v = d->read ? d->read(d->opaque, pa - d->pa, len) : 0;
    if (!d->self_locked) hv_dev_unlock(m);
    memcpy(buf, &v, len);
    if (m->log >= 3)
        fprintf(stderr, "mmio read  %s+%llx size %u = %llx pc %llx\n", d->name, (unsigned long long)(pa - d->pa), len,
                (unsigned long long)v, (unsigned long long)m->access_pc);
    return 0;
}

int hv_phys_write(HvMachine *m, uint64_t pa, const void *buf, unsigned len) {
    HvRam *r = hv_ram_lookup(m, pa);
    if (r && pa + len - r->pa <= r->size) {
        if (r->readonly) return 0; /* ROM: writes are ignored */
        if (!len) return 0;
        uint64_t off = pa - r->pa;
        smc_invalidate_range(m, r, off, len); /* write-before check: drop what this overlaps first */
        if (m->watch_pa && m->watch_pa - pa < len) {
            uint64_t v = 0;
            memcpy(&v, (const uint8_t *)buf + (m->watch_pa - pa), len - (m->watch_pa - pa) < 8 ? len - (m->watch_pa - pa) : 8);
            fprintf(stderr, "hengevm: watch: write to pa %llx = %llx (%u bytes at pa %llx) by pc %llx\n",
                    (unsigned long long)m->watch_pa, (unsigned long long)v, len, (unsigned long long)pa,
                    (unsigned long long)m->access_pc);
        }
        memcpy(r->host + off, buf, len);
        if (smc_fine_on(r)) {
            /* Write-after check: a translation that started while this store was in flight read the
               old bytes, did not see the mask bit yet and must be dropped. */
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
            smc_invalidate_range(m, r, off, len);
        }
        return 0;
    }
    HvMmio *d = hv_mmio_lookup(m, pa);
    if (!d || len > 8) return -1;
    uint64_t v = 0;
    memcpy(&v, buf, len);
    if (m->log >= 3)
        fprintf(stderr, "mmio write %s+%llx size %u = %llx pc %llx\n", d->name, (unsigned long long)(pa - d->pa), len,
                (unsigned long long)v, (unsigned long long)m->access_pc);
    if (!d->self_locked) hv_dev_lock_named(m, d->name);
    if (d->write) d->write(d->opaque, pa - d->pa, v, len);
    if (!d->self_locked) hv_dev_unlock(m);
    return 0;
}

void hv_cpu_reset(HvCpu *cpu, HvMachine *m) {
    hv_cpu_reset_index(cpu, m, 0);
}

void hv_cpu_reset_index(HvCpu *cpu, HvMachine *m, uint32_t index) {
    /* Everything but m and pc_state: other CPUs' TLBIs read those of a CPU
       being started (PSCI CPU_ON) at any time. */
    _Static_assert(offsetof(HvCpu, m) < offsetof(HvCpu, pc_state), "HvCpu layout");
    size_t a = offsetof(HvCpu, m), b = offsetof(HvCpu, pc_state);
    memset(cpu, 0, a);
    memset((char *)cpu + a + sizeof cpu->m, 0, b - a - sizeof cpu->m);
    memset((char *)cpu + b + sizeof cpu->pc_state, 0, sizeof *cpu - b - sizeof cpu->pc_state);
    cpu->m = m;
    cpu->index = index;
    cpu->cntvoff = m->cntvoff;
    cpu->stats_ptr = (uint64_t)(uintptr_t)&m->stats;
    cpu->pc_state = &m->percpu[index];
    m->cpus[index] = cpu;
    if (m->ncpus <= (int)index) m->ncpus = (int)index + 1;
    if (index == 0) m->cpu = cpu;
    HvPerCpu *p = cpu->pc_state;
    /* Ids start over, so entries tagged with the old ones must go. */
    for (int t = 0; t < HV_IJC_TABLES; t++)
        if (p->ijc_tables_used >> t & 1) memset(p->ijc + (size_t)t * (HV_IJC_TABLE_BYTES / 8), 0, HV_IJC_TABLE_BYTES);
    p->ijc_tables_used = 0;
    memset(p->ijc_keyed, 0, sizeof p->ijc_keyed);
    p->ijc_keyed_count = 0;
    memset(p->ijc_pages, 0, sizeof p->ijc_pages);
    memset(p->ijc_hint, 0, sizeof p->ijc_hint);
    memset(p->jc, 0, sizeof p->jc);
    memset(p->shared_code_chunks, 0, sizeof p->shared_code_chunks);
    memset(p->pwc, 0, sizeof p->pwc);
    p->ijc_meta_seq = 0;
    p->ijc_meta_depth = 0;
    cpu->ijc = (uint64_t)(uintptr_t)p->ijc;
    cpu->lines_ptr = (uint64_t)(uintptr_t)&p->irq_line;
    for (int t = 0; t < HV_IJC_TABLES; t++) cpu->ijc_tab[t] = (uint64_t)(uintptr_t)(p->ijc + (size_t)t * (HV_IJC_TABLE_BYTES / 8));
    hv_ret_clear(cpu);
    cpu->next_cid = 1;
    cpu->kernel_gen = 1;
    cpu->ijc_salt[1] = 1ull << 48; /* tags of an all-zero table never match */
    hv_ijc_switch(cpu);
    cpu->exit_routine = (uint64_t)hv_exit;
    cpu->helper_routine = (uint64_t)hv_helper_entry;
    cpu->helper_thunk = (uint64_t)hv_helper_thunk;
    cpu->chain_thunk = (uint64_t)hv_chain_thunk;
    cpu->ijc_thunk = (uint64_t)hv_ijc_thunk;
    cpu->xjump_thunk = (uint64_t)hv_xjump_thunk;
    cpu->slots_base = (uint64_t)(uintptr_t)m->slots;
    cpu->slot_info = (uint64_t)(uintptr_t)m->slot_info;
    cpu->exit_x15_thunk = (uint64_t)hv_exit_x15;
    cpu->ret_miss_thunk = (uint64_t)hv_ret_miss_thunk;
    cpu->el = 1;
    cpu->spsel = 1;
    cpu->daif = HV_PSTATE_DAIF;
    cpu->excl_addr = ~0ull;
    /* Architectural reset value has the MMU and caches off; RES1 bits set. */
    cpu->sctlr_el1 = 0x30d00980; /* RES1 bits, and ITD and SED, which read as 1 without AArch32 at EL0 */
    cpu->nkernel_fills = HV_KERNEL_FILLS + 1; /* nothing is logged yet: make every entry invalid */
    hv_tlb_flush(cpu);
}
