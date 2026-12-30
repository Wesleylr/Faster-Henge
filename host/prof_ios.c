/* A sampling profiler for the iOS build (host/main.c has the Mac one).
   Every guest CPU thread registers itself; a sampler thread reads each one's PC
   1000 times a second and sorts it into: asleep, in translated code, or in a host
   function (kept as an offset into the app image, symbolized afterwards with the
   unstripped binary: tools/prof_symbolize.sh). Every HV_PROF_IOS_SECS seconds
   (default 30) the totals go to stderr, which Henge mirrors to henge-native.log.
   Off unless HV_PROF_IOS is set (Documents/henge-env.txt can set it): reading a running
   thread's PC stops it for a moment, so sampling is not free. HV_PROF_IOS=2 also counts the
   instruction word under each translated-code sample and appends them to Documents/hvprof-words.txt
   at every dump as "p COUNT 0 WORD" lines (the Mac's scratch hot2.py reads them). */
#include <dlfcn.h>
#include <mach/mach.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "../core/machine.h"
#include "vm.h"

extern void (*hv_prof_register)(void);

#define MAX_THREADS 16
#define SLOTS 4096
static thread_act_t threads[MAX_THREADS];
static _Atomic int nthreads;
static struct { uintptr_t off; uint32_t n; } slots[SLOTS];
static uint64_t total, idle, r4_total, r4_fail, jit, other_image, unknown;
static uintptr_t image_base;
static int words_on;
static int guest_on;

/* HV_PROF_IOS_GUEST=1: count sampled translated-code PCs by the guest block VA
   they belong to, so the hot guest functions can be symbolized afterwards. */
#define GUEST_SLOTS 8192
static struct { uint64_t va; uint32_t n; } guest_slots[GUEST_SLOTS];
static uint64_t guest_lost;
static uint64_t thread_samples[MAX_THREADS], thread_idle[MAX_THREADS], thread_r4[MAX_THREADS];

/* Track TH_STATE_UNINTERRUPTIBLE (r4) PC + caller LR so we can see where vCPUs stall. */
#define R4_SLOTS 256
static struct {
    uintptr_t pc, lr;
    uint8_t pc_kind, lr_kind;
    const char *pc_name, *lr_name;
    uint32_t n, word;
    uint64_t gva;
} r4_slots[R4_SLOTS];

static uintptr_t classify_addr(uintptr_t a, uintptr_t lo, uintptr_t hi, uint8_t *kind, const char **name) {
    *name = NULL;
    if (a >= lo && a < hi) { *kind = 2; return a - lo; } /* jit */
    Dl_info info;
    if (dladdr((void *)a, &info)) {
        if ((uintptr_t)info.dli_fbase == image_base) { *kind = 1; return a - image_base; } /* app */
        *kind = 3;
        *name = info.dli_sname;
        return info.dli_saddr ? (uintptr_t)info.dli_saddr : a; /* other image */
    }
    *kind = 0;
    return a;
}

static uint64_t guest_va_for_pc(HvMachine *m, uintptr_t pc);

static void count_r4(HvMachine *m, uintptr_t pc, uintptr_t lr, uintptr_t lo, uintptr_t hi) {
    uint8_t pk = 0, lk = 0;
    const char *pn = NULL, *ln = NULL;
    uintptr_t pv = classify_addr(pc, lo, hi, &pk, &pn);
    uintptr_t lv = classify_addr(lr, lo, hi, &lk, &ln);
    uint32_t h = (uint32_t)(((pv ^ (lv >> 2)) >> 2) * 2654435761u) % R4_SLOTS;
    for (int k = 0; k < 32; k++, h = (h + 1) % R4_SLOTS) {
        if (r4_slots[h].n && r4_slots[h].pc == pv && r4_slots[h].lr == lv &&
            r4_slots[h].pc_kind == pk && r4_slots[h].lr_kind == lk) {
            r4_slots[h].n++;
            return;
        }
        if (!r4_slots[h].n) {
            r4_slots[h].pc = pv; r4_slots[h].lr = lv;
            r4_slots[h].pc_kind = pk; r4_slots[h].lr_kind = lk;
            r4_slots[h].pc_name = pn; r4_slots[h].lr_name = ln;
            r4_slots[h].word = (pk == 2 && m) ? *(const volatile uint32_t *)(pc + (uintptr_t)m->jit.rw_diff) : 0;
            r4_slots[h].gva = (pk == 2 && m) ? guest_va_for_pc(m, pc) : 0;
            r4_slots[h].n = 1;
            return;
        }
    }
}

static int by_count_r4(const void *a, const void *b) {
    const __typeof__(r4_slots[0]) *x = a, *y = b;
    return (int)y->n - (int)x->n;
}

static uint64_t guest_va_for_pc(HvMachine *m, uintptr_t pc) {
    if (!m || !m->blocks) return 0;
    int hi = (int)__atomic_load_n(&m->nblocks, __ATOMIC_ACQUIRE) - 1;
    if (hi < 0) return 0;
    int lo = 0;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if ((uintptr_t)hv_block_code(m, &m->blocks[mid]) <= pc) lo = mid;
        else hi = mid - 1;
    }
    if ((uintptr_t)hv_block_code(m, &m->blocks[lo]) > pc) return 0;
    return m->blocks[lo].va;
}

static void count_guest_va(uint64_t va) {
    uint32_t h = (uint32_t)((va >> 2) * 2654435761u) % GUEST_SLOTS;
    for (int k = 0; k < 64; k++, h = (h + 1) % GUEST_SLOTS) {
        if (guest_slots[h].n && guest_slots[h].va == va) { guest_slots[h].n++; return; }
        if (!guest_slots[h].n) { guest_slots[h].va = va, guest_slots[h].n = 1; return; }
    }
    guest_lost++;
}

/* HV_PROF_IOS=2: the translated instruction under each JIT sample, by its encoding */
#define WORD_SLOTS 16384
static struct { uint32_t w, n; } words[WORD_SLOTS];
static uint64_t words_lost;

static void count_word(uint32_t w) {
    uint32_t h = (w * 2654435761u) % WORD_SLOTS;
    for (int k = 0; k < 64; k++, h = (h + 1) % WORD_SLOTS) {
        if (words[h].n && words[h].w == w) { words[h].n++; return; }
        if (!words[h].n) { words[h].w = w, words[h].n = 1; return; }
    }
    words_lost++;
}

static void dump_words(void) {
    const char *home = getenv("HOME");
    char path[1024];
    snprintf(path, sizeof path, "%s/Documents/hvprof-words.txt", home ? home : ".");
    FILE *f = fopen(path, "a");
    if (f) {
        fprintf(f, "# dump at %ld jit %llu lost %llu\n", (long)time(NULL), (unsigned long long)jit, (unsigned long long)words_lost);
        for (int i = 0; i < WORD_SLOTS; i++)
            if (words[i].n) fprintf(f, "p %u 0 %08x\n", words[i].n, words[i].w);
        fclose(f);
    }
    memset(words, 0, sizeof words);
    words_lost = 0;
}

static void reg(void) {
    int i = atomic_fetch_add(&nthreads, 1);
    if (i < MAX_THREADS) threads[i] = mach_thread_self();
}

/* Functions in other images (the system's libraries), by the address dladdr names: where the rest goes */
#define OTHER_SLOTS 256
static struct { uintptr_t fn; const char *name; uint32_t n; } other[OTHER_SLOTS];

static void count_other(const Dl_info *info) {
    uintptr_t fn = (uintptr_t)info->dli_saddr;
    uint32_t h = (uint32_t)((fn >> 2) * 2654435761u) % OTHER_SLOTS;
    for (int k = 0; k < 16; k++, h = (h + 1) % OTHER_SLOTS) {
        if (other[h].fn == fn) { other[h].n++; return; }
        if (!other[h].n) { other[h].fn = fn, other[h].name = info->dli_sname, other[h].n = 1; return; }
    }
}

static void count_host(uintptr_t pc) {
    Dl_info info;
    if (!dladdr((void *)pc, &info)) { other_image++; return; }
    if ((uintptr_t)info.dli_fbase != image_base) { other_image++; count_other(&info); return; }
    uintptr_t off = pc - image_base;
    uint32_t h = (uint32_t)((off >> 2) * 2654435761u) % SLOTS;
    for (int k = 0; k < 64; k++, h = (h + 1) % SLOTS) {
        if (slots[h].off == off) { slots[h].n++; return; }
        if (!slots[h].n) { slots[h].off = off, slots[h].n = 1; return; }
    }
    unknown++;
}

static int by_count(const void *a, const void *b) {
    const __typeof__(slots[0]) *x = a, *y = b;
    return (int)y->n - (int)x->n;
}

static int by_count_other(const void *a, const void *b) {
    const __typeof__(other[0]) *x = a, *y = b;
    return (int)y->n - (int)x->n;
}

static void dump(void) {
    static __typeof__(slots[0]) sorted[SLOTS];
    memcpy(sorted, slots, sizeof slots);
    qsort(sorted, SLOTS, sizeof sorted[0], by_count);
    uint64_t busy = total - idle - r4_total;
    fprintf(stderr, "hvprof: %llu samples, idle %.1f%%, r4 %.1f%% (fail %llu), of busy: jit %.1f%%, other images %.1f%%, base %#lx\n",
            (unsigned long long)total, total ? 100.0 * idle / total : 0,
            total ? 100.0 * r4_total / total : 0, (unsigned long long)r4_fail,
            busy ? 100.0 * jit / busy : 0, busy ? 100.0 * other_image / busy : 0, (unsigned long)image_base);
    int nt = atomic_load(&nthreads);
    for (int i = 0; i < nt && i < MAX_THREADS; i++) {
        uint64_t ts = thread_samples[i];
        fprintf(stderr, "hvprof: cpu[%d] busy %.1f%% r4 %.1f%% (%llu samples)%s", i,
                ts ? 100.0 * (double)(ts - thread_idle[i] - thread_r4[i]) / (double)ts : 0.0,
                ts ? 100.0 * (double)thread_r4[i] / (double)ts : 0.0,
                (unsigned long long)ts, i + 1 == nt ? "\n" : "  ");
    }
    if (r4_total) {
        static __typeof__(r4_slots[0]) rsorted[R4_SLOTS];
        memcpy(rsorted, r4_slots, sizeof r4_slots);
        qsort(rsorted, R4_SLOTS, sizeof rsorted[0], by_count_r4);
        for (int i = 0; i < 15 && rsorted[i].n; i++) {
            char pbuf[96], lbuf[96];
            if (rsorted[i].pc_kind == 1) snprintf(pbuf, sizeof pbuf, "+%#lx", (unsigned long)rsorted[i].pc);
            else if (rsorted[i].pc_kind == 2) snprintf(pbuf, sizeof pbuf, "jit+%#lx", (unsigned long)rsorted[i].pc);
            else if (rsorted[i].pc_kind == 3) snprintf(pbuf, sizeof pbuf, "%s", rsorted[i].pc_name ? rsorted[i].pc_name : "other");
            else snprintf(pbuf, sizeof pbuf, "%#lx", (unsigned long)rsorted[i].pc);
            if (rsorted[i].lr_kind == 1) snprintf(lbuf, sizeof lbuf, "+%#lx", (unsigned long)rsorted[i].lr);
            else if (rsorted[i].lr_kind == 2) snprintf(lbuf, sizeof lbuf, "jit+%#lx", (unsigned long)rsorted[i].lr);
            else if (rsorted[i].lr_kind == 3) snprintf(lbuf, sizeof lbuf, "%s", rsorted[i].lr_name ? rsorted[i].lr_name : "other");
            else snprintf(lbuf, sizeof lbuf, "%#lx", (unsigned long)rsorted[i].lr);
            if (rsorted[i].pc_kind == 2)
                fprintf(stderr, "hvprof-r4: %5.2f%% (%u) pc=%s lr=%s w=%08x gva=%#llx\n",
                        100.0 * rsorted[i].n / (double)r4_total, rsorted[i].n, pbuf, lbuf,
                        rsorted[i].word, (unsigned long long)rsorted[i].gva);
            else
                fprintf(stderr, "hvprof-r4: %5.2f%% (%u) pc=%s lr=%s\n",
                        100.0 * rsorted[i].n / (double)r4_total, rsorted[i].n, pbuf, lbuf);
        }
    }
    if (guest_on) {
        fprintf(stderr, "hvprof-gu: guest-block samples, lost %llu\n", (unsigned long long)guest_lost);
        for (int k = 0; k < 60; k++) {
            int best = -1;
            for (int i = 0; i < GUEST_SLOTS; i++)
                if (guest_slots[i].n && (best < 0 || guest_slots[i].n > guest_slots[best].n)) best = i;
            if (best < 0) break;
            fprintf(stderr, "hvprof-gu: %5.2f%% %#llx\n", busy ? 100.0 * guest_slots[best].n / busy : 0,
                    (unsigned long long)guest_slots[best].va);
            guest_slots[best].n = 0;
        }
        memset(guest_slots, 0, sizeof guest_slots);
        guest_lost = 0;
    }
    for (int i = 0; i < 40 && sorted[i].n; i++)
        fprintf(stderr, "hvprof: %5.2f%% +%#lx\n", busy ? 100.0 * sorted[i].n / busy : 0, (unsigned long)sorted[i].off);
    static __typeof__(other[0]) osorted[OTHER_SLOTS];
    memcpy(osorted, other, sizeof other);
    qsort(osorted, OTHER_SLOTS, sizeof osorted[0], by_count_other);
    for (int i = 0; i < 12 && osorted[i].n; i++)
        fprintf(stderr, "hvprof: %5.2f%% %s (other image)\n", busy ? 100.0 * osorted[i].n / busy : 0, osorted[i].name ? osorted[i].name : "?");
    if (words_on) dump_words();
    memset(other, 0, sizeof other);
    memset(slots, 0, sizeof slots);
    memset(r4_slots, 0, sizeof r4_slots);
    total = idle = r4_total = r4_fail = jit = other_image = unknown = 0;
    memset(thread_samples, 0, sizeof thread_samples);
    memset(thread_idle, 0, sizeof thread_idle);
    memset(thread_r4, 0, sizeof thread_r4);
}

static void *sampler(void *unused) {
    (void)unused;
    int secs = getenv("HV_PROF_IOS_SECS") ? atoi(getenv("HV_PROF_IOS_SECS")) : 30;
    uint64_t ticks = 0;
    for (;;) {
        usleep(1000);
        HvMachine *m = hv_vm_machine();
        uintptr_t lo = m ? (uintptr_t)m->jit.base : 0, hi = m ? lo + m->jit.capacity * 4 : 0;
        int n = atomic_load(&nthreads);
        for (int i = 0; i < n && i < MAX_THREADS; i++) {
            thread_basic_info_data_t ti;
            mach_msg_type_number_t ni = THREAD_BASIC_INFO_COUNT;
            if (thread_info(threads[i], THREAD_BASIC_INFO, (thread_info_t)&ti, &ni) != KERN_SUCCESS) continue;
            total++;
            thread_samples[i]++;
            if (ti.run_state == TH_STATE_UNINTERRUPTIBLE) {
                r4_total++;
                thread_r4[i]++;
                arm_thread_state64_t st;
                mach_msg_type_number_t sn = ARM_THREAD_STATE64_COUNT;
                if (thread_get_state(threads[i], ARM_THREAD_STATE64, (thread_state_t)&st, &sn) == KERN_SUCCESS)
                    count_r4(m, (uintptr_t)arm_thread_state64_get_pc(st), (uintptr_t)arm_thread_state64_get_lr(st), lo, hi);
                else
                    r4_fail++;
                continue;
            }
            if (ti.run_state != TH_STATE_RUNNING) { idle++; thread_idle[i]++; continue; }
            arm_thread_state64_t st;
            mach_msg_type_number_t sn = ARM_THREAD_STATE64_COUNT;
            if (thread_get_state(threads[i], ARM_THREAD_STATE64, (thread_state_t)&st, &sn) != KERN_SUCCESS) { unknown++; continue; }
            uintptr_t pc = (uintptr_t)arm_thread_state64_get_pc(st);
            if (pc >= lo && pc < hi) {
                jit++;
                if (words_on) count_word(*(const volatile uint32_t *)(pc + (uintptr_t)m->jit.rw_diff)); /* the writable alias: always readable */
                if (guest_on) {
                    uint64_t va = guest_va_for_pc(m, pc);
                    if (va) count_guest_va(va);
                }
            } else count_host(pc);
        }
        if (++ticks % (uint64_t)(secs * 1000) == 0) dump();
    }
    return NULL;
}

void hv_prof_ios_start(void) {
    static int started;
    if (started++) return;
    if (!getenv("HV_PROF_IOS")) return;
    words_on = atoi(getenv("HV_PROF_IOS")) >= 2;
    guest_on = getenv("HV_PROF_IOS_GUEST") && atoi(getenv("HV_PROF_IOS_GUEST")) != 0;
    Dl_info info;
    if (dladdr((void *)hv_prof_ios_start, &info)) image_base = (uintptr_t)info.dli_fbase;
    hv_prof_register = reg;
    pthread_t t;
    pthread_create(&t, NULL, sampler, NULL);
}
