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
static uint64_t total, idle, jit, other_image, unknown;
static uintptr_t image_base;
static int words_on;
static int guest_on;

/* HV_PROF_IOS_GUEST=1: count sampled translated-code PCs by the guest block VA
   they belong to, so the hot guest functions can be symbolized afterwards. */
#define GUEST_SLOTS 8192
static struct { uint64_t va; uint32_t n; } guest_slots[GUEST_SLOTS];
static uint64_t guest_lost;
static uint64_t thread_samples[MAX_THREADS], thread_idle[MAX_THREADS];

static uint64_t guest_va_for_pc(HvMachine *m, uintptr_t pc) {
    if (!m || !m->blocks) return 0;
    int hi = (int)__atomic_load_n(&m->nblocks, __ATOMIC_ACQUIRE) - 1;
    if (hi < 0) return 0;
    int lo = 0;
    while (lo < hi) {
        int mid = (lo + hi + 1) / 2;
        if ((uintptr_t)m->blocks[mid].code <= pc) lo = mid;
        else hi = mid - 1;
    }
    if ((uintptr_t)m->blocks[lo].code > pc) return 0;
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
    uint64_t busy = total - idle;
    fprintf(stderr, "hvprof: %llu samples, idle %.1f%%, of busy: jit %.1f%%, other images %.1f%%, base %#lx\n",
            (unsigned long long)total, total ? 100.0 * idle / total : 0, busy ? 100.0 * jit / busy : 0,
            busy ? 100.0 * other_image / busy : 0, (unsigned long)image_base);
    int nt = atomic_load(&nthreads);
    for (int i = 0; i < nt && i < MAX_THREADS; i++) {
        uint64_t ts = thread_samples[i];
        fprintf(stderr, "hvprof: cpu[%d] busy %.1f%% (%llu samples)%s", i,
                ts ? 100.0 * (double)(ts - thread_idle[i]) / (double)ts : 0.0,
                (unsigned long long)ts, i + 1 == nt ? "\n" : "  ");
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
    total = idle = jit = other_image = unknown = 0;
    memset(thread_samples, 0, sizeof thread_samples);
    memset(thread_idle, 0, sizeof thread_idle);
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
