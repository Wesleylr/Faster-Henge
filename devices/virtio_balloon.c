#include "virtio_balloon.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#ifdef __APPLE__
#include <mach/mach.h>
#endif

#define INFLATEQ 0
#define DEFLATEQ 1
#define HOST_PAGE 0x4000ull
#define PFN_SHIFT 12 /* the protocol's page, whatever the guest's own is */
#define CFG_NUM_PAGES 0
#define CFG_ACTUAL 4
#define MAX_PFNS 4096

/* Diagnostics kept outside HvVirtioBalloon so snapshot layout fingerprint stays unchanged. */
static struct {
    const HvVirtioBalloon *owner;
    uint32_t cfg_reads, cfg_writes, notifies, pop_empty, pop_err;
    uint32_t renotified, checked_mask, gave_back_checked;
    uint32_t last_actual_told;
    uint64_t applied_mono_s;
} bdiag;

static uint64_t mono_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec;
}

static void bdiag_bind(const HvVirtioBalloon *b) {
    if (bdiag.owner != b) {
        memset(&bdiag, 0, sizeof bdiag);
        bdiag.owner = b;
    }
}

static int bdiag_log_all(void) {
    static int on = -1;
    if (on < 0) on = getenv("HV_BALLOON_LOG") != NULL;
    return on;
}

static uint64_t host_reusable_mb(void) {
#ifdef __APPLE__
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS)
        return (uint64_t)(info.reusable >> 20);
#endif
    return 0;
}

static uint64_t host_resident_mb(void) {
#ifdef __APPLE__
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS)
        return (uint64_t)(info.resident_size >> 20);
#endif
    return 0;
}

static uint16_t virtq_avail_idx(const HvVirtio *v, int qi) {
    if (qi < 0 || qi >= v->nq || !v->q[qi].enabled || !v->q[qi].avail) return 0;
    const uint16_t *avail = hv_phys_ptr(v->m, v->q[qi].avail, 4);
    return avail ? __atomic_load_n(&avail[1], __ATOMIC_ACQUIRE) : 0;
}

static void log_balloon_state(const HvVirtioBalloon *b, const char *why) {
    const HvVirtio *v = &b->vio;
    uint16_t cmd = 0;
    uint32_t num_pages = 0, actual = 0;
    memcpy(&cmd, v->pci.config + 0x04, 2);
    memcpy(&num_pages, v->config + CFG_NUM_PAGES, 4);
    memcpy(&actual, v->config + CFG_ACTUAL, 4);
    fprintf(stderr,
            "hengevm: balloon[%s]: status=%#x pci_cmd=%#x intx=%d isr=%#x gen=%u df=%#llx "
            "q0(en=%u sz=%u last=%u av=%u) q1(en=%u sz=%u last=%u av=%u) "
            "num=%uMB act=%uMB rd=%u wr=%u ntf=%u empty=%u err=%u "
            "pfn_in=%llu pfn_out=%llu back=%lluMB partial=%llu oor=%llu fail=%llu\n",
            why, v->status, cmd, v->pci.intx, v->isr, v->config_gen, (unsigned long long)v->driver_features,
            v->q[0].enabled, v->q[0].size, v->q[0].last_avail, virtq_avail_idx(v, 0),
            v->q[1].enabled, v->q[1].size, v->q[1].last_avail, virtq_avail_idx(v, 1),
            num_pages >> (20 - PFN_SHIFT), actual >> (20 - PFN_SHIFT),
            bdiag.cfg_reads, bdiag.cfg_writes, bdiag.notifies, bdiag.pop_empty, bdiag.pop_err,
            (unsigned long long)b->inflated_pfns, (unsigned long long)b->deflated_pfns,
            (unsigned long long)((b->given_back >= b->taken_back ? b->given_back - b->taken_back : 0) * HOST_PAGE >> 20),
            (unsigned long long)b->partial, (unsigned long long)b->out_of_ram, (unsigned long long)b->failed);
}

/* Host pages [off, off + len) of guest RAM are no longer the guest's: give them back to the OS. A file's
   pages go at once (a hole); anonymous memory is marked reusable, which the kernel drops before compressing
   anything under memory pressure (measured on the Mac: given-back pages were dropped, kept pages compressed). */
static void give_back(HvVirtioBalloon *b, uint64_t off, uint64_t len) {
    int check_probe = (b->ram_fd < 0 && !bdiag.gave_back_checked);
    char mc_before = 0, mc_after = 0;
    uint64_t reus_before = 0, res_before = 0;
    if (check_probe) {
        bdiag.gave_back_checked = 1;
        mincore(b->ram + off, HOST_PAGE, &mc_before);
        reus_before = host_reusable_mb();
        res_before = host_resident_mb();
    }
    int bad;
    if (b->ram_fd >= 0) {
        struct fpunchhole ph = {.fp_flags = 0, .reserved = 0, .fp_offset = (off_t)off, .fp_length = (off_t)len};
        bad = fcntl(b->ram_fd, F_PUNCHHOLE, &ph) != 0;
        if (!bad) msync(b->ram + off, len, MS_INVALIDATE);
    } else {
        bad = madvise(b->ram + off, len, MADV_FREE_REUSABLE) != 0;
    }
    if (check_probe && !bad) {
        mincore(b->ram + off, HOST_PAGE, &mc_after);
        fprintf(stderr,
                "hengevm: balloon: madvise(MADV_FREE_REUSABLE) probe on %llu KB at +%#llx: "
                "mincore %#x->%#x, reusable %llu->%llu MB, resident %llu->%llu MB\n",
                (unsigned long long)(len >> 10), (unsigned long long)off,
                (unsigned)(unsigned char)mc_before, (unsigned)(unsigned char)mc_after,
                (unsigned long long)reus_before, (unsigned long long)host_reusable_mb(),
                (unsigned long long)res_before, (unsigned long long)host_resident_mb());
    }
    if (bad) {
        if (b->failed++ < 4) fprintf(stderr, "hengevm: balloon: giving back %llu KB at +%llx failed: %s\n",
                                     (unsigned long long)(len >> 10), (unsigned long long)off, strerror(errno));
    } else {
        b->given_back += len / HOST_PAGE;
    }
}

static void take_back(HvVirtioBalloon *b, uint64_t off, uint64_t len) {
    if (b->ram_fd < 0) madvise(b->ram + off, len, MADV_FREE_REUSE); /* the guest has them again: count them as used */
    b->taken_back += len / HOST_PAGE;
}

/* One element's page numbers, coalesced into runs of whole host pages. A driver may list the four 4 KB quarters
   of each 16 KB page, or (thinking in its own page size) only the first: both are handled, the second when no
   page number in the element has a quarter other than 0. */
static void handle(HvVirtioBalloon *b, const HvVirtqElem *e, int inflate) {
    static uint32_t pfn[MAX_PFNS];
    uint32_t bytes = hv_virtq_read(&b->vio, e, 0, pfn, sizeof pfn);
    uint32_t n = bytes / 4;
    int whole_pages = 1; /* every page number is the first quarter of a host page */
    for (uint32_t i = 0; i < n; i++)
        if (pfn[i] & 3) { whole_pages = 0; break; }
    if (!b->told_pattern && n) {
        b->told_pattern = 1;
        fprintf(stderr, "hengevm: balloon: the guest lists %s (first %u: %x %x %x %x)\n",
                whole_pages ? "one page number per 16 KB page" : "4 KB page numbers", n,
                pfn[0], n > 1 ? pfn[1] : 0, n > 2 ? pfn[2] : 0, n > 3 ? pfn[3] : 0);
    }
    if (inflate) b->inflated_pfns += n; else b->deflated_pfns += n;
    uint64_t run_off = 0, run_len = 0;
    uint64_t page = ~0ull;
    uint32_t quarters = 0;
    for (uint32_t i = 0; i <= n; i++) {
        uint64_t pa = i < n ? (uint64_t)pfn[i] << PFN_SHIFT : 0;
        uint64_t this_page = i < n ? (pa & ~(HOST_PAGE - 1)) : ~1ull;
        if (this_page != page) { /* the page before is complete, or not */
            if (page != ~0ull) {
                int whole = whole_pages || quarters == 0xf;
                if (whole && page >= b->ram_pa && page + HOST_PAGE <= b->ram_pa + b->ram_size) {
                    uint64_t off = page - b->ram_pa;
                    if (run_len && run_off + run_len == off) run_len += HOST_PAGE;
                    else {
                        if (run_len) (inflate ? give_back : take_back)(b, run_off, run_len);
                        run_off = off, run_len = HOST_PAGE;
                    }
                } else if (!whole) b->partial++;
                else b->out_of_ram++;
            }
            page = this_page, quarters = 0;
        }
        if (i < n) quarters |= 1u << ((pa >> PFN_SHIFT) & 3);
    }
    if (run_len) (inflate ? give_back : take_back)(b, run_off, run_len);
}

static void notify(HvVirtio *v, int q) {
    HvVirtioBalloon *b = v->dev;
    bdiag_bind(b);
    bdiag.notifies++;
    if (q != INFLATEQ && q != DEFLATEQ) {
        if (bdiag_log_all() || bdiag.notifies <= 16)
            fprintf(stderr, "hengevm: balloon: notify unexpected q%d\n", q);
        return;
    }
    static HvVirtqElem e;
    int any = 0, r;
    while ((r = hv_virtq_pop(v, q, &e)) > 0) {
        handle(b, &e, q == INFLATEQ);
        hv_virtq_push(v, q, &e, 0);
        any = 1;
    }
    if (r < 0) {
        bdiag.pop_err++;
        if (bdiag_log_all() || bdiag.pop_err <= 8)
            fprintf(stderr, "hengevm: balloon: q%d pop failed (r=%d)\n", q, r);
    } else if (!any) {
        bdiag.pop_empty++;
        if (bdiag_log_all() || bdiag.pop_empty <= 8)
            fprintf(stderr, "hengevm: balloon: q%d notify with no available descriptors\n", q);
    }
    if (any) hv_virtio_interrupt(v);
}

static void config_read(HvVirtio *v, uint32_t off, unsigned size, uint64_t val) {
    HvVirtioBalloon *b = v->dev;
    bdiag_bind(b);
    bdiag.cfg_reads++;
    if (bdiag_log_all() || bdiag.cfg_reads <= 32)
        fprintf(stderr, "hengevm: balloon: config read +%u (%u) = %#llx (status %#x gen %u)\n",
                off, size, (unsigned long long)val, v->status, v->config_gen);
}

static void config_write(HvVirtio *v, uint32_t off, uint64_t val, unsigned size) {
    HvVirtioBalloon *b = v->dev;
    bdiag_bind(b);
    bdiag.cfg_writes++;
    if (bdiag_log_all() || bdiag.cfg_writes <= 16)
        fprintf(stderr, "hengevm: balloon: config write +%u (%u) = %#llx\n",
                off, size, (unsigned long long)val);
    if (off < CFG_ACTUAL || off + size > CFG_ACTUAL + 4) return; /* num_pages is the host's */
    memcpy(v->config + off, &val, size);
    uint32_t actual;
    memcpy(&actual, v->config + CFG_ACTUAL, 4);
    /* every 256 MB of change, and the first */
    if (!bdiag.last_actual_told ||
        (actual > bdiag.last_actual_told ? actual - bdiag.last_actual_told : bdiag.last_actual_told - actual) >=
            (256u << 20) >> PFN_SHIFT) {
        bdiag.last_actual_told = actual ? actual : 1;
        fprintf(stderr, "hengevm: balloon: the guest has given %u MB of the %u MB asked; %llu MB back to the OS so far (reusable %llu MB, resident %llu MB)\n",
                actual >> (20 - PFN_SHIFT), b->applied >> (20 - PFN_SHIFT),
                (unsigned long long)((b->given_back >= b->taken_back ? b->given_back - b->taken_back : 0) * HOST_PAGE >> 20),
                (unsigned long long)host_reusable_mb(), (unsigned long long)host_resident_mb());
    }
}

HvVirtioBalloon *hv_virtio_balloon_create(HvMachine *m, HvPcie *bus, uint8_t *ram, uint64_t ram_pa, uint64_t ram_size, int ram_fd) {
    HvVirtioBalloon *b = calloc(1, sizeof *b);
    HvVirtio *v = &b->vio;
    const char *feat_env = getenv("HV_BALLOON_FEATURES");
    uint64_t extra_features = feat_env ? strtoull(feat_env, NULL, 0) : 0;
    hv_virtio_init(v, m, 5, 0x058000, 2, extra_features); /* memory controller, other; VERSION_1 (+ optional HV_BALLOON_FEATURES) */
    v->dev = b;
    v->notify = notify;
    v->config_read = config_read;
    v->config_write = config_write;
    v->config_len = 8;
    b->ram = ram, b->ram_pa = ram_pa, b->ram_size = ram_size, b->ram_fd = ram_fd;
    bdiag_bind(b);
    hv_pcie_attach(bus, &v->pci);
    return b;
}

void hv_virtio_balloon_set_target(HvVirtioBalloon *b, uint64_t bytes) {
    if (!b) return;
    uint64_t pages = (bytes > b->ram_size ? b->ram_size : bytes) >> PFN_SHIFT;
    __atomic_store_n(&b->target, (uint32_t)pages, __ATOMIC_RELEASE);
}

uint64_t hv_virtio_balloon_actual(const HvVirtioBalloon *b) {
    if (!b) return 0;
    uint32_t actual;
    memcpy(&actual, b->vio.config + CFG_ACTUAL, 4);
    return (uint64_t)actual << PFN_SHIFT;
}

void hv_virtio_balloon_poll(HvVirtioBalloon *b) {
    if (!b) return;
    bdiag_bind(b);
    uint32_t target = __atomic_load_n(&b->target, __ATOMIC_ACQUIRE);
    if (!(b->vio.status & 4)) {
        /* Keep num_pages populated before DRIVER_OK and clear applied so a reset/restart re-notifies. */
        b->applied = 0;
        bdiag.applied_mono_s = 0;
        bdiag.checked_mask = 0;
        bdiag.renotified = 0;
        memcpy(b->vio.config + CFG_NUM_PAGES, &target, 4);
        return;
    }
    if (target != b->applied) {
        b->applied = target;
        bdiag.applied_mono_s = mono_seconds();
        bdiag.checked_mask = 0;
        bdiag.renotified = 0;
        memcpy(b->vio.config + CFG_NUM_PAGES, &target, 4);
        fprintf(stderr, "hengevm: balloon: asking the guest for %u MB\n", target >> (20 - PFN_SHIFT));
        hv_virtio_config_changed(&b->vio);
        log_balloon_state(b, "config-changed");
        return;
    }
    if (!target || b->inflated_pfns || hv_virtio_balloon_actual(b) || !bdiag.applied_mono_s) return;
    uint64_t elapsed = mono_seconds() - bdiag.applied_mono_s;
    static const uint32_t marks[3] = {5, 20, 60};
    for (unsigned i = 0; i < 3; i++) {
        if (elapsed >= marks[i] && !(bdiag.checked_mask & (1u << i))) {
            bdiag.checked_mask |= (1u << i);
            char why[24];
            snprintf(why, sizeof why, "+%us-no-reply", marks[i]);
            log_balloon_state(b, why);
            /* If the early boot config_changed arrived before the driver started handling interrupts,
               re-send it once after 20 s (HV_BALLOON_RENOTIFY=0 disables). */
            if (marks[i] == 20 && !bdiag.renotified && !(getenv("HV_BALLOON_RENOTIFY") && !atoi(getenv("HV_BALLOON_RENOTIFY")))) {
                bdiag.renotified = 1;
                fprintf(stderr, "hengevm: balloon: no reply after 20 s; re-sending config_changed\n");
                hv_virtio_config_changed(&b->vio);
            }
        }
    }
}
