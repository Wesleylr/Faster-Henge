/* Instant resume: the machine to a file and back (see snapshot.h).

   The file: a header, then sections {tag, length, bytes} in a fixed order, then a trailer naming the file's length,
   written last, so a file cut short (the app killed while saving) is never taken for a whole one. It is written under
   another name and renamed into place.

   RAM goes in 4 MB chunks: a bitmap of the 16 KB pages that hold anything, then those pages, LZ4-compressed. Pages
   the guest never touched (mincore: not resident and never paged out) are not read at all, and all-zero pages are
   left out, so a restore writes only pages that had something and a fresh machine's untouched RAM stays untouched.
   Chunks are compressed and decompressed several at a time, on every core. */

#include "snapshot.h"

#include <TargetConditionals.h>
#include <compression.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#include "pvg_lite.h"
#include "sysreg.h"
#include "vm.h"

#define SNAP_MAGIC "HENGESN1"
#define SNAP_VERSION 1
#define PAGE 0x4000ull
#define CHUNK_PAGES 256u
#define CHUNK_BYTES ((uint64_t)CHUNK_PAGES * PAGE)
#define BATCH 8 /* chunks compressed at once: 2 x 64 MB of buffers (raised from 2 -> 4 -> 8 after iOS Jetsam headroom check) */

#define TAG(a, b, c, d) ((uint32_t)(a) | (uint32_t)(b) << 8 | (uint32_t)(c) << 16 | (uint32_t)(d) << 24)

typedef struct SnapHeader {
    char magic[8];
    uint32_t version, header_bytes;
    uint64_t fingerprint;
    char ident[1024];
    uint64_t guest_counter; /* the virtual counter when it stopped: it goes on from there */
    int64_t saved_at;       /* host wall clock, seconds */
    int64_t paused_wall_ns; /* the wall clock when the CPUs stopped */
    uint32_t ncpus, nram;
    uint64_t ram_size;
    char disk[256];         /* hv_vm_disk_identity when saved: the disk has to be exactly that again */
} SnapHeader;

typedef struct SecHdr {
    uint32_t tag, flags;
    uint64_t len;
} SecHdr;

typedef struct Trailer {
    uint32_t tag, pad;
    uint64_t total; /* the file's length, this included */
} Trailer;

typedef struct RamHdr {
    uint64_t pa, size;
    uint32_t chunk_pages, nchunks;
} RamHdr;

typedef struct ChunkHdr {
    uint32_t index, stored; /* pages in the chunk's bitmap */
    uint32_t bytes;         /* what follows */
    uint32_t raw;           /* 1: the pages as they are (LZ4 did not make them smaller) */
    uint8_t bitmap[CHUNK_PAGES / 8];
} ChunkHdr;

/* A CPU's architectural state: everything but its caches, which a new machine starts empty. */
typedef struct CpuState {
    uint64_t x[31], sp, pc, nzcv;
    __uint128_t v[32];
    uint64_t fpcr, fpsr;
    uint64_t tpidr_el0, tpidrro_el0, tpidr_el1, elr_el1, spsr_el1, sp_el0, daif, sp_el1, pstate_extra, sctlr_el1;
    uint64_t esr_el1, far_el1, tcr_el1, par_el1;
    uint32_t el0_cnt, spsel, el, off;
    uint64_t ttbr0_el1, ttbr1_el1, mair_el1, amair_el1, vbar_el1, afsr0_el1, afsr1_el1, contextidr_el1;
    uint64_t cpacr_el1, mdscr_el1, csselr_el1, cntkctl_el1, actlr_el1;
    uint64_t cntv_ctl, cntv_cval, cntp_ctl, cntp_cval;
} CpuState;

static int fail(char *err, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static int fail(char *err, size_t n, const char *fmt, ...) {
    if (err && n) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, n, fmt, ap);
        va_end(ap);
    }
    return -1;
}

/* The layouts this build saves: a file from a build where any of them differs is refused. */
static uint64_t fingerprint(void) {
    uint64_t f = 0xcbf29ce484222325ull ^ SNAP_VERSION;
#define MIX(v) (f = (f ^ (uint64_t)(v)) * 0x100000001b3ull)
    MIX(sizeof(HvCpu)), MIX(sizeof(CpuState)), MIX(sizeof(HvGic)), MIX(sizeof(HvGicCpu)), MIX(offsetof(HvGic, ctlr));
    MIX(sizeof(HvXhci)), MIX(offsetof(HvXhci, usbcmd)), MIX(offsetof(HvXhci, mu)), MIX(offsetof(HvXhci, reports));
    MIX(sizeof(HvVirtio)), MIX(sizeof(HvVirtq)), MIX(sizeof(HvVirtioSnd)), MIX(sizeof(HvVirtioInput));
    MIX(sizeof(HvVirtioBalloon)), MIX(sizeof(HvPciDev)), MIX(sizeof(HvPcie)), MIX(sizeof(HvAes)), MIX(sizeof(HvBdif));
    MIX(sizeof(HvPl011)), MIX(sizeof(HvPl031)), MIX(sizeof(HvPl061)), MIX(sizeof(HvVmapple));
    MIX(hv_pvg_lite_state(NULL, NULL, 0)), MIX(CHUNK_PAGES), MIX(PAGE);
    MIX(TAG('V', 'T', 'D', 'C')), MIX(HV_VTDEC_MAX_SESSIONS), MIX(HV_VTDEC_OUTBOX);
#undef MIX
    return f;
}

/* ---- writing ---- */

typedef struct W {
    int fd, err;
    uint8_t *buf;
    size_t n, cap;
    uint64_t total;
} W;

static void w_flush(W *w) {
    size_t off = 0;
    while (!w->err && off < w->n) {
        ssize_t k = write(w->fd, w->buf + off, w->n - off);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) w->err = errno ? errno : EIO;
        else off += (size_t)k;
    }
    w->n = 0;
}

static void w_raw(W *w, const void *d, uint64_t len) {
    const uint8_t *p = d;
    while (len && !w->err) {
        size_t room = w->cap - w->n, k = len < room ? (size_t)len : room;
        memcpy(w->buf + w->n, p, k);
        w->n += k, p += k, len -= k, w->total += k;
        if (w->n == w->cap) w_flush(w);
    }
}

static void w_section(W *w, uint32_t tag, const void *d, uint64_t len) {
    SecHdr h = {tag, 0, len};
    w_raw(w, &h, sizeof h);
    w_raw(w, d, len);
}

/* A struct's bytes from one field to the end of another: fields between devices' host pointers and locks. */
#define RANGE(p, from, to) ((const uint8_t *)(p) + offsetof(__typeof__(*(p)), from)), \
    (offsetof(__typeof__(*(p)), to) + sizeof((p)->to) - offsetof(__typeof__(*(p)), from))

/* ---- reading ---- */

typedef struct R {
    int fd, err;
    uint8_t *buf;
    size_t pos, len, cap;
} R;

static int r_raw(R *r, void *d, uint64_t len) {
    uint8_t *p = d;
    while (len) {
        if (r->pos == r->len) {
            ssize_t k;
            do k = read(r->fd, r->buf, r->cap);
            while (k < 0 && errno == EINTR);
            if (k <= 0) return r->err = k < 0 ? errno : EIO, -1;
            r->pos = 0, r->len = (size_t)k;
        }
        size_t k = r->len - r->pos < len ? r->len - r->pos : (size_t)len;
        memcpy(p, r->buf + r->pos, k);
        r->pos += k, p += k, len -= k;
    }
    return 0;
}

static int r_section(R *r, uint32_t tag, void *d, uint64_t len) {
    SecHdr h;
    if (r_raw(r, &h, sizeof h) || h.tag != tag || h.len != len) return r->err = r->err ? r->err : EINVAL, -1;
    return r_raw(r, d, len);
}

/* A section of any length (up to max), in memory the caller frees. */
static int r_section_any(R *r, uint32_t tag, void **d, uint64_t *len, uint64_t max) {
    SecHdr h;
    *d = NULL, *len = 0;
    if (r_raw(r, &h, sizeof h) || h.tag != tag || h.len > max) return r->err = r->err ? r->err : EINVAL, -1;
    *d = malloc(h.len ? h.len : 1);
    if (!*d) return r->err = ENOMEM, -1;
    *len = h.len;
    return r_raw(r, *d, h.len);
}

#define R_RANGE(r, tag, p, from, to) r_section(r, tag, (uint8_t *)(p) + offsetof(__typeof__(*(p)), from), \
    offsetof(__typeof__(*(p)), to) + sizeof((p)->to) - offsetof(__typeof__(*(p)), from))

/* ---- CPUs ---- */

static void cpu_get(const HvCpu *c, CpuState *s) {
    memset(s, 0, sizeof *s);
    memcpy(s->x, c->x, sizeof s->x);
    s->sp = c->sp, s->pc = c->pc, s->nzcv = c->nzcv;
    memcpy(s->v, c->v, sizeof s->v);
    s->fpcr = c->fpcr, s->fpsr = c->fpsr;
    s->tpidr_el0 = c->tpidr_el0, s->tpidrro_el0 = c->tpidrro_el0, s->tpidr_el1 = c->tpidr_el1, s->elr_el1 = c->elr_el1;
    s->spsr_el1 = c->spsr_el1, s->sp_el0 = c->sp_el0, s->daif = c->daif, s->sp_el1 = c->sp_el1;
    s->pstate_extra = c->pstate_extra, s->sctlr_el1 = c->sctlr_el1, s->esr_el1 = c->esr_el1, s->far_el1 = c->far_el1;
    s->tcr_el1 = c->tcr_el1, s->par_el1 = c->par_el1, s->el0_cnt = c->el0_cnt, s->spsel = c->spsel, s->el = c->el;
    s->off = (uint32_t)c->off;
    s->ttbr0_el1 = c->ttbr0_el1, s->ttbr1_el1 = c->ttbr1_el1, s->mair_el1 = c->mair_el1, s->amair_el1 = c->amair_el1;
    s->vbar_el1 = c->vbar_el1, s->afsr0_el1 = c->afsr0_el1, s->afsr1_el1 = c->afsr1_el1, s->contextidr_el1 = c->contextidr_el1;
    s->cpacr_el1 = c->cpacr_el1, s->mdscr_el1 = c->mdscr_el1, s->csselr_el1 = c->csselr_el1, s->cntkctl_el1 = c->cntkctl_el1;
    s->actlr_el1 = c->actlr_el1;
    s->cntv_ctl = c->cntv_ctl, s->cntv_cval = c->cntv_cval, s->cntp_ctl = c->cntp_ctl, s->cntp_cval = c->cntp_cval;
}

static void cpu_put(HvCpu *c, const CpuState *s) {
    memcpy(c->x, s->x, sizeof s->x);
    c->sp = s->sp, c->pc = s->pc, c->nzcv = s->nzcv;
    memcpy(c->v, s->v, sizeof s->v);
    c->fpcr = s->fpcr, c->fpsr = s->fpsr;
    c->tpidr_el0 = s->tpidr_el0, c->tpidrro_el0 = s->tpidrro_el0, c->tpidr_el1 = s->tpidr_el1, c->elr_el1 = s->elr_el1;
    c->spsr_el1 = s->spsr_el1, c->sp_el0 = s->sp_el0, c->daif = s->daif, c->sp_el1 = s->sp_el1;
    c->pstate_extra = s->pstate_extra, c->sctlr_el1 = s->sctlr_el1, c->esr_el1 = s->esr_el1, c->far_el1 = s->far_el1;
    c->tcr_el1 = s->tcr_el1, c->par_el1 = s->par_el1, c->el0_cnt = s->el0_cnt, c->spsel = s->spsel, c->el = s->el;
    c->off = (int)s->off;
    c->parked_off = 0;
    c->ttbr0_el1 = s->ttbr0_el1, c->ttbr1_el1 = s->ttbr1_el1, c->mair_el1 = s->mair_el1, c->amair_el1 = s->amair_el1;
    c->vbar_el1 = s->vbar_el1, c->afsr0_el1 = s->afsr0_el1, c->afsr1_el1 = s->afsr1_el1, c->contextidr_el1 = s->contextidr_el1;
    c->cpacr_el1 = s->cpacr_el1, c->mdscr_el1 = s->mdscr_el1, c->csselr_el1 = s->csselr_el1, c->cntkctl_el1 = s->cntkctl_el1;
    c->actlr_el1 = s->actlr_el1;
    c->cntv_ctl = s->cntv_ctl, c->cntv_cval = s->cntv_cval, c->cntp_ctl = s->cntp_ctl, c->cntp_cval = s->cntp_cval;
    c->excl_addr = ~0ull; /* an LDXR before the save: its STXR fails and the guest tries again, as after any interrupt */
    c->exit_req = 0;
    atomic_store(&c->halted, HV_HALT_NONE);
}

/* ---- RAM ---- */

static int page_zero(const uint8_t *p) {
    const uint64_t *q = (const uint64_t *)p;
    for (size_t i = 0; i < PAGE / 8; i += 8)
        if (q[i] | q[i + 1] | q[i + 2] | q[i + 3] | q[i + 4] | q[i + 5] | q[i + 6] | q[i + 7]) return 0;
    return 1;
}

typedef struct Slot {
    ChunkHdr h;
    uint8_t *stage; /* the chunk's stored pages, one after another */
    uint8_t *out;   /* compressed */
    void *scratch;
} Slot;

static int slots_alloc(Slot *s, int n) {
    size_t scratch = compression_encode_scratch_buffer_size(COMPRESSION_LZ4);
    size_t dscratch = compression_decode_scratch_buffer_size(COMPRESSION_LZ4);
    if (dscratch > scratch) scratch = dscratch;
    for (int i = 0; i < n; i++) {
        s[i].stage = malloc(CHUNK_BYTES);
        s[i].out = malloc(CHUNK_BYTES);
        s[i].scratch = malloc(scratch ? scratch : 1);
        if (!s[i].stage || !s[i].out || !s[i].scratch) return -1;
    }
    return 0;
}

static void slots_free(Slot *s, int n) {
    for (int i = 0; i < n; i++) free(s[i].stage), free(s[i].out), free(s[i].scratch);
}

static double pack_secs, write_secs, wait_secs; /* for the log: compressing, writing, and waiting for a batch to be compressed */
static _Atomic uint64_t stat_mincore_ns, stat_scan_ns, stat_reclaim_ns, stat_lz4_ns;
static _Atomic uint64_t stat_touched_pages, stat_untouched_pages, stat_zero_pages, stat_raw_chunks;

static double mono(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static uint64_t mono_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}

/* One chunk into a slot: which pages have something, and those pages compressed. */
static void chunk_pack(Slot *s, const uint8_t *base, uint64_t size, uint32_t index, int use_mincore, int reclaim) {
    uint64_t from = (uint64_t)index * CHUNK_BYTES;
    uint32_t pages = (uint32_t)((size - from < CHUNK_BYTES ? size - from : CHUNK_BYTES) / PAGE);
    size_t chunk_len = (size_t)pages * PAGE;
    memset(&s->h, 0, sizeof s->h);
    s->h.index = index;
    size_t host_page = (size_t)getpagesize();
    size_t vec_n = (chunk_len + host_page - 1) / host_page;
    char vec[CHUNK_BYTES / 4096];
    /* Untouched anonymous pages are neither resident nor paged out. A file's page can be written back and dropped, and
       then looks the same while it holds data: file-backed RAM is read whole. */
    uint64_t t0 = mono_ns();
    int have_vec = use_mincore && mincore((void *)(base + from), chunk_len, vec) == 0;
    uint64_t t1 = mono_ns();
    if (use_mincore) atomic_fetch_add_explicit(&stat_mincore_ns, t1 - t0, memory_order_relaxed);
    uint64_t untouched = 0, touched = 0, zeroed = 0;
    for (uint32_t i = 0; i < pages; i++) {
        const uint8_t *pg = base + from + (uint64_t)i * PAGE;
        if (have_vec) {
            int is_touched = 0;
            size_t first = (size_t)(i * PAGE) / host_page, last = (size_t)((i + 1) * PAGE - 1) / host_page;
            for (size_t k = first; k <= last && k < vec_n; k++)
                if (vec[k] & (MINCORE_INCORE | MINCORE_PAGED_OUT)) is_touched = 1;
            if (!is_touched) { untouched++; continue; }
        }
        touched++;
        if (page_zero(pg)) { zeroed++; continue; }
        memcpy(s->stage + (uint64_t)s->h.stored * PAGE, pg, PAGE);
        s->h.bitmap[i / 8] |= (uint8_t)(1u << (i % 8));
        s->h.stored++;
    }
    uint64_t t2 = mono_ns();
    atomic_fetch_add_explicit(&stat_scan_ns, t2 - t1, memory_order_relaxed);
    atomic_fetch_add_explicit(&stat_touched_pages, touched, memory_order_relaxed);
    atomic_fetch_add_explicit(&stat_untouched_pages, untouched, memory_order_relaxed);
    atomic_fetch_add_explicit(&stat_zero_pages, zeroed, memory_order_relaxed);
    /* Release guest RAM pages right after reading them so scanning 4 GB never decompresses the whole guest into
       physical RAM at once (which triggers iOS Jetsam vm-compressor-space-shortage / vm-pageshortage). */
    if (reclaim) {
        madvise((void *)(base + from), chunk_len, MADV_FREE);
        mmap((void *)(base + from), chunk_len, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
    } else if (chunk_len) {
        madvise((void *)(base + from), chunk_len, use_mincore ? MADV_PAGEOUT : MADV_DONTNEED);
    }
    uint64_t t3 = mono_ns();
    atomic_fetch_add_explicit(&stat_reclaim_ns, t3 - t2, memory_order_relaxed);
    size_t raw = (size_t)s->h.stored * PAGE;
    if (!raw) return;
    size_t got = compression_encode_buffer(s->out, CHUNK_BYTES, s->stage, raw, s->scratch, COMPRESSION_LZ4);
    uint64_t t4 = mono_ns();
    atomic_fetch_add_explicit(&stat_lz4_ns, t4 - t3, memory_order_relaxed);
    if (got && got < raw) s->h.bytes = (uint32_t)got;
    else {
        s->h.raw = 1, s->h.bytes = (uint32_t)raw;
        atomic_fetch_add_explicit(&stat_raw_chunks, 1, memory_order_relaxed);
    }
}

/* Chunks are compressed a batch at a time on every core, the next batch while the last one is written. */
static int save_ram(W *w, HvRam *ram, uint64_t *stored_pages, int file_backed, int reclaim, const char *label) {
    uint32_t nchunks = (uint32_t)((ram->size + CHUNK_BYTES - 1) / CHUNK_BYTES);
    RamHdr rh = {ram->pa, ram->size, CHUNK_PAGES, nchunks};
    w_raw(w, &(SecHdr){TAG('R', 'A', 'M', ' '), 0, sizeof rh}, sizeof(SecHdr));
    w_raw(w, &rh, sizeof rh);
    Slot set[2][BATCH];
    memset(set, 0, sizeof set);
    if (slots_alloc(set[0], BATCH) || slots_alloc(set[1], BATCH)) {
        slots_free(set[0], BATCH), slots_free(set[1], BATCH);
        return w->err = ENOMEM, -1;
    }
    atomic_store(&stat_mincore_ns, 0);
    atomic_store(&stat_scan_ns, 0);
    atomic_store(&stat_reclaim_ns, 0);
    atomic_store(&stat_lz4_ns, 0);
    atomic_store(&stat_touched_pages, 0);
    atomic_store(&stat_untouched_pages, 0);
    atomic_store(&stat_zero_pages, 0);
    atomic_store(&stat_raw_chunks, 0);
    uint64_t reg_stored0 = *stored_pages, reg_pos0 = w->total;
    double reg_t0 = mono(), reg_wait = 0, reg_flush = 0, reg_pwrite = 0, reg_lseek = 0;
    double max_pack_ms = 0, max_write_ms = 0;
    uint32_t max_pack_idx = 0, max_write_idx = 0, slow_batches = 0;
    uint32_t next_mark = nchunks >= 8 ? nchunks / 4 : nchunks + 1;
    double q_t0 = reg_t0, q_wait = 0, q_write = 0;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_group_t packing = dispatch_group_create();
    const uint8_t *base = ram->host;
    uint64_t size = ram->size;
    __block double packed = 0;
    __block double last_batch_pack_ms = 0;
    void (^pack)(Slot *, uint32_t, uint32_t) = ^(Slot *sl, uint32_t first, uint32_t n) {
        dispatch_group_async(packing, q, ^{
            double t0 = mono();
            dispatch_apply(n, q, ^(size_t k) { chunk_pack(&sl[k], base, size, first + (uint32_t)k, !file_backed, reclaim); });
            double dt = mono() - t0;
            packed += dt;
            last_batch_pack_ms = dt * 1e3;
        });
    };
    uint32_t n0 = nchunks < BATCH ? nchunks : BATCH;
    if (n0) pack(set[0], 0, n0);
    int cur = 0;
    for (uint32_t first = 0; first < nchunks && !w->err; first += BATCH, cur ^= 1) {
        uint32_t n = nchunks - first < BATCH ? nchunks - first : BATCH;
        double t0 = mono();
        dispatch_group_wait(packing, DISPATCH_TIME_FOREVER);
        double t1 = mono();
        double pack_ms = last_batch_pack_ms;
        if (pack_ms > max_pack_ms) max_pack_ms = pack_ms, max_pack_idx = first;
        uint32_t next = first + BATCH;
        if (next < nchunks) pack(set[cur ^ 1], next, nchunks - next < BATCH ? nchunks - next : BATCH);
        Slot *sl = set[cur];
        /* The batch's chunks at once, each at its own place in the file: past the page cache a write waits for
           the flash, and one at a time leaves it mostly idle. */
        double tf0 = mono();
        w_flush(w);
        double tf1 = mono();
        uint64_t at[BATCH], pos = w->total;
        for (uint32_t k = 0; k < n; k++) {
            at[k] = pos;
            pos += sizeof sl[k].h + sl[k].h.bytes;
            *stored_pages += sl[k].h.stored;
        }
        __block _Atomic int failed = 0;
        int fd = w->fd;
        const uint64_t *atp = at;
        dispatch_apply(n, q, ^(size_t k) {
            struct iovec v[2] = {{&sl[k].h, sizeof sl[k].h}, {sl[k].h.raw ? sl[k].stage : sl[k].out, sl[k].h.bytes}};
            size_t want = v[0].iov_len + v[1].iov_len, done = 0;
            while (done < want) {
                ssize_t got = pwritev(fd, v, v[1].iov_len ? 2 : 1, (off_t)(atp[k] + done));
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) {
                    failed = errno ? errno : EIO;
                    return;
                }
                done += (size_t)got;
                for (int i = 0; i < 2; i++) { /* what is left of the two pieces */
                    size_t take = (size_t)got < v[i].iov_len ? (size_t)got : v[i].iov_len;
                    v[i].iov_base = (uint8_t *)v[i].iov_base + take, v[i].iov_len -= take, got -= (ssize_t)take;
                }
            }
        });
        double tp1 = mono();
        if (failed) w->err = failed;
        w->total = pos;
        if (lseek(fd, (off_t)pos, SEEK_SET) != (off_t)pos && !w->err) w->err = errno;
        double t2 = mono();
        double wt = t1 - t0, wr = t2 - t1;
        double w_ms = wr * 1e3;
        if (w_ms > max_write_ms) max_write_ms = w_ms, max_write_idx = first;
        if ((pack_ms >= 500.0 || w_ms >= 500.0) && slow_batches < 10) {
            slow_batches++;
            fprintf(stderr, "hengevm: snapshot: slow %s batch %u/%u (pack %.0f ms, wait %.0f ms, write %.0f ms, out %llu KB)\n",
                    label, first, nchunks, pack_ms, wt * 1e3, w_ms, (unsigned long long)((pos - at[0]) >> 10));
        }
        reg_wait += wt, reg_flush += tf1 - tf0, reg_pwrite += tp1 - tf1, reg_lseek += t2 - tp1;
        q_wait += wt, q_write += wr;
        write_secs += wr;
        wait_secs += wt;
        if (first + n >= next_mark && next_mark <= nchunks) {
            double now = mono();
            fprintf(stderr, "hengevm: snapshot: %s %u/%u chunks (%.0f%%), %.2f s elapsed (quarter %.2f s: wait %.2f s, write %.2f s, wrote %llu MB)\n",
                    label, first + n, nchunks, 100.0 * (double)(first + n) / nchunks, now - reg_t0, now - q_t0, q_wait, q_write,
                    (unsigned long long)((w->total - reg_pos0) >> 20));
            q_t0 = now, q_wait = q_write = 0;
            next_mark += nchunks / 4;
            if (next_mark + nchunks / 8 >= nchunks && first + n < nchunks) next_mark = nchunks;
        }
    }
    dispatch_group_wait(packing, DISPATCH_TIME_FOREVER);
    pack_secs += packed;
    slots_free(set[0], BATCH), slots_free(set[1], BATCH);
    double reg_wall = mono() - reg_t0;
    fprintf(stderr,
            "hengevm: snapshot: ram %s %llu MB (%u chunks, %s%s): %.2f s wall (wait %.2f s, pack_wall %.2f s, flush %.2f s, pwritev %.2f s, lseek %.2f s; "
            "max pack %.0f ms @%u, max write %.0f ms @%u); worker cpu-sum: mincore %.2f s, scan+copy %.2f s, reclaim %.2f s, lz4 %.2f s; "
            "pages touched %llu, untouched %llu, zero %llu, stored %llu, raw_chunks %llu, out %llu MB\n",
            label, (unsigned long long)(ram->size >> 20), nchunks, file_backed ? "file" : "anon", reclaim ? "+reclaim" : "",
            reg_wall, reg_wait, packed, reg_flush, reg_pwrite, reg_lseek,
            max_pack_ms, max_pack_idx, max_write_ms, max_write_idx,
            (double)atomic_load(&stat_mincore_ns) * 1e-9, (double)atomic_load(&stat_scan_ns) * 1e-9,
            (double)atomic_load(&stat_reclaim_ns) * 1e-9, (double)atomic_load(&stat_lz4_ns) * 1e-9,
            (unsigned long long)atomic_load(&stat_touched_pages), (unsigned long long)atomic_load(&stat_untouched_pages),
            (unsigned long long)atomic_load(&stat_zero_pages), (unsigned long long)(*stored_pages - reg_stored0),
            (unsigned long long)atomic_load(&stat_raw_chunks), (unsigned long long)((w->total - reg_pos0) >> 20));
    return w->err ? -1 : 0;
}

static int chunk_unpack(Slot *s, uint8_t *base, uint64_t size) {
    uint64_t from = (uint64_t)s->h.index * CHUNK_BYTES;
    if (from >= size) return -1;
    uint32_t pages = (uint32_t)((size - from < CHUNK_BYTES ? size - from : CHUNK_BYTES) / PAGE);
    size_t raw = (size_t)s->h.stored * PAGE;
    const uint8_t *src = s->out;
    if (!s->h.raw) {
        if (compression_decode_buffer(s->stage, CHUNK_BYTES, s->out, s->h.bytes, s->scratch, COMPRESSION_LZ4) != raw) return -1;
        src = s->stage;
    } else if (s->h.bytes != raw) return -1;
    uint32_t k = 0;
    for (uint32_t i = 0; i < pages && k < s->h.stored; i++)
        if (s->h.bitmap[i / 8] & (1u << (i % 8))) memcpy(base + from + (uint64_t)i * PAGE, src + (uint64_t)k++ * PAGE, PAGE);
    return k == s->h.stored ? 0 : -1;
}

static double read_secs, unpack_secs; /* for the log: reading, and decompressing alongside */

/* A batch is read while the one before it is decompressed into RAM on the other cores. */
static int load_ram(R *r, HvRam *ram) {
    RamHdr rh;
    if (r_section(r, TAG('R', 'A', 'M', ' '), &rh, sizeof rh)) return -1;
    uint32_t nchunks = (uint32_t)((ram->size + CHUNK_BYTES - 1) / CHUNK_BYTES);
    if (rh.pa != ram->pa || rh.size != ram->size || rh.chunk_pages != CHUNK_PAGES || rh.nchunks != nchunks) return r->err = EINVAL, -1;
    Slot set[2][BATCH];
    memset(set, 0, sizeof set);
    if (slots_alloc(set[0], BATCH) || slots_alloc(set[1], BATCH)) {
        slots_free(set[0], BATCH), slots_free(set[1], BATCH);
        return r->err = ENOMEM, -1;
    }
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_group_t unpacking = dispatch_group_create();
    __block _Atomic int bad = 0;
    __block double unpacked = 0;
    uint8_t *base = ram->host;
    uint64_t size = ram->size;
    int cur = 0;
    for (uint32_t first = 0; first < nchunks && !bad; first += BATCH, cur ^= 1) {
        uint32_t n = nchunks - first < BATCH ? nchunks - first : BATCH;
        Slot *sl = set[cur];
        double t0 = mono();
        for (uint32_t k = 0; k < n; k++) {
            if (r_raw(r, &sl[k].h, sizeof sl[k].h) || sl[k].h.index != first + k || sl[k].h.bytes > CHUNK_BYTES ||
                sl[k].h.stored > CHUNK_PAGES || r_raw(r, sl[k].out, sl[k].h.bytes)) {
                bad = 1;
                break;
            }
        }
        read_secs += mono() - t0;
        dispatch_group_wait(unpacking, DISPATCH_TIME_FOREVER); /* the other set is free again */
        if (bad) break;
        dispatch_group_async(unpacking, q, ^{
            double t1 = mono();
            dispatch_apply(n, q, ^(size_t k) {
                if (sl[k].h.stored && chunk_unpack(&sl[k], base, size)) bad = 1;
            });
            unpacked += mono() - t1;
        });
    }
    dispatch_group_wait(unpacking, DISPATCH_TIME_FOREVER);
    unpack_secs += unpacked;
    slots_free(set[0], BATCH), slots_free(set[1], BATCH);
    if (bad && !r->err) r->err = EINVAL;
    return bad ? -1 : 0;
}

/* ---- devices ---- */

static void save_pci(W *w, uint32_t tag, const HvPciDev *d) {
    w_section(w, tag, d->config, sizeof d->config);
    w_section(w, tag, &d->intx, sizeof d->intx);
}

static int load_pci(R *r, uint32_t tag, HvPciDev *d) {
    return r_section(r, tag, d->config, sizeof d->config) || r_section(r, tag, &d->intx, sizeof d->intx) ? -1 : 0;
}

static void save_virtio(W *w, uint32_t tag, const HvVirtio *v) {
    save_pci(w, tag, &v->pci);
    w_section(w, tag, RANGE(v, features, config_len));
}

static int load_virtio(R *r, uint32_t tag, HvVirtio *v) {
    return load_pci(r, tag, &v->pci) || R_RANGE(r, tag, v, features, config_len) ? -1 : 0;
}

#define VBLK TAG('V', 'B', 'L', 'K')
#define VNET TAG('V', 'N', 'E', 'T')
#define VSND TAG('V', 'S', 'N', 'D')
#define VBAL TAG('V', 'B', 'A', 'L')
#define VINP TAG('V', 'I', 'N', 'P')
#define XHCI TAG('X', 'H', 'C', 'I')
#define VTDC TAG('V', 'T', 'D', 'C')

#define VTDC_MAX_BLOB (16u << 20)

typedef struct VtdecSessionSnap {
    uint32_t idx;
    uint8_t uuid[16];
    int32_t codec, started;
    uint32_t width, height;
    int32_t pending;
    uint32_t req_id;
    uint8_t buf_uuid[16];
    int32_t has_buf;
    int64_t frame_id;
    uint32_t info_flags;
    uint8_t reply_buf[128];
    uint32_t reply_len;
    uint64_t lent;
    int32_t dbuf_active, tiles;
} VtdecSessionSnap;

typedef struct VtdecMetaSnap {
    uint64_t next_req_id;
    uint8_t last_type[4];
    uint64_t last_reply_id;
    int32_t last_status, have_last;
} VtdecMetaSnap;

static void w_blob(W *w, uint32_t tag, const void *data, uint32_t len) {
    w_section(w, tag, &len, sizeof len);
    if (len) w_section(w, tag, data, len);
}

static int r_blob(R *r, uint32_t tag, uint8_t **out, uint32_t *out_len, uint32_t max_len) {
    uint32_t len = 0;
    if (r_section(r, tag, &len, sizeof len)) return -1;
    if (len > max_len) return r->err = EINVAL, -1;
    *out = NULL, *out_len = 0;
    if (!len) return 0;
    uint8_t *buf = malloc(len);
    if (!buf) return r->err = ENOMEM, -1;
    if (r_section(r, tag, buf, len)) {
        free(buf);
        return -1;
    }
    *out = buf, *out_len = len;
    return 0;
}

static void save_vtdec(W *w, HvVtdec *d) {
    uint32_t present = d != NULL;
    w_section(w, VTDC, &present, sizeof present);
    if (!d) return;
    pthread_mutex_lock(&d->mu);
    save_virtio(w, VTDC, &d->vio);
    VtdecMetaSnap meta = {.next_req_id = d->next_req_id, .last_reply_id = d->last_reply_id,
                          .last_status = d->last_status, .have_last = d->have_last};
    memcpy(meta.last_type, d->last_type, sizeof meta.last_type);
    w_section(w, VTDC, &meta, sizeof meta);
    uint32_t out_n = d->out_n <= HV_VTDEC_OUTBOX ? d->out_n : 0;
    w_section(w, VTDC, &out_n, sizeof out_n);
    for (uint32_t i = 0; i < out_n; i++) {
        uint32_t slot = (d->out_head + i) % HV_VTDEC_OUTBOX;
        w_blob(w, VTDC, d->out[slot].b, d->out[slot].b ? d->out[slot].len : 0);
    }
    w_blob(w, VTDC, d->frag, d->frag ? d->frag_len : 0);
    uint32_t nused = 0;
    for (int i = 0; i < HV_VTDEC_MAX_SESSIONS; i++)
        if (d->sessions[i].used) nused++;
    w_section(w, VTDC, &nused, sizeof nused);
    for (int i = 0; i < HV_VTDEC_MAX_SESSIONS; i++) {
        HvVtdecSession *s = &d->sessions[i];
        if (!s->used) continue;
        VtdecSessionSnap ss = {
            .idx = (uint32_t)i, .codec = s->codec, .started = s->started,
            .width = s->width, .height = s->height, .pending = s->pending,
            .req_id = s->req_id, .has_buf = s->has_buf, .frame_id = s->frame_id,
            .info_flags = s->info_flags, .reply_len = s->reply_len, .lent = s->lent,
            .dbuf_active = s->dbuf_at != 0, .tiles = s->tiles,
        };
        memcpy(ss.uuid, s->uuid, sizeof ss.uuid);
        memcpy(ss.buf_uuid, s->buf_uuid, sizeof ss.buf_uuid);
        memcpy(ss.reply_buf, s->reply_buf, sizeof ss.reply_buf);
        w_section(w, VTDC, &ss, sizeof ss);
        w_blob(w, VTDC, s->fd, s->fd ? s->fd_len : 0);
        w_blob(w, VTDC, s->sbf, s->sbf ? s->sbf_len : 0);
        w_blob(w, VTDC, s->tiles_fd, s->tiles_fd ? s->tiles_fd_len : 0);
        uint32_t nlater = s->nlater > 0 ? (uint32_t)s->nlater : 0;
        w_section(w, VTDC, &nlater, sizeof nlater);
        for (uint32_t k = 0; k < nlater; k++) {
            int64_t fid = s->later[k].frame_id;
            uint32_t ifl = s->later[k].info_flags;
            w_section(w, VTDC, &fid, sizeof fid);
            w_section(w, VTDC, &ifl, sizeof ifl);
            w_blob(w, VTDC, s->later[k].sbf, s->later[k].sbf ? s->later[k].sbf_len : 0);
        }
    }
    pthread_mutex_unlock(&d->mu);
}

static void vtdec_clear_dynamic(HvVtdec *d) {
    for (uint32_t i = 0; i < HV_VTDEC_OUTBOX; i++) {
        free(d->out[i].b);
        d->out[i].b = NULL, d->out[i].len = 0;
    }
    d->out_head = 0, d->out_n = 0;
    free(d->frag);
    d->frag = NULL, d->frag_len = 0, d->frag_cap = 0;
    for (int i = 0; i < HV_VTDEC_MAX_SESSIONS; i++) {
        free(d->sessions[i].fd);
        free(d->sessions[i].sbf);
        free(d->sessions[i].tiles_fd);
        for (int k = 0; k < d->sessions[i].nlater; k++) free(d->sessions[i].later[k].sbf);
        free(d->sessions[i].later);
        memset(&d->sessions[i], 0, sizeof d->sessions[i]);
    }
}

static int load_vtdec(R *r, HvVtdec *d) {
    uint32_t present = 0;
    if (r_section(r, VTDC, &present, sizeof present)) return -1;
    if (present != (uint32_t)(d != NULL)) return r->err = EINVAL, -1;
    if (!d) return 0;
    pthread_mutex_lock(&d->mu);
    vtdec_clear_dynamic(d);
    VtdecMetaSnap meta;
    uint32_t out_n = 0, nused = 0;
    if (load_virtio(r, VTDC, &d->vio) || r_section(r, VTDC, &meta, sizeof meta) ||
        r_section(r, VTDC, &out_n, sizeof out_n) || out_n > HV_VTDEC_OUTBOX) {
        pthread_mutex_unlock(&d->mu);
        return r->err = r->err ? r->err : EINVAL, -1;
    }
    d->next_req_id = meta.next_req_id;
    memcpy(d->last_type, meta.last_type, sizeof d->last_type);
    d->last_reply_id = meta.last_reply_id;
    d->last_status = meta.last_status;
    d->have_last = meta.have_last;
    for (uint32_t i = 0; i < out_n; i++) {
        if (r_blob(r, VTDC, &d->out[i].b, &d->out[i].len, VTDC_MAX_BLOB)) {
            pthread_mutex_unlock(&d->mu);
            return -1;
        }
    }
    d->out_head = 0, d->out_n = out_n;
    if (r_blob(r, VTDC, &d->frag, &d->frag_len, 8u << 20)) {
        pthread_mutex_unlock(&d->mu);
        return -1;
    }
    d->frag_cap = d->frag_len;
    if (r_section(r, VTDC, &nused, sizeof nused) || nused > HV_VTDEC_MAX_SESSIONS) {
        pthread_mutex_unlock(&d->mu);
        return r->err = r->err ? r->err : EINVAL, -1;
    }
    uint64_t now_ms = hv_vtdec_now_ms();
    for (uint32_t n = 0; n < nused; n++) {
        VtdecSessionSnap ss;
        if (r_section(r, VTDC, &ss, sizeof ss) || ss.idx >= HV_VTDEC_MAX_SESSIONS ||
            ss.reply_len > sizeof d->sessions[0].reply_buf || d->sessions[ss.idx].used) {
            pthread_mutex_unlock(&d->mu);
            return r->err = r->err ? r->err : EINVAL, -1;
        }
        HvVtdecSession *s = &d->sessions[ss.idx];
        s->used = 1;
        memcpy(s->uuid, ss.uuid, sizeof s->uuid);
        s->codec = ss.codec, s->started = ss.started;
        s->width = ss.width, s->height = ss.height;
        s->pending = ss.pending, s->req_id = ss.req_id;
        memcpy(s->buf_uuid, ss.buf_uuid, sizeof s->buf_uuid);
        s->has_buf = ss.has_buf, s->frame_id = ss.frame_id, s->info_flags = ss.info_flags;
        memcpy(s->reply_buf, ss.reply_buf, sizeof s->reply_buf);
        s->reply_len = ss.reply_len, s->lent = ss.lent, s->tiles = ss.tiles;
        s->dbuf_at = (ss.pending && ss.dbuf_active) ? now_ms : 0;
        uint32_t nlater = 0;
        if (r_blob(r, VTDC, &s->fd, &s->fd_len, VTDC_MAX_BLOB) ||
            r_blob(r, VTDC, &s->sbf, &s->sbf_len, VTDC_MAX_BLOB) ||
            r_blob(r, VTDC, &s->tiles_fd, &s->tiles_fd_len, VTDC_MAX_BLOB) ||
            r_section(r, VTDC, &nlater, sizeof nlater)) {
            pthread_mutex_unlock(&d->mu);
            return -1;
        }
        if (nlater > 4096) {
            pthread_mutex_unlock(&d->mu);
            return r->err = EINVAL, -1;
        }
        if (nlater) {
            s->later = calloc(nlater, sizeof *s->later);
            if (!s->later) {
                pthread_mutex_unlock(&d->mu);
                return r->err = ENOMEM, -1;
            }
            s->later_cap = (int)nlater;
            for (uint32_t k = 0; k < nlater; k++) {
                int64_t fid = 0;
                uint32_t ifl = 0;
                if (r_section(r, VTDC, &fid, sizeof fid) || r_section(r, VTDC, &ifl, sizeof ifl) ||
                    r_blob(r, VTDC, &s->later[k].sbf, &s->later[k].sbf_len, VTDC_MAX_BLOB) ||
                    s->later_bytes + s->later[k].sbf_len > HV_VTDEC_LATER_BYTES) {
                    s->nlater = (int)k;
                    pthread_mutex_unlock(&d->mu);
                    return r->err = r->err ? r->err : EINVAL, -1;
                }
                s->later[k].frame_id = fid;
                s->later[k].info_flags = ifl;
                s->later_bytes += s->later[k].sbf_len;
                s->nlater = (int)(k + 1);
            }
        }
    }
    pthread_mutex_unlock(&d->mu);
    return 0;
}

static void save_devices(W *w, HvVmapple *b) {
    w_section(w, TAG('B', 'O', 'R', 'D'), b->avp_rtc, sizeof b->avp_rtc);
    w_section(w, TAG('B', 'O', 'R', 'D'), &b->panic_events, sizeof b->panic_events);
    w_section(w, TAG('G', 'I', 'C', ' '), (const uint8_t *)b->gic + offsetof(HvGic, ctlr), sizeof(HvGic) - offsetof(HvGic, ctlr));
    w_section(w, TAG('U', 'A', 'R', 'T'), RANGE(b->uart, cr, rx_count));
    w_section(w, TAG('R', 'T', 'C', ' '), RANGE(b->rtc, offset, ris));
    w_section(w, TAG('G', 'P', 'I', 'O'), RANGE(b->gpio, data, old_in));
    w_section(w, TAG('A', 'E', 'S', ' '), RANGE(b->aes, status, cbc));
    w_section(w, TAG('B', 'D', 'I', 'F'), RANGE(b->bdif, usb_qsel, usb_q));
    w_section(w, TAG('C', 'F', 'G', ' '), b->cfg, 0x10000);
    w_section(w, TAG('A', 'V', 'P', 'R'), hv_vmapple_avp_regs(b->ctrr), 0x10000);
    w_section(w, TAG('A', 'V', 'P', 'R'), hv_vmapple_avp_regs(b->sealed), 0x10000);
    w_section(w, TAG('P', 'C', 'I', 'E'), b->pcie->line_count, sizeof b->pcie->line_count);
    save_pci(w, TAG('P', 'C', 'I', 'E'), &b->pcie->bridge);
    if (b->root_blk) save_virtio(w, VBLK, &b->root_blk->vio);
    if (b->aux_blk) save_virtio(w, VBLK, &b->aux_blk->vio);
    if (b->net) save_virtio(w, VNET, &b->net->vio);
    if (b->snd) {
        HvVirtioSnd *d = b->snd;
        save_virtio(w, VSND, &d->vio);
        w_section(w, VSND, RANGE(d, channels, running));
        w_section(w, VSND, d->ring, HV_VSND_RING);
        uint64_t wc[4] = {atomic_load(&d->written), atomic_load(&d->consumed), d->underruns, d->xfers};
        w_section(w, VSND, wc, sizeof wc);
        w_section(w, VSND, RANGE(d, pending, ptail));
    }
    if (b->balloon) {
        save_virtio(w, VBAL, &b->balloon->vio);
        w_section(w, VBAL, RANGE(b->balloon, target, told_pattern));
    }
    HvVirtioInput *in[2] = {b->keyboard, b->mouse};
    for (int i = 0; i < 2; i++)
        if (in[i]) {
            pthread_mutex_lock(&in[i]->mu);
            save_virtio(w, VINP, &in[i]->vio);
            w_section(w, VINP, RANGE(in[i], ring, dropped));
            pthread_mutex_unlock(&in[i]->mu);
        }
    if (b->usb) {
        HvXhci *x = b->usb;
        save_pci(w, XHCI, &x->pci);
        pthread_mutex_lock(&x->mu);
        w_section(w, XHCI, (const uint8_t *)x + offsetof(HvXhci, usbcmd), offsetof(HvXhci, mu) - offsetof(HvXhci, usbcmd));
        w_section(w, XHCI, (const uint8_t *)x + offsetof(HvXhci, reports), sizeof(HvXhci) - offsetof(HvXhci, reports));
        pthread_mutex_unlock(&x->mu);
    }
    double tv0 = mono();
    uint64_t vpos0 = w->total;
    save_vtdec(w, b->vtdec);
    double tv1 = mono();
    uint64_t vbytes = w->total - vpos0;
    double tp0 = mono();
    size_t pn = hv_pvg_lite_state(b->pvg, NULL, 0);
    uint8_t *pb = malloc(pn);
    if (pb && b->pvg) hv_pvg_lite_state(b->pvg, pb, pn);
    w_section(w, TAG('P', 'V', 'G', 'L'), pb, pb && b->pvg ? pn : 0);
    free(pb);
    double tp1 = mono();
    size_t dn = b->pvg ? hv_pvg_lite_display_state(b->pvg, NULL, 0) : 0;
    uint8_t *db = dn ? malloc(dn) : NULL;
    if (db) hv_pvg_lite_display_state(b->pvg, db, dn);
    w_section(w, TAG('P', 'V', 'G', 'D'), db, db ? dn : 0);
    free(db);
    double tp2 = mono();
    if (b->rng) save_virtio(w, TAG('V', 'R', 'N', 'G'), &b->rng->vio);
    if (b->snd && b->snd->input_enabled) {
        HvVirtioSnd *d = b->snd;
        w_section(w, TAG('V', 'S', 'N', 'I'), RANGE(d, cap_channels, cap_running));
        w_section(w, TAG('V', 'S', 'N', 'I'), d->cap_ring, HV_VSND_RING);
        uint64_t cwc[4] = {atomic_load(&d->cap_written), atomic_load(&d->cap_consumed), d->cap_overruns, d->cap_xfers};
        w_section(w, TAG('V', 'S', 'N', 'I'), cwc, sizeof cwc);
        w_section(w, TAG('V', 'S', 'N', 'I'), RANGE(d, cap_pending, cap_ptail));
    }
    if (b->usb && b->usb->bat) {
        pthread_mutex_lock(&b->usb->mu);
        w_section(w, TAG('X', 'B', 'A', 'T'), b->usb->bat, sizeof *b->usb->bat);
        pthread_mutex_unlock(&b->usb->mu);
    }
    fprintf(stderr, "hengevm: snapshot: devices detail: vtdec %.1f ms (%llu B), pvg_state %.1f ms (%zu B), pvg_display %.1f ms (%zu B)\n",
            (tv1 - tv0) * 1e3, (unsigned long long)vbytes, (tp1 - tp0) * 1e3, b->pvg ? pn : 0, (tp2 - tp1) * 1e3, dn);
}

static int load_devices(R *r, HvVmapple *b, void **display, uint64_t *display_len) {
    int bad = 0;
    bad |= r_section(r, TAG('B', 'O', 'R', 'D'), b->avp_rtc, sizeof b->avp_rtc);
    bad |= r_section(r, TAG('B', 'O', 'R', 'D'), &b->panic_events, sizeof b->panic_events);
    bad |= r_section(r, TAG('G', 'I', 'C', ' '), (uint8_t *)b->gic + offsetof(HvGic, ctlr), sizeof(HvGic) - offsetof(HvGic, ctlr));
    bad |= R_RANGE(r, TAG('U', 'A', 'R', 'T'), b->uart, cr, rx_count);
    bad |= R_RANGE(r, TAG('R', 'T', 'C', ' '), b->rtc, offset, ris);
    bad |= R_RANGE(r, TAG('G', 'P', 'I', 'O'), b->gpio, data, old_in);
    bad |= R_RANGE(r, TAG('A', 'E', 'S', ' '), b->aes, status, cbc);
    bad |= R_RANGE(r, TAG('B', 'D', 'I', 'F'), b->bdif, usb_qsel, usb_q);
    bad |= r_section(r, TAG('C', 'F', 'G', ' '), b->cfg, 0x10000);
    bad |= r_section(r, TAG('A', 'V', 'P', 'R'), hv_vmapple_avp_regs(b->ctrr), 0x10000);
    bad |= r_section(r, TAG('A', 'V', 'P', 'R'), hv_vmapple_avp_regs(b->sealed), 0x10000);
    bad |= r_section(r, TAG('P', 'C', 'I', 'E'), b->pcie->line_count, sizeof b->pcie->line_count);
    bad |= load_pci(r, TAG('P', 'C', 'I', 'E'), &b->pcie->bridge);
    if (bad) return -1;
    if (b->root_blk && load_virtio(r, VBLK, &b->root_blk->vio)) return -1;
    if (b->aux_blk && load_virtio(r, VBLK, &b->aux_blk->vio)) return -1;
    if (b->net && load_virtio(r, VNET, &b->net->vio)) return -1;
    if (b->snd) {
        HvVirtioSnd *d = b->snd;
        uint64_t wc[4];
        if (load_virtio(r, VSND, &d->vio) || R_RANGE(r, VSND, d, channels, running) || r_section(r, VSND, d->ring, HV_VSND_RING) ||
            r_section(r, VSND, wc, sizeof wc) || R_RANGE(r, VSND, d, pending, ptail))
            return -1;
        atomic_store(&d->written, wc[0]), atomic_store(&d->consumed, wc[1]);
        d->underruns = wc[2], d->xfers = wc[3];
    }
    if (b->balloon && (load_virtio(r, VBAL, &b->balloon->vio) || R_RANGE(r, VBAL, b->balloon, target, told_pattern))) return -1;
    HvVirtioInput *in[2] = {b->keyboard, b->mouse};
    for (int i = 0; i < 2; i++)
        if (in[i] && (load_virtio(r, VINP, &in[i]->vio) || R_RANGE(r, VINP, in[i], ring, dropped))) return -1;
    if (b->usb) {
        HvXhci *x = b->usb;
        if (load_pci(r, XHCI, &x->pci) ||
            r_section(r, XHCI, (uint8_t *)x + offsetof(HvXhci, usbcmd), offsetof(HvXhci, mu) - offsetof(HvXhci, usbcmd)) ||
            r_section(r, XHCI, (uint8_t *)x + offsetof(HvXhci, reports), sizeof(HvXhci) - offsetof(HvXhci, reports)))
            return -1;
    }
    if (load_vtdec(r, b->vtdec)) return -1;
    void *blob;
    uint64_t len;
    if (r_section_any(r, TAG('P', 'V', 'G', 'L'), &blob, &len, 1u << 20)) return free(blob), -1;
    int pvg_bad = b->pvg && len && hv_pvg_lite_set_state(b->pvg, blob, (size_t)len);
    free(blob);
    if (pvg_bad) return r->err = EINVAL, -1;
    /* The screen once RAM is back: its surfaces are described in guest memory. */
    if (r_section_any(r, TAG('P', 'V', 'G', 'D'), display, display_len, 8u << 20)) return -1;
    if (b->rng && load_virtio(r, TAG('V', 'R', 'N', 'G'), &b->rng->vio)) return -1;
    if (b->snd && b->snd->input_enabled) {
        HvVirtioSnd *d = b->snd;
        uint64_t cwc[4];
        if (R_RANGE(r, TAG('V', 'S', 'N', 'I'), d, cap_channels, cap_running) ||
            r_section(r, TAG('V', 'S', 'N', 'I'), d->cap_ring, HV_VSND_RING) ||
            r_section(r, TAG('V', 'S', 'N', 'I'), cwc, sizeof cwc) ||
            R_RANGE(r, TAG('V', 'S', 'N', 'I'), d, cap_pending, cap_ptail))
            return -1;
        atomic_store(&d->cap_written, cwc[0]), atomic_store(&d->cap_consumed, cwc[1]);
        d->cap_overruns = cwc[2], d->cap_xfers = cwc[3];
    }
    if (b->usb && b->usb->bat) {
        if (r_section(r, TAG('X', 'B', 'A', 'T'), b->usb->bat, sizeof *b->usb->bat)) return -1;
        b->usb->bat->dirty = 1;
    }
    return 0;
}

/* ---- the file ---- */

/* Free JIT translation tables that snapshot save never reads and hv_machine_free is about to free anyway
   (~600-750 MB of dirty RAM), giving iOS headroom before scanning guest RAM. */
static void release_jit_metadata(HvMachine *m) {
    free(m->blocks); m->blocks = NULL;
    free(m->churn); m->churn = NULL;
    for (uint32_t p = 0; p < HV_RING_MAX_PARTS; p++) {
        free(m->ring.parts[p].xids); m->ring.parts[p].xids = NULL;
        m->ring.parts[p].nxids = 0; m->ring.parts[p].xids_cap = 0;
        free(m->ring.parts[p].in_slots); m->ring.parts[p].in_slots = NULL;
        m->ring.parts[p].n_in_slots = 0; m->ring.parts[p].in_slots_cap = 0;
        m->ring.parts[p].in_overflow = 0; m->ring.parts[p].in_lock = 0;
    }
    free(m->slots); m->slots = NULL;
    free(m->slot_site.entries); m->slot_site.entries = NULL;
    free(m->slot_stub.entries); m->slot_stub.entries = NULL;
    free(m->slot_cond.entries); m->slot_cond.entries = NULL;
    free(m->slot_xbit); m->slot_xbit = NULL;
    free(m->xslot_hash); m->xslot_hash = NULL;
    free(m->young_xslot_hash); m->young_xslot_hash = NULL;
    for (uint32_t c = 0; c < HV_XSLOT_MAX_CHUNKS; c++) {
        free(m->xslot_chunks[c]); m->xslot_chunks[c] = NULL;
        free(m->young_xslot_chunks[c]); m->young_xslot_chunks[c] = NULL;
    }
    m->nxslots = 0; m->xslot_hash_cap = 0; m->nxchained = 0;
    m->nyoung_xslots = 0; m->young_xslot_hash_cap = 0; m->nyoung_xchained = 0;
    if (m->cold_va) {
        for (uint32_t i = 0; i < m->cold_va_nchunks; i++)
            for (uint32_t s = 0; s < HV_COLD_VA_SLABS; s++) free(m->cold_va[i].slabs[s]);
        free(m->cold_va); m->cold_va = NULL;
    }
    madvise(m->hash, sizeof m->hash, MADV_FREE);
    madvise(m->young_hash, sizeof m->young_hash, MADV_FREE);
    for (int i = 0; i < m->nram; i++) {
        free(m->ram[i].code_pages); m->ram[i].code_pages = NULL;
        free(m->ram[i].page_gen); m->ram[i].page_gen = NULL;
        free(m->ram[i].smc_mask); m->ram[i].smc_mask = NULL;
        free(m->ram[i].xlating); m->ram[i].xlating = NULL;
        free(m->ram[i].whint); m->ram[i].whint = NULL;
        free(m->ram[i].ijc_va); m->ram[i].ijc_va = NULL;
        free(m->ram[i].ijc_va2); m->ram[i].ijc_va2 = NULL;
        free(m->ram[i].xhead); m->ram[i].xhead = NULL;
        free(m->ram[i].young_xhead); m->ram[i].young_xhead = NULL;
    }
    for (int i = 0; i < HV_MAX_CPUS; i++) {
        free(m->percpu[i].ijc); m->percpu[i].ijc = NULL;
        free(m->percpu[i].ucode); m->percpu[i].ucode = NULL;
        free(m->percpu[i].cid_chunks); m->percpu[i].cid_chunks = NULL;
        for (int k = 0; k < HV_STASHES; k++) {
            free(m->percpu[i].stash[k].slot); m->percpu[i].stash[k].slot = NULL;
            free(m->percpu[i].stash[k].ent); m->percpu[i].stash[k].ent = NULL;
        }
    }
}

static int snapshot_save_impl(const char *path, const char *ident, int reclaim, char *err, size_t errlen) {
    HvMachine *m = hv_vm_machine();
    HvVmapple *b = hv_vm_board();
    int ncpus = hv_vm_ncpus();
    if (!m || !b || !b->ram || ncpus < 1) return fail(err, errlen, "No machine to save.");
    if (!hv_vm_pause_clean()) return fail(err, errlen, "The machine is not paused, or has disk work in flight.");
    if (b->vusb) return fail(err, errlen, "An installer cannot be saved.");
    double s_t0 = mono();
    char tmp[1100];
    snprintf(tmp, sizeof tmp, "%s.part", path);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return fail(err, errlen, "Cannot write %s: %s", tmp, strerror(errno));
    fcntl(fd, F_NOCACHE, 1);
    W w = {.fd = fd, .cap = 4u << 20};
    w.buf = malloc(w.cap);
    if (!w.buf) {
        close(fd);
        unlink(tmp);
        return fail(err, errlen, "Out of memory.");
    }
    SnapHeader h = {.version = SNAP_VERSION, .header_bytes = sizeof h, .fingerprint = fingerprint(),
                    .guest_counter = hv_vm_paused_counter(), .saved_at = (int64_t)time(NULL), .paused_wall_ns = hv_vm_paused_wall_ns(),
                    .ncpus = (uint32_t)ncpus,
                    .nram = (uint32_t)m->nram, .ram_size = b->ram_size};
    memcpy(h.magic, SNAP_MAGIC, 8);
    snprintf(h.ident, sizeof h.ident, "%s", ident ? ident : "");
    if (hv_vm_disk_identity(h.disk, sizeof h.disk) != 0) {
        free(w.buf);
        close(fd);
        unlink(tmp);
        return fail(err, errlen, "Cannot read the disk's details.");
    }
    double s_open = mono();
    w_raw(&w, &h, sizeof h);
    for (int i = 0; i < ncpus; i++) {
        CpuState s;
        cpu_get(hv_vm_cpu(i), &s);
        w_section(&w, TAG('C', 'P', 'U', ' '), &s, sizeof s);
        if (s.cntp_ctl & 1) fprintf(stderr, "hengevm: snapshot: cpu %d has its physical timer on (host counter based)\n", i);
    }
    double s_cpus = mono();
    save_devices(&w, b);
    double s_devs = mono();
    if (reclaim) release_jit_metadata(m);
    double s_jit = mono();
    uint64_t stored = 0;
    pack_secs = write_secs = wait_secs = 0;
    for (int i = 0; i < m->nram && !w.err; i++) {
        int is_main = m->ram[i].host == b->ram;
        save_ram(&w, &m->ram[i], &stored, is_main && b->ram_fd >= 0, reclaim && is_main, is_main ? "main" : "aux");
    }
    double s_ram = mono();
    Trailer t = {TAG('E', 'N', 'D', ' '), 0, w.total + sizeof(Trailer)};
    w_raw(&w, &t, sizeof t);
    w_flush(&w);
    double s_flush = mono();
    free(w.buf);
    int bad = w.err;
    if (!bad && fsync(fd) != 0) bad = errno;
    double s_fsync = mono();
    close(fd);
    double s_close = mono();
    if (!bad && rename(tmp, path) != 0) bad = errno;
    double s_done = mono();
    if (bad) {
        unlink(tmp);
        fprintf(stderr, "hengevm: snapshot: save failed after %.2f s: %s\n", s_done - s_t0, strerror(bad));
        return fail(err, errlen, "Cannot write the saved Mac: %s", strerror(bad));
    }
    fprintf(stderr,
            "hengevm: snapshot: saved %d CPUs and %llu MB of RAM (%llu pages with data) in %llu MB, %.2f s "
            "(open %.2f s, cpus %.2f s, devs %.2f s, release_jit %.2f s, ram %.2f s [pack_wall %.2f s, write %.2f s, wait %.2f s], "
            "flush %.2f s, fsync %.2f s, close %.2f s, rename %.2f s%s)\n",
            ncpus, (unsigned long long)(b->ram_size >> 20), (unsigned long long)stored, (unsigned long long)(t.total >> 20),
            s_done - s_t0, s_open - s_t0, s_cpus - s_open, s_devs - s_cpus, s_jit - s_devs, s_ram - s_jit,
            pack_secs, write_secs, wait_secs, s_flush - s_ram, s_fsync - s_flush, s_close - s_fsync, s_done - s_close,
            reclaim ? ", reclaimed" : "");
    return 0;
}

int hv_snapshot_save(const char *path, const char *ident, char *err, size_t errlen) {
    return snapshot_save_impl(path, ident, 0, err, errlen);
}

int hv_snapshot_save_reclaim(const char *path, const char *ident, char *err, size_t errlen) {
    return snapshot_save_impl(path, ident, 1, err, errlen);
}

static int read_header(int fd, SnapHeader *h, const char *ident, uint64_t *bytes) {
    struct stat st;
    Trailer t;
    if (fstat(fd, &st) != 0 || (uint64_t)st.st_size < sizeof *h + sizeof t) return -1;
    if (pread(fd, h, sizeof *h, 0) != (ssize_t)sizeof *h || memcmp(h->magic, SNAP_MAGIC, 8) || h->version != SNAP_VERSION ||
        h->header_bytes != sizeof *h || h->fingerprint != fingerprint())
        return -1;
    h->ident[sizeof h->ident - 1] = 0;
    if (strcmp(h->ident, ident ? ident : "")) return -2;
    if (pread(fd, &t, sizeof t, st.st_size - (off_t)sizeof t) != (ssize_t)sizeof t || t.tag != TAG('E', 'N', 'D', ' ') ||
        t.total != (uint64_t)st.st_size)
        return -1;
    if (bytes) *bytes = (uint64_t)st.st_size;
    return 0;
}

int hv_snapshot_check(const char *path, const char *ident, uint64_t *bytes, int64_t *saved_at) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    SnapHeader h;
    int r = read_header(fd, &h, ident, bytes);
    close(fd);
    if (!r && saved_at) *saved_at = h.saved_at;
    return r;
}

int hv_snapshot_restore(const char *path, const char *ident, char *err, size_t errlen) {
    HvMachine *m = hv_vm_machine();
    HvVmapple *b = hv_vm_board();
    int ncpus = hv_vm_ncpus();
    if (!m || !b || !b->ram) return fail(err, errlen, "No machine to restore into.");
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return fail(err, errlen, "No saved Mac: %s", strerror(errno));
    fcntl(fd, F_NOCACHE, 1);
    SnapHeader h;
    int hr = read_header(fd, &h, ident, NULL);
    if (hr) {
        close(fd);
        return fail(err, errlen, hr == -2 ? "The saved Mac is from another build of Henge or another disk." : "The saved Mac is incomplete or damaged.");
    }
    char disk_now[256];
    h.disk[sizeof h.disk - 1] = 0;
    if (hv_vm_disk_identity(disk_now, sizeof disk_now) != 0 || strcmp(disk_now, h.disk)) {
        close(fd);
        fprintf(stderr, "hengevm: snapshot: the disk changed since the save (%s, now %s)\n", h.disk, disk_now);
        return fail(err, errlen, "The Mac's disk has changed since it was saved.");
    }
    if (h.ncpus != (uint32_t)ncpus || h.nram != (uint32_t)m->nram || h.ram_size != b->ram_size) {
        close(fd);
        return fail(err, errlen, "The saved Mac had %u CPUs and %llu MB of RAM; this one is set up differently.", h.ncpus,
                    (unsigned long long)(h.ram_size >> 20));
    }
    R r = {.fd = fd, .cap = 4u << 20};
    r.buf = malloc(r.cap);
    if (!r.buf || lseek(fd, sizeof h, SEEK_SET) != (off_t)sizeof h) {
        free(r.buf);
        close(fd);
        return fail(err, errlen, "Out of memory.");
    }
    int bad = 0;
    CpuState cs[HV_MAX_CPUS];
    for (int i = 0; i < ncpus && !bad; i++) bad = r_section(&r, TAG('C', 'P', 'U', ' '), &cs[i], sizeof cs[i]);
    void *display = NULL;
    uint64_t display_len = 0;
    if (!bad) bad = load_devices(&r, b, &display, &display_len);
    read_secs = unpack_secs = 0;
    for (int i = 0; i < m->nram && !bad; i++) bad = load_ram(&r, &m->ram[i]);
    Trailer t;
    if (!bad) bad = r_raw(&r, &t, sizeof t) || t.tag != TAG('E', 'N', 'D', ' ');
    free(r.buf);
    close(fd);
    if (!bad && b->pvg && display_len) hv_pvg_lite_set_display_state(b->pvg, display, (size_t)display_len);
    free(display);
    if (bad) return fail(err, errlen, "The saved Mac could not be read (%s).", strerror(r.err ? r.err : EINVAL));
    /* The guest's clock goes on as far as the wall clock went since it stopped (see hv_vm_resume_counter). */
    m->cntvoff = hv_counter() - hv_vm_resume_counter(h.guest_counter, h.paused_wall_ns);
    for (int i = 0; i < ncpus; i++) {
        HvCpu *c = hv_vm_cpu(i);
        cpu_put(c, &cs[i]);
        c->cntvoff = m->cntvoff;
    }
    hv_gicv3_update(b->gic);
    if (b->snd) hv_virtio_snd_resume(b->snd);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    fprintf(stderr, "hengevm: snapshot: restored a Mac saved %lld s ago, in %.2f s (reading RAM %.2f s, decompressing %.2f s alongside)\n",
            (long long)(time(NULL) - h.saved_at), (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9,
            read_secs, unpack_secs);
    return 0;
}
