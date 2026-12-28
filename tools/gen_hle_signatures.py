#!/usr/bin/env python3
"""Generate masked-hash / exact-full HLE signatures for Henge (no Apple bytes emitted).

Usage:
  # Scan local macOS host system libraries:
  python3 tools/gen_hle_signatures.py --host

  # Hash a standalone raw function binary (whole words, 32..4096 bytes):
  python3 tools/gen_hle_signatures.py --raw memmove /path/to/memmove.bin

  # Optional shared-code prefix (--back N) or constant data prefix (--back N --data-len M):
  python3 tools/gen_hle_signatures.py --raw memset /path/to/enclosing.bin --back 96 --exit 104

  # Exact full-span (non-leaf / FP / literal pool) hash:
  python3 tools/gen_hle_signatures.py --raw sin /path/to/sin.bin --exact --back 80 --exit 0
  # Whole-span hash with PC-relative fields masked (portable across OS builds):
  python3 tools/gen_hle_signatures.py --raw strlcpy /path/to/strlcpy.bin --masked --back 0 --exit 1224

  # Output format:
  #   default: HV_HLE_SIGS text file ("id flags flags2 length exit back data_len 0xprefix sha256hex")
  #   --c:     C HvHleSig initializer entries for core/hle_signatures.h
"""
import argparse
import ctypes
import hashlib
import struct
import sys

RET = 0xD65F03C0
RETS = (0xD65F03C0, 0xD65F0BFF, 0xD65F0FFF)
MIN_BYTES = 32
MAX_BYTES = 4096
MAX_DATA_BYTES = 256
FLAG_DATA_PREFIX = 1
FLAG2_ANY = 2
FLAG2_PREFIX = 4

HOST_CANDIDATES = [
    ("memmove", ["_platform_memmove"], "/usr/lib/system/libsystem_platform.dylib"),
    ("bzero", ["__bzero", "_platform_bzero"], "/usr/lib/system/libsystem_platform.dylib"),
    ("memset", ["_platform_memset"], "/usr/lib/system/libsystem_platform.dylib"),
    ("memcmp", ["_platform_memcmp"], "/usr/lib/system/libsystem_platform.dylib"),
    ("strlen", ["_platform_strlen"], "/usr/lib/system/libsystem_platform.dylib"),
    ("strcmp", ["_platform_strcmp"], "/usr/lib/system/libsystem_platform.dylib"),
    ("strncmp", ["_platform_strncmp"], "/usr/lib/system/libsystem_platform.dylib"),
    ("strnlen", ["_platform_strnlen"], "/usr/lib/system/libsystem_platform.dylib"),
    ("memchr", ["_platform_memchr"], "/usr/lib/system/libsystem_platform.dylib"),
    ("memset_pattern4", ["_platform_memset_pattern4"], "/usr/lib/system/libsystem_platform.dylib"),
    ("memset_pattern8", ["_platform_memset_pattern8"], "/usr/lib/system/libsystem_platform.dylib"),
    ("memset_pattern16", ["_platform_memset_pattern16"], "/usr/lib/system/libsystem_platform.dylib"),
    ("strlcpy", ["strlcpy"], "/usr/lib/system/libsystem_c.dylib"),
    ("bcopy", ["bcopy"], "/usr/lib/system/libsystem_c.dylib"),
    ("crc32", ["crc32"], "/usr/lib/libz.1.dylib"),
    ("crc32_z", ["crc32_z"], "/usr/lib/libz.1.dylib"),
    ("adler32", ["adler32"], "/usr/lib/libz.1.dylib"),
    ("adler32_z", ["adler32_z"], "/usr/lib/libz.1.dylib"),
    ("uncompress", ["uncompress"], "/usr/lib/libz.1.dylib"),
    ("compress2", ["compress2"], "/usr/lib/libz.1.dylib"),
    ("compression_decode_buffer", ["compression_decode_buffer"], "/usr/lib/libcompression.dylib"),
    ("compression_encode_buffer", ["compression_encode_buffer"], "/usr/lib/libcompression.dylib"),
    ("sin", ["sin"], "/usr/lib/system/libsystem_m.dylib"),
    ("cos", ["cos"], "/usr/lib/system/libsystem_m.dylib"),
    ("tan", ["tan"], "/usr/lib/system/libsystem_m.dylib"),
    ("exp", ["exp"], "/usr/lib/system/libsystem_m.dylib"),
    ("log", ["log"], "/usr/lib/system/libsystem_m.dylib"),
    ("pow", ["pow"], "/usr/lib/system/libsystem_m.dylib"),
    ("atan2", ["atan2"], "/usr/lib/system/libsystem_m.dylib"),
    ("fmod", ["fmod"], "/usr/lib/system/libsystem_m.dylib"),
    ("sinf", ["sinf"], "/usr/lib/system/libsystem_m.dylib"),
    ("cosf", ["cosf"], "/usr/lib/system/libsystem_m.dylib"),
    ("expf", ["expf"], "/usr/lib/system/libsystem_m.dylib"),
    ("logf", ["logf"], "/usr/lib/system/libsystem_m.dylib"),
    ("powf", ["powf"], "/usr/lib/system/libsystem_m.dylib"),
]

# Exact 64-byte prefixes for the runtime entries the translator turns into native
# inline fast paths (no C helper). These are build-specific entry signatures; add
# another entry from another OS build when its runtime differs.
RUNTIME_PREFIX_CANDIDATES = [
    ("objc_msgsend", "objc_msgSend", "/usr/lib/libobjc.A.dylib"),
    ("objc_retain", "objc_retain", "/usr/lib/libobjc.A.dylib"),
    ("objc_release", "objc_release", "/usr/lib/libobjc.A.dylib"),
    ("swift_retain", "swift_retain", "/usr/lib/swift/libswiftCore.dylib"),
    ("swift_release", "swift_release", "/usr/lib/swift/libswiftCore.dylib"),
]

# Very short tail-call wrappers cannot use a masked branch field safely: on
# macOS 15 many unrelated "swap x0/x1; b ..." thunks share the same prefix.
# Keep bcopy's exact raw 16-byte signature so a different build simply does not
# match instead of being mistaken for bcopy.
EXACT_SPAN_IDS = {"bcopy"}


def signed(v: int, bits: int) -> int:
    v &= (1 << bits) - 1
    s = 1 << (bits - 1)
    return v - (1 << bits) if v & s else v


def fnv1a_raw(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data[: min(32, len(data))]:
        h = ((h ^ b) * 0x0100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def pc_relative_mask_ex(
    word: int, offset: int, length: int, flags: int = 0, back: int = 0, data_len: int = 0
) -> int:
    if flags & FLAG_DATA_PREFIX:
        if (word & 0x1F000000) == 0x10000000 and (word >> 31) == 0:  # ADR (not ADRP)
            imm = signed((((word >> 5) & 0x7FFFF) << 2) | ((word >> 29) & 3), 21)
            t = offset + imm
            if -back <= t < -back + data_len:
                return 0
        if (word & 0x3B000000) == 0x18000000:  # literal load
            t = offset + 4 * signed((word >> 5) & 0x7FFFF, 19)
            if -back <= t < -back + data_len:
                return 0

    def branch(field: int, bits: int) -> int:
        shift = (field & -field).bit_length() - 1
        target = offset + 4 * signed((word & field) >> shift, bits)
        return 0 if 0 <= target < length else field

    if (word & 0x7C000000) == 0x14000000:
        return branch(0x03FFFFFF, 26)
    if (word & 0xFF000000) == 0x54000000 or (word & 0x7E000000) == 0x34000000:
        return branch(0x00FFFFE0, 19)
    if (word & 0x7E000000) == 0x36000000:
        return branch(0x0007FFE0, 14)
    if (word & 0x1F000000) == 0x10000000:
        return 0x60FFFFE0
    if (word & 0x3B000000) == 0x18000000:
        return 0x00FFFFE0
    return 0


def check_word(word: int, off: int, length: int, flags: int = 0, back: int = 0, data_len: int = 0) -> str | None:
    if pc_relative_mask_ex(word, off, length, flags, back, data_len):
        return f"masked@{off:#x}"
    if (word & 0xFC000000) == 0x94000000:
        return f"call@{off:#x}"
    if (word & 0xFE000000) == 0xD6000000 and word != RET:
        return f"regbr@{off:#x}"
    if (word & 0xFF000000) == 0xD4000000:
        return f"exception@{off:#x}"
    if (word & 0xFFC00000) == 0xD5000000:
        ok = (
            word == 0xD503201F
            or (word & 0xFFFFFF3F) == 0xD503241F
            or (word & 0xFFFFFFE0) == 0xD50B7420
            or (word & 0xFFFFFFE0) == 0xD53B00E0
        )
        if not ok:
            return f"system@{off:#x}"
    if (word & 0xFE000000) == 0:
        return f"reserved@{off:#x}"
    if (
        (word & 0x3F000000) == 0x08000000
        or (word & 0x3B200C00) == 0x38200000
        or (word & 0x3F000000) == 0x19000000
        or (word & 0x3F200C00) == 0x1D000800
    ):
        return f"exclusive@{off:#x}"
    if (
        (word & 0xFFFF0000) == 0xDAC10000
        or (word & 0xFFE0FC00) == 0x9AC03000
        or (word & 0xFF200400) == 0xF8200400
    ):
        return f"pointer@{off:#x}"
    return None


def check_eligible(
    entry_data: bytes,
    exit_off: int,
    flags: int = 0,
    back: int = 0,
    data_len: int = 0,
    pre_code: bytes = b"",
) -> str | None:
    after = len(entry_data)
    if after < MIN_BYTES or after > MAX_BYTES or after % 4 != 0:
        return "length"
    if back % 4 != 0 or data_len % 4 != 0 or back > MAX_BYTES:
        return "back"
    if exit_off <= 0 or exit_off >= after or exit_off % 4 != 0:
        return "exit"
    if struct.unpack_from("<I", entry_data, exit_off)[0] != RET:
        return "exit-not-ret"
    if flags & FLAG_DATA_PREFIX:
        if back == 0 or data_len == 0 or data_len > back or data_len > MAX_DATA_BYTES:
            return "data-prefix-bounds"
        for off in range(0, after, 4):
            err = check_word(struct.unpack_from("<I", entry_data, off)[0], off, after, flags, back, data_len)
            if err:
                return err
        last = struct.unpack_from("<I", entry_data, after - 4)[0]
        if last != RET and (last & 0xFC000000) != 0x14000000:
            return "falls-through"
        return None
    if len(pre_code) != back or data_len != 0:
        return "shared-prefix-len"
    span = pre_code + entry_data
    total = len(span)
    if total > MAX_BYTES:
        return "total-length"
    for off in range(0, total, 4):
        err = check_word(struct.unpack_from("<I", span, off)[0], off, total, 0, 0, 0)
        if err:
            return err
    last = struct.unpack_from("<I", span, total - 4)[0]
    if last != RET and (last & 0xFC000000) != 0x14000000:
        return "falls-through"
    return None


def prefix_hash(entry_data: bytes, length: int, flags: int = 0, back: int = 0, data_len: int = 0) -> int:
    h = 0xCBF29CE484222325
    base_off = 0 if (flags & FLAG_DATA_PREFIX) else back
    for i in range(8):
        w = struct.unpack_from("<I", entry_data, i * 4)[0]
        mw = w & ~pc_relative_mask_ex(w, base_off + i * 4, length, flags, back, data_len)
        for b in struct.pack("<I", mw):
            h = ((h ^ b) * 0x0100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def masked_prefix_hash(raw: bytes, length: int) -> int:
    """FNV-1a of the first min(32, length) bytes of raw, PC-relative fields masked."""
    h = 0xCBF29CE484222325
    for i in range(min(8, length // 4)):
        w = struct.unpack_from("<I", raw, i * 4)[0]
        mw = w & ~pc_relative_mask_ex(w, i * 4, length, 0, 0, 0)
        for b in struct.pack("<I", mw):
            h = ((h ^ b) * 0x0100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def digest(
    entry_data: bytes,
    flags: int = 0,
    back: int = 0,
    data_len: int = 0,
    pre_data: bytes = b"",
    pre_code: bytes = b"",
) -> bytes:
    sha = hashlib.sha256()
    if flags & FLAG_DATA_PREFIX:
        sha.update(pre_data)
        code = entry_data
    else:
        code = pre_code + entry_data
    length = len(code)
    for off in range(0, length, 4):
        w = struct.unpack_from("<I", code, off)[0]
        f = pc_relative_mask_ex(w, off, length, flags, back, data_len)
        sha.update(struct.pack("<I", w & ~f))
        sha.update(bytes([1 if f else 0]))
    return sha.digest()


def find_exit(data: bytes) -> int | None:
    for off in range(4, len(data), 4):
        if struct.unpack_from("<I", data, off)[0] == RET:
            return off
    return None


ENUM_NAMES = {
    "memset_pattern4": "HV_HLE_MEMSET_PAT4",
    "memset_pattern8": "HV_HLE_MEMSET_PAT8",
    "memset_pattern16": "HV_HLE_MEMSET_PAT16",
    "strlcpy": "HV_HLE_STRLCPY",
    "compression_decode_buffer": "HV_HLE_COMP_DECODE",
    "compression_encode_buffer": "HV_HLE_COMP_ENCODE",
    "objc_msgsend": "HV_HLE_OBJC_MSGSEND",
}


def format_entry(
    rid: str, flags: int, flags2: int, length: int, exit_off: int, back: int, data_len: int,
    pref: int, dig: bytes, as_c: bool
) -> str:
    if not as_c:
        return f"{rid} {flags} {flags2} {length} {exit_off} {back} {data_len} {pref:#018x} {dig.hex()}"
    rows = []
    for i in range(0, 32, 8):
        rows.append("            " + ", ".join(f"0x{b:02x}" for b in dig[i : i + 8]) + ",")
    enum_name = ENUM_NAMES.get(rid, f"HV_HLE_{rid.upper()}")
    f2_name = {FLAG2_ANY: "HV_HLE_SIG_ANY", FLAG2_PREFIX: "HV_HLE_SIG_MASKED"}.get(flags2, str(flags2))
    f2_field = f"        .flags2 = {f2_name},\n" if flags2 else ""
    return (
        "    {\n"
        f"        .id = {enum_name},\n"
        f"        .flags = {flags},\n"
        f"{f2_field}"
        f"        .length = {length},\n"
        f"        .exit = {exit_off},\n"
        f"        .back = {back},\n"
        f"        .data_len = {data_len},\n"
        f"        .prefix = {pref:#018x}ull,\n"
        "        .digest = {\n"
        + "\n".join(rows)
        + "\n        },\n"
        "    },"
    )


def analyze_exact(addr: int, room: int) -> tuple[int, int, int] | None:
    """BFS over reachable instructions, returning (back, length, exit_off) for exact full-span hash."""
    cap = min(MAX_BYTES, room)
    buf = bytes((ctypes.c_ubyte * cap).from_address(addr))
    words = struct.unpack("<" + "I" * (cap // 4), buf)
    visited = set()
    todo = [0]
    max_code_end = 0
    max_data_ref = 0
    min_data_ref = 0
    first_exit = None
    while todo:
        off = todo.pop()
        if off < 0 or off >= cap or off in visited:
            continue
        visited.add(off)
        w = words[off // 4]
        if off + 4 > max_code_end:
            max_code_end = off + 4
        if w in RETS:
            if first_exit is None and off > 0:
                first_exit = off
            continue
        nxt = off + 4
        if (w & 0xFC000000) == 0x94000000:  # BL: external call, falls through
            todo.append(nxt)
        elif (w & 0x7C000000) == 0x14000000:  # B: if outside function, terminal tail call
            t = off + 4 * signed(w & 0x03FFFFFF, 26)
            if 0 <= t < cap:
                todo.append(t)
        elif (w & 0xFF000000) == 0x54000000:  # B.cond
            todo.append(off + 4 * signed((w >> 5) & 0x7FFFF, 19))
            todo.append(nxt)
        elif (w & 0x7E000000) == 0x34000000:  # CBZ/CBNZ
            todo.append(off + 4 * signed((w >> 5) & 0x7FFFF, 19))
            todo.append(nxt)
        elif (w & 0x7E000000) == 0x36000000:  # TBZ/TBNZ
            todo.append(off + 4 * signed((w >> 5) & 0x3FFF, 14))
            todo.append(nxt)
        elif (w & 0x9F000000) == 0x10000000:  # ADR
            imm = signed((((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3), 21)
            t = off + imm
            if t >= 0:
                max_data_ref = max(max_data_ref, t + 16)
            else:
                min_data_ref = min(min_data_ref, t)
            todo.append(nxt)
        elif (w & 0x9F000000) == 0x90000000:  # ADRP
            todo.append(nxt)
        elif (w & 0x3B000000) == 0x18000000:  # literal load
            imm = 4 * signed((w >> 5) & 0x7FFFF, 19)
            t = off + imm
            if t >= 0:
                max_data_ref = max(max_data_ref, t + 16)
            else:
                min_data_ref = min(min_data_ref, t)
            todo.append(nxt)
        elif (w & 0xFE000000) == 0xD6000000:  # reg branch / ret
            if (w & 0xFFFFFC1F) in (0xD61F0000, 0xD63F0000, 0xD65F0000):
                continue
            todo.append(nxt)
        elif (w & 0xFF000000) == 0xD4000000:  # exception
            continue
        else:
            todo.append(nxt)
    back = (-min_data_ref + 3) & ~3 if min_data_ref < 0 else 0
    length = max(max_code_end, max_data_ref)
    length = (length + 3) & ~3
    span = back + length
    if length < 16 or length > MAX_BYTES or span > MAX_BYTES or back > MAX_BYTES:
        return None
    if first_exit is None:
        # Allow leaf stubs like bcopy ending in a tail B: use offset of tail B.
        first_exit = max_code_end - 4
    return back, length, first_exit


def try_host_exact(lib: ctypes.CDLL, rid: str, sym: str) -> tuple | None:
    addr = ctypes.cast(getattr(lib, sym), ctypes.c_void_p).value
    room = 0x4000 - (addr & 0x3FFF)
    res = analyze_exact(addr, room)
    if res is None:
        return None
    back, length, exit_off = res
    span = back + length
    if addr - back < (addr & ~0xFFF):
        # Don't cross page boundary before entry.
        return None
    raw = bytes((ctypes.c_ubyte * span).from_address(addr - back))
    pref = fnv1a_raw(raw)
    dig = hashlib.sha256(raw).digest()
    return 0, FLAG2_ANY, length, exit_off, back, 0, pref, dig


def try_host_masked(lib: ctypes.CDLL, rid: str, sym: str) -> tuple | None:
    """Whole-function span with PC-relative fields masked (build tolerant)."""
    addr = ctypes.cast(getattr(lib, sym), ctypes.c_void_p).value
    room = 0x4000 - (addr & 0x3FFF)
    res = analyze_exact(addr, room)
    if res is None:
        return None
    back, length, exit_off = res
    span = back + length
    if back > 0 and addr - back < (addr & ~0xFFF):
        return None
    raw = bytes((ctypes.c_ubyte * span).from_address(addr - back))
    pref = masked_prefix_hash(raw, span)
    dig = digest(raw)
    return 0, FLAG2_PREFIX, length, exit_off, back, 0, pref, dig


def try_host_symbol(lib: ctypes.CDLL, rid: str, sym: str, exact_only: bool = False):
    addr = ctypes.cast(getattr(lib, sym), ctypes.c_void_p).value
    if not exact_only:
        buf = bytes((ctypes.c_ubyte * MAX_BYTES).from_address(addr))
        end = MAX_BYTES
        for off in range(MIN_BYTES, MAX_BYTES, 4):
            if struct.unpack_from("<I", buf, off)[0] == 0:
                end = off
                break
        # 1. Strict self-contained leaf
        for tlen in range(end, MIN_BYTES - 1, -4):
            exit_off = find_exit(buf[:tlen])
            if exit_off is not None and check_eligible(buf[:tlen], exit_off) is None:
                fn = buf[:tlen]
                return 0, 0, tlen, exit_off, 0, 0, prefix_hash(fn, tlen), digest(fn)
        # 2. Shared enclosing code prefix (e.g. memset sharing bzero's body)
        if rid == "memset":
            bz = ctypes.cast(lib.__bzero, ctypes.c_void_p).value
            if 0 < addr - bz <= 1024 and (addr - bz) % 4 == 0:
                back = addr - bz
                pre = bytes((ctypes.c_ubyte * back).from_address(bz))
                for tlen in range(end, MIN_BYTES - 1, -4):
                    exit_off = find_exit(buf[:tlen])
                    if exit_off is not None and check_eligible(buf[:tlen], exit_off, 0, back, 0, pre) is None:
                        total = back + tlen
                        return 0, 0, total, exit_off, back, 0, prefix_hash(buf[:tlen], total, 0, back, 0), digest(buf[:tlen], 0, back, 0, b"", pre)
        # 3. Single constant data window referenced by ADR/LDRlit before entry (memcmp / strlen / ...)
        for tlen in range(end, MIN_BYTES - 1, -4):
            last = struct.unpack_from("<I", buf, tlen - 4)[0]
            if last != RET and (last & 0xFC000000) != 0x14000000:
                continue
            exit_off = find_exit(buf[:tlen])
            if exit_off is None:
                continue
            targets = []
            ok_shape = True
            for off in range(0, tlen, 4):
                w = struct.unpack_from("<I", buf, off)[0]
                if (w & 0x1F000000) == 0x10000000 and (w >> 31) == 0:
                    imm = signed((((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3), 21)
                    t = off + imm
                    if t < 0:
                        targets.append(t)
                        continue
                if (w & 0x3B000000) == 0x18000000:
                    t = off + 4 * signed((w >> 5) & 0x7FFFF, 19)
                    if t < 0:
                        targets.append(t)
                        continue
                if check_word(w, off, tlen, 0, 0, 0) is not None:
                    ok_shape = False
                    break
            if ok_shape and targets:
                lo = min(targets)
                hi = max(targets)
                back = -lo
                span_len = 16 if hi == lo else (hi - lo + 16)
                if span_len == 16 and rid in ("strlen", "strnlen", "memchr"):
                    span_len = 32
                if back <= 4096 and span_len <= back and span_len <= MAX_DATA_BYTES and back % 4 == 0 and span_len % 4 == 0:
                    pre_data = bytes((ctypes.c_ubyte * span_len).from_address(addr - back))
                    if check_eligible(buf[:tlen], exit_off, FLAG_DATA_PREFIX, back, span_len) is None:
                        pref = prefix_hash(buf[:tlen], tlen, FLAG_DATA_PREFIX, back, span_len)
                        dig = digest(buf[:tlen], FLAG_DATA_PREFIX, back, span_len, pre_data)
                        return FLAG_DATA_PREFIX, 0, tlen, exit_off, back, span_len, pref, dig
    # 4. Whole-function span with PC-relative fields masked (non-leaf / FP /
    #    literal pools; tolerates relocation/layout changes between OS builds)
    return try_host_exact(lib, rid, sym) if rid in EXACT_SPAN_IDS else try_host_masked(lib, rid, sym)


def scan_host(as_c: bool) -> list[str]:
    libs = {}
    out = []
    seen = set()
    for rid, names, libpath in HOST_CANDIDATES:
        if libpath not in libs:
            libs[libpath] = ctypes.CDLL(libpath)
        lib = libs[libpath]
        for sym in names:
            try:
                getattr(lib, sym)
            except AttributeError:
                continue
            res = try_host_symbol(lib, rid, sym)
            if res:
                flags, flags2, length, exit_off, back, data_len, pref, dig = res
                key = (rid, flags, flags2, length, exit_off, back, data_len, pref, dig)
                if key not in seen:
                    seen.add(key)
                    out.append(format_entry(rid, flags, flags2, length, exit_off, back, data_len, pref, dig, as_c))
                print(f"# OK {sym} -> {rid} flags={flags} flags2={flags2} len={length} exit={exit_off} back={back} data_len={data_len}", file=sys.stderr)
            else:
                print(f"# SKIP {sym} ({rid})", file=sys.stderr)
    for rid, sym, libpath in RUNTIME_PREFIX_CANDIDATES:
        if libpath not in libs:
            libs[libpath] = ctypes.CDLL(libpath)
        lib = libs[libpath]
        try:
            addr = ctypes.cast(getattr(lib, sym), ctypes.c_void_p).value
        except AttributeError:
            print(f"# SKIP {sym} ({rid})", file=sys.stderr)
            continue
        raw = bytes((ctypes.c_ubyte * 64).from_address(addr))
        pref = masked_prefix_hash(raw, 64)
        dig = digest(raw)
        key = (rid, 0, FLAG2_PREFIX, 64, 0, 0, 0, pref, dig)
        if key not in seen:
            seen.add(key)
            out.append(format_entry(rid, 0, FLAG2_PREFIX, 64, 0, 0, 0, pref, dig, as_c))
        print(f"# OK {sym} -> {rid} masked-prefix=64", file=sys.stderr)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", action="store_true", help="Scan host system libraries")
    ap.add_argument("--raw", nargs=2, metavar=("ID", "FILE"), help="Hash a standalone binary")
    ap.add_argument("--back", type=int, default=0, help="Prefix bytes before entry")
    ap.add_argument("--data-len", type=int, default=0, help="Constant data bytes at entry-back (enables DATA_PREFIX)")
    ap.add_argument("--exit", type=int, default=0, help="Explicit exit offset relative to entry")
    ap.add_argument("--exact", action="store_true", help="Exact raw full-span hash (flags2=HV_HLE_SIG_ANY)")
    ap.add_argument("--masked", action="store_true", help="Whole-span hash with PC-relative fields masked")
    ap.add_argument("--c", action="store_true", help="Emit C HvHleSig initializers")
    args = ap.parse_args()

    if args.host:
        for line in scan_host(args.c):
            print(line)
        return 0
    if args.raw:
        rid, path = args.raw
        if rid not in {r for r, _, _ in HOST_CANDIDATES} and rid not in {r for r, _, _ in RUNTIME_PREFIX_CANDIDATES}:
            print(f"error: unknown id {rid!r}", file=sys.stderr)
            return 2
        with open(path, "rb") as f:
            data = f.read()
        if args.masked:
            back = args.back
            after = len(data) - back
            if back < 0 or back % 4 != 0 or after < 16 or len(data) > MAX_BYTES:
                print("error: raw masked file has invalid back/span", file=sys.stderr)
                return 1
            entry_data = data[back:]
            exit_off = args.exit or find_exit(entry_data) or 0
            if exit_off and (exit_off >= after or exit_off % 4 != 0):
                print("error: invalid exit offset", file=sys.stderr)
                return 1
            pref = masked_prefix_hash(data, len(data))
            dig = digest(data)
            print(format_entry(rid, 0, FLAG2_PREFIX, after, exit_off, back, 0, pref, dig, args.c))
            return 0
        if args.exact:
            back = args.back
            span = len(data)
            if back > len(data) or span - back < 16:
                print("error: raw exact file too short", file=sys.stderr)
                return 1
            entry_data = data[back:]
            exit_off = args.exit or 0
            pref = fnv1a_raw(data)
            dig = hashlib.sha256(data).digest()
            print(format_entry(rid, 0, FLAG2_ANY, len(entry_data), exit_off, back, 0, pref, dig, args.c))
            return 0
        flags = FLAG_DATA_PREFIX if args.data_len else 0
        if flags:
            if args.back <= 0 or args.data_len <= 0 or len(data) < args.back + MIN_BYTES:
                print("error: raw DATA_PREFIX file must hold [entry-back, entry+code)", file=sys.stderr)
                return 1
            pre_data = data[: args.data_len]
            entry_data = data[args.back :]
            pre_code = b""
            out_len = len(entry_data)
        else:
            pre_data = b""
            pre_code = data[: args.back]
            entry_data = data[args.back :]
            out_len = len(data)
        exit_off = args.exit or find_exit(entry_data) or 0
        reason = check_eligible(entry_data, exit_off, flags, args.back, args.data_len, pre_code)
        if reason is not None:
            print(f"error: ineligible: {reason}", file=sys.stderr)
            return 1
        pref = prefix_hash(entry_data, out_len, flags, args.back, args.data_len)
        dig = digest(entry_data, flags, args.back, args.data_len, pre_data, pre_code)
        print(format_entry(rid, flags, 0, out_len, exit_off, args.back, args.data_len, pref, dig, args.c))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
