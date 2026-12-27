#!/usr/bin/env python3
"""Generate masked-hash HLE signatures for Henge (no Apple bytes emitted).

Usage:
  # Scan local macOS host's libsystem_platform.dylib (supports shared tails & data prefixes):
  python3 tools/gen_hle_signatures.py --host

  # Hash a standalone raw function binary (must be whole words, 32..4096 bytes):
  python3 tools/gen_hle_signatures.py --raw memmove /path/to/memmove.bin

  # Optional shared-code prefix (--back N) or constant data prefix (--back N --data-len M):
  python3 tools/gen_hle_signatures.py --raw memset /path/to/enclosing.bin --back 96 --exit 104
  python3 tools/gen_hle_signatures.py --raw memcmp /path/to/with_pre.bin --back 16 --data-len 16 --exit 100

  # Output format:
  #   default: HV_HLE_SIGS text file ("id flags length exit back data_len 0xprefix sha256hex")
  #   --c:     C HvHleSig initializer entries for core/hle_signatures.h
"""
import argparse
import ctypes
import hashlib
import struct
import sys

RET = 0xD65F03C0
MIN_BYTES = 32
MAX_BYTES = 4096
MAX_DATA_BYTES = 256
FLAG_DATA_PREFIX = 1

HOST_CANDIDATES = [
    ("memmove", ["_platform_memmove"]),
    ("bzero", ["__bzero", "_platform_bzero"]),
    ("memset", ["_platform_memset"]),
    ("memcmp", ["_platform_memcmp"]),
    ("strlen", ["_platform_strlen"]),
    ("strcmp", ["_platform_strcmp"]),
    ("strncmp", ["_platform_strncmp"]),
    ("strnlen", ["_platform_strnlen"]),
    ("memchr", ["_platform_memchr"]),
]


def signed(v: int, bits: int) -> int:
    v &= (1 << bits) - 1
    s = 1 << (bits - 1)
    return v - (1 << bits) if v & s else v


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


def check_word(word: int, off: int, length: int, flags: int, back: int, data_len: int) -> str | None:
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


def format_entry(
    rid: str, flags: int, length: int, exit_off: int, back: int, data_len: int, pref: int, dig: bytes, as_c: bool
) -> str:
    if not as_c:
        return f"{rid} {flags} {length} {exit_off} {back} {data_len} {pref:#018x} {dig.hex()}"
    rows = []
    for i in range(0, 32, 8):
        rows.append("            " + ", ".join(f"0x{b:02x}" for b in dig[i : i + 8]) + ",")
    enum_name = f"HV_HLE_{rid.upper()}"
    return (
        "    {\n"
        f"        .id = {enum_name},\n"
        f"        .flags = {flags},\n"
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


def try_host_symbol(lib: ctypes.CDLL, rid: str, sym: str):
    addr = ctypes.cast(getattr(lib, sym), ctypes.c_void_p).value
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
            return 0, tlen, exit_off, 0, 0, prefix_hash(fn, tlen), digest(fn)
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
                    return 0, total, exit_off, back, 0, prefix_hash(buf[:tlen], total, 0, back, 0), digest(buf[:tlen], 0, back, 0, b"", pre)
    # 3. Single constant data window referenced by ADR/LDRlit before entry (memcmp / strlen)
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
                span_len = 32  # lane-index/lookup table at [entry - back, entry - back + 32)
            if back <= 4096 and span_len <= back and span_len <= MAX_DATA_BYTES and back % 4 == 0 and span_len % 4 == 0:
                pre_data = bytes((ctypes.c_ubyte * span_len).from_address(addr - back))
                if check_eligible(buf[:tlen], exit_off, FLAG_DATA_PREFIX, back, span_len) is None:
                    pref = prefix_hash(buf[:tlen], tlen, FLAG_DATA_PREFIX, back, span_len)
                    dig = digest(buf[:tlen], FLAG_DATA_PREFIX, back, span_len, pre_data)
                    return FLAG_DATA_PREFIX, tlen, exit_off, back, span_len, pref, dig
    return None


def scan_host(as_c: bool) -> list[str]:
    lib = ctypes.CDLL("/usr/lib/system/libsystem_platform.dylib")
    out = []
    seen = set()
    for rid, names in HOST_CANDIDATES:
        for sym in names:
            try:
                getattr(lib, sym)
            except AttributeError:
                continue
            res = try_host_symbol(lib, rid, sym)
            if res:
                flags, length, exit_off, back, data_len, pref, dig = res
                key = (rid, flags, length, exit_off, back, data_len, pref, dig)
                if key not in seen:
                    seen.add(key)
                    out.append(format_entry(rid, flags, length, exit_off, back, data_len, pref, dig, as_c))
                print(f"# OK {sym} -> {rid} flags={flags} len={length} exit={exit_off} back={back} data_len={data_len}", file=sys.stderr)
            else:
                print(f"# SKIP {sym} ({rid})", file=sys.stderr)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", action="store_true", help="Scan host libsystem_platform.dylib")
    ap.add_argument("--raw", nargs=2, metavar=("ID", "FILE"), help="Hash a standalone binary")
    ap.add_argument("--back", type=int, default=0, help="Prefix bytes before entry")
    ap.add_argument("--data-len", type=int, default=0, help="Constant data bytes at entry-back (enables DATA_PREFIX)")
    ap.add_argument("--exit", type=int, default=0, help="Explicit RET offset relative to entry")
    ap.add_argument("--c", action="store_true", help="Emit C HvHleSig initializers")
    args = ap.parse_args()

    if args.host:
        for line in scan_host(args.c):
            print(line)
        return 0
    if args.raw:
        rid, path = args.raw
        if rid not in {r for r, _ in HOST_CANDIDATES}:
            print(f"error: unknown id {rid!r}", file=sys.stderr)
            return 2
        with open(path, "rb") as f:
            data = f.read()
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
        print(format_entry(rid, flags, out_len, exit_off, args.back, args.data_len, pref, dig, args.c))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
