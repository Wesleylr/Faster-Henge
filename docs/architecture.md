# How Henge works

A virtual Mac without a hypervisor: arm64 guest code runs through an arm64-to-arm64
JIT instead of hardware virtualization, so the same engine can run on iOS, where
apps have no hypervisor access. The engine is built and tested on the Mac
(`build/hengevm`) and linked into the iPhone app (`make ios-lib`).

The guest's terminal power requests and iOS session cleanup are described in
[Guest shutdown](guest-shutdown.md).

## Layout

- `core/`: guest CPU state, the block translator, the software MMU, and exceptions.
- `devices/`: the virtual Mac's devices (interrupt controller, timers, UART, RTC,
  config region, AES, PCIe with virtio block, network, input, sound and USB, and
  the virtual GPU).
- `host/`: what runs around the engine (memory, JIT region, disk files, the
  install and USB shims, and the Mac's command-line tool).
- `ios/`: the iPhone app. See [ios/README.md](../ios/README.md).
- `tests/`: instruction-level and block-level tests that run on the Mac.
- `third_party/`: the restore stack, from upstream sources. See
  [licensing.md](licensing.md).

## How the translator works

The guest and host are both arm64, so most guest instructions are copied into a
translated block unchanged. Only these are rewritten:

- loads and stores, which go through the guest MMU (an inline TLB, with a slow
  path for misses and device accesses);
- PC-relative instructions and branches, which get the guest PC filled in;
  same-page branches chain directly to the target block, including conditional
  ones, and cross-page branches check that the page still maps the same code.
  Indirect branches go through a small cache and fall back to the dispatcher,
  and returns go through a per-CPU return table;
- system register access, exceptions, and barriers that touch guest state, which
  call helpers;
- pointer-authentication instructions, which become a strip or a no-op, since the
  host's keys cannot be the guest's;
- any instruction that uses a register the translator reserves for itself; those
  registers are kept in the guest context instead. Guest x6, x7, x15, x18 and
  x28 are kept in the CPU context, so the host's x6, x7 and x15 are free scratch.

Each block has a hot part and a cold part, so the paths rarely taken don't sit
between the ones that are.

For a few exact, very hot runtime entries (`objc_msgSend`, `objc_retain` /
`objc_release`, `swift_retain` / `swift_release`) the translator emits a native
inline prefix instead of calling a C helper. `objc_msgSend` specializes the
first probe of the guest class's own method cache (so the ObjC runtime's cache
flushes and swizzling rules still apply); the reference-count paths inline a
CAS only for non-tagged, non-side-table, default-RR objects and bail before a
decrement could reach zero. Any unsupported pointer, cache miss or failed CAS
falls through to the ordinary translation of the function. `HV_HLE_RT=0`
disables these prefixes, and `HV_HLE_RT_STATS=1` makes generated code count
inline hits/bails per CPU for the stats line (the installed counts are always
shown when the stats line is printed).

The first five signature-matched EL0 memory/string routines (`memmove`,
`bzero`, `memset`, `memcmp`, `strlen`) also get bounded native fast paths:
up to 256 bytes for copy/fill/compare and a 256-byte scan window for `strlen`,
all in one 16 KB page with a valid EL0 L1 TLB entry. Overlap-safe copy,
repeat-fill, 16-byte-pair compare and word-at-a-time NUL scans finish directly
and return through the translated return table. Larger lengths, page crossings
or the last 15 bytes of a page, TLB misses, read-only/unmapped buffers and
big-endian EL0 leave for the existing C HLE helper; if that also refuses, the
ordinary first instruction runs as before. `HV_HLE_RT_MEM=0` disables only
these mem/string prefixes (they still require `HV_HLE_RT=1`). Their inline
successes update the same per-routine HLE counters used by `HV_STATS`.

Guest and host both use 16 KB pages, so guest RAM maps onto host pages directly.

## Device model

The machine follows the memory map and devices of QEMU's open-source `vmapple`
machine (hw/vmapple in QEMU, GPL-2.0-or-later). That code is the reference for
device behaviour, and `devices/aes.c` takes its command and register layout from
it. Nothing here comes from Virtualization.framework.

## Graphics

macOS draws through Apple's paravirtual GPU. iOS has no ParavirtualizedGraphics
framework, so `devices/pvg_lite.c` takes the guest's command streams and
`devices/pvg_metal.m` replays them with Metal.
See [native Metal video sampling](video-metal.md) for the optional decoder path.

The Metal replay keeps the guest GPU worker separate from the screen: swap and
cursor control run on a display queue, the presenter has its own
`MTLCommandQueue`, and pipeline compilation has a serial compile queue (which
also owns the binary archive). Guest commits signal an `MTLSharedEvent` with
their submit sequence and the presenter waits on the swap's sequence, so a
frame is still sampled after the drawing submitted before it. Stamps come back
through one commit-ordered list so an async compile cannot be jumped over by a
later completion. `HV_PVG_MAX_INFLIGHT` (default 6, 0 disables) bounds the
guest command buffers in flight. `HV_STALL_MS` logs slow execs as a whole;
the per-resource/per-command breakdown is on by default when `HV_STALL_MS` is
set (`HV_PVG_DETAIL=0` turns it off). The presenter normally waits for the
swap's shared-event value on the CPU rather than parking an event-wait command
buffer on the GPU queue (`HV_PVG_PRESENT_CPUWAIT=0` restores the GPU wait).
The guest command queue allows 256 outstanding command buffers so the commit
FIFO plus in-flight limit cannot block the worker in `commandBuffer`. A swap's
shared-event signal is sent from the completion handler of the last guest
command buffer committed before it, not from an extra empty command buffer on
the GPU queue.

Private guest textures are recycled: a freed `MTLTexture` whose descriptor
matches a new texture request is reused (bounded by bytes and entries), since
first use of a freshly allocated one made the command buffer wait 20-840 ms in
Metal's scheduler on an iPad while a separate probe queue ran in under a
millisecond. Textures with live views are not recycled. The periodic statistics
line reports commit-to-scheduled latency for all command buffers, for those that
created objects, those that created none, and those that allocated a new
texture, along with pool hits. `HV_PVG_VBLANK` is off by default: event 8 is
the macOS 27 display driver's disconnect, not a refresh.

The remaining long commit-to-scheduled waits follow long swap gaps (the first
frames after the guest has been idle for seconds), and happen with pooled
textures as well as new ones; a separate probe queue keeps starting in under a
millisecond throughout. The guest and presenter queues therefore ask the
private `MTLCommandQueueSPI` for the highest GPU priority (0) and a dedicated
high-QoS completion queue, while the watchdog and keep-warm queues ask for the
lowest (2). `HV_PVG_QUEUE_PRIO=0` and `HV_PVG_COMPLETION_Q=0` disable those
two experiments. (A foreground-application task-category request was tried and
is refused by iOS with KERN_INVALID_ARGUMENT, so it is gone.) The process asks
for maximized concurrent pipeline compilation (`HV_PVG_MAXCOMP=0` disables), and
offers `HV_PVG_LAYER_LOWLATENCY=1` for the private layer knob and
`HV_PVG_DRAWABLES=2..6` for the layer's drawable count (default 3). Slow command
buffers now report `swapago=` at commit time so the idle-wake correlation can
be read from each line.

## The trackpad

The device's screen is the Mac's trackpad. It is presented to the guest as a
Magic Trackpad 2 on the xHCI USB bus (`devices/xhci.c`): Apple's vendor-defined
multitouch format, report ID 2 with a 12-byte prefix and nine bytes a finger,
in the pad's 8134 x 5206 sensor units. Because the guest's own multitouch
engine sees a real Apple pad, it does the pointing, the scrolling and the
gestures itself — the app sends only finger positions. Clicking is the volume
buttons' job on iPhone (`VolumeClicks.swift`): up left, down right, hold to drag.
The format follows the Linux kernel's
`hid-magicmouse` MT2 support and VoodooInput's Magic Trackpad II emulation.

## The boot ROM

The first code a virtual Mac runs is Apple's AVPBooter, which starts macOS or, for an
install, waits in DFU mode. It lives in macOS's system image, and since macOS 15 those are
encrypted, but the one in Apple's macOS 14.6.1 restore image is not, and its ROM runs later
versions. `ios/Henge/BootROM.swift` fetches it from Apple: the file is part of one
compressed block of that image, so one request of under a megabyte gets all of it. It then
checks the result against a SHA-256 hash. Nothing is decrypted.

## The guest's identity

`devices/cfg.c` holds the strings the boot ROM passes to the guest: the serial, a
model number and the SoC name — "About This Mac" reads the SoC name as its chip,
through `/product/product-soc-name` in the device tree (XNU's brand string). Two
more strings are hardcoded in the firmware's device tree: `/product/product-name`
("Apple Virtual Machine 1", the About title and System Information's Model Name)
and the root `model` (`VirtualMac2,1`, `hw.model`). When a Mac reports its host
(the app's *About This Mac* setting, or `--soc-name`/`--product-name`/`--model-id`),
`host/dt_fixup.c` rewrites those two in guest RAM while iBoot runs: iBoot verifies
the tree once at load and then fixes it up in place itself (serial, MACs, memory —
the firmware's placeholders are sized for that), so the kernel takes the edited
tree as it takes iBoot's own fixups. Nothing on disk changes. The tree is found by
the address `boot_args` names (`DeviceTreeP`, a virtual address: physical is
vaddr − virtBase + physBase) and by the product-name string itself, re-patched every
tick until the guest's GPU has drawn — by then the kernel has the tree in its registry.
The tree is Apple's ADT — no FDT magic: nodes of property and child counts, properties
of a 32-byte name, a size and a value (m1n1's adt.py documents it). The fixup rewrites
`product-name` and `model` by property name, leaving `compatible` (driver matching)
alone. The model identifier is opt-in: the app snaps it to the newest iPhone the guest
macOS recognises, same variant, so the About artwork follows (`DeviceIdentity.swift`);
macOS keys some hardware decisions off `hw.model`.

## Sharing

`host/share.c` is a small WebDAV server, because macOS has a WebDAV client built in. The
guest reaches it at 10.0.2.4, which the user-mode network hands to a Unix socket in the
app's storage: no TCP port is open, so other apps on the device can't reach it. Under
`/.henge/` it also has the clipboard and what it takes to install `tools/henge-agent.m`, a
small helper that runs inside macOS as a LaunchAgent, mounts the folder at `~/Henge` and
follows the clipboard. The app types the set up command but never presses Return: it can't
see what has the keyboard on the Mac.

## Installing macOS (no Mac needed)

`hengevm --install IPSW` (and the iOS app's Install macOS) install macOS on a
blank machine the way Virtualization.framework's installer does: the boot ROM
starts in DFU mode (cfg `run_installer`) and shows up as a USB device, and a
standard restore runs over that link. Apple's signing server personalizes the
boot chain for the machine's ECID, as for any Mac; nothing is decrypted or
patched on the host (encrypted images go to the guest as they are, and the
restore OS asks for its keys itself; the host only fetches the URL it names).

- The USB port: Apple's virtio USB device controller, PCI 0x106b:0x1a01 for the
  kernel (`AppleVirtIOUSBDeviceController`), and channel 0x100000 of the boot
  ROM's bdif MMIO transport for AVPBooter and iBoot (devices/virtio_usb.c,
  devices/bdif.c). Requests (host to guest) carry {u32 len, u8 endpoint, u8 type}
  and the data; responses {u8 type, u8 endpoint} and the data.
- The host side: libirecovery, usbmuxd and idevicerestore (third_party, upstream
  sources; the boot-ROM exploit is left out) linked against host/libusb_shim.c,
  a libusb whose one device is that port. usbmuxd sends 16 KB transfers (each
  request is one read on the device side), and ASR sends wait for a slow disk.
- iOS: tools/build_ios_restore.sh builds the same stack (with libplist,
  libimobiledevice, libtatsu, libzip, mbedtls for compiling only) and
  host/curl_shim.m puts libcurl's easy API on NSURLSession.

## System Integrity Protection (HV_SIP)

The guest kernel's SIP state is the u32 `csr_config` that every `csr_check` reads. The
NVRAM variable `csr-active-config` is not honoured by the VMAPPLE firmware (a host edit
of the auxiliary storage is visible to `nvram` inside the guest, and survives the
guest's own NVRAM save, but does not change SIP), and `recovery-boot-mode` does not
work either. With `HV_SIP=0xNN` (off by default; e.g. `0x6f` for Off, `0x2` for
filesystem protections only) the engine instead finds `csr_config` the way the kernel
does: `host/csr.c` matches the stable shape of `csr_check` in a copy of the kernel text
read through CPU 0's page tables, takes the `adrp`/`ldr` pair's target as the variable's
address, and `host/vm.c` rewrites the physical word on every poll so a later
`csr_bootstrap` cannot put it back. Nothing on disk changes. `csrutil status`'s wording
may still read "enabled"; the gate itself (`launchctl`, `csr_check` callers) is what
changes.
