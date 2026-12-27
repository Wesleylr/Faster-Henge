# Native Metal sampling of decoded video

`HV_VTDEC_METAL=1` opts into the native texture path. On iPad, add the line to
`Documents/henge-env.txt` and start the Mac again. `0` selects the standard
path. Both settings leave `HV_VTDEC=1` hardware decoding enabled.

On the native path, an IOSurface-backed decoder output in the guest's pixel
format is read directly into guest memory, bypassing the packed staging buffer.
During read-only shader sampling, Metal can bind views of the original decoder
planes in place of the ordinary uploaded texture. The guest always receives its
pixels before it receives the frame completion. Guest CPU readback and snapshots
therefore use the same bytes as before.

An import requires a whole frame with matching plane formats, dimensions and
visible bytes. The renderer checks for guest changes before direct bindings.
Tiles, format conversion, render targets, blits, advertised readback, exported
texture IDs and unsupported texture views use the ordinary path. Resources
already submitted to Metal keep their decoder buffers through GPU completion.
The worker keeps at most six candidates and 48 MiB in its cache. The total
retained decoder allocation, including pending work and GPU users, is capped
at 96 MiB. Cache eviction leaves guest pixels available for the ordinary upload.

For iPad A/B, play the same local H.264 or HEVC file with `HV_VTDEC_METAL=0`
and then `1`. Keep the guest session settings and display mode fixed. Check
output for color, crop, seek, and resume, and compare dropped frames,
CPU time and footprint after playback has settled. The `vtdec Metal` log
reports cumulative candidates, imports, frame bindings, fallbacks, import and
validation time, and currently retained bytes. Frame bindings count a decoded
buffer once per GPU submission, so this counter can exceed the number of imports.

Host tests without a macOS guest:

```sh
make build/test_pvg_video build/test_vtdec
build/test_pvg_video
HV_VTDEC_METAL=1 build/test_vtdec
```
