# Hardware bring-up

libeinstar has been tested with one Einstar (firmware
`EinScan10_01_SC130_FX3_V2.14_FPGA_V3.7_EN`) on macOS. To bring up another
scanner, firmware or OS, this is the order to try it in, what each step
proves, and what to report back.

## Before you start

- Quit EXStar. Its `SnSyncService` holds the USB device.
- Build with tools and RTAB-Map support (see the README). On macOS, libusb
  works without a driver; on Linux, add a udev rule for VID `3267` or run as root.

## Quick path

```sh
scripts/einstar-bringup.sh build
```

The script runs the steps below and bundles the logs, flash dump, frames and an
RTAB-Map replay into `einstar-bringup-<date>.tar.gz`.

## Steps and what they prove

| # | Command | Changes device state? | Proves |
|---|---|---|---|
| 1 | `einstar-probe` | no | VID `0x3267`, the PID and the product string (`EINSCAN10…`) |
| 2 | `einstar-probe --info` | no | handshake, command framing, serial, firmware, getter offsets |
| 2b | `einstar-probe --info --mask` | no | only if step 2 gets bad replies: the XOR mask is required |
| 3 | `einstar-probe --dump-flash f.bin` | no | bulk page reads and the on-device calibration decoder ("calibration decoded: … IR baseline ~160 mm") |
| 4 | `einstar-probe --scan --frames 30 --out dir` | trigger on/off (volatile) | trigger sequence, stream framing, camera ids |
| 5 | `einstar-rtabmap --calib f.bin --replay dir` | no | depth, registration and odometry on real frames |
| 6 | `einstar-rtabmap` | trigger on/off | live scanning, with calibration read from the scanner |
| 7 | `EINSTAR_RECORD_DIR=dir rtabmap` (GUI, source SHINING 3D Einstar) | trigger on/off | live scanning in the RTAB-Map app; with the variable set, every frame set it processes is also saved in the step 4 format (replay it with step 5) plus `record.tsv` with the IR exposure and depth coverage per frame |

Expected values for step 2: serial in the format EXStar logs
(16 hex digits), firmware `EinScan10_01_SC130_FX3_V2.14_FPGA_V3.7_EN` or
newer, sensor count 3.

## What to look at in the frames

- `frame_<id>_cam0/1.pgm` should show the IR speckle pattern, and `cam2` a
  Bayer-patterned colour view. If not, the camera field mapping
  (`FrameInfo::camera_index`) is wrong.
- If cam0 and cam1 seem swapped (depth is mostly empty in step 5), the
  stream-to-calibration mapping (`calibration_index_for_stream`) is reversed.
- Mostly empty depth can also mean the depth range is off: the default
  working range is 200–800 mm.

## Scanning in the RTAB-Map app

Start the app with settings that suited a mounted box on a turntable at
~30 cm (the distance EXStar's own frames used); RTAB-Map's defaults left
large gaps:

```
rtabmap --Odom/Strategy 1 --Vis/CorType 1 --Vis/MaxDepth 0.8 \
        --RGBD/LinearUpdate 0.01 --RGBD/AngularUpdate 0.05 \
        --Odom/ResetCountdown 1 --Rtabmap/DetectionRate 0
```

- `Odom/Strategy 1`, `Vis/CorType 1`: frame-to-frame odometry with optical
  flow tracked far better than the default frame-to-map with descriptors.
- `Odom/ResetCountdown 1`: after a lost frame, continue from the last pose
  instead of waiting to see the last tracked view again (each reset can
  leave a small jump in the map).
- `Rtabmap/DetectionRate 0`: add map nodes as fast as odometry delivers. At
  the default 1 Hz a turntable scan kept 35 of 376 frames and the cloud was
  separate patches; at 0 it kept 450 nodes and the surface was continuous.
- Visual + ICP registration (`Reg/Strategy 2`) split a turntable scan into
  misaligned halves; leave it off.

Then choose Detection > Select source > RGB-D camera > SHINING 3D Einstar,
File > New database (Start stays disabled until a database is open), and
Start. Quit with Cmd+Q so the app saves its settings. A stable mount and
slow motion mattered more than any setting: handheld scans lost tracking
hundreds of times where mounted ones lost it 0-3 times.

RTAB-Map maps places: it expects a camera moving through a still world. On
a turntable the object turns while the table and room stand still, and the
recorded turntable scans came out as smeared rings. Use it to check that
the scanner works as an RGB-D camera; scan objects with Open3D (below).

## Scanning objects with Open3D

`einstar-rgbd` writes depth and colour frames; `tools/einstar_fusion.py`
aligns each one by point-to-plane ICP to the model fused so far and fuses
it in (KinectFusion-style, as EXStar tracks), ignoring depth beyond
`--max-depth-mm` (default 300) so a still background does not hold the
tracking. In two terminals:

```
einstar-rgbd ~/scans/box                          # Ctrl-C to stop
python3 tools/einstar_fusion.py ~/scans/box --follow
```

`einstar-rgbd --range close|normal|far` limits the depth to 130-350, 170-600
or 400-1400 mm; give the fusion a matching `--max-depth-mm`. Depth noise on a
flat wall (with `--refine`, spread around a flat patch) was 0.05 mm at 200 mm, 0.09 mm at 400 mm, 0.26 mm at 640 mm and about
1.1 mm at 1050 mm, the farthest tried.

While scanning live, `einstar-rgbd` writes `light.jpg` into its folder: how the
scanner's infrared light falls on the scene, red where it is too bright to find
the surface (bare metal, gloss, markers) and blue where it is too dark (black
things, or too far away). What stays blue or red however the scanner is held
needs matting spray. When the scanner is so near that it finds no depth, the
lamp is red.

`--light` chooses what the exposure control goes by. `normal`, the default, looks at
the whole image. `object` looks at the lit surfaces alone, for a pale object that
fills little of the image: it could be too bright in places without `normal`
noticing. `both` (experimental) lets `object` and `bright` take turns, four frames
each, for pale and dark things in one scan. Each place then gets right depth in fewer
of the frames, so scan more slowly.

The light of the room hardly matters for depth: in daylight, the
infrared cameras saw almost nothing of it (17 of 255 at most, with a dark level
of 12) with the scanner's own light off. Colours are another matter: there, more
than half of the light on an object may be the room's. For even and true
colours keep direct sun off the object and dim the room.

The preview shows the colour view with the distance to the surface in the
centre box (green when in range) and the tracking state, next to the model
seen from the scanner. Press q to finish; the mesh is written to
`~/scans/box/scan_mesh.ply`. A recording (step 4 or 7 format) can be
converted with `einstar-rgbd OUT --calib calib.bin --replay DIR` and fused
without `--follow`. Needs `pip install numpy opencv-python open3d`.

On the two recorded turntable scans every frame aligned (494 and 823
frames) and the box came out with faces flat to 0.5-0.8 mm RMS; one scan
needed a 300 mm limit to drop a still surface at ~350 mm. Live, the scanner
delivered ~6 frames/s and fusion kept up: a box turned 3-4 times on a
turntable aligned in all 591 fused frames.

Scan one slow turn rather than several. On that live scan the long side of
a box face measured 179 mm (175-186 mm) in single depth frames, but 190 mm
after fusing the first 100 frames and 207-220 mm after all of them: small
alignment errors add up over turns and smear the model. Rejecting large
steps or coarse-to-fine ICP did not reduce this measurably. Accuracy
against a measured object is not yet checked.

## What `einstar-rgbd` writes

Another program can follow a scan by reading the output folder of
`einstar-rgbd OUT_DIR` while it runs, and control it with signals. The folder is
created if needed; one that already holds `done` or `c_*.png`/`d_*.png` files is
refused.

| File | Content |
|---|---|
| `intrinsics.txt` | one line, `fx fy cx cy width height`, for the `c_` and `d_` images; written before the first frame |
| `c_NNNNN.png` | colour of frame NNNNN (from 00000), BGR, 640x512, upright, undistorted |
| `d_NNNNN.png` | its depth in the same view, uint16 in 0.1 mm, 0 = none |
| `m_NNNNN.txt` | its retro-reflective markers, one `x y z` (mm) per line in the upright camera frame; empty if none, not written with `--no-markers` |
| `done` | the number of frames; written when the program finishes |

A frame's `d_` file is renamed into place last and in the order of the frames:
once it is there, the `c_` and `m_` files of that frame are complete. `done` is
also written after a live scan that failed (the exit status is then 1), but not
if the program is killed or gives up before it starts, so watch the process as
well.

While scanning live (not with `--replay`) there are also these. Each is replaced
as a whole (written under another name, then renamed), may be absent, and is
removed at the end:

| File | Content |
|---|---|
| `light.jpg` | the left infrared image at a quarter of its size, upright: grey, red where too bright for depth, blue where too dark; renewed at most 5 times a second |
| `light2.jpg` | the same of the right infrared camera, written just before it |
| `near` | present while the scanner is too near for depth: the distance in mm |
| `pace` | `taken used shortened`: frame sets the scanner took, sets worked on, and how often the second matching stretch was left out to keep up; renewed about every 0.3 s |

With `--buttons` the START/STOP button starts, pauses and continues the scan,
and finishes it when held. Then there are also:

| File | Content |
|---|---|
| `state` | `ready`, `scanning` or `paused` (`finished` for a moment at the end); also printed to standard output |
| `now_c.png`, `now_d.png` | what the scanner sees while nothing is kept (before the start and during a pause), in the format of `c_` and `d_` |

They are removed at the end. `--seconds` counts from the first frame that is
kept.

Signals:

- `SIGUSR1` does the same as a short press of the button, and only with
  `--buttons`. Like the button, a second one within 0.6 s is ignored. Send it
  only after `state` has appeared.
- `SIGINT` (Ctrl-C) or `SIGTERM` finishes the scan: frames being worked on are
  completed, the lights are turned off and `done` is written.

## If something fails

| Symptom | Likely cause | Where to look |
|---|---|---|
| `no Einstar … found` but step 1 lists a device | product string differs | `starts_with_einscan10` in `src/device.cpp` |
| `libusb_claim_interface: ACCESS` | EXStar still running, or Linux permissions | quit EXStar / udev rule |
| `handshake reply` timeout | interface or endpoint mismatch | `kEpCommand*` in `protocol.hpp` |
| `bad reply: command group mismatch` / `opcode mismatch` | XOR mask on, or wrong framing | try `--mask` |
| stream frames never complete | stream header offsets | `stream.hpp`; save a raw transfer |
| colours look dark and greenish | they are as the sensor measures them | `einstar-rgbd --natural-colours` |
| with that a little green, red or blue | white balance | `einstar-calibrate --white CALIB.data_cm`: board on the table, white back up, scanner 30 cm above it |
| colours look wrong | Bayer pattern | `COLOR_BayerRG2BGR` in `CameraEinstar.cpp` |

## Best evidence: a USB capture of EXStar

If the steps disagree with the code, one capture of EXStar connecting and
scanning for a few seconds settles most open questions (`docs/PROTOCOL.md`,
last section). On macOS, Wireshark can capture USB through the `XHC*`
interfaces once they are brought up with `sudo ifconfig XHC20 up`; the
interface name depends on the Mac. Filter on the scanner's address and save
a `.pcapng`. On Linux, use `usbmon`.
