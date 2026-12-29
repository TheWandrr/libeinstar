# libeinstar

An open-source userspace driver for the SHINING 3D Einstar handheld scanner
(internal name EinScan10 / "E10"), built for interoperability with open
3D-scanning software. The first integration target is
[RTAB-Map](https://github.com/introlab/rtabmap).

This is an independent open-source project. It is not affiliated with, endorsed
by or supported by SHINING 3D.

**Status: tested on hardware.** The protocol was reconstructed from static
analysis of EXStar 3.1.3 and EXStar's own runtime logs, then checked against a
real Einstar (firmware `EinScan10_01_SC130_FX3_V2.14_FPGA_V3.7_EN`) on macOS:
device info, calibration read, streaming, depth, live scanning in the RTAB-Map
app and object scans fused with Open3D. Linux and other firmware versions are
untested, [Windows](#windows-experimental) has never been tried with a scanner,
and scan accuracy has not been measured against a reference object. See
[docs/PROTOCOL.md](docs/PROTOCOL.md); every fact is tagged as verified on
hardware, observed, derived, inferred or unknown.

**Testing with a scanner?** Start with [docs/HARDWARE_BRINGUP.md](docs/HARDWARE_BRINGUP.md)
or run `scripts/einstar-bringup.sh build`.

## What works without hardware

- Command codec, reply validation, vendor transfer lengths, XOR mask (`einstar::core`)
- Image stream frame reassembly
- Calibration read from the scanner itself (`Device::read_calibration`), or
  from an EXStar project (`*.data_cm`), EXStar's CCF cache
  (`EXStar.app/Contents/Resources/res/Einscan-E10/200x150`) or a
  `--dump-flash` file; `einstar-calib` exports any of them as OpenCV YAML
- `einstar::depth` (OpenCV): IR-stereo depth registered to the colour camera.
  On Apple silicon the stereo matching runs on the GPU (Metal), with output
  identical to the CPU's and ~40% less time per frame. On NVIDIA GPUs a CUDA
  build does the same (about an eighth of the time per frame).
  `--backend cpu|metal|cuda-sgbm` in `einstar-depth` and `einstar-rgbd` picks
  one
- RTAB-Map camera driver plus `einstar-rtabmap`, `einstar-synth` (synthetic
  sequences rendered through a real calibration) and `eval_trajectory.py`
- Tests: `ctest --test-dir build`; set `EINSTAR_CAMERA_MODEL` and
  `EINSTAR_CCF_DIR` to also check real calibration data, and `EINSTAR_CALIB`
  and `EINSTAR_FRAMES` (an `einstar-probe --out` directory) to compare the
  GPU and CPU matchers on recorded frames

## Hardware tools

- `einstar-probe` lists devices with VID `0x3267`.
- `einstar-probe --info` runs read-only queries: serial, product, firmware,
  trigger state, exposure, gain, temperature.
- `einstar-probe --dump-flash calib.bin` reads the 6568-byte calibration blob.
- `einstar-probe --scan --frames 20 --out DIR` starts EXStar's trigger
  sequence, saves frames as PGM, then stops the trigger.
- `einstar-rgbd DIR` scans and writes registered depth + colour frames;
  `tools/einstar_fusion.py DIR --follow` fuses them into a mesh while you
  scan (see [object scanning](docs/HARDWARE_BRINGUP.md#scanning-objects-with-open3d)).
- `einstar-calibrate OUT.data_cm` recalibrates the cameras with SHINING's dot
  board: a window (and the scanner's lamp) shows which of 15 views to take.
  Use the result with `--calib`; nothing is written to the scanner.
  `einstar-calibrate --white OUT.data_cm` then sets the white balance with the
  board's plain white back, for `einstar-rgbd --natural-colours`.

## Safety

The library is read-only unless a caller opts in with `OpenOptions::allow_writes`.
Opting in only enables volatile settings: exposure, gain, trigger and lighting.
Flash writes (opcode `0x58`), reboot (system opcode `0x08`) and firmware update
are not implemented.

## Build

```sh
brew install libusb cmake ninja opencv     # macOS; use distro packages on Linux
cmake -S . -B build -G Ninja
cmake --build build && ctest --test-dir build
cmake --install build --prefix /usr/local  # provides find_package(einstar)
```

On Apple platforms Metal matching is built by default; the shaders are
compiled at run time, so no Metal toolchain is needed. `-DEINSTAR_WITH_METAL=OFF`
leaves it out.

For NVIDIA GPUs add `-DEINSTAR_WITH_CUDA=ON`; it needs the CUDA toolkit
(`-DCMAKE_CUDA_COMPILER=/path/to/nvcc` if `nvcc` is not in `PATH`). If
[libSGM](https://github.com/fixstars/libSGM) is found (`-DLIBSGM_ROOT=...`), it
is built in as well, as `--backend cuda`; its depth differs from the others'.
CUDA 13 no longer supports GPUs before Turing: use CUDA 12 with those.

For RTAB-Map, add `-DEINSTAR_BUILD_RTABMAP=ON`. That builds against an
RTAB-Map that already contains `CameraEinstar` (the proposed upstream patch,
`WITH_EINSTAR`, also adds Einstar to Preferences > Source > RGB-D), or compiles
the identical copy in `integrations/rtabmap`.
The upstream change itself is in `integrations/rtabmap/upstream/`, made against
RTAB-Map master `8cd2f81`. Apply it with
`git am integrations/rtabmap/upstream/*.patch` in an RTAB-Map checkout.

### Windows (experimental)

**Nobody has used this with a scanner on Windows yet.** The library and tools
build with Visual Studio 2022 (x64), and the tests pass, in a virtual machine
without a scanner. Whether the scanner is found, and whether USB keeps up with
its images, is unknown. The CUDA build compiles too, but has never run on a GPU
there.

You need CMake, [libusb](https://libusb.info) and [OpenCV](https://opencv.org)
(tried: libusb 1.0.30 and OpenCV 4.6.0, both as static libraries). In the "x64
Native Tools Command Prompt for VS 2022", with your own paths, of which
`OpenCV_DIR` is the folder that holds `OpenCVConfig.cmake`:

```bat
cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR=C:/libs/opencv -DLIBUSB_INCLUDE_DIR=C:/libs/libusb/include -DLIBUSB_LIBRARY=C:/libs/libusb/lib/usb-1.0.lib
cmake --build build
ctest --test-dir build
```

libusb reaches a device through Microsoft's WinUSB driver, which Windows does
not choose for this scanner by itself. A tool such as
[Zadig](https://zadig.akeo.ie) can assign it. This is untested as well, and
**EXStar should no longer find the scanner** until its own driver is back.

Windows has no `SIGUSR1`: another program controls `einstar-rgbd` through the
file `OUT_DIR/ask`, with the word `press` or `stop`.

## Provenance

This project contains no SHINING 3D code, binaries or firmware. Protocol
knowledge comes from observing the vendor software's behaviour, for
interoperability. Do not commit vendor binaries or personal calibration files.

## Trademarks

EINSTAR and SHINING 3D are trademarks of SHINING 3D Tech Co., Ltd. They are used
here only to say which scanner this software works with.

## License

BSD-3-Clause; see [LICENSE](LICENSE).
