// IR auto-exposure for scanning.
//
// The fixed exposure EXStar starts with (4000 us) saturates close objects
// (half of a frame at ~25 cm on hardware), which destroys the speckle stereo
// matching needs; EXStar itself kept adjusting exposure (1200-5000 us in its
// logs). This keeps the brightest speckle just below saturation.
//
// The scanner's light pulses follow the exposure, so every change is visible
// as a change in brightness. Steering on the bright end of the histogram
// ignores the dark background around a scanned object, a band around the
// target holds the exposure steady, and taking half of each needed
// correction keeps the loop stable although a new exposure only shows up a
// frame or two later. (The previous whole-frame mean/saturation rule changed
// the exposure on 98% of live frames, which blinked the light.)
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "einstar/span.hpp"

namespace einstar {

struct AutoExposureParams {
  double percentile = 0.99;      // steer on this brightness percentile
  double target = 220;           // wanted value of that percentile
  double band_low = 195;         // no change while the percentile is within the band
  double band_high = 240;
  double clipped = 250;          // percentile at or above this: saturated, shorten
  double unlit = 40;             // percentile below this: nothing lit, lengthen
  double max_shorten = 0.7;      // per-update limits on the exposure ratio
  double max_lengthen = 1.25;
  std::uint32_t min_us = 200;
  std::uint32_t max_us = 6000;
  std::size_t sample_step = 31;  // sample every Nth pixel
  // Go by the lit surfaces alone, neither by a dark background nor by markers: an object
  // that fills little of the image can be saturated without reaching `percentile` of all of
  // it. The image is looked at in tiles, and `percentile` is that of the tiles, each with
  // the brightness that 30% of it exceed: with less than that saturated, depth is still
  // found (light.hpp). At most 12 tiles, a hundredth of the image, may be brighter. With
  // too few lit tiles it goes by the whole image.
  bool surfaces_only = false;
  std::size_t width = 1280;      // of the image, for the tiles
};

// The parameters for a scene by name: "normal"; "bright" for dark things among light
// ones, which may then be too bright; "dim" for gloss and metal, whose glints are too
// bright otherwise; "object" for something that fills little of the image, before a dark
// background: see surfaces_only. Nothing for another name.
std::optional<AutoExposureParams> exposure_for(std::string_view light);

class AutoExposure {
 public:
  explicit AutoExposure(AutoExposureParams params = {}) : p_(params) {}
  // Returns a new exposure when `image` (8-bit IR) calls for one.
  std::optional<std::uint32_t> update(ByteView image, std::uint32_t current_us) const;
  // Both IR cameras share one exposure and see the speckle at different
  // brightness (~35% apart on hardware): returns the shorter of the two
  // wanted exposures, where a camera within its band wants the current one,
  // so the dimmer view cannot lengthen the exposure past the brighter
  // view's band.
  std::optional<std::uint32_t> update(ByteView left, ByteView right, std::uint32_t current_us) const;

 private:
  std::uint32_t wanted(ByteView image, std::uint32_t current_us) const;
  std::optional<int> surface_level(ByteView image, std::uint32_t current_us) const;
  AutoExposureParams p_;
};

// How bright the infrared images are: by one control, or by several that take turns, as no
// single exposure is right for pale and for dark surfaces. Each keeps an exposure of its own.
struct LightLevels {
  std::vector<AutoExposureParams> controls{AutoExposureParams{}};
  std::vector<std::uint32_t> fixed_us;  // if not empty: these exposures instead, in turn
  int frames_each = 4;                  // before the next one's turn. Not fewer: the light would flicker
};

// "dim", "normal", "bright", "object" as exposure_for(); "both" (experimental): object and
// bright in turn; or up to eight exposures in microseconds, such as "1500" or "1500,6000"
// (experimental). Nothing for anything else.
std::optional<LightLevels> light_levels(std::string_view light);

class ExposureTurns {
 public:
  ExposureTurns(LightLevels levels, std::uint32_t first_us);
  // After every pair of images: the exposure to set now, or nothing if it stays.
  std::optional<std::uint32_t> after(ByteView left, ByteView right);

 private:
  LightLevels levels_;
  std::vector<AutoExposure> controls_;
  std::vector<std::uint32_t> us_;  // of each level
  std::uint32_t set_us_;
  std::size_t now_ = 0;
  int since_ = 0;  // images since its turn began
};

}  // namespace einstar
