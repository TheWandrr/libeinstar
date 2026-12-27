#include "einstar/exposure.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <vector>

namespace einstar {

std::optional<AutoExposureParams> exposure_for(std::string_view light) {
  AutoExposureParams p;
  if (light == "normal") return p;
  if (light == "bright") {
    p.percentile = 0.80;  // a fifth of the picture may be brighter
    return p;
  }
  if (light == "dim") {
    p.target = 130;
    p.band_low = 115;
    p.band_high = 145;
    return p;
  }
  if (light == "object") {
    p.surfaces_only = true;
    p.percentile = 0.95;
    p.target = 200;
    p.band_low = 170;
    p.band_high = 225;
    return p;
  }
  return std::nullopt;
}

namespace {

int percentile_of(const std::array<std::size_t, 256>& histogram, std::size_t n, double percentile) {
  const auto rank = static_cast<std::size_t>(percentile * static_cast<double>(n - 1));
  std::size_t seen = 0;
  int level = 0;
  for (; level < 255; ++level) {
    seen += histogram[level];
    if (seen > rank) break;
  }
  return level;
}

}  // namespace

std::optional<int> AutoExposure::surface_level(ByteView image, std::uint32_t current_us) const {
  constexpr std::size_t kTile = 32, kStep = 3, kFewest = 8, kMostOver = 12;  // pixels, pixels, tiles, tiles
  if (p_.width < kTile) return std::nullopt;
  // What counts as lit goes by the light that comes back for each microsecond: what is a
  // surface with one exposure is one with the next, or the exposure would go to and fro.
  constexpr double kDark = 10, kReturned = 0.0075;  // level without light; levels per microsecond, 30 at 4000 us
  const double lit_from = kDark + kReturned * current_us;
  const std::size_t across = p_.width / kTile, down = image.size() / p_.width / kTile;
  std::vector<int> bright(across * down, -1);  // -1: not on a lit surface
  for (std::size_t y = 0; y < down; ++y)
    for (std::size_t x = 0; x < across; ++x) {
      std::array<std::size_t, 256> histogram{};
      std::size_t n = 0;
      for (std::size_t v = 0; v < kTile; v += kStep)
        for (std::size_t u = 0; u < kTile; u += kStep, ++n) ++histogram[image[(y * kTile + v) * p_.width + x * kTile + u]];
      if (percentile_of(histogram, n, 0.5) >= lit_from) bright[y * across + x] = percentile_of(histogram, n, 0.7);
    }
  // A marker lights a tile or two, a surface also most of those around.
  std::array<std::size_t, 256> tiles{};
  std::size_t lit = 0;
  for (std::size_t y = 0; y < down; ++y)
    for (std::size_t x = 0; x < across; ++x) {
      if (bright[y * across + x] < 0) continue;
      int together = 0;
      for (std::size_t v = y ? y - 1 : 0; v <= std::min(y + 1, down - 1); ++v)
        for (std::size_t u = x ? x - 1 : 0; u <= std::min(x + 1, across - 1); ++u) together += bright[v * across + u] >= 0;
      if (together < 4) continue;
      ++tiles[static_cast<std::size_t>(bright[y * across + x])];
      ++lit;
    }
  if (lit < kFewest) return std::nullopt;
  // No more than a hundredth of the image may be brighter, however much of it is lit: a pale
  // thing before a large, darker surface counts too.
  return percentile_of(tiles, lit, std::max(p_.percentile, 1 - static_cast<double>(kMostOver) / static_cast<double>(lit)));
}

std::uint32_t AutoExposure::wanted(ByteView image, std::uint32_t current_us) const {
  if (image.empty() || p_.sample_step == 0) return current_us;
  int level = 0;
  if (const auto surfaces = p_.surfaces_only ? surface_level(image, current_us) : std::nullopt) {
    level = *surfaces;
  } else {
    std::array<std::size_t, 256> histogram{};
    std::size_t n = 0;
    for (std::size_t i = 0; i < image.size(); i += p_.sample_step) {
      ++histogram[image[i]];
      ++n;
    }
    level = percentile_of(histogram, n, p_.surfaces_only ? AutoExposureParams{}.percentile : p_.percentile);
  }
  double ratio = 1.0;
  if (level >= p_.clipped) ratio = p_.max_shorten;
  else if (level < p_.unlit) ratio = p_.max_lengthen;
  else if (level < p_.band_low || level > p_.band_high)
    ratio = std::clamp(std::sqrt(p_.target / level), p_.max_shorten, p_.max_lengthen);
  if (ratio == 1.0) return current_us;
  return static_cast<std::uint32_t>(
      std::clamp(std::lround(current_us * ratio), static_cast<long>(p_.min_us), static_cast<long>(p_.max_us)));
}

std::optional<std::uint32_t> AutoExposure::update(ByteView image, std::uint32_t current_us) const {
  const std::uint32_t next = wanted(image, current_us);
  if (next == current_us) return std::nullopt;
  return next;
}

std::optional<std::uint32_t> AutoExposure::update(ByteView left, ByteView right, std::uint32_t current_us) const {
  const std::uint32_t next = std::min(wanted(left, current_us), wanted(right, current_us));
  if (next == current_us) return std::nullopt;
  return next;
}

std::optional<LightLevels> light_levels(std::string_view light) {
  LightLevels out;
  if (light == "both") {
    out.controls = {*exposure_for("object"), *exposure_for("bright")};
    return out;
  }
  if (const auto one = exposure_for(light)) {
    out.controls = {*one};
    return out;
  }
  const AutoExposureParams limits;
  for (const char *p = light.data(), *end = p + light.size(); p < end;) {
    std::uint32_t us = 0;
    const auto [next, error] = std::from_chars(p, end, us);
    if (error != std::errc() || us < limits.min_us || us > limits.max_us || out.fixed_us.size() == 8) return std::nullopt;
    out.fixed_us.push_back(us);
    if (next == end) return out;
    if (*next != ',') return std::nullopt;
    p = next + 1;
  }
  return std::nullopt;
}

ExposureTurns::ExposureTurns(LightLevels levels, std::uint32_t first_us) : levels_(std::move(levels)), set_us_(first_us) {
  if (levels_.fixed_us.empty()) {
    for (const auto& c : levels_.controls) controls_.emplace_back(c);
    us_.assign(controls_.size(), first_us);
  } else {
    us_ = levels_.fixed_us;
  }
}

std::optional<std::uint32_t> ExposureTurns::after(ByteView left, ByteView right) {
  if (us_.empty()) return std::nullopt;
  ++since_;
  const bool last = us_.size() > 1 && since_ >= levels_.frames_each;
  // With several levels only the last images of a turn count: the first ones may still
  // have the exposure of the level before.
  if (!controls_.empty() && (us_.size() == 1 || last))
    if (const auto next = controls_[now_].update(left, right, us_[now_])) us_[now_] = *next;
  if (last) {
    now_ = (now_ + 1) % us_.size();
    since_ = 0;
  }
  if (us_[now_] == set_us_) return std::nullopt;
  return set_us_ = us_[now_];
}

}  // namespace einstar
