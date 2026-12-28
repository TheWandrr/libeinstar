// The refinement of one match (internal), shared by the CPU and GPU code.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define EINSTAR_HOST_DEVICE __host__ __device__
#else
#define EINSTAR_HOST_DEVICE
#endif

namespace einstar::detail {

struct RefineConfig {
  int half = 6;             // window of 2 * half + 1 pixels, sampled every 2nd pixel; 8 has less noise but blurs detail
  double native = 2;        // pixels of the full images per pixel of the disparity image
  double min_score = 0.8;   // correlation a refined match must reach
  double max_shift = 2;     // full pixels it may move from the start
  // Matches with more disparity than this (full pixels, not counting `offset`,
  // that of a point at infinity) may move further, so that the change in depth
  // stays the same: near, slanted surfaces start several pixels off. 0: never.
  double near_disparity = 0;
  double offset = 0;
  double min_variance = 4;  // grey levels squared; less is too dark or plain to fit
  bool sharp_edges = false;  // the middle of the window must fit too, see fits_in_the_middle; and see best_around:
  int small_half = 4;        // `half` of the smaller windows
  float better = 0.03f;      // correlation a smaller window must have more to be taken, or noise decides
  float apart = 0.5f;        // pixels of the disparity image it may differ, or it is another surface
};

template <class T>
struct ImageView {
  const T* data;
  int step;  // elements per row
  int cols, rows;
  EINSTAR_HOST_DEVICE const T* row(int v) const { return data + static_cast<std::ptrdiff_t>(v) * step; }
};

// Disparity change per pixel a surface can have: -2 is 3x wider in the right view.
EINSTAR_HOST_DEVICE inline bool slope_in_range(double slope) { return slope > -2 && slope < 0.8; }
// And per row: that has no direction in which it runs out.
EINSTAR_HOST_DEVICE inline bool skew_in_range(double skew) { return skew > -2 && skew < 2; }

// Just past the edge of a surface half of the window still shows it, and fits
// as a whole. There the detail (weighted by its gradient) lies to one side of the
// window, and the middle alone, which shows what is behind, does not fit.
// energy: sum of the squared gradients of the left window at the offsets of
// refine_match; variance: of its grey levels.
EINSTAR_HOST_DEVICE inline bool fits_in_the_middle(const ImageView<std::uint8_t>& left,
                                                   const ImageView<std::uint8_t>& right, int x, int y, int reach,
                                                   int step, double d, double di, double dj, double energy,
                                                   double variance) {
  const double lopsided = 0.5 * reach;  // px off the middle; it is about 0.6 of the reach at a straight edge
  constexpr int kMiddle = 2;       // 5 x 5 pixels
  constexpr double kMinScore = 0.9, kMinVariance = 0.05;  // the latter as a share of the whole window's
  double off_i = 0, off_j = 0;
  for (int j = -reach; j <= reach; j += step) {
    const std::uint8_t* row = left.row(y + j) + x;
    for (int i = -reach; i <= reach; i += step) {
      const double g = 0.5 * (row[i + 1] - row[i - 1]);
      off_i += g * g * i, off_j += g * g * j;
    }
  }
  if (off_i * off_i + off_j * off_j <= lopsided * lopsided * energy * energy) return true;
  double lsum = 0, lsquare = 0, rsum = 0, rsquare = 0, cross = 0;
  constexpr int n = (2 * kMiddle + 1) * (2 * kMiddle + 1);
  for (int j = -kMiddle; j <= kMiddle; ++j)
    for (int i = -kMiddle; i <= kMiddle; ++i) {
      const float at = static_cast<float>(x - d - dj * j + i * (1 - di));
      if (!(at >= 0 && at < right.cols - 1)) return false;  // the last step can have changed the slopes
      const int c = static_cast<int>(at);
      const double t = at - static_cast<float>(c);
      const double l = left.row(y + j)[x + i], r = right.row(y + j)[c] * (1 - t) + right.row(y + j)[c + 1] * t;
      lsum += l, lsquare += l * l, rsum += r, rsquare += r * r, cross += l * r;
    }
  const double lvariance = lsquare / n - lsum * lsum / n / n, rvariance = rsquare / n - rsum * rsum / n / n;
  return lvariance >= kMinVariance * variance &&
         cross / n - lsum * rsum / n / n > kMinScore * std::sqrt(lvariance * rvariance);
}

inline RefineConfig smaller_windows(RefineConfig config) {
  config.half = config.small_half;
  return config;
}

// A refined match: its disparity in the pixels of the disparity image (-infinity: none), how
// that changes per pixel to the right and down, and the correlation reached.
struct RefinedMatch {
  float disparity, di, dj, score;
};

// Refines the match at (u, v) of disp. Returns false if the match does not fit.
//
// Finds by least squares the shift d + di * i + dj * j that makes the right
// window look like the left one at offsets (i, j), whatever the two windows'
// brightness and contrast.
EINSTAR_HOST_DEVICE inline bool refine_match(const ImageView<std::uint8_t>& left, const ImageView<std::uint8_t>& right,
                                             const ImageView<float>& disp, const RefineConfig& config, int u, int v,
                                             RefinedMatch& refined) {
  constexpr int kStep = 2;   // speckle dots are 3-4 px wide: every 2nd pixel holds about all there is
  constexpr int kSlope = 4;  // disparity pixels to each side for the first slope
  constexpr int kMaxIterations = 6;
  constexpr double kDone = 0.01;  // px

  const float start = disp.row(v)[u];
  const int x = static_cast<int>(u * config.native + 0.5), y = static_cast<int>(v * config.native + 0.5);
  const int reach = config.half / kStep * kStep, side = config.half / kStep * 2 + 1, n = side * side;
  if (!(start > -1e6f) || y < reach || y >= left.rows - reach || y >= right.rows - reach || x < reach + 1 ||
      x >= left.cols - reach - 1)
    return false;

  // The left window: its sums, and those of its gradient g and l * g times (1, i, j).
  double sum = 0, square = 0, g0 = 0, gi = 0, gj = 0, l0 = 0, li = 0, lj = 0;
  double h00 = 0, h01 = 0, h02 = 0, h11 = 0, h12 = 0, h22 = 0;  // normal equations
  for (int j = -reach; j <= reach; j += kStep) {
    const std::uint8_t* row = left.row(y + j) + x;
    for (int i = -reach; i <= reach; i += kStep) {
      const double l = row[i], g = 0.5 * (row[i + 1] - row[i - 1]), lg = l * g, gg = g * g;
      sum += l, square += l * l;
      g0 += g, gi += g * i, gj += g * j;
      l0 += lg, li += lg * i, lj += lg * j;
      h00 += gg, h01 += gg * i, h02 += gg * j, h11 += gg * i * i, h12 += gg * i * j, h22 += gg * j * j;
    }
  }
  const double mean = sum / n, variance = square / n - mean * mean;
  if (variance < config.min_variance) return false;
  const double c00 = h11 * h22 - h12 * h12, c01 = h02 * h12 - h01 * h22, c02 = h01 * h12 - h02 * h11;
  const double det = h00 * c00 + h01 * c01 + h02 * c02;
  if (!(det > 1e-9 * h00 * h11 * h22)) return false;
  const double c11 = h00 * h22 - h02 * h02, c12 = h01 * h02 - h00 * h12, c22 = h00 * h11 - h01 * h01;

  // Slopes from the disparities around, 0 across a jump.
  double d = start * config.native, di = 0, dj = 0, score = 0;
  const double d0 = d;
  const double nearer = config.near_disparity > 0 ? (d0 - config.offset) / config.near_disparity : 0;
  const double max_shift = config.max_shift * (nearer > 1 ? nearer * nearer : 1);
  if (u >= kSlope && u < disp.cols - kSlope) {
    const double s = (disp.row(v)[u + kSlope] - disp.row(v)[u - kSlope]) / (2.0 * kSlope);
    if (slope_in_range(s)) di = s;
  }
  if (v >= kSlope && v < disp.rows - kSlope) {
    const double s = (disp.row(v + kSlope)[u] - disp.row(v - kSlope)[u]) / (2.0 * kSlope);
    if (skew_in_range(s)) dj = s;
  }

  for (int it = 0;; ++it) {
    double rsum = 0, rsquare = 0, cross = 0, r0 = 0, ri = 0, rj = 0;
    const double wide = reach * (1 - di);
    for (int j = -reach; j <= reach; j += kStep) {
      const std::uint8_t* lrow = left.row(y + j) + x;
      const std::uint8_t* rrow = right.row(y + j);
      const double middle = x - d - dj * j;
      if (!(middle - wide >= 2 && middle + wide <= right.cols - 4)) return false;
      for (int i = -reach; i <= reach; i += kStep) {
        const float at = static_cast<float>(middle + i * (1 - di));
        const int c = static_cast<int>(at);
        const float t = at - static_cast<float>(c);
        const float p0 = rrow[c - 1], p1 = rrow[c], p2 = rrow[c + 1], p3 = rrow[c + 2];  // Catmull-Rom
        const float r =
            p1 + 0.5f * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)));
        const double rg = r * (0.5 * (lrow[i + 1] - lrow[i - 1]));
        rsum += r, rsquare += r * r, cross += r * lrow[i];
        r0 += rg, ri += rg * i, rj += rg * j;
      }
    }
    const double rmean = rsum / n, rvariance = rsquare / n - rmean * rmean;
    if (rvariance < config.min_variance) return false;
    score = (cross / n - mean * rmean) / std::sqrt(variance * rvariance);
    if (it == kMaxIterations) break;
    // Sums of (gain * (r - rmean) - (l - mean)) * g * (1, i, j), and the step they give.
    const double gain = std::sqrt(variance / rvariance);
    const double b0 = gain * (r0 - rmean * g0) - (l0 - mean * g0);
    const double b1 = gain * (ri - rmean * gi) - (li - mean * gi);
    const double b2 = gain * (rj - rmean * gj) - (lj - mean * gj);
    const double step = (c00 * b0 + c01 * b1 + c02 * b2) / det;
    d += step;
    di += (c01 * b0 + c11 * b1 + c12 * b2) / det;
    dj += (c02 * b0 + c12 * b1 + c22 * b2) / det;
    if (!(std::fabs(d - d0) < max_shift && slope_in_range(di) && skew_in_range(dj))) return false;
    if (std::fabs(step) < kDone) break;
  }
  if (score < config.min_score) return false;
  if (config.sharp_edges && !fits_in_the_middle(left, right, x, y, reach, kStep, d, di, dj, h00, variance)) return false;
  // The window is centred on the nearest full pixel.
  refined = {static_cast<float>((d + di * (u * config.native - x) + dj * (v * config.native - y)) / config.native),
             static_cast<float>(di), static_cast<float>(dj), static_cast<float>(score)};
  return true;
}

// The disparity at (u, v). A window across the edge between two faces rounds the edge off, and
// fits badly; a smaller one around the pixel may lie on a single face. It is taken where it
// fits clearly better: elsewhere it only has more noise.
// matches: by the full window. smaller: by the smaller one.
EINSTAR_HOST_DEVICE inline float best_around(const ImageView<RefinedMatch>& matches, const ImageView<RefinedMatch>& smaller,
                                             const RefineConfig& config, int u, int v) {
  const RefinedMatch own = matches.row(v)[u];
  float disparity = own.disparity, best = own.score + config.better;
  if (!(own.disparity > -1e6f)) return disparity;
  for (int dv = -1; dv <= 1; ++dv)
    for (int du = -1; du <= 1; ++du) {
      if (u + du < 0 || v + dv < 0 || u + du >= matches.cols || v + dv >= matches.rows) continue;
      const RefinedMatch& other = smaller.row(v + dv)[u + du];
      if (!(other.disparity > -1e6f && other.score > best)) continue;
      const float at = other.disparity - other.di * du - other.dj * dv;
      if (std::fabs(at - own.disparity) > config.apart) continue;
      best = other.score, disparity = at;
    }
  return disparity;
}

}  // namespace einstar::detail
