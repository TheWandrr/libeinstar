#include "einstar/color.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <vector>

namespace einstar {

namespace {

constexpr int kSteps = 4096;

// Brightness 0..1 -> sRGB 0..255.
const std::array<std::uint8_t, kSteps + 1>& srgb_table() {
  static const auto table = [] {
    std::array<std::uint8_t, kSteps + 1> t{};
    for (int i = 0; i <= kSteps; ++i) {
      const double x = static_cast<double>(i) / kSteps;
      t[static_cast<std::size_t>(i)] =
          cv::saturate_cast<std::uint8_t>(255 * (x <= 0.0031308 ? 12.92 * x : 1.055 * std::pow(x, 1 / 2.4) - 0.055));
    }
    return t;
  }();
  return table;
}

bool sensible(const ColorCorrection& c) {
  for (int i = 0; i < 3; ++i) {
    if (!(c.dark[i] >= 0 && c.dark[i] < 0.5 && c.gain[i] > 0.2 && c.gain[i] < 8 && std::abs(c.offset[i]) < 0.5)) return false;
    // White stays white.
    if (!(std::abs(c.matrix(i, 0) + c.matrix(i, 1) + c.matrix(i, 2) - 1) < 0.15)) return false;
  }
  return true;
}

std::vector<float> read_floats(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  const std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<float> v(b.size() / sizeof(float));
  if (!v.empty()) std::memcpy(v.data(), b.data(), v.size() * sizeof(float));  // little-endian, as is every host here
  return v;
}

std::optional<ColorCorrection> from_exstar(const std::filesystem::path& dir) {
  const auto ccm = read_floats(dir / "ParaCCM_0.txt"), dark = read_floats(dir / "ParaDark_0.txt");
  if (ccm.size() != 15 || dark.size() != 3) return std::nullopt;
  ColorCorrection c;
  for (int i = 0; i < 3; ++i) {
    c.dark[i] = dark[static_cast<std::size_t>(i)];
    c.offset[i] = ccm[static_cast<std::size_t>(9 + i)];
    c.gain[i] = ccm[static_cast<std::size_t>(12 + i)];
    for (int j = 0; j < 3; ++j) c.matrix(i, j) = ccm[static_cast<std::size_t>(3 * j + i)];  // by columns
  }
  return c;
}

std::optional<ColorCorrection> from_text(const std::filesystem::path& path) {
  std::ifstream f(path);
  ColorCorrection c;
  bool any = false;
  for (std::string line; std::getline(f, line);) {
    std::istringstream in(line.substr(0, line.find('#')));
    std::string key;
    if (!(in >> key)) continue;
    double* const to = key == "dark" ? c.dark.val : key == "gain" ? c.gain.val : key == "matrix" ? c.matrix.val
                     : key == "offset" ? c.offset.val : nullptr;
    if (!to) return std::nullopt;
    for (int i = 0; i < (key == "matrix" ? 9 : 3); ++i)
      if (!(in >> to[i])) return std::nullopt;
    any = true;
  }
  return any ? std::optional(c) : std::nullopt;
}

}  // namespace

cv::Mat ColorCorrection::apply(const cv::Mat& bgr) const {
  CV_Assert(bgr.type() == CV_8UC3 || bgr.type() == CV_32FC3);
  cv::Mat in = bgr, out(bgr.size(), CV_8UC3);
  if (bgr.depth() == CV_8U) bgr.convertTo(in, CV_32F);
  const auto& table = srgb_table();
  cv::Vec3f less, by;
  for (int i = 0; i < 3; ++i) {
    less[i] = static_cast<float>(255 * dark[i]);
    by[i] = static_cast<float>(gain[i] / (255 * (1 - dark[i])));
  }
  const cv::Matx33f m = matrix;
  const cv::Vec3f add = offset;
  cv::parallel_for_(cv::Range(0, in.rows), [&](const cv::Range& rows) {
    for (int y = rows.start; y < rows.end; ++y) {
      const auto* p = in.ptr<cv::Vec3f>(y);
      auto* o = out.ptr<cv::Vec3b>(y);
      for (int x = 0; x < in.cols; ++x) {
        // Where the sensor is saturated the gains would make white things pink.
        const cv::Vec3f rgb(std::min((p[x][2] - less[0]) * by[0], 1.f), std::min((p[x][1] - less[1]) * by[1], 1.f),
                            std::min((p[x][0] - less[2]) * by[2], 1.f));
        const cv::Vec3f c = m * rgb + add;
        for (int i = 0; i < 3; ++i)
          o[x][2 - i] = table[static_cast<std::size_t>(std::clamp(c[i], 0.f, 1.f) * kSteps + 0.5f)];
      }
    }
  });
  return out;
}

std::string color_correction_path(const std::string& calibration) {
  return std::filesystem::path(calibration).replace_extension(".colour").string();
}

std::optional<ColorCorrection> load_color_correction(const std::string& calibration) {
  if (calibration.empty()) return std::nullopt;
  std::error_code ec;
  const auto c = std::filesystem::is_directory(calibration, ec) ? from_exstar(calibration)
                                                                : from_text(color_correction_path(calibration));
  return c && sensible(*c) ? c : std::nullopt;
}

bool save_color_correction(const std::string& path, const ColorCorrection& c) {
  std::ofstream f(path);
  f.precision(6);
  f << "# Natural colours from the colour camera (red, green, blue), see include/einstar/color.hpp\n";
  f << "dark " << c.dark[0] << ' ' << c.dark[1] << ' ' << c.dark[2] << '\n';
  f << "gain " << c.gain[0] << ' ' << c.gain[1] << ' ' << c.gain[2] << '\n';
  f << "matrix";
  for (const double v : c.matrix.val) f << ' ' << v;
  f << "\noffset " << c.offset[0] << ' ' << c.offset[1] << ' ' << c.offset[2] << '\n';
  f.close();
  return static_cast<bool>(f);
}

cv::Rect white_area(cv::Size image) {
  const int w = image.width * 2 / 5 / 16 * 16, h = image.height * 2 / 5 / 16 * 16;
  return {(image.width - w) / 4 * 2, (image.height - h) / 4 * 2, w, h};  // even: keeps the Bayer pattern
}

WhitePatch white_patch(const cv::Mat& raw_bayer) {
  cv::Mat bgr, smooth;
  cv::cvtColor(raw_bayer(white_area(raw_bayer.size())), bgr, cv::COLOR_BayerRG2BGR);
  cv::blur(bgr, smooth, {9, 9});  // without the noise
  WhitePatch out;
  const cv::Scalar all = cv::mean(bgr);
  out.rgb = {all[2], all[1], all[0]};
  constexpr int kBlocks = 8;
  const cv::Size size(bgr.cols / kBlocks, bgr.rows / kBlocks);
  double brightest = 0, darkest = 255;
  bool plain = true;
  for (int y = 0; y < kBlocks; ++y)
    for (int x = 0; x < kBlocks; ++x) {
      cv::Scalar mean, dev;
      cv::meanStdDev(smooth(cv::Rect({x * size.width, y * size.height}, size)), mean, dev);
      brightest = std::max(brightest, *std::max_element(mean.val, mean.val + 3));
      darkest = std::min(darkest, mean[1]);
      // One colour all over, without edges or print.
      for (const int c : {0, 2}) plain &= std::abs(mean[c] / std::max(mean[1], 1.) - all[c] / std::max(all[1], 1.)) < 0.05;
      plain &= dev[1] < 0.06 * mean[1] + 1;
    }
  if (brightest > 225) out.check = WhiteCheck::TooBright;
  else if (all[1] < 45) out.check = WhiteCheck::TooDark;
  else out.check = plain && darkest > 0.5 * brightest ? WhiteCheck::Ok : WhiteCheck::NotPlain;
  return out;
}

std::optional<cv::Vec3d> white_gain(const cv::Vec3d& lit, const cv::Vec3d& unlit) {
  const cv::Vec3d light = lit - unlit;
  if (std::min({light[0], light[1], light[2]}) < 8 || light[1] < 0.3 * lit[1]) return std::nullopt;
  const cv::Vec3d gain(light[1] / light[0], 1, light[1] / light[2]);
  for (const int i : {0, 2})
    if (gain[i] < 0.8 || gain[i] > 3.2) return std::nullopt;
  return gain;
}

}  // namespace einstar
