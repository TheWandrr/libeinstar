// Natural colours: the correction, its files, and the white balance.
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "einstar/color.hpp"

using namespace einstar;
namespace fs = std::filesystem;

namespace {

int failures = 0;
void check(bool ok, const char* what, double value = 0) {
  std::printf("%s %s (%.4g)\n", ok ? "PASS" : "FAIL", what, value);
  if (!ok) ++failures;
}

double srgb(double x) { return 255 * (x <= 0.0031308 ? 12.92 * x : 1.055 * std::pow(x, 1 / 2.4) - 0.055); }

// A camera that is less sensitive to red and blue and mixes colours.
const cv::Matx33d kMix(0.75, 0.2, 0.05, 0.15, 0.7, 0.15, 0.05, 0.25, 0.7);
const cv::Vec3d kSensitivity(0.55, 1, 0.65), kDark(0.05, 0.045, 0.04);

cv::Vec3d sees(const cv::Vec3d& rgb) {  // 0..1 -> 0..255
  const cv::Vec3d m = kMix * rgb;
  cv::Vec3d out;
  for (int i = 0; i < 3; ++i) out[i] = 255 * (kDark[i] + (1 - kDark[i]) * m[i] * kSensitivity[i]);
  return out;
}

ColorCorrection right_one() {
  ColorCorrection c;
  c.dark = kDark;
  for (int i = 0; i < 3; ++i) c.gain[i] = 1 / kSensitivity[i];
  c.matrix = kMix.inv();
  return c;
}

void corrects() {
  const ColorCorrection c = right_one();
  double worst = 0;
  for (const cv::Vec3d& rgb : {cv::Vec3d(0, 0, 0), cv::Vec3d(1, 1, 1), cv::Vec3d(.5, .5, .5), cv::Vec3d(.8, .1, .1),
                               cv::Vec3d(.05, .3, .6), cv::Vec3d(.02, .02, .02)}) {
    const cv::Vec3d raw = sees(rgb);
    const cv::Mat in(2, 2, CV_32FC3, cv::Scalar(raw[2], raw[1], raw[0]));
    const auto out = c.apply(in).at<cv::Vec3b>(1, 1);
    for (int i = 0; i < 3; ++i) worst = std::max(worst, std::abs(out[2 - i] - srgb(rgb[i])));
  }
  check(worst < 1.6, "colours come out as they are, steps off at most", worst);
  // Overexposed: green stops first, the rest must not turn it pink.
  const auto white = c.apply(cv::Mat(1, 1, CV_8UC3, cv::Scalar(230, 255, 210))).at<cv::Vec3b>(0, 0);
  check(white[0] > 250 && white[1] > 250 && white[2] > 250, "overexposed white stays white", white[2]);
}

void files(const fs::path& dir) {
  const std::string calib = (dir / "scanner.data_cm").string();
  check(!load_color_correction(calib) && !load_color_correction(""), "nothing without a file");
  const ColorCorrection c = right_one();
  check(save_color_correction(color_correction_path(calib), c) && fs::exists(dir / "scanner.colour"), "is written next to the calibration");
  const auto back = load_color_correction(calib);
  check(back && cv::norm(back->matrix - c.matrix) < 1e-4 && cv::norm(back->gain - c.gain) < 1e-4 && cv::norm(back->dark - c.dark) < 1e-4,
        "and read again");
  std::ofstream(dir / "scanner.colour") << "gain 1 0 nonsense\n";
  check(!load_color_correction(calib), "a damaged file is not used");

  // EXStar: 32-bit floats, the matrix by columns, then offset and gains.
  std::vector<float> v, dark;
  for (int j = 0; j < 3; ++j)
    for (int i = 0; i < 3; ++i) v.push_back(static_cast<float>(c.matrix(i, j)));
  for (const double x : {0.01, 0.0, -0.01, c.gain[0], c.gain[1], c.gain[2]}) v.push_back(static_cast<float>(x));
  for (int i = 0; i < 3; ++i) dark.push_back(static_cast<float>(c.dark[i]));
  const auto write = [&](const char* name, const std::vector<float>& f) {
    std::ofstream(dir / name, std::ios::binary).write(reinterpret_cast<const char*>(f.data()), static_cast<std::streamsize>(f.size() * 4));
  };
  write("ParaCCM_0.txt", v);
  check(!load_color_correction(dir.string()), "EXStar's directory needs both files");
  write("ParaDark_0.txt", dark);
  const auto ex = load_color_correction(dir.string());
  check(ex && cv::norm(ex->matrix - c.matrix) < 1e-5 && std::abs(ex->offset[2] + 0.01) < 1e-6 && cv::norm(ex->gain - c.gain) < 1e-5,
        "reads EXStar's files");
}

// What the camera sees of a surface under the scanner's light, darker towards
// the edges, and the light of the room.
cv::Mat raw(const cv::Vec3d& surface, double scanner, const cv::Vec3d& room, bool print = false) {
  cv::Mat noise(1024, 1280, CV_16S), out(1024, 1280, CV_8U);
  cv::RNG rng(5);
  rng.fill(noise, cv::RNG::NORMAL, 0, 2);
  for (int y = 0; y < out.rows; ++y)
    for (int x = 0; x < out.cols; ++x) {
      const double r = std::hypot(x - 640, y - 512) / 800, ink = print && (x / 60 + y / 60) % 2 ? 0.6 : 1;
      cv::Vec3d light;
      for (int i = 0; i < 3; ++i) light[i] = ink * surface[i] * (scanner * (1 - 0.5 * r * r) + room[i]);
      const cv::Vec3d v = sees(light);
      // OpenCV's BayerRG: blue at even rows and columns, red at odd ones.
      const int c = y % 2 ? (x % 2 ? 0 : 1) : (x % 2 ? 1 : 2);
      out.at<std::uint8_t>(y, x) = cv::saturate_cast<std::uint8_t>(v[c] + noise.at<std::int16_t>(y, x));
    }
  return out;
}

void white_balance() {
  const cv::Vec3d white(0.85, 0.85, 0.85), room(0.12, 0.07, 0.03), none(0, 0, 0);  // a warm lamp
  const WhitePatch lit = white_patch(raw(white, 0.6, room)), unlit = white_patch(raw(white, 0, room));
  check(lit.check == WhiteCheck::Ok, "sees a plain white surface", static_cast<double>(lit.check));
  const auto gain = white_gain(lit.rgb, unlit.rgb);
  const cv::Vec3d grey = kMix * cv::Vec3d(1, 1, 1);  // kMix keeps it grey
  const double r = grey[1] / (grey[0] * kSensitivity[0]) * (1 - kDark[1]) / (1 - kDark[0]);
  const double b = grey[1] / (grey[2] * kSensitivity[2]) * (1 - kDark[1]) / (1 - kDark[2]);
  check(gain && std::abs((*gain)[0] / r - 1) < 0.02 && std::abs((*gain)[2] / b - 1) < 0.02,
        "measures the scanner's light and not the room's, red off by", gain ? (*gain)[0] / r - 1 : 9);
  check(white_patch(raw(white, 0.6, room, true)).check == WhiteCheck::NotPlain, "a printed surface won't do");
  check(white_patch(raw(white, 1.5, none)).check == WhiteCheck::TooBright, "nor one that is too bright");
  check(white_patch(raw(white, 0.05, none)).check == WhiteCheck::TooDark, "nor one that is too dark");
  check(!white_gain(lit.rgb, lit.rgb), "nor light that is not the scanner's");
  const cv::Vec3d red(0.7, 0.12, 0.1);
  check(!white_gain(white_patch(raw(red, 0.8, none)).rgb, white_patch(raw(red, 0, none)).rgb), "nor a red surface");
}

int process_id() {
#ifdef _WIN32
  return ::_getpid();
#else
  return ::getpid();
#endif
}

}  // namespace

int main() {
  const fs::path dir = fs::temp_directory_path() / ("einstar-color-" + std::to_string(process_id()));
  fs::create_directories(dir);
  corrects();
  files(dir);
  white_balance();
  fs::remove_all(dir);
  return failures ? 1 : 0;
}
