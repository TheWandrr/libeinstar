// Calibrates the scanner's cameras from views of SHINING's dot board.
//
//   einstar-calibrate OUT.data_cm [--save-images DIR]     live from the scanner
//   einstar-calibrate OUT.data_cm --images DIR            from saved images
//   einstar-calibrate --white CALIB.data_cm               white balance only
//
// Live, a window shows the colour camera and a chart of the 15 views needed:
// straight on and from four sides, each from near, middle and far. Move the
// scanner (or the board) until the chart marks an empty place and hold still;
// the view is taken by itself. The lamp on the back of the scanner tells the
// same: blue = board not seen, red = have this view, green = hold still.
// Enter finishes early with at least 10 views, q or Esc gives up. With
// --no-preview there is no window, with --preview-to FILE.png it is drawn
// there.
//
// The result goes to OUT.data_cm, for --calib of the other tools. Nothing is
// written to the scanner. Calibration starts at the scanner's own, or --calib.
//
// --images reads frame_NNNNNN_camN.pgm as saved by --save-images, or the
// imageLeftN/imageRightN/imageTexN.bmp of EXStar's calibrate_image_read (these
// need --calib, too). --spacing-mm is the distance between dots (28).
//
// --white makes the colour camera's colours natural, for a calibration that is
// there already: lay the board on the table with its plain white back up, out
// of the sun, and hold the scanner straight above it, 30 cm (12 in) away. The
// lamp is green while it measures, which takes 2 seconds; then the scanner's
// white light goes off for a moment, to tell it from the light of the room.
// The result goes to CALIB.colour, where --calib CALIB.data_cm --natural-colours
// of the other tools finds it. It keeps the colour matrix that is there, or takes that of
// --calib, which can be EXStar's directory with ParaCCM_0.txt.
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#ifdef EINSTAR_HAS_WINDOWS
#include <opencv2/highgui.hpp>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "einstar/board.hpp"
#include "einstar/calibration.hpp"
#include "einstar/color.hpp"
#include "einstar/depth.hpp"
#include "einstar/device.hpp"

using namespace einstar;
namespace fs = std::filesystem;

namespace {

constexpr int kWidth = 1280, kHeight = 1024;
constexpr int kSides = 5, kDistances = 3;
const char* const kSideNames[kSides] = {"straight", "left", "right", "above", "below"};
const char* const kDistanceNames[kDistances] = {"near", "middle", "far"};
constexpr double kDistanceLimits[kDistances + 1] = {190, 290, 400, 600};  // mm
std::atomic<bool> g_stop{false};

using RawSet = std::array<cv::Mat, 3>;  // by stream camera

// Grey image in calibration orientation.
cv::Mat grey_image(const cv::Mat& raw, unsigned stream) {
  if (stream != 2) return to_calibration_orientation(raw, stream);
  cv::Mat grey;
  cv::cvtColor(color_in_calibration_orientation(raw), grey, cv::COLOR_BGR2GRAY);
  return grey;
}

BoardView find_in(const RawSet& set) {
  BoardView view;
  std::array<std::future<BoardImage>, 3> jobs;
  for (unsigned s = 0; s < 3; ++s)
    jobs[s] = std::async(std::launch::async, [&set, s] { return find_board(grey_image(set[s], s)); });
  for (unsigned s = 0; s < 3; ++s) view[calibration_index_for_stream(s)] = jobs[s].get();
  return view;
}

// Where the scanner is, seen from the board.
struct Place {
  double distance_mm, tilt_deg;
  int side;      // of kSideNames, -1 = between them
  int distance;  // of kDistanceNames, -1 = outside
};

std::optional<Place> place_of(const BoardView& view, const CameraModel& model, double spacing_mm) {
  const BoardImage& dots = view[kIrLeftCamera];
  if (dots.size() < 20 || view[kIrRightCamera].size() < 20) return std::nullopt;
  const auto pose = board_pose(dots, model.cameras[kIrLeftCamera].intrinsics, spacing_mm);
  if (!pose) return std::nullopt;
  // The scanner looks along the middle between its IR cameras.
  const Pose right = model.relative(kIrRightCamera, kIrLeftCamera);
  const cv::Vec3d ahead = cv::normalize(cv::Vec3d(right.R[2], right.R[5], right.R[8] + 1));
  const cv::Vec3d side = cv::normalize(cv::Vec3d(0, 1, 0).cross(ahead)), up = ahead.cross(side);
  const cv::Matx33d R = pose->get_minor<3, 3>(0, 0);
  cv::Vec3d normal(R(0, 2), R(1, 2), R(2, 2));
  if (normal.dot(ahead) > 0) normal = -normal;  // towards the scanner
  const cv::Vec4d middle = *pose * cv::Vec4d(2 * spacing_mm, 3.5 * spacing_mm, 0, 1);
  Place p;
  p.distance_mm = cv::norm(cv::Vec3d(middle[0], middle[1], middle[2]));
  p.tilt_deg = std::acos(std::min(1.0, -normal.dot(ahead))) * 180 / CV_PI;
  // Calibration images are upside down: right and down are the other way.
  const double x = -normal.dot(side), y = -normal.dot(up);
  p.side = -1;
  if (p.tilt_deg < 12) p.side = 0;
  else if (p.tilt_deg > 16 && p.tilt_deg < 55 && std::abs(x) > 1.3 * std::abs(y)) p.side = x > 0 ? 1 : 2;
  else if (p.tilt_deg > 16 && p.tilt_deg < 55 && std::abs(y) > 1.3 * std::abs(x)) p.side = y > 0 ? 3 : 4;
  p.distance = -1;
  for (int i = 0; i < kDistances; ++i)
    if (p.distance_mm >= kDistanceLimits[i] && p.distance_mm < kDistanceLimits[i + 1]) p.distance = i;
  return p;
}

// Mean movement of the dots between two images, px; large without any shared.
double movement(const BoardImage& a, const BoardImage& b) {
  double sum = 0;
  int n = 0;
  for (const BoardDot& p : a)
    for (const BoardDot& q : b)
      if (p.id == q.id) sum += cv::norm(p.center - q.center), ++n;
  return n < 12 ? 1e9 : sum / n;
}

// Decides which views to take, and draws what the window shows.
class Guide {
 public:
  Guide(const CameraModel& model, double spacing_mm) : model_(model), spacing_(spacing_mm) {}

  // True if this view is to be taken.
  bool see(const BoardView& view) {
    place_ = place_of(view, model_, spacing_);
    const double moved = movement(view[kIrLeftCamera], last_[kIrLeftCamera]);
    last_ = view;
    lamp_ = DistanceLamp::Blue;
    if (!place_) {
      hint_ = view[kIrLeftCamera].empty() && view[kIrRightCamera].empty() ? "Point the scanner at the board"
                                                                          : "Show the board to both IR cameras";
      if (view[kIrLeftCamera].empty() != view[kIrRightCamera].empty())
        hint_ = view[kIrLeftCamera].empty() ? "Left IR camera does not see the board"
                                            : "Right IR camera does not see the board";
      return false;
    }
    lamp_ = DistanceLamp::Red;
    if (place_->distance < 0) hint_ = place_->distance_mm < kDistanceLimits[0] ? "Too near: move back" : "Too far: move closer";
    else if (place_->side < 0) hint_ = place_->tilt_deg < 30 ? "Tilt more to one side" : "Tilt less, or to one side only";
    else if (taken_[place_->side][place_->distance]) hint_ = "Have this one: go to an empty box";
    else {
      lamp_ = DistanceLamp::Green;
      if (view[kColorCamera].size() < 12) hint_ = "Colour camera does not see enough of the board";
      else if (moved < kStillPx) {
        taken_[place_->side][place_->distance] = true;
        ++count_;
        hint_ = "Taken!";
        lamp_ = DistanceLamp::Red;
        return true;
      } else hint_ = "Hold still...";
    }
    return false;
  }

  int count() const { return count_; }
  bool complete() const { return count_ == kSides * kDistances; }
  DistanceLamp lamp() const { return lamp_; }
  const std::optional<Place>& place() const { return place_; }
  const std::string& hint() const { return hint_; }

  // `color`: the raw image of the colour camera, which is upright.
  cv::Mat draw(const cv::Mat& color) const {
    constexpr int kViewWidth = 960, kViewHeight = 768, kPanel = 380;
    cv::Mat out(kViewHeight, kViewWidth + kPanel, CV_8UC3, cv::Scalar(32, 32, 32)), bgr;
    cv::cvtColor(color, bgr, cv::COLOR_BayerRG2BGR);
    cv::Mat view = out(cv::Rect(0, 0, kViewWidth, kViewHeight));
    cv::resize(bgr, view, view.size(), 0, 0, cv::INTER_AREA);
    // Raw colours are greenish: make the average grey.
    const cv::Scalar mean = cv::mean(view);
    const double level = (mean[0] + mean[1] + mean[2]) / 3;
    const auto gain = [&](int c) { return std::clamp(level / std::max(mean[c], 1.0), 0.4, 3.0); };
    cv::multiply(view, cv::Scalar(gain(0), gain(1), gain(2)), view);
    const cv::Scalar green(80, 220, 80), yellow(0, 220, 255), white(240, 240, 240), grey(130, 130, 130);
    const double k = static_cast<double>(kViewWidth) / kWidth;
    for (const BoardDot& d : last_[kColorCamera]) {
      const cv::Point2d p((kWidth - 1 - d.center.x) * k, (kHeight - 1 - d.center.y) * k);
      cv::circle(view, p, std::max(5, static_cast<int>(d.diameter * k / 2 + 3)), green, 2, cv::LINE_AA);
    }
    const bool go = lamp_ == DistanceLamp::Green || hint_ == "Taken!";
    cv::rectangle(view, cv::Rect(0, 0, kViewWidth, 56), cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(view, hint_, {16, 38}, cv::FONT_HERSHEY_SIMPLEX, 1.0, go ? green : yellow, 2, cv::LINE_AA);

    const int x0 = kViewWidth + 110, y0 = 150, w = 84, h = 58;
    const auto text = [&](const std::string& s, int x, int y, double size, const cv::Scalar& c) {
      cv::putText(out, s, {x, y}, cv::FONT_HERSHEY_SIMPLEX, size, c, 1, cv::LINE_AA);
    };
    text("Views " + std::to_string(count_) + " of " + std::to_string(kSides * kDistances), kViewWidth + 20, 45, 0.9, white);
    text("Scanner looks at the board from", kViewWidth + 20, 85, 0.55, grey);
    for (int d = 0; d < kDistances; ++d) text(kDistanceNames[d], x0 + d * w + 12, y0 - 14, 0.55, white);
    for (int s = 0; s < kSides; ++s) {
      text(kSideNames[s], kViewWidth + 20, y0 + s * h + 34, 0.6, white);
      for (int d = 0; d < kDistances; ++d) {
        const cv::Rect box(x0 + d * w, y0 + s * h, w - 8, h - 8);
        cv::rectangle(out, box, taken_[s][d] ? cv::Scalar(60, 150, 60) : cv::Scalar(60, 60, 60), cv::FILLED);
        if (place_ && place_->side == s && place_->distance == d) cv::rectangle(out, box, yellow, 3);
      }
    }
    const int y1 = y0 + kSides * h + 40;
    if (place_) {
      char line[64];
      std::snprintf(line, sizeof line, "%.0f mm (%.1f in), tilted %.0f deg", place_->distance_mm,
                    place_->distance_mm / 25.4, place_->tilt_deg);
      text(line, kViewWidth + 20, y1, 0.6, white);
    }
    text("Yellow: where you are. Green: taken.", kViewWidth + 20, y1 + 40, 0.5, grey);
    text("Enter: finish (10 views or more)", kViewWidth + 20, y1 + 66, 0.5, grey);
    text("q: give up", kViewWidth + 20, y1 + 92, 0.5, grey);
    return out;
  }

 private:
  // Per set of images: slower than a steady hand, so that the colour image,
  // taken a moment after the IR pair, still fits.
  static constexpr double kStillPx = 1.5;
  const CameraModel& model_;
  double spacing_;
  bool taken_[kSides][kDistances] = {};
  int count_ = 0;
  BoardView last_;
  std::optional<Place> place_;
  std::string hint_ = "Point the scanner at the board";
  DistanceLamp lamp_ = DistanceLamp::Blue;
};

// Keeps the board's surface at a middle grey; without a board tries a range.
class BoardExposure {
 public:
  explicit BoardExposure(std::uint32_t start_us) : us_(start_us) {}
  // New exposure to set, if any. `grey` and `dots` in the same orientation.
  std::optional<std::uint32_t> update(const cv::Mat& grey, const BoardImage& dots) {
    if (wait_ > 0) {  // images still from before the last change
      --wait_;
      return std::nullopt;
    }
    std::uint32_t next = us_;
    if (dots.empty()) {
      if (++missed_ < 6) return std::nullopt;
      missed_ = 0;
      next = us_ * 2 > kMost ? kLeast * 2 : us_ * 2;
    } else {
      missed_ = 0;
      cv::Rect2d box(dots[0].center, cv::Size2d(1, 1));
      for (const BoardDot& d : dots) box |= cv::Rect2d(d.center, cv::Size2d(1, 1));
      const cv::Mat part = grey(cv::Rect(box) & cv::Rect(0, 0, grey.cols, grey.rows));
      std::vector<std::uint8_t> v;
      for (int y = 0; y < part.rows; y += 4)
        for (int x = 0; x < part.cols; x += 4) v.push_back(part.at<std::uint8_t>(y, x));
      std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() / 2), v.end());
      const double level = std::max<double>(v[v.size() / 2], 5);
      if (level > 60 && level < 130) return std::nullopt;
      next = static_cast<std::uint32_t>(std::clamp(us_ * 90 / level, double{kLeast}, double{kMost}));
    }
    if (next == us_) return std::nullopt;
    wait_ = 2;
    return us_ = next;
  }

 private:
  static constexpr std::uint32_t kLeast = 200, kMost = 8000;
  std::uint32_t us_;
  int wait_ = 0, missed_ = 0;
};

void save_set(const fs::path& dir, const RawSet& set, int n) {
  for (int s = 0; s < 3; ++s) {
    char name[64];
    std::snprintf(name, sizeof name, "frame_%06d_cam%d.pgm", n, s);
    if (!cv::imwrite((dir / name).string(), set[static_cast<std::size_t>(s)]))
      std::fprintf(stderr, "cannot write %s\n", (dir / name).string().c_str());
  }
}

struct Options {
  std::string out, calib, images, save, preview_to;
  double spacing_mm = kBoardSpacingMm;
  bool window = true, white = false;
};

// The newest images of the three cameras that belong together.
class ImageSets {
 public:
  void add(const Frame& f) {
    const auto cam = f.info.camera_index();
    if (!cam) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (f.info.frame_id != id_) collecting_ = {}, id_ = f.info.frame_id;
    collecting_[*cam] = cv::Mat(kHeight, kWidth, CV_8UC1, const_cast<std::uint8_t*>(f.data.data())).clone();
    if (std::any_of(collecting_.begin(), collecting_.end(), [](const cv::Mat& i) { return i.empty(); })) return;
    latest_ = std::move(collecting_);  // older ones are dropped
    collecting_ = {};
    ready_.notify_one();
  }
  // Nothing after 10 s without images, or if the program is to stop.
  std::optional<RawSet> next() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (int i = 0; i < 50 && !g_stop; ++i)
      if (ready_.wait_for(lock, std::chrono::milliseconds(200), [&] { return latest_.has_value(); }))
        return std::exchange(latest_, std::nullopt);
    if (!g_stop) std::fprintf(stderr, "no images from the scanner for 10 s\n");
    return std::nullopt;
  }

 private:
  std::mutex mutex_;
  std::condition_variable ready_;
  RawSet collecting_;
  std::uint32_t id_ = 0;
  std::optional<RawSet> latest_;
};

// Shows a picture in a window, or writes it to --preview-to; the key pressed.
class Screen {
 public:
  explicit Screen(const Options& o) : to_(o.preview_to), window_(o.window) {}
  int show(const std::function<cv::Mat()>& draw) {
    if (!to_.empty()) cv::imwrite(to_, draw());
#ifdef EINSTAR_HAS_WINDOWS
    if (window_) try {
      static const char* const kTitle = "Einstar calibration";
      cv::imshow(kTitle, draw());
      const int key = cv::waitKey(1) & 0xff;
      return cv::getWindowProperty(kTitle, cv::WND_PROP_VISIBLE) < 1 ? 'q' : key;
    } catch (const cv::Exception& e) {
      std::fprintf(stderr, "no window (%s); the lamp shows what to do\n", e.what());
      window_ = false;
    }
#endif
    return 0;
  }

 private:
  std::string to_;
  [[maybe_unused]] bool window_;
};

// Views from the scanner; empty if given up.
std::vector<BoardView> capture(Device& dev, const CameraModel& model, const Options& o) {
  ImageSets sets;
  auto stream = dev.start_stream([&](Frame&& f) { sets.add(f); }, static_cast<std::size_t>(kWidth) * kHeight);
  if (!stream) {
    std::fprintf(stderr, "stream failed: %s\n", stream.error().message.c_str());
    return {};
  }
  ScanSettings settings;
  settings.laser_percent = 0;  // the dots without the speckle
  settings.ir_exposure_us = settings.color_exposure_us = 2000;
  bool lamp_works = true;
  std::optional<DistanceLamp> lamp;
  const auto show_lamp = [&](DistanceLamp l) {
    if (lamp_works && lamp != l) lamp_works = dev.set_distance_lamp(l).ok(), lamp = l;
  };
  std::vector<BoardView> views;
  bool give_up = false;
  const auto on = dev.apply(settings);
  const auto started = on ? dev.start_scanning(settings) : on;
  if (!started) {
    std::fprintf(stderr, "starting the cameras failed: %s\n", started.error().message.c_str());
    give_up = true;
  }
  Guide guide(model, o.spacing_mm);
  BoardExposure ir(settings.ir_exposure_us), color(settings.color_exposure_us);
  std::string said;
  Screen screen(o);
  while (!give_up && !g_stop && !guide.complete()) {
    const auto next = sets.next();
    if (!next) {
      give_up = true;
      break;
    }
    const RawSet& set = *next;
    const BoardView view = find_in(set);
    if (guide.see(view)) {
      if (!o.save.empty()) save_set(o.save, set, static_cast<int>(views.size()));
      views.push_back(view);
      std::printf("view %d of %d: %s, %.0f mm, tilted %.0f deg; dots colour %zu, IR %zu and %zu\n", guide.count(),
                  kSides * kDistances, kSideNames[guide.place()->side], guide.place()->distance_mm,
                  guide.place()->tilt_deg, view[0].size(), view[1].size(), view[2].size());
    } else if (guide.hint() != said) {
      std::printf("%s\n", guide.hint().c_str());
    }
    said = guide.hint();
    show_lamp(guide.lamp());
    // Stream 1 is the left IR camera. Both get the same exposure.
    const unsigned stream_left = 1;
    if (const auto us = ir.update(grey_image(set[stream_left], stream_left), view[kIrLeftCamera])) {
      if (!dev.set_exposure_us(0, *us) || !dev.set_exposure_us(1, *us)) std::fprintf(stderr, "cannot set the exposure\n");
    }
    if (const auto us = color.update(grey_image(set[2], 2), view[kColorCamera]))
      if (!dev.set_exposure_us(2, *us)) std::fprintf(stderr, "cannot set the exposure\n");
    const int key = screen.show([&] { return guide.draw(set[2]); });
    if (key == 'q' || key == 27) give_up = true;
    if ((key == '\r' || key == '\n') && guide.count() >= 10) break;
  }
  dev.stop_scanning();
  dev.lights_off();
  show_lamp(DistanceLamp::Off);
  dev.stop_stream();
  if (give_up || g_stop) return {};
  return views;
}

// White balance: a plain white surface with the scanner's light, and without.
int white_balance(Device& dev, const Options& o) {
  auto c = load_color_correction(o.calib.empty() ? o.out : o.calib);
  if (!c && !o.calib.empty()) {
    std::fprintf(stderr, "%s holds no colour correction\n", o.calib.c_str());
    return 1;
  }
  if (!c) c = ColorCorrection{};
  ImageSets sets;
  auto stream = dev.start_stream([&](Frame&& f) { sets.add(f); }, static_cast<std::size_t>(kWidth) * kHeight);
  if (!stream) {
    std::fprintf(stderr, "stream failed: %s\n", stream.error().message.c_str());
    return 1;
  }
  ScanSettings settings;  // the white light as when scanning
  settings.laser_percent = 0;
  std::uint32_t exposure = settings.color_exposure_us;
  const auto applied = dev.apply(settings);
  const auto started = applied ? dev.start_scanning(settings) : applied;
  if (!started) std::fprintf(stderr, "starting the cameras failed: %s\n", started.error().message.c_str());
  std::printf("Hold the scanner straight above the plain white back of the board, 300 mm (12 in) away.\n");

  constexpr int kImages = 6, kSettle = 4;  // kSettle: images from before a change of the light or the exposure
  Screen screen(o);
  std::optional<DistanceLamp> lamp;
  std::string hint = "Hold the scanner above the white back of the board", said;
  bool lights = true, done = false;
  int wait = kSettle, n = 0, shown = 0;
  cv::Vec3d sum, lit;
  bool give_up = !started.ok();
  while (!give_up && !g_stop && shown < 15) {
    const auto set = sets.next();
    if (!set) break;
    const cv::Mat& raw = (*set)[2];
    if (done) ++shown;  // the new colours, for a moment
    else if (wait > 0) --wait;
    else if (const WhitePatch p = white_patch(raw); lights) {
      const double level = std::max({p.rgb[0], p.rgb[1], p.rgb[2]});
      const auto next = static_cast<std::uint32_t>(std::clamp(exposure * 140 / std::max(level, 10.), 200., 10000.));
      if (p.check == WhiteCheck::Ok) {
        hint = "Hold still...";
        sum += p.rgb;
        if (++n == kImages) {
          lit = sum / n, sum = {}, n = 0, wait = kSettle, lights = false;
          if (!dev.set_strobe_brightness(1, 0)) give_up = true;
        }
      } else {
        sum = {}, n = 0;
        if (p.check == WhiteCheck::NotPlain) hint = "Something else is in the box: only white should be";
        else {
          hint = p.check == WhiteCheck::TooDark ? "Too dark: move closer" : "Too bright: move away";
          if (next != exposure) {
            exposure = next, wait = kSettle, hint = "Hold the scanner above the white back of the board";
            if (!dev.set_exposure_us(2, exposure)) give_up = true;
          }
        }
      }
    } else {
      sum += p.rgb;
      if (++n == kImages) {
        const auto gain = white_gain(lit, sum / n);
        sum = {}, n = 0, wait = kSettle, lights = true;
        if (!dev.set_strobe_brightness(1, settings.strobe_route1)) give_up = true;
        if (gain) {
          c->gain = *gain, done = true, hint = "Done: these are the colours now";
        } else hint = "Too much other light, or not white: try again";
      }
    }
    const DistanceLamp l = done || !lights || n > 0 ? DistanceLamp::Green : DistanceLamp::Blue;
    if (lamp != l && dev.set_distance_lamp(l).ok()) lamp = l;
    if (hint != said) std::printf("%s\n", hint.c_str()), said = hint;
    const int key = screen.show([&] {
      cv::Mat bgr;
      cv::cvtColor(raw, bgr, cv::COLOR_BayerRG2BGR);
      bgr = c->apply(bgr);
      const cv::Scalar color = lamp == DistanceLamp::Green ? cv::Scalar(80, 220, 80) : cv::Scalar(0, 220, 255);
      cv::rectangle(bgr, white_area(bgr.size()), color, 4);
      cv::Mat view;
      cv::resize(bgr, view, {960, 768}, 0, 0, cv::INTER_AREA);
      cv::rectangle(view, cv::Rect(0, 0, view.cols, 56), cv::Scalar(0, 0, 0), cv::FILLED);
      cv::putText(view, hint, {16, 38}, cv::FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv::LINE_AA);
      return view;
    });
    if (key == 'q' || key == 27) break;
  }
  dev.stop_scanning();
  dev.lights_off();
  (void)dev.set_distance_lamp(DistanceLamp::Off);
  dev.stop_stream();
  if (!done) {
    std::printf("no white balance: nothing was written\n");
    return 1;
  }
  const std::string to = color_correction_path(o.out);
  if (!save_color_correction(to, *c)) {
    std::fprintf(stderr, "cannot write %s\n", to.c_str());
    return 1;
  }
  std::printf("white balance: red x %.2f, blue x %.2f; wrote %s, which --calib %s --natural-colours uses\n", c->gain[0], c->gain[2], to.c_str(),
              o.out.c_str());
  return 0;
}

std::vector<BoardView> read_images(const fs::path& dir) {
  const auto read = [&](const std::string& name) {
    const fs::path p = dir / name;
    return fs::exists(p) ? cv::imread(p.string(), cv::IMREAD_GRAYSCALE) : cv::Mat();
  };
  std::vector<BoardView> views;
  for (int n = 0; n < 1000; ++n) {
    RawSet raw;
    BoardView view;
    bool any = false;
    for (unsigned s = 0; s < 3; ++s) {
      char name[64];
      std::snprintf(name, sizeof name, "frame_%06d_cam%u.pgm", n, s);
      raw[s] = read(name);
      if (raw[s].empty()) continue;
      view[calibration_index_for_stream(s)] = find_board(grey_image(raw[s], s));
      any = true;
    }
    static const char* const kExstar[3] = {"Tex", "Left", "Right"};  // in calibration orientation
    for (unsigned c = 0; c < 3 && !any; ++c) {
      const cv::Mat i = read("image" + std::string(kExstar[c]) + std::to_string(n) + ".bmp");
      if (!i.empty()) view[c] = find_board(i);
    }
    if (std::any_of(view.begin(), view.end(), [](const BoardImage& i) { return !i.empty(); })) {
      std::printf("image set %d: dots colour %zu, IR %zu and %zu\n", n, view[0].size(), view[1].size(), view[2].size());
      views.push_back(view);
    }
  }
  return views;
}

int calibrate(const std::vector<BoardView>& views, const CameraModel& start, const Options& o) {
  const auto result = calibrate_from_board(views, start, o.spacing_mm);
  if (!result) {
    std::fprintf(stderr, "calibration failed: %zu views, at least 6 that both IR cameras see are needed\n", views.size());
    return 1;
  }
  std::printf("dots fit to %.3f px (colour), %.3f and %.3f px (IR)\n", result->rms_px[kColorCamera],
              result->rms_px[kIrLeftCamera], result->rms_px[kIrRightCamera]);
  for (const double z : {200.0, 400.0, 600.0}) {
    const DistanceChange d = distance_change(start, result->model, z);
    std::printf("at %.0f mm: distances change by %+.2f mm (up to %.2f mm), IR rows were %.2f px apart\n", z, d.mean_mm,
                d.largest_mm, std::abs(d.row_px));
  }
  // How sure this is: two calibrations with half of the views each.
  std::array<std::vector<BoardView>, 2> half;
  for (std::size_t i = 0; i < views.size(); ++i) half[i % 2].push_back(views[i]);
  const auto a = calibrate_from_board(half[0], start, o.spacing_mm), b = calibrate_from_board(half[1], start, o.spacing_mm);
  if (a && b) {
    const DistanceChange d = distance_change(a->model, b->model, 400);
    std::printf("two halves of the views agree within %.2f mm on average at 400 mm (%.2f mm at worst)\n",
                std::abs(d.mean_mm), d.largest_mm);
  }
  if (std::max(result->rms_px[kIrLeftCamera], result->rms_px[kIrRightCamera]) > 0.2)
    std::printf("WARNING: the dots fit badly; were the images sharp and the right board used?\n");
  const auto bytes = camera_model_bytes(result->model);
  std::ofstream f(o.out, std::ios::binary);
  f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  f.close();
  if (!f) {
    std::fprintf(stderr, "cannot write %s\n", o.out.c_str());
    return 1;
  }
  std::printf("wrote %s: use it with --calib\n", o.out.c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const bool more = i + 1 < argc;
    if (a == "--calib" && more) o.calib = argv[++i];
    else if (a == "--images" && more) o.images = argv[++i];
    else if (a == "--save-images" && more) o.save = argv[++i];
    else if (a == "--preview-to" && more) o.preview_to = argv[++i], o.window = false;
    else if (a == "--spacing-mm" && more) o.spacing_mm = std::strtod(argv[++i], nullptr);
    else if (a == "--no-preview") o.window = false;
    else if (a == "--white") o.white = true;
    else if (o.out.empty() && a[0] != '-') o.out = a;
    else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }
  if (o.out.empty() || !(o.spacing_mm > 0) || (!o.images.empty() && (o.calib.empty() || o.white))) {
    std::fprintf(stderr,
                 "usage: %s OUT.data_cm [--calib FILE] [--save-images DIR] [--spacing-mm N] [--no-preview]\n"
                 "       %s OUT.data_cm --calib FILE --images DIR [--spacing-mm N]\n"
                 "       %s --white CALIB.data_cm [--calib DIR] [--no-preview]\n",
                 argv[0], argv[0], argv[0]);
    return 2;
  }
  std::error_code ec;
  if (o.white && !fs::is_regular_file(o.out)) {
    std::fprintf(stderr, "--white %s: no such calibration\n", o.out.c_str());
    return 2;
  }
  if (!o.white && fs::exists(o.out)) {
    std::fprintf(stderr, "%s exists already; choose another name\n", o.out.c_str());
    return 2;
  }
  if (const fs::path dir = fs::path(o.out).parent_path(); !dir.empty()) fs::create_directories(dir, ec);
  if (!o.save.empty()) {
    fs::create_directories(o.save, ec);
    if (!fs::is_directory(o.save) || !fs::is_empty(o.save)) {
      std::fprintf(stderr, "--save-images %s: not an empty directory\n", o.save.c_str());
      return 2;
    }
  }
  std::signal(SIGINT, [](int) { g_stop = true; });
  std::signal(SIGTERM, [](int) { g_stop = true; });

  std::unique_ptr<Device> dev;
  if (o.images.empty()) {
    OpenOptions options;
    options.allow_writes = true;  // trigger, lights and lamp (volatile settings only)
    auto opened = Device::open(std::nullopt, options);
    if (!opened) {
      std::fprintf(stderr, "open failed: %s\n", opened.error().message.c_str());
      return 1;
    }
    dev = std::move(opened.value());
  }
  if (o.white) return white_balance(*dev, o);
  std::optional<CameraModel> start;
  if (!o.calib.empty()) {
    const auto loaded = load_calibration(o.calib);
    if (!loaded.model) {
      std::fprintf(stderr, "cannot load calibration %s: %s\n", o.calib.c_str(), to_string(*loaded.error));
      return 1;
    }
    start = loaded.model;
  } else {
    auto own = dev->read_calibration();
    if (!own) {
      std::fprintf(stderr, "cannot read calibration from the scanner: %s\n", own.error().message.c_str());
      return 1;
    }
    start = own.value();
  }
  const std::vector<BoardView> views = dev ? capture(*dev, *start, o) : read_images(o.images);
  if (dev && views.empty()) {
    std::printf("stopped, nothing written\n");
    return 1;
  }
  return calibrate(views, *start, o);
}
