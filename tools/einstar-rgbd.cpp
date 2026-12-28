// Writes RGB-D frames for reconstruction tools such as tools/einstar_fusion.py.
//
//   einstar-rgbd OUT_DIR [--calib FILE] [--seconds N]        live from the scanner
//   einstar-rgbd OUT_DIR --calib FILE --replay FRAME_DIR     einstar-probe / EINSTAR_RECORD_DIR / --save-raw captures
//
// Live scans use ScanSettings' defaults, or with --exstar-lighting EXStar's
// lighting and 3:1 trigger ratio from a V2.10 unit (ScanSettings::exstar_v210).
//
// --range close|normal|far limits the scan to 130-350, 170-600 or 400-1400 mm
// (default 130-800) and makes the distance lamp green in the middle of that.
// Depth inside is as with the default range, but found faster, as there is
// less to search. tools/einstar_fusion.py needs a --max-depth-mm to match.
//
// --light dim|normal|bright|object sets how bright the exposure control makes the
// picture for depth: bright for dark things among light ones, dim for gloss and
// metal, object for something that fills little of the picture,
// before a dark background (exposure_for). both (experimental) takes turns, a few
// frames each: object for what is pale, bright for what is dark or steep. Exposures
// in microseconds (--light 1500,6000) take turns as well, and stay as they are.
//
// Depth options (defaults as in DepthParams): --min-depth-mm N, --max-depth-mm N,
// --scale S, --single-pass (match only at stretch 1), --refine
// (DepthParams::refine), --sharp-edges (DepthParams::sharp_edges, with --refine), --row-offset PX
// (DepthParams::row_offset_px, measured on the first frames unless given) and --backend
// auto|cpu|metal|cuda-sgbm|cuda (MatchBackend; auto is metal on Apple
// silicon, cuda-sgbm in a build with EINSTAR_WITH_CUDA on an NVIDIA GPU, else
// cpu, and all three give the same depth; cuda is libSGM, which can lose
// tilted surfaces). Matching dominates
// the cost and grows with the depth window; on a memory-bound desktop
// (i7-4790K) 160-500 mm at scale 0.4 ran ~5x faster than the defaults.
//
// Each frame set becomes OUT_DIR/c_NNNNN.png (colour, BGR) and
// OUT_DIR/d_NNNNN.png (depth, uint16 in 0.1 mm, 0 = none), both at half
// resolution (640x512) in the undistorted colour camera, upright. Colours are
// as the sensor measures them, or with --natural-colours corrected (sRGB) by what
// load_color_correction finds with --calib, else by the usual white balance.
// OUT_DIR/m_NNNNN.txt lists retro-reflective markers, one "x y z" (mm) per
// line in the same upright camera frame (not with --no-markers; more of them
// with --faint-markers, DepthParams::faint_markers). OUT_DIR/intrinsics.txt holds "fx fy cx cy width height" for those images
// and is written first; OUT_DIR/done is written last. Live frames appear
// while scanning (the depth image is renamed into place last), so a reader
// can follow the directory. Live mode reads the calibration from the scanner
// unless --calib is given, keeps the IR exposure steady with AutoExposure and
// runs until Ctrl-C or --seconds. --save-raw DIR also keeps the camera images
// behind each frame (4 MB each), to make the depth again later with --replay,
// and DIR/calibration.data_cm, the calibration that goes with them.
//
// --infrared-per-colour N, with --save-raw, takes N infrared pairs for each
// colour picture. USB 2 is what limits the scanner: with fewer colour pictures
// it sends more pairs, 15.8 a second for 3 instead of 11.1. A frame is still made of
// each colour picture and the pair taken with it, so there are fewer frames, but
// the pairs in between are kept as DIR/between_TTTTTTTT_cam0.pgm and _cam1.pgm.
// T counts the scanner's triggers. DIR/triggers.txt has "frame trigger" of every
// frame, so that it is known where between two frames a pair was taken.
//
// While scanning live, OUT_DIR/light.jpg shows how the infrared light falls on
// the scene now: red where it is too bright for depth, blue where too dark.
// That is what the left camera sees. OUT_DIR/light2.jpg is the same for the
// right one, for something that hides or dazzles one of them only.
// OUT_DIR/near is there while the scanner is too near for depth, with the
// distance in mm.
// Several frames are worked on at once. When that is not fast enough for the
// scanner, the matching at the second stretch is left out while a frame waits,
// and if that does not do, frames are. OUT_DIR/pace tells how it goes: how many
// frames the scanner took since the start, how many of them were used, and how
// many of those without the second stretch.
// The lamp on the back of the scanner shows the distance to what is in the
// middle of the view: blue = move closer, green = good, red = move away
// (distance_lamp), off = no depth there.
//
// With --buttons the START/STOP button on the scanner starts, pauses and goes
// on; held, it finishes. Until it starts and while it is paused nothing is
// kept: the lamp blinks, and OUT_DIR/now_c.png and now_d.png show what the
// scanner sees. OUT_DIR/state holds ready, scanning or paused; the signal
// SIGUSR1 does the same as a press.
//
// Another program can also ask by a file, where there are no such signals (on
// Windows): OUT_DIR/ask with the word press, or stop to finish. It is removed
// when it was read.
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "einstar/calibration.hpp"
#include "einstar/color.hpp"
#include "einstar/control.hpp"
#include "einstar/depth.hpp"
#include "einstar/device.hpp"
#include "einstar/exposure.hpp"
#include "einstar/light.hpp"

using namespace einstar;
namespace fs = std::filesystem;

namespace {

constexpr int kWidth = 1280, kHeight = 1024;
std::atomic<bool> g_stop{false}, g_press{false};

// Renames a file, over one of that name. Windows refuses while another program
// reads that one, so it is tried again for a while.
void replace_file(const fs::path& from, const fs::path& to, std::error_code& ec) {
  fs::rename(from, to, ec);
#ifdef _WIN32
  for (int i = 0; ec && i < 100 && fs::exists(from); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    fs::rename(from, to, ec);
  }
#endif
}
void replace_file(const fs::path& from, const fs::path& to) {
  std::error_code ec;
  replace_file(from, to, ec);
  if (ec) throw fs::filesystem_error("cannot rename", from, to, ec);
}

// Looks for OUT_DIR/ask while it lives.
class Asked {
 public:
  explicit Asked(fs::path file) : file_(std::move(file)) {
    std::error_code ec;
    fs::remove(file_, ec);  // of an earlier run
    thread_ = std::thread([this] { watch(); });
  }
  ~Asked() {
    end_ = true;
    thread_.join();
  }

 private:
  void watch() {
    while (!end_) {
      std::string word;
      if (std::ifstream(file_) >> word) {
        if (word == "press") g_press = true;
        if (word == "stop") g_stop = true;
        std::error_code ec;
        fs::remove(file_, ec);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
  }
  fs::path file_;
  std::atomic<bool> end_{false};
  std::thread thread_;
};

// IR pair (indexed by stream camera) and the latest raw Bayer colour frame.
struct FrameSet {
  cv::Mat ir[2];
  cv::Mat color;
  long trigger = 0;
  bool keep = true;  // false: only to show what the scanner sees
};

// IR images of the calibration's left and right camera.
std::pair<cv::Mat, cv::Mat> calibration_pair(const FrameSet& s) {
  std::pair<cv::Mat, cv::Mat> out;
  for (unsigned stream = 0; stream < 2; ++stream)
    (calibration_index_for_stream(stream) == kIrLeftCamera ? out.first : out.second) =
        to_calibration_orientation(s.ir[stream], stream);
  return out;
}

// StereoDepth with the images' row offset measured on the first frames that
// allow it, or given with --row-offset. Safe to use from several threads.
class AlignedDepth {
 public:
  AlignedDepth(CameraModel model, DepthParams params, bool measure)
      : model_(std::move(model)), params_(params), settled_(!measure) {
    depth_ = std::make_shared<StereoDepth>(model_, cv::Size{kWidth, kHeight}, params_);
  }
  // For a frame with these images: measures on them first if still needed.
  std::shared_ptr<const StereoDepth> depth(const cv::Mat& left, const cv::Mat& right) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (settled_) return depth_;
    if (const auto offset = depth_->measure_row_offset(left, right)) {
      found_.push_back(*offset);
      std::vector<double> sorted = found_;
      std::sort(sorted.begin(), sorted.end());
      const double median = sorted[sorted.size() / 2];
      if (std::abs(median - params_.row_offset_px) > 0.05) {
        params_.row_offset_px = median;
        depth_ = std::make_shared<StereoDepth>(model_, cv::Size{kWidth, kHeight}, params_);
      }
      settled_ = found_.size() >= 5;
      if (settled_) std::printf("IR images line up with a row offset of %.2f px\n", params_.row_offset_px);
    } else if (++misses_ == 20 && found_.empty()) {
      std::fprintf(stderr, "cannot measure the IR images' row offset yet: too little in view; depth may be poor\n");
    }
    return depth_;
  }
  std::shared_ptr<const StereoDepth> depth() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return depth_;
  }
  bool settled() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return settled_;
  }

 private:
  mutable std::mutex mutex_;
  CameraModel model_;
  DepthParams params_;
  bool settled_;
  std::vector<double> found_;
  int misses_ = 0;
  std::shared_ptr<const StereoDepth> depth_;
};

// Median distance in the middle half of the view, 0 with too little depth.
double middle_distance(const cv::Mat& depth_mm) {
  const cv::Mat middle = depth_mm(cv::Rect(depth_mm.cols / 4, depth_mm.rows / 4, depth_mm.cols / 2, depth_mm.rows / 2));
  std::vector<float> z;
  for (int y = 0; y < middle.rows; y += 4)
    for (int x = 0; x < middle.cols; x += 4)
      if (const float d = middle.at<float>(y, x); d > 0) z.push_back(d);
  if (z.size() * 20 < middle.total() / 16) return 0;  // under 5 %
  std::nth_element(z.begin(), z.begin() + static_cast<long>(z.size() / 2), z.end());
  return z[z.size() / 2];
}

// Depth limits for --range.
struct ScanRange {
  const char* name;
  float min_mm, max_mm;     // depth limits
  double near_mm, far_mm;   // the lamp is green between these
};
constexpr ScanRange kRanges[] = {
    {"close", 130, 350, 160, 300},
    {"normal", 170, 600, 250, 500},
    {"far", 400, 1400, 500, 1100},
};

// Shows the scan distance on the scanner; gives up if the scanner refuses.
class Lamp {
 public:
  Lamp(Device& dev, const ScanRange* range) : dev_(dev), range_(range) {}
  void show(double distance_mm) {
    set(range_ ? distance_lamp(distance_mm, range_->near_mm, range_->far_mm) : distance_lamp(distance_mm));
  }
  void off() { set(DistanceLamp::Off); }

 private:
  void set(DistanceLamp lamp) {
    if (failed_ || lamp == shown_) return;
    if (auto st = dev_.set_distance_lamp(lamp); !st) {
      std::fprintf(stderr, "distance lamp not available: %s\n", st.error().message.c_str());
      failed_ = true;
    }
    shown_ = lamp;
  }
  Device& dev_;
  const ScanRange* range_;  // null: distance_lamp's own limits
  std::optional<DistanceLamp> shown_;
  bool failed_ = false;
};

// Follows the START/STOP button.
class ButtonWatch {
 public:
  ButtonWatch(Device& dev, fs::path dir) : dev_(dev), dir_(std::move(dir)) {
    dev_.read_buttons();  // forget what was pressed before
    tell();
    thread_ = std::thread([this] { follow(); });
  }
  ~ButtonWatch() {
    end_ = true;
    thread_.join();
    std::error_code ec;
    fs::remove(dir_ / "state", ec);
  }
  bool scanning() const { return state_ == ScanState::Scanning; }

 private:
  void follow() {
    int failures = 0;
    while (!end_) {
      ButtonPress how = g_press.exchange(false) ? ButtonPress::Short : ButtonPress::None;
      if (failures < 20) {
        const auto pressed = dev_.read_buttons();
        failures = pressed ? 0 : failures + 1;
        if (failures == 20) std::fprintf(stderr, "cannot read the buttons: %s\n", pressed.error().message.c_str());
        if (pressed && pressed.value().start_stop != ButtonPress::None) how = pressed.value().start_stop;
      }
      const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
      if (control_.press(how, now)) {
        state_ = control_.state();
        tell();
        if (state_ == ScanState::Finished) g_stop = true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
  }
  void tell() {
    std::ofstream(dir_ / ".state") << to_string(state_) << '\n';
    std::error_code ec;
    replace_file(dir_ / ".state", dir_ / "state", ec);
    std::printf("%s\n", to_string(state_));
    std::fflush(stdout);
  }
  Device& dev_;
  fs::path dir_;
  ScanControl control_;
  std::atomic<ScanState> state_{ScanState::Ready};
  std::atomic<bool> end_{false};
  std::thread thread_;
};

struct Written {
  bool kept = true;        // false: only shown, see --buttons
  double coverage = 0;     // share of the frame with depth
  double distance_mm = 0;  // middle_distance
};

class Writer {
 public:
  Writer(fs::path dir, AlignedDepth& depth, const std::optional<ColorCorrection>& colors, bool markers)
      : dir_(std::move(dir)), depth_(depth), colors_(colors), markers_(markers) {
    // Output is upright: the calibration frame is upside down relative to
    // the scanner's natural orientation, so the principal point mirrors.
    const cv::Mat K = depth.depth()->color_K();
    const double cx = kWidth - 1 - K.at<double>(0, 2), cy = kHeight - 1 - K.at<double>(1, 2);
    std::ofstream f(dir_ / "intrinsics.txt");
    f.precision(9);
    f << K.at<double>(0, 0) / 2 << ' ' << K.at<double>(1, 1) / 2 << ' ' << (cx + 0.5) / 2 - 0.5 << ' '
      << (cy + 0.5) / 2 - 0.5 << ' ' << kWidth / 2 << ' ' << kHeight / 2 << '\n';
  }

  // Keep light.jpg and light2.jpg up to date (see light_view).
  void show_light() { light_ = true; }
  // See StereoDepth::Hurried.
  void hurry_when(StereoDepth::Hurried hurried) { hurried_ = std::move(hurried); }
  // Also keep the camera images of every frame, in the format of --replay.
  void save_raw_to(fs::path dir) { raw_dir_ = std::move(dir); }

  // Writes frame n. Frames may be written from several threads; they appear in
  // the directory in order. A set that is not to be kept replaces the picture
  // of what the scanner sees now.
  Written write(const FrameSet& s, int n) {
    const int shown = s.keep ? -1 : shown_++;
    if (s.keep && !raw_dir_.empty()) save_raw(s, n);
    const auto pair = calibration_pair(s);
    const cv::Mat &left = pair.first, &right = pair.second;
    const auto depth = depth_.depth(left, right);
    // The colour image and the markers don't depend on the matching, which
    // takes the longest: do them meanwhile.
    auto rest = std::async(std::launch::async, [&] {
      cv::Mat c, rgb = depth->undistort_color(color_in_calibration_orientation(s.color));
      if (colors_) rgb.convertTo(rgb, CV_32F);  // dark things are only a few steps of the camera apart
      cv::resize(rgb, c, {kWidth / 2, kHeight / 2}, 0, 0, cv::INTER_AREA);
      if (colors_) c = colors_->apply(c);
      cv::rotate(c, c, cv::ROTATE_180);
      cv::imwrite((s.keep ? file("c_%05d.png", n) : file(".now_c_%05d.png", shown)).string(), c);
      // Markers in the same upright camera frame as the images (the 180
      // degree turn negates x and y).
      if (markers_ && s.keep) {
        std::ofstream markers(file("m_%05d.txt", n));
        for (const auto& p : depth->markers_in_color(left, right))
          markers << -p.x << ' ' << -p.y << ' ' << p.z << '\n';
      }
    });
    if (light_) draw_light(left, right);
    const cv::Mat depth_mm = depth->depth_in_color(left, right, hurried_);
    cv::Mat d16, d;
    depth_mm.convertTo(d16, CV_16U, 10.0);
    cv::resize(d16, d, {kWidth / 2, kHeight / 2}, 0, 0, cv::INTER_NEAREST);
    cv::rotate(d, d, cv::ROTATE_180);
    const fs::path tmp = s.keep ? file(".d_tmp_%05d.png", n) : file(".now_d_%05d.png", shown);
    cv::imwrite(tmp.string(), d);
    rest.get();
    double distance = middle_distance(depth_mm);
    if (light_) distance = too_near(distance, *depth, left, right);
    const Written w{s.keep, static_cast<double>(cv::countNonZero(depth_mm)) / static_cast<double>(depth_mm.total()), distance};
    std::unique_lock<std::mutex> lock(mutex_);
    if (!s.keep) {
      replace_file(file(".now_c_%05d.png", shown), dir_ / "now_c.png");
      replace_file(tmp, dir_ / "now_d.png");
      return w;
    }
    // The depth image completes the set, after those of all earlier frames.
    turn_.wait(lock, [&] { return n_ == n || stopped_; });
    if (stopped_) return {};
    replace_file(tmp, file("d_%05d.png", n));
    ++n_;
    turn_.notify_all();
    return w;
  }

  // After a failed write: later frames must not wait for it.
  void stop() {
    std::lock_guard<std::mutex> lock(mutex_);
    stopped_ = true;
    turn_.notify_all();
  }
  int count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return n_;
  }
  void finish() {
    std::error_code ec;
    if (drawing_.valid()) drawing_.wait();
    for (const char* name : {"now_c.png", "now_d.png", "light.jpg", "light2.jpg", "near", "pace"}) fs::remove(dir_ / name, ec);
    std::ofstream(dir_ / "done") << count() << '\n';
  }

 private:
  fs::path file(const char* pattern, int n) const {
    char name[32];
    std::snprintf(name, sizeof name, pattern, n);
    return dir_ / name;
  }

  // Without depth in the middle of the view the scanner may be too near: its
  // distance then, for the lamp and OUT_DIR/near.
  double too_near(double distance, const StereoDepth& depth, const cv::Mat& left, const cv::Mat& right) {
    const std::unique_lock<std::mutex> lock(near_mutex_, std::try_to_lock);
    if (!lock) return distance > 0 ? distance : 0;
    const auto now = std::chrono::steady_clock::now();
    const double before = near_mm_;
    if (distance > 0) near_mm_ = 0;
    else if (now - near_at_ > std::chrono::milliseconds(200)) {  // it takes a while
      near_at_ = now;
      near_mm_ = depth.near_distance(left, right).value_or(0);
    }
    std::error_code ec;
    if (near_mm_ > 0 && near_mm_ != before) {
      std::ofstream(dir_ / ".near_tmp") << near_mm_ << '\n';
      replace_file(dir_ / ".near_tmp", dir_ / "near", ec);
    } else if (near_mm_ == 0 && before > 0) {
      fs::remove(dir_ / "near", ec);
    }
    return distance > 0 ? distance : near_mm_;
  }

  // Both in calibration orientation. Now and then is enough to look at.
  // No frame waits for it.
  void draw_light(const cv::Mat& left, const cv::Mat& right) {
    const std::unique_lock<std::mutex> lock(light_mutex_, std::try_to_lock);
    const auto now = std::chrono::steady_clock::now();
    if (!lock || now - lit_ < std::chrono::milliseconds(200)) return;
    if (drawing_.valid() && drawing_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    lit_ = now;
    drawing_ = std::async(std::launch::async, [this, left, right] {
      // The left one last: when it is new, so is the other.
      for (const auto& [ir, name] : {std::pair{right, "light2.jpg"}, std::pair{left, "light.jpg"}}) {
        cv::Mat upright;
        cv::rotate(light_view(ir).picture, upright, cv::ROTATE_180);
        const fs::path tmp = dir_ / ".light_tmp.jpg";
        if (cv::imwrite(tmp.string(), upright, {cv::IMWRITE_JPEG_QUALITY, 90})) {
          std::error_code ec;
          replace_file(tmp, dir_ / name, ec);
        }
      }
    });
  }

  void save_raw(const FrameSet& s, int n) {
    for (int cam = 0; cam < 3 && !raw_failed_; ++cam) {
      char name[64];
      std::snprintf(name, sizeof name, "frame_%06d_cam%d.pgm", n, cam);
      const fs::path path = raw_dir_ / name;
      if (!cv::imwrite(path.string(), cam < 2 ? s.ir[cam] : s.color))
        if (!raw_failed_.exchange(true))
          std::fprintf(stderr, "cannot write %s: no longer saving camera images\n", path.string().c_str());
    }
  }

  mutable std::mutex mutex_;
  std::condition_variable turn_;
  bool stopped_ = false;
  fs::path dir_, raw_dir_;
  StereoDepth::Hurried hurried_;
  std::atomic<bool> raw_failed_{false};
  AlignedDepth& depth_;
  std::optional<ColorCorrection> colors_;
  bool markers_, light_ = false;
  std::mutex light_mutex_, near_mutex_;
  std::chrono::steady_clock::time_point near_at_{};
  double near_mm_ = 0;
  std::chrono::steady_clock::time_point lit_{};
  std::future<void> drawing_;
  int n_ = 0;
  std::atomic<int> shown_{0};
};

// Writes the frame sets next() returns until it returns none. next() is not
// called concurrently, but from several threads. done(coverage), if given, is
// called after each frame in the same way.
void process(Writer& writer, const std::function<std::optional<FrameSet>()>& next,
             const std::function<void(const Written&)>& done = {}) {
  // Three at a time: the GPU matches one after the other, and what is done on
  // the CPU before and after that takes about twice as long.
  constexpr int kWorkers = 3;
  std::mutex next_mutex, done_mutex;
  std::atomic<bool> failed{false};
  int taken = 0;
  auto work = [&] {
    try {
      while (!failed) {
        std::optional<FrameSet> set;
        int n;
        {
          std::lock_guard<std::mutex> lock(next_mutex);
          set = next();
          if (!set) return;
          n = set->keep ? taken++ : 0;
        }
        const Written w = writer.write(*set, n);
        std::lock_guard<std::mutex> lock(done_mutex);
        if (done && !failed) done(w);
      }
    } catch (...) {
      failed = true;
      writer.stop();
      throw;
    }
  };
  std::vector<std::future<void>> workers;
  for (int i = 0; i < kWorkers; ++i) workers.push_back(std::async(std::launch::async, work));
  for (auto& w : workers) w.wait();
  for (auto& w : workers) w.get();  // rethrows
}

int replay(Writer& writer, AlignedDepth& depth, const std::string& dir) {
  std::set<int> ids;
  for (const auto& e : fs::directory_iterator(dir)) {
    int id, cam;
    if (std::sscanf(e.path().filename().string().c_str(), "frame_%d_cam%d.pgm", &id, &cam) == 2) ids.insert(id);
  }
  // Measure the row offset first, so that it is right from the first frame on.
  for (int id : ids) {
    if (g_stop || depth.settled()) break;
    FrameSet s;
    for (int cam = 0; cam < 2; ++cam) {
      char name[64];
      std::snprintf(name, sizeof name, "/frame_%06d_cam%d.pgm", id, cam);
      s.ir[cam] = cv::imread(dir + name, cv::IMREAD_GRAYSCALE);
    }
    if (s.ir[0].empty() || s.ir[1].empty()) continue;
    const auto [left, right] = calibration_pair(s);
    depth.depth(left, right);
  }
  cv::Mat last_color;
  auto it = ids.begin();
  process(writer, [&]() -> std::optional<FrameSet> {
    while (it != ids.end() && !g_stop) {
      const int id = *it++;
      FrameSet s;
      for (int cam = 0; cam < 3; ++cam) {
        char name[64];
        std::snprintf(name, sizeof name, "/frame_%06d_cam%d.pgm", id, cam);
        cv::Mat m = cv::imread(dir + name, cv::IMREAD_GRAYSCALE);
        if (cam < 2) s.ir[cam] = m;
        else if (!m.empty()) last_color = m;
      }
      s.color = last_color;
      if (s.ir[0].empty() || s.ir[1].empty() || s.color.empty()) continue;
      return s;
    }
    return std::nullopt;
  });
  return 0;
}

// Whether the computer keeps up with the scanner: OUT_DIR/pace.
class Pace {
 public:
  // every: triggers for each picture that a frame is made of.
  explicit Pace(fs::path dir, long every = 1) : dir_(std::move(dir)), every_(every) {}
  // An image of set `id` came. Sets that were lost on the way count, too.
  void came(std::uint32_t id) {
    if (last_ && id == *last_) return;
    taken_ += last_ && id > *last_ && id - *last_ < 100 ? id - *last_ : 1;
    last_ = id;
  }
  void shortened() { ++shortened_; }
  void used() {
    ++used_;
    const auto now = std::chrono::steady_clock::now();
    if (now - told_ < std::chrono::milliseconds(300)) return;
    told_ = now;
    std::ofstream(dir_ / ".pace") << taken_ / every_ << ' ' << used_ << ' ' << shortened_ << '\n';
    std::error_code ec;
    replace_file(dir_ / ".pace", dir_ / "pace", ec);
  }
  void say() const {
    std::printf("the scanner took %ld frames; %ld were used, %ld of them without the second stretch\n", taken_ / every_,
                used_, shortened_.load());
  }

 private:
  fs::path dir_;
  long every_;
  std::optional<std::uint32_t> last_;
  std::atomic<long> taken_{0}, shortened_{0};
  long used_ = 0;
  std::chrono::steady_clock::time_point told_{};
};

// Keeps infrared pairs without a colour picture of their own, in a thread of its own.
class Between {
 public:
  explicit Between(fs::path dir) : dir_(std::move(dir)), triggers_(dir_ / "triggers.txt") {
    thread_ = std::thread([this] { save(); });
  }
  ~Between() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      end_ = true;
    }
    come_.notify_one();
    thread_.join();
    std::printf("%ld infrared pairs kept between the frames", saved_);
    if (lost_) std::printf(", %ld lost: the disk is too slow", lost_);
    std::printf("\n");
  }
  void keep(FrameSet&& set) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (waiting_.size() >= kMost) ++lost_;
    else waiting_.push_back(std::move(set));
    come_.notify_one();
  }
  // Frame n was taken at this trigger.
  void frame(int n, long trigger) { triggers_ << n << ' ' << trigger << std::endl; }

 private:
  static constexpr std::size_t kMost = 48;  // pairs in memory, 2.6 MB each
  void save() {
    std::unique_lock<std::mutex> lock(mutex_);
    while (true) {
      come_.wait(lock, [&] { return end_ || !waiting_.empty(); });
      if (waiting_.empty()) return;
      const FrameSet set = std::move(waiting_.front());
      waiting_.pop_front();
      lock.unlock();
      bool good = true;
      for (int cam = 0; cam < 2 && good; ++cam) {
        char name[64];
        std::snprintf(name, sizeof name, "between_%08ld_cam%d.pgm", set.trigger, cam);
        good = cv::imwrite((dir_ / name).string(), set.ir[cam]);
      }
      lock.lock();
      ++(good ? saved_ : lost_);
    }
  }

  fs::path dir_;
  std::ofstream triggers_;
  std::mutex mutex_;
  std::condition_variable come_;
  std::deque<FrameSet> waiting_;
  bool end_ = false;
  long saved_ = 0, lost_ = 0;
  std::thread thread_;
};

// Triggers may come as fast as this many infrared pairs per colour picture can
// be sent; the scanner leaves some out where they come faster (measured with 3).
std::uint32_t trigger_period_us(unsigned infrared_per_colour) {
  if (infrared_per_colour <= 1) return 90000;  // EXStar's
  return infrared_per_colour == 2 ? 59000 : 55000;
}

int live(Device& dev, Writer& writer, const ScanSettings& settings, const LightLevels& light, const ScanRange* range, int seconds,
         const fs::path& dir, bool with_buttons, Between* between) {
  std::optional<ButtonWatch> buttons;
  std::atomic<bool> scanning{!with_buttons};
  TriggerCount triggers;
  std::mutex m;
  std::condition_variable ready_cv;
  std::map<std::uint32_t, FrameSet> pending;
  std::deque<FrameSet> ready;
  cv::Mat last_color;
  std::uint32_t current = 0;  // set of the latest image
  int discard = 2;  // the first sets after the trigger starts are overexposed (as in CameraEinstar)
  Pace pace(dir, between ? static_cast<long>(settings.mono_triggers) : 1);
  auto s = dev.start_stream([&](Frame&& f) {
    const auto cam = f.info.camera_index();
    if (!cam) return;
    cv::Mat img = cv::Mat(kHeight, kWidth, CV_8UC1, f.data.data()).clone();
    std::lock_guard<std::mutex> lock(m);
    const auto finish = [&](std::uint32_t id, const cv::Mat& color) {
      const auto it = pending.find(id);
      if (it == pending.end() || it->second.ir[0].empty() || it->second.ir[1].empty()) return;
      it->second.color = color;
      if (discard > 0) --discard;
      else if (!color.empty()) {
        ready.push_back(std::move(it->second));
        if (ready.size() > 2) {  // keep latency low
          if (between && scanning) between->keep(std::move(ready.front()));
          ready.pop_front();
        }
        ready_cv.notify_one();
      } else if (between && scanning) {
        between->keep(std::move(it->second));
      }
      pending.erase(it);
    };
    // A set's colour image arrives after its IR pair. With fewer colour than
    // IR triggers some sets have none: they get the latest one once the next
    // set starts.
    // Or they are kept as they are, for what comes after the scan.
    if (f.info.frame_id != current) finish(current, between ? cv::Mat() : last_color);
    current = f.info.frame_id;
    if (discard == 0) pace.came(current);
    if (*cam == 2) {
      last_color = img;
      finish(current, img);
      return;
    }
    pending[current].ir[*cam] = img;
    pending[current].trigger = triggers.of(current);
    while (pending.size() > 8) pending.erase(pending.begin());
  }, static_cast<std::size_t>(kWidth) * kHeight);
  if (!s) {
    std::fprintf(stderr, "stream failed: %s\n", s.error().message.c_str());
    return 1;
  }
  Lamp lamp(dev, range);
  const auto stop = [&] {
    if (auto st = dev.stop_scanning(); !st)
      std::fprintf(stderr, "stop scanning failed: %s\n", st.error().message.c_str());
    if (auto st = dev.lights_off(); !st) std::fprintf(stderr, "lights off failed: %s\n", st.error().message.c_str());
    lamp.off();
    dev.stop_stream();
  };
  if (auto st = dev.apply(settings); !st) {
    std::fprintf(stderr, "scan settings failed: %s\n", st.error().message.c_str());
    stop();
    return 1;
  }
  if (auto st = dev.start_scanning(settings, trigger_period_us(between ? settings.mono_triggers : 1)); !st) {
    std::fprintf(stderr, "start scanning failed: %s\n", st.error().message.c_str());
    stop();
    return 1;
  }
  ExposureTurns turns(light, settings.ir_exposure_us);
  std::atomic<std::uint32_t> exposure{settings.ir_exposure_us};
  if (with_buttons) buttons.emplace(dev, dir);
  std::optional<std::chrono::steady_clock::time_point> start;  // of the first frame that is kept
  if (!buttons) start = std::chrono::steady_clock::now();
  int kept = 0;  // as process() counts them
  const auto next_set = [&]() -> std::optional<FrameSet> {
    FrameSet set;
    {
      std::unique_lock<std::mutex> lock(m);
      do {
        if (g_stop || (seconds > 0 && start && std::chrono::steady_clock::now() - *start >= std::chrono::seconds(seconds)))
          return std::nullopt;
      } while (!ready_cv.wait_for(lock, std::chrono::milliseconds(500), [&] { return !ready.empty(); }));
      set = std::move(ready.front());
      ready.pop_front();
    }
    set.keep = scanning = !buttons || buttons->scanning();
    if (set.keep && between) between->frame(kept, set.trigger);
    kept += set.keep;
    if (set.keep && !start) start = std::chrono::steady_clock::now();
    if (auto next = turns.after(ByteView(set.ir[0].data, set.ir[0].total()), ByteView(set.ir[1].data, set.ir[1].total()))) {
      if (dev.set_exposure_us(0, *next) && dev.set_exposure_us(1, *next)) exposure = *next;
    }
    return set;
  };
  writer.hurry_when([&] {
    std::lock_guard<std::mutex> lock(m);
    if (ready.empty()) return false;
    pace.shortened();
    return true;
  });
  int written = 0;
  try {
    process(writer, next_set, [&](const Written& w) {
      const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch());
      pace.used();
      if (!w.kept && ms.count() / 400 % 2) lamp.off();  // blinks: nothing is kept now
      else lamp.show(w.distance_mm);
      if (w.kept && ++written % 20 == 0)
        std::printf("frames %d, depth %.0f%%, IR exposure %u us\n", written, w.coverage * 100, exposure.load());
    });
  } catch (const std::exception& e) {
    std::fprintf(stderr, "scan failed: %s\n", e.what());
    stop();
    return 1;
  }
  stop();
  pace.say();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string out, calib_path, replay_dir, raw_dir;
  int seconds = 0;
  DepthParams params;
  ScanSettings settings;
  LightLevels light;
  const ScanRange* range = nullptr;
  std::optional<float> min_depth, max_depth;  // given on the command line
  bool markers = true, measure_rows = true, buttons = false;
  bool natural_colours = false;
  int infrared_per_colour = 1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--calib" && i + 1 < argc) calib_path = argv[++i];
    else if (a == "--replay" && i + 1 < argc) replay_dir = argv[++i];
    else if (a == "--save-raw" && i + 1 < argc) raw_dir = argv[++i];
    else if (a == "--seconds" && i + 1 < argc) seconds = std::atoi(argv[++i]);
    else if (a == "--backend" && i + 1 < argc) {
      const auto b = parse_match_backend(argv[++i]);
      if (!b) {
        std::fprintf(stderr, "unknown --backend: %s\n", argv[i]);
        return 2;
      }
      params.backend = *b;
    }
    else if (a == "--range" && i + 1 < argc) {
      const std::string name = argv[++i];
      range = std::find_if(std::begin(kRanges), std::end(kRanges), [&](const ScanRange& k) { return name == k.name; });
      if (range == std::end(kRanges)) {
        std::fprintf(stderr, "--range %s: choose close, normal or far\n", name.c_str());
        return 2;
      }
    }
    else if (a == "--light" && i + 1 < argc) {
      const auto p = light_levels(argv[++i]);
      if (!p) {
        std::fprintf(stderr, "--light %s: choose dim, normal, bright, object or both, or give exposures of 200 to 6000 us\n", argv[i]);
        return 2;
      }
      light = *p;
    }
    else if (a == "--exstar-lighting") settings = ScanSettings::exstar_v210();
    else if (a == "--infrared-per-colour" && i + 1 < argc) {
      infrared_per_colour = std::atoi(argv[++i]);
      if (infrared_per_colour < 1 || infrared_per_colour > 8) {
        std::fprintf(stderr, "--infrared-per-colour %s: 1 to 8\n", argv[i]);
        return 2;
      }
    }
    else if (a == "--no-markers") markers = false;
    else if (a == "--natural-colours") natural_colours = true;
    else if (a == "--buttons") buttons = true;
    else if (a == "--min-depth-mm" && i + 1 < argc) min_depth = std::strtof(argv[++i], nullptr);
    else if (a == "--max-depth-mm" && i + 1 < argc) max_depth = std::strtof(argv[++i], nullptr);
    else if (a == "--scale" && i + 1 < argc) params.scale = std::strtod(argv[++i], nullptr);
    else if (a == "--row-offset" && i + 1 < argc) {
      params.row_offset_px = std::strtod(argv[++i], nullptr);
      measure_rows = false;
    }
    else if (a == "--single-pass") params.stretches = {1.0};
    else if (a == "--refine") params.refine = true;
    else if (a == "--sharp-edges") params.refine = params.sharp_edges = true;
    else if (a == "--faint-markers") params.faint_markers = true;
    else if (a == "--backend" && i + 1 < argc) {
      const auto b = parse_match_backend(argv[++i]);
      if (!b) {
        std::fprintf(stderr, "unknown --backend: %s\n", argv[i]);
        return 2;
      }
      params.backend = *b;
    }
    else if (out.empty() && a[0] != '-') out = a;
    else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }
  if (out.empty() || (!replay_dir.empty() && calib_path.empty())) {
    std::fprintf(stderr,
                 "usage: %s OUT_DIR [--calib FILE] [--seconds N] [--save-raw DIR [--infrared-per-colour N]] [--exstar-lighting] [--no-markers] [--faint-markers] [--natural-colours] [--buttons] [--light dim|normal|bright|object|both|US,US,...] | OUT_DIR --calib FILE --replay FRAME_DIR\n"
                 "       depth: [--range close|normal|far] [--min-depth-mm N] [--max-depth-mm N] [--scale S] [--single-pass] [--refine] [--sharp-edges] [--row-offset PX] [--backend B]\n",
                 argv[0]);
    return 2;
  }
  if (infrared_per_colour > 1) {
    if (raw_dir.empty() || !replay_dir.empty()) {
      std::fprintf(stderr, "--infrared-per-colour needs the scanner and --save-raw: the pairs in between are only kept as they are\n");
      return 2;
    }
    settings.mono_triggers = static_cast<unsigned>(infrared_per_colour);
  }
  if (range) {
    params.min_depth_mm = range->min_mm;
    params.max_depth_mm = range->max_mm;
  }
  params.min_depth_mm = min_depth.value_or(params.min_depth_mm);
  params.max_depth_mm = max_depth.value_or(params.max_depth_mm);
  if (!(params.min_depth_mm > 0 && params.max_depth_mm > params.min_depth_mm && params.scale > 0 &&
        params.scale <= 1)) {
    std::fprintf(stderr, "need 0 < --min-depth-mm < --max-depth-mm and 0 < --scale <= 1\n");
    return 2;
  }
  if (!backend_available(params.backend)) {
    std::fprintf(stderr, "--backend %s: not available in this build or on this machine\n", to_string(params.backend));
    return 2;
  }
  std::signal(SIGINT, [](int) { g_stop = true; });
  std::signal(SIGTERM, [](int) { g_stop = true; });
#ifdef SIGUSR1
  std::signal(SIGUSR1, [](int) { g_press = true; });
#endif
#ifdef SIGBREAK
  std::signal(SIGBREAK, [](int) { g_stop = true; });
#endif

  std::unique_ptr<Device> dev;
  if (replay_dir.empty()) {
    OpenOptions options;
    options.allow_writes = true;  // scan trigger and lighting (volatile settings only)
    auto opened = Device::open(std::nullopt, options);
    if (!opened) {
      std::fprintf(stderr, "open failed: %s\n", opened.error().message.c_str());
      return 1;
    }
    dev = std::move(opened.value());
  }
  std::optional<CameraModel> model;
  if (calib_path.empty()) {
    auto from_device = dev->read_calibration();
    if (!from_device) {
      std::fprintf(stderr, "cannot read calibration from the scanner: %s\n", from_device.error().message.c_str());
      return 1;
    }
    model = from_device.value();
  } else {
    auto loaded = load_calibration(calib_path);
    if (!loaded.model) {
      std::fprintf(stderr, "cannot load calibration %s: %s\n", calib_path.c_str(), to_string(*loaded.error));
      return 1;
    }
    model = loaded.model;
  }
  std::error_code ec;
  fs::create_directories(out, ec);
  for (const auto& e : fs::directory_iterator(out)) {
    const std::string n = e.path().filename().string();
    if (n == "done" || ((n.rfind("c_", 0) == 0 || n.rfind("d_", 0) == 0) && e.path().extension() == ".png")) {
      std::fprintf(stderr, "%s already holds frames; use an empty directory\n", out.c_str());
      return 1;
    }
  }
  if (!raw_dir.empty()) {
    fs::create_directories(raw_dir, ec);
    if (!fs::is_directory(raw_dir) || !fs::is_empty(raw_dir)) {
      std::fprintf(stderr, "--save-raw %s: not an empty directory\n", raw_dir.c_str());
      return 1;
    }
    const auto bytes = camera_model_bytes(*model);
    std::ofstream(fs::path(raw_dir) / "calibration.data_cm", std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  }
  std::unique_ptr<AlignedDepth> depth;
  try {
    depth = std::make_unique<AlignedDepth>(*model, params, measure_rows);
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "depth: %s\n", e.what());
    return 2;
  }
  std::optional<ColorCorrection> colors;
  if (natural_colours) {
    colors = load_color_correction(calib_path);
    if (!colors) {
      std::printf("colours: usual white balance (einstar-calibrate --white measures this scanner's)\n");
      colors.emplace();
    }
  }
  const Asked asked(fs::path(out) / "ask");
  Writer writer(out, *depth, colors, markers);
  if (!raw_dir.empty()) writer.save_raw_to(raw_dir);
  if (dev) writer.show_light();
  std::optional<Between> between;
  if (infrared_per_colour > 1) between.emplace(raw_dir);
  const int rc = dev ? live(*dev, writer, settings, light, range, seconds, out, buttons, between ? &*between : nullptr) : replay(writer, *depth, replay_dir);
  writer.finish();
  std::printf("wrote %d frames to %s\n", writer.count(), out.c_str());
  return rc;
}
