// Calibration from views of SHINING's dot board (the white panel supplied with
// the Einstar): 5 x 8 white dots 28 mm apart, of which three in one column are
// large, and one more large dot between two others.
#pragma once

#include <opencv2/core.hpp>

#include <array>
#include <optional>
#include <vector>

#include "einstar/calibration.hpp"

namespace einstar {

inline constexpr int kBoardDots = 41;
inline constexpr double kBoardSpacingMm = 28;

struct BoardDot {
  int id;               // 0..kBoardDots - 1, see board_point
  cv::Point2d center;   // px
  double diameter;      // px
};
using BoardImage = std::vector<BoardDot>;

// Position of a dot on the board, z = 0.
cv::Point3d board_point(int id, double spacing_mm = kBoardSpacingMm);

// The board's dots in an 8-bit grey image in calibration orientation; empty
// unless all four large dots and at least 12 dots in all are in view.
BoardImage find_board(const cv::Mat& grey);

// Rough pose of the board, board to camera (mm).
std::optional<cv::Matx44d> board_pose(const BoardImage& dots, const CameraIntrinsics& camera,
                                      double spacing_mm = kBoardSpacingMm);

// The board seen by the cameras at one moment, by calibration index
// (kColorCamera, kIrLeftCamera, kIrRightCamera); a camera may miss it.
using BoardView = std::array<BoardImage, 3>;

struct BoardCalibration {
  CameraModel model;
  std::array<double, 3> rms_px{};  // distance of the dots from where the model puts them, per camera
  std::vector<cv::Point3d> dots;                // where they are on this board: near board_point (mm)
  std::vector<cv::Matx44d> board_to_ir_left;    // of each view used (mm)
};

// Lenses and positions of all three cameras from views of the board, starting
// at a rough model such as the scanner's own. The board's dots need not be
// exactly on the grid, as long as spacing_mm is right on average. The views should cover the
// scanning distances and the whole image, with the board tilted to all sides.
// Nullopt with fewer than 6 views that both IR cameras see, or if there is no
// solution.
std::optional<BoardCalibration> calibrate_from_board(const std::vector<BoardView>& views, const CameraModel& start,
                                                     double spacing_mm = kBoardSpacingMm);

// How a distance measured by the IR pair changes from one calibration to
// another, over a grid of the left image at distance_mm.
struct DistanceChange {
  double mean_mm = 0;     // signed
  double largest_mm = 0;  // absolute
  double row_px = 0;      // mean row misalignment of the first's images under the second
};
DistanceChange distance_change(const CameraModel& from, const CameraModel& to, double distance_mm);

}  // namespace einstar
