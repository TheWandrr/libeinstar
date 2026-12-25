// Start, pause and finish a scan with the scanner's own button.
#pragma once

#include "einstar/device.hpp"

namespace einstar {

enum class ScanState { Ready, Scanning, Paused, Finished };

inline const char* to_string(ScanState s) {
  switch (s) {
    case ScanState::Ready: return "ready";
    case ScanState::Scanning: return "scanning";
    case ScanState::Paused: return "paused";
    default: return "finished";
  }
}

// START/STOP starts, pauses and goes on; held, it finishes. The hand that
// presses also has to keep the scanner still, so nothing depends on a double
// press: that, or a second press right after the first, counts as one.
class ScanControl {
 public:
  static constexpr double kSettle = 0.6;  // seconds in which a press can't be undone by another

  ScanState state() const { return state_; }

  // A press of START/STOP at a time in seconds; true if it changed the state.
  bool press(ButtonPress how, double now) {
    if (how == ButtonPress::None || state_ == ScanState::Finished) return false;
    if (how == ButtonPress::Held) {
      state_ = ScanState::Finished;
      return true;
    }
    const bool again = pressed_ && now - last_ < kSettle;
    pressed_ = true;
    last_ = now;
    if (again) return false;
    state_ = state_ == ScanState::Scanning ? ScanState::Paused : ScanState::Scanning;
    return true;
  }

 private:
  ScanState state_ = ScanState::Ready;
  bool pressed_ = false;
  double last_ = 0;
};

}  // namespace einstar
