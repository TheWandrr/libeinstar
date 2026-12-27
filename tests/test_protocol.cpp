#include <algorithm>
#include "check.hpp"
#include "einstar/exposure.hpp"
#include "einstar/protocol.hpp"

using namespace einstar;

// Byte layout taken from CEinScan10::setExposureTime (einscan10.2.0.0.dylib
// 0xb3d8..0xb41c): header word 0x00231000 at offset 1, len 5 at offset 7,
// camera mask at 8, exposure big-endian at 9..12.
TEST(set_exposure_packet_matches_vendor_layout) {
  const std::uint8_t payload[] = {camera_mask(1), 0x00, 0x00, 0x13, 0x88};  // 5000 us
  auto p = build_command(7, Opcode::SetExposure, payload);
  CHECK(p.has_value());
  const Packet expected = {7, 0x00, 0x10, 0x23, 0, 0, 0, 5, 0x02, 0x00, 0x00, 0x13, 0x88, 0, 0, 0};
  CHECK(*p == expected);
}

TEST(set_gain_packet_matches_vendor_layout) {
  const std::uint8_t payload[] = {camera_mask(2), 0x01, 0x90};  // 400
  auto p = build_command(0, Opcode::SetGain, payload);
  const Packet expected = {0, 0x00, 0x10, 0x27, 0, 0, 0, 3, 0x04, 0x01, 0x90, 0, 0, 0, 0, 0};
  CHECK(*p == expected);
}

TEST(payload_too_large_is_rejected) {
  const std::uint8_t payload[9] = {};
  CHECK(!build_command(0, Opcode::SetGain, payload).has_value());
}

TEST(camera_mask_matches_vendor_csinc) {
  // Vendor: selector = (cam == 2) ? 4 : cam + 1
  CHECK(camera_mask(0) == 1);
  CHECK(camera_mask(1) == 2);
  CHECK(camera_mask(2) == 4);
}

TEST(reply_validation_follows_interruptIO) {
  auto req = *build_command(9, Opcode::GetGain, std::array<std::uint8_t, 1>{1});
  Packet reply = req;
  reply[kOffReplyValue] = 0x00;
  reply[kOffReplyValue + 1] = 0x78;
  CHECK(!validate_reply(req, reply).has_value());
  CHECK(read_be16(reply, kOffReplyValue) == 120);

  Packet bad = reply;
  bad[kOffId] = 10;
  CHECK(validate_reply(req, bad) == ReplyError::IdMismatch);
  bad = reply;
  bad[kOffOpcode] = 0x27;
  CHECK(validate_reply(req, bad) == ReplyError::OpcodeMismatch);
  bad = reply;
  bad[kOffStatus] = 1;
  CHECK(validate_reply(req, bad) == ReplyError::DeviceStatus);
  CHECK(validate_reply(req, ByteView(reply.data(), 3)) == ReplyError::TooShort);
}

TEST(packet_ids_wrap_at_254) {
  PacketIdCounter c;
  std::uint8_t last = 0;
  for (int i = 0; i < 254; ++i) last = c.next();
  CHECK(last == 253);
  CHECK(c.next() == 0);
}

TEST(mask_roundtrip_recovers_key_from_byte1) {
  auto p = *build_command(3, Opcode::SetTriggerPeriod, std::array<std::uint8_t, 4>{0, 1, 0x5f, 0x90});
  const Packet original = p;
  for (std::uint8_t n = 0; n < 16; ++n) {
    Packet q = original;
    mask_encode(q, n);
    if (n) CHECK(q != original);
    CHECK((q[1] >> 4) == n);
    mask_decode(q);
    CHECK(q == original);
  }
}

TEST(handshake_reply_carries_shining3_marker) {
  std::array<std::uint8_t, 100> reply{};
  std::copy(kHandshakeMarker, kHandshakeMarker + 8, reply.begin() + 9);
  CHECK(is_handshake_reply(reply));
  reply[12] = 'x';
  CHECK(!is_handshake_reply(reply));
  CHECK(!is_handshake_reply(ByteView(reply.data(), 16)));
}

// Replies captured from an Einstar (firmware EinScan10_01_SC130_FX3_V2.14_FPGA_V3.7_EN).
TEST(observed_replies_decode) {
  const std::vector<std::uint8_t> width = {0x00, 0x02, 0x10, 0x16, 0, 0, 0, 0, 0x02, 0x05, 0x00};
  const std::vector<std::uint8_t> exposure = {0x00, 0x02, 0x10, 0x22, 0, 0, 0, 0, 0x04, 0x00, 0x00, 0x08, 0x88};
  const std::vector<std::uint8_t> sensors = {0x00, 0x02, 0x10, 0x51, 0, 0, 0, 0, 0x01, 0x03};
  const std::vector<std::uint8_t> serial = {0x00, 0x02, 0x00, 0x04, 0, 0, 0, 0, 0x0c, 0x12, 0x34, 0x56,
                                            0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x44, 0x00, 0x00, 0x00};
  const std::vector<std::uint8_t> name = {0x00, 0x02, 0x00, 0x01, 0, 0, 0, 0, 0x0c, 'E', 'i', 'n', 'S',
                                          'c', 'a', 'n', '1', '0', '_', '0', '1'};
  CHECK(reply_uint(width) == 1280u);
  CHECK(reply_uint(exposure) == 2184u);
  CHECK(reply_uint(sensors) == 3u);
  CHECK(reply_serial(serial) == std::string("123456789ABCDEF0"));
  CHECK(reply_string(name) == std::string("EinScan10_01"));
  CHECK(!reply_uint(serial).has_value());  // 12-byte value is not an integer
  // A length byte larger than the reply is clamped to the bytes present.
  std::vector<std::uint8_t> truncated = width;
  truncated[kOffReplyLength] = 9;
  CHECK(reply_value(truncated).size() == 2);
}

TEST(temperature_is_signed_be16_shifted_by_7) {
  Packet r{};
  write_be16(r, kOffReplyValue, 0x1900);  // 25.0 degC in LM75 encoding -> 50 half-degrees
  CHECK(decode_temperature_raw(r) == 50);
  write_be16(r, kOffReplyValue, 0xFF80);  // -0.5 degC -> -1
  CHECK(decode_temperature_raw(r) == -1);
}

TEST(only_queries_are_read_only) {
  CHECK(is_read_only(Opcode::GetExposure));
  CHECK(is_read_only(Opcode::PageRead));
  CHECK(!is_read_only(Opcode::SetExposure));
  CHECK(!is_read_only(Opcode::PageWrite));
  CHECK(!is_read_only(Opcode::SetIndication));
}

TEST(system_commands_use_group_zero) {
  auto p = build_command(5, command(SystemOpcode::FirmwareVersion));
  const Packet expected = {5, 0, 0x00, 0x05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  CHECK(*p == expected);
  Packet reply = *p;
  reply[kOffGroup] = 0x10;
  CHECK(validate_reply(*p, reply) == ReplyError::GroupMismatch);
}

TEST(wire_sizes_match_vendor_calls) {
  CHECK(wire_size(command(Opcode::SetExposure)) == 16);
  CHECK(wire_size(command(Opcode::SetTriggerSwitch)) == 10);
  CHECK(wire_size(command(Opcode::HeartBeat)) == 10);
  CHECK(wire_size(command(Opcode::SetTriggerPeriod)) == 50);
  CHECK(wire_size(command(Opcode::SetStrobeBrightness)) == 50);
  CHECK(wire_size(command(Opcode::SetLaserBrightness)) == 50);
  CHECK(wire_size(command(SystemOpcode::ProductName)) == 100);
  CHECK(wire_size(command(SystemOpcode::FirmwareVersion)) == 64);
}

TEST(reboot_and_flash_writes_are_forbidden) {
  CHECK(is_forbidden(command(SystemOpcode::Reboot)));
  CHECK(is_forbidden(command(Opcode::PageWrite)));
  CHECK(!is_forbidden(command(Opcode::SetTriggerSwitch)));
  CHECK(!is_read_only(command(SystemOpcode::Reboot)));
  CHECK(is_read_only(command(SystemOpcode::Serial)));
}

TEST(trigger_counts_pack_rgb_high_mono_low) {
  // CEinScan10::triggerSwitchIO: read splits byte >> 4 / byte & 0xF.
  CHECK(pack_trigger_counts(1, 1) == 0x11);
  CHECK(pack_trigger_counts(2, 0) == 0x02);
  CHECK(pack_trigger_counts(0, 3) == 0x30);
  CHECK(unpack_trigger_counts(0x21) == std::make_pair(1u, 2u));
}

TEST(reply_string_stops_at_nul) {
  std::array<std::uint8_t, 64> reply{};
  const char fw[] = "EinScan10_01_SC130_FX3_V2.14_FPGA_V3.7_EN";
  std::copy(std::begin(fw), std::end(fw), reply.begin() + kOffReplyValue);
  reply[kOffReplyLength] = sizeof fw;
  CHECK(reply_string(reply) == std::string(fw));
  CHECK(!reply_string(ByteView(reply.data(), 9)).has_value());
}

TEST(auto_exposure_shortens_on_saturation_and_lengthens_when_dark) {
  const AutoExposure ae;
  std::vector<std::uint8_t> bright(10000, 255), dark(10000, 20), fine(10000, 220), dim(10000, 150);
  CHECK(ae.update(bright, 4000) == 2800u);
  CHECK(ae.update(dark, 1000) == 1250u);
  CHECK(!ae.update(fine, 1000).has_value());
  CHECK(ae.update(dim, 1000) == 1211u);        // half of the log correction: sqrt(220 / 150)
  CHECK(!ae.update(bright, 200).has_value());  // already at the minimum
  CHECK(ae.update(dark, 5900) == 6000u);       // clamped to the maximum
}

TEST(auto_exposure_pair_follows_the_brighter_view) {
  const AutoExposure ae;
  std::vector<std::uint8_t> in_band(10000, 220), dim(10000, 150), clipped(10000, 255);
  CHECK(!ae.update(in_band, dim, 2000).has_value());  // the dimmer view must not lengthen
  CHECK(!ae.update(dim, in_band, 2000).has_value());
  CHECK(ae.update(clipped, dim, 2000) == 1400u);       // either view clipping shortens
  CHECK(ae.update(dim, dim, 1000) == 1211u);           // both dim: lengthen
}

TEST(auto_exposure_for_dark_and_for_shiny_things) {
  // A dark object that fills 85 % of the picture, and white paper around it.
  std::vector<std::uint8_t> image(10000, 60);
  for (std::size_t i = 0; i < image.size(); i += 7) image[i] = 220;
  const AutoExposure normal(*exposure_for("normal")), bright(*exposure_for("bright")), dim(*exposure_for("dim"));
  CHECK(!normal.update(image, 1000).has_value());
  CHECK(bright.update(image, 1000) == 1250u);  // for the object, whatever the paper does
  CHECK(dim.update(image, 1000) == 769u);
  CHECK(!exposure_for("purple").has_value());
}

// An infrared image of 1280 x 1024: dark, with a speckled square surface and small round
// markers, all as bright as `exposure` makes them.
static std::vector<std::uint8_t> small_object(double exposure, std::size_t side, int markers) {
  std::vector<std::uint8_t> image(1280 * 1024, 10);
  const auto lit = [&](double per_us) { return static_cast<std::uint8_t>(std::min(255.0, 10 + per_us * exposure)); };
  for (std::size_t y = 0; y < side; ++y)
    for (std::size_t x = 0; x < side; ++x)
      image[(400 + y) * 1280 + 500 + x] = lit(0.03 + 0.05 * static_cast<double>((x * 7 + y * 13) % 17) / 16);
  for (int m = 0; m < markers; ++m)
    for (std::size_t y = 0; y < 16; ++y)
      for (std::size_t x = 0; x < 16; ++x) image[(100 + y) * 1280 + 40 + 90 * static_cast<std::size_t>(m) + x] = lit(1.0);
  return image;
}

TEST(auto_exposure_for_an_object_that_fills_little_of_the_image) {
  const AutoExposure normal, object(*exposure_for("object"));
  // The surface fills 0.8 % of the image: at 5000 us much of it is saturated.
  const auto image = small_object(5000, 100, 0);
  CHECK(std::count(image.begin(), image.end(), 255) > 2000);
  CHECK(normal.update(image, 5000) > 5000u);  // sees the dark background
  CHECK(object.update(image, 5000) < 5000u);
  // Markers alone say nothing, however bright: as with the whole image.
  CHECK(object.update(small_object(3000, 0, 12), 3000) == normal.update(small_object(3000, 0, 12), 3000));
  // It settles from either side, with the surface bright but not saturated, markers or not.
  for (std::uint32_t start : {300u, 6000u})
    for (int markers : {0, 12}) {
      std::uint32_t us = start;
      int steps = 0;
      for (; steps < 30; ++steps) {
        const auto next = object.update(small_object(us, 160, markers), us);
        if (!next) break;
        us = *next;
      }
      CHECK(steps < 20);
      CHECK(us > 2000 && us < 4000);
    }
  // Images too small for a tile, or empty ones, do no harm.
  CHECK(!object.update(std::vector<std::uint8_t>(100, 220), 1000).has_value());
  CHECK(!object.update(std::vector<std::uint8_t>(), 1000).has_value());
}

TEST(light_levels_by_name_or_as_exposures) {
  CHECK(light_levels("normal")->controls.size() == 1 && light_levels("normal")->fixed_us.empty());
  CHECK(light_levels("both")->controls.size() == 2);
  CHECK(light_levels("1500")->fixed_us == std::vector<std::uint32_t>({1500}));
  CHECK(light_levels("1500,6000")->fixed_us == std::vector<std::uint32_t>({1500, 6000}));
  for (const char* wrong : {"", "purple", "1500,", ",1500", "1500;6000", "100", "7000", "-5", "1500 ", "300,300,300,300,300,300,300,300,300"})
    CHECK(!light_levels(wrong).has_value());
}

TEST(one_light_level_is_the_plain_control) {
  const AutoExposure plain;
  ExposureTurns turns(*light_levels("normal"), 4000);
  std::uint32_t us = 4000;
  for (int i = 0; i < 40; ++i) {
    const std::vector<std::uint8_t> image(10000, static_cast<std::uint8_t>(std::min(255.0, 10 + 0.09 * us)));
    const auto wanted = plain.update(image, image, us);
    CHECK(turns.after(image, image) == wanted);
    if (wanted) us = *wanted;
  }
}

TEST(fixed_light_levels_take_turns) {
  ExposureTurns turns(*light_levels("1500,6000"), 4000);
  const std::vector<std::uint8_t> image(10000, 255);  // they stay as they are, whatever is seen
  std::vector<std::uint32_t> set;
  std::uint32_t us = 4000;
  for (int i = 0; i < 24; ++i) {
    if (const auto next = turns.after(image, image)) us = *next;
    set.push_back(us);
  }
  for (std::size_t i = 0; i + 8 < set.size(); ++i) CHECK(set[i] == set[i + 8]);
  CHECK(std::count(set.begin(), set.end(), 1500u) == 12);
  std::size_t shortest = 99, length = 1;
  for (std::size_t i = 1; i < set.size(); ++i) {
    if (set[i] == set[i - 1]) { ++length; continue; }
    if (i > 4) shortest = std::min(shortest, length);
    length = 1;
  }
  CHECK(shortest >= 4);  // no flicker
}

TEST(two_light_levels_settle_apart) {
  // A pale surface and a dark one, seven times darker; a new exposure shows two images late.
  ExposureTurns turns(*light_levels("both"), 4000);
  std::vector<std::uint32_t> us(3, 4000);
  std::uint32_t low = 0, high = 0;
  for (int i = 0; i < 400; ++i) {
    std::vector<std::uint8_t> image(1280 * 1024, 10);
    const double shown = us[us.size() - 3];
    for (std::size_t y = 0; y < 1024; ++y)
      for (std::size_t x = 0; x < 1280; x += 1) {
        const double speckle = 0.4 + 0.6 * static_cast<double>((x * 7 + y * 13) % 17) / 16;
        const double back = x > 900 && x < 1100 && y > 300 && y < 500 ? 0.1 : 0.014;
        image[y * 1280 + x] = static_cast<std::uint8_t>(std::min(255.0, 10 + back * speckle * shown));
      }
    const auto next = turns.after(image, image);
    us.push_back(next ? *next : us.back());
    if (i == 200) low = 99999, high = 0;
    if (i > 200) low = std::min(low, us.back()), high = std::max(high, us.back());
  }
  CHECK(low > 1500 && low < 3000);  // the pale one is bright, not saturated
  CHECK(high == 6000);
}

// Closed loop on a scanned object against a dark background, with a new
// exposure only visible after a delay (as on hardware): the exposure must
// settle and then stop changing, since every change blinks the light.
TEST(auto_exposure_settles_with_delayed_response) {
  const AutoExposure ae;
  std::vector<double> reflectance(20000);
  for (std::size_t i = 0; i < reflectance.size(); ++i)
    reflectance[i] = i % 10 == 0 ? 0.08 + 0.04 * ((i * 7919) % 13) / 13.0  // bright speckled object, 10%
                                 : 0.004;                                    // dark background
  // The right view sees the speckle ~35% dimmer, as measured on hardware.
  for (double right_gain : {1.0, 0.74})
    for (int delay : {1, 2}) {
      std::vector<std::uint32_t> applied(80, 4000);
      std::uint32_t current = 4000;
      int late_changes = 0;
      for (int frame = 0; frame < 80; ++frame) {
        const std::uint32_t seen = applied[std::max(0, frame - delay)];
        std::vector<std::uint8_t> left(reflectance.size()), right(reflectance.size());
        for (std::size_t i = 0; i < left.size(); ++i) {
          left[i] = static_cast<std::uint8_t>(std::min(255.0, reflectance[i] * seen));
          right[i] = static_cast<std::uint8_t>(std::min(255.0, reflectance[i] * seen * right_gain));
        }
        if (auto next = ae.update(left, right, current)) {
          current = *next;
          if (frame >= 40) ++late_changes;
        }
        applied[frame] = current;
      }
      CHECK(late_changes == 0);
      CHECK(current > 1300 && current < 2300);  // brighter view's speckle near the target of 220
    }
}
