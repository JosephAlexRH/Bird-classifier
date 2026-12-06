#pragma once

// Darkness gate for camera-owned motion (plan A3), kept free of Arduino so the
// host test (test/firmware/dark_gate_test.cpp) can run it. Motion pauses once
// brightness stays below `limit` for `holdMs`, and resumes once it stays above
// `limit + hysteresis` for `holdMs`. A limit of 0 or less turns the gate off.
struct DarkGate {
  enum class Change { None, BecameDark, BecameLight, TurnedOff };

  bool dark = false;
  bool timing = false;
  unsigned long sinceMs = 0;

  Change update(float luma, int limit, int hysteresis, unsigned long holdMs, unsigned long nowMs) {
    if (limit <= 0) {
      const bool wasDark = dark;
      dark = false;
      timing = false;
      return wasDark ? Change::TurnedOff : Change::None;
    }
    const bool crossing = dark ? luma > static_cast<float>(limit + hysteresis)
                               : luma < static_cast<float>(limit);
    if (!crossing) {
      timing = false;
      return Change::None;
    }
    if (!timing) {
      timing = true;
      sinceMs = nowMs;
    }
    if (nowMs - sinceMs < holdMs) return Change::None;  // unsigned: survives millis() wrap
    timing = false;
    dark = !dark;
    return dark ? Change::BecameDark : Change::BecameLight;
  }
};
