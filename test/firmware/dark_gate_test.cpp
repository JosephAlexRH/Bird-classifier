// Host test for include/dark_gate.h (plan A3 darkness gate).
#include <cstdio>

#include "dark_gate.h"

static int failures = 0;
#define CHECK(condition)                                                     \
  do {                                                                       \
    if (!(condition)) {                                                      \
      std::printf("FAIL line %d: %s\n", __LINE__, #condition);               \
      ++failures;                                                            \
    }                                                                        \
  } while (0)

using Change = DarkGate::Change;
static const int kLimit = 40, kHyst = 8;
static const unsigned long kHold = 30000;

int main() {
  {  // Darkness must last the whole hold before motion pauses.
    DarkGate gate;
    CHECK(gate.update(30, kLimit, kHyst, kHold, 1000) == Change::None);
    CHECK(gate.update(30, kLimit, kHyst, kHold, 30999) == Change::None);
    CHECK(!gate.dark);
    CHECK(gate.update(30, kLimit, kHyst, kHold, 31000) == Change::BecameDark);
    CHECK(gate.dark);
  }
  {  // A bright frame in between restarts the timer (cloud, upload-pause frame).
    DarkGate gate;
    gate.update(30, kLimit, kHyst, kHold, 0);
    gate.update(60, kLimit, kHyst, kHold, 20000);
    CHECK(gate.update(30, kLimit, kHyst, kHold, 40000) == Change::None);
    CHECK(gate.update(30, kLimit, kHyst, kHold, 69999) == Change::None);
    CHECK(gate.update(30, kLimit, kHyst, kHold, 70000) == Change::BecameDark);
  }
  {  // Resuming needs brightness above limit + hysteresis for the hold.
    DarkGate gate;
    gate.update(30, kLimit, kHyst, kHold, 0);
    gate.update(30, kLimit, kHyst, kHold, kHold);
    CHECK(gate.dark);
    CHECK(gate.update(45, kLimit, kHyst, kHold, 40000) == Change::None);  // inside the band
    CHECK(gate.update(45, kLimit, kHyst, kHold, 90000) == Change::None);
    CHECK(gate.dark);
    CHECK(gate.update(49, kLimit, kHyst, kHold, 100000) == Change::None);
    CHECK(gate.update(49, kLimit, kHyst, kHold, 130000) == Change::BecameLight);
    CHECK(!gate.dark);
  }
  {  // Limit 0 turns the gate off, and says so once if it was dark.
    DarkGate gate;
    CHECK(gate.update(0, 0, kHyst, kHold, 0) == Change::None);
    gate.update(10, kLimit, kHyst, 0, 0);
    CHECK(gate.dark);
    CHECK(gate.update(10, 0, kHyst, kHold, 5) == Change::TurnedOff);
    CHECK(!gate.dark);
    CHECK(gate.update(10, 0, kHyst, kHold, 10) == Change::None);
  }
  {  // millis() wrapping past 2^32 does not break the hold.
    DarkGate gate;
    const unsigned long start = 0xFFFFFFFFUL - 10000UL;
    gate.update(30, kLimit, kHyst, kHold, start);
    CHECK(gate.update(30, kLimit, kHyst, kHold, static_cast<unsigned long>(start + 20000UL)) ==
          Change::None);
    CHECK(gate.update(30, kLimit, kHyst, kHold, static_cast<unsigned long>(start + 30000UL)) ==
          Change::BecameDark);
  }
  if (failures == 0) std::printf("dark_gate: all tests passed\n");
  return failures == 0 ? 0 : 1;
}
