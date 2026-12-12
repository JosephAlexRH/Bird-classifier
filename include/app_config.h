#pragma once

#include <Arduino.h>

#include "motion_regions.h"

enum class MotionOwner {
  Pi,
  Firmware,
};

constexpr uint16_t kOv2640SensorKey = 0x2642;
constexpr uint16_t kOv5640SensorKey = 0x5640;
constexpr int kMinimumCameraXclkHz = 6000000;
constexpr int kOv2640MaximumXclkHz = 24000000;
constexpr int kOv5640MaximumXclkHz = 27000000;

struct CameraSensorProfile {
  int framesize;
  int jpegQuality;
  int xclkHz;
  // Darkness gate (plan A3): motion pauses while the ROI's mean brightness
  // (0-255, 80x60 grey) stays below this. Per sensor because the tone curves
  // differ. 0 = never pause.
  int motionDarkLuma;
};

struct Config {
  char wifiSsid[33];
  char wifiPassword[65];
  int motionThreshold;
  float motionSensitivity;
  int motionCheckMs;
  bool motionEnabled;
  MotionOwner motionOwner;
  CameraSensorProfile ov2640;
  CameraSensorProfile ov5640;
  int jpegQuality;
  int framesize;
  char serverIp[16];
  int serverPort;
  bool saveBirdsToSd;
  float birdConfidenceThreshold;
  bool waitForClassification;
  int burstCount;
  int burstIntervalMs;
  bool keepReferenceAfterTrigger;
  int maxConsecutiveTriggers;
  bool bufferUploadsToSd;
  float motionRoiX;
  float motionRoiY;
  float motionRoiWidth;
  float motionRoiHeight;
  int motionExposureSettleFrames;
  float motionExposureSettleTolerance;
  float motionExposureShiftTolerance;
  int motionBlockColumns;
  int motionBlockRows;
  float motionRatioThreshold;
  int motionClipLow;
  int motionClipHigh;
  float motionMaxClippedFraction;
  int motionMinValidBlocks;
  float motionMaxChangedFraction;
  // Seconds without any frame request before the sensor is powered down (0 = never).
  int idlePowerDownS;
  // StatusLedMode (status_led.h): 0 off, 1 boot (first 5 min), 2 on.
  int statusLedMode;
  // Camera-owned motion (plan A1/A2). motionUpload=false logs triggers without
  // capturing or uploading, for shadow runs beside Pi polling.
  bool motionUpload;
  int motionRegionMinPixels;  // smallest reported blob, in 80x60 analysis pixels
  int motionRegionMergeGap;   // blobs this close (analysis px) share one box
  int motionMaxRegions;       // boxes reported per trigger, 1..kMaxMotionRegions
  // Ignore zones pushed by the hub: masked out of the trigger decision and the box finder.
  int motionExclusionCount;
  motion_regions::NormalizedRect motionExclusions[motion_regions::kMaxExclusions];
  // Wi-Fi modem sleep between beacons: saves current, but slows every upload.
  bool wifiPowerSave;
  // Power the camera down (clock off) while a captured burst uploads: the
  // running camera clock interferes with Wi-Fi on the Freenove S3.
  bool pauseCameraDuringUpload;
  // A median block brightness change beyond this fraction (either way) is a
  // lighting change, not motion: the frame becomes the background. 0 = off.
  float motionMaxGlobalShift;
  // Darkness gate timing: brightness must stay past the limit this long before
  // motion pauses or resumes, and while paused frames are checked this often.
  int motionDarkHoldS;
  int motionDarkCheckMs;
  // While dark: power the camera down between checks and put Wi-Fi in modem sleep.
  // A camera on batteries spent ~6 of its ~10.5 hours dark doing nothing (9 Dec 2026).
  bool motionDarkSleep;
  // Hub name looked up on the network (see hub_locator.h); serverIp is the fallback.
  // Keep this the last member: cfg is initialized positionally in app_config.cpp.
  char serverHost[64];
};

constexpr int kMaxBurstCount = 10;
constexpr int kMaxMotionDarkHoldS = 3600;
constexpr int kMotionDarkHysteresis = 8;  // brightness steps above the limit needed to resume
constexpr int kMaxIdlePowerDownS = 86400;
constexpr int kMaxBurstIntervalMs = 5000;
constexpr int kMaxConsecutiveTriggersLimit = 100;
constexpr int kMaxMotionBlocks = 64;
constexpr int kMaxMotionSettleFrames = 20;
constexpr int kMaxMotionRegions = motion_regions::kMaxRegions;
constexpr int kMaxMotionExclusions = motion_regions::kMaxExclusions;
constexpr int kMaxMotionRegionMinPixels = 100;
constexpr int kMaxMotionRegionMergeGap = 10;

extern Config cfg;
extern bool sdReady;

bool initializeConfigMutex();

class ConfigMutexGuard {
 public:
  ConfigMutexGuard();
  ~ConfigMutexGuard();
  bool locked() const;

 private:
  bool locked_;
};

const char *motionOwnerName(MotionOwner owner);
bool isFirmwareMotionOwner();
const CameraSensorProfile *getCameraSensorProfile(uint16_t sensorKey);
CameraSensorProfile *getMutableCameraSensorProfile(uint16_t sensorKey);
bool selectCameraSensorProfile(uint16_t sensorKey);
uint16_t getActiveCameraSensorKey();
const char *cameraSensorKeyName(uint16_t sensorKey);
int cameraSensorMaximumFramesize(uint16_t sensorKey);
int cameraSensorMaximumXclkHz(uint16_t sensorKey);
const char *configFramesizeName(int framesize);
bool parseConfigFramesize(const char *name, int &framesize);

void mountStorage();
bool isConfigStorageReady();
const char* getConfigStorageName();
bool isConfigFileHashValid();
const String& getConfigFileSha256();
void invalidateConfigFileHash();
void loadConfig();
void saveConfig();