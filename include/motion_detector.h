#pragma once

#include <Arduino.h>
#include <ArduinoJson.h>

#include "motion_regions.h"

// Everything known about one motion trigger. Uploaded frames from the trigger's
// burst carry it as the top-level "motion" object of their metadata; the
// regions describe the 80x60 analysis frame that fired the trigger, so later
// burst frames can show the subject a little further on (frame_offset_ms).
struct MotionTriggerInfo {
  uint32_t seq;            // per boot; trigger_id is "<boot_id>-<seq>"
  uint32_t triggerMs;      // millis() at the decision
  int64_t triggerUnixMs;   // 0 when the clock was not set
  bool uploadEnabled;      // false: trigger-only (shadow) mode
  int burstIndex;          // 0-based position of this JPEG in the burst, -1 if none
  int burstCount;
  uint32_t frameMs;        // millis() when this JPEG was captured
  float changedFraction;
  int changedBlocks;
  int validBlocks;
  int clippedBlocks;
  int excludedBlocks;
  float globalRatio;
  bool exposureValid;
  float exposureProduct;
  float referenceExposureProduct;
  float exposureShift;
  motion_regions::PixelRect roi;
  bool regionsAvailable;   // false if the work buffers could not be allocated
  motion_regions::Result regions;
  int exclusionCount;
  motion_regions::NormalizedRect exclusions[motion_regions::kMaxExclusions];
};

// The "motion" object in upload metadata.
void writeMotionTriggerJson(JsonObject motion, const MotionTriggerInfo &trigger);
// GET /motion-triggers: recent trigger events whose last trigger is after `since`.
String buildMotionTriggerLogJson(uint32_t since);

void checkMotion();
void armMotionDetection();
void disarmMotionDetection();
void resetMotionReference();
bool consumeMotionFlag();
bool isMotionFlagSet();
bool isReferenceFrameReady();
uint32_t getMotionEventCount();
unsigned long getLastMotionMs();
float getLastChangedFraction();
bool wasLastMotionCaptureSuccessful();
bool wasLastMotionUploadSuccessful();
bool isMotionCaptureBackoffActive();
uint32_t getMotionCaptureFailureCount();
uint32_t getConsecutiveMotionCaptureFailures();
uint32_t getMotionCameraRecoveryAttempts();
uint32_t getMotionCameraRecoverySuccesses();
unsigned long getLastMotionCaptureDurationMs();
unsigned long getLastSuccessfulMotionCaptureMs();
const char *getLastMotionCaptureOperation();
bool isMotionUploadCoolingDown();
void noteMotionUploadFailure();
int getConsecutiveMotionTriggers();
int getMotionExposureSettleCount();
bool isMotionExposureSettled();
bool isMotionExposureProductValid();
float getMotionCurrentExposureProduct();
float getMotionReferenceExposureProduct();
float getMotionLastExposureShift();
float getMotionLastGlobalRatio();
int getMotionLastValidBlocks();
int getMotionLastClippedBlocks();
int getMotionLastChangedBlocks();
const char *getMotionLastDecision();
int getMotionLastExcludedBlocks();
uint32_t getMotionLastTriggerSeq();
int getMotionLastRegionCount();
bool areMotionWorkBuffersReady();
// Darkness gate (plan A3): true while motion is paused because the scene is too dark.
bool isMotionDark();
float getMotionRoiLuma();     // mean ROI brightness of the last analysed frame, -1 before one
int activeMotionDarkLuma();   // the detected sensor's limit; 0 = gate off
void getMotionRoiPixels(int &x, int &y, int &width, int &height);