#include "motion_detector.h"

#include <Arduino.h>
#include <ArduinoJson.h>
#include <HTTPClient.h>
#include <esp_camera.h>
#include <img_converters.h>
#include <esp_heap_caps.h>
#include <memory>
#include <new>
#include <sys/time.h>

#include "app_config.h"
#include "camera_runtime.h"
#include "camera_service.h"
#include "device_health.h"
#include "device_telemetry.h"
#include "hub_locator.h"
#include "image_storage.h"
#include "upload_buffer.h"
#include "dark_gate.h"

#include <WiFi.h>

namespace {

constexpr int kMotionWidth = 80;
constexpr int kMotionHeight = 60;
constexpr int kMotionPixels = kMotionWidth * kMotionHeight;
constexpr int kMotionRgb565Bytes = kMotionPixels * 2;
constexpr unsigned long kUploadFailureCooldownMs = 15000;
constexpr unsigned long kCaptureFailureBackoffMs = 1500;
constexpr uint32_t kCameraRecoveryFailureThreshold = 3;
// A merged motion box stays within 24 analysis px (192 px at 640x480) a side,
// the hub's maximum_region_size, so each box is close to one detector crop.
constexpr int kMaxMergedRegionSpan = 24;
// Trigger-only mode has no burst to wait for, so it pauses this long per
// would-be JPEG. Keeps trigger counts and background relearning comparable
// with upload mode.
constexpr unsigned long kAssumedShotMs = 250;
// Triggers this close together are one event in the /motion-triggers log.
constexpr unsigned long kTriggerCoalesceMs = 2000;
constexpr int kTriggerLogSize = 32;
// After a new background is taken (boot, config change, relearn) the OV5640
// keeps adjusting white balance and tone for a few seconds after its exposure
// registers settle. Comparing against the first frame then fired 9-13 triggers
// in ~3 s after every boot and config post (bench test 4 Dec). For this long
// the background follows the scene instead of being compared with it.
constexpr unsigned long kReferenceWarmupMs = 3000;
// After a clock pause the sensor comes back ~30% darker and recovers over
// several seconds. Until the scene is back within this brightness of the kept
// background, frames are neither compared nor used to update it: updating
// baked the departing can into the background and fired 9 "ghost" bursts at
// its old position (bench test 4 Dec). If it never recovers, relearn.
constexpr float kPostPauseRecoveredShift = 0.05f;
constexpr unsigned long kPostPauseHoldMs = 10000;

struct TriggerEvent {
  uint32_t firstSeq;
  uint32_t lastSeq;
  uint32_t firstMs;
  uint32_t lastMs;
  int64_t firstUnixMs;
  float peakChangedFraction;
  bool uploadEnabled;
  uint8_t framesUploaded;
  uint8_t framesBuffered;
  uint16_t uploadMsMax;  // slowest successful upload in the event
  uint8_t regionCount;  // from the event's first trigger
  motion_regions::PixelRect regions[motion_regions::kMaxRegions];
  uint16_t regionPixels[motion_regions::kMaxRegions];
};

volatile bool motionFlag = false;
uint8_t referenceFrame[kMotionPixels];
uint8_t decodedMotionFrame[kMotionRgb565Bytes];
uint8_t currentFrame[kMotionPixels];  // grey copy of decodedMotionFrame
// Exclusion mask, region scratch and flood-fill queue: one block, PSRAM when present.
uint8_t *exclusionMask = nullptr;
uint8_t *regionScratch = nullptr;
uint16_t *regionQueue = nullptr;
bool workBuffersReady = false;
bool workBufferFailureLogged = false;
MotionTriggerInfo currentTrigger = {};
uint32_t lastTriggerSeq = 0;
unsigned long triggerHoldoffUntilMs = 0;
bool triggerHoldoffActive = false;
TriggerEvent triggerLog[kTriggerLogSize];
int triggerLogCount = 0;  // valid entries, oldest first from triggerLogStart
int triggerLogStart = 0;
uint32_t triggerEventsDropped = 0;
int lastExcludedBlocks = 0;
bool referenceWarmingUp = false;
bool postPauseHold = false;
unsigned long postPauseStartedMs = 0;
unsigned long referenceAcquiredMs = 0;
bool referenceFrameReady = false;
unsigned long lastUploadFailure = 0;
bool uploadCoolingDown = false;
uint32_t motionEventCount = 0;
unsigned long lastMotionMs = 0;
float lastChangedFraction = 0.0f;
bool lastMotionCaptureSuccessful = false;
bool lastMotionUploadSuccessful = false;
unsigned long lastCaptureFailureMs = 0;
unsigned long lastCaptureDurationMs = 0;
unsigned long lastSuccessfulCaptureMs = 0;
uint32_t captureFailureCount = 0;
uint32_t consecutiveCaptureFailures = 0;
uint32_t cameraRecoveryAttempts = 0;
uint32_t cameraRecoverySuccesses = 0;
const char *lastCaptureOperation = "not_started";
int consecutiveTriggers = 0;
bool exposureSettled = false;
int exposureSettleCount = 0;
float exposureSettleMinimum = 0.0f;
float exposureSettleMaximum = 0.0f;
bool currentExposureProductValid = false;
float currentExposureProduct = 0.0f;
bool referenceExposureProductValid = false;
float referenceExposureProduct = 0.0f;
float lastExposureShift = 0.0f;
float lastGlobalRatio = 1.0f;
int lastValidBlocks = 0;
int lastClippedBlocks = 0;
int lastChangedBlocks = 0;
const char *lastDecision = "not_started";
float blockRatios[kMaxMotionBlocks];
float blockReferenceMeans[kMaxMotionBlocks];
float blockCurrentMeans[kMaxMotionBlocks];

void noteCaptureFailure(const char *operation, const String &message, unsigned long startedMs) {
  lastMotionCaptureSuccessful = false;
  lastCaptureFailureMs = millis();
  lastCaptureDurationMs = lastCaptureFailureMs - startedMs;
  ++captureFailureCount;
  ++consecutiveCaptureFailures;
  lastCaptureOperation = operation;
  lastDecision = operation;
  setCameraRuntimeError(message);
  logEvent("motion: %s failed after %lu ms (%lu in a row): %s", operation,
           lastCaptureDurationMs, static_cast<unsigned long>(consecutiveCaptureFailures),
           message.c_str());
}

void noteCaptureSuccess(const char *operation, unsigned long startedMs) {
  const unsigned long now = millis();
  lastCaptureDurationMs = now - startedMs;
  lastSuccessfulCaptureMs = now;
  consecutiveCaptureFailures = 0;
  lastCaptureOperation = operation;
}

bool postFrame(const CapturedJpeg &capture, const String &metadata) {
  camera_fb_t *frameBuffer = capture.frameBuffer;
  setCameraRuntimeState(CameraRuntimeState::Uploading);
  lastMotionUploadSuccessful = false;
  HTTPClient http;
  char url[64];
  formatHubUrl(url, sizeof(url), "/upload");

  http.begin(url);
  http.addHeader("Content-Type", "image/jpeg");
  http.addHeader("X-ESP32-Camera-Metadata", metadata);
  // With wait_for_classification off the receiver stores the JPEG, queues its
  // own inference, and answers at once so the detector can re-arm sooner.
  const bool deferClassification = !cfg.waitForClassification;
  if (deferClassification) http.addHeader("X-ESP32-Classification", "deferred");
  // Keep the single-threaded web server responsive when the receiver is down.
  http.setConnectTimeout(1500);
  http.setTimeout(3000);

  const int httpCode = http.POST(frameBuffer->buf, frameBuffer->len);
  if (httpCode <= 0) {
    logEvent("upload: POST failed: %s", http.errorToString(httpCode).c_str());
    recordClassificationResult(false, false, 0.0f);
    http.end();
    return false;
  }

  Serial.printf("POST %s → %d\n", url, httpCode);
  if (httpCode < 200 || httpCode >= 300) {
    Serial.println("Upload response was not successful; image will not be saved to SD");
    recordClassificationResult(false, false, 0.0f);
    http.end();
    return false;
  }

  lastMotionUploadSuccessful = true;
  acknowledgeRegisterDumpDelivery(capture.metadata);

  if (deferClassification) {
    // No decision comes back in this mode, so there is nothing to save to SD.
    recordClassificationResult(false, false, 0.0f);
    http.end();
    return true;
  }

  JsonDocument response;
  const DeserializationError error = deserializeJson(response, http.getStream());
  if (error || !response["classification"].is<JsonObject>()) {
    Serial.printf("No valid classification in upload response%s%s\n", error ? ": " : "",
                  error ? error.c_str() : "");
    recordClassificationResult(false, false, 0.0f);
    http.end();
    return true;
  }

  const JsonObject classification = response["classification"];
  if (!classification["is_bird"].is<bool>() || !classification["confidence"].is<float>()) {
    Serial.println("Classification lacks boolean is_bird or numeric confidence");
    recordClassificationResult(false, false, 0.0f);
    http.end();
    return true;
  }

  const bool isBird = classification["is_bird"];
  const float confidence = classification["confidence"];
  recordClassificationResult(true, isBird, confidence);
  Serial.printf("Classification: is_bird=%s, confidence=%.3f\n", isBird ? "true" : "false",
                confidence);

  if (cfg.saveBirdsToSd && isBird && confidence >= cfg.birdConfidenceThreshold) {
    const char *captureId = response["capture_id"] | nullptr;
    saveBirdImage(frameBuffer, captureId);
  } else if (isBird && confidence < cfg.birdConfidenceThreshold) {
    Serial.printf("Bird confidence below SD threshold %.3f; image not saved\n",
                  cfg.birdConfidenceThreshold);
  }
  http.end();
  return true;
}

uint8_t motionPixel(int index) {
  const int byteIndex = index * 2;
  const uint16_t rgb565 = static_cast<uint16_t>(decodedMotionFrame[byteIndex]) |
                          (static_cast<uint16_t>(decodedMotionFrame[byteIndex + 1]) << 8);
  const uint8_t red = static_cast<uint8_t>(((rgb565 >> 11) & 0x1f) * 255 / 31);
  const uint8_t green = static_cast<uint8_t>(((rgb565 >> 5) & 0x3f) * 255 / 63);
  const uint8_t blue = static_cast<uint8_t>((rgb565 & 0x1f) * 255 / 31);
  return static_cast<uint8_t>((77U * red + 150U * green + 29U * blue) >> 8);
}

void fillCurrentFrame() {
  for (int index = 0; index < kMotionPixels; ++index) currentFrame[index] = motionPixel(index);
}

bool ensureWorkBuffers() {
  if (workBuffersReady) return true;
  const size_t bytes = kMotionPixels * 2 + kMotionPixels * sizeof(uint16_t);
  uint8_t *block = static_cast<uint8_t *>(heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
  if (block == nullptr) {
    block = static_cast<uint8_t *>(heap_caps_malloc(bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
  }
  if (block == nullptr) {
    if (!workBufferFailureLogged) {
      logEvent("motion: no memory for region buffers (%u bytes); exclusions and boxes off",
               static_cast<unsigned int>(bytes));
      workBufferFailureLogged = true;
    }
    return false;
  }
  exclusionMask = block;
  regionScratch = block + kMotionPixels;
  regionQueue = reinterpret_cast<uint16_t *>(block + 2 * kMotionPixels);
  workBuffersReady = true;
  return true;
}

// Rebuilt every check: 4,800 bytes and at most 8 rectangles, so it always
// matches the current config without change tracking.
const uint8_t *refreshExclusionMask() {
  if (cfg.motionExclusionCount <= 0 || !ensureWorkBuffers()) return nullptr;
  motion_regions::buildExclusionMask(cfg.motionExclusions, cfg.motionExclusionCount,
                                     exclusionMask);
  return exclusionMask;
}

int64_t currentUnixMs() {
  timeval now = {};
  gettimeofday(&now, nullptr);
  if (now.tv_sec < 1500000000) return 0;  // clock not set yet
  return static_cast<int64_t>(now.tv_sec) * 1000 + now.tv_usec / 1000;
}

void copyCurrentToReference(const ExposureGainSample &exposure) {
  memcpy(referenceFrame, currentFrame, kMotionPixels);
  referenceFrameReady = true;
  referenceExposureProductValid = exposure.valid;
  referenceExposureProduct = exposure.valid ? exposure.product : 0.0f;
}

void restartExposureSettling() {
  exposureSettled = false;
  exposureSettleCount = 0;
  exposureSettleMinimum = 0.0f;
  exposureSettleMaximum = 0.0f;
  lastDecision = "settling_exposure";
  const CameraRuntimeState state = getCameraRuntimeState();
  if (getCameraOperatingMode() == CameraOperatingMode::Motion && !isCameraStreamActive() &&
      state != CameraRuntimeState::Error && state != CameraRuntimeState::UploadCooldown) {
    setCameraRuntimeState(CameraRuntimeState::MotionArming);
  }
}

bool updateExposureSettling(const ExposureGainSample &exposure) {
  currentExposureProductValid = exposure.valid;
  currentExposureProduct = exposure.valid ? exposure.product : 0.0f;
  if (!exposure.valid) {
    restartExposureSettling();
    lastDecision = "invalid_exposure";
    return false;
  }

  if (exposureSettleCount == 0) {
    exposureSettleMinimum = exposure.product;
    exposureSettleMaximum = exposure.product;
    exposureSettleCount = 1;
  } else {
    const float candidateMinimum = min(exposureSettleMinimum, exposure.product);
    const float candidateMaximum = max(exposureSettleMaximum, exposure.product);
    const float range = candidateMaximum / candidateMinimum - 1.0f;
    if (range <= cfg.motionExposureSettleTolerance) {
      exposureSettleMinimum = candidateMinimum;
      exposureSettleMaximum = candidateMaximum;
      ++exposureSettleCount;
    } else {
      exposureSettleMinimum = exposure.product;
      exposureSettleMaximum = exposure.product;
      exposureSettleCount = 1;
    }
  }

  exposureSettled = exposureSettleCount >= cfg.motionExposureSettleFrames;
  lastDecision = exposureSettled ? "exposure_settled" : "settling_exposure";
  return exposureSettled;
}

float relativeExposureShift(float first, float second) {
  const float denominator = max(first, second);
  return denominator > 0.0f ? fabsf(first - second) / denominator : 1.0f;
}

float median(float *values, int count) {
  for (int index = 1; index < count; ++index) {
    const float value = values[index];
    int position = index;
    while (position > 0 && values[position - 1] > value) {
      values[position] = values[position - 1];
      --position;
    }
    values[position] = value;
  }
  if ((count & 1) != 0) return values[count / 2];
  return 0.5f * (values[count / 2 - 1] + values[count / 2]);
}

bool isSupportedMotionFrame(const camera_fb_t *frameBuffer) {
  if (frameBuffer == nullptr) return false;
  return (frameBuffer->width == 160 && frameBuffer->height == 120) ||
         (frameBuffer->width == 320 && frameBuffer->height == 240) ||
         (frameBuffer->width == 640 && frameBuffer->height == 480);
}

// Reads the width and height from the JPEG's own SOF header. jpg2rgb565 sizes
// its output from this header, not from frameBuffer->width/height.
bool readJpegDimensions(const uint8_t *data, size_t length, uint16_t &width, uint16_t &height) {
  if (length < 4 || data[0] != 0xff || data[1] != 0xd8) return false;
  size_t index = 2;
  while (index + 9 < length) {
    if (data[index] != 0xff) return false;
    const uint8_t marker = data[index + 1];
    if (marker == 0xff) {
      ++index;
      continue;
    }
    if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd8)) {
      index += 2;
      continue;
    }
    if (marker == 0xda || marker == 0xd9) return false;  // scan data before any SOF
    const size_t segmentLength = (static_cast<size_t>(data[index + 2]) << 8) | data[index + 3];
    if (segmentLength < 2) return false;
    if (marker >= 0xc0 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 &&
        marker != 0xcc) {
      height = (static_cast<uint16_t>(data[index + 5]) << 8) | data[index + 6];
      width = (static_cast<uint16_t>(data[index + 7]) << 8) | data[index + 8];
      return true;
    }
    index += 2 + segmentLength;
  }
  return false;
}

void checkInternalHeap(const char *where) {
  if (!heap_caps_check_integrity(MALLOC_CAP_INTERNAL, true)) {
    logEvent("HEAP CORRUPTION detected after %s", where);
  }
}

uint32_t rejectedMotionJpegCount = 0;

bool decodeMotionFrame(const camera_fb_t *frameBuffer) {
  // decodedMotionFrame holds exactly 80x60 RGB565. If the JPEG header is larger
  // than the size the driver labelled the buffer with (a stale frame after a
  // size change, or a corrupted header), jpg2rgb565 would write past the end of
  // this static array into neighbouring RAM. Refuse instead.
  uint16_t jpegWidth = 0;
  uint16_t jpegHeight = 0;
  if (!readJpegDimensions(frameBuffer->buf, frameBuffer->len, jpegWidth, jpegHeight) ||
      jpegWidth != frameBuffer->width || jpegHeight != frameBuffer->height) {
    ++rejectedMotionJpegCount;
    logEvent("motion: rejected JPEG #%lu: header %ux%u, labelled %ux%u, %u bytes",
                  static_cast<unsigned long>(rejectedMotionJpegCount), jpegWidth, jpegHeight,
                  static_cast<unsigned int>(frameBuffer->width),
                  static_cast<unsigned int>(frameBuffer->height),
                  static_cast<unsigned int>(frameBuffer->len));
    return false;
  }
  if (frameBuffer->width == 160 && frameBuffer->height == 120) {
    return jpg2rgb565(frameBuffer->buf, frameBuffer->len, decodedMotionFrame, JPG_SCALE_2X);
  }
  if (frameBuffer->width == 320 && frameBuffer->height == 240) {
    return jpg2rgb565(frameBuffer->buf, frameBuffer->len, decodedMotionFrame, JPG_SCALE_4X);
  }
  if (frameBuffer->width == 640 && frameBuffer->height == 480) {
    return jpg2rgb565(frameBuffer->buf, frameBuffer->len, decodedMotionFrame, JPG_SCALE_8X);
  }
  return false;
}

void effectiveMotionRoi(int &x, int &y, int &width, int &height) {
  x = constrain(static_cast<int>(floorf(cfg.motionRoiX * kMotionWidth)), 0, kMotionWidth - 1);
  y = constrain(static_cast<int>(floorf(cfg.motionRoiY * kMotionHeight)), 0, kMotionHeight - 1);
  const int right = constrain(static_cast<int>(ceilf((cfg.motionRoiX + cfg.motionRoiWidth) *
                                                       kMotionWidth)),
                              x + 1, kMotionWidth);
  const int bottom = constrain(static_cast<int>(ceilf((cfg.motionRoiY + cfg.motionRoiHeight) *
                                                        kMotionHeight)),
                               y + 1, kMotionHeight);
  width = right - x;
  height = bottom - y;
}

// Darkness gate (plan A3). On 1 Dec 76% of field frames came after dark, where
// sensor noise at full gain looks like motion. Once AEC/AGC run out of range the
// picture itself gets darker, so the mean brightness of the ROI is the signal.
// It has to stay past the limit for motion_dark_hold_s either way, so a cloud,
// a shadow or the dark frame after an upload pause does not flip it.
DarkGate darkGate;
float roiLuma = -1.0f;

float measureRoiLuma() {
  int x = 0, y = 0, width = 0, height = 0;
  effectiveMotionRoi(x, y, width, height);
  uint32_t sum = 0;
  for (int row = y; row < y + height; ++row) {
    const uint8_t *line = currentFrame + row * kMotionWidth;
    for (int column = x; column < x + width; ++column) sum += line[column];
  }
  return static_cast<float>(sum) / static_cast<float>(width * height);
}

int darkLumaLimit() {
  const CameraSensorProfile *profile = getCameraSensorProfile(getActiveCameraSensorKey());
  return profile == nullptr ? 0 : profile->motionDarkLuma;
}

// Returns true while motion is paused for darkness.
bool updateDarkGate() {
  roiLuma = measureRoiLuma();
  const int limit = darkLumaLimit();
  switch (darkGate.update(roiLuma, limit, kMotionDarkHysteresis,
                          static_cast<unsigned long>(cfg.motionDarkHoldS) * 1000UL, millis())) {
    case DarkGate::Change::BecameDark:
      logEvent("motion: too dark (brightness %.0f < %d for %d s); motion paused%s",
               roiLuma, limit, cfg.motionDarkHoldS,
               cfg.motionDarkSleep ? ", camera off between checks" : "");
      if (cfg.motionDarkSleep) WiFi.setSleep(true);  // modem sleep: most of the radio's draw
      resetMotionReference();
      break;
    case DarkGate::Change::BecameLight:
      logEvent("motion: light back (brightness %.0f > %d for %d s); motion resumes",
               roiLuma, limit + kMotionDarkHysteresis, cfg.motionDarkHoldS);
      WiFi.setSleep(cfg.wifiPowerSave);
      resetMotionReference();  // the night background is useless in daylight
      break;
    case DarkGate::Change::TurnedOff:
      logEvent("motion: darkness gate off; motion resumes");
      WiFi.setSleep(cfg.wifiPowerSave);
      resetMotionReference();
      break;
    case DarkGate::Change::None:
      break;
  }
  return darkGate.dark;
}

bool analyzeBlocks(float &changedFraction, const uint8_t *excluded) {
  int roiX = 0;
  int roiY = 0;
  int roiWidth = 0;
  int roiHeight = 0;
  effectiveMotionRoi(roiX, roiY, roiWidth, roiHeight);
  const int columns = min(cfg.motionBlockColumns, roiWidth);
  const int rows = min(cfg.motionBlockRows, roiHeight);
  int validBlocks = 0;
  int clippedBlocks = 0;
  int excludedBlocks = 0;

  for (int row = 0; row < rows; ++row) {
    const int top = roiY + row * roiHeight / rows;
    const int bottom = roiY + (row + 1) * roiHeight / rows;
    for (int column = 0; column < columns; ++column) {
      const int left = roiX + column * roiWidth / columns;
      const int right = roiX + (column + 1) * roiWidth / columns;
      uint32_t referenceSum = 0;
      uint32_t currentSum = 0;
      int referenceClipped = 0;
      int currentClipped = 0;
      int pixels = 0;
      int blockPixels = 0;
      for (int y = top; y < bottom; ++y) {
        for (int x = left; x < right; ++x) {
          const int index = y * kMotionWidth + x;
          ++blockPixels;
          if (excluded != nullptr && excluded[index]) continue;
          const uint8_t reference = referenceFrame[index];
          const uint8_t current = currentFrame[index];
          referenceSum += reference;
          currentSum += current;
          if (reference <= cfg.motionClipLow || reference >= cfg.motionClipHigh) ++referenceClipped;
          if (current <= cfg.motionClipLow || current >= cfg.motionClipHigh) ++currentClipped;
          ++pixels;
        }
      }

      // A block mostly inside ignore zones takes no part in the decision.
      if (pixels * 2 < blockPixels) {
        ++excludedBlocks;
        continue;
      }
      const float referenceClippedFraction = static_cast<float>(referenceClipped) / pixels;
      const float currentClippedFraction = static_cast<float>(currentClipped) / pixels;
      const float referenceMean = static_cast<float>(referenceSum) / pixels;
      if (referenceClippedFraction > cfg.motionMaxClippedFraction ||
          currentClippedFraction > cfg.motionMaxClippedFraction || referenceMean <= 1.0f) {
        ++clippedBlocks;
        continue;
      }
      const float currentMean = static_cast<float>(currentSum) / pixels;
      blockReferenceMeans[validBlocks] = referenceMean;
      blockCurrentMeans[validBlocks] = currentMean;
      blockRatios[validBlocks] = currentMean / referenceMean;
      ++validBlocks;
    }
  }

  lastValidBlocks = validBlocks;
  lastClippedBlocks = clippedBlocks;
  lastExcludedBlocks = excludedBlocks;
  lastChangedBlocks = 0;
  changedFraction = 0.0f;
  // motion_min_valid_blocks is set for the whole grid; ignore zones shrink the
  // grid, so scale it to the blocks left (half the frame excluded: 12 -> 6).
  const int totalBlocks = rows * columns;
  const int minValidBlocks =
      excludedBlocks > 0 && totalBlocks > excludedBlocks
          ? max(1, static_cast<int>(ceilf(static_cast<float>(cfg.motionMinValidBlocks) *
                                          (totalBlocks - excludedBlocks) / totalBlocks)))
          : cfg.motionMinValidBlocks;
  if (validBlocks < minValidBlocks) return false;

  lastGlobalRatio = median(blockRatios, validBlocks);
  if (lastGlobalRatio <= 0.0f || !isfinite(lastGlobalRatio)) return false;
  for (int block = 0; block < validBlocks; ++block) {
    const float ratioDeviation = fabsf(blockCurrentMeans[block] /
                                           (blockReferenceMeans[block] * lastGlobalRatio) -
                                       1.0f);
    const float luminanceResidual =
        fabsf(blockCurrentMeans[block] - lastGlobalRatio * blockReferenceMeans[block]);
    if (ratioDeviation > cfg.motionRatioThreshold && luminanceResidual > cfg.motionThreshold) {
      ++lastChangedBlocks;
    }
  }
  changedFraction = static_cast<float>(lastChangedBlocks) / validBlocks;
  return true;
}

// Fills currentTrigger for a motion decision: block statistics, exposure, and
// the boxes around the changed pixels.
void describeTrigger(const ExposureGainSample &exposure, const uint8_t *excluded) {
  MotionTriggerInfo &trigger = currentTrigger;
  trigger = {};
  trigger.seq = ++lastTriggerSeq;
  trigger.triggerMs = millis();
  trigger.triggerUnixMs = currentUnixMs();
  trigger.uploadEnabled = cfg.motionUpload;
  trigger.burstIndex = -1;
  trigger.burstCount = 0;
  trigger.changedFraction = lastChangedFraction;
  trigger.changedBlocks = lastChangedBlocks;
  trigger.validBlocks = lastValidBlocks;
  trigger.clippedBlocks = lastClippedBlocks;
  trigger.excludedBlocks = lastExcludedBlocks;
  trigger.globalRatio = lastGlobalRatio;
  trigger.exposureValid = exposure.valid;
  trigger.exposureProduct = exposure.valid ? exposure.product : 0.0f;
  trigger.referenceExposureProduct = referenceExposureProduct;
  trigger.exposureShift = lastExposureShift;

  int roiX = 0;
  int roiY = 0;
  int roiWidth = 0;
  int roiHeight = 0;
  effectiveMotionRoi(roiX, roiY, roiWidth, roiHeight);
  trigger.roi = {static_cast<int16_t>(roiX), static_cast<int16_t>(roiY),
                 static_cast<int16_t>(roiX + roiWidth), static_cast<int16_t>(roiY + roiHeight)};
  trigger.exclusionCount = constrain(cfg.motionExclusionCount, 0, kMaxMotionExclusions);
  for (int index = 0; index < trigger.exclusionCount; ++index) {
    trigger.exclusions[index] = cfg.motionExclusions[index];
  }

  trigger.regionsAvailable = ensureWorkBuffers();
  if (!trigger.regionsAvailable) return;
  motion_regions::Params params;
  params.roi = trigger.roi;
  params.globalRatio = lastGlobalRatio;
  params.threshold = cfg.motionThreshold;
  params.ratioThreshold = cfg.motionRatioThreshold;
  params.clipLow = cfg.motionClipLow;
  params.clipHigh = cfg.motionClipHigh;
  params.minPixels = cfg.motionRegionMinPixels;
  params.mergeGap = cfg.motionRegionMergeGap;
  params.maxMergedSpan = kMaxMergedRegionSpan;
  params.maxRegions = cfg.motionMaxRegions;
  motion_regions::findRegions(referenceFrame, currentFrame, excluded, params, regionScratch,
                              regionQueue, trigger.regions);
}

TriggerEvent *latestTriggerEvent() {
  if (triggerLogCount == 0) return nullptr;
  return &triggerLog[(triggerLogStart + triggerLogCount - 1) % kTriggerLogSize];
}

void logTriggerLine(const MotionTriggerInfo &trigger) {
  const int boxes = trigger.regionsAvailable ? trigger.regions.regionCount : 0;
  logEvent("motion: trigger %lu, %d/%d blocks (%.1f%%), %d box%s%s",
           static_cast<unsigned long>(trigger.seq), trigger.changedBlocks, trigger.validBlocks,
           trigger.changedFraction * 100, boxes, boxes == 1 ? "" : "es",
           trigger.uploadEnabled ? "" : ", not uploaded (motion_upload off)");
}

// Every upload-mode trigger is logged; in trigger-only mode a run of triggers
// close together is one log line and one /motion-triggers event.
void logTriggerEvent(const MotionTriggerInfo &trigger) {
  TriggerEvent *latest = latestTriggerEvent();
  if (latest != nullptr && latest->lastSeq + 1 == trigger.seq &&
      trigger.triggerMs - latest->lastMs <= kTriggerCoalesceMs) {
    latest->lastSeq = trigger.seq;
    latest->lastMs = trigger.triggerMs;
    if (trigger.changedFraction > latest->peakChangedFraction) {
      latest->peakChangedFraction = trigger.changedFraction;
    }
    if (trigger.uploadEnabled) logTriggerLine(trigger);
    return;
  }

  if (triggerLogCount == kTriggerLogSize) {
    triggerLogStart = (triggerLogStart + 1) % kTriggerLogSize;
    --triggerLogCount;
    ++triggerEventsDropped;
  }
  TriggerEvent &event = triggerLog[(triggerLogStart + triggerLogCount) % kTriggerLogSize];
  ++triggerLogCount;
  event = {};
  event.firstSeq = trigger.seq;
  event.lastSeq = trigger.seq;
  event.firstMs = trigger.triggerMs;
  event.lastMs = trigger.triggerMs;
  event.firstUnixMs = trigger.triggerUnixMs;
  event.peakChangedFraction = trigger.changedFraction;
  event.uploadEnabled = trigger.uploadEnabled;
  event.regionCount = static_cast<uint8_t>(trigger.regionsAvailable ? trigger.regions.regionCount : 0);
  for (int index = 0; index < event.regionCount; ++index) {
    event.regions[index] = trigger.regions.regions[index].bounds;
    event.regionPixels[index] = trigger.regions.regions[index].changedPixels;
  }
  logTriggerLine(trigger);
}

void noteTriggerFrame(bool delivered, bool buffered, unsigned long uploadMs) {
  TriggerEvent *latest = latestTriggerEvent();
  if (latest == nullptr || latest->lastSeq != currentTrigger.seq) return;
  if (delivered && latest->framesUploaded < 255) ++latest->framesUploaded;
  if (delivered && uploadMs > latest->uploadMsMax) {
    latest->uploadMsMax = static_cast<uint16_t>(min(uploadMs, 65535UL));
  }
  if (buffered && latest->framesBuffered < 255) ++latest->framesBuffered;
}

void writePixelRectJson(JsonObject object, const motion_regions::PixelRect &rect) {
  object["left"] = rect.left;
  object["top"] = rect.top;
  object["right"] = rect.right;
  object["bottom"] = rect.bottom;
}

void writeNormalizedRegionJson(JsonObject object, const motion_regions::PixelRect &rect) {
  object["x"] = static_cast<float>(rect.left) / kMotionWidth;
  object["y"] = static_cast<float>(rect.top) / kMotionHeight;
  object["width"] = static_cast<float>(rect.right - rect.left) / kMotionWidth;
  object["height"] = static_cast<float>(rect.bottom - rect.top) / kMotionHeight;
}

}  // namespace

struct BurstShot {
  CapturedJpeg capture;
  camera_fb_t ownedFrame;  // PSRAM copy; capture.frameBuffer points here
  uint32_t frameMs;
};

// Captures the whole burst for currentTrigger into PSRAM first, then uploads
// (or buffers) the frames in order. Capturing first keeps the frames
// burst_interval_ms apart however slow the network is; uploading between shots
// spread a 3-frame burst over up to 30 s on a weak link. Returns false when the
// receiver is unreachable and nothing could be buffered.
bool runMotionBurst() {
  const bool canBuffer = cfg.bufferUploadsToSd && sdReady;
  bool offline = WiFi.status() != WL_CONNECTED || isMotionUploadCoolingDown();
  if (offline && !canBuffer) {
    Serial.println("Receiver unavailable; skipping upload during retry cooldown");
    setCameraRuntimeState(CameraRuntimeState::UploadCooldown);
    return false;
  }
  if (!offline) uploadCoolingDown = false;

  const int burstCount = constrain(cfg.burstCount, 1, kMaxBurstCount);
  std::unique_ptr<BurstShot[]> shots(new (std::nothrow) BurstShot[burstCount]());
  if (!shots) {
    noteCaptureFailure("burst_alloc", "Not enough memory for the burst", millis());
    return true;
  }

  // 1. Capture. The OV5640 uses a latest-frame queue: copy each JPEG to owned
  //    PSRAM and return the driver framebuffer at once so capture can continue.
  int captured = 0;
  for (int shot = 0; shot < burstCount; ++shot) {
    const unsigned long burstStartedMs = millis();
    if (shot > 0) {
      delay(constrain(cfg.burstIntervalMs, 0, kMaxBurstIntervalMs));
      // One-buffer OV2640 mode can hold a frame queued since the last shot.
      if (!cameraUsesLatestFrameGrab() && !discardQueuedCameraFrame()) {
        noteCaptureFailure("burst_discard", "Could not discard stale burst frame",
                           burstStartedMs);
        break;
      }
    }

    BurstShot &slot = shots[captured];
    setCameraRuntimeState(CameraRuntimeState::Capturing);
    if (!captureJpeg(slot.capture)) {
      noteCaptureFailure("burst_capture", "Motion JPEG capture failed", burstStartedMs);
      break;
    }
    slot.frameMs = millis();
    slot.ownedFrame = *slot.capture.frameBuffer;
    slot.ownedFrame.buf = static_cast<uint8_t *>(psramFound() ? ps_malloc(slot.ownedFrame.len)
                                                              : malloc(slot.ownedFrame.len));
    if (slot.ownedFrame.buf == nullptr) {
      releaseCameraFrame(slot.capture.frameBuffer);
      noteCaptureFailure("burst_copy", "Not enough memory to retain motion JPEG",
                         burstStartedMs);
      break;
    }
    memcpy(slot.ownedFrame.buf, slot.capture.frameBuffer->buf, slot.ownedFrame.len);
    releaseCameraFrame(slot.capture.frameBuffer);
    slot.capture.frameBuffer = &slot.ownedFrame;
    noteCaptureSuccess("burst_capture", burstStartedMs);
    lastMotionCaptureSuccessful = true;
    ++captured;
  }

  // 2. With the frames in PSRAM the camera isn't needed until the next check.
  //    Its running clock interferes with Wi-Fi, so stop the clock for the
  //    uploads. Only the clock: powering the camera down and up again changed
  //    the image enough against the kept background to re-trigger every 5 s
  //    on an empty scene (bench test 3 Dec). With the clock stopped the sensor
  //    keeps its exposure and white balance and carries on afterwards.
  const bool clockPaused =
      captured > 0 && cfg.pauseCameraDuringUpload && !offline && pauseCameraClock();

  // 3. Deliver in order: upload, or SD when the receiver is unreachable.
  bool stopped = false;
  for (int shot = 0; shot < captured; ++shot) {
    BurstShot &slot = shots[shot];
    if (!stopped) {
      currentTrigger.burstIndex = shot;
      currentTrigger.burstCount = captured;
      currentTrigger.frameMs = slot.frameMs;
      const String metadata = buildCameraMetadata(slot.capture.metadata, "motion", &currentTrigger);
      bool delivered = false;
      unsigned long uploadMs = 0;
      if (!offline) {
        const unsigned long uploadStartedMs = millis();
        delivered = postFrame(slot.capture, metadata);
        uploadMs = millis() - uploadStartedMs;
        checkInternalHeap("burst upload");  // DIAGNOSTIC
        if (!delivered) {
          noteMotionUploadFailure();
          offline = true;  // The rest of this burst goes straight to SD.
        }
      }
      const bool buffered = !delivered && bufferUpload(slot.capture.frameBuffer, metadata);
      noteTriggerFrame(delivered, buffered, uploadMs);
      if (!delivered && !buffered) {
        stopped = true;  // nowhere to put the rest; drop them
      } else {
        clearCameraRuntimeError();
        Serial.printf("Burst frame %d/%d (+%lu ms) %s", shot + 1, captured,
                      static_cast<unsigned long>(slot.frameMs - currentTrigger.triggerMs),
                      delivered ? "uploaded" : "buffered to SD");
        if (delivered) Serial.printf(" in %lu ms", uploadMs);
        Serial.println();
      }
    }
    free(slot.ownedFrame.buf);
    slot.ownedFrame.buf = nullptr;
  }
  if (clockPaused) {
    resumeCameraClock();
    postPauseHold = true;
    postPauseStartedMs = millis();
  }
  return true;
}

void checkMotion() {
  if (!isFirmwareMotionOwner()) return;
  if (!cfg.motionEnabled || getCameraOperatingMode() != CameraOperatingMode::Motion ||
      isCameraStreamActive()) {
    return;
  }
  if (isMotionCaptureBackoffActive()) return;
  if (triggerHoldoffActive) {
    if (static_cast<long>(millis() - triggerHoldoffUntilMs) < 0) return;
    triggerHoldoffActive = false;
  }

  const unsigned long analysisStartedMs = millis();
  if (consecutiveCaptureFailures >= kCameraRecoveryFailureThreshold) {
    ++cameraRecoveryAttempts;
    lastCaptureOperation = "camera_reinitialize";
    logEvent("camera: reinitializing after %lu capture failures in a row",
             static_cast<unsigned long>(consecutiveCaptureFailures));
    if (!reinitializeActiveCamera()) {
      noteCaptureFailure("camera_reinitialize", "Camera reinitialization failed",
                         analysisStartedMs);
      return;
    }

    ++cameraRecoverySuccesses;
    consecutiveCaptureFailures = 0;
    lastCaptureDurationMs = millis() - analysisStartedMs;
    lastCaptureOperation = "camera_reinitialized";
    resetMotionReference();
    clearCameraRuntimeError();
    setCameraRuntimeState(CameraRuntimeState::MotionArming);
    Serial.printf("Camera reinitialized in %lu ms; motion reference will be relearned\n",
                  lastCaptureDurationMs);
    return;
  }

  bool modeChanged = false;
  if (!configureMotionCapture(modeChanged)) {
    noteCaptureFailure("configure", "Could not configure motion capture mode", analysisStartedMs);
    return;
  }
  if (modeChanged) {
    // A buffer already in flight can still use the previous JPEG mode.
    if (!drainCameraBuffer()) {
      noteCaptureFailure("mode_change_drain", "Could not drain stale motion frame",
                         analysisStartedMs);
      return;
    }
    // A frame-size transition restarts AEC/AGC convergence. Keep an existing
    // background when requested, but never compare against a transition frame.
    restartExposureSettling();
  }

  // The queued frame was grabbed just after the previous check and is a whole
  // check interval old. A mode change has already drained it.
  if (!modeChanged && !cameraUsesLatestFrameGrab() && !discardQueuedCameraFrame()) {
    noteCaptureFailure("analysis_discard", "Could not discard stale motion frame",
                       analysisStartedMs);
    return;
  }

  camera_fb_t *frameBuffer = acquireCameraFrame();
  if (!isCompleteJpeg(frameBuffer) || !isSupportedMotionFrame(frameBuffer)) {
    if (frameBuffer != nullptr) {
      releaseCameraFrame(frameBuffer);
    }
    noteCaptureFailure("analysis_capture", "Motion JPEG frame capture failed", analysisStartedMs);
    return;
  }

  if (!decodeMotionFrame(frameBuffer)) {
    releaseCameraFrame(frameBuffer);
    noteCaptureFailure("analysis_decode", "Motion JPEG decode failed", analysisStartedMs);
    return;
  }
  // Read AEC/AGC while this exact framebuffer is retained. This is a post-frame,
  // non-atomic sensor observation, so several consecutive products must agree.
  const ExposureGainSample exposure = sampleExposureGain();
  releaseCameraFrame(frameBuffer);
  fillCurrentFrame();
  checkInternalHeap("motion decode");  // DIAGNOSTIC
  noteCaptureSuccess("analysis", analysisStartedMs);

  if (updateDarkGate()) {
    consecutiveTriggers = 0;
    lastChangedFraction = 0.0f;
    lastDecision = "too_dark";
    clearCameraRuntimeError();
    // Power the camera down until the next dark check (motion_dark_check_ms, 1 min by
    // default). The next check wakes it, lets exposure settle for 1.5 s, and measures.
    // A Pi poll or a preview in between wakes it too.
    if (cfg.motionDarkSleep) suspendCamera("dark");
    return;
  }

  if (!exposureSettled && !updateExposureSettling(exposure)) {
    clearCameraRuntimeError();
    setCameraRuntimeState(CameraRuntimeState::MotionArming);
    return;
  }

  currentExposureProductValid = exposure.valid;
  currentExposureProduct = exposure.valid ? exposure.product : 0.0f;
  if (!exposure.valid) {
    restartExposureSettling();
    lastDecision = "invalid_exposure";
    clearCameraRuntimeError();
    return;
  }

  if (!referenceFrameReady || !referenceExposureProductValid) {
    copyCurrentToReference(exposure);
    referenceWarmingUp = true;
    referenceAcquiredMs = millis();
    lastDecision = "reference_acquired";
    clearCameraRuntimeError();
    setCameraRuntimeState(isMotionUploadCoolingDown() ? CameraRuntimeState::UploadCooldown
                                                      : CameraRuntimeState::MotionArmed);
    return;
  }

  clearCameraRuntimeError();

  lastExposureShift = relativeExposureShift(exposure.product, referenceExposureProduct);
  if (lastExposureShift > cfg.motionExposureShiftTolerance) {
    copyCurrentToReference(exposure);
    consecutiveTriggers = 0;
    lastChangedFraction = 0.0f;
    lastDecision = "exposure_shift";
    setCameraRuntimeState(isMotionUploadCoolingDown() ? CameraRuntimeState::UploadCooldown
                                                      : CameraRuntimeState::MotionArmed);
    return;
  }

  const uint8_t *excluded = refreshExclusionMask();
  float changedFraction = 0.0f;
  if (!analyzeBlocks(changedFraction, excluded)) {
    copyCurrentToReference(exposure);
    consecutiveTriggers = 0;
    lastChangedFraction = 0.0f;
    lastDecision = "insufficient_valid_blocks";
    setCameraRuntimeState(isMotionUploadCoolingDown() ? CameraRuntimeState::UploadCooldown
                                                      : CameraRuntimeState::MotionArmed);
    return;
  }
  lastChangedFraction = changedFraction;
  if (postPauseHold) {
    if (fabsf(lastGlobalRatio - 1.0f) > kPostPauseRecoveredShift) {
      if (millis() - postPauseStartedMs < kPostPauseHoldMs) {
        lastDecision = "post_pause_settling";
        setCameraRuntimeState(isMotionUploadCoolingDown() ? CameraRuntimeState::UploadCooldown
                                                          : CameraRuntimeState::MotionArmed);
        return;
      }
      logEvent("motion: brightness not back %lu ms after upload pause (ratio %.2f); relearning",
               kPostPauseHoldMs, lastGlobalRatio);
      postPauseHold = false;
      resetMotionReference();
      return;
    }
    postPauseHold = false;  // recovered: compare this frame with the kept background
    logEvent("motion: brightness back %lu ms after upload pause (ratio %.2f)",
             millis() - postPauseStartedMs, lastGlobalRatio);
  }
  if (referenceWarmingUp) {
    if (millis() - referenceAcquiredMs < kReferenceWarmupMs) {
      copyCurrentToReference(exposure);
      consecutiveTriggers = 0;
      lastDecision = "reference_warmup";
      setCameraRuntimeState(isMotionUploadCoolingDown() ? CameraRuntimeState::UploadCooldown
                                                        : CameraRuntimeState::MotionArmed);
      return;
    }
    referenceWarmingUp = false;
  }
  // The block test normalises a uniform brightness change, but a large one is
  // not uniform after the sensor's tone curve (bright areas move less than
  // dark ones). Treat it as lighting: the camera came back from a clock pause
  // ~30% darker and recovering (bench test 3 Dec), or a cloud or lamp changed.
  if (cfg.motionMaxGlobalShift > 0.0f && fabsf(lastGlobalRatio - 1.0f) > cfg.motionMaxGlobalShift) {
    copyCurrentToReference(exposure);
    consecutiveTriggers = 0;
    lastDecision = "global_light_shift";
    setCameraRuntimeState(isMotionUploadCoolingDown() ? CameraRuntimeState::UploadCooldown
                                                      : CameraRuntimeState::MotionArmed);
    return;
  }
  if (changedFraction > cfg.motionMaxChangedFraction) {
    copyCurrentToReference(exposure);
    consecutiveTriggers = 0;
    lastDecision = "lighting_change";
    setCameraRuntimeState(isMotionUploadCoolingDown() ? CameraRuntimeState::UploadCooldown
                                                      : CameraRuntimeState::MotionArmed);
    return;
  }

  if (changedFraction <= cfg.motionSensitivity) {
    // Keep the image and its exposure product from the same accepted quiet frame.
    copyCurrentToReference(exposure);
    consecutiveTriggers = 0;
    lastDecision = "quiet";
    setCameraRuntimeState(isMotionUploadCoolingDown() ? CameraRuntimeState::UploadCooldown
                                                      : CameraRuntimeState::MotionArmed);
    return;
  }

  lastDecision = "motion";
  motionFlag = true;
  ++motionEventCount;
  lastMotionMs = millis();
  lastMotionCaptureSuccessful = false;
  lastMotionUploadSuccessful = false;
  setCameraRuntimeState(CameraRuntimeState::MotionTriggered);
  describeTrigger(exposure, excluded);
  logTriggerEvent(currentTrigger);

  if (!cfg.motionUpload) {
    // Trigger-only (shadow) mode: the trigger is in the /motion-triggers log and
    // the event log, nothing is captured. Wait as long as the burst would have
    // taken so triggers arrive at the same pace as in upload mode.
    lastDecision = "motion_logged";
    const int wouldBeShots = constrain(cfg.burstCount, 1, kMaxBurstCount);
    triggerHoldoffUntilMs = millis() +
        static_cast<unsigned long>(wouldBeShots - 1) * constrain(cfg.burstIntervalMs, 0, kMaxBurstIntervalMs) +
        static_cast<unsigned long>(wouldBeShots) * kAssumedShotMs;
    triggerHoldoffActive = true;
  } else {
    // A trigger still counts toward relearning the background when the
    // receiver is down; otherwise a lasting scene change (light drift, a moved
    // object) re-triggers on a stale reference for the whole upload cooldown.
    runMotionBurst();
  }

  ++consecutiveTriggers;
  if (!cfg.keepReferenceAfterTrigger || consecutiveTriggers >= cfg.maxConsecutiveTriggers) {
    // Either the old behaviour was requested, or the scene has stayed different
    // for long enough that it is the new background (moved feeder, new light).
    if (cfg.keepReferenceAfterTrigger) {
      Serial.printf("%d consecutive triggers; relearning background\n", consecutiveTriggers);
    }
    resetMotionReference();
  } else if (getCameraRuntimeState() != CameraRuntimeState::Error) {
    setCameraRuntimeState(isMotionUploadCoolingDown() ? CameraRuntimeState::UploadCooldown
                                                      : CameraRuntimeState::MotionArmed);
  }
}

void armMotionDetection() {
  ConfigMutexGuard configLock;
  if (!configLock.locked()) return;
  if (!isFirmwareMotionOwner()) {
    cfg.motionEnabled = false;
    selectCameraOperatingMode(CameraOperatingMode::Idle);
    resetMotionReference();
    clearCameraRuntimeError();
    setCameraRuntimeState(CameraRuntimeState::Idle);
    return;
  }
  cfg.motionEnabled = true;
  logEvent("motion: armed");
  wakeCamera();
  selectCameraOperatingMode(CameraOperatingMode::Motion);
  resetMotionReference();
  clearCameraRuntimeError();
  setCameraRuntimeState(CameraRuntimeState::MotionArming);
}

void disarmMotionDetection() {
  ConfigMutexGuard configLock;
  if (!configLock.locked()) return;
  cfg.motionEnabled = false;
  logEvent("motion: disarmed");
  selectCameraOperatingMode(CameraOperatingMode::Idle);
  resetMotionReference();
  clearCameraRuntimeError();
  setCameraRuntimeState(CameraRuntimeState::Idle);
}

void resetMotionReference() {
  const CameraRuntimeState state = getCameraRuntimeState();
  postPauseHold = false;  // a new background is taken from scratch anyway
  referenceFrameReady = false;
  referenceExposureProductValid = false;
  referenceExposureProduct = 0.0f;
  currentExposureProductValid = false;
  currentExposureProduct = 0.0f;
  lastExposureShift = 0.0f;
  lastGlobalRatio = 1.0f;
  lastValidBlocks = 0;
  lastClippedBlocks = 0;
  lastChangedBlocks = 0;
  lastChangedFraction = 0.0f;
  consecutiveTriggers = 0;
  restartExposureSettling();
  if (getCameraOperatingMode() == CameraOperatingMode::Motion && !isCameraStreamActive() &&
      state != CameraRuntimeState::Error && state != CameraRuntimeState::UploadCooldown) {
    setCameraRuntimeState(CameraRuntimeState::MotionArming);
  }
}

bool consumeMotionFlag() {
  const bool wasSet = motionFlag;
  motionFlag = false;
  return wasSet;
}

bool isMotionFlagSet() {
  return motionFlag;
}

bool isReferenceFrameReady() {
  return referenceFrameReady;
}

uint32_t getMotionEventCount() { return motionEventCount; }

unsigned long getLastMotionMs() { return lastMotionMs; }

float getLastChangedFraction() { return lastChangedFraction; }

bool wasLastMotionCaptureSuccessful() { return lastMotionCaptureSuccessful; }

bool wasLastMotionUploadSuccessful() { return lastMotionUploadSuccessful; }

bool isMotionCaptureBackoffActive() {
  return consecutiveCaptureFailures > 0 &&
         millis() - lastCaptureFailureMs < kCaptureFailureBackoffMs;
}

uint32_t getMotionCaptureFailureCount() { return captureFailureCount; }

uint32_t getConsecutiveMotionCaptureFailures() { return consecutiveCaptureFailures; }

uint32_t getMotionCameraRecoveryAttempts() { return cameraRecoveryAttempts; }

uint32_t getMotionCameraRecoverySuccesses() { return cameraRecoverySuccesses; }

unsigned long getLastMotionCaptureDurationMs() { return lastCaptureDurationMs; }

unsigned long getLastSuccessfulMotionCaptureMs() { return lastSuccessfulCaptureMs; }

const char *getLastMotionCaptureOperation() { return lastCaptureOperation; }

void noteMotionUploadFailure() {
  lastUploadFailure = millis();
  uploadCoolingDown = true;
}

int getConsecutiveMotionTriggers() { return consecutiveTriggers; }

int getMotionExposureSettleCount() { return exposureSettleCount; }

bool isMotionExposureSettled() { return exposureSettled; }

bool isMotionExposureProductValid() { return currentExposureProductValid; }

float getMotionCurrentExposureProduct() { return currentExposureProduct; }

float getMotionReferenceExposureProduct() { return referenceExposureProduct; }

float getMotionLastExposureShift() { return lastExposureShift; }

float getMotionLastGlobalRatio() { return lastGlobalRatio; }

int getMotionLastValidBlocks() { return lastValidBlocks; }

int getMotionLastClippedBlocks() { return lastClippedBlocks; }

int getMotionLastChangedBlocks() { return lastChangedBlocks; }

const char *getMotionLastDecision() { return lastDecision; }

void getMotionRoiPixels(int &x, int &y, int &width, int &height) {
  effectiveMotionRoi(x, y, width, height);
}

bool isMotionUploadCoolingDown() {
  return uploadCoolingDown && millis() - lastUploadFailure < kUploadFailureCooldownMs;
}

int getMotionLastExcludedBlocks() { return lastExcludedBlocks; }

uint32_t getMotionLastTriggerSeq() { return lastTriggerSeq; }

int getMotionLastRegionCount() {
  return currentTrigger.regionsAvailable ? currentTrigger.regions.regionCount : 0;
}

bool areMotionWorkBuffersReady() { return workBuffersReady; }

bool isMotionDark() { return darkGate.dark; }

float getMotionRoiLuma() { return roiLuma; }

int activeMotionDarkLuma() { return darkLumaLimit(); }

void writeMotionTriggerJson(JsonObject motion, const MotionTriggerInfo &trigger) {
  motion["schema_version"] = 1;
  motion["producer"] = "esp32_pixel_diff_v1";
  motion["trigger_seq"] = trigger.seq;
  motion["trigger_id"] = getBootId() + "-" + String(trigger.seq);
  motion["trigger_boot_ms"] = trigger.triggerMs;
  if (trigger.triggerUnixMs > 0) {
    motion["trigger_time_unix_ms"] = trigger.triggerUnixMs;
  } else {
    motion["trigger_time_unix_ms"] = nullptr;
  }
  motion["upload_enabled"] = trigger.uploadEnabled;
  if (trigger.burstIndex >= 0) {
    motion["burst_index"] = trigger.burstIndex;
    motion["burst_count"] = trigger.burstCount;
    motion["frame_offset_ms"] = trigger.frameMs - trigger.triggerMs;
  }

  JsonObject decision = motion["decision"].to<JsonObject>();
  decision["changed_fraction"] = trigger.changedFraction;
  decision["changed_blocks"] = trigger.changedBlocks;
  decision["valid_blocks"] = trigger.validBlocks;
  decision["clipped_blocks"] = trigger.clippedBlocks;
  decision["excluded_blocks"] = trigger.excludedBlocks;
  decision["global_ratio"] = trigger.globalRatio;

  JsonObject exposure = motion["exposure"].to<JsonObject>();
  exposure["valid"] = trigger.exposureValid;
  if (trigger.exposureValid) {
    exposure["gain_product"] = trigger.exposureProduct;
  } else {
    exposure["gain_product"] = nullptr;
  }
  exposure["reference_gain_product"] = trigger.referenceExposureProduct;
  exposure["shift"] = trigger.exposureShift;

  JsonObject analysis = motion["analysis"].to<JsonObject>();
  analysis["width"] = kMotionWidth;
  analysis["height"] = kMotionHeight;
  writePixelRectJson(analysis["roi_px"].to<JsonObject>(), trigger.roi);
  analysis["regions_available"] = trigger.regionsAvailable;
  analysis["regions_frame"] = "trigger_analysis_frame";
  analysis["raw_changed_pixels"] = trigger.regions.rawChangedPixels;
  analysis["changed_pixels"] = trigger.regions.changedPixels;
  analysis["blobs"] = trigger.regions.blobCount;
  analysis["blobs_truncated"] = trigger.regions.blobsTruncated;
  analysis["regions_dropped"] = trigger.regions.regionsDropped;

  // Normalized boxes, largest first, at 1/80 x 1/60 precision (8 px at 640x480).
  JsonArray regions = motion["regions"].to<JsonArray>();
  for (int index = 0; index < trigger.regions.regionCount; ++index) {
    const motion_regions::Region &region = trigger.regions.regions[index];
    JsonObject item = regions.add<JsonObject>();
    writeNormalizedRegionJson(item, region.bounds);
    writePixelRectJson(item["analysis_px"].to<JsonObject>(), region.bounds);
    const int area = (region.bounds.right - region.bounds.left) *
                     (region.bounds.bottom - region.bounds.top);
    item["changed_pixels"] = region.changedPixels;
    item["fill"] = area > 0 ? static_cast<float>(region.changedPixels) / area : 0.0f;
    item["blobs"] = region.blobs;
  }

  JsonArray exclusions = motion["exclusions"].to<JsonArray>();
  for (int index = 0; index < trigger.exclusionCount; ++index) {
    JsonObject zone = exclusions.add<JsonObject>();
    zone["x"] = trigger.exclusions[index].x;
    zone["y"] = trigger.exclusions[index].y;
    zone["width"] = trigger.exclusions[index].width;
    zone["height"] = trigger.exclusions[index].height;
  }
}

String buildMotionTriggerLogJson(uint32_t since) {
  JsonDocument document;
  document["camera_id"] = getCameraId();
  document["boot_id"] = getBootId();
  document["now_boot_ms"] = static_cast<uint32_t>(millis());
  const int64_t nowUnixMs = currentUnixMs();
  if (nowUnixMs > 0) {
    document["now_unix_ms"] = nowUnixMs;
  } else {
    document["now_unix_ms"] = nullptr;
  }
  document["motion_upload"] = cfg.motionUpload;
  document["motion_dark"] = isMotionDark();
  document["motion_roi_luma"] = getMotionRoiLuma();
  document["last_trigger_seq"] = lastTriggerSeq;
  document["events_dropped"] = triggerEventsDropped;
  document["coalesce_ms"] = kTriggerCoalesceMs;
  JsonArray events = document["events"].to<JsonArray>();
  for (int offset = 0; offset < triggerLogCount; ++offset) {
    const TriggerEvent &event = triggerLog[(triggerLogStart + offset) % kTriggerLogSize];
    if (event.lastSeq <= since) continue;
    JsonObject item = events.add<JsonObject>();
    item["first_seq"] = event.firstSeq;
    item["last_seq"] = event.lastSeq;
    item["triggers"] = event.lastSeq - event.firstSeq + 1;
    item["first_boot_ms"] = event.firstMs;
    item["last_boot_ms"] = event.lastMs;
    if (event.firstUnixMs > 0) {
      item["first_time_unix_ms"] = event.firstUnixMs;
    } else {
      item["first_time_unix_ms"] = nullptr;
    }
    item["peak_changed_fraction"] = event.peakChangedFraction;
    item["upload_enabled"] = event.uploadEnabled;
    item["frames_uploaded"] = event.framesUploaded;
    item["frames_buffered"] = event.framesBuffered;
    item["upload_ms_max"] = event.uploadMsMax;
    JsonArray regions = item["regions"].to<JsonArray>();
    for (int index = 0; index < event.regionCount; ++index) {
      JsonObject region = regions.add<JsonObject>();
      writeNormalizedRegionJson(region, event.regions[index]);
      region["changed_pixels"] = event.regionPixels[index];
    }
  }
  String json;
  serializeJson(document, json);
  return json;
}
