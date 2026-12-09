#pragma once

#include <Arduino.h>
#include <esp_camera.h>

#include "app_config.h"
#include "device_telemetry.h"

struct CameraSettingsSnapshot {
  int framesize;
  int pixelFormat;
  int jpegQuality;
  int brightness;
  int contrast;
  int saturation;
  int sharpness;
  int denoise;
  int specialEffect;
  int whiteBalanceMode;
  int autoWhiteBalance;
  int autoWhiteBalanceGain;
  int autoExposure;
  int autoExposureDsp;
  int exposureLevel;
  int exposureValue;
  int autoGain;
  int gain;
  int gainCeiling;
  int badPixelCorrection;
  int whitePixelCorrection;
  int rawGamma;
  int lensCorrection;
  int horizontalMirror;
  int verticalFlip;
  int downsizeCrop;
  int colorBar;
  bool scale;
  bool binning;
};

struct Ov5640RegisterSnapshot {
  bool supported;
  bool exposureValid;
  bool exposureConsistent;
  uint8_t exposureReadAttempts;
  uint32_t exposureRaw16ths;
  uint32_t exposureLines;
  bool frameLengthValid;
  uint16_t frameLengthLines;
  bool gainValid;
  uint16_t gainRaw;
  float nominalGainMultiplier;
  bool exposureGainProductValid;
  float exposureGainProduct;
};

struct Ov2640RegisterSnapshot {
  bool supported;
  bool exposureValid;
  bool exposureConsistent;
  uint8_t exposureReadAttempts;
  uint8_t aecHigh;
  uint8_t aecMiddle;
  uint8_t aecLow;
  uint32_t exposureLines;
  uint32_t aecDriverLimitLines;
  bool aeSaturatedValid;
  bool aeSaturated;
  bool gainValid;
  uint8_t gainRaw;
  float nominalGainMultiplier;
  bool exposureGainProductValid;
  float exposureGainProduct;
  bool dspRawControlsValid;
  uint8_t dspControlCc;
  uint8_t dspControlCd;
  uint8_t dspControlCe;
};

// A lightweight post-frame AEC/AGC observation for motion gating. Sensor
// registers are not an atomic exposure-start snapshot, so callers compare this
// relative product only between frames captured in the same sensor mode.
struct ExposureGainSample {
  bool valid;
  uint32_t exposureLines;
  uint16_t gainRaw;
  float nominalGainMultiplier;
  float product;
};

struct CameraMetadataSnapshot {
  bool sensorAvailable;
  uint16_t sensorPid;
  uint8_t sensorVersion;
  uint8_t manufacturerHigh;
  uint8_t manufacturerLow;
  uint8_t sensorAddress;
  int xclkHz;
  CameraSettingsSnapshot driverCache;
  Ov2640RegisterSnapshot ov2640Observed;
  Ov5640RegisterSnapshot ov5640Observed;
  DeviceTelemetrySnapshot device;

  int requestedFramesize;
  int requestedJpegQuality;
  bool requestedMotionEnabled;
  bool requestedMotionUpload;  // false: trigger-only (shadow) mode
  MotionOwner requestedMotionOwner;
  int requestedMotionThreshold;
  float requestedMotionSensitivity;
  int requestedMotionCheckMs;
  float requestedMotionRoiX;
  float requestedMotionRoiY;
  float requestedMotionRoiWidth;
  float requestedMotionRoiHeight;
  bool requestedSaveBirdsToSd;
  float requestedBirdConfidenceThreshold;

  bool hasFrame;
  size_t frameWidth;
  size_t frameHeight;
  size_t frameBytes;
  int framePixelFormat;
  int64_t frameTimestampUs;
  int64_t registerReadBootUs;
  uint64_t frameNumberSinceBoot;
  uint32_t settingsRevision;
  bool settingsAgeValid;
  uint64_t msSinceSettingsChange;

  int frameBufferCount;
  int grabMode;
  bool registerDumpValid;
  bool includeRegisterDumpPayload;
  String registerDumpSha256;
  uint32_t persistentSettingsRevision;
};

struct MotionTriggerInfo;  // motion_detector.h

struct CapturedJpeg {
  camera_fb_t *frameBuffer;
  CameraMetadataSnapshot metadata;
};

bool initializeCamera();
const char *cameraSensorModelName(uint16_t pid, uint8_t version = 0);
uint16_t cameraSensorConfigKey(uint16_t pid, uint8_t version);
bool applyCameraProfile();
bool reinitializeActiveCamera();
bool isCameraRestartRequired();
void applyCameraSettings();
bool drainCameraBuffer();
bool discardQueuedCameraFrame();
int getCameraFrameBufferCount();
camera_grab_mode_t getCameraGrabMode();
bool cameraUsesLatestFrameGrab();
bool prepareJpegCapture(bool drainQueuedFrame = false);
bool configureMotionCapture(bool &changed);
camera_fb_t *acquireCameraFrame();
void releaseCameraFrame(camera_fb_t *frameBuffer);
bool getCameraSensorIdentity(uint16_t &pid, uint8_t &version);
// Real idle. The camera powers down after 30 s unused while idle; anything that
// needs a frame or the sensor (capture, stream, motion, settings) wakes it,
// which takes ~1.5 s including auto-exposure settling.
bool isCameraPowered();
bool wakeCamera();
// reason goes into the event log.
bool suspendCamera(const char *reason = "idle");
// Stops XCLK without deinitializing the camera, so the sensor freezes with its
// registers, exposure and white balance intact. Holds the camera lock until
// resumeCameraClock(): other camera users wait. ESP32-S3 only; returns false
// (and does nothing) elsewhere or if the camera is off.
bool pauseCameraClock();
void resumeCameraClock();
void maintainCameraPower(bool idleAllowed);
bool captureJpeg(CapturedJpeg &capture, bool drainQueuedFrame = false);
bool isCompleteJpeg(const camera_fb_t *frameBuffer);
CameraMetadataSnapshot sampleCameraMetadata(const camera_fb_t *frameBuffer = nullptr);
ExposureGainSample sampleExposureGain();
// motion: the trigger this frame belongs to, written as the top-level "motion" object.
String buildCameraMetadata(const CameraMetadataSnapshot &snapshot, const char *source,
                           const MotionTriggerInfo *motion = nullptr);
void markRegisterDumpPending();
void acknowledgeRegisterDumpDelivery(const CameraMetadataSnapshot &snapshot);