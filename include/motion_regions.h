#pragma once

// Where motion is, not just whether it happened.
//
// Pure C++ (no Arduino, no ESP-IDF) so the same code runs on the camera and in
// the host unit test (test/firmware/motion_regions_test.cpp). It works on the
// 80x60 grey analysis image the motion detector already decodes; one analysis
// pixel is 8x8 pixels of a 640x480 frame, which sets the 8 px precision of the
// reported boxes.

#include <stdint.h>

namespace motion_regions {

constexpr int kAnalysisWidth = 80;
constexpr int kAnalysisHeight = 60;
constexpr int kAnalysisPixels = kAnalysisWidth * kAnalysisHeight;
constexpr int kMaxRegions = 4;
constexpr int kMaxExclusions = 8;
// Blobs tracked per frame. More than this means the whole scene is moving;
// the extra (smallest-last-found) blobs are counted but not boxed.
constexpr int kMaxComponents = 64;

// Normalized {x, y, width, height}, the same shape the hub uses for ROIs and
// ignore zones.
struct NormalizedRect {
  float x;
  float y;
  float width;
  float height;
};

// Half-open [left, right) x [top, bottom) in analysis pixels.
struct PixelRect {
  int16_t left;
  int16_t top;
  int16_t right;
  int16_t bottom;
};

struct Region {
  PixelRect bounds;
  uint16_t changedPixels;
  uint8_t blobs;  // connected components merged into this region
};

struct Params {
  PixelRect roi;           // analysis area; pixels outside it are ignored
  float globalRatio;       // current/reference brightness ratio (median of blocks)
  int threshold;           // minimum |current - ratio*reference| (0-255)
  float ratioThreshold;    // ... and minimum residual relative to ratio*reference
  int clipLow;             // a pixel clipped at the same end in both frames carries no information
  int clipHigh;
  int minPixels;           // smaller blobs are dropped
  int mergeGap;            // blobs this close (analysis px, Chebyshev) are merged...
  int maxMergedSpan;       // ...while the merged box stays within this many px a side
  int maxRegions;          // 1..kMaxRegions
};

struct Result {
  int regionCount;
  Region regions[kMaxRegions];  // largest (most changed pixels) first
  int rawChangedPixels;         // pixels over threshold
  int changedPixels;            // after the isolated-pixel filter
  int blobCount;                // components found (at most kMaxComponents)
  bool blobsTruncated;          // more components existed than kMaxComponents
  int regionsDropped;           // qualifying regions beyond maxRegions
};

// Finite, positive size, inside the unit square (with the hub's float slack).
bool isValidNormalizedRect(const NormalizedRect &rect);

// Pixel rectangle that covers the normalized one (floor/ceil), clamped to the
// image. Matches the hub's normalized_roi_bounds().
PixelRect toPixelRect(const NormalizedRect &rect, int width, int height);

// mask[i] = 1 where any rectangle covers analysis pixel i, else 0.
// mask must hold kAnalysisPixels bytes.
void buildExclusionMask(const NormalizedRect *rects, int count, uint8_t *mask);

// reference/current: kAnalysisPixels grey bytes. excluded: mask from
// buildExclusionMask, or nullptr. scratch: kAnalysisPixels bytes; queue:
// kAnalysisPixels uint16_t. Both are overwritten.
void findRegions(const uint8_t *reference, const uint8_t *current, const uint8_t *excluded,
                 const Params &params, uint8_t *scratch, uint16_t *queue, Result &result);

}  // namespace motion_regions
