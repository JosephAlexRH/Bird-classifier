// Host unit test for src/motion_regions.cpp (the camera's motion box finder).
// Built and run by test/test_firmware_motion_regions.py, or by hand:
//   g++ -std=c++11 -Iinclude src/motion_regions.cpp test/firmware/motion_regions_test.cpp -o mr && ./mr

#include <stdio.h>
#include <string.h>

#include "motion_regions.h"

using namespace motion_regions;

namespace {

int failures = 0;

#define CHECK(condition)                                                     \
  do {                                                                       \
    if (!(condition)) {                                                      \
      printf("%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition);   \
      ++failures;                                                            \
    }                                                                        \
  } while (0)

uint8_t reference[kAnalysisPixels];
uint8_t current[kAnalysisPixels];
uint8_t excluded[kAnalysisPixels];
uint8_t scratch[kAnalysisPixels];
uint16_t queue[kAnalysisPixels];

void resetFrames(uint8_t value = 100) {
  memset(reference, value, sizeof(reference));
  memset(current, value, sizeof(current));
  memset(excluded, 0, sizeof(excluded));
}

void paint(uint8_t *frame, int left, int top, int width, int height, uint8_t value) {
  for (int y = top; y < top + height; ++y) {
    for (int x = left; x < left + width; ++x) frame[y * kAnalysisWidth + x] = value;
  }
}

Params defaults() {
  Params params;
  params.roi = {0, 0, kAnalysisWidth, kAnalysisHeight};
  params.globalRatio = 1.0f;
  params.threshold = 20;
  params.ratioThreshold = 0.15f;
  params.clipLow = 8;
  params.clipHigh = 247;
  params.minPixels = 3;
  params.mergeGap = 2;
  params.maxMergedSpan = 24;
  params.maxRegions = 4;
  return params;
}

Result run(const Params &params, const uint8_t *mask = nullptr) {
  Result result;
  findRegions(reference, current, mask, params, scratch, queue, result);
  return result;
}

bool boundsAre(const Region &region, int left, int top, int right, int bottom) {
  return region.bounds.left == left && region.bounds.top == top && region.bounds.right == right &&
         region.bounds.bottom == bottom;
}

void testNoChange() {
  resetFrames();
  const Result result = run(defaults());
  CHECK(result.regionCount == 0);
  CHECK(result.rawChangedPixels == 0);
}

void testSingleBlob() {
  resetFrames();
  paint(current, 10, 20, 5, 4, 30);  // a dark bird on a mid-grey background
  const Result result = run(defaults());
  CHECK(result.regionCount == 1);
  CHECK(boundsAre(result.regions[0], 10, 20, 15, 24));
  CHECK(result.regions[0].changedPixels == 20);
  CHECK(result.regions[0].blobs == 1);
}

void testGlobalLightChangeIsNotMotion() {
  resetFrames();
  memset(current, 130, sizeof(current));
  Params params = defaults();
  params.globalRatio = 1.3f;
  CHECK(run(params).regionCount == 0);
  // Without the normalisation every pixel would count as changed.
  params.globalRatio = 1.0f;
  CHECK(run(params).rawChangedPixels == kAnalysisPixels);
}

void testIsolatedPixelsAreDropped() {
  resetFrames();
  current[5 * kAnalysisWidth + 5] = 200;
  current[30 * kAnalysisWidth + 40] = 200;
  current[50 * kAnalysisWidth + 70] = 0;
  const Result result = run(defaults());
  CHECK(result.rawChangedPixels == 3);
  CHECK(result.changedPixels == 0);
  CHECK(result.regionCount == 0);
}

void testTwoBlobsLargestFirst() {
  resetFrames();
  paint(current, 5, 5, 3, 3, 200);    // 9 px
  paint(current, 50, 40, 6, 5, 200);  // 30 px
  const Result result = run(defaults());
  CHECK(result.regionCount == 2);
  CHECK(boundsAre(result.regions[0], 50, 40, 56, 45));
  CHECK(boundsAre(result.regions[1], 5, 5, 8, 8));
}

void testNearbyBlobsMerge() {
  resetFrames();
  paint(current, 10, 10, 3, 3, 200);
  paint(current, 15, 10, 3, 3, 200);  // two-pixel gap: one region
  const Result result = run(defaults());
  CHECK(result.regionCount == 1);
  CHECK(boundsAre(result.regions[0], 10, 10, 18, 13));
  CHECK(result.regions[0].blobs == 2);
  CHECK(result.regions[0].changedPixels == 18);

  Params params = defaults();
  params.mergeGap = 1;
  CHECK(run(params).regionCount == 2);
}

void testMergeStopsAtSpan() {
  resetFrames();
  paint(current, 0, 0, 20, 3, 200);
  paint(current, 21, 0, 20, 3, 200);  // close, but the union would be 41 px wide
  const Result result = run(defaults());
  CHECK(result.regionCount == 2);
}

void testExclusionMask() {
  resetFrames();
  paint(current, 5, 5, 4, 4, 200);
  paint(current, 60, 40, 4, 4, 200);
  const NormalizedRect zones[] = {{0.0f, 0.0f, 0.25f, 0.25f}};  // covers x<20, y<15
  buildExclusionMask(zones, 1, excluded);
  CHECK(excluded[0] == 1);
  CHECK(excluded[14 * kAnalysisWidth + 19] == 1);
  CHECK(excluded[15 * kAnalysisWidth + 19] == 0);
  CHECK(excluded[14 * kAnalysisWidth + 20] == 0);
  const Result result = run(defaults(), excluded);
  CHECK(result.regionCount == 1);
  CHECK(boundsAre(result.regions[0], 60, 40, 64, 44));
}

void testInvalidExclusionIsIgnored() {
  const NormalizedRect zones[] = {{0.9f, 0.0f, 0.5f, 0.5f}, {-0.1f, 0.0f, 0.2f, 0.2f}};
  buildExclusionMask(zones, 2, excluded);
  int covered = 0;
  for (int i = 0; i < kAnalysisPixels; ++i) covered += excluded[i];
  CHECK(covered == 0);
}

void testRoiLimitsSearch() {
  resetFrames();
  paint(current, 5, 5, 4, 4, 200);
  paint(current, 60, 40, 4, 4, 200);
  Params params = defaults();
  params.roi = {40, 30, 80, 60};
  const Result result = run(params);
  CHECK(result.regionCount == 1);
  CHECK(boundsAre(result.regions[0], 60, 40, 64, 44));
}

void testMaxRegionsAndDropped() {
  resetFrames();
  paint(current, 2, 2, 5, 5, 200);
  paint(current, 30, 2, 4, 4, 200);
  paint(current, 60, 2, 3, 3, 200);
  Params params = defaults();
  params.maxRegions = 1;
  const Result result = run(params);
  CHECK(result.regionCount == 1);
  CHECK(result.regionsDropped == 2);
  CHECK(boundsAre(result.regions[0], 2, 2, 7, 7));
}

void testMinPixels() {
  resetFrames();
  paint(current, 10, 10, 2, 1, 200);  // 2 px: kept by the neighbour filter, below minPixels
  paint(current, 40, 40, 3, 3, 200);
  const Result result = run(defaults());
  CHECK(result.regionCount == 1);
  CHECK(boundsAre(result.regions[0], 40, 40, 43, 43));
}

void testClipping() {
  resetFrames(250);  // bright, clipped sky
  paint(current, 10, 10, 3, 3, 252);  // still clipped: no information
  paint(current, 40, 30, 3, 3, 60);   // a dark bird against clipped sky: real
  const Result result = run(defaults());
  CHECK(result.regionCount == 1);
  CHECK(boundsAre(result.regions[0], 40, 30, 43, 33));
}

void testManyBlobsTruncates() {
  resetFrames();
  for (int y = 0; y + 2 <= kAnalysisHeight; y += 4) {
    for (int x = 0; x + 2 <= kAnalysisWidth; x += 4) paint(current, x, y, 2, 2, 200);
  }
  Params params = defaults();
  params.mergeGap = 0;
  const Result result = run(params);
  CHECK(result.blobsTruncated);
  CHECK(result.blobCount == kMaxComponents);
  CHECK(result.regionCount == kMaxRegions);
}

void testWholeFrameChange() {
  resetFrames();
  memset(current, 200, sizeof(current));
  const Result result = run(defaults());
  CHECK(result.regionCount == 1);
  CHECK(boundsAre(result.regions[0], 0, 0, 80, 60));
  CHECK(result.regions[0].changedPixels == kAnalysisPixels);
}

void testToPixelRect() {
  const PixelRect rect = toPixelRect({0.1f, 0.1f, 0.2f, 0.2f}, kAnalysisWidth, kAnalysisHeight);
  CHECK(rect.left == 8 && rect.top == 6 && rect.right == 24 && rect.bottom == 18);
  const PixelRect full = toPixelRect({0.0f, 0.0f, 1.0f, 1.0f}, kAnalysisWidth, kAnalysisHeight);
  CHECK(full.left == 0 && full.top == 0 && full.right == 80 && full.bottom == 60);
  const PixelRect partial = toPixelRect({0.01f, 0.0f, 0.01f, 0.5f}, kAnalysisWidth,
                                        kAnalysisHeight);
  CHECK(partial.left == 0 && partial.right == 2);  // covers every pixel it touches
}

}  // namespace

int main() {
  testNoChange();
  testSingleBlob();
  testGlobalLightChangeIsNotMotion();
  testIsolatedPixelsAreDropped();
  testTwoBlobsLargestFirst();
  testNearbyBlobsMerge();
  testMergeStopsAtSpan();
  testExclusionMask();
  testInvalidExclusionIsIgnored();
  testRoiLimitsSearch();
  testMaxRegionsAndDropped();
  testMinPixels();
  testClipping();
  testManyBlobsTruncates();
  testWholeFrameChange();
  testToPixelRect();
  if (failures == 0) printf("motion_regions: all tests passed\n");
  return failures == 0 ? 0 : 1;
}
