#include "motion_regions.h"

#include <math.h>
#include <string.h>

namespace motion_regions {

namespace {

constexpr uint8_t kChanged = 1;
constexpr uint8_t kKept = 2;
constexpr uint8_t kVisited = 4;

struct Blob {
  int left;
  int top;
  int right;   // exclusive
  int bottom;  // exclusive
  int pixels;
  int blobs;
  bool alive;
};

int clampInt(int value, int low, int high) {
  return value < low ? low : (value > high ? high : value);
}

int gapBetween(const Blob &a, const Blob &b) {
  int dx = 0;
  if (b.left >= a.right) dx = b.left - a.right;
  else if (a.left >= b.right) dx = a.left - b.right;
  int dy = 0;
  if (b.top >= a.bottom) dy = b.top - a.bottom;
  else if (a.top >= b.bottom) dy = a.top - b.bottom;
  return dx > dy ? dx : dy;
}

}  // namespace

bool isValidNormalizedRect(const NormalizedRect &rect) {
  return isfinite(rect.x) && isfinite(rect.y) && isfinite(rect.width) && isfinite(rect.height) &&
         rect.x >= 0.0f && rect.y >= 0.0f && rect.width > 0.0f && rect.height > 0.0f &&
         rect.x + rect.width <= 1.000001f && rect.y + rect.height <= 1.000001f;
}

PixelRect toPixelRect(const NormalizedRect &rect, int width, int height) {
  PixelRect pixels;
  pixels.left = static_cast<int16_t>(clampInt(static_cast<int>(floorf(rect.x * width)), 0, width));
  pixels.top = static_cast<int16_t>(clampInt(static_cast<int>(floorf(rect.y * height)), 0, height));
  pixels.right = static_cast<int16_t>(
      clampInt(static_cast<int>(ceilf((rect.x + rect.width) * width)), 0, width));
  pixels.bottom = static_cast<int16_t>(
      clampInt(static_cast<int>(ceilf((rect.y + rect.height) * height)), 0, height));
  return pixels;
}

void buildExclusionMask(const NormalizedRect *rects, int count, uint8_t *mask) {
  memset(mask, 0, kAnalysisPixels);
  if (rects == nullptr) return;
  for (int index = 0; index < count && index < kMaxExclusions; ++index) {
    if (!isValidNormalizedRect(rects[index])) continue;
    const PixelRect zone = toPixelRect(rects[index], kAnalysisWidth, kAnalysisHeight);
    for (int y = zone.top; y < zone.bottom; ++y) {
      memset(mask + y * kAnalysisWidth + zone.left, 1, zone.right - zone.left);
    }
  }
}

void findRegions(const uint8_t *reference, const uint8_t *current, const uint8_t *excluded,
                 const Params &params, uint8_t *scratch, uint16_t *queue, Result &result) {
  memset(&result, 0, sizeof(result));
  memset(scratch, 0, kAnalysisPixels);

  const int left = clampInt(params.roi.left, 0, kAnalysisWidth);
  const int top = clampInt(params.roi.top, 0, kAnalysisHeight);
  const int right = clampInt(params.roi.right, left, kAnalysisWidth);
  const int bottom = clampInt(params.roi.bottom, top, kAnalysisHeight);
  const float ratio = params.globalRatio > 0.0f && isfinite(params.globalRatio)
                          ? params.globalRatio
                          : 1.0f;

  // 1. Per-pixel change, with the same global-light normalisation and the
  //    same two-part test (absolute and relative residual) as the block decision.
  for (int y = top; y < bottom; ++y) {
    for (int x = left; x < right; ++x) {
      const int index = y * kAnalysisWidth + x;
      if (excluded != nullptr && excluded[index]) continue;
      const int was = reference[index];
      const int now = current[index];
      const bool bothLow = was <= params.clipLow && now <= params.clipLow;
      const bool bothHigh = was >= params.clipHigh && now >= params.clipHigh;
      if (bothLow || bothHigh) continue;
      const float expected = ratio * was;
      const float residual = fabsf(now - expected);
      if (residual > params.threshold &&
          residual > params.ratioThreshold * (expected > 1.0f ? expected : 1.0f)) {
        scratch[index] = kChanged;
        ++result.rawChangedPixels;
      }
    }
  }

  // 2. Drop isolated pixels: keep a changed pixel only if one of its eight
  //    neighbours changed too. Sensor and JPEG noise is mostly single pixels.
  for (int y = top; y < bottom; ++y) {
    for (int x = left; x < right; ++x) {
      const int index = y * kAnalysisWidth + x;
      if (!(scratch[index] & kChanged)) continue;
      bool supported = false;
      for (int ny = y - 1; ny <= y + 1 && !supported; ++ny) {
        if (ny < top || ny >= bottom) continue;
        for (int nx = x - 1; nx <= x + 1; ++nx) {
          if (nx < left || nx >= right || (nx == x && ny == y)) continue;
          if (scratch[ny * kAnalysisWidth + nx] & kChanged) {
            supported = true;
            break;
          }
        }
      }
      if (supported) {
        scratch[index] |= kKept;
        ++result.changedPixels;
      }
    }
  }

  // 3. 8-connected components by flood fill. Static rather than on the stack:
  //    the camera's motion task has an 8 KB stack and only one caller runs this.
  static Blob blobs[kMaxComponents];
  int blobCount = 0;
  for (int y = top; y < bottom; ++y) {
    for (int x = left; x < right; ++x) {
      const int seed = y * kAnalysisWidth + x;
      if (!(scratch[seed] & kKept) || (scratch[seed] & kVisited)) continue;
      Blob blob = {x, y, x + 1, y + 1, 0, 1, true};
      int head = 0;
      int tail = 0;
      queue[tail++] = static_cast<uint16_t>(seed);
      scratch[seed] |= kVisited;
      while (head < tail) {
        const int index = queue[head++];
        const int cx = index % kAnalysisWidth;
        const int cy = index / kAnalysisWidth;
        ++blob.pixels;
        if (cx < blob.left) blob.left = cx;
        if (cx + 1 > blob.right) blob.right = cx + 1;
        if (cy < blob.top) blob.top = cy;
        if (cy + 1 > blob.bottom) blob.bottom = cy + 1;
        for (int ny = cy - 1; ny <= cy + 1; ++ny) {
          if (ny < top || ny >= bottom) continue;
          for (int nx = cx - 1; nx <= cx + 1; ++nx) {
            if (nx < left || nx >= right) continue;
            const int next = ny * kAnalysisWidth + nx;
            if ((scratch[next] & kKept) && !(scratch[next] & kVisited)) {
              scratch[next] |= kVisited;
              queue[tail++] = static_cast<uint16_t>(next);
            }
          }
        }
      }
      if (blobCount < kMaxComponents) {
        blobs[blobCount++] = blob;
      } else {
        result.blobsTruncated = true;
      }
    }
  }
  result.blobCount = blobCount;

  // 4. Merge nearby blobs (a bird split by a twig, two birds side by side)
  //    while the merged box stays small enough to be one detector crop.
  const int gap = params.mergeGap < 0 ? 0 : params.mergeGap;
  const int span = params.maxMergedSpan < 1 ? 1 : params.maxMergedSpan;
  bool merged = true;
  while (merged) {
    merged = false;
    for (int i = 0; i < blobCount; ++i) {
      if (!blobs[i].alive) continue;
      for (int j = i + 1; j < blobCount; ++j) {
        if (!blobs[j].alive || gapBetween(blobs[i], blobs[j]) > gap) continue;
        const int unionLeft = blobs[i].left < blobs[j].left ? blobs[i].left : blobs[j].left;
        const int unionTop = blobs[i].top < blobs[j].top ? blobs[i].top : blobs[j].top;
        const int unionRight = blobs[i].right > blobs[j].right ? blobs[i].right : blobs[j].right;
        const int unionBottom =
            blobs[i].bottom > blobs[j].bottom ? blobs[i].bottom : blobs[j].bottom;
        if (unionRight - unionLeft > span || unionBottom - unionTop > span) continue;
        blobs[i].left = unionLeft;
        blobs[i].top = unionTop;
        blobs[i].right = unionRight;
        blobs[i].bottom = unionBottom;
        blobs[i].pixels += blobs[j].pixels;
        blobs[i].blobs += blobs[j].blobs;
        blobs[j].alive = false;
        merged = true;
      }
    }
  }

  // 5. Keep the largest regions that pass the size floor.
  const int maxRegions = clampInt(params.maxRegions, 1, kMaxRegions);
  const int minPixels = params.minPixels < 1 ? 1 : params.minPixels;
  while (true) {
    int best = -1;
    for (int i = 0; i < blobCount; ++i) {
      if (!blobs[i].alive || blobs[i].pixels < minPixels) continue;
      if (best < 0 || blobs[i].pixels > blobs[best].pixels) best = i;
    }
    if (best < 0) break;
    blobs[best].alive = false;
    if (result.regionCount >= maxRegions) {
      ++result.regionsDropped;
      continue;
    }
    Region &region = result.regions[result.regionCount++];
    region.bounds.left = static_cast<int16_t>(blobs[best].left);
    region.bounds.top = static_cast<int16_t>(blobs[best].top);
    region.bounds.right = static_cast<int16_t>(blobs[best].right);
    region.bounds.bottom = static_cast<int16_t>(blobs[best].bottom);
    region.changedPixels = static_cast<uint16_t>(blobs[best].pixels);
    region.blobs = static_cast<uint8_t>(blobs[best].blobs > 255 ? 255 : blobs[best].blobs);
  }
}

}  // namespace motion_regions
