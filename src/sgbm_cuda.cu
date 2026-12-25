// OpenCV StereoSGBM, MODE_SGBM_3WAY, on NVIDIA GPUs.
//
// Reproduces cv::StereoSGBM::compute (minDisparity 0, disp12MaxDiff 1,
// preFilterCap 0) up to, but not including, its 3x3 median and speckle
// filters, with the same integer arithmetic, so the result is bit-identical.
// The algorithm is that of sgbm.metal, which documents OpenCV's quirks; the
// kernels are laid out for CUDA:
//
//   prep_kernel   Birchfield-Tomasi inputs per pixel.
//   cost_kernel   pixel costs summed over the block's width, one thread per
//                 disparity, sliding along a tile of columns.
//   down_kernel   those summed over the block's height (matching cost C) and
//                 the top-to-bottom path, one warp per column.
//   across_kernel left-to-right and right-to-left paths, winner-take-all,
//                 uniqueness, subpixel fit and left-right check, one warp per
//                 row.
//
// OpenCV splits the image into 4 horizontal stripes and restarts the top
// path in each after a warm-up overlap. Rows are processed in bands of Rs
// rows per stripe to bound memory. A warp's lane l owns disparities
// l + 32 * j.
#include "sgbm_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace einstar::detail {
namespace {

constexpr int kStripes = 4;
constexpr int kInf = 0x7fff;     // SHRT_MAX, OpenCV's "no neighbour" cost
constexpr int kCap = 15;         // OpenCV's ftzero for preFilterCap 0
constexpr short kInvalid = -16;  // (minDisparity - 1) * 16
constexpr int kTile = 384;       // columns per cost_kernel block
constexpr unsigned kAll = 0xffffffffu;

struct Params {
  int W, H;    // image size
  int D;       // disparities, searched over [0, D)
  int width1;  // W - D: columns that get a disparity, starting at column D
  int half;    // block_size / 2
  int P1, P2;
  int uniqueness;
  int stripe_sz, overlap;  // rows per stripe, warm-up rows before each after the first
  int Rs, band;            // rows per stripe in a band, current band
  int src[kStripes];       // first row of each stripe, warm-up included
  int rows[kStripes];      // rows each stripe processes
  // Rows of the cost volume per stripe: the band's plus the block's.
  __host__ __device__ int cost_rows() const { return Rs + 2 * half + 1; }
  __host__ __device__ size_t cost_at(int s, int i, int x) const {
    return (size_t(s * cost_rows() + i) * width1 + x) * D;
  }
  __host__ __device__ size_t path_at(int s, int r, int x) const { return (size_t(s * Rs + r) * width1 + x) * D; }
};

// OpenCV's calcPixelCostBT row buffer value: channel 0 is the clipped Sobel
// response, channel 1 the raw intensity; both are kCap at the border columns.
__device__ int prow(const unsigned char* img, int W, int H, int x, int y, int ch) {
  if (x <= 0 || x >= W - 1) return kCap;
  const unsigned char* r = img + size_t(y) * W;
  if (ch == 1) return r[x];
  const unsigned char* rn = img + size_t(max(y - 1, 0)) * W;
  const unsigned char* rs = img + size_t(min(y + 1, H - 1)) * W;
  const int v = (int(r[x + 1]) - int(r[x - 1])) * 2 + int(rn[x + 1]) - int(rn[x - 1]) + int(rs[x + 1]) - int(rs[x - 1]);
  return min(max(v, -kCap), kCap) + kCap;
}

// Value and the min/max of its half-pixel neighbours.
__device__ uchar4 bt_value(const unsigned char* img, int W, int H, int x, int y, int ch) {
  const int u = prow(img, W, H, x, y, ch);
  const int ul = x > 0 ? (u + prow(img, W, H, x - 1, y, ch)) / 2 : u;
  const int ur = x < W - 1 ? (u + prow(img, W, H, x + 1, y, ch)) / 2 : u;
  return make_uchar4(u, min(min(ul, ur), u), max(max(ul, ur), u), 0);
}

// out: [H][W][2], channels 0 and 1.
__global__ void prep_kernel(const unsigned char* img, uchar4* out, int W, int H) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  const size_t i = (size_t(y) * W + x) * 2;
  for (int ch = 0; ch < 2; ++ch) out[i + ch] = bt_value(img, W, H, x, y, ch);
}

__device__ __forceinline__ int bt_cost(uchar4 a, uchar4 b) {
  const int c0 = max(0, max(int(a.x) - int(b.z), int(b.y) - int(a.x)));
  const int c1 = max(0, max(int(b.x) - int(a.z), int(a.y) - int(b.x)));
  return min(c0, c1);
}

// Cost volume [stripe][cost row][x][d]: pixel costs of image row
// clamp(src + band start - half - 1 + i) summed over columns x - half ..
// x + half (clamped). One block per row and tile of columns, one thread per
// disparity.
__global__ void cost_kernel(const uchar4* PL, const uchar4* PR, unsigned short* cost, Params p) {
  extern __shared__ uchar4 cost_shared[];
  const int s = blockIdx.z, i = blockIdx.y, d = threadIdx.x;
  const int x0 = blockIdx.x * kTile, x1 = min(x0 + kTile, p.width1);
  const int first = p.band * p.Rs;
  if (first >= p.rows[s] || i >= min(p.Rs, p.rows[s] - first) + 2 * p.half + 1) return;
  const int y = min(max(p.src[s] + first - p.half - 1 + i, p.src[s]), p.H - 1);
  // Left columns [lo, hi) of the tile and the right columns they can match.
  const int lo = max(x0 - p.half - 1, 0), hi = min(x1 + p.half, p.width1);
  uchar4* L = cost_shared;                    // left column D + lo + k
  uchar4* R = cost_shared + (hi - lo) * 2;    // right column lo + 1 + k
  const uchar4* rowL = PL + (size_t(y) * p.W + p.D + lo) * 2;
  const uchar4* rowR = PR + (size_t(y) * p.W + lo + 1) * 2;
  for (int k = d; k < (hi - lo) * 2; k += p.D) L[k] = rowL[k];
  for (int k = d; k < (hi - lo + p.D - 1) * 2; k += p.D) R[k] = rowR[k];
  __syncthreads();
  auto pixel = [&](int x) {
    x = min(max(x, 0), p.width1 - 1) - lo;
    const uchar4 *a = L + x * 2, *b = R + (x + p.D - 1 - d) * 2;
    return bt_cost(a[0], b[0]) + (bt_cost(a[1], b[1]) >> 2);
  };
  int sum = 0;
  for (int k = -p.half; k <= p.half; ++k) sum += pixel(x0 + k);
  unsigned short* out = cost + p.cost_at(s, i, x0) + d;
  for (int x = x0;;) {
    *out = sum;
    if (++x >= x1) break;
    out += p.D;
    sum += pixel(x + p.half) - pixel(x - p.half - 1);
  }
}

__device__ __forceinline__ int warp_min(int v) {
  for (int k = 16; k; k >>= 1) v = min(v, __shfl_xor_sync(kAll, v, k));
  return v;
}

// One step of an SGM path, in place: L(d) = C(d) + min(L(d), L(d +- 1) + P1,
// minL + P2) - (minL + P2), with C already holding the +P2 offset as in
// OpenCV. L points at disparity 0 of a shared vector whose element D is
// kInf. cost(j, d) supplies C and visit(j, d, L(d)) receives the result.
// Returns the warp's minimum.
template <class Cost, class Visit>
__device__ __forceinline__ int sgm_step(short* L, int min_prev, int lane, const Params& p, Cost cost, Visit visit) {
  const int mp2 = min_prev + p.P2;
  int lane_min = kInf;
  int carry = kInf;  // lane 0: the previous slot's last value before its update
  for (int d = lane; d < ((p.D + 31) & ~31); d += 32) {
    const bool ok = d < p.D;
    const int same = ok ? L[d] : kInf;
    const int above = ok ? L[d + 1] : kInf;
    const int below = lane ? (ok ? L[d - 1] : kInf) : carry;
    carry = __shfl_sync(kAll, same, 31);  // also keeps all reads of this slot before its writes
    __syncwarp();
    if (ok) {
      const int v = cost(d) + min(min(below, above) + p.P1, min(same, mp2)) - mp2;
      L[d] = short(v);
      lane_min = min(lane_min, v);
      visit(d, v);
    }
    __syncwarp();
  }
  return warp_min(lane_min);
}

// Replaces cost rows [0, Rs) by the matching cost C (block sums + P2) and
// writes the top path's cost. carry: [stripe][x][d], the path at the end of
// the previous band.
__global__ void down_kernel(unsigned short* cost, unsigned short* path, short* carry, Params p) {
  extern __shared__ short down_shared[];
  const int s = blockIdx.y, x = blockIdx.x, lane = threadIdx.x;
  const int first = p.band * p.Rs;
  if (first >= p.rows[s]) return;
  const int nr = min(p.Rs, p.rows[s] - first);
  const int rows = 2 * p.half + 1;
  const size_t cost_stride = size_t(p.width1) * p.D;
  unsigned short* c = cost + p.cost_at(s, 0, x);
  unsigned short* t = path + p.path_at(s, 0, x);
  short* saved = carry + (size_t(s) * p.width1 + x) * p.D;
  short* L = down_shared;
  int m = first ? kInf : 0;
  for (int d = lane; d < p.D; d += 32) {
    L[d] = first ? saved[d] : short(0);
    if (first) m = min(m, int(L[d]));
  }
  if (lane == 0) L[p.D] = kInf;
  int min_prev = warp_min(m);
  __syncwarp();
  for (int r = 0; r < nr; ++r, c += cost_stride, t += cost_stride) {
    // Rows r + 1 .. r + 2 * half + 1 hold the block. Row r, needed only
    // before now, takes the block's sum: from the row above it slides.
    min_prev = sgm_step(
        L, min_prev, lane, p,
        [&](int d) {
          int v;
          if (r == 0) {
            v = p.P2;
            for (int k = 1; k <= rows; ++k) v += c[k * cost_stride + d];
          } else {
            v = int(*(c - cost_stride + d)) + c[rows * cost_stride + d] - c[d];
          }
          c[d] = v;
          return v;
        },
        [&](int d, int v) { t[d] = v; });
  }
  for (int d = lane; d < p.D; d += 32) saved[d] = L[d];
}

// out, d2, d2c: [H][W] disparity in 1/16 pixel, and the pseudo right
// disparity and its cost for the left-right check.
__global__ void across_kernel(const unsigned short* cost, unsigned short* path, short* out_image, short* d2_image,
                              short* d2c_image, Params p) {
  extern __shared__ short across_shared[];
  const int s = blockIdx.y, r = blockIdx.x, lane = threadIdx.x;
  const int first = p.band * p.Rs;
  if (first + r >= p.rows[s]) return;
  // Output row; see horiz_pass in sgbm.metal for images under ~16 rows.
  const int yp = p.src[s] + first + r;
  const int y = s == 0 ? yp : yp - p.src[s] - p.overlap + s * p.stripe_sz;
  if (y < s * p.stripe_sz || y >= min((s + 1) * p.stripe_sz, p.H)) return;  // warm-up row
  const int W = p.W, D = p.D;
  short* out = out_image + size_t(y) * W;  // already kInvalid
  short* d2 = d2_image + size_t(y) * W;    // already kInvalid
  short* d2c = d2c_image + size_t(y) * W;  // already kInf
  const unsigned short* c = cost + p.cost_at(s, r, 0);
  unsigned short* t = path + p.path_at(s, r, 0);
  short* L = across_shared;
  short* T = across_shared + D + 1;  // total cost of the current pixel
  auto reset = [&] {
    for (int d = lane; d < D; d += 32) L[d] = 0;
    if (lane == 0) L[D] = kInf;
    __syncwarp();
  };

  // Left to right: replace the top path cost by top + left.
  reset();
  int min_prev = 0;
  for (int x = 0; x < p.width1; ++x, c += D, t += D)
    min_prev = sgm_step(
        L, min_prev, lane, p, [&](int d) { return int(c[d]); }, [&](int d, int v) { t[d] += v; });

  // Right to left: total cost, best disparity, uniqueness, subpixel fit.
  reset();
  min_prev = 0;
  for (int x = p.width1 - 1; x >= 0; --x) {
    c -= D;
    t -= D;
    int low = kInf, last = -1;  // this lane's minimum and the last disparity reaching it
    min_prev = sgm_step(
        L, min_prev, lane, p, [&](int d) { return int(c[d]); },
        [&](int d, int v) {
          v += t[d];  // no saturation, see sgbm_metal_supports
          T[d] = short(v);
          if (v <= low) low = v, last = d;
        });
    const int min_cost = warp_min(low);
    // OpenCV's SIMD winner-take-all keeps, for each d % 8, the last
    // disparity reaching the minimum, then the smallest of those.
    int best = low == min_cost ? last : -1;
    best = max(best, __shfl_xor_sync(kAll, best, 8));
    best = max(best, __shfl_xor_sync(kAll, best, 16));
    best = best < 0 ? kInf : best;
    for (int k = 4; k; k >>= 1) best = min(best, __shfl_xor_sync(kAll, best, k));
    if (p.uniqueness > 0) {
      // Ambiguous when another disparity costs at most this (OpenCV's SIMD test).
      const int thresh = (100 * min_cost) / (100 - p.uniqueness);
      bool ambiguous = false;
      if (low <= thresh)
        for (int d = lane; d < D; d += 32) ambiguous |= T[d] <= thresh && abs(d - best) > 1;
      if (__any_sync(kAll, ambiguous)) continue;
    }
    if (lane == 0) {
      const int xc = x + D, x2 = xc - best;
      if (x2 >= 0 && x2 < W && d2c[x2] > min_cost) {
        d2c[x2] = short(min_cost);
        d2[x2] = short(best);
      }
      int disp = best * 16;
      if (0 < best && best < D - 1) {
        const int sm = T[best - 1], sp = T[best + 1];
        const int denom2 = max(sm + sp - 2 * min_cost, 1);
        disp += ((sm - sp) * 16 + denom2) / (denom2 * 2);
      }
      out[xc] = short(disp);
    }
    __syncwarp();  // T is rewritten for the next pixel
  }
}

// Pseudo left-right check against the right disparities.
__global__ void check_kernel(const short* in, const short* d2_image, short* out, int W, int H, int D) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  const size_t row = size_t(y) * W;
  const short* d2 = d2_image + row;
  int d1 = in[row + x];
  if (x >= D && d1 != kInvalid) {
    const int dl = d1 >> 4, dh = (d1 + 15) >> 4;
    const int xl = x - dl, xh = x - dh;
    if (0 <= xl && xl < W && d2[xl] >= 0 && abs(d2[xl] - dl) > 1 && 0 <= xh && xh < W && d2[xh] >= 0 &&
        abs(d2[xh] - dh) > 1)
      d1 = kInvalid;
  }
  out[row + x] = short(d1);
}

__global__ void fill_kernel(short* a, short va, short* b, short vb, short* c, short vc, int W, int H) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  const size_t i = size_t(y) * W + x;
  a[i] = va, b[i] = vb, c[i] = vc;
}

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("einstar CUDA SGBM: ") + what + ": " + cudaGetErrorString(e));
}

// Grow-only device buffer.
template <class T>
class Buffer {
 public:
  T* get(size_t n) {
    if (n > size_) {
      release();
      check(cudaMalloc(&data_, n * sizeof(T)), "allocation");
      size_ = n;
    }
    return data_;
  }
  void release() {
    if (data_) cudaFree(data_);
    data_ = nullptr;
    size_ = 0;
  }
  size_t bytes() const { return size_ * sizeof(T); }

 private:
  T* data_ = nullptr;
  size_t size_ = 0;
};

// Kept for the life of the process: freeing them from a static destructor
// could run after the CUDA runtime's own shutdown.
struct Buffers {
  Buffer<unsigned char> left, right;
  Buffer<uchar4> pl, pr;
  Buffer<unsigned short> cost, path;
  Buffer<short> carry, raw, d2, d2c, out;
};

// Upper bound for the cost and path volumes; sets the band height.
constexpr size_t kVolumeBudget = size_t(1200) << 20;

}  // namespace

bool cuda_device_present() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

void cuda_sgbm_run(const std::uint8_t* left, const std::uint8_t* right, const CudaSgbmParams& c, std::int16_t* result) {
  static Buffers& b = *new Buffers;
  // Sleep while the GPU works: by default a thread that waits for it keeps a
  // processor busy, and the other frames need that.
  [[maybe_unused]] static const cudaError_t sleeps = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
  cudaGetLastError();  // forget errors of other CUDA users
  Params p{};
  p.W = c.width;
  p.H = c.height;
  p.D = c.num_disparities;
  p.width1 = p.W - p.D;
  p.half = c.block_size / 2;
  p.P1 = c.p1;
  p.P2 = c.p2;
  p.uniqueness = c.uniqueness_ratio;
  // OpenCV's fixed stripes (computeDisparity3WaySGBM<4>).
  p.stripe_sz = (p.H + kStripes - 1) / kStripes;
  p.overlap = p.half + 1 + (p.stripe_sz + 9) / 10;
  int max_rows = 0;
  for (int s = 0; s < kStripes; ++s) {
    p.src[s] = std::max(std::min(s * p.stripe_sz - p.overlap, p.H), 0);
    p.rows[s] = std::max(0, std::min((s + 1) * p.stripe_sz, p.H) - p.src[s]);
    max_rows = std::max(max_rows, p.rows[s]);
  }
  const size_t cells = size_t(p.width1) * p.D;  // per row
  size_t free_bytes = 0, total_bytes = 0;
  check(cudaMemGetInfo(&free_bytes, &total_bytes), "device memory query");
  const size_t budget = std::min(kVolumeBudget, (free_bytes + b.cost.bytes() + b.path.bytes()) / 4 * 3);
  const size_t row_bytes = kStripes * cells * 2;  // one row per stripe of either volume
  const long fit = long(budget / row_bytes) - (2 * p.half + 1);
  p.Rs = int(std::min<long>(std::max<long>(fit / 2, 4), max_rows));
  // Equal bands: a short last one would leave the GPU mostly idle.
  const int bands = (max_rows + p.Rs - 1) / p.Rs;
  p.Rs = (max_rows + bands - 1) / bands;

  const size_t pixels = size_t(p.W) * p.H;
  unsigned char *L = b.left.get(pixels), *R = b.right.get(pixels);
  uchar4 *PL = b.pl.get(pixels * 2), *PR = b.pr.get(pixels * 2);
  unsigned short* cost = b.cost.get(kStripes * size_t(p.cost_rows()) * cells);
  unsigned short* path = b.path.get(kStripes * size_t(p.Rs) * cells);
  short *carry = b.carry.get(kStripes * cells), *raw = b.raw.get(pixels), *d2 = b.d2.get(pixels),
        *d2c = b.d2c.get(pixels), *out = b.out.get(pixels);
  check(cudaMemcpy(L, left, pixels, cudaMemcpyHostToDevice), "upload");
  check(cudaMemcpy(R, right, pixels, cudaMemcpyHostToDevice), "upload");

  const dim3 pixel_block(32, 8), pixel_grid((p.W + 31) / 32, (p.H + 7) / 8);
  fill_kernel<<<pixel_grid, pixel_block>>>(raw, kInvalid, d2, kInvalid, d2c, short(kInf), p.W, p.H);
  prep_kernel<<<pixel_grid, pixel_block>>>(L, PL, p.W, p.H);
  prep_kernel<<<pixel_grid, pixel_block>>>(R, PR, p.W, p.H);
  const int tile = std::min(kTile, p.width1) + 2 * p.half + 1;
  const size_t tile_bytes = size_t(2 * tile + p.D) * 2 * sizeof(uchar4);
  for (p.band = 0; p.band < bands; ++p.band) {
    cost_kernel<<<dim3((p.width1 + kTile - 1) / kTile, p.cost_rows(), kStripes), p.D, tile_bytes>>>(PL, PR, cost, p);
    down_kernel<<<dim3(p.width1, kStripes), 32, (p.D + 1) * sizeof(short)>>>(cost, path, carry, p);
    across_kernel<<<dim3(p.Rs, kStripes), 32, (2 * p.D + 1) * sizeof(short)>>>(cost, path, raw, d2, d2c, p);
    check(cudaGetLastError(), "launch");
  }
  check_kernel<<<pixel_grid, pixel_block>>>(raw, d2, out, p.W, p.H, p.D);
  check(cudaGetLastError(), "launch");
  check(cudaMemcpy(result, out, pixels * sizeof(short), cudaMemcpyDeviceToHost), "stereo matching");
}

}  // namespace einstar::detail
