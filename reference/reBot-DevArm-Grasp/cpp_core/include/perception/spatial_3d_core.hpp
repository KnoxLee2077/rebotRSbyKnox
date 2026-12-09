// [领域: perception] L1 3D 空间体素与活体地图内核（邻域去噪、时序中值、反投影、Exact EDT、M3D1 网格、三态栅格、XY-8 连通域、PersistentWorldMapCore）。
// 契约：整数/布尔输出与 Python 基准逐位一致；内部仅在需要并行时经 BoundedWorkerPool 有界派发，max_qd_rad_s 以 NaN 表示无速度输入。
// rebot cpp_core — L1 3D spatial kernels (task book 20261208-03 T1/T2).
// Ports of the retired rust_core kernels (scene3d.rs / tristate_voxel.rs):
// integer/bool outputs bit-exact, f64 < 1e-9 vs Python truth, f32 <= 1 ULP.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rebot {

// ---------- shared helpers ----------
std::array<double, 16> inv4x4(const std::array<double, 16>& m);
double median1d(std::vector<double> col);
double quantileAxis(std::vector<double> col, double q);

// ---------- neighbor support filter (f32 exact) ----------
std::vector<bool> neighborSupportFilterCore(
    const float* mm, const bool* valid, int64_t h, int64_t w,
    double tol_mm, double rel_tol, int64_t min_count);

// ---------- temporal median denoiser ----------
class TemporalMedianCore {
 public:
  TemporalMedianCore(int64_t window, double min_depth_m, double max_depth_m);
  void reset();
  // Returns (med_mm flat f32, valid_med flat bool); throws on shape change.
  std::pair<std::vector<float>, std::vector<bool>> push(
      const float* mm, int64_t h, int64_t w);
  int64_t count() const { return count_; }
  int64_t window() const { return window_; }

 private:
  int64_t window_, cap_;
  double min_mm_, max_mm_;
  int64_t h_ = 0, w_ = 0;
  std::vector<float> buf_;
  int64_t head_ = 0, count_ = 0;
};

// ---------- backproject pixels -> base frame ----------
std::vector<double> backprojectPixelsCore(
    const double* vs, const double* us, const double* z_m, int64_t n,
    const std::array<double, 9>& k, const std::array<double, 16>& t_cam2base);

// ---------- exact squared-EDT (Felzenszwalb-Huttenlocher) ----------
std::vector<double> edt3d(const bool* obstacle, int64_t nx, int64_t ny, int64_t nz);

// ---------- build_voxel_esdf ----------
struct VoxelEsdfOut {
  std::vector<uint8_t> grid;   // 0 unseen / 1 free / 2 occ / 3 shadow(unk)
  std::vector<bool> occ;
  std::vector<bool> unk;
  std::vector<float> esdf;     // metres, voxel grid
  std::vector<float> esdf_slice;
  double esdf_slice_z_m = 0.0;
  std::vector<float> occ_xyzrgb;
  std::vector<float> unk_xyz;
  std::vector<bool> fg_keep;
  std::vector<int32_t> ix, iy, iz;
};

VoxelEsdfOut voxelEsdfCore(
    const double* pts_w, const float* pts_rgb, int64_t n_pts,
    const float* med_mm, int64_t h_img, int64_t w_img,
    const std::array<double, 9>& k, const std::array<double, 16>& t_corr,
    double voxel_size_m,
    double wx0, double wx1, double wy0, double wy1, double wz0, double wz1,
    int64_t voxel_min_points, int64_t object_min_voxels,
    double esdf_slice_z_m, double eff_min_h, bool carve_rays);

// ---------- M3D1 mesh packet ----------
inline constexpr float kMeshHeightTopM = 0.18f;

struct MeshOut {
  std::vector<uint8_t> packet;
  int64_t n_verts = 0, n_tris = 0, n_idx = 0;
  int64_t hm = 0, wm = 0, hi = 0, wi = 0, ms = 0, ds = 0;
  double build_ms = 0.0;
  bool empty_reason = false;
};

MeshOut meshCore(
    const float* mm_in, int64_t hi, int64_t wi,
    const uint8_t* bgr, bool bgr_ok,
    const std::array<double, 9>& k, const std::array<double, 16>& t_corr,
    int64_t ds_in, int64_t ms_in,
    double min_depth_m, double max_depth_m,
    double mesh_tear_mm, double mesh_tear_rel,
    double wx0, double wx1, double wy0, double wy1, double wz0, double wz1,
    const bool* self_mask, int64_t self_h, int64_t self_w,
    const bool* valid_mask, int64_t valid_h, int64_t valid_w,
    bool edge_neighbor, double n_tol, double n_rel, int64_t n_min,
    double eff_min_h, uint32_t seq);

// ---------- planning tri-state grid ----------
inline constexpr uint8_t kTriUnseen = 0;
inline constexpr uint8_t kTriFree = 1;
inline constexpr uint8_t kTriOcc = 2;
inline constexpr uint8_t kTriShadow = 3;
inline constexpr uint8_t kTriStale = 4;

struct TriStateBuildOut {
  std::vector<uint8_t> state;
  std::vector<bool> occ_raw;
  int64_t nx = 0, ny = 0, nz = 0;
  double origin[3] = {0, 0, 0};
  // [voxels, unseen, free, occ, occ_raw, shadow, valid_px, self_mask_px, all_zero]
  int64_t counts[9] = {0};
};

TriStateBuildOut buildTriStateCore(
    const double* dm_m, int64_t h, int64_t w,
    const std::array<double, 9>& k, const std::array<double, 16>& t_cb,
    double wx0, double wx1, double wy0, double wy1, double wz0, double wz1,
    double vs, double inflation_m, double lo_d, double hi_d,
    const bool* self_mask);

// ---------- OBB voxel counts ----------
// Columns: [free, occ, shadow, unseen, out, intersecting]
std::array<int64_t, 6> obbSingleCounts(
    const uint8_t* grid, int64_t nx, int64_t ny, int64_t nz,
    const double origin[3], double vs,
    const double r[9], const double center[3], const double size_m[3]);

// ---------- occ XY connected components ----------
struct OccCcOut {
  std::vector<int32_t> labels;   // (nx, ny)
  std::vector<int64_t> n_voxels;
  std::vector<int64_t> bounds_ixyz;  // (B, 6) [x0,y0,z0,x1,y1,z1]
  int64_t nx = 0, ny = 0;
};
OccCcOut occConnectedComponentsStatsCore(
    const bool* occ, int64_t nx, int64_t ny, int64_t nz, int64_t min_voxels);

// ---------- persistent world map ----------
class PersistentWorldMapCore {
 public:
  PersistentWorldMapCore(
      double wx0, double wx1, double wy0, double wy1, double wz0, double wz1,
      double voxel_size_m, double min_depth_m, double max_depth_m,
      int64_t l_occ, int64_t l_free, int64_t l_min, int64_t l_max,
      int64_t occ_thresh, int64_t free_thresh,
      double no_carve_band_m, double still_qd_rad_s, double skip_qd_rad_s,
      double moving_weight_scale, double inflation_m, double memory_tint_scale,
      int64_t max_render_voxels);

  // mode: "still"|"moving"|"skipped"
  struct IntegrateOut {
    std::string mode;
    double weight;
    uint32_t seq;
    int64_t n_occ, n_free;
    uint64_t n_skipped_fast;
    double integrate_ms;
  };
  IntegrateOut integrateFrame(
      const double* dm_m, const uint8_t* bgr, int64_t h, int64_t w,
      const std::array<double, 9>& k, const std::array<double, 16>& t_cb,
      const bool* self_mask, double max_qd_rad_s /*NaN = none*/);

  void carveObb(const double r[9], const double center[3], const double size[3]);
  void stampObb(const double r[9], const double center[3], const double size[3],
                uint8_t rgb0, uint8_t rgb1, uint8_t rgb2);
  int64_t markStaleBox(const double lo[3], const double hi[3]);

  // (N,6) counts over state (occ_inflated swapped to OCC when use_inflated).
  std::vector<int64_t> queryObbBatch(
      const double* r_mats, const double* centers, const double* sizes,
      int64_t n, bool use_inflated);

  struct DisplayOut {
    std::vector<float> occ_xyzrgb;  // (N,6)
    std::vector<float> unk_xyz;     // (N,3)
    std::vector<float> esdf_slice;  // (nx, ny)
    double slice_z_m = 0.0;
  };
  DisplayOut exportDisplay(double esdf_slice_z_m, const double* t_level /*16 or null*/,
                           double min_height_m);

  void reset();

  int64_t nx() const { return nx_; }
  int64_t ny() const { return ny_; }
  int64_t nz() const { return nz_; }
  uint32_t seq() const { return seq_; }
  bool dirtyEdt() const { return dirty_edt_; }
  double lastIntegrateMs() const { return last_integrate_ms_; }
  double lastEdtMs() const { return last_edt_ms_; }
  uint64_t nSkippedFast() const { return n_skipped_fast_; }
  const std::vector<uint8_t>& state() const { return state_; }
  const std::vector<int8_t>& logOdds() const { return log_odds_; }
  const std::vector<uint32_t>& lastSeenSeq() const { return last_seen_seq_; }
  const std::vector<float>& esdfM() { ensureEdt(); return esdf_m_; }
  const std::vector<bool>& occInflated() { ensureEdt(); return occ_inflated_; }
  void stateCounts(int64_t& unseen, int64_t& free, int64_t& occ,
                   int64_t& shadow, int64_t& stale) const;
  // Flat pointer access for zero-copy views into EnvFieldView.
  const uint8_t* stateData() const { return state_.data(); }
  const float* esdfData() { ensureEdt(); return esdf_m_.data(); }
  double voxelSize() const { return vs_; }
  const double* origin() const { return origin_; }

 private:
  void ensureEdt();
  std::pair<int64_t, int64_t> countOccFree() const;
  void applyObb(const double r[9], const double center[3], const double size[3],
                bool stamp, uint8_t rgb[3]);

  int64_t nx_, ny_, nz_, total_;
  double vs_;
  double origin_[3];
  double min_depth_m_, max_depth_m_;
  int64_t l_occ_, l_free_, l_min_, l_max_, occ_thresh_, free_thresh_;
  double no_carve_band_m_, still_qd_rad_s_, skip_qd_rad_s_, moving_weight_scale_;
  double inflation_m_, memory_tint_scale_;
  int64_t max_render_voxels_;
  std::vector<int8_t> log_odds_;
  std::vector<uint8_t> state_;
  std::vector<uint8_t> rgb_;
  std::vector<uint32_t> last_seen_seq_;
  std::vector<bool> occ_inflated_;
  std::vector<float> esdf_m_;
  bool dirty_edt_ = false;
  uint32_t seq_ = 0;
  uint64_t n_skipped_fast_ = 0;
  double last_integrate_ms_ = 0.0, last_edt_ms_ = 0.0;
};

}  // namespace rebot
