// [领域: perception] L1 3D 几何/放置/容器口沿/ICP/NBV 内核（place_grid*、fit_cylinder_rim*、inspect_in_hand_object、KdTree3、trimmed_icp_rigid、hintRaysCount）。
// 契约：无锁纯计算（KdTree3.query 不命中返回 {INF, -1}，symmetricNnStatsCore 空点云时由调用方置 NaN）；长度单位 m，残差容差逐位对齐。
// rebot cpp_core — L1 3D geometry kernels (task book 20261208-03a T3).
// Ports of the retired rust_core kernels (place_grid.rs / container_rim.rs /
// scene3d.rs KdTree3+ICP+NBV). Integer/bool outputs bit-exact, f64 < 1e-9
// vs the Python truth.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rebot {

// ---------- place surface grid ----------
struct PlaceGridBuildOut {
  std::vector<double> h;        // (ncell,) -inf where empty
  std::vector<int32_t> counts;  // (ncell,)
  std::vector<uint8_t> inside;  // (ncell,)
  std::vector<uint8_t> known_raw;
  std::vector<double> xy;   // (ncell, 2)
  std::vector<double> uu;   // (nu,)
  std::vector<double> vv;   // (nv,)
  int64_t roi_count = 0, pts_base_count = 0, inside_idx_count = 0, denom = 0;
  double coverage = 0.0;
};

PlaceGridBuildOut placeGridBuild(
    const int64_t* us, const int64_t* vs_px, const double* z_m, int64_t n,
    const std::array<double, 9>& k, const std::array<double, 16>& t_cb,
    double center_x, double center_y, double zone_yaw_rad,
    bool has_zone_half_xy, double zone_half_x, double zone_half_y,
    double zone_radius_m, double roi_radius_m,
    double len_0x, double len_0y, double open_0x, double open_0y,
    int64_t nu, int64_t nv, double res, double rx, double ry,
    double cell_height_quantile, double z0_quantile,
    double self_occlusion_depth_m);

struct PlaceGridFinishOut {
  std::vector<float> h_res_smooth;
  std::vector<uint8_t> obstacle;
  std::vector<float> blocked_strict;
  std::vector<float> obstacle_only;
  double occupied_frac = 0.0;
};

PlaceGridFinishOut placeGridFinish(
    const double* h, const bool* known, const bool* inside,
    const double* z_plane, int64_t nu, int64_t nv, double obstacle_height_m);

struct YawCands {
  std::vector<int32_t> rows, cols;
  std::vector<double> scores, roughs, z_locals, vis;
};

// Per-yaw candidate scan; caller iterates yaw mask pairs (ksz = odd kernel
// edge length of the strict/soft masks).
YawCands placeEvaluateYawCore(
    const uint8_t* inside, const float* blocked_strict,
    const float* obstacle_only, const double* h_res_smooth,
    const double* xy, int64_t nu, int64_t nv,
    const float* strict_mask, const float* soft_mask, int64_t ksz,
    double flat_thr, double pref_x, double pref_y,
    double center_x, double center_y,
    const double plane_n[3], double plane_d);

// ---------- container rim / in-hand object ----------
struct RimOutcome {
  bool ok = false;
  std::string reason;
  double center_x = 0.0, center_y = 0.0;
  double radius = 0.0, z_rim = 0.0;
  int64_t inlier_count = 0;
  double arc_span_deg = 0.0, residual_mad = 0.0;
  double cavity_high_frac = 0.0;
  bool cavity_fill_warn = false;
};

RimOutcome fitCylinderRimCore(
    const double* pts_flat, int64_t n_pts,
    double rough_x, double rough_y, double table_z_m,
    int64_t min_rim_inliers, double min_arc_span_deg, double max_residual_mad_m,
    double cavity_warn_high_frac, double cavity_warn_below_rim_m,
    bool has_prior_radius, double prior_radius_m,
    bool has_prior_height, double prior_height_m);

RimOutcome fitRimLockedRadiusCore(
    const double* pts_flat, int64_t n_pts,
    double init_x, double init_y, double fixed_radius_m, double z_rim_hint_m,
    int64_t min_rim_inliers, double min_arc_span_deg, double max_residual_mad_m,
    double cavity_warn_high_frac, double cavity_warn_below_rim_m);

struct InspectInHandOut {
  bool present = false;
  std::string reason;
  int64_t n_pts = 0;
  std::vector<float> points_tcp_flat;  // (M, 3)
  double center_tcp[3] = {0, 0, 0};
  double protrusion = 0.0, horiz_radius = 0.0, clearance = 0.0;
  double center_cam[3] = {0, 0, 0};
};

InspectInHandOut inspectInHandObjectCore(
    const float* depth_mm, int64_t h, int64_t w,
    const std::array<double, 9>& k, const std::array<double, 16>& t_cam2tcp,
    double jaw_gap_m, double in_hand_lo, double in_hand_hi,
    double finger_x_lo, double finger_x_hi, double finger_pad_thickness_m,
    double finger_z_half_m, double palm_housing_back_x_m,
    double max_in_hand_tcp_x_m, int64_t min_in_hand_pts,
    double min_radial_clearance_m, bool has_r_inner, double r_inner_m,
    int64_t max_object_points);

// ---------- KdTree3 (median-split, gate-limited exact NN) ----------
class KdTree3 {
 public:
  void build(const double* pts_flat, int64_t n);
  // Returns (dist, orig_idx) or (INF, -1).
  std::pair<double, int64_t> query(const double q[3], double gate) const;
  bool empty() const { return pts_.empty(); }

 private:
  struct Node {
    int8_t axis = -1;  // -1 = leaf
    double split_val = 0.0;
    int32_t left = -1, right = -1;
    int32_t start = 0, len = 0;
  };
  std::vector<std::array<double, 3>> pts_;
  std::vector<int64_t> orig_idx_;
  std::vector<Node> nodes_;
  int32_t buildNode(int64_t offset, int64_t count);
  void queryNode(int32_t ni, const double q[3], double& best_d2,
                 int64_t& best_i) const;
  // Scratch permutation used during build only.
  std::vector<std::pair<int64_t, std::array<double, 3>>> items_;
};

void nnBatch(const KdTree3& tree, const double* qs, int64_t n, double gate,
             std::vector<double>& d_out, std::vector<int64_t>& idx_out);

// ---------- trimmed ICP ----------
struct IcpResult {
  double shift[3] = {0, 0, 0};
  double rot[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  int64_t iters = 0;
  bool converged = false, aborted = false;
  int64_t aborted_gate = 0, n_pairs = 0;
  bool has_post_median = false;
  double post_median_m = 0.0;
};

IcpResult trimmedIcpCore(
    const double* p1, int64_t n1, const double* p2, int64_t n2,
    const double* gates, int64_t n_gates, int64_t max_iters,
    bool bidirectional, const std::string& step_mode,
    double trim_pct, double trim_floor_m, int64_t min_pairs,
    double eps, bool translation_only);

// ---------- NBV visibility gain (per candidate) ----------
int64_t hintRaysCount(
    const uint8_t* grid, const int64_t shape[3], const double grid_origin[3],
    double vs, const double bounds[3][2],
    const double* shadow, int64_t n_shadow,
    const double k[9], const double t_cand[16],
    int64_t img_w, int64_t img_h, int64_t margin_px,
    double min_d, double max_d, int64_t bin_factor, uint8_t occ_state);

// ---------- symmetric NN stats ----------
// Fills n_overlap_out + 7 stats {med3,p903,rms3,medxy,p90xy,medz,p90z} mm.
// Returns false when either cloud is empty (caller emits NaN stats).
void symmetricNnStatsCore(
    const double* pts1, int64_t n1, const double* pts2, int64_t n2,
    int64_t max_pts, double max_dist_m,
    int64_t& n_overlap_out, double vals_out[7]);

}  // namespace rebot
