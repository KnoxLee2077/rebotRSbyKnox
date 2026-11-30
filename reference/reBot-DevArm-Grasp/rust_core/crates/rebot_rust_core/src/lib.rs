//! rebot_rust_core — L1 Rust numeric kernels for the rebotRS perception
//! pipeline (task book 20261129-03). Imported through the lazy facade
//! `rust_core/__init__.py` (`require_rust_core()`).

pub(crate) mod place_grid;
pub(crate) mod scene3d;
pub(crate) mod tristate_voxel;

use pyo3::prelude::*;

pub const ABI_VERSION: u32 = scene3d::ABI_VERSION;
pub const API_VERSION: &str = scene3d::API_VERSION;

#[pymodule]
fn _rebot_rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", API_VERSION)?;
    m.add("__abi__", ABI_VERSION)?;
    m.add_function(wrap_pyfunction!(scene3d::neighbor_support_filter, m)?)?;
    m.add_class::<scene3d::TemporalMedian>()?;
    m.add_function(wrap_pyfunction!(scene3d::backproject_pixels, m)?)?;
    m.add_function(wrap_pyfunction!(scene3d::build_voxel_esdf_core, m)?)?;
    m.add_function(wrap_pyfunction!(scene3d::build_mesh_packed, m)?)?;
    m.add_function(wrap_pyfunction!(place_grid::place_grid_build, m)?)?;
    m.add_function(wrap_pyfunction!(place_grid::place_grid_finish, m)?)?;
    m.add_function(wrap_pyfunction!(place_grid::place_evaluate_yaws_batch, m)?)?;
    m.add_function(wrap_pyfunction!(tristate_voxel::build_planning_tristate_grid_core, m)?)?;
    m.add_function(wrap_pyfunction!(tristate_voxel::obb_grid_counts_batch, m)?)?;
    m.add_function(wrap_pyfunction!(scene3d::trimmed_icp_rigid, m)?)?;
    m.add_function(wrap_pyfunction!(scene3d::nbv_visibility_gain_batch, m)?)?;
    Ok(())
}
