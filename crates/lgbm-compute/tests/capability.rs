//! CMP-04 startup capability gate test.
//!
//! Constructs a cubecl-cpu client, probes its capabilities, and asserts the
//! verified asymmetric cpu matrix (RESEARCH Pitfall 2): `has_plane=false`,
//! `has_f64=true`, `has_f32_atomic=true` (cubecl 0.11 registers every atomic
//! type on cpu; it was absent in 0.10), `plane_size=1`, and that the derived
//! reduce path is [`ReducePath::Sequential`] — i.e. the single-owner ordered
//! fold IS the cpu path, not a fallback.

use lgbm_compute::runtime::{probe_capabilities, cpu_client, ReducePath};

#[test]
fn capability_cpu_matrix() {
    let client = cpu_client();
    let caps = probe_capabilities(&client);

    assert!(
        !caps.has_plane,
        "cubecl-cpu must NOT advertise Plane::Ops (plane_size 1, not inserted)"
    );
    assert!(
        caps.has_f64,
        "cubecl-cpu must support f64 (the hist_t=double anchor accumulator)"
    );
    // cubecl 0.11 cubecl-cpu registers `AtomicUsage::all()` for f32 (0.10 had it
    // commented out). The flag is informational: the reduce path below keys off
    // `has_plane`, so the cpu anchor still takes the Sequential single-owner fold.
    assert!(
        caps.has_f32_atomic,
        "cubecl-cpu 0.11 advertises f32 atomic-add"
    );
    assert_eq!(
        caps.plane_size, 1,
        "cubecl-cpu plane size must be 1 (no warp collectives)"
    );
    assert_eq!(
        caps.reduce_path(),
        ReducePath::Sequential,
        "absent Plane::Ops must select the Sequential single-owner fold"
    );
}
