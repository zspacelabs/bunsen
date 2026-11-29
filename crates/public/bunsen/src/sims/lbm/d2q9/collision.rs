//! # Collision Operators

use burn::{
    Tensor,
    prelude::Bool,
};

use crate::sims::lbm::d2q9::{
    LbmTables,
    OmegaSource,
    RelaxationParam,
    moments,
    relaxed_sum,
    thermal_equilibrium,
    with_spherical_reflection,
};

/// Bhatnagar-Gross-Krook collision operator.
///
/// This operator makes no accounting for solids, reflection,
/// or boundaries.
///
/// ## Correction
///
/// The `correction` term is a scale applied to the result. It is provided
/// as a way for dynamic corrections to be computed as fused operations;
/// and will default to `1.0` for `None`.
///
/// # Arguments
/// - `dist`: `[H, W, VY=3, VX=3]` current distribution
/// - `relaxation`: relaxation parameter.
/// - `correction`: fused correction factor for the relaxation operator;
///   defaults to 1.0.
/// - `lbm_tables`: LBM Reference Tables.
///
/// # Returns
/// - `[H, W, VY=3, VX=3]` post-collision distribution
pub fn bgk_collision<S: Into<OmegaSource>>(
    dist: Tensor<4>,
    relaxation: S,
    correction: Option<f64>,
    lbm_tables: &LbmTables,
) -> Tensor<4> {
    let (source_rho, u) = moments(dist.clone(), lbm_tables);
    let eq_dist = thermal_equilibrium(source_rho.clone(), u, lbm_tables);
    relaxed_sum(dist, eq_dist, relaxation, correction)
}

/// Combined bgk collision and isotropic reflection operator.
///
/// This combines:
/// - [`bgk_collision`]
/// - [`with_spherical_reflection`]
///
/// # Arguments
/// - `dist`: `[H, W, VY=3, VX=3]` pre-collision distribution
/// - `solid_mask`: `[H, W]` mask of solid locations.
/// - `correction`: fused correction factor for the relaxation operator;
///   defaults to 1.0.
/// - `lbm_tables`: LBM Reference Tables.
///
/// # Returns
/// - `[H, W, VY=3, VX=3]` distribution.
pub fn bgk_collision_with_spherical_reflection(
    dist: Tensor<4>,
    solid_mask: Tensor<2, Bool>,
    relaxation: RelaxationParam,
    correction: Option<f64>,
    lbm_tables: &LbmTables,
) -> Tensor<4> {
    with_spherical_reflection(
        dist.clone(),
        bgk_collision(dist, relaxation, correction, lbm_tables),
        solid_mask,
    )
}

#[cfg(test)]
mod tests {
    use burn::tensor::{
        DType::F32,
        Distribution,
        Tolerance,
    };
    use serial_test::serial;

    use super::*;
    use crate::{
        sims::lbm::d2q9::{
            LbmTables,
            RelaxationParam,
            density,
        },
        support::testing::{
            guarded_performance_device,
            seeded_tensor,
        },
    };

    /// `bgk_collision` conserves density; with a correction factor it scales
    /// the density by that factor.
    #[test]
    #[serial]
    fn test_collision_invariants() {
        let (device, _memory) = guarded_performance_device();

        let dtype = F32;

        let dist = seeded_tensor::<4>(
            101,
            [20, 20, 3, 3],
            Distribution::Uniform(0.1, 1.0),
            &device,
        )
        .cast(dtype);
        let rho = density(dist.clone());

        let lbm_tables = LbmTables::for_dist(&dist);

        let col_dist = bgk_collision(dist.clone(), RelaxationParam::Omega(0.5), None, &lbm_tables);

        // Invariant: density(collision(dist, param)) == density(dist)
        density(col_dist.clone())
            .to_data()
            .assert_approx_eq::<f32>(&rho.to_data(), Tolerance::default());

        // With Correction
        {
            let col_dist = bgk_collision(
                dist.clone(),
                RelaxationParam::Omega(0.5),
                Some(1.2),
                &lbm_tables,
            );

            // Invariant: density(collision(dist, param)) == density(dist)
            density(col_dist.clone())
                .to_data()
                .assert_approx_eq::<f32>(&(rho * 1.2).to_data(), Tolerance::default());
        }
    }
}
