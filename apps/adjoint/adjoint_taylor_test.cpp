/// @file adjoint_taylor_test.cpp
///
/// Adjoint gradient check for the initial-condition problem of mantle convection, set up like the HyTeG reference
/// test (Ponsuganth Ilangovan, apps/2024-convbench/adjoint-stuff/SphereInverse.cpp on branch ponsuganth/adjoint-stuff).
///
/// Forward model (nondimensional Boussinesq convection in a spherical shell, constant viscosity):
///   Stokes:  -div(2 eps(u)) + grad p = Ra T r_hat,  div u = 0,  u = 0 on both boundaries (no-slip), or with
///            --freeslip 1 u.n = 0 and no tangential stress on both (rigid rotations projected out), or with
///            --freeslip 2 / 3 free-slip on the CMB / the surface only and no-slip on the other
///   Energy:  (M + dt (K + C(u) + G(u))) T^{n+1} = M T^n   (implicit SUPG step, kappa = 1),
///            T = 1 at the CMB, T = 0 at the surface (strong Dirichlet).
///   Step order as in the reference: u^0 = S(T^0); then for n = 0..N-1: T^{n+1} = E(u^n) T^n, u^{n+1} = S(T^{n+1}).
///   All T^n and u^n are kept in memory (the reference writes ADIOS2 checkpoints).
///
/// Objective: J(T^0) = 1/2 (T^N - T_obs)^T M (T^N - T_obs).
///
/// Adjoint (discrete, velocity held fixed as in the reference, whose adjoint Stokes solve is switched off):
///   lambda^N = M (T^N - T_obs); for n = N-1..0: solve L_n^T y = lambda^{n+1}, lambda^n = M y,
///   with L_n the eliminated SUPG matrix of step n and all Dirichlet entries set to zero. dJ/dT^0 = lambda^0.
///   Because the SUPG step is a linear system with an assembled matrix, its transpose is applied exactly
///   (UnsteadyAdvectionDiffusionSUPG::set_transposed), so the gradient is the exact gradient of the discrete
///   frozen-velocity model.
///
/// Test (as in the reference): T_obs = forward(T_true) after N steps; the base guess is T^0 = T_obs; the Taylor
/// remainder |J(T^0 + h dT) - J(T^0) - h g.dT| is evaluated for h, h/2, h/4, ... and must fall at O(h^2).
///   --frozen-velocity 1: the perturbed runs reuse the base run's velocities. The adjoint is then exact: rate 2.
///   --frozen-velocity 0: the perturbed runs re-solve Stokes (the reference's setting). The adjoint ignores the
///                        buoyancy feedback, so the remainder only falls at O(h) once that error dominates.
///
/// --mmoc 1: the forward energy step is the MMOC step of the mantle-circulation app (MMOCSolver): transport along the
///           characteristics of u^n (MMOCTransport), then the implicit Galerkin diffusion solve (M + dt K) T^{n+1} =
///           M T* with T* = A(u^n) T^n.
///   --mmoc-adjoint 1 (default): the adjoint of that step, y = D^{-1} lambda^{n+1}, lambda^n = A^T M y, and with
///                    --adjoint-stokes 1 the velocity sensitivity (dA T^n / du)^T M y (MMOCTransport::step_adjoint).
///   --mmoc-adjoint 0: the SUPG adjoint as before (not the adjoint of the MMOC forward model).
///   --check-mmoc-adjoint 1: before the adjoint run, compare step_adjoint with central differences of one MMOC
///                    step (with respect to T^n and to u^n) at the middle of the base trajectory.

#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <Kokkos_Core.hpp>

#include "fe/strong_algebraic_dirichlet_enforcement.hpp"
#include "fe/solver_utils.hpp"
#include "fe/strong_algebraic_freeslip_enforcement.hpp"
#include "fe/wedge/operators/shell/epsilon_divdiv_stokes.hpp"
#include "fe/wedge/operators/shell/kmass.hpp"
#include "fe/wedge/operators/shell/mass.hpp"
#include "fe/wedge/operators/shell/mmoc_transport.hpp"
#include "fe/wedge/operators/shell/prolongation_constant.hpp"
#include "fe/wedge/operators/shell/restriction_constant.hpp"
#include "fe/wedge/operators/shell/unsteady_advection_diffusion_supg.hpp"
#include "fe/wedge/operators/shell/vector_mass.hpp"
#include "communication/shell/communication.hpp"
#include "grid/shell/bit_masks.hpp"
#include "linalg/solvers/block_preconditioner_2x2.hpp"
#include "linalg/solvers/chebyshev.hpp"
#include "linalg/solvers/fgmres.hpp"
#include "linalg/solvers/jacobi.hpp"
#include "linalg/solvers/multigrid.hpp"
#include "linalg/solvers/pbicgstab.hpp"
#include "linalg/solvers/pcg.hpp"
#include "linalg/vector_w1_iso_w2_w1.hpp"
#include "terra/grid/grid_types.hpp"
#include "terra/grid/shell/spherical_shell.hpp"
#include "terra/kernels/common/grid_operations.hpp"
#include "terra/linalg/diagonally_scaled_operator.hpp"
#include "terra/linalg/solvers/diagonal_solver.hpp"
#include "terra/linalg/solvers/power_iteration.hpp"
#include "util/cli11_helper.hpp"
#include "util/init.hpp"
#include "util/table.hpp"
#include "io/xdmf.hpp"

using namespace terra;

using grid::Grid2DDataScalar;
using grid::Grid3DDataVec;
using grid::Grid4DDataScalar;
using grid::shell::BoundaryConditions;
using grid::shell::DistributedDomain;
using grid::shell::BoundaryConditionFlag::DIRICHLET;
using grid::shell::BoundaryConditionFlag::FREESLIP;
using grid::shell::ShellBoundaryFlag;
using grid::shell::ShellBoundaryFlag::BOUNDARY;
using grid::shell::ShellBoundaryFlag::CMB;
using grid::shell::ShellBoundaryFlag::SURFACE;
using linalg::VectorW1IsoW2W1;
using linalg::VectorW1Scalar;
using linalg::VectorW1Vec;

using Real = double;

struct Parameters
{
    int    min_level      = 2;
    int    max_level      = 4;
    int    lat_sdr        = 0;
    int    rad_sdr        = 0;
    double r_min          = 1.22;
    double r_max          = 2.22;
    double Ra             = 1e5;
    double kappa          = 1.0;
    double dt             = 2e-5;
    int    steps          = 80;
    double h0             = 1e-2;
    int    halvings       = 6;
    double h_factor       = 0.5;   // h is multiplied by this after each Taylor point
    int    frozen         = 1;
    double stokes_tol     = 1e-10;
    double energy_tol     = 1e-13;
    int    mg_cheby_order      = 2;  // velocity-MG Chebyshev smoother order (mantlecirculation default)
    int    mg_smoothing_steps  = 2;  // Chebyshev pre/post smoothing steps
    int    mg_power_iterations = 10; // power iterations for the Chebyshev lambda_max estimate
    std::string dump_dir;          // if set: write fields for visualisation (raw float64, one file per field)
    int    dump_every     = 20;    // snapshot interval in time steps
    std::string xdmf_dir;          // if set: XDMF/ParaView output of the true, base, adjoint and first perturbed runs (every dump_every)
    int    taylor         = 1;     // run the Taylor test
    int    adjoint_stokes = 0;     // 1: include the buoyancy feedback (adjoint Stokes solve per step)
    int    supg           = 1;     // 0: pure Galerkin energy step (then the coupled adjoint is exact)
    int    freeslip       = 0;     // free-slip velocity on 1: both boundaries, 2: the CMB, 3: the surface; 0: none
    int    mmoc           = 0;     // 1: forward energy step = MMOC transport + implicit Galerkin diffusion
    int    mmoc_adjoint   = 1;     // with --mmoc 1: 1 = adjoint of the MMOC step, 0 = SUPG adjoint
    double ic_lon_offset  = 0;     // degrees: rotates the initial condition about z (breaks seam symmetry)
    int    check_mmoc_adj = 0;     // 1: finite-difference check of MMOCTransport::step_adjoint
    int    check_stokes_adj = 0;   // 1: dot-product test of the Stokes map and its adjoint (plus repeatability)
    int    check_layers   = 0;     // 1 (with --check-mmoc-adjoint): repeat the u part with du / v restricted to layers
    int    mmoc_interp_w  = 6;     // MMOC stencil nodes per direction: 2 = Q1, 4 = cubic, 6 = quintic
    std::string mmoc_limiter = "clip"; // MMOC cell-range limiter: clip, q1fallback or none
    int    clamp_initial  = 0;     // 1: clamp T^0 to [0, 1] and use dT = (clamp(T^0 + h0 dT, 0, 1) - T^0) / h0
    int    dT_weight      = 0;     // 1: dT *= max(0, 4 T0 (1 - T0)), zero where T0 is extremal
    int    mmoc_global_limiter = 1;    // 1: clip MMOC values to the global range of T^n (0: off, the step is linear in T)
    std::string ic_checkpoint_dir;     // if set: T_true from this mantlecirculation XDMF checkpoint (same layout)
    int    ic_checkpoint_step = 0;     // write step of that checkpoint
    double ic_checkpoint_dT   = 3500;  // K: Delta T of that run
    double ic_checkpoint_Ts   = 300;   // K: its surface temperature (a dimensional checkpoint stores absolute T)
};

// ---------------------------------------------------------------------------------------------------------------
// Field initialisation kernels (free functions: nvcc does not allow extended lambdas inside other lambdas).
// ---------------------------------------------------------------------------------------------------------------

/// Reference initial condition: conductive profile plus Y_3^2 / 10, clipped to [0, 1].
void initial_temperature( const DistributedDomain& domain, const Grid3DDataVec< Real, 3 >& coords,
                          const Grid2DDataScalar< Real >& radii, VectorW1Scalar< Real >& T, Real r_min, Real r_max,
                          Real lon_offset_deg = 0 )
{
    auto       data = T.grid_data();
    const Real c32  = std::sqrt( 105.0 / ( 16.0 * M_PI ) );
    // Rotating the pattern about z moves its mirror planes (lon 0/90/180/270) off the meridional diamond seams.
    const Real ca = std::cos( lon_offset_deg * M_PI / 180.0 ), sa = std::sin( lon_offset_deg * M_PI / 180.0 );
    Kokkos::parallel_for(
        "init_T", local_domain_md_range_policy_nodes( domain ), KOKKOS_LAMBDA( int s, int x, int y, int r ) {
            const auto p  = grid::shell::coords( s, x, y, r, coords, radii );
            const Real rr = p.norm();
            // real spherical harmonic l = 3, m = 2:  c * z (x^2 - y^2) / r^3
            const Real px  = ca * p( 0 ) + sa * p( 1 ), py = -sa * p( 0 ) + ca * p( 1 );
            const Real y32 = c32 * p( 2 ) * ( px * px - py * py ) / ( rr * rr * rr );
            const Real ref = ( r_max - rr ) / ( r_max - r_min );
            data( s, x, y, r ) = Kokkos::min( Real( 1 ), Kokkos::max( Real( 0 ), ref + y32 / 10.0 ) );
        } );
    Kokkos::fence();
}

/// Smooth perturbation that vanishes on both boundaries (consistent on duplicated interface nodes, unlike random).
void perturbation( const DistributedDomain& domain, const Grid3DDataVec< Real, 3 >& coords,
                   const Grid2DDataScalar< Real >& radii, VectorW1Scalar< Real >& dT, Real r_min, Real r_max )
{
    auto data = dT.grid_data();
    Kokkos::parallel_for(
        "init_dT", local_domain_md_range_policy_nodes( domain ), KOKKOS_LAMBDA( int s, int x, int y, int r ) {
            const auto p    = grid::shell::coords( s, x, y, r, coords, radii );
            const Real rr   = p.norm();
            const Real bump = 4.0 * ( rr - r_min ) * ( r_max - rr ) / ( ( r_max - r_min ) * ( r_max - r_min ) );
            data( s, x, y, r ) =
                bump * ( Kokkos::sin( 5.0 * p( 0 ) + 0.3 ) * Kokkos::cos( 3.0 * p( 1 ) - 0.7 ) +
                         0.5 * Kokkos::sin( 4.0 * p( 2 ) + 1.1 ) );
        } );
    Kokkos::fence();
}

/// v <- clamp(v, lo, hi) at every node.
void clamp_entries( const DistributedDomain& domain, VectorW1Scalar< Real >& v, Real lo, Real hi )
{
    auto d = v.grid_data();
    Kokkos::parallel_for(
        "clamp_entries", local_domain_md_range_policy_nodes( domain ), KOKKOS_LAMBDA( int s, int x, int y, int r ) {
            d( s, x, y, r ) = Kokkos::clamp( d( s, x, y, r ), lo, hi );
        } );
    Kokkos::fence();
}

/// dT <- dT * max(0, 4 T (1 - T)) (vanishes where T is at or outside [0, 1]).
void weight_by_range( const DistributedDomain& domain, const VectorW1Scalar< Real >& T, VectorW1Scalar< Real >& dT )
{
    auto t = T.grid_data();
    auto d = dT.grid_data();
    Kokkos::parallel_for(
        "weight_dT", local_domain_md_range_policy_nodes( domain ), KOKKOS_LAMBDA( int s, int x, int y, int r ) {
            const Real v = t( s, x, y, r );
            d( s, x, y, r ) *= Kokkos::max( Real( 0 ), Real( 4 ) * v * ( Real( 1 ) - v ) );
        } );
    Kokkos::fence();
}

/// Buoyancy force density Ra T r_hat at the velocity nodes (coords are unit-sphere directions).
void buoyancy( const DistributedDomain& domain, const Grid3DDataVec< Real, 3 >& coords, const VectorW1Scalar< Real >& T,
               VectorW1Vec< Real >& out, Real Ra )
{
    auto t = T.grid_data();
    auto o = out.grid_data();
    Kokkos::parallel_for(
        "buoyancy", local_domain_md_range_policy_nodes( domain ), KOKKOS_LAMBDA( int s, int x, int y, int r ) {
            for ( int d = 0; d < 3; ++d )
                o( s, x, y, r, d ) = Ra * t( s, x, y, r ) * coords( s, x, y, d );
        } );
    Kokkos::fence();
}

/// Dirichlet data for T: 1 at the CMB, 0 at the surface, 0 in the interior.
void temperature_boundary_values( VectorW1Scalar< Real >& g, const Grid4DDataScalar< ShellBoundaryFlag >& bmask )
{
    linalg::assign( g, 0.0 );
    kernels::common::assign_masked_else_keep_old( g.grid_data(), Real( 1 ), bmask, CMB );
}

/// Node positions (x, y, z) for the field dumps.
void node_positions( const DistributedDomain& domain, const Grid3DDataVec< Real, 3 >& coords,
                     const Grid2DDataScalar< Real >& radii, VectorW1Vec< Real >& xyz )
{
    auto o = xyz.grid_data();
    Kokkos::parallel_for(
        "xyz", local_domain_md_range_policy_nodes( domain ), KOKKOS_LAMBDA( int s, int x, int y, int r ) {
            const auto p = grid::shell::coords( s, x, y, r, coords, radii );
            for ( int d = 0; d < 3; ++d )
                o( s, x, y, r, d ) = p( d );
        } );
    Kokkos::fence();
}

/// Writes a scalar grid field as raw float64 (same node order for every field, incl. duplicated interface nodes).
void write_raw( const std::string& path, const Grid4DDataScalar< Real >& v )
{
    auto          h = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, v );
    std::ofstream f( path, std::ios::binary );
    f.write( reinterpret_cast< const char* >( h.data() ), static_cast< std::streamsize >( h.size() * sizeof( Real ) ) );
}

/// a <- a / b entrywise (dual vector -> density with the lumped mass).
void divide_entries( const DistributedDomain& domain, VectorW1Scalar< Real >& a, const VectorW1Scalar< Real >& b )
{
    auto d = a.grid_data();
    auto m = b.grid_data();
    Kokkos::parallel_for(
        "divide_entries", local_domain_md_range_policy_nodes( domain ),
        KOKKOS_LAMBDA( int s, int x, int y, int r ) { d( s, x, y, r ) /= m( s, x, y, r ); } );
    Kokkos::fence();
}

namespace terra::fe::wedge::operators::shell {
/// Velocity sensitivity of one implicit energy step, w = -(d r / d u)^T y, with r = (M + A(u)) T^{n+1} - M T^n the
/// step residual on the interior rows and y the adjoint of that step (zero on the boundary). Per quadrature point
///   y^T A(u) T = dt * w det [ y (u . grad T) + tau (u . grad y)(u . grad T) ]   (+ diffusion, independent of u),
/// so d/d u_{k,d} = dt w det psi_k [ y d_d T + tau ( d_d y (u . grad T) + (u . grad y) d_d T ) ].
/// tau is evaluated exactly as in UnsteadyAdvectionDiffusionSUPG but held fixed (its own u-dependence is dropped).
struct VelocitySensitivity
{
    grid::Grid3DDataVec< Real, 3 >  grid_;
    grid::Grid2DDataScalar< Real >  radii_;
    grid::Grid4DDataScalar< Real >  y_, T_;
    grid::Grid4DDataVec< Real, 3 >  vel_, w_;
    Real                            dt_, kappa_;
    bool                            supg_;

    KOKKOS_INLINE_FUNCTION void operator()( const int sd, const int x_cell, const int y_cell, const int r_cell ) const
    {
        dense::Vec< Real, 3 > surf[num_wedges_per_hex_cell][num_nodes_per_wedge_surface] = {};
        wedge_surface_physical_coords( surf, grid_, sd, x_cell, y_cell );
        const Real r_1 = radii_( sd, r_cell ), r_2 = radii_( sd, r_cell + 1 );

        constexpr auto nq = quadrature::quad_felippa_3x2_num_quad_points;
        dense::Vec< Real, 3 > qp[nq];
        Real                  qw[nq];
        quadrature::quad_felippa_3x2_quad_points( qp );
        quadrature::quad_felippa_3x2_quad_weights( qw );

        dense::Vec< Real, 6 > yc[num_wedges_per_hex_cell], tc[num_wedges_per_hex_cell], vc[3][num_wedges_per_hex_cell];
        extract_local_wedge_scalar_coefficients( yc, sd, x_cell, y_cell, r_cell, y_ );
        extract_local_wedge_scalar_coefficients( tc, sd, x_cell, y_cell, r_cell, T_ );
        for ( int d = 0; d < 3; ++d )
            extract_local_wedge_vector_coefficients( vc[d], sd, x_cell, y_cell, r_cell, d, vel_ );

        // tau per wedge, identical to the forward operator
        const Real h = r_2 - r_1;
        Real       tau[num_wedges_per_hex_cell];
        for ( int wd = 0; wd < num_wedges_per_hex_cell; ++wd )
        {
            Real ta = 0, wa = 0;
            for ( int q = 0; q < nq; ++q )
            {
                dense::Vec< Real, 3 > uq;
                for ( int i = 0; i < num_nodes_per_wedge; ++i )
                    for ( int d = 0; d < 3; ++d )
                        uq( d ) += vc[d][wd]( i ) * shape( i, qp[q] );
                ta += supg_tau< Real >( uq.norm(), kappa_, h, 1e-08 ) * qw[q];
                wa += qw[q];
            }
            tau[wd] = supg_ ? ( ( wa > 0 ) ? ta / wa : Real( 0 ) ) : Real( 0 );
        }

        dense::Vec< Real, 6 > out[3][num_wedges_per_hex_cell] = {};
        for ( int q = 0; q < nq; ++q )
            for ( int wd = 0; wd < num_wedges_per_hex_cell; ++wd )
            {
                const auto J    = jac( surf[wd], r_1, r_2, qp[q] );
                const auto det  = Kokkos::abs( J.det() );
                const auto Jit  = J.inv().transposed();
                dense::Vec< Real, 3 > uq, gy, gT;
                Real                  yq = 0;
                for ( int i = 0; i < num_nodes_per_wedge; ++i )
                {
                    const Real psi = shape( i, qp[q] );
                    const auto g   = Jit * grad_shape( i, qp[q] );
                    yq += yc[wd]( i ) * psi;
                    for ( int d = 0; d < 3; ++d )
                    {
                        uq( d ) += vc[d][wd]( i ) * psi;
                        gy( d ) += yc[wd]( i ) * g( d );
                        gT( d ) += tc[wd]( i ) * g( d );
                    }
                }
                const Real ugT = uq.dot( gT ), ugy = uq.dot( gy );
                const Real f   = -dt_ * qw[q] * det;
                for ( int k = 0; k < num_nodes_per_wedge; ++k )
                {
                    const Real psi = shape( k, qp[q] );
                    for ( int d = 0; d < 3; ++d )
                        out[d][wd]( k ) += f * psi * ( yq * gT( d ) + tau[wd] * ( gy( d ) * ugT + ugy * gT( d ) ) );
                }
            }
        for ( int d = 0; d < 3; ++d )
            atomically_add_local_wedge_vector_coefficients( w_, sd, x_cell, y_cell, r_cell, d, out[d] );
    }
};
} // namespace terra::fe::wedge::operators::shell

/// w <- -(d r/d u)^T y for one energy step (assembled and exchanged, so every node copy holds the full sum).
void velocity_sensitivity( const DistributedDomain& domain, const Grid3DDataVec< Real, 3 >& coords,
                           const Grid2DDataScalar< Real >& radii, const VectorW1Scalar< Real >& y,
                           const VectorW1Scalar< Real >& T_new, const VectorW1Vec< Real >& vel, VectorW1Vec< Real >& w,
                           Real dt, Real kappa, bool supg )
{
    linalg::assign( w, 0.0 );
    fe::wedge::operators::shell::VelocitySensitivity k{ coords, radii, y.grid_data(), T_new.grid_data(), vel.grid_data(),
                                                         w.grid_data(), dt, kappa, supg };
    Kokkos::parallel_for( "velocity_sensitivity", grid::shell::local_domain_md_range_policy_cells( domain ), k );
    Kokkos::fence();
    communication::shell::SubdomainNeighborhoodSendRecvBuffer< Real, 3 > sb( domain ), rb( domain );
    communication::shell::pack_send_and_recv_local_subdomain_boundaries( domain, w.grid_data(), sb, rb );
    communication::shell::unpack_and_reduce_local_subdomain_boundaries( domain, w.grid_data(), rb );
    Kokkos::fence();
}

/// out_j <- Ra r_hat_j . v_j  (transpose of the buoyancy map T -> Ra T r_hat, applied to a velocity dual vector).
void radial_dot( const DistributedDomain& domain, const Grid3DDataVec< Real, 3 >& coords, const VectorW1Vec< Real >& v,
                 VectorW1Scalar< Real >& out, Real Ra )
{
    auto vv = v.grid_data();
    auto o  = out.grid_data();
    Kokkos::parallel_for(
        "radial_dot", local_domain_md_range_policy_nodes( domain ), KOKKOS_LAMBDA( int s, int x, int y, int r ) {
            Real acc = 0;
            for ( int d = 0; d < 3; ++d )
                acc += coords( s, x, y, d ) * vv( s, x, y, r, d );
            o( s, x, y, r ) = Ra * acc;
        } );
    Kokkos::fence();
}

/// Rigid rotation e_k x X at every node (k = 0, 1, 2).
void rotation_mode( const DistributedDomain& domain, const Grid3DDataVec< Real, 3 >& coords,
                    const Grid2DDataScalar< Real >& radii, int k, VectorW1Vec< Real >& out )
{
    auto o = out.grid_data();
    Kokkos::parallel_for(
        "rotation_mode", local_domain_md_range_policy_nodes( domain ), KOKKOS_LAMBDA( int s, int x, int y, int r ) {
            const auto p = grid::shell::coords( s, x, y, r, coords, radii );
            const Real v[3] = { k == 0 ? Real( 0 ) : ( k == 1 ? p( 2 ) : -p( 1 ) ),
                                k == 0 ? -p( 2 ) : ( k == 1 ? Real( 0 ) : p( 0 ) ),
                                k == 0 ? p( 1 ) : ( k == 1 ? -p( 0 ) : Real( 0 ) ) };
            for ( int d = 0; d < 3; ++d )
                o( s, x, y, r, d ) = v[d];
        } );
    Kokkos::fence();
}

void zero_on_boundary( VectorW1Scalar< Real >& v, const Grid4DDataScalar< ShellBoundaryFlag >& bmask )
{
    kernels::common::assign_masked_else_keep_old( v.grid_data(), Real( 0 ), bmask, BOUNDARY );
}

/// Keeps only the radial layers k in [k_lo, k_hi], k counted from the surface (k = 0 the surface nodes), and zeroes the
/// rest. Assumes one radial subdomain (--rad-sdr 0), so the local radial index is the global one.
template < typename Data >
void keep_layers( const DistributedDomain& domain, const Data& d, int k_lo, int k_hi, int ncomp )
{
    const int nr = static_cast< int >( d.extent( 3 ) );
    Kokkos::parallel_for(
        "keep_layers", local_domain_md_range_policy_nodes( domain ), KOKKOS_LAMBDA( int s, int x, int y, int r ) {
            const int k = nr - 1 - r;
            if ( k < k_lo || k > k_hi )
            {
                if constexpr ( Data::rank == 5 )
                {
                    for ( int c = 0; c < ncomp; ++c )
                        d( s, x, y, r, c ) = 0;
                }
                else
                    d( s, x, y, r ) = 0;
            }
        } );
    Kokkos::fence();
}

// ---------------------------------------------------------------------------------------------------------------

int run( const Parameters& prm )
{
    using Stokes       = fe::wedge::operators::shell::EpsDivDivStokes< Real >;
    using Viscous      = Stokes::Block11Type;
    using Gradient     = Stokes::Block12Type;
    using VecMass      = fe::wedge::operators::shell::VectorMass< Real >;
    using Mass         = fe::wedge::operators::shell::Mass< Real >;
    using Prolongation = fe::wedge::operators::shell::ProlongationVecConstant< Real >;
    using Restriction  = fe::wedge::operators::shell::RestrictionVecConstant< Real >;
    using Energy       = fe::wedge::operators::shell::UnsteadyAdvectionDiffusionSUPG< Real >;
    using PressureMass = fe::wedge::operators::shell::KMass< Real >;

    // --- grid hierarchy (velocity and temperature on the finest level, pressure one level coarser) ---------------
    std::vector< DistributedDomain >                       domains;
    std::vector< Grid3DDataVec< Real, 3 > >                coords;
    std::vector< Grid2DDataScalar< Real > >                radii;
    std::vector< Grid4DDataScalar< grid::NodeOwnershipFlag > > owner;
    std::vector< Grid4DDataScalar< ShellBoundaryFlag > >   bmask;
    for ( int level = prm.min_level; level <= prm.max_level; ++level )
    {
        domains.push_back(
            DistributedDomain::create_uniform( level, level, prm.r_min, prm.r_max, prm.lat_sdr, prm.rad_sdr ) );
        coords.push_back( grid::shell::subdomain_unit_sphere_single_shell_coords< Real >( domains.back() ) );
        radii.push_back( grid::shell::subdomain_shell_radii< Real >( domains.back() ) );
        owner.push_back( grid::setup_node_ownership_mask_data( domains.back() ) );
        bmask.push_back( grid::shell::setup_boundary_mask_data( domains.back() ) );
    }
    const int  nl = static_cast< int >( domains.size() );
    const int  vl = nl - 1; // velocity / temperature level
    const int  pl = nl - 2; // pressure level
    const auto& dom = domains[vl];

    const long n_T = kernels::common::count_masked< long >( owner[vl], grid::NodeOwnershipFlag::OWNED );
    util::logroot << "Shell r = [" << prm.r_min << ", " << prm.r_max << "], level " << prm.max_level
                  << ", temperature DoFs " << n_T << ", Ra " << prm.Ra << ", dt " << prm.dt << ", steps "
                  << prm.steps << "\n";

    auto table = std::make_shared< util::Table >();

    // --- Stokes operator and solver (as in tests/test_epsilon_divdiv_stokes.cpp, viscosity 1) ------------------
    BoundaryConditions bcs = { { CMB, DIRICHLET }, { SURFACE, DIRICHLET } }; // array type: must not be const
    const bool fs_cmb  = prm.freeslip == 1 || prm.freeslip == 2;
    const bool fs_srf  = prm.freeslip == 1 || prm.freeslip == 3;
    const bool fs_both = fs_cmb && fs_srf; // only then are the rigid rotations in the kernel
    if ( fs_cmb )
        grid::shell::set_boundary_condition_flag( bcs, CMB, FREESLIP );
    if ( fs_srf )
        grid::shell::set_boundary_condition_flag( bcs, SURFACE, FREESLIP );

    VectorW1Scalar< Real > visc( "visc", dom, owner[vl] );
    linalg::assign( visc, 1.0 );
    Stokes  K( dom, domains[pl], coords[vl], radii[vl], bmask[vl], visc.grid_data(), bcs, false );

    // Free-slip normals consistent with the discrete gradient (n ~ B^T 1, as mantlecirculation's default): with r_hat
    // a constant pressure is only nearly in the kernel and FGMRES stagnates near 3e-7. Set before anything copies K.
    Grid3DDataVec< Real, 3 > fs_normals_cmb = coords[vl], fs_normals_surface = coords[vl];
    if ( fs_cmb || fs_srf )
    {
        BoundaryConditions bcs_neumann = { { CMB, grid::shell::BoundaryConditionFlag::NEUMANN },
                                           { SURFACE, grid::shell::BoundaryConditionFlag::NEUMANN } };
        Stokes             K_neumann( dom, domains[pl], coords[vl], radii[vl], bmask[vl], visc.grid_data(),
                                      bcs_neumann, false );
        std::tie( fs_normals_cmb, fs_normals_surface ) = fe::consistent_freeslip_normals< Real >(
            K_neumann, dom, domains[pl], owner[vl], owner[pl], coords[vl], bmask[vl], bcs );
        K.set_freeslip_normals( fs_normals_cmb, fs_normals_surface );
    }
    VecMass Mu( dom, coords[vl], radii[vl], false );

    std::vector< VectorW1Scalar< Real > > visc_c;
    std::vector< Viscous >                A_c;
    std::vector< Prolongation >           P;
    std::vector< Restriction >            R;
    std::vector< VectorW1Vec< Real > >    mg_tmp, mg_r, mg_e, inv_diag;
    for ( int l = 0; l < nl; ++l )
    {
        mg_tmp.emplace_back( "mg_tmp" + std::to_string( l ), domains[l], owner[l] );
        if ( l < nl - 1 )
        {
            visc_c.emplace_back( "visc_c" + std::to_string( l ), domains[l], owner[l] );
            linalg::assign( visc_c.back(), 1.0 );
            A_c.emplace_back( domains[l], coords[l], radii[l], bmask[l], visc_c.back().grid_data(), bcs, false );
            P.emplace_back( linalg::OperatorApplyMode::Add );
            R.emplace_back( domains[l] );
            // As mantlecirculation: zero the restricted residual on no-slip (Dirichlet) boundary shells, so the
            // v-cycle does not leak a solver-tolerance-sized velocity back onto the fine boundary.
            R.back().set_dirichlet_boundary_zeroing( !fs_cmb, !fs_srf );
            mg_r.emplace_back( "mg_r" + std::to_string( l ), domains[l], owner[l] );
            mg_e.emplace_back( "mg_e" + std::to_string( l ), domains[l], owner[l] );
        }
    }

    // Chebyshev-accelerated Jacobi smoother, as mantlecirculation (order 2, 2 pre/post steps, 10 power iterations
    // for lambda_max(D^-1 A), estimated on the first application).
    using Smoother = linalg::solvers::Chebyshev< Viscous >;
    std::vector< Smoother >            smoothers;
    std::vector< VectorW1Vec< Real > > mg_tmp2;
    for ( int l = 0; l < nl; ++l )
    {
        inv_diag.emplace_back( "inv_diag" + std::to_string( l ), domains[l], owner[l] );
        mg_tmp2.emplace_back( "mg_tmp2" + std::to_string( l ), domains[l], owner[l] );
        VectorW1Vec< Real > ones( "ones", domains[l], owner[l] );
        linalg::assign( ones, 1.0 );
        Viscous& A = ( l == nl - 1 ) ? K.block_11() : A_c[l];
        A.set_diagonal( true );
        linalg::apply( A, ones, inv_diag.back() );
        A.set_diagonal( false );
        linalg::invert_entries( inv_diag.back() );
        smoothers.emplace_back(
            prm.mg_cheby_order,
            inv_diag[l],
            std::vector< VectorW1Vec< Real > >{ mg_tmp[l], mg_tmp2[l] },
            prm.mg_smoothing_steps,
            prm.mg_power_iterations );
    }

    using Coarse = linalg::solvers::PCG< Viscous >;
    std::vector< VectorW1Vec< Real > > coarse_tmp;
    for ( int i = 0; i < 4; ++i )
        coarse_tmp.emplace_back( "coarse_tmp", domains[0], owner[0] );
    // free-slip/free-slip: the coarse operator is nearly singular (rotations, only a 1e-7 penalty), so cap the
    // coarse solve as mantlecirculation does instead of iterating it to 1e-8.
    Coarse coarse( fs_both ? linalg::solvers::IterativeSolverParameters{ 50, 1e-6, 1e-16 } :
                                  linalg::solvers::IterativeSolverParameters{ 1000, 1e-8, 1e-16 },
                   table, coarse_tmp );

    using PrecVisc = linalg::solvers::Multigrid< Viscous, Prolongation, Restriction, Smoother, Coarse >;
    PrecVisc prec_11( P, R, A_c, mg_r, mg_e, mg_tmp, smoothers, smoothers, coarse, 1, 1e-8 );

    VectorW1Scalar< Real > inv_visc_p( "inv_visc_p", domains[pl], owner[pl] );
    linalg::assign( inv_visc_p, 1.0 );
    PressureMass pmass( domains[pl], coords[pl], radii[pl], inv_visc_p.grid_data(), false );
    pmass.set_lumped_diagonal( true );
    VectorW1Scalar< Real > pmass_diag( "pmass_diag", domains[pl], owner[pl] );
    {
        VectorW1Scalar< Real > ones( "ones_p", domains[pl], owner[pl] );
        linalg::assign( ones, 1.0 );
        linalg::apply( pmass, ones, pmass_diag );
    }
    using PrecSchur = linalg::solvers::DiagonalSolver< PressureMass >;
    PrecSchur prec_22( pmass_diag );

    using PrecStokes =
        linalg::solvers::BlockTriangularPreconditioner2x2< Stokes, Viscous, PressureMass, Gradient, PrecVisc, PrecSchur >;
    VectorW1IsoW2W1< Real > prec_tmp( "prec_tmp", dom, domains[pl], owner[vl], owner[pl] );
    PrecStokes              prec_stokes( K.block_11(), pmass, K.block_12(), prec_tmp, prec_11, prec_22 );

    const int                              restart = 50;
    std::vector< VectorW1IsoW2W1< Real > > fgmres_tmp;
    for ( int i = 0; i < 2 * restart + 4; ++i )
        fgmres_tmp.emplace_back( "fgmres_tmp", dom, domains[pl], owner[vl], owner[pl] );
    linalg::solvers::FGMRESOptions< Real > fopt;
    fopt.restart                     = restart;
    fopt.max_iterations              = 500;
    fopt.relative_residual_tolerance = prm.stokes_tol;
    fopt.absolute_residual_tolerance = 1e-30; // the default 1e-6 stops the (tiny) adjoint Stokes solves at once
    linalg::solvers::FGMRES< Stokes, PrecStokes > fgmres( fgmres_tmp, fopt, table, prec_stokes );

    VectorW1IsoW2W1< Real > up( "up", dom, domains[pl], owner[vl], owner[pl] );
    int  stokes_solves = 0;
    auto log_stokes    = [&]( const char* what ) { // FGMRES / coarse PCG counts of the first few solves
        if ( stokes_solves++ >= 3 )
            return;
        const auto fg = table->query_rows_equals( "tag", std::string( "fgmres_solver" ) );
        const auto cg = table->query_rows_equals( "tag", std::string( "pcg_solver" ) );
        util::logroot << "  Stokes solve (" << what << "): " << fg.rows().size() << " FGMRES rows, "
                      << cg.rows().size() << " coarse PCG rows\n";
        if ( !fg.rows().empty() )
            fg.print_pretty();
    };
    VectorW1IsoW2W1< Real > f_stokes( "f_stokes", dom, domains[pl], owner[vl], owner[pl] );
    VectorW1Vec< Real >     force( "force", dom, owner[vl] );

    /// Homogeneous velocity BCs on a Stokes vector: no-slip zeroes the boundary velocity, free-slip its normal
    /// component (the operator's normals). Both are symmetric projections E.
    auto enforce_velocity_bc = [&]( VectorW1IsoW2W1< Real >& v ) {
        if ( fs_cmb )
            fe::strong_algebraic_freeslip_enforcement_in_place( v, fs_normals_cmb, bmask[vl], CMB );
        else
            fe::strong_algebraic_homogeneous_velocity_dirichlet_enforcement_stokes_like( v, bmask[vl], CMB );
        if ( fs_srf )
            fe::strong_algebraic_freeslip_enforcement_in_place( v, fs_normals_surface, bmask[vl], SURFACE );
        else
            fe::strong_algebraic_homogeneous_velocity_dirichlet_enforcement_stokes_like( v, bmask[vl], SURFACE );
    };

    /// Free-slip on both boundaries leaves the rigid rotations (nearly) in the kernel. The model velocity is
    /// u = P S^{-1} P E f with P = I - Q Q^T (Q: l2-orthonormal nodal rotations with E applied, so E Q = Q and P
    /// and E commute); its transpose E P S^{-1} P is applied in the adjoint. P = I unless both are free-slip.
    std::vector< VectorW1Vec< Real > > rot_q;
    if ( fs_both )
        for ( int k = 0; k < 3; ++k )
        {
            rot_q.emplace_back( "rot_q" + std::to_string( k ), dom, owner[vl] );
            rotation_mode( dom, coords[vl], radii[vl], k, f_stokes.block_1() );
            enforce_velocity_bc( f_stokes );
            linalg::assign( rot_q[k], f_stokes.block_1() );
            for ( int j = 0; j < k; ++j )
                linalg::lincomb( rot_q[k], { 1.0, -linalg::dot( rot_q[k], rot_q[j] ) }, { rot_q[k], rot_q[j] } );
            linalg::lincomb( rot_q[k], { 1.0 / std::sqrt( linalg::dot( rot_q[k], rot_q[k] ) ) }, { rot_q[k] } );
        }
    auto remove_rotations = [&]( VectorW1Vec< Real >& v ) {
        for ( auto& q : rot_q )
            linalg::lincomb( v, { 1.0, -linalg::dot( v, q ) }, { v, q } );
    };

    /// u <- velocity of the Stokes solution with buoyancy Ra T r_hat (homogeneous velocity BCs).
    auto solve_stokes = [&]( const VectorW1Scalar< Real >& T, VectorW1Vec< Real >& u ) {
        buoyancy( dom, coords[vl], T, force, prm.Ra );
        linalg::apply( Mu, force, f_stokes.block_1() );
        linalg::assign( f_stokes.block_2(), 0.0 );
        enforce_velocity_bc( f_stokes );
        remove_rotations( f_stokes.block_1() );
        linalg::assign( up, 0.0 );
        linalg::solvers::solve( fgmres, K, up, f_stokes );
        remove_rotations( up.block_1() );
        linalg::assign( u, up.block_1() );
        log_stokes( "forward" );
        table->clear();
    };

    // --- energy step (implicit SUPG) and its transpose ----------------------------------------------------------
    VectorW1Vec< Real > vel( "vel", dom, owner[vl] ); // the operators below read this field
    Energy E( dom, coords[vl], radii[vl], bmask[vl], vel, prm.kappa, prm.dt, true );               // eliminated
    Energy E_neu( dom, coords[vl], radii[vl], bmask[vl], vel, prm.kappa, prm.dt, false );          // no BC rows
    Energy E_neu_diag( dom, coords[vl], radii[vl], bmask[vl], vel, prm.kappa, prm.dt, false, true ); // diag
    Mass   M( dom, coords[vl], radii[vl], false );
    E.set_supg_enabled( prm.supg != 0 );
    E_neu.set_supg_enabled( prm.supg != 0 );
    E_neu_diag.set_supg_enabled( prm.supg != 0 );

    VectorW1Scalar< Real > g_bc( "g_bc", dom, owner[vl] ), rhs( "rhs", dom, owner[vl] ), tmp( "tmp", dom, owner[vl] );
    temperature_boundary_values( g_bc, bmask[vl] );

    std::vector< VectorW1Scalar< Real > > bicg_tmp;
    for ( int i = 0; i < 2 * ( 2 + 1 ) + 2; ++i )
        bicg_tmp.emplace_back( "bicg_tmp", dom, owner[vl] );
    linalg::solvers::PBiCGStab< Energy > bicg(
        2, linalg::solvers::IterativeSolverParameters{ 500, prm.energy_tol, 1e-30 }, table, bicg_tmp );

    // --mmoc 1: diffusion-only operators (zero velocity, SUPG off) and the characteristic transport, as in MMOCSolver.
    VectorW1Vec< Real > u_zero( "u_zero", dom, owner[vl] );
    linalg::assign( u_zero, 0.0 );
    Energy D( dom, coords[vl], radii[vl], bmask[vl], u_zero, prm.kappa, prm.dt, true );
    Energy D_neu( dom, coords[vl], radii[vl], bmask[vl], u_zero, prm.kappa, prm.dt, false );
    Energy D_neu_diag( dom, coords[vl], radii[vl], bmask[vl], u_zero, prm.kappa, prm.dt, false, true );
    D.set_supg_enabled( false );
    D_neu.set_supg_enabled( false );
    D_neu_diag.set_supg_enabled( false );
    std::optional< fe::wedge::operators::shell::MMOCTransport< Real > > mmoc;
    const bool gl = prm.mmoc_global_limiter != 0; // global-range clip of the MMOC values (forward and adjoint)
    if ( prm.mmoc )
        mmoc.emplace( dom,
                      owner[vl],
                      fe::wedge::operators::shell::MMOCTransportOptions{
                          .interpolation_width = prm.mmoc_interp_w,
                          .limiter             = prm.mmoc_limiter == "q1fallback" ? fe::wedge::sl::CellRangeLimiter::Q1Fallback :
                                                 prm.mmoc_limiter == "none"       ? fe::wedge::sl::CellRangeLimiter::None :
                                                                                    fe::wedge::sl::CellRangeLimiter::Clip } );

    /// T <- E(vel) T : one implicit step with T = 1 / 0 imposed at CMB / surface.
    /// --mmoc 1: T <- D^-1 M A(vel) T, A the MMOC transport with u^n held over the step, D = M + dt K.
    auto energy_step = [&]( VectorW1Scalar< Real >& T ) {
        if ( prm.mmoc )
            mmoc->step( T, vel, vel, prm.dt, 1, gl ); // one substep: substeps refine the trajectory only (accuracy)
        Energy& L      = prm.mmoc ? D : E;
        Energy& L_neu  = prm.mmoc ? D_neu : E_neu;
        Energy& L_diag = prm.mmoc ? D_neu_diag : E_neu_diag;
        linalg::apply( M, T, rhs );
        fe::strong_algebraic_dirichlet_enforcement_poisson_like( L_neu, L_diag, g_bc, tmp, rhs, bmask[vl], BOUNDARY );
        if ( prm.mmoc )
        {
            // D = M + dt K is SPD: CG. Starting from the transported T the initial residual is only the diffusion
            // increment, so a relative tolerance alone can sit below round-off; stop at 1e-14 |rhs| as well.
            const Real abs_tol = 1e-14 * std::sqrt( linalg::dot( rhs, rhs ) );
            linalg::solvers::PCG< Energy > cg(
                linalg::solvers::IterativeSolverParameters{ 500, prm.energy_tol, abs_tol }, table, bicg_tmp );
            linalg::solvers::solve( cg, L, T, rhs );
        }
        else
            linalg::solvers::solve( bicg, L, T, rhs );
        table->clear();
    };

    /// lambda <- M L^-T lambda with Dirichlet entries removed (one step of the discrete adjoint).
    VectorW1Scalar< Real > y( "y", dom, owner[vl] );
    VectorW1Vec< Real >    w_sens( "w_sens", dom, owner[vl] ), Mphi( "Mphi", dom, owner[vl] );
    VectorW1Scalar< Real > feedback( "feedback", dom, owner[vl] );
    /// out <- F^T phi with K phi = [w, 0]: the transpose of T -> u = S(T) applied to a velocity dual vector w
    /// (F T = Mu (Ra T r_hat); velocity BCs and the rotation projection as in solve_stokes).
    auto adjoint_stokes = [&]( const VectorW1Vec< Real >& w, VectorW1Scalar< Real >& out ) {
        linalg::assign( f_stokes.block_1(), w );
        linalg::assign( f_stokes.block_2(), 0.0 );
        enforce_velocity_bc( f_stokes );
        remove_rotations( f_stokes.block_1() );
        linalg::assign( up, 0.0 );
        linalg::solvers::solve( fgmres, K, up, f_stokes );
        remove_rotations( up.block_1() );
        enforce_velocity_bc( up );
        log_stokes( "adjoint" );
        linalg::apply( Mu, up.block_1(), Mphi );
        radial_dot( dom, coords[vl], Mphi, out, prm.Ra );
        table->clear();
    };
    const bool mmoc_adjoint = prm.mmoc && prm.mmoc_adjoint;
    VectorW1Scalar< Real > My( "My", dom, owner[vl] );
    long long              adjoint_escapes = 0;
    /// One backward step n: lambda^n = M y + [adjoint Stokes feedback], y = L_n^{-T} lambda^{n+1}.
    /// MMOC: lambda^n = A_n^T M y + [feedback], y = D^{-1} lambda^{n+1}, A_n the transport of step n.
    /// T_old = T^n, T_new = T^{n+1}; vel must hold u^n.
    auto adjoint_step = [&]( VectorW1Scalar< Real >& lambda, const VectorW1Scalar< Real >& T_old,
                             const VectorW1Scalar< Real >& T_new ) {
        zero_on_boundary( lambda, bmask[vl] );
        linalg::assign( y, 0.0 );
        if ( mmoc_adjoint )
        {
            // D = M + dt K with Dirichlet rows and columns eliminated: symmetric, so D^{-T} = D^{-1}.
            linalg::solvers::PCG< Energy > cg( linalg::solvers::IterativeSolverParameters{ 500, prm.energy_tol, 1e-30 },
                                               table, bicg_tmp );
            linalg::solvers::solve( cg, D, y, lambda );
        }
        else
        {
            E.set_transposed( true );
            linalg::solvers::solve( bicg, E, y, lambda );
            E.set_transposed( false );
        }
        zero_on_boundary( y, bmask[vl] );
        if ( mmoc_adjoint )
        {
            // The full M y (boundary rows included): T* enters every row of the diffusion rhs M T*, the boundary
            // values of T* included. Only after A^T do the Dirichlet entries of T^n drop out.
            linalg::apply( M, y, My );
            mmoc->step_adjoint( T_old, vel, vel, prm.dt, 1, My, lambda, prm.adjoint_stokes ? &w_sens : nullptr,
                                prm.adjoint_stokes ? &w_sens : nullptr, gl );
            adjoint_escapes += mmoc->last_adjoint_escapes();
        }
        else
            linalg::apply( M, y, lambda );
        if ( prm.adjoint_stokes )
        {
            // w = -(d r/d u^n)^T y ; adjoint Stokes K phi = [w, 0] (K symmetric, u = 0 rows zeroed) ;
            // lambda += F^T phi with F T = Z Mu (Ra T r_hat).
            // MMOC: r = D T^{n+1} - M A(u^n) T^n, so w = (d A(u) T^n / d u)^T M y, from step_adjoint above.
            if ( !mmoc_adjoint )
                velocity_sensitivity( dom, coords[vl], radii[vl], y, T_new, vel, w_sens, prm.dt, prm.kappa,
                                      prm.supg != 0 );
            adjoint_stokes( w_sens, feedback );
            linalg::lincomb( lambda, { 1.0, 1.0 }, { lambda, feedback } );
        }
        zero_on_boundary( lambda, bmask[vl] );
        table->clear();
    };

    // --- storage of the forward trajectory ----------------------------------------------------------------------
    const int                             N = prm.steps;
    std::vector< VectorW1Vec< Real > >    u_store;
    std::vector< VectorW1Scalar< Real > > T_store; // T^0..T^N (needed by the coupled adjoint)
    for ( int n = 0; n < N; ++n )
        u_store.emplace_back( "u" + std::to_string( n ), dom, owner[vl] );
    for ( int n = 0; n <= N; ++n )
        T_store.emplace_back( "Ts" + std::to_string( n ), dom, owner[vl] );

    /// Runs the forward model from T0 (T0 is overwritten with T^N). store: keep the velocities in u_store.
    /// frozen: do not solve Stokes, use u_store (filled by an earlier stored run) instead.
    std::function< void( int, const VectorW1Scalar< Real >&, const VectorW1Vec< Real >& ) > snapshot;
    auto forward = [&]( VectorW1Scalar< Real >& T, bool store, bool frozen ) {
        for ( int n = 0; n < N; ++n )
        {
            if ( frozen )
                linalg::assign( vel, u_store[n] );
            else
            {
                solve_stokes( T, vel ); // u^n = S(T^n)
                if ( n == 0 || n == N - 1 )
                    util::logroot << "  step " << n << ": max|u| = "
                                  << kernels::common::max_vector_magnitude( vel.grid_data() ) << "\n";
            }
            if ( store )
            {
                linalg::assign( u_store[n], vel );
                linalg::assign( T_store[n], T );
            }
            if ( snapshot && n % prm.dump_every == 0 )
                snapshot( n, T, vel );
            energy_step( T ); // T^{n+1} = E(u^n) T^n
        }
        if ( store )
            linalg::assign( T_store[N], T );
        if ( snapshot )
            snapshot( N, T, vel );
    };

    VectorW1Scalar< Real > T_obs( "T_obs", dom, owner[vl] ), T0( "T0", dom, owner[vl] ), T( "T", dom, owner[vl] ),
        dT( "dT", dom, owner[vl] ), lam( "lambda", dom, owner[vl] ), misfit( "misfit", dom, owner[vl] );

    auto objective = [&]( const VectorW1Scalar< Real >& TN ) {
        linalg::lincomb( misfit, { 1.0, -1.0 }, { TN, T_obs } );
        linalg::apply( M, misfit, tmp );
        return 0.5 * linalg::dot( misfit, tmp );
    };

    // --- optional dumps for visualisation ----------------------------------------------------------------------
    int rank = 0;
    MPI_Comm_rank( MPI_COMM_WORLD, &rank );
    const std::string rsuf = "_r" + std::to_string( rank ) + ".bin";
    VectorW1Scalar< Real > mlump( "mlump", dom, owner[vl] ), dens( "dens", dom, owner[vl] );
    {
        VectorW1Scalar< Real > ones( "ones_T", dom, owner[vl] );
        linalg::assign( ones, 1.0 );
        linalg::apply( M, ones, mlump ); // lumped mass: turns dual vectors (adjoint, gradient) into densities
    }
    auto dump = [&]( const std::string& name, const VectorW1Scalar< Real >& v ) {
        if ( !prm.dump_dir.empty() )
            write_raw( prm.dump_dir + "/" + name + rsuf, v.grid_data() );
    };
    auto dump_dual = [&]( const std::string& name, const VectorW1Scalar< Real >& v ) {
        if ( prm.dump_dir.empty() )
            return;
        linalg::assign( dens, v );
        divide_entries( dom, dens, mlump );
        write_raw( prm.dump_dir + "/" + name + rsuf, dens.grid_data() );
    };
    auto dump_vec = [&]( const std::string& name, const VectorW1Vec< Real >& v ) {
        if ( prm.dump_dir.empty() )
            return;
        for ( int d = 0; d < 3; ++d )
            write_raw( prm.dump_dir + "/" + name + "_" + std::to_string( d ) + rsuf, v.grid_data().comp_[d] );
    };
    if ( !prm.dump_dir.empty() )
    {
        VectorW1Vec< Real > xyz( "xyz", dom, owner[vl] );
        node_positions( dom, coords[vl], radii[vl], xyz );
        dump_vec( "xyz", xyz );
    }

    // --- optional XDMF output: one writer per run; the registered buffers are filled before each write() -----
    const bool                                xdmf_on = !prm.xdmf_dir.empty();
    VectorW1Scalar< Real >                    xT( "T", dom, owner[vl] ), xlam( "adjoint", dom, owner[vl] ),
        xobs( "T_obs", dom, owner[vl] ), xmis( "misfit", dom, owner[vl] ), xdT( "dT", dom, owner[vl] ),
        xgrad( "gradient", dom, owner[vl] );
    VectorW1Vec< Real >                       xu( "u", dom, owner[vl] );
    VectorW1Scalar< Real >                    xTd( "T_diff", dom, owner[vl] ); // (T_pert - T_base) / h
    VectorW1Vec< Real >                       xud( "u_diff", dom, owner[vl] ); // (u_pert - u_base) / h
    std::optional< io::XDMFOutput< Real > >   xdmf_true, xdmf_base, xdmf_adj, xdmf_fields, xdmf_pert;
    if ( xdmf_on )
    {
        for ( auto* w : { &xdmf_true, &xdmf_base } )
        {
            w->emplace( prm.xdmf_dir + ( w == &xdmf_true ? "/true" : "/base" ), dom, coords[vl], radii[vl] );
            ( *w )->add( xT.grid_data() );
            ( *w )->add( xu.grid_data() );
        }
        // first Taylor run (h = h0): the perturbed state and its difference to the base run, scaled by 1/h
        xdmf_pert.emplace( prm.xdmf_dir + "/perturbed", dom, coords[vl], radii[vl] );
        xdmf_pert->add( xT.grid_data() );
        xdmf_pert->add( xu.grid_data() );
        xdmf_pert->add( xTd.grid_data() );
        xdmf_pert->add( xud.grid_data() );
        xdmf_adj.emplace( prm.xdmf_dir + "/adjoint", dom, coords[vl], radii[vl] );
        xdmf_adj->add( xlam.grid_data() ); // density: lambda divided by the lumped mass
        xdmf_fields.emplace( prm.xdmf_dir + "/fields", dom, coords[vl], radii[vl] );
        for ( auto* f : { &xobs, &xmis, &xdT, &xgrad } )
            xdmf_fields->add( f->grid_data() );
    }
    /// Writes T^n (and u^n, n < N; at n = N the last velocity u^{N-1} is repeated) as time step n.
    auto xdmf_state = [&]( std::optional< io::XDMFOutput< Real > >& w, int n, const VectorW1Scalar< Real >& Tn,
                           const VectorW1Vec< Real >& un ) {
        if ( !xdmf_on )
            return;
        linalg::assign( xT, Tn );
        linalg::assign( xu, un );
        w->write( n );
    };
    auto xdmf_adjoint = [&]( int n, const VectorW1Scalar< Real >& l ) {
        if ( !xdmf_on )
            return;
        linalg::assign( xlam, l );
        divide_entries( dom, xlam, mlump );
        xdmf_adj->write( n );
    };

    // 1) synthetic observation: T_obs = forward(T_true)
    if ( prm.ic_checkpoint_dir.empty() )
        initial_temperature( dom, coords[vl], radii[vl], T_obs, prm.r_min, prm.r_max, prm.ic_lon_offset );
    else
    {
        // T of a mantlecirculation run: needs the same level and subdomain layout (any number of ranks).
        auto meta = io::read_xdmf_checkpoint_metadata( prm.ic_checkpoint_dir );
        if ( meta.is_err() )
            Kokkos::abort( meta.error().c_str() );
        auto ok = io::read_xdmf_checkpoint_grid(
            prm.ic_checkpoint_dir, std::string( "T" ), prm.ic_checkpoint_step, dom, T_obs.grid_data() );
        if ( ok.is_err() )
            Kokkos::abort( ok.error().c_str() );
        const bool dimensional = meta.unwrap().is_dimensional == 1;
        if ( dimensional )
        {
            // (T - T_surface) / Delta T, so that T is 0 at the surface and 1 at the CMB like our Dirichlet values
            VectorW1Scalar< Real > ones( "ones_ckpt", dom, owner[vl] );
            linalg::assign( ones, 1.0 );
            linalg::lincomb( T_obs, { 1.0 / prm.ic_checkpoint_dT, -prm.ic_checkpoint_Ts / prm.ic_checkpoint_dT },
                             { T_obs, ones } );
        }
        util::logroot << "T_true from checkpoint " << prm.ic_checkpoint_dir << " step " << prm.ic_checkpoint_step
                      << ( dimensional ? " (dimensional: (T - " + std::to_string( prm.ic_checkpoint_Ts ) + ") / " +
                                             std::to_string( prm.ic_checkpoint_dT ) + ")"
                                       : " (nondimensional)" )
                      << ", T in [" << linalg::min_entry( T_obs ) << ", "
                      << linalg::max_entry( T_obs ) << "]\n";
    }
    kernels::common::assign_masked_else_keep_old( T_obs.grid_data(), g_bc.grid_data(), bmask[vl], BOUNDARY );
    util::logroot << "Ground-truth run from T_true (synthetic T_obs) ...\n";
    snapshot = [&]( int n, const VectorW1Scalar< Real >& Tn, const VectorW1Vec< Real >& un ) {
        dump( "true_T_" + std::to_string( n ), Tn );
        if ( n < N )
            dump_vec( "true_u_" + std::to_string( n ), un );
        xdmf_state( xdmf_true, n, Tn, un );
    };
    forward( T_obs, false, false );
    dump( "T_obs", T_obs );

    // 2) base run from the guess T^0 = T_obs, storing the trajectory
    linalg::assign( T0, T_obs );
    if ( prm.clamp_initial )
        clamp_entries( dom, T0, Real( 0 ), Real( 1 ) ); // T^0 within the Dirichlet range, like every perturbed start
    linalg::assign( T, T0 );
    util::logroot << "Base forward run from T^0 = T_obs ...\n";
    snapshot = [&]( int n, const VectorW1Scalar< Real >& Tn, const VectorW1Vec< Real >& un ) {
        dump( "base_T_" + std::to_string( n ), Tn );
        if ( n < N )
            dump_vec( "base_u_" + std::to_string( n ), un );
        xdmf_state( xdmf_base, n, Tn, un );
    };
    forward( T, true, false );
    snapshot = nullptr;
    const double J0 = objective( T );
    VectorW1Scalar< Real > TN_base( "TN_base", dom, owner[vl] );
    linalg::assign( TN_base, T );
    dump( "misfit", misfit );

    // 2a) optional: dot-product test of the Stokes map T -> u = S(T) against adjoint_stokes, and repeatability
    if ( prm.check_stokes_adj )
    {
        VectorW1Scalar< Real > xT( "xT", dom, owner[vl] ), g1( "g1", dom, owner[vl] ), g2( "g2", dom, owner[vl] );
        VectorW1Vec< Real >    u1( "u1", dom, owner[vl] ), u2( "u2", dom, owner[vl] ), w( "w", dom, owner[vl] ),
            rot( "rot", dom, owner[vl] );
        perturbation( dom, coords[vl], radii[vl], xT, prm.r_min, prm.r_max );
        util::logroot << "Stokes adjoint check: <S(x), w> vs <x, S^T w>; repeat = rel. difference of two identical "
                         "solves\n";
        util::logroot << "  w                        <S(x), w>           <x, S^T w>          rel. err    repeat S    "
                         "repeat S^T\n";
        solve_stokes( xT, u1 );
        solve_stokes( xT, u2 );
        linalg::lincomb( u2, { 1.0, -1.0 }, { u2, u1 } );
        const double rep_f = std::sqrt( linalg::dot( u2, u2 ) / linalg::dot( u1, u1 ) );
        for ( int c = 0; c < 3; ++c )
        {
            // c = 0: the base velocity u^{N/2} (smooth); 1: a rigid rotation about z; 2: their sum
            const char* name = c == 0 ? "u^{N/2}" : ( c == 1 ? "rotation e_z x X" : "u^{N/2} + rotation" );
            rotation_mode( dom, coords[vl], radii[vl], 2, rot );
            const double sr = kernels::common::max_vector_magnitude( u_store[N / 2].grid_data() ) /
                              kernels::common::max_vector_magnitude( rot.grid_data() );
            linalg::lincomb( w, { c != 1 ? 1.0 : 0.0, c != 0 ? sr : 0.0 }, { u_store[N / 2], rot } );
            adjoint_stokes( w, g1 );
            adjoint_stokes( w, g2 );
            zero_on_boundary( g1, bmask[vl] ); // x vanishes on the boundary, as every admissible dT does
            zero_on_boundary( g2, bmask[vl] );
            const double lhs = linalg::dot( u1, w ), rhs = linalg::dot( xT, g1 );
            linalg::lincomb( g2, { 1.0, -1.0 }, { g2, g1 } );
            const double rep_a = std::sqrt( linalg::dot( g2, g2 ) / linalg::dot( g1, g1 ) );
            char         line[200];
            std::snprintf( line, sizeof( line ), "  %-22s   %+.12e   %+.12e   %.3e   %.3e   %.3e\n", name, lhs, rhs,
                           std::abs( lhs - rhs ) / std::max( std::abs( lhs ), std::abs( rhs ) ), rep_f, rep_a );
            util::logroot << line;
        }
    }

    // 2b) optional: central-difference check of the MMOC step adjoint at the middle of the base trajectory
    if ( prm.mmoc && prm.check_mmoc_adj )
    {
        const int              n = N / 2;
        VectorW1Scalar< Real > xT( "xT", dom, owner[vl] ), vT( "vT", dom, owner[vl] ), Tb( "Tb", dom, owner[vl] ),
            Tp( "Tp", dom, owner[vl] ), Tm( "Tm", dom, owner[vl] );
        VectorW1Vec< Real > du( "du", dom, owner[vl] ), ub( "ub", dom, owner[vl] ), u_p( "u_p", dom, owner[vl] ),
            u_m( "u_m", dom, owner[vl] );
        perturbation( dom, coords[vl], radii[vl], xT, prm.r_min, prm.r_max );
        linalg::assign( vT, T_store[N] ); // any consistent test vector
        solve_stokes( xT, du );            // an admissible velocity direction (zero on the boundary)
        linalg::assign( vel, u_store[n] );

        mmoc->step_adjoint( T_store[n], vel, vel, prm.dt, 1, vT, Tb, &ub, &ub, gl );
        const double g_T = linalg::dot( xT, Tb );
        const double g_u = linalg::dot( du, ub );
        const double su  = kernels::common::max_vector_magnitude( vel.grid_data() ) /
                          kernels::common::max_vector_magnitude( du.grid_data() );
        util::logroot << "MMOC step adjoint check at step " << n << " (adjoint escapes "
                      << mmoc->last_adjoint_escapes() << "): <x, A^T v> = " << g_T << ", <du, u_bar> = " << g_u
                      << "\n";
        util::logroot << "      eps        FD (T)            rel. err (T)   FD (u)            rel. err (u)\n";
        for ( double eps = 1e-2; eps > 1e-9; eps *= 0.1 )
        {
            linalg::lincomb( Tp, { 1.0, eps }, { T_store[n], xT } );
            linalg::lincomb( Tm, { 1.0, -eps }, { T_store[n], xT } );
            mmoc->step( Tp, vel, vel, prm.dt, 1, gl );
            mmoc->step( Tm, vel, vel, prm.dt, 1, gl );
            linalg::lincomb( Tp, { 1.0, -1.0 }, { Tp, Tm } );
            const double fd_T = linalg::dot( Tp, vT ) / ( 2 * eps );

            const double e = eps * su;
            linalg::lincomb( u_p, { 1.0, e }, { vel, du } );
            linalg::lincomb( u_m, { 1.0, -e }, { vel, du } );
            linalg::assign( Tp, T_store[n] );
            linalg::assign( Tm, T_store[n] );
            mmoc->step( Tp, u_p, u_p, prm.dt, 1, gl );
            mmoc->step( Tm, u_m, u_m, prm.dt, 1, gl );
            linalg::lincomb( Tp, { 1.0, -1.0 }, { Tp, Tm } );
            const double fd_u = linalg::dot( Tp, vT ) / ( 2 * e );

            char line[160];
            std::snprintf( line, sizeof( line ), "  %.1e   %.10e   %.3e      %.10e   %.3e\n", eps, fd_T,
                           std::abs( fd_T - g_T ) / std::abs( g_T ), fd_u, std::abs( fd_u - g_u ) / std::abs( g_u ) );
            util::logroot << line;
        }
        util::logroot << "  (eps for u is relative: du is scaled to max|u^n|)\n";

        if ( prm.check_layers )
        {
            // The u part again, with du (which velocity nodes move) or v (whose traces count) restricted to radial
            // layers k counted from the surface (k = 0 the surface nodes). Both sides use the same du and v, so each
            // row is an exact identity; the row that carries the mismatch locates it.
            struct Case
            {
                const char* name;
                int         du_lo, du_hi, v_lo, v_hi;
            };
            const int  K       = 1 << 20;
            const Case cases[] = { { "all / all", 0, K, 0, K },
                                   { "du k=0 (surface nodes)", 0, 0, 0, K },
                                   { "du k=1", 1, 1, 0, K },
                                   { "du k=2", 2, 2, 0, K },
                                   { "du k>=3", 3, K, 0, K },
                                   { "v k=1 (top interior layer)", 0, K, 1, 1 },
                                   { "v k=2", 0, K, 2, 2 },
                                   { "v k>=3", 0, K, 3, K },
                                   { "v k=1, du k=0", 0, 0, 1, 1 },
                                   { "v k=1, du k=1", 1, 1, 1, 1 } };
            VectorW1Vec< Real >    duc( "duc", dom, owner[vl] );
            VectorW1Scalar< Real > vc( "vc", dom, owner[vl] );
            util::logroot << "MMOC step adjoint check, u part by layers (k from the surface; v zeroed on the "
                             "boundary in every row):\n";
            util::logroot << "  case                          <du, u_bar>         FD eps=1e-4         FD eps=1e-5   "
                             "      FD eps=1e-6         rel. err (1e-5)\n";
            for ( const auto& c : cases )
            {
                linalg::assign( duc, du );
                keep_layers( dom, duc.grid_data(), c.du_lo, c.du_hi, 3 );
                linalg::assign( vc, vT );
                zero_on_boundary( vc, bmask[vl] );
                keep_layers( dom, vc.grid_data(), c.v_lo, c.v_hi, 1 );

                mmoc->step_adjoint( T_store[n], vel, vel, prm.dt, 1, vc, Tb, &ub, &ub, gl );
                const double ga = linalg::dot( duc, ub );
                double       fd[3];
                const double sc = kernels::common::max_vector_magnitude( vel.grid_data() ) /
                                  kernels::common::max_vector_magnitude( du.grid_data() );
                for ( int i = 0; i < 3; ++i )
                {
                    const double e = std::pow( 10.0, -4 - i ) * sc;
                    linalg::lincomb( u_p, { 1.0, e }, { vel, duc } );
                    linalg::lincomb( u_m, { 1.0, -e }, { vel, duc } );
                    linalg::assign( Tp, T_store[n] );
                    linalg::assign( Tm, T_store[n] );
                    mmoc->step( Tp, u_p, u_p, prm.dt, 1, gl );
                    mmoc->step( Tm, u_m, u_m, prm.dt, 1, gl );
                    linalg::lincomb( Tp, { 1.0, -1.0 }, { Tp, Tm } );
                    fd[i] = linalg::dot( Tp, vc ) / ( 2 * e );
                }
                char line[256];
                std::snprintf( line, sizeof( line ), "  %-28s  %+.10e   %+.10e   %+.10e   %+.10e   %.3e\n", c.name, ga,
                               fd[0], fd[1], fd[2], std::abs( fd[1] - ga ) / std::max( std::abs( fd[1] ), 1e-300 ) );
                util::logroot << line;
            }
        }
    }

    // 3) adjoint: lambda^N = M (T^N - T_obs), then N transposed steps backward through the stored velocities
    util::logroot << "Adjoint run ...\n";
    linalg::assign( lam, tmp ); // tmp = M (T^N - T_obs) from objective()
    zero_on_boundary( lam, bmask[vl] );
    dump_dual( "adj_" + std::to_string( N ), lam );
    xdmf_adjoint( N, lam );
    for ( int n = N - 1; n >= 0; --n )
    {
        linalg::assign( vel, u_store[n] );
        adjoint_step( lam, T_store[n], T_store[n + 1] );
        if ( n % prm.dump_every == 0 )
        {
            dump_dual( "adj_" + std::to_string( n ), lam );
            xdmf_adjoint( n, lam );
        }
    }
    // lam = dJ/dT^0 (a dual vector: dJ = lam . dT)
    if ( mmoc_adjoint )
        util::logroot << "MMOC adjoint: " << adjoint_escapes
                      << " escaped node evaluations over all steps (their foot-point derivative is dropped)\n";

    perturbation( dom, coords[vl], radii[vl], dT, prm.r_min, prm.r_max );
    {
        // Range of T^0 on the interior nodes: the MMOC global clamp bounds are min/max T, which only stay fixed
        // under T^0 + h dT if they sit on Dirichlet nodes (or dT vanishes where T^0 is extremal).
        VectorW1Scalar< Real > Ti( "T0_interior", dom, owner[vl] );
        linalg::assign( Ti, T0 );
        kernels::common::assign_masked_else_keep_old( Ti.grid_data(), Real( 0.5 ), bmask[vl], BOUNDARY );
        util::logroot << "T^0 interior range [" << linalg::min_entry( Ti ) << ", " << linalg::max_entry( Ti )
                      << "] (Dirichlet values 0 and 1)\n";
        if ( prm.clamp_initial )
        {
            // dT <- (clamp(T^0 + h0 dT, 0, 1) - T^0) / h0. With T^0 in [0, 1], T^0 + h dT (h <= h0) is a convex
            // combination of two states in [0, 1], so no perturbed start leaves the Dirichlet range.
            VectorW1Scalar< Real > Tc( "T0_clamped", dom, owner[vl] );
            linalg::lincomb( Tc, { 1.0, prm.h0 }, { T0, dT } );
            clamp_entries( dom, Tc, Real( 0 ), Real( 1 ) );
            linalg::lincomb( dT, { 1.0 / prm.h0, -1.0 / prm.h0 }, { Tc, T0 } );
            util::logroot << "dT <- (clamp(T0 + h0 dT, 0, 1) - T0) / h0\n";
        }
        if ( prm.dT_weight )
        {
            // dT <- dT * max(0, 4 T^0 (1 - T^0)): zero where T^0 is at or beyond the Dirichlet range, so that
            // T^0 + h dT does not move the global min/max (for h < 1/4).
            weight_by_range( dom, T0, dT );
            util::logroot << "dT weighted by max(0, 4 T0 (1 - T0))\n";
        }
    }
    const double gdT = linalg::dot( lam, dT );
    dump( "dT", dT );
    dump_dual( "gradient", lam );
    if ( xdmf_on )
    {
        linalg::assign( xobs, T_obs );
        linalg::assign( xmis, misfit );
        linalg::assign( xdT, dT );
        linalg::assign( xgrad, lam );
        divide_entries( dom, xgrad, mlump );
        xdmf_fields->write( 0 );
    }
    if ( !prm.dump_dir.empty() )
    {
        // Response of the final temperature to the perturbation, (T^N(T0 + h dT) - T^N(T0)) / h, with the base
        // velocities (what the adjoint sees) and with re-solved Stokes (the real model).
        const double hv = 1e-3;
        for ( int fr = 1; fr >= 0; --fr )
        {
            linalg::lincomb( T, { 1.0, hv }, { T0, dT } );
            forward( T, false, fr == 1 );
            linalg::lincomb( T, { 1.0 / hv, -1.0 / hv }, { T, TN_base } );
            dump( fr ? "response_frozen" : "response_coupled", T );
        }
    }
    util::logroot << "J(T^0) = " << J0 << ",  g . dT = " << gdT << ",  |g|_inf = " << linalg::norm_inf( lam ) << "\n";

    // 4) Taylor remainder test
    util::logroot << "Adjoint: " << ( prm.adjoint_stokes ? "with adjoint Stokes (buoyancy feedback)" : "velocity held fixed" )
                  << ", energy step " << ( prm.supg ? "SUPG (tau held fixed in the adjoint)" : "Galerkin" ) << "\n";
    if ( prm.mmoc )
        util::logroot << "Forward energy step: MMOC transport + implicit diffusion; adjoint: "
                      << ( mmoc_adjoint ? "MMOC step adjoint (consistent)" : "SUPG step (not the adjoint of MMOC)" )
                      << "; interpolation width " << prm.mmoc_interp_w << ", limiter " << prm.mmoc_limiter
                      << "\n";
    util::logroot << "Taylor test, "
                  << ( prm.frozen           ? "perturbed runs reuse the base velocities (exact adjoint)"
                       : prm.adjoint_stokes ? "perturbed runs re-solve Stokes (adjoint includes the buoyancy feedback)"
                                            : "perturbed runs re-solve Stokes (adjoint ignores buoyancy)" )
                  << "\n";
    util::logroot << "      h            J(T0+h dT)        |dJ|           rate1   |dJ - h g.dT|   rate2\n";
    double h = prm.h0, prev1 = 0, prev2 = 0;
    for ( int k = 0; prm.taylor && k <= prm.halvings; ++k, h *= prm.h_factor )
    {
        linalg::lincomb( T, { 1.0, h }, { T0, dT } );
        if ( xdmf_on && k == 0 )
            snapshot = [&, h]( int n, const VectorW1Scalar< Real >& Tn, const VectorW1Vec< Real >& un ) {
                const int nu = n < N ? n : N - 1; // at n = N the last velocity u^{N-1} is repeated
                linalg::assign( xT, Tn );
                linalg::assign( xu, un );
                linalg::lincomb( xTd, { 1.0 / h, -1.0 / h }, { Tn, T_store[n] } );
                linalg::lincomb( xud, { 1.0 / h, -1.0 / h }, { un, u_store[nu] } );
                xdmf_pert->write( n );
            };
        forward( T, false, prm.frozen != 0 );
        snapshot = nullptr;
        const double Jh = objective( T );
        const double r1 = std::abs( Jh - J0 );
        const double r2 = std::abs( Jh - J0 - h * gdT );
        char line[256];
        if ( k == 0 )
            std::snprintf( line, sizeof( line ), "  %.4e   %.10e   %.4e     -     %.4e      -\n", h, Jh, r1, r2 );
        else
            std::snprintf( line, sizeof( line ), "  %.4e   %.10e   %.4e   %5.2f   %.4e   %5.2f\n", h, Jh, r1,
                           std::log( prev1 / r1 ) / std::log( 1.0 / prm.h_factor ), r2,
                           std::log( prev2 / r2 ) / std::log( 1.0 / prm.h_factor ) );
        util::logroot << line;
        prev1 = r1;
        prev2 = r2;
    }
    util::logroot << "Expected: rate1 = 1, rate2 = 2 if the gradient is exact.\n";
    return 0;
}

int main( int argc, char** argv )
{
    util::terra_initialize( &argc, &argv );

    Parameters prm;
    CLI::App   app{ "Adjoint Taylor test for the initial-condition problem (reference: HyTeG SphereInverse)" };
    util::add_option_with_default( app, "--min-level", prm.min_level, "Coarsest multigrid level." );
    util::add_option_with_default( app, "--max-level", prm.max_level, "Finest level (velocity and temperature)." );
    util::add_option_with_default( app, "--lat-sdr", prm.lat_sdr, "Lateral subdomain refinement." );
    util::add_option_with_default( app, "--rad-sdr", prm.rad_sdr, "Radial subdomain refinement." );
    util::add_option_with_default( app, "--Ra", prm.Ra, "Rayleigh number." );
    util::add_option_with_default( app, "--kappa", prm.kappa, "Thermal diffusivity." );
    util::add_option_with_default( app, "--dt", prm.dt, "Fixed time step." );
    util::add_option_with_default( app, "--steps", prm.steps, "Number of time steps." );
    util::add_option_with_default( app, "--h0", prm.h0, "Largest Taylor-test perturbation size." );
    util::add_option_with_default( app, "--halvings", prm.halvings, "Number of reductions of h (by --h-factor)." );
    util::add_option_with_default( app, "--h-factor", prm.h_factor, "Factor applied to h between Taylor points." );
    util::add_option_with_default( app, "--frozen-velocity", prm.frozen,
                                   "1: perturbed runs reuse the base velocities; 0: they re-solve Stokes." );
    util::add_option_with_default( app, "--stokes-tol", prm.stokes_tol, "FGMRES relative tolerance." );
    util::add_option_with_default( app, "--energy-tol", prm.energy_tol, "BiCGStab relative tolerance." );
    util::add_option_with_default(
        app, "--mg-cheby-order", prm.mg_cheby_order, "Velocity-multigrid Chebyshev smoother order (1 = weighted Jacobi)." );
    util::add_option_with_default(
        app, "--mg-smoothing-steps", prm.mg_smoothing_steps, "Velocity-multigrid Chebyshev pre/post smoothing steps." );
    util::add_option_with_default( app,
                                   "--mg-power-iterations",
                                   prm.mg_power_iterations,
                                   "Power iterations for the Chebyshev smoother's lambda_max estimate." );
    util::add_option_with_default( app, "--dump-dir", prm.dump_dir, "Write fields for visualisation into this directory." );
    util::add_option_with_default( app, "--dump-every", prm.dump_every,
                                   "Snapshot interval in time steps (raw dumps and XDMF)." );
    util::add_option_with_default( app, "--xdmf-dir", prm.xdmf_dir,
                                   "Write XDMF output (ParaView) of the true, base and adjoint runs into "
                                   "<dir>/{true,base,adjoint,perturbed}, plus T_obs, misfit, dT and gradient in <dir>/fields." );
    util::add_option_with_default( app, "--taylor", prm.taylor, "Run the Taylor test (0: only the fields)." );
    util::add_option_with_default( app, "--adjoint-stokes", prm.adjoint_stokes,
                                   "1: include the buoyancy feedback via an adjoint Stokes solve per step." );
    util::add_option_with_default( app, "--supg", prm.supg, "1: SUPG energy step; 0: pure Galerkin." );
    util::add_option_with_default( app, "--freeslip", prm.freeslip,
                                   "Free-slip velocity on 1: both boundaries (rigid rotations projected out), 2: the "
                                   "CMB only, 3: the surface only (no-slip on the other); 0: no-slip on both." );
    util::add_option_with_default( app, "--mmoc", prm.mmoc,
                                   "1: forward energy step = MMOC transport + implicit diffusion." );
    util::add_option_with_default( app, "--mmoc-adjoint", prm.mmoc_adjoint,
                                   "With --mmoc 1: 1 = adjoint of the MMOC step; 0 = SUPG adjoint." );
    util::add_option_with_default( app, "--r-min", prm.r_min, "Inner shell radius (nondimensional)." );
    util::add_option_with_default( app, "--r-max", prm.r_max, "Outer shell radius (nondimensional)." );
    util::add_option_with_default( app, "--ic-checkpoint-dir", prm.ic_checkpoint_dir,
                                   "Take T_true from this mantlecirculation XDMF checkpoint directory (the run must use "
                                   "the same --max-level, --lat-sdr and --rad-sdr)." );
    util::add_option_with_default( app, "--ic-checkpoint-step", prm.ic_checkpoint_step, "Write step to read." );
    util::add_option_with_default( app, "--ic-checkpoint-dT", prm.ic_checkpoint_dT,
                                   "Delta T (K) of the checkpoint run (dimensional checkpoints)." );
    util::add_option_with_default( app, "--ic-checkpoint-Ts", prm.ic_checkpoint_Ts,
                                   "Surface temperature (K) of the checkpoint run (dimensional checkpoints)." );
    util::add_option_with_default( app, "--ic-lon-offset", prm.ic_lon_offset,
                                   "Rotate the initial temperature about z by this many degrees (0 keeps its mirror "
                                   "planes on the meridional diamond seams)." );
    util::add_option_with_default( app, "--clamp-initial", prm.clamp_initial,
                                   "1: clamp T^0 to [0, 1] and replace dT by (clamp(T^0 + h0 dT, 0, 1) - T^0) / h0, so no "
                                   "perturbed start leaves [0, 1] and the MMOC global range stays fixed." );
    util::add_option_with_default( app, "--dT-weight", prm.dT_weight,
                                   "1: multiply the Taylor direction dT by max(0, 4 T0 (1 - T0)), so that it vanishes "
                                   "where T0 is at or beyond the Dirichlet range." );
    util::add_option_with_default( app, "--mmoc-global-limiter", prm.mmoc_global_limiter,
                                   "1: clip MMOC values to the global range of T^n; 0: off (the step is then linear "
                                   "in T)." );
    util::add_option_with_default( app, "--check-stokes-adjoint", prm.check_stokes_adj,
                                   "1: dot-product test <S(x), w> = <x, S^T w> of the Stokes map T -> u and the "
                                   "adjoint Stokes feedback, and the spread of repeated identical solves." );
    util::add_option_with_default( app, "--check-layers", prm.check_layers,
                                   "With --check-mmoc-adjoint 1: repeat the u part with du or v restricted to radial "
                                   "layers counted from the surface (needs --rad-sdr 0)." );
    util::add_option_with_default( app, "--check-mmoc-adjoint", prm.check_mmoc_adj,
                                   "1: finite-difference check of the MMOC step adjoint before the adjoint run." );
    util::add_option_with_default( app, "--mmoc-interp-width", prm.mmoc_interp_w,
                                   "MMOC stencil nodes per direction for T: 2 = Q1, 4 = cubic, 6 = quintic." );
    app.add_option( "--mmoc-limiter", prm.mmoc_limiter, "MMOC cell-range limiter for T." )
        ->check( CLI::IsMember( { "clip", "q1fallback", "none" } ) )
        ->capture_default_str();
    CLI11_PARSE( app, argc, argv );

    return run( prm );
}
