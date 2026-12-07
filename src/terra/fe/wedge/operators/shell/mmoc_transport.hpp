#pragma once

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "communication/shell/communication.hpp"
#include "fe/wedge/sl/ghost_exchange.hpp"
#include "fe/wedge/sl/ghosted_geometry.hpp"
#include "fe/wedge/sl/interpolation_linearisation.hpp"
#include "fe/wedge/sl/point_location.hpp"
#include "grid/shell/spherical_shell.hpp"
#include "linalg/vector_w1.hpp"
#include "mpi/mpi.hpp"
#include "util/timer.hpp"

/// @file
///
/// Modified method of characteristics (MMOC) transport of a Q1 nodal field on the spherical shell.
///
/// Solves the pure advection problem
/// \f[
///   \partial_t T + \mathbf{u} \cdot \nabla T = 0, \qquad t \in [t^n, t^{n+1}]
/// \f]
/// exactly along characteristics: every node \f$ x_i \f$ is traced **backwards** by integrating
/// \f$ \mathrm{d}X/\mathrm{d}s = -\hat{\mathbf{u}}(X, s) \f$ from \f$ X(0) = x_i \f$ over \f$ s \in [0, \Delta t] \f$,
/// and the new value is the old field at the foot point, \f$ T^{n+1}_i = T^n(X(\Delta t)) \f$. Velocity is
/// interpolated linearly in time; backwards integration maps pseudo-time \f$ s \f$ to \f$ t^{n+1} - s \f$.
///
/// @note With multiple substeps the time-interpolation weight must be tracked in *global* pseudo-time,
///       \f$ \tau = (m + c_k)/M \f$; reusing the raw stage weight \f$ c_k \f$ per substep drops the order to first.
///
/// Advectively unconditionally stable (no CFL from the tracing); the implementation is bounded by the ghost-layer
/// width (sized from \ref MMOCTransportOptions::max_courant), since a foot point must stay inside the subdomain plus its
/// ghosts. \ref MMOCTransport::substeps_for_accuracy converts a Courant number into a substep count.
///
/// **Interpolation.** The foot-point value uses \ref terra::fe::wedge::sl::evaluate_high_order_scalar over the
/// structured index stencil (not the Q1 wedge shape functions, which are only second order and dominate the
/// numerical diffusion). The velocity along the trajectory uses Q1 by default; see
/// \ref MMOCTransportOptions::velocity_interpolation_width.
///
/// Accuracy (test_mmoc_rotation, one revolution of a cone): the scheme retains the shape of the rotating cone
/// better than entropy viscosity and SUPG on the same mesh, it has no phase lag, and it is less diffusive, so the
/// amplitude of the cone is conserved better.
///
/// Diffusion is not part of this operator; combine it with an implicit diffusion solve by operator splitting.

namespace terra::fe::wedge::operators::shell {

/// @brief Explicit Runge-Kutta scheme used to trace the characteristics.
enum class TimeSteppingScheme
{
    /// First order.
    ExplicitEuler,
    /// Third order.
    RK3,
    /// Third order, Ralston's minimum-error coefficients.
    Ralston,
    /// Fourth order.
    RK4,
};

/// @brief Butcher tableau, sized for the schemes in \ref TimeSteppingScheme.
template < typename ScalarType >
struct ButcherTableau
{
    static constexpr int max_stages = 4;

    int        stages                    = 1;
    ScalarType A[max_stages][max_stages] = {};
    ScalarType b[max_stages]             = {};
    ScalarType c[max_stages]             = {};
};

template < typename ScalarType >
ButcherTableau< ScalarType > butcher_tableau( const TimeSteppingScheme scheme )
{
    ButcherTableau< ScalarType > t;

    switch ( scheme )
    {
    case TimeSteppingScheme::ExplicitEuler:
        t.stages = 1;
        t.b[0]   = 1;
        t.c[0]   = 0;
        break;

    case TimeSteppingScheme::RK3:
        t.stages  = 3;
        t.A[1][0] = ScalarType( 0.5 );
        t.A[2][0] = ScalarType( -1 );
        t.A[2][1] = ScalarType( 2 );
        t.b[0]    = ScalarType( 1 ) / 6;
        t.b[1]    = ScalarType( 2 ) / 3;
        t.b[2]    = ScalarType( 1 ) / 6;
        t.c[0]    = 0;
        t.c[1]    = ScalarType( 0.5 );
        t.c[2]    = 1;
        break;

    case TimeSteppingScheme::Ralston:
        t.stages  = 3;
        t.A[1][0] = ScalarType( 0.5 );
        t.A[2][1] = ScalarType( 0.75 );
        t.b[0]    = ScalarType( 2 ) / 9;
        t.b[1]    = ScalarType( 1 ) / 3;
        t.b[2]    = ScalarType( 4 ) / 9;
        t.c[0]    = 0;
        t.c[1]    = ScalarType( 0.5 );
        t.c[2]    = ScalarType( 0.75 );
        break;

    case TimeSteppingScheme::RK4:
        t.stages  = 4;
        t.A[1][0] = ScalarType( 0.5 );
        t.A[2][1] = ScalarType( 0.5 );
        t.A[3][2] = ScalarType( 1 );
        t.b[0]    = ScalarType( 1 ) / 6;
        t.b[1]    = ScalarType( 1 ) / 3;
        t.b[2]    = ScalarType( 1 ) / 3;
        t.b[3]    = ScalarType( 1 ) / 6;
        t.c[0]    = 0;
        t.c[1]    = ScalarType( 0.5 );
        t.c[2]    = ScalarType( 0.5 );
        t.c[3]    = 1;
        break;
    }

    return t;
}

/// @brief Configuration of \ref MMOCTransport.
struct MMOCTransportOptions
{
    /// Runge-Kutta scheme of the backward trajectory integration.
    TimeSteppingScheme scheme = TimeSteppingScheme::RK4;

    /// Stencil nodes per direction for the transported field at the foot point: 2 = Q1, 4 = cubic,
    /// 6 = quintic; see \ref terra::fe::wedge::sl::evaluate_high_order_scalar.
    int interpolation_width = sl::quintic_stencil_size;

    /// Stencil nodes per direction for the velocity along the trajectory, same meaning as above. Q1 (2) by
    /// default: a Stokes velocity is smooth, and Q1 is an order of magnitude cheaper per RK stage.
    int velocity_interpolation_width = 2;

    /// How the foot-point value is bounded by the range of its cell's nodes.
    sl::CellRangeLimiter limiter = sl::CellRangeLimiter::Clip;

    /// Largest Courant number the caller intends to step with. The ghost layer is sized from it and from
    /// `interpolation_width` (see \ref MMOCTransport::required_ghost_width), so the two can never disagree. The
    /// default reproduces the former fixed layer of \ref terra::fe::wedge::sl::default_ghost_width nodes.
    double max_courant = 0.9 * sl::default_ghost_width;
};

/// @brief Semi-Lagrangian (MMOC) advection of a Q1 nodal scalar field.
template < typename ScalarType >
class MMOCTransport
{
  public:
    using Vec3 = dense::Vec< ScalarType, 3 >;

    MMOCTransport(
        const grid::shell::DistributedDomain&                    domain,
        const grid::Grid4DDataScalar< grid::NodeOwnershipFlag >& ownership_mask,
        const TimeSteppingScheme                                 scheme              = TimeSteppingScheme::RK4,
        const int                                                interpolation_width = sl::quintic_stencil_size )
    : MMOCTransport(
          domain,
          ownership_mask,
          MMOCTransportOptions{ .scheme = scheme, .interpolation_width = interpolation_width } )
    {}

    MMOCTransport(
        const grid::shell::DistributedDomain&                    domain,
        const grid::Grid4DDataScalar< grid::NodeOwnershipFlag >& ownership_mask,
        const MMOCTransportOptions&                              options )
    : domain_( &domain )
    , ownership_mask_( ownership_mask )
    , exchange_( domain, required_ghost_width( options.interpolation_width, options.max_courant ) )
    , tableau_( butcher_tableau< ScalarType >( options.scheme ) )
    , interp_width_( options.interpolation_width )
    , vel_interp_width_( options.velocity_interpolation_width )
    , limiter_( options.limiter )
    {
        links_         = build_lateral_links( domain, exchange_.ghost_width() );
        multiplicity_  = build_multiplicity( domain, ownership_mask );
        coords_g_      = sl::ghosted_unit_sphere_coords< ScalarType >( domain, exchange_ );
        radii_g_       = sl::ghosted_shell_radii< ScalarType >( domain, exchange_ );
        lateral_valid_ = sl::ghosted_lateral_validity< ScalarType >( exchange_, coords_g_ );

        // Tolerance of the cone-coordinate containment test in locate_point, relative to |X|. mu = A^{-1} X is
        // formed through the adjugate of A = [p1 p2 p3]: its 2x2 minors cancel from O(1) operands down to
        // O(theta), theta being the angular cell size, and det A is O(theta^2), so mu carries a rounding error
        // of O(eps_mach / theta^2) relative to |X|. A fixed 1e-12 is exceeded from about refinement level 8 on;
        // a node then fails to locate its *own* position (it is a vertex of the seed cell), bounces between
        // the cells sharing that vertex until max_walk is spent, and is reported as an escape although it never
        // moved (28% of all nodes at level 10). Scale the tolerance with the mesh instead.
        {
            const int gw = exchange_.ghost_width();
            // coords_g_ is SoA: one 4D view per component. Owned node (0,0) and its x-neighbour of subdomain 0.
            double dot = 0;
            for ( int d = 0; d < 3; ++d )
            {
                auto p0 = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace{}, Kokkos::subview( coords_g_.comp_[d], 0, gw, gw, gw ) );
                auto p1 = Kokkos::create_mirror_view_and_copy(
                    Kokkos::HostSpace{}, Kokkos::subview( coords_g_.comp_[d], 0, gw + 1, gw, gw ) );
                dot += static_cast< double >( p0() ) * static_cast< double >( p1() );
            }
            const double theta = std::acos( std::min( 1.0, std::max( -1.0, dot ) ) );
            const double eps   = 64.0 * std::numeric_limits< double >::epsilon() / ( theta * theta );
            locate_eps_        = std::max( ScalarType( 1e-12 ), static_cast< ScalarType >( eps ) );
        }

        const auto bounds = sl::shell_radius_bounds< ScalarType >( domain );
        r_min_            = bounds.first;
        r_max_            = bounds.second;

        T_g_     = exchange_.allocate_scalar< ScalarType >( "mmoc_T_ghosted" );
        u_g_     = exchange_.allocate_vec< ScalarType, 3 >( "mmoc_u_ghosted" );
        u_old_g_ = exchange_.allocate_vec< ScalarType, 3 >( "mmoc_u_old_ghosted" );

        T_new_ = grid::Grid4DDataScalar< ScalarType >(
            "mmoc_T_new",
            exchange_.num_subdomains(),
            exchange_.num_nodes_lateral(),
            exchange_.num_nodes_lateral(),
            exchange_.num_nodes_radial() );
    }

    /// @brief Largest Courant number this implementation supports for a single \ref step.
    ///
    /// The characteristic tracing itself is unconditionally stable -- there is no CFL condition in the scheme.
    /// What is bounded is the *distance* the departure point may travel: it has to stay inside the local
    /// subdomain plus its ghost layer, because that is all the data available to interpolate from. Substepping
    /// does **not** relax this: substeps refine the trajectory but the foot point still ends up a full Courant
    /// number away. Raising the limit means asking for a larger \ref MMOCTransportOptions::max_courant.
    [[nodiscard]] ScalarType max_courant() const
    {
        // A margin below the ghost width, so that the foot point stays strictly inside the ghosted region.
        return ScalarType( 0.9 ) * exchange_.ghost_width();
    }

    /// @brief Ghost layer width in nodes.
    [[nodiscard]] int ghost_width() const { return exchange_.ghost_width(); }

    /// @brief Ghost layer width needed for a stencil width and a Courant number.
    ///
    /// Two independent demands, and the layer has to meet both:
    /// - **Tracing.** The foot point must stay inside the ghosted region, at most \ref max_courant = 0.9 x the
    ///   width away.
    /// - **Reconstruction.** Across an internal seam (same diamond) the stencil may read into the ghost ring
    ///   (\ref terra::fe::wedge::sl::widen_across_internal_seams). A centred window of `w` nodes around a cell at
    ///   the edge of the owned block reaches `w/2 - 1` nodes past it: 2 for quintic, 1 for cubic, 0 for Q1.
    ///   Laterally across a diamond seam and radially the stencil never reads ghosts.
    ///
    /// At least one layer is always kept: the point location seeds its walk from the ghosted geometry.
    [[nodiscard]] static int required_ghost_width( const int interpolation_width, const double max_courant )
    {
        const int for_stencil = interpolation_width / 2 - 1;
        const int for_tracing = static_cast< int >( std::ceil( max_courant / 0.9 - 1e-12 ) );
        return std::max( { 1, for_stencil, for_tracing } );
    }

    /// @brief Substeps giving a trajectory error comparable to the interpolation error.
    ///
    /// Purely an accuracy control -- see \ref max_courant for what actually limits the timestep. One substep is
    /// enough for a Courant number below one with a fourth-order scheme; the count is raised only so that the
    /// per-substep rotation angle stays small when the flow turns sharply within a timestep.
    [[nodiscard]] static int substeps_for_accuracy( const ScalarType courant )
    {
        const int n = static_cast< int >( Kokkos::ceil( courant ) );
        return n < 1 ? 1 : n;
    }

    /// @brief Advances `T` from t^n to t^{n+1} along the characteristics of the given velocity fields.
    ///
    /// @param T             in/out, the transported field
    /// @param u             velocity at t^{n+1}
    /// @param u_old         velocity at t^n
    /// @param dt            the full timestep
    /// @param substeps      number of substeps; see \ref substeps_for_accuracy
    /// @param global_limiter clip the interpolated value to the global range of T^n
    void step(
        linalg::VectorW1Scalar< ScalarType >&       T,
        const linalg::VectorW1Vec< ScalarType, 3 >& u,
        const linalg::VectorW1Vec< ScalarType, 3 >& u_old,
        const ScalarType                            dt,
        const int                                   substeps,
        const bool                                  global_limiter = true )
    {
        util::Timer timer( "mmoc_transport" );

        exchange_.fill( T.grid_data(), T_g_ );
        exchange_.fill( u.grid_data(), u_g_ );
        exchange_.fill( u_old.grid_data(), u_old_g_ );

        ScalarType t_min = 0, t_max = 0;
        global_range( T, global_limiter, t_min, t_max );

        Kokkos::deep_copy( num_escape_locations_, 0 );

        long long escapes = 0;
        trace( T, dt, substeps, t_min, t_max, escapes );

        Kokkos::deep_copy( T.grid_data(), T_new_ );

        // Duplicated interface nodes are computed independently by each subdomain that shares them, and the
        // results do *not* agree: the side for which the foot point lies beyond its own block reconstructs with
        // a stencil clamped against the seam, while the side that owns the point uses a centred one. Picking
        // the larger, as this did with a MAX reduction, is biased upward at every seam on every step -- worth
        // 34% of the L2 error on the level-5 cone, measured by swapping it for MIN. Average instead: an
        // additive exchange sums the contributions at a shared node, and dividing by how many subdomains share
        // it recovers the mean. `multiplicity_` is that count, assembled once the same way.
        communication::shell::send_recv( *domain_, T.grid_data(), communication::CommunicationReduction::SUM );
        {
            const auto t_v = T.grid_data();
            const auto m_v = multiplicity_;
            Kokkos::parallel_for(
                "mmoc_interface_average",
                grid::shell::local_domain_md_range_policy_nodes( *domain_ ),
                KOKKOS_LAMBDA( const int sd, const int x, const int y, const int r ) {
                    const ScalarType m = m_v( sd, x, y, r );
                    if ( m > ScalarType( 1 ) )
                        t_v( sd, x, y, r ) /= m;
                } );
            Kokkos::fence();
        }

        MPI_Allreduce( MPI_IN_PLACE, &escapes, 1, MPI_LONG_LONG, MPI_SUM, domain_->comm() );
        last_escapes_ = escapes;
    }

    /// @brief Range the global limiter clips to: the global range of `T`, or the whole real line if it is off.
    void global_range( const linalg::VectorW1Scalar< ScalarType >& T,
                       const bool                                  global_limiter,
                       ScalarType&                                 t_min,
                       ScalarType&                                 t_max ) const
    {
        t_min = std::numeric_limits< ScalarType >::max();
        t_max = std::numeric_limits< ScalarType >::lowest();

        if ( global_limiter )
        {
            const auto T_data = T.grid_data();
            Kokkos::parallel_reduce(
                "mmoc_global_range",
                grid::shell::local_domain_md_range_policy_nodes( *domain_ ),
                KOKKOS_LAMBDA( const int sd, const int x, const int y, const int r, ScalarType& lo,
                               ScalarType& hi ) {
                    lo = Kokkos::min( lo, T_data( sd, x, y, r ) );
                    hi = Kokkos::max( hi, T_data( sd, x, y, r ) );
                },
                Kokkos::Min< ScalarType >( t_min ),
                Kokkos::Max< ScalarType >( t_max ) );
            Kokkos::fence();

            const MPI_Datatype mpi_scalar = terra::mpi::mpi_datatype< ScalarType >();
            MPI_Allreduce( MPI_IN_PLACE, &t_min, 1, mpi_scalar, MPI_MIN, domain_->comm() );
            MPI_Allreduce( MPI_IN_PLACE, &t_max, 1, mpi_scalar, MPI_MAX, domain_->comm() );
        }
        else
        {
            t_min = std::numeric_limits< ScalarType >::lowest();
            t_max = std::numeric_limits< ScalarType >::max();
        }
    }

    /// @brief Largest substep count \ref step_adjoint supports (the trajectory is stored per thread).
    static constexpr int max_adjoint_substeps = 4;

    /// @brief Transposed linearisation of \ref step (discrete adjoint).
    ///
    /// Writing one forward step as \f$ T^* = A(\mathbf{u}, \mathbf{u}_{old}) \, T^n \f$ and given a vector
    /// \f$ v \f$ (the adjoint of \f$ T^* \f$, consistent on duplicated nodes), this computes
    /// \f[
    ///   \bar T = \Big( \frac{\partial T^*}{\partial T^n} \Big)^T v, \qquad
    ///   \bar{\mathbf{u}} = \Big( \frac{\partial T^*}{\partial \mathbf{u}} \Big)^T v, \qquad
    ///   \bar{\mathbf{u}}_{old} = \Big( \frac{\partial T^*}{\partial \mathbf{u}_{old}} \Big)^T v,
    /// \f]
    /// all assembled (every copy of a duplicated node holds the full sum). `T`, `u`, `u_old`, `dt`, `substeps` and
    /// `global_limiter` must be those of the forward call: the trajectories are recomputed, not stored.
    ///
    /// Every factor of the forward step is transposed exactly: the interface averaging, the per-node foot-point
    /// evaluation (tensor stencil, Q1 fallback, the cell-range limiter), the ghost exchange, and for the velocities the
    /// Runge-Kutta trace through the Q1-interpolated velocity and the dependence of the reconstruction on the
    /// foot point. The step is piecewise smooth -- located cells, stencil windows and active clips switch
    /// discretely -- and this is the derivative of the piece the forward step was on. Two simplifications:
    ///   - the global limiter bounds are held fixed (they sit on Dirichlet nodes, whose values do not vary);
    ///   - for an escaped node only the derivative with respect to \f$ T^n \f$ is kept (see \ref last_escapes).
    ///
    /// @param u_bar      if non-null, overwritten with \f$ \bar{\mathbf{u}} \f$
    /// @param u_old_bar  if non-null, overwritten with \f$ \bar{\mathbf{u}}_{old} \f$; may be the same object as
    ///                   `u_bar`, which then receives the sum (the derivative for `u == u_old`)
    void step_adjoint(
        const linalg::VectorW1Scalar< ScalarType >&   T,
        const linalg::VectorW1Vec< ScalarType, 3 >&   u,
        const linalg::VectorW1Vec< ScalarType, 3 >&   u_old,
        const ScalarType                              dt,
        const int                                     substeps,
        const linalg::VectorW1Scalar< ScalarType >&   v,
        linalg::VectorW1Scalar< ScalarType >&         T_bar,
        linalg::VectorW1Vec< ScalarType, 3 >*         u_bar,
        linalg::VectorW1Vec< ScalarType, 3 >*         u_old_bar,
        const bool                                    global_limiter = true )
    {
        util::Timer timer( "mmoc_transport_adjoint" );

        if ( substeps < 1 || substeps > max_adjoint_substeps )
            throw std::runtime_error( "MMOCTransport::step_adjoint: substeps must be in [1, " +
                                      std::to_string( max_adjoint_substeps ) + "]" );

        // The adjoint mirrors the forward trace branch by branch: every cell-range limiter (None, Clip,
        // Q1Fallback) is linearised along the branch the forward evaluation took. A high-order velocity
        // reconstruction would need its own weights in the reverse Runge-Kutta sweep, so velocities stay Q1.
        if ( vel_interp_width_ != 2 )
            throw std::runtime_error( "MMOCTransport::step_adjoint: only Q1 velocity interpolation "
                                      "(velocity_interpolation_width = 2) is supported" );

        exchange_.fill( T.grid_data(), T_g_ );
        exchange_.fill( u.grid_data(), u_g_ );
        exchange_.fill( u_old.grid_data(), u_old_g_ );

        ScalarType t_min = 0, t_max = 0;
        global_range( T, global_limiter, t_min, t_max );

        const bool want_u = ( u_bar != nullptr ) || ( u_old_bar != nullptr );
        if ( T_bar_g_.extent( 0 ) == 0 )
            T_bar_g_ = exchange_.allocate_scalar< ScalarType >( "mmoc_T_bar_ghosted" );
        if ( want_u && u_bar_g_.comp_[0].extent( 0 ) == 0 )
        {
            u_bar_g_     = exchange_.allocate_vec< ScalarType, 3 >( "mmoc_u_bar_ghosted" );
            u_old_bar_g_ = exchange_.allocate_vec< ScalarType, 3 >( "mmoc_u_old_bar_ghosted" );
        }
        Kokkos::deep_copy( T_bar_g_, ScalarType( 0 ) );
        if ( want_u )
            for ( int d = 0; d < 3; ++d )
            {
                Kokkos::deep_copy( u_bar_g_.comp_[d], ScalarType( 0 ) );
                Kokkos::deep_copy( u_old_bar_g_.comp_[d], ScalarType( 0 ) );
            }

        // Aliased outputs: route both contributions into one accumulator.
        const bool aliased = ( u_bar != nullptr ) && ( u_bar == u_old_bar );

        long long escapes = 0;
        trace_adjoint( v, dt, substeps, t_min, t_max, want_u, u_bar_g_, aliased ? u_bar_g_ : u_old_bar_g_, escapes );

        exchange_.fill_adjoint( T_bar_g_, T_bar.grid_data() );
        communication::shell::send_recv( *domain_, T_bar.grid_data(), communication::CommunicationReduction::SUM );

        auto finish_vec = [&]( const grid::Grid4DDataVec< ScalarType, 3 >& acc, linalg::VectorW1Vec< ScalarType, 3 >& out ) {
            exchange_.fill_adjoint( acc, out.grid_data() );
            communication::shell::SubdomainNeighborhoodSendRecvBuffer< ScalarType, 3 > sb( *domain_ ), rb( *domain_ );
            communication::shell::pack_send_and_recv_local_subdomain_boundaries( *domain_, out.grid_data(), sb, rb );
            communication::shell::unpack_and_reduce_local_subdomain_boundaries( *domain_, out.grid_data(), rb );
            Kokkos::fence();
        };
        if ( u_bar != nullptr )
            finish_vec( u_bar_g_, *u_bar );
        if ( u_old_bar != nullptr && !aliased )
            finish_vec( u_old_bar_g_, *u_old_bar );

        MPI_Allreduce( MPI_IN_PLACE, &escapes, 1, MPI_LONG_LONG, MPI_SUM, domain_->comm() );
        last_adjoint_escapes_ = escapes;
    }

    /// @brief Escaped nodes met by the last \ref step_adjoint (their foot-point derivative is dropped).
    [[nodiscard]] long long last_adjoint_escapes() const { return last_adjoint_escapes_; }

    /// @brief Number of subdomains sharing each node: 1 in the interior, more on a seam.
    ///
    /// Assembled by summing a field of ones through the same additive exchange the transport uses, so the count
    /// is exactly the number of contributions a shared node receives there.
    static grid::Grid4DDataScalar< ScalarType > build_multiplicity(
        const grid::shell::DistributedDomain&                    domain,
        const grid::Grid4DDataScalar< grid::NodeOwnershipFlag >& ownership_mask )
    {
        linalg::VectorW1Scalar< ScalarType > ones( "sl_multiplicity", domain, ownership_mask );
        linalg::assign( ones, ScalarType( 1 ) );
        communication::shell::send_recv( domain, ones.grid_data(), communication::CommunicationReduction::SUM );

        grid::Grid4DDataScalar< ScalarType > m(
            "sl_multiplicity_data",
            ones.grid_data().extent( 0 ),
            ones.grid_data().extent( 1 ),
            ones.grid_data().extent( 2 ),
            ones.grid_data().extent( 3 ) );
        Kokkos::deep_copy( m, ones.grid_data() );
        return m;
    }

    /// @brief Builds the same-diamond, same-device lateral links; see sl::canonicalise_lateral_cell.
    static sl::LateralSubdomainLinks
        build_lateral_links( const grid::shell::DistributedDomain& domain, const int ghost_width )
    {
        const auto& subdomains = domain.subdomains();

        sl::LateralSubdomainLinks links;
        links.owned_nodes  = domain.domain_info().subdomain_num_nodes_per_side_laterally();
        links.ghost        = ghost_width;
        links.link         = Kokkos::View< int* [4] >( "sl_lateral_links", subdomains.size() );
        links.same_diamond = Kokkos::View< int* [4] >( "sl_same_diamond", subdomains.size() );

        auto host    = Kokkos::create_mirror_view( links.link );
        auto host_sd = Kokkos::create_mirror_view( links.same_diamond );
        for ( size_t i = 0; i < subdomains.size(); ++i )
            for ( int f = 0; f < 4; ++f )
            {
                host( i, f )    = -1;
                host_sd( i, f ) = 0;
            }

        const int per_side = domain.domain_info().num_subdomains_per_diamond_side();

        // A neighbour qualifies only if it is in this map -- which is exactly the set resident on this rank --
        // and in the same diamond, so that the index axes are aligned and the remap is a pure translation.
        for ( const auto& [info, data] : subdomains )
        {
            const int me = static_cast< int >( std::get< 0 >( data ) );

            const int dx[4] = { -1, 1, 0, 0 };
            const int dy[4] = { 0, 0, -1, 1 };
            for ( int f = 0; f < 4; ++f )
            {
                const grid::shell::SubdomainInfo probe(
                    info.diamond_id(), info.subdomain_x() + dx[f], info.subdomain_y() + dy[f], info.subdomain_r() );
                // Whether a same-diamond neighbour *exists* is a property of the decomposition, not of who
                // owns it: the ghost exchange fills the ring across ranks just the same.
                const bool in_diamond = probe.subdomain_x() >= 0 && probe.subdomain_x() < per_side &&
                                        probe.subdomain_y() >= 0 && probe.subdomain_y() < per_side;
                host_sd( me, f ) = in_diamond ? 1 : 0;

                const auto it = subdomains.find( probe );
                if ( in_diamond && it != subdomains.end() )
                    host( me, f ) = static_cast< int >( std::get< 0 >( it->second ) );
            }
        }
        Kokkos::deep_copy( links.link, host );
        Kokkos::deep_copy( links.same_diamond, host_sd );
        return links;
    }

    /// @brief Indices of up to 16 nodes that escaped in the last \ref step, as (subdomain, x, y, r).
    ///
    /// Diagnostic only; the count in \ref last_escapes is authoritative.
    [[nodiscard]] std::vector< std::array< int, 4 > > last_escape_locations() const
    {
        auto host = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, escape_locations_ );
        auto n    = Kokkos::create_mirror_view_and_copy( Kokkos::HostSpace{}, num_escape_locations_ );

        std::vector< std::array< int, 4 > > result;
        for ( int i = 0; i < Kokkos::min( n(), max_escape_locations ); ++i )
            result.push_back( { host( i, 0 ), host( i, 1 ), host( i, 2 ), host( i, 3 ) } );
        return result;
    }

    /// @brief Number of nodes whose departure point could not be located in the last \ref step.
    ///
    /// Those nodes are interpolated at the point of the last located wedge closest to the departure point (a
    /// bounded, first-order error). A non-zero count means the Courant number exceeded the ghost layer width, or
    /// that the departure point fell into one of the degenerate corner regions at the twelve pentagonal points
    /// of the icosahedral grid.
    [[nodiscard]] long long last_escapes() const { return last_escapes_; }

    /// @brief Containment tolerance of the lateral point location, relative to |X| (mesh dependent).
    [[nodiscard]] ScalarType locate_tolerance() const { return locate_eps_; }

    /// @internal Traces the characteristics and writes the result into `T_new_`.
    ///
    /// Public only because CUDA does not permit an extended `__host__ __device__` lambda inside a private or
    /// protected member function. Not part of the interface -- use \ref step.
    void trace(
        const linalg::VectorW1Scalar< ScalarType >& T,
        const ScalarType                            dt,
        const int                                   substeps,
        const ScalarType                            t_min,
        const ScalarType                            t_max,
        long long&                                  escapes )
    {
        const sl::IndexBounds bounds{
            exchange_.num_nodes_lateral_ghosted(),
            exchange_.num_nodes_lateral_ghosted(),
            exchange_.num_nodes_radial_ghosted() };

        const int gw = exchange_.ghost_width();

        const sl::RadialSliceCoords< decltype( coords_g_ ) > lateral{ coords_g_, gw };

        const auto coords_g = coords_g_;
        const auto radii_g  = radii_g_;
        const auto T_g      = T_g_;
        const auto u_g      = u_g_;
        const auto u_old_g  = u_old_g_;
        const auto T_new    = T_new_;
        const auto tableau  = tableau_;

        const int  n_lat_g     = exchange_.num_nodes_lateral_ghosted();
        const int  n_rad_g     = exchange_.num_nodes_radial_ghosted();
        const int  n_lat_owned = exchange_.num_nodes_lateral();
        const int  n_rad_owned = exchange_.num_nodes_radial();
        const auto r_min       = r_min_;
        const auto r_max       = r_max_;

        const int        interp_width     = interp_width_;
        const int        vel_interp_width = vel_interp_width_;
        const auto       limiter          = limiter_;
        const ScalarType h                = dt / static_cast< ScalarType >( substeps );
        const ScalarType inv_M            = ScalarType( 1 ) / static_cast< ScalarType >( substeps );
        const int        max_walk         = 4 * gw + 4;
        const ScalarType eps              = locate_eps_;

        const auto T_old          = T.grid_data();
        const auto lateral_valid  = lateral_valid_;
        const auto escape_loc     = escape_locations_;
        const auto links          = links_;
        const auto escape_loc_num = num_escape_locations_;

        Kokkos::parallel_reduce(
            "mmoc_trace_characteristics",
            grid::shell::local_domain_md_range_policy_nodes( *domain_ ),
            KOKKOS_LAMBDA( const int sd, const int x, const int y, const int r, long long& esc ) {
                const int gx = sl::to_ghosted_index( x, gw );
                const int gy = sl::to_ghosted_index( y, gw );
                const int gr = sl::to_ghosted_index( r, gw );

                Vec3 p;
                for ( int d = 0; d < 3; ++d )
                    p( d ) = coords_g( sd, gx, gy, gr, d );

                Vec3 X = p * radii_g( sd, gr );

                // Stencil the high-order interpolation may read from. Laterally it is the owned block only: a
                // lateral ghost row holds a neighbour's real values, but it belongs to another diamond, and
                // the index-space parametrisation kinks at that seam -- a stencil straddling it is
                // inconsistent, not just less accurate. Radially the ghost layers outside the CMB and the
                // surface exist only so that the radii array stays monotone; they hold extrapolated radii and
                // no field data at all, so trim them off too. In both directions the window then slides
                // inwards near the edge (one-sided but never extrapolating), and a foot point that lands
                // outside the range altogether falls back to the Q1 evaluation.
                sl::StencilBounds stencil{ { gw, n_lat_g - 1 - gw }, { gw, n_lat_g - 1 - gw }, { 0, n_rad_g - 1 } };
                {
                    const ScalarType r_tol = ScalarType( 1e-12 ) * r_max;
                    while ( stencil.r.lo < stencil.r.hi && radii_g( sd, stencil.r.lo ) < r_min - r_tol )
                        ++stencil.r.lo;
                    while ( stencil.r.hi > stencil.r.lo && radii_g( sd, stencil.r.hi ) > r_max + r_tol )
                        --stencil.r.hi;
                }

                // Seed with a cell all of whose nodes are owned: it always contains this node as a vertex,
                // and it can never be one of the degenerate ghost-corner wedges.
                sl::WedgeCell cell{
                    sl::to_ghosted_index( Kokkos::min( x, n_lat_owned - 2 ), gw ),
                    sl::to_ghosted_index( Kokkos::min( y, n_lat_owned - 2 ), gw ),
                    sl::to_ghosted_index( Kokkos::min( r, n_rad_owned - 2 ), gw ),
                    0 };

                bool escaped = false;

                for ( int m = 0; m < substeps && !escaped; ++m )
                {
                    Vec3       kv[ButcherTableau< ScalarType >::max_stages];
                    const Vec3 X_start = X;

                    for ( int s = 0; s < tableau.stages; ++s )
                    {
                        Vec3 Y = X_start;
                        for ( int l = 0; l < s; ++l )
                            Y = Y + kv[l] * ( h * tableau.A[s][l] );

                        const auto res = sl::locate_point(
                            Y,
                            sd,
                            cell,
                            lateral,
                            radii_g,
                            bounds,
                            max_walk,
                            eps,
                            /*clamp_radially=*/true,
                            r_min,
                            r_max,
                            lateral_valid );

                        if ( !res.found )
                        {
                            escaped = true;
                            break;
                        }
                        cell = res.cell;

                        // Q1 for the velocity by default. An error here displaces the foot point and enters T
                        // just as directly as an error in T itself, but in the rotation test the high-order
                        // reconstruction is indistinguishable while Q1 is an order of magnitude cheaper.
                        const auto u_new_s = sl::evaluate_high_order_vec< ScalarType, 3 >(
                            u_g,
                            sd,
                            res.cell,
                            res.xi,
                            res.eta,
                            res.zeta,
                            radii_g,
                            stencil,
                            lateral_valid,
                            /*monotone=*/false,
                            vel_interp_width );
                        const auto u_old_s = sl::evaluate_high_order_vec< ScalarType, 3 >(
                            u_old_g,
                            sd,
                            res.cell,
                            res.xi,
                            res.eta,
                            res.zeta,
                            radii_g,
                            stencil,
                            lateral_valid,
                            /*monotone=*/false,
                            vel_interp_width );

                        // Global pseudo-time of this stage, in [0, 1] across the whole timestep.
                        const ScalarType tau = ( static_cast< ScalarType >( m ) + tableau.c[s] ) * inv_M;

                        for ( int d = 0; d < 3; ++d )
                            kv[s]( d ) = -( ( ScalarType( 1 ) - tau ) * u_new_s( d ) + tau * u_old_s( d ) );
                    }

                    if ( escaped )
                        break;

                    Vec3 X_next = X_start;
                    for ( int s = 0; s < tableau.stages; ++s )
                        X_next = X_next + kv[s] * ( h * tableau.b[s] );
                    X = X_next;
                }

                if ( !escaped )
                {
                    const auto res = sl::locate_point(
                        X,
                        sd,
                        cell,
                        lateral,
                        radii_g,
                        bounds,
                        max_walk,
                        eps,
                        /*clamp_radially=*/true,
                        r_min,
                        r_max,
                        lateral_valid );

                    if ( res.found )
                    {
                        // Sample the transported field at the departure point's *true* radius, not at the
                        // wedge's parametric one; see sl::radial_coords_from_radius for why the difference
                        // marches a radially stratified field inwards.
                        // If the walk finished in the ghost ring, hand the cell to the subdomain that owns it,
                        // so the reconstruction is centred rather than clamped against the seam.
                        int           ev_sd   = sd;
                        sl::WedgeCell ev_cell = res.cell;
                        ScalarType    ev_zeta = res.zeta;
                        // Twice, so that a ghost corner reaches the diagonal neighbour: x first, then y.
                        sl::canonicalise_lateral_cell< ScalarType >( ev_sd, ev_cell, links, bounds );
                        sl::canonicalise_lateral_cell< ScalarType >( ev_sd, ev_cell, links, bounds );
                        const auto ev_stencil = sl::widen_across_internal_seams( stencil, ev_sd, links );
                        sl::radial_coords_from_radius(
                            ev_sd, X.norm(), radii_g, n_rad_g - 1, r_min, r_max, ev_cell.r, ev_zeta );

                        const ScalarType value = sl::evaluate_high_order_scalar(
                            T_g,
                            ev_sd,
                            ev_cell,
                            res.xi,
                            res.eta,
                            ev_zeta,
                            radii_g,
                            ev_stencil,
                            lateral_valid,
                            limiter,
                            /*limit_slopes=*/false,
                            interp_width );
                        T_new( sd, x, y, r ) = Kokkos::clamp( value, t_min, t_max );
                        return;
                    }
                }

                // The departure point left the ghosted region, or the walk ran into one of the degenerate
                // corner wedges. `cell` still holds the last wedge that was accepted, so interpolate at the
                // point of that wedge closest to the departure point: a bounded, first-order error, rather
                // than leaving the node un-advected for a whole timestep.
                {
                    ScalarType xi = 0, eta = 0, zeta = 0;
                    sl::clamp_to_wedge( X, sd, cell, lateral, radii_g, xi, eta, zeta );

                    sl::WedgeCell ev_cell = cell;
                    sl::radial_coords_from_radius( sd, X.norm(), radii_g, n_rad_g - 1, r_min, r_max, ev_cell.r, zeta );

                    const ScalarType value = sl::evaluate_high_order_scalar(
                        T_g,
                        sd,
                        ev_cell,
                        xi,
                        eta,
                        zeta,
                        radii_g,
                        stencil,
                        lateral_valid,
                        limiter,
                        /*limit_slopes=*/false,
                        interp_width );
                    T_new( sd, x, y, r ) = Kokkos::clamp( value, t_min, t_max );
                }
                esc += 1;

                const int slot = Kokkos::atomic_fetch_add( &escape_loc_num(), 1 );
                if ( slot < max_escape_locations )
                {
                    escape_loc( slot, 0 ) = sd;
                    escape_loc( slot, 1 ) = x;
                    escape_loc( slot, 2 ) = y;
                    escape_loc( slot, 3 ) = r;
                }
            },
            escapes );
        Kokkos::fence();
    }

    /// @internal Adjoint of \ref trace: accumulates into the ghosted `T_bar_g_` (and the two velocity
    /// accumulators if `want_u`). `T_g_`, `u_g_`, `u_old_g_` must hold the forward inputs. Public for the same
    /// reason as \ref trace -- use \ref step_adjoint.
    ///
    /// Per node it re-traces the characteristic exactly as \ref trace does, storing every Runge-Kutta stage, then
    ///   1. transposes the foot-point evaluation: T_bar += v W (W the weights of sl::linearise_cubic_scalar), and
    ///   2. back-propagates d value / d X through the stages (reverse-mode Runge-Kutta): each stage
    ///      k_s = -[(1 - tau) u(Y_s) + tau u_old(Y_s)] with Y_s = X_start + h sum_l A_sl k_l contributes
    ///      u_bar_j += -(1 - tau) phi_j(Y_s) k_bar_s and Y_bar_s = (d k_s / d Y_s)^T k_bar_s.
    /// The reference coordinates of a point in a wedge follow from the cone coordinates mu = A^{-1} X:
    /// xi = mu_1 / S, eta = mu_2 / S, S = sum_i mu_i, and zeta is affine in S (stages, parametric radius) or in
    /// |X| (foot point, true radius); a radially clamped coordinate has zero derivative.
    void trace_adjoint(
        const linalg::VectorW1Scalar< ScalarType >& v,
        const ScalarType                            dt,
        const int                                   substeps,
        const ScalarType                            t_min,
        const ScalarType                            t_max,
        const bool                                  want_u,
        const grid::Grid4DDataVec< ScalarType, 3 >& u_bar_g,
        const grid::Grid4DDataVec< ScalarType, 3 >& u_old_bar_g,
        long long&                                  escapes )
    {
        const sl::IndexBounds bounds{ exchange_.num_nodes_lateral_ghosted(),
                                      exchange_.num_nodes_lateral_ghosted(),
                                      exchange_.num_nodes_radial_ghosted() };

        const int gw = exchange_.ghost_width();

        const sl::RadialSliceCoords< decltype( coords_g_ ) > lateral{ coords_g_, gw };

        const auto coords_g = coords_g_;
        const auto radii_g  = radii_g_;
        const auto T_g      = T_g_;
        const auto u_g      = u_g_;
        const auto u_old_g  = u_old_g_;
        const auto T_bar_g  = T_bar_g_;
        const auto ub_g     = u_bar_g;
        const auto ubo_g    = u_old_bar_g;
        const auto tableau  = tableau_;
        const auto v_data   = v.grid_data();
        const auto mult     = multiplicity_;

        const int  n_lat_g     = exchange_.num_nodes_lateral_ghosted();
        const int  n_rad_g     = exchange_.num_nodes_radial_ghosted();
        const int  n_lat_owned = exchange_.num_nodes_lateral();
        const int  n_rad_owned = exchange_.num_nodes_radial();
        const auto r_min       = r_min_;
        const auto r_max       = r_max_;

        const int        interp_width = interp_width_;
        const auto       limiter      = limiter_;
        const ScalarType h            = dt / static_cast< ScalarType >( substeps );
        const ScalarType inv_M        = ScalarType( 1 ) / static_cast< ScalarType >( substeps );
        const int        max_walk     = 4 * gw + 4;
        const ScalarType eps          = locate_eps_;

        const auto lateral_valid = lateral_valid_;
        const auto links         = links_;

        constexpr int MS = ButcherTableau< ScalarType >::max_stages;
        constexpr int MM = max_adjoint_substeps;

        Kokkos::parallel_reduce(
            "mmoc_trace_characteristics_adjoint",
            grid::shell::local_domain_md_range_policy_nodes( *domain_ ),
            KOKKOS_LAMBDA( const int sd, const int x, const int y, const int r, long long& esc ) {
                // Transpose of the interface average: each copy of a shared node received 1/m of the adjoint.
                const ScalarType vbar = v_data( sd, x, y, r ) / mult( sd, x, y, r );

                const int gx = sl::to_ghosted_index( x, gw );
                const int gy = sl::to_ghosted_index( y, gw );
                const int gr = sl::to_ghosted_index( r, gw );

                Vec3 p;
                for ( int d = 0; d < 3; ++d )
                    p( d ) = coords_g( sd, gx, gy, gr, d );

                Vec3 X = p * radii_g( sd, gr );

                // --- forward re-trace, identical to trace() -------------------------------------------------
                sl::StencilBounds stencil{ { gw, n_lat_g - 1 - gw },
                                           { gw, n_lat_g - 1 - gw },
                                           { 0, n_rad_g - 1 } };
                {
                    const ScalarType r_tol = ScalarType( 1e-12 ) * r_max;
                    while ( stencil.r.lo < stencil.r.hi && radii_g( sd, stencil.r.lo ) < r_min - r_tol )
                        ++stencil.r.lo;
                    while ( stencil.r.hi > stencil.r.lo && radii_g( sd, stencil.r.hi ) > r_max + r_tol )
                        --stencil.r.hi;
                }

                sl::WedgeCell cell{ sl::to_ghosted_index( Kokkos::min( x, n_lat_owned - 2 ), gw ),
                                    sl::to_ghosted_index( Kokkos::min( y, n_lat_owned - 2 ), gw ),
                                    sl::to_ghosted_index( Kokkos::min( r, n_rad_owned - 2 ), gw ),
                                    0 };

                Vec3          st_Y[MM][MS];
                sl::WedgeCell st_cell[MM][MS];
                ScalarType    st_xi[MM][MS], st_eta[MM][MS], st_zeta[MM][MS], st_tau[MM][MS];
                bool          st_clamped[MM][MS];

                bool escaped = false;

                for ( int m = 0; m < substeps && !escaped; ++m )
                {
                    Vec3       kv[MS];
                    const Vec3 X_start = X;

                    for ( int s = 0; s < tableau.stages; ++s )
                    {
                        Vec3 Y = X_start;
                        for ( int l = 0; l < s; ++l )
                            Y = Y + kv[l] * ( h * tableau.A[s][l] );

                        const auto res = sl::locate_point(
                            Y, sd, cell, lateral, radii_g, bounds, max_walk, eps,
                            /*clamp_radially=*/true, r_min, r_max, lateral_valid );

                        if ( !res.found )
                        {
                            escaped = true;
                            break;
                        }
                        cell = res.cell;

                        const auto u_new_s =
                            sl::evaluate_q1_vec< ScalarType, 3 >( u_g, sd, res.cell, res.xi, res.eta, res.zeta );
                        const auto u_old_s = sl::evaluate_q1_vec< ScalarType, 3 >(
                            u_old_g, sd, res.cell, res.xi, res.eta, res.zeta );

                        const ScalarType tau = ( static_cast< ScalarType >( m ) + tableau.c[s] ) * inv_M;

                        for ( int d = 0; d < 3; ++d )
                            kv[s]( d ) = -( ( ScalarType( 1 ) - tau ) * u_new_s( d ) + tau * u_old_s( d ) );

                        st_Y[m][s]       = Y;
                        st_cell[m][s]    = res.cell;
                        st_xi[m][s]      = res.xi;
                        st_eta[m][s]     = res.eta;
                        st_zeta[m][s]    = res.zeta;
                        st_tau[m][s]     = tau;
                        st_clamped[m][s] = res.clamped_radially;
                    }

                    if ( escaped )
                        break;

                    Vec3 X_next = X_start;
                    for ( int s = 0; s < tableau.stages; ++s )
                        X_next = X_next + kv[s] * ( h * tableau.b[s] );
                    X = X_next;
                }

                // T_bar += vbar W, and the derivatives of the value with respect to (xi, eta, zeta).
                auto scatter_T = [&]( const sl::ScalarLinearisation< ScalarType >& lin, ScalarType& g_xi,
                                      ScalarType& g_eta, ScalarType& g_zeta ) {
                    const int esd = lin.subdomain;
                    lin.for_each( [&]( const int i, const int j, const int k, const ScalarType w,
                                       const ScalarType d_xi, const ScalarType d_eta, const ScalarType d_zeta ) {
                        Kokkos::atomic_add( &T_bar_g( esd, i, j, k ), vbar * w );
                        const ScalarType f = T_g( esd, i, j, k );
                        g_xi += d_xi * f;
                        g_eta += d_eta * f;
                        g_zeta += d_zeta * f;
                    } );
                };

                // Columns of A^{-1} for the lateral triangle of `c`: mu(e_d), since mu is linear in X.
                auto inverse_cone_matrix = [&]( const sl::WedgeCell& c, ScalarType ( &Ainv )[3][3] ) {
                    for ( int d = 0; d < 3; ++d )
                    {
                        Vec3 e;
                        for ( int k = 0; k < 3; ++k )
                            e( k ) = ( k == d ) ? ScalarType( 1 ) : ScalarType( 0 );
                        Vec3 col;
                        sl::wedge_lateral_cone_coords( e, sd, c, lateral, col );
                        for ( int i = 0; i < 3; ++i )
                            Ainv[i][d] = col( i );
                    }
                };

                if ( !escaped )
                {
                    const auto res = sl::locate_point(
                        X, sd, cell, lateral, radii_g, bounds, max_walk, eps,
                        /*clamp_radially=*/true, r_min, r_max, lateral_valid );

                    if ( res.found )
                    {
                        int           ev_sd   = sd;
                        sl::WedgeCell ev_cell = res.cell;
                        ScalarType    ev_zeta = res.zeta;
                        sl::canonicalise_lateral_cell< ScalarType >( ev_sd, ev_cell, links, bounds );
                        sl::canonicalise_lateral_cell< ScalarType >( ev_sd, ev_cell, links, bounds );
                        const auto ev_stencil = sl::widen_across_internal_seams( stencil, ev_sd, links );
                        sl::radial_coords_from_radius( ev_sd, X.norm(), radii_g, n_rad_g - 1, r_min, r_max,
                                                       ev_cell.r, ev_zeta );

                        sl::ScalarLinearisation< ScalarType > lin;
                        sl::linearise_cubic_scalar( T_g, ev_sd, ev_cell, res.xi, res.eta, ev_zeta, radii_g, ev_stencil,
                                                    lateral_valid, limiter, interp_width, lin );

                        // Global limiter active: the value is a bound, held fixed.
                        if ( lin.value < t_min || lin.value > t_max )
                            return;

                        ScalarType g_xi = 0, g_eta = 0, g_zeta = 0;
                        scatter_T( lin, g_xi, g_eta, g_zeta );

                        if ( !want_u )
                            return;

                        // --- d value / d X at the foot point ---------------------------------------------------
                        Vec3 X_bar;
                        {
                            ScalarType Ainv[3][3];
                            inverse_cone_matrix( res.cell, Ainv );
                            ScalarType S = 0;
                            for ( int i = 0; i < 3; ++i )
                                for ( int d = 0; d < 3; ++d )
                                    S += Ainv[i][d] * X( d );

                            const ScalarType rX       = X.norm();
                            const bool       r_clamp  = rX < r_min || rX > r_max;
                            const ScalarType r1       = radii_g( ev_sd, ev_cell.r );
                            const ScalarType r2       = radii_g( ev_sd, ev_cell.r + 1 );
                            const ScalarType dzeta_dr = ScalarType( 2 ) / ( r2 - r1 );

                            for ( int d = 0; d < 3; ++d )
                            {
                                const ScalarType s_d   = Ainv[0][d] + Ainv[1][d] + Ainv[2][d];
                                const ScalarType dxi   = ( Ainv[1][d] - res.xi * s_d ) / S;
                                const ScalarType deta  = ( Ainv[2][d] - res.eta * s_d ) / S;
                                const ScalarType dzeta = r_clamp ? ScalarType( 0 ) : dzeta_dr * X( d ) / rX;
                                X_bar( d )             = vbar * ( g_xi * dxi + g_eta * deta + g_zeta * dzeta );
                            }
                        }

                        // --- reverse-mode Runge-Kutta through the stored stages -------------------------------------
                        for ( int m = substeps - 1; m >= 0; --m )
                        {
                            Vec3 k_bar[MS];
                            for ( int s = 0; s < tableau.stages; ++s )
                                k_bar[s] = X_bar * ( h * tableau.b[s] );
                            Vec3 X_start_bar = X_bar;

                            for ( int s = tableau.stages - 1; s >= 0; --s )
                            {
                                const sl::WedgeCell& c   = st_cell[m][s];
                                const ScalarType     xi  = st_xi[m][s];
                                const ScalarType     eta = st_eta[m][s];
                                const ScalarType     zt  = st_zeta[m][s];
                                const ScalarType     tau = st_tau[m][s];

                                ScalarType Ainv[3][3];
                                inverse_cone_matrix( c, Ainv );
                                ScalarType S = 0;
                                for ( int i = 0; i < 3; ++i )
                                    for ( int d = 0; d < 3; ++d )
                                        S += Ainv[i][d] * st_Y[m][s]( d );
                                const ScalarType r1 = radii_g( sd, c.r );
                                const ScalarType r2 = radii_g( sd, c.r + 1 );

                                ScalarType dxi_dY[3], deta_dY[3], dzeta_dY[3];
                                for ( int d = 0; d < 3; ++d )
                                {
                                    const ScalarType s_d = Ainv[0][d] + Ainv[1][d] + Ainv[2][d];
                                    dxi_dY[d]            = ( Ainv[1][d] - xi * s_d ) / S;
                                    deta_dY[d]           = ( Ainv[2][d] - eta * s_d ) / S;
                                    dzeta_dY[d] = st_clamped[m][s] ? ScalarType( 0 ) : ScalarType( 2 ) * s_d / ( r2 - r1 );
                                }

                                int nx[3], ny[3];
                                sl::wedge_lateral_node_indices( c, nx, ny );

                                Vec3 Y_bar;
                                for ( int d = 0; d < 3; ++d )
                                    Y_bar( d ) = 0;

                                for ( int j = 0; j < num_nodes_per_wedge; ++j )
                                {
                                    const ScalarType nl  = shape_lat( j, xi, eta );
                                    const ScalarType nrd = shape_rad( j, zt );
                                    const ScalarType phi = nl * nrd;
                                    const ScalarType dphi_dxi   = grad_shape_lat_xi< ScalarType >( j ) * nrd;
                                    const ScalarType dphi_deta  = grad_shape_lat_eta< ScalarType >( j ) * nrd;
                                    const ScalarType dphi_dzeta = nl * grad_shape_rad< ScalarType >( j );

                                    const int ix = nx[j % 3], iy = ny[j % 3], ir = c.r + j / 3;

                                    ScalarType u_dot_kbar = 0;
                                    for ( int d = 0; d < 3; ++d )
                                    {
                                        const ScalarType uc = ( ScalarType( 1 ) - tau ) * u_g( sd, ix, iy, ir, d ) +
                                                              tau * u_old_g( sd, ix, iy, ir, d );
                                        u_dot_kbar += uc * k_bar[s]( d );
                                        Kokkos::atomic_add( &ub_g( sd, ix, iy, ir, d ),
                                                            -( ScalarType( 1 ) - tau ) * phi * k_bar[s]( d ) );
                                        Kokkos::atomic_add( &ubo_g( sd, ix, iy, ir, d ), -tau * phi * k_bar[s]( d ) );
                                    }
                                    for ( int d = 0; d < 3; ++d )
                                        Y_bar( d ) -= u_dot_kbar * ( dphi_dxi * dxi_dY[d] + dphi_deta * deta_dY[d] +
                                                                     dphi_dzeta * dzeta_dY[d] );
                                }

                                for ( int l = 0; l < s; ++l )
                                    k_bar[l] = k_bar[l] + Y_bar * ( h * tableau.A[s][l] );
                                X_start_bar = X_start_bar + Y_bar;
                            }
                            X_bar = X_start_bar;
                        }
                        return;
                    }
                }

                // Escaped: the fallback evaluation of trace(); only its T-derivative is kept.
                {
                    ScalarType xi = 0, eta = 0, zeta = 0;
                    sl::clamp_to_wedge( X, sd, cell, lateral, radii_g, xi, eta, zeta );

                    sl::WedgeCell ev_cell = cell;
                    sl::radial_coords_from_radius( sd, X.norm(), radii_g, n_rad_g - 1, r_min, r_max,
                                                   ev_cell.r, zeta );

                    sl::ScalarLinearisation< ScalarType > lin;
                    sl::linearise_cubic_scalar( T_g, sd, ev_cell, xi, eta, zeta, radii_g, stencil, lateral_valid,
                                                limiter, interp_width, lin );
                    if ( !( lin.value < t_min || lin.value > t_max ) )
                    {
                        ScalarType g_xi = 0, g_eta = 0, g_zeta = 0;
                        scatter_T( lin, g_xi, g_eta, g_zeta );
                    }
                }
                esc += 1;
            },
            escapes );
        Kokkos::fence();
    }

  private:
    const grid::shell::DistributedDomain*             domain_ = nullptr;
    grid::Grid4DDataScalar< grid::NodeOwnershipFlag > ownership_mask_;
    sl::GhostExchange                                 exchange_;
    ButcherTableau< ScalarType >                      tableau_;

    grid::Grid4DDataVec< ScalarType, 3 > coords_g_;
    grid::Grid2DDataScalar< ScalarType > radii_g_;
    Kokkos::View< uint8_t*** >           lateral_valid_;
    ScalarType                           r_min_ = 0;
    ScalarType                           r_max_ = 0;
    /// Containment tolerance of the lateral point location, relative to |X|; see the constructor.
    ScalarType locate_eps_ = ScalarType( 1e-12 );

    grid::Grid4DDataScalar< ScalarType > T_g_;
    grid::Grid4DDataVec< ScalarType, 3 > u_g_;
    grid::Grid4DDataVec< ScalarType, 3 > u_old_g_;
    grid::Grid4DDataScalar< ScalarType > T_new_;

    // Ghosted accumulators of step_adjoint, allocated on first use.
    grid::Grid4DDataScalar< ScalarType > T_bar_g_;
    grid::Grid4DDataVec< ScalarType, 3 > u_bar_g_;
    grid::Grid4DDataVec< ScalarType, 3 > u_old_bar_g_;

    long long last_escapes_ = 0;
    long long last_adjoint_escapes_ = 0;

    /// Nodes per direction the foot-point reconstruction asks for; see sl::stencil_window for the ladder it
    /// steps down when a centred window of this width does not fit.
    int interp_width_ = sl::quintic_stencil_size;

    /// Nodes per direction of the velocity reconstruction along the trajectory (2 = Q1).
    int vel_interp_width_ = 2;

    /// Bounding of the foot-point value by its cell's node range.
    sl::CellRangeLimiter limiter_ = sl::CellRangeLimiter::Clip;

    /// Lateral links to same-diamond neighbours resident on this device; see sl::canonicalise_lateral_cell.
    sl::LateralSubdomainLinks links_;

    /// Subdomains sharing each node; see build_multiplicity.
    grid::Grid4DDataScalar< ScalarType > multiplicity_;

    static constexpr int     max_escape_locations = 16;
    Kokkos::View< int* [4] > escape_locations_{ "mmoc_escape_locations", max_escape_locations };
    Kokkos::View< int >      num_escape_locations_{ "mmoc_num_escape_locations" };
};

} // namespace terra::fe::wedge::operators::shell
