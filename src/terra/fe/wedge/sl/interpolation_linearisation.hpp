#pragma once

#include "fe/wedge/sl/point_location.hpp"

/// @file
///
/// Linearisation of \ref terra::fe::wedge::sl::evaluate_high_order_scalar, for the adjoint of the semi-Lagrangian
/// (MMOC) transport.
///
/// With `limit_slopes = false` (the only setting the transport uses) the evaluation is, for a fixed foot point,
/// linear in the nodal values except for the final clamp of the Clip limiter (`clip_to_cell` here):
/// \f[
///   v = \sum_{ijk} W_{ijk}(\xi, \eta, \zeta) \, f_{ijk}
/// \f]
/// with \f$ W \f$ either the tensor product of the one-dimensional Lagrange / unlimited Hermite weights, or the six
/// Q1 wedge shape functions where the evaluator falls back to Q1. \ref linearise_cubic_scalar mirrors every
/// decision of the evaluator (stencil window, Q1 fallback, clip) and records the weights \f$ W \f$ together with
/// their derivatives with respect to the reference coordinates \f$ (\xi, \eta, \zeta) \f$. Where the clip is
/// active the value is a single nodal value, so the weight is one on that node and the derivatives vanish.
///
/// The recorded value reproduces the evaluator to round-off (the sums are formed in a different order).

namespace terra::fe::wedge::sl
{

/// @brief Lagrange interpolation weights through `n` nodes and their derivatives with respect to `xq`.
///
/// Neville's recurrence of \ref lagrange_interpolate_1d, differentiated, applied to each unit vector.
template < typename T >
KOKKOS_INLINE_FUNCTION void lagrange_weights_1d( const T* xs, const int n, const T xq, T* w, T* dw )
{
    for ( int m = 0; m < n; ++m )
    {
        T p[max_stencil_size], dp[max_stencil_size];
        for ( int i = 0; i < n; ++i )
        {
            p[i]  = ( i == m ) ? T( 1 ) : T( 0 );
            dp[i] = T( 0 );
        }
        for ( int k = 1; k < n; ++k )
            for ( int i = 0; i < n - k; ++i )
            {
                const T den = xs[i] - xs[i + k];
                dp[i] = ( p[i] + ( xq - xs[i + k] ) * dp[i] - p[i + 1] + ( xs[i] - xq ) * dp[i + 1] ) / den;
                p[i]  = ( ( xq - xs[i + k] ) * p[i] + ( xs[i] - xq ) * p[i + 1] ) / den;
            }
        w[m]  = p[0];
        dw[m] = dp[0];
    }
}

/// @brief Value and `xq`-derivative of \ref pchip_interpolate_1d with `monotone = false`.
template < typename T >
KOKKOS_INLINE_FUNCTION void hermite_value_and_slope_1d( const T* xs, const T* fs, const int n, const T xq, T& value,
                                                        T& slope )
{
    if ( n <= 1 )
    {
        value = fs[0];
        slope = T( 0 );
        return;
    }

    T h[max_stencil_size - 1];
    T d[max_stencil_size - 1];
    for ( int k = 0; k < n - 1; ++k )
    {
        h[k] = xs[k + 1] - xs[k];
        d[k] = ( fs[k + 1] - fs[k] ) / h[k];
    }

    T m[max_stencil_size];
    if ( n == 2 )
    {
        m[0] = d[0];
        m[1] = d[0];
    }
    else
    {
        for ( int k = 1; k < n - 1; ++k )
            m[k] = ( d[k - 1] * h[k] + d[k] * h[k - 1] ) / ( h[k - 1] + h[k] );
        m[0]     = ( d[0] * ( T( 2 ) * h[0] + h[1] ) - d[1] * h[0] ) / ( h[0] + h[1] );
        m[n - 1] = ( d[n - 2] * ( T( 2 ) * h[n - 2] + h[n - 3] ) - d[n - 3] * h[n - 2] ) / ( h[n - 2] + h[n - 3] );
    }

    int k = 0;
    while ( k < n - 2 && xq > xs[k + 1] )
        ++k;

    const T hk = h[k];
    const T s  = ( xq - xs[k] ) / hk;
    const T s2 = s * s;
    const T s3 = s2 * s;

    value = ( T( 2 ) * s3 - T( 3 ) * s2 + T( 1 ) ) * fs[k] + ( s3 - T( 2 ) * s2 + s ) * hk * m[k] +
            ( -T( 2 ) * s3 + T( 3 ) * s2 ) * fs[k + 1] + ( s3 - s2 ) * hk * m[k + 1];
    // d/dxq = (1/hk) d/ds
    slope = ( ( T( 6 ) * s2 - T( 6 ) * s ) * fs[k] + ( T( 3 ) * s2 - T( 4 ) * s + T( 1 ) ) * hk * m[k] +
              ( -T( 6 ) * s2 + T( 6 ) * s ) * fs[k + 1] + ( T( 3 ) * s2 - T( 2 ) * s ) * hk * m[k + 1] ) /
            hk;
}

/// @brief Weights (and their `xq`-derivatives) of the one-dimensional sweep the evaluator applies to `n` nodes:
///        Lagrange above \ref cubic_stencil_size nodes, unlimited Hermite otherwise.
template < typename T >
KOKKOS_INLINE_FUNCTION void sweep_weights_1d( const T* xs, const int n, const T xq, T* w, T* dw )
{
    if ( n > cubic_stencil_size )
    {
        lagrange_weights_1d( xs, n, xq, w, dw );
        return;
    }
    T e[max_stencil_size];
    for ( int m = 0; m < n; ++m )
    {
        for ( int i = 0; i < n; ++i )
            e[i] = ( i == m ) ? T( 1 ) : T( 0 );
        hermite_value_and_slope_1d( xs, e, n, xq, w[m], dw[m] );
    }
}

/// @brief Recorded linearisation of one scalar evaluation; see \ref linearise_cubic_scalar.
template < typename T >
struct ScalarLinearisation
{
    enum Kind
    {
        Q1,      ///< Q1 wedge shape functions on `cell`
        Stencil, ///< tensor-product stencil anchored at (bx, by, br)
        Clipped  ///< cell-range clamp active: the value is the nodal value at (ci, cj, ck)
    };

    Kind      kind      = Q1;
    int       subdomain = 0;
    WedgeCell cell;
    T         xi = 0, eta = 0, zeta = 0;

    int bx = 0, by = 0, br = 0, nu = 0, nv = 0, nr = 0;
    T   wu[max_stencil_size], dwu[max_stencil_size];
    T   wv[max_stencil_size], dwv[max_stencil_size];
    T   wr[max_stencil_size], dwr[max_stencil_size];
    /// d(index coordinate u)/d xi = d v/d eta: +1 for the w = 0 triangle, -1 for w = 1.
    T sign_lat = 1;
    /// d rho / d zeta = (r2 - r1) / 2.
    T drho_dzeta = 0;

    int ci = 0, cj = 0, ck = 0;

    T value = 0;

    /// Calls `sink(i, j, k, W, dW/dxi, dW/deta, dW/dzeta)` for every node of the evaluation, at the indices of
    /// `subdomain`.
    template < typename Sink >
    KOKKOS_INLINE_FUNCTION void for_each( const Sink& sink ) const
    {
        if ( kind == Clipped )
        {
            sink( ci, cj, ck, T( 1 ), T( 0 ), T( 0 ), T( 0 ) );
            return;
        }
        if ( kind == Q1 )
        {
            int nx[3], ny[3];
            wedge_lateral_node_indices( cell, nx, ny );
            for ( int j = 0; j < num_nodes_per_wedge; ++j )
            {
                const T nl = shape_lat( j, xi, eta );
                const T nr_ = shape_rad( j, zeta );
                sink( nx[j % 3], ny[j % 3], cell.r + j / 3, nl * nr_, grad_shape_lat_xi< T >( j ) * nr_,
                      grad_shape_lat_eta< T >( j ) * nr_, nl * grad_shape_rad< T >( j ) );
            }
            return;
        }
        for ( int k = 0; k < nr; ++k )
            for ( int j = 0; j < nv; ++j )
                for ( int i = 0; i < nu; ++i )
                {
                    sink( bx + i, by + j, br + k, wu[i] * wv[j] * wr[k], sign_lat * dwu[i] * wv[j] * wr[k],
                          sign_lat * wu[i] * dwv[j] * wr[k], drho_dzeta * wu[i] * wv[j] * dwr[k] );
                }
    }
};

/// @brief Linearises \ref evaluate_high_order_scalar (with `limit_slopes = false`) at one point.
///
/// Takes exactly the branches the evaluator takes, so the recorded weights are those of the value the forward
/// transport computed. `field` is only read to form the value and to decide the limiter branch. With
/// \ref CellRangeLimiter::Q1Fallback the result is the derivative of the branch taken at this `field`: the
/// switch between the high-order and the Q1 value is itself discontinuous and has no derivative.
template < typename T, typename FieldViewType, typename CoordsRadiiType, typename LateralValidityType >
KOKKOS_INLINE_FUNCTION void linearise_cubic_scalar(
    const FieldViewType&       field,
    const int                  subdomain,
    const WedgeCell&           cell,
    const T                    xi,
    const T                    eta,
    const T                    zeta,
    const CoordsRadiiType&     coords_radii,
    const StencilBounds&       stencil,
    const LateralValidityType& lateral_valid,
    const CellRangeLimiter     limiter,
    const int                  preferred_width,
    ScalarLinearisation< T >&  lin )
{
    lin.subdomain = subdomain;
    lin.cell      = cell;
    lin.xi        = xi;
    lin.eta       = eta;
    lin.zeta      = zeta;

    auto q1 = [&]() {
        lin.kind = ScalarLinearisation< T >::Q1;
        T value  = T( 0 );
        lin.for_each( [&]( int i, int j, int k, T w, T, T, T ) { value += w * field( subdomain, i, j, k ); } );
        lin.value = value;
    };

    if ( preferred_width <= 2 || !cell_inside_stencil_range( cell.x, stencil.x ) ||
         !cell_inside_stencil_range( cell.y, stencil.y ) || !cell_inside_stencil_range( cell.r, stencil.r ) )
    {
        q1();
        return;
    }

    lin.nu = stencil_window( cell.x, stencil.x, preferred_width, lin.bx );
    lin.nv = stencil_window( cell.y, stencil.y, preferred_width, lin.by );
    lin.nr = stencil_window( cell.r, stencil.r, preferred_width, lin.br );

    if ( !cubic_stencil_lateral_valid( subdomain, lin.bx, lin.by, lin.nu, lin.nv, lateral_valid ) )
    {
        q1();
        return;
    }

    T u = T( 0 ), v = T( 0 );
    wedge_lateral_index_coords( cell, xi, eta, u, v );
    const T rho = wedge_radius_from_zeta( subdomain, cell, coords_radii, zeta );

    T us[max_stencil_size], vs[max_stencil_size], rs[max_stencil_size];
    for ( int i = 0; i < lin.nu; ++i )
        us[i] = static_cast< T >( lin.bx + i );
    for ( int j = 0; j < lin.nv; ++j )
        vs[j] = static_cast< T >( lin.by + j );
    for ( int k = 0; k < lin.nr; ++k )
        rs[k] = coords_radii( subdomain, lin.br + k );

    sweep_weights_1d( us, lin.nu, u, lin.wu, lin.dwu );
    sweep_weights_1d( vs, lin.nv, v, lin.wv, lin.dwv );
    sweep_weights_1d( rs, lin.nr, rho, lin.wr, lin.dwr );

    lin.kind       = ScalarLinearisation< T >::Stencil;
    lin.sign_lat   = ( cell.w == 0 ) ? T( 1 ) : T( -1 );
    lin.drho_dzeta = T( 0.5 ) * ( coords_radii( subdomain, cell.r + 1 ) - coords_radii( subdomain, cell.r ) );

    T value = T( 0 );
    lin.for_each( [&]( int i, int j, int k, T w, T, T, T ) { value += w * field( subdomain, i, j, k ); } );
    lin.value = value;

    if ( limiter == CellRangeLimiter::None )
        return;

    // cell_value_range, remembering where the extremes sit.
    T   lo = field( subdomain, cell.x, cell.y, cell.r ), hi = lo;
    int lo_i = cell.x, lo_j = cell.y, lo_k = cell.r, hi_i = lo_i, hi_j = lo_j, hi_k = lo_k;
    for ( int k = 0; k < 2; ++k )
        for ( int j = 0; j < 2; ++j )
            for ( int i = 0; i < 2; ++i )
            {
                const T f = field( subdomain, cell.x + i, cell.y + j, cell.r + k );
                if ( f < lo )
                {
                    lo   = f;
                    lo_i = cell.x + i;
                    lo_j = cell.y + j;
                    lo_k = cell.r + k;
                }
                if ( f > hi )
                {
                    hi   = f;
                    hi_i = cell.x + i;
                    hi_j = cell.y + j;
                    hi_k = cell.r + k;
                }
            }

    if ( limiter == CellRangeLimiter::Q1Fallback && ( value < lo || value > hi ) )
    {
        // The forward step returns clamp( evaluate_q1_scalar(...), lo, hi ) here (point_location.hpp).
        q1();
        if ( lin.value < lo )
        {
            lin.kind  = ScalarLinearisation< T >::Clipped;
            lin.ci    = lo_i;
            lin.cj    = lo_j;
            lin.ck    = lo_k;
            lin.value = lo;
        }
        else if ( lin.value > hi )
        {
            lin.kind  = ScalarLinearisation< T >::Clipped;
            lin.ci    = hi_i;
            lin.cj    = hi_j;
            lin.ck    = hi_k;
            lin.value = hi;
        }
        return;
    }

    if ( value < lo )
    {
        lin.kind  = ScalarLinearisation< T >::Clipped;
        lin.ci    = lo_i;
        lin.cj    = lo_j;
        lin.ck    = lo_k;
        lin.value = lo;
    }
    else if ( value > hi )
    {
        lin.kind  = ScalarLinearisation< T >::Clipped;
        lin.ci    = hi_i;
        lin.cj    = hi_j;
        lin.ck    = hi_k;
        lin.value = hi;
    }
}

} // namespace terra::fe::wedge::sl
