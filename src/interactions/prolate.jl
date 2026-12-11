# Prolate spheroidal wave functions for Ewald summation with prolates (ESP), see
#   Liang et al. 2026, https://doi.org/10.1038/s41467-026-73232-8
# With t = r / r_c, 1/r = (1 - a(t)) / r + a(t) / r where a(t) = ∫₀ᵗ χ, χ = ψ₀ᶜ / ∫₀¹ ψ₀ᶜ on
#   [0, 1] and zero beyond, so the short range part vanishes at r_c. The Fourier transform of
#   a(r / r_c) / r is 4π ĉ(r_c |k|) / |k|² with ĉ(ω) = ∫₀¹ χ(x) cos(ω x) dx.
# The functions are computed in Float64 on the host and stored as polynomials in the float
#   type of the system for the kernels.

@public ESPParams, esp_params

#=
    ProlateFunction(c; n_terms)

The prolate spheroidal wave function of order zero ``\psi_0^c`` on ``[-1, 1]``, normalised
so that ``\psi_0^c(0) = 1``.

It is the eigenfunction with the smallest eigenvalue of the prolate differential operator,
found in the basis of the even normalised Legendre polynomials.
`λ` is its eigenvalue for the band-limited Fourier transform:
``\int_{-1}^1 \psi_0^c(t) e^{i c x t} \, dt = \lambda \psi_0^c(x)``.
Call it to evaluate the function, see `prolate_eval`.
=#
struct ProlateFunction
    c::Float64
    coeffs::Vector{Float64} # Of √(k + 1/2) P_k for k = 0, 2, 4, ...
    λ::Float64
end

#=
    ProlateSplit(ψ::ProlateFunction, T)

The split of the Coulomb kernel defined by `ψ` in float type `T`.
`g` is ``a(t) / t`` as a Chebyshev series in ``y = 2t^2 - 1``, for the energies, and `h` is
``\chi(t) - a(t) / t`` in powers of ``y``, for the forces.
`χ0` is ``\chi(0)``, for the self energy, and `m2` is ``\int_0^1 x^2 \chi(x) \, dx``, for
the neutralising background.
`c` is the shape of `ψ`, kept to build the split again in another float type.
=#
struct ProlateSplit{T, N, M}
    χ0::T
    m2::T
    g::NTuple{N, T}
    h::NTuple{M, T}
    c::Float64
end

#=
    ProlateFourier(ψ::ProlateFunction, ω_max, T)

``\hat{c}(\omega)`` of the split defined by `ψ`, and its derivative with respect to
``\omega^2`` for the virial, as Chebyshev series in ``y = 2 (\omega / \omega_{max})^2 - 1``
for ``0 \le \omega \le \omega_{max}``.
=#
struct ProlateFourier{T, N}
    ω_max::T
    ĉ::NTuple{N, T}
    dĉ::NTuple{N, T}
end

#=
    ProlateWindow(width, c, T)

The spreading and interpolation window ``w(z) = \psi_0^c(z)``, ``z \in [-1, 1]``, covering
`width` grid points, as polynomials in ``y = 2z^2 - 1`` (coefficients of powers of ``y``):
`w` is ``w(z)`` and `h` is ``w'(z) / z``.
=#
struct ProlateWindow{T, N}
    width::Int
    c::Float64
    w::NTuple{N, T}
    h::NTuple{N, T}
end

# Past k ≈ c the Legendre coefficients decay faster than exponentially
prolate_n_terms(c) = ceil(Int, c) + 30

function ProlateFunction(c::Real; n_terms::Integer=prolate_n_terms(c))
    c = Float64(c)
    ks = 0:2:(2 * n_terms - 2)
    d = [k * (k + 1) + c^2 * (2k * (k + 1) - 1) / ((2k + 3) * (2k - 1)) for k in ks]
    e = [c^2 * (k + 2) * (k + 1) / ((2k + 3) * sqrt((2k + 1) * (2k + 5))) for k in ks[1:(end - 1)]]
    vals, vecs = eigen(SymTridiagonal(d, e))
    β = vecs[:, argmin(vals)]
    p0, ψ0 = 1.0, 0.0
    for (j, k) in enumerate(ks)
        if k > 0
            p0 *= -(k - 1) / k
        end
        ψ0 += β[j] * sqrt(k + 0.5) * p0
    end
    β ./= ψ0
    # Only the k = 0 term integrates to non-zero
    λ = sqrt(2.0) * β[1]
    return ProlateFunction(c, β, λ)
end

#=
    prolate_eval(ψ::ProlateFunction, x)

``\psi(x)``, ``\psi'(x)`` and ``\int_0^x \psi(t) \, dt`` for ``|x| \le 1``.
=#
function prolate_eval(ψ::ProlateFunction, x::Real)
    x = Float64(x)
    kmax = 2 * length(ψ.coeffs) - 2
    P = zeros(kmax + 2)
    dP = zeros(kmax + 2)
    P[1], dP[1] = 1.0, 0.0
    P[2], dP[2] = x, 1.0
    for k in 1:kmax
        P[k + 2] = ((2k + 1) * x * P[k + 1] - k * P[k]) / (k + 1)
        dP[k + 2] = dP[k] + (2k + 1) * P[k + 1]
    end
    val, der, int = 0.0, 0.0, 0.0
    for (j, β) in enumerate(ψ.coeffs)
        k = 2 * (j - 1)
        s = β * sqrt(k + 0.5)
        val += s * P[k + 1]
        der += s * dP[k + 1]
        # ∫₀ˣ P_k = (P_{k+1} - P_{k-1}) / (2k + 1) for even k > 0
        int += s * (k == 0 ? x : (P[k + 2] - P[k]) / (2k + 1))
    end
    return val, der, int
end

(ψ::ProlateFunction)(x::Real) = prolate_eval(ψ, x)[1]

#=
    prolate_fourier(ψ::ProlateFunction, ω)

``\int_{-1}^1 \psi(t) \cos(\omega t) \, dt`` and its derivative with respect to ``\omega``,
by Gauss-Legendre quadrature, for any ``\omega \ge 0``.
Equal to ``\lambda \psi(\omega / c)`` for ``\omega \le c``.
=#
function prolate_fourier(ψ::ProlateFunction, ω::Real)
    ω = Float64(ω)
    n = 2 * length(ψ.coeffs) + ceil(Int, ω) + 40
    xs, ws = gauss_legendre(n)
    val, der = 0.0, 0.0
    for (x, w) in zip(xs, ws)
        ψx = ψ(x)
        val += w * ψx * cos(ω * x)
        der -= w * ψx * x * sin(ω * x)
    end
    return val, der
end

# Chebyshev coefficients of f on [-1, 1], cut after the last one above `tol`
function chebyshev_fit(f, n::Integer, tol)
    ys = [cos(π * (j + 0.5) / n) for j in 0:(n - 1)]
    fs = f.(ys)
    coeffs = [(2 / n) * sum(fs[j + 1] * cos(π * k * (j + 0.5) / n) for j in 0:(n - 1))
              for k in 0:(n - 1)]
    coeffs[1] /= 2
    last_k = findlast(c -> abs(c) > tol, coeffs)
    return coeffs[1:something(last_k, 1)]
end

# Tuples of the same length, padded with zeros
function pad_tuples(::Type{T}, series...) where T
    N = maximum(length, series)
    return map(s -> ntuple(i -> T(i <= length(s) ? s[i] : 0.0), N), series)
end

# Truncation of series of O(1) functions in float type T
chebyshev_tol(::Type{T}) where T = Float64(eps(T)) / 8
chebyshev_tol(::Type{Float64}) = 1e-14

#=
    chebyshev_eval(coeffs, y)

The Chebyshev series with coefficients `coeffs` at `y` by Clenshaw's recurrence.
=#
@inline function chebyshev_eval(coeffs::Tuple{T, Vararg{T, M}}, y) where {M, T}
    b1, b2 = zero(T), zero(T)
    y2 = 2 * y
    for k in (M + 1):-1:2
        b1, b2 = muladd(y2, b1, coeffs[k] - b2), b1
    end
    return muladd(y, b1, coeffs[1] - b2)
end

# The Chebyshev variable of an even function on [0, 1], from t²
@inline even_cheb_var(t2) = 2 * t2 - one(t2)

function ProlateSplit(ψ::ProlateFunction, ::Type{T}; n_nodes::Integer=64) where T
    C0 = prolate_eval(ψ, 1.0)[3]
    tol = chebyshev_tol(T)
    t_of(y) = sqrt((y + 1) / 2)
    g = chebyshev_fit(y -> (t = t_of(y); prolate_eval(ψ, t)[3] / (C0 * t)), n_nodes, tol)
    h = chebyshev_fit(y -> (t = t_of(y); (ψ(t) - prolate_eval(ψ, t)[3] / t) / C0), n_nodes,
                      8 * tol)
    xs, ws = gauss_legendre(2 * length(ψ.coeffs) + 20)
    # χ is even, so ∫₀¹ x² χ = ½ ∫₋₁¹ x² χ
    m2 = sum(w * x^2 * ψ(x) for (x, w) in zip(xs, ws)) / (2 * C0)
    # Horner's rule in powers of y is accurate in Float32 here, the coefficients are O(1)
    return ProlateSplit(T(1 / C0), T(m2), Tuple(T.(g)), Tuple(T.(chebyshev_to_powers(h))),
                        ψ.c)
end

function ProlateFourier(ψ::ProlateFunction, ω_max::Real, ::Type{T};
                        n_nodes::Integer=96) where T
    C0 = prolate_eval(ψ, 1.0)[3]
    tol = chebyshev_tol(T)
    ω_of(y) = ω_max * sqrt((y + 1) / 2)
    ĉ = chebyshev_fit(y -> prolate_fourier(ψ, ω_of(y))[1] / (2 * C0), n_nodes, tol)
    # dĉ/d(ω²) = ĉ'(ω) / 2ω
    dĉ = chebyshev_fit(y -> (ω = ω_of(y); prolate_fourier(ψ, ω)[2] / (4 * C0 * ω)), n_nodes, tol)
    ĉ_t, dĉ_t = pad_tuples(T, ĉ, dĉ)
    return ProlateFourier(T(ω_max), ĉ_t, dĉ_t)
end

function ProlateWindow(width::Integer, c::Real, ::Type{T}; n_nodes::Integer=64) where T
    ψ = ProlateFunction(c)
    tol = chebyshev_tol(T)
    z_of(y) = sqrt((y + 1) / 2)
    w = chebyshev_fit(y -> ψ(z_of(y)), n_nodes, tol)
    h = chebyshev_fit(y -> (z = z_of(y); prolate_eval(ψ, z)[2] / z), n_nodes, tol)
    # The powers of y of w′/z are large with alternating signs, which limits w′ to about
    #   1e-9 relative in Float64, below Float32 rounding and any error_tol
    w_t, h_t = pad_tuples(T, chebyshev_to_powers(w), chebyshev_to_powers(h))
    return ProlateWindow(Int(width), Float64(c), w_t, h_t)
end

# The series are fitted again for the new float type, as converting the coefficients would
#   keep the accuracy and number of terms of the old one
convert_component(::SystemConversion{T}, s::ProlateSplit) where T =
    ProlateSplit(ProlateFunction(s.c), T)
convert_component(::SystemConversion{T}, w::ProlateWindow) where T =
    ProlateWindow(w.width, w.c, T)

# Kernel side evaluation, from t² with t = r / r_c ≤ 1

# h(t) = χ(t) - a(t) / t, so that -r d/dr[(1 - a(t)) / r] = 1 + t h(t)
@inline split_h(s::ProlateSplit, t2) = @inline evalpoly(even_cheb_var(t2), s.h)

# The Chebyshev series with coefficients `c` in powers of y
function chebyshev_to_powers(c)
    n = length(c)
    a = zeros(n)
    T_prev, T_cur = zeros(n), zeros(n)
    T_prev[1] = 1
    a .+= c[1] .* T_prev
    n == 1 && return a
    T_cur[2] = 1
    a .+= c[2] .* T_cur
    for k in 3:n
        T_next = zeros(n)
        T_next[2:end] .= 2 .* T_cur[1:(end - 1)]
        T_next .-= T_prev
        a .+= c[k] .* T_next
        T_prev, T_cur = T_cur, T_next
    end
    return a
end

# g(t) = a(t) / t
@inline split_g(s::ProlateSplit, t2) = chebyshev_eval(s.g, even_cheb_var(t2))

# w(z) and w'(z)
@inline function window_w_dw(win::ProlateWindow, z)
    y = even_cheb_var(z * z)
    return (@inline evalpoly(y, win.w)), z * (@inline evalpoly(y, win.h))
end

# ĉ(ω) and dĉ/d(ω²), from ω²
@inline function fourier_ĉ_dĉ(f::ProlateFourier, ω2)
    y = 2 * ω2 / (f.ω_max * f.ω_max) - one(ω2)
    return chebyshev_eval(f.ĉ, y), chebyshev_eval(f.dĉ, y)
end

#=
    prolate_shape(ε)

The shape parameter ``c`` with ``\psi_0^c(1) = \varepsilon \lVert \psi_0^c \rVert_2``, the
``L^2`` norm being over ``[-1, 1]``, which gives the values of ``c`` in Table 2 of
Liang et al. 2026.
=#
function prolate_shape(ε::Real; lo=0.5, hi=80.0)
    f(c) = (ψ = ProlateFunction(c); log(ψ(1.0) / norm(ψ.coeffs)) - log(ε))
    for _ in 1:100
        mid = (lo + hi) / 2
        f(mid) > 0 ? (lo = mid) : (hi = mid)
        hi - lo < 1e-12 * hi && break
    end
    return (lo + hi) / 2
end

# Fourier transform of the window in grid units: W(θ) = ∫ w(2u / P) e^{iθu} du over
#   |u| ≤ P / 2, θ = 2π m / n for mesh index m
window_fourier(ψ::ProlateFunction, width, θ) = (width / 2) * prolate_fourier(ψ, θ * width / 2)[1]

# Table 2 of Liang et al. 2026: tolerance, shape c of the split and window width
const esp_table_2 = ((1e-3, 9.5392, 5), (5e-4, 10.290, 5), (1e-4, 12.024, 6),
                     (5e-5, 12.762, 7), (1e-5, 14.471, 8))

# The row of Table 2 for the tolerance `ε`, or `nothing`
esp_table_row(ε) = findfirst(row -> isapprox(ε, row[1]; rtol=1e-6), esp_table_2)

#=
    esp_shape(ε)

The shape `c` of the split for the tolerance `ε`, the value of Table 2 of Liang et al. 2026
for its tolerances and `prolate_shape(ε)`, which agrees with them to 3e-4, otherwise.
=#
function esp_shape(ε::Real)
    i = esp_table_row(ε)
    return isnothing(i) ? prolate_shape(ε) : esp_table_2[i][2]
end

#=
    esp_width(ε)

The number of grid points covered by the window in each dimension for the tolerance `ε`,
from Table 2 of Liang et al. 2026, and below it 2 more per decade, the rate of the table.
With one per decade the force error is 3 to 8 times `ε` from 1e-7 to 1e-8. With two it is
0.2 to 0.85 times `ε` down to 1e-8 for random charges, and 0.67 to 1.1 times `ε` from 1e-6
to 1e-8 for a solvated protein.
=#
function esp_width(ε::Real)
    for (ε_table, _, P) in esp_table_2
        ε >= ε_table * (1 - 1e-6) && return P
    end
    return 8 + ceil(Int, 2 * log10(1e-5 / ε))
end

#=
    esp_min_mesh(c, ε, width, dist_cutoff, L)

The smallest mesh of Liang et al. 2026, n with ``\hat{c}(\pi r_c n / L) \le \varepsilon`` for
each box length ``L`` so that the spectral sum is truncated within the tolerance, and at
least the window width. For small `ε` this tends to ``n = c L / (\pi r_c)``, eq. 15.
=#
function esp_min_mesh(c, ε, width, dist_cutoff, L)
    ψ = ProlateFunction(c)
    ĉ0 = prolate_fourier(ψ, 0.0)[1]
    ĉ(ω) = prolate_fourier(ψ, ω)[1] / ĉ0
    return SVector{3, Int}(ntuple(3) do d
        n = width
        while abs(ĉ(π * dist_cutoff * n / L[d])) > ε
            n += 1
        end
        legal_fft_dim(n)
    end)
end

# The reciprocal box as a matrix, k = R m for mesh index m, and the lengths of the box vectors
function esp_box(boundary)
    rb = invert_box_vectors(boundary)
    R = SMatrix{3, 3}(Float64.(ustrip.(reduce(vcat, transpose.(rb)))))
    L = SVector(ntuple(d -> norm(inv(R)[:, d]), 3))
    return R, L
end

#=
    esp_aliasing_error(c, c_window, width, mesh_dims, boundary, dist_cutoff)

The estimate of the relative aliasing error of the spectral part, eq. 10 of
Liang et al. 2026: the nearest alias of the window in each dimension, weighted by the
spectral kernel ``\hat{c}(r_c |\xi|) / |\xi|^2`` and divided by the sum of that weight.
It counts the nearest alias twice in each dimension, about twice the paper's six images.
It estimates the error of the potential; that of the forces can be several times larger,
mostly at widths 5 and 6 and on meshes much finer than the window needs.
=#
function esp_aliasing_error(c, c_window, width, mesh_dims, boundary, dist_cutoff)
    ψ = ProlateFunction(c)
    ψw = ProlateFunction(c_window)
    rc = Float64(ustrip(dist_cutoff))
    R, _ = esp_box(boundary)
    n = Tuple(mesh_dims)
    ks = ntuple(d -> (-(n[d] ÷ 2)):(n[d] - n[d] ÷ 2 - 1), 3)
    # |W(alias)| / |W(θ)| for each mesh index, the nearest alias being at 2π - |θ|
    ratio = ntuple(3) do d
        map(ks[d]) do k
            θ = 2π * abs(k) / n[d]
            abs(window_fourier(ψw, width, 2π - θ) / window_fourier(ψw, width, θ))
        end
    end
    fourier = ProlateFourier(ψ, esp_ω_max(rc, R, n, 1.0), Float64)
    num, den = 0.0, 0.0
    for (iz, kz) in enumerate(ks[3]), (iy, ky) in enumerate(ks[2]), (ix, kx) in enumerate(ks[1])
        kx == ky == kz == 0 && continue
        k2 = sum(abs2, R * SVector(kx, ky, kz))
        weight = abs(fourier_ĉ_dĉ(fourier, (2π * rc)^2 * k2)[1]) / k2
        num += weight * (ratio[1][ix] + ratio[2][iy] + ratio[3][iz])
        den += weight
    end
    return 2 * num / den
end

# ω = 2π r_c |k| at the corners of the mesh, times `margin`
function esp_ω_max(rc, R, mesh_dims, margin)
    k = maximum(Iterators.product((-1, 1), (-1, 1), (-1, 1))) do sgn
        norm(R * SVector(ntuple(d -> sgn[d] * (mesh_dims[d] ÷ 2 + 1), 3)))
    end
    return margin * 2π * rc * k
end

"""
    ESPParams

The parameters of Ewald summation with prolates, found by [`esp_params`](@ref) and shared by
[`ESP`](@ref), [`CoulombProlate`](@ref) and [`ProlateExclusionData`](@ref) through their
`params` keyword argument, so that the three use the same split.

`error_tol` and `dist_cutoff` are those the parameters were found for, `c` is the shape of
the split, `c_window` and `width` are the shape and width of the window, `mesh_dims` is the
mesh size and `split` is the split of the Coulomb interaction in the float type of
`dist_cutoff`.
"""
struct ESPParams{D, S}
    error_tol::Float64
    dist_cutoff::D
    c::Float64
    c_window::Float64
    width::Int
    mesh_dims::SVector{3, Int}
    split::S
end

# The split of `params` in float type `T`
esp_params_split(params::ESPParams{<:Any, <:ProlateSplit{T}}, ::Type{T}) where T = params.split
esp_params_split(params::ESPParams, ::Type{T}) where T = ProlateSplit(ProlateFunction(params.c), T)

@doc raw"""
    esp_params(error_tol, dist_cutoff, boundary; width=nothing, mesh_dims=nothing,
               c_window=nothing)

The parameters of Ewald summation with prolates for the tolerance `error_tol`, returned as
an [`ESPParams`](@ref).

The shape `c` of the split follows from `error_tol`, taken from Table 2 of
Liang et al. 2026 for its tolerances, and the window width from `error_tol` unless `width`
is given.
The mesh is the smallest that resolves the split, with
``\hat{c}(\pi r_c n / L) \le`` `error_tol` for ``L`` the length of each box vector, grown
until the aliasing estimate is below `error_tol`, unless `mesh_dims` is given.
`c_window` overrides the shape of the window, which by default is close to the one that
gives the smallest aliasing error for the width; this is only useful for studying the
method.
"""
function esp_params(error_tol, dist_cutoff, boundary; width=nothing, mesh_dims=nothing,
                    c_window=nothing)
    ε = Float64(error_tol)
    if ε < 1e-8
        @warn "ESP is tested down to error_tol 1e-8, below which the force error can be " *
              "larger than error_tol" maxlog=1
    end
    c = esp_shape(ε)
    P = isnothing(width) ? esp_width(ε) : Int(width)
    c_w = isnothing(c_window) ? esp_window_shape(P) : Float64(c_window)
    rc = Float64(ustrip(dist_cutoff))
    _, L = esp_box(boundary)
    n_min = esp_min_mesh(c, ε, P, rc, L)
    if isnothing(mesh_dims)
        n = n_min
        # Each width has an error floor that no mesh gets below
        while esp_aliasing_error(c, c_w, P, n, boundary, rc) > ε
            if any(n .>= 4 .* n_min)
                throw(ArgumentError("window width $P cannot reach error_tol $error_tol " *
                                    "on any mesh, use a wider window or leave width unset"))
            end
            n = SVector{3, Int}(ntuple(d -> legal_fft_dim(n[d] + 1), 3))
        end
    else
        n = SVector{3, Int}(mesh_dims)
    end
    # The window transform does not vanish at the aliases, so on a mesh much finer than the
    #   smallest the window gives each charge a spurious self-force
    if any(n .> 2 .* n_min)
        @warn "ESP mesh $(Tuple(n)) is more than twice as fine as needed for window width " *
              "$P, which gives spurious self-forces; use a wider window or a coarser mesh" maxlog=1
    end
    T = typeof(ustrip(dist_cutoff))
    return ESPParams(ε, dist_cutoff, c, c_w, P, n, ProlateSplit(ProlateFunction(c), T))
end

#=
    esp_window_shape(width)

The shape parameter of the window covering `width` grid points, a fit to the minimum of
`esp_aliasing_error` over the shape for the tolerances of Table 2 of
Liang et al. 2026 at the smallest mesh, which is within 2 % of it for widths 5 to 8.
For the force error the shape is close to the best from widths 7 to 10, a little small at
widths 5 and 6 and a little large from 12 on.
For wider windows it is kept at twice the width or more: the mesh correction divides by the
window transform at the highest mesh frequency, which with a smaller shape approaches the
value of the window at its edge, so that the forces lose accuracy from widths of 14 on.
=#
esp_window_shape(width) = max(2.35 - 0.04 * width, 2.0) * width
