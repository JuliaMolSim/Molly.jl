# Cutoff strategies for long-range interactions

export
    NoCutoff,
    DistanceCutoff,
    ShiftedPotentialCutoff,
    ShiftedForceCutoff,
    CubicSplineCutoff,
    PolynomialCutoff

@public AbstractCutoff,
    pe_cutoff,
    force_cutoff,
    pe_apply_cutoff,
    force_apply_cutoff,
    applies_cutoff

"""
Base type for non-bonded interaction cutoffs.

The parameter `P` is the number of cutoff points: 0 for [`NoCutoff`](@ref), 1 for cutoffs
with a `dist_cutoff` field such as [`DistanceCutoff`](@ref), and 2 for cutoffs that also
have a `dist_activation` field such as [`CubicSplineCutoff`](@ref).
Custom cutoffs should subtype this.
"""
abstract type AbstractCutoff{P} end

Base.:+(c1::T, ::T) where {T <: AbstractCutoff} = c1

cutoff_sqdist(::AbstractCutoff{0}) = nothing
cutoff_sqdist(cutoff::AbstractCutoff) = cutoff.dist_cutoff^2
cutoff_sqdist(dist_cutoff) = dist_cutoff^2
cutoff_dist(cutoff::AbstractCutoff) = cutoff.dist_cutoff
cutoff_dist(dist_cutoff) = dist_cutoff

# Squared distance beyond which a pairwise interaction is zero, or nothing if unknown
@inline function pairwise_zero_beyond(inter)
    if hasproperty(inter, :cutoff)
        return cutoff_sqdist(inter.cutoff)
    elseif hasproperty(inter, :dist_cutoff)
        return cutoff_sqdist(inter.dist_cutoff)
    else
        return nothing
    end
end

"""
    applies_cutoff(inter)

Whether the [`force`](@ref) of a pairwise interaction is zero beyond the distance given by its
`cutoff` or `dist_cutoff` field, also when called for a pair beyond that distance.

The default is `false`. Custom pairwise interactions that use [`Molly.force_cutoff`](@ref) with
the squared distance `r2` can define this as `true`, which lets [`GPUNeighborFinder`](@ref)
leave out its own cutoff test if it is `true` for all the pairwise interactions.
"""
applies_cutoff(inter) = false

@inline max_zero_beyond(inters) = mzb(map(pairwise_zero_beyond, inters))
@inline max_zero_beyond(::Union{Tuple{}, @NamedTuple{}}) = nothing
@inline mzb(t::Union{Tuple, NamedTuple}) = mzb(first(t), Base.tail(t))
@inline mzb(acc, ::Union{Tuple{}, @NamedTuple{}}) = acc
@inline mzb(acc, t::Union{Tuple, NamedTuple}) = mzb(combine_cutoff(acc, first(t)), Base.tail(t))
@inline combine_cutoff(::Nothing, x) = nothing
@inline combine_cutoff(x, ::Nothing) = nothing
@inline combine_cutoff(::Nothing, ::Nothing) = nothing
@inline combine_cutoff(a, b) = max(a, b)

@inline skip_pair_cutoff(::Nothing, r2) = false
@inline skip_pair_cutoff(sqdist_cutoff, r2) = r2 > sqdist_cutoff

"""
    pe_cutoff(cutoff, inter, r, params, r2=nothing)

The potential of a pairwise interaction with a cutoff applied.

Custom pairwise interactions can call this function in their [`potential_energy`](@ref)
function to apply any cutoff. To define a new cutoff, implement
[`Molly.pe_apply_cutoff`](@ref).
`params` is generally a tuple of parameters and must not depend on the distance `r`.
If the squared distance `r2` is given, it is compared with the squared cutoff distance
rather than `r` with the cutoff distance, as the neighbor finders do.
"""
function pe_cutoff(cutoff::AbstractCutoff{0}, inter, r, params, r2=nothing)
    return pairwise_pe(inter, r, params)
end

# `x` within the cutoff, zero beyond. Compares `r2` if given, as the neighbor finders do.
#   `ifelse` saves an instruction on the GPU over multiplying by the `Bool`.
#   The tiled kernels rely on the `r2` test, see `interactions_cut_off`.
#   `cutoff` is a cutoff type or a cutoff distance.
@inline within_cutoff(x, r, dist_cutoff) = ifelse(r <= dist_cutoff, x, zero(x))
@inline within_cutoff(x, r, ::Nothing, cutoff) = within_cutoff(x, r, cutoff_dist(cutoff))
@inline within_cutoff(x, r, r2, cutoff) = ifelse(r2 <= cutoff_sqdist(cutoff), x, zero(x))

function pe_cutoff(cutoff::AbstractCutoff{1}, inter, r, params, r2=nothing)
    return within_cutoff(pe_apply_cutoff(cutoff, inter, r, params), r, r2, cutoff)
end

function pe_cutoff(cutoff::AbstractCutoff{2}, inter, r, params, r2=nothing)
    return ifelse(
        r <= cutoff.dist_activation,
        pairwise_pe(inter, r, params),
        within_cutoff(pe_apply_cutoff(cutoff, inter, r, params), r, r2, cutoff),
    )
end

"""
    force_cutoff(cutoff, inter, r, params, r2=nothing)

The force of a pairwise interaction with a cutoff applied.

Custom pairwise interactions can call this function in their [`force`](@ref) function to
apply any cutoff. To define a new cutoff, implement [`Molly.force_apply_cutoff`](@ref).
`params` is generally a tuple of parameters and must not depend on the distance `r`.
If the squared distance `r2` is given, it is compared with the squared cutoff distance
rather than `r` with the cutoff distance, as the neighbor finders do.
"""
function force_cutoff(cutoff::AbstractCutoff{0}, inter, r, params, r2=nothing)
    return pairwise_force(inter, r, params)
end

function force_cutoff(cutoff::AbstractCutoff{1}, inter, r, params, r2=nothing)
    return within_cutoff(force_apply_cutoff(cutoff, inter, r, params), r, r2, cutoff)
end

function force_cutoff(cutoff::AbstractCutoff{2}, inter, r, params, r2=nothing)
    return ifelse(
        r <= cutoff.dist_activation,
        pairwise_force(inter, r, params),
        within_cutoff(force_apply_cutoff(cutoff, inter, r, params), r, r2, cutoff),
    )
end

"""
    NoCutoff()

Placeholder cutoff that does not alter the potential or force.
"""
struct NoCutoff <: AbstractCutoff{0} end

@doc raw"""
    DistanceCutoff(dist_cutoff)

Cutoff that sets the potential and force to be zero past a specified cutoff distance.

```math
\begin{aligned}
V_c(r) &= \begin{cases}
V(r), r \le r_c \\
0, r > r_c
\end{cases} \\
F_c(r) &= \begin{cases}
F(r), r \le r_c \\
0, r > r_c
\end{cases}
\end{aligned}
```
"""
struct DistanceCutoff{P, D} <: AbstractCutoff{1}
    dist_cutoff::D
end

DistanceCutoff(dist_cutoff::D) where D = DistanceCutoff{1, D}(dist_cutoff)

"""
    pe_apply_cutoff(cutoff, inter, r, params)

Apply a cutoff to the potential energy of a pairwise interaction.

Custom cutoffs should implement this function.
"""
pe_apply_cutoff(::DistanceCutoff, inter, r, params) = pairwise_pe(inter, r, params)

"""
    force_apply_cutoff(cutoff, inter, r, params)

Apply a cutoff to the force of a pairwise interaction.

Custom cutoffs should implement this function.
"""
force_apply_cutoff(::DistanceCutoff, inter, r, params) = pairwise_force(inter, r, params)

@doc raw"""
    ShiftedPotentialCutoff(dist_cutoff)

Cutoff that shifts the potential to be continuous at a specified cutoff distance.

```math
\begin{aligned}
V_c(r) &= \begin{cases}
V(r) - V(r_c), r \le r_c \\
0, r > r_c
\end{cases} \\
F_c(r) &= \begin{cases}
F(r), r \le r_c \\
0, r > r_c
\end{cases}
\end{aligned}
```
"""
struct ShiftedPotentialCutoff{P, D} <: AbstractCutoff{1}
    dist_cutoff::D
end

ShiftedPotentialCutoff(dist_cutoff::D) where D = ShiftedPotentialCutoff{1, D}(dist_cutoff)

function pe_apply_cutoff(cutoff::ShiftedPotentialCutoff, inter, r, params)
    pe_r = pairwise_pe(inter, r, params)
    pe_cut = pairwise_pe(inter, cutoff.dist_cutoff, params)
    return pe_r - pe_cut
end

function force_apply_cutoff(::ShiftedPotentialCutoff, inter, r, params)
    return pairwise_force(inter, r, params)
end

@doc raw"""
    ShiftedForceCutoff(dist_cutoff)

Cutoff that shifts the force to be continuous at a specified cutoff distance.

```math
\begin{aligned}
V_c(r) &= \begin{cases}
V(r) - (r-r_c) V'(r_c) - V(r_c), r \le r_c \\
0, r > r_c
\end{cases} \\
F_c(r) &= \begin{cases}
F(r) - F(r_c), r \le r_c \\
0, r > r_c
\end{cases}
\end{aligned}
```
"""
struct ShiftedForceCutoff{P, D} <: AbstractCutoff{1}
    dist_cutoff::D
end

ShiftedForceCutoff(dist_cutoff::D) where D = ShiftedForceCutoff{1, D}(dist_cutoff)

function pe_apply_cutoff(cutoff::ShiftedForceCutoff, inter, r, params)
    pe_r = pairwise_pe(inter, r, params)
    pe_cut = pairwise_pe(inter, cutoff.dist_cutoff, params)
    f_cut = pairwise_force(inter, cutoff.dist_cutoff, params)
    return pe_r + (r - cutoff.dist_cutoff) * f_cut - pe_cut
end

function force_apply_cutoff(cutoff::ShiftedForceCutoff, inter, r, params)
    f_r = pairwise_force(inter, r, params)
    f_cut = pairwise_force(inter, cutoff.dist_cutoff, params)
    return f_r - f_cut
end

@doc raw"""
    CubicSplineCutoff(dist_activation, dist_cutoff)

Cutoff that interpolates between the true potential at an activation distance
and zero at a cutoff distance using a cubic Hermite spline.

```math
\begin{aligned}
V_c(r) &= \begin{cases}
V(r), r \le r_a \\
(2t^3 - 3t^2 + 1) V(r_a) + (t^3 - 2t^2 + t) (r_c - r_a) V'(r_a), r_a < r \le r_c \\
0, r > r_c
\end{cases} \\
F_c(r) &= \begin{cases}
F(r), r \le r_a \\
\frac{-(6t^2 - 6t) V(r_a)}{r_c - r_a} - (3t^2 - 4t + 1) V'(r_a), r_a < r \le r_c \\
0, r > r_c
\end{cases} \\
t &= \frac{r - r_a}{r_c - r_a}
\end{aligned}
```
"""
struct CubicSplineCutoff{P, D} <: AbstractCutoff{2}
    dist_activation::D
    dist_cutoff::D
end

function CubicSplineCutoff(dist_activation::D, dist_cutoff) where D
    if dist_cutoff <= dist_activation
        throw(ArgumentError("the cutoff radius $dist_cutoff must be larger " *
                            "than the activation radius $dist_activation"))
    end
    return CubicSplineCutoff{2, D}(dist_activation, dist_cutoff)
end

function pe_apply_cutoff(cutoff::CubicSplineCutoff, inter, r, params)
    t = (r - cutoff.dist_activation) / (cutoff.dist_cutoff - cutoff.dist_activation)
    pe_act = pairwise_pe(inter, cutoff.dist_activation, params)
    dpe_dr_act = -pairwise_force(inter, cutoff.dist_activation, params)
    return (2t^3 - 3t^2 + 1) * pe_act + (t^3 - 2t^2 + t) *
           (cutoff.dist_cutoff - cutoff.dist_activation) * dpe_dr_act
end

function force_apply_cutoff(cutoff::CubicSplineCutoff, inter, r, params)
    t = (r - cutoff.dist_activation) / (cutoff.dist_cutoff - cutoff.dist_activation)
    pe_act = pairwise_pe(inter, cutoff.dist_activation, params)
    dpe_dr_act = -pairwise_force(inter, cutoff.dist_activation, params)
    return -(6t^2 - 6t) * pe_act / (cutoff.dist_cutoff - cutoff.dist_activation) -
                    (3t^2 - 4t + 1) * dpe_dr_act
end

@doc raw"""
    PolynomialCutoff(dist_activation, dist_cutoff)

Cutoff that multiplies the potential by a 5th-degree polynomial switching function
between an activation distance and a cutoff distance, smoothly reducing it to zero
at the cutoff distance.
Equivalent to the switching function used in OpenMM.

```math
\begin{aligned}
V_c(r) &= \begin{cases}
V(r), r \le r_a \\
S(r) V(r), r_a < r \le r_c \\
0, r > r_c
\end{cases} \\
F_c(r) &= \begin{cases}
F(r), r \le r_a \\
S(r) F(r) - S'(r) V(r), r_a < r \le r_c \\
0, r > r_c
\end{cases} \\
S(r) &= 1 - 6t^5 + 15t^4 - 10t^3 \\
S'(r) &= \frac{-30t^4 + 60t^3 - 30t^2}{r_c - r_a} \\
t &= \frac{r - r_a}{r_c - r_a}
\end{aligned}
```
"""
struct PolynomialCutoff{P, D} <: AbstractCutoff{2}
    dist_activation::D
    dist_cutoff::D
end

function PolynomialCutoff(dist_activation::D, dist_cutoff) where D
    if dist_cutoff <= dist_activation
        throw(ArgumentError("the cutoff radius $dist_cutoff must be larger " *
                            "than the activation radius $dist_activation"))
    end
    return PolynomialCutoff{2, D}(dist_activation, dist_cutoff)
end

function pe_apply_cutoff(cutoff::PolynomialCutoff, inter, r, params)
    t = (r - cutoff.dist_activation) / (cutoff.dist_cutoff - cutoff.dist_activation)
    S = 1 - 6t^5 + 15t^4 - 10t^3
    return S * pairwise_pe(inter, r, params)
end

function force_apply_cutoff(cutoff::PolynomialCutoff, inter, r, params)
    t = (r - cutoff.dist_activation) / (cutoff.dist_cutoff - cutoff.dist_activation)
    S = 1 - 6t^5 + 15t^4 - 10t^3
    dS_dr = (-30t^4 + 60t^3 - 30t^2) / (cutoff.dist_cutoff - cutoff.dist_activation)
    return S * pairwise_force(inter, r, params) - dS_dr * pairwise_pe(inter, r, params)
end

# `cutoff` with its squared distance stored, so that the tiled kernels read it as a kernel
#   parameter, see `tile_interactions`. If `sqdist_cutoff` is `nothing` the kernel zeroes the
#   pairs past the cutoff instead, see `kernel_cuts_off`.
struct TileCutoff{P, C, D} <: AbstractCutoff{P}
    cutoff::C
    sqdist_cutoff::D
end

tile_cutoff(cutoff::AbstractCutoff{0}, ::Val) = cutoff

function tile_cutoff(cutoff::AbstractCutoff{P}, ::Val{kernel_cuts}) where {P, kernel_cuts}
    sqdist = (kernel_cuts ? nothing : cutoff_sqdist(cutoff))
    return TileCutoff{P, typeof(cutoff), typeof(sqdist)}(cutoff, sqdist)
end

cutoff_sqdist(cutoff::TileCutoff) = getfield(cutoff, :sqdist_cutoff)

@inline within_cutoff(x, r, r2::Number, ::TileCutoff{<:Any, <:Any, Nothing}) = x

function Base.getproperty(cutoff::TileCutoff, name::Symbol)
    name in (:cutoff, :sqdist_cutoff) && return getfield(cutoff, name)
    return getproperty(getfield(cutoff, :cutoff), name)
end

function pe_apply_cutoff(c::TileCutoff, inter, r, params)
    return pe_apply_cutoff(c.cutoff, inter, r, params)
end

function force_apply_cutoff(c::TileCutoff, inter, r, params)
    return force_apply_cutoff(c.cutoff, inter, r, params)
end
