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
    force_apply_cutoff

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

# Squared distance beyond which a pairwise interaction is zero, or nothing if unknown
@inline function pairwise_zero_beyond(inter)
    if hasproperty(inter, :cutoff)
        return cutoff_sqdist(inter.cutoff)
    elseif hasproperty(inter, :dist_cutoff)
        return inter.dist_cutoff^2
    else
        return nothing
    end
end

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
    pe_cutoff(cutoff, inter, r, params)

The potential of a pairwise interaction with a cutoff applied.

Custom pairwise interactions can implement this function and use it in their
[`potential_energy`](@ref) function to allow the application of arbitrary cutoffs.
`params` is generally a tuple of parameters and must not depend on the distance `r`.
"""
function pe_cutoff(cutoff::AbstractCutoff{0}, inter, r, params)
    return pairwise_pe(inter, r, params)
end

# `ifelse` with zero rather than multiplying by the `Bool` avoids the sign handling of
#   `Bool` multiplication, which is an extra instruction per pair on the GPU
@inline within_cutoff(x, r, dist_cutoff) = ifelse(r <= dist_cutoff, x, zero(x))

cutoff_dist(dist_cutoff) = dist_cutoff

function pe_cutoff(cutoff::AbstractCutoff{1}, inter, r, params)
    return within_cutoff(pe_apply_cutoff(cutoff, inter, r, params), r, cutoff.dist_cutoff)
end

function pe_cutoff(cutoff::AbstractCutoff{2}, inter, r, params)
    return ifelse(
        r <= cutoff.dist_activation,
        pairwise_pe(inter, r, params),
        within_cutoff(pe_apply_cutoff(cutoff, inter, r, params), r, cutoff.dist_cutoff),
    )
end

"""
    force_cutoff(cutoff, inter, r, params)

The force of a pairwise interaction with a cutoff applied.

Custom pairwise interactions can implement this function and use it in their
[`force`](@ref) function to allow the application of arbitrary cutoffs.
`params` is generally a tuple of parameters and must not depend on the distance `r`.
"""
function force_cutoff(cutoff::AbstractCutoff{0}, inter, r, params)
    return pairwise_force(inter, r, params)
end

function force_cutoff(cutoff::AbstractCutoff{1}, inter, r, params)
    return within_cutoff(force_apply_cutoff(cutoff, inter, r, params), r, cutoff.dist_cutoff)
end

function force_cutoff(cutoff::AbstractCutoff{2}, inter, r, params)
    return ifelse(
        r <= cutoff.dist_activation,
        pairwise_force(inter, r, params),
        within_cutoff(force_apply_cutoff(cutoff, inter, r, params), r, cutoff.dist_cutoff),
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

# Whether the tiled kernels can zero the pairs past the cutoff instead of the interaction or
#   cutoff given, see `tile_interaction`. If so, `force` and `potential_energy` apply the cutoff
#   with `force_cutoff`, `pe_cutoff` or `within_cutoff`, and throw no error for any pair.
kernel_can_cut(inter_or_cutoff) = false
kernel_can_cut(::Number) = true
kernel_can_cut(::DistanceCutoff) = true
kernel_can_cut(::ShiftedPotentialCutoff) = true
kernel_can_cut(::ShiftedForceCutoff) = true
kernel_can_cut(::CubicSplineCutoff) = true
kernel_can_cut(::PolynomialCutoff) = true

# A cutoff or cutoff distance that does not zero the pairs past it, as the tiled kernels do
struct KernelCutoff{P, C} <: AbstractCutoff{P}
    cutoff::C
end

KernelCutoff(cutoff::AbstractCutoff{P}) where {P} = KernelCutoff{P, typeof(cutoff)}(cutoff)
KernelCutoff(dist_cutoff) = KernelCutoff{1, typeof(dist_cutoff)}(dist_cutoff)

cutoff_dist(c::KernelCutoff) = c.cutoff
@inline within_cutoff(x, r, ::KernelCutoff) = x

# Whether a cutoff can be evaluated past its distance without an error
defined_past_cutoff(cutoff) = kernel_can_cut(cutoff)
defined_past_cutoff(::NoCutoff) = true
defined_past_cutoff(::KernelCutoff) = true

function pe_cutoff(c::KernelCutoff{1}, inter, r, params)
    return pe_apply_cutoff(c.cutoff, inter, r, params)
end

function pe_cutoff(c::KernelCutoff{2}, inter, r, params)
    return ifelse(r <= c.cutoff.dist_activation, pairwise_pe(inter, r, params),
                  pe_apply_cutoff(c.cutoff, inter, r, params))
end

function force_cutoff(c::KernelCutoff{1}, inter, r, params)
    return force_apply_cutoff(c.cutoff, inter, r, params)
end

function force_cutoff(c::KernelCutoff{2}, inter, r, params)
    return ifelse(r <= c.cutoff.dist_activation, pairwise_force(inter, r, params),
                  force_apply_cutoff(c.cutoff, inter, r, params))
end

# `force_cutoff` for interactions that also know r²: the built-in cutoffs then test r² instead
#   of r, which is faster on the GPU. Other cutoffs get the usual call.
@inline function force_cutoff_r2(cutoff, inter, r, r2, params)
    kernel_can_cut(cutoff) || return force_cutoff(cutoff, inter, r, params)
    f = force_cutoff(KernelCutoff(cutoff), inter, r, params)
    return ifelse(r2 <= cutoff_sqdist(cutoff), f, zero(f))
end
