export
    LennardJones,
    LJDispersionCorrection,
    LennardJonesSoftCoreBeutler,
    LennardJonesSoftCoreGapsys,
    AshbaughHatch,
    LennardJones14,
    LennardJones14SoftCoreBeutler,
    LennardJones14SoftCoreGapsys

@public LJDispersionCorrectionλ,
    LennardJonesScaled,
    LennardJones14Scaled

@doc raw"""
    LennardJones(; cutoff=NoCutoff(), use_neighbors=true, shortcut=Molly.LJZeroShortcut(),
                 σ_mixing=Molly.LorentzMixing(), ϵ_mixing=Molly.GeometricMixing(),
                 weight_special=1)

The Lennard-Jones 6-12 interaction between two atoms.

The potential energy is defined as
```math
V(r_{ij}) = 4\varepsilon_{ij} \left[\left(\frac{\sigma_{ij}}{r_{ij}}\right)^{12} - \left(\frac{\sigma_{ij}}{r_{ij}}\right)^{6}\right]
```
and the force on each atom by
```math
\begin{aligned}
\vec{F}_i &= 24\varepsilon_{ij} \left(2\frac{\sigma_{ij}^{12}}{r_{ij}^{13}} - \frac{\sigma_{ij}^6}{r_{ij}^{7}}\right) \frac{\vec{r}_{ij}}{r_{ij}} \\
&= \frac{24\varepsilon_{ij}}{r_{ij}^2} \left[2\left(\frac{\sigma_{ij}}{r_{ij}}\right)^{12} -\left(\frac{\sigma_{ij}}{r_{ij}}\right)^{6}\right] \vec{r}_{ij}
\end{aligned}
```

Should be used alongside the [`LJDispersionCorrection`](@ref) general interaction
when the long-range correction to the potential energy is required.
"""
@kwdef struct LennardJones{C, H, S, E, W} <: PairwiseInteraction
    cutoff::C = NoCutoff()
    use_neighbors::Bool = true
    shortcut::H = LJZeroShortcut()
    σ_mixing::S = LorentzMixing()
    ϵ_mixing::E = GeometricMixing()
    weight_special::W = 1
end

use_neighbors(inter::LennardJones) = inter.use_neighbors
kernel_can_cut(::LennardJones) = true
only_mixes_σϵ(::LennardJones) = true

required_atom_fields(inter::LennardJones) = (:σ, :ϵ,
            λ_unless_ignored(inter.shortcut, inter.σ_mixing, inter.ϵ_mixing)...,
            mixing_atom_fields(inter.σ_mixing)..., mixing_atom_fields(inter.ϵ_mixing)...)

function Base.zero(lj::LennardJones{C, H, S, E, W}) where {C, H, S, E, W}
    return LennardJones(
        lj.cutoff,
        lj.use_neighbors,
        lj.shortcut,
        lj.σ_mixing,
        lj.ϵ_mixing,
        zero(W),
    )
end

function Base.:+(l1::LennardJones, l2::LennardJones)
    return LennardJones(
        l1.cutoff,
        l1.use_neighbors,
        l1.shortcut,
        l1.σ_mixing,
        l1.ϵ_mixing,
        l1.weight_special + l2.weight_special,
    )
end

parameter_prefix(::LennardJones) = "inter_LJ_"
parameter_fields(::Type{<:LennardJones}) = ((:weight_special, "weight_14"),)

@inline function force(inter::LennardJones,
                       dr,
                       atom_i,
                       atom_j,
                       force_units=u"kJ * mol^-1 * nm^-1",
                       special=false,
                       args...)
    # Before the shortcut so that the compiler can share these with other interactions
    r2 = sum(abs2, dr)
    r = sqrt(r2)
    inv_r = inv(r)
    if shortcut_pair(inter.shortcut, atom_i, atom_j, special)
        return zero_pairwise_force(dr, force_units)
    end
    σ = σ_mixing(inter.σ_mixing, atom_i, atom_j)
    ϵ = ϵ_mixing(inter.ϵ_mixing, atom_i, atom_j)

    cutoff = inter.cutoff
    σ2 = σ^2
    params = (σ2, ϵ)

    f = force_cutoff_r2(cutoff, inter, r, r2, params)
    if special
        return (f * inv_r * inter.weight_special) * dr
    else
        return (f * inv_r) * dr
    end
end

# Whether an interaction has the fields of `LennardJones`, reads σ and ϵ only through its
#   mixings and is zero for a zero ϵ, so that the tiled kernels can drop its `LJZeroShortcut`
#   and store the atoms as `TileLJAtom`s
only_mixes_σϵ(inter) = false

# The tiled kernels drop `LJZeroShortcut`, as its branch saves no time there. A zero ϵ gives
#   zero force anyway, and this mixing makes ϵ zero for atoms with σ = 0.
struct ZeroσGeometricMixing end

ignores_λ(::ZeroσGeometricMixing) = true

function ϵ_mixing(::ZeroσGeometricMixing, atom_i, atom_j, args...)
    return xy_mixing(GeometricMixing(), ϵ_or_zero(atom_i), ϵ_or_zero(atom_j), args...)
end

# zero epsilon for sigma=0 in mixings that do not give a zero sigma themselves
ϵ_or_zero(atom) = ifelse(iszero_value(atom.σ), zero(atom.ϵ), atom.ϵ)
tile_ϵ_mixing(::GeometricMixing) = GeometricMixing()
tile_ϵ_mixing(σ_mixing) = ZeroσGeometricMixing()

# The shortcut and the mixing of ϵ in the tiled kernels
tile_lj_shortcut(shortcut, σ_mixing, ϵ_mixing) = (shortcut, ϵ_mixing)
function tile_lj_shortcut(shortcut::LJZeroShortcut, σ_mixing, ϵ_mixing::GeometricMixing)
    finite_for_zero_σ(σ_mixing) || return (shortcut, ϵ_mixing)
    return (nothing, tile_ϵ_mixing(σ_mixing))
end

# An `Atom` as stored for the tiled kernels, with √ϵ and the part of σ that one atom adds to
#   the mixing `S`: σ/2 for Lorentz and √σ for geometric mixing. This saves the square root of
#   the mixing for every pair. Atoms with σ = 0 get a zero ϵ, see `ZeroσGeometricMixing`.
struct TileLJAtom{S, T, M, C, P, E, L, I, R}
    index::I
    atom_type::T
    mass::M
    charge::C
    σ_part::P
    sqrt_ϵ::E
    λ::L
    alch_role::R
end

tile_σ_part(::Type{LorentzMixing}, σ) = σ / 2
tile_σ_part(::Type{GeometricMixing}, σ) = sqrt(abs(σ))

# `atom` as an atom of the given type, see `tile_atom_type`
tile_atom(::Type, atom) = atom
function tile_atom(A::Type{<:TileLJAtom{S}}, atom::Atom) where S
    σ_part, sqrt_ϵ = tile_σ_part(S, atom.σ), sqrt(abs(ϵ_or_zero(atom)))
    index, alch_role = stored(A, :index, atom.index), stored(A, :alch_role, atom.alch_role)
    atom_type, mass, λ = stored(A, :atom_type, atom.atom_type), stored(A, :mass, atom.mass),
                         stored(A, :λ, atom.λ)
    return TileLJAtom{S, typeof(atom_type), typeof(mass), typeof(atom.charge), typeof(σ_part),
                      typeof(sqrt_ϵ), typeof(λ), typeof(index), typeof(alch_role)}(
                index, atom_type, mass, atom.charge, σ_part, sqrt_ϵ, λ, alch_role)
end

# `x`, or `nothing` if the atoms of type `A` don't store the field `f`
stored(A, f, x) = (fieldtype(A, f) === Nothing ? nothing : x)

σ_mixing(::LorentzMixing, a::TileLJAtom, b::TileLJAtom, args...) = a.σ_part + b.σ_part
σ_mixing(::GeometricMixing, a::TileLJAtom, b::TileLJAtom, args...) = a.σ_part * b.σ_part
ϵ_mixing(::GeometricMixing, a::TileLJAtom, b::TileLJAtom, args...) = a.sqrt_ϵ * b.sqrt_ϵ
ϵ_mixing(::ZeroσGeometricMixing, a::TileLJAtom, b::TileLJAtom, args...) = a.sqrt_ϵ * b.sqrt_ϵ

# `sqrt_ϵ` is also zero for σ = 0
function shortcut_pair(::LJZeroShortcut, a::TileLJAtom, b::TileLJAtom, args...)
    return iszero_value(a.sqrt_ϵ) || iszero_value(b.sqrt_ϵ)
end

# The fields to pass between work-items for interactions that read the given fields of `Atom`
@generated function resolve_atom_fields(::Val{syms}, ::Type{<:TileLJAtom}) where syms
    return map(s -> (s === :σ ? :σ_part : s === :ϵ ? :sqrt_ϵ : s), syms)
end

function pairwise_force(::LennardJones, r, (σ2, ϵ))
    inv_r = inv(r)
    six_term = (σ2 * inv_r^2) ^ 3
    return (24ϵ * inv_r) * (2 * six_term ^ 2 - six_term)
end

@inline function potential_energy(inter::LennardJones,
                                  dr,
                                  atom_i,
                                  atom_j,
                                  energy_units=u"kJ * mol^-1",
                                  special=false,
                                  args...)
    if shortcut_pair(inter.shortcut, atom_i, atom_j, special)
        return zero_pairwise_energy(dr, energy_units)
    end
    σ = σ_mixing(inter.σ_mixing, atom_i, atom_j)
    ϵ = ϵ_mixing(inter.ϵ_mixing, atom_i, atom_j)

    cutoff = inter.cutoff
    r = sqrt(sum(abs2, dr))
    σ2 = σ^2
    params = (σ2, ϵ)

    pe = pe_cutoff(cutoff, inter, r, params)
    if special
        return pe * inter.weight_special
    else
        return pe
    end
end

function pairwise_pe(::LennardJones, r, (σ2, ϵ))
    six_term = (σ2 / r^2) ^ 3
    return 4ϵ * (six_term ^ 2 - six_term)
end

@doc raw"""
    LJDispersionCorrection(atoms, cutoff, σ_mixing=Molly.LorentzMixing(),
                           ϵ_mixing=Molly.GeometricMixing())

The long-range dispersion correction for the [`LennardJones`](@ref) interaction.

See [Shirts et al. 2007](https://doi.org/10.1021/jp0735987).
Approximately represents the part of the potential that the cutoff leaves out, assuming a
uniform density.
Should be used alongside the [`LennardJones`](@ref) pairwise interaction when the long-range
correction to the potential energy is required.
`cutoff` is the cutoff of the [`LennardJones`](@ref) interaction, which can be a
[`DistanceCutoff`](@ref), a [`ShiftedPotentialCutoff`](@ref), a [`PolynomialCutoff`](@ref) or
a distance, which is treated as a [`DistanceCutoff`](@ref).
For a [`DistanceCutoff`](@ref) the potential energy is defined as
```math
E = \frac{8 \pi N^2}{V} \left( \frac{\left< \epsilon_{ij} \sigma_{ij}^{12} \right>}{9 r_c^9} - \frac{\left< \epsilon_{ij} \sigma_{ij}^{6} \right>}{3 r_c^3} \right)
```
where the averages run over all pairs of the ``N`` atoms, including excluded pairs and the
pair of each atom with itself, ``V`` is the volume and ``r_c`` is the cutoff distance.
This is the correction of OpenMM.
For a [`PolynomialCutoff`](@ref) the part of the potential removed by the switching function
is also included, as in OpenMM.
For a [`ShiftedPotentialCutoff`](@ref) the shift of the pairs within the cutoff is also
included, as in GROMACS.
GROMACS leaves excluded pairs out of the averages and only corrects the ``r^{-6}`` term, so
its correction differs slightly.
The forces are zero, with an isotropic virial contribution.

The number of atoms is assumed not to change after setup, and changing the σ and ϵ of the
atoms directly has no effect; [`inject_gradients`](@ref) recomputes the correction from
injected values, including its gradients.
Only compatible with 3D systems.
"""
mutable struct LJDispersionCorrection{F6, F12, EC, C, S, E, P}
    # Mutable so that a tuple of general interactions holds it by reference: stored inline
    #   after a PME, Enzyme lost the gradients of the factors injection recomputes
    factor_6::F6
    factor_12::F12
    energy_const::EC
    cutoff::C
    σ_mix::S
    ϵ_mix::E
    # The pairs of groups of atoms with the same parameters, as the index of one atom of each
    #   group and the number of atom pairs, so that injected parameters can be taken up
    group_pairs::P
end

# The cutoffs that the dispersion correction supports, a distance meaning a DistanceCutoff
disp_corr_cutoff(cutoff::Union{DistanceCutoff, ShiftedPotentialCutoff, PolynomialCutoff}) = cutoff
disp_corr_cutoff(dist_cutoff) = DistanceCutoff(dist_cutoff)

function disp_corr_cutoff(cutoff::AbstractCutoff)
    throw(ArgumentError("the dispersion correction supports DistanceCutoff, " *
                        "ShiftedPotentialCutoff and PolynomialCutoff, found $cutoff"))
end

# Nodes and weights of n point Gauss-Legendre quadrature on [-1, 1]
function gauss_legendre(n::Integer)
    xs, ws = zeros(n), zeros(n)
    for i in 1:n
        x = cos(π * (i - 0.25) / (n + 0.5))
        dp = 1.0
        for _ in 1:100
            # Legendre polynomials P_(n-1) and P_n at x by recurrence
            p0, p1 = 1.0, x
            for k in 2:n
                p0, p1 = p1, ((2k - 1) * x * p1 - (k - 1) * p0) / k
            end
            dp = n * (x * p1 - p0) / (x^2 - 1)
            dx = p1 / dp
            x -= dx
            abs(dx) < 1e-15 && break
        end
        xs[i], ws[i] = x, 2 / ((1 - x^2) * dp^2)
    end
    return xs, ws
end

#=
For n = 6 and 12, the integral of (1 - S) x^(2 - n) from a to 1, where S is the switching
    function of PolynomialCutoff as a function of x = r / r_c and a = r_a / r_c.
Composite Gauss-Legendre quadrature is used, which is accurate to near machine precision for
    the smooth integrands found for any reasonable a.
=#
const gauss_legendre_20 = gauss_legendre(20)

function switched_out_integrals(a)
    xs, ws = gauss_legendre_20
    n_intervals = 16
    j6, j12 = 0.0, 0.0
    h = (1 - a) / n_intervals
    for m in 1:n_intervals
        lo = a + (m - 1) * h
        for (xg, wg) in zip(xs, ws)
            x = lo + (xg + 1) * h / 2
            t = (x - a) / (1 - a)
            frac_out = t^3 * (10 - 15t + 6t^2)
            j6  += wg * h / 2 * frac_out * x^-4
            j12 += wg * h / 2 * frac_out * x^-10
        end
    end
    return j6, j12
end

#=
For n = 6 and 12, the integral over r from 0 to ∞ of r^(2 - n) times the fraction of the
    r^-n term of the Lennard-Jones potential that the cutoff leaves out.
The shifted potential leaves out the shift V(r_c) within the cutoff as well as the
    potential beyond it.
=#
disp_corr_integrals(c::DistanceCutoff) = (inv(3 * c.dist_cutoff^3), inv(9 * c.dist_cutoff^9))

function disp_corr_integrals(c::ShiftedPotentialCutoff)
    return (2 / (3 * c.dist_cutoff^3), 4 / (9 * c.dist_cutoff^9))
end

function disp_corr_integrals(c::PolynomialCutoff)
    rc = c.dist_cutoff
    j6, j12 = switched_out_integrals(Float64(uconvert(NoUnits, c.dist_activation / rc)))
    return (inv(3 * rc^3) + j6 / rc^3, inv(9 * rc^9) + j12 / rc^9)
end

#=
The weights of the r^-6 and r^-12 terms of the correction energy in each diagonal component
    of the virial, the "mechanical" virial of the pairs that the cutoff leaves out.
For a term u(r) ∝ r^-n beyond the cutoff r ⋅ f(r) = n ⋅ u(r), where f(r) = ∂u(r)/∂r, so each
    component is (n / 3)U_n, 2U6 and 4U12 for the r^-6 and r^-12 terms.
When the potential is continuous at the cutoff, as for the shifted and switched potentials,
    integrating by parts shows that each component is U6 + U12.
=#
disp_corr_virial_weights(::DistanceCutoff) = (2, 4)
disp_corr_virial_weights(::Union{ShiftedPotentialCutoff, PolynomialCutoff}) = (1, 1)

#=
The part of the correction that does not depend on the volume. The shifted potential
    subtracts V(r_c) from each pair within the cutoff, and as in GROMACS each atom is taken
    to have one fewer partner within the cutoff than the uniform density gives.
`ϵσ6_mean` and `ϵσ12_mean` are the pair averages and `n` is the number of atoms.
=#
function disp_corr_energy_const(c::ShiftedPotentialCutoff, ϵσ6_mean, ϵσ12_mean, n)
    rc = c.dist_cutoff
    return -2 * n * (ϵσ12_mean / rc^12 - ϵσ6_mean / rc^6)
end

disp_corr_energy_const(c, ϵσ6_mean, ϵσ12_mean, n) = zero(ϵσ6_mean / c.dist_cutoff^6)

ustrip_cutoff(c::DistanceCutoff) = DistanceCutoff(ustrip(c.dist_cutoff))
ustrip_cutoff(c::ShiftedPotentialCutoff) = ShiftedPotentialCutoff(ustrip(c.dist_cutoff))
ustrip_cutoff(c::PolynomialCutoff) = PolynomialCutoff(ustrip(c.dist_activation),
                                                      ustrip(c.dist_cutoff))

# The correction from the pair averages of ϵσ^6 and ϵσ^12, as factors to be divided by the
#   volume and a part independent of the volume, in the given types
function disp_corr_factors(cutoff, ϵσ6_mean, ϵσ12_mean, n, F6, F12, EC)
    Tacc = Float64
    i6, i12 = disp_corr_integrals(cutoff)
    factor_6_acc  = 8 * Tacc(π) * n^2 * (-ϵσ6_mean  * i6 )
    factor_12_acc = 8 * Tacc(π) * n^2 * ( ϵσ12_mean * i12)
    energy_const_acc = disp_corr_energy_const(cutoff, ϵσ6_mean, ϵσ12_mean, n)
    return convert(F6, factor_6_acc), convert(F12, factor_12_acc), convert(EC, energy_const_acc)
end

#=
The factors of a Lennard-Jones dispersion correction from the atoms, summing over the pairs of
    groups of atoms in `group_pairs`, with `n` atoms. `pair_params(atom_i, atom_j)` gives the
    coupling, σ and ϵ of a pair.
The sums are accumulated in Float64, and this is also how injected parameters are taken up, so
    it has to stay differentiable.
=#
function lj_disp_corr_factors(cutoff, group_pairs, atoms, n, pair_params, F6, F12, EC)
    Tacc = Float64
    at = first(atoms)
    ϵσ6_unit  = unit(first(at.ϵ) * first(at.σ)^6)
    ϵσ12_unit = unit(first(at.ϵ) * first(at.σ)^12)
    ϵσ6_sum  = zero(Tacc) * ϵσ6_unit
    ϵσ12_sum = zero(Tacc) * ϵσ12_unit
    for (i, j, n_pairs_group) in group_pairs
        λ, σ, ϵ = pair_params(atoms[i], atoms[j])
        ϵσ6_sum  += Tacc(n_pairs_group) * Tacc(ustrip(ϵσ6_unit,  λ * ϵ * σ^6 )) * ϵσ6_unit
        ϵσ12_sum += Tacc(n_pairs_group) * Tacc(ustrip(ϵσ12_unit, λ * ϵ * σ^12)) * ϵσ12_unit
    end
    n_pairs = n * (n + 1) / 2
    # Every atom decoupled leaves no pairs, where the correction is zero rather than 0/0
    ϵσ6_mean  = iszero(n_pairs) ? zero(ϵσ6_sum)  : ϵσ6_sum  / n_pairs
    ϵσ12_mean = iszero(n_pairs) ? zero(ϵσ12_sum) : ϵσ12_sum / n_pairs
    return disp_corr_factors(cutoff, ϵσ6_mean, ϵσ12_mean, n, F6, F12, EC)
end

# The types of the factors of a Lennard-Jones dispersion correction for an atom
function lj_disp_corr_types(cutoff, at)
    rc = cutoff.dist_cutoff
    term_6_example  = first(at.ϵ) * first(at.σ)^6
    term_12_example = first(at.ϵ) * first(at.σ)^12
    return typeof(-(term_6_example / rc^3)), typeof(term_12_example / rc^9),
           typeof(term_6_example / rc^6)
end

lj_pair_params(dc) = (atom_i, atom_j) -> (1, σ_mixing(dc.σ_mix, atom_i, atom_j),
                                          ϵ_mixing(dc.ϵ_mix, atom_i, atom_j))

function LJDispersionCorrection(atoms::AbstractArray,
                                cutoff,
                                σ_mix=LorentzMixing(),
                                ϵ_mix=GeometricMixing())
    cutoff_used = disp_corr_cutoff(cutoff)
    atoms_cpu = from_device(atoms)
    F6, F12, EC = lj_disp_corr_types(cutoff_used, first(atoms_cpu))
    dc = LJDispersionCorrection(zero(F6), zero(F12), zero(EC), cutoff_used, σ_mix, ϵ_mix,
                                identical_group_pairs(atoms_cpu))
    return update_cached_parameters(dc, atoms_cpu)
end

# Recompute the factors from the atoms, which may have injected parameters
function update_cached_parameters(dc::LJDispersionCorrection, atoms)
    factor_6, factor_12, energy_const = lj_disp_corr_factors(dc.cutoff,
            from_device(dc.group_pairs), atoms, Float64(length(atoms)), lj_pair_params(dc),
            typeof(dc.factor_6), typeof(dc.factor_12), typeof(dc.energy_const))
    return LJDispersionCorrection(factor_6, factor_12, energy_const, dc.cutoff, dc.σ_mix,
                                  dc.ϵ_mix, dc.group_pairs)
end

# The fields of an atom other than its index, as a tuple
@generated function atom_group_key(atom)
    fields = [fn for fn in fieldnames(atom) if fn != :index]
    return Expr(:tuple, (:(getfield(atom, $(QuoteNode(fn)))) for fn in fields)...)
end

#=
The pairs of groups of atoms that are identical apart from their index, as the index of the
    first atom of each group and the number of atom pairs, including the pair of each atom
    with itself, in order of first appearance.
The sum over atom pairs is taken over these, which avoids a loop over all n_atoms^2 pairs.
Atoms of the same type are given the same injected parameters, so a group stays identical.
=#
function identical_group_pairs(atoms)
    group_firsts = Int32[]
    group_counts = Int[]
    K = (isconcretetype(eltype(atoms)) ? typeof(atom_group_key(first(atoms))) : Any)
    group_inds = Dict{K, Int}()
    for (i, atom) in enumerate(atoms)
        gi = get!(group_inds, atom_group_key(atom)) do
            push!(group_firsts, i)
            push!(group_counts, 0)
            length(group_firsts)
        end
        group_counts[gi] += 1
    end
    return [(group_firsts[gi], group_firsts[gj],
             gi == gj ? (group_counts[gi] * (group_counts[gi] + 1)) ÷ 2 :
                        group_counts[gi] * group_counts[gj])
            for gi in eachindex(group_firsts) for gj in 1:gi]
end

function Base.zero(dc::LJDispersionCorrection)
    return LJDispersionCorrection(zero(dc.factor_6), zero(dc.factor_12), zero(dc.energy_const),
                                  dc.cutoff, dc.σ_mix, dc.ϵ_mix, dc.group_pairs)
end

function Base.:+(dc1::LJDispersionCorrection, dc2::LJDispersionCorrection)
    return LJDispersionCorrection(
        dc1.factor_6  + dc2.factor_6,
        dc1.factor_12 + dc2.factor_12,
        dc1.energy_const + dc2.energy_const,
        dc1.cutoff,
        dc1.σ_mix,
        dc1.ϵ_mix,
        dc1.group_pairs,
    )
end

function Unitful.ustrip(dc::LJDispersionCorrection)
    return LJDispersionCorrection(ustrip(dc.factor_6), ustrip(dc.factor_12),
                                  ustrip(dc.energy_const), ustrip_cutoff(dc.cutoff), dc.σ_mix,
                                  dc.ϵ_mix, dc.group_pairs)
end

function disp_corr_pe(inter, sys)
    return (inter.factor_6 + inter.factor_12) / volume(sys) + inter.energy_const
end

# The omitted LJ pairs have nonzero forces, but their isotropic average gives
#   no net force on any atom. Their virial contributions, however, do not cancel,
#   see `disp_corr_virial_weights`.
function disp_corr_virial!(buffers, sys, inter)
    vol = volume(sys)
    w6, w12 = disp_corr_virial_weights(inter.cutoff)
    w = w6 * inter.factor_6 / vol + w12 * inter.factor_12 / vol
    for d in axes(buffers.virial, 1)
        buffers.virial[d, d] += w
    end
    return buffers
end

AtomsCalculators.@generate_interface function AtomsCalculators.potential_energy(sys,
                                                        inter::LJDispersionCorrection; kwargs...)
    return disp_corr_pe(inter, sys)
end

AtomsCalculators.@generate_interface function AtomsCalculators.forces!(
        fs, sys, inter::LJDispersionCorrection;
        buffers=nothing,
        needs_vir=false,
        kwargs...)
    if needs_vir
        disp_corr_virial!(buffers, sys, inter)
    end
    return fs
end

AtomsCalculators.zero_forces(sys::System, ::LJDispersionCorrection) = zero_forces(sys)

concurrent_with_pairwise(::LJDispersionCorrection) = true

@doc raw"""
    LJDispersionCorrectionλ(atoms, cutoff, λ_mix, σ_mix, ϵ_mix; scheduler)

The long-range dispersion correction for the [`LennardJones`](@ref) interaction, scaled by λ for
alchemical transformations, the λ version of [`LJDispersionCorrection`](@ref).

[`AbsoluteFESystem`](@ref) and [`RelativeFESystem`](@ref) convert each
[`LJDispersionCorrection`](@ref) to this type.
Approximately represents contributions from beyond the cutoff distance.
For a [`DistanceCutoff`](@ref) the potential energy is defined as
```math
E = \frac{8 \pi N^2}{V} \left( \frac{\left< \lambda_{ij} \epsilon_{ij} \sigma_{ij}^{12} \right>}{9 r_c^9} - \frac{\left< \lambda_{ij} \epsilon_{ij} \sigma_{ij}^{6} \right>}{3 r_c^3} \right)
```
and the other cutoffs are treated as in [`LJDispersionCorrection`](@ref).
The averages run over all pairs, ``\lambda_{ij}`` is the steric coupling of the pair
that `scheduler` gives from the `λ` of the atoms mixed with `λ_mix` and their alchemical
roles, and ``N`` is the effective number of atoms, since dual topology duplicates an atom as
a real atom and a virtual one whose couplings sum to 1.

``\lambda_{ij}`` is applied exactly once per pair, so the correction is as linear in the
coupling as the explicit pairwise term. Beyond the cutoff a soft core has converged to the
plain Lennard-Jones potential, so no soft-core factor enters here.

The factors are computed once from the `λ` of `atoms`, so changing the `λ` of the atoms
directly has no effect; [`Molly.set_lambda!`](@ref) recomputes them.
The number of atoms is assumed not to change after setup, and [`inject_gradients`](@ref)
recomputes the correction from injected σ and ϵ values, including its gradients.
Only compatible with 3D systems.
"""
mutable struct LJDispersionCorrectionλ{F6, F12, EC, C, L, S, E, SCH, P}
    # Mutable for the reason given in `LJDispersionCorrection`
    factor_6::F6
    factor_12::F12
    energy_const::EC
    cutoff::C
    λ_mix::L
    σ_mix::S
    ϵ_mix::E
    # Kept so that `set_lambda!` can rebuild the factors, which are precomputed from the coupling
    scheduler::SCH
    # The interacting pairs of classes of atoms, as in `lambda_class_pairs`, and the effective
    #   number of atoms, so that injected parameters can be taken up
    class_pairs::P
    n_eff::Float64
end

#=
The pairs of classes of atoms with the same type, σ, ϵ, λ and alchemical role that interact, as
    the index of the first atom of each class and the number of atom pairs, and the effective
    number of atoms, for the λ dispersion corrections.
The type is part of the class since atoms of the same type are given the same injected
    parameters, so a class stays uniform.
=#
function lambda_class_pairs(atoms_cpu, scheduler)
    # Class the atoms and count them. The counts are plain integer particle counts: the coupling
    # is applied once per class *pair*. Folding it into the counts as well would make a pair pick
    # up s_i·s_j, i.e. λ² for alchemical–alchemical pairs.
    class_inds = Dict{Any, Int}()
    class_firsts, class_counts = Int32[], Int[]
    for (i, atom_i) in enumerate(atoms_cpu)
        key = (atom_i.atom_type, atom_i.σ, atom_i.ϵ, atom_i.λ, atom_i.alch_role)
        ci = get!(class_inds, key) do
            push!(class_firsts, i)
            push!(class_counts, 0)
            length(class_firsts)
        end
        class_counts[ci] += 1
    end

    # A dual topology hybrid excludes every pair of an A side atom with a B side atom, so those
    #   class pairs carry no interaction and must not be counted
    a_side, b_side = (DeleteRole, CoreDRole), (InsertRole, CoreIRole)
    excluded_pair(r1, r2) = (r1 in a_side && r2 in b_side) || (r1 in b_side && r2 in a_side)
    role(ci) = atoms_cpu[class_firsts[ci]].alch_role
    class_pairs = [(class_firsts[a], class_firsts[b],
                    a == b ? (class_counts[a] * (class_counts[a] + 1)) ÷ 2 :
                             class_counts[a] * class_counts[b])
                   for a in eachindex(class_firsts) for b in 1:a
                   if !excluded_pair(role(a), role(b))]

    # Dual topology duplicates every core site (a real atom plus a massless virtual site) and
    # carries both ligands' unique atoms, so `length(atoms)` is not the physical particle count.
    # Weighting by the steric coupling recovers it: (1-λ)·real + λ·virtual = 1 per site. Single
    # topology returns one(λ) throughout, so this is just the atom count there.
    n_eff = Float64(sum(n * first(scale_sterics(scheduler, atoms_cpu[i].λ, atoms_cpu[i].alch_role,
                                                Val(scheduler.dual)))
                        for (i, n) in zip(class_firsts, class_counts)))
    return class_pairs, n_eff
end

# An atom as it enters the λ dispersion corrections. OpenFE zeroes ϵ for the alchemical roles,
#   since it moves those atoms into a `CustomNonbondedForce` with a correction of its own.
function lambda_disp_corr_atom(scheduler, atom)
    if scheduler isa OpenFEScheduler && atom.alch_role != EnvRole
        return Atom(atom.index, atom.atom_type, atom.mass, atom.charge, atom.σ, zero.(atom.ϵ),
                    atom.λ, atom.alch_role)
    else
        return atom
    end
end

function lj_lambda_pair_params(dc)
    return function (atom_i, atom_j)
        λ, _, _, σ, ϵ = λ_params_function(dc.scheduler, dc.λ_mix, dc.σ_mix, dc.ϵ_mix,
                                          lambda_disp_corr_atom(dc.scheduler, atom_i),
                                          lambda_disp_corr_atom(dc.scheduler, atom_j), false)
        return λ, σ, ϵ
    end
end

# The scheduler is a keyword so that this does not clash with the type's own field constructor
function LJDispersionCorrectionλ(atoms, cutoff, λ_mix, σ_mix, ϵ_mix; scheduler)
    cutoff_used = disp_corr_cutoff(cutoff)
    atoms_cpu = from_device(atoms)
    F6, F12, EC = lj_disp_corr_types(cutoff_used, first(atoms_cpu))
    class_pairs, n_eff = lambda_class_pairs(atoms_cpu, scheduler)
    dc = LJDispersionCorrectionλ(zero(F6), zero(F12), zero(EC), cutoff_used, λ_mix, σ_mix,
                                 ϵ_mix, scheduler, class_pairs, n_eff)
    return update_cached_parameters(dc, atoms_cpu)
end

# `n_eff` is a particle count kept in Float64, so the generic rebuild must not downcast it
unconverted_fields(::Type{<:LJDispersionCorrectionλ}) = (:n_eff,)

function update_cached_parameters(dc::LJDispersionCorrectionλ, atoms)
    factor_6, factor_12, energy_const = lj_disp_corr_factors(dc.cutoff,
            from_device(dc.class_pairs), atoms, dc.n_eff, lj_lambda_pair_params(dc),
            typeof(dc.factor_6), typeof(dc.factor_12), typeof(dc.energy_const))
    return LJDispersionCorrectionλ(factor_6, factor_12, energy_const, dc.cutoff, dc.λ_mix,
                                   dc.σ_mix, dc.ϵ_mix, dc.scheduler, dc.class_pairs, dc.n_eff)
end

AtomsCalculators.@generate_interface function AtomsCalculators.potential_energy(sys,
                                                        inter::LJDispersionCorrectionλ; kwargs...)
    return disp_corr_pe(inter, sys)
end

AtomsCalculators.@generate_interface function AtomsCalculators.forces!(
        fs, sys, inter::LJDispersionCorrectionλ;
        buffers=nothing,
        needs_vir=false,
        kwargs...)
    if needs_vir
        disp_corr_virial!(buffers, sys, inter)
    end
    return fs
end

AtomsCalculators.zero_forces(sys::System, ::LJDispersionCorrectionλ) = zero_forces(sys)

concurrent_with_pairwise(::LJDispersionCorrectionλ) = true

@inline function overlap_pe_lj_softcore_beutler(dr, energy_units, C12, C6, λ, σ6_shift)
    if iszero_value(σ6_shift)
        return zero_pairwise_energy(dr, energy_units)
    end
    return λ * ((C12 / (σ6_shift * σ6_shift)) - (C6 / σ6_shift))
end

@inline function overlap_pe_lj_softcore_gapsys(dr, energy_units, C12, C6, λ, R)
    if iszero_value(R)
        return zero_pairwise_energy(dr, energy_units)
    end
    invR = inv(R)
    invR6 = invR^6
    return λ * ((91 * C12 * (invR6 * invR6)) - (28 * C6 * invR6))
end

# λ prefactor, soft-core coupling and mixed σ/ϵ of one Lennard-Jones pair, as (λ, λR, λ_params, σ, ϵ).
# Shared by the pairwise soft cores and the dispersion correction so they cannot disagree.
@inline λ_params_function(scheduler, λ_mix, σ_mix, ϵ_mix, atom_i, atom_j, special) =
    λ_params_function(scheduler, λ_mix, σ_mix, ϵ_mix, atom_i, atom_j, special, atom_i.σ)

# Dual topology: one set of parameters per atom, scaled by the energy prefactor λ.
@inline function λ_params_function(scheduler, λ_mix, σ_mix, ϵ_mix, atom_i, atom_j, special,
                                   σ_layout)
    λ_glob = λ_mixing(λ_mix, (atom_i, atom_j))
    pair_role = mix_roles(scheduler, (atom_i.alch_role, atom_j.alch_role); lj=true)
    λ, λR, λ_params = scale_sterics(scheduler, λ_glob, pair_role, Val(true))
    σ = σ_mixing(σ_mix, atom_i, atom_j)
    ϵ = ϵ_mixing(ϵ_mix, atom_i, atom_j)
    return λ, λR, λ_params, σ, ϵ
end

@inline function λ_params_function(scheduler, λ_mix, σ_mix, ϵ_mix, atom_i, atom_j, special,
                                   σ_layout::Tuple)
    λ_glob = λ_mixing(λ_mix, (atom_i, atom_j))
    pair_role = mix_roles(scheduler, (atom_i.alch_role, atom_j.alch_role); lj=true)
    λ, λR, λ_params = scale_sterics(scheduler, λ_glob, pair_role, Val(false))
    if !scheduler.LJindividual || (!scheduler.LJspecial && special)
        # Mix the two end states, then interpolate the pair. OpenFE interpolates σ of an ordinary
        #   pair with a dummy atom (`relative.py:979`), but for a 1-4 pair it duplicates σ of the
        #   state the dummy exists in (`:2337`, `:2368`), which is what `switchAB` gives
        σ_role = (scheduler isa OpenFEScheduler && !special ? CoreRole : pair_role)
        σ = σ_mixing(σ_mix, atom_i, atom_j, λ_params, σ_role)
        ϵ = ϵ_mixing(ϵ_mix, atom_i, atom_j, λ_params, pair_role)
    else
        # Interpolate each atom, then mix. `params_mixing` takes λ_params first.
        σ = xy_mixing(σ_mix, params_mixing(λ_params, atom_i.σ), params_mixing(λ_params, atom_j.σ))
        ϵ = xy_mixing(ϵ_mix, params_mixing(λ_params, atom_i.ϵ), params_mixing(λ_params, atom_j.ϵ))
    end
    return λ, λR, λ_params, σ, ϵ
end

@doc raw"""
    LennardJonesScaled(; cutoff=NoCutoff(), use_neighbors=true,
                       shortcut=Molly.LJZeroShortcut(), σ_mixing=Molly.LorentzMixing(),
                       ϵ_mixing=Molly.GeometricMixing(), λ_mixing=Molly.MinimumMixing(),
                       scheduler=Molly.DefaultLambdaScheduler(), weight_special=1)

The Lennard-Jones 6-12 interaction between two atoms scaled by λ without a soft core, the λ
version of [`LennardJones`](@ref).

[`AbsoluteFESystem`](@ref) and [`RelativeFESystem`](@ref) convert each
[`LennardJones`](@ref) to this type with `lj_softcore=:scaled`.
The potential energy is defined as
```math
V(r_{ij}) = 4\lambda\varepsilon_{ij} \left[\left(\frac{\sigma_{ij}}{r_{ij}}\right)^{12} - \left(\frac{\sigma_{ij}}{r_{ij}}\right)^{6}\right]
```
and the force on each atom by
```math
\vec{F}_i = \frac{24\lambda\varepsilon_{ij}}{r_{ij}^2} \left[2\left(\frac{\sigma_{ij}}{r_{ij}}\right)^{12} -\left(\frac{\sigma_{ij}}{r_{ij}}\right)^{6}\right] \vec{r}_{ij}
```
where ``\lambda`` is the steric coupling of the pair, which `scheduler`, a
[`Molly.LambdaScheduler`](@ref), gives from the `λ` of the atoms mixed with `λ_mixing` and
their alchemical roles.

If ``\lambda`` is 1 this gives the standard [`LennardJones`](@ref) potential, and if it is 0
the interaction is turned off.
As there is no soft core the energy diverges when an atom that is being inserted or deleted
overlaps another one, so this is for a transformation where that does not happen, for example
one where only parameters change.
In single topology ``\lambda`` is one and ``\sigma`` and ``\varepsilon`` are interpolated
between the end states instead.
"""
@kwdef struct LennardJonesScaled{C, H, S, E, LM, SCH, W} <: PairwiseInteraction
    cutoff::C = NoCutoff()
    use_neighbors::Bool = true
    shortcut::H = LJZeroShortcut()
    σ_mixing::S = LorentzMixing()
    ϵ_mixing::E = GeometricMixing()
    λ_mixing::LM = MinimumMixing()
    scheduler::SCH = DefaultLambdaScheduler()
    weight_special::W = 1
end

use_neighbors(inter::LennardJonesScaled) = inter.use_neighbors
kernel_can_cut(::LennardJonesScaled) = true

required_atom_fields(inter::LennardJonesScaled) = (:σ, :ϵ, :λ, :alch_role,
            mixing_atom_fields(inter.σ_mixing)..., mixing_atom_fields(inter.ϵ_mixing)...,
            mixing_atom_fields(inter.λ_mixing)...)

function Base.zero(lj::LennardJonesScaled{C, H, S, E, LM, SCH, W}) where {C, H, S, E, LM, SCH, W}
    return LennardJonesScaled(
        lj.cutoff,
        lj.use_neighbors,
        lj.shortcut,
        lj.σ_mixing,
        lj.ϵ_mixing,
        lj.λ_mixing,
        lj.scheduler,
        zero(W),
    )
end

function Base.:+(l1::LennardJonesScaled, l2::LennardJonesScaled)
    return LennardJonesScaled(
        l1.cutoff,
        l1.use_neighbors,
        l1.shortcut,
        l1.σ_mixing,
        l1.ϵ_mixing,
        l1.λ_mixing,
        l1.scheduler,
        l1.weight_special + l2.weight_special,
    )
end

parameter_prefix(::LennardJonesScaled) = "inter_LJ_"
parameter_fields(::Type{<:LennardJonesScaled}) = ((:weight_special, "weight_14"),)

function to_lambda_function(inter::LennardJones, ::ScaledSoftCore; λ_mixing=MinimumMixing(),
                            scheduler=DefaultLambdaScheduler(), args...)
    return LennardJonesScaled(cutoff=inter.cutoff, use_neighbors=inter.use_neighbors,
                              shortcut=inter.shortcut, σ_mixing=inter.σ_mixing,
                              ϵ_mixing=inter.ϵ_mixing, λ_mixing=λ_mixing, scheduler=scheduler,
                              weight_special=inter.weight_special)
end

@inline function force(inter::LennardJonesScaled,
                       dr,
                       atom_i,
                       atom_j,
                       force_units=u"kJ * mol^-1 * nm^-1",
                       special=false,
                       args...)
    λ, λR, λ_params, σ, ϵ = λ_params_function(inter.scheduler, inter.λ_mixing, inter.σ_mixing,
                                              inter.ϵ_mixing, atom_i, atom_j, special)

    if λ <= 0
        return zero_pairwise_force(dr, force_units)
    end

    if shortcut_pair(inter.shortcut, atom_i, atom_j)
        return zero_pairwise_force(dr, force_units)
    end

    r2 = sum(abs2, dr)
    r = sqrt(r2)
    if iszero_value(r)
        return zero_pairwise_force(dr, force_units)
    end
    inv_r = inv(r)

    params = (σ^2, ϵ)
    f = force_cutoff(inter.cutoff, inter, r, params)
    fdr = (λ * f * inv_r) * dr
    return special ? fdr * inter.weight_special : fdr
end

function pairwise_force(::LennardJonesScaled, r, (σ2, ϵ))
    six_term = (σ2 / r^2) ^ 3
    return (24ϵ / r) * (2 * six_term ^ 2 - six_term)
end

@inline function potential_energy(inter::LennardJonesScaled,
                                  dr,
                                  atom_i,
                                  atom_j,
                                  energy_units=u"kJ * mol^-1",
                                  special=false,
                                  args...)
    λ, λR, λ_params, σ, ϵ = λ_params_function(inter.scheduler, inter.λ_mixing, inter.σ_mixing,
                                              inter.ϵ_mixing, atom_i, atom_j, special)

    if λ <= 0
        return zero_pairwise_energy(dr, energy_units)
    end

    if shortcut_pair(inter.shortcut, atom_i, atom_j)
        return zero_pairwise_energy(dr, energy_units)
    end

    r = sqrt(sum(abs2, dr))
    if iszero_value(r)
        return zero_pairwise_energy(dr, energy_units)
    end

    params = (σ^2, ϵ)
    pe = λ * pe_cutoff(inter.cutoff, inter, r, params)
    return special ? pe * inter.weight_special : pe
end

function pairwise_pe(::LennardJonesScaled, r, (σ2, ϵ))
    six_term = (σ2 / r^2) ^ 3
    return 4ϵ * (six_term ^ 2 - six_term)
end

@doc raw"""
    LennardJonesSoftCoreBeutler(; cutoff=NoCutoff(), α=0.3, use_neighbors=true,
                                shortcut=Molly.LJZeroShortcut(),
                                σ_mixing=Molly.LorentzMixing(),
                                ϵ_mixing=Molly.GeometricMixing(),
                                λ_mixing=Molly.MinimumMixing(),
                                scheduler=Molly.DefaultLambdaScheduler(), weight_special=1)

The Lennard-Jones 6-12 interaction between two atoms with a soft core, used for
the appearing and disappearing of atoms.

See [Beutler et al. 1994](https://doi.org/10.1016/0009-2614(94)00397-1).
[`AbsoluteFESystem`](@ref) and [`RelativeFESystem`](@ref) convert each
[`LennardJones`](@ref) to this type with `lj_softcore=:beutler`.
The potential energy is defined as
```math
V(r_{ij}) = \lambda \left(\frac{C^{(12)}}{r_{LJ}^{12}} - \frac{C^{(6)}}{r_{LJ}^{6}}\right)
```
and the force on each atom by
```math
\vec{F}_i = \lambda \left(\left(\frac{12C^{(12)}}{r_{LJ}^{13}} - \frac{6C^{(6)}}{r_{LJ}^7}\right)\left(\frac{r_{ij}}{r_{LJ}}\right)^5\right) \frac{\vec{r}_{ij}}{r_{ij}}
```
where
```math
r_{LJ} = \left(\frac{\alpha(1-\lambda)C^{(12)}}{C^{(6)}}+r_{ij}^6\right)^{1/6}, \quad
C^{(12)} = 4\varepsilon_{ij}\sigma_{ij}^{12}, \quad
C^{(6)} = 4\varepsilon_{ij}\sigma_{ij}^{6}
```
and ``\sigma_{ij}`` and ``\varepsilon_{ij}`` are mixed with `σ_mixing` and `ϵ_mixing`.
``\lambda`` is the steric coupling of the pair, which `scheduler`, a
[`Molly.LambdaScheduler`](@ref), gives from the `λ` of the atoms mixed with `λ_mixing` and
their alchemical roles.
If ``\lambda`` is 1 this gives the standard [`LennardJones`](@ref) potential, and if it is 0
the interaction is turned off.
``\alpha`` determines the strength of softening the function.
"""
@kwdef struct LennardJonesSoftCoreBeutler{C, A, H, S, E, LM, SCH, W} <: PairwiseInteraction
    cutoff::C = NoCutoff()
    α::A = 0.3
    use_neighbors::Bool = true
    shortcut::H = LJZeroShortcut()
    σ_mixing::S = LorentzMixing()
    ϵ_mixing::E = GeometricMixing()
    λ_mixing::LM = MinimumMixing()
    scheduler::SCH = DefaultLambdaScheduler()
    weight_special::W = 1
end

use_neighbors(inter::LennardJonesSoftCoreBeutler) = inter.use_neighbors
kernel_can_cut(::LennardJonesSoftCoreBeutler) = true

required_atom_fields(inter::LennardJonesSoftCoreBeutler) = (:σ, :ϵ, :λ, :alch_role,
            mixing_atom_fields(inter.σ_mixing)..., mixing_atom_fields(inter.ϵ_mixing)...,
            mixing_atom_fields(inter.λ_mixing)...)

function Base.zero(lj::LennardJonesSoftCoreBeutler{C, A, H, S, E, LM, SCH, W}) where {C, A, H, S, E, LM, SCH, W}
    return LennardJonesSoftCoreBeutler(
        lj.cutoff,
        zero(A),
        lj.use_neighbors,
        lj.shortcut,
        lj.σ_mixing,
        lj.ϵ_mixing,
        lj.λ_mixing,
        lj.scheduler,
        zero(W),
    )
end

function Base.:+(l1::LennardJonesSoftCoreBeutler, l2::LennardJonesSoftCoreBeutler)
    return LennardJonesSoftCoreBeutler(
        l1.cutoff,
        l1.α + l2.α,
        l1.use_neighbors,
        l1.shortcut,
        l1.σ_mixing,
        l1.ϵ_mixing,
        l1.λ_mixing,
        l1.scheduler,
        l1.weight_special + l2.weight_special
    )
end

parameter_prefix(::LennardJonesSoftCoreBeutler) = "inter_LJ_"
parameter_fields(::Type{<:LennardJonesSoftCoreBeutler}) =
    ((:α, "α"), (:weight_special, "weight_14"))

function to_lambda_function(inter::LennardJones, ::BeutlerSoftCore; α=0.5, λ_mixing=MinimumMixing(), 
                            scheduler=DefaultLambdaScheduler(), float_type=Float32, args...)
    return LennardJonesSoftCoreBeutler(cutoff=inter.cutoff, α=float_type(α), 
                                        use_neighbors=inter.use_neighbors, shortcut=inter.shortcut, 
                                        σ_mixing=inter.σ_mixing, ϵ_mixing=inter.ϵ_mixing, 
                                        λ_mixing=λ_mixing, scheduler=scheduler, 
                                        weight_special=inter.weight_special)
end

@inline function force(inter::LennardJonesSoftCoreBeutler,
                       dr,
                       atom_i,
                       atom_j,
                       force_units=u"kJ * mol^-1 * nm^-1",
                       special=false,
                       args...)
    # Mix Lambda
    T = typeof(ustrip(atom_i.λ))
    λ, λR, λ_params, σ, ϵ = λ_params_function(inter.scheduler, inter.λ_mixing, 
                                              inter.σ_mixing, inter.ϵ_mixing, 
                                              atom_i, atom_j, special)

    if λ <= 0
        return zero_pairwise_force(dr, force_units)
    end

    if shortcut_pair(inter.shortcut, atom_i, atom_j)
        return zero_pairwise_force(dr, force_units)
    end

    r = sqrt(sum(abs2, dr))
    if iszero_value(r)
        return zero_pairwise_force(dr, force_units)
    end

    # If lambda is 1, the soft core formula reduces to standard LJ
    # We explicity branch to save compute.
    if λ >= 1 && λR >= 1
        σ2 = σ^2
        params = (σ2, ϵ, nothing, nothing)
        
        # Call standard LJ cutoff logic.
        f = force_cutoff(inter.cutoff, inter, r, params) 
        fdr = radial_force_vector(f, r, dr, force_units)
        
        return special ? fdr * inter.weight_special : fdr
    end

    σ6 = σ^6
    C6 = 4 * ϵ * σ6
    C12 = C6 * σ6
    σ6_shift = inter.α * (1 - (λ*λR)) * σ6
    params = (C12, C6, λ, σ6_shift)

    f = force_cutoff(inter.cutoff, inter, r, params)
    fdr = radial_force_vector(f, r, dr, force_units)

    return special ? fdr * inter.weight_special : fdr
end

# Dispatch 1: Standard LJ Logic
@inline function pairwise_force(::LennardJonesSoftCoreBeutler, r, (σ2, ϵ, _, _)::Tuple{Any, Any, Nothing, Nothing})
    six_term = (σ2 / r^2)^3
    return (24 * ϵ / r) * (2 * six_term^2 - six_term)
end

# Dispatch 2: Soft Core Logic
function pairwise_force(::LennardJonesSoftCoreBeutler, r, (C12, C6, λ, σ6_shift)::Tuple{Any, Any, Any, Any})
    R = sqrt(cbrt(σ6_shift + r^6))
    R6 = R^6
    return λ*(((12*C12)/(R6*R6*R)) - ((6*C6)/(R6*R)))*((r/R)^5)
end

@inline function potential_energy(inter::LennardJonesSoftCoreBeutler,
                                  dr,
                                  atom_i,
                                  atom_j,
                                  energy_units=u"kJ * mol^-1",
                                  special=false,
                                  args...)
    # Mix Lambda
    T = typeof(ustrip(atom_i.λ))
    λ, λR, λ_params, σ, ϵ = λ_params_function(inter.scheduler, inter.λ_mixing, 
                                            inter.σ_mixing, inter.ϵ_mixing, 
                                            atom_i, atom_j, special)

    if λ <= 0
        return zero_pairwise_energy(dr, energy_units)
    end

    if shortcut_pair(inter.shortcut, atom_i, atom_j)
        return zero_pairwise_energy(dr, energy_units)
    end

    r = norm(dr)
    # If lambda is 1, the soft core formula reduces to standard LJ
    # We explicity branch to save compute.
    if λ >= 1 && λR >= 1
        if iszero_value(r)
            return zero_pairwise_energy(dr, energy_units)
        end

        r = sqrt(sum(abs2, dr))
        σ2 = σ^2
        params = (σ2, ϵ, nothing, nothing)

        pe = pe_cutoff(inter.cutoff, inter, r, params)

        if special
            return pe * inter.weight_special
        else
            return pe
        end
    end

    σ6 = σ^6
    cutoff = inter.cutoff
    r = sqrt(sum(abs2, dr))
    C6 = 4 * ϵ * σ6
    C12 = C6 * σ6
    σ6_shift = inter.α * (1 - (λ*λR)) * σ6

    if iszero_value(r)
        pe = overlap_pe_lj_softcore_beutler(dr, energy_units, C12, C6, λ, σ6_shift)
        return special ? pe * inter.weight_special : pe
    end

    params = (C12, C6, σ6_shift, λ)

    pe = pe_cutoff(cutoff, inter, r, params)
    if special
        return pe * inter.weight_special
    else
        return pe
    end
end

# Dispatch 1: Standard LJ Logic
@inline function pairwise_pe(::LennardJonesSoftCoreBeutler, r, (σ2, ϵ, _, _)::Tuple{Any, Any, Nothing, Nothing})
    inv_r2 = inv(r^2)
    six_term = (σ2 * inv_r2)^3
    return 4 * ϵ * (six_term^2 - six_term)
end

# Dispatch 2: Soft Core Logic (Matches Tuple length 4)
function pairwise_pe(::LennardJonesSoftCoreBeutler, r, (C12, C6, σ6_shift, λ)::Tuple{Any, Any, Any, Any})
    R6 = σ6_shift + r^6
    return λ * ((C12 / (R6 * R6)) - (C6 / R6))
end

@doc raw"""
    LennardJonesSoftCoreGapsys(; cutoff=NoCutoff(), α=0.85, use_neighbors=true,
                               shortcut=Molly.LJZeroShortcut(),
                               σ_mixing=Molly.LorentzMixing(),
                               ϵ_mixing=Molly.GeometricMixing(),
                               λ_mixing=Molly.MinimumMixing(),
                               scheduler=Molly.DefaultLambdaScheduler(), weight_special=1)

The Lennard-Jones 6-12 interaction between two atoms with a soft core potential, used for
the appearing and disappearing of atoms.

See [Gapsys et al. 2012](https://doi.org/10.1021/ct300220p).
[`AbsoluteFESystem`](@ref) and [`RelativeFESystem`](@ref) convert each
[`LennardJones`](@ref) to this type with `lj_softcore=:gapsys`.
The potential energy is defined as
```math
V(r_{ij}) = \left\{ \begin{array}{cl}
\lambda \left( \frac{C^{(12)}}{r_{ij}^{12}} - \frac{C^{(6)}}{r_{ij}^{6}} \right), & \text{if} & r_{ij} \ge r_{LJ} \\
\lambda \left( (\frac{78C^{(12)}}{r_{LJ}^{14}}-\frac{21C^{(6)}}{r_{LJ}^{8}})r_{ij}^2 - (\frac{168C^{(12)}}{r_{LJ}^{13}}-\frac{48C^{(6)}}{r_{LJ}^{7}})r_{ij} + \frac{91C^{(12)}}{r_{LJ}^{12}}-\frac{28C^{(6)}}{r_{LJ}^{6}} \right), & \text{if} & r_{ij} \lt r_{LJ} \\
\end{array} \right.
```
and the force on each atom by
```math
\vec{F}_i = \left\{ \begin{array}{cl}
\lambda \left( \frac{12C^{(12)}}{r_{ij}^{13}} - \frac{6C^{(6)}}{r_{ij}^{7}} \right)\frac{\vec{r}_{ij}}{r_{ij}}, & \text{if} & r_{ij} \ge r_{LJ} \\
\lambda \left( (\frac{-156C^{(12)}}{r_{LJ}^{14}}+\frac{42C^{(6)}}{r_{LJ}^{8}})r_{ij} + (\frac{168C^{(12)}}{r_{LJ}^{13}}-\frac{48C^{(6)}}{r_{LJ}^{7}}) \right)\frac{\vec{r}_{ij}}{r_{ij}}, & \text{if} & r_{ij} \lt r_{LJ} \\
\end{array} \right.
```
where
```math
r_{LJ} = \alpha \left( \frac{26C^{(12)}(1-\lambda)}{7C^{(6)}} \right)^{\frac{1}{6}}, \quad
C^{(12)} = 4\varepsilon_{ij}\sigma_{ij}^{12}, \quad
C^{(6)} = 4\varepsilon_{ij}\sigma_{ij}^{6}
```
and ``\sigma_{ij}`` and ``\varepsilon_{ij}`` are mixed with `σ_mixing` and `ϵ_mixing`.
``\lambda`` is the steric coupling of the pair, which `scheduler`, a
[`Molly.LambdaScheduler`](@ref), gives from the `λ` of the atoms mixed with `λ_mixing` and
their alchemical roles.
If ``\lambda`` is 1 this gives the standard [`LennardJones`](@ref) potential, and if it is 0
the interaction is turned off.
``\alpha`` determines the strength of softening the function.
"""
@kwdef struct LennardJonesSoftCoreGapsys{C, A, H, S, E, LM, SCH, W} <: PairwiseInteraction
    cutoff::C = NoCutoff()
    α::A = 0.85
    use_neighbors::Bool = true
    shortcut::H = LJZeroShortcut()
    σ_mixing::S = LorentzMixing()
    ϵ_mixing::E = GeometricMixing()
    λ_mixing::LM = MinimumMixing()
    scheduler::SCH = DefaultLambdaScheduler()
    weight_special::W = 1
end

use_neighbors(inter::LennardJonesSoftCoreGapsys) = inter.use_neighbors
kernel_can_cut(::LennardJonesSoftCoreGapsys) = true

required_atom_fields(inter::LennardJonesSoftCoreGapsys) = (:σ, :ϵ, :λ, :alch_role,
            mixing_atom_fields(inter.σ_mixing)..., mixing_atom_fields(inter.ϵ_mixing)...,
            mixing_atom_fields(inter.λ_mixing)...)

function Base.zero(lj::LennardJonesSoftCoreGapsys{C, A, H, S, E, LM, SCH, W}) where {C, A, H, S, E, LM, SCH, W}
    return LennardJonesSoftCoreGapsys(
        lj.cutoff,
        zero(A),
        lj.use_neighbors,
        lj.shortcut,
        lj.σ_mixing,
        lj.ϵ_mixing,
        lj.λ_mixing,
        lj.scheduler,
        zero(W),
    )
end

function Base.:+(l1::LennardJonesSoftCoreGapsys, l2::LennardJonesSoftCoreGapsys)
    return LennardJonesSoftCoreGapsys(
        l1.cutoff,
        l1.α + l2.α,
        l1.use_neighbors,
        l1.shortcut,
        l1.σ_mixing,
        l1.ϵ_mixing,
        l1.λ_mixing,
        l1.scheduler,
        l1.weight_special + l2.weight_special,
    )
end

parameter_prefix(::LennardJonesSoftCoreGapsys) = "inter_LJ_"
parameter_fields(::Type{<:LennardJonesSoftCoreGapsys}) =
    ((:α, "α"), (:weight_special, "weight_14"))

function to_lambda_function(inter::LennardJones, ::GapsysSoftCore; α=0.85, λ_mixing=MinimumMixing(), 
                            scheduler=DefaultLambdaScheduler(), float_type=Float32, args...)
    return LennardJonesSoftCoreGapsys(cutoff=inter.cutoff, α=float_type(α), 
                                        use_neighbors=inter.use_neighbors, shortcut=inter.shortcut, 
                                        σ_mixing=inter.σ_mixing, ϵ_mixing=inter.ϵ_mixing, 
                                        λ_mixing=λ_mixing, scheduler=scheduler, 
                                        weight_special=inter.weight_special)
end

@inline function force(inter::LennardJonesSoftCoreGapsys,
                       dr,
                       atom_i,
                       atom_j,
                       force_units=u"kJ * mol^-1 * nm^-1",
                       special=false,
                       args...)

    T = typeof(ustrip(atom_i.mass))
    λ, λR, λ_params, σ, ϵ = λ_params_function(inter.scheduler, inter.λ_mixing, 
                                            inter.σ_mixing, inter.ϵ_mixing, 
                                            atom_i, atom_j, special)

    if λ <= 0
        return zero_pairwise_force(dr, force_units)
    end

    if shortcut_pair(inter.shortcut, atom_i, atom_j)
        return zero_pairwise_force(dr, force_units)
    end

    cutoff = inter.cutoff
    r = sqrt(sum(abs2, dr))
    if iszero_value(r)
        return zero_pairwise_force(dr, force_units)
    end
    
    # 3. Fast Path: Standard Lennard Jones
    if λ >= 1 && λR>=1
        # Pass standard LJ params tuple (Length 2)
        params = (σ^2, ϵ, nothing, nothing)
        f = force_cutoff(cutoff, inter, r, params) * dr
        fdr = f * inv(r)
        return special ? fdr * inter.weight_special : fdr
    end

    # 4. Alchemical Path: Soft Core Gapsys
    σ2 = σ^2
    σ6 = σ2^3
    C6 = 4 * ϵ * σ6
    C12 = C6 * σ6
    val = (26 * σ6 * (1 - (λ*λR))) / 7
    R = inter.α * sqrt(cbrt(val))

    params = (C12, C6, λ, R)
    f = force_cutoff(cutoff, inter, r, params)
    fdr = (f * inv(r)) * dr
    return special ? fdr * inter.weight_special : fdr
end

# Dispatch 1: Standard LJ Logic (Matches Tuple length 2)
@inline function pairwise_force(::LennardJonesSoftCoreGapsys, r, (σ2, ϵ, _, _)::Tuple{Any, Any, Nothing, Nothing})
    six_term = (σ2 / r^2)^3
    return (24 * ϵ / r) * (2 * six_term^2 - six_term)
end

# Dispatch 2: Soft Core Logic (Matches Tuple length 4)
@inline function pairwise_force(::LennardJonesSoftCoreGapsys, r, (C12, C6, λ, R)::Tuple{Any, Any, Any, Any})
    r2 = r^2
    r6 = r2^3
    if !(r < R)
        return λ * (((12*C12)/(r6*r6*r)) - ((6*C6)/(r6*r)))
    else
        invR = inv(R)
        invR2 = invR^2
        invR6 = invR2^3
        return λ * (((-156*C12*(invR6*invR6*invR2)) + (42*C6*(invR2*invR6)))*r +
                    (168*C12*(invR6*invR6*invR)) - (48*C6*(invR6*invR)))
    end
end

@inline function potential_energy(inter::LennardJonesSoftCoreGapsys,
                                  dr,
                                  atom_i,
                                  atom_j,
                                  energy_units=u"kJ * mol^-1",
                                  special=false,
                                  args...)
    T = typeof(ustrip(atom_i.mass))
    λ, λR, λ_params, σ, ϵ = λ_params_function(inter.scheduler, inter.λ_mixing, 
                                            inter.σ_mixing, inter.ϵ_mixing, 
                                            atom_i, atom_j, special)

    if λ <= 0
        return zero_pairwise_energy(dr, energy_units)
    end

    if shortcut_pair(inter.shortcut, atom_i, atom_j)
        return zero_pairwise_energy(dr, energy_units)
    end

    cutoff = inter.cutoff
    r = sqrt(sum(abs2, dr))

    # 3. Fast Path: Standard Lennard Jones
    if λ >= 1 && λR>=1
        if iszero_value(r)
            return zero_pairwise_energy(dr, energy_units)
        end
        # Pass standard LJ params tuple (Length 2)
        params = (σ^2, ϵ, nothing, nothing)
        pe = pe_cutoff(cutoff, inter, r, params)
        return special ? pe * inter.weight_special : pe
    end

    # 4. Alchemical Path: Soft Core Gapsys
    σ6 = σ^6
    C6 = 4 * ϵ * σ6
    C12 = C6 * σ6
    val = (26 * σ6 * (1 - (λ*λR))) / 7
    R = inter.α * sqrt(cbrt(val))

    if iszero_value(r)
        pe = overlap_pe_lj_softcore_gapsys(dr, energy_units, C12, C6, λ, R)
        return special ? pe * inter.weight_special : pe
    end

    params = (C12, C6, λ, R)
    pe = pe_cutoff(cutoff, inter, r, params)
    return special ? pe * inter.weight_special : pe
end

# Dispatch 1: Standard LJ Logic (Matches Tuple length 2)
@inline function pairwise_pe(::LennardJonesSoftCoreGapsys, r, (σ2, ϵ, _, _)::Tuple{Any, Any, Nothing, Nothing})
    inv_r2 = inv(r^2)
    six_term = (σ2 * inv_r2)^3
    return 4 * ϵ * (six_term^2 - six_term)
end

# Dispatch 2: Soft Core Logic (Matches Tuple length 4)
@inline function pairwise_pe(::LennardJonesSoftCoreGapsys, r, (C12, C6, λ, R)::Tuple{Any, Any, Any, Any})
    r6 = r^6
    if !(r < R)
        return λ * ((C12/(r6*r6)) - (C6/(r6)))
    else
        invR = inv(R)
        invR2 = invR^2
        invR6 = invR^6
        return λ * (
            ((78 * C12 * (invR6 * invR6 * invR2)) - (21 * C6 * (invR2 * invR6))) * (r^2) -
            ((168 * C12 * (invR6 * invR6 * invR)) - (48 * C6 * (invR6 * invR))) * r +
            (91 * C12 * (invR6 * invR6)) - (28 * C6 * invR6)
        )
    end
end

@doc raw"""
    AshbaughHatch(; cutoff=NoCutoff(), use_neighbors=true, shortcut=Molly.LJZeroShortcut(),
                  σ_mixing=Molly.LorentzMixing(), ϵ_mixing=Molly.LorentzMixing(),
                  λ_mixing=Molly.LorentzMixing(), weight_special=1)

The Ashbaugh-Hatch potential (``V_{\text{AH}}``) is a modified Lennard-Jones
(``V_{\text{LJ}}``) 6-12 interaction between two atoms.

See [Ashbaugh and Hatch 2008](https://doi.org/10.1021/ja802124e).
The potential energy is defined as
```math
V_{\text{LJ}}(r_{ij}) = 4\varepsilon_{ij} \left[\left(\frac{\sigma_{ij}}{r_{ij}}\right)^{12} - \left(\frac{\sigma_{ij}}{r_{ij}}\right)^{6}\right]
```
```math
V_{\text{AH}}(r_{ij}) =
    \begin{cases}
      V_{\text{LJ}}(r_{ij}) + \varepsilon_{ij}(1-\lambda_{ij}), & r_{ij} \leq 2^{1/6}\sigma_{ij} \\
      \lambda_{ij} V_{\text{LJ}}(r_{ij}), & r_{ij} > 2^{1/6}\sigma_{ij}
    \end{cases}
```
and the force on each atom by
```math
\vec{F}_{\text{AH}} =
    \begin{cases}
      \vec{F}_{\text{LJ}}(r_{ij}), & r_{ij} \leq 2^{1/6}\sigma_{ij} \\
      \lambda_{ij} \vec{F}_{\text{LJ}}(r_{ij}), & r_{ij} > 2^{1/6}\sigma_{ij}
    \end{cases}
```
where
```math
\vec{F}_{\text{LJ}}(r_{ij}) = \frac{24\varepsilon_{ij}}{r_{ij}^2} \left[2\left(\frac{\sigma_{ij}}{r_{ij}}\right)^{12} -\left(\frac{\sigma_{ij}}{r_{ij}}\right)^{6}\right] \vec{r}_{ij}
```

``\lambda_{ij}`` is the `λ` of the atoms mixed with `λ_mixing`, which here is a
per-atom hydropathy parameter rather than an alchemical coupling.
If ``\lambda_{ij}`` is 1 this gives the standard [`LennardJones`](@ref) potential.
"""
@kwdef struct AshbaughHatch{C, H, S, E, L, W} <: PairwiseInteraction
    cutoff::C = NoCutoff()
    use_neighbors::Bool = true
    shortcut::H = LJZeroShortcut()
    σ_mixing::S = LorentzMixing()
    ϵ_mixing::E = LorentzMixing()
    λ_mixing::L = LorentzMixing()
    weight_special::W = 1
end

use_neighbors(inter::AshbaughHatch) = inter.use_neighbors
kernel_can_cut(::AshbaughHatch) = true

required_atom_fields(inter::AshbaughHatch) = (:σ, :ϵ, :λ,
            mixing_atom_fields(inter.σ_mixing)..., mixing_atom_fields(inter.ϵ_mixing)...,
            mixing_atom_fields(inter.λ_mixing)...)

function Base.zero(lj::AshbaughHatch{C, H, S, E, L, W}) where {C, H, S, E, L, W}
    return AshbaughHatch(
        lj.cutoff,
        lj.use_neighbors,
        lj.shortcut,
        lj.σ_mixing,
        lj.ϵ_mixing,
        lj.λ_mixing,
        zero(W),
    )
end

function Base.:+(l1::AshbaughHatch, l2::AshbaughHatch)
    return AshbaughHatch(
        l1.cutoff,
        l1.use_neighbors,
        l1.shortcut,
        l1.σ_mixing,
        l1.ϵ_mixing,
        l1.λ_mixing,
        l1.weight_special + l2.weight_special,
    )
end

parameter_prefix(::AshbaughHatch) = "inter_AH_"
parameter_fields(::Type{<:AshbaughHatch}) = ((:weight_special, "weight_14"),)

@inline function force(inter::AshbaughHatch,
                       dr,
                       atom_i,
                       atom_j,
                       force_units=u"kJ * mol^-1 * nm^-1",
                       special::Bool=false,
                       args...)
    if shortcut_pair(inter.shortcut, atom_i, atom_j, special)
        return zero_pairwise_force(dr, force_units)
    end

    # Ashbaugh-Hatch λ is a per-atom interaction parameter, not an alchemical coupling
    ϵ = ϵ_mixing(inter.ϵ_mixing, atom_i, atom_j, special)
    σ = σ_mixing(inter.σ_mixing, atom_i, atom_j, special)
    λ = λ_mixing(inter.λ_mixing, atom_i, atom_j, special)

    cutoff = inter.cutoff
    r2 = sum(abs2, dr)
    r = sqrt(r2)
    inv_r = inv(r)
    σ2 = σ^2
    params = (σ2, ϵ, λ)

    f = force_cutoff(cutoff, inter, r, params)
    fdr = (f * inv_r) * dr
    if special
        return fdr * inter.weight_special
    else
        return fdr
    end
end

@inline function pairwise_force(::AshbaughHatch, r, (σ2, ϵ, λ))
    r2 = r^2
    six_term = (σ2 / r2) ^ 3
    lj_term = (24ϵ / r) * (2 * six_term ^ 2 - six_term)
    if r2 < (2^(1/3) * σ2)
        return lj_term
    else
        return λ * lj_term
    end
end

@inline function potential_energy(inter::AshbaughHatch,
                                  dr,
                                  atom_i,
                                  atom_j,
                                  energy_units=u"kJ * mol^-1",
                                  special::Bool=false,
                                  args...)
    if shortcut_pair(inter.shortcut, atom_i, atom_j, special)
        return zero_pairwise_energy(dr, energy_units)
    end

    # Ashbaugh-Hatch λ is a per-atom interaction parameter, not an alchemical coupling
    ϵ = ϵ_mixing(inter.ϵ_mixing, atom_i, atom_j, special)
    σ = σ_mixing(inter.σ_mixing, atom_i, atom_j, special)
    λ = λ_mixing(inter.λ_mixing, atom_i, atom_j, special)

    cutoff = inter.cutoff
    r = sqrt(sum(abs2, dr))
    σ2 = σ^2
    params = (σ2, ϵ, λ)

    pe = pe_cutoff(cutoff, inter, r, params)
    if special
        return pe * inter.weight_special
    else
        return pe
    end
end

@inline function pairwise_pe(::AshbaughHatch, r, (σ2, ϵ, λ))
    r2 = r^2
    six_term = (σ2 / r2) ^ 3
    lj_term = 4ϵ * (six_term ^ 2 - six_term)
    if r2 < (2^(1/3) * σ2)
        return lj_term + ϵ * (1 - λ)
    else
        return λ * lj_term
    end
end

@doc raw"""
    LennardJones14(σ14_mixed, ϵ14_mixed, weight_14)

The Lennard-Jones 6-12 interaction of a 1-4 pair with its own σ and ϵ, as a specific interaction
between the two atoms.

Force fields such as CHARMM give the 1-4 pairs σ and ϵ of their own instead of scaling the
parameters of the pair, so these pairs are kept in a list of this interaction and left out of the
pairwise Lennard-Jones, which has `weight_special = 0`. `σ14_mixed` and `ϵ14_mixed` are already
mixed for the pair and `weight_14` is the 1-4 scaling factor of the force field.

The potential energy is defined as
```math
V(r_{ij}) = 4 w_{14} \varepsilon^{14}_{ij} \left[\left(\frac{\sigma^{14}_{ij}}{r_{ij}}\right)^{12} - \left(\frac{\sigma^{14}_{ij}}{r_{ij}}\right)^{6}\right]
```
with ``w_{14}`` the 1-4 weight.

The λ versions for alchemical systems are [`Molly.LennardJones14Scaled`](@ref),
[`LennardJones14SoftCoreBeutler`](@ref) and [`LennardJones14SoftCoreGapsys`](@ref).
"""
struct LennardJones14{S, E, W}
    σ14_mixed::S
    ϵ14_mixed::E
    weight_14::W
end

function Base.zero(::Type{LennardJones14{S, E, W}}) where {S, E, W}
    return LennardJones14(zero(S), zero(E), zero(W))
end

Base.zero(l::LennardJones14) = zero(typeof(l))

function Base.:+(l1::LennardJones14, l2::LennardJones14)
    return LennardJones14(
        l1.σ14_mixed + l2.σ14_mixed,
        l1.ϵ14_mixed + l2.ϵ14_mixed,
        l1.weight_14 + l2.weight_14,
    )
end

parameter_prefix(::LennardJones14, inter_type) = "inter_LJ14_$(inter_type)_"
parameter_fields(::Type{<:LennardJones14}) =
    ((:σ14_mixed, "σ14"), (:ϵ14_mixed, "ϵ14"), (:weight_14, "weight_14"))

@inline function force(inter::LennardJones14, coords_i, coords_l, boundary, args...)
    σ2 = inter.σ14_mixed ^ 2
    dr = vector(coords_i, coords_l, boundary)
    r2 = sum(abs2, dr)
    six_term = (σ2 / r2) ^ 3
    fl = inter.weight_14 * (24 * inter.ϵ14_mixed / r2) * (2 * six_term ^ 2 - six_term) * dr
    fi = -fl
    return SpecificForce2Atoms(fi, fl)
end

@inline function potential_energy(inter::LennardJones14, coords_i, coords_l, boundary, args...)
    σ2 = inter.σ14_mixed ^ 2
    r2 = sum(abs2, vector(coords_i, coords_l, boundary))
    six_term = (σ2 / r2) ^ 3
    return inter.weight_14 * 4 * inter.ϵ14_mixed * (six_term ^ 2 - six_term)
end

@doc raw"""
    LennardJones14Scaled(; σ14_mixed, ϵ14_mixed, weight_14, λ_mixing=Molly.MinimumMixing(),
                         scheduler=Molly.DefaultLambdaScheduler())

The 1-4 Lennard-Jones interaction of a pair of atoms scaled by λ without a soft core, the λ
version of [`LennardJones14`](@ref), which [`AbsoluteFESystem`](@ref) and
[`RelativeFESystem`](@ref) convert to this type with `lj_softcore=:scaled`.

Force fields that give the 1-4 pairs their own σ and ϵ, such as CHARMM, keep them in a
[`LennardJones14`](@ref) list rather than in the pairwise Lennard-Jones. The energy and the force
are those of [`Molly.LennardJonesScaled`](@ref) with the σ and ϵ of the pair, weighted by `weight_14`,
and the pair is coupled like any other Lennard-Jones pair of the alchemical system.
"""
@kwdef struct LennardJones14Scaled{S, E, W, LM, SCH}
    σ14_mixed::S
    ϵ14_mixed::E
    weight_14::W
    λ_mixing::LM = MinimumMixing()
    scheduler::SCH = DefaultLambdaScheduler()
end

parameter_prefix(::LennardJones14Scaled, inter_type) = "inter_LJ14_$(inter_type)_"
parameter_fields(::Type{<:LennardJones14Scaled}) = parameter_fields(LennardJones14)

function Base.zero(lj::LennardJones14Scaled)
    return LennardJones14Scaled(zero.(lj.σ14_mixed), zero.(lj.ϵ14_mixed), zero(lj.weight_14),
                                lj.λ_mixing, lj.scheduler)
end

function Base.:+(l1::LennardJones14Scaled, l2::LennardJones14Scaled)
    return LennardJones14Scaled(
        l1.σ14_mixed .+ l2.σ14_mixed,
        l1.ϵ14_mixed .+ l2.ϵ14_mixed,
        l1.weight_14 + l2.weight_14,
        l1.λ_mixing,
        l1.scheduler,
    )
end

function to_lambda_function(inter::LennardJones14, ::ScaledSoftCore; λ_mixing=MinimumMixing(),
                            scheduler=DefaultLambdaScheduler(), args...)
    return LennardJones14Scaled(σ14_mixed=inter.σ14_mixed, ϵ14_mixed=inter.ϵ14_mixed,
                                weight_14=inter.weight_14, λ_mixing=λ_mixing, scheduler=scheduler)
end

function to_lambda_function_single(interA::LennardJones14, interB::Nothing, ::ScaledSoftCore;
                                   λ_mixing=MinimumMixing(), scheduler=DefaultLambdaScheduler())
    return LennardJones14Scaled(σ14_mixed=(interA.σ14_mixed, interA.σ14_mixed),
                                ϵ14_mixed=(interA.ϵ14_mixed, interA.ϵ14_mixed),
                                weight_14=interA.weight_14, λ_mixing=λ_mixing, scheduler=scheduler)
end

function to_lambda_function_single(interA::Nothing, interB::LennardJones14, ::ScaledSoftCore;
                                   λ_mixing=MinimumMixing(), scheduler=DefaultLambdaScheduler())
    return LennardJones14Scaled(σ14_mixed=(interB.σ14_mixed, interB.σ14_mixed),
                                ϵ14_mixed=(zero(interB.ϵ14_mixed), interB.ϵ14_mixed),
                                weight_14=interB.weight_14, λ_mixing=λ_mixing, scheduler=scheduler)
end

function update_lambda_function(existing_lambda::LennardJones14Scaled, interB::LennardJones14)
    return LennardJones14Scaled(σ14_mixed=(existing_lambda.σ14_mixed[1], interB.σ14_mixed),
                                ϵ14_mixed=(existing_lambda.ϵ14_mixed[1], interB.ϵ14_mixed),
                                weight_14=existing_lambda.weight_14,
                                λ_mixing=existing_lambda.λ_mixing,
                                scheduler=existing_lambda.scheduler)
end

@inline function force(inter::LennardJones14Scaled, coords_i, coords_l, boundary, atom_i,
                       atom_l, force_units, args...)
    dr = vector(coords_i, coords_l, boundary)
    λ, λR, σ, ϵ = lj14_lambda_params(inter, atom_i, atom_l)
    r = norm(dr)
    if λ <= 0 || iszero_value(r)
        return SpecificForce2Atoms(zero_pairwise_force(dr, force_units),
                                   zero_pairwise_force(dr, force_units))
    end

    six_term = (σ^2 / r^2) ^ 3
    fl = λ * inter.weight_14 * (24 * ϵ / r^2) * (2 * six_term ^ 2 - six_term) * dr
    return SpecificForce2Atoms(-fl, fl)
end

@inline function potential_energy(inter::LennardJones14Scaled, coords_i, coords_l, boundary,
                                  atom_i, atom_l, energy_units, args...)
    dr = vector(coords_i, coords_l, boundary)
    λ, λR, σ, ϵ = lj14_lambda_params(inter, atom_i, atom_l)
    r = norm(dr)
    if λ <= 0 || iszero_value(r)
        return zero_pairwise_energy(dr, energy_units)
    end

    six_term = (σ^2 / r^2) ^ 3
    return λ * inter.weight_14 * 4 * ϵ * (six_term ^ 2 - six_term)
end

@doc raw"""
    LennardJones14SoftCoreBeutler(; σ14_mixed, ϵ14_mixed, weight_14, α=0.5,
                                  λ_mixing=Molly.MinimumMixing(),
                                  scheduler=Molly.DefaultLambdaScheduler())

The 1-4 Lennard-Jones interaction of a pair of atoms with a Beutler soft core, the λ version of
[`LennardJones14`](@ref), which [`AbsoluteFESystem`](@ref) and [`RelativeFESystem`](@ref)
convert to this type with `lj_softcore=:beutler`.

Force fields that give the 1-4 pairs their own σ and ϵ, such as CHARMM, keep them in a
[`LennardJones14`](@ref) list rather than in the pairwise Lennard-Jones. The energy and the force
are those of [`LennardJonesSoftCoreBeutler`](@ref) with the σ and ϵ of the pair, weighted by
`weight_14`, and the pair is coupled like any other Lennard-Jones pair of the alchemical system.
"""
@kwdef struct LennardJones14SoftCoreBeutler{S, E, W, A, LM, SCH}
    σ14_mixed::S
    ϵ14_mixed::E
    weight_14::W
    α::A = 0.5
    λ_mixing::LM = MinimumMixing()
    scheduler::SCH = DefaultLambdaScheduler()
end

parameter_prefix(::LennardJones14SoftCoreBeutler, inter_type) = "inter_LJ14_$(inter_type)_"
parameter_fields(::Type{<:LennardJones14SoftCoreBeutler}) = parameter_fields(LennardJones14)

function Base.zero(lj::LennardJones14SoftCoreBeutler)
    return LennardJones14SoftCoreBeutler(zero.(lj.σ14_mixed), zero.(lj.ϵ14_mixed),
                                         zero(lj.weight_14), zero(lj.α), lj.λ_mixing, lj.scheduler)
end

function Base.:+(l1::LennardJones14SoftCoreBeutler, l2::LennardJones14SoftCoreBeutler)
    return LennardJones14SoftCoreBeutler(
        l1.σ14_mixed .+ l2.σ14_mixed,
        l1.ϵ14_mixed .+ l2.ϵ14_mixed,
        l1.weight_14 + l2.weight_14,
        l1.α + l2.α,
        l1.λ_mixing,
        l1.scheduler,
    )
end

function to_lambda_function(inter::LennardJones14, ::BeutlerSoftCore; α=0.5, λ_mixing=MinimumMixing(),
                            scheduler=DefaultLambdaScheduler(), float_type=Float32, args...)
    return LennardJones14SoftCoreBeutler(σ14_mixed=inter.σ14_mixed, ϵ14_mixed=inter.ϵ14_mixed,
                                         weight_14=inter.weight_14, α=float_type(α),
                                         λ_mixing=λ_mixing, scheduler=scheduler)
end

function to_lambda_function_single(interA::LennardJones14, interB::Nothing, ::BeutlerSoftCore;
                                   α=0.5, λ_mixing=MinimumMixing(),
                                   scheduler=DefaultLambdaScheduler())
    return LennardJones14SoftCoreBeutler(σ14_mixed=(interA.σ14_mixed, interA.σ14_mixed),
                                         ϵ14_mixed=(interA.ϵ14_mixed, interA.ϵ14_mixed),
                                         weight_14=interA.weight_14,
                                         α=convert(typeof(ustrip(interA.σ14_mixed)), α),
                                         λ_mixing=λ_mixing, scheduler=scheduler)
end

function to_lambda_function_single(interA::Nothing, interB::LennardJones14, ::BeutlerSoftCore;
                                   α=0.5, λ_mixing=MinimumMixing(),
                                   scheduler=DefaultLambdaScheduler())
    return LennardJones14SoftCoreBeutler(σ14_mixed=(interB.σ14_mixed, interB.σ14_mixed),
                                         ϵ14_mixed=(zero(interB.ϵ14_mixed), interB.ϵ14_mixed),
                                         weight_14=interB.weight_14,
                                         α=convert(typeof(ustrip(interB.σ14_mixed)), α),
                                         λ_mixing=λ_mixing, scheduler=scheduler)
end

function update_lambda_function(existing_lambda::LennardJones14SoftCoreBeutler,
                                interB::LennardJones14)
    return LennardJones14SoftCoreBeutler(σ14_mixed=(existing_lambda.σ14_mixed[1], interB.σ14_mixed),
                                         ϵ14_mixed=(existing_lambda.ϵ14_mixed[1], interB.ϵ14_mixed),
                                         weight_14=existing_lambda.weight_14, α=existing_lambda.α,
                                         λ_mixing=existing_lambda.λ_mixing,
                                         scheduler=existing_lambda.scheduler)
end

@inline function force(inter::LennardJones14SoftCoreBeutler, coords_i, coords_l, boundary, atom_i,
                       atom_l, force_units, args...)
    dr = vector(coords_i, coords_l, boundary)
    λ, λR, σ, ϵ = lj14_lambda_params(inter, atom_i, atom_l)
    r = norm(dr)
    if λ <= 0 || iszero_value(r)
        return SpecificForce2Atoms(zero_pairwise_force(dr, force_units),
                                   zero_pairwise_force(dr, force_units))
    end

    if λ >= 1 && λR >= 1
        six_term = (σ^2 / r^2) ^ 3
        fl = inter.weight_14 * (24 * ϵ / r^2) * (2 * six_term ^ 2 - six_term) * dr
    else
        σ6 = σ^6
        C6 = 4 * ϵ * σ6
        C12 = C6 * σ6
        σ6_shift = inter.α * (1 - λ * λR) * σ6
        R = sqrt(cbrt(σ6_shift + r^6))
        R6 = R^6
        f = λ * (((12 * C12) / (R6 * R6 * R)) - ((6 * C6) / (R6 * R))) * ((r / R)^5)
        fl = inter.weight_14 * (f / r) * dr
    end
    return SpecificForce2Atoms(-fl, fl)
end

@inline function potential_energy(inter::LennardJones14SoftCoreBeutler, coords_i, coords_l,
                                  boundary, atom_i, atom_l, energy_units, args...)
    dr = vector(coords_i, coords_l, boundary)
    λ, λR, σ, ϵ = lj14_lambda_params(inter, atom_i, atom_l)
    r = norm(dr)
    if λ <= 0 || iszero_value(r)
        return zero_pairwise_energy(dr, energy_units)
    end

    if λ >= 1 && λR >= 1
        six_term = (σ^2 / r^2) ^ 3
        return inter.weight_14 * 4 * ϵ * (six_term ^ 2 - six_term)
    else
        σ6 = σ^6
        C6 = 4 * ϵ * σ6
        C12 = C6 * σ6
        R6 = inter.α * (1 - λ * λR) * σ6 + r^6
        return inter.weight_14 * λ * ((C12 / (R6 * R6)) - (C6 / R6))
    end
end

@doc raw"""
    LennardJones14SoftCoreGapsys(; σ14_mixed, ϵ14_mixed, weight_14, α=0.85,
                                 λ_mixing=Molly.MinimumMixing(),
                                 scheduler=Molly.DefaultLambdaScheduler())

The 1-4 Lennard-Jones interaction of a pair of atoms with a Gapsys soft core, the λ version of
[`LennardJones14`](@ref), which [`AbsoluteFESystem`](@ref) and [`RelativeFESystem`](@ref)
convert to this type with `lj_softcore=:gapsys`.

Force fields that give the 1-4 pairs their own σ and ϵ, such as CHARMM, keep them in a
[`LennardJones14`](@ref) list rather than in the pairwise Lennard-Jones. The energy and the force
are those of [`LennardJonesSoftCoreGapsys`](@ref) with the σ and ϵ of the pair, weighted by
`weight_14`, and the pair is coupled like any other Lennard-Jones pair of the alchemical system.
"""
@kwdef struct LennardJones14SoftCoreGapsys{S, E, W, A, LM, SCH}
    σ14_mixed::S
    ϵ14_mixed::E
    weight_14::W
    α::A = 0.85
    λ_mixing::LM = MinimumMixing()
    scheduler::SCH = DefaultLambdaScheduler()
end

parameter_prefix(::LennardJones14SoftCoreGapsys, inter_type) = "inter_LJ14_$(inter_type)_"
parameter_fields(::Type{<:LennardJones14SoftCoreGapsys}) = parameter_fields(LennardJones14)

function Base.zero(lj::LennardJones14SoftCoreGapsys)
    return LennardJones14SoftCoreGapsys(zero.(lj.σ14_mixed), zero.(lj.ϵ14_mixed),
                                        zero(lj.weight_14), zero(lj.α), lj.λ_mixing, lj.scheduler)
end

function Base.:+(l1::LennardJones14SoftCoreGapsys, l2::LennardJones14SoftCoreGapsys)
    return LennardJones14SoftCoreGapsys(
        l1.σ14_mixed .+ l2.σ14_mixed,
        l1.ϵ14_mixed .+ l2.ϵ14_mixed,
        l1.weight_14 + l2.weight_14,
        l1.α + l2.α,
        l1.λ_mixing,
        l1.scheduler,
    )
end

function to_lambda_function(inter::LennardJones14, ::GapsysSoftCore; α=0.85, λ_mixing=MinimumMixing(),
                            scheduler=DefaultLambdaScheduler(), float_type=Float32, args...)
    return LennardJones14SoftCoreGapsys(σ14_mixed=inter.σ14_mixed, ϵ14_mixed=inter.ϵ14_mixed,
                                        weight_14=inter.weight_14, α=float_type(α),
                                        λ_mixing=λ_mixing, scheduler=scheduler)
end

function to_lambda_function_single(interA::LennardJones14, interB::Nothing, ::GapsysSoftCore;
                                   α=0.85, λ_mixing=MinimumMixing(),
                                   scheduler=DefaultLambdaScheduler())
    return LennardJones14SoftCoreGapsys(σ14_mixed=(interA.σ14_mixed, interA.σ14_mixed),
                                        ϵ14_mixed=(interA.ϵ14_mixed, interA.ϵ14_mixed),
                                        weight_14=interA.weight_14,
                                        α=convert(typeof(ustrip(interA.σ14_mixed)), α),
                                        λ_mixing=λ_mixing, scheduler=scheduler)
end

function to_lambda_function_single(interA::Nothing, interB::LennardJones14, ::GapsysSoftCore;
                                   α=0.85, λ_mixing=MinimumMixing(),
                                   scheduler=DefaultLambdaScheduler())
    return LennardJones14SoftCoreGapsys(σ14_mixed=(interB.σ14_mixed, interB.σ14_mixed),
                                        ϵ14_mixed=(zero(interB.ϵ14_mixed), interB.ϵ14_mixed),
                                        weight_14=interB.weight_14,
                                        α=convert(typeof(ustrip(interB.σ14_mixed)), α),
                                        λ_mixing=λ_mixing, scheduler=scheduler)
end

function update_lambda_function(existing_lambda::LennardJones14SoftCoreGapsys,
                                interB::LennardJones14)
    return LennardJones14SoftCoreGapsys(σ14_mixed=(existing_lambda.σ14_mixed[1], interB.σ14_mixed),
                                        ϵ14_mixed=(existing_lambda.ϵ14_mixed[1], interB.ϵ14_mixed),
                                        weight_14=existing_lambda.weight_14, α=existing_lambda.α,
                                        λ_mixing=existing_lambda.λ_mixing,
                                        scheduler=existing_lambda.scheduler)
end

@inline function force(inter::LennardJones14SoftCoreGapsys, coords_i, coords_l, boundary, atom_i,
                       atom_l, force_units, args...)
    dr = vector(coords_i, coords_l, boundary)
    λ, λR, σ, ϵ = lj14_lambda_params(inter, atom_i, atom_l)
    r = norm(dr)
    if λ <= 0 || iszero_value(r)
        return SpecificForce2Atoms(zero_pairwise_force(dr, force_units),
                                   zero_pairwise_force(dr, force_units))
    end

    if λ >= 1 && λR >= 1
        six_term = (σ^2 / r^2) ^ 3
        fl = inter.weight_14 * (24 * ϵ / r^2) * (2 * six_term ^ 2 - six_term) * dr
    else
        σ6 = σ^6
        C6 = 4 * ϵ * σ6
        C12 = C6 * σ6
        R = inter.α * sqrt(cbrt((26 * σ6 * (1 - λ * λR)) / 7))
        if r >= R
            r6 = r^6
            f = λ * (((12 * C12) / (r6 * r6 * r)) - ((6 * C6) / (r6 * r)))
        else
            invR = inv(R)
            invR2 = invR^2
            invR6 = invR^6
            f = λ * (((-156*C12*(invR6*invR6*invR2)) + (42*C6*(invR2*invR6)))*r +
                     (168*C12*(invR6*invR6*invR)) - (48*C6*(invR6*invR)))
        end
        fl = inter.weight_14 * (f / r) * dr
    end
    return SpecificForce2Atoms(-fl, fl)
end

@inline function potential_energy(inter::LennardJones14SoftCoreGapsys, coords_i, coords_l,
                                  boundary, atom_i, atom_l, energy_units, args...)
    dr = vector(coords_i, coords_l, boundary)
    λ, λR, σ, ϵ = lj14_lambda_params(inter, atom_i, atom_l)
    r = norm(dr)
    if λ <= 0 || iszero_value(r)
        return zero_pairwise_energy(dr, energy_units)
    end

    if λ >= 1 && λR >= 1
        six_term = (σ^2 / r^2) ^ 3
        return inter.weight_14 * 4 * ϵ * (six_term ^ 2 - six_term)
    else
        σ6 = σ^6
        C6 = 4 * ϵ * σ6
        C12 = C6 * σ6
        R = inter.α * sqrt(cbrt((26 * σ6 * (1 - λ * λR)) / 7))
        if r >= R
            r6 = r^6
            return inter.weight_14 * λ * ((C12 / (r6 * r6)) - (C6 / r6))
        else
            invR = inv(R)
            invR2 = invR^2
            invR6 = invR^6
            return inter.weight_14 * λ * (
                ((78*C12*(invR6*invR6*invR2)) - (21*C6*(invR2*invR6)))*(r^2) -
                ((168*C12*(invR6*invR6*invR)) - (48*C6*(invR6*invR)))*r +
                (91*C12*(invR6*invR6)) - (28*C6*(invR6)))
        end
    end
end

# λ, soft core coupling and σ/ϵ of a 1-4 pair, shared by the three soft cores above. It is a
#   Lennard-Jones pair of the alchemical system, so the role follows `intraLJ` and single topology
#   interpolates the end states, as for the pairwise soft cores
const LennardJones14λ = Union{LennardJones14SoftCoreBeutler, LennardJones14SoftCoreGapsys,
                              LennardJones14Scaled}

single_topology(inter::LennardJones14λ) = !inter.scheduler.dual

@inline function lj14_lambda_params(inter::LennardJones14λ, atom_i, atom_l)
    λ_glob = λ_mixing(inter.λ_mixing, (atom_i, atom_l))
    pair_role = mix_roles(inter.scheduler, (atom_i.alch_role, atom_l.alch_role); lj=true)
    λ, λR, λ_params = scale_sterics_dual(inter.scheduler, λ_glob, pair_role)
    return λ, λR, params_mixing(λ_params, inter.σ14_mixed), params_mixing(λ_params, inter.ϵ14_mixed)
end
