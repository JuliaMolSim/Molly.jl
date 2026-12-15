# Ewald summation with prolates (ESP), the maths is in prolate.jl and the mesh code is shared
#   with PME in ewald.jl

export
    ESP,
    SetupESP,
    CoulombProlate,
    ProlateExclusion

@public ProlateExclusionData, ESP_λ

#=
The split of ESP for the mesh: the split itself, for the constant energies, and ĉ, for the
convolution, see `MeshSpectrum`.
ĉ is fitted up to the largest |m| of the mesh with a margin. That |m| grows as the box
shrinks, so ĉ is fitted again when the box changes, see `check_mesh_box`, and is kept in a
`Ref` for that. A fit over a wider range has more terms, so the `Ref` allows any number,
at the cost of a dynamic dispatch per call. `checked_recip` is the reciprocal box at the
last check of the fit and `checked_lengths` are the box lengths at the last check of the
mesh. Copies of the interaction other than `deepcopy` share these `Ref`s, which is harmless
as a refit only widens the range of the fit.
=#
struct ProlateMeshSplit{S, T}
    split::S
    fourier::Base.RefValue{ProlateFourier{T}}
    checked_recip::Base.RefValue{SMatrix{3, 3, Float64, 9}}
    checked_lengths::Base.RefValue{SVector{3, Float64}}
end

prolate_mesh_split(split, fourier::ProlateFourier{T}, recip, lengths) where T =
    ProlateMeshSplit(split, Ref{ProlateFourier{T}}(fourier),
                     Ref(SMatrix{3, 3, Float64, 9}(recip)), Ref(SVector{3, Float64}(lengths)))

# Equal splits compute the same: ĉ is the transform of the split, and the `Ref`s only record
#   over which range it was fitted and at which box it was last checked, which a refit
#   widens without changing the function
Base.:(==)(a::ProlateMeshSplit, b::ProlateMeshSplit) = (a.split == b.split)
Base.hash(s::ProlateMeshSplit, h::UInt) = hash(s.split, h)

@doc raw"""
    ESP(dist_cutoff, atoms, boundary; error_tol=0.0005, width=nothing, ϵr=1.0,
        coulomb_const=Molly.coulomb_const, fixed_charges=true, mesh_dims=nothing,
        scheduler=Molly.DefaultLambdaScheduler(), float_type_high=Float64,
        n_threads=Threads.nthreads(), params=nothing)

Ewald summation with prolates (ESP) for long range electrostatics, implemented as an
AtomsCalculators.jl calculator.

ESP splits the Coulomb interaction with a prolate spheroidal wave function rather than the
error function of Ewald summation. At the same accuracy this needs a much coarser mesh than
[`PME`](@ref), typically 9 to 100 times fewer grid points, which makes the long range part
cheaper, especially at tight tolerances.

Should be used alongside the [`CoulombProlate`](@ref) pairwise interaction, which provides
the short range term, and the [`ProlateExclusion`](@ref) specific interaction, which
provides the exclusions for bonded atoms.
`dist_cutoff`, `error_tol`, `ϵr` and `coulomb_const` should match these interactions.
[`SetupESP`](@ref) provides ESP parameters when setting up a system from a file, and
sets up all three interactions.

`dist_cutoff` is the cutoff distance for short range interactions, beyond which the short
range term is exactly zero.
`error_tol` is the target relative RMS error of the electrostatic forces, which sets the
shape of the split, the width of the window that spreads charges onto the mesh and the mesh
size.
The width follows Table 2 of Liang et al. 2026 and the mesh is grown until their estimate of
the aliasing error, which is that of the potential, is below `error_tol`.
On dense biomolecular systems the force error stays below `error_tol`, for example 0.6 to
0.85 times it for a solvated protein at 1e-3 to 1e-4, but on sparse charge distributions it
can be 2 to 3 times `error_tol` at widths 5 and 6, which a wider `width` lowers.
In Float32, rounding limits the force error to about 5e-6.
`width` is the number of grid points covered by the window in each dimension, by default
5 for `error_tol` ≥ 5e-4 up to 8 for 1e-5.
`mesh_dims` gives the number of grid points in each dimension, overriding the value chosen
from `error_tol`; a mesh much finer than needed for the window width gives spurious
self-forces and a warning.
The window is cut off where it has fallen to about `error_tol`, so the mesh force on an atom
changes by a few `error_tol` when the atom crosses a grid plane.
`params`, an [`ESPParams`](@ref) from [`esp_params`](@ref), gives these parameters at once,
and passing the same one to [`CoulombProlate`](@ref) and [`ProlateExclusionData`](@ref)
makes the three use the same split; `error_tol`, `width` and `mesh_dims` then need not be
given, and throw an error if they differ from those of `params`.
`ϵr` is the relative permittivity and `coulomb_const` is the Coulomb constant.
`fixed_charges` should be set to `false` if the partial charges can change.
`scheduler` is a [`Molly.LambdaScheduler`](@ref) giving the charge scaling, as for [`PME`](@ref).
`float_type_high` is the float type used to sum the reciprocal space energy and the charges
for the constant self energy and neutralizing terms.
`n_threads` is used to pre-allocate memory on CPU and plan the FFTs.

The method is described in
[Liang et al. 2026](https://doi.org/10.1038/s41467-026-73232-8).

Only compatible with 3D systems.
Not compatible with infinite boundaries or Enzyme.jl gradients.
[`AbsoluteFESystem`](@ref) and [`RelativeFESystem`](@ref) convert it to [`ESP_λ`](@ref)
with the GROMACS schedulers, as they convert [`PME`](@ref) to [`PME_λ`](@ref).
The box may change, for example with a barostat. An error is thrown if it grows so much
that the mesh is too coarse for `error_tol`, and a warning is given if it shrinks so much
that the mesh is much finer than needed, in which case ESP should be set up again.
"""
const ESP = MeshEwald{T, D, K, S} where {T, D, K, S <: ProlateMeshSplit}

"""
    SetupESP(; error_tol=0.0005, coulomb_const=Molly.coulomb_const, mesh_dims=nothing,
             width=nothing)

Ewald summation with prolates parameters for setting up a system from a file, see [`ESP`](@ref).

For example `System("structure.pdb", ff; nonbonded_method=SetupESP())`.
"""
struct SetupESP{T, C, M, W} <: AbstractSetupEwald
    error_tol::T
    coulomb_const::C
    mesh_dims::M
    width::W
end

"""
    CoulombProlate(; dist_cutoff, error_tol=0.0005, ϵr=1, use_neighbors=true,
                   weight_special=1, coulomb_const=Molly.coulomb_const, params=nothing)

The short range electrostatic interaction of Ewald summation with prolates, see
[`ESP`](@ref).

The interaction is exactly zero beyond `dist_cutoff`.
The energy is continuous there, but the force drops from about 2 `error_tol` times the
Coulomb force to zero, which the mesh part of [`ESP`](@ref) compensates.
Special pairs interact with plain Coulomb scaled by `weight_special`, as they are removed
from the mesh by [`ProlateExclusion`](@ref).
`params`, an [`ESPParams`](@ref), gives the split in place of `error_tol`, see [`ESP`](@ref).
"""
struct CoulombProlate{T, D, E, W, C, S} <: PairwiseInteraction
    dist_cutoff::D
    error_tol::T
    ϵr::E
    use_neighbors::Bool
    weight_special::W
    coulomb_const::C
    split::S
end

"""
    ProlateExclusion()

Removes the reciprocal space interaction of [`ESP`](@ref) between excluded and special
pairs, the prolate counterpart of [`EwaldExclusion`](@ref).

The properties are stored once in the `data` field of the [`InteractionList2Atoms`](@ref)
with [`ProlateExclusionData`](@ref), which should match [`CoulombProlate`](@ref) and
[`ESP`](@ref).
"""
struct ProlateExclusion end

struct ProlateExclusionData{T, D, S, F, SCH, LM}
    dist_cutoff::D
    error_tol::T
    ϵr::T
    split::S
    coulomb_const::F
    f_div_ϵr::F
    scheduler::SCH
    λ_mixing::LM
end

# Whether a keyword argument given alongside `params` agrees with it, allowing for rounding
#   to a lower precision float type
matches_params(::Nothing, p) = true
matches_params(x::Number, p::Number) = isapprox(Float64(ustrip(x)), Float64(ustrip(p)); rtol=1e-6)
matches_params(x, p) = (x == p)

function check_esp_params(params, dist_cutoff; kwargs...)
    if !matches_params(dist_cutoff, params.dist_cutoff)
        throw(ArgumentError("dist_cutoff $dist_cutoff does not match the dist_cutoff " *
                            "$(params.dist_cutoff) of params"))
    end
    for (name, x) in pairs(kwargs)
        if !matches_params(x, getfield(params, name))
            throw(ArgumentError("$name $x does not match the $name " *
                                "$(getfield(params, name)) of params"))
        end
    end
    return params
end

# `error_tol` and the split, from `params` if given and from `error_tol` otherwise
function esp_error_tol_split(params, error_tol, dist_cutoff, ::Type{T}) where T
    if isnothing(params)
        tol = something(error_tol, default_ewald_error_tol)
        return tol, ProlateSplit(ProlateFunction(esp_shape(tol)), T)
    end
    check_esp_params(params, dist_cutoff; error_tol=error_tol)
    return params.error_tol, esp_params_split(params, T)
end

function CoulombProlate(; dist_cutoff, error_tol=nothing, ϵr=1, use_neighbors=true,
                        weight_special=1, coulomb_const=coulomb_const, params=nothing)
    T = typeof(ustrip(dist_cutoff))
    tol, s = esp_error_tol_split(params, error_tol, dist_cutoff, T)
    return CoulombProlate(dist_cutoff, T(tol), T(ϵr), use_neighbors, weight_special,
                          coulomb_const, s)
end

use_neighbors(inter::CoulombProlate) = inter.use_neighbors

required_atom_fields(::CoulombProlate) = (:charge,)

# t² clamped to the cutoff
@inline prolate_t2(r2, dist_cutoff) = min(r2 / dist_cutoff^2, one(r2 / dist_cutoff^2))

@inline function force(inter::CoulombProlate{T}, dr, atom_i, atom_j,
                       force_units=u"kJ * mol^-1 * nm^-1", special=false, args...) where T
    r2 = sum(abs2, dr)
    ke = inter.coulomb_const / inter.ϵr
    r = sqrt(r2)
    inv_r = inv(r)
    # inv(dist_cutoff) is hoisted out of the loop over pairs
    t = min(r * inv(inter.dist_cutoff), one(T))
    f = within_cutoff(ke * charge(atom_i) * charge(atom_j) * inv_r^3, r, inter.dist_cutoff)
    screening = muladd(t, split_h(inter.split, t * t), one(T))
    return (f * ifelse(special, oftype(screening, inter.weight_special), screening)) * dr
end

@inline function potential_energy(inter::CoulombProlate{T}, dr, atom_i, atom_j,
                                  energy_units=u"kJ * mol^-1", special=false, args...) where T
    r2 = sum(abs2, dr)
    ke = inter.coulomb_const / inter.ϵr
    r = sqrt(r2)
    pe = within_cutoff(ke * charge(atom_i) * charge(atom_j) * inv(r), r, inter.dist_cutoff)
    special && return pe * inter.weight_special
    t2 = prolate_t2(r2, inter.dist_cutoff)
    return pe * (one(T) - sqrt(t2) * split_g(inter.split, t2))
end

#=
The λ versions of `CoulombEwald` hold the split in place of the Ewald α, which gives the
screening of the prolate short-range interaction, s = 1 - t g(t) with t = r / r_c, and
-ds/dr = (g(t) + h(t)) / r_c, as s + r(-ds/dr) = 1 + t h(t) is the screening of the force.
=#
@inline function ewald_screen(split::ProlateSplit, r, inter)
    T = typeof(ustrip(inter.coulomb_const))
    t2 = prolate_t2(r^2, inter.dist_cutoff)
    g = split_g(split, t2)
    return one(T) - sqrt(t2) * g, (g + split_h(split, t2)) / inter.dist_cutoff
end

# The split is fixed, see `zero_screen`
zero_screen(split::ProlateSplit) = split
add_screen(split::ProlateSplit, ::ProlateSplit) = split

# The λ versions of CoulombProlate, which use the λ versions of CoulombEwald with the split,
#   with ϵr folded into the Coulomb constant as for CoulombEwald
function to_lambda_function(inter::CoulombProlate, ::ScaledSoftCore; λ_mixing=MinimumMixing(),
                            scheduler=DefaultLambdaScheduler(), args...)
    return CoulombEwaldScaled(inter.dist_cutoff, inter.error_tol, inter.use_neighbors,
                              λ_mixing, scheduler, inter.weight_special,
                              inter.coulomb_const / inter.ϵr, inter.split, false)
end

function to_lambda_function(inter::CoulombProlate, ::BeutlerSoftCore; α=0.3,
                            σ_mixing=LorentzMixing(), ϵ_mixing=GeometricMixing(),
                            λ_mixing=MinimumMixing(), scheduler=DefaultLambdaScheduler(),
                            float_type=Float32, args...)
    return CoulombSoftCoreBeutlerEwald(inter.dist_cutoff, inter.error_tol, float_type(α),
                                       inter.use_neighbors, σ_mixing, ϵ_mixing, λ_mixing,
                                       scheduler, inter.weight_special,
                                       inter.coulomb_const / inter.ϵr, inter.split, false)
end

function to_lambda_function(inter::CoulombProlate, ::GapsysSoftCore; α=0.3, σQ=1.0u"nm",
                            λ_mixing=MinimumMixing(), scheduler=DefaultLambdaScheduler(),
                            float_type=Float32, args...)
    return CoulombSoftCoreGapsysEwald(inter.dist_cutoff, inter.error_tol, float_type(α),
                                      softcore_σQ(σQ, inter.coulomb_const, float_type),
                                      inter.use_neighbors, λ_mixing, scheduler,
                                      inter.weight_special, inter.coulomb_const / inter.ϵr,
                                      inter.split, false)
end

Base.zero(::Type{ProlateExclusion}) = ProlateExclusion()
Base.zero(e::ProlateExclusion) = zero(typeof(e))
Base.:+(::ProlateExclusion, ::ProlateExclusion) = ProlateExclusion()

"""
    ProlateExclusionData(dist_cutoff; error_tol=0.0005, ϵr=1.0,
                         coulomb_const=Molly.coulomb_const, params=nothing)

The data of [`ProlateExclusion`](@ref) interactions, stored once in the `data` field of the
[`InteractionList2Atoms`](@ref).
`dist_cutoff`, `error_tol`, `ϵr` and `coulomb_const` should match [`CoulombProlate`](@ref)
and [`ESP`](@ref), and `params`, an [`ESPParams`](@ref), gives the split in place of
`error_tol`.
"""
function ProlateExclusionData(dist_cutoff; error_tol=nothing, ϵr=1.0,
                              coulomb_const=coulomb_const, scheduler=DefaultLambdaScheduler(),
                              λ_mix=MinimumMixing(), params=nothing)
    T = typeof(ustrip(dist_cutoff))
    tol, s = esp_error_tol_split(params, error_tol, dist_cutoff, T)
    f = ewald_coulomb_const(coulomb_const, dist_cutoff, T)
    ϵr_T = T(ϵr)
    return ProlateExclusionData(dist_cutoff, T(tol), ϵr_T, s, f, f / ϵr_T, scheduler, λ_mix)
end

to_device(x::ProlateExclusionData, ::Type{AT}) where AT = x

scales_charges(::ProlateExclusionData) = true

kspace_exclusion(::ESP) = ProlateExclusion()

kspace_exclusion_data(inter::ESP, ::Type{T}, scheduler) where T =
    ProlateExclusionData(T(inter.dist_cutoff); error_tol=inter.error_tol, ϵr=T(inter.ϵr),
                         coulomb_const=inter.coulomb_const, scheduler=scheduler)

is_kspace_exclusion(::Type{ProlateExclusion}) = true

# Removes the mesh term a(t) / r, which is 1 / r beyond the cutoff
@inline function force(::ProlateExclusion, coord_i, coord_j, boundary, atom_i, atom_j,
                       force_units, velocities_i, velocities_j, step_n,
                       data::ProlateExclusionData{T}) where T
    vec_ij = vector(coord_i, coord_j, boundary)
    r2 = sum(abs2, vec_ij)
    qq = ewald_pair_qq(data.scheduler, atom_i, atom_j, Val(T))
    inv_r = inv(sqrt(r2))
    t2 = prolate_t2(r2, data.dist_cutoff)
    # d/dr[a(t) / r] r = -t h(t)
    screening = ifelse(r2 < data.dist_cutoff^2, -sqrt(t2) * split_h(data.split, t2), one(T))
    F = (data.f_div_ϵr * qq * inv_r^3 * screening) * vec_ij
    return SpecificForce2Atoms(F, -F)
end

@inline function potential_energy(::ProlateExclusion, coord_i, coord_j, boundary, atom_i,
                                  atom_j, energy_units, velocities_i, velocities_j, step_n,
                                  data::ProlateExclusionData{T}) where T
    vec_ij = vector(coord_i, coord_j, boundary)
    r2 = sum(abs2, vec_ij)
    qq = ewald_pair_qq(data.scheduler, atom_i, atom_j, Val(T))
    rc = data.dist_cutoff
    # a(t) / r = g(t) / r_c is finite at r = 0
    if r2 < rc^2
        return -data.f_div_ϵr * qq * split_g(data.split, r2 / rc^2) / rc
    else
        return -data.f_div_ϵr * qq * inv(sqrt(r2))
    end
end

# The spectral factor ĉ(2π r_c |m|) of `recip_conv!`, with `scale` = (2π r_c)², see
#   `MeshSpectrum`
struct ProlateSpectrum{F, T} <: MeshSpectrum
    fourier::F
    scale::T
end

@inline function spectral_c_dc(s::ProlateSpectrum, m2)
    fourier, scale = s.fourier, s.scale
    ω2 = scale * m2
    inside = ω2 <= fourier.ω_max^2
    c, dc = fourier_ĉ_dĉ(fourier, min(ω2, fourier.ω_max^2))
    return ifelse(inside, c, zero(c)), ifelse(inside, dc * scale, zero(dc * scale))
end

# The weight of grid point j of an atom at fraction f and its derivative with respect to f,
#   the window being centred so that the placement matches the B-splines of PME
@inline function window_weight(win::ProlateWindow{T}, f, j) where T
    s = T(2) / win.width
    w, dw = window_w_dw(win, s * (f - (j - 1)) + one(T) - s)
    return w, s * dw
end

@inline function window_weights_inner!(θ, dθ, grid_fractions, win, i)
    P = win.width
    @inbounds for d in 1:3, j in 1:P
        θ[(d - 1) * P + j, i], dθ[(d - 1) * P + j, i] = window_weight(win, grid_fractions[d, i], j)
    end
    return θ, dθ
end

function update_window!(θ::Matrix, dθ, grid_fractions, win, n_threads)
    n_atoms = size(grid_fractions, 2)
    @maybe_threads (n_threads > 1) for chunk_i in 1:n_threads
        for i in chunk_i:n_threads:n_atoms
            window_weights_inner!(θ, dθ, grid_fractions, win, i)
        end
    end
    return θ, dθ
end

function update_window!(θ, dθ, grid_fractions, win, n_threads)
    backend = get_backend(parent(θ))
    kernel! = update_window_kernel!(backend, 128)
    launch_kernel!(kernel!, θ, dθ, grid_fractions, win; ndrange=size(grid_fractions, 2))
    return θ, dθ
end

@kernel function update_window_kernel!(θ, dθ, @Const(grid_fractions), win)
    i = @index(Global, Linear)
    if i <= size(grid_fractions, 2)
        window_weights_inner!(θ, dθ, grid_fractions, win, i)
    end
end

# |W(θ)|² of the window for the mesh indices of one dimension, in place of the B-spline moduli
function window_moduli(::Type{T}, ψw::ProlateFunction, width, n) where T
    return [T(window_fourier(ψw, width, 2π * (k <= n ÷ 2 ? k : k - n) / n)^2) for k in 0:(n - 1)]
end

#=
ĉ is fitted by a Chebyshev series up to the largest |k| of the mesh, its corners, times this
margin, and is zero beyond. The largest |k| grows as the box shrinks, so the margin lets the
box shrink by up to 20% in each direction before the fit is done again, which happens on
the host. That keeps refits rare under a barostat, at the cost of a few more terms in the
series.
=#
const esp_ω_margin = 1.25

function ESP(dist_cutoff, atoms, boundary; error_tol=nothing, width=nothing,
             ϵr=1.0, coulomb_const=coulomb_const, fixed_charges=true, mesh_dims=nothing,
             scheduler=DefaultLambdaScheduler(), float_type_high=Float64,
             grad_safe=false, n_threads::Integer=Threads.nthreads(), params=nothing)
    grad_safe && throw(ArgumentError("ESP does not support Enzyme gradients (grad_safe), use PME"))
    check_mesh_boundary(boundary, "ESP")
    T = typeof(ustrip(dist_cutoff))
    TH = float_type_high
    AT = array_type(atoms)
    n_atoms = length(atoms)
    if isnothing(params)
        params = esp_params(something(error_tol, default_ewald_error_tol), dist_cutoff,
                            boundary; width=width, mesh_dims=mesh_dims)
    else
        check_esp_params(params, dist_cutoff; error_tol=error_tol, width=width,
                         mesh_dims=mesh_dims)
    end
    if T == Float32 && params.error_tol < 5e-6
        @warn "ESP in Float32 reaches a relative force error of about 5e-6 at best, " *
              "error_tol $(params.error_tol) needs Float64" maxlog=1
    end
    P, mesh_dims = params.width, params.mesh_dims
    if any(<(P), mesh_dims)
        throw(ArgumentError("every entry of mesh_dims should be at least the window " *
                            "width ($P), found $(Tuple(mesh_dims))"))
    end
    ψ = ProlateFunction(params.c)
    ψw = ProlateFunction(params.c_window)
    split = esp_params_split(params, T)
    R, L = esp_box(boundary)
    fourier = ProlateFourier(ψ, esp_ω_max(ustrip(dist_cutoff), R, mesh_dims, esp_ω_margin), T)
    window = ProlateWindow(P, params.c_window, T)
    # The same layouts as for PME
    if AT <: AbstractGPUArray
        grid_indices = to_device(zeros(Int, n_atoms, 3), AT)
        grid_fractions = to_device(zeros(T, n_atoms, 3), AT)
        window_θ = to_device(zeros(T, n_atoms, P * 3), AT)
    else
        grid_indices = zeros(Int, 3, n_atoms)
        grid_fractions = zeros(T, 3, n_atoms)
        window_θ = zeros(T, P * 3, n_atoms)
    end
    window_dθ = zero(window_θ)
    charge_grid = to_device(zeros(T, mesh_dims[3], mesh_dims[2], mesh_dims[1]), AT)
    recip_grid = to_device(zeros(Complex{T}, mesh_dims[3] ÷ 2 + 1, mesh_dims[2], mesh_dims[1]),
                           AT)
    TE = ((AT <: AbstractGPUArray && default_float_type_high(AT, T) != Float64) ? T : TH)
    if AT <: AbstractGPUArray
        charge_grid_buffer = nothing
        recip_conv_buffer  = to_device(zeros(TE, size(recip_grid)), AT)
        virial_buffer      = to_device(zeros(T, 3, 3, n_virial_slots), AT)
    elseif n_threads > 1
        charge_grid_buffer = [zeros(T, size(charge_grid)) for _ in 1:n_spread_threads(n_threads)]
        recip_conv_buffer = zeros(TE, n_threads)
        virial_buffer = [zeros(T, 3, 3) for _ in 1:n_threads]
    else
        charge_grid_buffer = nothing
        recip_conv_buffer = zeros(TE, 1)
        virial_buffer = [zeros(T, 3, 3)]
    end
    pc_sum, pc_abs2_sum = (fixed_charges ? pme_charge_sums(atoms, scheduler, T, TH) :
                                           (nothing, nothing))
    # The tiled spreading needs a bound on the charges
    if AT <: AbstractGPUArray && fixed_charges && supports_tiled_spreading(get_backend(atoms))
        q_max = max_abs_charge(atoms, scheduler, T)
        # The backward transform writes to a grid of its own, so that the convolution can
        #   zero `charge_grid` for the next spreading
        potential_grid = zero(charge_grid)
    else
        q_max, potential_grid = nothing, nothing
    end
    fft_plan, bfft_plan = mesh_fft_plans(charge_grid, recip_grid, mesh_dims, n_threads)
    charge_grid .= zero(T)
    recip_grid .= zero(Complex{T})
    wm = ntuple(d -> to_device(window_moduli(T, ψw, P, mesh_dims[d]), AT), 3)
    return MeshEwald(dist_cutoff, T(params.error_tol), P, T(ϵr),
               ewald_coulomb_const(coulomb_const, dist_cutoff, T),
               prolate_mesh_split(split, fourier, R, L), window, mesh_dims, grid_indices,
               grid_fractions, window_θ, window_dθ, wm..., charge_grid, recip_grid,
               potential_grid, charge_grid_buffer, recip_conv_buffer, virial_buffer, pc_sum,
               pc_abs2_sum, fft_plan, bfft_plan, scheduler, false, q_max)
end

mesh_method_name(::ESP) = "ESP"

# ESP does not support gradients, so its split is kept in a zeroed interaction as the
#   window is
mesh_zero(s::ProlateMeshSplit) = s

mesh_constructor(::ESP) = ESP

# The parameters of an ESP for another box or float type, keeping its split, window and
#   mesh. The split is kept rather than found again from `error_tol`, which in Float32 is
#   rounded, so that all interactions share the same split
function mesh_params(m::ESP, dist_cutoff, boundary)
    p = esp_params(Float64(m.error_tol), dist_cutoff, boundary; width=m.order,
                   mesh_dims=m.mesh_dims, c_window=m.window.c)
    s = m.split.split
    return ESPParams(p.error_tol, p.dist_cutoff, s.c, p.c_window, p.width, p.mesh_dims, s)
end

mesh_conversion_kwargs(c, m::ESP) = (width=m.order,
    params=mesh_params(m, convert_component(c, m.dist_cutoff), c.boundary))

# The split is fitted again by the constructor for the new float type
converted_split(c, m_new, ::ESP) = m_new

# ĉ(2π r_c |m|), see `ProlateSpectrum`
mesh_spectrum(inter::ESP{T}) where T =
    ProlateSpectrum(inter.split.fourier[], T(2π)^2 * inter.dist_cutoff^2)

update_weights!(θ, dθ, grid_fractions, win::ProlateWindow, order, n_threads) =
    update_window!(θ, dθ, grid_fractions, win, n_threads)

# The neutralising background -π k r_c² m₂ Q² / V and the self energy -k χ(0) Σq² / 2 r_c,
#   where k is `f_h`
function mesh_constant_energies(s::ProlateMeshSplit, f_h, pc_sum, pc_abs2_sum, V_h, rc,
                                ::Type{TH}) where TH
    rc_h = TH(rc)
    charge_E = -f_h * TH(π) * rc_h^2 * TH(s.split.m2) * pc_sum^2 / V_h
    self_E = -f_h * pc_abs2_sum * TH(s.split.χ0) / (2 * rc_h)
    return charge_E, self_E
end

# The atom order of the tiled pairwise kernels, or `nothing` before there is one, which the
#   tiled spreading reads and so waits for, see `side_work_checkpoint!`
ewald_buffer_kwargs(::ESP, buffers) = (atom_order=tiled_atom_order(buffers),)
reads_atom_order(inter::ESP) = spreads_tiled(inter)

function tiled_atom_order(buffers)
    if isnothing(buffers) || !hasproperty(buffers, :reorder_seq) ||
            buffers.step_n_preprocessed == -1
        return nothing
    end
    return buffers.reorder_seq
end

# The relative change of a box length since the last check after which the mesh is checked
#   again, and the factor on `error_tol` above which the aliasing estimate is an error
#   (above `error_tol` itself there is a warning). The mesh is chosen with an estimate below
#   `error_tol`, which it passes once the box lengths have grown by about 3–9% and reaches
#   twice after 8–20%, for 6mrr and ApoA1 at tolerances from 5e-4 to 1e-5, far more than a
#   box fluctuates under a barostat.
const esp_box_check_change = 0.02
const esp_box_error_factor = 2

#=
On the host, before the mesh term: ĉ is fitted again when the largest |m| of the mesh has
passed the range of the fit, as when the box shrinks. After a larger change of the box the
aliasing estimate of the mesh is found again, which rises as the box grows, with a warning
when it is above `error_tol` and an error when it is well above, so that only a drastic
change of the box, rather than the fluctuations under a barostat, needs a new ESP.
=#
function check_mesh_box(inter::ESP{T}, boundary) where T
    s = inter.split
    R, L = esp_box(boundary)
    # The range of the fit depends on the angles of the box as well as on its lengths
    R == s.checked_recip[] && return nothing
    rc = Float64(ustrip(inter.dist_cutoff))
    ω = esp_ω_max(rc, R, inter.mesh_dims, 1.0)
    if ω > s.fourier[].ω_max
        s.fourier[] = ProlateFourier(ProlateFunction(s.split.c), ω * esp_ω_margin, T)
    end
    # The same estimate as `esp_params` chose the mesh with, so the thresholds are relative
    #   to the accuracy the mesh was set up for
    if maximum(abs.(L ./ s.checked_lengths[] .- 1)) > esp_box_check_change
        c, P, n = s.split.c, inter.order, inter.mesh_dims
        ε = esp_aliasing_error(c, inter.window.c, P, n, boundary, rc)
        if ε > esp_box_error_factor * inter.error_tol
            throw(ArgumentError("the box has grown so much since ESP was set up that the " *
                        "mesh $(Tuple(n)) is too coarse for error_tol $(inter.error_tol), " *
                        "with an aliasing estimate of $ε; set up the ESP interaction again " *
                        "for the new box"))
        elseif ε > inter.error_tol
            @warn "the box has grown since ESP was set up so that the aliasing estimate " *
                  "of the mesh $(Tuple(n)), $ε, is above error_tol $(inter.error_tol); " *
                  "set up the ESP interaction again for the new box to keep the accuracy" maxlog=1
        end
        n_min = esp_min_mesh(c, Float64(inter.error_tol), P, rc, L)
        if any(n .> 2 .* n_min)
            @warn "the box has shrunk so much since ESP was set up that the mesh " *
                  "$(Tuple(n)) gives spurious self-forces; set up the ESP interaction " *
                  "again for the new box" maxlog=1
        end
        s.checked_lengths[] = L
    end
    s.checked_recip[] = R
    return nothing
end

function SetupESP(; error_tol=default_ewald_error_tol, coulomb_const=coulomb_const,
                  mesh_dims=nothing, width=nothing)
    if error_tol <= zero(error_tol)
        throw(ArgumentError("error_tol must be greater than zero, found $error_tol"))
    end
    return SetupESP(error_tol, coulomb_const, mesh_dims, width)
end

function setup_coulomb_pairwise(se::SetupESP, dist_cutoff, weight_special, use_neighbors,
                                units, T)
    return CoulombProlate(
        dist_cutoff=T(dist_cutoff),
        error_tol=se.error_tol,
        use_neighbors=use_neighbors,
        weight_special=weight_special,
        coulomb_const=convert_setup_quantity(se.coulomb_const, units, T),
    )
end

function setup_coulomb_exclusion(se::SetupESP, dist_cutoff, units, T)
    data = ProlateExclusionData(T(dist_cutoff); error_tol=se.error_tol,
                coulomb_const=convert_setup_quantity(se.coulomb_const, units, T))
    return ProlateExclusion(), data
end

function setup_coulomb_general(se::SetupESP, atoms, boundary, dist_cutoff, n_threads,
                               grad_safe, units, T, TH)
    return ESP(T(dist_cutoff), atoms, boundary; error_tol=se.error_tol, width=se.width,
               coulomb_const=convert_setup_quantity(se.coulomb_const, units, T),
               mesh_dims=se.mesh_dims, float_type_high=TH, grad_safe=grad_safe,
               n_threads=n_threads)
end

@doc raw"""
    ESP_λ(dist_cutoff, atoms, boundary; error_tol=nothing, width=nothing, ϵr=1.0,
          coulomb_const=Molly.coulomb_const, fixed_charges=true, mesh_dims=nothing,
          scheduler=Molly.GROMACSLambdaABFEScheduler(), λ=0.0,
          n_threads=Threads.nthreads(), params=nothing)

Ewald summation with prolates (ESP) for an alchemical system, the λ version of
[`ESP`](@ref) that mixes the two end states as [`PME_λ`](@ref) does for [`PME`](@ref).

[`AbsoluteFESystem`](@ref) and [`RelativeFESystem`](@ref) convert an [`ESP`](@ref) to this
type when the scheduler is [`Molly.GROMACSLambdaABFEScheduler`](@ref) or
[`Molly.GROMACSLambdaRBFEScheduler`](@ref), with dual topology.
See [`PME_λ`](@ref) for how the end states are mixed and [`ESP`](@ref) for the other
arguments.
"""
const ESP_λ = MeshEwaldλ{T, M} where {T, M <: ESP}

function ESP_λ(dist_cutoff, atoms, boundary; error_tol=nothing, width=nothing, ϵr=1.0,
               coulomb_const=coulomb_const, fixed_charges=true, mesh_dims=nothing,
               scheduler=GROMACSLambdaABFEScheduler(dual=true), λ=0.0,
               n_threads::Integer=Threads.nthreads(), params=nothing)
    T = typeof(ustrip(dist_cutoff))
    return mesh_ewald_λ(scheduler, T(λ), atoms) do end_scheduler
        ESP(dist_cutoff, atoms, boundary; error_tol=error_tol, width=width, ϵr=ϵr,
            coulomb_const=coulomb_const, fixed_charges=fixed_charges, mesh_dims=mesh_dims,
            scheduler=end_scheduler, n_threads=n_threads, params=params)
    end
end
