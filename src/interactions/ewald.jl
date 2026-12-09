# Long range electrostatic summation methods
# Based on the OpenMM source code

export
    Ewald,
    SetupEwald,
    PME,
    SetupPME,
    EwaldExclusion

@public PME_λ

abstract type AbstractEwald end

concurrent_with_pairwise(::AbstractEwald) = true

const default_ewald_error_tol = 0.0005

AtomsCalculators.@generate_interface function AtomsCalculators.potential_energy(sys,
                                            inter::AbstractEwald;
                                            n_threads::Integer=Threads.nthreads(),
                                            kwargs...)
    pe = ewald_pe_forces!(nothing, nothing, sys, inter, Val(false), Val(true);
                          n_threads=n_threads)
    return pe
end

AtomsCalculators.@generate_interface function AtomsCalculators.forces!(fs,
                                            sys::System,
                                            inter::AbstractEwald;
                                            n_threads::Integer=Threads.nthreads(),
                                            buffers=nothing,
                                            needs_vir=false,
                                            kwargs...)
    vir = (needs_vir ? buffers.virial : nothing)
    ewald_pe_forces!(fs, vir, sys, inter, Val(needs_vir), Val(false); n_threads=n_threads,
                     buffers=buffers)
    return fs
end

AtomsCalculators.zero_forces(sys::System, ::AbstractEwald) = zero_forces(sys)

function AtomsCalculators.energy_forces!(fs::AbstractVector, # Required for disambiguation
                                         sys::System,
                                         inter::AbstractEwald;
                                         n_threads::Integer=Threads.nthreads(),
                                         kwargs...)
    pe = ewald_pe_forces!(fs, nothing, sys, inter, Val(false), Val(true); n_threads=n_threads)
    return (energy=pe, forces=fs)
end

function AtomsCalculators.energy_forces(sys::System,
                                        inter::AbstractEwald;
                                        n_threads::Integer=Threads.nthreads(),
                                        kwargs...)
    fs = zero_forces(sys)
    pe = ewald_pe_forces!(fs, nothing, sys, inter, Val(false), Val(true); n_threads=n_threads)
    return (energy=pe, forces=fs)
end

@inline function effective_charge(scheduler, atom::Atom, ::Val{T}) where T
    λ, λR, λ_params = scale_elec_dual(scheduler, T(atom.λ), atom.alch_role)
    return λ * params_mixing(λ_params, atom.charge)
end

@inline function effective_charge(scheduler, atom::Atom, ::Val{T}, global_λ) where T
    λ, λR, λ_params = scale_elec_dual(scheduler, T(global_λ), atom.alch_role)
    return λ * params_mixing(λ_params, atom.charge)
end

"""
    Ewald(dist_cutoff; error_tol=0.0005, ϵr=1.0, coulomb_const=Molly.coulomb_const,
          scheduler=Molly.DefaultLambdaScheduler())

Ewald summation for long range electrostatics implemented as an
AtomsCalculators.jl calculator.

Should be used alongside the [`CoulombEwald`](@ref) pairwise interaction,
which provides the short range term, and the [`EwaldExclusion`](@ref) specific
interaction, which provides the exclusions for bonded atoms.
`dist_cutoff`, `error_tol`, `ϵr` and `coulomb_const` should match these interactions.
[`SetupEwald`](@ref) provides Ewald parameters when setting up a system from a file.

`dist_cutoff` is the cutoff distance for short range interactions, `ϵr` is the relative
permittivity and `coulomb_const` is the Coulomb constant.
The charge of each atom is scaled by its electrostatic coupling, which `scheduler`, a
[`Molly.LambdaScheduler`](@ref), gives from the `λ` and alchemical role of the atom; this
has no effect for atoms that are not alchemical.
This algorithm is O(N^2) and in general [`PME`](@ref) should be used instead.
Only compatible with 3D systems and [`CubicBoundary`](@ref).
Not compatible with infinite boundaries.
Runs on the CPU, even for GPU systems.
"""
struct Ewald{T, D, C, SCH} <: AbstractEwald
    dist_cutoff::D
    error_tol::T
    ϵr::T
    coulomb_const::C
    scheduler::SCH
end

function ewald_coulomb_const(coulomb_const, dist_cutoff, ::Type{T}) where T
    if unit(dist_cutoff) == NoUnits
        return T(ustrip(coulomb_const))
    else
        return T(coulomb_const)
    end
end

function Ewald(dist_cutoff; error_tol=default_ewald_error_tol, ϵr=1.0,
               coulomb_const=coulomb_const, scheduler=DefaultLambdaScheduler())
    T = typeof(ustrip(dist_cutoff))
    return Ewald(dist_cutoff, T(error_tol), T(ϵr),
                 ewald_coulomb_const(coulomb_const, dist_cutoff, T), scheduler)
end

Base.zero(inter::Ewald{T, D, C}) where {T, D, C} = Ewald(zero(D), zero(T), zero(T), zero(C),
                                                         inter.scheduler)

function Base.:+(i1::Ewald, i2::Ewald)
    return Ewald(i1.dist_cutoff + i2.dist_cutoff, i1.error_tol + i2.error_tol, i1.ϵr + i2.ϵr,
                 i1.coulomb_const + i2.coulomb_const, i1.scheduler)
end

function ewald_error(αr::T, target, guess) where T
    t = guess * T(π) / αr
    return target - T(0.05) * sqrt(αr) * guess * exp(-t^2)
end

function find_zero(αr::T, target, initial_guess) where T
    guess = initial_guess
    x = ewald_error(αr, target, guess)
    if x > zero(T)
        while x > zero(T) && guess > 0
            guess -= 1
            x = ewald_error(αr, target, guess)
        end
        return guess + 1
    else
        while x < zero(T)
            guess += 1
            x = ewald_error(αr, target, guess)
        end
        return guess
    end
end

function ewald_params(side_length, α, error_tol)
    k = find_zero(α * side_length, error_tol, 10)
    if iszero(k % 2)
        k += 1
    end
    return k
end

function ewald_pe_forces!(Fs, vir, sys::System{3, <:Any, <:Any, TH}, inter::AbstractEwald,
                          ::Val{needs_vir}, ::Val{needs_pe}=Val(true);
                          n_threads::Integer=Threads.nthreads(),
                          buffers=nothing) where {TH, needs_vir, needs_pe}
    calculate_forces = !isnothing(Fs)
    return ewald_pe_forces!(Fs, vir, inter, sys.atoms, sys.coords, sys.boundary, sys.force_units,
                            sys.energy_units, Val(needs_vir), calculate_forces, Val(needs_pe),
                            Val(TH); n_threads=n_threads, ewald_buffer_kwargs(inter, buffers)...)
end

# Keyword arguments that an interaction takes from the buffers of the force calculation
ewald_buffer_kwargs(inter, buffers) = (;)

@inline sum_float_type(f, ::Type{T}, v::AbstractVector{T}) where {T} = sum(f, v)
@inline sum_float_type(f, ::Type{T}, v) where {T} = sum(f ∘ T, v)

# The Ewald sum shares its loop between the energy and the forces, so `needs_pe` is ignored
function ewald_pe_forces!(Fs, vir, inter::Ewald{T}, atoms, coords, boundary, force_units,
                          energy_units, ::Val{needs_vir}, calculate_forces=true, ::Val=Val(true),
                          ::Val{TH}=Val(Float64);
                          n_threads::Integer=Threads.nthreads()) where {T, TH, needs_vir}
    AT = array_type(atoms)
    n_atoms = length(atoms)
    atoms_cpu, coords_cpu = from_device(atoms), from_device(coords)
    dist_cutoff, error_tol = inter.dist_cutoff, inter.error_tol
    α = inv(dist_cutoff) * sqrt(-log(2 * error_tol))
    nrx, nry, nrz = ewald_params.(boundary.side_lengths, α, error_tol)
    kmax = maximum((nrx, nry, nrz))
    if kmax < 1
        error("kmax for Ewald summation is $kmax, should be at least 1")
    end
    partial_charges_cpu = [effective_charge(inter.scheduler, atom, Val(T)) for atom in atoms_cpu]
    V = volume(boundary)
    f = inter.coulomb_const / inter.ϵr
    if AT <: AbstractGPUArray && calculate_forces
        Fs_cpu = zeros(SVector{3, typeof(zero(T) * force_units)}, n_atoms)
    else
        Fs_cpu = Fs
    end

    recip_box_size = (2 * T(π)) ./ boundary.side_lengths
    eir = zeros(Complex{T}, kmax * n_atoms * 3)
    tab_xy = zeros(Complex{T}, n_atoms)
    tab_qxyz = zeros(Complex{T}, n_atoms)
    factor_ewald = -inv(4 * α^2)
    recip_coeff = f * 4 * T(π) / V
    reciprocal_space_E = zero(TH) * energy_units

    for i in 1:n_atoms
        for m in 1:3
            eir[3*(i-1) + m] = Complex(one(T), zero(T))
            eir[n_atoms*3 + 3*(i-1) + m] = Complex(cos(coords_cpu[i][m]*recip_box_size[m]),
                                                   sin(coords_cpu[i][m]*recip_box_size[m]))
        end
        for j in 2:(kmax-1)
            for m in 1:3
                eir[j*n_atoms*3 + 3*(i-1) + m] = eir[(j-1)*n_atoms*3 + 3*(i-1) + m] *
                                                        eir[n_atoms*3 + 3*(i-1) + m]
            end
        end
    end

    lowry = 0
    lowrz = 1
    for rx in 0:(nrx-1)
        kx = rx * recip_box_size[1]
        for ry in lowry:(nry-1)
            ky = ry * recip_box_size[2]
            if ry >= 0
                for n in 1:n_atoms
                    tab_xy[n] = eir[rx*n_atoms*3 + 3*(n-1) + 1] * eir[ry*n_atoms*3 + 3*(n-1) + 2]
                end
            else
                for n in 1:n_atoms
                    tab_xy[n] = eir[rx*n_atoms*3 + 3*(n-1) + 1] *
                                        conj(eir[-ry*n_atoms*3 + 3*(n-1) + 2])
                end
            end
            for rz in lowrz:(nrz-1)
                if rz >= 0
                    for n in 1:n_atoms
                        tab_qxyz[n] = partial_charges_cpu[n] * tab_xy[n] *
                                            eir[rz*n_atoms*3 + 3*(n-1) + 3]
                    end
                else
                    for n in 1:n_atoms
                        tab_qxyz[n] = partial_charges_cpu[n] * tab_xy[n] *
                                            conj(eir[-rz*n_atoms*3 + 3*(n-1) + 3])
                    end
                end
                cs = sum(real, tab_qxyz)
                ss = sum(imag, tab_qxyz)
                kz = rz * recip_box_size[3]
                k2 = kx * kx + ky * ky + kz * kz
                ak = exp(k2 * factor_ewald) / k2
                for n in 1:n_atoms
                    F = ak * (cs * imag(tab_qxyz[n]) - ss * real(tab_qxyz[n]))
                    if calculate_forces
                        Fs_cpu[n] += 2 .* recip_coeff .* F .* SVector(kx, ky, kz)
                    end
                end

                if needs_vir
                    Ek = recip_coeff * ak * (cs*cs + ss*ss) # E_k
                    invk2 = one(T)/k2
                    cfac  = 2*(one(T) + (-factor_ewald)*k2) * invk2 # 2*(1 + k^2/(4α^2))/k^2
                    gxx = 1 - cfac*kx*kx
                    gxy =   - cfac*kx*ky
                    gxz =   - cfac*kx*kz
                    gyy = 1 - cfac*ky*ky
                    gyz =   - cfac*ky*kz
                    gzz = 1 - cfac*kz*kz
                    vir .+= Ek .* SMatrix{3,3,T}(gxx,gxy,gxz, gxy,gyy,gyz, gxz,gyz,gzz)
                end

                reciprocal_space_E += recip_coeff * ak * (cs * cs + ss * ss)
                lowrz = 1 - nrz
            end
            lowry = 1 - nry
        end
    end

    f_h, α_h, V_h = TH(f), TH(α), TH(V)
    pc_sum      = sum_float_type(identity, TH, partial_charges_cpu)
    pc_abs2_sum = sum_float_type(abs2    , TH, partial_charges_cpu)
    charge_E = -f_h * TH(π) * pc_sum^2 / (2 * V_h * α_h^2)
    self_E = -f_h * pc_abs2_sum * α_h / sqrt(TH(π)) + charge_E
    total_E = reciprocal_space_E + self_E

    if needs_vir
        # Since charge_E = -A/V, affine box differentiation gives W = charge_E * I
        vir .+= charge_E .* I(3)
    end

    if calculate_forces && AT <: AbstractGPUArray
        Fs .+= to_device(Fs_cpu, AT)
    end
    return total_E
end

function Base.:(==)(a::Ewald, b::Ewald)
    return a.dist_cutoff   == b.dist_cutoff   &&
           a.error_tol     == b.error_tol     &&
           a.ϵr            == b.ϵr            &&
           a.coulomb_const == b.coulomb_const &&
           a.scheduler     == b.scheduler
end

function Base.hash(a::Ewald, h::UInt)
    v = hash(a.dist_cutoff, h)
    v = hash(a.error_tol, v)
    v = hash(a.ϵr, v)
    v = hash(a.coulomb_const, v)
    return hash(a.scheduler, v)
end

abstract type AbstractSetupEwald end

"""
    SetupEwald(; error_tol=0.0005, approximate_erfc=true,
               coulomb_const=138.93545764u"kJ * mol^-1 * nm")

Set up Ewald summation for long range electrostatics.

Passed to the [`System`](@ref) constructor from files, where it creates a [`Ewald`](@ref)
general interaction, a [`CoulombEwald`](@ref) pairwise interaction and a
[`EwaldExclusion`](@ref) specific interaction.

`error_tol` is the error tolerance for Ewald summation.
`approximate_erfc` determines whether to use a fast approximation to the erfc function.
"""
struct SetupEwald{T, C} <: AbstractSetupEwald
    error_tol::T
    approximate_erfc::Bool
    coulomb_const::C
end

function SetupEwald(; error_tol=default_ewald_error_tol, approximate_erfc::Bool=true,
                    coulomb_const=coulomb_const)
    if error_tol <= zero(error_tol)
        throw(ArgumentError("error_tol must be greater than zero, found $error_tol"))
    end
    return SetupEwald(error_tol, approximate_erfc, coulomb_const)
end

function setup_coulomb_pairwise(se::AbstractSetupEwald, dist_cutoff, weight_special,
                                use_neighbors, units, T)
    return CoulombEwald(
        dist_cutoff=T(dist_cutoff),
        error_tol=T(se.error_tol),
        use_neighbors=use_neighbors,
        weight_special=weight_special,
        coulomb_const=convert_setup_quantity(se.coulomb_const, units, T),
        approximate_erfc=se.approximate_erfc,
    )
end

# The specific interaction and its data that remove the mesh term of excluded and special pairs
function setup_coulomb_exclusion(se::AbstractSetupEwald, dist_cutoff, units, T)
    data = EwaldExclusionData(T(dist_cutoff); error_tol=T(se.error_tol),
                coulomb_const=convert_setup_quantity(se.coulomb_const, units, T))
    return EwaldExclusion(), data
end

function setup_coulomb_general(se::SetupEwald, atoms, boundary, dist_cutoff, n_threads,
                               grad_safe, units, T, TH)
    return Ewald(T(dist_cutoff); error_tol=T(se.error_tol),
                 coulomb_const=convert_setup_quantity(se.coulomb_const, units, T))
end

#=
The splits of the Coulomb interaction used by the mesh methods. `GaussianSplit` is that of
Ewald summation and PME, with splitting parameter `α`. A split gives the spectral factor of
the convolution, see `mesh_spectrum`, and the constant energies, see
`mesh_constant_energies`.
=#
struct GaussianSplit{A}
    α::A
end

Base.zero(s::GaussianSplit) = GaussianSplit(zero(s.α))

# The B-spline weights of PME, of order `order` of the mesh method
struct BSplines end

#=
A particle mesh method for the long range electrostatics, the type behind `PME` and `ESP`.
Each spreads the charges onto a mesh, convolves the mesh with the long range part of the
Coulomb interaction by FFT, and interpolates the potential back to the atoms.

The methods differ in two fields:
- `split`, how 1/r is split into a short range part, computed pairwise, and a long range
  part, computed on the mesh: `GaussianSplit` (erfc) for PME, the prolate split for ESP;
- `window`, the function that spreads a charge over `order` grid points in each dimension:
  `BSplines` for PME, `ProlateWindow` for ESP.
The rest is shared. `weights_θ` and `weights_dθ` hold the window weights of each atom and
their derivatives, and `moduli_x`, `moduli_y` and `moduli_z` the squared moduli of the
transform of the window on the mesh, which the convolution divides by.

Two fields are only used by the tiled spreading on the GPU, see `spreads_tiled`, and are
`nothing` otherwise: `q_max`, a bound on the charges that sets the fixed-point scale, and
`potential_grid`, a grid for the backward transform, so that the convolution can zero
`charge_grid` for the next spreading.
=#
struct MeshEwald{T, D, K, S, W, I, M, BM, C, RG, PG, CB, RB, VB, P, F, B, SCH, QM} <:
        AbstractEwald
    dist_cutoff::D
    error_tol::T
    order::Int
    ϵr::T
    coulomb_const::K
    split::S
    window::W
    mesh_dims::SVector{3, Int}
    grid_indices::I
    grid_fractions::M
    weights_θ::M
    weights_dθ::M
    moduli_x::BM
    moduli_y::BM
    moduli_z::BM
    charge_grid::C
    recip_grid::RG
    potential_grid::PG
    charge_grid_buffer::CB
    recip_conv_buffer::RB
    virial_buffer::VB
    pc_sum::P
    pc_abs2_sum::P
    fft_plan::F
    bfft_plan::B
    scheduler::SCH
    grad_safe::Bool
    q_max::QM
end

@doc raw"""
    PME(dist_cutoff, atoms, boundary; error_tol=0.0005, order=5,
        ϵr=1.0, coulomb_const=Molly.coulomb_const, fixed_charges=true, mesh_dims=nothing,
        scheduler=Molly.DefaultLambdaScheduler(), float_type_high=Float64,
        grad_safe=false, n_threads=Threads.nthreads())

Particle mesh Ewald (PME) summation for long range electrostatics implemented as an
AtomsCalculators.jl calculator.

Should be used alongside the [`CoulombEwald`](@ref) pairwise interaction,
which provides the short range term, and the [`EwaldExclusion`](@ref) specific
interaction, which provides the exclusions for bonded atoms.
`dist_cutoff`, `error_tol`, `ϵr` and `coulomb_const` should match these interactions.
[`SetupPME`](@ref) provides PME parameters when setting up a system from a file.

`dist_cutoff` is the cutoff distance for short range interactions.
The Ewald splitting parameter is
```math
\alpha = \frac{\sqrt{-\ln(2 \epsilon_{\mathrm{tol}})}}{r_c}
```
where ``r_c`` is `dist_cutoff` and ``\epsilon_{\mathrm{tol}}`` is `error_tol`.
`order` is the order of the B-spline interpolation onto the grid, `ϵr` is the relative
permittivity and `coulomb_const` is the Coulomb constant.
`fixed_charges` should be set to `false` if the partial charges can change,
for example when using a polarizable force field.
`mesh_dims` gives the number of grid points in each dimension, overriding the
value chosen from `error_tol`.
The charge of each atom is scaled by its electrostatic coupling, which `scheduler`, a
[`Molly.LambdaScheduler`](@ref), gives from the `λ` and alchemical role of the atom; this
has no effect for atoms that are not alchemical.
`float_type_high` is the float type used to sum the reciprocal space energy
and the charges for the constant self energy and neutralizing terms.
`grad_safe` should be set to `true` if gradients are going to be calculated
with Enzyme.jl.
`n_threads` is used to pre-allocate memory on CPU and plan the FFTs.

This implementation is based on the implementation in OpenMM, which
is based on the smooth PME algorithm from
[Essmann et al. 1995](https://doi.org/10.1063/1.470117).

Only compatible with 3D systems.
Not compatible with infinite boundaries.
"""
const PME = MeshEwald{T, D, K, S} where {T, D, K, S <: GaussianSplit}

# The charge is spread into one grid per thread and the grids are then summed, so past a
# certain number of threads the sum costs more than the extra parallelism is worth
n_spread_threads(n_threads) = min(n_threads, 16)

function pme_bspline_moduli(::Type{T}, order, mesh_dims) where {T}
    bsplines_moduli = (zeros(T, mesh_dims[1]), zeros(T, mesh_dims[2]), zeros(T, mesh_dims[3]))
    nmax = maximum(mesh_dims)
    data, ddata = zeros(T, order), zeros(T, order)
    bsplines_data = zeros(T, nmax)
    data[1] = one(T)
    for k in 3:(order-1)
        d = inv(k - one(T))
        data[k] = zero(T)
        for l in 1:(k-2)
            data[k-l] = d * (l * data[k-l-1] + (k-l) * data[k-l])
        end
        data[1] *= d
    end

    ddata[1] = -data[1]
    for k in 1:(order-1)
        ddata[k+1] = data[k] - data[k+1]
    end
    d = inv(order - one(T))
    data[order] = zero(T)

    for l in 1:(order-2)
        data[order-l] = d * (l * data[order-l-1] + (order-l) * data[order-l])
    end
    data[1] *= d

    for i in 1:order
        bsplines_data[i+1] = data[i]
    end

    for (d, ndata) in enumerate(mesh_dims)
        for i in 1:ndata
            sc, ss = zero(T), zero(T)
            for j in 1:ndata
                arg = 2 * T(π) * (i-1) * (j-1) / ndata
                sc += bsplines_data[j] * cos(arg)
                ss += bsplines_data[j] * sin(arg)
            end
            bsplines_moduli[d][i] = sc^2 + ss^2
        end
        for i in 1:ndata
            if bsplines_moduli[d][i] < T(1e-7)
                bsplines_moduli[d][i] = (bsplines_moduli[d][((i-2+ndata)%ndata)+1] +
                                         bsplines_moduli[d][(i%ndata)+1]) / 2
            end
        end
    end

    return bsplines_moduli
end

# The pairs (i, j), i < j, excluded from the reciprocal space sum, i.e. the pairs that are
#   not eligible or are special, in ascending order
# The eligible and special matrices can be dense or SparsePairMatrix and a missing matrix
#   means that every pair is eligible or that no pair is special
function find_excluded_pairs(eligible, special)
    ineligible = (isnothing(eligible) ? Tuple{Int32, Int32}[] : ineligible_pairs(eligible))
    specials   = (isnothing(special ) ? Tuple{Int32, Int32}[] : true_pairs(special))
    return normalize_pairs(vcat(ineligible, specials))
end

# The sum of the charges and of their squares, cached by a PME with fixed charges
function pme_charge_sums(atoms, scheduler, T, TH)
    partial_charges = [effective_charge(scheduler, atom, Val(T)) for atom in from_device(atoms)]
    return sum(TH, partial_charges), sum(abs2 ∘ TH, partial_charges)
end

# The largest magnitude of the charges, which sets the fixed-point scale of the tiled
#   spreading
max_abs_charge(atoms, scheduler, T) = maximum(atom -> abs(effective_charge(scheduler, atom, Val(T))),
                                              from_device(atoms); init=zero(T))

function update_charges(inter::MeshEwald, atoms)
    isnothing(inter.pc_sum) && return inter
    T = typeof(inter.error_tol)
    pc_sum, pc_abs2_sum = pme_charge_sums(atoms, inter.scheduler, T, typeof(inter.pc_sum))
    q_max = (isnothing(inter.q_max) ? nothing : max_abs_charge(atoms, inter.scheduler, T))
    return replace_fields(inter, (pc_sum=pc_sum, pc_abs2_sum=pc_abs2_sum, q_max=q_max))
end

function PME(dist_cutoff, atoms, boundary; error_tol=default_ewald_error_tol, order=5,
             ϵr=1.0, coulomb_const=coulomb_const, fixed_charges=true, mesh_dims=nothing,
             scheduler=DefaultLambdaScheduler(),
             float_type_high=Float64, grad_safe=false, n_threads::Integer=Threads.nthreads())
    check_mesh_boundary(boundary, "PME")
    T = typeof(ustrip(dist_cutoff))
    TH = float_type_high
    AT = array_type(atoms)
    n_atoms = length(atoms)
    error_tol_T = T(error_tol)
    α = inv(dist_cutoff) * sqrt(-log(2 * error_tol_T))
    if isnothing(mesh_dims)
        mesh_dims = pme_params.(box_sides(boundary), α, error_tol_T)
    else
        if length(mesh_dims) != 3
            throw(ArgumentError("mesh_dims should have 3 entries, one for each dimension, " *
                                "found $mesh_dims"))
        end
        mesh_dims = SVector{3, Int}(mesh_dims)
        if any(<(order), mesh_dims)
            throw(ArgumentError("every entry of mesh_dims should be at least the B-spline " *
                                "order ($order), found $(Tuple(mesh_dims))"))
        end
    end
    # The three B-spline dimensions are flattened into one axis to keep these 2D. The atom
    # index goes last on CPU, so that the values belonging to an atom share a cache line,
    # and first on GPU, so that neighboring threads touch neighboring elements. See
    # `atom_last`, which hides the difference from the code that uses them.
    if AT <: AbstractGPUArray
        grid_indices = to_device(zeros(Int, n_atoms, 3), AT)
        grid_fractions = to_device(zeros(T, n_atoms, 3), AT)
        bsplines_θ = to_device(zeros(T, n_atoms, order * 3), AT)
    else
        grid_indices = zeros(Int, 3, n_atoms)
        grid_fractions = zeros(T, 3, n_atoms)
        bsplines_θ = zeros(T, order * 3, n_atoms)
    end
    bsplines_dθ = zero(bsplines_θ)
    # Ordered z/y/x for better memory access. The charge grid is real, so a real to complex
    # transform is used, which halves the work of the FFTs and of everything else that
    # touches the reciprocal space grid.
    charge_grid = to_device(zeros(T, mesh_dims[3], mesh_dims[2], mesh_dims[1]), AT)
    recip_grid = to_device(zeros(Complex{T}, mesh_dims[3] ÷ 2 + 1, mesh_dims[2], mesh_dims[1]),
                           AT)

    bsplines_moduli = pme_bspline_moduli(T, order, mesh_dims)

    # The reciprocal space energy is summed in `float_type_high`, or in the float type of the
    #   system on devices without Float64 support
    TE = ((AT <: AbstractGPUArray && default_float_type_high(AT, T) != Float64) ? T : TH)
    if AT <: AbstractGPUArray
        # The charge is added to the real grid atomically, so no per-thread grid is needed
        charge_grid_buffer = nothing
        recip_conv_buffer  = to_device(zeros(TE, size(recip_grid)), AT)
        # The kernel adds to a slot of the virial chosen from the grid point, see
        #   `virial_slot`, and the slots are summed on the host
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

    if fixed_charges && !grad_safe
        pc_sum, pc_abs2_sum = pme_charge_sums(atoms, scheduler, T, TH)
    else
        pc_sum, pc_abs2_sum = nothing, nothing
    end

    fft_plan, bfft_plan = mesh_fft_plans(charge_grid, recip_grid, mesh_dims, n_threads)
    charge_grid .= zero(T) # Can be overwritten by FFTW.MEASURE
    recip_grid .= zero(Complex{T})

    bsm_x = to_device(bsplines_moduli[1], AT)
    bsm_y = to_device(bsplines_moduli[2], AT)
    bsm_z = to_device(bsplines_moduli[3], AT)

    return MeshEwald(dist_cutoff, error_tol_T, order, T(ϵr),
               ewald_coulomb_const(coulomb_const, dist_cutoff, T), GaussianSplit(α), BSplines(),
               mesh_dims, grid_indices, grid_fractions, bsplines_θ, bsplines_dθ, bsm_x, bsm_y,
               bsm_z, charge_grid, recip_grid, nothing, charge_grid_buffer, recip_conv_buffer,
               virial_buffer, pc_sum, pc_abs2_sum, fft_plan, bfft_plan, scheduler, grad_safe,
               nothing)
end

function check_mesh_boundary(boundary, name)
    if has_infinite_boundary(boundary)
        throw(ArgumentError("$name is not compatible with infinite boundaries"))
    end
    return boundary
end

# On the CPU the plans are measured, which can overwrite the grids
function mesh_fft_plans(charge_grid, recip_grid, mesh_dims, n_threads)
    if charge_grid isa AbstractGPUArray
        return plan_rfft(charge_grid), plan_brfft(recip_grid, mesh_dims[3])
    else
        return (plan_rfft(charge_grid, 1:3; flags=FFTW.MEASURE, num_threads=n_threads),
                plan_brfft(recip_grid, mesh_dims[3], 1:3; flags=FFTW.MEASURE,
                           num_threads=n_threads))
    end
end

Base.deepcopy_internal(m::MeshEwald, dict::IdDict) = deepcopy_registered(m, dict)

# The FFT plans hold handles to the grids, so they are made again for the copied grids
#   rather than copied
function Base.deepcopy(m::MeshEwald)
    names = fieldnames(typeof(m))
    nt = NamedTuple{names}(map(fn -> fn in (:fft_plan, :bfft_plan) ? nothing :
                                     deepcopy(getfield(m, fn)), names))
    n_thr = (m.charge_grid isa AbstractGPUArray ? 1 : Threads.nthreads())
    fft_plan, bfft_plan = mesh_fft_plans(nt.charge_grid, nt.recip_grid, m.mesh_dims, n_thr)
    return MeshEwald(merge(nt, (fft_plan=fft_plan, bfft_plan=bfft_plan))...)
end

# The shadow of the interaction for Enzyme.jl gradients: the values are zeroed, while the
#   sizes, plans and settings are kept
const mesh_kept_fields = (:order, :window, :mesh_dims, :fft_plan, :bfft_plan, :scheduler,
                          :grad_safe)

mesh_zero(x) = zero_or_nothing(x)
mesh_zero(x::Vector{<:AbstractArray}) = zero.(x) # The per-thread buffers on the CPU

function Base.zero(m::MeshEwald)
    names = fieldnames(typeof(m))
    return MeshEwald(map(fn -> fn in mesh_kept_fields ? getfield(m, fn) :
                               mesh_zero(getfield(m, fn)), names)...)
end

# Two interactions are equal if they compute the same thing, whatever is in their buffers
const mesh_compared_fields = (:dist_cutoff, :error_tol, :order, :ϵr, :coulomb_const, :split,
                              :window, :mesh_dims, :scheduler, :grad_safe)

Base.:(==)(a::MeshEwald, b::MeshEwald) =
    all(fn -> getfield(a, fn) == getfield(b, fn), mesh_compared_fields)

Base.hash(a::MeshEwald, h::UInt) =
    foldl((h, fn) -> hash(getfield(a, fn), h), mesh_compared_fields; init=h)

# Round up to the next size whose prime factors are all below 8
# FFT libraries only have fast paths for these sizes
function legal_fft_dim(minimum_size)
    n = minimum_size
    while true
        unfactored = n
        for factor in 2:7
            while unfactored > 1 && iszero(unfactored % factor)
                unfactored ÷= factor
            end
        end
        isone(unfactored) && return n
        n += 1
    end
end

function pme_params(side_length, α, error_tol::T) where T
    s = ceil(Int, 2α * side_length / (3 * error_tol^T(0.2)))
    return legal_fft_dim(max(s, 6))
end

@inline function grid_placement_inner!(grid_indices, grid_fractions, coords, recip_box,
                                       mesh_dims, i)
    @inbounds for d in 1:3
        t = sum(coords[i] .* SVector(recip_box[1][d], recip_box[2][d], recip_box[3][d]))
        t = (t - floor(t)) * mesh_dims[d]
        ti = floor(Int, t)
        grid_fractions[d, i] = t - ti
        # `t` is below the mesh length, so rounding is the only way `ti` can reach it and
        # the wrap can be done with a subtraction rather than an integer division
        grid_indices[d, i] = wrap_grid_index(ti, mesh_dims[d])
    end
    return grid_indices, grid_fractions
end

function grid_placement!(grid_indices::Matrix, grid_fractions, coords, recip_box, mesh_dims,
                         n_threads)
    @maybe_threads (n_threads > 1) for chunk_i in 1:n_threads
        for i in chunk_i:n_threads:length(coords)
            grid_placement_inner!(grid_indices, grid_fractions, coords, recip_box, mesh_dims, i)
        end
    end
    return grid_indices, grid_fractions
end

function grid_placement!(grid_indices, grid_fractions, coords, recip_box, mesh_dims, n_threads)
    # Allow Enzyme rule
    grid_placement_gpu!(grid_indices, grid_fractions, coords, recip_box, mesh_dims)
    return grid_indices, grid_fractions
end

function grid_placement_gpu!(grid_indices, grid_fractions, coords, recip_box, mesh_dims)
    backend = get_backend(parent(grid_indices))
    n_threads_gpu = 128
    kernel! = grid_placement_kernel!(backend, n_threads_gpu)
    launch_kernel!(kernel!, grid_indices, grid_fractions, coords, recip_box, mesh_dims;
                   ndrange=length(coords))
    return nothing
end

@kernel function grid_placement_kernel!(grid_indices, grid_fractions, @Const(coords),
                                        recip_box, mesh_dims)
    i = @index(Global, Linear)
    if i <= length(coords)
        grid_placement_inner!(grid_indices, grid_fractions, coords, recip_box, mesh_dims, i)
    end
end

@inline function update_bsplines_inner!(bsplines_θ::AbstractArray{T, 2}, bsplines_dθ,
                                        grid_fractions, order, i) where T
    @inbounds for j in 1:3
        o = (j - 1) * order
        dr = grid_fractions[j, i]
        bsplines_θ[o + order, i] = zero(T)
        bsplines_θ[o + 2, i]     = dr
        bsplines_θ[o + 1, i]     = 1 - dr
        for k in 3:(order-1)
            d = inv(k - one(T))
            bsplines_θ[o + k, i] = d * dr * bsplines_θ[o + k - 1, i]
            for l in 1:(k-2)
                bsplines_θ[o + k - l, i] = d * (
                        (dr + l) * bsplines_θ[o + k - l - 1, i] +
                        (k - l - dr) * bsplines_θ[o + k - l, i]
                    )
            end
            bsplines_θ[o + 1, i] *= d * (1 - dr)
        end

        bsplines_dθ[o + 1, i] = -bsplines_θ[o + 1, i]
        for k in 1:(order-1)
            bsplines_dθ[o + k + 1, i] = bsplines_θ[o + k, i] - bsplines_θ[o + k + 1, i]
        end
        d = inv(order - one(T))
        bsplines_θ[o + order, i] = d * dr * bsplines_θ[o + order - 1, i]
        for l in 1:(order-2)
            bsplines_θ[o + order - l, i] = d * (
                    (dr + l) * bsplines_θ[o + order - l - 1, i] +
                    (order - l - dr) * bsplines_θ[o + order - l, i]
                )
        end
        bsplines_θ[o + 1, i] *= d * (1 - dr)
    end
    return bsplines_θ, bsplines_dθ
end

function update_bsplines!(bsplines_θ::Matrix, bsplines_dθ, grid_fractions, order,
                          n_threads)
    n_atoms = size(grid_fractions, 2)
    @maybe_threads (n_threads > 1) for chunk_i in 1:n_threads
        for i in chunk_i:n_threads:n_atoms
            update_bsplines_inner!(bsplines_θ, bsplines_dθ, grid_fractions,
                                   order, i)
        end
    end
    return bsplines_θ, bsplines_dθ
end

function update_bsplines!(bsplines_θ, bsplines_dθ, grid_fractions, order,
                          n_threads)
    # Allow Enzyme rule
    update_bsplines_gpu!(bsplines_θ, bsplines_dθ, grid_fractions, order)
    return bsplines_θ, bsplines_dθ
end

function update_bsplines_gpu!(bsplines_θ, bsplines_dθ, grid_fractions, order)
    n_atoms = size(grid_fractions, 2)
    backend = get_backend(parent(bsplines_θ))
    n_threads_gpu = 128
    kernel! = update_bsplines_kernel!(backend, n_threads_gpu)
    launch_kernel!(kernel!, bsplines_θ, bsplines_dθ, grid_fractions, order; ndrange=n_atoms)
    return nothing
end

@kernel function update_bsplines_kernel!(bsplines_θ, bsplines_dθ, @Const(grid_fractions),
                                         order)
    i = @index(Global, Linear)
    n_atoms = size(grid_fractions, 2)
    if i <= n_atoms
        update_bsplines_inner!(bsplines_θ, bsplines_dθ, grid_fractions, order, i)
    end
end

# CPU case, each thread has its own grid so the addition does not have to be atomic
@inline function add_charge_grid!(charge_grid, li, cb, ::Val{false})
    @inbounds charge_grid[li] += cb
    return charge_grid
end

# GPU case, where all the threads share one grid
@inline function add_charge_grid!(charge_grid, li, cb, ::Val{true})
    @inbounds Atomix.@atomic :monotonic charge_grid[li] += cb
    return charge_grid
end

# The per-atom B-spline and grid index arrays are stored atom index last on CPU and atom
# index first on GPU, see the `PME` constructor. Transposing the GPU arrays lets both be
# indexed as [value, atom] everywhere else.
@inline atom_last(A::Matrix) = A
@inline atom_last(A) = transpose(A)

# A grid index is only ever one mesh length past the end, so it can be wrapped with a
# subtraction rather than a modulo, and the strides of the outer loops hoisted out
@inline function wrap_grid_index(index, mesh_dim)
    return index - ifelse(index >= mesh_dim, mesh_dim, zero(index))
end

@inline function spread_charge_inner!(charge_grid, grid_indices, bsplines_θ,
                              mesh_dims, order, atoms, scheduler, i, ::Val{T},
                              ::Val{atomic}, skip_zero::Bool=false) where {T, atomic}
    q = effective_charge(scheduler, atoms[i], Val(T))
    # Uncharged atoms, such as the oxygen of 4-site water models, add nothing to the grid
    skip_zero && iszero(q) && return charge_grid
    nx, ny, nz = mesh_dims[1], mesh_dims[2], mesh_dims[3]
    @inbounds x0index, y0index, z0index = grid_indices[1, i], grid_indices[2, i], grid_indices[3, i]
    @inbounds for ix in 0:(order-1)
        xbase = wrap_grid_index(x0index + ix, nx) * ny * nz
        θx = bsplines_θ[ix+1, i]
        qx = q * θx
        for iy in 0:(order-1)
            ybase = xbase + wrap_grid_index(y0index + iy, ny) * nz
            θy = bsplines_θ[order+iy+1, i]
            qxy = qx * θy
            for iz in 0:(order-1)
                zindex = wrap_grid_index(z0index + iz, nz)
                θz = bsplines_θ[2*order+iz+1, i]
                cb = qxy * θz
                add_charge_grid!(charge_grid, ybase + zindex + 1, cb, Val(atomic))
            end
        end
    end
    return charge_grid
end

# GPU version, one thread per (atom, z slice) pair. `order` threads cooperate on each
# atom, which gives `order` times the parallelism of one thread per atom and makes the
# threads of an atom write neighboring grid points, as in the OpenMM implementation
@inline function spread_charge_slice!(charge_grid, grid_indices, bsplines_θ, mesh_dims, order,
                                      atoms, scheduler, i, iz, ::Val{T}) where T
    q = effective_charge(scheduler, atoms[i], Val(T))
    # Uncharged atoms, such as the oxygen of 4-site water models, add nothing to the grid; the
    #   reverse rule of the Enzyme extension does not differentiate this function
    iszero(q) && return charge_grid
    nx, ny, nz = mesh_dims[1], mesh_dims[2], mesh_dims[3]
    @inbounds begin
        x0index, y0index, z0index = grid_indices[1, i], grid_indices[2, i], grid_indices[3, i]
        zindex = wrap_grid_index(z0index + iz, nz)
        qz = q * bsplines_θ[2*order+iz+1, i]
        for ix in 0:(order-1)
            xbase = wrap_grid_index(x0index + ix, nx) * ny * nz
            qzx = qz * bsplines_θ[ix+1, i]
            for iy in 0:(order-1)
                ybase = xbase + wrap_grid_index(y0index + iy, ny) * nz
                cb = qzx * bsplines_θ[order+iy+1, i]
                add_charge_grid!(charge_grid, ybase + zindex + 1, cb, Val(true))
            end
        end
    end
    return charge_grid
end

#=
With `skip_zero` uncharged atoms are skipped, which is only done when the calculation does
not have to be differentiable with Enzyme, since the gradient with respect to a charge of
zero is not zero.
=#
function spread_charge!(charge_grid::Array{T, 3}, buffer, grid_indices, bsplines_θ,
                        mesh_dims, order, atoms, scheduler, n_threads,
                        skip_zero::Bool=false) where T
    if n_threads == 1
        charge_grid .= zero(T)
        for i in eachindex(atoms)
            spread_charge_inner!(charge_grid, grid_indices, bsplines_θ, mesh_dims,
                                 order, atoms, scheduler, i, Val(T), Val(false), skip_zero)
        end
        return charge_grid
    end
    Threads.@threads for chunk_i in 1:n_threads
        buffer[chunk_i] .= zero(T)
        for i in chunk_i:n_threads:length(atoms)
            spread_charge_inner!(buffer[chunk_i], grid_indices, bsplines_θ,
                                 mesh_dims, order, atoms, scheduler, i, Val(T), Val(false),
                                 skip_zero)
        end
    end
    return reduce_charge_grids!(charge_grid, buffer, Val(n_threads))
end

# Sum the per-thread grids in one parallel pass, as reduce_force_chunks! does for the
# forces, rather than one serial pass over the whole grid per thread. The number of grids
# is a type parameter so that the inner sum can be unrolled.
function reduce_charge_grids!(charge_grid::Array{T, 3}, buffer,
                              ::Val{n_threads}) where {T, n_threads}
    n_grid = length(charge_grid)
    @inbounds Threads.@threads for chunk_i in 1:n_threads
        for li in (((chunk_i - 1) * n_grid) ÷ n_threads + 1):((chunk_i * n_grid) ÷ n_threads)
            c = zero(T)
            for ci in 1:n_threads
                c += buffer[ci][li]
            end
            charge_grid[li] = c
        end
    end
    return charge_grid
end

function spread_charge!(charge_grid::AbstractArray{T, 3}, buffer, grid_indices,
                        bsplines_θ, mesh_dims, order, atoms, scheduler, n_threads,
                        skip_zero::Bool=false) where T
    # Allow Enzyme rule
    spread_charge_gpu!(charge_grid, grid_indices, bsplines_θ, mesh_dims, order, atoms,
                       scheduler, Val(T))
    return charge_grid
end

function spread_charge_gpu!(charge_grid, grid_indices, bsplines_θ, mesh_dims, order, atoms,
                            scheduler, ::Val{T}) where T
    backend = get_backend(charge_grid)
    n_threads_gpu = 128
    kernel! = spread_charge_kernel!(backend, n_threads_gpu)
    fill!(charge_grid, zero(T))
    launch_kernel!(kernel!, charge_grid, grid_indices, bsplines_θ, mesh_dims, Val(order),
                   atoms, scheduler, Val(T); ndrange=length(atoms)*order)
    return nothing
end

# The atom and slice of a thread of the spreading and interpolation kernels, which have
#   `order` threads for each atom, found with a 32-bit division by a constant
@inline function pme_thread_atom_slice(ti, ::Val{order}) where order
    t = (ti - 1) % Int32
    i = t ÷ Int32(order)
    return Int(i) + 1, Int(t - i * Int32(order))
end

# The grid placement and B-spline coefficients are calculated by one kernel on the GPU,
#   rather than by a kernel each, unless the calculation has to be differentiable with
#   Enzyme, which has rules for the separate kernels
fuse_pme_spread(inter, coords) = is_on_gpu(coords) && !inter.grad_safe

#=
The grid point below an atom along each dimension and the fraction of the way to the next
one, as `grid_placement_inner!` stores them. The fraction is converted to the float type
`T` of the arrays it would be stored in, so that the values are the same.
=#
@inline function grid_placement_atom(c, recip_box, mesh_dims, ::Type{T}) where T
    return ntuple(Val(3)) do d
        t = sum(c .* SVector(recip_box[1][d], recip_box[2][d], recip_box[3][d]))
        t = (t - floor(t)) * mesh_dims[d]
        ti = floor(Int, t)
        (convert(T, t - ti), wrap_grid_index(ti, mesh_dims[d]))
    end
end

#=
The B-spline coefficients and their derivatives for one dimension, the same values that
`update_bsplines_inner!` stores, calculated in registers.
=#
@inline function bspline_coefficients(dr::T, ::Val{order}) where {T, order}
    θ = MVector{order, T}(undef)
    dθ = MVector{order, T}(undef)
    @inbounds begin
        θ[order] = zero(T)
        θ[2] = dr
        θ[1] = 1 - dr
        for k in 3:(order-1)
            d = inv(k - one(T))
            θ[k] = d * dr * θ[k - 1]
            for l in 1:(k-2)
                θ[k - l] = d * ((dr + l) * θ[k - l - 1] + (k - l - dr) * θ[k - l])
            end
            θ[1] *= d * (1 - dr)
        end
        dθ[1] = -θ[1]
        for k in 1:(order-1)
            dθ[k + 1] = θ[k] - θ[k + 1]
        end
        d = inv(order - one(T))
        θ[order] = d * dr * θ[order - 1]
        for l in 1:(order-2)
            θ[order - l] = d * ((dr + l) * θ[order - l - 1] + (order - l - dr) * θ[order - l])
        end
        θ[1] *= d * (1 - dr)
    end
    return SVector(θ), SVector(dθ)
end

#=
`grid_placement!` and `update_bsplines!` in one kernel on the GPU, with the same results,
one thread per atom with the B-spline recursion in registers. The charge is then spread
by `spread_charge_gpu!`. Spreading in the same kernel, with each of the threads of an atom
calculating its coefficients, took longer than the two kernels.
=#
function place_bsplines_gpu!(grid_indices, grid_fractions, bsplines_θ, bsplines_dθ, coords,
                             recip_box, mesh_dims, order)
    backend = get_backend(parent(grid_indices))
    kernel! = place_bsplines_kernel!(backend, 128)
    launch_kernel!(kernel!, grid_indices, grid_fractions, bsplines_θ, bsplines_dθ, coords,
                   recip_box, mesh_dims, Val(order); ndrange=length(coords))
    return nothing
end

@kernel inbounds=true function place_bsplines_kernel!(grid_indices, grid_fractions,
                        bsplines_θ, bsplines_dθ, @Const(coords), recip_box, mesh_dims,
                        ::Val{order}) where order
    i = @index(Global, Linear)
    if i <= length(coords)
        TF = eltype(grid_fractions)
        placement = grid_placement_atom(coords[i], recip_box, mesh_dims, TF)
        # Each dimension separately rather than in a loop over the tuple, which would be
        #   kept in local memory to index it
        place_bsplines_dim!(grid_indices, grid_fractions, bsplines_θ, bsplines_dθ,
                            placement[1], i, 1, Val(order))
        place_bsplines_dim!(grid_indices, grid_fractions, bsplines_θ, bsplines_dθ,
                            placement[2], i, 2, Val(order))
        place_bsplines_dim!(grid_indices, grid_fractions, bsplines_θ, bsplines_dθ,
                            placement[3], i, 3, Val(order))
    end
end

@inline function place_bsplines_dim!(grid_indices, grid_fractions, bsplines_θ, bsplines_dθ,
                                     (f, g), i, d, ::Val{order}) where order
    @inbounds begin
        grid_indices[d, i] = g
        grid_fractions[d, i] = f
        θ, dθ = bspline_coefficients(f, Val(order))
        o = (d - 1) * order
        for k in 1:order
            bsplines_θ[o + k, i] = θ[k]
            bsplines_dθ[o + k, i] = dθ[k]
        end
    end
    return nothing
end

@kernel function spread_charge_kernel!(charge_grid_real, @Const(grid_indices), @Const(bsplines_θ),
                                       mesh_dims, ::Val{order}, atoms, scheduler,
                                       ::Val{T}) where {order, T}
    ti = @index(Global, Linear)
    if ti <= length(atoms)*order
        i, iz = pme_thread_atom_slice(ti, Val(order))
        spread_charge_slice!(charge_grid_real, grid_indices, bsplines_θ, mesh_dims, order, atoms,
                             scheduler, i, iz, Val(T))
    end
end

# Spreads blocks of atoms, in the spatial order `order` (`nothing` for the atom order), into
#   an Int32 fixed-point tile in shared memory and adds the tile to the mesh. Blocks that do
#   not fit add to the mesh directly.
function spread_charge_tiled!(charge_grid, order, mesh_dims, P, atoms, scheduler, ::Val{T},
                              window, coords, recip_box; q_max, zero_grid::Bool=true,
                              n_atoms_block::Integer=128, n_threads::Integer=512) where T
    zero_grid && fill!(charge_grid, zero(T))
    tile_max = min(8192, spread_tile_fit(P, n_atoms_block, T))
    kernel! = spread_tiled_kernel!(get_backend(charge_grid), n_threads)
    n_blocks = cld(length(atoms), n_atoms_block)
    S = spread_tile_scale(T, q_max, n_atoms_block)
    launch_kernel!(kernel!, charge_grid, order, SVector{3, Int32}(mesh_dims), Val(P), atoms,
                   scheduler, Val(T), Val(Int(n_threads)), Val(Int(n_atoms_block)),
                   Val(Int(tile_max)), S, window, coords, recip_box;
                   ndrange=n_blocks * n_threads)
    return charge_grid
end

#=
The largest tile, a multiple of 1024 Int32 points (4096 bytes), that fits in 48 KB of shared
memory with the other shared arrays of `spread_tiled_kernel!`. 48 KB is the most a CUDA
kernel can allocate statically, and AMD GPUs have 64 KB. Each atom of a block takes
3 × width window weights, three fractions and a charge, of type `T`, and three Int32
offsets; the bounding box takes six Int32. The caller caps the tile at 8192 points, so that
zeroing and adding it stay short.
=#
spread_tile_fit(width, n_atoms_block, ::Type{T}) where T =
    1024 * ((48 * 1024 - n_atoms_block * (sizeof(T) * (3 * width + 4) + 12) - 24) ÷ 4096)

#=
Whether a backend runs `spread_tiled_kernel!`, which uses 48 KB of shared memory and Int32
atomics on it, including minimum and maximum. Metal has 32 KB of threadgroup memory, so it
uses the general spreading.
=#
supports_tiled_spreading(backend) = true

# A power of two leaving room for `n_atoms_block` atoms of charge `q_max` on one grid point,
#   as the window weights are at most one
spread_tile_scale(::Type{T}, q_max, n_atoms_block) where T =
    T(exp2(floor(log2(typemax(Int32) / (2 * n_atoms_block * max(q_max, 1e-3))))))

# The offset of a grid index from a reference one, in [-n/2, n/2)
@inline function grid_offset(g, g0, n)
    o = g - g0
    h = n >> 1
    o = ifelse(o >= h, o - n, o)
    return ifelse(o < -h, o + n, o)
end

# The atom at position k of the spreading, from the order of the tiled pairwise kernels,
#   which is stored as Int32, or the atom order. Widened to `Int` like the other indices
@inline atom_at(::Nothing, k) = k
@inline atom_at(order, k) = Int(@inbounds order[k])

@inline grid_wrap(g, n) = ifelse(g >= n, g - n, ifelse(g < 0, g + n, g))

# A grid index wrapped onto the mesh from any distance, as the reference point, the offset
#   from it and the position in the window or the tile can together exceed one mesh length
@inline function grid_mod(g, n)
    r = rem(g, n)
    return ifelse(r < 0, r + n, r)
end

#=
Where the mesh kernels take the placement of an atom on the mesh and its weights from:
`StoredWeights()` reads them from the per-atom arrays filled before the kernel, such as the
B-splines of PME, and a window, such as the `ProlateWindow` of ESP, has the kernel compute
them from the coordinates.
=#
struct StoredWeights end

# A weight and its derivative for the interpolation, from the per-atom arrays or, with a
#   window, from shared memory
@inline interp_weight(::StoredWeights, θ, dθ, θs, dθs, k, a, c) = (@inbounds (θ[c, k], dθ[c, k]))
@inline interp_weight(window, θ, dθ, θs, dθs, k, a, c) = (@inbounds (θs[a, c], dθs[a, c]))

# The grid point below the atom at position p (atom i) in each dimension and the fraction
#   to the next, from `grid_indices` without a window and from the coordinates with one
@inline function mesh_placement(::StoredWeights, grid_indices, coords, recip_box, mesh_dims, p, i,
                                ::Type{T}) where T
    return ((Int32(grid_indices[1, p]), Int32(grid_indices[2, p]), Int32(grid_indices[3, p])),
            (zero(T), zero(T), zero(T)))
end

@inline function mesh_placement(window, grid_indices, coords, recip_box, mesh_dims, p, i,
                                ::Type{T}) where T
    pl = grid_placement_atom(coords[i], recip_box, mesh_dims, T)
    return ((Int32(pl[1][2]), Int32(pl[2][2]), Int32(pl[3][2])), (pl[1][1], pl[2][1], pl[3][1]))
end

#=
One workgroup of B threads per block of A atoms, which are consecutive in the spatial order,
so that their windows overlap and cover a small box of grid points. In five phases, each
over all threads with a `@synchronize` between them:
1. the placement of each atom relative to the first atom of the block, and its charge;
2. the window weights of each atom in each dimension, into shared memory;
3. the bounding box of the offsets, which with the window width is the size of the tile;
4. each (atom, x, y) row of P points is added to the tile in fixed point, or, if the tile
   does not fit in shared memory, to the mesh directly;
5. the nonzero points of the tile are added to the mesh.
The fixed point makes the additions in shared memory exact and fast; `S` leaves room for A
atoms on one point.
=#
@kernel inbounds=true function spread_tiled_kernel!(charge_grid, order, mesh_dims,
                        ::Val{P}, atoms, scheduler, ::Val{T}, ::Val{B}, ::Val{A}, ::Val{TILE},
                        S, window, coords, recip_box) where {P, T, B, A, TILE}
    tid = @index(Local, Linear)
    bid = @index(Group, Linear)
    tile = @localmem Int32 (TILE,)
    bbox = @localmem Int32 (6,) # Minimum and maximum offsets in x, y and z
    offs = @localmem Int32 (A, 3)
    charges = @localmem T (A,)
    θs = @localmem T (A, 3 * P)
    fracs = @localmem T (A, 3)
    first_k = (bid - 1) * A
    n_here = min(A, length(atoms) - first_k)
    nx, ny, nz = mesh_dims[1], mesh_dims[2], mesh_dims[3]
    # Offsets are relative to the first atom of the block, so the periodic wrap does not matter
    (g0x, g0y, g0z), _ = mesh_placement(window, nothing, coords, recip_box, mesh_dims,
                                        first_k + 1, atom_at(order, first_k + 1), T)
    if tid <= 6
        bbox[tid] = Int32(0)
    end
    # 1. Placement and charge of each atom
    for t in tid:B:A
        # Missing atoms of the last block stand in for its first atom with no charge
        i = atom_at(order, t <= n_here ? first_k + t : first_k + 1)
        (pgx, pgy, pgz), (pfx, pfy, pfz) = mesh_placement(window, nothing, coords, recip_box,
                                                          mesh_dims, 0, i, T)
        fracs[t, 1] = pfx; fracs[t, 2] = pfy; fracs[t, 3] = pfz
        offs[t, 1] = grid_offset(pgx, g0x, nx)
        offs[t, 2] = grid_offset(pgy, g0y, ny)
        offs[t, 3] = grid_offset(pgz, g0z, nz)
        charges[t] = t <= n_here ? effective_charge(scheduler, atoms[i], Val(T)) : zero(T)
    end
    @synchronize()
    # 2. Window weights, one work item per atom, dimension and window point
    for w in tid:B:(A * 3 * P)
        sa = (w - 1) % A + 1
        sc = (w - 1) ÷ A + 1
        sd = (sc - 1) ÷ P + 1
        θs[sa, sc] = first(window_weight(window, fracs[sa, sd], sc - (sd - 1) * P))
    end
    # 3. Bounding box of the offsets
    for t in tid:B:A, d in 1:3
        Atomix.@atomic :monotonic bbox[d] min offs[t, d]
        Atomix.@atomic :monotonic bbox[d + 3] max offs[t, d]
    end
    @synchronize()
    lox, loy, loz = bbox[1], bbox[2], bbox[3]
    ex = Int(bbox[4] - lox) + P
    ey = Int(bbox[5] - loy) + P
    ez = Int(bbox[6] - loz) + P
    n_tile = ex * ey * ez
    use_tile = n_tile <= TILE
    if use_tile
        for c in tid:B:n_tile
            tile[c] = Int32(0)
        end
    end
    @synchronize()
    # 4. Spreading, one work item per (atom, x, y) row of grid points, z innermost
    for w in tid:B:(A * P * P)
        w0 = w - 1
        iy = w0 % P
        r = w0 ÷ P
        ix = r % P
        a = r ÷ P + 1
        q = charges[a]
        if !iszero(q)
            qxy = q * θs[a, ix + 1] * θs[a, P + iy + 1]
            ox, oy, oz = offs[a, 1], offs[a, 2], offs[a, 3]
            if use_tile
                c = ((Int(ox - lox) + ix) * ey + Int(oy - loy) + iy) * ez + Int(oz - loz) + 1
                qs = qxy * S
                for iz in 0:(P - 1)
                    # Rounded to the nearest fixed-point value, which `S` keeps in the
                    #   range of Int32
                    v = round(Int32, qs * θs[a, 2 * P + iz + 1])
                    Atomix.@atomic :monotonic tile[c + iz] += v
                end
            else
                gx = grid_mod(g0x + ox + Int32(ix), nx)
                gy = grid_mod(g0y + oy + Int32(iy), ny)
                base = (Int(gx) * ny + gy) * nz
                # In [0, nz), so one wrap is enough once the window position is added
                gz0 = grid_mod(g0z + oz, nz)
                for iz in 0:(P - 1)
                    gz = grid_wrap(gz0 + Int32(iz), nz)
                    Atomix.@atomic :monotonic charge_grid[base + gz + 1] += qxy * θs[a, 2 * P + iz + 1]
                end
            end
        end
    end
    @synchronize()
    # 5. The tile is added to the mesh
    if use_tile
        inv_S = inv(S)
        for c in tid:B:n_tile
            vi = tile[c]
            if !iszero(vi)
                c0 = c - 1
                lz = c0 % ez
                r = c0 ÷ ez
                ly = r % ey
                lx = r ÷ ey
                gx = grid_mod(g0x + lox + Int32(lx), nx)
                gy = grid_mod(g0y + loy + Int32(ly), ny)
                gz = grid_mod(g0z + loz + Int32(lz), nz)
                Atomix.@atomic :monotonic charge_grid[(Int(gx) * ny + gy) * nz + gz + 1] += T(vi) * inv_S
            end
        end
    end
end

#=
The Fourier side of the split of the Coulomb interaction between the pairwise and the mesh
terms, which gives the factor c(m²) of each mode in `recip_conv!` and dc/d(m²) for the
virial through `spectral_c_dc`. `GaussianSpectrum` is that of PME, exp(-π² m² / α²).
=#
abstract type MeshSpectrum end

struct GaussianSpectrum{F} <: MeshSpectrum
    factor::F # π² / α²
end

GaussianSpectrum(α, ::Type{T}) where T = GaussianSpectrum(T(π)^2 / α^2)

@inline function spectral_c_dc(s::GaussianSpectrum, m2)
    c = exp(-s.factor * m2)
    return c, -s.factor * c
end

@inline function recip_conv_terms(bsm_x, bsm_y, bsm_z, recip_box, mesh_dims, energy_units,
                                  f_div_ϵr, spectrum, boxfactor, kx, ky, kz, ::Val{T}) where {T}
    nx, ny, nz = mesh_dims
    maxkx, maxky, maxkz = T(0.5)*(nx+1), T(0.5)*(ny+1), T(0.5)*(nz+1)
    # The real to complex transform only keeps the modes with kz up to nz/2, and each of
    # them stands for both k and -k of the full mesh apart from the two, or one when nz is
    # odd, that are their own conjugate
    weight = (iszero(kz) || 2*kz == nz ? one(T) : T(2))
    @inbounds begin
        mx = (kx < maxkx ? kx : kx - nx)
        mhx = mx * recip_box[1][1]
        bx = boxfactor * bsm_x[kx+1]
        my = (ky < maxky ? ky : ky - ny)
        mhy = mx * recip_box[2][1] + my * recip_box[2][2]
        by = bsm_y[ky+1]
        mz = (kz < maxkz ? kz : kz - nz)
        mhz = mx * recip_box[3][1] + my * recip_box[3][2] + mz * recip_box[3][3]
        m2 = mhx^2 + mhy^2 + mhz^2
        bz = bsm_z[kz+1]
        denom = m2 * bx * by * bz
        c, _ = spectral_c_dc(spectrum, m2)
        eterm = f_div_ϵr * c / denom
        eterm_nou = ustrip(energy_units, eterm)
    end
    return weight, eterm, eterm_nou, mhx, mhy, mhz, m2, denom
end

@inline function recip_conv_inner!(vir_nou, recip_grid::AbstractArray{Complex{T}, 3}, bsm_x,
                           bsm_y, bsm_z, recip_box, mesh_dims, energy_units, f_div_ϵr, spectrum,
                           boxfactor, kx, ky, kz, ::Val{needs_vir},
                           ::Val{atomic}, slot=1) where {T, needs_vir, atomic}
    if iszero(kx) && iszero(ky) && iszero(kz)
        # Zeroed, as the weights of a window other than B-splines need not sum to a constant
        @inbounds recip_grid[1, 1, 1] = zero(Complex{T})
        return zero(T) * energy_units
    end
    weight, eterm, eterm_nou, mhx, mhy, mhz, m2, denom = recip_conv_terms(bsm_x, bsm_y,
                bsm_z, recip_box, mesh_dims, energy_units, f_div_ϵr, spectrum, boxfactor,
                kx, ky, kz, Val(T))
    @inbounds begin
        d1, d2 = reim(recip_grid[kz+1, ky+1, kx+1])
        recip_grid[kz+1, ky+1, kx+1] = Complex(d1*eterm_nou, d2*eterm_nou)
        struct2 = weight * (d1^2 + d2^2)

        if needs_vir
            # V*P_k = E_k * I - 2 * struct2 * f/denom * (c/m2 - dc/dm2) * (m ⊗ m), not divided
            #   by c, which can be close to zero at the mesh corners for other splits
            Ek_nou = ustrip(energy_units, eterm * struct2)
            c, dc = spectral_c_dc(spectrum, m2)
            cm = 2 * struct2 * f_div_ϵr * (c / m2 - dc) / denom
            gxx = Ek_nou - ustrip(energy_units, cm*mhx*mhx)
            gxy =        - ustrip(energy_units, cm*mhx*mhy)
            gxz =        - ustrip(energy_units, cm*mhx*mhz)
            gyy = Ek_nou - ustrip(energy_units, cm*mhy*mhy)
            gyz =        - ustrip(energy_units, cm*mhy*mhz)
            gzz = Ek_nou - ustrip(energy_units, cm*mhz*mhz)
            G = SMatrix{3, 3}(gxx, gxy, gxz,
                              gxy, gyy, gyz,
                              gxz, gyz, gzz)
            if atomic
                for d1 in 1:3
                    for d2 in 1:3
                        Atomix.@atomic :monotonic vir_nou[d1, d2, slot] += G[d1, d2]
                    end
                end
            else
                vir_nou .+= G
            end
        end
    end
    return eterm * struct2
end

function recip_conv!(vir, buffer_virial, recip_grid::Array{Complex{T}, 3}, buffer,
                     bsm_x, bsm_y, bsm_z, recip_box, f_div_ϵr, spectrum::MeshSpectrum,
                     mesh_dims, boundary, energy_units, n_threads, ::Val{needs_vir},
                     ::Val{needs_pe}=Val(true); zero_grid=nothing) where {T, needs_vir, needs_pe}
    isnothing(zero_grid) || fill!(zero_grid, zero(eltype(zero_grid)))
    boxfactor = T(π) * volume(boundary)
    n_columns = mesh_dims[1] * mesh_dims[2]
    nzh = size(recip_grid, 1)
    # The threads take whole (kx, ky) columns, of which there are many more than there are
    # threads, so they get an even share of the mesh whatever its dimensions are
    @maybe_threads (n_threads > 1) for chunk_i in 1:n_threads
        if needs_vir
            buffer_virial[chunk_i] .= zero(T)
        end
        # The energy is summed into a local variable rather than into `buffer`, where the
        # threads would be writing to the same cache line on every grid point, in the float
        # type of `buffer`, which is `float_type_high`
        esum = zero(eltype(buffer))
        for column in chunk_i:n_threads:n_columns
            kx, ky = fldmod(column - 1, mesh_dims[2])
            for kz in 0:(nzh-1)
                esum_val = recip_conv_inner!(buffer_virial[chunk_i], recip_grid, bsm_x, bsm_y,
                            bsm_z, recip_box, mesh_dims, energy_units, f_div_ϵr, spectrum, boxfactor,
                            kx, ky, kz, Val(needs_vir), Val(false))
                if needs_pe
                    esum += ustrip(energy_units, esum_val)
                end
            end
        end
        buffer[chunk_i] = esum
    end
    if needs_vir
        for chunk_i in 1:n_threads
            # The mesh sums both k and -k, so the virial needs the same 1/2 as the energy.
            vir .+= buffer_virial[chunk_i] .* energy_units / 2
        end
    end
    needs_pe || return zero(T) * energy_units
    # `buffer` is sized for the threads the PME was created with, which is not necessarily
    # how many are in use here, so only the entries written above are summed
    return sum(@view buffer[1:n_threads]) * energy_units / 2
end

function recip_conv!(vir, buffer_virial, recip_grid::AbstractArray{Complex{T}, 3}, buffer, bsm_x,
                     bsm_y, bsm_z, recip_box, f_div_ϵr, spectrum::MeshSpectrum, mesh_dims,
                     boundary, energy_units, n_threads, ::Val{needs_vir}, ::Val{needs_pe};
                     zero_grid=nothing) where {T, needs_vir, needs_pe}
    if needs_vir
        buffer_virial .= zero(T)
    end
    boxfactor = T(π) * volume(boundary)
    recip_conv_gpu!(buffer_virial, buffer, recip_grid, bsm_x, bsm_y, bsm_z, recip_box,
                    mesh_dims, energy_units, f_div_ϵr, spectrum, boxfactor, Val(needs_vir),
                    Val(needs_pe), zero_grid)
    if needs_vir
        # The mesh sums both k and -k, so the virial needs the same 1/2 as the energy.
        vir_slots = from_device(buffer_virial)
        vir .+= dropdims(sum(vir_slots; dims=3); dims=3) .* energy_units / 2
    end
    # The energy is discarded when only forces are wanted, in which case the reduction
    # over the whole mesh, and the device synchronisation it forces, can be skipped
    needs_pe || return zero(T) * energy_units
    return sum(buffer) * energy_units / 2
end

function recip_conv_gpu!(buffer_virial, buffer, recip_grid, bsm_x, bsm_y, bsm_z, recip_box,
                         mesh_dims, energy_units, f_div_ϵr, spectrum, boxfactor,
                         ::Val{needs_vir}, ::Val{needs_pe},
                         zero_grid=nothing) where {needs_vir, needs_pe}
    backend = get_backend(recip_grid)
    n_threads_gpu = 256
    kernel! = recip_conv_kernel!(backend, n_threads_gpu)
    launch_kernel!(kernel!, buffer_virial, buffer, recip_grid, bsm_x, bsm_y, bsm_z,
                   recip_box, mesh_dims, energy_units, f_div_ϵr, spectrum, boxfactor,
                   Val(needs_vir), Val(needs_pe), zero_grid; ndrange=length(recip_grid))
    return nothing
end

# One thread per grid point, indexed so that neighboring threads touch neighboring grid
# points. `recip_grid` is stored z fastest, so z has to be the fastest varying index of
# the launch as well. With `zero_grid` the threads also zero that real grid, which has fewer
# than twice as many points, for the next spreading.
@kernel function recip_conv_kernel!(vir, esum_arr, recip_grid, @Const(bsm_x), @Const(bsm_y),
                                    @Const(bsm_z), recip_box, mesh_dims, energy_units,
                                    f_div_ϵr, spectrum, boxfactor, ::Val{needs_vir},
                                    ::Val{needs_pe}, zero_grid) where {needs_vir, needs_pe}
    li = @index(Global, Linear)
    if li <= length(recip_grid)
        if !isnothing(zero_grid)
            n_rg = length(recip_grid)
            @inbounds zero_grid[li] = zero(eltype(zero_grid))
            if li + n_rg <= length(zero_grid)
                @inbounds zero_grid[li + n_rg] = zero(eltype(zero_grid))
            end
        end
        nzh = size(recip_grid, 1)
        i0 = li - 1
        kz, r = i0 % nzh, i0 ÷ nzh
        ky, kx = r % mesh_dims[2], r ÷ mesh_dims[2]
        esum = recip_conv_inner!(vir, recip_grid, bsm_x, bsm_y, bsm_z, recip_box, mesh_dims,
                                 energy_units, f_div_ϵr, spectrum, boxfactor,
                                 kx, ky, kz, Val(needs_vir), Val(true),
                                 virial_slot(li, size(vir, 3)))
        if needs_pe
            @inbounds esum_arr[li] = ustrip(energy_units, esum)
        end
    end
end

@inline function interpolate_force_inner!(Fs, charge_grid, grid_indices, bsplines_θ,
                            bsplines_dθ, recip_box, mesh_dims, order, energy_units, atoms,
                            scheduler, ::Val{T}, i, skip_zero::Bool=false) where T
    nx, ny, nz = mesh_dims
    fx, fy, fz = zero(T), zero(T), zero(T)
    @inbounds begin
        q = effective_charge(scheduler, atoms[i], Val(T))
        # Uncharged atoms have no reciprocal space force
        skip_zero && iszero(q) && return Fs
        x0index, y0index, z0index = grid_indices[1, i], grid_indices[2, i], grid_indices[3, i]
        for ix in 0:(order-1)
            xbase = wrap_grid_index(x0index + ix, nx) * ny * nz
            tx, dtx = bsplines_θ[ix+1, i], bsplines_dθ[ix+1, i]
            for iy in 0:(order-1)
                ybase = xbase + wrap_grid_index(y0index + iy, ny) * nz
                ty, dty = bsplines_θ[order+iy+1, i], bsplines_dθ[order+iy+1, i]
                dtx_ty = dtx * ty
                tx_dty = tx * dty
                txy = tx * ty
                for iz in 0:(order-1)
                    zindex = wrap_grid_index(z0index + iz, nz)
                    tz, dtz = bsplines_θ[2*order+iz+1, i], bsplines_dθ[2*order+iz+1, i]
                    gridvalue = charge_grid[ybase + zindex + 1]
                    fx += dtx_ty * tz * gridvalue
                    fy += tx_dty * tz * gridvalue
                    fz += txy * dtz * gridvalue
                end
            end
        end
        f = SVector(
            q * (fx*nx*recip_box[1][1]),
            q * (fx*nx*recip_box[2][1] + fy*ny*recip_box[2][2]),
            q * (fx*nx*recip_box[3][1] + fy*ny*recip_box[3][2] + fz*nz*recip_box[3][3]),
        ) * energy_units
        Fs[i] -= f
    end
    return Fs
end

function interpolate_force!(Fs, charge_grid::Array{T, 3}, grid_indices, bsplines_θ,
                            bsplines_dθ, recip_box, mesh_dims, order, energy_units, atoms,
                            scheduler, n_threads, skip_zero::Bool=false) where T
    @maybe_threads (n_threads > 1) for chunk_i in 1:n_threads
        for i in chunk_i:n_threads:length(atoms)
            interpolate_force_inner!(Fs, charge_grid, grid_indices, bsplines_θ,
                        bsplines_dθ, recip_box, mesh_dims, order, energy_units, atoms,
                        scheduler, Val(T), i, skip_zero)
        end
    end
    return Fs
end

# With `window` and `coords`, the placement and weights are computed from the coordinates of
#   atom `atom_order[k]` for position k, rather than read from the per-atom arrays
function interpolate_force!(Fs, charge_grid::AbstractArray{T, 3}, grid_indices, bsplines_θ,
                            bsplines_dθ, recip_box, mesh_dims, order, energy_units, atoms,
                            scheduler, n_threads, skip_zero::Bool=false;
                            atom_order=nothing, window=StoredWeights(),
                            coords=nothing) where T
    force_units = unit(zero(eltype(eltype(Fs))))
    recip_box_nou = map(v -> ustrip.(v), recip_box)
    unit_scale = T(ustrip(force_units,
                          oneunit(T) * unit(eltype(eltype(recip_box))) * energy_units))
    interpolate_force_gpu!(Fs, charge_grid, grid_indices, bsplines_θ, bsplines_dθ,
                           recip_box_nou, mesh_dims, order, unit_scale, atoms, scheduler,
                           Val(T), atom_order, window, coords, recip_box)
    return Fs
end

# `order` threads per atom, one per z slice, summing their forces in shared memory
function interpolate_force_gpu!(Fs, charge_grid, grid_indices, bsplines_θ, bsplines_dθ,
                                recip_box, mesh_dims, order, unit_scale, atoms, scheduler,
                                ::Val{T}, atom_order=nothing, window=StoredWeights(),
                                coords=nothing, recip_box_place=nothing) where T
    backend = get_backend(Fs)
    per_block = 128 ÷ order
    B = per_block * order
    Fs_flat = reinterpret(T, Fs)
    kernel! = interpolate_force_kernel!(backend, B)
    launch_kernel!(kernel!, Fs_flat, charge_grid, grid_indices, bsplines_θ, bsplines_dθ,
                   recip_box, mesh_dims, Val(order), unit_scale, atoms, scheduler,
                   atom_order, Val(T), Val(B), window, coords, recip_box_place;
                   ndrange=cld(length(atoms), per_block) * B)
    return nothing
end

@kernel inbounds=true function interpolate_force_kernel!(Fs_flat, @Const(charge_grid),
                        @Const(grid_indices), @Const(bsplines_θ), @Const(bsplines_dθ),
                        recip_box, mesh_dims, ::Val{order}, unit_scale, @Const(atoms),
                        scheduler, atom_order, ::Val{T}, ::Val{B}, window, coords,
                        recip_box_place) where {order, T, B}
    tid = @index(Local, Linear)
    bid = @index(Group, Linear)
    red = @localmem T (3, B)
    t0 = Int32(tid - 1)
    a_local = t0 ÷ Int32(order)
    iz = Int(t0 - a_local * Int32(order))
    am = Int(a_local) + 1
    k = (bid - 1) * (B ÷ order) + Int(a_local) + 1
    in_range = k <= length(atoms)
    i = (in_range ? atom_at(atom_order, k) : 1)
    # With a window, each thread of an atom computes the weights of its index in x, y and z
    (x0i, y0i, z0i), fr = mesh_placement(window, grid_indices, coords, recip_box_place,
                                         mesh_dims, (in_range ? k : 1), i, T)
    θs = @localmem T (B ÷ order, 3 * order)
    dθs = @localmem T (B ÷ order, 3 * order)
    if !(window isa StoredWeights)
        for d in 1:3
            wv, dwv = window_weight(window, fr[d], iz + 1)
            θs[am, (d - 1) * order + iz + 1] = wv
            dθs[am, (d - 1) * order + iz + 1] = dwv
        end
        @synchronize()
    end
    q = (in_range ? effective_charge(scheduler, atoms[i], Val(T)) : zero(T))
    fx, fy, fz = zero(T), zero(T), zero(T)
    # Uncharged atoms have no reciprocal space force
    if !iszero(q)
        nx, ny, nz = mesh_dims
        x0index, y0index, z0index = Int(x0i), Int(y0i), Int(z0i)
        zindex = wrap_grid_index(z0index + iz, nz)
        tz, dtz = interp_weight(window, bsplines_θ, bsplines_dθ, θs, dθs, k, am, 2*order+iz+1)
        for ix in 0:(order-1)
            xbase = wrap_grid_index(x0index + ix, nx) * ny * nz
            tx, dtx = interp_weight(window, bsplines_θ, bsplines_dθ, θs, dθs, k, am, ix+1)
            for iy in 0:(order-1)
                ybase = xbase + wrap_grid_index(y0index + iy, ny) * nz
                ty, dty = interp_weight(window, bsplines_θ, bsplines_dθ, θs, dθs, k, am,
                                        order+iy+1)
                gridvalue = charge_grid[ybase + zindex + 1]
                fx += dtx * ty * tz * gridvalue
                fy += tx * dty * tz * gridvalue
                fz += tx * ty * dtz * gridvalue
            end
        end
    end
    red[1, tid] = fx
    red[2, tid] = fy
    red[3, tid] = fz
    @synchronize()
    if iz == 0 && !iszero(q)
        for j in 1:(order-1)
            fx += red[1, tid + j]
            fy += red[2, tid + j]
            fz += red[3, tid + j]
        end
        nx, ny, nz = mesh_dims
        # `Fs_flat` and `recip_box` are unitless for the atomics, `unit_scale` restores the
        #   units. Relaxed atomics avoid a memory barrier per add, nothing reads them here.
        f1 = q * (fx*nx*recip_box[1][1])
        f2 = q * (fx*nx*recip_box[2][1] + fy*ny*recip_box[2][2])
        f3 = q * (fx*nx*recip_box[3][1] + fy*ny*recip_box[3][2] + fz*nz*recip_box[3][3])
        Atomix.@atomic :monotonic Fs_flat[3*(i-1)+1] -= unit_scale * f1
        Atomix.@atomic :monotonic Fs_flat[3*(i-1)+2] -= unit_scale * f2
        Atomix.@atomic :monotonic Fs_flat[3*(i-1)+3] -= unit_scale * f3
    end
end

# Enzyme rules defined in extension
grad_safe_fft!( charge_grid, recip_grid, fft_plan ) = mul!(recip_grid, fft_plan, charge_grid)
grad_safe_bfft!(charge_grid, recip_grid, bfft_plan) = mul!(charge_grid, bfft_plan, recip_grid)

# The backward transform where `recip_grid` may be overwritten, the CUDA extension skips a copy
destructive_bfft!(charge_grid, recip_grid, bfft_plan) =
    grad_safe_bfft!(charge_grid, recip_grid, bfft_plan)

# The name of the method in messages
mesh_method_name(::PME) = "PME"

# The spectral factor of the convolution, see `MeshSpectrum`
mesh_spectrum(inter::PME{T}) where T = GaussianSpectrum(inter.split.α, T)

# Checks that the interaction can be used with the box, which can change after it was built
check_mesh_box(::PME, boundary) = nothing

# Whether the charges are spread through tiles in shared memory, with the placement and the
#   weights computed in the kernels, see `spread_charge_tiled!`
spreads_tiled(inter::MeshEwald) = !isnothing(inter.q_max)

# Whether the placement, the B-splines and the spreading are done by the fused GPU kernels
fuses_spread(inter::PME, coords) = fuse_pme_spread(inter, coords)
fuses_spread(inter::MeshEwald, coords) = false

update_weights!(θ, dθ, grid_fractions, ::BSplines, order, n_threads) =
    update_bsplines!(θ, dθ, grid_fractions, order, n_threads)

# The energies of the neutralising background, -π k Q² / 2 V α², and of the self
#   interaction, -k α Σq² / √π, where k is `f_h`
function mesh_constant_energies(split::GaussianSplit, f_h, pc_sum, pc_abs2_sum, V_h, rc,
                                ::Type{TH}) where TH
    α_h = TH(split.α)
    charge_E = -f_h * TH(π) * pc_sum^2 / (2 * V_h * α_h^2)
    self_E = -f_h * pc_abs2_sum * α_h / sqrt(TH(π))
    return charge_E, self_E
end

#=
The mesh term of a particle mesh method: the charges are spread onto the mesh with the
window, transformed, convolved with the split and transformed back, and the forces are
interpolated from the mesh with the window.
`atom_order` is the order of the atoms to spread in on the GPU, see `ewald_buffer_kwargs`.
=#
function ewald_pe_forces!(Fs, vir, inter::MeshEwald{T}, atoms, coords, boundary, force_units,
                          energy_units, ::Val{needs_vir}, calculate_forces=true,
                          ::Val{needs_pe}=Val(true), ::Val{TH}=Val(Float64);
                          n_threads::Integer=Threads.nthreads(),
                          atom_order=nothing) where {T, TH, needs_vir, needs_pe}
    if !is_on_gpu(coords) && n_threads > 1 &&
            (isnothing(inter.charge_grid_buffer) || length(inter.virial_buffer) != n_threads)
        ntc = (isnothing(inter.charge_grid_buffer) ? 1 : length(inter.virial_buffer))
        throw(ArgumentError("$(mesh_method_name(inter)) was created with n_threads $ntc " *
                            "but called with n_threads $n_threads"))
    end
    check_mesh_box(inter, boundary)
    n_thr = (inter.grad_safe ? 1 : n_threads) # Enzyme error with multiple threads
    order, mesh_dims = inter.order, inter.mesh_dims
    f_div_ϵr = inter.coulomb_const / inter.ϵr

    recip_box = invert_box_vectors(boundary)
    grid_indices, grid_fractions = atom_last(inter.grid_indices), atom_last(inter.grid_fractions)
    θ, dθ = atom_last(inter.weights_θ), atom_last(inter.weights_dθ)
    tiled = spreads_tiled(inter)
    # The order of the pairwise kernels, when there is one for these atoms
    spread_order = (!isnothing(atom_order) && length(atom_order) == length(atoms) ?
                    atom_order : nothing)
    if tiled
        spread_charge_tiled!(inter.charge_grid, spread_order, mesh_dims, order, atoms,
                             inter.scheduler, Val(T), inter.window, coords, recip_box;
                             q_max=inter.q_max, zero_grid=false)
    elseif fuses_spread(inter, coords)
        place_bsplines_gpu!(grid_indices, grid_fractions, θ, dθ, coords, recip_box,
                            mesh_dims, order)
        spread_charge_gpu!(inter.charge_grid, grid_indices, θ, mesh_dims, order, atoms,
                           inter.scheduler, Val(T))
    else
        grid_placement!(grid_indices, grid_fractions, coords, recip_box, mesh_dims, n_thr)
        update_weights!(θ, dθ, grid_fractions, inter.window, order, n_thr)
        spread_charge!(inter.charge_grid, inter.charge_grid_buffer, grid_indices, θ,
                       mesh_dims, order, atoms, inter.scheduler, n_spread_threads(n_thr),
                       !inter.grad_safe)
    end
    grad_safe_fft!(inter.charge_grid, inter.recip_grid, inter.fft_plan)
    # The tiled spreading adds to the grid, which the convolution zeroes for the next step
    reciprocal_space_E = recip_conv!(vir, inter.virial_buffer, inter.recip_grid,
                    inter.recip_conv_buffer, inter.moduli_x, inter.moduli_y, inter.moduli_z,
                    recip_box, f_div_ϵr, mesh_spectrum(inter), mesh_dims, boundary,
                    energy_units, n_thr, Val(needs_vir), Val(needs_pe);
                    zero_grid=(tiled ? inter.charge_grid : nothing))
    # The backward transform is only needed for the forces
    if calculate_forces
        pot_grid = something(inter.potential_grid, inter.charge_grid)
        if inter.grad_safe
            grad_safe_bfft!(pot_grid, inter.recip_grid, inter.bfft_plan)
        else
            destructive_bfft!(pot_grid, inter.recip_grid, inter.bfft_plan)
        end
        if tiled
            interpolate_force!(Fs, pot_grid, grid_indices, θ, dθ, recip_box, mesh_dims, order,
                               energy_units, atoms, inter.scheduler, n_thr, true;
                               atom_order=spread_order, window=inter.window, coords=coords)
        else
            interpolate_force!(Fs, pot_grid, grid_indices, θ, dθ, recip_box, mesh_dims, order,
                               energy_units, atoms, inter.scheduler, n_thr, !inter.grad_safe)
        end
    end

    if needs_pe || needs_vir
        if isnothing(inter.pc_sum) || inter.grad_safe
            partial_charges = [effective_charge(inter.scheduler, atom, Val(T))
                               for atom in from_device(atoms)]
            pc_sum      = sum_float_type(identity, TH, partial_charges)
            pc_abs2_sum = sum_float_type(abs2    , TH, partial_charges)
        else
            pc_sum, pc_abs2_sum = TH(inter.pc_sum), TH(inter.pc_abs2_sum)
        end
        charge_E, self_E = mesh_constant_energies(inter.split, TH(f_div_ϵr), pc_sum,
                                    pc_abs2_sum, TH(volume(boundary)), inter.dist_cutoff, TH)
        if needs_vir
            # Since charge_E = -A/V, affine box differentiation gives W = charge_E * I
            vir .+= charge_E .* I(3)
        end
        if needs_pe
            return reciprocal_space_E + self_E + charge_E
        end
    end
    return nothing
end

@doc raw"""
    SetupPME(; error_tol=0.0005, approximate_erfc=true, mesh_dims=nothing, order=5,
             coulomb_const=138.93545764u"kJ * mol^-1 * nm")

Set up the particle mesh Ewald (PME) summation for long range electrostatics.

Passed to the [`System`](@ref) constructor from files, where it creates a [`PME`](@ref)
general interaction, a [`CoulombEwald`](@ref) pairwise interaction and a
[`EwaldExclusion`](@ref) specific interaction.

`error_tol` is the error tolerance for Ewald summation, which sets the Ewald splitting
parameter
```math
\alpha = \frac{\sqrt{-\ln(2 \epsilon_{\mathrm{tol}})}}{r_c}
```
where ``r_c`` is the cutoff distance and ``\epsilon_{\mathrm{tol}}`` is `error_tol`, as in
OpenMM.
`approximate_erfc` determines whether to use a fast approximation to the erfc function.
`mesh_dims` determines the number of PME grid points in each dimension and defaults
to a value chosen from `error_tol`.
`order` is the order of the B-spline interpolation onto the grid.
`coulomb_const` is the Coulomb constant used by all three interactions.
"""
struct SetupPME{T, C, M} <: AbstractSetupEwald
    error_tol::T
    approximate_erfc::Bool
    coulomb_const::C
    mesh_dims::M
    order::Int
end

function SetupPME(; error_tol=default_ewald_error_tol, approximate_erfc::Bool=true,
                  coulomb_const=coulomb_const, mesh_dims=nothing, order::Integer=5)
    if error_tol <= zero(error_tol)
        throw(ArgumentError("error_tol must be greater than zero, found $error_tol"))
    end
    if order < 3
        throw(ArgumentError("order must be at least 3, found $order"))
    end
    return SetupPME(error_tol, approximate_erfc, coulomb_const, mesh_dims, Int(order))
end

function setup_coulomb_general(se::SetupPME, atoms, boundary, dist_cutoff, n_threads,
                               grad_safe, units, T, TH)
    return PME(
        T(dist_cutoff),
        atoms,
        boundary;
        error_tol=T(se.error_tol),
        order=se.order,
        coulomb_const=convert_setup_quantity(se.coulomb_const, units, T),
        mesh_dims=se.mesh_dims,
        float_type_high=TH,
        grad_safe=grad_safe,
        n_threads=n_threads,
    )
end

# Charge product of a pair under the reciprocal sum the scheduler selects, shared by the short
# range Ewald terms and `EwaldExclusion` so both agree with the mesh.
@inline function ewald_pair_qq(scheduler, atom_i, atom_j, ::Val{T}; kwargs...) where T
    return effective_charge(scheduler, atom_i, Val(T)) *
           effective_charge(scheduler, atom_j, Val(T))
end

@inline function ewald_pair_qq(scheduler::OpenFEScheduler, atom_i, atom_j, ::Val{T}; special=false) where T
    if special && atom_i.charge isa Tuple
        λ_glob = T(λ_mixing(MinimumMixing(), (atom_i, atom_j)))
        pair_role = mix_roles(scheduler, (atom_i.alch_role, atom_j.alch_role))
        λ, λR, λ_params = scale_elec_dual(scheduler, λ_glob, pair_role)
        return params_mixing(λ_params, atom_i.charge .* atom_j.charge)
    end
    return effective_charge(scheduler, atom_i, Val(T)) * effective_charge(scheduler, atom_j, Val(T))
end

@inline function ewald_pair_qq(scheduler::Union{GROMACSLambdaABFEScheduler,GROMACSLambdaRBFEScheduler}, atom_i, atom_j,
                               ::Val{T}; kwargs...) where T
    # GROMACS: two grids mixed with weights (1 - λ, λ), with λ the electrostatic coupling —
    # the same weight `pme_lambda_mesh_weight` gives the mesh, so the two agree by
    # construction. `InsertRole` stands in for any role because the scheduler is required to
    # scale Insert and Delete as mirror images.
    λ_glob = T(λ_mixing(MinimumMixing(), (atom_i, atom_j)))
    λ, λR, λ_params = scale_elec_dual(scheduler, λ_glob, InsertRole)
    qA = effective_charge(scheduler, atom_i, Val(T), zero(T)) *
         effective_charge(scheduler, atom_j, Val(T), zero(T))
    qB = effective_charge(scheduler, atom_i, Val(T), one(T)) *
         effective_charge(scheduler, atom_j, Val(T), one(T))
    return (one(T) - λ) * qA + λ * qB
end

"""
    EwaldExclusion()

Exclusions for bonded interactions for long range electrostatics.

Should be used alongside the [`Ewald`](@ref) or [`PME`](@ref) general interaction,
which provide the long-range term, and the [`CoulombEwald`](@ref) pairwise interaction,
which provides the short range term.

Since the properties of the interaction are the same for all pairs, they are stored once
in the `data` field of the [`InteractionList2Atoms`](@ref) with `EwaldExclusionData`.
`dist_cutoff`, `error_tol`, `ϵr` and `coulomb_const` for `EwaldExclusionData` should match
the above interactions.

Only compatible with 3D systems.
"""
struct EwaldExclusion end

Base.zero(::Type{EwaldExclusion}) = EwaldExclusion()
Base.zero(e::EwaldExclusion) = zero(typeof(e))
Base.:+(::EwaldExclusion, ::EwaldExclusion) = EwaldExclusion()

struct EwaldExclusionData{T, D, A, F, S, LM}
    dist_cutoff::D
    error_tol::T
    ϵr::T
    α::A
    coulomb_const::F
    f_div_ϵr::F
    scheduler::S
    λ_mixing::LM
end

function EwaldExclusionData(dist_cutoff; error_tol=default_ewald_error_tol, ϵr=1.0,
                            coulomb_const=coulomb_const, scheduler=DefaultLambdaScheduler(),
                            λ_mix=MinimumMixing())
    T = typeof(ustrip(dist_cutoff))
    error_tol_T = T(error_tol)
    α = inv(dist_cutoff) * sqrt(-log(2 * error_tol_T))
    f = ewald_coulomb_const(coulomb_const, dist_cutoff, T)
    ϵr_T = T(ϵr)
    f_div_ϵr = f / ϵr_T
    return EwaldExclusionData(dist_cutoff, error_tol_T, ϵr_T, α, f, f_div_ϵr, scheduler, λ_mix)
end

function Base.zero(inter::EwaldExclusionData{T, D, A, F}) where {T, D, A, F}
    return EwaldExclusionData(zero(D), zero(T), zero(T), zero(A), zero(F), zero(F),
                              inter.scheduler, inter.λ_mixing)
end

function Base.:+(i1::EwaldExclusionData, i2::EwaldExclusionData)
    return EwaldExclusionData(
        i1.dist_cutoff + i2.dist_cutoff,
        i1.error_tol + i2.error_tol,
        i1.ϵr + i2.ϵr,
        i1.α + i2.α,
        i1.coulomb_const + i2.coulomb_const,
        i1.f_div_ϵr + i2.f_div_ϵr,
        i1.scheduler,
        i1.λ_mixing
    )
end

to_device(x::EwaldExclusionData, ::Type{AT}) where AT = x

scales_charges(::EwaldExclusionData) = true

#=
The specific interaction that removes the mesh term of an `AbstractEwald` interaction from
excluded and special pairs, with its data in float type `T` for `scheduler`, as used by the
alchemical setup. `is_kspace_exclusion` is whether a specific interaction type is one.
=#
kspace_exclusion(::AbstractEwald) = EwaldExclusion()

function kspace_exclusion_data(inter::AbstractEwald, ::Type{T}, scheduler) where T
    return EwaldExclusionData(T(inter.dist_cutoff); error_tol=T(inter.error_tol),
                              ϵr=T(inter.ϵr), coulomb_const=inter.coulomb_const,
                              scheduler=scheduler)
end

is_kspace_exclusion(::Type) = false
is_kspace_exclusion(::Type{EwaldExclusion}) = true

@inline function force(::EwaldExclusion, coord_i, coord_j, boundary, atom_i, atom_j,
                       force_units, velocities_i, velocities_j, step_n,
                       data::EwaldExclusionData{T}) where T
    vec_ij = vector(coord_i, coord_j, boundary)
    r2 = sum(abs2, vec_ij)
    scheduler, α, f_div_ϵr = data.scheduler, data.α, data.f_div_ϵr
    qq = ewald_pair_qq(scheduler, atom_i, atom_j, Val(T))

    r = sqrt(r2)
    inv_r = inv(r)
    αr = α * r
    erf_αr = erf(αr)
    if erf_αr > T(1e-6)
        F = (f_div_ϵr * qq * inv_r^3 *
                (erf_αr - T(two_over_sqrt_π) * αr * fast_exp(-αr^2))) * vec_ij
        return SpecificForce2Atoms(F, -F)
    else
        zf = zero(SVector{3, T}) * force_units
        return SpecificForce2Atoms(zf, zf)
    end
end

@inline function potential_energy(inter::EwaldExclusion, coord_i, coord_j, boundary, atom_i, atom_j,
                                  energy_units, velocities_i, velocities_j, step_n,
                                  data::EwaldExclusionData{T}) where T
    vec_ij = vector(coord_i, coord_j, boundary)
    r = sqrt(sum(abs2, vec_ij))
    scheduler, α, f_div_ϵr = data.scheduler, data.α, data.f_div_ϵr
    qq = ewald_pair_qq(scheduler, atom_i, atom_j, Val(T))

    erf_αr = erf(α * r)
    if erf_αr > T(1e-6)
        E = -f_div_ϵr * qq * inv(r) * erf_αr
    else
        E = -α * 2 * f_div_ϵr * qq / sqrt(T(π))
    end
    return E
end

@doc raw"""
    PME_λ(dist_cutoff, atoms, boundary; error_tol=0.0005, order=5, ϵr=1.0,
          coulomb_const=Molly.coulomb_const, fixed_charges=true, mesh_dims=nothing,
          scheduler=Molly.GROMACSLambdaABFEScheduler(), λ=0.0, grad_safe=false,
          n_threads=Threads.nthreads())

Particle mesh Ewald (PME) summation for long range electrostatics in an alchemical system,
the λ version of [`PME`](@ref) that mixes the two end states as GROMACS does.

[`AbsoluteFESystem`](@ref) and [`RelativeFESystem`](@ref) convert a [`PME`](@ref) to this
type when the scheduler is [`Molly.GROMACSLambdaABFEScheduler`](@ref) or
[`Molly.GROMACSLambdaRBFEScheduler`](@ref).
These are the only schedulers it is compatible with, and they have to use dual topology.
The charges of the two end states are spread onto separate grids and the potential energy is
defined as
```math
E = (1 - \lambda_q) E_{\mathrm{PME}}(q^A) + \lambda_q E_{\mathrm{PME}}(q^B)
```
where ``E_{\mathrm{PME}}(q)`` is the [`PME`](@ref) potential energy for atomic charges ``q``.
``q^A`` and ``q^B`` are the charges of the atoms at a global λ of 0 and 1, where the atoms
that are switched off in an end state have zero charge.
``\lambda_q`` is the electrostatic coupling that the scheduler gives at the global λ `λ`,
which is ``\min(2\lambda, 1)`` for [`Molly.GROMACSLambdaABFEScheduler`](@ref) and ``\lambda``
for [`Molly.GROMACSLambdaRBFEScheduler`](@ref).
The forces and the virial are mixed in the same way.
The potential energy is linear in ``\lambda_q``, whereas [`PME`](@ref) with a scheduler uses
one grid on which the charge of each atom is scaled.

[`Molly.set_lambda!`](@ref) changes the global λ of a system without rebuilding the grids.
`fixed_charges` is accepted for consistency with [`PME`](@ref) but has no effect, as the
charges of the end states are always recalculated from the atoms.
See [`PME`](@ref) for the other arguments, the interactions that this should be used
alongside and the systems that it is compatible with.
"""
struct PME_λ{T, D, K, A, I, M, BM, C, RG, CB, RB, VB, PB, P, F, B, SCH} <: AbstractEwald
    dist_cutoff::D
    error_tol::T
    order::Int
    ϵr::T
    coulomb_const::K
    α::A
    mesh_dims::SVector{3, Int}
    grid_indices::I
    grid_fractions::M
    bsplines_θ::M
    bsplines_dθ::M
    bsplines_moduli_x::BM
    bsplines_moduli_y::BM
    bsplines_moduli_z::BM
    charge_grid::C
    recip_grid::RG
    charge_grid_buffer::CB
    recip_conv_buffer::RB
    virial_buffer::VB
    partial_charge_buffer::PB
    pc_sum::P
    pc_abs2_sum::P
    fft_plan::F
    bfft_plan::B
    scheduler::SCH
    grad_safe::Bool
    λ::T
end

# The same `PME_λ` at another λ, reusing its grids, buffers and FFT plans: only the mesh weight in
# the last field depends on λ, so nothing large is allocated. Used by `set_lambda!`
function pme_lambda_reweight(pme::PME_λ, λ)
    T = typeof(pme.error_tol)
    fields = ntuple(i -> getfield(pme, i), fieldcount(typeof(pme)) - 1)
    return PME_λ(fields..., pme_lambda_mesh_weight(pme.scheduler, T(λ), Val(T)))
end

# Weight w mixing the end-state grids, E = (1 - w)E[q(0)] + wE[q(1)]. w is the electrostatic
# coupling rather than global_λ, which requires s_I(λ) == 1 - s_D(λ).
function pme_lambda_mesh_weight(scheduler::Union{GROMACSLambdaABFEScheduler, GROMACSLambdaRBFEScheduler}, 
                                global_λ, ::Val{T}) where T
    for l in 0.0:0.001:1.0
        l0, _, _ = scale_elec_dual(scheduler, l, InsertRole)
        l1, _, _ = scale_elec_dual(scheduler, l, DeleteRole)
        if abs(l0 - (1-l1)) > 1e-6
            error("PME_λ needs InsertRole and DeleteRole to be mirror images, " *
                  "s_I(λ) == 1 - s_D(λ), so that one weight serves both. $(scheduler) " *
                  "breaks that at λ=$l.")
        end
    end
    λ, _, _ = scale_elec_dual(scheduler, global_λ, InsertRole)
    return λ
end

function PME_λ(dist_cutoff, atoms, boundary; error_tol=0.0005, order=5,
               ϵr=1.0, coulomb_const=coulomb_const, fixed_charges=true, mesh_dims=nothing,
               scheduler=GROMACSLambdaABFEScheduler(dual=true), λ=0.0, grad_safe=false,
               n_threads::Integer=Threads.nthreads())
    T = typeof(ustrip(dist_cutoff))
    AT = array_type(atoms)
    n_atoms = length(atoms)
    error_tol_T = T(error_tol)
    if !scheduler.dual
        error(" $(scheduler) has dual=false which results in single topology." *
             "PME_λ only works for dual topology. Use a dual GROMACS scheduler, " *
             "or `PME` with different lambda scheduler.")
    end
    mesh_w = pme_lambda_mesh_weight(scheduler, T(λ), Val(T))
    α = inv(dist_cutoff) * sqrt(-log(2 * error_tol_T))
    if isnothing(mesh_dims)
        mesh_dims = pme_params.(box_sides(boundary), α, error_tol_T)
    else
        mesh_dims = SVector{3, Int}(mesh_dims)
    end

    # Unlike `PME`, the per-atom arrays keep the same (state, value, atom) layout on
    # both CPU and GPU. The batched kernels below are KernelAbstractions kernels that
    # run on either backend, so there is no CPU-specific memory layout to match.
    grid_indices = to_device(zeros(Int, 2, 3, n_atoms), AT)
    grid_fractions = to_device(zeros(T, 2, 3, n_atoms), AT)
    bsplines_θ = to_device(zeros(T, 2, order * 3, n_atoms), AT)
    bsplines_dθ = zero(bsplines_θ)
    # Ordered z/y/x for better memory access. The charge grid is real, so a real to complex
    # transform is used, which halves the work of the FFTs and of everything else that
    # touches the reciprocal space grid.
    charge_grid = to_device(zeros(T, mesh_dims[3], mesh_dims[2], mesh_dims[1], 2), AT)
    recip_grid = to_device(zeros(Complex{T}, mesh_dims[3] ÷ 2 + 1, mesh_dims[2], mesh_dims[1], 2), AT)

    bsplines_moduli = pme_bspline_moduli(T, order, mesh_dims)

    # The charge is added to the real grid atomically, so no per-thread grid is needed
    charge_grid_buffer    = nothing
    # The reciprocal space energy is summed in Float64 where the device supports it
    recip_conv_buffer     = to_device(zeros(default_float_type_high(AT, T), size(recip_grid)), AT)
    virial_buffer         = to_device(zeros(T, 2, 3, 3, n_virial_slots), AT)
    partial_charge_buffer = to_device(zeros(T, 2, n_atoms), AT)

    # The end state charges depend on the scheduler and on each atom's role, so they are
    # recomputed on the fly rather than cached; see `ewald_pe_forces!` below.
    pc_sum, pc_abs2_sum = nothing, nothing

    # The grids are stored with the two end states last, which is the layout both FFT libraries
    # want: transform dims leading and contiguous, batch stride `nz*ny*nx`. Storing them the
    # other way round is why this used to permute in and out of FFT layout on every evaluation
    # — and planning over the batch-first layout directly is not an option, since cuFFT's R2C
    # advanced data layout cannot express `istride=2, idist=1`.
    if AT <: AbstractGPUArray
        fft_plan  = plan_rfft(charge_grid, 1:3)
        bfft_plan = plan_brfft(recip_grid, mesh_dims[3], 1:3)
    else
        fft_plan  = plan_rfft(charge_grid, 1:3; flags=FFTW.MEASURE, num_threads=n_threads)
        bfft_plan = plan_brfft(recip_grid, mesh_dims[3], 1:3; flags=FFTW.MEASURE,
                               num_threads=n_threads)
    end

    charge_grid .= zero(T) # Can be overwritten by FFTW.MEASURE
    recip_grid .= zero(Complex{T})

    bsm_x = to_device(bsplines_moduli[1], AT)
    bsm_y = to_device(bsplines_moduli[2], AT)
    bsm_z = to_device(bsplines_moduli[3], AT)

    return PME_λ(dist_cutoff, error_tol_T, order, T(ϵr),
                 ewald_coulomb_const(coulomb_const, dist_cutoff, T), α, mesh_dims, grid_indices, grid_fractions,
               bsplines_θ, bsplines_dθ, bsm_x, bsm_y, bsm_z, charge_grid, recip_grid, charge_grid_buffer,
               recip_conv_buffer, virial_buffer, partial_charge_buffer, pc_sum, pc_abs2_sum, fft_plan, bfft_plan,
               scheduler, grad_safe, mesh_w)
end

Base.deepcopy_internal(pme::PME_λ, dict::IdDict) = deepcopy_registered(pme, dict)

function Base.deepcopy(pme::PME_λ)
    # 1. Deepcopy standard immutable parameters and CPU buffers
    dist_cutoff    = pme.dist_cutoff
    error_tol      = pme.error_tol
    order          = pme.order
    ϵr             = pme.ϵr
    coulomb_const  = pme.coulomb_const
    α              = pme.α
    mesh_dims      = pme.mesh_dims
    pc_sum         = deepcopy(pme.pc_sum)
    pc_abs2_sum    = deepcopy(pme.pc_abs2_sum)
    scheduler      = pme.scheduler
    grad_safe      = pme.grad_safe
    λ              = pme.λ

    # 2. Duplicate GPU/CPU Arrays cleanly via deepcopy or copy
    grid_indices        = deepcopy(pme.grid_indices)
    grid_fractions      = deepcopy(pme.grid_fractions)
    bsplines_θ          = deepcopy(pme.bsplines_θ)
    bsplines_dθ         = deepcopy(pme.bsplines_dθ)
    bsplines_moduli_x   = deepcopy(pme.bsplines_moduli_x)
    bsplines_moduli_y   = deepcopy(pme.bsplines_moduli_y)
    bsplines_moduli_z   = deepcopy(pme.bsplines_moduli_z)
    partial_charge_buffer = deepcopy(pme.partial_charge_buffer)

    # Critical allocations: Main charge grid and working buffers
    charge_grid         = deepcopy(pme.charge_grid)
    charge_grid_buffer  = deepcopy(pme.charge_grid_buffer)
    recip_grid          = deepcopy(pme.recip_grid)
    recip_conv_buffer   = deepcopy(pme.recip_conv_buffer)
    virial_buffer       = deepcopy(pme.virial_buffer)

    if charge_grid isa AbstractGPUArray
        fft_plan  = plan_rfft(charge_grid, 1:3)
        bfft_plan = plan_brfft(recip_grid, mesh_dims[3], 1:3)
    else
        n_threads = Threads.nthreads()
        fft_plan  = plan_rfft(charge_grid, 1:3; flags=FFTW.MEASURE, num_threads=n_threads)
        bfft_plan = plan_brfft(recip_grid, mesh_dims[3], 1:3; flags=FFTW.MEASURE,
                               num_threads=n_threads)
    end
    # FFTW.MEASURE overwrites its input while planning; both grids are scratch, rewritten at the
    # start of every evaluation, but zero them so a copy is never observed holding junk.
    charge_grid .= zero(eltype(charge_grid))
    recip_grid  .= zero(eltype(recip_grid))

    # 4. Return the brand new, isolated PME_λ struct
    return PME_λ(
        dist_cutoff, error_tol, order, ϵr, coulomb_const, α, mesh_dims,
        grid_indices, grid_fractions, bsplines_θ, bsplines_dθ, 
        bsplines_moduli_x, bsplines_moduli_y, bsplines_moduli_z,
        charge_grid, recip_grid, charge_grid_buffer,
        recip_conv_buffer, virial_buffer, partial_charge_buffer, pc_sum, pc_abs2_sum, 
        fft_plan, bfft_plan, scheduler, grad_safe, λ
    )
end

function Base.zero(pme::PME_λ)
    if pme.charge_grid_buffer isa Vector
        charge_grid_buffer = zero.(pme.charge_grid_buffer)
    else
        charge_grid_buffer = zero_or_nothing(pme.charge_grid_buffer)
    end
    return PME_λ(
        zero(pme.dist_cutoff),
        zero(pme.error_tol),
        pme.order,
        zero(pme.ϵr),
        zero(pme.coulomb_const),
        zero(pme.α),
        pme.mesh_dims,
        zero(pme.grid_indices),
        zero(pme.grid_fractions),
        zero(pme.bsplines_θ),
        zero(pme.bsplines_dθ),
        zero(pme.bsplines_moduli_x),
        zero(pme.bsplines_moduli_y),
        zero(pme.bsplines_moduli_z),
        zero(pme.charge_grid),
        zero(pme.recip_grid),
        charge_grid_buffer,
        zero_or_nothing(pme.recip_conv_buffer),
        zero_or_nothing(pme.virial_buffer),
        zero_or_nothing(pme.partial_charge_buffer),
        zero_or_nothing(pme.pc_sum),
        zero_or_nothing(pme.pc_abs2_sum),
        pme.fft_plan,
        pme.bfft_plan,
        pme.scheduler,
        pme.grad_safe,
        zero(pme.λ),
    )
end

function Base.:(==)(a::PME_λ, b::PME_λ)
    return a.dist_cutoff    == b.dist_cutoff    &&
           a.error_tol      == b.error_tol      &&
           a.order          == b.order          &&
           a.ϵr             == b.ϵr             &&
           a.coulomb_const  == b.coulomb_const  &&
           a.α              == b.α              &&
           a.mesh_dims      == b.mesh_dims      &&
           a.scheduler      == b.scheduler      &&
           a.grad_safe      == b.grad_safe      &&
           a.λ              == b.λ
end

function Base.hash(a::PME_λ, h::UInt)
    v = hash(a.dist_cutoff, h)
    v = hash(a.error_tol, v)
    v = hash(a.order, v)
    v = hash(a.ϵr, v)
    v = hash(a.coulomb_const, v)
    v = hash(a.α, v)
    v = hash(a.mesh_dims, v)
    v = hash(a.scheduler, v)
    v = hash(a.grad_safe, v)
    v = hash(a.λ, v)
    return v
end

@inline function grid_placement_inner_batch!(grid_indices, grid_fractions, coords, recip_box,
                                       mesh_dims, b, a)
    @inbounds for d in 1:3
        t = sum(coords[a] .* SVector(recip_box[1][d], recip_box[2][d], recip_box[3][d]))
        t = (t - floor(t)) * mesh_dims[d]
        ti = floor(Int, t)
        grid_fractions[b, d, a] = t - ti
        # `t` is below the mesh length, so rounding is the only way `ti` can reach it and
        # the wrap can be done with a subtraction rather than an integer division
        grid_indices[b, d, a] = wrap_grid_index(ti, mesh_dims[d])
    end
    return grid_indices, grid_fractions
end

function grid_placement_batch!(grid_indices, grid_fractions, coords, recip_box, mesh_dims, n_threads)
    backend = get_backend(parent(grid_indices))
    n_threads_gpu = 128

    n_batches = size(grid_indices, 1)
    n_atoms   = size(coords, 1)

    kernel! = grid_placement_kernel_batch!(backend, n_threads_gpu)
    kernel!(grid_indices, grid_fractions, coords, recip_box, mesh_dims; ndrange=(n_batches,n_atoms))
    return grid_indices, grid_fractions
end

@kernel function grid_placement_kernel_batch!(grid_indices, grid_fractions, @Const(coords),
                                        recip_box, mesh_dims)
    i = @index(Global, Linear)
    b, a = @index(Global, NTuple)
    
    n_batches = size(grid_indices, 1)
    n_atoms   = size(coords, 1)

    if b <= n_batches && a <= n_atoms
        grid_placement_inner_batch!(grid_indices, grid_fractions, coords, recip_box, mesh_dims, b,a)
    end
end

@inline function update_bsplines_inner_batch!(bsplines_θ::AbstractArray{T, 3}, bsplines_dθ,
                                        grid_fractions, order, b, a) where T
    # The first entry of each dimension's block is built up multiplicatively. Keeping it in a
    # local accumulator rather than repeatedly reading and writing the same array element is
    # what makes this safe under KernelAbstractions' CPU backend, which vectorises the
    # workitem loop and otherwise drops all but the last of those updates.
    @inbounds for j in 1:3
        o = (j - 1) * order
        dr = grid_fractions[b, j, a]
        θ1 = one(T) - dr
        bsplines_θ[b, o + order, a] = zero(T)
        bsplines_θ[b, o + 2, a]     = dr
        bsplines_θ[b, o + 1, a]     = θ1
        for k in 3:(order-1)
            d = inv(k - one(T))
            bsplines_θ[b, o + k, a] = d * dr * bsplines_θ[b, o + k - 1, a]
            for l in 1:(k-2)
                bsplines_θ[b, o + k - l, a] = d * (
                        (dr + l) * bsplines_θ[b, o + k - l - 1, a] +
                        (k - l - dr) * bsplines_θ[b, o + k - l, a]
                    )
            end
            θ1 *= d * (1 - dr)
            bsplines_θ[b, o + 1, a] = θ1
        end

        bsplines_dθ[b, o + 1, a] = -θ1
        for k in 1:(order-1)
            bsplines_dθ[b, o + k + 1, a] = bsplines_θ[b, o + k, a] - bsplines_θ[b, o + k + 1, a]
        end
        d = inv(order - one(T))
        bsplines_θ[b, o + order, a] = d * dr * bsplines_θ[b, o + order - 1, a]
        for l in 1:(order-2)
            bsplines_θ[b, o + order - l, a] = d * (
                    (dr + l) * bsplines_θ[b, o + order - l - 1, a] +
                    (order - l - dr) * bsplines_θ[b, o + order - l, a]
                )
        end
        θ1 *= d * (1 - dr)
        bsplines_θ[b, o + 1, a] = θ1
    end
    return bsplines_θ, bsplines_dθ
end

# The inner recursion reads and writes the same elements repeatedly, which the KernelAbstractions
# CPU backend can drop when it vectorises the workitem loop, so run it in a plain loop there
function update_bsplines_batch!(bsplines_θ::Array, bsplines_dθ, grid_fractions, order, n_threads)
    n_batches, n_atoms = size(bsplines_θ, 1), size(grid_fractions, 3)
    @maybe_threads (n_threads > 1) for chunk_i in 1:n_threads
        for a in chunk_i:n_threads:n_atoms, b in 1:n_batches
            update_bsplines_inner_batch!(bsplines_θ, bsplines_dθ, grid_fractions, order, b, a)
        end
    end
    return bsplines_θ, bsplines_dθ
end

function update_bsplines_batch!(bsplines_θ, bsplines_dθ, grid_fractions, order,
                          n_threads)
    backend = get_backend(parent(bsplines_θ))
    n_threads_gpu = 128

    n_batches = size(bsplines_θ, 1)
    n_atoms   = size(grid_fractions, 3)

    kernel! = update_bsplines_kernel_batch!(backend, n_threads_gpu)
    kernel!(bsplines_θ, bsplines_dθ, grid_fractions, order; ndrange=(n_batches,n_atoms))
    return bsplines_θ, bsplines_dθ
end

@kernel function update_bsplines_kernel_batch!(bsplines_θ, bsplines_dθ, @Const(grid_fractions),
                                         order)
    b, a = @index(Global, NTuple)
    n_batches = size(bsplines_θ, 1)
    n_atoms   = size(grid_fractions, 3)

    if b <= n_batches && a <= n_atoms
        update_bsplines_inner_batch!(bsplines_θ, bsplines_dθ, grid_fractions, order, b, a)
    end
end

# The state-first grids are addressed by a state `b` plus a linear index `li` over the three
# mesh axes. Julia removed partial linear indexing, so `A[b, li]` on a 4D array is not a
# valid two-subscript access: under `@inbounds` it silently computes an unchecked index, and
# `Atomix.@atomic` bounds checks through its own array wrapper even inside `@inbounds`, which
# is how the CPU charge grid ended up corrupted. Build the full linear index explicitly.
@inline batch_linear_index(A, b, li) = li + (b - 1) * size(A, 1) * size(A, 2) * size(A, 3)

# CPU case, each thread has its own grid so the addition does not have to be atomic
@inline function add_charge_grid_batch!(charge_grid, b, li, cb, ::Val{false})
    @inbounds charge_grid[batch_linear_index(charge_grid, b, li)] += cb
    return charge_grid
end

# GPU case, where all the threads share one grid
@inline function add_charge_grid_batch!(charge_grid, b, li, cb, ::Val{true})
    @inbounds Atomix.@atomic :monotonic charge_grid[batch_linear_index(charge_grid, b, li)] += cb
    return charge_grid
end

# The per-atom arrays are stored (state, value, atom) on both backends, which is the layout
# the kernels index, so nothing has to be permuted. A lazy `PermutedDimsArray` cannot be used
# here: Adapt rebuilds it inside the kernel and its constructor is not GPU-compilable.
@inline atom_last_batch(A) = A

# GPU version, one thread per (atom, z slice) pair. `order` threads cooperate on each
# atom, which gives `order` times the parallelism of one thread per atom and makes the
# threads of an atom write neighboring grid points, as in the OpenMM implementation
@inline function spread_charge_slice_batch!(charge_grid, grid_indices, bsplines_θ, mesh_dims, order,
                                      atoms, scheduler, b, i, iz, ::Val{T}) where T
    q = effective_charge(scheduler, atoms[i], Val(T), T(b-1))
    nx, ny, nz = mesh_dims[1], mesh_dims[2], mesh_dims[3]
    @inbounds begin
        x0index, y0index, z0index = grid_indices[b, 1, i], grid_indices[b, 2, i], grid_indices[b, 3, i]
        zindex = wrap_grid_index(z0index + iz, nz)
        qz = q * bsplines_θ[b, 2*order+iz+1, i]
        for ix in 0:(order-1)
            xbase = wrap_grid_index(x0index + ix, nx) * ny * nz
            qzx = qz * bsplines_θ[b, ix+1, i]
            for iy in 0:(order-1)
                ybase = xbase + wrap_grid_index(y0index + iy, ny) * nz
                cb = qzx * bsplines_θ[b, order+iy+1, i]
                add_charge_grid_batch!(charge_grid, b, ybase + zindex + 1, cb, Val(true))
            end
        end
    end
    return charge_grid
end

function spread_charge_batch!(charge_grid::AbstractArray{T, 4}, buffer, grid_indices,
                        bsplines_θ, mesh_dims, order, atoms, scheduler, n_threads) where T
    backend = get_backend(charge_grid)
    n_threads_gpu = 128

    n_atoms = length(atoms)*order
    n_batches = size(charge_grid, 4)

    kernel! = spread_charge_kernel_batch!(backend, n_threads_gpu)
    charge_grid .= zero(T)
    kernel!(charge_grid, grid_indices, bsplines_θ, mesh_dims, order, atoms, scheduler, Val(T);
            ndrange=(n_batches,n_atoms))
    return charge_grid
end

@kernel function spread_charge_kernel_batch!(charge_grid_real, @Const(grid_indices), @Const(bsplines_θ),
                                       mesh_dims, order, atoms, scheduler, ::Val{T}) where T
    b, a = @index(Global, NTuple)
    n_batches = size(charge_grid_real, 4)
    n_atoms = length(atoms)*order

    if b <= n_batches && a <= n_atoms
        i, iz1 = fldmod1(a, order)
        spread_charge_slice_batch!(charge_grid_real, grid_indices, bsplines_θ, mesh_dims, order, atoms,
                             scheduler, b, i, iz1-1, Val(T))
    end
end

@inline function recip_conv_inner_batch!(vir_nou, recip_grid::AbstractArray{Complex{T}, 4}, bsm_x,
                           bsm_y, bsm_z, recip_box, mesh_dims, energy_units, f_div_ϵr, spectrum,
                           boxfactor, b, kx, ky, kz, ::Val{needs_vir},
                           ::Val{atomic}, slot=1) where {T, needs_vir, atomic}
    factor = spectrum.factor
    if iszero(kx) && iszero(ky) && iszero(kz)
        return zero(T) * energy_units
    end
    nx, ny, nz = mesh_dims
    maxkx, maxky, maxkz = T(0.5)*(nx+1), T(0.5)*(ny+1), T(0.5)*(nz+1)
    # The real to complex transform only keeps the modes with kz up to nz/2, and each of
    # them stands for both k and -k of the full mesh apart from the two, or one when nz is
    # odd, that are their own conjugate
    weight = (iszero(kz) || 2*kz == nz ? one(T) : T(2))
    @inbounds begin
        mx = (kx < maxkx ? kx : kx - nx)
        mhx = mx * recip_box[1][1]
        bx = boxfactor * bsm_x[kx+1]
        my = (ky < maxky ? ky : ky - ny)
        mhy = mx * recip_box[2][1] + my * recip_box[2][2]
        by = bsm_y[ky+1]
        mz = (kz < maxkz ? kz : kz - nz)
        mhz = mx * recip_box[3][1] + my * recip_box[3][2] + mz * recip_box[3][3]
        d1, d2 = reim(recip_grid[kz+1, ky+1, kx+1, b])
        m2 = mhx^2 + mhy^2 + mhz^2
        bz = bsm_z[kz+1]
        denom = m2 * bx * by * bz
        c  = exp(-factor * m2)
        eterm = f_div_ϵr * c / denom
        eterm_nou = ustrip(energy_units, eterm)
        recip_grid[kz+1, ky+1, kx+1, b] = Complex(d1*eterm_nou, d2*eterm_nou)
        struct2 = weight * (d1^2 + d2^2)

        if needs_vir
            # V*P_k = E_k * [I - 2(1 + factor*m2) * (m ⊗ m) / m2], symmetric by construction.
            Ek = eterm * struct2
            invm2 = one(T) / m2
            coeff = 2*one(T) * (one(T) + factor*m2) * invm2
            gxx = 1 - coeff*mhx*mhx
            gxy =   - coeff*mhx*mhy
            gxz =   - coeff*mhx*mhz
            gyy = 1 - coeff*mhy*mhy
            gyz =   - coeff*mhy*mhz
            gzz = 1 - coeff*mhz*mhz
            G = SMatrix{3, 3, T}(gxx, gxy, gxz,
                                 gxy, gyy, gyz,
                                 gxz, gyz, gzz)
            Ek_nou = ustrip(energy_units, Ek)
            if atomic
                for d1 in 1:3
                    for d2 in 1:3
                        Atomix.@atomic :monotonic vir_nou[b, d1, d2, slot] += Ek_nou * G[d1, d2]
                    end
                end
            else
                for d1 in 1:3, d2 in 1:3
                    vir_nou[b, d1, d2] += Ek_nou * G[d1, d2]
                end
            end
        end
    end
    return eterm * struct2
end

function recip_conv_batch!(vir, buffer_virial, recip_grid::AbstractArray{Complex{T}, 4}, buffer, bsm_x,
                     bsm_y, bsm_z, recip_box, f_div_ϵr, α, mesh_dims, boundary, energy_units,
                     n_threads, ::Val{needs_vir}, ::Val{needs_pe}, λ) where {T, needs_vir, needs_pe}
    if needs_vir
        buffer_virial .= zero(T)
    end
    spectrum = GaussianSpectrum(α, T)
    boxfactor = T(π) * volume(boundary)
    backend = get_backend(recip_grid)
    n_threads_gpu = 256

    n_batches = size(recip_grid, 4)
    len_recipg = Int(length(recip_grid)/n_batches)

    kernel! = recip_conv_kernel_batch!(backend, n_threads_gpu)
    kernel!(buffer_virial, buffer, recip_grid, bsm_x, bsm_y, bsm_z, recip_box, mesh_dims,
            energy_units, f_div_ϵr, spectrum, boxfactor, Val(needs_vir), Val(needs_pe);
            ndrange=(n_batches, len_recipg))
    if needs_vir
        # The mesh sums both k and -k, so the virial needs the same 1/2 as the energy.
        vir_slots = dropdims(sum(from_device(buffer_virial); dims=4); dims=4)
        vir .+= dropdims(sum((vir_slots .* energy_units / 2) .* (1-λ,λ), dims=1), dims=1)
    end
    # The energy is discarded when only forces are wanted, in which case the reduction
    # over the whole mesh, and the device synchronisation it forces, can be skipped
    needs_pe || return zero(T) * energy_units
    return sum(vec(sum(buffer, dims=[1,2,3])) * energy_units / 2 .* (1-λ,λ))
end

# One thread per grid point, indexed so that neighboring threads touch neighboring grid
# points. `recip_grid` is stored z fastest, so z has to be the fastest varying index of
# the launch as well.
@kernel function recip_conv_kernel_batch!(vir, esum_arr, recip_grid, @Const(bsm_x), @Const(bsm_y),
                                    @Const(bsm_z), recip_box, mesh_dims, energy_units,
                                    f_div_ϵr, spectrum, boxfactor, ::Val{needs_vir},
                                    ::Val{needs_pe}) where {needs_vir, needs_pe}
    b, li = @index(Global, NTuple)

    n_batches = size(recip_grid, 4)
    len_recipg = Int(length(recip_grid)/n_batches)

    if b <= n_batches && li <= len_recipg
        nzh = size(recip_grid, 1)
        i0 = li - 1
        kz, r = i0 % nzh, i0 ÷ nzh
        ky, kx = r % mesh_dims[2], r ÷ mesh_dims[2]
        esum = recip_conv_inner_batch!(vir, recip_grid, bsm_x, bsm_y, bsm_z, recip_box, mesh_dims,
                                 energy_units, f_div_ϵr, spectrum, boxfactor, b,
                                 kx, ky, kz, Val(needs_vir), Val(true),
                                 virial_slot(li, size(vir, 4)))
        if needs_pe
            @inbounds esum_arr[batch_linear_index(esum_arr, b, li)] = ustrip(energy_units, esum)
        end
    end
end

# GPU version, one thread per (atom, z slice) pair as for the charge spreading. Each of
# the `order` threads of an atom accumulates a partial force over its own z slice and
# adds it atomically, which gives `order` times the parallelism of one thread per atom
# and makes the threads of an atom read neighboring grid points.
@inline function interpolate_force_slice_batch!(Fs_flat, charge_grid, grid_indices, bsplines_θ,
                            bsplines_dθ, recip_box, mesh_dims, order, unit_scale, atoms,
                            scheduler, ::Val{T}, b, i, iz) where T
    nx, ny, nz = mesh_dims
    fx, fy, fz = zero(T), zero(T), zero(T)
    @inbounds begin
        q = effective_charge(scheduler, atoms[i], Val(T), T(b-1))
        x0index, y0index, z0index = grid_indices[b, 1, i], grid_indices[b, 2, i], grid_indices[b, 3, i]
        zindex = wrap_grid_index(z0index + iz, nz)
        tz, dtz = bsplines_θ[b, 2*order+iz+1, i], bsplines_dθ[b, 2*order+iz+1, i]
        for ix in 0:(order-1)
            xbase = wrap_grid_index(x0index + ix, nx) * ny * nz
            tx, dtx = bsplines_θ[b, ix+1, i], bsplines_dθ[b, ix+1, i]
            for iy in 0:(order-1)
                ybase = xbase + wrap_grid_index(y0index + iy, ny) * nz
                ty, dty = bsplines_θ[b, order+iy+1, i], bsplines_dθ[b, order+iy+1, i]
                gridvalue = charge_grid[batch_linear_index(charge_grid, b, ybase + zindex + 1)]
                fx += dtx * ty * tz * gridvalue
                fy += tx * dty * tz * gridvalue
                fz += tx * ty * dtz * gridvalue
            end
        end
        # `Fs_flat` reinterprets the force vectors as raw numbers in the force units, since
        # atomics do not work on the unitful static vectors. `recip_box` is stripped of its
        # units on the host for the same reason, with `unit_scale` putting them back.
        f1 = q * (fx*nx*recip_box[1][1])
        f2 = q * (fx*nx*recip_box[2][1] + fy*ny*recip_box[2][2])
        f3 = q * (fx*nx*recip_box[3][1] + fy*ny*recip_box[3][2] + fz*nz*recip_box[3][3])
        Atomix.@atomic :monotonic Fs_flat[b, 3*(i-1)+1] -= unit_scale * f1
        Atomix.@atomic :monotonic Fs_flat[b, 3*(i-1)+2] -= unit_scale * f2
        Atomix.@atomic :monotonic Fs_flat[b, 3*(i-1)+3] -= unit_scale * f3
    end
    return Fs_flat
end

function interpolate_force_batch!(Fs, charge_grid::AbstractArray{T, 4}, grid_indices, bsplines_θ,
                            bsplines_dθ, recip_box, mesh_dims, order, energy_units, atoms,
                            scheduler, n_threads, λ) where T
    backend = get_backend(Fs)
    AT = array_type(atoms)
    n_threads_gpu = 128
    force_units = unit(zero(eltype(eltype(Fs))))
    recip_box_nou = map(v -> ustrip.(v), recip_box)
    unit_scale = T(ustrip(force_units,
                          oneunit(T) * unit(eltype(eltype(recip_box))) * energy_units))

    n_atoms = length(atoms)*order
    n_batches = size(charge_grid, 4)
    Fs_flat = KernelAbstractions.zeros(backend, T, n_batches, length(atoms) * 3)

    kernel! = interpolate_force_kernel_batch!(backend, n_threads_gpu)
    kernel!(Fs_flat, charge_grid, grid_indices, bsplines_θ, bsplines_dθ, recip_box_nou,
            mesh_dims, order, unit_scale, atoms, scheduler, Val(T);
            ndrange=(n_batches, n_atoms))
    
    f_sum = dropdims(sum(Fs_flat .* (1-λ, λ), dims=1),dims=1)
    Fs .+= reinterpret(SVector{3, T}, f_sum) .* force_units

    return Fs
end

@kernel function interpolate_force_kernel_batch!(Fs_flat, @Const(charge_grid), @Const(grid_indices),
                        @Const(bsplines_θ), @Const(bsplines_dθ), recip_box, mesh_dims, order,
                        unit_scale, @Const(atoms), scheduler, ::Val{T}) where T
    b, ti = @index(Global, NTuple)
    n_batches = size(charge_grid, 4)
    n_atoms = length(atoms)*order

    if b <= n_batches && ti <= n_atoms
        i, iz1 = fldmod1(ti, order)
        interpolate_force_slice_batch!(Fs_flat, charge_grid, grid_indices, bsplines_θ,
                    bsplines_dθ, recip_box, mesh_dims, order, unit_scale, atoms, scheduler,
                    Val(T), b, i, iz1-1)
    end
end

function ewald_pe_forces!(Fs, vir, inter::PME_λ{T}, atoms, coords, boundary, force_units,
                          energy_units, ::Val{needs_vir}, calculate_forces=true,
                          ::Val{needs_pe}=Val(true), ::Val{TH}=Val(Float64);
                          n_threads::Integer=Threads.nthreads()) where {T, TH, needs_vir, needs_pe}
    n_thr = (inter.grad_safe ? 1 : n_threads) # Enzyme error with multiple threads
    order, ϵr, α, mesh_dims, λ = inter.order, inter.ϵr, inter.α, inter.mesh_dims, inter.λ
    V = volume(boundary)
    f_div_ϵr = inter.coulomb_const / ϵr

    recip_box = invert_box_vectors(boundary)
    grid_indices, grid_fractions = atom_last_batch(inter.grid_indices), atom_last_batch(inter.grid_fractions)
    bsplines_θ, bsplines_dθ = atom_last_batch(inter.bsplines_θ), atom_last_batch(inter.bsplines_dθ)
    charge_grid, recip_grid = inter.charge_grid, inter.recip_grid
    grid_placement_batch!(grid_indices, grid_fractions, coords, recip_box, mesh_dims, n_thr)
    update_bsplines_batch!(bsplines_θ, bsplines_dθ, grid_fractions, order, n_thr)
    spread_charge_batch!(charge_grid, inter.charge_grid_buffer, grid_indices,
                    bsplines_θ, mesh_dims, order, atoms, inter.scheduler,
                    Molly.n_spread_threads(n_thr))

    Molly.grad_safe_fft!(charge_grid, recip_grid, inter.fft_plan)

    reciprocal_space_E = Molly.recip_conv_batch!(vir, inter.virial_buffer, recip_grid,
                    inter.recip_conv_buffer, inter.bsplines_moduli_x, inter.bsplines_moduli_y,
                    inter.bsplines_moduli_z, recip_box, f_div_ϵr, α, mesh_dims, boundary,
                    energy_units, n_thr, Val(needs_vir), Val(needs_pe), λ)

    # The backward transform is only needed for the forces
    if calculate_forces
        Molly.grad_safe_bfft!(charge_grid, recip_grid, inter.bfft_plan)
        Molly.interpolate_force_batch!(Fs, charge_grid, grid_indices, bsplines_θ,
                            bsplines_dθ, recip_box, mesh_dims, order, energy_units, atoms,
                            inter.scheduler, n_thr, λ)
    end

    if needs_pe || needs_vir
        if isnothing(inter.pc_sum) || inter.grad_safe
            atoms_cpu = from_device(atoms)
            cA = [effective_charge(inter.scheduler, atom, Val(T), T(0)) for atom in atoms_cpu]
            cB = [effective_charge(inter.scheduler, atom, Val(T), T(1)) for atom in atoms_cpu]
            pc_sum      = (sum_float_type(identity, TH, cA), sum_float_type(identity, TH, cB))
            pc_abs2_sum = (sum_float_type(abs2, TH, cA), sum_float_type(abs2, TH, cB))
        else
            pc_sum, pc_abs2_sum = TH.(inter.pc_sum), TH.(inter.pc_abs2_sum)
        end
        f_h, α_h, V_h = TH(f_div_ϵr), TH(α), TH(V)
        factor1 = -f_h * TH(π) / (2 * V_h * α_h^2)
        factor2 = -f_h * α_h / sqrt(TH(π))
        charge_E = factor1 .* (pc_sum .^ 2)
        self_E   = (factor2 .* pc_abs2_sum) .+ charge_E
        λ_weights = (1 - TH(λ), TH(λ))
        self_E_scalar = self_E ⋅ λ_weights

        if needs_vir
            # Since charge_E = -A/V, affine box differentiation gives W = charge_E * I.
            charge_E_scalar = charge_E ⋅ λ_weights
            vir .+= charge_E_scalar .* I(3)
        end
        if needs_pe
            return reciprocal_space_E + self_E_scalar
        end
    end
    return nothing
end

# The number of threads a PME on CPU was set up for, which sets the size of its buffers
pme_n_threads(pme) = (pme.recip_conv_buffer isa Vector ? length(pme.recip_conv_buffer) :
                      Threads.nthreads())

# PME is rebuilt through its constructor, which sets up the grids, buffers and FFT plans.
#   α is kept from the original, as it is in CoulombEwald and EwaldExclusionData.
# Built again for the new atoms and boundary, through the constructor of the method with
#   the settings of `mesh_conversion_kwargs`
function convert_component(c::SystemConversion{<:Any, <:Any, TH}, m::MeshEwald) where TH
    m_new = mesh_constructor(m)(
        convert_component(c, m.dist_cutoff),
        c.atoms,
        c.boundary;
        error_tol=convert_component(c, m.error_tol),
        ϵr=convert_component(c, m.ϵr),
        coulomb_const=convert_component(c, m.coulomb_const),
        # The charge sums are not stored for gradient safe PME, so fixed charges are not
        #   assumed in that case
        fixed_charges=!isnothing(m.pc_sum),
        mesh_dims=m.mesh_dims,
        scheduler=convert_component(c, m.scheduler),
        float_type_high=TH,
        grad_safe=c.grad_safe,
        n_threads=pme_n_threads(m),
        mesh_conversion_kwargs(c, m)...,
    )
    return converted_split(c, m_new, m)
end

mesh_constructor(::PME) = PME
mesh_conversion_kwargs(c, m::PME) = (order=m.order,)

# α is converted rather than found again from the converted `error_tol`
converted_split(c, m_new, m::PME) = replace_fields(m_new, (split=convert_component(c, m.split),))

# The λ field holds the mesh weight rather than λ, so it is kept from the original
function convert_component(c::SystemConversion, pme::PME_λ)
    pme_new = PME_λ(
        convert_component(c, pme.dist_cutoff),
        c.atoms,
        c.boundary;
        error_tol=convert_component(c, pme.error_tol),
        order=pme.order,
        ϵr=convert_component(c, pme.ϵr),
        coulomb_const=convert_component(c, pme.coulomb_const),
        fixed_charges=false,
        mesh_dims=pme.mesh_dims,
        scheduler=convert_component(c, pme.scheduler),
        grad_safe=c.grad_safe,
        n_threads=pme_n_threads(pme),
    )
    return replace_fields(pme_new, (α=convert_component(c, pme.α),
                                    λ=convert_component(c, pme.λ)))
end
