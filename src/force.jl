# See https://arxiv.org/pdf/1401.1181.pdf for applying forces to atoms
# See OpenMM documentation and Gromacs manual for other aspects of forces

export
    accelerations,
    force,
    SpecificForce1Atoms,
    SpecificForce2Atoms,
    SpecificForce3Atoms,
    SpecificForce4Atoms,
    SpecificForce5Atoms,
    forces,
    forces_virial

@public force_gpu,
    pairwise_force,
    zero_forces,
    forces!

# Apply F = ma but give massless particles zero acceleration
calc_accels(f, m) = (iszero(m) ? zero(f / oneunit(m)) : (f / m))

"""
    accelerations(system, neighbors=find_neighbors(system), step_n=0;
                  n_threads=Threads.nthreads(), pairwise_inters=system.pairwise_inters,
                  specific_inter_lists=system.specific_inter_lists,
                  general_inters=system.general_inters, visit_state=false, strictness=:warn)

Calculate the accelerations of all atoms in a system using the pairwise,
specific and general interactions and Newton's second law of motion.

`visit_state=true` marks the current state as visited by a simulation, which lets
history-dependent general interactions such as [`Metadynamics`](@ref) update.
"""
function accelerations(sys; n_threads::Integer=Threads.nthreads(), kwargs...)
    return accelerations(sys, find_neighbors(sys; n_threads=n_threads);
                         n_threads=n_threads, kwargs...)
end

function accelerations(sys, neighbors, step_n::Integer=0; kwargs...)
    fs = forces(sys, neighbors, step_n; kwargs...)
    return calc_accels.(fs, masses(sys))
end

"""
    force(inter, vec_ij, atom_i, atom_j, force_units, special, coord_i, coord_j,
          boundary, velocity_i, velocity_j, step_n)
    force(inter, coord_i, boundary, atom_i, force_units, velocity_i, step_n, data)
    force(inter, coord_i, coord_j, boundary, atom_i, atom_j, force_units, velocity_i,
          velocity_j, step_n, data)
    force(inter, coord_i, coord_j, coord_k, boundary, atom_i, atom_j, atom_k,
          force_units, velocity_i, velocity_j, velocity_k, step_n, data)
    force(inter, coord_i, coord_j, coord_k, coord_l, boundary, atom_i, atom_j, atom_k,
          atom_l, force_units, velocity_i, velocity_j, velocity_k, velocity_l, step_n, data)
    force(inter, coord_i, coord_j, coord_k, coord_l, coord_m, boundary, atom_i, atom_j,
          atom_k, atom_l, atom_m, force_units, velocity_i, velocity_j, velocity_k,
          velocity_l, velocity_m, step_n, data)

Calculate the force between atoms due to a given interaction type.

For pairwise interactions returns a single force vector and for specific interactions
returns a type such as [`SpecificForce2Atoms`](@ref).
Custom pairwise and specific interaction types should implement this function.
Pairwise interactions can use [`Molly.pairwise_force`](@ref) to apply a cutoff.
A GPU-specific version can be defined with [`Molly.force_gpu`](@ref), but this
is not generally required.
"""
function force end

"""
Calculate the force between atoms due to a given interaction type on GPU.

See [`force`](@ref) for more details.
This function is only required when a different code path is required on CPU and GPU.
"""
@inline force_gpu(inter, dr, ai, aj, fu, sp, ci, cj, bnd, vi, vj, sn) = force(inter, dr, ai, aj, fu, sp, ci, cj, bnd, vi, vj, sn)
@inline force_gpu(inter, ci, bnd, ai, fu, vi, sn, data) = force(inter, ci, bnd, ai, fu, vi, sn, data)
@inline force_gpu(inter, ci, cj, bnd, ai, aj, fu, vi, vj, sn, data) = force(inter, ci, cj, bnd, ai, aj, fu, vi, vj, sn, data)
@inline force_gpu(inter, ci, cj, ck, bnd, ai, aj, ak, fu, vi, vj, vk, sn, data) = force(inter, ci, cj, ck, bnd, ai, aj, ak, fu, vi, vj, vk, sn, data)
@inline force_gpu(inter, ci, cj, ck, cl, bnd, ai, aj, ak, al, fu, vi, vj, vk, vl, sn, data) = force(inter, ci, cj, ck, cl, bnd, ai, aj, ak, al, fu, vi, vj, vk, vl, sn, data)
@inline force_gpu(inter, ci, cj, ck, cl, cm, bnd, ai, aj, ak, al, am, fu, vi, vj, vk, vl, vm, sn, data) = force(inter, ci, cj, ck, cl, cm, bnd, ai, aj, ak, al, am, fu, vi, vj, vk, vl, vm, sn, data)

@inline zero_pairwise_force(dr, force_units) = ustrip.(zero(dr)) * force_units

@inline function zero_pairwise_force(dr::SVector{N, <:Unitful.Quantity{T}}, force_units) where {N, T}
    return zero(SVector{N, T}) * force_units
end

@inline function zero_pairwise_force(dr::SVector{N, T}, ::typeof(NoUnits)) where {N, T <: AbstractFloat}
    return zero(SVector{N, T})
end

@inline function radial_force_vector(f, r, dr, force_units)
    return iszero_value(r) ? zero_pairwise_force(dr, force_units) : (f / r) * dr
end

#=
Exponential for pairwise interactions. In Float32 this is `Base.FastMath.exp_fast`, which
on CUDA GPUs is the hardware approximation used by nvcc's `--use_fast_math` and by OpenMM,
with a relative error of about 1e-6 for the arguments of the interactions. On the CPU it
gives the same values as `exp` apart from flushing subnormal results to zero. Enzyme
differentiates it as `exp`. Other types, including Float64, use `exp`.

Pairwise interactions also find `r = sqrt(r2)` and `inv_r = inv(r)` once and multiply by
`inv_r` rather than dividing by `r` repeatedly, as divisions are slow on the CPU and use the
same limited unit as square roots on the GPU, where the fast math of the CUDA pairwise
kernels gives a square root and a reciprocal square root of `r2`. Finding `inv_r` first and
`r` as `r2 * inv_r` gives the same instructions on the GPU but a longer chain of dependent
operations on the CPU.
=#
@inline fast_exp(x::Float32) = Base.FastMath.exp_fast(x)
@inline fast_exp(x) = exp(x)

@inline function sum_pairwise_forces(inters::Tuple{T}, dr, atom_i, atom_j, force_units,
                                     special, coord_i, coord_j, boundary, vel_i, vel_j,
                                     step_n) where {T}
    return force(inters[1], dr, atom_i, atom_j, force_units, special, coord_i, coord_j,
                 boundary, vel_i, vel_j, step_n)
end

@inline function sum_pairwise_forces(inters::Tuple, dr, atom_i, atom_j, force_units,
                                     special, coord_i, coord_j, boundary, vel_i, vel_j, step_n)
    return force(first(inters), dr, atom_i, atom_j, force_units, special, coord_i, coord_j,
                 boundary, vel_i, vel_j, step_n) +
           sum_pairwise_forces(Base.tail(inters), dr, atom_i, atom_j, force_units, special,
                               coord_i, coord_j, boundary, vel_i, vel_j, step_n)
end

"""
    pairwise_force(inter, r, params)

Calculate the force magnitude between two atoms separated by distance `r` due to a
pairwise interaction.

A positive force causes the atoms to move apart.
This function is used in [`force`](@ref) to apply cutoff strategies by calculating
the force at different values of `r`.
Consequently, the parameters `params` should not include terms that depend on distance.
"""
function pairwise_force end

"""
    SpecificForce1Atoms(f1)

Force on one atom arising from an interaction such as a position restraint.
"""
struct SpecificForce1Atoms{D, T}
    f1::SVector{D, T}
end

"""
    SpecificForce2Atoms(f1, f2)

Forces on two atoms arising from an interaction such as a bond potential.
"""
struct SpecificForce2Atoms{D, T}
    f1::SVector{D, T}
    f2::SVector{D, T}
end

"""
    SpecificForce3Atoms(f1, f2, f3)

Forces on three atoms arising from an interaction such as a bond angle potential.
"""
struct SpecificForce3Atoms{D, T}
    f1::SVector{D, T}
    f2::SVector{D, T}
    f3::SVector{D, T}
end

"""
    SpecificForce4Atoms(f1, f2, f3, f4)

Forces on four atoms arising from an interaction such as a torsion potential.
"""
struct SpecificForce4Atoms{D, T}
    f1::SVector{D, T}
    f2::SVector{D, T}
    f3::SVector{D, T}
    f4::SVector{D, T}
end

"""
    SpecificForce5Atoms(f1, f2, f3, f4, f5)

Forces on five atoms arising from an interaction such as a CMAP torsion potential.
"""
struct SpecificForce5Atoms{D, T}
    f1::SVector{D, T}
    f2::SVector{D, T}
    f3::SVector{D, T}
    f4::SVector{D, T}
    f5::SVector{D, T}
end

function SpecificForce1Atoms(f1::StaticArray{Tuple{D}, T}) where {D, T}
    return SpecificForce1Atoms{D, T}(f1)
end

function SpecificForce2Atoms(f1::StaticArray{Tuple{D}, T}, f2::StaticArray{Tuple{D}, T}) where {D, T}
    return SpecificForce2Atoms{D, T}(f1, f2)
end

function SpecificForce3Atoms(f1::StaticArray{Tuple{D}, T}, f2::StaticArray{Tuple{D}, T},
                             f3::StaticArray{Tuple{D}, T}) where {D, T}
    return SpecificForce3Atoms{D, T}(f1, f2, f3)
end

function SpecificForce4Atoms(f1::StaticArray{Tuple{D}, T}, f2::StaticArray{Tuple{D}, T},
                             f3::StaticArray{Tuple{D}, T}, f4::StaticArray{Tuple{D}, T}) where {D, T}
    return SpecificForce4Atoms{D, T}(f1, f2, f3, f4)
end

function SpecificForce5Atoms(f1::StaticArray{Tuple{D}, T}, f2::StaticArray{Tuple{D}, T},
                             f3::StaticArray{Tuple{D}, T}, f4::StaticArray{Tuple{D}, T},
                             f5::StaticArray{Tuple{D}, T}) where {D, T}
    return SpecificForce5Atoms{D, T}(f1, f2, f3, f4, f5)
end

Base.:+(x::SpecificForce1Atoms, y::SpecificForce1Atoms) = SpecificForce1Atoms(x.f1 + y.f1)
Base.:+(x::SpecificForce2Atoms, y::SpecificForce2Atoms) = SpecificForce2Atoms(x.f1 + y.f1, x.f2 + y.f2)
Base.:+(x::SpecificForce3Atoms, y::SpecificForce3Atoms) = SpecificForce3Atoms(x.f1 + y.f1, x.f2 + y.f2, x.f3 + y.f3)
Base.:+(x::SpecificForce4Atoms, y::SpecificForce4Atoms) = SpecificForce4Atoms(x.f1 + y.f1, x.f2 + y.f2, x.f3 + y.f3, x.f4 + y.f4)
Base.:+(x::SpecificForce5Atoms, y::SpecificForce5Atoms) = SpecificForce5Atoms(x.f1 + y.f1, x.f2 + y.f2, x.f3 + y.f3, x.f4 + y.f4, x.f5 + y.f5)

Base.:*(λ::Number, x::SpecificForce1Atoms) = SpecificForce1Atoms(λ * x.f1)
Base.:*(λ::Number, x::SpecificForce2Atoms) = SpecificForce2Atoms(λ * x.f1, λ * x.f2)
Base.:*(λ::Number, x::SpecificForce3Atoms) = SpecificForce3Atoms(λ * x.f1, λ * x.f2, λ * x.f3)
Base.:*(λ::Number, x::SpecificForce4Atoms) = SpecificForce4Atoms(λ * x.f1, λ * x.f2, λ * x.f3, λ * x.f4)
Base.:*(λ::Number, x::SpecificForce5Atoms) = SpecificForce5Atoms(λ * x.f1, λ * x.f2, λ * x.f3, λ * x.f4, λ * x.f5)

const INVALID_BUFFER_STEP = -1

# Tracks which step cached virial and pressure buffers are valid for.
mutable struct BufferValidity
    interaction_virial_step::Int
    constraint_virial_step::Int
    total_virial_step::Int
    pressure_step::Int
    pre_coupling_virial_step::Int
    pre_coupling_pressure_step::Int
end

BufferValidity() = BufferValidity(
    INVALID_BUFFER_STEP,
    INVALID_BUFFER_STEP,
    INVALID_BUFFER_STEP,
    INVALID_BUFFER_STEP,
    INVALID_BUFFER_STEP,
    INVALID_BUFFER_STEP,
)

function invalidate_interaction_virial!(v::BufferValidity)
    v.interaction_virial_step = INVALID_BUFFER_STEP
    return v
end

function invalidate_total_virial!(v::BufferValidity)
    v.total_virial_step = INVALID_BUFFER_STEP
    return v
end

function invalidate_pressure!(v::BufferValidity)
    v.pressure_step = INVALID_BUFFER_STEP
    return v
end

function invalidate_pre_coupling_pressure!(v::BufferValidity)
    v.pre_coupling_pressure_step = INVALID_BUFFER_STEP
    return v
end

function mark_interaction_virial!(v::BufferValidity, step_n::Integer)
    v.interaction_virial_step = Int(step_n)
    invalidate_total_virial!(v)
    return v
end

function mark_constraint_virial!(v::BufferValidity, step_n::Integer)
    v.constraint_virial_step = Int(step_n)
    return v
end

function mark_total_virial!(v::BufferValidity, step_n::Integer)
    v.total_virial_step = Int(step_n)
    return v
end

function mark_pressure!(v::BufferValidity, step_n::Integer)
    v.pressure_step = Int(step_n)
    return v
end

function mark_pre_coupling_virial!(v::BufferValidity, step_n::Integer)
    v.pre_coupling_virial_step = Int(step_n)
    return v
end

function mark_pre_coupling_pressure!(v::BufferValidity, step_n::Integer)
    v.pre_coupling_pressure_step = Int(step_n)
    return v
end

function has_interaction_virial(v::BufferValidity, step_n::Integer)
    return v.interaction_virial_step == step_n
end

function has_constraint_virial(v::BufferValidity, step_n::Integer)
    return v.constraint_virial_step == step_n
end

function has_total_virial(v::BufferValidity, step_n::Integer)
    return v.total_virial_step == step_n
end

function has_pressure(v::BufferValidity, step_n::Integer)
    return v.pressure_step == step_n
end

function has_pre_coupling_virial(v::BufferValidity, step_n::Integer)
    return v.pre_coupling_virial_step == step_n
end

function has_pre_coupling_pressure(v::BufferValidity, step_n::Integer)
    return v.pre_coupling_pressure_step == step_n && has_pre_coupling_virial(v, step_n)
end

function has_interaction_virial(buffers, step_n::Integer)
    return has_interaction_virial(buffers.validity, step_n)
end

function has_constraint_virial(buffers, step_n::Integer)
    return has_constraint_virial(buffers.validity, step_n)
end

function has_total_virial(buffers, step_n::Integer)
    return has_total_virial(buffers.validity, step_n)
end

function has_pressure(buffers, step_n::Integer)
    return has_pressure(buffers.validity, step_n)
end

function has_pre_coupling_virial(buffers, step_n::Integer)
    return has_pre_coupling_virial(buffers.validity, step_n)
end

function has_pre_coupling_pressure(buffers, step_n::Integer)
    return has_pre_coupling_pressure(buffers.validity, step_n)
end

function clear_constraint_virial!(buffers, step_n::Integer)
    fill!(buffers.constraint_virial, zero(eltype(buffers.constraint_virial)))
    fill!(buffers.constraint_virial_nounits, zero(eltype(buffers.constraint_virial_nounits)))
    mark_constraint_virial!(buffers.validity, step_n)
    invalidate_total_virial!(buffers.validity)
    invalidate_pressure!(buffers.validity)
    return buffers
end

clear_constraint_virial!(buffers, sys, step_n::Integer) = clear_constraint_virial!(buffers, step_n)

function constraint_virial_nounits(buffers, contribution)
    e_unit = unit(eltype(buffers.constraint_virial))
    if e_unit == NoUnits
        return ustrip.(contribution)
    else
        return ustrip.(e_unit, contribution)
    end
end

function accumulate_constraint_virial!(buffers, contribution)
    buffers.constraint_virial_nounits .+= constraint_virial_nounits(buffers, contribution)
    invalidate_total_virial!(buffers.validity)
    invalidate_pressure!(buffers.validity)
    return buffers
end

function accumulate_constraint_virial!(buffers, contribution, context)
    context.needs_virial || return buffers
    return accumulate_constraint_virial!(buffers, contribution .* context.virial_scale)
end

#=
Each thread adds to one of `n_virial_slots` copies of the tensor, chosen from its index
with `virial_slot`, and the copies are summed into the tensor with `fold_virial_slots!`
before it is read. The number of slots is a power of two so that the slot is a mask of
the index.
=#
const n_virial_slots = 512

@inline virial_slot(i::Integer, n_slots::Integer) = ((i - 1) & (n_slots - 1)) + 1

# The potential energy kernels add into one of `n_energy_slots` entries of the energy buffer
#   in the same way, as every pair adding into a single entry serialises on that address;
#   the entries are summed when the energy is read
const n_energy_slots = 512
@inline energy_slot(i::Integer, n_slots::Integer) = virial_slot(i, n_slots)

# The slots of a D x D virial tensor without units, as an array of size (D, D, n_slots)
function virial_slots_array(vir_nounits::AbstractArray{T, 2}) where T
    slots = similar(vir_nounits, size(vir_nounits, 1), size(vir_nounits, 2), n_virial_slots)
    fill!(slots, zero(T))
    return slots
end

pre_coupling_ref() = Ref{Any}(nothing)
constraint_scratch_ref() = Ref{Any}(nothing)

struct BuffersCPU{F, A, V, VN, VC, KT, PT, VG}
    fs_nounits::F
    fs_chunks::A
    virial::V
    vir_nounits::VN
    vir_chunks::VC
    constraint_virial::V
    constraint_virial_nounits::VN
    constraint_virial_chunks::VC
    kin_tensor::KT
    pres_tensor::PT
    pre_coupling_virial::Base.RefValue{Any}
    pre_coupling_kin_tensor::Base.RefValue{Any}
    pre_coupling_volume::Base.RefValue{Any}
    constraint_coords_buffer::Base.RefValue{Any}
    constraint_velocities_buffer::Base.RefValue{Any}
    constraint_preview_coords_buffer::Base.RefValue{Any}
    constraint_preview_velocities_buffer::Base.RefValue{Any}
    virtual_site_groups::VG
    validity::BufferValidity
end

function BuffersCPU(fs_nounits, fs_chunks, virial, vir_nounits, vir_chunks,
                    kin_tensor, pres_tensor, virtual_site_groups)
    constraint_virial = zero(virial)
    constraint_virial_nounits = zero(vir_nounits)
    constraint_virial_chunks = similar(vir_chunks)
    for i in eachindex(vir_chunks)
        constraint_virial_chunks[i] = zero(vir_chunks[i])
    end
    return BuffersCPU(fs_nounits, fs_chunks, virial, vir_nounits, vir_chunks,
                      constraint_virial, constraint_virial_nounits,
                      constraint_virial_chunks, kin_tensor, pres_tensor,
                      pre_coupling_ref(), pre_coupling_ref(), pre_coupling_ref(),
                      constraint_scratch_ref(), constraint_scratch_ref(),
                      constraint_scratch_ref(), constraint_scratch_ref(),
                      virtual_site_groups, BufferValidity())
end

function BuffersCPU(fs_nounits, fs_chunks, virial, vir_nounits, vir_chunks,
                    constraint_virial, constraint_virial_nounits,
                    constraint_virial_chunks, kin_tensor, pres_tensor,
                    virtual_site_groups)
    return BuffersCPU(fs_nounits, fs_chunks, virial, vir_nounits, vir_chunks,
                      constraint_virial, constraint_virial_nounits,
                      constraint_virial_chunks, kin_tensor, pres_tensor,
                      pre_coupling_ref(), pre_coupling_ref(), pre_coupling_ref(),
                      constraint_scratch_ref(), constraint_scratch_ref(),
                      constraint_scratch_ref(), constraint_scratch_ref(),
                      virtual_site_groups, BufferValidity())
end

function init_buffers!(sys::System{D, <:Any, <:Any, TH}, n_threads) where {D, TH}
    fs_nounits    = ustrip_vec.(zero(sys.coords))
    vir           = zeros(TH, D, D) .* sys.energy_units
    vir_nounits   = ustrip_vec.(zero(vir))
    constr_vir    = zero(vir)
    constr_vir_nu = zero(vir_nounits)
    kin           = zero(vir)
    pres          = zero(vir_nounits) .* pressure_units(sys)
    # Enzyme errors with nothing when n_threads is 1
    n_copies = (n_threads == 1 ? 0 : n_threads)
    fs_chunks         = [zero(fs_nounits)  for _ in 1:n_copies]
    vir_chunks        = [zero(vir_nounits) for _ in 1:n_copies]
    constr_vir_chunks = [zero(vir_nounits) for _ in 1:n_copies]
    # The groups of virtual sites whose forces can be distributed in parallel, or nothing
    #   for systems without a typed array of virtual sites
    vs_groups = virtual_site_groups(sys.virtual_sites, length(sys))
    return BuffersCPU(
        fs_nounits, fs_chunks,
        vir, vir_nounits, vir_chunks,
        constr_vir, constr_vir_nu, constr_vir_chunks,
        kin,
        pres,
        pre_coupling_ref(), pre_coupling_ref(), pre_coupling_ref(),
        constraint_scratch_ref(), constraint_scratch_ref(), constraint_scratch_ref(),
        constraint_scratch_ref(),
        vs_groups,
        BufferValidity(),
    )
end

upper_tile_count(n_blocks::Integer) = (Int64(n_blocks) * (Int64(n_blocks) + 1)) ÷ 2

# Number of nodes above the blocks in the tree of block bounding boxes used by the tiled
#   tile search, where level k has cld(n_blocks, 2^k) nodes and the top level one node
function block_tree_n_nodes(n_blocks::Integer)
    n_nodes, n = 0, n_blocks
    while n > 1
        n = cld(n, 2)
        n_nodes += n
    end
    return n_nodes
end

#=
    BuffersGPU

Mutable struct holding GPU-resident buffers and state for pairwise force and
energy calculations.

# Fields
- `fs_mat`: Force matrix of size `(D, N)`.
- `pe_vec_nounits`: Vector of `n_energy_slots` entries that the potential energy kernels add
  into, see `energy_slot`, summed when the energy is read.
- `virial`: 3x3 virial tensor (with units).
- `virial_nounits`: 3x3 virial tensor on GPU (without units).
- `constraint_virial`: 3x3 constraint virial tensor (with units).
- `constraint_virial_nounits`: 3x3 constraint virial tensor on GPU (without units).
- `virial_slots`, `constraint_virial_slots`: the copies of the virial tensors that the
  kernels add to, of size `(3, 3, n_virial_slots)`, see `virial_slot`.
- `kin_tensor`: 3x3 kinetic energy tensor (with units).
- `pres_tensor`: 3x3 pressure tensor (with units).
- `pre_coupling_virial`, `pre_coupling_kin_tensor`, `pre_coupling_volume`:
  Optional state used by pressure/virial loggers after coordinate-scaling coupling.
- `constraint_coords_buffer`, `constraint_velocities_buffer`,
  `constraint_preview_coords_buffer`, `constraint_preview_velocities_buffer`:
  Reusable scratch arrays for constraint virial snapshots and initial-step previews.
- `validity`: Step metadata describing which tensor buffers are current.
- `box_mins`, `box_maxs`: Bounding boxes for each 32-atom block.
- `tree_mins`, `tree_maxs`: Bounding boxes of runs of consecutive blocks, the internal
  nodes of the tree searched for interacting tiles in large systems.
- `reorder_seq`, `reorder_codes`, `reorder_seq_inv`: the order of the atoms along the
  space-filling curve of the [`GPUNeighborFinder`](@ref), their codes along the curve and
  the inverse order, for reordering atoms on the GPU.
- `excluded_pos`, `special_pos`: reordered position of the partner atom of each entry
  of the sparse excluded and special lists of a [`GPUNeighborFinder`](@ref).
- `block_exc_min`, `block_exc_max`: for each 32-atom block, the lowest and highest
  block holding an exception partner of one of its atoms, used to rule out
  exceptions in most tiles without looking at the atoms.
- `interacting_tiles_i`, `interacting_tiles_j`, `interacting_tiles_type`:
  parallel 1D vectors describing the compact list of tiles currently inside the
  interaction cutoff.
- `interacting_tiles_diag`: per-tile bitmask of which of the 32 inner-loop
  iterations of the pairwise kernels contain at least one in-range atom pair,
  so the rest can be skipped.
- `num_interacting_tiles`: device-side atomic counter for the number of valid
  entries in the interacting-tile vectors.
- `interacting_tiles_overflow`: device-side overflow flag set when the compact
  tile list exceeds the allocated capacity.
- `coords_reordered`, `velocities_reordered`, `atoms_reordered`: Cached reordered arrays.
- `fs_mat_reordered`: Force matrix in reordered space.
- `step_n_preprocessed`: Last simulation step where preprocessing was done.
- `sparse_pair_generation`: sparse-pair generation reflected in the cached masks
  and tile metadata.
- `reorder_generation`, `tile_generation`: the [`GPUNeighborFinder`](@ref) rebuild
  counts reflected in the cached atom order and tile list, which
  [`find_neighbors`](@ref) increases when they are due to be rebuilt.
- `num_pairs`: host-side cached copy of the current interacting-tile count,
  used to size kernel launches.
- `num_tile_candidates`: the number of tiles found by the last search for interacting
  tiles, before those without an atom pair within the cutoff were removed, used to
  choose how the next search is done.
- `neighbor_reference`: the coordinates and boundary that the interacting-tile list
  was built from, or `nothing` before the list is built or when it is rebuilt every
  time. Used by a [`GPUNeighborFinder`](@ref) with `auto_update` to decide when to
  refresh the list.
- `tile_scratch`: scratch memory of the tiled kernels that is reused between calls, such
  as the workspace of the sort of the reordering curve codes, see `TileScratch`.

Every buffer takes memory proportional to the number of atoms or the number of
exceptions, apart from the interacting-tile vectors which are sized from the number
of atom blocks.
The reordered atom order, block, tile, exception and reordered buffers are only used by the
tiled kernels of [`GPUNeighborFinder`](@ref), so they are empty for other neighbor
finders.
=#
mutable struct BuffersGPU{F, P, V, VN, VS, KT, PT, C, M, IT, ITT, ITD, NIT, OIT, CR, VR,
                          AR, FMR}
    fs_mat::F
    pe_vec_nounits::P
    virial::V
    virial_nounits::VN
    constraint_virial::V
    constraint_virial_nounits::VN
    virial_slots::VS
    constraint_virial_slots::VS
    kin_tensor::KT
    pres_tensor::PT
    pre_coupling_virial::Base.RefValue{Any}
    pre_coupling_kin_tensor::Base.RefValue{Any}
    pre_coupling_volume::Base.RefValue{Any}
    constraint_coords_buffer::Base.RefValue{Any}
    constraint_velocities_buffer::Base.RefValue{Any}
    constraint_preview_coords_buffer::Base.RefValue{Any}
    constraint_preview_velocities_buffer::Base.RefValue{Any}
    unwrapped_coords::Base.RefValue{Any}
    validity::BufferValidity
    box_mins::C
    box_maxs::C
    tree_mins::C
    tree_maxs::C
    reorder_seq::M
    reorder_codes::M
    reorder_seq_inv::M
    excluded_pos::M
    special_pos::M
    block_exc_min::M
    block_exc_max::M
    interacting_tiles_i::IT
    interacting_tiles_j::IT
    interacting_tiles_type::ITT
    interacting_tiles_diag::ITD
    num_interacting_tiles::NIT
    interacting_tiles_overflow::OIT
    coords_reordered::CR
    velocities_reordered::VR
    atoms_reordered::AR
    fs_mat_reordered::FMR
    grad_scratch::Base.RefValue{Any}
    step_n_preprocessed::Int
    sparse_pair_generation::UInt64
    reorder_generation::UInt64
    tile_generation::UInt64
    num_pairs::Int
    num_tile_candidates::Int
    neighbor_reference::Base.RefValue{Any}
    tile_scratch::Base.RefValue{Any}
end

function BuffersGPU(fs_mat, pe_vec_nounits, virial, virial_nounits, kin_tensor, pres_tensor,
                    box_mins, box_maxs, tree_mins, tree_maxs, reorder_seq, reorder_codes,
                    reorder_seq_inv, excluded_pos, special_pos,
                    block_exc_min, block_exc_max,
                    interacting_tiles_i, interacting_tiles_j, interacting_tiles_type,
                    interacting_tiles_diag, num_interacting_tiles,
                    interacting_tiles_overflow, coords_reordered,
                    velocities_reordered, atoms_reordered, fs_mat_reordered,
                    step_n_preprocessed, sparse_pair_generation, num_pairs)
    constraint_virial = zero(virial)
    constraint_virial_nounits = similar(virial_nounits)
    fill!(constraint_virial_nounits, zero(eltype(virial_nounits)))
    virial_slots = virial_slots_array(virial_nounits)
    constraint_virial_slots = virial_slots_array(virial_nounits)
    return BuffersGPU(fs_mat, pe_vec_nounits, virial, virial_nounits,
                      constraint_virial, constraint_virial_nounits, virial_slots,
                      constraint_virial_slots, kin_tensor, pres_tensor,
                      pre_coupling_ref(), pre_coupling_ref(), pre_coupling_ref(),
                      constraint_scratch_ref(), constraint_scratch_ref(),
                      constraint_scratch_ref(), constraint_scratch_ref(),
                      Ref{Any}(nothing),
                      BufferValidity(), box_mins, box_maxs, tree_mins, tree_maxs, reorder_seq,
                      reorder_codes, reorder_seq_inv,
                      excluded_pos, special_pos, block_exc_min, block_exc_max,
                      interacting_tiles_i,
                      interacting_tiles_j, interacting_tiles_type, interacting_tiles_diag,
                      num_interacting_tiles,
                      interacting_tiles_overflow, coords_reordered, velocities_reordered,
                      atoms_reordered, fs_mat_reordered, Base.RefValue{Any}(nothing),
                      step_n_preprocessed, sparse_pair_generation, UInt64(0), UInt64(0),
                      num_pairs, num_pairs, Base.RefValue{Any}(nothing),
                      Base.RefValue{Any}(nothing))
end

function clear_constraint_virial!(buffers::BuffersCPU, step_n::Integer)
    fill!(buffers.constraint_virial, zero(eltype(buffers.constraint_virial)))
    fill!(buffers.constraint_virial_nounits, zero(eltype(buffers.constraint_virial_nounits)))
    for chunk in buffers.constraint_virial_chunks
        fill!(chunk, zero(eltype(chunk)))
    end
    mark_constraint_virial!(buffers.validity, step_n)
    invalidate_total_virial!(buffers.validity)
    invalidate_pressure!(buffers.validity)
    return buffers
end

function merge_constraint_virial!(buffers::BuffersCPU, sys, step_n::Integer)
    has_interaction_virial(buffers, step_n) ||
        error("cannot merge constraint virial before interaction virial is valid for step $step_n")
    has_constraint_virial(buffers, step_n) ||
        error("cannot merge constraint virial before constraint virial is valid for step $step_n")

    buffers.constraint_virial .= buffers.constraint_virial_nounits .* sys.energy_units
    buffers.virial .+= buffers.constraint_virial
    mark_total_virial!(buffers.validity, step_n)
    invalidate_pressure!(buffers.validity)
    return buffers
end

# The slots of the constraint virial are folded into the tensor as they are accumulated,
#   but are cleared with it in case a fold did not happen
function clear_constraint_virial!(buffers::BuffersGPU, step_n::Integer)
    fill!(buffers.constraint_virial, zero(eltype(buffers.constraint_virial)))
    fill!(buffers.constraint_virial_nounits, zero(eltype(buffers.constraint_virial_nounits)))
    fill!(buffers.constraint_virial_slots, zero(eltype(buffers.constraint_virial_slots)))
    mark_constraint_virial!(buffers.validity, step_n)
    invalidate_total_virial!(buffers.validity)
    invalidate_pressure!(buffers.validity)
    return buffers
end

function merge_constraint_virial!(buffers::BuffersGPU, sys, step_n::Integer)
    has_interaction_virial(buffers, step_n) ||
        error("cannot merge constraint virial before interaction virial is valid for step $step_n")
    has_constraint_virial(buffers, step_n) ||
        error("cannot merge constraint virial before constraint virial is valid for step $step_n")

    buffers.constraint_virial .= from_device(buffers.constraint_virial_nounits) .* sys.energy_units
    buffers.virial .+= buffers.constraint_virial
    mark_total_virial!(buffers.validity, step_n)
    invalidate_pressure!(buffers.validity)
    return buffers
end

function save_pre_coupling_virial!(buffers, step_n::Integer)
    buffers.pre_coupling_virial[] = copy(buffers.virial)
    mark_pre_coupling_virial!(buffers.validity, step_n)
    invalidate_pre_coupling_pressure!(buffers.validity)
    return buffers
end

function save_pre_coupling_pressure!(buffers, sys, step_n::Integer, kin_tensor)
    if isnothing(kin_tensor)
        kinetic_energy_tensor!(buffers.kin_tensor, sys)
        buffers.pre_coupling_kin_tensor[] = copy(buffers.kin_tensor)
    else
        buffers.pre_coupling_kin_tensor[] = copy(kin_tensor)
    end
    buffers.pre_coupling_volume[] = volume(sys.boundary)
    mark_pre_coupling_pressure!(buffers.validity, step_n)
    return buffers
end

#=
    init_buffers!(sys::System{D, <:AbstractGPUArray, T}, n_threads, for_pe=false)

Initialize and return a [`BuffersGPU`](@ref) struct for a GPU-based system.

Allocates the necessary arrays on the GPU using the system's backend. If `for_pe`
is `true`, the neighbor finder initialization state is preserved; otherwise, it
is reset if it is a [`GPUNeighborFinder`](@ref).
=#
function init_buffers!(sys::System{D, <:AbstractGPUArray, T, TH}, n_threads,
                       for_pe::Bool=false) where {D, T, TH}
    return init_buffers_gpu(sys, n_threads, for_pe)
end

# Not restricted to GPU arrays, so that the GPU code path can be tested with `Array`s on
#   the CPU backend of KernelAbstractions
function init_buffers_gpu(sys::System{D, <:Any, T, TH}, n_threads,
                          for_pe::Bool=false) where {D, T, TH}
    N = length(sys)
    C = eltype(eltype(sys.coords))
    tiled = sys.neighbor_finder isa GPUNeighborFinder
    N_tiled = (tiled ? N : 0)
    n_blocks = cld(N_tiled, 32)
    n_upper_tiles = upper_tile_count(n_blocks)
    backend = get_backend(sys.coords)
    # The tiled kernels can not run on every backend, which is checked once here rather
    #   than at every launch
    tiled && check_tiled_backend(backend, T)

    fs_mat       = KernelAbstractions.zeros(backend, T, D, N)
    fs_mat_reordered = KernelAbstractions.zeros(backend, T, D, N_tiled)
    pe_vec_noun  = KernelAbstractions.zeros(backend, TH, n_energy_slots)
    virial       = zeros(TH, D, D) .* sys.energy_units
    virial_nu    = KernelAbstractions.zeros(backend, TH, D, D)
    constr_vir   = zero(virial)
    constr_vir_nu = KernelAbstractions.zeros(backend, TH, D, D)
    vir_slots    = virial_slots_array(virial_nu)
    constr_vir_slots = virial_slots_array(virial_nu)
    kin          = zero(virial)
    pres         = ustrip_vec.(zero(virial)) * pressure_units(sys)
    box_mins = KernelAbstractions.zeros(backend, C, n_blocks, D)
    box_maxs = KernelAbstractions.zeros(backend, C, n_blocks, D)
    n_tree_nodes = block_tree_n_nodes(n_blocks)
    tree_mins = KernelAbstractions.zeros(backend, C, n_tree_nodes, D)
    tree_maxs = KernelAbstractions.zeros(backend, C, n_tree_nodes, D)
    reorder_seq = KernelAbstractions.zeros(backend, Int32, N_tiled)
    reorder_codes = KernelAbstractions.zeros(backend, Int32, N_tiled)
    reorder_seq_inv = KernelAbstractions.zeros(backend, Int32, N_tiled)
    # Sized from the sparse exception lists, which only GPUNeighborFinder reads here
    if tiled
        n_excluded_entries = length(sys.neighbor_finder.eligible.partners)
        n_special_entries = length(sys.neighbor_finder.special.partners)
    else
        n_excluded_entries, n_special_entries = 0, 0
    end
    excluded_pos = KernelAbstractions.zeros(backend, Int32, n_excluded_entries)
    special_pos = KernelAbstractions.zeros(backend, Int32, n_special_entries)
    block_exc_min = KernelAbstractions.zeros(backend, Int32, n_blocks)
    block_exc_max = KernelAbstractions.zeros(backend, Int32, n_blocks)

    # Enough for typical systems, the tile search grows these vectors if needed
    max_interacting_blocks = min(n_upper_tiles, 192 * n_blocks)
    interacting_tiles_i = KernelAbstractions.zeros(backend, Int32, max_interacting_blocks)
    interacting_tiles_j = KernelAbstractions.zeros(backend, Int32, max_interacting_blocks)
    interacting_tiles_type = KernelAbstractions.zeros(backend, UInt8, max_interacting_blocks)
    interacting_tiles_diag = KernelAbstractions.zeros(backend, UInt32, max_interacting_blocks)
    num_interacting_tiles = KernelAbstractions.zeros(backend, Int32, 1)
    interacting_tiles_overflow = KernelAbstractions.zeros(backend, Int32, 1)

    coords_reordered = (tiled ? zero(sys.coords) : similar(sys.coords, 0))
    velocities_reordered = (tiled ? zero(sys.velocities) : similar(sys.velocities, 0))
    atoms_reordered = (tiled ? copy(sys.atoms) : similar(sys.atoms, 0))

    if !for_pe && tiled
        sys.neighbor_finder.initialized = false
    end

    return BuffersGPU(fs_mat, pe_vec_noun, virial, virial_nu, constr_vir, constr_vir_nu,
                      vir_slots, constr_vir_slots, kin, pres, pre_coupling_ref(),
                      pre_coupling_ref(),
                      pre_coupling_ref(), constraint_scratch_ref(), constraint_scratch_ref(),
                      constraint_scratch_ref(), constraint_scratch_ref(),
                      Ref{Any}(nothing),
                      BufferValidity(), box_mins, box_maxs, tree_mins, tree_maxs, reorder_seq,
                      reorder_codes, reorder_seq_inv,
                      excluded_pos, special_pos, block_exc_min, block_exc_max,
                      interacting_tiles_i,
                      interacting_tiles_j, interacting_tiles_type, interacting_tiles_diag,
                      num_interacting_tiles,
                      interacting_tiles_overflow, coords_reordered, velocities_reordered,
                      atoms_reordered, fs_mat_reordered, Base.RefValue{Any}(nothing),
                      -1, UInt64(0), UInt64(0), UInt64(0), 0, 0,
                      Base.RefValue{Any}(nothing), Base.RefValue{Any}(nothing))
end

"""
    zero_forces(sys)

Return an zero array with the shape and units of the system [`forces`](@ref).
"""
zero_forces(sys) = ustrip_vec.(zero.(sys.coords)) .* sys.force_units

"""
    forces(system, neighbors=find_neighbors(system), step_n=0;
           n_threads=Threads.nthreads(), pairwise_inters=system.pairwise_inters,
           specific_inter_lists=system.specific_inter_lists,
           general_inters=system.general_inters, visit_state=false, strictness=:warn)

Calculate the forces on all atoms in a system using the pairwise, specific and
general interactions.

`visit_state=true` marks the current state as visited by a simulation, which lets
history-dependent general interactions such as [`Metadynamics`](@ref) update.
"""
function forces(sys; n_threads::Integer=Threads.nthreads(), kwargs...)
    return forces(sys, find_neighbors(sys; n_threads=n_threads); n_threads=n_threads, kwargs...)
end

function forces(sys, neighbors, step_n::Integer=0; n_threads::Integer=Threads.nthreads(), kwargs...)
    buffers = init_buffers!(sys, n_threads)
    fs = zero_forces(sys)
    forces!(fs, sys, neighbors, step_n, buffers, Val(false); n_threads=n_threads, kwargs...)
    return fs
end

"""
    forces_virial(system, neighbors=find_neighbors(system), step_n=0;
                  n_threads=Threads.nthreads(), pairwise_inters=system.pairwise_inters,
                  specific_inter_lists=system.specific_inter_lists,
                  general_inters=system.general_inters, visit_state=false, strictness=:warn)

Calculate the forces on all atoms in a system and the virial using the pairwise,
specific and general interactions.

Returns a tuple of the forces and the virial.
This is faster than calling [`forces`](@ref) and [`virial`](@ref) separately.
For constrained systems, constraint virial contributions are approximated using
the same deterministic small-step constraint preview as [`virial`](@ref).
`visit_state=true` marks the current state as visited by a simulation, which lets
history-dependent general interactions such as [`Metadynamics`](@ref) update.
"""
function forces_virial(sys; n_threads::Integer=Threads.nthreads(), kwargs...)
    return forces_virial(sys, find_neighbors(sys; n_threads=n_threads);
                         n_threads=n_threads, kwargs...)
end

function forces_virial(sys, neighbors, step_n::Integer=0; n_threads::Integer=Threads.nthreads(),
                       kwargs...)
    buffers = init_buffers!(sys, n_threads)
    if length(sys.constraints) > 0
        fs, _ = compute_initial_total_virial!(buffers, sys, neighbors, step_n;
                                              n_threads=n_threads, kwargs...)
        return fs, buffers.virial
    else
        fs = zero_forces(sys)
        forces!(fs, sys, neighbors, step_n, buffers, Val(true); n_threads=n_threads, kwargs...)
        return fs, buffers.virial
    end
end

"""
    forces!(fs, system, neighbors, step_n, buffers, needs_vir_val;
            n_threads=Threads.nthreads(), pairwise_inters=system.pairwise_inters,
            specific_inter_lists=system.specific_inter_lists,
            general_inters=system.general_inters, visit_state=false, strictness=:warn)

Calculate the forces on all atoms in a system using the pairwise, specific and
general interactions and add them to `fs`.

`visit_state=true` marks the current state as visited by a simulation, which lets
history-dependent general interactions such as [`Metadynamics`](@ref) update.
"""
function forces!(fs,
                 sys::System{<:Any, <:Any, T, TH},
                 neighbors,
                 step_n::Integer,
                 buffers::BuffersCPU,
                 ::Val{needs_vir};
                 n_threads::Integer=Threads.nthreads(),
                 pairwise_inters=sys.pairwise_inters,
                 specific_inter_lists=sys.specific_inter_lists,
                 general_inters=sys.general_inters,
                 visit_state::Bool=false,
                 strictness=default_strictness()) where {T, TH, needs_vir}
    has_early_interactions = any(evaluate_before_pairwise, values(general_inters))
    if has_early_interactions
        fill!(fs, zero(eltype(fs)))
    end
    if needs_vir
        fill!(buffers.virial, zero(TH) * sys.energy_units)
    else
        invalidate_interaction_virial!(buffers.validity)
        invalidate_total_virial!(buffers.validity)
    end
    invalidate_pressure!(buffers.validity)
    fill!(buffers.kin_tensor,  zero(TH) * sys.energy_units)
    fill!(buffers.pres_tensor, zero(TH) * pressure_units(sys))

    FT = eltype(buffers.fs_nounits)
    if n_threads == 1
        fill!(buffers.fs_nounits, zero(FT))
        if needs_vir
            fill!(buffers.vir_nounits, zero(TH))
        end
    else
        Threads.@threads for chunk_i in 1:n_threads
            fs_chunk = buffers.fs_chunks[chunk_i]
            fill!(fs_chunk, zero(eltype(fs_chunk)))
        end
        if needs_vir
            Threads.@threads for chunk_i in 1:n_threads
                fill!(buffers.vir_chunks[chunk_i], zero(TH))
            end
        end
    end

    for inter in filter(evaluate_before_pairwise, values(general_inters))
        AtomsCalculators.forces!(fs, sys, inter; neighbors=neighbors, step_n=step_n,
                                 n_threads=n_threads, buffers=buffers, needs_vir=needs_vir,
                                 visit_state=visit_state, strictness=strictness)
    end

    if length(pairwise_inters) > 0
        use_vel = any_uses_velocity(pairwise_inters)
        with_pairwise_partition(values(pairwise_inters)) do pis_nonl, pis_nl
            pairwise_forces_loop!(buffers.fs_nounits, buffers.fs_chunks, buffers.vir_nounits,
                    buffers.vir_chunks, sys.atoms, sys.coords, sys.velocities, sys.boundary,
                    neighbors, sys.force_units, length(sys), pis_nonl, pis_nl, step_n,
                    Val(n_threads), Val(needs_vir), Val(use_vel), Val(sys.grad_safe))
        end
    end

    if length(specific_inter_lists) > 0
        sils_1_atoms = filter(il -> il isa InteractionList1Atoms, values(specific_inter_lists))
        sils_2_atoms = filter(il -> il isa InteractionList2Atoms, values(specific_inter_lists))
        sils_3_atoms = filter(il -> il isa InteractionList3Atoms, values(specific_inter_lists))
        sils_4_atoms = filter(il -> il isa InteractionList4Atoms, values(specific_inter_lists))
        sils_5_atoms = filter(il -> il isa InteractionList5Atoms, values(specific_inter_lists))
        specific_forces_loop!(buffers.fs_nounits, buffers.fs_chunks, buffers.vir_nounits,
                              buffers.vir_chunks, sys.atoms, sys.coords, sys.velocities,
                              sys.boundary, sys.force_units, sils_1_atoms, sils_2_atoms,
                              sils_3_atoms, sils_4_atoms, sils_5_atoms, step_n, Val(n_threads),
                              Val(needs_vir))
    end

    if n_threads > 1
        reduce_force_chunks!(buffers.fs_nounits, buffers.fs_chunks, buffers.vir_nounits,
                             buffers.vir_chunks, Val(n_threads), Val(needs_vir))
    end

    if has_early_interactions
        fs .+= buffers.fs_nounits .* sys.force_units
    else
        fs .= buffers.fs_nounits .* sys.force_units
    end
    if needs_vir
        buffers.virial .+= buffers.vir_nounits .* sys.energy_units
    end

    for inter in values(general_inters)
        if !evaluate_before_pairwise(inter)
            AtomsCalculators.forces!(fs, sys, inter; neighbors=neighbors, step_n=step_n,
                                     n_threads=n_threads, buffers=buffers, needs_vir=needs_vir,
                                     visit_state=visit_state, strictness=strictness)
        end
    end
    distribute_forces!(fs, sys, buffers; n_threads=n_threads)

    if needs_vir
        mark_interaction_virial!(buffers.validity, step_n)
        if length(sys.constraints) == 0
            mark_total_virial!(buffers.validity, step_n)
        end
    end

    return fs, buffers
end

function reduce_force_chunks!(fs_nounits, fs_chunks, vir_nounits, vir_chunks,
                              ::Val{n_threads}, ::Val{needs_vir}) where {n_threads, needs_vir}
    n_atoms = length(fs_nounits)
    @inbounds Threads.@threads for chunk_i in 1:n_threads
        for i in (((chunk_i - 1) * n_atoms) ÷ n_threads + 1):((chunk_i * n_atoms) ÷ n_threads)
            f = zero(eltype(fs_nounits))
            for ci in 1:n_threads
                f += fs_chunks[ci][i]
            end
            fs_nounits[i] = f
        end
    end

    if needs_vir
        @inbounds vir_nounits .= vir_chunks[1]
        @inbounds for chunk_i in 2:n_threads
            vir_nounits .+= vir_chunks[chunk_i]
        end
    end
    return fs_nounits
end

function pairwise_forces_loop!(fs_nounits, fs_chunks, vir_nounits, vir_chunks, atoms, coords,
                               velocities, boundary, neighbors, force_units, n_atoms,
                               pairwise_inters_nonl, pairwise_inters_nl, step_n, ::Val{1},
                               ::Val{needs_vir}, ::Val{use_vel},
                               ::Val{grad_safe}) where {needs_vir, use_vel, grad_safe}
    @inbounds if length(pairwise_inters_nonl) > 0
        sqdist_cutoff = max_zero_beyond(pairwise_inters_nonl)
        for i in 1:n_atoms
            coord_i = coords[i]
            atom_i = atoms[i]
            vel_i = maybe_velocity(velocities, i, Val(use_vel))
            for j in (i + 1):n_atoms
                coord_j = coords[j]
                dr = vector(coord_i, coord_j, boundary)
                skip_pair_cutoff(sqdist_cutoff, sum(abs2, dr)) && continue
                atom_j = atoms[j]
                vel_j = maybe_velocity(velocities, j, Val(use_vel))
                f = sum_pairwise_forces(pairwise_inters_nonl, dr, atom_i, atom_j, force_units,
                                        false, coord_i, coord_j, boundary, vel_i, vel_j, step_n)
                f_ustrip = checked_ustrip(f, force_units)
                fs_nounits[i] -= f_ustrip
                fs_nounits[j] += f_ustrip

                if needs_vir
                    # Kronecker product of vector along which force acts and force itself
                    v = dr * transpose(f)
                    vir_nounits .+= ustrip.(v)
                end
            end
        end
    end

    @inbounds if length(pairwise_inters_nl) > 0
        if isnothing(neighbors)
            error("an interaction uses the neighbor list but neighbors is nothing, " *
                  "pairwise interactions used without a neighbor finder need " *
                  "use_neighbors=false")
        end
        sqdist_cutoff = max_zero_beyond(pairwise_inters_nl)
        if !grad_safe
            pairwise_forces_nl_chunks!(fs_nounits, vir_nounits, atoms, coords, velocities,
                            boundary, force_units, neighbors, pairwise_inters_nl, step_n, 1,
                            length(neighbors), sqdist_cutoff, Val(needs_vir), Val(use_vel))
            return fs_nounits
        end
        for ni in eachindex(neighbors)
            i, j, special = neighbors[ni]
            coord_i = coords[i]
            coord_j = coords[j]
            dr = vector(coord_i, coord_j, boundary)
            skip_pair_cutoff(sqdist_cutoff, sum(abs2, dr)) && continue
            atom_i = atoms[i]
            atom_j = atoms[j]
            vel_i = maybe_velocity(velocities, i, Val(use_vel))
            vel_j = maybe_velocity(velocities, j, Val(use_vel))
            f = sum_pairwise_forces(pairwise_inters_nl, dr, atom_i, atom_j, force_units,
                                    special, coord_i, coord_j, boundary, vel_i, vel_j, step_n)
            f_ustrip = checked_ustrip(f, force_units)
            fs_nounits[i] -= f_ustrip
            fs_nounits[j] += f_ustrip

            if needs_vir
                v = dr * transpose(f)
                vir_nounits .+= ustrip.(v)
            end
        end
    end

    return fs_nounits
end

# Mark inactive for Enzyme
claim_block!(next_block_start, block_size) = Threads.atomic_add!(next_block_start, block_size)

function pairwise_forces_loop!(fs_nounits, fs_chunks, vir_nounits, vir_chunks, atoms, coords,
                               velocities, boundary, neighbors, force_units, n_atoms,
                               pairwise_inters_nonl, pairwise_inters_nl, step_n, ::Val{n_threads},
                               ::Val{needs_vir}, ::Val{use_vel},
                               ::Val{grad_safe}) where {n_threads, needs_vir, use_vel, grad_safe}
    if isnothing(fs_chunks) || (needs_vir && isnothing(vir_chunks))
        throw(ArgumentError("fs_chunks / vir_chunks is not set but n_threads is > 1"))
    end
    if (length(fs_chunks) != n_threads) || (needs_vir && length(vir_chunks) != n_threads)
        throw(ArgumentError("length of fs_chunks ($(length(fs_chunks))) or vir_chunks " *
                            "($(length(vir_chunks))) does not match n_threads ($n_threads)"))
    end

    @inbounds if length(pairwise_inters_nonl) > 0
        sqdist_cutoff_nonl = max_zero_beyond(pairwise_inters_nonl)
        Threads.@threads for chunk_i in 1:n_threads
            fs_chunk = fs_chunks[chunk_i]
            vir_chunk = (needs_vir ? vir_chunks[chunk_i] : nothing)
            pairwise_forces_nonl_range!(fs_chunk, vir_chunk, atoms, coords, velocities, boundary,
                            force_units, pairwise_inters_nonl, step_n, chunk_i, n_threads, n_atoms,
                            sqdist_cutoff_nonl, Val(needs_vir), Val(use_vel))
        end
    end

    @inbounds if length(pairwise_inters_nl) > 0
        if isnothing(neighbors)
            error("an interaction uses the neighbor list but neighbors is nothing, " *
                  "pairwise interactions used without a neighbor finder need " *
                  "use_neighbors=false")
        end
        n_neighbors = length(neighbors)
        block_size = 512
        next_block_start = Threads.Atomic{Int}(1)
        sqdist_cutoff_nl = max_zero_beyond(pairwise_inters_nl)
        if grad_safe
            # Enzyme struggles with tasks
            Threads.@threads for chunk_i in 1:n_threads
                fs_chunk = fs_chunks[chunk_i]
                vir_chunk = (needs_vir ? vir_chunks[chunk_i] : nothing)
                while true
                    block_start = claim_block!(next_block_start, block_size)
                    block_start > n_neighbors && break
                    block_stop = min(block_start + block_size - 1, n_neighbors)
                    pairwise_forces_nl_block!(fs_chunk, vir_chunk, atoms, coords, velocities, boundary,
                                    force_units, neighbors, pairwise_inters_nl, step_n, block_start,
                                    block_stop, sqdist_cutoff_nl, Val(needs_vir), Val(use_vel))
                end
            end
        else
            @sync for chunk_i in 1:n_threads
                Threads.@spawn begin
                    fs_chunk = fs_chunks[chunk_i]
                    vir_chunk = (needs_vir ? vir_chunks[chunk_i] : nothing)
                    while true
                        block_start = Threads.atomic_add!(next_block_start, block_size)
                        block_start > n_neighbors && break
                        block_stop = min(block_start + block_size - 1, n_neighbors)
                        pairwise_forces_nl_chunks!(fs_chunk, vir_chunk, atoms, coords, velocities, boundary,
                                        force_units, neighbors, pairwise_inters_nl, step_n, block_start,
                                        block_stop, sqdist_cutoff_nl, Val(needs_vir), Val(use_vel))
                    end
                end
            end
        end
    end

    return fs_nounits
end

@noinline function pairwise_forces_nonl_range!(fs_chunk, vir_chunk, atoms, coords, velocities,
                                               boundary, force_units, pairwise_inters_nonl, step_n,
                                               chunk_i, n_threads, n_atoms, sqdist_cutoff,
                                               ::Val{needs_vir}, ::Val{use_vel}) where {needs_vir, use_vel}
    @inbounds for i in chunk_i:n_threads:n_atoms
        coord_i = coords[i]
        atom_i = atoms[i]
        vel_i = maybe_velocity(velocities, i, Val(use_vel))
        for j in (i + 1):n_atoms
            coord_j = coords[j]
            dr = vector(coord_i, coord_j, boundary)
            skip_pair_cutoff(sqdist_cutoff, sum(abs2, dr)) && continue
            atom_j = atoms[j]
            vel_j = maybe_velocity(velocities, j, Val(use_vel))
            f = sum_pairwise_forces(pairwise_inters_nonl, dr, atom_i, atom_j, force_units,
                                    false, coord_i, coord_j, boundary, vel_i, vel_j, step_n)
            f_ustrip = checked_ustrip(f, force_units)
            fs_chunk[i] -= f_ustrip
            fs_chunk[j] += f_ustrip

            if needs_vir
                v = dr * transpose(f)
                vir_chunk .+= ustrip.(v)
            end
        end
    end
    return nothing
end

# A separate function reduced allocations by preventing closures
@noinline function pairwise_forces_nl_block!(fs_chunk, vir_chunk, atoms, coords, velocities,
                                             boundary, force_units, neighbors, pairwise_inters_nl,
                                             step_n, block_start, block_stop, sqdist_cutoff,
                                             ::Val{needs_vir}, ::Val{use_vel}) where {needs_vir, use_vel}
    vir_block = virial_accumulator(vir_chunk, coords)
    @inbounds for ni in block_start:block_stop
        i, j, special = neighbors[ni]
        coord_i = coords[i]
        coord_j = coords[j]
        dr = vector(coord_i, coord_j, boundary)
        skip_pair_cutoff(sqdist_cutoff, sum(abs2, dr)) && continue
        atom_i = atoms[i]
        atom_j = atoms[j]
        vel_i = maybe_velocity(velocities, i, Val(use_vel))
        vel_j = maybe_velocity(velocities, j, Val(use_vel))
        f = sum_pairwise_forces(pairwise_inters_nl, dr, atom_i, atom_j, force_units,
                                special, coord_i, coord_j, boundary, vel_i, vel_j, step_n)
        f_ustrip = checked_ustrip(f, force_units)
        fs_chunk[i] -= f_ustrip
        fs_chunk[j] += f_ustrip

        if needs_vir
            v = dr * transpose(f)
            vir_block += ustrip.(v)
        end
    end
    if needs_vir
        vir_chunk .+= vir_block
    end
    return nothing
end

# The number of pairs that `pairwise_forces_nl_chunks!` finds the displacements of at once,
#   which must be a power of 2
const pair_chunk_size = 32

#=
As `pairwise_forces_nl_block!`, giving the same result, but finding the displacements of a
chunk of pairs before their forces. The minimum image, particularly in a triclinic box, is a
chain of dependent instructions, which the force calculation of a pair has to wait for when
the two are interleaved, whereas the displacements of different pairs are independent and
the CPU can find them in parallel. Finding the displacement of the next pair during the
force calculation of the current one does not work since the compiler moves it back
after the force calculation.
The pairs within the cutoff are kept in a buffer, so the loop over the forces does not
branch on the cutoff. The buffers are `MVector`s on the stack. When bounds are checked, as
they are with `--check-bounds=yes`, which `Pkg.test` uses, the `BoundsError` of a bounds check
the compiler can not remove would contain the buffer, so the buffer would be allocated on the
heap at every call. The buffers are therefore indexed in a way that the compiler can see is
within bounds.
`pairwise_forces_nl_block!` is kept for `grad_safe` systems, as Enzyme differentiates it,
and is used for displacements that can not be stored in an `MVector`, such as those with
uncertainties.
=#
@noinline function pairwise_forces_nl_chunks!(fs_chunk, vir_chunk, atoms, coords, velocities,
                                              boundary, force_units, neighbors,
                                              pairwise_inters_nl, step_n, block_start,
                                              block_stop, sqdist_cutoff, ::Val{needs_vir},
                                              ::Val{use_vel}) where {needs_vir, use_vel}
    zero_coord = zero(eltype(coords))
    DR = typeof(vector(zero_coord, zero_coord, boundary))
    if !isbitstype(DR)
        return pairwise_forces_nl_block!(fs_chunk, vir_chunk, atoms, coords, velocities,
                        boundary, force_units, neighbors, pairwise_inters_nl, step_n,
                        block_start, block_stop, sqdist_cutoff, Val(needs_vir), Val(use_vel))
    end
    vir_block = virial_accumulator(vir_chunk, coords)
    drs = MVector{pair_chunk_size, DR}(undef)
    chunk_nis = MVector{pair_chunk_size, Int32}(undef)
    @inbounds for chunk_start in block_start:pair_chunk_size:block_stop
        chunk_stop = min(chunk_start + pair_chunk_size - 1, block_stop)
        n_kept = 0
        for ni in chunk_start:chunk_stop
            i, j, _ = neighbors[ni]
            dr = vector(coords[i], coords[j], boundary)
            # Every pair is written and those within the cutoff are kept, which avoids a
            #   branch
            # n_kept is less than pair_chunk_size here, so the mask does not change the
            #   index but shows the compiler that it is within bounds
            buf_i = (n_kept & (pair_chunk_size - 1)) + 1
            drs[buf_i] = dr
            chunk_nis[buf_i] = ni - chunk_start
            n_kept += !skip_pair_cutoff(sqdist_cutoff, sum(abs2, dr))
        end
        # A constant range rather than 1:n_kept, so the compiler can see that k is within
        #   bounds
        for k in 1:pair_chunk_size
            k > n_kept && break
            i, j, special = neighbors[chunk_start + chunk_nis[k]]
            dr = drs[k]
            coord_i = coords[i]
            coord_j = coords[j]
            atom_i = atoms[i]
            atom_j = atoms[j]
            vel_i = maybe_velocity(velocities, i, Val(use_vel))
            vel_j = maybe_velocity(velocities, j, Val(use_vel))
            f = sum_pairwise_forces(pairwise_inters_nl, dr, atom_i, atom_j, force_units,
                                    special, coord_i, coord_j, boundary, vel_i, vel_j, step_n)
            f_ustrip = checked_ustrip(f, force_units)
            fs_chunk[i] -= f_ustrip
            fs_chunk[j] += f_ustrip

            if needs_vir
                v = dr * transpose(f)
                vir_block += ustrip.(v)
            end
        end
    end
    if needs_vir
        vir_chunk .+= vir_block
    end
    return nothing
end

virial_accumulator(::Nothing, coords) = nothing

function virial_accumulator(vir_chunk::AbstractMatrix{TV},
                            coords::AbstractVector{SVector{D, C}}) where {TV, D, C}
    return zero(SMatrix{D, D, TV})
end

# Unclear virial contribution in periodic space as only one coordinate is available
@inline function specific_force!(fs_nounits, vir_nounits, atoms, coords, velocities, boundary,
                                 force_units, step_n, inter_list::InteractionList1Atoms, inter_i,
                                 ::Val{needs_vir}) where needs_vir
    i = inter_list.is[inter_i]
    inter = inter_list.inters[inter_i]
    sf = force(inter, coords[i], boundary, atoms[i], force_units, velocities[i], step_n,
               inter_list.data)
    fs_nounits[i] += checked_ustrip(sf.f1, force_units)
    return fs_nounits
end

@inline function specific_force!(fs_nounits, vir_nounits, atoms, coords, velocities, boundary,
                                 force_units, step_n, inter_list::InteractionList2Atoms, inter_i,
                                 ::Val{needs_vir}) where needs_vir
    i = inter_list.is[inter_i]
    j = inter_list.js[inter_i]
    inter = inter_list.inters[inter_i]
    sf = force(inter, coords[i], coords[j], boundary, atoms[i], atoms[j], force_units,
               velocities[i], velocities[j], step_n, inter_list.data)
    fs_nounits[i] += checked_ustrip(sf.f1, force_units)
    fs_nounits[j] += checked_ustrip(sf.f2, force_units)

    if needs_vir
        r_ji = vector(coords[j], coords[i], boundary) # Second atom is the reference
        λ = virial_lambda_factor(inter, (atoms[i], atoms[j]))
        v = λ * r_ji * transpose(sf.f1)
        vir_nounits .+= ustrip.(v)
    end
    return fs_nounits
end

@inline function specific_force!(fs_nounits, vir_nounits, atoms, coords, velocities, boundary,
                                 force_units, step_n, inter_list::InteractionList3Atoms, inter_i,
                                 ::Val{needs_vir}) where needs_vir
    i = inter_list.is[inter_i]
    j = inter_list.js[inter_i]
    k = inter_list.ks[inter_i]
    inter = inter_list.inters[inter_i]
    sf = force(inter, coords[i], coords[j], coords[k], boundary, atoms[i], atoms[j], atoms[k],
               force_units, velocities[i], velocities[j], velocities[k], step_n, inter_list.data)
    fs_nounits[i] += checked_ustrip(sf.f1, force_units)
    fs_nounits[j] += checked_ustrip(sf.f2, force_units)
    fs_nounits[k] += checked_ustrip(sf.f3, force_units)

    if needs_vir
        r_ji = vector(coords[j], coords[i], boundary) # r_i - r_j (second atom is the reference, MIC)
        r_jk = vector(coords[j], coords[k], boundary) # r_k - r_j (second atom is the reference)
        λ = virial_lambda_factor(inter, (atoms[i], atoms[j], atoms[k]))
        vir_nounits .+= λ * ustrip.(r_ji * transpose(sf.f1) + r_jk * transpose(sf.f3))
    end
    return fs_nounits
end

@inline function specific_force!(fs_nounits, vir_nounits, atoms, coords, velocities, boundary,
                                 force_units, step_n, inter_list::InteractionList4Atoms, inter_i,
                                 ::Val{needs_vir}) where needs_vir
    i = inter_list.is[inter_i]
    j = inter_list.js[inter_i]
    k = inter_list.ks[inter_i]
    l = inter_list.ls[inter_i]
    inter = inter_list.inters[inter_i]
    sf = force(inter, coords[i], coords[j], coords[k], coords[l], boundary, atoms[i], atoms[j],
               atoms[k], atoms[l], force_units, velocities[i], velocities[j], velocities[k],
               velocities[l], step_n, inter_list.data)
    fs_nounits[i] += checked_ustrip(sf.f1, force_units)
    fs_nounits[j] += checked_ustrip(sf.f2, force_units)
    fs_nounits[k] += checked_ustrip(sf.f3, force_units)
    fs_nounits[l] += checked_ustrip(sf.f4, force_units)

    if needs_vir
        r_ji = vector(coords[j], coords[i], boundary) # r_i - r_j
        r_jk = vector(coords[j], coords[k], boundary) # r_k - r_j
        r_jl = vector(coords[j], coords[l], boundary) # r_l - r_j (direct MIC, not sum)
        λ = virial_lambda_factor(inter, (atoms[i], atoms[j], atoms[k], atoms[l]))
        vir_nounits .+= λ * ustrip.(r_ji * transpose(sf.f1) +
                                r_jk * transpose(sf.f3) +
                                r_jl * transpose(sf.f4) )
    end
    return fs_nounits
end

@inline function specific_force!(fs_nounits, vir_nounits, atoms, coords, velocities, boundary,
                                 force_units, step_n, inter_list::InteractionList5Atoms, inter_i,
                                 ::Val{needs_vir}) where needs_vir
    i = inter_list.is[inter_i]
    j = inter_list.js[inter_i]
    k = inter_list.ks[inter_i]
    l = inter_list.ls[inter_i]
    m = inter_list.ms[inter_i]
    inter = inter_list.inters[inter_i]
    sf = force(inter, coords[i], coords[j], coords[k], coords[l], coords[m], boundary, atoms[i],
               atoms[j], atoms[k], atoms[l], atoms[m], force_units, velocities[i], velocities[j],
               velocities[k], velocities[l], velocities[m], step_n, inter_list.data)
    fs_nounits[i] += checked_ustrip(sf.f1, force_units)
    fs_nounits[j] += checked_ustrip(sf.f2, force_units)
    fs_nounits[k] += checked_ustrip(sf.f3, force_units)
    fs_nounits[l] += checked_ustrip(sf.f4, force_units)
    fs_nounits[m] += checked_ustrip(sf.f5, force_units)

    if needs_vir
        r_ji = vector(coords[j], coords[i], boundary) # r_i - r_j
        r_jk = vector(coords[j], coords[k], boundary) # r_k - r_j
        r_jl = vector(coords[j], coords[l], boundary) # r_l - r_j (direct MIC, not sum)
        r_jm = vector(coords[j], coords[m], boundary) # r_m - r_j
        λ = virial_lambda_factor(inter, (atoms[i], atoms[j], atoms[k], atoms[l], atoms[m]))
        vir_nounits .+= λ * ustrip.(r_ji * transpose(sf.f1) +
                                r_jk * transpose(sf.f3) +
                                r_jl * transpose(sf.f4) +
                                r_jm * transpose(sf.f5))
    end
    return fs_nounits
end

function specific_forces_inter_list!(fs_nounits, vir_nounits, atoms, coords, velocities,
                                     boundary, force_units, step_n, inter_list, inter_range,
                                     ::Val{needs_vir}) where needs_vir
    for inter_i in inter_range
        specific_force!(fs_nounits, vir_nounits, atoms, coords, velocities, boundary,
                        force_units, step_n, inter_list, inter_i, Val(needs_vir))
    end
    return fs_nounits
end

# Walked recursively rather than with a loop to avoid a possible `Union`
@inline specific_forces_lists!(::Tuple{}, fs_nounits, vir_nounits, atoms, coords,
                               velocities, boundary, force_units, step_n,
                               needs_vir::Val) = nothing

@inline function specific_forces_lists!(inter_lists::Tuple, fs_nounits, vir_nounits, atoms,
                                        coords, velocities, boundary, force_units, step_n,
                                        needs_vir::Val)
    inter_list = first(inter_lists)
    specific_forces_inter_list!(fs_nounits, vir_nounits, atoms, coords, velocities, boundary,
                force_units, step_n, inter_list, eachindex(inter_list.inters), needs_vir)
    return specific_forces_lists!(Base.tail(inter_lists), fs_nounits, vir_nounits, atoms,
                                  coords, velocities, boundary, force_units, step_n, needs_vir)
end

@inline specific_forces_lists_chunk!(::Tuple{}, fs_chunk, vir_chunk, atoms, coords,
                                     velocities, boundary, force_units, step_n, chunk_i,
                                     n_chunks, needs_vir::Val) = nothing

@inline function specific_forces_lists_chunk!(inter_lists::Tuple, fs_chunk, vir_chunk, atoms,
                                              coords, velocities, boundary, force_units,
                                              step_n, chunk_i, n_chunks, needs_vir::Val)
    inter_list = first(inter_lists)
    cr = chunk_range(length(inter_list.inters), chunk_i, n_chunks)
    specific_forces_inter_list!(fs_chunk, vir_chunk, atoms, coords, velocities, boundary,
                                force_units, step_n, inter_list, cr, needs_vir)
    return specific_forces_lists_chunk!(Base.tail(inter_lists), fs_chunk, vir_chunk, atoms,
                    coords, velocities, boundary, force_units, step_n, chunk_i, n_chunks,
                    needs_vir)
end

function specific_forces_loop!(fs_nounits, fs_chunks, vir_nounits, vir_chunks, atoms, coords,
                               velocities, boundary, force_units, sils_1_atoms, sils_2_atoms,
                               sils_3_atoms, sils_4_atoms, sils_5_atoms, step_n, ::Val{1},
                               ::Val{needs_vir}) where needs_vir
    args = (fs_nounits, vir_nounits, atoms, coords, velocities, boundary, force_units,
            step_n, Val(needs_vir))

    specific_forces_lists!(sils_1_atoms, args...)
    specific_forces_lists!(sils_2_atoms, args...)
    specific_forces_lists!(sils_3_atoms, args...)
    specific_forces_lists!(sils_4_atoms, args...)
    specific_forces_lists!(sils_5_atoms, args...)

    return fs_nounits
end

function chunk_range(n_items, chunk_i, n_chunks)
    chunk_size = cld(n_items, n_chunks)
    first_i = (chunk_i - 1) * chunk_size + 1
    last_i = min(first_i + chunk_size - 1, n_items)
    return first_i:last_i
end

function specific_forces_loop!(fs_nounits, fs_chunks, vir_nounits, vir_chunks, atoms, coords,
                               velocities, boundary, force_units, sils_1_atoms, sils_2_atoms,
                               sils_3_atoms, sils_4_atoms, sils_5_atoms, step_n, ::Val{n_threads},
                               ::Val{needs_vir}) where {n_threads, needs_vir}
    if isnothing(fs_chunks) || (needs_vir && isnothing(vir_chunks))
        throw(ArgumentError("fs_chunks / vir_chunks is not set but n_threads is > 1"))
    end
    if (length(fs_chunks) != n_threads) || (needs_vir && length(vir_chunks) != n_threads)
        throw(ArgumentError("length of fs_chunks ($(length(fs_chunks))) or vir_chunks " *
                            "($(length(vir_chunks))) does not match n_threads ($n_threads)"))
    end

    Threads.@threads for chunk_i in 1:n_threads
        fs_chunk = fs_chunks[chunk_i]
        vir_chunk = (needs_vir ? vir_chunks[chunk_i] : nothing)
        args = (fs_chunk, vir_chunk, atoms, coords, velocities, boundary, force_units,
                step_n, chunk_i, n_threads, Val(needs_vir))
        specific_forces_lists_chunk!(sils_1_atoms, args...)
        specific_forces_lists_chunk!(sils_2_atoms, args...)
        specific_forces_lists_chunk!(sils_3_atoms, args...)
        specific_forces_lists_chunk!(sils_4_atoms, args...)
        specific_forces_lists_chunk!(sils_5_atoms, args...)
    end

    return fs_nounits
end

function forces!(fs,
                 sys::System{<:Any, <:AbstractGPUArray},
                 neighbors,
                 step_n::Integer,
                 buffers::BuffersGPU,
                 needs_vir_val::Val{needs_vir};
                 n_threads::Integer=Threads.nthreads(),
                 pairwise_inters=sys.pairwise_inters,
                 specific_inter_lists=sys.specific_inter_lists,
                 general_inters=sys.general_inters,
                 visit_state::Bool=false,
                 strictness=default_strictness()) where needs_vir
    has_early_interactions = any(evaluate_before_pairwise, values(general_inters))
    concurrent = concurrent_gpu_forces(sys)
    # The general interactions calculated at the same time as the pairwise interactions,
    #   see `n_general_alongside`, add their forces to `fs` before those are added
    n_alongside = (concurrent ? n_general_alongside(values(general_inters)) : 0)
    has_alongside = any(((i, inter),) -> i <= n_alongside && !evaluate_before_pairwise(inter),
                        enumerate(values(general_inters)))
    accumulate = has_early_interactions || has_alongside
    if has_early_interactions
        fill!(fs, zero(eltype(fs)))
    end
    if needs_vir
        fill!(buffers.virial, zero(eltype(buffers.virial)))
    end

    # One unwrap shared by all biases
    unwrapped_coords = buffers.unwrapped_coords
    unwrapped_coords[] = nothing
    for inter in values(general_inters)
        if evaluate_before_pairwise(inter)
            AtomsCalculators.forces!(fs, sys, inter; neighbors=neighbors, step_n=step_n,
                                     n_threads=n_threads, buffers=buffers, needs_vir=needs_vir,
                                     visit_state=visit_state, strictness=strictness,
                                     unwrapped_coords=unwrapped_coords)
        end
    end

    # The general interactions after the pairwise ones, those calculated alongside them if
    #   `alongside` and the others otherwise
    general_forces! = function (alongside::Bool)
        for (i, inter) in enumerate(values(general_inters))
            if !evaluate_before_pairwise(inter) && (i <= n_alongside) == alongside
                AtomsCalculators.forces!(fs, sys, inter; neighbors=neighbors,
                                step_n=step_n, n_threads=n_threads, buffers=buffers,
                                needs_vir=needs_vir, visit_state=visit_state,
                                strictness=strictness, unwrapped_coords=unwrapped_coords)
            end
        end
    end
    if concurrent
        # Those that read the atom order of the pairwise kernels wait for it after a rebuild
        reads_order = any(((i, inter),) -> i <= n_alongside && reads_atom_order(inter),
                          enumerate(values(general_inters)))
        general_side! = function (side)
            reads_order && side_work_wait_checkpoint!(side)
            general_forces!(true)
        end
        gpu_forces_concurrent!(fs, sys, neighbors, step_n, buffers, needs_vir_val,
                               pairwise_inters, specific_inter_lists,
                               general_side!, Val(accumulate),
                               accumulate && !has_early_interactions)
        # Once `fs` holds the forces of all the other interactions
        general_forces!(false)
    else
        # Allow an Enzyme reverse rule
        gpu_forces!(fs, sys, neighbors, step_n, buffers, needs_vir_val, pairwise_inters,
                    specific_inter_lists, n_threads, Val(has_early_interactions))
        general_forces!(false)
    end
    unwrapped_coords[] = nothing # Release the unwrapped coordinates
    distribute_forces!(fs, sys, buffers; n_threads=n_threads)

    if needs_vir
        mark_interaction_virial!(buffers.validity, step_n)
        if length(sys.constraints) == 0
            mark_total_virial!(buffers.validity, step_n)
        end
    end

    return fs, buffers
end

function gpu_forces!(fs,
                     sys::System{D, <:AbstractGPUArray, T, TH},
                     neighbors,
                     step_n::Integer,
                     buffers::BuffersGPU,
                     ::Val{needs_vir},
                     pairwise_inters,
                     specific_inter_lists,
                     n_threads::Integer,
                     ::Val{accumulate}=Val(false)) where {D, T, TH, needs_vir, accumulate}
    if needs_vir
        fill!(buffers.virial_nounits, zero(TH))
        fill!(buffers.virial_slots, zero(TH))
    else
        invalidate_interaction_virial!(buffers.validity)
        invalidate_total_virial!(buffers.validity)
    end
    invalidate_pressure!(buffers.validity)
    fill!(buffers.kin_tensor, zero(TH) * sys.energy_units)
    fill!(buffers.pres_tensor, zero(TH) * pressure_units(sys))
    fill!(buffers.fs_mat, zero(T))
    fill!(buffers.fs_mat_reordered, zero(T))

    with_pairwise_partition(values(pairwise_inters)) do pis_nonl, pis_nl
        if length(pis_nonl) > 0
            nbs = NoNeighborList(length(sys))
            pairwise_forces_loop_gpu!(buffers, sys, pis_nonl, nbs, Val(needs_vir), step_n)
        end
        if length(pis_nl) > 0
            start_pairwise_forces_gpu!(buffers, sys, pis_nl, neighbors, Val(needs_vir),
                                       step_n)
        end

        specific_forces_gpu!(buffers.fs_mat, buffers.virial_slots,
                             values(specific_inter_lists), sys.coords, sys.velocities,
                             sys.atoms, sys.boundary, Val(needs_vir), step_n, sys.force_units,
                             Val(T))

        if length(pis_nl) > 0
            finish_pairwise_forces_gpu!(buffers, sys, pis_nl, neighbors, Val(needs_vir),
                                        step_n)
        end
        return nothing
    end

    apply_force_units_gpu!(fs, buffers.fs_mat, sys.force_units, Val(D), Val(T),
                           Val(accumulate))

    if needs_vir
        fold_virial_slots!(buffers.virial_nounits, buffers.virial_slots)
        buffers.virial .+= from_device(buffers.virial_nounits) .* sys.energy_units
    end
end

# Whether `forces!` calculates the specific interactions, and the general interactions that
#   allow it, on the device at the same time as the pairwise interactions, see
#   `gpu_forces_concurrent!`
concurrent_gpu_forces(sys) = false

#=
The number of general interactions at the start of `general_inters` that can be calculated
at the same time as the pairwise interactions: those before the first that is evaluated
after the pairwise interactions and is not `concurrent_with_pairwise`. The general
interactions evaluated after the pairwise interactions then see the forces of the same
interactions as they would with everything calculated in order, those of the general
interactions before them included, since the ones calculated alongside only add their
forces.
=#
function n_general_alongside(general_inters::Tuple)
    i = findfirst(inter -> !evaluate_before_pairwise(inter) && !concurrent_with_pairwise(inter),
                  general_inters)
    return (isnothing(i) ? length(general_inters) : i - 1)
end

#=
`gpu_forces!` with the specific interactions, and the general interactions whose forces
`general_forces!(side)` adds to `fs`, calculated on the device at the same time as the
pairwise interactions, see `run_side_work!`. The pairwise force kernel takes longer than
the others, which do not have enough work to fill the device. The pairwise and specific
forces are added to `fs` if `accumulate`, and `fs` is first set to zero if `zero_fs`.
=#
function gpu_forces_concurrent!(fs,
                                sys::System{D, <:AbstractGPUArray, T, TH},
                                neighbors,
                                step_n::Integer,
                                buffers::BuffersGPU,
                                ::Val{needs_vir},
                                pairwise_inters,
                                specific_inter_lists,
                                general_forces!,
                                ::Val{accumulate},
                                zero_fs::Bool) where {D, T, TH, needs_vir, accumulate}
    if needs_vir
        fill!(buffers.virial_nounits, zero(TH))
        fill!(buffers.virial_slots, zero(TH))
    else
        invalidate_interaction_virial!(buffers.validity)
        invalidate_total_virial!(buffers.validity)
    end
    invalidate_pressure!(buffers.validity)
    fill!(buffers.kin_tensor, zero(TH) * sys.energy_units)
    fill!(buffers.pres_tensor, zero(TH) * pressure_units(sys))
    fill!(buffers.fs_mat, zero(T))
    fill!(buffers.fs_mat_reordered, zero(T))

    # Giving the specific and general interactions a queue each was slower, as the pairwise
    #   force kernel then shares the device with more work at once
    side = side_work_start(get_backend(sys.coords))
    # The unwrap plan may have been last used on the main stream, e.g. by the barostat
    shared = (sys.coords, sys.velocities, sys.atoms, buffers.fs_mat, buffers.virial_slots,
              fs, buffers.reorder_seq, unwrap_plan_arrays(sys.topology)...)
    with_pairwise_partition(values(pairwise_inters)) do pis_nonl, pis_nl
        # The kernels using the neighbor list are launched first as they take the longest
        if length(pis_nl) > 0
            start_pairwise_forces_gpu!(buffers, sys, pis_nl, neighbors, Val(needs_vir),
                                       step_n, side)
        end
        # The specific forces are launched first, which was faster than after the general
        #   ones as they are independent kernels that finish early
        run_side_work!(side, shared) do
            zero_fs && zero_forces_gpu!(fs)
            specific_forces_gpu!(buffers.fs_mat, buffers.virial_slots,
                                 values(specific_inter_lists), sys.coords, sys.velocities,
                                 sys.atoms, sys.boundary, Val(needs_vir), step_n,
                                 sys.force_units, Val(T))
            general_forces!(side)
        end
        if length(pis_nonl) > 0
            nbs = NoNeighborList(length(sys))
            pairwise_forces_loop_gpu!(buffers, sys, pis_nonl, nbs, Val(needs_vir), step_n)
        end
        side_work_finish!(side)
        if length(pis_nl) > 0
            finish_pairwise_force_units_gpu!(fs, buffers, sys, pis_nl, neighbors,
                                             Val(needs_vir), step_n, Val(accumulate))
        else
            apply_force_units_gpu!(fs, buffers.fs_mat, sys.force_units, Val(D), Val(T),
                                   Val(accumulate))
        end
        return nothing
    end

    if needs_vir
        fold_virial_slots!(buffers.virial_nounits, buffers.virial_slots)
        buffers.virial .+= from_device(buffers.virial_nounits) .* sys.energy_units
    end
    return fs
end
