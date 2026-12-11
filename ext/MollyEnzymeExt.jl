# Code for taking gradients with Enzyme
# This file is only loaded when Enzyme is imported

module MollyEnzymeExt

using Molly
using Enzyme
using Enzyme.EnzymeCore.EnzymeRules: EnzymeRules, RevConfig, Annotation
using FFTW
using GPUArrays
using KernelAbstractions

const GPUArraysCore = GPUArrays.GPUArraysCore

function __init__()
    # On Julia 1.11 the LLVM Attributor that Enzyme runs before differentiating marks the
    #   pointer arguments of calls that are not inlined in GPU kernels as readnone, so the
    #   gradient through the call is silently dropped. On Julia 1.10 it overflows the stack
    #   on the ReaxFF gradient. Later versions do not run it.
    @static if VERSION < v"1.12"
        Enzyme.Compiler.RunAttributor[] = false
    end
    return nothing
end

EnzymeRules.inactive_type(::Type{<:GPUCellListNeighborList}) = true
EnzymeRules.inactive(::typeof(is_on_gpu), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.default_strictness), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.check_strictness), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.check_specific_inter_lists), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.check_reaction_field_parameters), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.check_neighbor_finder), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.check_float_types), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.check_n_dims), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.check_float_type_consistency), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.check_cutoff_box_size), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.report_issue), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.check_units), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.check_force_units), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.check_energy_units), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.has_infinite_boundary), args...) = nothing
EnzymeRules.inactive(::typeof(random_coord), args...) = nothing
EnzymeRules.inactive(::typeof(random_velocity), args...) = nothing
EnzymeRules.inactive(::typeof(random_velocities), args...) = nothing
EnzymeRules.inactive(::typeof(random_velocities!), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.setup_virtual_sites), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.check_gbsa_n_threads), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.atoms_bonded_to_N), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.atoms_carboxylate_O), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.lookup_table), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.radius_classes), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.gb_log_scaling), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.calculate_n_dof), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.setup_constraints!), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.default_show_progress), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.default_check_nans), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.check_array_nans), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.isnan_svec_array), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.setup_progress), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.setup_progress_minimizer), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.next_nograd!), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.update_nograd!), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.needs_virial_schedule), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.parse_splitting), args...) = nothing
EnzymeRules.inactive(::typeof(use_neighbors), args...) = nothing
EnzymeRules.inactive(::typeof(find_neighbors), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.prepare_QEq_csr_cpu!), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.refind_neighbors), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.tracks_displacements), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.uses_neighbor_list), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.mts_level_neighbors), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.uses_gpu_neighbor_finder), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.claim_block!), args...) = nothing
EnzymeRules.inactive_type(::Type{<:GPUNeighborFinder}) = true
EnzymeRules.inactive_type(::Type{<:GPUCellListNeighborFinder}) = true
EnzymeRules.inactive_type(::Type{<:Molly.GPUCellListState}) = true
EnzymeRules.inactive_type(::Type{<:DistanceNeighborFinder}) = true
EnzymeRules.inactive_type(::Type{<:TreeNeighborFinder}) = true
EnzymeRules.inactive_type(::Type{<:CellListMapNeighborFinder}) = true
EnzymeRules.inactive_type(::Type{<:Molly.DisplacementTracker}) = true
EnzymeRules.inactive(::typeof(visualize), args...) = nothing
EnzymeRules.inactive(::typeof(place_atoms), args...) = nothing
EnzymeRules.inactive(::typeof(place_diatomics), args...) = nothing
EnzymeRules.inactive(::typeof(read_frame!), args...) = nothing
EnzymeRules.inactive(::typeof(Molly.kabsch_rotation_nograd), args...) = nothing

# With the whole-function rules below, the GPU buffers are pure scratch: the rules
# recompute every cotangent from the system and the incoming seed and never read a buffer
# shadow. Allocating them is therefore not part of the derivative, which also keeps the
# ~20 device arrays `init_buffers!` allocates out of Enzyme's shadow bookkeeping. The CPU
# method is untouched, where the buffers do carry gradients.
EnzymeRules.inactive(::typeof(Molly.init_buffers!),
                     ::Molly.System{<:Any, <:AbstractGPUArray}, args...) = nothing

# Differentiable PME

# See https://github.com/EnzymeAD/Enzyme.jl/issues/2298
EnzymeRules.inactive(::typeof(plan_rfft ), args...) = nothing
EnzymeRules.inactive(::typeof(plan_brfft), args...) = nothing

# See rfft and brfft rrules in AbstractFFTs.jl

# The modes of the half spectrum that are not their own conjugate each stand for two modes
# of the full mesh. The real transforms fold that factor of two in, so the adjoints have to
# take it back out.
function hermitian_scale(charge_grid::AbstractArray{T, 3}, recip_grid) where T
    n = size(charge_grid, 1)
    scale = [(isone(i) || 2*(i-1) == n ? one(T) : T(2)) for i in 1:size(recip_grid, 1)]
    return reshape(Molly.to_device(scale, Molly.array_type(recip_grid)), :, 1, 1)
end

function EnzymeRules.augmented_primal(config, ::Const{typeof(Molly.grad_safe_fft!)}, t,
                                      charge_grid, recip_grid, fft_plan)
    Molly.grad_safe_fft!(charge_grid.val, recip_grid.val, fft_plan.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config, ::Const{typeof(Molly.grad_safe_fft!)}, dret, tape,
                             charge_grid, recip_grid, fft_plan)
    scale = hermitian_scale(charge_grid.val, recip_grid.val)
    # The real grid is read but not written, so its shadow is added to
    charge_grid.dval .+= brfft(recip_grid.dval ./ scale, size(charge_grid.val, 1))
    return (nothing, nothing, nothing)
end

function EnzymeRules.augmented_primal(config, ::Const{typeof(Molly.grad_safe_bfft!)}, t,
                                      charge_grid, recip_grid, bfft_plan)
    Molly.grad_safe_bfft!(charge_grid.val, recip_grid.val, bfft_plan.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config, ::Const{typeof(Molly.grad_safe_bfft!)}, dret, tape,
                             charge_grid, recip_grid, bfft_plan)
    scale = hermitian_scale(charge_grid.val, recip_grid.val)
    # The real grid is overwritten, so its shadow is consumed here
    recip_grid.dval .= scale .* rfft(charge_grid.dval)
    charge_grid.dval .= zero(eltype(charge_grid.dval))
    return (nothing, nothing, nothing)
end

# Calculate the gradient of a CV with respect to the input coordinates
# Works for systems with and without units
function Molly.cv_gradient_enzyme(cv_type, coords, atoms=nothing, boundary=nothing,
                                  velocities=nothing)
    d_coords = zero(coords)
    unit_arr = Any[u"nm"]

    _, cv_val_ustrip = autodiff(
        set_runtime_activity(ReverseWithPrimal), # set_runtime_activity necessary for units
        Molly.calculate_cv_ustrip!,
        Active,
        Const(unit_arr),
        Const(cv_type),
        Duplicated(coords, d_coords),
        Const(atoms),
        Const(boundary),
        Const(velocities),
    )

    # Correct the units after the ustrip
    u = only(unit_arr)
    d_coords = d_coords .* u ./ unit(d_coords[1][1])^2

    return d_coords, cv_val_ustrip * u
end

# Fallback, analytic methods are defined for built-in collective variables
function Molly.cv_gradient(cv_type, coords, atoms=nothing, boundary=nothing, velocities=nothing)
    return Molly.cv_gradient_enzyme(cv_type, coords, atoms, boundary, velocities)
end

# Optimisations for dict_get gradients

# Tape encoding: the value came from `default`, the slot to accumulate into in the shadow
# dictionary, or the value came from the dictionary but there is nowhere to accumulate it
const dict_get_from_default = 0
const dict_get_no_shadow = -1

@inline dict_get_default_cotangent(::Const, dret, tape) = nothing
@inline function dict_get_default_cotangent(default::Active, dret, tape)
    (dret isa Type) && return zero(default.val)
    return tape == dict_get_from_default ? dret.val : zero(default.val)
end
@inline function dict_get_default_cotangent(default::Annotation, dret, tape)
    error("Enzyme passed $(typeof(default)) for the default value of dict_get, which the " *
          "rule cannot accumulate into")
end

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.dict_get)},
                                      ::Type{RT}, dic::Annotation{<:Dict},
                                      key::Annotation, default::Annotation) where RT
    EnzymeRules.width(config) == 1 ||
        error("the Molly dict_get reverse rule does not support batch mode")
    idx = Base.ht_keyindex(dic.val, key.val)
    T = typeof(default.val)
    val = (idx > 0 ? T(@inbounds dic.val.vals[idx]) : default.val)
    tape = if idx <= 0
        dict_get_from_default
    elseif dic isa Const || dic.dval === dic.val
        # `set_runtime_activity` can hand a rule a shadow that is the primal itself, and
        # accumulating into that would corrupt the parameter dictionary
        dict_get_no_shadow
    else
        Base.ht_keyindex(dic.dval, key.val) # -1 when the shadow lacks the key
    end
    primal = (EnzymeRules.needs_primal(config) ? val : nothing)
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       Int}(primal, nothing, tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{typeof(Molly.dict_get)},
                             dret, tape::Int, dic::Annotation{<:Dict},
                             key::Annotation, default::Annotation)
    if tape > 0 && !(dret isa Type)
        vals = dic.dval.vals
        @inbounds vals[tape] += convert(eltype(vals), dret.val)
    end
    return (nothing, nothing, dict_get_default_cotangent(default, dret, tape))
end

# Reverse rule for the CPU pairwise potential energy loop
#
# Enzyme can differentiate `pairwise_pe_loop` itself, but the reverse of the threaded loop
# accumulates the cotangent of every coordinate and atom parameter it touches with an atomic
# operation, since the threads share the shadow arrays, and it keeps a tape entry for every
# neighbor pair. The atomics contend on the cache lines of the shadows and cost more than
# the derivative arithmetic. Here the reverse pass walks the pairs in the same blocks as the
# primal, differentiating one block at a time with Enzyme so that the tape of a block stays
# in cache, and each task accumulates into its own copy of the shadows, which are summed
# into the real shadows afterwards. The primal is unchanged and nothing is recorded in the
# augmented forward pass. The rule covers systems without units whose interactions do not
# use the velocities; anything else is differentiated by Enzyme as before.

# Pairs per block of the reverse pass, larger than the blocks of the primal as each block is
#   one Enzyme call
const cpu_pairwise_block_size = 2048

# The block energy scaled by the incoming cotangent, so the block adjoint is seeded by it
@inline function cpu_pairwise_nl_block_scaled(atoms, coords, velocities, boundary, neighbors,
                                              inters, step_n, block_start, block_stop, th,
                                              use_vel, seed)
    return seed * Molly.pairwise_pe_nl_block(atoms, coords, velocities, boundary, neighbors,
                                             NoUnits, inters, step_n, block_start, block_stop,
                                             th, use_vel)
end

@inline function cpu_pairwise_nonl_range_scaled(atoms, coords, velocities, boundary, inters,
                                                step_n, range_i, n_ranges, n_atoms, th,
                                                use_vel, seed)
    return seed * Molly.pairwise_pe_nonl_range(atoms, coords, velocities, boundary, NoUnits,
                                               inters, step_n, range_i, n_ranges, n_atoms, th,
                                               use_vel)
end

@inline cpu_add_cotangent(x, ::Nothing) = x
@inline cpu_add_cotangent(x, y) = Enzyme.Compiler.recursive_add(x, y)

# Per-task copies of the shadows of the coordinates and atoms, reused across calls so that a
#   gradient does not allocate and touch new pages every time
function cpu_pairwise_chunks(coords::AbstractVector, atoms::AbstractVector, n_chunks::Integer)
    key = (:molly_cpu_pairwise_grad, typeof(coords), length(coords), typeof(atoms),
           length(atoms), n_chunks)
    return get!(task_local_storage(), key) do
        ([zero(coords) for _ in 1:n_chunks], [Enzyme.make_zero(atoms) for _ in 1:n_chunks])
    end::Tuple{Vector{typeof(coords)}, Vector{typeof(atoms)}}
end

@inline cpu_chunk_shadow(chunks, chunk_i, ::Nothing) = nothing
@inline cpu_chunk_shadow(chunks, chunk_i, shadow) = @inbounds chunks[chunk_i]

@inline cpu_zero_chunk!(::Nothing) = nothing
@inline function cpu_zero_chunk!(chunk::AbstractVector)
    isempty(chunk) && return nothing
    fill!(chunk, Enzyme.make_zero(first(chunk)))
    return nothing
end

# Adjoints of the blocks of pairs claimed by one task, accumulated into its shadow copies and
#   returned for the interactions and the boundary, which are passed by value
function cpu_pairwise_chunk_adjoint!(dcoords_c, datoms_c, next_block, n_blocks, n_nbs, cs, as,
                                     vels, bnd, ::Type{BA}, nbs, inters, ::Type{IA}, step_n,
                                     ::Val{TH}, seed) where {BA, IA, TH}
    dinters = Enzyme.make_zero(inters)
    dbnd = Enzyme.make_zero(bnd)
    while true
        b = Threads.atomic_add!(next_block, 1)
        b > n_blocks && break
        block_start = (b - 1) * cpu_pairwise_block_size + 1
        block_stop = min(b * cpu_pairwise_block_size, n_nbs)
        res = autodiff(Reverse, cpu_pairwise_nl_block_scaled, Active, dup(as, datoms_c),
                       dup(cs, dcoords_c), Const(vels), BA(bnd), Const(nbs), IA(inters),
                       Const(step_n), Const(block_start), Const(block_stop), Const(Val(TH)),
                       Const(Val(false)), Const(seed))[1]
        dbnd = cpu_add_cotangent(dbnd, res[4])
        dinters = cpu_add_cotangent(dinters, res[6])
    end
    return dinters, dbnd
end

function cpu_pairwise_nonl_chunk_adjoint!(dcoords_c, datoms_c, next_range, n_ranges, n_atoms,
                                          cs, as, vels, bnd, ::Type{BA}, inters, ::Type{IA},
                                          step_n, ::Val{TH}, seed) where {BA, IA, TH}
    dinters = Enzyme.make_zero(inters)
    dbnd = Enzyme.make_zero(bnd)
    while true
        r = Threads.atomic_add!(next_range, 1)
        r > n_ranges && break
        res = autodiff(Reverse, cpu_pairwise_nonl_range_scaled, Active, dup(as, datoms_c),
                       dup(cs, dcoords_c), Const(vels), BA(bnd), IA(inters), Const(step_n),
                       Const(r), Const(n_ranges), Const(n_atoms), Const(Val(TH)),
                       Const(Val(false)), Const(seed))[1]
        dbnd = cpu_add_cotangent(dbnd, res[4])
        dinters = cpu_add_cotangent(dinters, res[5])
    end
    return dinters, dbnd
end

# Sum the shadow copies of the tasks into the real shadows
function cpu_reduce_chunks!(dcoords, datoms, dcoords_chunks, datoms_chunks, n_chunks)
    n = (isnothing(dcoords) ? length(datoms) : length(dcoords))
    Threads.@threads for i in 1:n
        if !isnothing(dcoords)
            @inbounds begin
                s = dcoords[i]
                for c in 1:n_chunks
                    s += dcoords_chunks[c][i]
                end
                dcoords[i] = s
            end
        end
        if !isnothing(datoms)
            @inbounds begin
                a = datoms[i]
                for c in 1:n_chunks
                    a = Enzyme.Compiler.recursive_add(a, datoms_chunks[c][i])
                end
                datoms[i] = a
            end
        end
    end
    return nothing
end

@inline cpu_annotation_type(::Const) = Const
@inline cpu_annotation_type(::Annotation) = Active

const cpu_pairwise_coords_type = Vector{<:SVector{<:Any, <:Union{Float32, Float64}}}

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.pairwise_pe_loop)},
                                      ::Type{<:Active}, atoms::Annotation{<:Vector},
                                      coords::Annotation{<:cpu_pairwise_coords_type},
                                      velocities::Annotation, boundary::Annotation,
                                      neighbors::Const, energy_units::Const{typeof(NoUnits)},
                                      n_atoms::Const, pis_nonl::Annotation{<:Tuple},
                                      pis_nl::Annotation{<:Tuple}, step_n::Const,
                                      th::Const{<:Val}, nt::Const{<:Val},
                                      use_vel::Const{Val{false}}, grad_safe::Const{<:Val})
    EnzymeRules.width(config) == 1 ||
        error("the Molly pairwise_pe_loop reverse rule does not support batch mode")
    pe = func.val(atoms.val, coords.val, velocities.val, boundary.val, neighbors.val,
                  energy_units.val, n_atoms.val, pis_nonl.val, pis_nl.val, step_n.val, th.val,
                  nt.val, use_vel.val, grad_safe.val)
    primal = (EnzymeRules.needs_primal(config) ? pe : nothing)
    return EnzymeRules.AugmentedReturn(primal, nothing, nothing)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{typeof(Molly.pairwise_pe_loop)},
                             dret::Active, tape::Nothing, atoms::Annotation{<:Vector},
                             coords::Annotation{<:cpu_pairwise_coords_type},
                             velocities::Annotation, boundary::Annotation, neighbors::Const,
                             energy_units::Const{typeof(NoUnits)}, n_atoms::Const,
                             pis_nonl::Annotation{<:Tuple}, pis_nl::Annotation{<:Tuple},
                             step_n::Const, th::Const{Val{TH}}, nt::Const{Val{NT}},
                             use_vel::Const{Val{false}}, grad_safe::Const{<:Val}) where {TH, NT}
    seed = dret.val
    cs, as, vels, bnd = coords.val, atoms.val, velocities.val, boundary.val
    dcoords, datoms = whole_shadow(coords), whole_shadow(atoms)
    BA = cpu_annotation_type(boundary)
    n_chunks = min(NT, Threads.nthreads())
    chunked = (n_chunks > 1) && !(isnothing(dcoords) && isnothing(datoms))
    if chunked
        dcoords_chunks, datoms_chunks = cpu_pairwise_chunks(cs, as, n_chunks)
    end
    dinters_nl = Enzyme.make_zero(pis_nl.val)
    dinters_nonl = Enzyme.make_zero(pis_nonl.val)
    dbnd = Enzyme.make_zero(bnd)

    if length(pis_nl.val) > 0 && !isnothing(neighbors.val) && length(neighbors.val) > 0
        n_nbs = length(neighbors.val)
        n_blocks = cld(n_nbs, cpu_pairwise_block_size)
        next_block = Threads.Atomic{Int}(1)
        IA = cpu_annotation_type(pis_nl)
        if chunked
            dinters_chunks = Vector{typeof(dinters_nl)}(undef, n_chunks)
            dbnd_chunks = Vector{typeof(dbnd)}(undef, n_chunks)
            Threads.@threads :dynamic for chunk_i in 1:n_chunks
                dcoords_c = cpu_chunk_shadow(dcoords_chunks, chunk_i, dcoords)
                datoms_c = cpu_chunk_shadow(datoms_chunks, chunk_i, datoms)
                cpu_zero_chunk!(dcoords_c)
                cpu_zero_chunk!(datoms_c)
                dinters_chunks[chunk_i], dbnd_chunks[chunk_i] = cpu_pairwise_chunk_adjoint!(
                        dcoords_c, datoms_c, next_block, n_blocks, n_nbs, cs, as, vels, bnd,
                        BA, neighbors.val, pis_nl.val, IA, step_n.val, Val(TH), seed)
            end
            cpu_reduce_chunks!(dcoords, datoms, dcoords_chunks, datoms_chunks, n_chunks)
            for chunk_i in 1:n_chunks
                dinters_nl = cpu_add_cotangent(dinters_nl, dinters_chunks[chunk_i])
                dbnd = cpu_add_cotangent(dbnd, dbnd_chunks[chunk_i])
            end
        else
            dinters_nl, dbnd_nl = cpu_pairwise_chunk_adjoint!(dcoords, datoms, next_block,
                        n_blocks, n_nbs, cs, as, vels, bnd, BA, neighbors.val, pis_nl.val, IA,
                        step_n.val, Val(TH), seed)
            dbnd = cpu_add_cotangent(dbnd, dbnd_nl)
        end
    end

    if length(pis_nonl.val) > 0
        n_ranges = 4 * n_chunks
        next_range = Threads.Atomic{Int}(1)
        IA = cpu_annotation_type(pis_nonl)
        if chunked
            dinters_chunks = Vector{typeof(dinters_nonl)}(undef, n_chunks)
            dbnd_chunks = Vector{typeof(dbnd)}(undef, n_chunks)
            Threads.@threads :dynamic for chunk_i in 1:n_chunks
                dcoords_c = cpu_chunk_shadow(dcoords_chunks, chunk_i, dcoords)
                datoms_c = cpu_chunk_shadow(datoms_chunks, chunk_i, datoms)
                cpu_zero_chunk!(dcoords_c)
                cpu_zero_chunk!(datoms_c)
                dinters_chunks[chunk_i], dbnd_chunks[chunk_i] = cpu_pairwise_nonl_chunk_adjoint!(
                        dcoords_c, datoms_c, next_range, n_ranges, n_atoms.val, cs, as, vels,
                        bnd, BA, pis_nonl.val, IA, step_n.val, Val(TH), seed)
            end
            cpu_reduce_chunks!(dcoords, datoms, dcoords_chunks, datoms_chunks, n_chunks)
            for chunk_i in 1:n_chunks
                dinters_nonl = cpu_add_cotangent(dinters_nonl, dinters_chunks[chunk_i])
                dbnd = cpu_add_cotangent(dbnd, dbnd_chunks[chunk_i])
            end
        else
            dinters_nonl, dbnd_nonl = cpu_pairwise_nonl_chunk_adjoint!(dcoords, datoms,
                        next_range, n_ranges, n_atoms.val, cs, as, vels, bnd, BA, pis_nonl.val,
                        IA, step_n.val, Val(TH), seed)
            dbnd = cpu_add_cotangent(dbnd, dbnd_nonl)
        end
    end

    return (nothing, nothing, nothing, value_cotangent!(boundary, dbnd), nothing, nothing,
            nothing, value_cotangent!(pis_nonl, dinters_nonl),
            value_cotangent!(pis_nl, dinters_nl), nothing, nothing, nothing, nothing, nothing)
end

# Reverse-mode rules for the GPU force and energy kernel launchers
#
# The adjoint kernels do not differentiate the primal kernel. They call
# `Enzyme.autodiff_deferred` on the *per-interaction* function - a small scalar function
# of a few coordinates, atoms and one interaction - contracted against the incoming
# cotangent, which turns the vector-Jacobian product into a scalar reverse-mode call.
# Enzyme then scatters the cotangents into the shadow arrays itself. That is safe across
# threads because Enzyme emits atomic adds for every adjoint memory update when the
# target is a GPU (`atomicAdd = parallel = true` in Enzyme's compiler.jl), so the fact
# that many pairs touch the same atom needs no handling here.
#
# The interaction *tuple* of a pairwise interaction is passed through a one-element
# device array rather than by value, so its cotangent is accumulated in device memory by
# the same mechanism instead of needing a cross-thread reduction.

EnzymeRules.inactive(::typeof(Base.task_local_storage), args...) = nothing
EnzymeRules.inactive_noinl(::typeof(Base.task_local_storage), args...) = nothing
EnzymeRules.inactive(::typeof(GPUArraysCore.assertscalar), args...) = nothing
EnzymeRules.inactive_noinl(::typeof(GPUArraysCore.assertscalar), args...) = nothing
if isdefined(GPUArraysCore, :_assertscalar)
    EnzymeRules.inactive(::typeof(GPUArraysCore._assertscalar), args...) = nothing
    EnzymeRules.inactive_noinl(::typeof(GPUArraysCore._assertscalar), args...) = nothing
end

# CUDA.jl defines an Enzyme rule for `GPUArrays._mapreduce` only for an `Active` return,
# so a reduction whose result Enzyme has already decided is inactive - `sum` over the
# `Bool` virtual site flags in the `System` constructor, for instance - finds the rule by
# signature and then fails to dispatch. A constant result carries no derivative, so the
# reverse pass is empty.
function EnzymeRules.augmented_primal(config::RevConfig,
                                      ofn::Const{typeof(GPUArrays._mapreduce)},
                                      ::Type{RT}, f::Const, op::Const,
                                      A::Annotation{<:AbstractGPUArray};
                                      dims, init) where {RT <: Const}
    primal = EnzymeRules.needs_primal(config) ?
             ofn.val(f.val, op.val, A.val; dims=dims, init=init) : nothing
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       Nothing}(primal, nothing, nothing)
end

function EnzymeRules.reverse(config::RevConfig, ofn::Const{typeof(GPUArrays._mapreduce)},
                             ::Type{RT}, tape, f::Const, op::Const,
                             A::Annotation{<:AbstractGPUArray};
                             dims, init) where {RT <: Const}
    return (nothing, nothing, nothing)
end

# From Enzyme.jl 0.13.212 the Enzyme reverse rule for `sum` takes any return activity,
# though it still has no augmented primal for a constant one, so the method above is
# ambiguous with it for `sum` and this more specific method is required
function EnzymeRules.reverse(config::RevConfig, ofn::Const{typeof(GPUArrays._mapreduce)},
                             ::Type{RT}, tape, f::Const{typeof(identity)},
                             op::Const{typeof(Base.add_sum)},
                             A::Annotation{<:AbstractGPUArray{T}};
                             dims, init) where {RT <: Const, T}
    return (nothing, nothing, nothing)
end

# Shadow of a field of an annotated argument, or `nothing` when there is no gradient to
# accumulate. Under runtime activity Enzyme may hand back a shadow that aliases the
# primal for an inactive value; writing to that would corrupt the primal, so it is
# treated as constant.
@inline grad_shadow(::Const, _) = nothing
@inline function grad_shadow(x::Annotation, f::Symbol)
    val, dval = getfield(x.val, f), getfield(x.dval, f)
    return val === dval ? nothing : dval
end

@inline whole_shadow(::Const) = nothing
@inline whole_shadow(x::Annotation) = x.val === x.dval ? nothing : x.dval

# `Duplicated` when there is a shadow to write into, `Const` otherwise. Splitting on the
# `Nothing` type means each combination gets its own kernel specialisation, so the
# unused branches cost nothing on the device.
@inline dup(x, dx) = Duplicated(x, dx, false)
@inline dup(x, ::Nothing) = Const(x)

# The neighbor list view used by the primal launchers
@inline function grad_nbs(neighbors)
    if typeof(neighbors) == Molly.NoNeighborList
        return neighbors
    else
        return @view neighbors.list[1:neighbors.n]
    end
end

# Cotangent of an argument Enzyme passes by value. `Active` arguments take their
# cotangent through the rule's return value, mixed-activity ones through a shadow
# reference. Anything else has no gradient to accumulate.
@inline add_cotangents(a::Tuple, b::Tuple) = map(add_cotangents, a, b)
@inline add_cotangents(a, b) = a + b

@inline value_cotangent!(::Active, dval) = dval
@inline value_cotangent!(::Const, dval) = nothing
@inline function value_cotangent!(arg::MixedDuplicated, dval)
    arg.dval[] = add_cotangents(arg.dval[], dval)
    return nothing
end
@inline function value_cotangent!(arg::Annotation, dval)
    error("Enzyme passed $(typeof(arg)) for an interaction tuple, which the GPU reverse " *
          "rules cannot accumulate into")
end

# Scratch the reverse pass needs on the device: an array holding the pairwise interaction
# tuple, its shadow, a one-element array for the scalar seed, and a host array to read the
# interaction cotangent back into. All four are tiny and are reused across calls through
# `buffers.grad_scratch`, so a gradient inside `simulate!` allocates nothing per step. They
# are only live inside one reverse pass, so pooling them is safe - unlike the tape below,
# which must be per call.
#
# The interaction tuple is replicated over `n_grad_slots` slots and each workgroup uses
# its own, because every thread accumulating into a single shadow serialises and costs
# more than the rest of the kernel put together.
const n_grad_slots = 512

struct GradScratch{I, S, H}
    inters_arr::I
    dinters_arr::I
    seed::S
    dinters_host::H
end

function GradScratch(inters, seed_eltype, AT)
    zi = Enzyme.make_zero(inters)
    inters_arr = Molly.to_device(fill(inters, n_grad_slots), AT)
    dinters_arr = Molly.to_device(fill(zi, n_grad_slots), AT)
    seed = Molly.to_device([zero(seed_eltype)], AT)
    return GradScratch(inters_arr, dinters_arr, seed, fill(zi, n_grad_slots))
end

# `nothing` buffers (or a scratch built for a different interaction tuple) means allocate
@inline scratch_matches(::Nothing, inters, seed_eltype) = false
@inline function scratch_matches(sc::GradScratch, inters, seed_eltype)
    return eltype(sc.inters_arr) === typeof(inters) && eltype(sc.seed) === seed_eltype
end

function grad_scratch!(buffers, inters, seed_eltype, AT)
    sc = buffers.grad_scratch[]
    if !scratch_matches(sc, inters, seed_eltype)
        sc = GradScratch(inters, seed_eltype, AT)
        buffers.grad_scratch[] = sc
    end
    # `fill!` runs on the device, so no host allocation and no synchronisation
    fill!(sc.inters_arr, inters)
    fill!(sc.dinters_arr, Enzyme.make_zero(inters))
    return sc::GradScratch
end

# The kernel-level rules below allocate their own one-element arrays; they are not on the
# hot path (the whole-function rules take over) so they are left simple. A one-element
# array means every workgroup lands on slot 1, which is the old behaviour.
function inters_device_pair(inters, AT)
    return Molly.to_device([inters], AT), Molly.to_device([Enzyme.make_zero(inters)], AT)
end

# One slot per workgroup, so the threads that share a slot are the ones already sharing a
# cache line. `group` comes from `@index(Group, Linear)` inside the kernel.
@inline grad_slot(group, inters_arr) = mod1(Int(group), length(inters_arr))

# Pairwise potential energy

@inline function pairwise_pe_contrib(coords, atoms, inters_arr, slot, velocities, boundary,
                                     i, j, special, step_n, ::Val{E}, seed) where E
    @inbounds begin
        inters = inters_arr[slot]
        coord_i, coord_j = coords[i], coords[j]
        vel_i = Molly.kernel_maybe_velocity(velocities, i)
        vel_j = Molly.kernel_maybe_velocity(velocities, j)
        dr = vector(coord_i, coord_j, boundary)
        pe = Molly.sum_pairwise_potentials_gpu(inters, dr, atoms[i], atoms[j], Val(E), special,
                                               coord_i, coord_j, boundary, vel_i, vel_j, step_n)
        return seed * ustrip(pe[1])
    end
end

@kernel inbounds=true function pairwise_pe_rev_kernel!(coords, dcoords, atoms, datoms,
                        inters_arr, dinters_arr, velocities, dvelocities, boundary,
                        neighbors, step_n, eu, dpe_vec)
    inter_i = @index(Global, Linear)

    if inter_i <= length(neighbors)
        i, j, special = neighbors[inter_i]
        seed = dpe_vec[1]
        slot = grad_slot(@index(Group, Linear), inters_arr)
        Enzyme.autodiff_deferred(
            Reverse, Const(pairwise_pe_contrib), Active{eltype(dpe_vec)},
            dup(coords, dcoords), dup(atoms, datoms), dup(inters_arr, dinters_arr),
            Const(slot), dup(velocities, dvelocities), Const(boundary), Const(i), Const(j),
            Const(special), Const(step_n), Const(eu), Const(seed),
        )
    end
end

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.pairwise_pe_loop_gpu!)},
                                      ::Type{RT}, pe_vec_nounits::Annotation,
                                      buffers::Annotation, sys::Annotation,
                                      pairwise_inters::Annotation, neighbors::Annotation,
                                      step_n::Annotation) where RT
    func.val(pe_vec_nounits.val, buffers.val, sys.val, pairwise_inters.val, neighbors.val,
             step_n.val)
    primal = EnzymeRules.needs_primal(config) ? pe_vec_nounits.val : nothing
    shadow = (EnzymeRules.needs_shadow(config) && !(pe_vec_nounits isa Const)) ?
             pe_vec_nounits.dval : nothing
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       Nothing}(primal, shadow, nothing)
end

function EnzymeRules.reverse(config::RevConfig,
                             func::Const{typeof(Molly.pairwise_pe_loop_gpu!)},
                             ::Type{RT}, tape, pe_vec_nounits::Annotation,
                             buffers::Annotation, sys::Annotation,
                             pairwise_inters::Annotation, neighbors::Annotation,
                             step_n::Annotation) where RT
    dinters = nothing
    dpe_vec = whole_shadow(pe_vec_nounits)
    if !isnothing(dpe_vec) && length(neighbors.val) > 0
        s = sys.val
        AT = array_type(s)
        nbs = grad_nbs(neighbors.val)
        vels = (Molly.any_uses_velocity(pairwise_inters.val) ? s.velocities : nothing)
        dvels = isnothing(vels) ? nothing : grad_shadow(sys, :velocities)
        inters_arr, dinters_arr = inters_device_pair(pairwise_inters.val, AT)

        backend = get_backend(s.coords)
        kernel! = pairwise_pe_rev_kernel!(backend, Molly.gpu_threads_pairwise(length(nbs)))
        kernel!(s.coords, grad_shadow(sys, :coords), s.atoms, grad_shadow(sys, :atoms),
                inters_arr, dinters_arr, vels, dvels, s.boundary, nbs, step_n.val,
                Val(s.energy_units), dpe_vec; ndrange=length(nbs))
        dinters = Molly.from_device(dinters_arr)[1]
    end
    if !(pairwise_inters isa Const)
        dinters = isnothing(dinters) ? Enzyme.make_zero(pairwise_inters.val) : dinters
        return (nothing, nothing, nothing, value_cotangent!(pairwise_inters, dinters),
                nothing, nothing)
    end
    return (nothing, nothing, nothing, nothing, nothing, nothing)
end

# Pairwise forces

@inline function pairwise_force_contrib(coords, atoms, inters_arr, slot, velocities,
                                        boundary, i, j, special, step_n, ::Val{F}, ::Val{D},
                                        dfs_mat) where {F, D}
    @inbounds begin
        inters = inters_arr[slot]
        coord_i, coord_j = coords[i], coords[j]
        vel_i = Molly.kernel_maybe_velocity(velocities, i)
        vel_j = Molly.kernel_maybe_velocity(velocities, j)
        dr = vector(coord_i, coord_j, boundary)
        f = Molly.sum_pairwise_forces_gpu(inters, dr, atoms[i], atoms[j], Val(F), special,
                                          coord_i, coord_j, boundary, vel_i, vel_j, step_n)
        s = zero(eltype(dfs_mat))
        for dim in 1:D
            fval = ustrip(f[dim])
            # The primal does fs_mat[dim, i] += -fval and fs_mat[dim, j] += fval
            s += fval * (dfs_mat[dim, j] - dfs_mat[dim, i])
        end
        return s
    end
end

@kernel inbounds=true function pairwise_force_rev_kernel!(coords, dcoords, atoms, datoms,
                        inters_arr, dinters_arr, velocities, dvelocities, boundary,
                        neighbors, step_n, fu, dv, dfs_mat)
    inter_i = @index(Global, Linear)

    if inter_i <= length(neighbors)
        i, j, special = neighbors[inter_i]
        slot = grad_slot(@index(Group, Linear), inters_arr)
        Enzyme.autodiff_deferred(
            Reverse, Const(pairwise_force_contrib), Active{eltype(dfs_mat)},
            dup(coords, dcoords), dup(atoms, datoms), dup(inters_arr, dinters_arr),
            Const(slot), dup(velocities, dvelocities), Const(boundary), Const(i), Const(j),
            Const(special), Const(step_n), Const(fu), Const(dv), Const(dfs_mat),
        )
    end
end

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.pairwise_forces_loop_gpu!)},
                                      ::Type{RT}, buffers::Annotation, sys::Annotation,
                                      pairwise_inters::Annotation, neighbors::Annotation,
                                      needs_vir::Const, step_n::Annotation) where RT
    func.val(buffers.val, sys.val, pairwise_inters.val, neighbors.val, needs_vir.val,
             step_n.val)
    primal = EnzymeRules.needs_primal(config) ? buffers.val : nothing
    shadow = (EnzymeRules.needs_shadow(config) && !(buffers isa Const)) ? buffers.dval : nothing
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       Nothing}(primal, shadow, nothing)
end

function EnzymeRules.reverse(config::RevConfig,
                             func::Const{typeof(Molly.pairwise_forces_loop_gpu!)},
                             ::Type{RT}, tape, buffers::Annotation, sys::Annotation,
                             pairwise_inters::Annotation, neighbors::Annotation,
                             needs_vir::Const{Val{NV}}, step_n::Annotation) where {RT, NV}
    NV && error("gradients through the virial are not implemented on the GPU")
    dinters = nothing
    dfs_mat = grad_shadow(buffers, :fs_mat)
    if !isnothing(dfs_mat) && length(neighbors.val) > 0
        s = sys.val
        D = length(eltype(s.coords))
        AT = array_type(s)
        nbs = grad_nbs(neighbors.val)
        vels = (Molly.any_uses_velocity(pairwise_inters.val) ? s.velocities : nothing)
        dvels = isnothing(vels) ? nothing : grad_shadow(sys, :velocities)
        inters_arr, dinters_arr = inters_device_pair(pairwise_inters.val, AT)

        backend = get_backend(s.coords)
        kernel! = pairwise_force_rev_kernel!(backend, Molly.gpu_threads_pairwise(length(nbs)))
        kernel!(s.coords, grad_shadow(sys, :coords), s.atoms, grad_shadow(sys, :atoms),
                inters_arr, dinters_arr, vels, dvels, s.boundary, nbs, step_n.val,
                Val(s.force_units), Val(D), dfs_mat; ndrange=length(nbs))
        dinters = Molly.from_device(dinters_arr)[1]
    end
    if !(pairwise_inters isa Const)
        dinters = isnothing(dinters) ? Enzyme.make_zero(pairwise_inters.val) : dinters
        return (nothing, nothing, value_cotangent!(pairwise_inters, dinters), nothing,
                nothing, nothing)
    end
    return (nothing, nothing, nothing, nothing, nothing, nothing)
end

# Specific interactions
# The five arities differ only in how many atom indices they carry, so the per-interaction
# functions, the adjoint kernels and the rules are generated from one template each.

for (N, idxs) in ((1, (:is,)), (2, (:is, :js)), (3, (:is, :js, :ks)),
                  (4, (:is, :js, :ks, :ls)), (5, (:is, :js, :ks, :ls, :ms)))
    pe_contrib = Symbol("specific_pe_contrib_", N)
    force_contrib = Symbol("specific_force_contrib_", N)
    pe_kernel = Symbol("specific_pe_", N, "_rev_kernel!")
    force_kernel = Symbol("specific_force_", N, "_rev_kernel!")
    inds = [Symbol("i", n) for n in 1:N]
    fnames = [Symbol("f", n) for n in 1:N]
    coord_args = [:(coords[$(inds[n])]) for n in 1:N]
    atom_args = [:(atoms[$(inds[n])]) for n in 1:N]
    vel_args = [:(velocities[$(inds[n])]) for n in 1:N]
    idx_reads = [:($(inds[n]) = $(idxs[n])[inter_i]) for n in 1:N]

    @eval begin
        @inline function $pe_contrib(coords, atoms, inters, velocities, data, boundary,
                                     inter_i, $(inds...), step_n, ::Val{E}, seed) where E
            @inbounds begin
                pe = Molly.potential_energy_gpu(inters[inter_i], $(coord_args...), boundary,
                                                $(atom_args...), E, $(vel_args...), step_n, data)
                return seed * ustrip(pe)
            end
        end

        @kernel inbounds=true function $pe_kernel(coords, dcoords, atoms, datoms, inters,
                                dinters, velocities, dvelocities, data, ddata, boundary,
                                step_n, $(idxs...), eu, dpe_vec)
            inter_i = @index(Global, Linear)

            if inter_i <= length(is)
                $(idx_reads...)
                seed = dpe_vec[1]
                Enzyme.autodiff_deferred(
                    Reverse, Const($pe_contrib), Active{eltype(dpe_vec)},
                    dup(coords, dcoords), dup(atoms, datoms), dup(inters, dinters),
                    dup(velocities, dvelocities), dup(data, ddata), Const(boundary),
                    Const(inter_i), $([:(Const($(inds[n]))) for n in 1:N]...),
                    Const(step_n), Const(eu), Const(seed),
                )
            end
        end

        @inline function $force_contrib(coords, atoms, inters, velocities, data, boundary,
                                        inter_i, $(inds...), step_n, ::Val{F}, ::Val{D},
                                        dfs_mat) where {F, D}
            @inbounds begin
                fs = Molly.force_gpu(inters[inter_i], $(coord_args...), boundary,
                                     $(atom_args...), F, $(vel_args...), step_n, data)
                s = zero(eltype(dfs_mat))
                for dim in 1:D
                    $([:(s += ustrip(fs.$(fnames[n])[dim]) * dfs_mat[dim, $(inds[n])])
                       for n in 1:N]...)
                end
                return s
            end
        end

        @kernel inbounds=true function $force_kernel(coords, dcoords, atoms, datoms, inters,
                                dinters, velocities, dvelocities, data, ddata, boundary,
                                step_n, $(idxs...), fu, dv, dfs_mat)
            inter_i = @index(Global, Linear)

            if inter_i <= length(is)
                $(idx_reads...)
                Enzyme.autodiff_deferred(
                    Reverse, Const($force_contrib), Active{eltype(dfs_mat)},
                    dup(coords, dcoords), dup(atoms, datoms), dup(inters, dinters),
                    dup(velocities, dvelocities), dup(data, ddata), Const(boundary),
                    Const(inter_i), $([:(Const($(inds[n]))) for n in 1:N]...),
                    Const(step_n), Const(fu), Const(dv), Const(dfs_mat),
                )
            end
        end
    end
end

# The interaction list arity is a type, so the kernel for it is picked at compile time
for (N, IL) in ((1, :InteractionList1Atoms), (2, :InteractionList2Atoms),
                (3, :InteractionList3Atoms), (4, :InteractionList4Atoms),
                (5, :InteractionList5Atoms))
    @eval begin
        @inline specific_pe_rev_kernel(::$IL) = $(Symbol("specific_pe_", N, "_rev_kernel!"))
        @inline specific_force_rev_kernel(::$IL) = $(Symbol("specific_force_", N, "_rev_kernel!"))
    end
end

@inline inter_list_indices(il::InteractionList1Atoms) = (il.is,)
@inline inter_list_indices(il::InteractionList2Atoms) = (il.is, il.js)
@inline inter_list_indices(il::InteractionList3Atoms) = (il.is, il.js, il.ks)
@inline inter_list_indices(il::InteractionList4Atoms) = (il.is, il.js, il.ks, il.ls)
@inline inter_list_indices(il::InteractionList5Atoms) = (il.is, il.js, il.ks, il.ls, il.ms)

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.specific_pe_gpu!)},
                                      ::Type{RT}, pe_vec_nounits::Annotation,
                                      inter_list::Annotation, coords::Annotation{<:AbstractGPUArray},
                                      velocities::Annotation, atoms::Annotation,
                                      boundary::Annotation, step_n::Annotation,
                                      energy_units::Annotation, TH::Const) where RT
    func.val(pe_vec_nounits.val, inter_list.val, coords.val, velocities.val, atoms.val,
             boundary.val, step_n.val, energy_units.val, TH.val)
    primal = EnzymeRules.needs_primal(config) ? pe_vec_nounits.val : nothing
    shadow = (EnzymeRules.needs_shadow(config) && !(pe_vec_nounits isa Const)) ?
             pe_vec_nounits.dval : nothing
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       Nothing}(primal, shadow, nothing)
end

function EnzymeRules.reverse(config::RevConfig,
                             func::Const{typeof(Molly.specific_pe_gpu!)},
                             ::Type{RT}, tape, pe_vec_nounits::Annotation,
                             inter_list::Annotation, coords::Annotation{<:AbstractGPUArray},
                             velocities::Annotation, atoms::Annotation,
                             boundary::Annotation, step_n::Annotation,
                             energy_units::Annotation, TH::Const) where RT
    dpe_vec = whole_shadow(pe_vec_nounits)
    il = inter_list.val
    if !isnothing(dpe_vec) && length(il) > 0
        backend = get_backend(coords.val)
        kernel! = specific_pe_rev_kernel(il)(backend, Molly.gpu_threads_specific(length(il)))
        kernel!(coords.val, whole_shadow(coords), atoms.val, whole_shadow(atoms),
                il.inters, grad_shadow(inter_list, :inters), velocities.val,
                whole_shadow(velocities), il.data, grad_shadow(inter_list, :data),
                boundary.val, step_n.val, inter_list_indices(il)...,
                Val(energy_units.val), dpe_vec; ndrange=length(il))
    end
    return ntuple(Returns(nothing), Val(9))
end

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.specific_forces_gpu!)},
                                      ::Type{RT}, fs_mat::Annotation, vir::Annotation,
                                      inter_list::Annotation, coords::Annotation{<:AbstractGPUArray},
                                      velocities::Annotation, atoms::Annotation,
                                      boundary::Annotation, needs_vir::Const,
                                      step_n::Annotation, force_units::Annotation,
                                      TH::Const) where RT
    func.val(fs_mat.val, vir.val, inter_list.val, coords.val, velocities.val, atoms.val,
             boundary.val, needs_vir.val, step_n.val, force_units.val, TH.val)
    primal = EnzymeRules.needs_primal(config) ? fs_mat.val : nothing
    shadow = (EnzymeRules.needs_shadow(config) && !(fs_mat isa Const)) ? fs_mat.dval : nothing
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       Nothing}(primal, shadow, nothing)
end

function EnzymeRules.reverse(config::RevConfig,
                             func::Const{typeof(Molly.specific_forces_gpu!)},
                             ::Type{RT}, tape, fs_mat::Annotation, vir::Annotation,
                             inter_list::Annotation, coords::Annotation{<:AbstractGPUArray},
                             velocities::Annotation, atoms::Annotation,
                             boundary::Annotation, needs_vir::Const{Val{NV}},
                             step_n::Annotation, force_units::Annotation,
                             TH::Const) where {RT, NV}
    NV && error("gradients through the virial are not implemented on the GPU")
    dfs_mat = whole_shadow(fs_mat)
    il = inter_list.val
    if !isnothing(dfs_mat) && length(il) > 0
        D = length(eltype(coords.val))
        backend = get_backend(coords.val)
        kernel! = specific_force_rev_kernel(il)(backend, Molly.gpu_threads_specific(length(il)))
        kernel!(coords.val, whole_shadow(coords), atoms.val, whole_shadow(atoms),
                il.inters, grad_shadow(inter_list, :inters), velocities.val,
                whole_shadow(velocities), il.data, grad_shadow(inter_list, :data),
                boundary.val, step_n.val, inter_list_indices(il)...,
                Val(force_units.val), Val(D), dfs_mat; ndrange=length(il))
    end
    return ntuple(Returns(nothing), Val(11))
end

# PME mesh stages

@inline zero_cotangent(x::Active) = Enzyme.make_zero(x.val)
@inline zero_cotangent(::Annotation) = nothing

# Grid placement: one thread per atom, each writing only its own column.

@inline function grid_placement_contrib!(grid_indices, grid_fractions, coords, recip_box,
                                         mesh_dims, i)
    Molly.grid_placement_inner!(grid_indices, grid_fractions, coords, recip_box, mesh_dims, i)
    return nothing
end

@kernel inbounds=true function grid_placement_rev_kernel!(grid_indices, grid_fractions,
                    dgrid_fractions, coords, dcoords, recip_box, mesh_dims)
    i = @index(Global, Linear)

    if i <= length(coords)
        Enzyme.autodiff_deferred(
            Reverse, Const(grid_placement_contrib!), Const, Const(grid_indices),
            dup(grid_fractions, dgrid_fractions), dup(coords, dcoords), Const(recip_box),
            Const(mesh_dims), Const(i),
        )
    end
end

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.grid_placement_gpu!)},
                                      ::Type{RT}, grid_indices::Annotation,
                                      grid_fractions::Annotation, coords::Annotation,
                                      recip_box::Annotation, mesh_dims::Annotation) where {RT}
    func.val(grid_indices.val, grid_fractions.val, coords.val, recip_box.val, mesh_dims.val)
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       Nothing}(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config::RevConfig,
                             func::Const{typeof(Molly.grid_placement_gpu!)}, ::Type{RT},
                             tape, grid_indices::Annotation, grid_fractions::Annotation,
                             coords::Annotation, recip_box::Annotation,
                             mesh_dims::Annotation) where {RT}
    dgf, dcoords = whole_shadow(grid_fractions), whole_shadow(coords)
    if !isnothing(dgf) && !isnothing(dcoords)
        backend = get_backend(coords.val)
        kernel! = grid_placement_rev_kernel!(backend, 128)
        kernel!(grid_indices.val, grid_fractions.val, dgf, coords.val, dcoords,
                recip_box.val, mesh_dims.val; ndrange=length(coords.val))
    end
    return (nothing, nothing, nothing, zero_cotangent(recip_box), zero_cotangent(mesh_dims))
end

# B-splines: one thread per atom, each writing only its own column, so no atomics. The
# recursion is not differentiated. The splines the primal writes are B-splines evaluated at
# the grid fraction and the derivative array it writes alongside them is exactly their
# derivative with respect to that grid fraction, so the adjoint of the whole recursion is a
# contraction of the two. The second derivative, which is needed when the force
# interpolation feeds a cotangent back into the derivative array, comes from running the
# same recursion one order lower: the primal builds `dθ[1] = -θ2[1]` and
# `dθ[k+1] = θ2[k] - θ2[k+1]` from the order n-1 splines `θ2`, so the derivative of `dθ`
# follows from the derivative of `θ2`, which that run also writes.

@inline shadow_read(::Nothing, k, i, ::Val{T}) where {T} = zero(T)
@inline shadow_read(a, k, i, ::Val) = @inbounds a[k, i]
@inline shadow_zero!(::Nothing, k, i) = nothing
@inline shadow_zero!(a, k, i) = (@inbounds a[k, i] = zero(eltype(a)); nothing)

@kernel inbounds=true function update_bsplines_rev_kernel!(dbsplines_θ, bsplines_dθ,
                    dbsplines_dθ, bsplines_θ_lo, bsplines_dθ_lo, grid_fractions,
                    dgrid_fractions, order, TV::Val{T}) where T
    i = @index(Global, Linear)

    if i <= size(grid_fractions, 2)
        order_lo = order - 1
        Molly.update_bsplines_inner!(bsplines_θ_lo, bsplines_dθ_lo, grid_fractions,
                                     order_lo, i)
        for j in 1:3
            o, o_lo = (j - 1) * order, (j - 1) * order_lo
            s = zero(T)
            for k in 1:order
                s += shadow_read(dbsplines_θ, o + k, i, TV) * bsplines_dθ[o + k, i]
                d2 = (k >= 2       ? bsplines_dθ_lo[o_lo + k - 1, i] : zero(T)) -
                     (k <= order_lo ? bsplines_dθ_lo[o_lo + k, i]     : zero(T))
                s += shadow_read(dbsplines_dθ, o + k, i, TV) * d2
                # Both arrays are overwritten by the primal, so their cotangents are
                # consumed here rather than accumulated into
                shadow_zero!(dbsplines_θ , o + k, i)
                shadow_zero!(dbsplines_dθ, o + k, i)
            end
            dgrid_fractions[j, i] += s
        end
    end
end

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.update_bsplines_gpu!)},
                                      ::Type{RT}, bsplines_θ::Annotation,
                                      bsplines_dθ::Annotation, grid_fractions::Annotation,
                                      order::Annotation) where {RT}
    func.val(bsplines_θ.val, bsplines_dθ.val, grid_fractions.val, order.val)
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       Nothing}(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config::RevConfig,
                             func::Const{typeof(Molly.update_bsplines_gpu!)}, ::Type{RT},
                             tape, bsplines_θ::Annotation, bsplines_dθ::Annotation,
                             grid_fractions::Annotation, order::Annotation) where {RT}
    dθ, ddθ = whole_shadow(bsplines_θ), whole_shadow(bsplines_dθ)
    dgf = whole_shadow(grid_fractions)
    if !isnothing(dgf) && (!isnothing(dθ) || !isnothing(ddθ))
        n_atoms = size(grid_fractions.val, 2)
        ord = order.val
        T = eltype(bsplines_dθ.val)
        # Scratch for the order n-1 run, in the same atom first layout as the primal arrays
        lo = similar(parent(bsplines_dθ.val), n_atoms, 3 * (ord - 1))
        θ_lo, dθ_lo = transpose(lo), transpose(similar(lo))
        backend = get_backend(parent(grid_fractions.val))
        kernel! = update_bsplines_rev_kernel!(backend, 128)
        kernel!(dθ, bsplines_dθ.val, ddθ, θ_lo, dθ_lo, grid_fractions.val, dgf, ord,
                Val(T); ndrange=n_atoms)
    end
    return (nothing, nothing, nothing, zero_cotangent(order))
end

# Charge spreading: the primal scatters into the grid, so the reverse gathers from the grid
# cotangent. The contribution is the same product of splines as the primal, contracted with
# the grid cotangent, so that the primal scatter is not repeated. The grid is overwritten by
# the zeroing at the start of the primal, so its cotangent is consumed rather than kept.

@inline function spread_charge_contrib(dcharge_grid, grid_indices, bsplines_θ, mesh_dims,
                                       order, atoms, scheduler, i, iz, ::Val{T}) where T
    q = Molly.effective_charge(scheduler, atoms[i], Val(T))
    nx, ny, nz = mesh_dims[1], mesh_dims[2], mesh_dims[3]
    s = zero(T)
    @inbounds begin
        x0index, y0index, z0index = grid_indices[1, i], grid_indices[2, i], grid_indices[3, i]
        zindex = Molly.wrap_grid_index(z0index + iz, nz)
        qz = q * bsplines_θ[2*order+iz+1, i]
        for ix in 0:(order-1)
            xbase = Molly.wrap_grid_index(x0index + ix, nx) * ny * nz
            qzx = qz * bsplines_θ[ix+1, i]
            for iy in 0:(order-1)
                ybase = xbase + Molly.wrap_grid_index(y0index + iy, ny) * nz
                cb = qzx * bsplines_θ[order+iy+1, i]
                s += cb * dcharge_grid[ybase + zindex + 1]
            end
        end
    end
    return s
end

@kernel inbounds=true function spread_charge_rev_kernel!(dcharge_grid, grid_indices,
                    bsplines_θ, dbsplines_θ, mesh_dims, order, atoms, datoms, scheduler,
                    TV::Val{T}) where T
    ti = @index(Global, Linear)

    if ti <= length(atoms)*order
        i, iz1 = fldmod1(ti, order)
        Enzyme.autodiff_deferred(
            Reverse, Const(spread_charge_contrib), Active{T}, Const(dcharge_grid),
            Const(grid_indices), dup(bsplines_θ, dbsplines_θ), Const(mesh_dims),
            Const(order), dup(atoms, datoms), Const(scheduler), Const(i), Const(iz1-1),
            Const(TV),
        )
    end
end

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.spread_charge_gpu!)},
                                      ::Type{RT}, charge_grid::Annotation,
                                      grid_indices::Annotation, bsplines_θ::Annotation,
                                      mesh_dims::Annotation, order::Annotation,
                                      atoms::Annotation, scheduler::Annotation,
                                      TV::Const) where {RT}
    func.val(charge_grid.val, grid_indices.val, bsplines_θ.val, mesh_dims.val, order.val,
             atoms.val, scheduler.val, TV.val)
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       Nothing}(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config::RevConfig,
                             func::Const{typeof(Molly.spread_charge_gpu!)}, ::Type{RT},
                             tape, charge_grid::Annotation, grid_indices::Annotation,
                             bsplines_θ::Annotation, mesh_dims::Annotation,
                             order::Annotation, atoms::Annotation, scheduler::Annotation,
                             TV::Const{Val{T}}) where {RT, T}
    dcg = whole_shadow(charge_grid)
    dθ, datoms = whole_shadow(bsplines_θ), whole_shadow(atoms)
    if !isnothing(dcg) && (!isnothing(dθ) || !isnothing(datoms))
        n = length(atoms.val) * order.val
        backend = get_backend(charge_grid.val)
        kernel! = spread_charge_rev_kernel!(backend, 128)
        kernel!(dcg, grid_indices.val, bsplines_θ.val, dθ, mesh_dims.val, order.val,
                atoms.val, datoms, scheduler.val, Val(T); ndrange=n)
    end
    isnothing(dcg) || fill!(dcg, zero(eltype(dcg)))
    return (nothing, nothing, nothing, zero_cotangent(mesh_dims), zero_cotangent(order),
            nothing, zero_cotangent(scheduler), nothing)
end

# Reciprocal space convolution: one thread per mesh point, scaling that point in place and
# writing that point of the energy buffer. Both are linear in the incoming grid value, so
# the adjoint is applied directly rather than through Enzyme. With `out = eterm * in` the
# energy term of the adjoint is `2 * weight * de * out`, which needs no division by `eterm`
# and so is safe where it underflows.

@kernel inbounds=true function recip_conv_rev_kernel!(recip_grid, drecip_grid, desum_arr,
                    @Const(bsm_x), @Const(bsm_y), @Const(bsm_z), recip_box, mesh_dims,
                    energy_units, f_div_ϵr, factor, boxfactor, TV::Val{T}) where T
    li = @index(Global, Linear)

    if li <= length(recip_grid)
        nzh = size(recip_grid, 1)
        i0 = li - 1
        kz, r = i0 % nzh, i0 ÷ nzh
        ky, kx = r % mesh_dims[2], r ÷ mesh_dims[2]
        # The primal sets the k = 0 point and its energy to zero, so its cotangent is zero
        if iszero(kx) && iszero(ky) && iszero(kz)
            drecip_grid[li] = zero(eltype(drecip_grid))
        else
            weight, _, eterm_nou, _, _, _, _ = Molly.recip_conv_terms(bsm_x, bsm_y, bsm_z,
                        recip_box, mesh_dims, energy_units, f_div_ϵr, factor, boxfactor,
                        kx, ky, kz, TV)
            o1, o2 = reim(recip_grid[li])
            g1, g2 = reim(drecip_grid[li])
            # The energy buffer can be in a higher precision than the grid
            de = T(desum_arr[li])
            drecip_grid[li] = Complex(eterm_nou*g1 + 2*weight*de*o1,
                                      eterm_nou*g2 + 2*weight*de*o2)
        end
    end
end

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.recip_conv_gpu!)},
                                      ::Type{RT}, buffer_virial::Annotation,
                                      buffer::Annotation, recip_grid::Annotation,
                                      bsm_x::Annotation, bsm_y::Annotation,
                                      bsm_z::Annotation, recip_box::Annotation,
                                      mesh_dims::Annotation, energy_units::Annotation,
                                      f_div_ϵr::Annotation, factor::Annotation,
                                      boxfactor::Annotation, needs_vir::Const,
                                      needs_pe::Const, zero_grid::Annotation) where {RT}
    func.val(buffer_virial.val, buffer.val, recip_grid.val, bsm_x.val, bsm_y.val, bsm_z.val,
             recip_box.val, mesh_dims.val, energy_units.val, f_div_ϵr.val, factor.val,
             boxfactor.val, needs_vir.val, needs_pe.val, zero_grid.val)
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       Nothing}(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{typeof(Molly.recip_conv_gpu!)},
                             ::Type{RT}, tape, buffer_virial::Annotation,
                             buffer::Annotation, recip_grid::Annotation, bsm_x::Annotation,
                             bsm_y::Annotation, bsm_z::Annotation, recip_box::Annotation,
                             mesh_dims::Annotation, energy_units::Annotation,
                             f_div_ϵr::Annotation, factor::Annotation,
                             boxfactor::Annotation, needs_vir::Const{Val{NV}},
                             needs_pe::Const, zero_grid::Annotation) where {RT, NV}
    NV && error("gradients through the virial are not implemented on the GPU")
    # Only the tiled spreading of ESP, which has no gradients, has the convolution zero a grid
    isnothing(zero_grid.val) || error("gradients through the tiled spreading are not implemented")
    drg = whole_shadow(recip_grid)
    if !isnothing(drg)
        dbuf = whole_shadow(buffer)
        desum = isnothing(dbuf) ? Molly.zero_array(buffer.val) : dbuf
        T = real(eltype(recip_grid.val))
        backend = get_backend(recip_grid.val)
        kernel! = recip_conv_rev_kernel!(backend, 256)
        kernel!(recip_grid.val, drg, desum, bsm_x.val, bsm_y.val, bsm_z.val, recip_box.val,
                mesh_dims.val, energy_units.val, f_div_ϵr.val, factor.val, boxfactor.val,
                Val(T); ndrange=length(recip_grid.val))
        isnothing(dbuf) || fill!(dbuf, zero(eltype(dbuf)))
    end
    return (nothing, nothing, nothing, nothing, nothing, nothing,
            zero_cotangent(recip_box), zero_cotangent(mesh_dims),
            zero_cotangent(energy_units), zero_cotangent(f_div_ϵr), zero_cotangent(factor),
            zero_cotangent(boxfactor), nothing, nothing, nothing)
end

# Force interpolation: the primal gathers from the grid and scatters into the forces, so the
# reverse contracts the same force components with the force cotangent. Writing it as a
# scalar contribution rather than differentiating the primal keeps the atomic scatter into
# the forces out of the reverse pass, which would otherwise run again and corrupt them.

@inline function interpolate_force_contrib(charge_grid, grid_indices, bsplines_θ,
                            bsplines_dθ, recip_box, mesh_dims, order, unit_scale, atoms,
                            scheduler, dFs_flat, i, iz, ::Val{T}) where T
    nx, ny, nz = mesh_dims
    fx, fy, fz = zero(T), zero(T), zero(T)
    @inbounds begin
        q = Molly.effective_charge(scheduler, atoms[i], Val(T))
        x0index, y0index, z0index = grid_indices[1, i], grid_indices[2, i], grid_indices[3, i]
        zindex = Molly.wrap_grid_index(z0index + iz, nz)
        tz, dtz = bsplines_θ[2*order+iz+1, i], bsplines_dθ[2*order+iz+1, i]
        for ix in 0:(order-1)
            xbase = Molly.wrap_grid_index(x0index + ix, nx) * ny * nz
            tx, dtx = bsplines_θ[ix+1, i], bsplines_dθ[ix+1, i]
            for iy in 0:(order-1)
                ybase = xbase + Molly.wrap_grid_index(y0index + iy, ny) * nz
                ty, dty = bsplines_θ[order+iy+1, i], bsplines_dθ[order+iy+1, i]
                gridvalue = charge_grid[ybase + zindex + 1]
                fx += dtx * ty * tz * gridvalue
                fy += tx * dty * tz * gridvalue
                fz += tx * ty * dtz * gridvalue
            end
        end
        f1 = q * (fx*nx*recip_box[1][1])
        f2 = q * (fx*nx*recip_box[2][1] + fy*ny*recip_box[2][2])
        f3 = q * (fx*nx*recip_box[3][1] + fy*ny*recip_box[3][2] + fz*nz*recip_box[3][3])
        # The primal does `Fs_flat[3(i-1)+d] -= unit_scale * f_d`
        return -unit_scale * (f1*dFs_flat[3*(i-1)+1] + f2*dFs_flat[3*(i-1)+2] +
                              f3*dFs_flat[3*(i-1)+3])
    end
end

@kernel inbounds=true function interpolate_force_rev_kernel!(charge_grid, dcharge_grid,
                    grid_indices, bsplines_θ, dbsplines_θ, bsplines_dθ, dbsplines_dθ,
                    recip_box, mesh_dims, order, unit_scale, atoms, datoms, scheduler,
                    dFs_flat, TV::Val{T}) where T
    ti = @index(Global, Linear)

    if ti <= length(atoms)*order
        i, iz1 = fldmod1(ti, order)
        Enzyme.autodiff_deferred(
            Reverse, Const(interpolate_force_contrib), Active{T},
            dup(charge_grid, dcharge_grid), Const(grid_indices),
            dup(bsplines_θ, dbsplines_θ), dup(bsplines_dθ, dbsplines_dθ), Const(recip_box),
            Const(mesh_dims), Const(order), Const(unit_scale), dup(atoms, datoms),
            Const(scheduler), Const(dFs_flat), Const(i), Const(iz1-1), Const(TV),
        )
    end
end

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.interpolate_force_gpu!)},
                                      ::Type{RT}, Fs::Annotation, charge_grid::Annotation,
                                      grid_indices::Annotation, bsplines_θ::Annotation,
                                      bsplines_dθ::Annotation, recip_box::Annotation,
                                      mesh_dims::Annotation, order::Annotation,
                                      unit_scale::Annotation, atoms::Annotation,
                                      scheduler::Annotation, TV::Const,
                                      atom_order::Annotation, window::Annotation,
                                      coords::Annotation,
                                      recip_box_place::Annotation) where {RT}
    func.val(Fs.val, charge_grid.val, grid_indices.val, bsplines_θ.val, bsplines_dθ.val,
             recip_box.val, mesh_dims.val, order.val, unit_scale.val, atoms.val,
             scheduler.val, TV.val, atom_order.val, window.val, coords.val,
             recip_box_place.val)
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       Nothing}(nothing, nothing, nothing)
end

function EnzymeRules.reverse(config::RevConfig,
                             func::Const{typeof(Molly.interpolate_force_gpu!)},
                             ::Type{RT}, tape, Fs::Annotation, charge_grid::Annotation,
                             grid_indices::Annotation, bsplines_θ::Annotation,
                             bsplines_dθ::Annotation, recip_box::Annotation,
                             mesh_dims::Annotation, order::Annotation,
                             unit_scale::Annotation, atoms::Annotation,
                             scheduler::Annotation, TV::Const{Val{T}},
                             atom_order::Annotation, window::Annotation,
                             coords::Annotation, recip_box_place::Annotation) where {RT, T}
    # The weights are read from the per-atom arrays, as only ESP computes them in the kernel
    if !(window.val isa Molly.StoredWeights) || !isnothing(coords.val)
        error("gradients through the tiled interpolation are not implemented")
    end
    dFs = whole_shadow(Fs)
    if !isnothing(dFs)
        dcg, dθ = whole_shadow(charge_grid), whole_shadow(bsplines_θ)
        ddθ, datoms = whole_shadow(bsplines_dθ), whole_shadow(atoms)
        if !isnothing(dcg) || !isnothing(dθ) || !isnothing(ddθ) || !isnothing(datoms)
            n = length(atoms.val) * order.val
            backend = get_backend(charge_grid.val)
            kernel! = interpolate_force_rev_kernel!(backend, 128)
            kernel!(charge_grid.val, dcg, grid_indices.val, bsplines_θ.val, dθ,
                    bsplines_dθ.val, ddθ, recip_box.val, mesh_dims.val, order.val,
                    unit_scale.val, atoms.val, datoms, scheduler.val,
                    reinterpret(T, dFs), Val(T); ndrange=n)
        end
    end
    return (nothing, nothing, nothing, nothing, nothing, zero_cotangent(recip_box),
            zero_cotangent(mesh_dims), zero_cotangent(order), zero_cotangent(unit_scale),
            nothing, zero_cotangent(scheduler), nothing, nothing, nothing, nothing,
            zero_cotangent(recip_box_place))
end

# Applying force units
# A copy or addition of the force matrix into the force vector, so the adjoint is a copy the
# other way. Each thread owns one atom, so no atomics are needed. `fs` is overwritten by
# the primal only when !accumulate, so its cotangent is consumed only in that case.

@kernel inbounds=true function apply_force_units_rev_kernel!(
    dfs, dfs_mat, ::Val{D}, ::Val{accumulate}
) where {D, accumulate}
    atom_i = @index(Global, Linear)

    if atom_i <= length(dfs)
        df = dfs[atom_i]
        for dim in 1:D
            dfs_mat[dim, atom_i] = ustrip(df[dim])
        end
        if !accumulate
            dfs[atom_i] = zero(eltype(dfs))
        end
    end
end

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.apply_force_units_gpu!)},
                                      ::Type{RT}, fs::Annotation{<:AbstractGPUArray}, fs_mat::Annotation,
                                      force_units::Annotation, D::Const, T::Const,
                                      accumulate::Const) where RT
    func.val(fs.val, fs_mat.val, force_units.val, D.val, T.val, accumulate.val)
    primal = EnzymeRules.needs_primal(config) ? fs.val : nothing
    shadow = (EnzymeRules.needs_shadow(config) && !(fs isa Const)) ? fs.dval : nothing
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       Nothing}(primal, shadow, nothing)
end

function EnzymeRules.reverse(config::RevConfig,
                             func::Const{typeof(Molly.apply_force_units_gpu!)},
                             ::Type{RT}, tape, fs::Annotation{<:AbstractGPUArray}, fs_mat::Annotation,
                             force_units::Annotation, D::Const{Val{DD}},
                             T::Const, accumulate::Const) where {RT, DD}
    dfs, dfs_mat = whole_shadow(fs), whole_shadow(fs_mat)
    if !isnothing(dfs) && !isnothing(dfs_mat)
        backend = get_backend(dfs)
        kernel! = apply_force_units_rev_kernel!(backend, Molly.gpu_threads_copy(length(dfs)))
        kernel!(dfs, dfs_mat, Val(DD), accumulate.val; ndrange=length(dfs))
    end
    return (nothing, nothing, nothing, nothing, nothing, nothing)
end

# Whole-function rules for gpu_potential_energy and gpu_forces!

# The reverse pass evaluates the interactions again, so it needs the coordinates (and
# atoms, and velocities where an interaction uses them) as they were during the forward
# pass. For a single energy or force evaluation they are still there, but inside a
# `simulate!` loop the integrator overwrites the coordinates between the two passes, so
# they are copied into the tape. The shadows are always the live arrays - only the primal
# values are cached. Cost is one coordinate-sized array per call, which is what reverse
# mode over a trajectory needs anyway.
struct GPUAdjointTape{C, A, V}
    coords::C
    atoms::A
    velocities::V
end

@inline function adjoint_tape(sys, active::Bool, uses_velocity::Bool)
    active || return GPUAdjointTape(nothing, nothing, nothing)
    return GPUAdjointTape(copy(sys.coords), copy(sys.atoms),
                          uses_velocity ? copy(sys.velocities) : nothing)
end

# Primal values to differentiate at: the cached copies when there are any
@inline tape_or_live(::Nothing, live) = live
@inline tape_or_live(cached, live) = cached
@inline function primal_arrays(sys, tape::GPUAdjointTape)
    return (tape_or_live(tape.coords, sys.coords), tape_or_live(tape.atoms, sys.atoms),
            tape_or_live(tape.velocities, sys.velocities))
end

# Enzyme wraps the shadow of a tuple in a `Ref` when the tuple mixes active and constant
# elements. PME is one such case: the `EwaldExclusion` list has no injectable parameters, so
# `inject_gradients` passes it through unchanged and it stays shared with the reference
# system while the other lists are rebuilt.
@inline shadow_tuple(dval) = dval
@inline shadow_tuple(dval::Base.RefValue) = dval[]

# Shadow of the `inters` array of each specific interaction list, as a tuple
@inline specific_inter_shadows(::Const, sils) = map(Returns(nothing), sils)
@inline function specific_inter_shadows(x::Annotation, sils)
    dsils = values(shadow_tuple(x.dval))
    return map((il, dil) -> il.inters === dil.inters ? nothing : dil.inters, sils, dsils)
end

# Pairwise contribution. The interaction cotangent is left on the device in
# `sc.dinters_arr`; `read_dinters!` brings it back, and only when it is wanted.
function pairwise_adjoint!(rev_kernel, sys, prim, neighbors, step_n, pairwise_inters, sc,
                           dinters_arr, seed_arg, dcoords, datoms, dvelocities, extra...)
    pcoords, patoms, pvels = prim
    pis = values(pairwise_inters)
    (length(pis) == 0) && return false
    use_nl = map(use_neighbors, pis)
    if all(use_nl)
        nbs_in = neighbors
    elseif !any(use_nl)
        nbs_in = Molly.NoNeighborList(length(sys))
    else
        error("a mix of pairwise interactions with and without neighbor lists is not " *
              "supported by the GPU reverse rules yet")
    end
    length(nbs_in) == 0 && return false

    nbs = grad_nbs(nbs_in)
    backend = get_backend(pcoords)
    vels = (Molly.any_uses_velocity(pis) ? pvels : nothing)
    dvels = isnothing(vels) ? nothing : dvelocities
    kernel! = rev_kernel(backend, Molly.gpu_threads_pairwise(length(nbs)))
    kernel!(pcoords, dcoords, patoms, datoms, sc.inters_arr, dinters_arr, vels, dvels,
            sys.boundary, nbs, step_n, extra..., seed_arg; ndrange=length(nbs))
    return true
end

# The device to host copy synchronises, so it is the only place the reverse pass waits.
# `buffers.grad_scratch` is a `Ref{Any}`, so `sc` is only known at run time; the return is
# annotated because Enzyme checks the *inferred* type of what a reverse rule returns.
@inline function read_dinters!(sc::GradScratch, ran::Bool, inters::I) where I
    ran || return Enzyme.make_zero(inters)::I
    copyto!(sc.dinters_host, sc.dinters_arr)
    return reduce(add_cotangents, sc.dinters_host)::I
end

function specific_adjoint!(rev_kernel_for, sys, prim, step_n, specific_inter_lists,
                           dsil_inters, seed_arg, dcoords, datoms, dvelocities, extra...)
    pcoords, patoms, pvels = prim
    backend = get_backend(pcoords)
    for (i, inter_list) in enumerate(values(specific_inter_lists))
        length(inter_list) == 0 && continue
        kernel! = rev_kernel_for(inter_list)(backend,
                                        Molly.gpu_threads_specific(length(inter_list)))
        kernel!(pcoords, dcoords, patoms, datoms, inter_list.inters, dsil_inters[i],
                pvels, dvelocities, inter_list.data, nothing, sys.boundary,
                step_n, inter_list_indices(inter_list)..., extra..., seed_arg;
                ndrange=length(inter_list))
    end
    return nothing
end

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.gpu_potential_energy)},
                                      ::Type{RT}, sys::Annotation, neighbors::Annotation,
                                      step_n::Annotation, buffers::Annotation,
                                      pairwise_inters::Annotation,
                                      specific_inter_lists::Annotation,
                                      n_threads::Annotation) where RT
    pe = func.val(sys.val, neighbors.val, step_n.val, buffers.val, pairwise_inters.val,
                  specific_inter_lists.val, n_threads.val)
    tape = adjoint_tape(sys.val, !(sys isa Const) || !(pairwise_inters isa Const) ||
                                 !(specific_inter_lists isa Const),
                        Molly.any_uses_velocity(values(pairwise_inters.val)))
    primal = EnzymeRules.needs_primal(config) ? pe : nothing
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       typeof(tape)}(primal, nothing, tape)
end

function EnzymeRules.reverse(config::RevConfig,
                             func::Const{typeof(Molly.gpu_potential_energy)},
                             dret, tape, sys::Annotation, neighbors::Annotation,
                             step_n::Annotation, buffers::Annotation,
                             pairwise_inters::Annotation,
                             specific_inter_lists::Annotation,
                             n_threads::Annotation)
    dpe = ustrip(dret isa Type ? zero(Float64) : dret.val)
    dinters = nothing
    if !iszero(dpe)
        s = sys.val
        prim = primal_arrays(s, tape)
        sc = grad_scratch!(buffers.val, values(pairwise_inters.val), typeof(dpe),
                           array_type(s))
        fill!(sc.seed, dpe)
        dcoords = grad_shadow(sys, :coords)
        datoms = grad_shadow(sys, :atoms)
        dvels = grad_shadow(sys, :velocities)
        # The interaction cotangent is the expensive part of the kernel even with the
        # slots, so skip it entirely when there is nothing to accumulate into
        dia = (pairwise_inters isa Const ? nothing : sc.dinters_arr)
        ran = pairwise_adjoint!(pairwise_pe_rev_kernel!, s, prim, neighbors.val,
                                step_n.val, pairwise_inters.val, sc, dia, sc.seed, dcoords,
                                datoms, dvels, Val(s.energy_units))
        dsil = specific_inter_shadows(specific_inter_lists, values(specific_inter_lists.val))
        specific_adjoint!(specific_pe_rev_kernel, s, prim, step_n.val,
                          specific_inter_lists.val, dsil, sc.seed, dcoords, datoms, dvels,
                          Val(s.energy_units))
        if !(pairwise_inters isa Const)
            dinters = read_dinters!(sc, ran, values(pairwise_inters.val))
        end
    end
    dpis = if pairwise_inters isa Const
        nothing
    else
        value_cotangent!(pairwise_inters,
                         isnothing(dinters) ? Enzyme.make_zero(pairwise_inters.val) : dinters)
    end
    return (nothing, nothing, nothing, nothing, dpis, nothing, nothing)
end

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.gpu_forces!)},
                                      ::Type{RT}, fs::Annotation, sys::Annotation,
                                      neighbors::Annotation, step_n::Annotation,
                                      buffers::Annotation, needs_vir::Const,
                                      pairwise_inters::Annotation,
                                      specific_inter_lists::Annotation,
                                      n_threads::Annotation, accumulate::Const) where RT
    func.val(fs.val, sys.val, neighbors.val, step_n.val, buffers.val, needs_vir.val,
             pairwise_inters.val, specific_inter_lists.val, n_threads.val, accumulate.val)
    tape = adjoint_tape(sys.val, !(fs isa Const),
                        Molly.any_uses_velocity(values(pairwise_inters.val)))
    primal = EnzymeRules.needs_primal(config) ? (fs.val, buffers.val) : nothing
    shadow = (EnzymeRules.needs_shadow(config) && !(fs isa Const)) ?
             (fs.dval, buffers.val) : nothing
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       typeof(tape)}(primal, shadow, tape)
end

function EnzymeRules.reverse(config::RevConfig,
                             func::Const{typeof(Molly.gpu_forces!)},
                             ::Type{RT}, tape, fs::Annotation, sys::Annotation,
                             neighbors::Annotation, step_n::Annotation,
                             buffers::Annotation, needs_vir::Const{Val{NV}},
                             pairwise_inters::Annotation,
                             specific_inter_lists::Annotation,
                             n_threads::Annotation, accumulate::Const) where {RT, NV}
    NV && error("gradients through the virial are not implemented on the GPU")
    dfs = whole_shadow(fs)
    dinters = nothing
    if !isnothing(dfs)
        s = sys.val
        D = length(eltype(s.coords))
        backend = get_backend(s.coords)
        # d(fs) is the seed; move it into the fs_mat layout the kernels contract against.
        # The kernel writes rather than accumulates, so fs_mat needs no zeroing first.
        dfs_mat = buffers.val.fs_mat
        kernel_u! = apply_force_units_rev_kernel!(backend, Molly.gpu_threads_copy(length(dfs)))
        kernel_u!(dfs, dfs_mat, Val(D), accumulate.val; ndrange=length(dfs))

        prim = primal_arrays(s, tape)
        sc = grad_scratch!(buffers.val, values(pairwise_inters.val), eltype(dfs_mat),
                           array_type(s))
        dcoords = grad_shadow(sys, :coords)
        datoms = grad_shadow(sys, :atoms)
        dvels = grad_shadow(sys, :velocities)
        dia = (pairwise_inters isa Const ? nothing : sc.dinters_arr) # As above
        ran = pairwise_adjoint!(pairwise_force_rev_kernel!, s, prim, neighbors.val,
                                step_n.val, pairwise_inters.val, sc, dia, dfs_mat, dcoords,
                                datoms, dvels, Val(s.force_units), Val(D))
        dsil = specific_inter_shadows(specific_inter_lists, values(specific_inter_lists.val))
        specific_adjoint!(specific_force_rev_kernel, s, prim, step_n.val,
                          specific_inter_lists.val, dsil, dfs_mat, dcoords, datoms, dvels,
                          Val(s.force_units), Val(D))
        if !(pairwise_inters isa Const)
            dinters = read_dinters!(sc, ran, values(pairwise_inters.val))
        end
    end
    dpis = if pairwise_inters isa Const
        nothing
    else
        value_cotangent!(pairwise_inters,
                         isnothing(dinters) ? Enzyme.make_zero(pairwise_inters.val) : dinters)
    end
    return (nothing, nothing, nothing, nothing, nothing, nothing,
            dpis, nothing, nothing, nothing)
end

# The sparse matrix-vector product y = H * x of charge equilibration on the CPU, see
#   `Molly.sparse_mat_mul!`. H is symmetric, so the cotangent of x is H times the cotangent
#   of y, which is the primal kernel again. y is overwritten, so its cotangent is consumed.
@kernel function sparse_mat_mul_csr_rev_nonzero!(dH_nonzero, @Const(rowptr), @Const(colidx),
                                                 @Const(x), @Const(dy))
    ti = @index(Global, Linear)
    @inbounds begin
        dy_ti = dy[ti]
        @simd for idx in rowptr[ti]:(rowptr[ti + 1] - 1)
            dH_nonzero[idx] += dy_ti * x[colidx[idx]]
        end
    end
end

const CPUKernel = KernelAbstractions.Kernel{<:KernelAbstractions.CPU}

# A copy of an argument for the reverse pass, needed only if Enzyme reports that it may be
#   overwritten between the passes
function tape_copy(arg, overwritten::Bool, needed::Bool)
    return (overwritten && needed) ? copy(arg.val) : nothing
end
tape_value(copied, arg) = isnothing(copied) ? arg.val : copied

function EnzymeRules.augmented_primal(config::RevConfig,
                                      func::Const{typeof(Molly.sparse_mat_mul!)},
                                      ::Type{RT}, smm_kernel!::Const{<:CPUKernel},
                                      ndrange::Const, workgroupsize::Const, y::Annotation,
                                      H_diag::Annotation, H_nonzero::Annotation,
                                      rowptr::Annotation, colidx::Annotation,
                                      x::Annotation) where RT
    EnzymeRules.width(config) == 1 ||
        error("batched differentiation of the charge equilibration matrix product is " *
              "not supported")
    func.val(smm_kernel!.val, ndrange.val, workgroupsize.val, y.val, H_diag.val,
             H_nonzero.val, rowptr.val, colidx.val, x.val)
    # The derivative with respect to x needs H, those with respect to H need x
    active = !isnothing(whole_shadow(y))
    need_H = active && !isnothing(whole_shadow(x))
    need_x = active && !(isnothing(whole_shadow(H_diag)) &&
                         isnothing(whole_shadow(H_nonzero)))
    ow = EnzymeRules.overwritten(config)   # the first entry is for the function
    tape = (
        tape_copy(H_diag   , ow[6] , need_H),
        tape_copy(H_nonzero, ow[7] , need_H),
        tape_copy(rowptr   , ow[8] , need_H || need_x),
        tape_copy(colidx   , ow[9] , need_H || need_x),
        tape_copy(x        , ow[10], need_x),
    )
    return EnzymeRules.AugmentedReturn{EnzymeRules.primal_type(config, RT),
                                       EnzymeRules.shadow_type(config, RT),
                                       typeof(tape)}(nothing, nothing, tape)
end

function EnzymeRules.reverse(config::RevConfig, func::Const{typeof(Molly.sparse_mat_mul!)},
                             ::Type{RT}, tape, smm_kernel!::Const{<:CPUKernel},
                             ndrange::Const, workgroupsize::Const, y::Annotation,
                             H_diag::Annotation, H_nonzero::Annotation,
                             rowptr::Annotation, colidx::Annotation,
                             x::Annotation) where RT
    dy = whole_shadow(y)
    if !isnothing(dy)
        H_diag_t, H_nonzero_t, rowptr_t, colidx_t, x_t = tape
        rowptr_v, colidx_v = tape_value(rowptr_t, rowptr), tape_value(colidx_t, colidx)
        dx = whole_shadow(x)
        if !isnothing(dx)
            H_dy = similar(dy)
            func.val(smm_kernel!.val, ndrange.val, workgroupsize.val, H_dy,
                     tape_value(H_diag_t, H_diag), tape_value(H_nonzero_t, H_nonzero),
                     rowptr_v, colidx_v, dy)
            dx .+= H_dy
        end
        x_v = tape_value(x_t, x)
        dH_diag = whole_shadow(H_diag)
        if !isnothing(dH_diag)
            dH_diag .+= dy .* x_v
        end
        dH_nonzero = whole_shadow(H_nonzero)
        if !isnothing(dH_nonzero)
            kernel! = sparse_mat_mul_csr_rev_nonzero!(get_backend(dH_nonzero))
            kernel!(dH_nonzero, rowptr_v, colidx_v, x_v, dy; ndrange=length(dy),
                    workgroupsize=workgroupsize.val)
        end
        dy .= zero(eltype(dy))
    end
    return (nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing)
end

end
