export
    DistanceConstraint,
    AngleConstraint,
    check_position_constraints,
    check_velocity_constraints,
    check_constraints

@public apply_position_constraints!,
    apply_velocity_constraints!

# Split `n_items` constraints or clusters over at most `n_threads` chunks on CPU
# The ranges are contiguous rather than strided, since the per-constraint data is read in order
@inline function n_constraint_chunks(n_items::Integer, n_threads::Integer)
    return (n_threads > 1 && n_items > 1) ? Int(n_threads) : 1
end

@inline function constraint_chunk_range(n_items::Integer, chunk_i::Integer, n_chunks::Integer)
    return (((chunk_i - 1) * n_items) ÷ n_chunks + 1):((chunk_i * n_items) ÷ n_chunks)
end

"""
    DistanceConstraint(i, j, dist)

Constraint between two atoms that maintains a fixed distance between the atoms.

Given to a constraint algorithm such as [`SHAKE_RATTLE`](@ref) or [`LINCS`](@ref).
"""
struct DistanceConstraint{D, I}
    i::I
    j::I
    dist::D
end

"""
    AngleConstraint(i, j, k, angle_ijk, dist_ij, dist_jk)

Constraint between three atoms that maintains a fixed angle and two bond lengths.

Given to a constraint algorithm such as [`SHAKE_RATTLE`](@ref) or [`LINCS`](@ref).
Atoms `i` and `k` should be connected to central atom `j` with fixed bond distances
given by `dist_ij` and `dist_jk`, forming the angle `angle_ijk` in radians.
Internally, an `AngleConstraint` is converted into 3 distance constraints.
None of the atoms in this constraint should be constrained with atoms not part
of this constraint.

For example, a water molecule can be defined as
`AngleConstraint(1, 2, 3, deg2rad(104.5), 0.9572u"Å", 0.9572u"Å")`
where atom 2 is oxygen and atoms 1/3 are hydrogen.

Linear molecules like CO2 cannot be constrained.
"""
struct AngleConstraint{D, I}
    i::I
    j::I # Central atom, consistent with HarmonicAngle
    k::I
    dist_ij::D
    dist_jk::D
    dist_ik::D

    function AngleConstraint(i, j, k, angle_ijk, dist_ij, dist_jk)
        cos_θ = cos(angle_ijk)
        if cos_θ == -1
            throw(ArgumentError("disallowed linear angle constraint found between atoms $i/$j/$k"))
        end
        dist_ik = sqrt(dist_ij^2 + dist_jk^2 - 2*dist_ij*dist_jk*cos_θ)
        return new{typeof(dist_ij), typeof(i)}(i, j, k, dist_ij, dist_jk, dist_ik)
    end
end

abstract type AbstractConstraintApplication end

struct PositionConstraintApplication <: AbstractConstraintApplication end

struct VelocityConstraintApplication <: AbstractConstraintApplication end

@kwdef struct ConstraintApplicationContext{K <: AbstractConstraintApplication, B, A, DT, S, CB, VB}
    kind::K
    needs_virial::Bool = false
    step_n::Int = 0
    atoms::A = nothing
    dt::DT = nothing
    virial_scale::S = 1
    buffers::B = nothing
    coords_buffer::CB = nothing
    velocities_buffer::VB = nothing
end

function copyto_constraint_scratch!(scratch, values)
    if isnothing(scratch)
        return copy(values)
    elseif scratch isa Base.RefValue
        # The scratch buffer is stored untyped, so it is asserted to the type of the
        #   values here, otherwise the copy below is a runtime dispatch every step
        if !(scratch[] isa typeof(values))
            scratch[] = similar(values)
        end
        buffer = scratch[]::typeof(values)
        buffer .= values
        return buffer
    else
        scratch .= values
        return scratch
    end
end

# These types will enable coalesced memory access via StructArray{AbstractConstraintKernelData}
abstract type AbstractConstraintKernelData{D, N, M} end

@inline constraint_virial_lambda(::Nothing, i::Integer, j::Integer) = 1
@inline constraint_virial_lambda(::Nothing, i::Integer, j::Integer, k::Integer) = 1
@inline constraint_virial_lambda(::Nothing, i::Integer, j::Integer, k::Integer, l::Integer) = 1

@inline function constraint_virial_lambda(atoms, i::Integer, j::Integer)
    return λ_mixing(MinimumMixing(), (atoms[i], atoms[j]))
end

@inline function constraint_virial_lambda(atoms, i::Integer, j::Integer, k::Integer)
    λ = λ_mixing(MinimumMixing(), (atoms[i], atoms[j]))
    λ = min(λ, λ_mixing(MinimumMixing(), (atoms[i], atoms[k])))
    λ = min(λ, λ_mixing(MinimumMixing(), (atoms[j], atoms[k])))
    return λ
end

@inline function constraint_virial_lambda(atoms, i::Integer, j::Integer, k::Integer, l::Integer)
    λ = λ_mixing(MinimumMixing(), (atoms[i], atoms[j]))
    λ = min(λ, λ_mixing(MinimumMixing(), (atoms[i], atoms[k])))
    λ = min(λ, λ_mixing(MinimumMixing(), (atoms[i], atoms[l])))
    λ = min(λ, λ_mixing(MinimumMixing(), (atoms[j], atoms[k])))
    λ = min(λ, λ_mixing(MinimumMixing(), (atoms[j], atoms[l])))
    λ = min(λ, λ_mixing(MinimumMixing(), (atoms[k], atoms[l])))
    return λ
end

to_distance_constraints(ac::AngleConstraint) = (
    DistanceConstraint(ac.i, ac.j, ac.dist_ij), # i-j bond
    DistanceConstraint(ac.j, ac.k, ac.dist_jk), # j-k bond
    DistanceConstraint(ac.i, ac.k, ac.dist_ik), # i-j-k angle
)

# This finds the unique atom indices given the lists (is and js)
# of atoms that participate in a constraint clusters.
# The first atom in the result is the atom at the center of the cluster
function order_atoms(is, js)
    counts = Dict{Int, Int}()
    for atom in is
        counts[atom] = get(counts, atom, 0) + 1
    end
    for atom in js
        counts[atom] = get(counts, atom, 0) + 1
    end

    central_atoms = [atom for (atom, cnt) in counts if cnt > 1]
    unique_atoms = collect(keys(counts))

    if length(central_atoms) == 1
        central = only(central_atoms)
        unique_atoms = [central; filter(x -> x != central, unique_atoms)]
        return unique_atoms
    elseif length(central_atoms) == 0 # Will trigger if just 1 bond in constraint (e.g. C-C)
        return unique_atoms
    else
        throw(ArgumentError("cannot find central atom, constraint chains of 4 atoms " *
                            "(e.g. C-C-C-C) are not permitted"))
    end
end

# This makes sure the first atom in each distance constraint
# is the central atom of the cluster. It also calls `order_atoms`
# which ensures that the first atom in the cluster is the central atom
function make_cluster_data(raw_is, raw_js, raw_ds)
    raw_unique_idxs = unique([raw_is; raw_js])
    N_unique_atoms = length(raw_unique_idxs)
    N_constraints = length(raw_is)

    is_single_bond = (N_constraints == 1)
    is_angle_cluster = (N_constraints == 3 && N_unique_atoms == 3)

    if is_single_bond || is_angle_cluster # No central atom, order agnostic
        return constraint_kernel_data(Int32.(raw_unique_idxs)..., raw_ds...)
    else # Order matters, need to place central atom first
        unique_idxs = order_atoms(raw_is, raw_js)
        central = unique_idxs[1]
        others  = unique_idxs[2:end]
        M = length(others)
        dists = Vector{eltype(raw_ds)}(undef, M)

        # Figure out which distance goes with new pairings
        for (a, o) in enumerate(others)
            for (idx, (i0, j0)) in enumerate(zip(raw_is, raw_js))
                if (i0 == central && j0 == o) || (j0 == central && i0 == o)
                    dists[a] = raw_ds[idx]
                    break
                end
            end
        end
        return constraint_kernel_data(Int32.(unique_idxs)..., dists...)
    end
end

# Kernel to support when neighbor finder is on GPU
@kernel function disable_pairs!(eligible, @Const(idx_i), @Const(idx_j))
    tid = @index(Global, Linear)
    if tid <= length(idx_i)
        i = idx_i[tid]
        j = idx_j[tid]
        @inbounds eligible[i, j] = false
        @inbounds eligible[j, i] = false
    end
end

function constrained_pairs(constraint_clusters)
    pairs = Tuple{Int32, Int32}[]
    for interaction_list in cluster_interactions.(from_device(constraint_clusters))
        for (i, j, _) in interaction_list
            i32 = Int32(i)
            j32 = Int32(j)
            if j32 < i32
                i32, j32 = j32, i32
            end
            if i32 != j32
                push!(pairs, (i32, j32))
            end
        end
    end
    return pairs
end

function disable_constrained_interactions!(neighbor_finder, constraint_clusters)
    # GPUNeighborFinder caches data derived from its exception lists, so they are updated
    #   through the neighbor finder
    if neighbor_finder isa GPUNeighborFinder
        append_excluded_pairs!(neighbor_finder, constrained_pairs(constraint_clusters))
        return neighbor_finder
    end
    # A list built before the exclusions change can not be reused
    invalidate_tracked_neighbors!(neighbor_finder)
    if !hasproperty(neighbor_finder, :eligible) || isnothing(neighbor_finder.eligible)
        throw(ArgumentError("constraints can not be set up with a $(typeof(neighbor_finder)) " *
                            "that has no eligible matrix, since constrained pairs have to " *
                            "be excluded from the non-bonded interactions"))
    end
    if neighbor_finder.eligible isa SparsePairMatrix
        exclude_pairs!(neighbor_finder.eligible, constrained_pairs(constraint_clusters))
        return neighbor_finder
    end
    atom_interactions = cluster_interactions.(from_device(constraint_clusters))
    if isa(neighbor_finder.eligible, AbstractGPUArray)
        i_idx, j_idx = Int[], Int[]

        for interaction_list in atom_interactions
            for (i, j, _) in interaction_list
                push!(i_idx, i)
                push!(j_idx, j)
            end
        end

        nf_backend = get_backend(neighbor_finder.eligible)
        is_backend = get_backend(i_idx)

        i_idx = to_backend(i_idx, is_backend, nf_backend)
        j_idx = to_backend(j_idx, is_backend, nf_backend)

        kernel = disable_pairs!(nf_backend, 1024)
        kernel(neighbor_finder.eligible, i_idx, j_idx, ndrange=length(i_idx))
        return neighbor_finder
    else # KernelAbstractions does not like the BitMatrix used by eligible on CPU
        for interaction_list in atom_interactions
            for (i, j, _) in interaction_list
                neighbor_finder.eligible[i, j] = false
                neighbor_finder.eligible[j, i] = false
            end
        end
        return neighbor_finder
    end
end

# The constraint algorithms set up from files, as a tuple since some setups give more than one
function build_constraint_algorithms(T, dist_constraints, angle_constraints, atoms_data,
                                     units, strictness, masses, ca)
    return (build_constraint_algorithm(T, dist_constraints, angle_constraints, atoms_data,
                                       units, strictness, masses, ca),)
end

# Extended for GPU elsewhere
move_constraints_to_device(constraint_algo, ::Type) = constraint_algo

# Check for interactions between angle and non-angle clusters,
# builds only non-angle clusters
function build_central_atom_clusters(num_atoms::Integer,
                                     dist_constraints::AbstractVector{<:DistanceConstraint{D}},
                                     strictness) where D
    # Store constraints as directed edges, direction is arbitrary but necessary
    constraint_graph = SimpleDiGraph(num_atoms)
    idx_dist_pairs = spzeros(D, num_atoms, num_atoms)

    for constraint in dist_constraints
        i, j = constraint.i, constraint.j
        edge_added = add_edge!(constraint_graph, i, j)
        if edge_added
            idx_dist_pairs[i, j] = constraint.dist
            idx_dist_pairs[j, i] = constraint.dist
        else
            report_issue(
                "Duplicate constraint in the system between atoms $i and $j, it will be ignored",
                strictness,
            )
        end
    end

    # Get groups of constraints that are connected to eachother
    cc = connected_components(constraint_graph)
    clusters12 = Cluster12Data{D}[]
    clusters23 = Cluster23Data{D}[]
    clusters34 = Cluster34Data{D}[]

    # Loop through connected regions and convert to clusters
    for (_, atom_idxs) in enumerate(cc)
        # Loop over atoms in connected region to build cluster
        if length(atom_idxs) > 1 # connected_components gives unconnected vertices as well
            is, js = Int[], Int[]
            dists = []
            for ai in atom_idxs
                neigh_idxs = neighbors(constraint_graph, ai)
                for neigh_idx in neigh_idxs
                    push!(is, ai)
                    push!(js, neigh_idx)
                    push!(dists, idx_dist_pairs[ai, neigh_idx])
                end
            end

            cluster_data = make_cluster_data(is, js, [dists...])
            N_constraint = n_constraints(cluster_data)
            N_unique = n_atoms_cluster(cluster_data)

            if N_constraint == 1 && N_unique == 2 # Single bond constraint between two atoms
                push!(clusters12, cluster_data)
            elseif N_constraint == 2 && N_unique == 3 # Central atom with 2 bonds constrained
                push!(clusters23, cluster_data)
            elseif N_constraint == 3 && N_unique == 4 # Central atom 3 bonds constrained
                push!(clusters34, cluster_data)
            elseif N_constraint == 3 && N_unique == 3 # angle constraint
                # Skip angle constraints, we will build them later if needed
                continue
            else
                throw(ArgumentError("constraint clusters with more than 3 constraints or too few " *
                                    "unique atoms are not unsupported, found $N_constraint " *
                                    "constraints and $N_unique unique atoms"))
            end
        end
    end

    return StructArray(clusters12), StructArray(clusters23), StructArray(clusters34)
end

function build_clusters(n_atoms::Integer, dist_constraints, angle_constraints, strictness)
    if isnothing(dist_constraints)
        dist_constraints_cp = []
    else
        dist_constraints_cp = copy(dist_constraints)
    end

    # Convert angle constraints to distance constraints
    # This is purely to check if they are connected to other
    # clusters in the DAG
    if !isnothing(angle_constraints)
        for ac in angle_constraints
            push!(dist_constraints_cp, to_distance_constraints(ac)...)
        end
    end

    # Check for interactions between clusters and build non-angle clusters
    clusters12, clusters23, clusters34 = build_central_atom_clusters(n_atoms,
                                                    [dist_constraints_cp...], strictness)

    # Now that we know angle_constraints do not interact with
    # any of the distance constraints we can build their clusters
    if !isnothing(angle_constraints) && length(angle_constraints) > 0
        clusters_angle = StructArray(AngleClusterData(ac) for ac in angle_constraints)
    else
        clusters_angle = NoClusterData[]
    end
    return clusters12, clusters23, clusters34, clusters_angle
end

#=
    n_dof_lost(D::Integer, constraint_clusters)

Calculate the number of degrees of freedom lost from the system due to the constraints.

Each independent holonomic distance constraint removes exactly one degree of freedom,
independent of the dimensionality D, so the number of degrees of freedom lost by a cluster
is the number of distance constraints it applies. This does not assume the cluster is a rigid
body: for example a 3-atom cluster with two bond constraints (such as a flexible-angle water)
removes two degrees of freedom, not three.
=#
function n_dof_lost(D::Integer, constraint_clusters::AbstractVector)
    # Each cluster removes one degree of freedom per distance constraint it applies
    dof_lost = 0
    for cluster in constraint_clusters
        dof_lost += n_constraints(cluster)
    end
    return dof_lost
end

function n_dof_lost(D::Integer,
                    constraint_clusters::AbstractVector{C}) where {C <: AbstractConstraintKernelData}
    return length(constraint_clusters) * n_constraints(C)
end

# This assumes that the center of mass motion is being removed
# For infinite boundary systems the rotation around the center of mass is not currently
#   removed, so this also applies
function calculate_n_dof(D::Integer, n_atoms::Integer, boundary)
    return D * (n_atoms - 1)
end

"""
    apply_position_constraints!(sys, coord_storage; context=nothing,
                                n_threads=Threads.nthreads(), strictness=:warn)
    apply_position_constraints!(sys, coord_storage, vel_storage, dt; context=nothing,
                                n_threads=Threads.nthreads(), strictness=:warn)

Apply the coordinate constraints to the system.

If `vel_storage` and `dt` are provided then velocity constraints are applied as well.
"""
function apply_position_constraints!(sys, coord_storage; context=nothing,
                                     n_threads::Integer=Threads.nthreads(),
                                     strictness=default_strictness())
    for ca in sys.constraints
        apply_position_constraints!(sys, ca, coord_storage; context, n_threads=n_threads,
                                    strictness=strictness)
    end
    return sys
end

function apply_position_constraints!(sys, coord_storage, vel_storage, dt;
                                     context=nothing, n_threads::Integer=Threads.nthreads(),
                                     strictness=default_strictness())
    if length(sys.constraints) > 0
        # Broadcast so that no array is allocated for the negated coordinates
        vel_storage .= .-sys.coords ./ dt
        for ca in sys.constraints
            apply_position_constraints!(sys, ca, coord_storage; context, n_threads=n_threads,
                                        strictness=strictness)
        end
        sys.velocities .+= vel_storage .+ sys.coords ./ dt
    end
    return sys
end

#=
As `apply_position_constraints!` with a velocity storage, then wrapping the coordinates
into the box, for when `vel_storage` already holds minus the unconstrained coordinates
divided by `dt`, as the fused Langevin step on the GPU stores them. The velocity update
and the wrapping are one kernel on the GPU.
=#
function apply_position_constraints_wrap!(sys, coord_storage, vel_storage, dt;
                                          context=nothing,
                                          n_threads::Integer=Threads.nthreads(),
                                          strictness=default_strictness())
    for ca in sys.constraints
        apply_position_constraints!(sys, ca, coord_storage; context, n_threads=n_threads,
                                    strictness=strictness)
    end
    constraint_velocities_wrap!(sys.velocities, sys.coords, vel_storage, dt, sys.boundary)
    return sys
end

function constraint_velocities_wrap!(velocities, coords, vel_storage, dt, boundary)
    velocities .+= vel_storage .+ coords ./ dt
    coords .= wrap_coords.(coords, (boundary,))
    return velocities
end

function constraint_velocities_wrap!(velocities::AbstractGPUArray, coords, vel_storage, dt,
                                     boundary)
    backend = get_backend(velocities)
    kernel! = constraint_velocities_wrap_kernel!(backend, 256)
    launch_kernel!(kernel!, velocities, coords, vel_storage, dt, boundary;
                   ndrange=length(velocities))
    return velocities
end

# The same operations as the broadcasts of the generic method, in one pass
@kernel inbounds=true function constraint_velocities_wrap_kernel!(velocities, coords,
                                                @Const(vel_storage), dt, boundary)
    i = @index(Global, Linear)
    if i <= length(velocities)
        x = coords[i]
        velocities[i] = velocities[i] + (vel_storage[i] + x / dt)
        coords[i] = wrap_coords(x, boundary)
    end
end

"""
    apply_velocity_constraints!(sys; context=nothing, n_threads=Threads.nthreads(),
                                strictness=:warn)

Apply the velocity constraints to the system.
"""
function apply_velocity_constraints!(sys; context=nothing, n_threads::Integer=Threads.nthreads(),
                                     strictness=default_strictness())
    for ca in sys.constraints
        apply_velocity_constraints!(sys, ca; context=context, n_threads=n_threads,
                                    strictness=strictness)
    end
    return sys
end

@kernel inbounds=true function max_dist_error(@Const(clusters),
                                              @Const(coords),
                                              boundary,
                                              maximums::AbstractVector{T}) where T
    cluster_idx = @index(Global, Linear)
    if cluster_idx <= length(clusters)
        cluster_max = typemin(T)
        for (i, j, dist) in cluster_interactions(clusters[cluster_idx])
            dr = vector(coords[i], coords[j], boundary)
            err = ustrip(abs(norm(dr) - dist))
            cluster_max = max(err, cluster_max)
        end
        maximums[cluster_idx] = cluster_max
    end
end

@kernel inbounds=true function max_vel_error(@Const(clusters),
                                             @Const(coords),
                                             @Const(velocities),
                                             boundary,
                                             maximums::AbstractVector{T}) where T
    cluster_idx = @index(Global, Linear)
    if cluster_idx <= length(clusters)
        cluster_max = typemin(T)
        for (i, j, _) in cluster_interactions(clusters[cluster_idx])
            dr = vector(coords[i], coords[j], boundary)
            v_diff = velocities[j] .- velocities[i]
            err = ustrip(abs(dot(dr, v_diff)))
            cluster_max = max(err, cluster_max)
        end
        maximums[cluster_idx] = cluster_max
    end
end

"""
    check_position_constraints(sys)
    check_position_constraints(sys, constraints)

Check whether the coordinates of a system satisfy the position constraints.
"""
check_position_constraints(sys) = all(ca -> check_position_constraints(sys, ca), sys.constraints)

"""
    check_velocity_constraints(sys)
    check_velocity_constraints(sys, constraints)

Check whether the velocities of a system satisfy the velocity constraints.
"""
check_velocity_constraints(sys) = all(ca -> check_velocity_constraints(sys, ca), sys.constraints)

"""
    check_constraints(sys)
    check_constraints(sys, constraints)

Check whether the coordinates and velocities of a system satisfy the
coordinate and velocity constraints.
"""
check_constraints(sys) = all(ca -> check_constraints(sys, ca), sys.constraints)

function check_constraints(sys, ca)
    return check_position_constraints(sys, ca) && check_velocity_constraints(sys, ca)
end

# No-op when backends are same
to_backend(arr, old::T, new::T) where {T <: Backend} = arr

# Allocates and copies when backends are different
function to_backend(arr, old::A, new::B) where {A <: Backend, B <: Backend}
    out = allocate(new, eltype(arr), size(arr))
    copy!(out, arr)
    return out
end

n_constraints(::AbstractConstraintKernelData{<:Any, N}) where {N} = N
n_constraints(::Type{<:AbstractConstraintKernelData{<:Any, N}}) where {N} = N
n_atoms_cluster(::AbstractConstraintKernelData{<:Any, <:Any, M}) where {M} = M
n_atoms_cluster(::Type{<:AbstractConstraintKernelData{<:Any, <:Any, M}}) where {M} = M

struct NoClusterData <: AbstractConstraintKernelData{Nothing, 0, 0} end

# This is effectivelly just a distance constraint
struct Cluster12Data{D} <: AbstractConstraintKernelData{D, 1, 2}
    k1::Int32
    k2::Int32
    dist12::D
end

function constraint_kernel_data(k1::Int32, k2::Int32, dist12::D) where D
    return Cluster12Data{D}(k1, k2, dist12)
end

cluster_interactions(kd::Cluster12Data) = ((kd.k1, kd.k2, kd.dist12),)

struct Cluster23Data{D} <: AbstractConstraintKernelData{D, 2, 3}
    k1::Int32
    k2::Int32
    k3::Int32
    dist12::D
    dist13::D
end

function constraint_kernel_data(k1::Int32, k2::Int32, k3::Int32, dist12::D, dist13::D) where D
    return Cluster23Data{D}(k1, k2, k3, dist12, dist13)
end

cluster_interactions(kd::Cluster23Data) = (
    (kd.k1, kd.k2, kd.dist12),
    (kd.k1, kd.k3, kd.dist13),
)
idx_keys(::Type{<:Cluster23Data}) = (:k1, :k2, :k3)
dist_keys(::Type{<:Cluster23Data}) = (:dist12, :dist13)

struct Cluster34Data{D} <: AbstractConstraintKernelData{D, 3, 4}
    k1::Int32
    k2::Int32
    k3::Int32
    k4::Int32
    dist12::D
    dist13::D
    dist14::D
end

function constraint_kernel_data(k1::Int32, k2::Int32, k3::Int32, k4::Int32, dist12::D,
                              dist13::D, dist14::D) where D
    return Cluster34Data{D}(k1, k2, k3, k4, dist12, dist13, dist14)
end

cluster_interactions(kd::Cluster34Data) = (
    (kd.k1, kd.k2, kd.dist12),
    (kd.k1, kd.k3, kd.dist13),
    (kd.k1, kd.k4, kd.dist14),
)
idx_keys(::Type{<:Cluster34Data}) = (:k1, :k2, :k3, :k4)
dist_keys(::Type{<:Cluster34Data}) = (:dist12, :dist13, :dist14)

struct AngleClusterData{D} <: AbstractConstraintKernelData{D, 3, 3}
    k1::Int32 # Central atom, different to AngleConstraint
    k2::Int32
    k3::Int32
    dist12::D
    dist13::D
    dist23::D
end

function AngleClusterData(ac::AngleConstraint)
    # Note switch of central atom from j (consistent with HarmonicAngle)
    # to i (consistent with other constraint clusters)
    return AngleClusterData(Int32(ac.j), Int32(ac.i), Int32(ac.k),
                            ac.dist_ij, ac.dist_jk, ac.dist_ik)
end

function constraint_kernel_data(k1::Int32, k2::Int32, k3::Int32, dist12::D,
                                dist13::D, dist23::D) where D
    return AngleClusterData{D}(k1, k2, k3, dist12, dist13, dist23)
end

cluster_interactions(kd::AngleClusterData) = (
    (kd.k1, kd.k2, kd.dist12),
    (kd.k1, kd.k3, kd.dist13),
    (kd.k2, kd.k3, kd.dist23),
)
idx_keys(::Type{<:AngleClusterData}) = (:k1, :k2, :k3)
dist_keys(::Type{<:AngleClusterData}) = (:dist12, :dist13, :dist23)

unique_ind_list(l) = sort(collect(Set(l)))

constrained_atom_inds(sys::System) = constrained_atom_inds(sys.constraints)

function constrained_atom_inds(constraints::Union{Tuple, NamedTuple})
    inds_constrained = Int[]
    for ca in constraints
        append!(inds_constrained, constrained_atom_inds(ca))
    end
    return unique_ind_list(inds_constrained)
end

sort_pair(i, j, d) = (min(i, j), max(i, j), d)

unique_pair_list(l) = sort(
    collect(Set(l));
    lt=((p1, p2) -> p1[1] < p2[1] || (p1[1] == p2[1] && p1[2] < p2[2])),
)

constrained_atom_pairs(sys::System) = constrained_atom_pairs(sys.constraints)

function constrained_atom_pairs(constraints::Union{Tuple, NamedTuple})
    if iszero(length(constraints))
        return []
    else
        pairs_constrained = constrained_atom_pairs(first(constraints))
        for ca in constraints[2:end]
            append!(pairs_constrained, constrained_atom_pairs(ca))
        end
        return unique_pair_list(pairs_constrained)
    end
end

function constraints_to_bonds(sys::System{<:Any, AT, T}, k_in) where {AT, T}
    cons_pairs = constrained_atom_pairs(sys)
    if length(cons_pairs) > 0
        bond_is, bond_js = Int32[], Int32[]
        D = typeof(first(cons_pairs)[3])
        k = T(k_in)
        bond_inters = HarmonicBond{typeof(k), D}[]
        for (i, j, d) in cons_pairs
            push!(bond_is, i)
            push!(bond_js, j)
            push!(bond_inters, HarmonicBond(k, d))
        end
        return InteractionList2Atoms(to_device(bond_is, AT), to_device(bond_js, AT),
                                     to_device(bond_inters, AT))
    else
        return InteractionList2Atoms(Any)
    end
end

# Conversion to another float type, units or device, see `System(sys; ...)`
# AngleConstraint stores the third distance rather than the angle, so the angle is found
#   from the converted distances
function convert_component(c::SystemConversion, ac::AngleConstraint)
    d_ij, d_jk, d_ik = convert_component.((c,), (ac.dist_ij, ac.dist_jk, ac.dist_ik))
    angle_ijk = acos(clamp((d_ij^2 + d_jk^2 - d_ik^2) / (2 * d_ij * d_jk), -1, 1))
    return AngleConstraint(ac.i, ac.j, ac.k, angle_ijk, d_ij, d_jk)
end

constraint_virial_integrator_factor(sim) = 1

#=
Whether the methods of a constraint algorithm only launch device work on the GPU when no
virial is found, so that they can be replayed as a GPU graph, see `replay!`. Host work they
do on every step instead goes in `check_constraint_errors!`, which is called after a
replayed graph. Graphs are not used with constraints for which this is `false`.
=#
graph_capturable(ca) = false

# The host part of applying the constraints, for when the kernels were replayed as a graph
function check_constraint_errors!(sys::System, strictness)
    for ca in sys.constraints
        check_constraint_errors!(ca, strictness)
    end
    return sys
end

check_constraint_errors!(ca, strictness) = nothing

function position_constraint_virial_scale(sys, buffers, dt)
    e_unit = unit(eltype(buffers.constraint_virial))
    if e_unit == NoUnits
        return inv(dt^2)
    else
        m_unit = unit(eltype(masses(sys)))
        x_unit = unit(eltype(eltype(sys.coords)))
        raw_unit = m_unit * x_unit^2
        return uconvert(e_unit, raw_unit * inv(dt^2))
    end
end

position_constraint_virial_scale(sys::System{D, AT, T}, buffers, dt, sim) where {D, AT, T} =
    T(constraint_virial_integrator_factor(sim)) * position_constraint_virial_scale(sys, buffers, dt)

function velocity_constraint_virial_scale(sys, buffers, dt)
    e_unit = unit(eltype(buffers.constraint_virial))
    if e_unit == NoUnits
        return inv(dt)
    else
        m_unit = unit(eltype(masses(sys)))
        x_unit = unit(eltype(eltype(sys.coords)))
        v_unit = unit(eltype(eltype(sys.velocities)))
        raw_unit = m_unit * x_unit * v_unit
        return uconvert(e_unit, raw_unit * inv(dt))
    end
end

velocity_constraint_virial_scale(sys::System{D, AT, T}, buffers, dt, sim) where {D, AT, T} =
    T(constraint_virial_integrator_factor(sim)) * velocity_constraint_virial_scale(sys, buffers, dt)

function position_constraint_context(buffers, sys, step_n::Integer, dt, needs_virial::Bool,
                                     sim=nothing)
    return ConstraintApplicationContext(
        kind=PositionConstraintApplication(),
        needs_virial=needs_virial,
        step_n=Int(step_n),
        atoms=sys.atoms,
        dt=dt,
        virial_scale=position_constraint_virial_scale(sys, buffers, dt, sim),
        buffers=buffers,
        coords_buffer=buffers.constraint_coords_buffer,
    )
end

function velocity_constraint_context(buffers, sys, step_n::Integer, dt, needs_virial::Bool,
                                     sim=nothing)
    return ConstraintApplicationContext(
        kind=VelocityConstraintApplication(),
        needs_virial=needs_virial,
        step_n=Int(step_n),
        atoms=sys.atoms,
        dt=dt,
        virial_scale=velocity_constraint_virial_scale(sys, buffers, dt, sim),
        buffers=buffers,
        velocities_buffer=buffers.constraint_velocities_buffer,
    )
end

function prepare_constraint_virial!(buffers, sys, step_n::Integer, needs_virial::Bool)
    if needs_virial && length(sys.constraints) > 0
        clear_constraint_virial!(buffers, sys, step_n)
    end
    return buffers
end

function merge_constraint_virial_if_needed!(buffers, sys, step_n::Integer,
                                            needs_virial::Bool)
    if needs_virial && length(sys.constraints) > 0
        merge_constraint_virial!(buffers, sys, step_n)
    end
    return buffers
end

function default_constraint_preview_dt(sys::System{<:Any, <:Any, T}) where T
    return (sys.energy_units == NoUnits ? T(0.0005) : T(0.0005)u"ps")
end

# Evaluate the constraint contribution to the virial when there is no running dynamics
# step to accumulate it from (the initial state of a simulation and the public virial and
# pressure functions). Both the position (SHAKE) and velocity (RATTLE) contributions are
# captured using the same constraint solves a full dynamics step applies, so the result is
# consistent with the per-step virial the integrators accumulate and independent of the
# (arbitrary) preview time step. The velocities are first projected onto the constraint
# manifold so the velocity contribution is well-defined even if the input velocities do not
# satisfy the constraints. The system is advanced through a trial step and restored, leaving
# only the accumulated constraint virial merged into buffers.virial. The generic constraint
# interface means this works for any constraint algorithm.
function merge_initial_constraint_virial!(buffers, sys, step_n::Integer, needs_virial::Bool,
                                          accels; n_threads::Integer=Threads.nthreads(),
                                          dt=default_constraint_preview_dt(sys),
                                          strictness=default_strictness())
    if needs_virial && length(sys.constraints) > 0
        coords = copyto_constraint_scratch!(buffers.constraint_preview_coords_buffer, sys.coords)
        velocities = copyto_constraint_scratch!(buffers.constraint_preview_velocities_buffer,
                                                sys.velocities)

        # Project onto the constraint manifold so the RATTLE contribution reflects only the
        # force-induced velocity component rather than any pre-existing constraint violation
        apply_velocity_constraints!(sys; n_threads=n_threads, strictness=strictness)

        clear_constraint_virial!(buffers, sys, step_n)
        sys.velocities .+= accels .* dt
        vel_context = velocity_constraint_context(buffers, sys, step_n, dt, true)
        apply_velocity_constraints!(sys; context=vel_context, n_threads=n_threads,
                                    strictness=strictness)

        sys.coords .+= sys.velocities .* dt
        pos_context = position_constraint_context(buffers, sys, step_n, dt, true)
        apply_position_constraints!(sys, coords; context=pos_context, n_threads=n_threads,
                                    strictness=strictness)
        merge_constraint_virial!(buffers, sys, step_n)

        sys.coords .= coords
        sys.velocities .= velocities
    end
    return buffers
end

# Evaluate the constraint contribution to the virial at the current configuration using
# the same position (SHAKE) and velocity (RATTLE) constraint solves that a full dynamics
# step applies, so the barostat sees a constraint virial consistent with the integrator.
# The system is advanced through a trial step and restored, leaving only the accumulated
# constraint virial merged into buffers.virial. Unlike merge_initial_constraint_virial!,
# this captures both the position and velocity constraint contributions.
function merge_step_constraint_virial!(buffers, sys, step_n::Integer, needs_virial::Bool,
                                       accels, sim, dt, coord_save, vel_save,
                                       cons_coord_storage, cons_vel_storage;
                                       n_threads::Integer=Threads.nthreads(),
                                       strictness=default_strictness())
    if needs_virial && length(sys.constraints) > 0
        coord_save .= sys.coords
        vel_save .= sys.velocities

        sys.velocities .+= accels .* dt
        prepare_constraint_virial!(buffers, sys, step_n, true)
        vel_context = velocity_constraint_context(buffers, sys, step_n, dt, true, sim)
        apply_velocity_constraints!(sys; context=vel_context, n_threads=n_threads,
                                    strictness=strictness)

        cons_coord_storage .= sys.coords
        sys.coords .+= sys.velocities .* dt
        pos_context = position_constraint_context(buffers, sys, step_n, dt, true, sim)
        apply_position_constraints!(sys, cons_coord_storage, cons_vel_storage, dt;
                                    context=pos_context, n_threads=n_threads, strictness=strictness)
        merge_constraint_virial!(buffers, sys, step_n)

        sys.coords .= coord_save
        sys.velocities .= vel_save
    end
    return buffers
end
