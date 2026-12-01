# Convenience struct that stores the interaction lists that change
# across thermodynamic states (e.g., along a reaction coordinate or replica states).
struct LambdaHamiltonian{PI, SI, GI}
    pairwise_inters::PI
    specific_inter_lists::SI
    general_inters::GI
end

# AlchemicalPartition(thermo_states::AbstractArray{ThermoState}; <keyword arguments>)
#
# Isolates shared topological and interactive components (the `master_sys`) from
# components that are unique to specific thermodynamic states (the `λ_systems`
# and `λ_hamiltonians`). This guarantees that unperturbed components (e.g.,
# bulk solvent) are evaluated exactly once when checking cross-energies or
# evaluating multiple states.
mutable struct AlchemicalPartition{S, L, LS, A, H, T}
    master_sys::S
    # First lambda system, kept as a convenience alias for older callers/tests.
    λ_sys::L
    λ_systems::LS
    λ_atoms::A
    λ_hamiltonians::H

    # The neighbor masks every λ system shares, kept so that a λ system can be rebuilt on
    # another device without a second copy of them; `master_sys.neighbor_finder` is the template
    λ_eligible::Any
    special_mask::Any
    reuse_neighbors::Bool

    # State cache for master energy to prevent redundant calculations
    # across multiple single-state queries
    cached_coords::Any
    cached_boundary::Any
    cached_master_pe::T
end

function AlchemicalPartition(partition::AlchemicalPartition;
                             master_sys=partition.master_sys,
                             λ_systems=partition.λ_systems,
                             λ_atoms=partition.λ_atoms,
                             λ_hamiltonians=partition.λ_hamiltonians,
                             λ_eligible=partition.λ_eligible,
                             special_mask=partition.special_mask,
                             reuse_neighbors=partition.reuse_neighbors,
                             cached_master_pe=partition.cached_master_pe)
    return AlchemicalPartition(
        master_sys,
        first_λ_system(λ_systems),
        λ_systems,
        λ_atoms,
        λ_hamiltonians,
        λ_eligible,
        special_mask,
        reuse_neighbors,
        nothing,
        nothing,
        cached_master_pe,
    )
end

# `nothing` marks a state whose λ system is not resident here, so a partition can hold a subset
first_λ_system(λ_systems) = isnothing(findfirst(!isnothing, λ_systems)) ? nothing :
                            λ_systems[findfirst(!isnothing, λ_systems)]

function alchemical_atom_changed(atom, ref_atom)
    return atom.λ < 1.0 ||
           atom.λ != ref_atom.λ ||
           atom.alch_role != ref_atom.alch_role ||
           charge(atom) != charge(ref_atom)
end

function effective_charges(inter::AbstractEwald, atoms)
    T = typeof(inter.error_tol)
    atoms_cpu = from_device(atoms)
    return [effective_charge(inter.scheduler, atom, Val(T)) for atom in atoms_cpu]
end

function effective_charges_vary(inter::AbstractEwald, λ_atoms)
    ref_charges = effective_charges(inter, first(λ_atoms))
    return any(atoms -> effective_charges(inter, atoms) != ref_charges, λ_atoms[2:end])
end

keep_master_general_inter(inter, λ_atoms) = !(inter isa AbstractEwald && effective_charges_vary(inter, λ_atoms))

function exclusion_charges_vary(inter_list::InteractionList2Atoms, λ_atoms)
    inter_list.data isa Union{EwaldExclusionData, CoulombReactionFieldExclusionData} || return false

    inds = unique!(vcat(Int.(from_device(inter_list.is)), Int.(from_device(inter_list.js))))
    isempty(inds) && return false

    T = float(typeof(ustrip(inter_list.data.dist_cutoff)))
    scheduler = inter_list.data.scheduler
    ref_atoms = from_device(first(λ_atoms))
    ref_charges = [effective_charge(scheduler, ref_atoms[i], Val(T)) for i in inds]

    for atoms in λ_atoms[2:end]
        atoms_cpu = from_device(atoms)
        charges = [effective_charge(scheduler, atoms_cpu[i], Val(T)) for i in inds]
        charges != ref_charges && return true
    end
    return false
end

keep_master_specific_inter(inter_list, λ_atoms) = true
keep_master_specific_inter(inter_list::InteractionList2Atoms, λ_atoms) =
    !exclusion_charges_vary(inter_list, λ_atoms)

function AlchemicalPartition(thermo_states::AbstractArray{<:ThermoState};
                             reuse_neighbors::Bool=true,
                             build_λ_systems::Bool=true)
    n_λ = length(thermo_states)
    ref_sys = thermo_states[1].system
    TH = float_type_high(ref_sys)

    # 1. Identify Global Solute Indices (Perturbed Atoms)
    solute_indices = Set{Int}()
    λ_atoms = []

    # Bring the reference atoms off the device outside of the loop
    ref_atoms_cpu = from_device(ref_sys.atoms)

    for tstate in thermo_states
        atoms = tstate.system.atoms
        push!(λ_atoms, atoms)

        atoms_cpu = from_device(atoms)
        for (atom_i, atom) in pairs(atoms_cpu)
            # Flag if the atom possesses alchemical scaling properties,
            # or if its properties explicitly diverge from the reference.
            if alchemical_atom_changed(atom, ref_atoms_cpu[atom_i])
                push!(solute_indices, atom_i)
            end
        end
    end

    # 2. Partition Neighbor Lists
    # Held as sparse pair lists, not dense masks: a dense device mask costs n_atoms^2 bytes.
    # Every pair that touches a solute atom moves from the master system to the λ systems, and
    # both the pairs the master drops and the pairs the λ systems keep are O(n_solute * n_atoms).
    ref_nfinder = ref_sys.neighbor_finder
    n_atoms = length(ref_sys)
    AT = array_type(ref_sys)

    base_excluded, base_special = neighbor_finder_pairs(ref_nfinder, n_atoms)
    solute_touching = normalize_pairs([(i, j) for i in solute_indices for j in 1:n_atoms if j != i];
                                      n_atoms=n_atoms)
    excluded_set = Set(base_excluded)

    # The master keeps the pairs of unperturbed atoms it had, minus everything touching a solute
    master_eligible = SparsePairMatrix(n_atoms, vcat(base_excluded, solute_touching);
                                       listed=false, array_type=AT)
    # The λ systems see only the solute pairs that were eligible to begin with. That is almost
    # nothing out of n_atoms^2, so here the listed pairs are the eligible ones, not the excluded
    # ones, which `apply_sparse_eligible!` and the pair kernels read from `listed`
    λ_eligible = SparsePairMatrix(n_atoms, [p for p in solute_touching if !(p in excluded_set)];
                                  listed=true, array_type=AT)
    special_mask = SparsePairMatrix(n_atoms, base_special; listed=true, array_type=AT)

    # 3. Extract and Partition Interaction Lists
    list_1a = [Vector{InteractionList1Atoms}() for _ in 1:n_λ]
    list_2a = [Vector{InteractionList2Atoms}() for _ in 1:n_λ]
    list_3a = [Vector{InteractionList3Atoms}() for _ in 1:n_λ]
    list_4a = [Union{InteractionList4Atoms, InteractionList5Atoms}[] for _ in 1:n_λ]

    @inbounds for (i, tstate) in enumerate(thermo_states)
        sils = tstate.system.specific_inter_lists
        for inter in sils
            if inter isa InteractionList1Atoms
                push!(list_1a[i], inter)
            elseif inter isa InteractionList2Atoms
                push!(list_2a[i], inter)
            elseif inter isa InteractionList3Atoms
                push!(list_3a[i], inter)
            elseif inter isa Union{InteractionList4Atoms, InteractionList5Atoms}
                push!(list_4a[i], inter)
            end
        end
    end

    all_gils = [collect(tstate.system.general_inters) for tstate in thermo_states]
    all_pils = [collect(tstate.system.pairwise_inters) for tstate in thermo_states]

    # Calculate interactions that are identical across ALL states
    master_sils_1a = intersect(list_1a...)
    master_sils_2a = intersect(list_2a...)
    master_sils_3a = intersect(list_3a...)
    master_sils_4a = intersect(list_4a...)
    master_gils    = intersect(all_gils...)
    master_pils    = intersect(all_pils...)

    # The shared pairwise interactions are split between the master system and the λ systems by
    #   the eligible matrices, which need a neighbor finder; without one every system sees every
    #   pair, and the shared pairwise energy would be counted twice
    if isnothing(ref_nfinder) && !isempty(master_pils)
        throw(ArgumentError("the thermodynamic states share pairwise interactions but have no " *
                "neighbor finder, which is needed to split the pairs between the energy shared " *
                "by all states and the energy of each state; without one the shared pairwise " *
                "energy would be counted twice, so give the systems a neighbor finder"))
    end

    filter!(inter -> keep_master_specific_inter(inter, λ_atoms), master_sils_2a)
    filter!(inter -> keep_master_general_inter(inter, λ_atoms), master_gils)

    λ_specific = Vector{Tuple}(undef, n_λ)
    λ_general  = Vector{Tuple}(undef, n_λ)
    λ_pairwise = Vector{Tuple}(undef, n_λ)

    # Distill state-specific interactions by subtracting the master subset
    for i in 1:n_λ
        u_1 = setdiff(list_1a[i], master_sils_1a)
        u_2 = setdiff(list_2a[i], master_sils_2a)
        u_3 = setdiff(list_3a[i], master_sils_3a)
        u_4 = setdiff(list_4a[i], master_sils_4a)
        λ_specific[i] = (u_1..., u_2..., u_3..., u_4...)

        u_g = setdiff(all_gils[i], master_gils)
        λ_general[i] = (u_g...,)
        λ_pairwise[i] = (all_pils[i]...,)
    end

    # 4. Construct Partitioned Systems
    # `reuse_neighbors` buys a shared pair list for the λ systems, which share one sparse eligible
    # mask; the master has a nearly dense mask and nothing to share, so it keeps the device finder
    master_nf = build_neighbor_finder(ref_nfinder, master_eligible, special_mask;
                                      reuse_neighbors=false, boundary=ref_sys.boundary)

    # Deep-copy interactions: the partition systems must own isolated copies of any
    # mutable per-evaluation state (e.g. PME grids/plans, ML/GBSA buffers). Types with
    # non-copyable internals must implement Base.deepcopy (cf. PME).
    master_sys = System(deepcopy(ref_sys);
        pairwise_inters      = deepcopy((master_pils...,)),
        general_inters       = deepcopy((master_gils...,)),
        specific_inter_lists = deepcopy((master_sils_1a...,
                                         master_sils_2a...,
                                         master_sils_3a...,
                                         master_sils_4a...)),
        neighbor_finder      = master_nf,
        loggers              = (),
    )

    hamiltonians = [LambdaHamiltonian(λ_p, λ_s, λ_g)
                    for (λ_p, λ_s, λ_g) in zip(λ_pairwise, λ_specific, λ_general)]

    # The interaction split above always covers every state; materialising the systems is what
    # costs the device memory, so a host that evaluates no energy (the distributed path) skips it
    λ_systems = Vector{Any}(nothing, n_λ)
    for i in (build_λ_systems ? (1:n_λ) : ())
        ham = hamiltonians[i]
        λ_nf = build_neighbor_finder(ref_nfinder, λ_eligible, special_mask;
                                     reuse_neighbors=reuse_neighbors,
                                     boundary=ref_sys.boundary)
        λ_systems[i] = System(deepcopy(ref_sys);
            atoms                = λ_atoms[i],
            pairwise_inters      = deepcopy(ham.pairwise_inters),
            general_inters       = deepcopy(ham.general_inters),
            specific_inter_lists = deepcopy(ham.specific_inter_lists),
            neighbor_finder      = λ_nf,
            loggers              = (),
        )
    end

    # Initialize cache values with safe defaults
    initial_pe = zero(TH) * master_sys.energy_units

    return AlchemicalPartition(
        master_sys,
        first_λ_system(λ_systems),
        λ_systems,
        λ_atoms,
        hamiltonians,
        λ_eligible,
        special_mask,
        reuse_neighbors,
        nothing,
        nothing,
        initial_pe
    )
end

# The eligible and special matrices are dense, since the partitions exclude dense patterns of
#   pairs such as all solvent-solvent pairs, so the warning neighbor finders give for large
#   dense matrices is turned off as it suggests giving the pairs sparsely
# The lists are built from scratch for every energy evaluation, so the neighbor finders do not
#   track displacements
function build_neighbor_finder(ref_nfinder, eligible, special; reuse_neighbors::Bool = true, boundary = nothing)
    if ref_nfinder isa DistanceNeighborFinder
        return DistanceNeighborFinder(
            eligible = eligible,
            dist_cutoff = ref_nfinder.dist_cutoff,
            special = special,
            auto_update = false,
            n_steps = 1,
            strictness = :nowarn,
        )
    elseif ref_nfinder isa CellListMapNeighborFinder
        return CellListMapNeighborFinder(
            eligible = eligible,
            dist_cutoff = ref_nfinder.dist_cutoff,
            special = special,
            auto_update = false,
            n_steps = 1,
            boundary = boundary,
            strictness = :nowarn,
        )
    elseif ref_nfinder isa GPUNeighborFinder
        if !reuse_neighbors
            return GPUNeighborFinder(
                eligible = eligible,
                dist_cutoff = ref_nfinder.dist_cutoff,
                special = special,
                auto_update = false,
                n_steps = 1,
                curve = ref_nfinder.curve,
                initialized = ref_nfinder.initialized,
                strictness = :nowarn,
            )
        else
            return DistanceNeighborFinder(
                eligible = eligible,
                dist_cutoff = ref_nfinder.dist_cutoff,
                special   = special,
                auto_update = false,
                n_steps = 1,
                strictness = :nowarn,
            )
        end
    elseif ref_nfinder isa GPUCellListNeighborFinder
        return GPUCellListNeighborFinder(
            eligible = eligible,
            dist_cutoff = ref_nfinder.dist_cutoff,
            special = special,
            auto_update = false,
            n_steps = 1,
            max_neighbors = ref_nfinder.max_neighbors,
            output = :molly_pairs,
            ragged = ref_nfinder.ragged,
            strictness = :nowarn,
        )
    elseif ref_nfinder isa TreeNeighborFinder
        return TreeNeighborFinder(
            eligible = eligible,
            dist_cutoff = ref_nfinder.dist_cutoff,
            special = special,
            auto_update = false,
            n_steps = 1,
            strictness = :nowarn,
        )
    elseif isnothing(ref_nfinder)
        return nothing
    else
        throw(ArgumentError("Unknown NeighborFinder type $(typeof(ref_nfinder))"))
    end
end

function update_master_energy!(partition::AlchemicalPartition, coords, boundary;
                               force_recompute::Bool=false,
                               n_threads::Integer=Threads.nthreads())
    if force_recompute || isnothing(partition.cached_coords) ||
            partition.cached_boundary != boundary || partition.cached_coords != coords
        partition.master_sys.coords = coords
        partition.master_sys.boundary = boundary
        partition.cached_master_pe = potential_energy(partition.master_sys;
                                                      n_threads=n_threads)
        # Forced multi-state calls already know they need a fresh master energy. Only the
        # single-state cached path keeps a coordinate snapshot for repeated same-frame queries.
        partition.cached_coords = force_recompute ? nothing : copy(coords)
        partition.cached_boundary = boundary
    end
    return partition.cached_master_pe
end

# A missing λ system means this process does not hold that state, which is the normal case on the
# host of a distributed run: a method rather than a branch, so the resident path pays nothing
evaluate_λ_energy!(::Nothing, coords, boundary; n_threads::Integer=Threads.nthreads()) =
    throw(ArgumentError("the λ system for this state is not built in this process, so its " *
            "energy cannot be evaluated here; a distributed TSS run evaluates λ energies on its " *
            "workers, so pass replica_parallel=:distributed (:auto only picks it for GPU-backed " *
            "replicas), or build the λ systems here with build_λ_systems=true"))

function evaluate_λ_energy!(λ_sys, coords, boundary;
                            n_threads::Integer=Threads.nthreads())
    λ_sys.coords = coords
    λ_sys.boundary = boundary
    nbrs = find_neighbors(λ_sys; n_threads=n_threads)
    return potential_energy(λ_sys, nbrs, 0; n_threads=n_threads)
end

# evaluate_energy!(partition::AlchemicalPartition, coords, boundary, state_index::Int;
#                  force_recompute::Bool=false)
#
# Calculates the total potential energy for a specific thermodynamic state.
# Caches the `master_sys` energy. If `coords` and `boundary` are equal to the cached
# values, the `master_sys` energy is not recomputed unless `force_recompute` is true.
function evaluate_energy!(partition::AlchemicalPartition, coords, boundary, state_index::Int;
                          force_recompute::Bool=false,
                          n_threads::Integer=Threads.nthreads())
    1 <= state_index <= length(partition.λ_systems) ||
        throw(ArgumentError("state_index ($state_index) out of range " *
                            "1:$(length(partition.λ_systems))"))

    update_master_energy!(partition, coords, boundary;
                          force_recompute=force_recompute, n_threads=n_threads)
    pe_specific = evaluate_λ_energy!(partition.λ_systems[state_index], coords, boundary;
                                     n_threads=n_threads)
    return partition.cached_master_pe + pe_specific
end

# evaluate_energy_all!(partition::AlchemicalPartition, coords, boundary)
#
# Efficiently evaluates the potential energy of the current coordinates mapped
# across all thermodynamic states simultaneously, evaluating the unperturbed
# `master_sys` only once.
function evaluate_energy_all!(partition::AlchemicalPartition, coords, boundary;
                              n_threads::Integer=Threads.nthreads())
    update_master_energy!(partition, coords, boundary;
                          force_recompute=true, n_threads=n_threads)
    energies = Vector{typeof(partition.cached_master_pe)}(undef, length(partition.λ_systems))

    for state_index in eachindex(partition.λ_systems)
        pe_specific = evaluate_λ_energy!(partition.λ_systems[state_index], coords, boundary;
                                         n_threads=n_threads)
        energies[state_index] = partition.cached_master_pe + pe_specific
    end

    return energies
end

function logsumexp(x::AbstractVector{T}) where T
    isempty(x) && return -T(Inf)
    x_max = maximum(x)
    # If all weights are -Inf (e.g. huge energy overlap issues), return -Inf
    !isfinite(x_max) && return x_max

    s = zero(T)
    for val in x
        s += exp(val - x_max)
    end
    return x_max + log(s)
end
