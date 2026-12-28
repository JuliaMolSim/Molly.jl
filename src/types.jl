# Types

export
    PairwiseInteraction,
    InteractionList1Atoms,
    InteractionList2Atoms,
    InteractionList3Atoms,
    InteractionList4Atoms,
    InteractionList5Atoms,
    Atom,
    charge,
    lambda,
    mass,
    AtomData,
    MolecularTopology,
    NeighborList,
    GPUCellListNeighborList,
    System,
    ThermoState,
    ReplicaSystem,
    array_type,
    is_on_gpu,
    float_type,
    float_type_high,
    masses,
    charges,
    MollyCalculator,
    ASECalculator,
    EnsembleSystem,
    read_frame!

@public pairwise_uses_velocity,
    evaluate_before_pairwise,
    concurrent_with_pairwise,
    from_device,
    to_device,
    data_dir,
    force_field_dir

# Base type for Molly interaction types
abstract type AbstractInteraction end

# Base type for n-body interactions, `N` is the body order
# Only NBodyInteraction{2} is currently supported
abstract type NBodyInteraction{N} <: AbstractInteraction end

# Base type for all specific interaction lists, `N` is the number of atoms in the interaction
abstract type SpecificInteractionList{N} <: AbstractInteraction end

"""
Base type for pairwise interactions.

An alias for `NBodyInteraction{2}`.
Custom pairwise interactions should subtype this.
"""
const PairwiseInteraction = NBodyInteraction{2}

"""
    evaluate_before_pairwise(inter)

Whether a general interaction is evaluated before pairwise and specific interactions
when calculating the potential energy and forces.

This is `false` by default, meaning that general interactions are calculated afterwards.
Custom general interactions should implement this function to return `true` if
they change the state such that it affects subsequent interactions (e.g. atomic charges).

On the GPU those calculated afterwards can instead be calculated at the same time as the
pairwise and specific interactions, see [`Molly.concurrent_with_pairwise`](@ref).
"""
evaluate_before_pairwise(inter) = false

"""
    concurrent_with_pairwise(inter)

Whether a general interaction that is not evaluated before the pairwise interactions, see
[`Molly.evaluate_before_pairwise`](@ref), can be calculated at the same time as the pairwise
and specific interactions on the GPU.

This is `false` by default, meaning that the interaction is calculated after the forces of
the pairwise and specific interactions have been added.
Custom general interactions can implement this function to return `true` if they only add
their forces, rather than reading the forces of other interactions or changing the state.
They are then calculated on a separate stream while the pairwise force kernel runs, unless
a general interaction before them in the list returns `false`.
"""
concurrent_with_pairwise(inter) = false

"""
    from_device(arr)

Copy an array to the CPU, or return it if it is already on the CPU.
"""
from_device(x::Array) = x # Avoid unnecessary Array calls on CPU
from_device(x::BitArray) = x
from_device(x) = Array(x)
from_device(x::StructArray) = replace_storage(Array, x)
from_device(t::Tuple) = map(from_device, t)

"""
    to_device(arr, arr_type)

Copy an array to the GPU, e.g. `to_device(arr, CuArray)`, or return it
if it is already on the GPU.
"""
to_device(x::Nothing, ::Type{AT}) where AT = nothing
to_device(x::AT, ::Type{AT}) where {AT <: AbstractArray} = x
to_device(x, ::Type{AT}) where AT = AT(x)
to_device(t::Tuple, ::Type{AT}) where {AT <: AbstractArray} = map(x -> to_device(x, AT), t)

"""
    pairwise_uses_velocity(inter)

Whether a pairwise interaction uses velocities in its force or potential energy calculation.

`false` by default.
Custom pairwise interaction should implement this function if they use velocities.
"""
pairwise_uses_velocity(inter) = false

@inline any_uses_velocity(::Union{Tuple{}, @NamedTuple{}}) = false
@inline function any_uses_velocity(inters)
    return pairwise_uses_velocity(first(inters)) || any_uses_velocity(Base.tail(inters))
end

maybe_velocity(velocities, i, ::Val{true}) = velocities[i]
maybe_velocity(velocities, i, ::Val{false}) = nothing

# Call f(inters_without_neighbor_list, inters_with_neighbor_list)
# `use_neighbors` reads a field so `filter(use_neighbors, inters)` returns a small isbits
#   union, which Enzyme cannot always type analyse. Branching keeps the tuple types static
#   in the all-or-none cases, which is what a System is set up to have
@inline function with_pairwise_partition(f::F, inters) where F
    if !any(use_neighbors, inters)
        return f(inters, ())
    elseif all(use_neighbors, inters)
        return f((), inters)
    else
        return f(filter(!use_neighbors, inters), filter(use_neighbors, inters))
    end
end

"""
    InteractionList1Atoms(is, inters)
    InteractionList1Atoms(is, inters, types, data=nothing)
    InteractionList1Atoms(inter_type)

A list of specific interactions that involve one atom such as position restraints.

Note that the virial contribution from these interactions is treated as zero, since only
one coordinate is available and the virial in periodic space requires displacements.
"""
struct InteractionList1Atoms{I, T, D} <: SpecificInteractionList{1}
    is::I
    inters::T
    types::Vector{String}
    data::D

    function InteractionList1Atoms(is, inters, types, data=nothing)
        if !(length(is) == length(inters) == length(types))
            throw(ArgumentError("all arguments to InteractionList1Atoms should be the same length"))
        end
        return new{typeof(is), typeof(inters), typeof(data)}(is, inters, types, data)
    end
end

"""
    InteractionList2Atoms(is, js, inters)
    InteractionList2Atoms(is, js, inters, types, data=nothing)
    InteractionList2Atoms(inter_type)

A list of specific interactions that involve two atoms such as bond potentials.
"""
struct InteractionList2Atoms{I, T, D} <: SpecificInteractionList{2}
    is::I
    js::I
    inters::T
    types::Vector{String}
    data::D

    function InteractionList2Atoms(is, js, inters, types, data=nothing)
        if !(length(is) == length(js) == length(inters) == length(types))
            throw(ArgumentError("all arguments to InteractionList2Atoms should be the same length"))
        end
        return new{typeof(is), typeof(inters), typeof(data)}(is, js, inters, types, data)
    end
end

"""
    InteractionList3Atoms(is, js, ks, inters)
    InteractionList3Atoms(is, js, ks, inters, types, data=nothing)
    InteractionList3Atoms(inter_type)

A list of specific interactions that involve three atoms such as bond angle potentials.
"""
struct InteractionList3Atoms{I, T, D} <: SpecificInteractionList{3}
    is::I
    js::I
    ks::I
    inters::T
    types::Vector{String}
    data::D

    function InteractionList3Atoms(is, js, ks, inters, types, data=nothing)
        if !(length(is) == length(js) == length(ks) == length(inters) == length(types))
            throw(ArgumentError("all arguments to InteractionList3Atoms should be the same length"))
        end
        return new{typeof(is), typeof(inters), typeof(data)}(is, js, ks, inters, types, data)
    end
end

"""
    InteractionList4Atoms(is, js, ks, ls, inters)
    InteractionList4Atoms(is, js, ks, ls, inters, types, data=nothing)
    InteractionList4Atoms(inter_type)

A list of specific interactions that involve four atoms such as torsion potentials.
"""
struct InteractionList4Atoms{I, T, D} <: SpecificInteractionList{4}
    is::I
    js::I
    ks::I
    ls::I
    inters::T
    types::Vector{String}
    data::D

    function InteractionList4Atoms(is, js, ks, ls, inters, types, data=nothing)
        if !(length(is) == length(js) == length(ks) == length(ls) == length(inters) == length(types))
            throw(ArgumentError("all arguments to InteractionList4Atoms should be the same length"))
        end
        return new{typeof(is), typeof(inters), typeof(data)}(is, js, ks, ls, inters, types, data)
    end
end

"""
    InteractionList5Atoms(is, js, ks, ls, ms, inters)
    InteractionList5Atoms(is, js, ks, ls, ms, inters, types, data=nothing)
    InteractionList5Atoms(inter_type)

A list of specific interactions that involve five atoms such as CMAP torsion potentials.
"""
struct InteractionList5Atoms{I, T, D} <: SpecificInteractionList{5}
    is::I
    js::I
    ks::I
    ls::I
    ms::I
    inters::T
    types::Vector{String}
    data::D

    function InteractionList5Atoms(is, js, ks, ls, ms, inters, types, data=nothing)
        if !(length(is) == length(js) == length(ks) == length(ls) == length(ms) ==
             length(inters) == length(types))
            throw(ArgumentError("all arguments to InteractionList5Atoms should be the same length"))
        end
        return new{typeof(is), typeof(inters), typeof(data)}(is, js, ks, ls, ms, inters, types, data)
    end
end

InteractionList1Atoms(is, inters) = InteractionList1Atoms(is, inters, fill("", length(is)), nothing)
InteractionList2Atoms(is, js, inters) = InteractionList2Atoms(is, js, inters,
                                                        fill("", length(is)), nothing)
InteractionList3Atoms(is, js, ks, inters) = InteractionList3Atoms(is, js, ks, inters,
                                                        fill("", length(is)), nothing)
InteractionList4Atoms(is, js, ks, ls, inters) = InteractionList4Atoms(is, js, ks, ls, inters,
                                                        fill("", length(is)), nothing)
InteractionList5Atoms(is, js, ks, ls, ms, inters) = InteractionList5Atoms(is, js, ks, ls, ms,
                                                        inters, fill("", length(is)), nothing)

InteractionList1Atoms(T) = InteractionList1Atoms(Int32[], T[], [], nothing)
InteractionList2Atoms(T) = InteractionList2Atoms(Int32[], Int32[], T[], [], nothing)
InteractionList3Atoms(T) = InteractionList3Atoms(Int32[], Int32[], Int32[], T[], [], nothing)
InteractionList4Atoms(T) = InteractionList4Atoms(Int32[], Int32[], Int32[], Int32[], T[], [], nothing)
InteractionList5Atoms(T) = InteractionList5Atoms(Int32[], Int32[], Int32[], Int32[], Int32[], T[], [], nothing)

interaction_type(::InteractionList1Atoms{<:Any, T}) where {T} = eltype(T)
interaction_type(::InteractionList2Atoms{<:Any, T}) where {T} = eltype(T)
interaction_type(::InteractionList3Atoms{<:Any, T}) where {T} = eltype(T)
interaction_type(::InteractionList4Atoms{<:Any, T}) where {T} = eltype(T)
interaction_type(::InteractionList5Atoms{<:Any, T}) where {T} = eltype(T)

Base.length(inter_list::SpecificInteractionList) = length(inter_list.is)
Base.firstindex(inter_list::SpecificInteractionList) = 1
Base.lastindex(inter_list::SpecificInteractionList) = length(inter_list)
Base.eachindex(inter_list::SpecificInteractionList) = Base.OneTo(length(inter_list))
Base.keys(inter_list::SpecificInteractionList) = Base.OneTo(length(inter_list))

function Base.iterate(inter_list::SpecificInteractionList, i::Integer=1)
    return i > length(inter_list) ? nothing : (inter_list[i], i + 1)
end

#=
Get the `i`th interaction in a specific interaction list.
A `NamedTuple` is returned containing the atom indices, the interaction and the
interaction type, for example `(i=1, j=2, inter=HarmonicBond(...), type="")`.
The `data` field of the list is shared between interactions so is not returned.
=#
function Base.getindex(inter_list::InteractionList1Atoms, i::Integer)
    return (i=inter_list.is[i], inter=inter_list.inters[i], type=inter_list.types[i])
end

function Base.getindex(inter_list::InteractionList2Atoms, i::Integer)
    return (i=inter_list.is[i], j=inter_list.js[i], inter=inter_list.inters[i],
            type=inter_list.types[i])
end

function Base.getindex(inter_list::InteractionList3Atoms, i::Integer)
    return (i=inter_list.is[i], j=inter_list.js[i], k=inter_list.ks[i],
            inter=inter_list.inters[i], type=inter_list.types[i])
end

function Base.getindex(inter_list::InteractionList4Atoms, i::Integer)
    return (i=inter_list.is[i], j=inter_list.js[i], k=inter_list.ks[i], l=inter_list.ls[i],
            inter=inter_list.inters[i], type=inter_list.types[i])
end

function Base.getindex(inter_list::InteractionList5Atoms, i::Integer)
    return (i=inter_list.is[i], j=inter_list.js[i], k=inter_list.ks[i], l=inter_list.ls[i],
            m=inter_list.ms[i], inter=inter_list.inters[i], type=inter_list.types[i])
end

zero_or_nothing(x) = zero(x)
zero_or_nothing(x::Nothing) = nothing
zero_or_nothing(x::Vector{Matrix{T}}) where {T} = zero.(x) # Required for Julia 1.10

function Base.zero(inter_list::InteractionList1Atoms)
    n_inters = length(inter_list)
    return InteractionList1Atoms(
        zero(inter_list.is),
        zero.(inter_list.inters),
        fill("", n_inters),
        zero_or_nothing(inter_list.data),
    )
end

function Base.zero(inter_list::InteractionList2Atoms)
    n_inters = length(inter_list)
    return InteractionList2Atoms(
        zero(inter_list.is),
        zero(inter_list.js),
        zero.(inter_list.inters),
        fill("", n_inters),
        zero_or_nothing(inter_list.data),
    )
end

function Base.zero(inter_list::InteractionList3Atoms)
    n_inters = length(inter_list)
    return InteractionList3Atoms(
        zero(inter_list.is),
        zero(inter_list.js),
        zero(inter_list.ks),
        zero.(inter_list.inters),
        fill("", n_inters),
        zero_or_nothing(inter_list.data),
    )
end

function Base.zero(inter_list::InteractionList4Atoms)
    n_inters = length(inter_list)
    return InteractionList4Atoms(
        zero(inter_list.is),
        zero(inter_list.js),
        zero(inter_list.ks),
        zero(inter_list.ls),
        zero.(inter_list.inters),
        fill("", n_inters),
        zero_or_nothing(inter_list.data),
    )
end

function Base.zero(inter_list::InteractionList5Atoms)
    n_inters = length(inter_list)
    return InteractionList5Atoms(
        zero(inter_list.is),
        zero(inter_list.js),
        zero(inter_list.ks),
        zero(inter_list.ls),
        zero(inter_list.ms),
        zero.(inter_list.inters),
        fill("", n_inters),
        zero_or_nothing(inter_list.data),
    )
end

function Base.:+(il1::InteractionList1Atoms, il2::InteractionList1Atoms)
    return InteractionList1Atoms(
        il1.is,
        il1.inters .+ il2.inters,
        il1.types,
        il1.data,
    )
end

function Base.:+(il1::InteractionList2Atoms, il2::InteractionList2Atoms)
    return InteractionList2Atoms(
        il1.is,
        il1.js,
        il1.inters .+ il2.inters,
        il1.types,
        il1.data,
    )
end

function Base.:+(il1::InteractionList3Atoms, il2::InteractionList3Atoms)
    return InteractionList3Atoms(
        il1.is,
        il1.js,
        il1.ks,
        il1.inters .+ il2.inters,
        il1.types,
        il1.data,
    )
end

function Base.:+(il1::InteractionList4Atoms, il2::InteractionList4Atoms)
    return InteractionList4Atoms(
        il1.is,
        il1.js,
        il1.ks,
        il1.ls,
        il1.inters .+ il2.inters,
        il1.types,
        il1.data,
    )
end

function Base.:+(il1::InteractionList5Atoms, il2::InteractionList5Atoms)
    return InteractionList5Atoms(
        il1.is,
        il1.js,
        il1.ks,
        il1.ls,
        il1.ms,
        il1.inters .+ il2.inters,
        il1.types,
        il1.data,
    )
end

function Base.:(==)(a::InteractionList1Atoms, b::InteractionList1Atoms)
    return a.is == b.is && 
           a.inters == b.inters && 
           a.types == b.types && 
           a.data == b.data
end

function Base.:(==)(a::InteractionList2Atoms, b::InteractionList2Atoms)
    return a.is == b.is && 
           a.js == b.js && 
           a.inters == b.inters && 
           a.types == b.types && 
           a.data == b.data
end

function Base.:(==)(a::InteractionList3Atoms, b::InteractionList3Atoms)
    return a.is == b.is && 
           a.js == b.js && 
           a.ks == b.ks && 
           a.inters == b.inters && 
           a.types == b.types && 
           a.data == b.data
end

function Base.:(==)(a::InteractionList4Atoms, b::InteractionList4Atoms)
    return a.is == b.is && 
           a.js == b.js && 
           a.ks == b.ks && 
           a.ls == b.ls && 
           a.inters == b.inters && 
           a.types == b.types && 
           a.data == b.data
end

function Base.:(==)(a::InteractionList5Atoms, b::InteractionList5Atoms)
    return a.is == b.is && 
           a.js == b.js && 
           a.ks == b.ks && 
           a.ls == b.ls && 
           a.ms == b.ms && 
           a.inters == b.inters && 
           a.types == b.types && 
           a.data == b.data
end

function Base.hash(a::InteractionList1Atoms, h::UInt)
    is     = from_device(a.is)
    inters = from_device(a.inters)
    types  = from_device(a.types)
    return hash(is, hash(inters, hash(types, hash(a.data, h))))
end

function Base.hash(a::InteractionList2Atoms, h::UInt)
    is     = from_device(a.is)
    js     = from_device(a.js)
    inters = from_device(a.inters)
    types  = from_device(a.types)
    return hash(is, hash(js, hash(inters, hash(types, hash(a.data, h)))))
end

function Base.hash(a::InteractionList3Atoms, h::UInt)
    is     = from_device(a.is)
    js     = from_device(a.js)
    ks     = from_device(a.ks)
    inters = from_device(a.inters)
    types  = from_device(a.types)
    return hash(is, hash(js, hash(ks, hash(inters, hash(types, hash(a.data, h))))))
end

function Base.hash(a::InteractionList4Atoms, h::UInt)
    is     = from_device(a.is)
    js     = from_device(a.js)
    ks     = from_device(a.ks)
    ls     = from_device(a.ls)
    inters = from_device(a.inters)
    types  = from_device(a.types)
    return hash(is, hash(js, hash(ks, hash(ls, hash(inters, hash(types, hash(a.data, h)))))))
end

function Base.hash(a::InteractionList5Atoms, h::UInt)
    is     = from_device(a.is)
    js     = from_device(a.js)
    ks     = from_device(a.ks)
    ls     = from_device(a.ls)
    ms     = from_device(a.ms)
    data   = (a.data isa AbstractArray ? from_device(a.data) : a.data)
    inters = from_device(a.inters)
    types  = from_device(a.types)
    return hash(is, hash(js, hash(ks, hash(ls, hash(ms, hash(inters, hash(types, hash(data, h))))))))
end

function Base.show(io::IO, sil::T) where T <: SpecificInteractionList
    print(io, nameof(T), " with ", length(sil.is), " interactions of type ", eltype(sil.inters))
end

# Named apart from the built-in `merge` to keep the two separate
function merge_interactions(interactions)
    interactions_final = []
    cache = []
    for (i,inter) in enumerate(interactions)
        i in cache && continue
        idx = findall(x->typeof(x) == typeof(inter), interactions)
        inters = interactions[idx[1]]
        for j in idx[2:end]
            inters = append!(inters,interactions[j])
        end
        push!(interactions_final, inters)
        append!(cache,idx)
    end
    return interactions_final
end

function Base.append!(il1::InteractionList1Atoms{I, T, D}, il2::InteractionList1Atoms{I, T, D}) where {I, T, D}
    return InteractionList1Atoms(
        append!(il1.is,il2.is),
        append!(il1.inters,il2.inters),
        append!(il1.types,il2.types),
        il1.data,
    )
end

function Base.append!(il1::InteractionList2Atoms{I, T, D}, il2::InteractionList2Atoms{I, T, D}) where {I, T, D}
    return InteractionList2Atoms(
        append!(il1.is,il2.is),
        append!(il1.js,il2.js),
        append!(il1.inters,il2.inters),
        append!(il1.types,il2.types),
        il1.data
    )
end

function Base.append!(il1::InteractionList3Atoms{I, T, D}, il2::InteractionList3Atoms{I, T, D}) where {I, T, D}
    return InteractionList3Atoms(
        append!(il1.is,il2.is),
        append!(il1.js,il2.js),
        append!(il1.ks,il2.ks),
        append!(il1.inters,il2.inters),
        append!(il1.types,il2.types),
        il1.data
    )
end

function Base.append!(il1::InteractionList4Atoms{I, T, D}, il2::InteractionList4Atoms{I, T, D}) where {I, T, D}
    return InteractionList4Atoms(
        append!(il1.is,il2.is),
        append!(il1.js,il2.js),
        append!(il1.ks,il2.ks),
        append!(il1.ls,il2.ls),
        append!(il1.inters,il2.inters),
        append!(il1.types,il2.types),
        il1.data
    )
end

function Base.append!(il1::InteractionList5Atoms{I, T, D}, il2::InteractionList5Atoms{I, T, D}) where {I, T, D}
    # CMAP indices point to rows of `data`, so the appended ones start after the rows of il1
    offset = size(il1.data, 1)
    return InteractionList5Atoms(
        append!(il1.is,il2.is),
        append!(il1.js,il2.js),
        append!(il1.ks,il2.ks),
        append!(il1.ls,il2.ls),
        append!(il1.ms,il2.ms),
        append!(il1.inters, shift_cmap_index.(il2.inters, offset)),
        append!(il1.types,il2.types),
        vcat(il1.data,il2.data),
    )
end

function to_device(il1::InteractionList1Atoms{I, T, D}, ::Type{AT}) where {I, T, D, AT}
    return InteractionList1Atoms(
        to_device(il1.is, AT),
        to_device(il1.inters,AT),
        il1.types,
        to_device(il1.data, AT),
    )
end

function to_device(il1::InteractionList2Atoms{I, T, D}, ::Type{AT}) where {I, T, D, AT}
    return InteractionList2Atoms(
        to_device(il1.is, AT),
        to_device(il1.js, AT),
        to_device(il1.inters,AT),
        il1.types,
        to_device(il1.data, AT),
    )
end

function to_device(il1::InteractionList3Atoms{I, T, D}, ::Type{AT}) where {I, T, D, AT}
    return InteractionList3Atoms(
        to_device(il1.is, AT),
        to_device(il1.js, AT),
        to_device(il1.ks, AT),
        to_device(il1.inters,AT),
        il1.types,
        to_device(il1.data, AT),
    )
end

function to_device(il1::InteractionList4Atoms{I, T, D}, ::Type{AT}) where {I, T, D, AT}
    return InteractionList4Atoms(
        to_device(il1.is, AT),
        to_device(il1.js, AT),
        to_device(il1.ks, AT),
        to_device(il1.ls, AT),
        to_device(il1.inters,AT),
        il1.types,
        to_device(il1.data, AT),
    )
end

function to_device(il1::InteractionList5Atoms{I, T, D}, ::Type{AT}) where {I, T, D, AT}
    return InteractionList5Atoms(
        to_device(il1.is, AT),
        to_device(il1.js, AT),
        to_device(il1.ks, AT),
        to_device(il1.ls, AT),
        to_device(il1.ms, AT),
        to_device(il1.inters,AT),
        il1.types,
        to_device(il1.data,AT),
    )
end

"""
    Atom(; <keyword arguments>)

An atom and its associated information.

Properties unused in the simulation or in analysis can be left with their
default values.
The types used should be bits types if the GPU is going to be used.

# Arguments
- `index::Int32=1`: the index of the atom in the system. This only needs to be set if
    it is used in the interactions. The order of atoms is determined by their order
    in the atom vector.
- `atom_type::T=1`: the type of the atom. This only needs to be set if
    it is used in the interactions.
- `mass::M=1.0u"g/mol"`: the mass of the atom.
- `charge::C=0.0`: the charge of the atom, used for electrostatic interactions.
- `σ::S=0.0u"nm"`: the Lennard-Jones finite distance at which the inter-particle
    potential is zero.
- `ϵ::E=0.0u"kJ * mol^-1"`: the Lennard-Jones depth of the potential well.
- `λ::L=1.0`: the λ of the atom. In an alchemical system the alchemical atoms carry the
    global λ, which the λ interactions combine with the alchemical roles to scale the
    interactions, and other atoms keep 1.
- `alch_role::Int32=Molly.EnvRole`: role of the atom in an alchemical transformation.
    `EnvRole`, the default, is an atom that is not alchemical. The other roles are set by
    [`AbsoluteFESystem`](@ref) and [`RelativeFESystem`](@ref), see
    [Alchemical roles](@ref).
"""
struct Atom{T, M, C, S, E, L} # With Float32 numeric fields this fits into 32 bytes
    index::Int32
    atom_type::T
    mass::M
    charge::C
    σ::S
    ϵ::E
    λ::L
    alch_role::Int32
end

# Whether atoms of type `A` can be used like `Atom` in the tiled kernels: they have the fields
#   `σ`, `ϵ` and `charge` with the same meaning, and `σ_mixing` and `ϵ_mixing` have no own
#   methods for them
mixes_like_atom(A) = false
mixes_like_atom(::Type{<:Atom}) = true

# Accept any integer types for the Int32 index/alch_role fields
function Atom(index, atom_type::T, mass::M, charge::C, σ::S, ϵ::E,
              λ::L, alch_role) where {T, M, C, S, E, L}
    return Atom{T, M, C, S, E, L}(index, atom_type, mass, charge, σ, ϵ, λ, alch_role)
end

function Atom(; index=Int32(1), atom_type=Int32(1), mass=1.0u"g/mol", charge=0.0,
              σ=0.0u"nm", ϵ=0.0u"kJ * mol^-1", λ=1.0, alch_role=EnvRole)
    return Atom(index, atom_type, mass, charge, σ, ϵ, λ, alch_role)
end

function Base.zero(::Type{Atom{T, M, C, S, E, L}}) where {T, M, C, S, E, L}
    return Atom(Int32(0), zero(T), zero(M), zero(C), zero(S), zero(E), zero(L), EnvRole)
end

Base.zero(at::Atom) = zero(typeof(at))

function Base.:+(a1::Atom, a2::Atom)
    return Atom(a1.index, a1.atom_type, a1.mass + a2.mass, a1.charge + a2.charge,
                a1.σ + a2.σ, a1.ϵ + a2.ϵ, a1.λ + a2.λ, a1.alch_role)
end

# The `get` function errors with AD, so branch on `haskey` instead. For a `Dict` go
# straight to the slot: `haskey` followed by `getindex` hashes the key twice, and this is
# on the hot path of every gradient through `inject_gradients`. Reverse mode never sees
# this body, as `MollyEnzymeExt` puts a rule on `dict_get`.
function dict_get(dic::Dict, key, default::T) where T
    idx = Base.ht_keyindex(dic, key)
    return (idx > 0 ? T(@inbounds dic.vals[idx]) : default)
end

dict_get(dic, key, default::T) where {T} = (haskey(dic, key) ? T(dic[key]) : default)

"""
    charge(atom)

The partial charge of an [`Atom`](@ref).

Custom atom types should implement this function if charges are going to be used
unless they have a `charge` field defined, which the function accesses by default.
"""
@inline charge(atom) = atom.charge

"""
    lambda(atom)

The `λ` of an [`Atom`](@ref).
"""
lambda(atom) = atom.λ

"""
    mass(atom)

The mass of an [`Atom`](@ref).

Custom atom types should implement this function unless they have a `mass` field
defined, which the function accesses by default.
Virtual sites should have zero mass, and non-virtual sites should have non-zero mass.
"""
mass(atom) = atom.mass

function Base.getindex(at::Atom, x::Symbol)
    if x == :charge
        return charge(at) * u"e_au" # AtomsBase has units on charge
    elseif hasfield(Atom, x)
        return getfield(at, x)
    else
        throw(KeyError("no field $x in Atom"))
    end
end

function Base.show(io::IO, a::Atom)
    print(io, "Atom with index=", a.index, ", atom_type=", a.atom_type, ", mass=", mass(a),
          ", charge=", charge(a), ", σ=", a.σ, ", ϵ=", a.ϵ, ", λ=", a.λ, ", role=", a.alch_role)
end

"""
    AtomData(; atom_type="?", atom_name="?", res_number=1, res_name="???",
             chain_id="A", element="?", hetero_atom=false, charge_type="")

Data associated with an atom.

`charge_type` labels the atoms that share a charge parameter in [`extract_parameters`](@ref)
and [`inject_gradients`](@ref), see the `charge_types` argument of [`System`](@ref). If empty,
the atom type is used.

Storing this separately allows the [`Atom`](@ref) types to be bits types and hence
work on the GPU.
"""
@kwdef struct AtomData
    atom_type::String = "?"
    atom_name::String = "?"
    res_number::Int = 1
    res_name::String = "???"
    chain_id::String = "A"
    element::String = "?"
    hetero_atom::Bool = false
    charge_type::String = ""
end

"""
    MolecularTopology(bond_is, bond_js, n_atoms)
    MolecularTopology(atom_molecule_inds, molecule_atom_counts, bonded_atoms=[])

Topology information for a system.

Stores the index of the molecule each atom belongs to, the number of
atoms in each molecule and the list of bonded atom pairs.
"""
struct MolecularTopology
    atom_molecule_inds::Vector{Int32}
    molecule_atom_counts::Vector{Int32}
    bonded_atoms::Vector{Tuple{Int32, Int32}}
    # Cache of the data used to move molecules as units on the GPU, see
    #   `molecule_unwrap_plan`, filled when first needed
    unwrap_cache::Base.RefValue{Any}
end

function MolecularTopology(atom_molecule_inds, molecule_atom_counts, bonded_atoms)
    return MolecularTopology(atom_molecule_inds, molecule_atom_counts, bonded_atoms,
                             Ref{Any}(nothing))
end

function bond_graph(bond_is, bond_js, n_atoms)
    g = SimpleGraph(n_atoms)
    for (i, j) in zip(bond_is, bond_js)
        add_edge!(g, i, j)
    end
    return g
end

MolecularTopology(amis, macs) = MolecularTopology(amis, macs, [])

function MolecularTopology(bond_is, bond_js, n_atoms::Integer)
    g = bond_graph(bond_is, bond_js, n_atoms)
    cc = connected_components(g)
    atom_molecule_inds = zeros(Int32, n_atoms)
    for (mi, atom_inds) in enumerate(cc)
        for ai in atom_inds
            atom_molecule_inds[ai] = mi
        end
    end
    molecule_atom_counts = length.(cc)
    bonded_atoms = collect(zip(bond_is, bond_js))
    return MolecularTopology(atom_molecule_inds, molecule_atom_counts, bonded_atoms)
end

"""
    NeighborList(n, list)
    NeighborList()

Structure to contain neighbor lists, as returned by [`find_neighbors`](@ref) for most
neighbor finders.

The first `n` entries of `list` are the `(i, j, special)` pairs, see
[`neighbor_pairs`](@ref).
"""
mutable struct NeighborList{T}
    n::Int # Number of neighbors in list (n <= length(list))
    list::T
    # Not used, but makes the object take more than 128 bytes. CellListMap.jl fills a
    #   list for each task, which are allocated next to each other and have `n` changed
    #   for every pair. When two of them shared a 128 byte block of memory, which the
    #   cache of Intel CPUs fetches together, the cores slowed each other down.
    padding::NTuple{15, Int}

    function NeighborList{T}(n, list,
                             padding::NTuple{15, Int}=ntuple(_ -> 0, Val(15))) where T
        return new{T}(n, list, padding)
    end
end

NeighborList(n, list::T, padding...) where {T} = NeighborList{T}(n, list, padding...)

Base.show(io::IO, nl::NeighborList) = print(io, typeof(nl), "(", nl.n, ", ", nl.list, ")")

NeighborList() = NeighborList{Vector{Tuple{Int32, Int32, Bool}}}(0, [])

Base.length(nl::NeighborList) = nl.n
Base.getindex(nl::NeighborList, ind::Integer) = nl.list[ind]
Base.firstindex(::NeighborList) = 1
Base.lastindex(nl::NeighborList) = length(nl)
Base.eachindex(nl::NeighborList) = Base.OneTo(length(nl))

function Base.empty!(nl::NeighborList)
    nl.n = 0
    return nl
end

function Base.push!(nl::NeighborList, element)
    nl.n += 1
    if nl.n > length(nl.list)
        push!(nl.list, element)
    else
        nl.list[nl.n] = element
    end
    return nl
end

function Base.append!(nl::NeighborList, list)
    n_new = length(list)
    n_avail = min(length(nl.list) - nl.n, n_new)
    @inbounds if n_avail == n_new
        nl.list[(nl.n + 1):(nl.n + n_avail)] .= list
    elseif n_avail > 0
        nl.list[(nl.n + 1):(nl.n + n_avail)] .= list[1:n_avail]
        append!(nl.list, list[(n_avail + 1):end])
    else # n_avail == 0
        append!(nl.list, list)
    end
    nl.n += n_new
    return nl
end

Base.append!(nl::NeighborList, nl_app::NeighborList) = append!(nl, @view(nl_app.list[1:nl_app.n]))

# Placeholder struct to access N^2 interactions by indexing
struct NoNeighborList
    n_atoms::Int
end

n_atoms_to_n_pairs(n_atoms::Integer) = (n_atoms * (n_atoms - 1)) ÷ 2

Base.length(nl::NoNeighborList) = n_atoms_to_n_pairs(nl.n_atoms)

# Zero-based index of the first pair whose zero-based first atom is iz
@inline pair_row_start(n_atoms::Integer, iz::Integer) = iz * (n_atoms - 1) - (iz * (iz - 1)) ÷ 2

# Map a one-based index over the n_atoms * (n_atoms - 1) ÷ 2 pairs to the pair (i, j), i < j
# The square root is taken in Float32 since Metal GPUs do not support Float64, so the initial
#   estimate of i can be off by one or more for large n_atoms and is corrected below using
#   exact integer arithmetic, which also makes the result the same on all backends
@inline function pair_index(n_atoms::Integer, ind::Integer)
    n, kz = promote(n_atoms, ind - one(ind))
    T = typeof(n)
    disc = 4 * n * (n - 1) - 7 - 8 * kz
    iz = min(max(n - 2 - unsafe_trunc(T, sqrt(Float32(disc)) / 2.0f0 - 0.5f0), zero(T)), n - 2)
    while iz > 0 && pair_row_start(n, iz) > kz
        iz -= one(T)
    end
    while iz < n - 2 && pair_row_start(n, iz + one(T)) <= kz
        iz += one(T)
    end
    jz = kz - pair_row_start(n, iz) + iz + one(T)
    i = iz + one(T)
    j = jz + one(T)
    return i, j
end

function Base.getindex(nl::NoNeighborList, ind::Integer)
    i, j = pair_index(nl.n_atoms, ind)
    return i, j, false
end

Base.firstindex(::NoNeighborList) = 1
Base.lastindex(nl::NoNeighborList) = length(nl)
Base.eachindex(nl::NoNeighborList) = Base.OneTo(length(nl))

"""
    GPUCellListNeighborList(ragged_counts, ragged_neighbors, n, list, state)

The result of [`find_neighbors`](@ref) with a [`GPUCellListNeighborFinder`](@ref),
containing a padded per-atom neighbor matrix, unless the finder uses `ragged=false`,
and, unless the finder uses `output=:ragged`, a flat half-pair list whose first `n`
entries of `list` are valid.

Use [`neighbor_pairs`](@ref) to get the pairs and [`ragged_neighbors`](@ref) to get
the per-atom matrix rather than reading the fields, since the layout is not part of
the interface. `state` holds the device buffers behind the other fields and is
internal; they are reused if this list is passed back to [`find_neighbors`](@ref) as
`current_neighbors`, see [`GPUCellListNeighborFinder`](@ref) for what that means for
holding on to a list.
"""
struct GPUCellListNeighborList{C,R,L,S}
    ragged_counts::C
    ragged_neighbors::R
    n::Int
    list::L
    state::S

    function GPUCellListNeighborList(
        ragged_counts::C,
        ragged_neighbors::R,
        n::Integer,
        list::L,
        state::S,
    ) where {C,R,L,S}
        # Both are nothing when the per-atom matrix is not stored
        if !(isnothing(ragged_neighbors) && isnothing(ragged_counts)) &&
                !(size(ragged_neighbors, 2) == length(ragged_counts))
            throw(ArgumentError("the second dimension of ragged_neighbors must equal " *
                                "the number of atoms"))
        end

        n_int = Int(n)

        if isnothing(list)
            iszero(n_int) || throw(
                ArgumentError("n must be zero when list is nothing"),
            )
        else
            0 <= n_int <= length(list) || throw(
                ArgumentError(
                    "n must be between zero and the pair-list capacity",
                ),
            )
        end

        return new{C,R,L,S}(
            ragged_counts,
            ragged_neighbors,
            n_int,
            list,
            state,
        )
    end
end

# Zero for ragged output, which has no pair list, so that generic code that asks how
#   many pairs there are works on every output mode
Base.length(neighbors::GPUCellListNeighborList) = neighbors.n

function Base.getindex(neighbors::GPUCellListNeighborList, i::Integer)
    if isnothing(neighbors.list)
        throw(ArgumentError("ragged GPU cell-list output has no flat pair list, use " *
                            "ragged_neighbors or output=:molly_pairs"))
    end
    return neighbors.list[i]
end

Base.firstindex(::GPUCellListNeighborList) = 1
Base.lastindex(neighbors::GPUCellListNeighborList) = length(neighbors)
Base.eachindex(neighbors::GPUCellListNeighborList) = Base.OneTo(length(neighbors))

# Launch configuration of the tiled kernels of GPUNeighborFinder, see tile_launch_config.jl
const TILE_LAUNCH_UNSET = 0
const TILE_THREADS_UNSET = (0, 0)

struct TileLaunchConfig
    force_block_y::Int
    force_maxregs::Int
    tile_threads::NTuple{2, Int}
    energy_block_y::Int
    tile_tree_min_blocks::Int
end

function TileLaunchConfig(;
                          force_block_y=nothing,
                          force_maxregs=nothing,
                          tile_threads=nothing,
                          energy_block_y=nothing,
                          tile_tree_min_blocks=nothing)
    force_block_y === nothing || force_block_y > 0 ||
        throw(ArgumentError("force_block_y must be positive or nothing"))
    force_maxregs === nothing || force_maxregs > 0 ||
        throw(ArgumentError("force_maxregs must be positive or nothing"))
    energy_block_y === nothing || energy_block_y > 0 ||
        throw(ArgumentError("energy_block_y must be positive or nothing"))
    tile_tree_min_blocks === nothing || tile_tree_min_blocks > 0 ||
        throw(ArgumentError("tile_tree_min_blocks must be positive or nothing"))

    if tile_threads !== nothing
        length(tile_threads) == 2 || throw(ArgumentError("tile_threads must have length 2"))
        all(>(0), tile_threads) || throw(ArgumentError("tile_threads entries must be positive"))
    end

    tile_threads_raw = tile_threads === nothing ?
                       TILE_THREADS_UNSET :
                       (Int(tile_threads[1]), Int(tile_threads[2]))
    return TileLaunchConfig(
        Int(something(force_block_y, TILE_LAUNCH_UNSET)),
        Int(something(force_maxregs, TILE_LAUNCH_UNSET)),
        tile_threads_raw,
        Int(something(energy_block_y, TILE_LAUNCH_UNSET)),
        Int(something(tile_tree_min_blocks, TILE_LAUNCH_UNSET)),
    )
end

@inline function config_force_block_y(config::TileLaunchConfig)
    value = config.force_block_y
    return iszero(value) ? nothing : value
end

@inline function config_force_maxregs(config::TileLaunchConfig)
    value = config.force_maxregs
    return iszero(value) ? nothing : value
end

@inline function config_tile_threads(config::TileLaunchConfig)
    value = config.tile_threads
    return value == TILE_THREADS_UNSET ? nothing : value
end

@inline function config_energy_block_y(config::TileLaunchConfig)
    value = config.energy_block_y
    return iszero(value) ? nothing : value
end

@inline function config_tile_tree_min_blocks(config::TileLaunchConfig)
    value = config.tile_tree_min_blocks
    return iszero(value) ? nothing : value
end

function check_float_types(T, TH)
    if promote_type(T, TH) != TH
        throw(ArgumentError("float_type is $T and float_type_high is $TH, which appears " *
                            "to be a lower precision type"))
    end
end

# The default value of float_type_high, which is Float64 unless the backend does not
#   support Float64 (Metal), in which case the general float type is used
function default_float_type_high(backend::Backend, ::Type{T}) where T
    return (KernelAbstractions.supports_float64(backend) ? Float64 : T)
end

default_float_type_high(::AbstractArray, ::Type{T}) where {T} = Float64

function default_float_type_high(arr::AbstractGPUArray, ::Type{T}) where T
    return default_float_type_high(get_backend(arr), T)
end

default_float_type_high(::Type{<:AbstractArray}, ::Type{T}) where {T} = Float64

function default_float_type_high(::Type{AT}, ::Type{T}) where {AT <: AbstractGPUArray, T}
    return default_float_type_high(array_type_backend(AT), T)
end

# The KernelAbstractions backend of the array type `AT`, e.g. `CuArray` or `CuArray{Float32}`
# get_backend requires an array rather than an array type, Float32 is used to make the
#   empty array since it is supported by every backend
function array_type_backend(::Type{AT}) where AT <: AbstractArray
    return get_backend(Base.typename(AT).wrapper{Float32}(undef, 0))
end

# The float type of a system with float type T moved to arrays of type AT, which is Float32
#   instead of Float64 on backends that do not support Float64 such as Metal
function default_float_type(::Type{AT}, ::Type{T}) where {AT, T}
    return ((T == Float64 && default_float_type_high(AT, Float32) != Float64) ? Float32 : T)
end

function check_n_dims(coords::AbstractVector{SVector{DC, C}},
                      vels::AbstractVector{SVector{DV, V}},
                      D) where {DC, C, DV, V}
    if DC != D
        throw(ArgumentError("the boundary has $D dimensions but the coordinates have " *
                            "$DC, they should match"))
    end
    if DV != D
        throw(ArgumentError("the boundary has $D dimensions but the velocities have " *
                            "$DV, they should match"))
    end
end

function check_float_type_consistency(T, coords, vels, boundary, strictness)
    mismatches = String[]
    for (FT, name) in ((typeof(one(eltype(eltype(coords)))), "coords"    ),
                       (typeof(one(eltype(eltype(vels))))  , "velocities"),
                       (float_type(boundary)               , "boundary"  ))
        if FT != T
            push!(mismatches, "$name ($FT)")
        end
    end
    if length(mismatches) > 0
        err_str = "float_type of the System is $T but a different float type is used by " *
                  join(mismatches, ", ") * ". float_type is read from the boundary by " *
                  "default and can be set with the float_type argument, mixing float " *
                  "types loses precision and can fail to compile on GPU."
        report_issue(err_str, strictness)
    end
end

function check_neighbor_finder(neighbor_finder, pairwise_inters, n_atoms, boundary,
                               on_gpu, strictness)
    isnothing(neighbor_finder) && return nothing

    if neighbor_finder isa GPUCellListNeighborFinder
        if neighbor_finder.output == :ragged && any(use_neighbors, values(pairwise_inters))
            throw(ArgumentError("the neighbor finder has output=:ragged, which does not " *
                                "produce the pair list that the pairwise interactions " *
                                "need, use output=:molly_pairs"))
        end
        if neighbor_finder.output == :molly_pairs && neighbor_finder.n_atoms != n_atoms
            throw(ArgumentError("the neighbor finder was set up for " *
                                "$(neighbor_finder.n_atoms) atoms but the system has " *
                                "$n_atoms atoms"))
        end
    end

    for name in (:eligible, :special)
        hasproperty(neighbor_finder, name) || continue
        mask = getproperty(neighbor_finder, name)
        mask isa AbstractMatrix || continue
        if size(mask) != (n_atoms, n_atoms)
            throw(ArgumentError("the $name matrix in the neighbor finder has size " *
                                "$(size(mask)) but the system has $n_atoms atoms, it " *
                                "should be $((n_atoms, n_atoms))"))
        end
        if on_gpu && !neighbor_matrix_on_gpu(mask)
            throw(ArgumentError("the atoms are on the GPU but the $name matrix of the " *
                                "neighbor finder is not, give array_type=AT when " *
                                "constructing the neighbor finder where AT is the GPU " *
                                "array type, for example CuArray"))
        end
        if !on_gpu && neighbor_matrix_on_gpu(mask)
            throw(ArgumentError("the atoms are not on the GPU but the $name matrix " *
                                "of the neighbor finder is"))
        end
    end

    if hasproperty(neighbor_finder, :dist_cutoff)
        nf_cutoff = neighbor_finder.dist_cutoff
        max_sqdist = max_zero_beyond(pairwise_inters)
        if !isnothing(max_sqdist) && dimension(max_sqdist) == dimension(nf_cutoff^2) &&
                            max_sqdist > nf_cutoff^2
            err_str = "the neighbor finder has a cutoff of $nf_cutoff but a pairwise " *
                      "interaction has a larger cutoff of $(sqrt(max_sqdist)), interacting " *
                      "pairs will be missed"
            report_issue(err_str, strictness)
        end
    end
end

function report_box_size_issue(min_box_side, dist_cutoff, strictness, maxlog=nothing)
    err_str = "Minimum box side ($min_box_side) is less than 2 * dist_cutoff " *
              "($(2 * dist_cutoff)), this can lead to unphysical simulations " *
              "since multiple copies of the same atom are seen but only one is " *
              "considered due to the minimum image convention"
    report_issue(err_str, strictness; maxlog=maxlog)
end

function check_cutoff_box_size(dist_cutoff, boundary, strictness; maxlog=nothing)
    has_infinite_boundary(boundary) && return nothing
    isinf(ustrip(dist_cutoff)) && return nothing
    min_box_side = minimum(box_sides(boundary))
    if dimension(min_box_side) != dimension(dist_cutoff)
        return nothing # Unit mismatches are reported elsewhere
    end
    if min_box_side < (2 * dist_cutoff)
        report_box_size_issue(min_box_side, dist_cutoff, strictness, maxlog)
    end
end

function check_specific_inter_lists(specific_inter_lists, n_atoms, on_gpu)
    device_fields = (:is, :js, :ks, :ls, :ms, :inters, :data) # `types` stays on the CPU
    for (li, inter_list) in enumerate(values(specific_inter_lists))
        for name in device_fields
            hasproperty(inter_list, name) || continue
            arr = getproperty(inter_list, name)
            arr isa AbstractArray || continue
            if on_gpu && !isa(arr, AbstractGPUArray)
                throw(ArgumentError("the atoms are on the GPU but the $name field of " *
                                    "specific interaction list $li is not, try " *
                                    "Molly.to_device on the fields of the interaction list"))
            end
            if !on_gpu && isa(arr, AbstractGPUArray)
                throw(ArgumentError("the atoms are not on the GPU but the $name field " *
                                    "of specific interaction list $li is"))
            end
        end
        # Atom indices are read on the CPU where possible to avoid scalar indexing
        for name in (:is, :js, :ks, :ls, :ms)
            hasproperty(inter_list, name) || continue
            inds = getproperty(inter_list, name)
            if length(inds) > 0 && (minimum(inds) < 1 || maximum(inds) > n_atoms)
                throw(ArgumentError("the $name field of specific interaction list $li " *
                                    "has atom indices outside the range 1 to $n_atoms " *
                                    "(the number of atoms in the system)"))
            end
        end
    end
end

"""
    System(; <keyword arguments>)

A physical system to be simulated.

Properties unused in the simulation or in analysis can be left with their
default values.
The minimal required arguments are `atoms`, `coords` and `boundary`.
`atoms` and `coords` should have the same length, along with `velocities` and
`atoms_data` if these are provided.
This is a sub-type of `AbstractSystem` from AtomsBase.jl and implements the
interface described there.

The arguments have to be consistent with each other and errors are thrown when
they are not. In particular `coords` and `velocities` should have the same number
of dimensions as `boundary`, should use the same float type as `float_type`, and
should be on the same device (CPU or GPU) as `atoms`. The same applies to the
arrays in `specific_inter_lists` and in the neighbor finder. Cases that are
allowed but are often mistakes, such as an interaction cutoff more than half the
minimum box side, are reported according to `strictness`.

# Arguments
- `atoms::A`: the atoms, or atom equivalents, in the system. Can be
    of any type but should be a bits type if the GPU is used.
- `coords::C`: the coordinates of the atoms in the system. Typically a
    vector of `SVector`s of 2 or 3 dimensions.
- `boundary::B`: the bounding box in which the simulation takes place.
- `velocities::V=zero(coords) * u"ps^-1"`: the velocities of the atoms in the
    system.
- `atoms_data::AD=[]`: other data associated with the atoms, allowing the atoms to
    be bits types and hence work on the GPU.
- `topology::TO=nothing`: topological information about the system such as which
    atoms are in the same molecule.
- `pairwise_inters::PI=()`: the pairwise interactions in the system, i.e.
    interactions between all or most atom pairs such as electrostatics.
    Should be a `Tuple` or `NamedTuple` of [`PairwiseInteraction`](@ref)s.
- `specific_inter_lists::SI=()`: the specific interactions in the system,
    i.e. interactions between specific atoms such as bonds or angles.
    Should be a `Tuple` or `NamedTuple`.
- `general_inters::GI=()`: the general interactions in the system,
    i.e. interactions involving all atoms such as implicit solvent. Each should
    implement the AtomsCalculators.jl interface. Should be a `Tuple` or `NamedTuple`.
- `constraints::CN=()`: the constraints for bonds and angles in the system.
    Should be a `Tuple` or `NamedTuple`.
- `virtual_sites::VS=[]`: the virtual sites present in the system; these are
    mass-less particles determined by the positions of other atoms.
- `neighbor_finder::NF=nothing`: the neighbor finder used to find close atoms and
    save on computation. `nothing` means that no neighbor finder is used and all pairs
    of atoms are considered, in which case [`use_neighbors`](@ref) should return `false`
    for the pairwise interactions, e.g. by giving `use_neighbors=false` to the
    built-in pairwise interactions.
- `loggers::L=()`: the loggers that record properties of interest during a
    simulation.
- `force_units::F=u"kJ * mol^-1 * nm^-1"`: the units of force of the system.
    Should be set to `NoUnits` if units are not being used.
- `energy_units::E=u"kJ * mol^-1"`: the units of energy of the system. Should
    be set to `NoUnits` if units are not being used.
- `k::K=Unitful.k` or `Unitful.k * Unitful.Na`: the Boltzmann constant, which may be
    modified in some simulations. `k` is chosen based on the `energy_units` given.
- `float_type::T`: the floating point type of the system, read from the boundary
    by default.
- `float_type_high::TH`: the floating point type used for accumulation where
    higher precision is useful, such as the potential energy and the virial.
    `Float64` by default, or `float_type` on backends that do not support
    `Float64` such as Metal.
- `data::DA=nothing`: arbitrary data associated with the system.
- `grad_safe=false`: should be set to `true` if the system is going to be used
    with Enzyme.jl.
- `strictness=:warn`: determines behavior when encountering possible problems,
    options are `:warn` to emit warnings, `:nowarn` to suppress warnings or
    `:error` to error.
"""
mutable struct System{D, AT, T, TH, A, C, B, V, AD, TO, PI, SI, GI, CN, VS, VF, NF,
                      L, F, E, K, M, TM, DA} <: AtomsBase.AbstractSystem{D}
    atoms::A
    coords::C
    boundary::B
    velocities::V
    atoms_data::AD
    topology::TO
    pairwise_inters::PI
    specific_inter_lists::SI
    general_inters::GI
    constraints::CN
    virtual_sites::VS
    virtual_site_flags::VF
    neighbor_finder::NF
    loggers::L
    df::Int
    force_units::F
    energy_units::E
    k::K
    masses::M
    total_mass::TM
    data::DA
    grad_safe::Bool
    launch_config::TileLaunchConfig
end

function System(;
                atoms,
                coords,
                boundary,
                velocities=nothing,
                atoms_data=[],
                topology=nothing,
                pairwise_inters=(),
                specific_inter_lists=(),
                general_inters=(),
                constraints=(),
                virtual_sites=[],
                neighbor_finder=nothing,
                loggers=(),
                force_units=u"kJ * mol^-1 * nm^-1",
                energy_units=u"kJ * mol^-1",
                k=default_k(energy_units),
                float_type=float_type(boundary),
                float_type_high=default_float_type_high(coords, float_type),
                data=nothing,
                grad_safe::Bool=false,
                strictness=default_strictness(),
                launch_config=TileLaunchConfig())
    check_strictness(strictness)
    D = AtomsBase.n_dimensions(boundary)
    AT = array_type(coords)
    T = float_type
    TH = float_type_high
    A = typeof(atoms)
    C = typeof(coords)
    B = typeof(boundary)
    AD = typeof(atoms_data)
    TO = typeof(topology)
    PI = typeof(pairwise_inters)
    SI = typeof(specific_inter_lists)
    GI = typeof(general_inters)
    VS = typeof(virtual_sites)
    NF = typeof(neighbor_finder)
    L = typeof(loggers)
    F = typeof(force_units)
    E = typeof(energy_units)
    DA = typeof(data)
    n_atoms = length(atoms)
    check_float_types(T, TH)

    if isnothing(velocities)
        if force_units == NoUnits
            vels = zero.(coords)
        else
            # Assume time units are ps
            vels = zero.(coords) * u"ps^-1"
        end
    else
        vels = velocities
    end
    V = typeof(vels)

    if n_atoms != length(coords)
        throw(ArgumentError("there are $n_atoms atoms but $(length(coords)) coordinates"))
    end
    if n_atoms != length(vels)
        throw(ArgumentError("there are $n_atoms atoms but $(length(vels)) velocities"))
    end
    if length(atoms_data) > 0 && n_atoms != length(atoms_data)
        throw(ArgumentError("there are $n_atoms atoms but $(length(atoms_data)) atom data entries"))
    end
    if !(eltype(coords) <: SVector)
        throw(ArgumentError("the eltype of the coordinates should be a SVector type, " *
                            "found $(eltype(coords))"))
    end
    if !(eltype(vels) <: SVector)
        throw(ArgumentError("the eltype of the velocities should be a SVector type, " *
                            "found $(eltype(vels))"))
    end
    check_n_dims(coords, vels, D)

    on_gpu = isa(atoms, AbstractGPUArray)
    if on_gpu && !isbitstype(eltype(atoms))
        throw(ArgumentError("the atoms are on the GPU but are not a bits type, found " *
                            "atom type $(eltype(atoms))"))
    end
    if on_gpu && !isa(coords, AbstractGPUArray)
        throw(ArgumentError("the atoms are on the GPU but the coordinates are not"))
    end
    if isa(coords, AbstractGPUArray) && !on_gpu
        throw(ArgumentError("the coordinates are on the GPU but the atoms are not"))
    end
    if on_gpu && !isa(vels, AbstractGPUArray)
        throw(ArgumentError("the atoms are on the GPU but the velocities are not"))
    end
    if isa(vels, AbstractGPUArray) && !on_gpu
        throw(ArgumentError("the velocities are on the GPU but the atoms are not"))
    end
    if length(virtual_sites) > 0
        if on_gpu && !isa(virtual_sites, AbstractGPUArray)
            throw(ArgumentError("the atoms are on the GPU but the virtual sites are not"))
        end
        if isa(virtual_sites, AbstractGPUArray) && !on_gpu
            throw(ArgumentError("the virtual sites are on the GPU but the atoms are not"))
        end
    end

    for (label, arr) in (("coordinates", coords), ("velocities", vels))
        if isnan_svec_array(arr)
            c = count(isnan_svec, arr)
            err_str = "NaNs found in $label, $c out of $(length(arr)) contain a NaN"
            report_issue(err_str, strictness; error_type=NaNSimulationError)
        end
    end

    if !any(TT -> (pairwise_inters isa TT), (Tuple, NamedTuple))
        throw(ArgumentError("pairwise_inters should be a Tuple or a NamedTuple but has " *
                            "type $(typeof(pairwise_inters))"))
    end
    if !any(TT -> (specific_inter_lists isa TT), (Tuple, NamedTuple))
        throw(ArgumentError("specific_inter_lists should be a Tuple or a NamedTuple but has " *
                            "type $(typeof(specific_inter_lists))"))
    end
    if !any(TT -> (general_inters isa TT), (Tuple, NamedTuple))
        throw(ArgumentError("general_inters should be a Tuple or a NamedTuple but has " *
                            "type $(typeof(general_inters))"))
    end

    if !all(i -> i isa PairwiseInteraction, values(pairwise_inters))
        throw(ArgumentError("not all pairwise_inters are a subtype of PairwiseInteraction, " *
                            "found types $(typeof.(pairwise_inters))"))
    end
    if !all(i -> i isa SpecificInteractionList, values(specific_inter_lists))
        throw(ArgumentError("not all specific_inter_lists are a subtype of SpecificInteractionList, " *
                            "found types $(typeof.(specific_inter_lists))"))
    end

    if isnothing(neighbor_finder) && any(use_neighbors, values(pairwise_inters))
        throw(ArgumentError("neighbor_finder is nothing but one of pairwise_inters " *
                            "uses the neighbor list, which is the default for pairwise " *
                            "interactions, so give a neighbor finder or give " *
                            "use_neighbors=false to the pairwise interactions"))
    end
    if !isnothing(neighbor_finder) && !all(use_neighbors, values(pairwise_inters))
        err_str = "A neighbor finder is used but one of pairwise_inters does not use the " *
                  "neighbor finder, this may not be intended"
        report_issue(err_str, strictness)
    end

    check_specific_inter_lists(specific_inter_lists, n_atoms, on_gpu)
    check_reaction_field_parameters(pairwise_inters, specific_inter_lists)
    check_neighbor_finder(neighbor_finder, pairwise_inters, n_atoms, boundary, on_gpu, strictness)
    max_sqdist = max_zero_beyond(pairwise_inters)
    if !isnothing(max_sqdist) && !iszero(max_sqdist)
        check_cutoff_box_size(sqrt(max_sqdist), boundary, strictness)
    end
    check_float_type_consistency(T, coords, vels, boundary, strictness)

    atom_masses = mass.(atoms)
    M = typeof(atom_masses)
    total_mass = sum(atom_masses)
    TM = typeof(total_mass)

    k_converted = convert_k_units(T, k, energy_units, strictness)
    K = typeof(k_converted)

    if !isbitstype(eltype(coords)) || !isbitstype(eltype(vels))
        err_str = "eltype of coords or velocities is not isbits, it is recomended to use a " *
                  "vector of SVectors for performance"
        report_issue(err_str, strictness)
    end
    if n_atoms > 0 && !isconcretetype(eltype(atoms))
        err_str = "the atoms are not concretely typed, they have eltype $(eltype(atoms)). " *
                  "This gives poor performance and can cause confusing errors elsewhere, " *
                  "make sure that all the atoms have the same type."
        report_issue(err_str, strictness)
    end

    virtual_site_flags = setup_virtual_sites(virtual_sites, atom_masses, constraints,
                                             AT, D, strictness)
    VF = typeof(virtual_site_flags)
    n_virtual_sites = sum(virtual_site_flags)

    df = calculate_n_dof(D, n_atoms - n_virtual_sites, boundary)
    if length(constraints) > 0
        for ca in constraints
            for cluster_type in cluster_keys(ca)
                clusters = getproperty(ca, cluster_type)
                df -= n_dof_lost(D, clusters)
            end
        end
    end
    constraints = map(ca -> setup_constraints!(ca, neighbor_finder, AT), constraints)
    CN = typeof(constraints)

    check_units(atoms, coords, vels, energy_units, force_units, pairwise_inters,
                specific_inter_lists, general_inters, boundary)

    return System{D, AT, T, TH, A, C, B, V, AD, TO, PI, SI, GI, CN, VS, VF, NF,
                  L, F, E, K, M, TM, DA}(
                    atoms, coords, boundary, vels, atoms_data, topology, pairwise_inters,
                    specific_inter_lists, general_inters, constraints, virtual_sites,
                    virtual_site_flags, neighbor_finder, loggers, df, force_units, energy_units,
                    k_converted, atom_masses, total_mass, data, grad_safe, launch_config)
end

"""
    System(sys; <keyword arguments>)

Convenience constructor for changing properties in a `System`.

The `System` is returned with the provided keyword arguments modified.
Give `deepcopy(sys)` as the argument to make a new copy of the system.

Changing `float_type`, `units`, `array_type` or `grad_safe` converts the system, for example
`System(sys; float_type=Float64, units=false, array_type=Array)` gives a unitless `Float64`
copy on the CPU.
On a device without Float64 support, such as Metal, `float_type` defaults to `Float32`.
Everything except `atoms_data`, `topology` and `data` is converted, including values given
as keyword arguments.
Units are stripped without conversion and can not be added.
When the float type, units or device change, loggers are dropped with a warning unless given
with the `loggers` keyword argument.
On a new device, or with `grad_safe=true`, the neighbor finder is the one setup would choose.
Custom types that can not be rebuilt from their converted fields should define a method of
`Molly.convert_component(conversion, x)`.
"""
function System(sys::System{<:Any, AT, T, TH};
                atoms=sys.atoms,
                coords=sys.coords,
                boundary=sys.boundary,
                velocities=sys.velocities,
                atoms_data=sys.atoms_data,
                topology=sys.topology,
                pairwise_inters=sys.pairwise_inters,
                specific_inter_lists=sys.specific_inter_lists,
                general_inters=sys.general_inters,
                constraints=sys.constraints,
                virtual_sites=sys.virtual_sites,
                neighbor_finder=sys.neighbor_finder,
                loggers=sys.loggers,
                force_units=sys.force_units,
                energy_units=sys.energy_units,
                k=sys.k,
                array_type=AT,
                float_type=(array_type === AT ? T : default_float_type(array_type, T)),
                units::Bool=(sys.energy_units != NoUnits),
                float_type_high=(array_type === AT ? promote_type(float_type, TH) :
                                 default_float_type_high(array_type, float_type)),
                data=sys.data,
                grad_safe=sys.grad_safe,
                strictness=default_strictness(),
                launch_config=sys.launch_config) where {AT, T, TH}
    if float_type !== T || array_type !== AT || units != (sys.energy_units != NoUnits) ||
            grad_safe != sys.grad_safe
        args = (; atoms, coords, boundary, velocities, atoms_data, topology, pairwise_inters,
                specific_inter_lists, general_inters, constraints, virtual_sites,
                neighbor_finder, loggers, force_units, energy_units, k)
        return convert_system(sys, args, float_type, float_type_high, array_type, units,
                              data, grad_safe, strictness, launch_config)
    end
    return System(
        atoms=atoms,
        coords=coords,
        boundary=boundary,
        velocities=velocities,
        atoms_data=atoms_data,
        topology=topology,
        pairwise_inters=pairwise_inters,
        specific_inter_lists=specific_inter_lists,
        general_inters=general_inters,
        constraints=constraints,
        virtual_sites=virtual_sites,
        neighbor_finder=neighbor_finder,
        loggers=loggers,
        force_units=force_units,
        energy_units=energy_units,
        k=k,
        float_type=float_type,
        float_type_high=float_type_high,
        data=data,
        grad_safe=grad_safe,
        strictness=strictness,
        launch_config=launch_config,
    )
end

"""
    System(crystal; <keyword arguments>)

Construct a `System` from a SimpleCrystals.jl `Crystal` struct.

Properties unused in the simulation or in analysis can be left with their
default values.
`atoms`, `atoms_data`, `coords` and `boundary` are automatically calculated from
the `Crystal` struct.
Extra atom parameters like `σ` have to be added manually after construction using
the convenience constructor `System(sys; <keyword arguments>)`.
"""
function System(crystal::Crystal{D};
                velocities=nothing,
                topology=nothing,
                pairwise_inters=(),
                specific_inter_lists=(),
                general_inters=(),
                constraints=(),
                neighbor_finder=nothing,
                loggers=(),
                force_units=u"kJ * mol^-1 * nm^-1",
                energy_units=u"kJ * mol^-1",
                k=default_k(energy_units),
                float_type_high=Float64,
                data=nothing,
                grad_safe::Bool=false,
                launch_config=TileLaunchConfig()) where D
    atoms = [Atom(index=i, charge=ustrip(uconvert(u"C", charge(a)) / Unitful.q), mass=AtomsBase.mass(a))
             for (i, a) in enumerate(crystal.atoms)]
    atoms_data = [AtomData(element=String(atomic_symbol(a))) for a in crystal.atoms]
    coords = [SVector{D}(AtomsBase.position(crystal, i)) for i in 1:length(crystal)]

    # Build bounding box
    side_lengths = norm.(AtomsBase.cell_vectors(crystal))
    if any(typeof(crystal.lattice.crystal_family) .<: [CubicLattice, OrthorhombicLattice, TetragonalLattice])
        boundary = CubicBoundary(side_lengths...)
    elseif any(typeof(crystal.lattice.crystal_family) .<: [SquareLattice, RectangularLattice])
        boundary = RectangularBoundary(side_lengths...)
    elseif D == 2 # Honeycomb, Hex2D and Oblique
        throw(ArgumentError("$(crystal.lattice.crystal_family) is not supported as it would " *
                            "need a 2D triclinic boundary, try defining the crystal with a " *
                            "rectangular or square unit cell"))
    else # 3D non-cubic systems
        if !all(crystal.lattice.crystal_family.lattice_angles .< 90u"°")
            throw(ArgumentError("all crystal lattice angles must be less than 90°"))
        end
        boundary = TriclinicBoundary(side_lengths, crystal.lattice_angles)
    end

    return System(
        atoms=atoms,
        coords=coords,
        boundary=boundary,
        velocities=velocities,
        atoms_data=atoms_data,
        topology=topology,
        pairwise_inters=pairwise_inters,
        specific_inter_lists=specific_inter_lists,
        general_inters=general_inters,
        constraints=constraints,
        neighbor_finder=neighbor_finder,
        loggers=loggers,
        force_units=force_units,
        energy_units=energy_units,
        k=k,
        float_type_high=float_type_high,
        data=data,
        grad_safe=grad_safe,
        launch_config=launch_config,
    )
end

function Base.zero(sys::System{D, AT, T, TH, A, C, B, V,
                   AD, TO, PI, SI, GI, CN, VS, VF, NF, L, F, E, K, M, TM, DA}) where {D, AT, T, TH,
                            A, C, B, V, AD, TO, PI, SI, GI, CN, VS, VF, NF, L, F, E, K, M, TM, DA}
    return System{D, AT, T, TH, A, C, B, V, AD, TO, PI, SI, GI, CN, VS,
                  VF, NF, L, F, E, K, M, TM, DA}(
        zero.(sys.atoms),
        zero(sys.coords),
        zero(sys.boundary),
        zero(sys.velocities),
        sys.atoms_data,
        sys.topology,
        zero.(sys.pairwise_inters),
        zero.(sys.specific_inter_lists),
        zero.(sys.general_inters),
        sys.constraints,
        sys.virtual_sites,
        sys.virtual_site_flags,
        sys.neighbor_finder,
        sys.loggers,
        sys.df,
        sys.force_units,
        sys.energy_units,
        zero(sys.k),
        zero(sys.masses),
        zero(sys.total_mass),
        sys.data,
        sys.grad_safe,
        sys.launch_config,
    )
end

@doc raw"""
    ThermoState(system::System, integrator; <keyword arguments>)

Thermodynamic state wrapper carrying the system, integrator, and derived thermodynamic properties 
(inverse temperature `beta` and pressure `p`). This serves as the definitive container for a 
single thermodynamic state across all generalized ensemble methods.

# Arguments
- `system::System`: The simulation system used to evaluate energies.
- `integrator`: The integrator used to simulate the system.
- `temperature=nothing`: Explicit target temperature. If `nothing`, it is inferred from the integrator's 
    thermostat or implicit temperature coupling.
- `pressure=nothing`: Explicit target pressure. If `nothing`, it is inferred from the integrator's barostat.
- `name::AbstractString=nothing`: A label for the state. If not provided, a default name based on 
    the temperature and pressure is generated.

If `system` has loggers, construction emits a warning: generalized ensemble
methods ignore `ThermoState` system loggers and use loggers attached to the
appropriate generalized-ensemble object instead.
"""
struct ThermoState{S, I, B, P}
    system::S
    integrator::I
    beta::B         # Inverse temperature in internal energy units
    p::P            # Isotropic pressure in internal pressure units
    name::String
end

function ThermoState(sys::System{<:Any, <:Any, <:Any, TH}, integrator;
                     temperature=nothing, pressure=nothing,
                     name::Union{Nothing, AbstractString}=nothing) where TH
    if !isempty(values(sys.loggers))
        @warn "ThermoState was constructed with a system that has loggers. " *
              "Generalized ensemble methods ignore ThermoState system loggers; " *
              "pass loggers to AWHSimulation, TSSSimulation or ReplicaSystem instead."
    end

    temp_source = temperature
    press_source = pressure

    # Infer thermodynamic targets from the integrator if not explicitly overridden
    if hasproperty(integrator, :coupling) && !isnothing(integrator.coupling)
        couplers = integrator.coupling isa Tuple ? integrator.coupling : (integrator.coupling,)
        for coupler in couplers
            if isnothing(temp_source) && coupler isa AbstractThermostat
                temp_source = coupler.temperature
            end
            if isnothing(press_source) && coupler isa AbstractBarostat
                if hasproperty(coupler, :pressure)
                    press_source = coupler.pressure
                end
            end
        end
    end

    # Check for integrators with implicit temperature control (e.g., Langevin, NoseHoover)
    if isnothing(temp_source) && hasproperty(integrator, :temperature)
        temp_source = integrator.temperature
    end

    if isnothing(temp_source)
        throw(ArgumentError("no temperature provided or inferred from the integrator; " *
                            "you must provide an explicit temperature, use a thermostat or " *
                            "use an integrator with an implicit temperature"))
    end

    # Calculate beta (inverse temperature) in system-compatible units (e.g., mol/kJ)
    # Molly evaluates energy per mole by default, requiring the molar gas constant R
    kBT_raw = Unitful.R * temp_source
    
    if Unitful.dimension(sys.energy_units) != Unitful.dimension(kBT_raw)
        throw(ArgumentError("temperature provided is not compatible with system energy units; " *
                            "expected dimension $(Unitful.dimension(sys.energy_units)), " *
                            "but got $(Unitful.dimension(kBT_raw))"))
    end

    kBT = uconvert(sys.energy_units, kBT_raw)
    beta_val = TH(ustrip(1 / kBT))

    # Calculate isotropic pressure in internal units (Energy / Volume) if applicable
    p_val = nothing
    if !isnothing(press_source)
        # Handle scalar pressure or tensor (matrix) pressure representations
        p_raw = press_source isa AbstractArray ? tr(press_source) / size(press_source, 1) :
                                                 press_source
        p_unit = sys.energy_units / unit(volume(sys.boundary))

        # Convert macroscopic pressure (e.g., bar) to internal molar pressure
        p_molar = p_raw * Unitful.Na
        p_val = TH(ustrip(uconvert(p_unit, p_molar)))
    end

    final_name = isnothing(name) ? "state_T$(temp_source)" * (isnothing(p_val) ? "" : "_P$(press_source)") : String(name)
    
    return ThermoState{typeof(sys), typeof(integrator), typeof(beta_val), typeof(p_val)}(
        sys, integrator, beta_val, p_val, final_name
    )
end

@doc raw"""
    ReplicaSystem(thermo_states, replica_coords; <keyword arguments>)

A wrapper for replicas in a generalized ensemble or replica exchange simulation (REMD),
for example with [`ReplicaExchangeMD`](@ref).

Instead of instantiating completely disjoint [`System`](@ref) objects, `ReplicaSystem` automatically compiles 
an `AlchemicalPartition` from the provided [`ThermoState`](@ref) vector. This isolates shared, unperturbed
topological and interactive components (e.g., bulk solvent) from state-specific perturbations. 
During an exchange attempt, cross-energies are evaluated efficiently by querying only the 
necessary subset of perturbed interactions, completely avoiding redundant evaluations of the shared system.
The pairs are split between the shared and the state-specific parts by the neighbor finder, so the
systems need a neighbor finder if the states share pairwise interactions, for example in temperature
REMD, and an error is thrown otherwise.

Furthermore, upon a successful exchange, coordinates and velocities are not physically swapped in memory; 
the system simply updates internal pointers mapping the physical replica to its new thermodynamic state.

This is a sub-type of `AbstractSystem` from AtomsBase.jl and implements the interface described there, 
routing standard atomic property queries back to the unperturbed master system.

When using `ReplicaSystem` with [`CellListMapNeighborFinder`](@ref), the number of threads used for
both the simulation of replicas and the neighbor finder should be set to be the same.
This can be done by passing `number_of_batches=(min(n, 8), n)` to
[`CellListMapNeighborFinder`](@ref) during construction where `n` is the number of threads to
be used per replica.

# Arguments
- `thermo_states::AbstractArray{<:ThermoState}`: An array of thermodynamic states defining the 
    replica ladder. Each state encapsulates its specific [`System`](@ref) interactions, integrator, 
    inverse temperature (`beta`), and pressure (`p`). The number of states dictates `n_replicas`.
- `replica_coords`: The coordinates of the atoms in each replica. The number of elements 
    must equal the length of `thermo_states`.
- `replica_velocities=nothing`: The velocities of the atoms in each replica. If not provided, 
    they default to zero velocities using the system's units.
- `replica_boundaries=nothing`: The bounding box for each replica. If not provided, it defaults 
    to duplicating the boundary of the reference system (the first [`ThermoState`](@ref)).
- `replica_neighbor_finders=nothing`: The neighbor finder of each thermodynamic state. If not
    provided, each state gets a copy of the neighbor finder of its system.
- `replica_loggers=nothing`: Logger collections for each thermodynamic state, recording the replica
    currently in that state. Stateful logger objects and [`TrajectoryWriter`](@ref) file paths cannot be
    shared between states.
- `exchange_logger=nothing`: The logger used to record replica exchange attempts. If `nothing`,
    a default [`ReplicaExchangeLogger`](@ref) is used.
- `initial_step::Int=0`: Absolute MD step for a new or resumed replica simulation.
- `data::DA=nothing`: Arbitrary data associated with the replica system.
- `reuse_neighbors::Bool=true`: Whether to reuse the active system's neighbor list when calculating
    energies for perturbed state differences. Generally improves performance. It applies to the λ
    systems, which share one eligible matrix; the master system has a nearly dense eligible matrix
    and nothing to share, so it always keeps the neighbor finder of its device.
"""
mutable struct ReplicaSystem{D, AT, T, TH, P, B, I, C, V, BO, NF, RL, SPI, SSI, SGI, EL, DA} <: AtomsBase.AbstractSystem{D}
    partition::P
    n_replicas::Int
    betas::B
    integrators::I
    replica_coords::C
    replica_velocities::V
    replica_boundaries::BO
    replica_neighbor_finders::NF
    replica_loggers::RL
    state_pairwise_inters::SPI
    state_specific_inter_lists::SSI
    state_general_inters::SGI
    state_indices::Vector{Int}
    exchange_logger::EL
    current_step::Int
    initial_log_pending::Bool
    data::DA
end

function ReplicaSystem(thermo_states::AbstractArray{<:ThermoState},
                       replica_coords;
                       replica_velocities=nothing,
                       replica_boundaries=nothing,
                       replica_neighbor_finders=nothing,
                       replica_loggers=nothing,
                       exchange_logger=nothing,
                       initial_step::Integer=0,
                       data=nothing,
                       reuse_neighbors::Bool=true)
    n_replicas = length(thermo_states)
    initial_step >= 0 || throw(ArgumentError("initial_step must be non-negative"))
    
    if length(replica_coords) != n_replicas
        throw(ArgumentError("number of replica_coords ($(length(replica_coords))) " *
                            "does not match number of thermo_states ($n_replicas)"))
    end

    ref_sys = thermo_states[1].system
    D = AtomsBase.n_dimensions(ref_sys)
    T = float_type(ref_sys)
    TH = float_type_high(ref_sys)
    check_float_types(T, TH)
    AT = array_type(replica_coords[1])

    if isnothing(replica_boundaries)
        replica_boundaries = [ref_sys.boundary for _ in 1:n_replicas]
    elseif length(replica_boundaries) != n_replicas
        throw(ArgumentError("number of boundaries ($(length(replica_boundaries))) " *
                            "does not match number of replicas ($n_replicas)"))
    end

    if isnothing(replica_velocities)
        if ref_sys.force_units == NoUnits
            replica_velocities = [zero(replica_coords[1]) for _ in 1:n_replicas]
        else
            replica_velocities = [zero(replica_coords[1]) * u"ps^-1" for _ in 1:n_replicas]
        end
    elseif length(replica_velocities) != n_replicas
        throw(ArgumentError("number of velocities ($(length(replica_velocities))) " *
                            "does not match number of replicas ($n_replicas)"))
    end

    if isnothing(replica_neighbor_finders)
        replica_neighbor_finders = [deepcopy(ts.system.neighbor_finder) for ts in thermo_states]
    elseif length(replica_neighbor_finders) != n_replicas
        throw(ArgumentError("number of neighbor finders ($(length(replica_neighbor_finders))) " *
                            "does not match number of replicas ($n_replicas)"))
    end

    if isnothing(replica_loggers)
        replica_loggers = [() for _ in 1:n_replicas]
    elseif length(replica_loggers) != n_replicas
        throw(ArgumentError("number of loggers arrays ($(length(replica_loggers))) " *
                            "does not match number of replicas ($n_replicas)"))
    end
    validate_replica_loggers(replica_loggers)

    if isnothing(exchange_logger)
        exchange_logger = ReplicaExchangeLogger(TH, n_replicas)
    end

    partition = AlchemicalPartition(thermo_states; reuse_neighbors=reuse_neighbors)
    
    betas = [ts.beta for ts in thermo_states]
    integrators = [ts.integrator for ts in thermo_states]

    # Extract complete interaction lists for full force integration
    state_pairwise_inters = [ts.system.pairwise_inters for ts in thermo_states]
    state_specific_inter_lists = [ts.system.specific_inter_lists for ts in thermo_states]
    state_general_inters = [ts.system.general_inters for ts in thermo_states]
    state_indices = collect(1:n_replicas)

    return ReplicaSystem{D, AT, T, TH, typeof(partition), typeof(betas),
                         typeof(integrators), typeof(replica_coords), typeof(replica_velocities), 
                         typeof(replica_boundaries), typeof(replica_neighbor_finders), 
                         typeof(replica_loggers), typeof(state_pairwise_inters), 
                         typeof(state_specific_inter_lists), typeof(state_general_inters),
                         typeof(exchange_logger), typeof(data)}(
        partition, n_replicas, betas, integrators, replica_coords, replica_velocities, 
        replica_boundaries, replica_neighbor_finders, replica_loggers, 
        state_pairwise_inters, state_specific_inter_lists, state_general_inters,
        state_indices, exchange_logger, Int(initial_step), true, data,
    )
end

function AtomsBase.atomic_number(sys::ReplicaSystem)
    if length(sys.partition.master_sys.atoms_data) > 0
        return map(sys.partition.master_sys.atoms_data) do ad
            if ad.element != "?"
                PeriodicTable.elements[Symbol(ad.element)].number
            else
                :unknown
            end
        end
    else
        return fill(:unknown, length(sys))
    end
end

function ReplicaSystem(sys::ReplicaSystem{D, <:Any, T, TH};
                       replica_coords=sys.replica_coords,
                       replica_velocities=sys.replica_velocities) where {D, T, TH}
    AT = array_type(replica_coords[1])
    return ReplicaSystem{D, AT, T, TH, typeof(sys.partition), typeof(sys.betas), typeof(sys.integrators),
                         typeof(replica_coords), typeof(replica_velocities),
                         typeof(sys.replica_boundaries), typeof(sys.replica_neighbor_finders),
                         typeof(sys.replica_loggers), typeof(sys.state_pairwise_inters),
                         typeof(sys.state_specific_inter_lists), typeof(sys.state_general_inters),
                         typeof(sys.exchange_logger), typeof(sys.data)}(
        sys.partition, sys.n_replicas, sys.betas, sys.integrators, replica_coords, replica_velocities,
        sys.replica_boundaries, sys.replica_neighbor_finders, sys.replica_loggers,
        sys.state_pairwise_inters, sys.state_specific_inter_lists, sys.state_general_inters,
        sys.state_indices, sys.exchange_logger, sys.current_step, sys.initial_log_pending, sys.data,
    )
end

# `deepcopy(x)` dispatches once, then recurses through `deepcopy_internal` all the way down, so
# a custom `Base.deepcopy(::T)` is invisible to `deepcopy(sys)` — the interaction tuples would be
# walked straight past. Types needing one register it through this helper instead, which is the
# documented extension point (CUDA.jl handles `CuArray` the same way) and threads the shared
# `IdDict`, so repeated references stay shared and cycles terminate.
#
# Do not "fix" this by overriding `Base.deepcopy_internal(::Tuple, ::IdDict)`: that signature is
# identical to Base's, so it is an overwrite rather than an addition, and Julia refuses to
# precompile any module that does it — which silently costs minutes of JIT on every fresh
# process.
# Only call this for a type that has its own `Base.deepcopy` method: it is what stops the
# recursion. Without one, `deepcopy(x)` falls back to `deepcopy_internal(x, IdDict())`, which
# lands right back here and loops forever.
function deepcopy_registered(x, dict::IdDict)
    haskey(dict, x) && return dict[x]::typeof(x)
    y = deepcopy(x)
    dict[x] = y
    return y
end

reference_array(t::Tuple) = Any[t...]

function Base.deepcopy_internal(sys::System, dict::IdDict)
    # 1. Check if already copied to handle references/cycles
    if haskey(dict, sys)
        return dict[sys]::typeof(sys)
    end

    # 2. Extract and recursively deepcopy fields via Julia dispatch
    field_copies = ntuple(fieldcount(typeof(sys))) do i
        fname = fieldname(typeof(sys), i)
        fval  = getfield(sys, fname)
        Base.deepcopy_internal(fval, dict)
    end

    # 3. Construct a new System instance with the copied fields
    new_sys = ccall(:jl_new_structv, Any, (Any, Ptr{Any}, UInt32), 
                    typeof(sys), reference_array(field_copies), length(field_copies))
    
    dict[sys] = new_sys
    return new_sys::typeof(sys)
end

"""
    array_type(sys)
    array_type(arr)

The array type of a [`System`](@ref), [`ReplicaSystem`](@ref) or array, for example
`Array` for systems on CPU or `CuArray` for systems on an NVIDIA GPU.
"""
array_type(::AT) where AT = AT.name.wrapper
array_type(::Union{System{<:Any, AT}, ReplicaSystem{<:Any, AT}}) where {AT} = AT

"""
    is_on_gpu(sys)
    is_on_gpu(arr)

Whether a [`System`](@ref), [`ReplicaSystem`](@ref) or array type is on the GPU.
"""
function is_on_gpu(::Union{System{<:Any, AT}, ReplicaSystem{<:Any, AT}, AT}) where AT
    return AT <: AbstractGPUArray
end

"""
    float_type(sys)
    float_type(boundary)

The float type a [`System`](@ref), [`ReplicaSystem`](@ref) or bounding box uses.

Set with the `float_type` argument when constructing a system.
When setting up a system from a file, the default is `Float64` on CPU and `Float32` on GPU.
When setting up a system directly, the default is the float type of the boundary.
See [`float_type_high`](@ref) for the higher precision accumulation type.
"""
float_type(::Union{System{<:Any, <:Any, T}, ReplicaSystem{<:Any, <:Any, T}}) where {T} = T

"""
    float_type_high(sys)

The float type a [`System`](@ref) or [`ReplicaSystem`](@ref) uses for accumulation
where higher precision is useful, such as the [`potential_energy`](@ref) and the
[`virial`](@ref).

Set with the `float_type_high` argument when constructing a system, `Float64` by
default.
See [`float_type`](@ref) for the type used for the coordinates, velocities
and interaction parameters.
"""
float_type_high(::Union{System{<:Any, <:Any, <:Any, TH},
                        ReplicaSystem{<:Any, <:Any, <:Any, TH}}) where {TH} = TH

"""
    masses(sys)

The masses of the atoms in a [`System`](@ref) or [`ReplicaSystem`](@ref).
"""
masses(sys::System) = sys.masses
masses(sys::ReplicaSystem) = mass.(sys.partition.master_sys.atoms)

"""
    charges(sys)

The partial charges of the atoms in a [`System`](@ref) or [`ReplicaSystem`](@ref).
"""
charges(sys::System) = charge.(sys.atoms)
charges(sys::ReplicaSystem) = charge.(sys.partition.master_sys.atoms)
charge(sys::System, i::Integer) = charge(sys.atoms[i])
charge(sys::ReplicaSystem, i::Integer) = charge(sys.partition.master_sys.atoms[i])
charge(sys::System, ::Colon) = charge.(sys.atoms)
charge(sys::ReplicaSystem, ::Colon) = charge.(sys.partition.master_sys.atoms)

# Separate methods to avoid method ambiguity with AtomsBase
Base.getindex(sys::System, i::Integer) = sys.atoms[i]
Base.getindex(sys::ReplicaSystem, i::Integer) = sys.partition.master_sys.atoms[i]
Base.getindex(sys::System, is::AbstractVector{Bool}) = sys.atoms[is]
Base.getindex(sys::ReplicaSystem, is::AbstractVector{Bool}) = sys.partition.master_sys.atoms[is]
Base.length(sys::System) = length(sys.atoms)
Base.length(sys::ReplicaSystem) = length(sys.partition.master_sys.atoms)
Base.eachindex(sys::Union{System, ReplicaSystem}) = Base.OneTo(length(sys))

AtomsBase.atomkeys(sys::Union{System, ReplicaSystem}) = (:position, :velocity, :mass, :atomic_number, :charge)
AtomsBase.haskey(at::Atom, x::Symbol) = x in (:position, :velocity, :mass, :atomic_number, :charge)
AtomsBase.hasatomkey(sys::Union{System, ReplicaSystem}, x::Symbol) = x in atomkeys(sys)
AtomsBase.keys(sys::Union{System, ReplicaSystem}) = fieldnames(typeof(sys))
AtomsBase.haskey(sys::Union{System, ReplicaSystem}, x::Symbol) = hasfield(typeof(sys), x)
Base.getindex(sys::Union{System, ReplicaSystem}, x::Symbol) =
    hasfield(typeof(sys), x) ? getfield(sys, x) : throw(KeyError("no field `$x`, allowed keys are $(keys(sys))"))
Base.pairs(sys::Union{System, ReplicaSystem}) = (k => sys[k] for k in keys(sys))
Base.get(sys::Union{System, ReplicaSystem}, x::Symbol, default) =
    haskey(sys, x) ? getfield(sys, x) : default

AtomsBase.position(sys::System, i::Union{Integer, AbstractVector}) = sys.coords[i]
AtomsBase.position(sys::System, ::Colon) = sys.coords
AtomsBase.position(sys::ReplicaSystem, i::Union{Integer, AbstractVector}) = sys.replica_coords[1][i]
AtomsBase.position(sys::ReplicaSystem, ::Colon) = sys.replica_coords[1]

AtomsBase.velocity(sys::System, i::Union{Integer, AbstractVector}) = sys.velocities[i]
AtomsBase.velocity(sys::System, ::Colon) = sys.velocities
AtomsBase.velocity(sys::ReplicaSystem, i::Union{Integer, AbstractVector}) = sys.replica_velocities[1][i]
AtomsBase.velocity(sys::ReplicaSystem, ::Colon) = sys.replica_velocities[1]

AtomsBase.mass(sys::System, i::Union{Integer, AbstractVector}) = mass(sys.atoms[i])
AtomsBase.mass(sys::System, ::Colon) = sys.masses
AtomsBase.mass(sys::ReplicaSystem, i::Integer) = mass(sys.partition.master_sys.atoms[i])
AtomsBase.mass(sys::ReplicaSystem, ::Colon) = mass.(sys.partition.master_sys.atoms)
AtomsBase.mass(sys::ReplicaSystem, is::AbstractVector) = mass.(sys.partition.master_sys.atoms[is])

function AtomsBase.species(sys::System, i::Integer)
    return AtomsBase.ChemicalSpecies(Symbol(sys.atoms_data[i].element))
end
function AtomsBase.species(sys::ReplicaSystem, i::Integer)
    return AtomsBase.ChemicalSpecies(Symbol(sys.partition.master_sys.atoms_data[i].element))
end

function AtomsBase.species(sys::System, i::Union{AbstractVector, Colon})
    return AtomsBase.ChemicalSpecies.(Symbol.(getfield.(sys.atoms_data[i], :element)))
end
function AtomsBase.species(sys::ReplicaSystem, i::Union{AbstractVector, Colon})
    return AtomsBase.ChemicalSpecies.(Symbol.(getfield.(sys.partition.master_sys.atoms_data[i], :element)))
end

function Base.getindex(sys::Union{System, ReplicaSystem}, i, x::Symbol)
    atomsbase_keys = (:position, :velocity, :mass, :atomic_number)
    if hasatomkey(sys, x)
        if x in atomsbase_keys
            return getproperty(AtomsBase, x)(sys, i)
        elseif x == :charge
            return getproperty(Molly, x)(sys, i) * u"e_au" # AtomsBase has units on charge
        end
    else
        throw(KeyError("key $x not present in the system"))
    end
end

function AtomsBase.atomic_symbol(sys::System)
    if length(sys.atoms_data) > 0
        return map(ad -> Symbol(ad.element), sys.atoms_data)
    else
        return fill(:unknown, length(sys))
    end
end
function AtomsBase.atomic_symbol(sys::ReplicaSystem)
    if length(sys.partition.master_sys.atoms_data) > 0
        return map(ad -> Symbol(ad.element), sys.partition.master_sys.atoms_data)
    else
        return fill(:unknown, length(sys))
    end
end

function AtomsBase.atomic_symbol(sys::System, i::Integer)
    if length(sys.atoms_data) > 0
        return Symbol(sys.atoms_data[i].element)
    else
        return :unknown
    end
end
function AtomsBase.atomic_symbol(sys::ReplicaSystem, i::Integer)
    if length(sys.partition.master_sys.atoms_data) > 0
        return Symbol(sys.partition.master_sys.atoms_data[i].element)
    else
        return :unknown
    end
end

function AtomsBase.atomic_number(sys::Union{System, ReplicaSystem})
    if length(sys.atoms_data) > 0
        return map(sys.atoms_data) do ad
            if ad.element != "?"
                PeriodicTable.elements[Symbol(ad.element)].number
            else
                :unknown
            end
        end
    else
        return fill(:unknown, length(sys))
    end
end

function AtomsBase.atomic_number(sys::System , i::Integer)
    if length(sys.atoms_data) > 0 && sys.atoms_data[i].element != "?"
        return PeriodicTable.elements[Symbol(sys.atoms_data[i].element)].number
    else
        return :unknown
    end
end
function AtomsBase.atomic_number(sys::ReplicaSystem, i::Integer)
    if length(sys.partition.master_sys.atoms_data) > 0 && sys.partition.master_sys.atoms_data[i].element != "?"
        return PeriodicTable.elements[Symbol(sys.partition.master_sys.atoms_data[i].element)].number
    else
        return :unknown
    end
end

AtomsBase.cell_vectors(sys::System) = AtomsBase.cell_vectors(sys.boundary)
AtomsBase.cell_vectors(sys::ReplicaSystem) = AtomsBase.cell_vectors(sys.replica_boundaries[1])

function AtomsBase.cell(sys::System{D}) where D
    return AtomsBase.PeriodicCell(
        AtomsBase.cell_vectors(sys),
        has_infinite_boundary(sys) ? ntuple(i -> !isinf(sys.boundary.side_lengths[i]), D) :
                                     ntuple(i -> true, D),
    )
end

AtomsBase.cell(sys::ReplicaSystem) = AtomsBase.cell(sys.partition.master_sys)

function Base.show(io::IO, sys::System{D, AT, T, TH}) where {D, AT, T, TH}
    n_mols = (isnothing(sys.topology) ? "-" : string(length(sys.topology.molecule_atom_counts)))
    time_unit = unit(oneunit(eltype(eltype(sys.coords))) / oneunit(eltype(eltype(sys.velocities))))
    println(io, "Molly System")
    println(io, "  n atoms: ", length(sys))
    println(io, "  n molecules: ", n_mols)
    println(io, "  n dimensions: ", D)
    println(io, "  n pairwise interactions: ", length(sys.pairwise_inters))
    println(io, "  n specific interaction lists: ", length(sys.specific_inter_lists))
    println(io, "  n general interactions: ", length(sys.general_inters))
    println(io, "  n constrained atoms: ", length(constrained_atom_inds(sys)))
    println(io, "  n virtual sites: ", sum(sys.virtual_site_flags))
    println(io, "  n loggers: ", length(sys.loggers))
    println(io, "  neighbor finder: ", typeof(sys.neighbor_finder).name.wrapper)
    println(io, "  total mass: ", sys.total_mass)
    println(io, "  Degrees of freedom: ", sys.df)
    println(io, "  Array type: ", AT)
    println(io, "  Float type: general ", T, ", high ", TH)
    if sys.energy_units == NoUnits
        println(io, "  Units: NoUnits")
    else
        println(io, "  Units: energy ", sys.energy_units, ", force ", sys.force_units,
                ", length ", unit(length_type(sys.boundary)), ", time ", time_unit,
                ", mass ", unit(sys.total_mass))
    end
    print(  io, "  Boundary: ", sys.boundary)
end

function Base.show(io::IO, sys::ReplicaSystem)
    print(io, "ReplicaSystem containing ",  sys.n_replicas, " replicas with ", length(sys),
          " atoms each")
end

# Take precedence over AtomsBase.jl show function
Base.show(io::IO, ::MIME"text/plain", sys::Union{System, ReplicaSystem}) = show(io, sys)

"""
    System(abstract_system; <keyword arguments>)

Convert an AtomsBase `AbstractSystem` to a Molly `System`.

The keyword arguments `force_units` and `energy_units` should be set as appropriate.
Other keyword arguments are the same as for the main `System` constructor.
"""
function System(sys::AtomsBase.AbstractSystem{D};
                topology=nothing,
                pairwise_inters=(),
                specific_inter_lists=(),
                general_inters=(),
                constraints=(),
                neighbor_finder=nothing,
                loggers=(),
                force_units=u"kJ * mol^-1 * nm^-1",
                energy_units=u"kJ * mol^-1",
                k=default_k(energy_units),
                float_type_high=Float64,
                data=nothing,
                grad_safe::Bool=false,
                launch_config=TileLaunchConfig()) where D
    bb = AtomsBase.cell_vectors(sys)
    is_cubic = true
    for (i, bv) in enumerate(bb)
        for j in 1:(i - 1)
            if !iszero_value(bv[j])
                is_cubic = false
            end
        end
    end
    box_lengths = norm.(bb)

    if is_cubic && D == 2
        @warn "Molly RectangularBoundary assumes origin at (0, 0, 0)"
        molly_boundary = RectangularBoundary(box_lengths...)
    elseif is_cubic && D == 3
        @warn "Molly CubicBoundary assumes origin at (0, 0, 0)"
        molly_boundary = CubicBoundary(box_lengths...)
    elseif D == 3
        @warn "Molly TriclinicBoundary assumes origin at (0, 0, 0)"
        if any(isinf, box_lengths)
            throw(ArgumentError("TriclinicBoundary does not support infinite boundaries"))
        end
        molly_boundary = TriclinicBoundary(bb...)
    else
        throw(ArgumentError("Molly does not support 2D triclinic boundaries"))
    end

    length_unit = unit(first(AtomsBase.position(sys, 1)))
    atoms = [Atom(
        index=i,
        charge=ustrip(get(atom, :charge, 0.0)), # Remove e unit
        mass=AtomsBase.mass(atom),
        σ=(0.0 * length_unit),
        ϵ=(0.0 * energy_units),
    ) for (i, atom) in enumerate(sys)]
    atoms_data = [AtomData(element=String(Symbol(AtomsBase.atomic_symbol(atom))))
                  for atom in sys]

    # AtomsBase does not specify a type for coordinates or velocities so we convert to SVector
    if !(:position in AtomsBase.atomkeys(sys))
        throw(ArgumentError("failed to construct Molly System from AbstractSystem, " *
                            "missing position key"))
    end
    coords = map(AtomsBase.position(sys, :)) do r
        SVector(r...)
    end

    if :velocity in AtomsBase.atomkeys(sys)
        vels = map(AtomsBase.velocity(sys, :)) do v
            SVector(v...)
        end
    else
        vels = nothing
    end

    mass_dim = dimension(AtomsBase.mass(sys, 1))
    if mass_dim == u"𝐌" && dimension(energy_units) == u"𝐋^2 * 𝐌 * 𝐍^-1 * 𝐓^-2"
        throw(ArgumentError("when constructing System from AbstractSystem, energy units " *
                            "are molar but mass units are not"))
    elseif mass_dim == u"𝐌 * 𝐍^-1" && dimension(energy_units) == u"𝐋^2 * 𝐌 * 𝐓^-2"
        throw(ArgumentError("when constructing System from AbstractSystem, mass units " *
                            "are molar but energy units are not"))
    end

    return System(
        atoms=atoms,
        coords=coords,
        boundary=molly_boundary,
        velocities=vels,
        atoms_data=atoms_data,
        topology=topology,
        pairwise_inters=pairwise_inters,
        specific_inter_lists=specific_inter_lists,
        general_inters=general_inters,
        constraints=constraints,
        neighbor_finder=neighbor_finder,
        loggers=loggers,
        force_units=force_units,
        energy_units=energy_units,
        k=k,
        float_type_high=float_type_high,
        data=data,
        grad_safe=grad_safe,
        launch_config=launch_config,
    )
end

"""
    MollyCalculator(; <keyword arguments>)

A calculator for use with the AtomsCalculators.jl interface.

`neighbors` can optionally be given as a keyword argument when calling the
calculation functions to save on computation when the neighbors are the same
for multiple calls.
In a similar way, `n_threads` can be given to determine the number of threads
to use when running the calculation function.
`visit_state=true` lets history-dependent general interactions such as
[`Metadynamics`](@ref) update (see [`forces`](@ref)); pass the current `step_n` with it
so they follow the step schedule.
Note that this calculator is designed for using Molly in other contexts; if you
want to use another calculator in Molly it can be given as `general_inters` when
creating a [`System`](@ref).

Not compatible with virial calculation.
Not compatible with using atom properties such as `σ` and `ϵ`.

# Arguments
- `pairwise_inters::PI=()`: the pairwise interactions in the system, i.e.
    interactions between all or most atom pairs such as electrostatics.
    Should be a `Tuple` or `NamedTuple` of [`PairwiseInteraction`](@ref)s.
- `specific_inter_lists::SI=()`: the specific interactions in the system,
    i.e. interactions between specific atoms such as bonds or angles.
    Should be a `Tuple` or `NamedTuple`.
- `general_inters::GI=()`: the general interactions in the system,
    i.e. interactions involving all atoms such as implicit solvent. Each should
    implement the AtomsCalculators.jl interface. Should be a `Tuple` or `NamedTuple`.
- `neighbor_finder::NF=nothing`: the neighbor finder used to find close atoms and
    save on computation. `nothing` means that no neighbor finder is used and all pairs
    of atoms are considered, in which case [`use_neighbors`](@ref) should return `false`
    for the pairwise interactions.
- `force_units::F=u"kJ * mol^-1 * nm^-1"`: the units of force of the system.
    Should be set to `NoUnits` if units are not being used.
- `energy_units::E=u"kJ * mol^-1"`: the units of energy of the system. Should
    be set to `NoUnits` if units are not being used.
- `k::K=Unitful.k` or `Unitful.k * Unitful.Na`: the Boltzmann constant, which may be
    modified in some simulations. `k` is chosen based on the `energy_units` given.
- `dims::Integer=3`: the number of dimensions in the system.
"""
struct MollyCalculator{D, PI, SI, GI, NF, F, E, K}
    pairwise_inters::PI
    specific_inter_lists::SI
    general_inters::GI
    neighbor_finder::NF
    force_units::F
    energy_units::E
    k::K
end

function MollyCalculator(;
        pairwise_inters=(),
        specific_inter_lists=(),
        general_inters=(),
        neighbor_finder=nothing,
        force_units=u"kJ * mol^-1 * nm^-1",
        energy_units=u"kJ * mol^-1",
        k=default_k(energy_units),
        dims::Integer=3,
    )
    return MollyCalculator{dims, typeof(pairwise_inters), typeof(specific_inter_lists),
                           typeof(general_inters), typeof(neighbor_finder), typeof(force_units),
                           typeof(energy_units), typeof(k)}(
            pairwise_inters, specific_inter_lists, general_inters, neighbor_finder,
            force_units, energy_units, k)
end

AtomsCalculators.energy_unit(calc::MollyCalculator) = calc.energy_units
AtomsCalculators.length_unit(calc::MollyCalculator) = calc.energy_units / calc.force_units
AtomsCalculators.force_unit(calc::MollyCalculator) = calc.force_units

function AtomsCalculators.promote_force_type(::AtomsBase.AbstractSystem{D},
                                             calc::MollyCalculator{D}) where D
    T = typeof(ustrip(calc.k))
    return typeof(ones(SVector{D, T}) * calc.force_units)
end

AtomsCalculators.@generate_interface function AtomsCalculators.forces(
        abstract_sys,
        calc::MollyCalculator;
        neighbors=nothing,
        step_n::Integer=0,
        n_threads::Integer=Threads.nthreads(),
        visit_state::Bool=false,
        kwargs...,
    )
    sys_nointers = System(abstract_sys; force_units=calc.force_units,
                          energy_units=calc.energy_units)
    sys = System(
        sys_nointers;
        pairwise_inters=calc.pairwise_inters,
        specific_inter_lists=calc.specific_inter_lists,
        general_inters=calc.general_inters,
        neighbor_finder=calc.neighbor_finder,
        k=calc.k,
    )
    nbs = (isnothing(neighbors) ? find_neighbors(sys) : neighbors)
    return forces(sys, nbs, step_n; n_threads=n_threads, visit_state=visit_state)
end

AtomsCalculators.@generate_interface function AtomsCalculators.potential_energy(
        abstract_sys,
        calc::MollyCalculator;
        neighbors=nothing,
        step_n::Integer=0,
        n_threads::Integer=Threads.nthreads(),
        visit_state::Bool=false,
        kwargs...,
    )
    sys_nointers = System(abstract_sys; force_units=calc.force_units,
                          energy_units=calc.energy_units)
    sys = System(
        sys_nointers;
        pairwise_inters=calc.pairwise_inters,
        specific_inter_lists=calc.specific_inter_lists,
        general_inters=calc.general_inters,
        neighbor_finder=calc.neighbor_finder,
        k=calc.k,
    )
    nbs = (isnothing(neighbors) ? find_neighbors(sys) : neighbors)
    return potential_energy(sys, nbs, step_n, nothing; n_threads=n_threads,
                            visit_state=visit_state)
end

"""
    ASECalculator(; <keyword arguments>)

A Python [ASE](https://ase-lib.org) calculator.

This calculator is only available when PythonCall is imported.
It is the user's responsibility to have the required Python packages installed.
This includes ASE and any packages providing the calculator.

Contrary to the rest of Molly, unitless quantities are assumed to have ASE units:
Å for length, eV for energy, u for mass, and Å sqrt(u/eV) for time.
Unitful quantities will be converted as appropriate.

The virial is calculated only if the ASE calculator supports stress calculation.
Otherwise the virial contribution is ignored with a warning.

# Arguments
- `ase_calc`: the ASE calculator created with PythonCall.
- `atoms`: the atoms, or atom equivalents, in the system.
- `coords`: the coordinates of the atoms in the system. Typically a
    vector of `SVector`s of 2 or 3 dimensions.
- `boundary`: the bounding box in which the simulation takes place.
- `elements=nothing`: vector of atom elements as a string, either `elements` or
    `atoms_data` (which contains element data) must be provided.
- `atoms_data=nothing`: other data associated with the atoms.
- `velocities=nothing`: the velocities of the atoms in the system, only required
    if the velocities contribute to the potential energy or forces.
"""
struct ASECalculator{T}
    ase_atoms::T # T will be Py but that is not available here
    ase_calc::T
end

function update_ase_calc! end

# ForwardDiff.jl checks both value and derivative
# This could be extended to only check the value for Duals
iszero_value(x) = iszero(x)
iszero_value(x::SVector) = all(iszero_value, x)
iszero_value(x::Tuple) = all(iszero_value, x)

# Only use threading if a condition is true
macro maybe_threads(flag, expr)
    quote
        if $(flag)
            Threads.@threads $expr
        else
            $expr
        end
    end |> esc
end

#=
Set up a KernelAbstractions kernel launch that respects `n_threads` on the CPU backend.
Sizing the workgroups on CPU so that there are `n_threads` of them limits the launch to
`n_threads` threads, unless that needs larger workgroups than the backend allows.
Only use this for kernels where the workgroup size does not affect the result, i.e. not
for kernels that use `@synchronize` or `@localmem`.
=#
@inline backend_workgroupsize(backend, ndrange, n_threads) = nothing

# Whether a KernelAbstractions backend runs kernels on a GPU rather than on the CPU
# `KernelAbstractions.GPU` can not be used for this from KernelAbstractions 0.10, where it is
#   a deprecated alias of `KernelAbstractions.Backend`, which the CPU backend is too
@inline is_gpu_backend(backend) = !(backend isa KernelAbstractions.CPU)

@inline function backend_workgroupsize(backend::KernelAbstractions.CPU, ndrange, n_threads)
    # The CPU backend of KernelAbstractions 0.10 is an OpenCL backend (POCL), which limits
    #   the size of a workgroup
    return clamp(cld(ndrange, max(n_threads, 1)), 1, KI.max_work_group_size(backend))
end

#=
Kernels that accumulate into per-work-group buffers without atomics on the CPU, such as those
of ReaxFF and the sparse matrix construction of ElectronegativityEqualizationMethod, take the
items that a work-item handles from `chunk_items`. On the CPU these kernels run with one
work-item per work-group, which handles a contiguous chunk of `chunk` items in order, and with
no more work-groups than the buffers have slots. PoCL, the CPU backend of KernelAbstractions
0.10, runs each work-group on one of its threads, but it treats the work-items of a work-group
as independent and can vectorize across them, so updates of the same element by two
work-items of one work-group would race. It also limits the size of a work-group, so a launch
with one work-item per item can have more work-groups than there are slots. Kernels defined
with `@kernel_and_item` run these chunked launches as Julia code on Julia threads instead,
one chunk to a task, see `launch_item_kernel!`. On GPUs, which accumulate with atomics
instead, `chunk` is `Val(1)` and each work-item handles one item.
=#
@inline chunk_items(i, ::Val{1}, n_items) = i:i
@inline chunk_items(i, chunk::Integer, n_items) = ((i - 1) * chunk + 1):min(i * chunk, n_items)

# The size of the chunks that split `n_items` items into at most `n_slots` chunks
@inline cpu_chunk_size(n_items, n_slots) = max(cld(n_items, max(n_slots, 1)), 1)

#=
The items of the work-item `i` of a chunked kernel whose items are the entries of a matrix
with a column per atom, such as the bonded neighbors `nbrs`, so that the items of atom `j`
are `(j - 1) * max_nbrs + 1` to `j * max_nbrs`. The atoms of a system are not equally
expensive, for example the atoms of a protein come before the water, so on the CPU the
atoms are dealt to the chunks in turn in blocks of `ATOM_CHUNK_BLOCK` atoms rather than
in one contiguous range per chunk. On GPUs, where `chunk` is `Val(1)`, this is
`chunk_items`.
=#
const ATOM_CHUNK_BLOCK = 32

@inline atom_chunk_items(i, chunk::Val{1}, n_items, max_nbrs) = chunk_items(i, chunk, n_items)

@inline function atom_chunk_items(i, chunk::Integer, n_items, max_nbrs)
    n_chunks = cld(n_items, chunk)
    block = ATOM_CHUNK_BLOCK * max_nbrs
    n_blocks = cld(n_items, block)
    return (ti for b in i:n_chunks:n_blocks
               for ti in ((b - 1) * block + 1):min(b * block, n_items))
end

function default_strictness()
    if haskey(ENV, "MOLLY_STRICTNESS")
        return Symbol(lowercase(ENV["MOLLY_STRICTNESS"]))
    else
        return :warn
    end
end

function check_strictness(strictness)
    if !(strictness in (:warn, :nowarn, :error))
        throw(ArgumentError("strictness argument must be :warn, :nowarn or :error, " *
                            "found $strictness"))
    end
end

# An optional id gives the warning its own maxlog count, separate from other callers
function report_issue(err_str, strictness; error_type=ErrorException, maxlog=nothing,
                      id=nothing)
    if strictness == :warn
        if isnothing(id)
            @warn err_str maxlog=maxlog
        else
            @warn err_str maxlog=maxlog _id=id
        end
    elseif strictness == :error
        throw(error_type(err_str))
    end
end

"""
    EnsembleSystem(coordinate_file, trajectory_file, force_field; <keyword arguments>)
    EnsembleSystem(system, trajectory_file)

An object allowing data to be read from a trajectory or ensemble
associated with a [`System`](@ref).

The keyword arguments are the same as [`System`](@ref) setup from a file.
In the case of passing a [`System`](@ref) directly, a copy of the system is made.

Energies calculated from the frames are affected by the precision of the coordinates in the
trajectory file, which is reduced in many formats such as PDB, XTC and DCD.
"""
struct EnsembleSystem{S, TR}
    sys::S
    trajectory::TR
end

function EnsembleSystem(coord_file::AbstractString, traj_file::AbstractString,
                        force_field; kwargs...)
    sys = System(coord_file, force_field; kwargs...)
    traj = Chemfiles.Trajectory(traj_file)
    return EnsembleSystem(sys, traj)
end

function EnsembleSystem(sys::System, traj_file::AbstractString; kwargs...)
    sys_cp = System(deepcopy(sys); kwargs...)
    traj = Chemfiles.Trajectory(traj_file)
    return EnsembleSystem(sys_cp, traj)
end

"""
    read_frame!(ens_sys::EnsembleSystem, frame_idx::Integer)

Read a frame from an [`EnsembleSystem`](@ref) and return a [`System`](@ref)
representing the frame.
"""
function read_frame!(ens_sys::EnsembleSystem{<:System{D, AT, T}},
                     frame_idx::Integer) where {D, AT, T}
    sys = ens_sys.sys
    frame = Chemfiles.read_step(ens_sys.trajectory, frame_idx - 1) # Zero-based indexing
    coord_unit = unit(length_type(sys.boundary))
    sys.boundary = boundary_from_chemfiles(Chemfiles.UnitCell(frame), T, coord_unit)

    coords_arr_Å = T.(Chemfiles.positions(frame)) * u"Å"
    if coord_unit == NoUnits
        coords_arr = ustrip.(u"nm", coords_arr_Å) # Assume nm
    else
        coords_arr = uconvert.(coord_unit, coords_arr_Å)
    end
    coords = SVector{3}.(eachcol(coords_arr))
    coords .= wrap_coords.(coords, (sys.boundary,))

    sys.coords .= to_device(coords, AT) # Overwrite coordinates
    return sys
end

"""
    data_dir()

The path to the Molly data directory.
"""
data_dir() = normpath(@__DIR__, "..", "data")

"""
    force_field_dir()

The path to the Molly force fields directory.

Access provided force fields with commands like
`joinpath(Molly.force_field_dir(), "tip3p.xml")`.
"""
force_field_dir() = joinpath(data_dir(), "force_fields")
