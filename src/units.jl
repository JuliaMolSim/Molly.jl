# Handle units and system conversion

export ustrip_vec

#=
    SystemConversion

The target of a System conversion, passed to `convert_component`.

The type parameters are the new float type, array type and `float_type_high`.
`strip_units`, `grad_safe` and `strictness` are the settings of the new system, and
`same_device` is whether it is on the same device as the original one.
`atoms`, `coords` and `boundary` are the converted values, available when converting
the parts of the system that depend on them such as the neighbor finder and PME.
=#
struct SystemConversion{T, AT, TH, A, C, B}
    strip_units::Bool
    grad_safe::Bool
    same_device::Bool
    atoms::A # Needed for PME constructors
    coords::C # Needed for CellListMapNeighborFinder
    boundary::B # For PME and CellListMapNeighborFinder
    strictness::Symbol
end

function SystemConversion{T, AT, TH}(strip_units, grad_safe, same_device=true, atoms=nothing,
                                     coords=nothing, boundary=nothing,
                                     strictness=default_strictness()) where {T, AT, TH}
    return SystemConversion{T, AT, TH, typeof(atoms), typeof(coords), typeof(boundary)}(
                strip_units, grad_safe, same_device, atoms, coords, boundary, strictness)
end

#=
    convert_component(conversion, x)

Convert `x`, part of a System, to the float type, units and device given by a
`SystemConversion`.

This is used by `System(sys; float_type, units, array_type)`.
Floats are converted to the new float type.
Values with units are converted the same way and have their units stripped if required,
in which case stored units become `NoUnits`.
Integers, strings, symbols and functions are returned unchanged.
Tuples, named tuples and static arrays are converted element-wise.
Other arrays are converted element-wise on the CPU and moved to the new device if their
elements are bits types.
Other structs are rebuilt from their converted fields by calling the constructor of the same
name with the fields in order, and an error is thrown if that fails or gives a struct with
different field values.
Custom types for which this does not work, for example because they hold buffers or have
an inner constructor taking different arguments, should define a method of this function.
=#
convert_component(c::SystemConversion, x) = convert_struct(c, x)

convert_component(::SystemConversion{T}, x::AbstractFloat) where {T} = T(x)
convert_component(::SystemConversion{T}, x::Complex{<:AbstractFloat}) where {T} = Complex{T}(x)

const UnconvertedComponent = Union{Number, AbstractString, Symbol, Nothing, Function, Type}

convert_component(::SystemConversion, x::UnconvertedComponent) = x

convert_component(c::SystemConversion, x::Union{Tuple, NamedTuple}) = map(y -> convert_component(c, y), x)
convert_component(c::SystemConversion, x::StaticArray) = map(y -> convert_component(c, y), x)

# Dictionaries are converted value by value and stay on the CPU
function convert_component(c::SystemConversion, x::AbstractDict)
    return Dict(k => convert_component(c, v) for (k, v) in x)
end

function convert_component(c::SystemConversion{<:Any, AT}, x::AbstractArray) where AT
    y = map(el -> convert_component(c, el), from_device(x))
    if AT <: AbstractGPUArray && isbitstype(eltype(y))
        return to_device(y, AT)
    else
        return y
    end
end

function convert_struct(c::SystemConversion, x::X) where X
    n = fieldcount(X)
    if !isstructtype(X) || n == 0
        return x
    end
    keep = unconverted_fields(X)
    fields = ntuple(i -> fieldname(X, i) in keep ? getfield(x, i) :
                         convert_component(c, getfield(x, i)), Val(n))
    if all(i -> fields[i] === getfield(x, i), 1:n)
        return x
    end
    W = X.name.wrapper
    y = try
        W(fields...)
    catch e
        e isa MethodError || rethrow()
        throw_conversion_error(W)
    end
    # Catch constructors that take different arguments to the fields
    if !(typeof(y).name.wrapper === W && all(i -> same_values(getfield(y, i), fields[i]), 1:n))
        throw_conversion_error(W)
    end
    return y
end

# Arrays are compared on the CPU, as a constructor can store an array on another device, for
#   example collective variables keep their atom indices on the CPU
same_values(a::AbstractArray, b::AbstractArray) = isequal(from_device(a), from_device(b))
same_values(a, b) = isequal(a, b)

function throw_conversion_error(W)
    throw(ArgumentError("$W can not be converted to another float type, unit setting or " *
                        "device by rebuilding it from its converted fields, a method of " *
                        "Molly.convert_component is required"))
end

# Build a struct like `x` with some fields replaced
function replace_fields(x::X, new_fields::NamedTuple) where X
    # `ntuple` instead of a generator keeps the type of the result known
    fields = NamedTuple{fieldnames(X)}(ntuple(i -> getfield(x, i), Val(fieldcount(X))))
    return X.name.wrapper(merge(fields, new_fields)..., constructor_args(x)...)
end

# What the constructor takes after the fields, for type parameters that no field has
constructor_args(x) = ()

# The fields of a struct whose type does not follow the float type of the system, such as a
# particle count kept in Float64: the default constructor requires that field's own type
unconverted_fields(::Type) = ()

function convert_component(c::SystemConversion, at::Atom)
    return Atom(at.index, at.atom_type, convert_component(c, at.mass),
                convert_component(c, at.charge), convert_component(c, at.σ),
                convert_component(c, at.ϵ), convert_component(c, at.λ), at.alch_role)
end

#=
    convert_system(sys, args, float_type, float_type_high, array_type, units, data,
                   grad_safe, strictness, launch_config)

Build the system given by the copy constructor of `sys` with the keyword arguments `args`,
converted to a new float type, array type and unit setting. Loggers are dropped, with a
warning, unless they were given as an argument, since their histories and observables are
tied to the original float type, units and device.
=#
function convert_system(sys, args, ::Type{T}, ::Type{TH}, ::Type{AT}, units::Bool, data,
                        grad_safe::Bool, strictness, launch_config) where {T, TH, AT}
    if units && sys.energy_units == NoUnits
        throw(ArgumentError("units can not be added to a System without units"))
    end
    same_device = (AT === array_type(sys))
    # Loggers are tied to the float type, units and device but not to grad_safe
    retyped = (T !== float_type(sys) || !same_device || units != (sys.energy_units != NoUnits))
    if retyped && args.loggers === sys.loggers && length(sys.loggers) > 0
        report_issue("the loggers are dropped when converting a System to another float type, " *
                     "unit setting or device, give new loggers with the loggers keyword " *
                     "argument to keep them", strictness)
        loggers = ()
    else
        loggers = args.loggers
    end
    c_atoms = SystemConversion{T, AT, TH}(!units, grad_safe, same_device, nothing, nothing,
                                          nothing, strictness)
    atoms = convert_component(c_atoms, args.atoms)
    coords = convert_component(c_atoms, args.coords)
    boundary = convert_component(c_atoms, args.boundary)
    c = SystemConversion{T, AT, TH}(!units, grad_safe, same_device, atoms, coords, boundary,
                                    strictness)
    return System(
        atoms=atoms,
        coords=coords,
        boundary=boundary,
        velocities=convert_component(c, args.velocities),
        atoms_data=args.atoms_data,
        topology=args.topology,
        pairwise_inters=convert_component(c, args.pairwise_inters),
        specific_inter_lists=convert_component(c, args.specific_inter_lists),
        general_inters=convert_component(c, args.general_inters),
        constraints=convert_component(c, args.constraints),
        virtual_sites=convert_component(c, args.virtual_sites),
        neighbor_finder=convert_component(c, args.neighbor_finder),
        loggers=loggers,
        force_units=(units ? args.force_units : NoUnits),
        energy_units=(units ? args.energy_units : NoUnits),
        k=convert_component(c, args.k),
        float_type=T,
        float_type_high=TH,
        data=data,
        grad_safe=grad_safe,
        strictness=strictness,
        launch_config=launch_config,
    )
end

# Unit types to dispatch on
@derived_dimension MolarMass Unitful.𝐌/Unitful.𝐍
@derived_dimension BoltzmannConstUnits Unitful.𝐌*Unitful.𝐋^2*Unitful.𝐓^-2*Unitful.𝚯^-1
@derived_dimension MolarBoltzmannConstUnits Unitful.𝐌*Unitful.𝐋^2*Unitful.𝐓^-2*Unitful.𝚯^-1*Unitful.𝐍^-1

add_units(val, u, add_unit) = (add_unit ? val * u : val)

"""
    ustrip_vec(x)
    ustrip_vec(u, x)

Broadcasted form of `ustrip` from Unitful.jl, allowing e.g. `ustrip_vec.(coords)`.
"""
ustrip_vec(x...) = ustrip.(x...)

function check_force_units(F, force_units)
    if unit(F) != force_units
        throw(ArgumentError("system force units are $force_units but encountered " *
                            "force units $(unit(F))"))
    end
end

check_force_units(F::SVector, force_units) = @inbounds check_force_units(F[1], force_units)

function check_energy_units(E, energy_units)
    if unit(E) != energy_units
        throw(ArgumentError("system energy units are $energy_units but encountered " *
                            "energy units $(unit(E))"))
    end
end

@inline function checked_ustrip(x, force_units)
    check_force_units(x, force_units)
    return ustrip.(x)
end

@inline function checked_ustrip(x::SVector{N, <:Unitful.Quantity{T, D, U}}, ::U) where {N, T, D, U}
    return SVector{N, T}(ntuple(i -> ustrip(x[i]), Val(N)))
end

@inline checked_ustrip(x::SVector{<:Any, <:AbstractFloat}, ::typeof(NoUnits)) = x

# Parses the length, mass, velocity, energy and force units and verifies they are
#   correct and consistent with other parameters passed to the system
function check_units(atoms, coords, velocities, energy_units, force_units,
                     p_inters, s_inters, g_inters, boundary)
    masses = mass.(atoms)
    sys_units = check_system_units(masses, coords, velocities, energy_units, force_units)
    check_other_units(atoms, boundary, sys_units)
    return sys_units
end

function check_system_units(masses, coords, velocities, energy_units, force_units)
    length_dim, length_units = validate_coords(coords)
    vel_dim, vel_units = validate_velocities(velocities)
    force_dim = dimension(force_units)
    energy_dim = dimension(energy_units)
    mass_dim, mass_units = validate_masses(masses)
    validate_energy_units(energy_units)

    force_is_molar = (force_dim == u"𝐋 * 𝐌 * 𝐍^-1 * 𝐓^-2")
    energy_is_molar = (energy_dim == u"𝐋^2 * 𝐌 * 𝐍^-1 * 𝐓^-2")
    mass_is_molar = (mass_dim == u"𝐌* 𝐍^-1")

    if !(energy_is_molar == mass_is_molar && energy_is_molar == force_is_molar)
        throw(ArgumentError("System was constructed with inconsistent energy, force and mass " *
                            "units. All must be molar, non-molar or unitless. For example, " *
                            "kcal and kg is allowed but kcal/mol and kg is not. Units were " *
                            "$([energy_units, mass_units, force_units])."))
    end

    no_dim_arr = [dim == NoDims for dim in (length_dim, vel_dim, energy_dim, force_dim, mass_dim)]

    # If something has NoDims, all other data must have NoDims
    if any(no_dim_arr) && !all(no_dim_arr)
        throw(ArgumentError("either coords, velocities, masses or energy_units has " *
                            "NoDims/NoUnits but the others do have units"))
    end

    # Check derived units
    if force_units != (energy_units / length_units)
        throw(ArgumentError("force_units was specified as $force_units, but that is " *
                            "different from energy_units divided by the coordinate length units"))
    end

    return NamedTuple{(:length, :velocity, :mass, :energy, :force)}((length_units,
        vel_units, mass_units, energy_units, force_units))
end

function check_other_units(atoms, boundary, sys_units::NamedTuple)
    if unit(length_type(boundary)) != sys_units[:length]
        throw(ArgumentError("simulation box constructed with $(unit(length_type(boundary))) " *
                            "but length unit of coords was $(sys_units[:length])"))
    end

    for at in from_device(atoms)
        if hasproperty(at, :σ)
            for σ in at.σ
                if σ != 0.0u"nm" && unit(σ) != sys_units[:length]
                    throw(ArgumentError("Atom σ has $(unit(σ)) units but length unit of " *
                                        "coords was $(sys_units[:length])"))
                end
            end
        end
        if hasproperty(at, :ϵ)
            for ϵ in at.ϵ
                if ϵ != 0.0u"kJ * mol^-1" && unit(ϵ) != sys_units[:energy]
                    throw(ArgumentError("Atom ϵ has $(unit(ϵ)) units but system energy " *
                                        "unit was $(sys_units[:energy])"))
                end
            end
        end
    end
end

function validate_energy_units(energy_units)
    valid_energy_dimensions = [u"𝐋^2 * 𝐌 * 𝐍^-1 * 𝐓^-2", u"𝐋^2 * 𝐌 * 𝐓^-2", NoDims]
    if !(dimension(energy_units) in valid_energy_dimensions)
        throw(ArgumentError("$energy_units do not have dimensions of energy; energy units must " *
                            "be energy, energy/number, or NoUnits, e.g. kcal or kcal/mol"))
    end
end

function validate_masses(masses)
    mass_units = unit.(from_device(masses))
    if !allequal(mass_units)
        throw(ArgumentError("atom array constructed with mixed mass units"))
    end

    valid_mass_dimensions = [u"𝐌", u"𝐌* 𝐍^-1", NoDims]
    mass_dimension = dimension(eltype(masses))

    if !(mass_dimension in valid_mass_dimensions)
        throw(ArgumentError("mass units have dimension $mass_dimension; mass units must be mass, " *
                            "mass/number or NoUnits, e.g. 1.0u\"kg\", 1.0u\"kg/mol\" or 1.0"))
    end

    return mass_dimension, mass_units[1]
end

function validate_coords(coords)
    coord_units = map(from_device(coords)) do coord
        [unit(c) for c in coord]
    end

    if !allequal(coord_units) || !allequal(coord_units[1])
        throw(ArgumentError("coordinates have mixed units"))
    end

    valid_length_dimensions = [u"𝐋", NoDims]
    coord_dimension = (dimension ∘ eltype ∘ eltype)(coords)

    if !(coord_dimension in valid_length_dimensions)
        throw(ArgumentError("coordinate units have dimension $coord_dimension; length units " *
                            "must be length or NoUnits, e.g. 1.0u\"m\" or 1.0"))
    end

    return coord_dimension, coord_units[1][1]
end

function validate_velocities(velocities)
    velocity_units = map(from_device(velocities)) do vel
        [unit(v) for v in vel]
    end

    if !allequal(velocity_units) || !allequal(velocity_units[1])
        throw(ArgumentError("velocities have mixed units"))
    end

    valid_velocity_dimensions = [u"𝐋 * 𝐓^-1", NoDims]
    velocity_dimension = (dimension ∘ eltype ∘ eltype)(velocities)

    if !(velocity_dimension in valid_velocity_dimensions)
        throw(ArgumentError("velocity units have dimension $velocity_dimension; velocity units " *
                            "must be velocity or NoUnits, e.g. 1.0u\"m/s\" or 1.0"))
    end

    return velocity_dimension, velocity_units[1][1]
end

function default_k(energy_units)
    if dimension(energy_units) == u"𝐋^2 * 𝐌 * 𝐍^-1 * 𝐓^-2"
        k = Unitful.k * Unitful.Na
    elseif dimension(energy_units) == u"𝐋^2 * 𝐌 * 𝐓^-2"
        k = Unitful.k
    elseif energy_units == NoUnits
        k = ustrip(u"u * nm^2 * ps^-2 * K^-1", Unitful.k)
    else
        throw(ArgumentError("energy units do not have dimensions of energy: $energy_units"))
    end

    return k
end

# Convert the Boltzmann constant k to suitable units and float type
# Assumes temperature units are Kelvin
function convert_k_units(T, k, energy_units, strictness)
    if energy_units == NoUnits
        if unit(k) == NoUnits
            # Use user-supplied unitless Boltzmann constant
            k_converted = T(k)
        else
            err_str = "Units will be stripped from Boltzmann constant: energy_units was passed " *
                      "as NoUnits and units were provided on k: $(unit(k))"
            report_issue(err_str, strictness)
            k_converted = T(ustrip(k))
        end
    elseif dimension(energy_units) in (u"𝐋^2 * 𝐌 * 𝐍^-1 * 𝐓^-2", u"𝐋^2 * 𝐌 * 𝐓^-2")
        if dimension(energy_units * u"K^-1") != dimension(k)
            throw(ArgumentError("energy_units ($energy_units) in System and Boltzmann constant " *
                                "units ($(unit(k))) are incompatible"))
        end
        k_converted = T(uconvert(energy_units * u"K^-1", k))
    else
        throw(ArgumentError("energy units do not have dimensions of energy: $energy_units"))
    end
    return k_converted
end

function energy_remove_mol(x)
    if dimension(x) == u"𝐋^2 * 𝐌 * 𝐍^-1 * 𝐓^-2"
        T = typeof(ustrip(x))
        return x / T(Unitful.Na)
    else
        return x
    end
end

# Allow setup structs to have unitful defaults
function convert_setup_quantity(x, units, T)
    if units
        return T(x)
    else
        if unit(x) == NoUnits
            return T(x)
        else
            return T(ustrip(x))
        end
    end
end

# Unit handling when converting a System, see `System(sys; ...)`

# Values with units have their units stripped if required
function convert_component(c::SystemConversion, x::Unitful.Quantity)
    val = convert_component(c, ustrip(x))
    return (c.strip_units ? val : val * unit(x))
end

# Units stored in a struct, such as the force and energy units of `MullerBrown`
convert_component(c::SystemConversion, x::Unitful.Units) = (c.strip_units ? NoUnits : x)
