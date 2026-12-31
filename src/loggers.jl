# Loggers to record properties throughout a simulation

export
    GeneralObservableLogger,
    values,
    TemperatureLogger,
    CoordinatesLogger,
    BoxLogger,
    VelocitiesLogger,
    KineticEnergyLogger,
    PotentialEnergyLogger,
    TotalEnergyLogger,
    ForcesLogger,
    VolumeLogger,
    DensityLogger,
    VirialLogger,
    ScalarVirialLogger,
    PressureLogger,
    ScalarPressureLogger,
    DisplacementsLogger,
    write_structure,
    TrajectoryWriter,
    TimeCorrelationLogger,
    AutoCorrelationLogger,
    AverageObservableLogger,
    ReplicaExchangeLogger,
    MonteCarloLogger

@public apply_loggers!,
    log_property!,
    logger_virial_interval,
    logger_pressure_interval

function check_run_loggers(run_loggers)
    if !(run_loggers == true || run_loggers == false || run_loggers == :skipstart)
        throw(ArgumentError("run_loggers must be true, false or :skipstart, found $run_loggers"))
    end
end

"""
    apply_loggers!(system, neighbors=nothing, step_n=0, buffers=nothing, run_loggers=true;
                   n_threads=Threads.nthreads(), strictness=:warn, kwargs...)

Run the loggers associated with a system.

`run_loggers` can be `true`, `false` or `:skipstart`, in which case the loggers
are not run before the first step.
Additional keyword arguments can be passed to the loggers if required.
"""
function apply_loggers!(sys::System, neighbors=nothing, step_n::Integer=0, buffers=nothing,
                        run_loggers=true; n_threads::Integer=Threads.nthreads(),
                        strictness=default_strictness(), kwargs...)
    check_run_loggers(run_loggers)
    if run_loggers == true || (run_loggers == :skipstart && step_n != 0)
        for logger in values(sys.loggers)
            log_property!(logger, sys, neighbors, step_n, buffers; n_threads=n_threads,
                          strictness=strictness, kwargs...)
        end
    end
    return sys
end

logger_collection_empty(loggers) = isnothing(loggers) || isempty(values(loggers))

function logger_due_on_step(logger_interval, step_n::Integer, run_loggers)
    run_loggers == false && return false
    run_loggers == :skipstart && step_n == 0 && return false
    return !isinf(logger_interval) && (step_n % logger_interval == 0)
end

function virial_logger_due_on_step(loggers, step_n::Integer, run_loggers)
    return any(logger -> logger_due_on_step(logger_virial_interval(logger), step_n,
                                            run_loggers), loggers)
end

function pressure_logger_due_on_step(loggers, step_n::Integer, run_loggers)
    return any(logger -> logger_due_on_step(logger_pressure_interval(logger), step_n,
                                            run_loggers), loggers)
end

# Whether a logger may log on a step, so that simulators can skip calculating values that
#   are only given to the loggers on other steps
# true unless it is known that the logger only logs on some steps
logger_may_log_on_step(logger, step_n::Integer) = true

function any_logger_may_log_on_step(loggers, step_n::Integer, run_loggers)
    run_loggers == false && return false
    run_loggers == :skipstart && step_n == 0 && return false
    return any(logger -> logger_may_log_on_step(logger, step_n), values(loggers))
end

"""
    GeneralObservableLogger(observable::Function, T, n_steps)

A logger which holds a record of regularly sampled observations of a system.

`observable` should return an object of type `T` and support the method
`observable(s::System, neighbors, step_n, buffers; n_threads::Integer)::T`.
"""
struct GeneralObservableLogger{T, F}
    observable::F
    n_steps::Int
    history::Vector{T}
end

function GeneralObservableLogger(observable::Function, T::DataType, n_steps::Integer)
    return GeneralObservableLogger{T, typeof(observable)}(observable, n_steps, T[])
end

"""
    values(logger)
    values(logger::TimeCorrelationLogger; normalize::Bool=true)
    values(logger::AverageObservableLogger; std::Bool=true)

Access the stored observations in a logger.
"""
Base.values(logger::GeneralObservableLogger) = logger.history

"""
    log_property!(logger, system, neighbors=nothing, step_n=0, buffers=nothing;
                  n_threads=Threads.nthreads(), strictness=:warn, kwargs...)

Log a property of a system throughout a simulation.

Custom loggers should implement this function.
Additional keyword arguments can be passed to the logger if required.
"""
function log_property!(logger::GeneralObservableLogger, s::System, neighbors=nothing,
                        step_n::Integer=0, buffers=nothing;
                        n_threads::Integer=Threads.nthreads(), kwargs...)
    if (step_n % logger.n_steps) == 0
        obs = logger.observable(s, neighbors, step_n, buffers; n_threads=n_threads, kwargs...)
        push!(logger.history, obs)
    end
end

logger_may_log_on_step(logger::GeneralObservableLogger, step_n::Integer) =
                                                            (step_n % logger.n_steps) == 0

"""
    logger_virial_interval(logger)

Return the interval in simulation steps at which `logger` needs a valid virial.

Custom loggers that need the total virial should extend this function. The
default `Inf` means that the logger does not require virial calculation.
"""
logger_virial_interval(logger) = Inf

"""
    logger_pressure_interval(logger)

Return the interval in simulation steps at which `logger` needs a valid pressure.

Custom pressure loggers should extend this function in addition to
[`Molly.logger_virial_interval`](@ref). The default `Inf` means that the logger does
not require pressure-specific pre-coupling state.
"""
logger_pressure_interval(logger) = Inf

function Base.show(io::IO, gol::GeneralObservableLogger)
    print(io, "GeneralObservableLogger with n_steps ", gol.n_steps, ", ",
            length(gol.history), " values recorded for observable ",
            gol.observable)
end

temperature_wrapper(sys, args...; kwargs...) = temperature(sys)

"""
    TemperatureLogger(n_steps)
    TemperatureLogger(T, n_steps)

Log the [`temperature`](@ref) throughout a simulation.
"""
function TemperatureLogger(T::DataType, n_steps::Integer)
    return GeneralObservableLogger(temperature_wrapper, T, n_steps)
end

TemperatureLogger(n_steps::Integer) = TemperatureLogger(typeof(one(Float64)u"K"), n_steps)

function Base.show(io::IO, tl::GeneralObservableLogger{T, typeof(temperature_wrapper)}) where T
    print(io, "TemperatureLogger{", eltype(values(tl)), "} with n_steps ",
            tl.n_steps, ", ", length(values(tl)), " temperatures recorded")
end

coordinates_wrapper(sys, args...; kwargs...) = copy(sys.coords)

"""
    CoordinatesLogger(n_steps; dims=3)
    CoordinatesLogger(T, n_steps; dims=3)

Log the coordinates throughout a simulation.
"""
function CoordinatesLogger(T, n_steps::Integer; dims::Integer=3)
    return GeneralObservableLogger(
        coordinates_wrapper,
        Array{SArray{Tuple{dims}, T, 1, dims}, 1},
        n_steps,
    )
end

CoordinatesLogger(n_steps::Integer; dims::Integer=3) = CoordinatesLogger(typeof(one(Float64)u"nm"), n_steps; dims=dims)

function Base.show(io::IO, cl::GeneralObservableLogger{T, typeof(coordinates_wrapper)}) where T
    print(io, "CoordinatesLogger{", eltype(eltype(values(cl))), "} with n_steps ",
            cl.n_steps, ", ", length(values(cl)), " frames recorded for ",
            length(values(cl)) > 0 ? length(first(values(cl))) : "?", " atoms")
end

box_wrapper(sys, args...; kwargs...) = box_matrix(sys.boundary)

"""
    BoxLogger(n_steps)
    BoxLogger(T, n_steps)

Log the boundary of a system throughout a simulation,
represented as its box matrix.
Useful for NPT simulations where the box dimensions fluctuate.
"""
function BoxLogger(T::Type, n_steps::Integer)
    return GeneralObservableLogger(box_wrapper,
        T, 
        n_steps,
    )
end

BoxLogger(n_steps::Integer; dims::Integer=3) = BoxLogger(typeof(Matrix{Float64}(undef, dims, dims)*u"nm"), n_steps)

function Base.show(io::IO, bl::GeneralObservableLogger{T, typeof(box_wrapper)}) where T
    print(io, "BoxLogger{", eltype(values(bl)), "} with n_steps ",
            bl.n_steps, ", ", length(values(bl)), " boundaries recorded")
end

velocities_wrapper(sys, args...; kwargs...) = copy(sys.velocities)

"""
    VelocitiesLogger(n_steps; dims=3)
    VelocitiesLogger(T, n_steps; dims=3)

Log the velocities throughout a simulation.
"""
function VelocitiesLogger(T, n_steps::Integer; dims::Integer=3)
    return GeneralObservableLogger(
        velocities_wrapper,
        Array{SArray{Tuple{dims}, T, 1, dims}, 1},
        n_steps,
    )
end

VelocitiesLogger(n_steps::Integer; dims::Integer=3) = VelocitiesLogger(typeof(one(Float64)u"nm * ps^-1"), n_steps; dims=dims)

function Base.show(io::IO, vl::GeneralObservableLogger{T, typeof(velocities_wrapper)}) where T
    print(io, "VelocitiesLogger{", eltype(eltype(values(vl))), "} with n_steps ",
            vl.n_steps, ", ", length(values(vl)), " frames recorded for ",
            length(values(vl)) > 0 ? length(first(values(vl))) : "?", " atoms")
end

kinetic_energy_wrapper(sys, args...; kwargs...) = kinetic_energy(sys)

"""
    KineticEnergyLogger(n_steps)
    KineticEnergyLogger(T, n_steps)

Log the [`kinetic_energy`](@ref) of a system throughout a simulation.
"""
function KineticEnergyLogger(T::Type, n_steps::Integer)
    return GeneralObservableLogger(kinetic_energy_wrapper, T, n_steps)
end

KineticEnergyLogger(n_steps::Integer) = KineticEnergyLogger(typeof(one(Float64)u"kJ * mol^-1"), n_steps)

function Base.show(io::IO, el::GeneralObservableLogger{T, typeof(kinetic_energy_wrapper)}) where T
    print(io, "KineticEnergyLogger{", eltype(values(el)), "} with n_steps ",
            el.n_steps, ", ", length(values(el)), " energies recorded")
end

function potential_energy_wrapper(sys, neighbors, step_n::Integer, buffers; n_threads::Integer,
                                  current_potential_energy=nothing, kwargs...)
    if isnothing(current_potential_energy)
        return potential_energy(sys, neighbors, step_n; n_threads=n_threads)
    else
        return current_potential_energy
    end
end

"""
    PotentialEnergyLogger(n_steps)
    PotentialEnergyLogger(T, n_steps)

Log the [`potential_energy`](@ref) of a system throughout a simulation.
"""
function PotentialEnergyLogger(T::Type, n_steps::Integer)
    return GeneralObservableLogger(potential_energy_wrapper, T, n_steps)
end

PotentialEnergyLogger(n_steps::Integer) = PotentialEnergyLogger(typeof(one(Float64)u"kJ * mol^-1"), n_steps)

function Base.show(io::IO, el::GeneralObservableLogger{T, typeof(potential_energy_wrapper)}) where T
    print(io, "PotentialEnergyLogger{", eltype(values(el)), "} with n_steps ",
            el.n_steps, ", ", length(values(el)), " energies recorded")
end

function total_energy_wrapper(sys, neighbors, step_n::Integer, buffers; kwargs...)
    return kinetic_energy(sys) + potential_energy_wrapper(sys, neighbors, step_n, buffers; kwargs...)
end

"""
    TotalEnergyLogger(n_steps)
    TotalEnergyLogger(T, n_steps)

Log the [`total_energy`](@ref) of a system throughout a simulation.
"""
TotalEnergyLogger(T::DataType, n_steps) = GeneralObservableLogger(total_energy_wrapper, T, n_steps)
TotalEnergyLogger(n_steps) = TotalEnergyLogger(typeof(one(Float64)u"kJ * mol^-1"), n_steps)

function Base.show(io::IO, el::GeneralObservableLogger{T, typeof(total_energy_wrapper)}) where T
    print(io, "TotalEnergyLogger{", eltype(values(el)), "} with n_steps ",
            el.n_steps, ", ", length(values(el)), " energies recorded")
end

function forces_wrapper(sys, neighbors, step_n::Integer, buffers; n_threads::Integer,
                        strictness=default_strictness(), current_forces=nothing, kwargs...)
    if isnothing(current_forces)
        return forces(sys, neighbors, step_n; n_threads=n_threads, strictness=strictness)
    else
        return copy(current_forces)
    end
end

"""
    ForcesLogger(n_steps; dims=3)
    ForcesLogger(T, n_steps; dims=3)

Log the [`forces`](@ref) throughout a simulation.

The forces are those from the interactions and do not include forces applied by
stochastic simulators such as [`Langevin`](@ref).
"""
function ForcesLogger(T, n_steps::Integer; dims::Integer=3)
    return GeneralObservableLogger(
        forces_wrapper,
        Array{SArray{Tuple{dims}, T, 1, dims}, 1},
        n_steps,
    )
end

ForcesLogger(n_steps::Integer; dims::Integer=3) = ForcesLogger(typeof(one(Float64)u"kJ * mol^-1 * nm^-1"), n_steps; dims=dims)

function Base.show(io::IO, fl::GeneralObservableLogger{T, typeof(forces_wrapper)}) where T
    print(io, "ForcesLogger{", eltype(eltype(values(fl))), "} with n_steps ",
            fl.n_steps, ", ", length(values(fl)), " frames recorded for ",
            length(values(fl)) > 0 ? length(first(values(fl))) : "?", " atoms")
end

volume_wrapper(sys, args...; kwargs...) = volume(sys)

"""
    VolumeLogger(n_steps)
    VolumeLogger(T, n_steps)

Log the [`volume`](@ref) of a system throughout a simulation.

Not compatible with infinite boundaries.
"""
VolumeLogger(T::Type, n_steps::Integer) = GeneralObservableLogger(volume_wrapper, T, n_steps)
VolumeLogger(n_steps::Integer) = VolumeLogger(typeof(one(Float64)u"nm^3"), n_steps)

function Base.show(io::IO, vl::GeneralObservableLogger{T, typeof(volume_wrapper)}) where T
    print(io, "VolumeLogger{", eltype(values(vl)), "} with n_steps ",
            vl.n_steps, ", ", length(values(vl)), " volumes recorded")
end

density_wrapper(sys, args...; kwargs...) = density(sys)

"""
    DensityLogger(n_steps)
    DensityLogger(T, n_steps)

Log the [`density`](@ref) of a system throughout a simulation.

Not compatible with infinite boundaries.
"""
DensityLogger(T::Type, n_steps::Integer) = GeneralObservableLogger(density_wrapper, T, n_steps)
DensityLogger(n_steps::Integer) = DensityLogger(typeof(one(Float64)u"kg * m^-3"), n_steps)

function Base.show(io::IO, dl::GeneralObservableLogger{T, typeof(density_wrapper)}) where T
    print(io, "DensityLogger{", eltype(values(dl)), "} with n_steps ",
            dl.n_steps, ", ", length(values(dl)), " densities recorded")
end

valid_total_virial(buffers, step_n::Integer) =
    !isnothing(buffers) && has_total_virial(buffers, step_n)

valid_pressure(buffers, step_n::Integer) =
    !isnothing(buffers) && has_pressure(buffers, step_n)

valid_pre_coupling_virial(buffers, step_n::Integer) =
    !isnothing(buffers) && has_pre_coupling_virial(buffers, step_n)

valid_pre_coupling_pressure(buffers, step_n::Integer) =
    !isnothing(buffers) && has_pre_coupling_pressure(buffers, step_n)

function pre_coupling_pressure!(buffers, sys, step_n::Integer)
    valid_pre_coupling_pressure(buffers, step_n) ||
        constrained_virial_error("pre-coupling pressure logging", step_n)
    return pressure_from_tensors!(
        buffers.pres_tensor,
        sys,
        buffers.pre_coupling_kin_tensor[],
        buffers.pre_coupling_virial[],
        buffers.pre_coupling_volume[],
    )
end

function constrained_virial_error(quantity, step_n)
    error("$quantity for constrained systems requires a valid total virial for step $step_n")
end

function virial_wrapper(sys, neighbors, step_n, buffers; n_threads,
                        strictness=default_strictness(), kwargs...)
    if valid_total_virial(buffers, step_n)
        return copy(buffers.virial)
    elseif valid_pre_coupling_virial(buffers, step_n)
        return copy(buffers.pre_coupling_virial[])
    elseif length(sys.constraints) > 0
        constrained_virial_error("virial logging", step_n)
    else
        return virial(sys, neighbors, step_n; n_threads=n_threads, strictness=strictness)
    end
end

"""
    VirialLogger(n_steps)
    VirialLogger(T, n_steps)

Log the [`virial`](@ref) tensor of a system throughout a simulation.

For constrained systems on coordinate-scaling coupling steps, this records the
pre-coupling virial for that step.
"""
VirialLogger(T::Type, n_steps::Integer) = GeneralObservableLogger(virial_wrapper, T, n_steps)
VirialLogger(n_steps::Integer) = VirialLogger(typeof(Matrix{Float64}(undef, 3, 3).*u"kJ * mol^-1"), n_steps)

function Base.show(io::IO, vl::GeneralObservableLogger{T, typeof(virial_wrapper)}) where T
    print(io, "VirialLogger{", eltype(values(vl)), "} with n_steps ",
            vl.n_steps, ", ", length(values(vl)), " virials recorded")
end

function scalar_virial_wrapper(sys, neighbors, step_n, buffers; n_threads,
                               strictness=default_strictness(), kwargs...)
    if valid_total_virial(buffers, step_n)
        return tr(buffers.virial)
    elseif valid_pre_coupling_virial(buffers, step_n)
        return tr(buffers.pre_coupling_virial[])
    elseif length(sys.constraints) > 0
        constrained_virial_error("scalar virial logging", step_n)
    else
        return scalar_virial(sys, neighbors, step_n; n_threads=n_threads, strictness=strictness)
    end
end

"""
    ScalarVirialLogger(n_steps)
    ScalarVirialLogger(T, n_steps)

Log the [`scalar_virial`](@ref) of a system throughout a simulation.

For constrained systems on coordinate-scaling coupling steps, this records the
pre-coupling scalar virial for that step.
"""
ScalarVirialLogger(T::Type, n_steps::Integer) = GeneralObservableLogger(scalar_virial_wrapper, T, n_steps)
ScalarVirialLogger(n_steps::Integer) = ScalarVirialLogger(typeof(one(Float64)*u"kJ * mol^-1"), n_steps)

function Base.show(io::IO, vl::GeneralObservableLogger{T, typeof(scalar_virial_wrapper)}) where T
    print(io, "ScalarVirialLogger{", eltype(values(vl)), "} with n_steps ",
            vl.n_steps, ", ", length(values(vl)), " virials recorded")
end

function pressure_wrapper(sys, neighbors, step_n, buffers; n_threads,
                          strictness=default_strictness(), kwargs...)
    if valid_pressure(buffers, step_n)
        return copy(buffers.pres_tensor)
    elseif valid_total_virial(buffers, step_n)
        P = pressure(sys, neighbors, step_n, buffers; recompute=false, n_threads=n_threads,
                     strictness=strictness)
        return copy(P)
    elseif valid_pre_coupling_pressure(buffers, step_n)
        return copy(pre_coupling_pressure!(buffers, sys, step_n))
    elseif length(sys.constraints) > 0
        constrained_virial_error("pressure logging", step_n)
    else
        P = pressure(sys, neighbors, step_n, buffers; recompute=true, n_threads=n_threads,
                     strictness=strictness)
        return copy(P)
    end
end

"""
    PressureLogger(n_steps)
    PressureLogger(T, n_steps)

Log the [`pressure`](@ref) tensor of a system throughout a simulation.

For constrained systems on coordinate-scaling coupling steps, this records the
pre-coupling pressure used for coupling, not a pressure recomputed with the
post-coupling box.

The default type is for 3D systems with units, for 2D systems with units the pressure is in
bar nm so give the type, e.g. `PressureLogger(typeof(ones(2, 2) * u"bar * nm"), 10)`.
"""
PressureLogger(T::Type, n_steps::Integer) = GeneralObservableLogger(pressure_wrapper, T, n_steps)
PressureLogger(n_steps::Integer) = PressureLogger(typeof(Matrix{Float64}(undef, 3, 3).*u"bar"), n_steps)

function Base.show(io::IO, pl::GeneralObservableLogger{T, typeof(pressure_wrapper)}) where T
    print(io, "PressureLogger{", eltype(values(pl)), "} with n_steps ",
            pl.n_steps, ", ", length(values(pl)), " pressures recorded")
end

function scalar_pressure_wrapper(sys::System{D}, neighbors, step_n, buffers; n_threads,
                                 strictness=default_strictness(), kwargs...) where D
    if valid_pressure(buffers, step_n)
        return tr(buffers.pres_tensor) / D
    elseif valid_total_virial(buffers, step_n)
        return scalar_pressure(sys, neighbors, step_n, buffers; recompute=false,
                               n_threads=n_threads, strictness=strictness)
    elseif valid_pre_coupling_pressure(buffers, step_n)
        return tr(pre_coupling_pressure!(buffers, sys, step_n)) / D
    elseif length(sys.constraints) > 0
        constrained_virial_error("scalar pressure logging", step_n)
    else
        return scalar_pressure(sys, neighbors, step_n, buffers; n_threads=n_threads,
                               strictness=strictness)
    end
end

"""
    ScalarPressureLogger(n_steps)
    ScalarPressureLogger(T, n_steps)

Log the [`scalar_pressure`](@ref) of a system throughout a simulation.

For constrained systems on coordinate-scaling coupling steps, this records the
pre-coupling pressure used for coupling, not a pressure recomputed with the
post-coupling box.

The default type is for 3D systems with units, for 2D systems with units the pressure is in
bar nm so give the type, e.g. `ScalarPressureLogger(typeof(1.0u"bar * nm"), 10)`.
"""
ScalarPressureLogger(T::Type, n_steps::Integer) = GeneralObservableLogger(scalar_pressure_wrapper, T, n_steps)
ScalarPressureLogger(n_steps::Integer) = ScalarPressureLogger(typeof(one(Float64)*u"bar"), n_steps)

function Base.show(io::IO, pl::GeneralObservableLogger{T, typeof(scalar_pressure_wrapper)}) where T
    print(io, "ScalarPressureLogger{", eltype(values(pl)), "} with n_steps ",
            pl.n_steps, ", ", length(values(pl)), " pressures recorded")
end

const VirialLoggerObservable = Union{
    typeof(virial_wrapper),
    typeof(scalar_virial_wrapper),
    typeof(pressure_wrapper),
    typeof(scalar_pressure_wrapper),
}

const PressureLoggerObservable = Union{
    typeof(pressure_wrapper),
    typeof(scalar_pressure_wrapper),
}

function logger_virial_interval(logger::GeneralObservableLogger{<:Any, <:VirialLoggerObservable})
    return logger.n_steps
end

function logger_pressure_interval(logger::GeneralObservableLogger{<:Any, <:PressureLoggerObservable})
    return logger.n_steps
end

"""
    DisplacementsLogger(n_steps, coords_start; n_steps_update::Integer=10)

Log the displacements of atoms in a system throughout a simulation, useful for calculating
properties like mean square displacement in periodic systems.

The displacement accumulates as an atom moves over the periodic boundary.
Displacements are updated every `n_steps_update` steps and a copy is saved every
`n_steps` steps.
`coords_start` are the initial reference positions and should match the coordinate type
in the system.

It is assumed that a particle does not cross half the box size in `n_steps_update` steps.
By default `n_steps_update` is set to 10 to mitigate this assumption, but it can be
set to a higher value to reduce cost.
`n_steps` must be a multiple of `n_steps_update`.
"""
mutable struct DisplacementsLogger{D, C}
    displacements::D
    coords_ref::C
    last_displacements::C
    n_steps::Int
    n_steps_update::Int
end

function DisplacementsLogger(n_steps::Integer, coords_start; n_steps_update::Integer=10)
    if n_steps % n_steps_update != 0
        throw(ArgumentError("DisplacementsLogger n_steps ($n_steps) must be a multiple of " *
                            "n_steps_update ($n_steps_update)"))
    end
    displacements = typeof(from_device(coords_start))[]
    return DisplacementsLogger(displacements, copy(coords_start), zero(coords_start),
                               n_steps, n_steps_update)
end

Base.values(dl::DisplacementsLogger) = dl.displacements

logger_may_log_on_step(dl::DisplacementsLogger, step_n::Integer) =
                                                            (step_n % dl.n_steps_update) == 0

function log_property!(dl::DisplacementsLogger, sys::System, neighbors=nothing,
                       step_n::Integer=0, buffers=nothing; kwargs...)
    if (step_n % dl.n_steps_update) == 0
        dl.last_displacements .+= vector.(dl.coords_ref, sys.coords, (sys.boundary,))
        dl.coords_ref .= sys.coords
        if (step_n % dl.n_steps) == 0
            # Moved off device for storage
            push!(dl.displacements, Array(dl.last_displacements))
        end
    end
end

function Base.show(io::IO, dl::DisplacementsLogger)
    print(io, "DisplacementsLogger with update n_steps ", dl.n_steps_update, ", saving n_steps ",
            dl.n_steps, ", ", length(dl.displacements), " displacements recorded")
end

pdb_cryst1_length(l_Å) = lpad(round(l_Å; digits=3), 9)
pdb_cryst1_angle(θ_rad) = lpad(round(rad2deg(θ_rad); digits=2), 7)

# Non-infinite boundaries only
function pdb_cryst1_line(b::CubicBoundary)
    if unit(eltype(b.side_lengths)) == NoUnits
        sl_Å = b.side_lengths .* 10 # Assume nm
    else
        sl_Å = ustrip.(u"Å", b.side_lengths)
    end
    return "CRYST1$(pdb_cryst1_length(sl_Å[1]))$(pdb_cryst1_length(sl_Å[2]))" *
           "$(pdb_cryst1_length(sl_Å[3]))  90.00  90.00  90.00 P 1           1"
end

function pdb_cryst1_line(b::TriclinicBoundary)
    side_lengths = norm.(b.basis_vectors)
    if unit(eltype(side_lengths)) == NoUnits
        sl_Å = side_lengths .* 10 # Assume nm
    else
        sl_Å = ustrip.(u"Å", side_lengths)
    end
    return "CRYST1$(pdb_cryst1_length(sl_Å[1]))$(pdb_cryst1_length(sl_Å[2]))" *
           "$(pdb_cryst1_length(sl_Å[3]))$(pdb_cryst1_angle(b.α))" *
           "$(pdb_cryst1_angle(b.β))$(pdb_cryst1_angle(b.γ)) P 1           1"
end

function BioStructures.AtomRecord(at_data::AtomData, i, coord)
    return BioStructures.AtomRecord(
        at_data.hetero_atom, i, at_data.atom_name, ' ', at_data.res_name,
        at_data.chain_id, at_data.res_number, ' ', coord, 1.0, 0.0,
        (at_data.element == "?" ? "  " : at_data.element), "  "
    )
end

# Structure files need the atom names, residues and elements from atoms_data
function check_atoms_data(sys)
    if isnothing(sys.atoms_data) || length(sys) != length(sys.atoms_data)
        throw(ArgumentError("structure writing requires atoms_data to be set"))
    end
end

function write_pdb_coords(output, sys, correction=:pbc, atom_inds_arg=Int[], excluded_res=())
    atom_inds = (iszero(length(atom_inds_arg)) ? eachindex(sys) : atom_inds_arg)
    coords_cpu = from_device(sys.coords)
    if correction == :pbc
        coords_cpu = unwrap_molecules(coords_cpu, sys.boundary, sys.topology)
    end
    for i in atom_inds
        coord, atom_data = coords_cpu[i], sys.atoms_data[i]
        if unit(first(coord)) == NoUnits
            # If not told, assume coordinates are in nm and convert to Å
            coord_convert = 10 .* coord
        else
            coord_convert = ustrip.(u"Å", coord)
        end
        if !(atom_data.res_name in excluded_res)
            if length(atom_data.chain_id) > 1
                throw(ArgumentError("chain ID is $(atom_data.chain_id) but can " *
                                    "only be one character to write to a PDB file"))
            end
            at_rec = BioStructures.AtomRecord(atom_data, i, coord_convert)
            println(output, BioStructures.pdbline(at_rec))
        end
    end
end

# The name of the format Chemfiles writes, without any compression, e.g. "XYZ" for "a.xyz.gz"
function chemfiles_format_name(filepath, format)
    full_format = (isempty(format) ? Chemfiles.guess_format(filepath) : format)
    return uppercase(strip(first(split(full_format, '/'))))
end

function write_chemfiles!(topology, filepath, sys, format, correction, atom_inds_arg, excluded_res,
                          write_velocities, write_boundary, calc_topology, append)
    calc_topology && check_atoms_data(sys)
    atom_inds_all_res = (iszero(length(atom_inds_arg)) ? eachindex(sys) : atom_inds_arg)
    if iszero(length(excluded_res))
        atom_inds = atom_inds_all_res
    else
        atom_inds = filter(
            si -> !(sys.atoms_data[si].res_name in excluded_res),
            atom_inds_all_res,
        )
    end

    if calc_topology
        if !all(in(eachindex(sys)), atom_inds)
            throw(ArgumentError("structure writing requires all atom_inds values to " *
                                "be valid indices in the system"))
        end
        atoms_cpu = from_device(sys.atoms)
        format_name = chemfiles_format_name(filepath, format)
        # XYZ has the element in the place of the atom name, CIF and mmCIF have it in the
        #   place of the atom type
        element_as_name = (format_name == "XYZ")
        element_as_type = (format_name in ("CIF", "MMCIF"))
        for si in atom_inds
            atom, atom_data = atoms_cpu[si], sys.atoms_data[si]
            has_element = (atom_data.element != "?")
            name = (element_as_name && has_element ? atom_data.element : atom_data.atom_name)
            type = (element_as_type && has_element ? atom_data.element : atom_data.atom_type)
            at = Chemfiles.Atom(name)
            Chemfiles.set_type!(at, type)
            Chemfiles.set_mass!(at, Float64(ustrip(mass(atom))))
            Chemfiles.set_charge!(at, Float64(charge(atom)))
            Chemfiles.add_atom!(topology, at)
        end
        if !isnothing(sys.topology)
            for (si, sj) in sys.topology.bonded_atoms
                # Only write bonds where both atoms are present
                if si in atom_inds && sj in atom_inds
                    ci = findfirst(isequal(si), atom_inds)
                    cj = findfirst(isequal(sj), atom_inds)
                    # Zero-based indexing
                    Chemfiles.add_bond!(topology, ci - 1, cj - 1)
                end
            end
        end
    end

    frame = Chemfiles.Frame()
    resize!(frame, length(atom_inds))
    Chemfiles.set_topology!(frame, topology)
    if write_boundary
        Chemfiles.set_cell!(frame, Chemfiles.UnitCell(sys.boundary))
    end

    coords_cf = Chemfiles.positions(frame)
    coords = from_device(sys.coords)
    if correction == :pbc
        coords = unwrap_molecules(coords, sys.boundary, sys.topology)
    end
    for (ci, si) in enumerate(atom_inds)
        c = coords[si]
        if unit(eltype(c)) == NoUnits
            c_nounits = c .* 10 # Assume nm
        else
            c_nounits = ustrip.(u"Å", c)
        end
        coords_cf[:, ci] = c_nounits
    end

    if write_velocities
        Chemfiles.add_velocities!(frame)
        velocities_cf = Chemfiles.velocities(frame)
        velocities = from_device(sys.velocities)
        for (ci, si) in enumerate(atom_inds)
            v = velocities[si]
            if unit(eltype(v)) == NoUnits
                v_nounits = v .* 10 # Assume nm / ps
            else
                v_nounits = ustrip.(u"Å * ps^-1", v)
            end
            velocities_cf[:, ci] = v_nounits
        end
    end

    writing_mode = (append ? 'a' : 'w')
    Chemfiles.Trajectory(filepath, writing_mode, format) do trajectory
        write(trajectory, frame)
    end
    return topology
end

"""
    write_structure(filepath, sys; format="", correction=:pbc, atom_inds=[],
                    excluded_res=String[], write_velocities=false, write_boundary=true)

Write the 3D structure of a system to a file.

Uses Chemfiles.jl to write to one of a variety of formats including DCD, XTC, PDB,
CIF, MOL2, SDF, TRR and XYZ.
The full list of file formats can be found in the
[Chemfiles docs](https://chemfiles.org/chemfiles/latest/formats.html#list-of-supported-formats).
By default the format is guessed from the file extension but it can also
be given as a string, e.g. `format="DCD"`.
BioStructures.jl is used to write to the PDB format.

The atom indices to be written can be given as a list or range to `atom_inds`,
with all atoms being written by default.
Residue names to be excluded can be given as `excluded_res`.
Velocities can be written in addition to coordinates by setting
`write_velocities=true`.
Chemfiles does not support writing velocities to all file formats.
The correction to be applied to the molecules is chosen with `correction`.
`:pbc`, the default, keeps molecules whole, whereas `:wrap` wraps all atoms inside
the simulation box regardless of connectivity.

The [`System`](@ref) should have `atoms_data` defined, and `topology` if bonding
information is required.
The file will be overwritten if it already exists.

Not compatible with 2D systems.
The CRYST1 record is not written for infinite boundaries.
"""
function write_structure(filepath, sys; format::AbstractString="", correction::Symbol=:pbc,
                         atom_inds=Int[], excluded_res=(), write_velocities::Bool=false,
                         write_boundary=true)
    check_correction_arg(correction)
    if uppercase(format) == "PDB" || uppercase(splitext(filepath)[2]) == ".PDB"
        # Special case PDB so more residue information can be written
        check_atoms_data(sys)
        open(filepath, "w") do output
            if write_boundary && !has_infinite_boundary(sys.boundary)
                println(output, pdb_cryst1_line(sys.boundary))
            end
            write_pdb_coords(output, sys, correction, atom_inds, excluded_res)
            println(output, "END")
        end
    else
        topology = Chemfiles.Topology()
        write_chemfiles!(topology, filepath, sys, uppercase(format), correction, atom_inds,
                         excluded_res, write_velocities, write_boundary, true, false)
    end
end

"""
    TrajectoryWriter(n_steps, filepath; format="", correction=:pbc, atom_inds=[],
                     excluded_res=String[], write_velocities=false, write_boundary=true,
                     overwrite=false, append_warn=true)

Write 3D structures to a file throughout a simulation.

Uses Chemfiles.jl to write to one of a variety of formats including DCD, XTC, PDB,
CIF, MOL2, SDF, TRR and XYZ.
The full list of file formats can be found in the
[Chemfiles docs](https://chemfiles.org/chemfiles/latest/formats.html#list-of-supported-formats).
By default the format is guessed from the file extension but it can also
be given as a string, e.g. `format="DCD"`.
BioStructures.jl is used to write to the PDB format.

The atom indices to be written can be given as a list or range to `atom_inds`,
with all atoms being written by default.
Residue names to be excluded can be given as `excluded_res`.
Velocities can be written in addition to coordinates by setting
`write_velocities=true`.
Chemfiles does not support writing velocities to all file formats.
The correction to be applied to the molecules is chosen with `correction`.
`:pbc`, the default, keeps molecules whole, whereas `:wrap` wraps all atoms inside
the simulation box regardless of connectivity.

The [`System`](@ref) should have `atoms_data` defined, and `topology` if bonding
information is required.
The file will be appended to, so should be deleted before simulation if it
already exists.
Setting `overwrite=true` deletes the file when the logger is constructed if it
exists, rather than warning and appending to it.
Setting `append_warn=false` appends to an existing file without the warning.

Not compatible with 2D systems.
For the PDB format, the box size for the CRYST1 record is taken from the first
snapshot; different box sizes at later snapshots will not be recorded.
The CRYST1 record is not written for infinite boundaries.

Many formats store coordinates at reduced precision, for example 0.001 Å for PDB, about
0.001 nm for XTC and single precision for DCD.
Energies calculated from frames read back, for example with [`EnsembleSystem`](@ref),
are affected by this, so a full precision format or [`CoordinatesLogger`](@ref) should
be used if that matters.
"""
mutable struct TrajectoryWriter{I, T}
    n_steps::Int
    filepath::String
    format::String
    correction::Symbol
    atom_inds::I # Int[] or range
    excluded_res::Set{String}
    write_velocities::Bool
    write_boundary::Bool
    topology::T
    topology_written::Bool
    structure_n::Int
    append_warn::Bool
end

function TrajectoryWriter(n_steps::Integer, filepath::AbstractString;
                          format::AbstractString="", correction::Symbol=:pbc, atom_inds=Int[],
                          excluded_res=String[], write_velocities::Bool=false,
                          write_boundary::Bool=true, overwrite::Bool=false,
                          append_warn::Bool=true)
    check_correction_arg(correction)
    if isfile(filepath)
        if overwrite
            rm(filepath)
        elseif append_warn
            @warn "TrajectoryWriter created with a file path ($filepath) that already " *
                  "exists, will try to append to this file, use overwrite=true to " *
                  "delete the file instead"
        end
    end
    topology = Chemfiles.Topology() # Added to later when sys is available
    if uppercase(format) == "PDB" || uppercase(splitext(filepath)[2]) == ".PDB"
        format_used = "PDB"
    else
        # Chemfiles can deal with "" format
        format_used = uppercase(format)
    end
    return TrajectoryWriter(n_steps, filepath, format_used, correction, atom_inds,
                    Set(excluded_res), write_velocities, write_boundary, topology,
                    false, 0, append_warn)
end

Base.deepcopy_internal(tw::TrajectoryWriter, dict::IdDict) = deepcopy_registered(tw, dict)

# A copy writes to the same file as the original, so it appends without the warning. It goes
#   through the positional constructor, so the file is never deleted as with overwrite=true.
function Base.deepcopy(tw::TrajectoryWriter)
    return TrajectoryWriter(
        tw.n_steps,
        tw.filepath,
        tw.format,
        tw.correction,
        deepcopy(tw.atom_inds),
        copy(tw.excluded_res),
        tw.write_velocities,
        tw.write_boundary,
        Chemfiles.Topology(),
        false,
        0,
        false,
    )
end

# The logger a worker process uses for a replica. Writers are rebuilt on the workers at every
#   call and keep appending to their own file, so the file is never deleted and the append
#   warning is not repeated.
worker_logger(logger) = logger

function worker_logger(logger::TrajectoryWriter)
    return TrajectoryWriter(logger.n_steps, logger.filepath; logger.format, logger.correction,
                            logger.atom_inds, logger.excluded_res, logger.write_velocities,
                            logger.write_boundary, overwrite=false, append_warn=false)
end

function Base.show(io::IO, tw::TrajectoryWriter)
    print(io, "TrajectoryWriter with n_steps ", tw.n_steps, ", filepath \"", tw.filepath,
          "\", correction ", tw.correction, ", ", tw.structure_n, " frames written")
end

logger_may_log_on_step(logger::TrajectoryWriter, step_n::Integer) =
                                                            (step_n % logger.n_steps) == 0

function log_property!(logger::TrajectoryWriter, sys::System, neighbors=nothing,
                       step_n::Integer=0, buffers=nothing; kwargs...)
    if step_n % logger.n_steps == 0
        logger.structure_n += 1
        if logger.format == "PDB"
            # Special case PDB so more residue information can be written
            check_atoms_data(sys)
            open(logger.filepath, "a") do output
                if logger.write_boundary && logger.structure_n == 1 &&
                            !has_infinite_boundary(sys.boundary)
                    println(output, pdb_cryst1_line(sys.boundary))
                end
                println(output, "MODEL     ", lpad(logger.structure_n, 4))
                write_pdb_coords(output, sys, logger.correction, logger.atom_inds,
                                 logger.excluded_res)
                println(output, "ENDMDL")
            end
        else
            write_chemfiles!(logger.topology, logger.filepath, sys, logger.format,
                             logger.correction, logger.atom_inds, logger.excluded_res,
                             logger.write_velocities, logger.write_boundary,
                             !logger.topology_written, true)
            if !logger.topology_written
                logger.topology_written = true
            end
        end
    end
end

function validate_replica_loggers(replica_loggers; name::AbstractString="replica_loggers")
    seen_loggers = Tuple{Any, Int}[]
    seen_paths = Dict{String, Int}()
    for (replica_i, loggers) in pairs(replica_loggers)
        for logger in values(loggers)
            if !isbitstype(typeof(logger))
                for (seen_logger, prev_i) in seen_loggers
                    if logger === seen_logger && prev_i != replica_i
                        throw(ArgumentError("$(name) cannot reuse the same " *
                                            "stateful logger object across replicas"))
                    end
                end
                push!(seen_loggers, (logger, replica_i))
            end
            if logger isa TrajectoryWriter
                filepath = abspath(logger.filepath)
                prev_i = get(seen_paths, filepath, nothing)
                if !isnothing(prev_i) && prev_i != replica_i
                    throw(ArgumentError("$(name) cannot contain multiple " *
                                        "TrajectoryWriters with the same filepath ($filepath)"))
                end
                seen_paths[filepath] = replica_i
            end
        end
    end
    return nothing
end

@doc raw"""
    TimeCorrelationLogger(observableA::Function, observableB::Function,
                            TA::DataType, TB::DataType,
                            observable_length::Integer, n_correlation::Integer)

A time correlation logger.

Estimates statistical correlations of normalized form
```math
C(t)=\frac{\langle A_t\cdot B_0\rangle -\langle A\rangle\cdot \langle B\rangle}{\sqrt{\langle |A|^2\rangle\langle |B|^2\rangle}}
```
or unnormalized form
```math
C(t)=\langle A_t\cdot B_0\rangle -\langle A \rangle\cdot \langle B\rangle
```
These can be used to estimate statistical error, or to compute transport
coefficients from Green-Kubo type formulas.
*A* and *B* are observables, functions of the form
`observable(sys::System, neighbors, step_n, buffers; n_threads::Integer)`.
The return values of *A* and *B* can be of scalar or vector type (including
`Vector{SVector{...}}`, like positions or velocities) and must implement `dot`.

`n_correlation` should typically be chosen so that
`dt * n_correlation > t_corr`, where `dt` is the simulation timestep and
`t_corr` is the decorrelation time for the considered system and observables.
For the purpose of numerical stability, the logger internally records sums
instead of running averages.
The normalized and unnormalized form of the correlation function can be
retrieved through `values(logger::TimeCorrelationLogger; normalize::Bool)`.

# Arguments
- `observableA::Function`: the function corresponding to observable A.
- `observableB::Function`: the function corresponding to observable B.
- `TA::DataType`: the type returned by `observableA`, supporting `zero(TA)`.
- `TB::DataType`: the type returned by `observableB`, supporting `zero(TB)`.
- `observable_length::Integer`: the length of the observables if they are
    vectors, or `1` if they are scalar-valued.
- `n_correlation::Integer`: the length of the computed correlation vector.
"""
mutable struct TimeCorrelationLogger{T_A, T_A2, T_B, T_B2, T_AB, TF_A, TF_B}
    observableA::TF_A
    observableB::TF_B
    n_correlation::Int
    history_B::CircularBuffer{T_B}
    sum_offset_products::Vector{T_AB}
    n_timesteps::Int
    sum_A::T_A
    sum_B::T_B
    sum_sq_A::T_A2
    sum_sq_B::T_B2
end

function TimeCorrelationLogger(observableA::TF_A, observableB::TF_B,
                                TA::DataType, TB::DataType,
                                observable_length::Integer,
                                n_correlation::Integer) where {TF_A, TF_B}
    ini_sum_A = (observable_length > 1) ? zeros(TA, observable_length) : zero(TA)
    ini_sum_B = (observable_length > 1) ? zeros(TB, observable_length) : zero(TB)

    ini_sum_sq_A = dot(ini_sum_A, ini_sum_A)
    ini_sum_sq_B = dot(ini_sum_B, ini_sum_B)

    T_A = typeof(ini_sum_A)
    T_A2 = typeof(ini_sum_sq_A)

    T_B = typeof(ini_sum_B)
    T_B2 = typeof(ini_sum_sq_B)

    T_AB = typeof(dot(zero(TA), zero(TB)))

    return TimeCorrelationLogger{T_A, T_A2, T_B, T_B2, T_AB, TF_A, TF_B}(
        observableA, observableB, n_correlation, CircularBuffer{T_B}(n_correlation),
        zeros(T_AB, n_correlation), 0, ini_sum_A, ini_sum_B,
        ini_sum_sq_A, ini_sum_sq_B,
    )
end

function Base.show(io::IO, tcl::TimeCorrelationLogger)
    print(io, "TimeCorrelationLogger with n_correlation ", tcl.n_correlation,
            " and ", tcl.n_timesteps, " samples collected for observables ",
            tcl.observableA, " and ", tcl.observableB)
end

"""
    AutoCorrelationLogger(observable::Function, TA::DataType,
                            observable_length::Integer, n_correlation::Integer)

An autocorrelation logger, equivalent to a [`TimeCorrelationLogger`](@ref) in the case
that `observableA == observableB`.
"""
function AutoCorrelationLogger(observable, TA, observable_length::Integer,
                                n_correlation::Integer)
    return TimeCorrelationLogger(observable, observable, TA, TA,
                                    observable_length, n_correlation)
end

function Base.show(io::IO, tcl::TimeCorrelationLogger{TA, TA2, TA, TA2, TAB, TFA, TFA}) where {TA, TA2, TAB, TFA}
    print(io, "AutoCorrelationLogger with n_correlation ", tcl.n_correlation,
            " and ", tcl.n_timesteps, " samples collected for observable ",
            tcl.observableA)
end

function log_property!(logger::TimeCorrelationLogger, s::System, neighbors=nothing,
                        step_n::Integer=0, buffers=nothing;
                        n_threads::Integer=Threads.nthreads(), kwargs...)
    A = logger.observableA(s, neighbors, step_n, buffers; n_threads=n_threads, kwargs...)
    if logger.observableA != logger.observableB
        B = logger.observableB(s, neighbors, step_n, buffers; n_threads=n_threads, kwargs...)
    else
        B = A
    end

    logger.n_timesteps += 1

    # Update history list
    # Values of B older than `n_correlation` steps are overwritten
    # See DataStructures.jl `CircularBuffer`
    # Arrays are copied since they may be the system's own arrays, e.g. the velocities
    push!(logger.history_B, B isa AbstractArray ? copy(B) : B)

    # Update running sums
    # Numerically stable method sums and computes averages at output time
    logger.sum_A += A
    logger.sum_B += B

    logger.sum_sq_A += dot(A, A)
    logger.sum_sq_B += dot(B, B)

    # Pair the new A with each stored B, so that every pair of samples less than
    #   n_correlation steps apart is counted once, with B at the earlier step
    buff_length = length(logger.history_B)

    if n_threads > 1
        chunk_size = ceil(Int, buff_length / n_threads)
        ix_ranges = [i:min(i + chunk_size - 1, buff_length) for i in 1:chunk_size:buff_length]
        Threads.@threads for ixs in ix_ranges
            for i in ixs
                logger.sum_offset_products[i] += dot(A, logger.history_B[buff_length - i + 1])
            end
        end
    else
        for i in 1:buff_length
            logger.sum_offset_products[i] += dot(A, logger.history_B[buff_length - i + 1])
        end
    end
end

function Base.values(logger::TimeCorrelationLogger; normalize::Bool=true)
    n_samps = logger.n_timesteps
    C = zero(logger.sum_offset_products)
    C_bar = dot(logger.sum_A / n_samps, logger.sum_B / n_samps)
    for i in 1:logger.n_correlation
        C[i] = logger.sum_offset_products[i] / (n_samps - i + 1)
    end
    C .-= C_bar
    if normalize
        denom = sqrt(logger.sum_sq_A * logger.sum_sq_B) / n_samps
        return C / denom
    else
        return C
    end
end

"""
    AverageObservableLogger(observable::Function, T::DataType, n_steps::Integer;
                            n_blocks::Integer=1024)

A logger that periodically records observations of a system and keeps a running
empirical average.

While [`GeneralObservableLogger`](@ref) holds a full record of observations,
[`AverageObservableLogger`](@ref) does not.
In addition, calling `values(logger::AverageObservableLogger; std::Bool=true)`
returns two values: the current running average, and an estimate of the standard
deviation for this average based on the block averaging method described in
[Flyvbjerg and Petersen 1989](https://doi.org/10.1063/1.457480).

# Arguments
- `observable::Function`: the observable whose mean is recorded, must support
    the method `observable(s::System, neighbors, step_n, buffers; n_threads::Integer)`.
- `T::DataType`: the type returned by `observable`.
- `n_steps::Integer`: number of simulation steps between observations.
- `n_blocks::Integer=1024`: the number of blocks used in the block averaging
    method, should be an even number.
"""
mutable struct AverageObservableLogger{T, F}
    observable::F
    n_steps::Int
    n_blocks::Int
    current_block_size::Int
    block_averages::Vector{T}
    current_block::Vector{T}
end

function AverageObservableLogger(observable::Function, T::DataType, n_steps::Integer;
                                    n_blocks::Integer=1024)
    return AverageObservableLogger{T, typeof(observable)}(observable, n_steps, n_blocks, 1, T[], T[])
end

function Base.values(aol::AverageObservableLogger; std::Bool=true)
    # Could add some logic to use the samples in the hanging block
    avg = mean(aol.block_averages)
    variance = var(aol.block_averages) / length(aol.block_averages)
    if std
        return (avg, sqrt(variance))
    else
        return avg
    end
end

logger_may_log_on_step(aol::AverageObservableLogger, step_n::Integer) =
                                                            (step_n % aol.n_steps) == 0

function log_property!(aol::AverageObservableLogger{T}, s::System, neighbors=nothing,
                        step_n::Integer=0, buffers=nothing;
                        n_threads::Integer=Threads.nthreads(), kwargs...) where T
    if (step_n % aol.n_steps) == 0
        obs = aol.observable(s, neighbors, step_n, buffers; n_threads=n_threads, kwargs...)
        push!(aol.current_block, obs)

        if length(aol.current_block) == aol.current_block_size
            # Current block is full
            push!(aol.block_averages, mean(aol.current_block))
            aol.current_block = T[]
        end

        if length(aol.block_averages) == aol.n_blocks
            # Block averages buffer is full
            aol.block_averages = T[(avg1 + avg2) / 2 for (avg1, avg2) in zip(aol.block_averages[1:2:end], aol.block_averages[2:2:end])]
            aol.current_block_size = aol.current_block_size * 2
        end
    end
end

function Base.show(io::IO, aol::AverageObservableLogger)
    print(io, "AverageObservableLogger with n_steps ", aol.n_steps, ", ",
            aol.current_block_size * length(aol.block_averages),
            " samples collected for observable ", aol.observable)
end

function logger_virial_interval(logger::AverageObservableLogger{<:Any, <:VirialLoggerObservable})
    return logger.n_steps
end

function logger_pressure_interval(logger::AverageObservableLogger{<:Any, <:PressureLoggerObservable})
    return logger.n_steps
end

"""
    ReplicaExchangeLogger(n_replicas)
    ReplicaExchangeLogger(T, n_replicas)

A logger that records exchanges in a replica exchange simulation.

The logged quantities include the number of exchange attempts (`n_attempts`),
number of successful exchanges (`n_exchanges`), exchanged replica indices (`indices`),
exchange steps (`steps`) and the value of Δ i.e. the argument of Metropolis rate for
the exchanges (`deltas`).
"""
mutable struct ReplicaExchangeLogger{T}
    n_replicas::Int
    n_attempts::Int
    n_exchanges::Int
    indices::Vector{Tuple{Int, Int}}
    replica_indices::Vector{Vector{Int}}
    steps::Vector{Int}
    deltas::Vector{T}
    end_step::Int
end

function ReplicaExchangeLogger(T::DataType, n_replicas::Integer)
    return ReplicaExchangeLogger{T}(n_replicas, 0, 0, Tuple{Int, Int}[], Vector{Int}[], Int[], T[], 0)
end

ReplicaExchangeLogger(n_replicas::Integer) = ReplicaExchangeLogger(Float64, n_replicas)

function log_exchange!(rexl::ReplicaExchangeLogger,
                       sys::ReplicaSystem,
                       neighbors=nothing,
                       step_n::Integer=0,
                       buffers=nothing;
                       indices=nothing,
                       delta=nothing,
                       n_threads::Integer=Threads.nthreads(),
                       kwargs...)
    if !isnothing(indices)
        push!(rexl.indices, indices)
        push!(rexl.steps, step_n)
        push!(rexl.deltas, delta)
        rexl.n_exchanges += 1
    else
        push!(rexl.replica_indices, deepcopy(sys.state_indices))
    end
end

function finish_logs!(rexl::ReplicaExchangeLogger;
                      n_steps::Integer=0,
                      n_attempts::Integer=0,
                      end_step=nothing)
    rexl.end_step = isnothing(end_step) ? rexl.end_step + n_steps : Int(end_step)
    rexl.n_attempts += n_attempts
end

@doc raw"""
    MonteCarloLogger(T=Float64)

A logger that records acceptances in a Monte Carlo simulation.

The logged quantities include the number of trial moves (`n_trials`),
the number of successful acceptances (`n_accept`), an array named `energy_rates` which stores
the value of ``\frac{E}{k_B T}`` i.e. the argument of the Boltzmann factor for the states,
and a `BitVector` named `state_changed` that stores whether a new state was accepted for the
logged step.
"""
mutable struct MonteCarloLogger{T}
    n_trials::Int
    n_accept::Int
    energy_rates::Vector{T}
    state_changed::BitVector
end

MonteCarloLogger(T::DataType=Float64) = MonteCarloLogger{T}(0, 0, T[], BitVector())

function log_property!(mcl::MonteCarloLogger{T},
                        sys::System,
                        neighbors=nothing,
                        step_n::Integer=0,
                        buffers=nothing;
                        success::Bool,
                        energy_rate::T,
                        kwargs...) where T
    mcl.n_trials += 1
    if success
        mcl.n_accept += 1
    end
    push!(mcl.state_changed, success)
    push!(mcl.energy_rates, energy_rate)
end
