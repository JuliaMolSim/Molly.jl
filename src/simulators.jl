# Different ways to simulate molecules

export
    SteepestDescentMinimizer,
    simulate!,
    FIREMinimizer,
    LBFGSMinimizer,
    VelocityVerlet,
    DPDVelocityVerlet,
    Verlet,
    StormerVerlet,
    Langevin,
    LangevinSplitting,
    OverdampedLangevin,
    NoseHoover,
    MTSIntegrator,
    MTSLangevinIntegrator,
    ReplicaExchangeMD,
    simulate_remd!,
    MetropolisMonteCarlo

@public shortcut_sim,
    NaNSimulationError,
    remd_exchange!,
    random_uniform_translation!,
    random_normal_translation!

"""
    shortcut_sim(shortcut, sys, buffers, neighbors, step_n; kwargs...)

Determine whether to stop the simulation at a given simulation step.

To provide a custom shortcut criteria, define a struct and a method for this function
that dispatches on the struct as the first argument.
"""
shortcut_sim(::Nothing, args...; kwargs...) = false

calc_n_steps(n_steps::Integer, dt) = n_steps

function calc_n_steps(sim_time::Number, dt)
    if dimension(sim_time) != dimension(dt)
        throw(ArgumentError("simulation time ($sim_time) and simulator time step ($dt) " *
                            "must have the same dimension, you may have meant to pass an " *
                            "integer number of steps instead of a non-integer time step"))
    end
    return Int(cld(sim_time, dt))
end

function check_simulate_inputs(init_step::Integer, run_loggers, strictness)
    if init_step < 0
        throw(ArgumentError("init_step must be non-negative, found $init_step"))
    end
    check_run_loggers(run_loggers)
    check_strictness(strictness)
end

function default_show_progress()
    if haskey(ENV, "MOLLY_SHOW_PROGRESS")
        return parse(Bool, lowercase(ENV["MOLLY_SHOW_PROGRESS"]))
    else
        # true in interactive contexts, false otherwise
        return isdefined(Base, :active_repl) || isdefined(Main, :IJulia) ||
                                                        isdefined(Main, :PlutoRunner)
    end
end

function setup_progress(n_steps, show_progress)
    if show_progress
        return Progress(
            n_steps;
            enabled=true,
            showspeed=true,
            desc="Simulating: ",
            color=:green,
            barglyphs=BarGlyphs('|', '█', ['▁', '▂', '▃', '▄', '▅', '▆', '▇'], ' ', '|'),
        )
    else
        return nothing
    end
end

function setup_progress_minimizer(threshold, show_progress)
    if show_progress
        return ProgressThresh(
            threshold;
            enabled=true,
            showspeed=true,
            desc="Minimizing:",
            color=:green,
        )
    else
        return nothing
    end
end

# Marked as inactive for Enzyme
next_nograd!(progress) = next!(progress)
next_nograd!(::Nothing) = nothing
update_nograd!(progress, val) = ProgressMeter.update!(progress, val)
update_nograd!(::Nothing, val) = nothing

"""
    NaNSimulationError(msg)

An error when a `NaN` is encountered during a simulation or setup.
"""
struct NaNSimulationError <: Exception
    msg::String
end

Base.showerror(io::IO, e::NaNSimulationError) = print(io, "NaNSimulationError: ", e.msg)

default_check_nans(sys, sim) = true
default_check_nans(::System{<:Any, <:AbstractGPUArray}, sim) = false

# Whether an integrator fuses its updates of the coordinates and velocities into fewer
#   kernels, which is done on the GPU where each kernel launch costs as much host time as
#   a small kernel takes to run. The fused kernels have no Enzyme rules.
fuse_integrator_steps(sys) = false
fuse_integrator_steps(sys::System{<:Any, <:AbstractGPUArray}) = !sys.grad_safe

#=
Add the accelerations from `forces` times `dt` to the velocities. With `store_accels` the
accelerations are kept in `accels`, found from `forces` first if `update_accels`, and
otherwise the velocities are updated from the forces in one kernel, see
`velocity_force_step!`, which is used when the integrator steps are fused and the
accelerations are not checked. The results are the same.
=#
function kick_velocities!(vels, accels, forces, masses, dt, store_accels::Bool,
                          update_accels::Bool=true)
    if store_accels
        if update_accels
            accels .= calc_accels.(forces, masses)
        end
        vels .+= accels .* dt
    else
        velocity_force_step!(vels, forces, masses, dt)
    end
    return vels
end

# `coords .+= vels .* dt` then wrapping the coordinates into the box, in one kernel with
#   `fused`, see `drift_step!`
function drift_wrap!(sys, dt, fused::Bool)
    if fused
        drift_step!(sys.coords, sys.velocities, nothing, nothing, dt, sys.boundary,
                    Val(false))
    else
        sys.coords .+= sys.velocities .* dt
        sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    end
    return sys
end

#=
Move the coordinates by the velocities over `dt`, apply the position constraints with the
velocity correction if there are any, using the constraint storage `coord_storage` and
`vel_storage`, and wrap the coordinates into the box. With `fused`, see
`fuse_integrator_steps`, the updates other than the constraints are one or two kernels,
see `drift_step!`, with the same results.
=#
function drift_constrain_wrap!(sys, coord_storage, vel_storage, dt, fused::Bool; context,
                               n_threads::Integer, strictness)
    using_constraints = (length(sys.constraints) > 0)
    if fused && using_constraints
        drift_step!(sys.coords, sys.velocities, coord_storage, vel_storage, dt, sys.boundary,
                    Val(true))
        # Also wraps the coordinates
        apply_position_constraints_wrap!(sys, coord_storage, vel_storage, dt;
                                         context=context, n_threads=n_threads,
                                         strictness=strictness)
    elseif using_constraints
        coord_storage .= sys.coords
        sys.coords .+= sys.velocities .* dt
        apply_position_constraints!(sys, coord_storage, vel_storage, dt; context=context,
                                    n_threads=n_threads, strictness=strictness)
        sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    else
        drift_wrap!(sys, dt, fused)
    end
    return sys
end

isnan_svec(sv) = any(isnan, sv)
isnan_svec_array(svs) = any(isnan_svec, svs) # On CPU this is faster than AcceleratedKernels
isnan_svec_array(svs::AbstractGPUArray) = AcceleratedKernels.any(isnan_svec, svs)

function check_array_nans(svec_arrays, labels, step_n)
    if length(svec_arrays) != length(labels)
        throw(ArgumentError("check_array_nans should be given the same number of arrays " *
                            "($(length(svec_arrays))) as labels ($(length(labels)))"))
    end
    if any(isnan_svec_array, svec_arrays)
        err_msg = "NaNs found at the end of step $step_n:"
        for (svec_array, label) in zip(svec_arrays, labels)
            c = count(isnan_svec, svec_array)
            err_msg *= "\n    $label - $c out of $(length(svec_array)) contain a NaN"
            if c > 0
                # Only the first few indices, the full list is unreadable for many NaNs
                idx = findall(isnan_svec, from_device(svec_array))
                err_msg *= "\n    indices: $(join(first(idx, 10), ", "))" * (c > 10 ? " and more" : "")
            end
        end
        throw(NaNSimulationError(err_msg))
    end
end

function virial_schedule_from_steps(steps)
    isempty(steps) && return false, Inf
    smin = minimum(steps)
    for s in steps
        if s % smin != 0
            throw(ArgumentError("incompatible virial step interval $steps, all must be " *
                                "multiples of the minimum interval $smin"))
        end
    end
    return true, smin
end

function needs_virial_schedule(coupling, loggers, run_loggers)
    steps = Int[]
    coupling_needs_virial, coupling_steps = needs_virial_schedule(coupling)
    if coupling_needs_virial
        push!(steps, coupling_steps)
    end
    if run_loggers != false
        for logger in loggers
            logger_steps = logger_virial_interval(logger)
            if !isinf(logger_steps)
                push!(steps, logger_steps)
            end
        end
    end
    return virial_schedule_from_steps(steps)
end

function needs_virial_on_step(needs_virial::Bool, steps, step_n::Integer)
    return needs_virial && (step_n % steps == 0)
end

may_recompute_forces_after_coupling(coupler) = true
may_recompute_forces_after_coupling(::Nothing) = false
may_recompute_forces_after_coupling(couplers::Union{Tuple, NamedTuple}) =
    any(may_recompute_forces_after_coupling, couplers)

function coupling_may_recompute_on_step(coupler, step_n::Integer)
    may_recompute_forces_after_coupling(coupler) || return false
    if hasproperty(coupler, :n_steps)
        return step_n % getproperty(coupler, :n_steps) == 0
    end
    return true
end

coupling_may_recompute_on_step(couplers::Union{Tuple, NamedTuple}, step_n::Integer) =
    any(coupler -> coupling_may_recompute_on_step(coupler, step_n), couplers)
coupling_may_recompute_on_step(::Nothing, step_n::Integer) = false

function save_pre_coupling_virial_for_loggers!(buffers, sys, coupling, step_n::Integer,
                                               pressure_kin_tensor, run_loggers)
    coupling_may_recompute_on_step(coupling, step_n) || return buffers
    length(sys.constraints) > 0 || return buffers
    has_total_virial(buffers, step_n) || return buffers
    virial_logger_due_on_step(values(sys.loggers), step_n, run_loggers) || return buffers

    save_pre_coupling_virial!(buffers, step_n)
    if pressure_logger_due_on_step(values(sys.loggers), step_n, run_loggers)
        save_pre_coupling_pressure!(buffers, sys, step_n, pressure_kin_tensor)
    end
    return buffers
end

function compute_initial_total_virial!(buffers, sys, neighbors, step_n::Integer;
                                       n_threads::Integer=Threads.nthreads(),
                                       strictness=default_strictness(), kwargs...)
    fs = zero_forces(sys)
    forces!(fs, sys, neighbors, step_n, buffers, Val(true); n_threads=n_threads,
            strictness=strictness, kwargs...)
    accels = calc_accels.(fs, masses(sys))
    merge_initial_constraint_virial!(buffers, sys, step_n, true, accels; n_threads=n_threads,
                                     strictness=strictness)
    return fs, buffers
end

function recompute_forces_after_coupling!(forces_out, sys, neighbors, buffers, step_n::Integer,
                                          needs_virial::Bool, n_threads::Integer, strictness)
    needs_current_virial = needs_virial && length(sys.constraints) == 0
    forces!(forces_out, sys, neighbors, step_n, buffers, Val(needs_current_virial);
            n_threads=n_threads, strictness=strictness)
    return forces_out
end

# The specific interaction lists to use during minimization, with constraints replaced
#   by harmonic bonds since constraints are not applied during minimization
@inline function minimizer_specific_inter_lists(sys, constraint_bond_constant, strictness)
    if length(sys.constraints) > 0
        if isnothing(constraint_bond_constant)
            err_str = "System has constraints but constraint_bond_constant is nothing, " *
                      "constraints will be ignored"
            report_issue(err_str, strictness)
            return sys.specific_inter_lists
        else
            constraint_bonds = constraints_to_bonds(sys, constraint_bond_constant)
            if length(constraint_bonds) > 0
                return (sys.specific_inter_lists..., constraint_bonds)
            else
                return sys.specific_inter_lists
            end
        end
    else
        return sys.specific_inter_lists
    end
end

# Whether a minimizer needs the potential energy of each step for something other
#   than the algorithm itself
minimizer_logs_energy(log_stream, loggers) = !(log_stream isa Base.DevNull) ||
                                             !logger_collection_empty(loggers)

sum_dot(a, b) = sum(i -> dot(a[i], b[i]), eachindex(a, b))
sum_dot(a::AbstractGPUArray, b) = mapreduce(dot, +, a, b)

# The minimizers never need the virial, so Val(needs_virial) is a compile time constant
# and forces!/potential_energy are specialised and inlined into simulate!. Enzyme's type
# analysis then fails, so we add a function barrier.
@noinline function minimizer_forces!(F, sys, neighbors, step_n::Integer, buffers, sis,
                                     n_threads::Integer, strictness)
    forces!(F, sys, neighbors, step_n, buffers, Val(false); n_threads=n_threads,
            specific_inter_lists=sis, strictness=strictness)
    return F
end

@noinline function minimizer_potential_energy(sys, neighbors, step_n::Integer, buffers, sis,
                                              n_threads::Integer, strictness)
    return potential_energy(sys, neighbors, step_n, buffers; n_threads=n_threads,
                            specific_inter_lists=sis, strictness=strictness)
end

"""
    SteepestDescentMinimizer(; <keyword arguments>)

Steepest descent energy minimization.

# Arguments
- `step_size::D=0.01u"nm"`: the initial maximum displacement.
- `max_steps::Int=1_000`: the maximum number of steps.
- `tol::F=1_000.0u"kJ * mol^-1 * nm^-1"`: the maximum force below which to
    finish minimization.
- `constraint_bond_constant::K=500_000.0u"kJ * mol^-1 * nm^-2"`: the force constant
    for the harmonic bonds that are used instead of constraints during
    minimisation. Set to `nothing` to not use harmonic bonds and ignore
    constraints. Unused if the system does not have constraints.
- `log_stream::L=devnull`: stream to print minimization progress to.
"""
@kwdef struct SteepestDescentMinimizer{D, F, K, L}
    step_size::D = 0.01u"nm"
    max_steps::Int = 1_000
    tol::F = 1_000.0u"kJ * mol^-1 * nm^-1"
    constraint_bond_constant::K = 500_000.0u"kJ * mol^-1 * nm^-2"
    log_stream::L = devnull
end

"""
    simulate!(system, simulator, n_steps::Integer; <keyword arguments>)
    simulate!(system, simulator, sim_time; <keyword arguments>)
    simulate!(system, simulator; <keyword arguments>)
    simulate!(awh_sim::AWHSimulation, n_steps; <keyword arguments>)
    simulate!(tss_sim::TSSSimulation; <keyword arguments>)

Run a simulation on a system according to the rules of the given simulator.

For simulators that run for a given period of time, the third argument can either be an
`Integer` number of steps or a simulation time (e.g. `10.0u"ns"` or `10.0` if not using units).
Energy minimizers such as [`SteepestDescentMinimizer`](@ref) do not take a third argument.
Custom simulators should implement this function.
For a [`ReplicaSystem`](@ref) and [`ReplicaExchangeMD`](@ref) this calls
[`simulate_remd!`](@ref).

# Arguments
- `n_threads=Threads.nthreads()`: the number of threads to run the simulation on, only
    relevant when running on CPU.
- `run_loggers`: whether to run the loggers during the simulation. Can be `true`, `false`
    or `:skipstart`, in which case the loggers are not run before the first step. `run_loggers`
    is `true` by default except for the energy minimizers, where it is `false`.
- `shortcut=nothing`: when to stop the simulation early. A struct with a
    [`Molly.shortcut_sim`](@ref) method defined can be provided.
    `Molly.shortcut_sim(shortcut, sys, buffers, neighbors, step_n; kwargs...)` is checked at the
    end of each step and stops the simulation if it returns `true`. Unused for REMD simulations.
- `init_step=0`: the step number before the first step is taken, useful for time-dependent
    potentials.
- `show_progress`: whether to show a progress bar for the simulation. `true` by default in
    the REPL/IJulia/Pluto, otherwise `false` by default. Can be set globally with the
    environmental variable `MOLLY_SHOW_PROGRESS`.
- `check_nans`: whether to check each step for NaNs and print a useful error message.
    `true` by default on CPU, `false` by default on GPU as it slows down simulation.
- `gpu_graphs=false`: whether to replay the integrator and constraint kernels as GPU
    graphs, which takes less time on the host than launching them one by one and helps
    small systems. Only used by [`VelocityVerlet`](@ref) and [`Langevin`](@ref) on CUDA,
    with [`SETTLE`](@ref) and [`LINCS`](@ref) constraints or none, and without NaN checks;
    a warning says when they are not used. Other simulators do not accept this keyword.
    Short runs launch the kernels one by one, as do runs in which the box changes more
    often than capturing the graphs again pays off, such as with a barostat acting every
    few steps.
    `:check` also runs the kernels one by one at each step and throws an error if the
    graphs give other coordinates or velocities, which is slow and meant for checking that
    custom code works with graphs. It compares only the coordinates and velocities, and
    running the kernels again redoes host work that the graph leaves out, so it does not
    find missing host work or changes to other data on the device.
- `rng=Random.default_rng()`: the random number generator used for the simulation. Setting
    this allows reproducible stochastic simulations.
- `strictness=:warn`: determines behavior when encountering possible problems,
    options are `:warn` to emit warnings, `:nowarn` to suppress warnings or
    `:error` to error.

Alternatively, run an AWH simulation for a given number of molecular dynamics steps.
The total number of AWH iterations is determined by dividing `n_steps` by the
`n_md_steps` given to the [`AWHSimulation`](@ref).

Alternatively, run the cycles of a [`TSSSimulation`](@ref).
`replica_rngs` supplies one RNG stream per replica, otherwise each replica RNG is reseeded
from `rng`. `replica_parallel` can be `:serial`, `:threads` to run the replicas on separate
threads (CPU only), or `:auto` to use threads on CPU when there are multiple replicas and
threads.
"""
@inline function simulate!(sys::System{<:Any, <:Any, T},
                           sim::SteepestDescentMinimizer;
                           n_threads::Integer=Threads.nthreads(),
                           run_loggers=false,
                           shortcut=nothing,
                           init_step::Integer=0,
                           show_progress=default_show_progress(),
                           check_nans=default_check_nans(sys, sim),
                           rng=Random.default_rng(),
                           strictness=default_strictness()) where T
    # @inline needed to avoid Enzyme error
    check_simulate_inputs(init_step, run_loggers, strictness)
    sis = minimizer_specific_inter_lists(sys, sim.constraint_bond_constant, strictness)

    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    place_virtual_sites!(sys; n_threads=n_threads)
    neighbors = find_neighbors(sys, sys.neighbor_finder, nothing, init_step, true;
                               n_threads=n_threads)
    buffers = init_buffers!(sys, n_threads)
    E = minimizer_potential_energy(sys, neighbors, init_step, buffers, sis, n_threads,
                                   strictness)
    apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true; n_threads=n_threads,
                   strictness=strictness, current_potential_energy=E)
    println(sim.log_stream, "Step ", init_step, " - potential energy ", E,
            " - max force N/A - N/A")
    hn = T(sim.step_size)
    coords_copy = zero(sys.coords)
    F = zero_forces(sys)
    check_nan_labels = ("coordinates", "forces")
    check_nans && check_array_nans((sys.coords, F), check_nan_labels, init_step)

    progress = setup_progress_minimizer(ustrip(sim.tol), show_progress)
    for step_n in (init_step + 1):(init_step + sim.max_steps)
        minimizer_forces!(F, sys, neighbors, step_n, buffers, sis, n_threads, strictness)
        # The forces correspond to the current coordinates, so checking convergence before
        #   the step means that the returned coordinates satisfy the tolerance
        max_force = maximum(norm, F)
        if max_force < sim.tol
            println(sim.log_stream, "Step ", step_n, " - potential energy ", E,
                    " - max force ", max_force, " - converged")
            break
        end

        trial_states = map(save_trial_state, values(sys.general_inters))
        coords_copy .= sys.coords
        sys.coords .+= hn .* F ./ max_force
        sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
        place_virtual_sites!(sys; n_threads=n_threads)

        neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                                    n_threads=n_threads)
        E_trial = minimizer_potential_energy(sys, neighbors, step_n, buffers, sis,
                                             n_threads, strictness)
        if E_trial < E
            hn = 6 * hn / 5
            E = E_trial
            println(sim.log_stream, "Step ", step_n, " - potential energy ",
                    E_trial, " - max force ", max_force, " - accepted")
        else
            sys.coords .= coords_copy
            # The list given may be a trial list built in the buffers of the previous one
            neighbors = refind_neighbors(sys, neighbors, step_n; n_threads=n_threads)
            for (inter, snapshot) in zip(values(sys.general_inters), trial_states)
                restore_trial_state!(sys, inter, snapshot)
            end
            hn = hn / 5
            println(sim.log_stream, "Step ", step_n, " - potential energy ",
                    E_trial, " - max force ", max_force, " - rejected")
        end

        apply_loggers!(sys, neighbors, step_n, buffers, run_loggers; n_threads=n_threads,
                       strictness=strictness, current_potential_energy=E, specific_inter_lists=sis)

        check_nans && check_array_nans((sys.coords, F), check_nan_labels, step_n)
        if shortcut_sim(shortcut, sys, buffers, neighbors, step_n; n_threads=n_threads,
                        current_potential_energy=E)
            break
        end
        update_nograd!(progress, ustrip(max_force))
    end
    return sys
end

"""
    FIREMinimizer(; <keyword arguments>)

Energy minimization using the fast inertial relaxation engine (FIRE).

Molecular dynamics is run with an adaptive time step, with the velocity mixed
towards the force direction when the system moves downhill and reset to zero when
it moves uphill, as described in
[Bitzek et al. 2006](https://doi.org/10.1103/PhysRevLett.97.170201).
Internal velocities starting from zero are used, so the velocities of the system
are not modified.

The potential energy is not required by the algorithm, so it is only calculated
when `log_stream` is set or the system has loggers, in which case loggers
requiring the potential energy calculate it themselves.

# Arguments
- `dt::D=0.001u"ps"`: the initial time step.
- `dt_max::DM=0.01u"ps"`: the maximum time step.
- `max_steps::Integer=1_000`: the maximum number of steps.
- `tol::F=1_000.0u"kJ * mol^-1 * nm^-1"`: the maximum force below which to
    finish minimization.
- `alpha_start::Float64=0.1`: the initial velocity mixing parameter, must be
    between 0 and 1.
- `f_alpha::Float64=0.99`: the factor to multiply the velocity mixing parameter
    by when moving downhill.
- `f_inc::Float64=1.1`: the factor to multiply the time step by when moving
    downhill.
- `f_dec::Float64=0.5`: the factor to multiply the time step by when moving
    uphill.
- `n_min::Integer=5`: the number of consecutive downhill steps required before the
    time step is increased.
- `constraint_bond_constant::K=500_000.0u"kJ * mol^-1 * nm^-2"`: the force constant
    for the harmonic bonds that are used instead of constraints during
    minimisation. Set to `nothing` to not use harmonic bonds and ignore
    constraints. Unused if the system does not have constraints.
- `log_stream::L=devnull`: stream to print minimization progress to.
"""
@kwdef struct FIREMinimizer{D, DM, F, K, L}
    dt::D = 0.001u"ps"
    dt_max::DM = 0.01u"ps"
    max_steps::Int = 1_000
    tol::F = 1_000.0u"kJ * mol^-1 * nm^-1"
    alpha_start::Float64 = 0.1
    f_alpha::Float64 = 0.99
    f_inc::Float64 = 1.1
    f_dec::Float64 = 0.5
    n_min::Int = 5
    constraint_bond_constant::K = 500_000.0u"kJ * mol^-1 * nm^-2"
    log_stream::L = devnull
end

@inline function simulate!(sys::System{<:Any, <:Any, T},
                           sim::FIREMinimizer;
                           n_threads::Integer=Threads.nthreads(),
                           run_loggers=false,
                           shortcut=nothing,
                           init_step::Integer=0,
                           show_progress=default_show_progress(),
                           check_nans=default_check_nans(sys, sim),
                           rng=Random.default_rng(),
                           strictness=default_strictness()) where T
    check_simulate_inputs(init_step, run_loggers, strictness)
    if !(0 < sim.alpha_start < 1)
        throw(ArgumentError("alpha_start must be between 0 and 1, found " *
                            "$(sim.alpha_start)"))
    end
    sis = minimizer_specific_inter_lists(sys, sim.constraint_bond_constant, strictness)

    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    place_virtual_sites!(sys; n_threads=n_threads)
    neighbors = find_neighbors(sys, sys.neighbor_finder, nothing, init_step, true;
                               n_threads=n_threads)
    buffers = init_buffers!(sys, n_threads)
    calc_E = minimizer_logs_energy(sim.log_stream, sys.loggers)
    E = (calc_E ?
         minimizer_potential_energy(sys, neighbors, init_step, buffers, sis, n_threads,
                                    strictness) :
         nothing)
    apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true; n_threads=n_threads,
                   strictness=strictness, current_potential_energy=E,
                   specific_inter_lists=sis)
    println(sim.log_stream, "Step ", init_step, " - potential energy ", E,
            " - max force N/A - N/A")

    vels = zero(sys.velocities) # The velocities of the system are left alone, FIRE has its own
    F = zero_forces(sys)
    minimizer_forces!(F, sys, neighbors, init_step, buffers, sis, n_threads, strictness)
    dt = T(sim.dt)
    dt_max = oftype(dt, sim.dt_max)
    dt_min = dt * T(1e-5) # A time step this small means the system is stuck rather than converging
    alpha_start, f_alpha = T(sim.alpha_start), T(sim.f_alpha)
    f_inc, f_dec = T(sim.f_inc), T(sim.f_dec)
    alpha = alpha_start
    n_downhill = 0
    check_nan_labels = ("coordinates", "velocities", "forces")
    check_nans && check_array_nans((sys.coords, vels, F), check_nan_labels, init_step)

    progress = setup_progress_minimizer(ustrip(sim.tol), show_progress)
    for step_n in (init_step + 1):(init_step + sim.max_steps)
        # Semi-implicit Euler step, virtual sites have zero mass so are not accelerated
        vels .+= calc_accels.(F, masses(sys)) .* dt
        sys.coords .= wrap_coords.(sys.coords .+ vels .* dt, (sys.boundary,))
        place_virtual_sites!(sys; n_threads=n_threads)
        neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                                   n_threads=n_threads)
        minimizer_forces!(F, sys, neighbors, step_n, buffers, sis, n_threads, strictness)
        max_force = maximum(norm, F)

        # The power gives whether the system is moving downhill
        P = sum_dot(F, vels)
        if P > zero(P)
            n_downhill += 1
            # Mix the velocity towards the force direction
            F_norm = sqrt(sum(sum_abs2, F))
            if F_norm > zero(F_norm)
                v_norm = sqrt(sum(sum_abs2, vels))
                mix = alpha * v_norm / F_norm
                vel_scale = 1 - alpha
                # `map!` rather than broadcasting to get round Enzyme error
                map!((v, f) -> vel_scale * v + mix * f, vels, vels, F)
            end
            # Accelerate once the system has been moving downhill for long enough
            if n_downhill > sim.n_min
                dt = min(dt * f_inc, dt_max)
                alpha *= f_alpha
            end
        else
            # Freeze the system and restart with a smaller time step
            n_downhill = 0
            fill!(vels, zero(eltype(vels)))
            dt *= f_dec
            alpha = alpha_start
        end

        if calc_E
            E = minimizer_potential_energy(sys, neighbors, step_n, buffers, sis,
                                           n_threads, strictness)
        end
        # The forces correspond to the coordinates reached by this step, so the
        #   returned coordinates satisfy the tolerance
        converged = max_force < sim.tol
        println(sim.log_stream, "Step ", step_n, " - potential energy ", E,
                " - max force ", max_force, " - time step ", dt,
                converged ? " - converged" : "")
        apply_loggers!(sys, neighbors, step_n, buffers, run_loggers; n_threads=n_threads,
                       strictness=strictness, current_potential_energy=E,
                       specific_inter_lists=sis)

        if converged
            break
        end
        if dt < dt_min
            err_str = "Time step reduced below $dt_min, minimization stopped at step " *
                      "$step_n with max force $max_force"
            report_issue(err_str, strictness)
            break
        end
        check_nans && check_array_nans((sys.coords, vels, F), check_nan_labels, step_n)
        if shortcut_sim(shortcut, sys, buffers, neighbors, step_n; n_threads=n_threads,
                        current_potential_energy=E)
            break
        end
        update_nograd!(progress, ustrip(max_force))
    end
    return sys
end

"""
    LBFGSMinimizer(; <keyword arguments>)

Energy minimization using the limited-memory BFGS (L-BFGS) algorithm.

A low rank approximation to the inverse Hessian is built from the coordinate and
gradient differences of the last `n_history` steps and applied with the two-loop
recursion of [Nocedal 1980](https://doi.org/10.1090/S0025-5718-1980-0572855-7),
giving a quasi-Newton search direction along which a backtracking line search
enforcing the Armijo sufficient decrease condition is run.
The history is reset when the search direction is not a descent direction or when
the line search fails, and minimization stops early if the line search also fails
along the steepest descent direction.

# Arguments
- `step_size::D=0.01u"nm"`: the maximum displacement of any atom in a trial step.
- `max_steps::Integer=1_000`: the maximum number of steps.
- `tol::F=1_000.0u"kJ * mol^-1 * nm^-1"`: the maximum force below which to
    finish minimization.
- `n_history::Integer=10`: the number of coordinate and gradient difference pairs to
    store.
- `max_line_search_steps::Integer=10`: the maximum number of potential energy
    evaluations in the backtracking line search of each step.
- `c1::Float64=1e-4`: the Armijo sufficient decrease parameter.
- `backtrack_factor::Float64=0.5`: the factor to multiply the step length by on
    each line search backtrack.
- `constraint_bond_constant::K=500_000.0u"kJ * mol^-1 * nm^-2"`: the force constant
    for the harmonic bonds that are used instead of constraints during
    minimisation. Set to `nothing` to not use harmonic bonds and ignore
    constraints. Unused if the system does not have constraints.
- `log_stream::L=devnull`: stream to print minimization progress to.
"""
@kwdef struct LBFGSMinimizer{D, F, K, L}
    step_size::D = 0.01u"nm"
    max_steps::Int = 1_000
    tol::F = 1_000.0u"kJ * mol^-1 * nm^-1"
    n_history::Int = 10
    max_line_search_steps::Int = 10
    c1::Float64 = 1e-4
    backtrack_factor::Float64 = 0.5
    constraint_bond_constant::K = 500_000.0u"kJ * mol^-1 * nm^-2"
    log_stream::L = devnull
end

# The L-BFGS two-loop recursion, giving the quasi-Newton search direction p = -H*g
#   where the gradient g is minus the force and H implicitly approximates the
#   inverse Hessian
# S (coordinate differences), Y (gradient differences) and rho (1/(s·y)) are circular
#   buffers of length n_history with the newest of the n_hist stored pairs at head
# q and r are working arrays with force and coordinate units respectively
@inline function lbfgs_direction!(p, q, r, F, S, Y, rho, alphas, n_hist::Integer,
                                  head::Integer)
    m, T = length(S), eltype(alphas)
    q .= .-F
    for t in n_hist:-1:1
        j = mod1(head - n_hist + t, m)
        a = T(ustrip(NoUnits, rho[j] * sum_dot(S[j], q)))
        alphas[j] = a
        q .-= a .* Y[j]
    end
    # Scale by the initial inverse Hessian approximation using the newest pair
    gamma = sum_dot(S[head], Y[head]) / sum(sum_abs2, Y[head])
    r .= gamma .* q
    for t in 1:n_hist
        j = mod1(head - n_hist + t, m)
        b = T(ustrip(NoUnits, rho[j] * sum_dot(Y[j], r)))
        r .+= (alphas[j] - b) .* S[j]
    end
    p .= .-r
    return p
end

# The steepest descent direction scaled so that no atom moves more than step_size
function steepest_descent_direction!(p, F, step_size)
    F_max = maximum(norm, F)
    if iszero(F_max)
        fill!(p, zero(eltype(p)))
    else
        p .= (step_size / F_max) .* F
    end
    return p
end

@inline function simulate!(sys::System{<:Any, <:Any, T},
                           sim::LBFGSMinimizer;
                           n_threads::Integer=Threads.nthreads(),
                           run_loggers=false,
                           shortcut=nothing,
                           init_step::Integer=0,
                           show_progress=default_show_progress(),
                           check_nans=default_check_nans(sys, sim),
                           rng=Random.default_rng(),
                           strictness=default_strictness()) where T
    check_simulate_inputs(init_step, run_loggers, strictness)
    if sim.n_history < 1
        throw(ArgumentError("n_history must be positive, found $(sim.n_history)"))
    end
    if sim.max_line_search_steps < 1
        throw(ArgumentError("max_line_search_steps must be positive, found " *
                            "$(sim.max_line_search_steps)"))
    end
    sis = minimizer_specific_inter_lists(sys, sim.constraint_bond_constant, strictness)

    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    place_virtual_sites!(sys; n_threads=n_threads)
    neighbors = find_neighbors(sys, sys.neighbor_finder, nothing, init_step, true;
                               n_threads=n_threads)
    buffers = init_buffers!(sys, n_threads)
    E = minimizer_potential_energy(sys, neighbors, init_step, buffers, sis, n_threads,
                                   strictness)
    apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true; n_threads=n_threads,
                   strictness=strictness, current_potential_energy=E,
                   specific_inter_lists=sis)
    println(sim.log_stream, "Step ", init_step, " - potential energy ", E,
            " - max force N/A - N/A")

    m = sim.n_history
    F = zero_forces(sys)
    minimizer_forces!(F, sys, neighbors, init_step, buffers, sis, n_threads, strictness)
    F_prev = zero(F)
    q = zero(F)
    p, r = zero(sys.coords), zero(sys.coords)
    coords_prev = zero(sys.coords)
    S = [zero(sys.coords) for _ in 1:m] # Coordinate differences
    Y = [zero(F) for _ in 1:m]          # Gradient differences
    rho = zeros(typeof(inv(oneunit(T) * sys.energy_units)), m)
    alphas = zeros(T, m)
    step_size = T(sim.step_size)
    c1, backtrack_factor = T(sim.c1), T(sim.backtrack_factor)
    n_hist, head = 0, m
    check_nan_labels = ("coordinates", "forces")
    check_nans && check_array_nans((sys.coords, F), check_nan_labels, init_step)

    progress = setup_progress_minimizer(ustrip(sim.tol), show_progress)
    for step_n in (init_step + 1):(init_step + sim.max_steps)
        # The forces always correspond to the current coordinates, so convergence can
        #   be checked before the cost of a line search is paid
        max_force = maximum(norm, F)
        if max_force < sim.tol
            println(sim.log_stream, "Step ", step_n, " - potential energy ", E,
                    " - max force ", max_force, " - converged")
            break
        end

        if n_hist > 0
            lbfgs_direction!(p, q, r, F, S, Y, rho, alphas, n_hist, head)
            # Limit the trial step to keep the line search near the quadratic region
            p_max = maximum(norm, p)
            if p_max > step_size
                p .*= step_size / p_max
            end
        else
            steepest_descent_direction!(p, F, step_size)
        end
        g_dot_p = -sum_dot(F, p)

        # Fall back to steepest descent when the quasi-Newton direction is not a
        #   descent direction
        use_hist = (n_hist > 0) && g_dot_p < zero(g_dot_p)
        if !use_hist && n_hist > 0
            n_hist = 0
            steepest_descent_direction!(p, F, step_size)
            g_dot_p = -sum_dot(F, p)
        end

        trial_states = map(save_trial_state, values(sys.general_inters))
        coords_prev .= sys.coords
        neighbors_prev = neighbors
        E_prev = E
        alpha = one(T)
        accepted = false
        n_ls = 0
        # A neighbor finder that tracks displacements checks the last list it built, which
        #   is likely still valid for the next trial coordinates
        tracks = tracks_displacements(sys.neighbor_finder)
        for ls_i in 1:sim.max_line_search_steps
            n_ls = ls_i
            ls_i > 1 && (alpha *= backtrack_factor)
            sys.coords .= wrap_coords.(coords_prev .+ alpha .* p, (sys.boundary,))
            place_virtual_sites!(sys; n_threads=n_threads)
            neighbors = find_neighbors(sys, sys.neighbor_finder,
                                       (tracks ? neighbors : neighbors_prev), step_n;
                                       n_threads=n_threads)
            E_trial = minimizer_potential_energy(sys, neighbors, step_n, buffers, sis,
                                                 n_threads, strictness)
            # Armijo sufficient decrease condition
            if E_trial <= E_prev + c1 * alpha * g_dot_p
                accepted = true
                E = E_trial
                break
            end
        end

        if accepted
            F_prev .= F
            minimizer_forces!(F, sys, neighbors, step_n, buffers, sis, n_threads,
                              strictness)
            slot = mod1(head + 1, m)
            S[slot] .= alpha .* p
            Y[slot] .= F_prev .- F
            sty = sum_dot(S[slot], Y[slot])
            if sty > zero(sty)
                head = slot
                rho[slot] = inv(sty)
                n_hist = min(n_hist + 1, m)
            else
                # The pair fails the curvature condition and is discarded, along with the
                #   oldest pair if it was the one overwritten above
                n_hist = min(n_hist, m - 1)
            end
        else
            # The forces still correspond to the restored coordinates
            sys.coords .= coords_prev
            # The previous list can not be reused since a neighbor finder may have
            #   reused the buffers behind it for a trial list, so the last trial list is
            #   checked or rebuilt
            neighbors = refind_neighbors(sys, neighbors, step_n; n_threads=n_threads)
            for (inter, snapshot) in zip(values(sys.general_inters), trial_states)
                restore_trial_state!(sys, inter, snapshot)
            end
            n_hist = 0
        end

        println(sim.log_stream, "Step ", step_n, " - potential energy ", E,
                " - max force ", max_force, " - step length ", alpha,
                " - energy evaluations ", n_ls, accepted ? " - accepted" : " - rejected")
        apply_loggers!(sys, neighbors, step_n, buffers, run_loggers; n_threads=n_threads,
                       strictness=strictness, current_potential_energy=E,
                       specific_inter_lists=sis)

        if !accepted && !use_hist
            err_str = "Line search failed along the steepest descent direction, " *
                      "minimization stopped at step $step_n with max force $max_force, " *
                      "reducing step_size or increasing max_line_search_steps may help"
            report_issue(err_str, strictness)
            break
        end
        check_nans && check_array_nans((sys.coords, F), check_nan_labels, step_n)
        if shortcut_sim(shortcut, sys, buffers, neighbors, step_n; n_threads=n_threads,
                        current_potential_energy=E)
            break
        end
        update_nograd!(progress, ustrip(max_force))
    end
    return sys
end

"""
    VelocityVerlet(; <keyword arguments>)

The velocity Verlet integrator.

# Arguments
- `dt::T`: the time step of the simulation.
- `coupling::C=nothing`: the coupling which applies during the simulation.
- `remove_CM_motion=1`: remove the center of mass motion every this number of steps,
    set to `false` or `0` to not remove center of mass motion.
"""
struct VelocityVerlet{T, C}
    dt::T
    coupling::C
    remove_CM_motion::Int
end

function VelocityVerlet(; dt, coupling=nothing, remove_CM_motion=1)
    return VelocityVerlet(dt, coupling, Int(remove_CM_motion))
end

constraint_virial_integrator_factor(sim::VelocityVerlet) = 2

@inline function simulate!(sys,
                           sim::VelocityVerlet,
                           n_steps_or_time;
                           n_threads::Integer=Threads.nthreads(),
                           run_loggers=true,
                           shortcut=nothing,
                           init_step::Integer=0,
                           show_progress=default_show_progress(),
                           check_nans=default_check_nans(sys, sim),
                           rng=Random.default_rng(),
                           strictness=default_strictness(),
                           gpu_graphs=false)
    check_simulate_inputs(init_step, run_loggers, strictness)
    n_steps = calc_n_steps(n_steps_or_time, sim.dt)
    needs_vir, needs_vir_steps = needs_virial_schedule(sim.coupling, sys.loggers, run_loggers)
    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    place_virtual_sites!(sys; n_threads=n_threads)
    init_step == 0 && !iszero(sim.remove_CM_motion) && remove_CM_motion!(sys)
    neighbors = find_neighbors(sys, sys.neighbor_finder, nothing, init_step, true;
                               n_threads=n_threads)
    forces_t, forces_t_dt = zero_forces(sys), zero_forces(sys)
    buffers = init_buffers!(sys, n_threads)
    needs_vir_init = needs_virial_on_step(needs_vir, needs_vir_steps, init_step)
    forces!(forces_t, sys, neighbors, init_step, buffers, Val(needs_vir_init);
            n_threads=n_threads, visit_state=true, strictness=strictness)
    accels_t = calc_accels.(forces_t, masses(sys))
    accels_t_dt = zero(accels_t)
    merge_initial_constraint_virial!(buffers, sys, init_step, needs_vir_init, accels_t;
                                     n_threads=n_threads, strictness=strictness)
    apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true; n_threads=n_threads,
                   strictness=strictness, current_forces=forces_t)
    using_constraints = (length(sys.constraints) > 0)
    cons_coord_storage = (using_constraints ? zero(sys.coords) : nothing)
    cons_vel_storage = (using_constraints ? zero(sys.velocities) : nothing)
    dt_div2 = sim.dt / 2
    pressure_kin_tensor = zero(buffers.kin_tensor)
    check_nan_labels = ("coordinates", "velocities", "forces", "accelerations")
    check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                   check_nan_labels, init_step)
    fused = fuse_integrator_steps(sys)
    store_accels = !fused || check_nans
    # The integrator and constraint kernels before and after the forces are replayed as
    #   graphs if asked for, see `replay!`
    graphs = step_graphs(sys, sim, gpu_graphs, n_steps, fused, check_nans)

    progress = setup_progress(n_steps, show_progress)
    for step_n in (init_step + 1):(init_step + n_steps)
        needs_vir_step = needs_virial_on_step(needs_vir, needs_vir_steps, step_n)
        fill!(pressure_kin_tensor, zero(eltype(pressure_kin_tensor)))
        pressure_kin_tensor_valid = false

        # Steps that need the constraint virial do its bookkeeping on the host
        graphs_n = (using_constraints && needs_vir_step) ? nothing : graphs
        # Without `store_accels` the accelerations are not used and are left out, as their
        #   swapping would otherwise double the number of graphs
        replay!(graphs_n, store_accels ? accels_t : nothing,
                forces_t) do accels_t, forces_t
            kick_velocities!(sys.velocities, accels_t, forces_t, masses(sys), dt_div2,
                             store_accels, false)
            if using_constraints
                vel_context = velocity_constraint_context(buffers, sys, step_n, sim.dt,
                                                          false, sim)
                apply_velocity_constraints!(sys; context=vel_context, n_threads=n_threads,
                                            strictness=strictness)
                pos_context = position_constraint_context(buffers, sys, step_n, sim.dt,
                                                          false, sim)
                drift_constrain_wrap!(sys, cons_coord_storage, cons_vel_storage, sim.dt,
                                      fused; context=pos_context, n_threads=n_threads,
                                      strictness=strictness)
            else
                drift_constrain_wrap!(sys, cons_coord_storage, cons_vel_storage, sim.dt,
                                      fused; context=nothing, n_threads=n_threads,
                                      strictness=strictness)
            end
        end
        # The host part of the constraints, which a replayed graph leaves out
        isnothing(graphs_n) || check_constraint_errors!(sys, strictness)
        place_virtual_sites!(sys; n_threads=n_threads)

        neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                                   n_threads=n_threads)
        forces!(forces_t_dt, sys, neighbors, step_n, buffers, Val(needs_vir_step);
                n_threads=n_threads, visit_state=true, strictness=strictness)
        remove_cm = !iszero(sim.remove_CM_motion) && step_n % sim.remove_CM_motion == 0
        replay!(graphs_n, store_accels ? accels_t_dt : nothing, forces_t_dt,
                remove_cm) do accels_t_dt, forces_t_dt, remove_cm
            kick_velocities!(sys.velocities, accels_t_dt, forces_t_dt, masses(sys), dt_div2,
                             store_accels)
            if using_constraints
                prepare_constraint_virial!(buffers, sys, step_n, needs_vir_step)
                vel_context = velocity_constraint_context(buffers, sys, step_n, sim.dt,
                                                          needs_vir_step, sim)
                apply_velocity_constraints!(sys; context=vel_context, n_threads=n_threads,
                                            strictness=strictness)
                merge_constraint_virial_if_needed!(buffers, sys, step_n, needs_vir_step)
            end

            # Remove drift after the final velocity constraints/virial accumulation
            # and before the kinetic tensor snapshot used for pressure coupling.
            remove_cm && remove_CM_motion!(sys)
        end

        if using_constraints && needs_vir_step
            kinetic_energy_tensor!(buffers.kin_tensor, sys)
            pressure_kin_tensor .= buffers.kin_tensor
            pressure_kin_tensor_valid = true
        end

        save_pre_coupling_virial_for_loggers!(
            buffers, sys, sim.coupling, step_n,
            pressure_kin_tensor_valid ? pressure_kin_tensor : nothing, run_loggers)
        recompute_forces = apply_coupling_with_pressure_kin_tensor!(
            sys, buffers, sim.coupling, sim, neighbors, step_n,
            pressure_kin_tensor_valid ? pressure_kin_tensor : nothing; n_threads=n_threads,
            rng=rng)

        if recompute_forces
            neighbors = refind_neighbors(sys, neighbors, step_n; n_threads=n_threads)
            recompute_forces_after_coupling!(forces_t_dt, sys, neighbors, buffers, step_n,
                                             needs_vir_step, n_threads, strictness)
            forces_t, forces_t_dt = forces_t_dt, forces_t
            if store_accels
                accels_t .= calc_accels.(forces_t, masses(sys))
            end
        else
            forces_t, forces_t_dt = forces_t_dt, forces_t
            accels_t, accels_t_dt = accels_t_dt, accels_t
        end

        apply_loggers!(sys, neighbors, step_n, buffers, run_loggers; n_threads=n_threads,
                       strictness=strictness, current_forces=forces_t)
        check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                       check_nan_labels, step_n)
        if shortcut_sim(shortcut, sys, buffers, neighbors, step_n; n_threads=n_threads,
                        current_forces=forces_t)
            break
        end
        next_nograd!(progress)
    end
    return sys
end

"""
    DPDVelocityVerlet(; <keyword arguments>)

The modified velocity Verlet integrator for dissipative particle dynamics.

Implements the Groot-Warren modified velocity-Verlet (MVV) algorithm from
[Groot and Warren 1997](https://doi.org/10.1063/1.474784).

Because DPD dissipative forces depend on particle velocities, a velocity
prediction step is used before recomputing forces at the new positions.
The `λ` parameter controls this prediction: `v_predicted = v(t) + λ * dt * a(t)`.
A value of 0.65 is commonly used.

Should be used with [`DPDInteraction`](@ref) as the pairwise interaction.
Does not use the provided `rng` during simulation.

# Arguments
- `dt::T`: the time step of the simulation.
- `λ::L=0.65`: the velocity prediction parameter (typically 0.5–0.65).
- `coupling::C=nothing`: the coupling which applies during the simulation.
- `remove_CM_motion=1`: remove the center of mass motion every this number of steps,
    set to `false` or `0` to not remove center of mass motion.
"""
struct DPDVelocityVerlet{T, L, C}
    dt::T
    λ::L
    coupling::C
    remove_CM_motion::Int
end

function DPDVelocityVerlet(; dt, λ=0.65, coupling=nothing, remove_CM_motion=1)
    return DPDVelocityVerlet(dt, λ, coupling, Int(remove_CM_motion))
end

constraint_virial_integrator_factor(sim::DPDVelocityVerlet) = 2

@inline function simulate!(sys,
                           sim::DPDVelocityVerlet,
                           n_steps_or_time;
                           n_threads::Integer=Threads.nthreads(),
                           run_loggers=true,
                           shortcut=nothing,
                           init_step::Integer=0,
                           show_progress=default_show_progress(),
                           check_nans=default_check_nans(sys, sim),
                           rng=Random.default_rng(),
                           strictness=default_strictness())
    check_simulate_inputs(init_step, run_loggers, strictness)
    n_steps = calc_n_steps(n_steps_or_time, sim.dt)
    needs_vir, needs_vir_steps = needs_virial_schedule(sim.coupling, sys.loggers, run_loggers)
    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    place_virtual_sites!(sys; n_threads=n_threads)
    init_step == 0 && !iszero(sim.remove_CM_motion) && remove_CM_motion!(sys)
    neighbors = find_neighbors(sys, sys.neighbor_finder, nothing, init_step, true;
                               n_threads=n_threads)
    forces_t, forces_t_dt = zero_forces(sys), zero_forces(sys)
    buffers = init_buffers!(sys, n_threads)
    using_constraints = (length(sys.constraints) > 0)
    cons_coord_storage = (using_constraints ? zero(sys.coords) : nothing)
    cons_vel_storage = (using_constraints ? zero(sys.velocities) : nothing)
    if using_constraints
        vel_context = velocity_constraint_context(buffers, sys, init_step, sim.dt, false, sim)
        apply_velocity_constraints!(sys; context=vel_context, n_threads=n_threads,
                                    strictness=strictness)
    end
    needs_vir_init = needs_virial_on_step(needs_vir, needs_vir_steps, init_step)
    forces!(forces_t, sys, neighbors, init_step, buffers, Val(needs_vir_init);
            n_threads=n_threads, visit_state=true, strictness=strictness)
    accels_t = calc_accels.(forces_t, masses(sys))
    accels_t_dt = zero(accels_t)
    merge_initial_constraint_virial!(buffers, sys, init_step, needs_vir_init, accels_t;
                                     n_threads=n_threads, strictness=strictness)
    apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true; n_threads=n_threads,
                   strictness=strictness, current_forces=forces_t)
    velocities_half = zero(sys.velocities)
    dt_div2 = sim.dt / 2
    λ_shift_dt = (sim.λ - 1//2) * sim.dt
    pressure_kin_tensor = zero(buffers.kin_tensor)
    check_nan_labels = ("coordinates", "velocities", "forces", "accelerations")
    check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                   check_nan_labels, init_step)
    fused = fuse_integrator_steps(sys)

    progress = setup_progress(n_steps, show_progress)
    for step_n in (init_step + 1):(init_step + n_steps)
        needs_vir_step = needs_virial_on_step(needs_vir, needs_vir_steps, step_n)
        fill!(pressure_kin_tensor, zero(eltype(pressure_kin_tensor)))
        pressure_kin_tensor_valid = false

        sys.velocities .+= accels_t .* dt_div2
        if using_constraints
            vel_context = velocity_constraint_context(buffers, sys, step_n, sim.dt,
                                                      false, sim)
            apply_velocity_constraints!(sys; context=vel_context, n_threads=n_threads,
                                        strictness=strictness)
            pos_context = position_constraint_context(buffers, sys, step_n, sim.dt,
                                                      false, sim)
        else
            pos_context = nothing
        end
        drift_constrain_wrap!(sys, cons_coord_storage, cons_vel_storage, sim.dt, fused;
                              context=pos_context, n_threads=n_threads,
                              strictness=strictness)
        place_virtual_sites!(sys; n_threads=n_threads)

        velocities_half .= sys.velocities

        # DPD dissipative forces depend on velocity. Temporarily use the
        # Groot-Warren predicted velocity for the force evaluation, then restore
        # the real half-step velocity below for the final VV update.
        sys.velocities .= velocities_half .+ accels_t .* λ_shift_dt
        if using_constraints
            vel_context = velocity_constraint_context(buffers, sys, step_n, sim.dt,
                                                      false, sim)
            apply_velocity_constraints!(sys; context=vel_context, n_threads=n_threads,
                                        strictness=strictness)
        end
        neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                                   n_threads=n_threads)
        forces!(forces_t_dt, sys, neighbors, step_n, buffers, Val(needs_vir_step);
                n_threads=n_threads, visit_state=true, strictness=strictness)
        accels_t_dt .= calc_accels.(forces_t_dt, masses(sys))

        sys.velocities .= velocities_half .+ accels_t_dt .* dt_div2
        if using_constraints
            prepare_constraint_virial!(buffers, sys, step_n, needs_vir_step)
            vel_context = velocity_constraint_context(buffers, sys, step_n, sim.dt,
                                                      needs_vir_step, sim)
            apply_velocity_constraints!(sys; context=vel_context, n_threads=n_threads,
                                        strictness=strictness)
            merge_constraint_virial_if_needed!(buffers, sys, step_n, needs_vir_step)
        end

        # Remove drift after the final velocity constraints/virial accumulation
        # and before the kinetic tensor snapshot used for pressure coupling.
        if !iszero(sim.remove_CM_motion) && step_n % sim.remove_CM_motion == 0
            remove_CM_motion!(sys)
        end

        if using_constraints && needs_vir_step
            kinetic_energy_tensor!(buffers.kin_tensor, sys)
            pressure_kin_tensor .= buffers.kin_tensor
            pressure_kin_tensor_valid = true
        end

        save_pre_coupling_virial_for_loggers!(
            buffers, sys, sim.coupling, step_n,
            pressure_kin_tensor_valid ? pressure_kin_tensor : nothing, run_loggers)
        recompute_forces = apply_coupling_with_pressure_kin_tensor!(
            sys, buffers, sim.coupling, sim, neighbors, step_n,
            pressure_kin_tensor_valid ? pressure_kin_tensor : nothing; n_threads=n_threads,
            rng=rng)

        if recompute_forces
            neighbors = refind_neighbors(sys, neighbors, step_n; n_threads=n_threads)
            recompute_forces_after_coupling!(forces_t_dt, sys, neighbors, buffers, step_n,
                                             needs_vir_step, n_threads, strictness)
            forces_t, forces_t_dt = forces_t_dt, forces_t
            accels_t .= calc_accels.(forces_t, masses(sys))
        else
            forces_t, forces_t_dt = forces_t_dt, forces_t
            accels_t, accels_t_dt = accels_t_dt, accels_t
        end

        apply_loggers!(sys, neighbors, step_n, buffers, run_loggers; n_threads=n_threads,
                       strictness=strictness, current_forces=forces_t)
        check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                       check_nan_labels, step_n)
        if shortcut_sim(shortcut, sys, buffers, neighbors, step_n; n_threads=n_threads,
                        current_forces=forces_t)
            break
        end
        next_nograd!(progress)
    end
    return sys
end

"""
    Verlet(; <keyword arguments>)

The leapfrog Verlet integrator.

This is a leapfrog integrator, so the velocities are offset by half a time step
behind the positions.

# Arguments
- `dt::T`: the time step of the simulation.
- `coupling::C=nothing`: the coupling which applies during the simulation.
- `remove_CM_motion=1`: remove the center of mass motion every this number of steps,
    set to `false` or `0` to not remove center of mass motion.
"""
struct Verlet{T, C}
    dt::T
    coupling::C
    remove_CM_motion::Int
end

function Verlet(; dt, coupling=nothing, remove_CM_motion=1)
    return Verlet(dt, coupling, Int(remove_CM_motion))
end

@inline function simulate!(sys,
                           sim::Verlet,
                           n_steps_or_time;
                           n_threads::Integer=Threads.nthreads(),
                           run_loggers=true,
                           shortcut=nothing,
                           init_step::Integer=0,
                           show_progress=default_show_progress(),
                           check_nans=default_check_nans(sys, sim),
                           rng=Random.default_rng(),
                           strictness=default_strictness())
    check_simulate_inputs(init_step, run_loggers, strictness)
    n_steps = calc_n_steps(n_steps_or_time, sim.dt)
    needs_vir, needs_vir_steps = needs_virial_schedule(sim.coupling, sys.loggers, run_loggers)
    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    place_virtual_sites!(sys; n_threads=n_threads)
    init_step == 0 && !iszero(sim.remove_CM_motion) && remove_CM_motion!(sys)
    neighbors = find_neighbors(sys, sys.neighbor_finder, nothing, init_step, true;
                               n_threads=n_threads)
    forces_t = zero_forces(sys)
    accels_t = calc_accels.(forces_t, masses(sys))
    buffers = init_buffers!(sys, n_threads)
    needs_vir_init = needs_virial_on_step(needs_vir, needs_vir_steps, init_step)
    if needs_vir_init
        forces!(forces_t, sys, neighbors, init_step, buffers, Val(true); n_threads=n_threads,
                visit_state=true, strictness=strictness)
        accels_t .= calc_accels.(forces_t, masses(sys))
        merge_initial_constraint_virial!(buffers, sys, init_step, true, accels_t;
                                         n_threads=n_threads, strictness=strictness)
        apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true;
                       n_threads=n_threads, strictness=strictness, current_forces=forces_t)
    else
        apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true;
                       n_threads=n_threads, strictness=strictness)
    end
    using_constraints = (length(sys.constraints) > 0)
    if using_constraints
        cons_coord_storage = zero(sys.coords)
    end
    check_nan_labels = ("coordinates", "velocities", "forces", "accelerations")
    check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                   check_nan_labels, init_step)
    fused = fuse_integrator_steps(sys)
    store_accels = !fused || check_nans

    progress = setup_progress(n_steps, show_progress)
    for step_n in (init_step + 1):(init_step + n_steps)
        needs_vir_step = needs_virial_on_step(needs_vir, needs_vir_steps, step_n)
        forces!(forces_t, sys, neighbors, step_n, buffers, Val(needs_vir_step);
                n_threads=n_threads, visit_state=true, strictness=strictness)
        kick_velocities!(sys.velocities, accels_t, forces_t, masses(sys), sim.dt,
                         store_accels)

        if using_constraints
            cons_coord_storage .= sys.coords
            prepare_constraint_virial!(buffers, sys, step_n, needs_vir_step)
            sys.coords .+= sys.velocities .* sim.dt
            pos_context = position_constraint_context(buffers, sys, step_n, sim.dt,
                                                      needs_vir_step, sim)
            apply_position_constraints!(sys, cons_coord_storage; context=pos_context,
                                        n_threads=n_threads, strictness=strictness)
            sys.velocities .= (sys.coords .- cons_coord_storage) ./ sim.dt
            merge_constraint_virial_if_needed!(buffers, sys, step_n, needs_vir_step)
            sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
        else
            drift_wrap!(sys, sim.dt, fused)
        end
        place_virtual_sites!(sys; n_threads=n_threads)
        neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                                   n_threads=n_threads)

        # Remove drift after the step velocity is finalized and before
        #   coupling/loggers observe the state
        if !iszero(sim.remove_CM_motion) && step_n % sim.remove_CM_motion == 0
            remove_CM_motion!(sys)
        end

        recompute_forces = apply_coupling!(sys, buffers, sim.coupling, sim, neighbors, step_n;
                                           n_threads=n_threads, rng=rng, strictness=strictness)

        if recompute_forces
            neighbors = refind_neighbors(sys, neighbors, step_n; n_threads=n_threads)
        end

        apply_loggers!(sys, neighbors, step_n, buffers, run_loggers; n_threads=n_threads,
                       strictness=strictness, current_forces=forces_t)
        check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                       check_nan_labels, step_n)
        if shortcut_sim(shortcut, sys, buffers, neighbors, step_n; n_threads=n_threads,
                        current_forces=forces_t)
            break
        end
        next_nograd!(progress)
    end
    return sys
end

"""
    StormerVerlet(; <keyword arguments>)

The Störmer-Verlet integrator.

Uses a velocity-based update for the first step since the previous step coordinates
are not available.
This means that two calls to [`simulate!`](@ref) will only be approximately the same
as one longer call.
Coupling methods are not supported.

# Arguments
- `dt::T`: the time step of the simulation.
"""
@kwdef struct StormerVerlet{T}
    dt::T
end

@inline function simulate!(sys,
                           sim::StormerVerlet,
                           n_steps_or_time;
                           n_threads::Integer=Threads.nthreads(),
                           run_loggers=true,
                           shortcut=nothing,
                           init_step::Integer=0,
                           show_progress=default_show_progress(),
                           check_nans=default_check_nans(sys, sim),
                           rng=Random.default_rng(),
                           strictness=default_strictness())
    check_simulate_inputs(init_step, run_loggers, strictness)
    n_steps = calc_n_steps(n_steps_or_time, sim.dt)
    needs_vir, needs_vir_steps = needs_virial_schedule(nothing, sys.loggers, run_loggers)
    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    place_virtual_sites!(sys; n_threads=n_threads)
    neighbors = find_neighbors(sys, sys.neighbor_finder, nothing, init_step, true;
                               n_threads=n_threads)
    forces_t = zero_forces(sys)
    accels_t = calc_accels.(forces_t, masses(sys))
    buffers = init_buffers!(sys, n_threads)
    needs_vir_init = needs_virial_on_step(needs_vir, needs_vir_steps, init_step)
    if needs_vir_init
        forces!(forces_t, sys, neighbors, init_step, buffers, Val(true); n_threads=n_threads,
                visit_state=true, strictness=strictness)
        accels_t .= calc_accels.(forces_t, masses(sys))
        merge_initial_constraint_virial!(buffers, sys, init_step, true, accels_t;
                                         n_threads=n_threads, strictness=strictness)
        apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true;
                       n_threads=n_threads, strictness=strictness, current_forces=forces_t)
    else
        apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true;
                       n_threads=n_threads, strictness=strictness)
    end
    coords_last, coords_copy = zero(sys.coords), zero(sys.coords)
    using_constraints = (length(sys.constraints) > 0)
    dt_sq = sim.dt^2
    check_nan_labels = ("coordinates", "velocities", "forces", "accelerations")
    check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                   check_nan_labels, init_step)

    progress = setup_progress(n_steps, show_progress)
    for step_n in (init_step + 1):(init_step + n_steps)
        needs_vir_step = needs_virial_on_step(needs_vir, needs_vir_steps, step_n)
        forces!(forces_t, sys, neighbors, step_n, buffers, Val(needs_vir_step);
                n_threads=n_threads, visit_state=true, strictness=strictness)
        accels_t .= calc_accels.(forces_t, masses(sys))

        coords_copy .= sys.coords
        prepare_constraint_virial!(buffers, sys, step_n, needs_vir_step)
        if step_n == init_step + 1
            # Use the velocities at the first step since there is only one set of coordinates.
            sys.coords .+= sys.velocities .* sim.dt .+ (accels_t .* dt_sq) ./ 2
        else
            # After the first step, coordinates are advanced from the previous
            # and current coordinate arrays rather than primary velocity state.
            sys.coords .+= vector.(coords_last, sys.coords, (sys.boundary,)) .+ accels_t .* dt_sq
        end

        if using_constraints
            pos_context = position_constraint_context(buffers, sys, step_n, sim.dt,
                                                      needs_vir_step, sim)
            apply_position_constraints!(sys, coords_copy; context=pos_context,
                                        n_threads=n_threads, strictness=strictness)
            merge_constraint_virial_if_needed!(buffers, sys, step_n, needs_vir_step)
        end

        sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
        place_virtual_sites!(sys; n_threads=n_threads)
        # This is accurate to O(dt)
        sys.velocities .= zero_vs_velocity.(
            vector.(coords_copy, sys.coords, (sys.boundary,)) ./ sim.dt,
            sys.virtual_site_flags,
        )

        neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n, false;
                                   n_threads=n_threads)
        coords_last, coords_copy = coords_copy, coords_last

        apply_loggers!(sys, neighbors, step_n, buffers, run_loggers; n_threads=n_threads,
                       strictness=strictness, current_forces=forces_t)
        check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                       check_nan_labels, step_n)
        if shortcut_sim(shortcut, sys, buffers, neighbors, step_n; n_threads=n_threads,
                        current_forces=forces_t)
            break
        end
        next_nograd!(progress)
    end
    return sys
end

"""
    Langevin(; <keyword arguments>)

The Langevin integrator, based on the Langevin Middle Integrator in OpenMM.

See [Zhang et al. 2019](https://doi.org/10.1021/acs.jpca.9b02771).
In the notation of [`LangevinSplitting`](@ref) this is the BAOA splitting rather than the
leapfrog Verlet integrator, but the velocities are stored as in leapfrog, offset by half a
time step behind the positions.

# Arguments
- `dt::S`: the time step of the simulation.
- `temperature::K`: the equilibrium temperature of the simulation.
- `friction::F`: the friction coefficient of the simulation, e.g. 1.0u"ps^-1".
- `coupling::C=nothing`: the coupling which applies during the simulation.
- `remove_CM_motion=1`: remove the center of mass motion every this number of steps,
    set to `false` or `0` to not remove center of mass motion.
"""
struct Langevin{S, K, F, C, T}
    dt::S
    temperature::K
    friction::F
    coupling::C
    remove_CM_motion::Int
    vel_scale::T
    noise_scale::T
end

function Langevin(; dt, temperature, friction, coupling=nothing, remove_CM_motion=1)
    vel_scale = exp(-dt * friction)
    noise_scale = sqrt(1 - vel_scale^2)
    return Langevin(dt, temperature, friction, coupling, Int(remove_CM_motion),
                    vel_scale, noise_scale)
end

#=
The part of a `Langevin` step between the force calculation and the neighbor search: the
kick, the velocity constraints, the A-O-A updates and the position constraints. `counter`
holds the counter of the noise of the step. With GPU graphs it is also kept in
`device_ctr` on the device, which a graph reads and advances, and which is set to the
counter of the next step otherwise, see `langevin_aoa_step!`.
=#
function langevin_kick_aoa_constrain!(sys, buffers, sim, step_n, needs_vir_step, accels_t,
                                      forces_t, counter, device_ctr, vel_scales, noise_scales,
                                      cons_coord_storage, cons_vel_storage, philox_key,
                                      ::Type{T}, fused, store_accels, n_threads,
                                      strictness) where T
    using_constraints = (length(sys.constraints) > 0)
    dt_div2 = sim.dt / 2
    kick_velocities!(sys.velocities, accels_t, forces_t, masses(sys), sim.dt, store_accels)

    if using_constraints
        prepare_constraint_virial!(buffers, sys, step_n, needs_vir_step)
        vel_context = velocity_constraint_context(buffers, sys, step_n, sim.dt,
                                                  needs_vir_step, sim)
        apply_velocity_constraints!(sys; context=vel_context, n_threads=n_threads,
                                    strictness=strictness)
    end

    in_graph = !isnothing(device_ctr) && graph_capturing()
    if fused && in_graph
        # A graph keeps numbers fixed, so the counter is read and advanced on the device
        langevin_aoa_step!(sys.coords, sys.velocities, cons_coord_storage,
                           cons_vel_storage, vel_scales, noise_scales, dt_div2, sim.dt,
                           device_ctr, nothing, philox_key, sys.boundary, T,
                           Val(using_constraints))
        device_ctr .+= UInt64(1)
    elseif fused
        langevin_aoa_step!(sys.coords, sys.velocities, cons_coord_storage,
                           cons_vel_storage, vel_scales, noise_scales, dt_div2, sim.dt,
                           counter[], device_ctr, philox_key, sys.boundary, T,
                           Val(using_constraints))
    else
        if using_constraints
            cons_coord_storage .= sys.coords
        end
        sys.coords .= muladd.(dt_div2, sys.velocities, sys.coords)
        langevin_o_step!(sys.velocities, vel_scales, noise_scales, counter[], philox_key,
                         T)
        sys.coords .= muladd.(dt_div2, sys.velocities, sys.coords)
    end

    if using_constraints
        pos_context = position_constraint_context(buffers, sys, step_n, sim.dt,
                                                  needs_vir_step, sim)
        if fused
            # Also wraps the coordinates
            apply_position_constraints_wrap!(sys, cons_coord_storage, cons_vel_storage,
                                             sim.dt; context=pos_context,
                                             n_threads=n_threads, strictness=strictness)
        else
            apply_position_constraints!(sys, cons_coord_storage, cons_vel_storage,
                                        sim.dt; context=pos_context, n_threads=n_threads,
                                        strictness=strictness)
        end
        merge_constraint_virial_if_needed!(buffers, sys, step_n, needs_vir_step)
    end
    if !fused
        sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    end
    return sys
end

@inline function simulate!(sys::System{<:Any, <:Any, T},
                           sim::Langevin,
                           n_steps_or_time;
                           n_threads::Integer=Threads.nthreads(),
                           run_loggers=true,
                           shortcut=nothing,
                           init_step::Integer=0,
                           show_progress=default_show_progress(),
                           check_nans=default_check_nans(sys, sim),
                           rng=Random.default_rng(),
                           strictness=default_strictness(),
                           gpu_graphs=false) where T
    check_simulate_inputs(init_step, run_loggers, strictness)
    n_steps = calc_n_steps(n_steps_or_time, sim.dt)
    needs_vir, needs_vir_steps = needs_virial_schedule(sim.coupling, sys.loggers, run_loggers)
    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    place_virtual_sites!(sys; n_threads=n_threads)
    init_step == 0 && !iszero(sim.remove_CM_motion) && remove_CM_motion!(sys)
    neighbors = find_neighbors(sys, sys.neighbor_finder, nothing, init_step, true;
                               n_threads=n_threads)
    forces_t = zero_forces(sys)
    accels_t = calc_accels.(forces_t, masses(sys))
    buffers = init_buffers!(sys, n_threads)
    needs_vir_init = needs_virial_on_step(needs_vir, needs_vir_steps, init_step)
    if needs_vir_init
        forces!(forces_t, sys, neighbors, init_step, buffers, Val(true); n_threads=n_threads,
                visit_state=true, strictness=strictness)
        accels_t .= calc_accels.(forces_t, masses(sys))
        merge_initial_constraint_virial!(buffers, sys, init_step, true, accels_t;
                                         n_threads=n_threads, strictness=strictness)
        apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true;
                       n_threads=n_threads, strictness=strictness, current_forces=forces_t)
    else
        apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true;
                       n_threads=n_threads, strictness=strictness)
    end
    vel_scales = Fill(sim.vel_scale, length(masses(sys)))
    vel_el_zero = zero(eltype(eltype(sys.velocities)))
    kT = sim.temperature*sys.k
    noise_scale = sim.noise_scale
    # precompute to avoid the sqrt and division at each step
    noise_scales = map(sys.masses, sys.virtual_site_flags) do m, vsf
        ifelse(vsf, vel_el_zero, oftype(vel_el_zero, noise_scale * sqrt(kT/m)))
    end
    # Seed the per step noise
    philox_key = rand(rng, UInt64)
    philox_ctr1 = rand(rng, UInt64)
    using_constraints = (length(sys.constraints) > 0)
    cons_coord_storage = (using_constraints ? zero(sys.coords) : nothing)
    cons_vel_storage = (using_constraints ? zero(sys.velocities) : nothing)
    check_nan_labels = ("coordinates", "velocities", "forces", "accelerations")
    check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                   check_nan_labels, init_step)
    # On the GPU the updates between the force calculation and the constraints are fused
    #   into fewer kernels, see `langevin_aoa_step!`, with the same results
    fused = fuse_integrator_steps(sys)
    # The accelerations are only stored when they are checked
    store_accels = !fused || check_nans
    # The kernels after the force calculation are replayed as graphs if asked for, see
    #   `replay!`. A graph keeps numbers fixed, so with graphs the counter of the noise is
    #   kept on the device, and advanced there
    graphs = step_graphs(sys, sim, gpu_graphs, n_steps, fused, check_nans)
    philox_ctr_device = isnothing(graphs) ? nothing :
                        fill!(similar(sys.velocities, UInt64, 1), philox_ctr1)
    # The counter of the step, read when the kernels are not replayed
    philox_ctr_ref = Ref(philox_ctr1)

    progress = setup_progress(n_steps, show_progress)
    for step_n in (init_step + 1):(init_step + n_steps)
        needs_vir_step = needs_virial_on_step(needs_vir, needs_vir_steps, step_n)
        forces!(forces_t, sys, neighbors, step_n, buffers, Val(needs_vir_step);
                n_threads=n_threads, visit_state=true, strictness=strictness)
        # Steps that need the constraint virial do its bookkeeping on the host
        graphs_n = (using_constraints && needs_vir_step) ? nothing : graphs
        philox_ctr_ref[] = philox_ctr1
        replay!(graphs_n, store_accels ? accels_t : nothing, philox_ctr_ref,
                philox_ctr_device) do accels_t, counter, device_ctr
            langevin_kick_aoa_constrain!(sys, buffers, sim, step_n, needs_vir_step, accels_t,
                                         forces_t, counter, device_ctr, vel_scales,
                                         noise_scales, cons_coord_storage, cons_vel_storage,
                                         philox_key, T, fused, store_accels, n_threads,
                                         strictness)
        end
        philox_ctr1 += UInt64(1)
        # The host part of the constraints, which a replayed graph leaves out
        isnothing(graphs_n) || check_constraint_errors!(sys, strictness)
        place_virtual_sites!(sys; n_threads=n_threads)
        neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                                   n_threads=n_threads)

        if !iszero(sim.remove_CM_motion) && step_n % sim.remove_CM_motion == 0
            replay!(graphs) do
                remove_CM_motion!(sys)
            end
        end

        recompute_forces = apply_coupling!(sys, buffers, sim.coupling, sim, neighbors, step_n;
                                           n_threads=n_threads, rng=rng, strictness=strictness)

        if recompute_forces
            neighbors = refind_neighbors(sys, neighbors, step_n; n_threads=n_threads)
        end

        apply_loggers!(sys, neighbors, step_n, buffers, run_loggers; n_threads=n_threads,
                       strictness=strictness, current_forces=forces_t)
        check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                       check_nan_labels, step_n)
        if shortcut_sim(shortcut, sys, buffers, neighbors, step_n; n_threads=n_threads,
                        current_forces=forces_t)
            break
        end
        next_nograd!(progress)
    end
    return sys
end

"""
    LangevinSplitting(; <keyword arguments>)

The Langevin simulator using a general splitting scheme.

This consists of a succession of **A**, **B** and **O** steps, corresponding
respectively to updates in position, velocity for the potential part, and velocity
for the thermal fluctuation-dissipation part.
The [`Langevin`](@ref) and [`VelocityVerlet`](@ref) simulators without coupling
correspond to the **BAOA** and **BAB** schemes respectively.
For more information on the sampling properties of splitting schemes, see
[Fass et al. 2018](https://doi.org/10.3390/e20050318).

Not compatible with constraints, will print a warning and continue
without applying constraints.
Not compatible with virial calculation.

Whenever **A** steps have moved the atoms since the neighbors were last found, the
neighbors are found on the schedule of the neighbor finder before the forces are next
calculated and at the end of the step.

# Arguments
- `dt::S`: the time step of the simulation.
- `temperature::K`: the equilibrium temperature of the simulation.
- `friction::F`: the friction coefficient. If units are used, it should have a
    dimensionality of mass per time. Note this is a different friction from [`Langevin`](@ref),
    which has dimensionality of inverse time.
- `splitting::W`: the splitting specifier. Should be a string consisting of the
    characters `A`, `B` and `O`. Strings with no `O`s reduce to deterministic
    symplectic schemes.
- `remove_CM_motion=1`: remove the center of mass motion every this number of steps,
    set to `false` or `0` to not remove center of mass motion.
"""
struct LangevinSplitting{S, K, F, W}
    dt::S
    temperature::K
    friction::F
    splitting::W
    remove_CM_motion::Int
end

function parse_splitting(splitting)
    ops = collect(splitting)
    if !all(op -> op in ('A', 'B', 'O'), ops)
        throw(ArgumentError("splitting must contain only A, B, and O steps"))
    end
    counts = [count(==(op), ops) for op in ops]

    # Determine the need to recompute accelerations before B steps
    forces_known = !occursin(r"^.*B[^B]*A[^B]*$", String(ops))
    force_computation_steps = Vector{Bool}(undef, length(ops))
    for (i, op) in enumerate(ops)
        if op == 'O'
            force_computation_steps[i] = false
        elseif op == 'A'
            forces_known = false
            force_computation_steps[i] = false
        elseif forces_known
            force_computation_steps[i] = false
        else
            forces_known = true
            force_computation_steps[i] = true
        end
    end

    return ops, counts, force_computation_steps
end

function LangevinSplitting(; dt, temperature, friction, splitting, remove_CM_motion=1)
    parse_splitting(splitting) # Validate the splitting specifier early
    return LangevinSplitting{typeof(dt), typeof(temperature), typeof(friction), typeof(splitting)}(
                    dt, temperature, friction, splitting, Int(remove_CM_motion))
end

@inline function simulate!(sys::System{<:Any, <:Any, T},
                           sim::LangevinSplitting,
                           n_steps_or_time;
                           n_threads::Integer=Threads.nthreads(),
                           run_loggers=true,
                           shortcut=nothing,
                           init_step::Integer=0,
                           show_progress=default_show_progress(),
                           check_nans=default_check_nans(sys, sim),
                           rng=Random.default_rng(),
                           strictness=default_strictness()) where T
    check_simulate_inputs(init_step, run_loggers, strictness)
    if length(sys.constraints) > 0
        err_str = "LangevinSplitting is not compatible with constraints, " *
                  "constraints will be ignored"
        report_issue(err_str, strictness)
    end
    n_steps = calc_n_steps(n_steps_or_time, sim.dt)
    # virtual particles should get inv mass of 0 AND mass of 0
    # This way the O step doesn't change virtual site velocity
    M_inv = map(masses(sys), sys.virtual_site_flags) do m, vsf
        local x = inv(m)
        ifelse(vsf, zero(x), x)
    end
    splitting_ops, splitting_counts, force_computation_steps = parse_splitting(sim.splitting)
    n_o_steps = count(==('O'), splitting_ops)
    vel_scales = exp.((-sim.friction * sim.dt / max(n_o_steps, 1)) .* M_inv)
    kT = sim.temperature*sys.k
    vel_el_zero = zero(eltype(eltype(sys.velocities)))
    vel_scale_one_sq = abs2(oneunit(eltype(vel_scales)))
    noise_scales = oftype.(
        vel_el_zero,
        sqrt.(kT .* M_inv .* (vel_scale_one_sq .- (abs2.(vel_scales))))
    )
    # Seed the per step noise, only drawing from rng when there are O steps
    #   so that the random number stream is unchanged for other splittings
    philox_key  = (n_o_steps > 0 ? rand(rng, UInt64) : zero(UInt64))
    philox_ctr1 = (n_o_steps > 0 ? rand(rng, UInt64) : zero(UInt64))
    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    place_virtual_sites!(sys; n_threads=n_threads)
    init_step == 0 && !iszero(sim.remove_CM_motion) && remove_CM_motion!(sys)
    neighbors = find_neighbors(sys, sys.neighbor_finder, nothing, init_step, true;
                               n_threads=n_threads)
    forces_t = zero_forces(sys)
    buffers = init_buffers!(sys, n_threads)
    apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true;
                   n_threads=n_threads, strictness=strictness)
    forces!(forces_t, sys, neighbors, init_step, buffers, Val(false); n_threads=n_threads,
            visit_state=true, strictness=strictness)
    accels_t = calc_accels.(forces_t, masses(sys))

    effective_dts = [sim.dt / c for c in splitting_counts]

    check_nan_labels = ("coordinates", "velocities", "forces", "accelerations")
    check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                   check_nan_labels, init_step)
    fused = fuse_integrator_steps(sys)
    store_accels = !fused || check_nans

    progress = setup_progress(n_steps, show_progress)
    for step_n in (init_step + 1):(init_step + n_steps)
        # Whether the coordinates have changed since the neighbors were last found
        coords_moved = false
        for (j, op) in enumerate(splitting_ops)
            if op == 'A'
                A_step!(sys, effective_dts[j], n_threads, fused)
                coords_moved = true
            elseif op == 'B'
                # The neighbors are found after the coordinates are updated and before the
                #   forces are calculated, as for the other simulators
                if force_computation_steps[j] && coords_moved
                    neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                                               n_threads=n_threads)
                    coords_moved = false
                end
                B_step!(
                    sys,
                    forces_t,
                    buffers,
                    accels_t,
                    effective_dts[j],
                    force_computation_steps[j],
                    n_threads,
                    neighbors,
                    step_n,
                    strictness,
                    store_accels,
                )
            else # op == 'O'
                langevin_o_step!(
                    sys.velocities,
                    vel_scales,
                    noise_scales,
                    philox_ctr1,
                    philox_key,
                    T,
                )
                philox_ctr1 += UInt64(1)
            end
        end

        sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
        place_virtual_sites!(sys; n_threads=n_threads)
        # Remove drift after all splitting substeps and before loggers observe
        # the state.
        if !iszero(sim.remove_CM_motion) && step_n % sim.remove_CM_motion == 0
            remove_CM_motion!(sys)
        end

        if coords_moved
            neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                                       n_threads=n_threads)
        end

        apply_loggers!(sys, neighbors, step_n, buffers, run_loggers;
                       n_threads=n_threads, strictness=strictness)
        check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                       check_nan_labels, step_n)
        if shortcut_sim(shortcut, sys, buffers, neighbors, step_n; n_threads=n_threads)
            break
        end
        next_nograd!(progress)
    end
    return sys
end

function A_step!(sys, dt_eff, n_threads::Integer, fused::Bool=false)
    drift_wrap!(sys, dt_eff, fused)
    place_virtual_sites!(sys; n_threads=n_threads)
    return sys
end

# Without `store_accels` the accelerations are not stored, see `kick_velocities!`
function B_step!(sys, forces_t, buffers, accels_t, dt_eff, compute_forces::Bool,
                 n_threads::Integer, neighbors, step_n::Integer, strictness,
                 store_accels::Bool=true)
    if compute_forces
        forces!(forces_t, sys, neighbors, step_n, buffers, Val(false); n_threads=n_threads,
                visit_state=true, strictness=strictness)
    end
    kick_velocities!(sys.velocities, accels_t, forces_t, masses(sys), dt_eff, store_accels,
                     compute_forces)
    return sys
end

"""
    OverdampedLangevin(; <keyword arguments>)

Simulates the overdamped Langevin equation using the Euler-Maruyama method.

Not compatible with constraints, will print a warning and continue
without applying constraints.
Not compatible with virial calculation.
Not compatible with gradient calculation using Enzyme.

# Arguments
- `dt::S`: the time step of the simulation.
- `temperature::K`: the equilibrium temperature of the simulation.
- `friction::F`: the friction coefficient of the simulation, e.g. 1.0u"ps^-1".
- `remove_CM_motion=1`: remove the center of mass motion every this number of steps,
    set to `false` or `0` to not remove center of mass motion.
"""
struct OverdampedLangevin{S, K, F}
    dt::S
    temperature::K
    friction::F
    remove_CM_motion::Int
end

function OverdampedLangevin(; dt, temperature, friction, remove_CM_motion=1)
    return OverdampedLangevin(dt, temperature, friction, Int(remove_CM_motion))
end

@inline function simulate!(sys,
                           sim::OverdampedLangevin,
                           n_steps_or_time;
                           n_threads::Integer=Threads.nthreads(),
                           run_loggers=true,
                           shortcut=nothing,
                           init_step::Integer=0,
                           show_progress=default_show_progress(),
                           check_nans=default_check_nans(sys, sim),
                           rng=Random.default_rng(),
                           strictness=default_strictness())
    check_simulate_inputs(init_step, run_loggers, strictness)
    if length(sys.constraints) > 0
        err_str = "OverdampedLangevin is not compatible with constraints, " *
                  "constraints will be ignored"
        report_issue(err_str, strictness)
    end
    n_steps = calc_n_steps(n_steps_or_time, sim.dt)
    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    place_virtual_sites!(sys; n_threads=n_threads)
    init_step == 0 && !iszero(sim.remove_CM_motion) && remove_CM_motion!(sys)
    neighbors = find_neighbors(sys, sys.neighbor_finder, nothing, init_step, true;
                               n_threads=n_threads)
    forces_t = zero_forces(sys)
    buffers = init_buffers!(sys, n_threads)
    apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true;
                   n_threads=n_threads, strictness=strictness)
    accels_t = calc_accels.(forces_t, masses(sys))
    noise = zero(sys.velocities)
    noise_prefac = sqrt((2 / sim.friction) * sim.dt)
    check_nan_labels = ("coordinates", "velocities", "forces", "accelerations", "noise")
    check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t, noise),
                                   check_nan_labels, init_step)

    progress = setup_progress(n_steps, show_progress)
    for step_n in (init_step + 1):(init_step + n_steps)
        forces!(forces_t, sys, neighbors, step_n, buffers, Val(false); n_threads=n_threads,
                visit_state=true, strictness=strictness)
        accels_t .= calc_accels.(forces_t, masses(sys))

        random_velocities!(noise, sys, sim.temperature; rng=rng)
        sys.coords .+= (accels_t ./ sim.friction) .* sim.dt .+ noise_prefac .* noise
        sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
        place_virtual_sites!(sys; n_threads=n_threads)

        # Overdamped dynamics advance coordinates directly; removing velocity
        # drift here only affects the velocity state seen by loggers.
        if !iszero(sim.remove_CM_motion) && step_n % sim.remove_CM_motion == 0
            remove_CM_motion!(sys)
        end

        neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                                   n_threads=n_threads)

        apply_loggers!(sys, neighbors, step_n, buffers, run_loggers; n_threads=n_threads,
                       strictness=strictness, current_forces=forces_t)
        check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t, noise),
                                       check_nan_labels, step_n)
        if shortcut_sim(shortcut, sys, buffers, neighbors, step_n; n_threads=n_threads,
                        current_forces=forces_t)
            break
        end
        next_nograd!(progress)
    end
    return sys
end

@doc raw"""
    NoseHoover(; <keyword arguments>)

The Nosé-Hoover chain integrator, an NVT simulator that couples the system to a chain of
thermostats.

This follows the `NoseHooverIntegrator` in OpenMM, which uses the "middle" leapfrog scheme
of [Zhang et al. 2019](https://doi.org/10.1021/acs.jpca.9b02771) with the Nosé-Hoover chain
of [Martyna et al. 1992](https://doi.org/10.1063/1.463940) propagated using the multiple
time step and Yoshida-Suzuki factorization of
[Martyna et al. 1996](https://doi.org/10.1080/00268979600100761).
As with [`Langevin`](@ref), the velocities are stored as in leapfrog, offset by half a
time step behind the positions.

The equations of motion for a chain of ``M`` thermostats are
```math
\begin{aligned}
\dot{\bf{r}}_i &= \bf{v}_i \\
\dot{\bf{v}}_i &= \frac{\bf{F}_i}{m_i} - v_{\xi_1} \bf{v}_i \\
\dot{\xi}_j &= v_{\xi_j} \\
\dot{v}_{\xi_j} &= G_j - v_{\xi_j} v_{\xi_{j+1}} \quad (j < M) \\
\dot{v}_{\xi_M} &= G_M
\end{aligned}
```
where the forces on the thermostats are
```math
G_1 = \frac{1}{Q_1} \left( \sum_i m_i \bf{v}_i^2 - N_\mathrm{df} k T \right), \qquad
G_j = \frac{1}{Q_j} \left( Q_{j-1} v_{\xi_{j-1}}^2 - k T \right) \quad (j > 1)
```
and the thermostat masses are ``Q_1 = N_\mathrm{df} k T \tau^2`` and ``Q_j = k T \tau^2``
for ``j > 1``.
``T`` is the target temperature, ``\tau`` is `damping` and ``N_\mathrm{df}`` is the number
of degrees of freedom of the system, which accounts for constraints and the removal of
center of mass motion.
``\tau`` is the inverse of the collision frequency used by OpenMM and ``\tau_T / 2\pi``
for the oscillation period ``\tau_T`` used by GROMACS.

Each time step ``\Delta t`` consists of
```math
\begin{aligned}
\bf{v}_i &\leftarrow \bf{v}_i + \frac{\bf{F}_i}{m_i} \Delta t \\
\bf{r}_i &\leftarrow \bf{r}_i + \bf{v}_i \frac{\Delta t}{2} \\
\bf{v}_i &\leftarrow s \bf{v}_i \\
\bf{r}_i &\leftarrow \bf{r}_i + \bf{v}_i \frac{\Delta t}{2}
\end{aligned}
```
with the forces calculated at the start of the step.
If there are constraints, velocity constraints are applied after the first update and
position constraints after the last update, with the velocities corrected by the
constrained displacement divided by ``\Delta t``.
The velocity scale factor ``s`` is found by propagating the chain over ``\Delta t`` in
`n_mts` multiple time steps, each split into `n_yoshida_suzuki` steps of length
``\delta = w_k \Delta t / n_\mathrm{mts}`` with Yoshida-Suzuki weights ``w_k``.
Starting from ``s = 1``, each of these steps is
```math
\begin{aligned}
v_{\xi_M} &\leftarrow v_{\xi_M} + \frac{\delta}{2} G_M \\
v_{\xi_j} &\leftarrow v_{\xi_j} e^{-\delta v_{\xi_{j+1}} / 2} +
    \frac{\delta}{2} G_j e^{-\delta v_{\xi_{j+1}} / 4} \quad (j = M - 1, \ldots, 1) \\
s &\leftarrow s e^{-\delta v_{\xi_1}} \\
\xi_j &\leftarrow \xi_j + \delta v_{\xi_j} \quad (j = 1, \ldots, M) \\
v_{\xi_j} &\leftarrow v_{\xi_j} e^{-\delta v_{\xi_{j+1}} / 2} +
    \frac{\delta}{2} G_j e^{-\delta v_{\xi_{j+1}} / 4} \quad (j = 1, \ldots, M - 1) \\
v_{\xi_M} &\leftarrow v_{\xi_M} + \frac{\delta}{2} G_M
\end{aligned}
```
where the kinetic energy in ``G_1`` is that of the velocities after the first position
update scaled by ``s^2``, ``G_1`` is updated after ``s`` and each ``G_{j+1}`` is updated
after ``v_{\xi_j}``.
The chain is not propagated if the kinetic energy is close to zero.

The quantity
```math
H = \sum_i \frac{1}{2} m_i \bf{v}_i^2 + V(\bf{r}) +
    \sum_{j=1}^M \frac{1}{2} Q_j v_{\xi_j}^2 + N_\mathrm{df} k T \xi_1 +
    \sum_{j=2}^M k T \xi_j
```
is conserved, apart from the error arising from the finite time step, if no coupling is
used.
The thermostat terms are the heat bath energy.
The following keyword arguments are given to the loggers each step and can be used
in a [`GeneralObservableLogger`](@ref), for example to log ``H``:
- `current_forces`: the forces used to update the velocities during the step.
- `heat_bath_energy`: the heat bath energy, in the energy units of the system.
- `thermostat_positions`: a vector of the thermostat positions ``\xi_j``.
- `thermostat_velocities`: a vector of the thermostat velocities ``v_{\xi_j}``, as numbers
    in the inverse time units of `dt`.
The vectors are modified during the simulation so should be copied if stored.

The thermostat positions and velocities start at zero on each call to
[`simulate!`](@ref), so two calls to [`simulate!`](@ref) are not the same as one longer
call.

# Arguments
- `dt::T`: the time step of the simulation.
- `temperature::K`: the equilibrium temperature of the simulation.
- `damping::D=100*dt`: the time scale ``\tau`` of the coupling to the thermostats.
- `chain_length::Integer=3`: the number of thermostats in the chain ``M``.
- `n_mts::Integer=3`: the number of multiple time steps used to propagate the chain
    over each time step.
- `n_yoshida_suzuki::Integer=7`: the number of Yoshida-Suzuki steps used for each
    multiple time step, 1, 3, 5 or 7.
- `coupling::C=nothing`: the coupling which applies during the simulation.
- `remove_CM_motion=1`: remove the center of mass motion every this number of steps,
    set to `false` or `0` to not remove center of mass motion.
"""
struct NoseHoover{T, K, D, C}
    dt::T
    temperature::K
    damping::D
    chain_length::Int
    n_mts::Int
    n_yoshida_suzuki::Int
    coupling::C
    remove_CM_motion::Int
end

function NoseHoover(; dt, temperature, damping=100*dt, chain_length::Integer=3,
                    n_mts::Integer=3, n_yoshida_suzuki::Integer=7, coupling=nothing,
                    remove_CM_motion=1)
    if temperature <= zero(temperature)
        throw(ArgumentError("temperature must be positive, found $temperature"))
    end
    if damping <= zero(damping)
        throw(ArgumentError("damping must be positive, found $damping"))
    end
    if chain_length < 1
        throw(ArgumentError("chain_length must be at least 1, found $chain_length"))
    end
    if n_mts < 1
        throw(ArgumentError("n_mts must be at least 1, found $n_mts"))
    end
    if !(n_yoshida_suzuki in (1, 3, 5, 7))
        throw(ArgumentError("n_yoshida_suzuki must be 1, 3, 5 or 7, found " *
                            "$n_yoshida_suzuki"))
    end
    return NoseHoover(dt, temperature, damping, Int(chain_length), Int(n_mts),
                      Int(n_yoshida_suzuki), coupling, Int(remove_CM_motion))
end

# The weights of the Yoshida-Suzuki factorization, as in OpenMM
function yoshida_suzuki_weights(::Type{T}, n::Integer) where T
    if n == 1
        return T[1]
    elseif n == 3
        return T[0.828981543588751, -0.657963087177502, 0.828981543588751]
    elseif n == 5
        return T[0.2967324292201065, 0.2967324292201065, -0.186929716880426,
                 0.2967324292201065, 0.2967324292201065]
    elseif n == 7
        return T[0.784513610477560, 0.235573213359357, -1.17767998417887, 1.31518632068391,
                 -1.17767998417887, 0.235573213359357, 0.784513610477560]
    else
        throw(ArgumentError("n_yoshida_suzuki must be 1, 3, 5 or 7, found $n"))
    end
end

# The mass of thermostat j divided by the mass of thermostat j + 1
nose_hoover_mass_ratio(j::Integer, n_dof::Integer, ::Type{T}) where {T} =
                                                            (j == 1 ? T(n_dof) : one(T))

# Propagate a Nosé-Hoover chain over the time step dt and return the factor by which to
#   scale the velocities
# ke_ratio is the kinetic energy divided by its target value, 2K / (N_df kT), and ω2 is the
#   inverse square of the damping time, with times as numbers in the same units
function propagate_nose_hoover_chain!(chain_pos, chain_vel, chain_force, ke_ratio,
                                      n_dof::Integer, ω2, dt, n_mts::Integer, ys_weights)
    T = eltype(chain_vel)
    ke_ratio = T(ke_ratio)
    # Skip if the kinetic energy is below 5e-9 kT, close to the 1e-8 kJ/mol cutoff in
    #   OpenMM at room temperature, as there is nothing to scale
    if n_dof * ke_ratio < T(1e-8)
        return one(T)
    end
    M = length(chain_vel)
    scale = one(T)
    chain_force[1] = ω2 * (ke_ratio - 1)
    for j in 1:(M - 1)
        chain_force[j + 1] = nose_hoover_mass_ratio(j, n_dof, T) * chain_vel[j]^2 - ω2
    end
    for _ in 1:n_mts
        for w in ys_weights
            wdt = w * dt / n_mts
            chain_vel[M] += wdt * chain_force[M] / 2
            for j in (M - 1):-1:1
                aa = exp(-wdt * chain_vel[j + 1] / 4)
                chain_vel[j] = aa * (aa * chain_vel[j] + wdt * chain_force[j] / 2)
            end
            scale *= exp(-wdt * chain_vel[1])
            for j in 1:M
                chain_pos[j] += wdt * chain_vel[j]
            end
            chain_force[1] = ω2 * (scale^2 * ke_ratio - 1)
            for j in 1:(M - 1)
                aa = exp(-wdt * chain_vel[j + 1] / 4)
                chain_vel[j] = aa * (aa * chain_vel[j] + wdt * chain_force[j] / 2)
                mass_ratio = nose_hoover_mass_ratio(j, n_dof, T)
                chain_force[j + 1] = mass_ratio * chain_vel[j]^2 - ω2
            end
            chain_vel[M] += wdt * chain_force[M] / 2
        end
    end
    return scale
end

# The heat bath energy of a Nosé-Hoover chain divided by kT
function nose_hoover_heat_bath_energy(chain_pos, chain_vel, n_dof::Integer, ω2)
    T = eltype(chain_vel)
    e = zero(T)
    for j in eachindex(chain_pos, chain_vel)
        prefac = (j == 1 ? T(n_dof) : one(T))
        e += prefac * (chain_vel[j]^2 / (2 * ω2) + chain_pos[j])
    end
    return e
end

# The state of the thermostat chain during a simulation, with times as numbers in the
#   units of dt
# On the GPU the chain is propagated on the device to avoid synchronizing every step, and
#   the host arrays are copies for the loggers that are updated when required
# The chain uses the high precision float type on the host and the system float type on
#   the GPU, where Float64 operations in a single thread can be slow
# On the GPU `twice_ke` holds the sum of m * v^2 over the atoms found each step, see
#   `nose_hoover_chain_gpu!`
struct NoseHooverChainState{FT, V, W, H, S, K}
    positions::V
    velocities::V
    forces::V
    ys_weights::W
    positions_host::H
    velocities_host::H
    vel_scale::S
    twice_ke::K
    n_dof::Int
    n_mts::Int
    dt::FT
    ω2::FT
    ke_ratio_factor::FT
end

nose_hoover_float_type(::System{<:Any, <:Any, T, TH}) where {T, TH} = TH
nose_hoover_float_type(::System{<:Any, <:AbstractGPUArray, T, TH}) where {T, TH} = T

nose_hoover_storage(x, sys) = x
nose_hoover_storage(x, sys::System{<:Any, AT}) where {AT <: AbstractGPUArray} =
                                                                to_device(copy(x), AT)

nose_hoover_vel_scale(sys) = nothing
nose_hoover_vel_scale(sys::System{<:Any, AT, T}) where {AT <: AbstractGPUArray, T} =
                                                                to_device(ones(T, 1), AT)

nose_hoover_twice_ke(sys) = nothing
nose_hoover_twice_ke(sys::System{<:Any, AT, T, TH}) where {AT <: AbstractGPUArray, T, TH} =
                                                                to_device(zeros(TH, 1), AT)

function NoseHooverChainState(sys, sim::NoseHoover)
    FT = nose_hoover_float_type(sys)
    n_dof = sys.df
    kT = sys.k * sim.temperature
    # Converts the sum of m * v^2 into the ratio of the kinetic energy to its target value
    ke_ratio_factor = FT(uconvert(NoUnits, oneunit(eltype(masses(sys))) *
                                  oneunit(eltype(eltype(sys.velocities)))^2 / (n_dof * kT)))
    positions_host = zeros(FT, sim.chain_length)
    velocities_host = zeros(FT, sim.chain_length)
    ys_weights = yoshida_suzuki_weights(FT, sim.n_yoshida_suzuki)
    return NoseHooverChainState(
        nose_hoover_storage(positions_host, sys),
        nose_hoover_storage(velocities_host, sys),
        nose_hoover_storage(zeros(FT, sim.chain_length), sys),
        nose_hoover_storage(ys_weights, sys),
        positions_host,
        velocities_host,
        nose_hoover_vel_scale(sys),
        nose_hoover_twice_ke(sys),
        n_dof,
        sim.n_mts,
        FT(ustrip(sim.dt)),
        inv(FT(ustrip(unit(sim.dt), sim.damping)))^2,
        ke_ratio_factor,
    )
end

# Scale the velocities using the thermostat chain and update the coordinates by half a
#   time step
function nose_hoover_scale_and_drift!(sys::System{<:Any, <:Any, T, TH}, chain,
                                      dt_div2) where {T, TH}
    ke_ratio = sum_mass_vel_sq(masses(sys), sys.velocities, TH) * chain.ke_ratio_factor
    vel_scale = propagate_nose_hoover_chain!(chain.positions, chain.velocities, chain.forces,
                                             ke_ratio, chain.n_dof, chain.ω2, chain.dt,
                                             chain.n_mts, chain.ys_weights)
    sys.velocities .*= T(vel_scale)
    sys.coords .= muladd.(dt_div2, sys.velocities, sys.coords)
    return sys
end

function nose_hoover_scale_and_drift!(sys::System{<:Any, <:AbstractGPUArray, T, TH},
                                      chain, dt_div2) where {T, TH}
    nose_hoover_chain_gpu!(sys, chain)
    backend = get_backend(sys.velocities)
    kernel_scale! = nose_hoover_scale_drift_kernel!(backend)
    kernel_scale!(sys.coords, sys.velocities, chain.vel_scale, dt_div2;
                  ndrange=length(sys.velocities))
    return sys
end

const twice_ke_threads = 256

#=
Propagate the chain on the GPU, leaving the velocity scaling in `chain.vel_scale`.
The kinetic energy stays on the device. It is summed into `chain.twice_ke`, which the
chain kernel sets back to zero, rather than by `mapreduce`, which allocates two arrays each
step. Arrays allocated each step are only freed when the garbage collector runs, and many
waiting to be freed slowed the steps by a third.
=#
function nose_hoover_chain_gpu!(sys::System{<:Any, <:AbstractGPUArray, T, TH},
                                chain) where {T, TH}
    backend = get_backend(sys.velocities)
    n_groups = cld(length(sys.velocities), twice_ke_threads)
    kernel_ke! = twice_ke_kernel!(backend, twice_ke_threads)
    launch_kernel!(kernel_ke!, chain.twice_ke, masses(sys), sys.velocities, Val(TH);
                   ndrange=n_groups * twice_ke_threads)
    kernel_chain! = nose_hoover_chain_kernel!(backend, 1)
    launch_kernel!(kernel_chain!, chain.vel_scale, chain.positions, chain.velocities,
                   chain.forces, chain.twice_ke, chain.ys_weights, chain.ke_ratio_factor,
                   chain.n_dof, chain.ω2, chain.dt, chain.n_mts; ndrange=1)
    return chain
end

# Add the sum of m * v^2 over the atoms to `twice_ke[1]`, summed in each workgroup and then
#   added atomically. The range is a whole number of workgroups so that every work item
#   reaches the synchronizations.
@kernel inbounds=true function twice_ke_kernel!(twice_ke, @Const(masses), @Const(velocities),
                                                ::Val{TH}) where TH
    i = @index(Global, Linear)
    tid = @index(Local, Linear)
    partial = @localmem TH (twice_ke_threads,)
    partial[tid] = (i <= length(velocities) ? mass_vel_sq(masses[i], velocities[i], TH) :
                                              zero(TH))
    @synchronize
    stride = twice_ke_threads ÷ 2
    while stride > 0
        if tid <= stride
            partial[tid] += partial[tid + stride]
        end
        @synchronize
        stride ÷= 2
    end
    if tid == 1
        Atomix.@atomic twice_ke[1] += partial[1]
    end
end

#=
The two half drifts of a Nosé-Hoover step on the GPU and the scaling of the velocities by
the chain between them, in one pass over the atoms, doing what the half drift before
`nose_hoover_scale_and_drift!`, it, and the stores or wrapping around them do. The kinetic
energy is found before the first half drift, which does not change the velocities. With
`store` the coordinates before the drifts are stored in `coord_storage` and minus the
coordinates after them divided by `dt` in `vel_storage`, for
`apply_position_constraints_wrap!`. Without `store` the coordinates are wrapped into the
box.
=#
function nose_hoover_drift_fused!(sys, chain, dt_div2, dt, coord_storage, vel_storage,
                                  ::Val{store}) where store
    nose_hoover_chain_gpu!(sys, chain)
    backend = get_backend(sys.velocities)
    kernel! = nose_hoover_drift_fused_kernel!(backend, 256)
    launch_kernel!(kernel!, sys.coords, sys.velocities, coord_storage, vel_storage,
                   chain.vel_scale, dt_div2, dt, sys.boundary, Val(store);
                   ndrange=length(sys.velocities))
    return sys
end

@kernel inbounds=true function nose_hoover_drift_fused_kernel!(coords, velocities,
                    coord_storage, vel_storage, @Const(vel_scale), dt_div2, dt, boundary,
                    ::Val{store}) where store
    i = @index(Global, Linear)
    if i <= length(velocities)
        x = coords[i]
        if store
            coord_storage[i] = x
        end
        v = velocities[i]
        x = muladd(dt_div2, v, x)
        v = v * vel_scale[1]
        velocities[i] = v
        x = muladd(dt_div2, v, x)
        if store
            coords[i] = x
            vel_storage[i] = -x / dt
        else
            coords[i] = wrap_coords(x, boundary)
        end
    end
end

# Also sets `twice_ke` back to zero for the next step
@kernel function nose_hoover_chain_kernel!(vel_scale, chain_pos, chain_vel, chain_force,
                                           twice_ke, ys_weights, ke_ratio_factor,
                                           n_dof, ω2, dt, n_mts)
    i = @index(Global, Linear)
    @inbounds if i == 1
        ke_ratio = convert(eltype(chain_vel), twice_ke[1]) * ke_ratio_factor
        twice_ke[1] = zero(eltype(twice_ke))
        vel_scale[1] = propagate_nose_hoover_chain!(chain_pos, chain_vel, chain_force,
                                                    ke_ratio, n_dof, ω2, dt, n_mts,
                                                    ys_weights)
    end
end

@kernel function nose_hoover_scale_drift_kernel!(coords, velocities, @Const(vel_scale),
                                                 dt_div2)
    i = @index(Global, Linear)
    @inbounds if i <= length(velocities)
        v = velocities[i] * vel_scale[1]
        velocities[i] = v
        coords[i] = muladd(dt_div2, v, coords[i])
    end
end

# The heat bath energy, with the chain state copied to the host arrays if required
function nose_hoover_heat_bath_energy!(chain::NoseHooverChainState, kT_energy)
    if chain.positions !== chain.positions_host
        copyto!(chain.positions_host, chain.positions)
        copyto!(chain.velocities_host, chain.velocities)
    end
    return nose_hoover_heat_bath_energy(chain.positions_host, chain.velocities_host,
                                        chain.n_dof, chain.ω2) * kT_energy
end

# On the host the heat bath energy is cheap so it is always calculated, on the GPU the
#   chain state is only copied to the host when a logger may run
nose_hoover_logger_values_needed(sys, step_n, run_loggers) = true

function nose_hoover_logger_values_needed(sys::System{<:Any, <:AbstractGPUArray}, step_n,
                                          run_loggers)
    return any_logger_may_log_on_step(sys.loggers, step_n, run_loggers)
end

@inline function simulate!(sys::System{<:Any, <:Any, T, TH},
                           sim::NoseHoover,
                           n_steps_or_time;
                           n_threads::Integer=Threads.nthreads(),
                           run_loggers=true,
                           shortcut=nothing,
                           init_step::Integer=0,
                           show_progress=default_show_progress(),
                           check_nans=default_check_nans(sys, sim),
                           rng=Random.default_rng(),
                           strictness=default_strictness()) where {T, TH}
    check_simulate_inputs(init_step, run_loggers, strictness)
    n_dof = sys.df
    if n_dof < 1
        throw(ArgumentError("NoseHoover requires a system with at least one degree of " *
                            "freedom, found $n_dof"))
    end
    n_steps = calc_n_steps(n_steps_or_time, sim.dt)
    needs_vir, needs_vir_steps = needs_virial_schedule(sim.coupling, sys.loggers, run_loggers)
    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    place_virtual_sites!(sys; n_threads=n_threads)
    init_step == 0 && !iszero(sim.remove_CM_motion) && remove_CM_motion!(sys)
    neighbors = find_neighbors(sys, sys.neighbor_finder, nothing, init_step, true;
                               n_threads=n_threads)
    forces_t = zero_forces(sys)
    accels_t = calc_accels.(forces_t, masses(sys))
    buffers = init_buffers!(sys, n_threads)

    chain = NoseHooverChainState(sys, sim)
    kT_energy = TH(ustrip(sys.energy_units, sys.k * sim.temperature)) * sys.energy_units
    heat_bath_energy = zero(kT_energy)

    needs_vir_init = needs_virial_on_step(needs_vir, needs_vir_steps, init_step)
    if needs_vir_init
        forces!(forces_t, sys, neighbors, init_step, buffers, Val(true); n_threads=n_threads,
                visit_state=true, strictness=strictness)
        accels_t .= calc_accels.(forces_t, masses(sys))
        merge_initial_constraint_virial!(buffers, sys, init_step, true, accels_t;
                                         n_threads=n_threads, strictness=strictness)
        apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true;
                       n_threads=n_threads, strictness=strictness, current_forces=forces_t,
                       heat_bath_energy=heat_bath_energy,
                       thermostat_positions=chain.positions_host,
                       thermostat_velocities=chain.velocities_host)
    else
        apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true;
                       n_threads=n_threads, strictness=strictness,
                       heat_bath_energy=heat_bath_energy,
                       thermostat_positions=chain.positions_host,
                       thermostat_velocities=chain.velocities_host)
    end
    using_constraints = (length(sys.constraints) > 0)
    if using_constraints
        cons_coord_storage = zero(sys.coords)
        cons_vel_storage = zero(sys.velocities)
    end
    dt_div2 = sim.dt / 2
    check_nan_labels = ("coordinates", "velocities", "forces", "accelerations")
    check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                   check_nan_labels, init_step)
    fused = fuse_integrator_steps(sys)
    store_accels = !fused || check_nans

    progress = setup_progress(n_steps, show_progress)
    for step_n in (init_step + 1):(init_step + n_steps)
        needs_vir_step = needs_virial_on_step(needs_vir, needs_vir_steps, step_n)
        forces!(forces_t, sys, neighbors, step_n, buffers, Val(needs_vir_step);
                n_threads=n_threads, visit_state=true, strictness=strictness)
        kick_velocities!(sys.velocities, accels_t, forces_t, masses(sys), sim.dt,
                         store_accels)
        if using_constraints
            prepare_constraint_virial!(buffers, sys, step_n, needs_vir_step)
            vel_context = velocity_constraint_context(buffers, sys, step_n, sim.dt,
                                                      needs_vir_step, sim)
            apply_velocity_constraints!(sys; context=vel_context, n_threads=n_threads,
                                        strictness=strictness)
        end
        if fused && using_constraints
            nose_hoover_drift_fused!(sys, chain, dt_div2, sim.dt, cons_coord_storage,
                                     cons_vel_storage, Val(true))
        elseif fused
            nose_hoover_drift_fused!(sys, chain, dt_div2, sim.dt, nothing, nothing,
                                     Val(false))
        else
            if using_constraints
                cons_coord_storage .= sys.coords
            end
            sys.coords .= muladd.(dt_div2, sys.velocities, sys.coords)
            nose_hoover_scale_and_drift!(sys, chain, dt_div2)
        end

        if using_constraints
            pos_context = position_constraint_context(buffers, sys, step_n, sim.dt,
                                                      needs_vir_step, sim)
            if fused
                # Also wraps the coordinates
                apply_position_constraints_wrap!(sys, cons_coord_storage, cons_vel_storage,
                                                 sim.dt; context=pos_context,
                                                 n_threads=n_threads, strictness=strictness)
            else
                apply_position_constraints!(sys, cons_coord_storage, cons_vel_storage,
                                            sim.dt; context=pos_context, n_threads=n_threads,
                                            strictness=strictness)
            end
            merge_constraint_virial_if_needed!(buffers, sys, step_n, needs_vir_step)
        end
        if !fused
            sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
        end
        place_virtual_sites!(sys; n_threads=n_threads)
        neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                                   n_threads=n_threads)

        if !iszero(sim.remove_CM_motion) && step_n % sim.remove_CM_motion == 0
            remove_CM_motion!(sys)
        end

        recompute_forces = apply_coupling!(sys, buffers, sim.coupling, sim, neighbors, step_n;
                                           n_threads=n_threads, rng=rng, strictness=strictness)

        if recompute_forces
            neighbors = refind_neighbors(sys, neighbors, step_n; n_threads=n_threads)
        end

        if nose_hoover_logger_values_needed(sys, step_n, run_loggers)
            heat_bath_energy = nose_hoover_heat_bath_energy!(chain, kT_energy)
        end
        apply_loggers!(sys, neighbors, step_n, buffers, run_loggers; n_threads=n_threads,
                       strictness=strictness, current_forces=forces_t,
                       heat_bath_energy=heat_bath_energy,
                       thermostat_positions=chain.positions_host,
                       thermostat_velocities=chain.velocities_host)
        check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                       check_nan_labels, step_n)
        if shortcut_sim(shortcut, sys, buffers, neighbors, step_n; n_threads=n_threads,
                        current_forces=forces_t)
            break
        end
        next_nograd!(progress)
    end
    return sys
end

abstract type AbstractMTSIntegrator{NF, NP, NS, NG} end

"""
    MTSIntegrator(; <keyword arguments>)

The rRESPA multiple time step integration algorithm.

See [Tuckerman et al. 1992](https://doi.org/10.1063/1.463137).
This integrator allows different interactions to be evaluated at different frequencies,
so more expensive interactions can be calculated less frequently.

The fraction arguments correspond to the number of times each interaction is applied
per outer step.
For example, if your system had two pairwise interactions and three specific interactions
you could pass `pi_fractions=(1, 1)` and `si_fractions=(2, 4)`.
With a `dt` of 4 fs this means that the pairwise interactions are evaluated once per outer
time step (every 4 fs), the first specific interaction twice (every 2 fs), and the second
specific interaction four times (every 1 fs).
All fractions should be multiples of previous fractions, and at least one fraction must
be 1.
When simulating, `n_steps` is the number of outer steps.
Coupling, removing the center of mass motion and running loggers applies per outer time step.

With `inner_step_neighbors=false` and a neighbor finder with `auto_update=true`, the
neighbors are checked before every force calculation that uses them at coordinates that
have changed since they were last checked, and rebuilt if needed.
With a neighbor finder with `auto_update=false`, the neighbors are found once per outer
step on the schedule of the neighbor finder, after the coordinates are updated and before
the interactions evaluated once per outer step.
Interactions evaluated more often then use these neighbors throughout the next outer
step, so if any pairwise interactions are evaluated more than once per outer step the
neighbor finder should use a buffer distance sufficient to cover atomic motion over
an outer step.

# Arguments
- `dt::T`: the outer time step of the simulation.
- `pi_fractions`: the number of times each pairwise interaction is evaluated per outer
    timestep, should be a tuple of integers with the same length as `sys.pairwise_inters`.
- `si_fractions`: the number of times each specific interaction is evaluated per outer
    timestep, should be a tuple of integers with the same length as `sys.specific_inter_lists`.
- `gi_fractions`: the number of times each general interaction is evaluated per outer
    timestep, should be a tuple of integers with the same length as `sys.general_inters`.
- `coupling::C=nothing`: the coupling which applies each outer step during the simulation.
- `remove_CM_motion=1`: remove the center of mass motion every this number of outer steps,
    set to `false` or `0` to not remove center of mass motion.
- `inner_step_neighbors=false`: whether to force recomputation of the neighbors at every
    inner step, useful when force calculation is slow compared to neighbor finding. If used,
    the `auto_update` and `n_steps` arguments of the neighbor finder are ignored.
"""
struct MTSIntegrator{NF, NP, NS, NG, S, C} <: AbstractMTSIntegrator{NF, NP, NS, NG}
    ordered_fractions::NTuple{NF, Int}
    pi_fractions::NTuple{NP, Int}
    si_fractions::NTuple{NS, Int}
    gi_fractions::NTuple{NG, Int}
    dt::S
    coupling::C
    remove_CM_motion::Int
    inner_step_neighbors::Bool
end

"""
    MTSLangevinIntegrator(; <keyword arguments>)

The BAOAB-RESPA multiple time step algorithm for constant temperature dynamics.

See [Tuckerman et al. 1992](https://doi.org/10.1063/1.463137) and
[Lagardère et al. 2019](https://doi.org/10.1021/acs.jpclett.9b00901).
This integrator allows different interactions to be evaluated at different frequencies,
so more expensive interactions can be calculated less frequently.

The fraction arguments correspond to the number of times each interaction is applied
per outer step.
For example, if your system had two pairwise interactions and three specific interactions
you could pass `pi_fractions=(1, 1)` and `si_fractions=(2, 4)`.
With a `dt` of 4 fs this means that the pairwise interactions are evaluated once per outer
time step (every 4 fs), the first specific interaction twice (every 2 fs), and the second
specific interaction four times (every 1 fs).
All fractions should be multiples of previous fractions, and at least one fraction must
be 1.
When simulating, `n_steps` is the number of outer steps.
Coupling, removing the center of mass motion and running loggers applies per outer time step.

With `inner_step_neighbors=false` and a neighbor finder with `auto_update=true`, the
neighbors are checked before every force calculation that uses them at coordinates that
have changed since they were last checked, and rebuilt if needed.
With a neighbor finder with `auto_update=false`, the neighbors are found once per outer
step on the schedule of the neighbor finder, after the coordinates are updated and before
the interactions evaluated once per outer step.
Interactions evaluated more often then use these neighbors throughout the next outer
step, so if any pairwise interactions are evaluated more than once per outer step the
neighbor finder should use a buffer distance sufficient to cover atomic motion over
an outer step.

# Arguments
- `dt::T`: the outer time step of the simulation.
- `temperature::K`: the equilibrium temperature of the simulation.
- `friction::F`: the friction coefficient of the simulation, e.g. 1.0u"ps^-1".
- `pi_fractions`: the number of times each pairwise interaction is evaluated per outer
    timestep, should be a tuple of integers with the same length as `sys.pairwise_inters`.
- `si_fractions`: the number of times each specific interaction is evaluated per outer
    timestep, should be a tuple of integers with the same length as `sys.specific_inter_lists`.
- `gi_fractions`: the number of times each general interaction is evaluated per outer
    timestep, should be a tuple of integers with the same length as `sys.general_inters`.
- `coupling::C=nothing`: the coupling which applies each outer step during the simulation.
- `remove_CM_motion=1`: remove the center of mass motion every this number of outer steps,
    set to `false` or `0` to not remove center of mass motion.
- `inner_step_neighbors=false`: whether to force recomputation of the neighbors at every
    inner step, useful when force calculation is slow compared to neighbor finding. If used,
    the `auto_update` and `n_steps` arguments of the neighbor finder are ignored.
"""
struct MTSLangevinIntegrator{NF, NP, NS, NG, S, K, F, C, T} <: AbstractMTSIntegrator{NF, NP, NS, NG}
    ordered_fractions::NTuple{NF, Int}
    pi_fractions::NTuple{NP, Int}
    si_fractions::NTuple{NS, Int}
    gi_fractions::NTuple{NG, Int}
    dt::S
    temperature::K
    friction::F
    coupling::C
    remove_CM_motion::Int
    vel_scale::T
    noise_scale::T
    inner_step_neighbors::Bool
end

check_integer(x) = iszero(length(x)) || all(i -> i isa Integer, x)

function setup_mts_integrator(pi_fractions, si_fractions, gi_fractions)
    if iszero(length(pi_fractions)) && iszero(length(si_fractions)) && iszero(length(gi_fractions))
        throw(ArgumentError("MTSIntegrator requires one of pi_fractions, si_fractions " *
                            "or gi_fractions to be provided"))
    end
    if !check_integer(pi_fractions) || !check_integer(si_fractions) || !check_integer(gi_fractions)
        throw(ArgumentError("MTSIntegrator requires pi_fractions, si_fractions and " *
                            "gi_fractions to consist of integers"))
    end
    fractions_set = Set((pi_fractions..., si_fractions..., gi_fractions...))
    ordered_fractions = Tuple(sort(collect(fractions_set)))
    if first(ordered_fractions) < 1
        throw(ArgumentError("MTSIntegrator fraction $(first(ordered_fractions)) cannot " *
                            "be less than 1"))
    elseif first(ordered_fractions) > 1
        throw(ArgumentError("MTSIntegrator fractions must include 1, lowest fraction " *
                            "is $(first(ordered_fractions))"))
    end
    for i in eachindex(ordered_fractions)
        if i > 1 && !iszero(ordered_fractions[i] % ordered_fractions[i - 1])
            throw(ArgumentError("MTSIntegrator fraction $(ordered_fractions[i]) not a " *
                                "multiple of fraction $(ordered_fractions[i - 1])"))
        end
    end
    return ordered_fractions
end

function MTSIntegrator(; dt, pi_fractions=(), si_fractions=(), gi_fractions=(),
                       coupling=nothing, remove_CM_motion=1, inner_step_neighbors=false)
    ordered_fractions = setup_mts_integrator(pi_fractions, si_fractions, gi_fractions)
    return MTSIntegrator(ordered_fractions, Tuple(pi_fractions), Tuple(si_fractions),
                         Tuple(gi_fractions), dt, coupling, Int(remove_CM_motion),
                         inner_step_neighbors)
end

function MTSLangevinIntegrator(; dt, temperature, friction, pi_fractions=(), si_fractions=(),
                               gi_fractions=(), coupling=nothing, remove_CM_motion=1,
                               inner_step_neighbors=false)
    ordered_fractions = setup_mts_integrator(pi_fractions, si_fractions, gi_fractions)
    total_substeps = last(ordered_fractions)
    vel_scale = exp(-dt * friction / total_substeps)
    noise_scale = sqrt(1 - vel_scale^2)
    return MTSLangevinIntegrator(ordered_fractions, Tuple(pi_fractions), Tuple(si_fractions),
                                 Tuple(gi_fractions), dt, temperature, friction, coupling,
                                 Int(remove_CM_motion), vel_scale, noise_scale,
                                 inner_step_neighbors)
end

function mts_interaction_groups(sys, sim::AbstractMTSIntegrator{<:Any, NP, NS, NG}) where {NP, NS, NG}
    if length(sys.pairwise_inters) != NP
        throw(ArgumentError("the system has $(length(sys.pairwise_inters)) pairwise " *
                            "interactions but there are $NP in the MTSIntegrator"))
    elseif length(sys.specific_inter_lists) != NS
        throw(ArgumentError("the system has $(length(sys.specific_inter_lists)) specific " *
                            "interactions but there are $NS in the MTSIntegrator"))
    elseif length(sys.general_inters) != NG
        throw(ArgumentError("the system has $(length(sys.general_inters)) general " *
                            "interactions but there are $NG in the MTSIntegrator"))
    end
    fraction_inters = map(sim.ordered_fractions) do f
        pi_inds = filter(i -> sim.pi_fractions[i] == f, 1:NP)
        si_inds = filter(i -> sim.si_fractions[i] == f, 1:NS)
        gi_inds = filter(i -> sim.gi_fractions[i] == f, 1:NG)
        # Iteration with Tuple works for named tuples, getindex with array doesn't
        return (
            pairwise_inters=Tuple(sys.pairwise_inters[i] for i in pi_inds),
            specific_inter_lists=Tuple(sys.specific_inter_lists[i] for i in si_inds),
            general_inters=Tuple(sys.general_inters[i] for i in gi_inds),
        )
    end
    return fraction_inters
end

function mts_coordinate_update!(sys, noise, sim::MTSIntegrator, dt_frac_x, rng)
    sys.coords .+= sys.velocities .* dt_frac_x
    return sys
end

function mts_coordinate_update!(sys, noise, sim::MTSLangevinIntegrator, dt_frac_x, rng)
    dt_half = dt_frac_x / 2
    sys.coords .+= sys.velocities .* dt_half
    random_velocities!(noise, sys, sim.temperature; rng=rng)
    sys.velocities .= sys.velocities .* sim.vel_scale .+ noise .* sim.noise_scale
    sys.coords .+= sys.velocities .* dt_half
    return sys
end

# Find the neighbors before the forces of a level of an MTS integrator are calculated,
#   when the neighbor finder tracks displacements, the coordinates have moved since the
#   neighbors were last found and the interactions of the level use the neighbor list
function mts_level_neighbors(sys, neighbors, step_n, n_threads, coords_moved, level_nl)
    if level_nl && coords_moved[]
        coords_moved[] = false
        return find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                              n_threads=n_threads)
    end
    return neighbors
end

# Can modify sys, forces_t, accels_t, buffers, noise, cons_coord_storage and cons_vel_storage
# Returns the neighbors, which are updated at every inner step if inner_step_neighbors is true
#   and otherwise once at the outer level, unless the neighbor finder tracks displacements
#   in which case they are checked before every force calculation that uses them
# `coords_moved` is whether the coordinates have moved since the neighbors were last found
#   by a neighbor finder that tracks displacements
# With `fused` some updates are fused into fewer kernels, and the accelerations are only
#   stored in `accels_t` with `store_accels`, see `kick_velocities!`
function mts_substeps!(sys, forces_t, accels_t, buffers, noise, cons_coord_storage,
                       cons_vel_storage, sim, ordered_fractions, fraction_inters, neighbors,
                       dt, step_n, n_threads, rng, using_constraints, n_parent_substeps,
                       strictness, inner_step_neighbors, recompute_forces_in,
                       coords_moved=Ref(false), fused::Bool=false, store_accels::Bool=true)
    n_substeps = first(ordered_fractions)
    n_steps_per_parent_step = n_substeps ÷ n_parent_substeps
    pis, sis, gis = first(fraction_inters)
    dt_frac_x = dt / n_substeps
    dt_frac_v = dt_frac_x / 2
    recompute_forces = recompute_forces_in
    tracks = !inner_step_neighbors && tracks_displacements(sys.neighbor_finder)
    level_nl = tracks && uses_neighbor_list(pis, gis)

    for substep_n in 1:n_steps_per_parent_step
        if recompute_forces
            neighbors = mts_level_neighbors(sys, neighbors, step_n, n_threads, coords_moved,
                                            level_nl)
            forces!(forces_t, sys, neighbors, step_n, buffers, Val(false); n_threads=n_threads,
                    pairwise_inters=pis, specific_inter_lists=sis, general_inters=gis,
                    visit_state=true, strictness=strictness)
        end
        # `forces_t` and `accels_t` hold the forces of this level, from the end of the last
        #   substep when they are not found again
        kick_velocities!(sys.velocities, accels_t, forces_t, masses(sys), dt_frac_v,
                         store_accels, recompute_forces)

        if length(ordered_fractions) == 1
            if using_constraints
                cons_coord_storage .= sys.coords
                mts_coordinate_update!(sys, noise, sim, dt_frac_x, rng)
                apply_position_constraints!(sys, cons_coord_storage, cons_vel_storage,
                                            dt_frac_x; n_threads=n_threads, strictness=strictness)
                apply_velocity_constraints!(sys; n_threads=n_threads, strictness=strictness)
                sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
            else
                mts_coordinate_update_wrap!(sys, noise, sim, dt_frac_x, rng, fused)
            end
            place_virtual_sites!(sys; n_threads=n_threads)
            if inner_step_neighbors
                neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n, true;
                                           n_threads=n_threads)
            elseif tracks
                coords_moved[] = true
            end
        else
            neighbors = mts_substeps!(sys, forces_t, accels_t, buffers, noise,
                                      cons_coord_storage, cons_vel_storage, sim,
                                      Base.tail(ordered_fractions),
                                      Base.tail(fraction_inters), neighbors, dt, step_n,
                                      n_threads, rng, using_constraints, n_substeps,
                                      strictness, inner_step_neighbors, true, coords_moved,
                                      fused, store_accels)
        end

        # The outer level runs once per step after all the coordinate updates, so without
        #   inner step neighbors they are found here on the schedule of the neighbor finder
        if n_substeps == 1 && !inner_step_neighbors && !tracks
            neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                                       n_threads=n_threads)
        end
        neighbors = mts_level_neighbors(sys, neighbors, step_n, n_threads, coords_moved,
                                        level_nl)
        forces!(forces_t, sys, neighbors, step_n, buffers, Val(false); n_threads=n_threads,
                pairwise_inters=pis, specific_inter_lists=sis, general_inters=gis,
                visit_state=true, strictness=strictness)
        kick_velocities!(sys.velocities, accels_t, forces_t, masses(sys), dt_frac_v,
                         store_accels)
        recompute_forces = false
    end

    return neighbors
end

# `mts_coordinate_update!` then wrapping the coordinates, in one kernel for `MTSIntegrator`
#   with `fused`, see `drift_wrap!`
function mts_coordinate_update_wrap!(sys, noise, sim::MTSIntegrator, dt_frac_x, rng,
                                     fused::Bool)
    return drift_wrap!(sys, dt_frac_x, fused)
end

function mts_coordinate_update_wrap!(sys, noise, sim::MTSLangevinIntegrator, dt_frac_x, rng,
                                     fused::Bool)
    mts_coordinate_update!(sys, noise, sim, dt_frac_x, rng)
    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    return sys
end

mts_initialize_noise(sys, ::MTSIntegrator) = nothing
mts_initialize_noise(sys, ::MTSLangevinIntegrator) = zero(sys.velocities)

@inline function simulate!(sys,
                           sim::AbstractMTSIntegrator,
                           n_steps_or_time;
                           n_threads::Integer=Threads.nthreads(),
                           run_loggers=true,
                           shortcut=nothing,
                           init_step::Integer=0,
                           show_progress=default_show_progress(),
                           check_nans=default_check_nans(sys, sim),
                           rng=Random.default_rng(),
                           strictness=default_strictness())
    check_simulate_inputs(init_step, run_loggers, strictness)
    n_steps = calc_n_steps(n_steps_or_time, sim.dt)
    needs_vir, needs_vir_steps = needs_virial_schedule(sim.coupling, sys.loggers, run_loggers)
    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    place_virtual_sites!(sys; n_threads=n_threads)
    init_step == 0 && !iszero(sim.remove_CM_motion) && remove_CM_motion!(sys)
    neighbors = find_neighbors(sys, sys.neighbor_finder, nothing, init_step, true;
                               n_threads=n_threads)
    forces_t = zero_forces(sys)
    accels_t = calc_accels.(forces_t, masses(sys))
    buffers = init_buffers!(sys, n_threads)
    needs_vir_init = needs_virial_on_step(needs_vir, needs_vir_steps, init_step)
    if needs_vir_init
        forces!(forces_t, sys, neighbors, init_step, buffers, Val(true); n_threads=n_threads,
                visit_state=true, strictness=strictness)
        accels_t .= calc_accels.(forces_t, masses(sys))
        merge_initial_constraint_virial!(buffers, sys, init_step, true, accels_t;
                                         n_threads=n_threads, strictness=strictness)
        apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true;
                       n_threads=n_threads, strictness=strictness, current_forces=forces_t)
    else
        apply_loggers!(sys, neighbors, init_step, buffers, run_loggers == true;
                       n_threads=n_threads, strictness=strictness)
    end
    noise = mts_initialize_noise(sys, sim)
    using_constraints = (length(sys.constraints) > 0)
    if using_constraints
        cons_coord_storage = zero(sys.coords)
        cons_vel_storage = zero(sys.velocities)
        vir_coord_storage = zero(sys.coords)
        vir_vel_storage = zero(sys.velocities)
    else
        cons_coord_storage, cons_vel_storage = nothing, nothing
        vir_coord_storage, vir_vel_storage = nothing, nothing
    end
    fraction_inters = mts_interaction_groups(sys, sim)
    recompute_forces = true # Forces re-used between steps
    # The forces of all the interactions for the virial are kept apart, as `forces_t` and
    #   `accels_t` hold those of the outer level for the start of the next step
    forces_vir = (needs_vir ? zero(forces_t) : similar(forces_t, 0))
    accels_vir = (needs_vir ? zero(accels_t) : similar(accels_t, 0))
    # Whether the coordinates have moved since the neighbors were last found, for a neighbor
    #   finder that tracks displacements
    coords_moved = Ref(false)
    check_nan_labels = ("coordinates", "velocities", "forces", "accelerations")
    check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                   check_nan_labels, init_step)
    fused = fuse_integrator_steps(sys)
    store_accels = !fused || check_nans

    progress = setup_progress(n_steps, show_progress)
    for step_n in (init_step + 1):(init_step + n_steps)
        neighbors = mts_substeps!(sys, forces_t, accels_t, buffers, noise,
                                  cons_coord_storage, cons_vel_storage, sim,
                                  sim.ordered_fractions, fraction_inters, neighbors, sim.dt,
                                  step_n, n_threads, rng, using_constraints, 1, strictness,
                                  sim.inner_step_neighbors, recompute_forces, coords_moved,
                                  fused, store_accels)
        if using_constraints
            apply_velocity_constraints!(sys; n_threads=n_threads, strictness=strictness)
        end
        # The neighbors are checked at the final coordinates if no force calculation since
        #   the last coordinate update used them, so that the virial, the coupling and the
        #   loggers see a valid list
        if coords_moved[]
            coords_moved[] = false
            neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                                       n_threads=n_threads)
        end

        needs_vir_step = needs_virial_on_step(needs_vir, needs_vir_steps, step_n)
        if needs_vir_step
            # Virial calculated with all interactions
            # The constraint contribution is evaluated at the current configuration
            forces!(forces_vir, sys, neighbors, step_n, buffers, Val(true);
                    n_threads=n_threads, visit_state=true, strictness=strictness)
            accels_vir .= calc_accels.(forces_vir, masses(sys))
            merge_step_constraint_virial!(buffers, sys, step_n, true, accels_vir, sim, sim.dt,
                                          vir_coord_storage, vir_vel_storage,
                                          cons_coord_storage, cons_vel_storage;
                                          n_threads=n_threads, strictness=strictness)
        end

        if !iszero(sim.remove_CM_motion) && step_n % sim.remove_CM_motion == 0
            remove_CM_motion!(sys)
        end
        recompute_forces = apply_coupling!(sys, buffers, sim.coupling, sim, neighbors, step_n;
                                           n_threads=n_threads, rng=rng, strictness=strictness)
        # The neighbors are up to date from the substeps, so they only need to be
        #   recalculated if the coupling changed the coordinates
        if recompute_forces
            neighbors = refind_neighbors(sys, neighbors, step_n; n_threads=n_threads)
        end

        apply_loggers!(sys, neighbors, step_n, buffers, run_loggers; n_threads=n_threads,
                       strictness=strictness)
        check_nans && check_array_nans((sys.coords, sys.velocities, forces_t, accels_t),
                                       check_nan_labels, step_n)
        if shortcut_sim(shortcut, sys, buffers, neighbors, step_n; n_threads=n_threads)
            break
        end
        next_nograd!(progress)
    end
    return sys
end

@doc raw"""
    ReplicaExchangeMD(; dt, exchange_time)

A generalized simulator for Replica Exchange Molecular Dynamics (REMD).

See [Sugita and Okamoto 1999](https://doi.org/10.1016/S0009-2614(99)01123-9).
Handles Temperature REMD, Hamiltonian REMD, or multi-dimensional combinations 
automatically based on the definitions in the [`ThermoState`](@ref)s of the [`ReplicaSystem`](@ref).
Run with [`simulate!`](@ref) or [`simulate_remd!`](@ref), with exchanges attempted by
[`Molly.remd_exchange!`](@ref).

# Arguments
- `dt::DT`: the time step of the simulation.
- `exchange_time::ET`: the time interval between replica exchange attempts.
"""
struct ReplicaExchangeMD{DT, ET}
    dt::DT
    exchange_time::ET
end

function ReplicaExchangeMD(; dt, exchange_time)
    if exchange_time <= dt
        throw(ArgumentError("exchange time ($exchange_time) must be greater than the time step ($dt)"))
    end
    return ReplicaExchangeMD(dt, exchange_time)
end

function simulate!(sys::ReplicaSystem,
                   sim::ReplicaExchangeMD,
                   n_steps_or_time;
                   assign_velocities::Bool=false,
                   n_threads::Integer=Threads.nthreads(),
                   run_loggers=true,
                   shortcut=nothing,
                   init_step::Integer=sys.current_step,
                   show_progress=default_show_progress(),
                   check_nans=default_check_nans(sys, sim),
                   rng=Random.default_rng(),
                   strictness=default_strictness(),
                   kwargs...)
    check_simulate_inputs(init_step, run_loggers, strictness)
    if assign_velocities
        master_sys = sys.partition.master_sys
        k_B = master_sys.k
        e_unit = master_sys.energy_units
        
        # Extract the raw float value of the Boltzmann constant in internal units
        # If the system does not use units, k_B is already a raw float
        k_B_val = e_unit == NoUnits ? k_B : ustrip(uconvert(e_unit / u"K", k_B))
        
        for k in 1:sys.n_replicas
            # Derive target temperature from internal beta: T = 1 / (k_B * beta)
            T_val = 1 / (k_B_val * sys.betas[k])
            T_target = e_unit == NoUnits ? T_val : (T_val * u"K")

            # Assign random velocities to the replica currently in state k
            random_velocities!(sys.replica_velocities[sys.state_indices[k]], master_sys, T_target;
                               rng=rng)
        end
    end

    # Further keyword arguments, such as `gpu_devices`, are passed to `simulate_remd!`
    return simulate_remd!(sys, sim, n_steps_or_time; n_threads=n_threads, run_loggers=run_loggers,
                          shortcut=shortcut, init_step=init_step, show_progress=show_progress,
                          check_nans=check_nans, rng=rng, strictness=strictness, kwargs...)
end

@doc raw"""
    remd_exchange!(sys::ReplicaSystem, sim::ReplicaExchangeMD, i::Integer, j::Integer;
                   rng=Random.default_rng())

Attempt a generalized replica exchange between the replicas in thermodynamic states `i` and `j`.

The exchange is accepted with probability ``\min(1, \exp(-\Delta))``, where
```math
\Delta = \beta_i \left( U_i(x_j) - U_i(x_i) \right) + \beta_j \left( U_j(x_i) - U_j(x_j) \right)
```
and ``x_i`` and ``x_j`` are the coordinates of the replicas currently in states `i` and `j`.
Velocities are rescaled when the temperatures of the states differ.
Returns ``\Delta`` and whether the exchange was accepted.
Custom replica exchange simulators should implement this function.
"""
function remd_exchange!(sys::ReplicaSystem,
                        sim::ReplicaExchangeMD,
                        i::Integer,
                        j::Integer;
                        rng=Random.default_rng())
    # Identify the replica m and n assigned to the thermodynamic states i and j, respectively
    m = sys.state_indices[i]
    n = sys.state_indices[j]
    
    # Retrieve inverse temperatures directly from the betas array
    beta_i = sys.betas[i]
    beta_j = sys.betas[j]
    
    # Get last coordinates and boundaries of each thermodynamic states
    coords_m = sys.replica_coords[m]
    coords_n = sys.replica_coords[n]
    bound_m  = sys.replica_boundaries[m]
    bound_n  = sys.replica_boundaries[n]
    
    # Evaluate energies via AlchemicalPartition API
    U_i_xm = evaluate_energy!(sys.partition, coords_m, bound_m, i; force_recompute=false)
    U_j_xm = evaluate_energy!(sys.partition, coords_m, bound_m, j; force_recompute=false)
    
    U_i_xn = evaluate_energy!(sys.partition, coords_n, bound_n, i; force_recompute=false)
    U_j_xn = evaluate_energy!(sys.partition, coords_n, bound_n, j; force_recompute=false)
    
    # Strip units for Metropolis math
    e_unit = sys.partition.master_sys.energy_units
    U_i_xm_val = ustrip(e_unit, U_i_xm)
    U_j_xm_val = ustrip(e_unit, U_j_xm)
    U_j_xn_val = ustrip(e_unit, U_j_xn)
    U_i_xn_val = ustrip(e_unit, U_i_xn)
    
    # Generalized Metropolis Criterion
    delta = beta_j * U_j_xm_val - beta_i * U_i_xm_val + beta_i * U_i_xn_val - beta_j * U_j_xn_val
    
    should_exchange = delta <= 0 || rand(rng) < exp(-delta)
    
    if should_exchange
        # Swap the state assignments pointers
        sys.state_indices[i] = n
        sys.state_indices[j] = m
        
        # Rescale velocities to obey equipartition if the exchange involves a temperature differential
        if beta_i != beta_j
            sys.replica_velocities[m] .*= sqrt(beta_i / beta_j)
            sys.replica_velocities[n] .*= sqrt(beta_j / beta_i)
        end
    end
    
    return delta, should_exchange
end

# Total steps, exchange cycles, steps per cycle and steps left over after the last cycle
function remd_schedule(remd_sim::ReplicaExchangeMD, n_steps_or_time)
    n_steps = calc_n_steps(n_steps_or_time, remd_sim.dt)
    # In steps, not in time, and rounded: dividing times floors a float, which gave 49 cycles for
    #   500 steps of 2 fs with a 0.02 ps exchange time, and `cld` rounds 0.1 ps / 1 fs up to 101
    steps_per_cycle = max(1, round(Int, remd_sim.exchange_time / remd_sim.dt))
    n_cycles = n_steps ÷ steps_per_cycle
    cycle_length = n_cycles > 0 ? n_steps ÷ n_cycles : 0
    remaining_steps = n_cycles > 0 ? n_steps % n_cycles : n_steps
    return n_steps, n_cycles, cycle_length, remaining_steps
end

remd_logger_mode(sys::ReplicaSystem, run_loggers) =
    run_loggers == false ? false : (sys.initial_log_pending ? true : :skipstart)

# States built from the same System share interaction and integrator objects, and threads running
# those states together must not share mutable buffers, so any repeated object is copied
function remd_unshared(items)
    seen = Base.IdSet{Any}()
    return map(items) do x
        x in seen ? deepcopy(x) : (push!(seen, x); x)
    end
end

# History-dependent general interactions (e.g. Metadynamics) change during a run
is_history_dependent(inter) = false

# Throws for history-dependent general interactions, which the simulator doesn't support yet
function check_no_history_inters(inters, sim_name)
    if any(is_history_dependent, inters)
        throw(ArgumentError("history-dependent general interactions (e.g. Metadynamics) are " *
                            "not supported with $sim_name"))
    end
end

# The partition holds frozen copies of the interactions, so exchanges would ignore a changing bias
function check_remd_history_inters(sys::ReplicaSystem)
    foreach(inters -> check_no_history_inters(values(inters), "replica exchange"),
            sys.state_general_inters)
end

# Attempt exchanges between neighbouring states, alternating which pairs are tried every cycle
function remd_exchange_sweep!(sys::ReplicaSystem, remd_sim::ReplicaExchangeMD, cycle::Integer,
                              step_n::Integer, run_loggers, n_threads::Integer, rng)
    log_exchanges = run_loggers != false && !isnothing(sys.exchange_logger)
    n_attempts = 0
    for n in (1 + cycle % 2):2:(sys.n_replicas - 1)
        n_attempts += 1
        Δ, exchanged = remd_exchange!(sys, remd_sim, n, n + 1; rng=rng)
        if log_exchanges && exchanged
            log_exchange!(sys.exchange_logger, sys, nothing, step_n, nothing;
                          indices=(n, n + 1), delta=Δ, n_threads=n_threads)
        end
    end
    if log_exchanges
        log_exchange!(sys.exchange_logger, sys, nothing, step_n, nothing)
    end
    return n_attempts
end

function finish_remd!(sys::ReplicaSystem, n_steps, n_attempts, init_step, run_loggers)
    if run_loggers != false && !isnothing(sys.exchange_logger)
        if sys.exchange_logger isa ReplicaExchangeLogger
            finish_logs!(sys.exchange_logger; n_steps=n_steps, n_attempts=n_attempts,
                         end_step=(init_step + n_steps))
        else
            finish_logs!(sys.exchange_logger; n_steps=n_steps, n_attempts=n_attempts)
        end
    end
    sys.current_step = init_step + n_steps
    return sys
end

@doc raw"""
    simulate_remd!(sys::ReplicaSystem, remd_sim::ReplicaExchangeMD, n_steps::Integer;
                   <keyword arguments>)
    simulate_remd!(sys::ReplicaSystem, remd_sim::ReplicaExchangeMD, sim_time;
                   <keyword arguments>)

Run a Replica Exchange Molecular Dynamics (REMD) simulation on a multiple-replica system.

The simulation divides the total `n_steps` into cycles based on the time step and exchange time specified in the [`ReplicaExchangeMD`](@ref) simulator. Within each cycle, standard molecular dynamics propagation is independently executed for each replica. At the end of every cycle, replica exchange attempts are made between neighboring states. Any remaining steps that do not fit evenly into the exchange cycles are executed at the end of the run.

# Arguments
- `sys::ReplicaSystem`: the partitioned system containing the replicas and thermodynamic states.
- `remd_sim::ReplicaExchangeMD`: the simulator containing the specific time step and exchange
    time interval.
- `n_steps::Integer` or `sim_time`: the total number of steps or time to simulate for each replica.
- `n_threads::Integer=Threads.nthreads()`: the total number of threads to use, which are
    equally partitioned among the individual replicas.
- `run_loggers=true`: whether to run the loggers during the simulation, including the exchange logger.
- `init_step=sys.current_step`: absolute step before the first MD step. By default a repeated
    call resumes from the step stored in `sys`.
- `show_progress`: whether to show a progress bar for the simulation. `true` by default in
    the REPL/IJulia/Pluto, otherwise `false` by default. Can be set globally with the
    environmental variable `MOLLY_SHOW_PROGRESS`.
- `check_nans`: whether to check each step for NaNs and print a useful error message.
    `true` by default on CPU, `false` by default on GPU as it slows down simulation.
- `rng=Random.default_rng()`: the random number generator used for the exchange accept/reject
    criteria and any stochastic dynamics. Currently must be `Random.default_rng()` to avoid
    race conditions.
- `strictness=:warn`: determines behavior when encountering possible problems,
    options are `:warn` to emit warnings, `:nowarn` to suppress warnings or
    `:error` to error.
- `gpu_devices`: on GPU, the devices to use, with one worker process per device.

Each thermodynamic state `k` simulates the replica currently assigned to it,
`sys.replica_coords[sys.state_indices[k]]`, with its own interactions, integrator, neighbor finder
and loggers, so `sys.replica_loggers[k]` records whichever replica is in state `k`. On GPU a new
[`ReplicaSystem`](@ref) is returned, so use the returned value on both CPU and GPU.
"""
function simulate_remd!(sys::ReplicaSystem,
                        remd_sim::ReplicaExchangeMD,
                        n_steps_or_time;
                        n_threads::Integer=Threads.nthreads(),
                        run_loggers=true,
                        shortcut=nothing, # Unused
                        init_step::Integer=sys.current_step,
                        show_progress=default_show_progress(),
                        check_nans=default_check_nans(sys, remd_sim),
                        rng=Random.default_rng(),
                        strictness=default_strictness())
    check_simulate_inputs(init_step, run_loggers, strictness)
    check_remd_history_inters(sys)
    if rng != Random.default_rng()
        throw(ArgumentError("rng for simulate_remd! must be Random.default_rng() " *
                            "to avoid race conditions"))
    end
    sys.current_step = init_step
    n_steps, n_cycles, cycle_length, remaining_steps = remd_schedule(remd_sim, n_steps_or_time)
    thread_div = equal_parts(n_threads, sys.n_replicas)
    general_inters = remd_unshared(sys.state_general_inters)
    integrators = remd_unshared(sys.integrators)
    # The states run concurrently and a constraint algorithm holds a scratch workspace, so no two
    #   states may share one
    constraints = remd_unshared([sys.partition.master_sys.constraints for _ in 1:sys.n_replicas])

    n_attempts = 0
    progress = setup_progress(n_cycles, show_progress)
    for cycle in 1:n_cycles
        remd_propagate_cpu!(sys, general_inters, integrators, constraints, cycle_length,
                            init_step + (cycle - 1) * cycle_length, remd_logger_mode(sys, run_loggers),
                            thread_div, check_nans, rng, strictness)
        n_attempts += remd_exchange_sweep!(sys, remd_sim, cycle, init_step + cycle * cycle_length,
                                           run_loggers, n_threads, rng)
        next_nograd!(progress)
    end

    if remaining_steps > 0
        remd_propagate_cpu!(sys, general_inters, integrators, constraints, remaining_steps,
                            init_step + n_cycles * cycle_length, remd_logger_mode(sys, run_loggers),
                            thread_div, check_nans, rng, strictness)
    end

    return finish_remd!(sys, n_steps, n_attempts, init_step, run_loggers)
end

# State k integrates the replica currently in it, `state_indices[k]`, and records into its own
# loggers. Coordinates, velocities and the boundary are written back to that replica.
function remd_propagate_cpu!(sys::ReplicaSystem, general_inters, integrators, constraints, n_steps,
                             start_step, run_loggers, thread_div, check_nans, rng, strictness)
    master_sys = sys.partition.master_sys
    active_systems = Vector{Any}(undef, sys.n_replicas)
    @sync for k in 1:sys.n_replicas
        r = sys.state_indices[k]
        active_sys = System(master_sys;
            coords=sys.replica_coords[r],
            velocities=sys.replica_velocities[r],
            boundary=sys.replica_boundaries[r],
            atoms=sys.partition.λ_atoms[k],
            pairwise_inters=sys.state_pairwise_inters[k],
            specific_inter_lists=sys.state_specific_inter_lists[k],
            general_inters=general_inters[k],
            constraints=constraints[k],
            neighbor_finder=sys.replica_neighbor_finders[k],
            loggers=sys.replica_loggers[k],
        )
        active_systems[k] = active_sys
        # Enforce n_threads >= 1 to prevent buffer chunk crashes
        Threads.@spawn simulate!(active_sys, integrators[k], n_steps;
                                 n_threads=max(1, thread_div[k]), run_loggers=run_loggers,
                                 init_step=start_step, check_nans=check_nans, show_progress=false,
                                 rng=rng, strictness=strictness)
    end
    for k in 1:sys.n_replicas
        r = sys.state_indices[k]
        sys.replica_coords[r] = active_systems[k].coords
        sys.replica_velocities[r] = active_systems[k].velocities
        sys.replica_boundaries[r] = active_systems[k].boundary
        sys.replica_loggers[k] = active_systems[k].loggers
    end
    sys.initial_log_pending = false
    return sys
end

function simulate_remd!(sys::ReplicaSystem{<:Any, <:AbstractGPUArray},
                        remd_sim::ReplicaExchangeMD,
                        n_steps_or_time;
                        n_threads::Integer=Threads.nthreads(),
                        run_loggers=true,
                        shortcut=nothing, # Unused
                        init_step::Integer=sys.current_step,
                        show_progress=default_show_progress(),
                        check_nans=default_check_nans(sys, remd_sim),
                        rng=Random.default_rng(),
                        strictness=default_strictness(),
                        gpu_devices=get_gpu_devices(Val(true)))
    check_simulate_inputs(init_step, run_loggers, strictness)
    check_remd_history_inters(sys)
    if rng != Random.default_rng()
        throw(ArgumentError("rng for simulate_remd! must be Random.default_rng() " *
                            "to avoid race conditions"))
    end
    n_steps, n_cycles, cycle_length, remaining_steps = remd_schedule(remd_sim, n_steps_or_time)
    rep_id_proc, n_proc = divide_gpus((nprocs() - 1), gpu_devices, sys.n_replicas, sys)

    device_AT = array_type(sys.replica_coords[1])
    sys = ReplicaSystem(sys;
                        replica_coords=from_device.(sys.replica_coords),
                        replica_velocities=from_device.(sys.replica_velocities))
    sys.current_step = init_step

    n_attempts = 0
    progress = setup_progress(n_cycles, show_progress)
    for cycle in 1:n_cycles
        remd_propagate_gpu!(sys, rep_id_proc, n_proc, cycle_length,
                            init_step + (cycle - 1) * cycle_length, remd_logger_mode(sys, run_loggers),
                            check_nans, strictness)
        n_attempts += remd_exchange_sweep!(sys, remd_sim, cycle, init_step + cycle * cycle_length,
                                           run_loggers, n_threads, rng)
        next_nograd!(progress)
    end

    if remaining_steps > 0
        remd_propagate_gpu!(sys, rep_id_proc, n_proc, remaining_steps,
                            init_step + n_cycles * cycle_length, remd_logger_mode(sys, run_loggers),
                            check_nans, strictness)
    end

    finish_remd!(sys, n_steps, n_attempts, init_step, run_loggers)
    return ReplicaSystem(sys; replica_coords=to_device.(sys.replica_coords, device_AT),
                              replica_velocities=to_device.(sys.replica_velocities, device_AT))
end

# The GPU counterpart of `remd_propagate_cpu!`: every worker advances its block of states on its
# own device, with the systems and integrators that `divide_gpus` placed there
function remd_propagate_gpu!(sys::ReplicaSystem, rep_id_proc, n_proc, n_steps, start_step,
                             run_loggers, check_nans, strictness)
    futures = Vector{Future}(undef, n_proc)
    @sync for i in 1:n_proc
        @async begin
            futures[i] = remotecall(workers()[i], rep_id_proc[i], sys.state_indices,
                                    sys.replica_coords, sys.replica_velocities,
                                    sys.replica_boundaries, sys.replica_loggers, n_steps,
                                    start_step, run_loggers, check_nans,
                                    strictness) do state_ids, state_indices, replica_coords,
                                        replica_velocities, replica_boundaries, replica_loggers,
                                        n_steps, start_step, run_loggers, check_nans, strictness
                results = Dict()
                AT = array_type(local_sys[1].coords)
                for (j, k) in enumerate(state_ids)
                    r = state_indices[k]
                    active_sys = System(local_sys[j];
                        coords=to_device(replica_coords[r], AT),
                        velocities=to_device(replica_velocities[r], AT),
                        boundary=replica_boundaries[r],
                        loggers=map(worker_logger, replica_loggers[k]),
                    )
                    simulate!(active_sys, local_int[j], n_steps;
                              n_threads=1, run_loggers=run_loggers, init_step=start_step,
                              check_nans=check_nans, show_progress=false,
                              rng=Random.default_rng(), strictness=strictness)
                    results[k] = (from_device(active_sys.coords), active_sys.boundary,
                                  from_device(active_sys.velocities), active_sys.loggers)
                end
                return results
            end
        end
    end

    for (k, (coords, boundary, velocities, loggers)) in Base.merge(fetch.(futures)...)
        r = sys.state_indices[k]
        sys.replica_coords[r] = coords
        sys.replica_boundaries[r] = boundary
        sys.replica_velocities[r] = velocities
        sys.replica_loggers[k] = loggers
    end
    sys.initial_log_pending = false
    return sys
end

# Additional helper function of GPU HREMD
# Calculate k almost equal patitions of n
@inline function equal_parts(n, k)
    ndiv = n ÷ k
    nrem = n % k
    n_parts = ntuple(i -> (i <= nrem) ? ndiv + 1 : ndiv, k)
    return n_parts
end

# Set GPU devices
function get_gpu_devices(::Val{false})
    return nothing
end

function set_gpu_device!(gpu_id, ::Val{false})
    return nothing
end

check_gpu_device(gpu_id, ::Val{false}) = nothing

# gpu_devices is chosen on the host but used on a worker, and a worker only sees the devices its
# process was started with. Checked here so the failure names the worker and what it can see,
# rather than surfacing as the backend's "invalid device ordinal" from inside the setup call
function check_gpu_device(gpu_id, uses_gpu::Val{true})
    devices = get_gpu_devices(uses_gpu)
    if gpu_id isa Integer ? (0 <= gpu_id < length(devices)) : (gpu_id in devices)
        return nothing
    end
    throw(ArgumentError("worker $(myid()) was told to use GPU $(gpu_id) but can see only " *
            "$(length(devices)) of them, $(devices); if each worker was started with its own " *
            "CUDA_VISIBLE_DEVICES then every worker's single device is its local index 0, so " *
            "gpu_devices should be zeros(Int, n_workers), and if the workers see every device " *
            "then gpu_devices names them globally, one per worker"))
end

# The replica system whose state systems the workers hold, so that later `simulate_remd!` calls
# on it (or on the system it returns, which shares its partition) only send coordinates
const remd_workers_key = Ref{Any}(nothing)

@inline function divide_gpus(n_proc, gpu_devices, k, sys)
    if n_proc != length(gpu_devices)
        throw(ArgumentError("simulating a ReplicaSystem on GPU uses one Distributed.jl worker " *
                "process per GPU, but there are $n_proc workers and $(length(gpu_devices)) GPUs " *
                "in gpu_devices; add workers with addprocs, load Molly and the GPU package on " *
                "them with @everywhere, and choose the GPUs with the gpu_devices keyword argument"))
    end
    # Deal the states out in turn, so every state belongs to exactly one worker
    n_blocks = min(n_proc, k)
    rep_id_proc = [collect(i:n_blocks:k) for i in 1:n_blocks]
    # A weak reference, so a new partition can never be mistaken for a freed one
    key = (WeakRef(sys.partition), collect(gpu_devices), workers())
    cached = remd_workers_key[]
    if !isnothing(cached) && cached[1].value === sys.partition && cached[2:3] == key[2:3]
        return rep_id_proc, n_blocks
    end

    if n_proc < k
        @warn("Number of processes ($n_proc) less than the number of replicas ($k), some replicas will not be simulated in parallel, but sequentially")
    elseif n_proc > k
        @warn("Number of processes ($n_proc) greater than the number of replicas ($k), some processes will be idle during the simulation, 
        consider reducing the number of processes to match the number of replicas for more efficient simulation")
    end
    @info "Attaching GPUs to workers"
    @sync for (i, pid) in enumerate(workers())
        @async begin
        remotecall_fetch(pid, gpu_devices) do gpu_devices
            gpu_id = gpu_devices[i]
            set_gpu_device!(gpu_id, Val(true))
            @info "Worker $pid initialized on GPU $gpu_id"
            flush(stdout)
        end
        end
    end

    @sync for (i, rep_ids) in enumerate(rep_id_proc)
        @async begin
        remotecall_fetch(workers()[i], rep_ids, sys) do rep_id, rep_sys
            systems = []
            integrators = []
            for j in rep_id
                new_sys = System(rep_sys.partition.master_sys,
                                    atoms = rep_sys.partition.λ_atoms[j],
                                    pairwise_inters = rep_sys.state_pairwise_inters[j],
                                    specific_inter_lists = rep_sys.state_specific_inter_lists[j],
                                    general_inters = rep_sys.state_general_inters[j],
                                    neighbor_finder = rep_sys.replica_neighbor_finders[j],
                                    )
                push!(systems, deepcopy(new_sys))
                push!(integrators, deepcopy(rep_sys.integrators[j]))
            end
            global local_sys = systems
            global local_int = integrators
        end
        end
    end
    remd_workers_key[] = key

    return rep_id_proc, n_blocks
end

@doc raw"""
    MetropolisMonteCarlo(; <keyword arguments>)

A Monte Carlo simulator that uses the Metropolis algorithm to sample the configuration space.

A trial move with potential energy change ``\Delta E`` is accepted with probability
``\min(1, \exp(-\Delta E / k_B T))``.
[`MonteCarloLogger`](@ref) can be used to record the acceptances.
Not compatible with constraints, will print a warning and continue
without applying constraints.
Throws an error for history-dependent general interactions such as [`Metadynamics`](@ref).

# Arguments
- `temperature::T`: the temperature of the system.
- `trial_moves::M`: a function that performs the trial moves, called as
    `trial_moves(sys; trial_args...)`, for example
    [`Molly.random_uniform_translation!`](@ref) or [`Molly.random_normal_translation!`](@ref).
- `trial_args::Dict=Dict()`: a dictionary of keyword arguments to be passed to the trial
    move function.
"""
struct MetropolisMonteCarlo{T, M}
    temperature::T
    trial_moves::M
    trial_args::Dict
end

function MetropolisMonteCarlo(; temperature, trial_moves, trial_args=Dict())
    return MetropolisMonteCarlo(temperature, trial_moves, trial_args)
end

@inline function simulate!(sys::System,
                           sim::MetropolisMonteCarlo,
                           n_steps::Integer;
                           n_threads::Integer=Threads.nthreads(),
                           run_loggers=true,
                           shortcut=nothing,
                           init_step::Integer=0,
                           show_progress=default_show_progress(),
                           check_nans=default_check_nans(sys, sim),
                           rng=Random.default_rng(),
                           strictness=default_strictness())
    check_simulate_inputs(init_step, run_loggers, strictness)
    check_no_history_inters(values(sys.general_inters), "MetropolisMonteCarlo")
    if length(sys.constraints) > 0
        err_str = "MetropolisMonteCarlo is not compatible with constraints, " *
                  "constraints will be ignored"
        report_issue(err_str, strictness)
    end
    sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
    place_virtual_sites!(sys; n_threads=n_threads)
    neighbors = find_neighbors(sys, sys.neighbor_finder, nothing, init_step, true;
                               n_threads=n_threads)
    buffers = init_buffers!(sys, n_threads)
    E_old = potential_energy(sys, neighbors, init_step, buffers; n_threads=n_threads,
                             strictness=strictness)
    coords_old = zero(sys.coords)
    check_nan_labels = ("coordinates",)
    check_nans && check_array_nans((sys.coords,), check_nan_labels, init_step)

    progress = setup_progress(n_steps, show_progress)
    for step_n in (init_step + 1):(init_step + n_steps)
        trial_states = map(save_trial_state, values(sys.general_inters))
        coords_old .= sys.coords
        sim.trial_moves(sys; sim.trial_args...) # Changes the coordinates of the system
        sys.coords .= wrap_coords.(sys.coords, (sys.boundary,))
        place_virtual_sites!(sys; n_threads=n_threads)
        if tracks_displacements(sys.neighbor_finder)
            # Only rebuilt if the trial move could invalidate the list
            neighbors = find_neighbors(sys, sys.neighbor_finder, neighbors, step_n;
                                       n_threads=n_threads)
        else
            neighbors = find_neighbors(sys, sys.neighbor_finder; n_threads=n_threads)
        end
        E_new = potential_energy(sys, neighbors, step_n, buffers; n_threads=n_threads,
                                 strictness=strictness)

        ΔE = E_new - E_old
        δ = ΔE / (sys.k * sim.temperature)
        if δ < 0 || (rand(rng) < exp(-δ))
            apply_loggers!(sys, neighbors, step_n, nothing, run_loggers; n_threads=n_threads,
                           strictness=strictness, current_potential_energy=E_new, success=true,
                           energy_rate=(E_new / (sys.k * sim.temperature)))
            E_old = E_new
        else
            sys.coords .= coords_old
            neighbors = refind_neighbors(sys, neighbors, step_n; n_threads=n_threads)
            for (inter, snapshot) in zip(values(sys.general_inters), trial_states)
                restore_trial_state!(sys, inter, snapshot)
            end
            apply_loggers!(sys, neighbors, step_n, nothing, run_loggers; n_threads=n_threads,
                           strictness=strictness, current_potential_energy=E_old, success=false,
                           energy_rate=(E_old / (sys.k * sim.temperature)))
        end
        check_nans && check_array_nans((sys.coords,), check_nan_labels, step_n)
        if shortcut_sim(shortcut, sys, nothing, neighbors, step_n; n_threads=n_threads)
            break
        end
        next_nograd!(progress)
    end

    return sys
end

"""
    random_uniform_translation!(sys::System; shift_size=oneunit(eltype(eltype(sys.coords))),
                                rng=Random.default_rng())

Perform a random translation of the coordinates of a randomly selected atom in a [`System`](@ref).

The translation is generated using a uniformly selected direction and uniformly selected length
in range [0, 1) scaled by `shift_size` which should have appropriate length units.
"""
function random_uniform_translation!(sys::System{D, <:Any, T};
                                     shift_size=oneunit(eltype(eltype(sys.coords))),
                                     rng=Random.default_rng()) where {D, T}
    rand_idx = pick_non_virtual_site(sys, rng)
    direction = random_unit_vector(T, D, rng)
    magnitude = rand(rng, T) * shift_size
    sys.coords[rand_idx] = wrap_coords(sys.coords[rand_idx] .+ (magnitude * direction), sys.boundary)
    return sys
end

"""
    random_normal_translation!(sys::System; shift_size=oneunit(eltype(eltype(sys.coords))),
                               rng=Random.default_rng())

Perform a random translation of the coordinates of a randomly selected atom in a [`System`](@ref).

The translation is generated using a uniformly chosen direction and length selected from
the standard normal distribution i.e. with mean 0 and standard deviation 1, scaled by `shift_size`
which should have appropriate length units.
"""
function random_normal_translation!(sys::System{D, <:Any, T};
                                    shift_size=oneunit(eltype(eltype(sys.coords))),
                                    rng=Random.default_rng()) where {D, T}
    rand_idx = pick_non_virtual_site(sys, rng)
    direction = random_unit_vector(T, D, rng)
    magnitude = randn(rng, T) * shift_size
    sys.coords[rand_idx] = wrap_coords(sys.coords[rand_idx] .+ (magnitude * direction), sys.boundary)
    return sys
end

function random_unit_vector(T, dims, rng=Random.default_rng())
    vec = randn(rng, T, dims)
    return vec / norm(vec)
end
