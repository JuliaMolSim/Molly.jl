# Replay of the kernels of a simulation step as GPU graphs, see the `gpu_graphs` keyword of
#   `simulate!`. A graph records the kernels launched once and launches them all again at
#   once, which takes less time on the host than launching them one by one.

#=
What a backend extension defines to support GPU graphs:
- `supports_step_graphs(backend) = true`;
- `capture_step_graph(backend, f, graph)`: the graph of the kernels that `f`, a function
  without arguments, launches. `f` is not run again when the graph is launched. `graph` is
  `nothing` or an earlier graph of the same function, which may be updated and returned,
  and the returned graphs of a backend must be of one type;
- `is_capture_error(backend, e)`: whether the error `e` of `capture_step_graph` means that
  the kernels can not be captured, so that they are launched one by one instead;
- `launch_step_graph(backend, graph)`: launch the kernels of the graph on the stream that
  `f` would have launched them on, in order with other work on it.
=#
supports_step_graphs(backend) = false
function capture_step_graph end
is_capture_error(backend, e) = false
function launch_step_graph end

#=
Whether the kernels launched are being captured into a graph by `replay!` rather than
run, for code that must then do something else, such as leaving out host work. Kept per
task, as the capture is.
=#
graph_capturing() = get(task_local_storage(), :molly_graph_capture, false)::Bool

#=
The graphs of the parts of a step that `replay!` launches, or `nothing` when they are not
used. `gpu_graphs` is `false`, `true` or `:check`, see `simulate!`. When graphs were asked
for but can not be used, a warning says why: with constraints whose methods are not known
to only launch device work (see `graph_capturable`), on backends without graphs, or when
the integrator steps are not fused (see `fuse_integrator_steps`) or the accelerations
are checked for NaNs. Runs of fewer than `graph_min_steps` steps do not use graphs, as
capturing them costs more than they save, without a warning.
=#
function step_graphs(sys, sim, gpu_graphs, n_steps::Integer, fused::Bool,
                     check_nans::Bool)
    if !(gpu_graphs === false || gpu_graphs === true || gpu_graphs === :check)
        throw(ArgumentError("gpu_graphs must be false, true or :check, found $gpu_graphs"))
    end
    gpu_graphs === false && return nothing
    backend = get_backend(sys.coords)
    ca = findfirst(!graph_capturable, values(sys.constraints))
    reason = !isnothing(ca) ? "with a constraint of type " *
                    "$(nameof(typeof(values(sys.constraints)[ca]))), whose methods are " *
                    "not known to only launch device work (see `Molly.graph_capturable`)" :
             !supports_step_graphs(backend) ? "on the backend $(nameof(typeof(backend)))" :
             !fused ? "with grad_safe=true" :
             check_nans ? "with check_nans=true" :
             nothing
    if !isnothing(reason)
        @warn "gpu_graphs: GPU graphs are not used $reason, the kernels are launched " *
              "one by one" maxlog=1 _id=Symbol(reason)
        return nothing
    end
    n_steps < graph_min_steps && return nothing
    return new_step_graphs(backend, sys, gpu_graphs === :check)
end

#=
Run `f(args...)`, or with `graphs` launch the graph of the device work it did, so `f` may
only launch device work: host code in `f` would not run when the graph is launched.
A copy of host data to the device in `f` (`copyto!(device_array, host_array)`), a read of
host memory that the device maps, and a host value passed to a kernel are frozen in the
graph without an error. A copy to the host and scalar indexing make the capture fail.
A graph keeps the arguments of the kernels fixed, so everything that changes between steps
must be in `args`. A graph is kept for each function and each set of `args`, arrays told
apart by identity and other values by value. It is captured again when the coordinate,
velocity or atom arrays of the system are replaced or its boundary changes, as under a
barostat, unless they change too often for that to pay off.
=#
@inline replay!(f, ::Nothing, args...) = (f(args...); nothing)

#=
What the functions replayed take from the system and may be replaced between steps,
compared with `===`. The constraints, masses, total mass and virtual site flags are not
included, as Molly does not replace them during a run.
=#
system_key(sys) = (sys.coords, sys.velocities, sys.atoms, sys.boundary)

#=
The graph of a key, `nothing` before it is captured, with `state` `:seen`, `:ready` or
`:failed`. Also the state of the system it was captured with, and the latest state seen,
with the number of times the graph was asked for with it and with the state before it.
The graph is not typed, as its type is only known once it is captured, and is only used
where launching it saves more than finding its type costs.
=#
mutable struct StepGraph{K}
    graph::Any
    state::Symbol
    system_key::K
    latest_key::K
    n_uses::Int
    n_previous_uses::Int
    n_short_states::Int
end

#=
The graphs that `replay!` launches, by function and arguments. The first time a key
is seen the function is run as usual, which compiles its kernels, and the second time its
kernels are captured into a graph. If that fails the function is always run as usual. With
`check` each launch of a graph is compared with running the function as usual.
The keys are compared with `===`, which compares arrays by identity,
and the dictionary keeps them alive, so a new array can not take the place of an old one.
=#
struct StepGraphs{B, S, K}
    backend::B
    graphs::IdDict{Any, StepGraph{K}}
    sys::S
    check::Bool
    # Set when the state of the system changes too often for graphs to pay off
    off::Base.RefValue{Bool}
end

function new_step_graphs(backend, sys, check::Bool)
    supports_step_graphs(backend) || return nothing
    K = typeof(system_key(sys))
    return StepGraphs{typeof(backend), typeof(sys), K}(backend,
                                    IdDict{Any, StepGraph{K}}(), sys, check, Ref(false))
end

#=
Capturing a graph costs more than the host time that one replay saves, so a graph is only
captured again for a new state of the system if that is expected to be used at least this
often: when the state before it was, or else once the new one has been. Under a barostat
that changes the box every few steps, the kernels are then launched one by one, and after
`graph_max_short_states` such states in a row graphs are no longer used in the run, as
even looking them up costs more than they save then. On 6mrr with SETTLE and LINCS on an
RTX 4090 a capture takes about 50 µs on the host and a replay saves 5-10 µs, and 5 was
the best of 3, 5 and 8 for barostat intervals of 4 to 30 steps.
=#
const graph_min_uses = 5
const graph_max_short_states = 3

# A graph is captured on its second use and then has to be launched about
#   `graph_min_uses` times to pay off, while a step uses each graph at least every other
#   step, so shorter runs launch the kernels one by one
const graph_min_steps = 2 * (graph_min_uses + 2)

#=
What to do is decided without `f`, and `f` is only passed on to a function that is not
inlined when a graph is captured or checked. Passing on a closure that captures the
system allocates it, which on the other calls would cost more than launching the graph
saves.
=#
@inline function replay!(f, g::StepGraphs{<:Any, <:Any, K}, args...) where K
    g.off[] && (f(args...); return nothing)
    key = (typeof(f), args...)
    entry = get(g.graphs, key, nothing)
    if isnothing(entry)
        # Don't capture the compilation
        sys_key = system_key(g.sys)::K
        g.graphs[key] = StepGraph{K}(nothing, :seen, sys_key, sys_key, 0, 0, 0)
        action = :run
    else
        action = graph_action!(g, entry)
    end
    if action === :run
        f(args...)
    elseif action === :capture
        capture_and_launch!(f, g, entry, args)
    elseif action === :check
        check_replay(f, g, entry.graph, args)
    end
    return nothing
end

# Launches the graph, or says what else to do
function graph_action!(g::StepGraphs{<:Any, <:Any, K}, entry::StepGraph{K}) where K
    entry.state === :failed && return :run
    entry.state === :seen && return :capture
    sys_key = system_key(g.sys)::K
    if entry.latest_key !== sys_key
        entry.n_previous_uses, entry.n_uses = entry.n_uses, 0
        entry.latest_key = sys_key
        if entry.n_previous_uses < graph_min_uses
            entry.n_short_states += 1
            if entry.n_short_states >= graph_max_short_states
                g.off[] = true
                return :run
            end
        else
            entry.n_short_states = 0
        end
    end
    entry.n_uses += 1
    if entry.system_key !== sys_key
        max(entry.n_uses, entry.n_previous_uses) < graph_min_uses && return :run
        return :capture
    end
    g.check && return :check
    launch_step_graph(g.backend, entry.graph)
    return :launched
end

# Capture a graph of `f` for the current state of the system, or again, and launch it
@noinline function capture_and_launch!(f, g::StepGraphs, entry::StepGraph, args)
    recapture = (entry.state === :ready)
    graph = capture_graph(g.backend, f, args, entry.graph)
    if isnothing(graph)
        entry.state = :failed
        f(args...)
        return nothing
    end
    sys_key = system_key(g.sys)
    entry.graph, entry.system_key = graph, sys_key
    if !recapture
        entry.state, entry.latest_key = :ready, sys_key
        entry.n_uses, entry.n_previous_uses = 1, graph_min_uses
    end
    if recapture && g.check
        check_replay(f, g, graph, args)
    else
        launch_step_graph(g.backend, graph)
    end
    return nothing
end

# `capture_step_graph`, or `nothing` if the kernels of `f` can not be captured
function capture_graph(backend, f, args, graph)
    try
        return task_local_storage(:molly_graph_capture, true) do
            capture_step_graph(backend, () -> f(args...), graph)
        end
    catch e
        # Other errors are errors of the simulation
        is_capture_error(backend, e) || rethrow()
        @warn "gpu_graphs: a part of the step could not be captured as a GPU graph, its " *
              "kernels are launched one by one. Host code in it, such as waiting for the " *
              "device, can cause this" exception=e maxlog=1
        return nothing
    end
end

#=
Launch the graph, keep its result, then run `f` as usual from the same coordinates,
velocities and arrays of its arguments and compare. The kernels replayed do the same
operations in the same order, apart from atomic additions such as those of the momentum of
the center of mass, so the results differ by rounding at most.
=#
function check_replay(f, g::StepGraphs, graph, args)
    sys = g.sys
    arrays = (sys.coords, sys.velocities)
    # Arrays among the arguments may be changed by `f` too
    restored = (arrays..., filter(x -> x isa AbstractArray, args)...)
    before = map(copy, restored)
    launch_step_graph(g.backend, graph)
    replayed = map(copy, arrays)
    foreach(copyto!, restored, before)
    f(args...)
    # An atom at the edge of the box may be wrapped to the other side in only one of the two
    differences = (vector.(arrays[1], replayed[1], (sys.boundary,)),
                   arrays[2] .- replayed[2])
    for (name, normal, difference) in zip(("coordinates", "velocities"), arrays, differences)
        diff = mapreduce(x -> norm(ustrip_vec(x)), max, difference)
        scale = mapreduce(x -> norm(ustrip_vec(x)), max, normal)
        if !(diff <= 100 * eps(typeof(scale)) * scale)
            error("gpu_graphs=:check: the GPU graph of a part of the step gave other " *
                  "$name than running its kernels one by one, with a largest difference " *
                  "of $diff against a largest value of $scale. Code in the step that runs " *
                  "on the host or takes values that change between steps does not work " *
                  "with GPU graphs, use gpu_graphs=false")
        end
    end
    return nothing
end
