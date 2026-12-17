"""
    MollyAMDGPUExt

AMDGPU extension for Molly.jl.

The GPU code of Molly, including the tiled pairwise kernels used with
[`GPUNeighborFinder`](@ref) and their autotuner, is written with KernelAbstractions and
KernelInterface and runs on any GPU backend that supports it. On AMD GPUs with 64-wide
wavefronts the tiled force and energy kernels process a tile with a whole wavefront, see
"Tiles of 64 work-items" in `src/gpu_tiles.jl`.
This extension only holds what is specific to AMDGPU:
- compiling the tiled pairwise kernels and the specific force kernels with fast math (for
  `Float32`), which AMDGPU.jl has no option for,
- the static local memory limit,
- running the specific and general interactions on a second stream at the same time as
  the pairwise interactions,
- the result of the displacement check of the tile list in pinned host memory that the
  device writes to, and an event that the host waits on, with the check reduced on the
  device by its last work-group.
"""
module MollyAMDGPUExt

using Molly
using AMDGPU
using AMDGPU: HIP, ROCBackend
import KernelInterface as KI

const GPUCompiler = AMDGPU.GPUCompiler
const LLVM = AMDGPU.LLVM

## Compilation

#=
The tiled pairwise kernels, and the specific force kernels, are compiled with fast math for
`Float32` as on CUDA and Metal: divisions, square roots and reciprocal square roots are
approximate, which changes the forces by about the rounding error of `Float32`. Without it
the correctly rounded `Float32` division and square root take over 10 instructions each
on AMD GPUs.

AMDGPU.jl has no option to compile with fast math, so `ROCFastMath` is a KernelInterface
backend whose kernels are compiled for the active device as AMDGPU.jl compiles them, with
fast-math flags set on every floating-point instruction of the optimised LLVM IR by
`apply_fastmath!`. Unlike `GPUCompiler.apply_fastmath!`, which sets all the flags, the
`nnan` and `ninf` flags are not set, since with them LLVM may assume that no value is
infinite or NaN and fold checks such as `isinf` to `false`, as for the infinite solvent
dielectric of the reaction field. They are not needed for the approximate division and
square root.
The compiled kernels are kernels of `ROCBackend`, which launches them. Molly keeps the
compiled kernels it launches every step, see `Molly.cached_kernel_function`.
This uses functions of AMDGPU.jl and GPUCompiler.jl that are not part of their public
interface. If they fail for another reason than the kernel not compiling, the kernels are
compiled without fast math, with a warning.
=#
struct ROCFastMath <: KI.Backend end

KI.argconvert(::ROCFastMath, arg) = KI.argconvert(ROCBackend(), arg)
KI.device(::ROCFastMath) = KI.device(ROCBackend())

Molly.tile_kernel_config(::ROCBackend, ::Type{Float32}, maxregs) = (ROCFastMath(), (;))
Molly.fastmath_backend(::ROCBackend) = ROCFastMath()

const fastmath_lock = ReentrantLock()
const fastmath_failed = Ref(false)

function KI.kernel_function(::ROCFastMath, f::F, tt::TT=Tuple{}; kwargs...) where {F, TT}
    if !fastmath_failed[]
        try
            return fastmath_kernel_function(f, tt; kwargs...)
        catch err
            (err isa GPUCompiler.InvalidIRError || err isa GPUCompiler.KernelError ||
                err isa InterruptException) && rethrow()
            fastmath_failed[] = true
            @warn "Compiling the GPU kernels of Molly with fast math failed, they are " *
                  "compiled without it" exception=(err, catch_backtrace())
        end
    end
    return KI.kernel_function(ROCBackend(), f, tt; kwargs...)
end

# As `KI.kernel_function(ROCBackend(), f, tt; kwargs...)`, with fast math
function fastmath_kernel_function(f, tt::Type; kwargs...)
    f_dev = AMDGPU.rocconvert(f)
    dev = AMDGPU.device()
    fun = Base.@lock fastmath_lock begin
        config = AMDGPU.Compiler.compiler_config(dev; kwargs...)
        source = GPUCompiler.methodinstance(typeof(f_dev), tt)
        job = GPUCompiler.CompilerJob(source, config)
        obj, entry, hostcalls, relocations, exception_sites = fastmath_compile(job)
        image = AMDGPU.Compiler.create_executable(obj)
        AMDGPU.Compiler.hiplink(job, image, entry, hostcalls, relocations, exception_sites)
    end
    kernel = AMDGPU.Runtime.HIPKernel{typeof(f_dev), tt}(f_dev, fun)
    return KI.Kernel(ROCBackend(), AMDGPU.ROCKernels.ROCKernel(f, kernel))
end

# `AMDGPU.Compiler.hipcompile` with fast math
function fastmath_compile(job)
    job.config.validate && GPUCompiler.check_invocation(job)
    # AMDGPU.jl collects the hostcalls found when the libraries are linked here
    delete!(task_local_storage(), :amdgpu_early_hostcalls)
    compiled = GPUCompiler.JuliaContext() do _
        ir, meta = GPUCompiler.compile(:llvm, job)
        try
            apply_fastmath!(ir)
            entry = LLVM.name(meta.entry)
            hostcalls = AMDGPU.Compiler.find_global_hostcalls(ir)
            code, _ = GPUCompiler.emit_asm(job, ir, meta.relocations,
                                           LLVM.CodeGenFileType.Object)
            (code, entry, hostcalls, meta.relocations, meta.exception_sites)
        finally
            LLVM.dispose(ir)
        end
    end
    obj, entry, late_hostcalls, relocations, exception_sites = compiled
    hostcalls = pop!(task_local_storage(), :amdgpu_early_hostcalls, Symbol[])
    append!(hostcalls, late_hostcalls)
    return codeunits(obj), entry, hostcalls, relocations, exception_sites
end

# As `GPUCompiler.apply_fastmath!` without the `nnan` and `ninf` flags
function apply_fastmath!(mod::LLVM.Module)
    for f in LLVM.functions(mod)
        LLVM.isdeclaration(f) && continue
        push!(LLVM.function_attributes(f), LLVM.StringAttribute("unsafe-fp-math", "true"))
        for bb in LLVM.blocks(f), inst in LLVM.instructions(bb)
            if LLVM.supports_fast_math(inst)
                inst.fast_math = (; nsz=true, arcp=true, contract=true, afn=true,
                                  reassoc=true)
            end
        end
    end
    return
end

# Local memory is 64 KiB per work-group
Molly.max_tile_localmem(::ROCBackend) = 64 * 1024

## Concurrent forces

#=
The stream for the work launched by `Molly.run_side_work!`, with the events that order it
with the stream of the task, as on CUDA. It has high priority, so that the work-groups of
its kernels are run as soon as there is room on a compute unit rather than after the
work-groups of the pairwise force kernel launched before them.
Kept per task and device, as each task has its own stream.
It comes from the pool of AMDGPU.jl, which hands the stream of a task that has finished to
the next task that needs one. Creating a stream takes milliseconds and pins host memory until
the garbage collector has collected it, so code that calculates forces in many short tasks
would otherwise pile up streams. A task that uses a high priority stream itself gets that
stream, in which case the side work is run in order with the rest.
=#
struct SideStream
    stream::HIP.HIPStream
    started::HIP.HIPEvent
    finished::HIP.HIPEvent
end

function side_stream()
    key = (:molly_side_stream, AMDGPU.device_id())
    return get!(task_local_storage(), key) do
        stream = HIP.task_stream(:high)
        SideStream(stream, HIP.HIPEvent(stream; do_record=false),
                   HIP.HIPEvent(stream; do_record=false))
    end::SideStream
end

struct SideWork
    main::HIP.HIPStream
    side::SideStream
end

function Molly.side_work_start(::ROCBackend)
    side = side_stream()
    main = AMDGPU.stream()
    HIP.hipEventRecord(side.started, main)
    return SideWork(main, side)
end

#=
AMDGPU.jl makes the host wait for the stream that an array was last used on when it is
used on another, which here would wait for the pairwise force kernel. The events order the
streams instead, so the shared arrays are used without that and left marked as used on the
main stream. Other arrays used by the side work, such as those of the interactions, are
then marked as used on the side stream.
=#
function Molly.run_side_work!(f, w::SideWork, shared)
    s = w.side
    HIP.hipStreamWaitEvent(s.stream, s.started, 0)
    synchronizing = map(unsynchronize!, shared)
    try
        AMDGPU.stream!(f, s.stream)
    finally
        foreach((x, sync) -> resynchronize!(x, sync, w.main), shared, synchronizing)
    end
    HIP.hipEventRecord(s.finished, s.stream)
    return w
end

function Molly.side_work_finish!(w::SideWork)
    HIP.hipStreamWaitEvent(w.main, w.side.finished, 0)
    return w
end

function unsynchronize!(x::ROCArray)
    managed = x.buf[]
    synchronizing = managed.synchronizing
    managed.synchronizing = false
    return synchronizing
end

unsynchronize!(x) = false

function resynchronize!(x::ROCArray, synchronizing, stream)
    managed = x.buf[]
    managed.synchronizing = synchronizing
    managed.stream = stream
    managed.generation = HIP.generation(stream)
    return x
end

resynchronize!(x, synchronizing, stream) = x

# The gradients of the forces are found without the side stream
Molly.concurrent_gpu_forces(sys::System{<:Any, <:ROCArray}) = !sys.grad_safe

## Displacement check

# The last work-group of a check reduces the results of the work-groups, which needs the
#   acquire-release atomics that AMD GPUs provide
Molly.fused_tile_check(::ROCBackend) = true

#=
The result of a check is written by the device to pinned host memory mapped into the
device address space, so that the host reads it without a copy once the event recorded
after the check has completed. Otherwise the copy of the result waits for all the work
queued so far, which includes the force kernel launched after the check, and the device
then waits while the host queues the work of the rest of the step.
=#
function Molly.check_result_arrays(::ROCBackend, ::Type{T}, n::Integer) where T
    result = ROCArray{T, 1, AMDGPU.Mem.HostBuffer}(undef, n)
    result_host = unsafe_wrap(Array, result)
    fill!(result_host, zero(T))
    return result, result_host, HIP.HIPEvent(AMDGPU.stream(); do_record=false)
end

function Molly.record_check!(::ROCBackend, event::HIP.HIPEvent, scratch)
    HIP.hipEventRecord(event, AMDGPU.stream())
    return scratch
end

#=
The host spins on the event, as on CUDA, rather than synchronizing, which can hand the wait
to another thread that takes a while to wake up once the event completes. After a second
the normal synchronization is used, which also reports errors of the device.
=#
function Molly.wait_check_result!(::ROCBackend, event::HIP.HIPEvent, scratch)
    if !HIP.isdone(event)
        t_start = time_ns()
        while !HIP.isdone(event)
            ccall(:jl_cpu_pause, Cvoid, ())
            # Lets other threads collect garbage while this one waits
            ccall(:jl_gc_safepoint, Cvoid, ())
            if time_ns() - t_start > 1_000_000_000
                AMDGPU.synchronize()
                break
            end
        end
    end
    return scratch.result_host
end

end
