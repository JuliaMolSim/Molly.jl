# Benchmark protein simulation with various options

using Molly
using CUDA
using BenchmarkTools
using Format
using Statistics

pdb_es_file = joinpath(Molly.data_dir(), "crambin.pdb")
pdb_is_file = joinpath(Molly.data_dir(), "crambin_nowater.pdb")
# For ApoA1 see https://github.com/openmm/openmm/blob/master/examples/benchmarks/apoa1.pdb
# Remove waters manually

# Adjust for other backends
platforms = [
    # Label  AT       T
    ("GPU", [CuArray, Float32]),
    ("CPU", [Array  , Float64]),
]

methods = [
    # Label                               nb                           is     cons   sim        baro
    ("Velocity Verlet"                 , [SetupCoulombReactionField(), :none, false, :vv      , :none]),
    ("Langevin"                        , [SetupCoulombReactionField(), :none, false, :langevin, :none]),
    ("Langevin constraints"            , [SetupCoulombReactionField(), :none, true , :langevin, :none]),
    ("Langevin constraints PME"        , [SetupPME()                 , :none, true , :langevin, :none]),
    ("Langevin constraints PME MC baro", [SetupPME()                 , :none, true , :langevin, :mc  ]),
    ("Langevin constraints PME CR baro", [SetupPME()                 , :none, true , :langevin, :cres]),
    ("Langevin constraints OBC2"       , [SetupCoulombReactionField(), :obc2, true , :langevin, :none]),
    ("Langevin constraints GBNeck2"    , [SetupCoulombReactionField(), :gbn2, true , :langevin, :none]),
]

label_length = maximum(m -> length(m[1]), methods)

function run_bench(AT, T, nonbonded_method, implicit_solvent_in, use_constraints, sim_type, baro)
    n_threads = Threads.nthreads()
    dt = T(0.0005)u"ps"
    temp = T(300.0)u"K"
    press = T(1.0)u"bar"

    ff = MolecularForceField(
        joinpath(Molly.force_field_dir(), "amber14", "protein.ff14SB.xml"),
        joinpath(Molly.force_field_dir(), "amber14", "lipid17.xml"),
        joinpath(Molly.force_field_dir(), "amber14", "tip3p.xml"),
    )

    if implicit_solvent_in == :none
        pdb_fp = pdb_es_file
        dist_cutoff = T(1.0)u"nm"
        implicit_solvent = nothing
    else
        pdb_fp = pdb_is_file
        dist_cutoff = T(2.0)u"nm"
        if implicit_solvent_in == :obc2
            implicit_solvent = SetupImplicitSolventOBC(use_OBC2=true, kappa=T(1.0)u"nm^-1")
        else
            implicit_solvent = SetupImplicitSolventGBN2(kappa=T(1.0)u"nm^-1")
        end
    end

    sys = System(
        pdb_fp,
        ff;
        array_type=AT,
        float_type=T,
        dist_cutoff=dist_cutoff,
        constraints=(use_constraints ? :hbonds : :none),
        rigid_water=use_constraints,
        nonbonded_method=nonbonded_method,
        implicit_solvent=implicit_solvent,
        strictness=:nowarn,
    )

    if baro == :mc
        coupling = MonteCarloBarostat(press, temp, sys.boundary)
    elseif baro == :cres
        coupling = CRescaleBarostat(press, T(2.0)u"ps")
    elseif baro == :none
        coupling = nothing
    end
    if sim_type == :vv
        sim = VelocityVerlet(
            dt=dt,
            coupling=coupling,
        )
    elseif sim_type == :langevin
        sim = Langevin(
            dt=dt,
            temperature=temp,
            friction=T(1.0)u"ps^-1",
            coupling=coupling,
        )
    end

    random_velocities!(sys, temp)
    simulate!(sys, sim, 50; show_progress=false, n_threads=n_threads)

    bench_times = Float64[]
    for rep_n in 1:3
        n_steps = 500
        br = @benchmark simulate!($sys, $sim, $n_steps; show_progress=false, n_threads=$n_threads)
        push!(bench_times, median(br).time / (n_steps * 1e6))
    end

    return mean(bench_times)
end

for (label_method, params_method) in methods
    print(rpad(label_method, label_length))
    for (label_platform, params_platform) in platforms
        t = run_bench(params_platform..., params_method...)
        printfmt(" & {1:6.3f}", t)
    end
    println(" \\\\")
end
