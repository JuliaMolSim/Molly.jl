# Plot MD energy conservation

using Molly
using CUDA
using CairoMakie
using Statistics

platforms = [
    ("CPU f64 0.5 fs"    , Array  , Float64, 0.5u"fs", false),
    ("CPU f64 2 fs cons" , Array  , Float64, 2.0u"fs", true ),
    ("CUDA f64 0.5 fs"   , CuArray, Float64, 0.5u"fs", false),
    ("CUDA f64 2 fs cons", CuArray, Float64, 2.0u"fs", true ),
]

poly_cutoff(T) = PolynomialCutoff(T(0.9)u"nm", T(1.0)u"nm")

# Label, Coulomb method and LJ cutoff, the last two as functions of the float type
methods = [
    ("PME", T -> SetupPME(), poly_cutoff),
]

sim_time = 1.0u"ns"
log_time = 1.0u"ps"
# Equilibration with a thermostat before the NVE run. Starting NVE straight from
# a minimised structure puts every bond vibration in phase, which gives large
# energy swings, and the system is not yet at a steady temperature, which gives
# an apparent drift that scales with dt^2
equil_time = 10.0u"ps"

label_list, time_list, energy_list = String[], Float64[], Float64[]

function run_platform(platform_label, AT, T, dt, use_constraints, method_label,
                      coul_method, lj_cutoff)
    label = "$platform_label, $method_label"
    ff = MolecularForceField(
        joinpath(Molly.force_field_dir(), "amber14", "protein.ff14SB.xml"),
        joinpath(Molly.force_field_dir(), "amber14", "tip3p.xml"),
    )
    n_steps_log = Int(ustrip(NoUnits, log_time / dt))

    sys = System(
        joinpath(Molly.data_dir(), "crambin.pdb"),
        ff;
        array_type=AT,
        float_type=T,
        constraints=(use_constraints ? :hbonds : :none),
        rigid_water=use_constraints,
        nonbonded_method=coul_method(T),
        lj_cutoff=lj_cutoff(T),
        loggers=(te=TotalEnergyLogger(typeof(one(T)u"kJ * mol^-1"), n_steps_log),),
        strictness=:nowarn,
    )

    minimizer = SteepestDescentMinimizer()
    equil = Langevin(dt=T(dt), temperature=T(300.0)u"K", friction=T(1.0)u"ps^-1")
    sim = VelocityVerlet(dt=T(dt), remove_CM_motion=false)

    simulate!(sys, minimizer; show_progress=false)
    random_velocities!(sys, T(300.0)u"K")
    simulate!(sys, equil, equil_time; run_loggers=false, show_progress=false)
    simulate!(sys, sim, sim_time; show_progress=false)

    # Drift is the slope of a linear fit, fluctuation is the rms about that fit
    tes = Float64.(ustrip.(values(sys.loggers.te)))
    times = (0:(length(tes) - 1)) .* (n_steps_log * ustrip(u"ps", dt))
    A = hcat(ones(length(times)), times)
    fit = A \ tes
    drift = fit[2]
    fluct = std(tes .- A * fit)

    append!(label_list, fill(label, length(tes)))
    append!(time_list, times)
    append!(energy_list, tes)
    println(rpad(label, 30), " - drift ", round(drift; digits=3), " kJ/mol/ps, ",
            "fluctuation ", round(fluct; digits=3), " kJ/mol, ",
            "last - first ", round(last(tes) - first(tes); digits=3), " kJ/mol")
end

for platform in platforms, method in methods
    run_platform(platform..., method...)
end

f = Figure(size=(600, 300))
ax = Axis(f[1, 1],
    xlabel="Simulation time / ps",
    ylabel="Total energy change / kJ/mol",
    xgridvisible=false,
    ygridvisible=false,
)

xlims!(ax, 0.0, ustrip(u"ps", sim_time))
ylims!(ax, -50.0, 100.0)

for platform in platforms, method in methods
    label = "$(platform[1]), $(method[1])"
    inds = findall(i -> label_list[i] == label, eachindex(label_list))
    lines!(
        ax,
        time_list[inds],
        energy_list[inds] .- energy_list[first(inds)];
        label=label,
        linewidth=1.0,
        alpha=0.7,
    )
end

f[1, 2] = Legend(f, ax; framevisible=false)
save("energy_cons_protein.pdf", f)
