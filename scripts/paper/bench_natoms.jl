# Benchmark a Lennard-Jones system across number of atoms and platforms

using Molly
using CUDA
using AMDGPU
using Metal
using BenchmarkTools
using CairoMakie
using ColorSchemes
using Statistics

const nm3_per_atom = ((3.0u"nm")^3) / 2685 # Based on TIP3P water box, 2685 atoms and 3 nm sides

# Comment out unavailable backends below
platforms = [
    ("CPU f64 1 thread"  , Array   , Float64, 1 ),
    ("CPU f64 8 threads" , Array   , Float64, 8 ),
    ("CPU f64 32 threads", Array   , Float64, 32),
    ("CPU f64 64 threads", Array   , Float64, 64),
    ("Apple M3 Pro f32"  , MtlArray, Float32, 64),
    ("RTX 2080ti f32"    , CuArray , Float32, 64),
    ("AMD MI210 f32"     , ROCArray, Float32, 64),
    ("RTX 5090 f32"      , CuArray , Float32, 64),
]

label_list, n_atoms_list, mean_time_list = String[], Int[], Float64[]

function bench_platform(label, AT, T, n_threads)
    sim = VelocityVerlet(dt=T(0.001)u"ps")
    min = SteepestDescentMinimizer()
    pis = (LennardJones(cutoff=DistanceCutoff(T(1.0)u"nm")),)
    n_atoms = 2000 # gives 2.72 nm box sides, minimum is 2.4 nm on CPU

    while true
        atoms = [Atom(mass=T(10.0)u"g/mol", σ=T(0.1)u"nm", ϵ=T(1.0)u"kJ/mol",
                      charge=zero(T), λ=zero(T)) for _ in 1:n_atoms]
        box_side = T(cbrt(n_atoms * nm3_per_atom))
        coords = rand(SVector{3, T}, n_atoms) .* box_side
        boundary = CubicBoundary(box_side)

        if AT == Array
            neighbor_finder = CellListMapNeighborFinder(
                n_atoms=n_atoms,
                dist_cutoff=T(1.2)u"nm",
                boundary=boundary,
                x0=coords,
            )
        else
            neighbor_finder = GPUNeighborFinder(
                n_atoms=n_atoms,
                dist_cutoff=T(1.3)u"nm",
                array_type=AT,
            )
        end

        sys = System(
            atoms=Molly.to_device(atoms, AT),
            coords=Molly.to_device(coords, AT),
            boundary=boundary,
            pairwise_inters=pis,
            neighbor_finder=neighbor_finder,
        )

        simulate!(sys, min; show_progress=false)
        random_velocities!(sys, T(100.0)u"K")
        simulate!(sys, sim, 20; show_progress=false, n_threads=n_threads)

        bench_times = Float64[]
        for rep_n in 1:3
            n_steps = 500
            br = @benchmark simulate!($sys, $sim, $n_steps; show_progress=false, n_threads=$n_threads)
            push!(bench_times, median(br).time / (n_steps * 1e6))
        end

        push!(label_list, label)
        push!(n_atoms_list, n_atoms)
        push!(mean_time_list, mean(bench_times))

        println(label, " - ", n_atoms, " atoms - ", round(mean(bench_times); sigdigits=3),
                " ± ", round(std(bench_times); sigdigits=2), " ms/step")

        # Quit once it gets too slow
        if mean(bench_times) > 100
            break
        else
            n_atoms *= 2
        end
    end
end

for platform in platforms
    bench_platform(platform...)
end

f = Figure(size=(500, 300))
ax = Axis(f[1, 1],
    xlabel="Number of atoms",
    ylabel="Mean time per step / ms",
    xscale=log10,
    yscale=log10,
    aspect=AxisAspect(1),
    xgridvisible=true,
    ygridvisible=true,
)
limits!(ax, 1e3, 1e8, 1e-2, 1e3)

cols = ColorSchemes.seaborn_colorblind

for (ind, platform) in enumerate(platforms)
    label = platform[1]
    inds = findall(i -> label_list[i] == label, eachindex(label_list))
    scatterlines!(ax, n_atoms_list[inds], mean_time_list[inds], label=label,
                  color=cols[ind])
end

f[1, 2] = Legend(f, ax; framevisible=false)
save("bench_natoms.pdf", f)
