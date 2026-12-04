@testset "GPU Optimizations" begin
    # Every GPU backend that supports the tiled kernels of GPUNeighborFinder, in Float32 on
    #   backends without Float64
    for AT in array_list_metal[2:end]
        Molly.uses_gpu_neighbor_finder(AT) || continue
        n_atoms = 100
        D = 3
        T = Molly.default_float_type(AT, Float64)
        coords = [SVector{D, T}(0.1 * i, 0.1 * i, 0.1 * i) for i in 1:n_atoms]
        boundary = CubicBoundary(T(20.0), T(20.0), T(20.0))
        atoms = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.3), ϵ=T(1.0), λ=T(1.0)) for i in 1:n_atoms]
        
        sys = System(
            atoms=AT(atoms),
            coords=AT(coords),
            boundary=boundary,
            pairwise_inters=(LennardJones(),),
            neighbor_finder=GPUNeighborFinder(
                n_atoms=n_atoms,
                dist_cutoff=T(5.0),
                array_type=AT,
            ),
            force_units=NoUnits,
            energy_units=NoUnits
        )
        
        n_threads = 256
        buffers = Molly.init_buffers!(sys, n_threads)

        @testset "Tile launch config API" begin
            Molly.reset_tile_launch_config!(sys)
            cfg_auto = Molly.tile_launch_config(sys)
            @test cfg_auto.force_block_y == Molly.TILE_LAUNCH_UNSET
            @test cfg_auto.force_maxregs == Molly.TILE_LAUNCH_UNSET
            @test cfg_auto.tile_threads == Molly.TILE_THREADS_UNSET
            @test cfg_auto.energy_block_y == Molly.TILE_LAUNCH_UNSET
            @test Molly.config_force_block_y(cfg_auto) === nothing
            @test Molly.config_force_maxregs(cfg_auto) === nothing
            @test Molly.config_tile_threads(cfg_auto) === nothing
            @test Molly.config_energy_block_y(cfg_auto) === nothing

            cfg_explicit = Molly.set_tile_launch_config!(sys;
                force_block_y=T == Float64 ? 8 : 12,
                force_maxregs=56,
                tile_threads=(16, 8),
                energy_block_y=4,
            )
            cfg_current = Molly.tile_launch_config(sys)
            @test Molly.config_force_block_y(cfg_current) == Molly.config_force_block_y(cfg_explicit)
            @test Molly.config_force_maxregs(cfg_current) == Molly.config_force_maxregs(cfg_explicit)
            @test Molly.config_tile_threads(cfg_current) == Molly.config_tile_threads(cfg_explicit)
            @test Molly.config_energy_block_y(cfg_current) == Molly.config_energy_block_y(cfg_explicit)

            fs_api = forces(sys, find_neighbors(sys))
            @test length(fs_api) == n_atoms

            Molly.reset_tile_launch_config!(sys)
            cfg_reset = Molly.tile_launch_config(sys)
            @test Molly.config_force_block_y(cfg_reset) === nothing
            @test Molly.config_force_maxregs(cfg_reset) === nothing
            @test Molly.config_tile_threads(cfg_reset) === nothing
            @test Molly.config_energy_block_y(cfg_reset) === nothing
        end

        @testset "Tile launch autotuner" begin

            Molly.reset_tile_launch_config!(sys)
            Molly.reset_tile_launch_autotune_cache!()
            @test isempty(Molly.TILE_LAUNCH_AUTOTUNE_CACHE)

            chosen_block_y = optimize_tile_launch_config!(sys)
            tuned_cfg = Molly.tile_launch_config(sys)
            @test chosen_block_y == Molly.config_force_block_y(tuned_cfg)
            @test Molly.config_force_block_y(tuned_cfg) in Molly.AUTOTUNE_FORCE_BLOCK_Y_CANDIDATES
            @test Molly.config_energy_block_y(tuned_cfg) in Molly.AUTOTUNE_ENERGY_BLOCK_Y_CANDIDATES
            @test Molly.config_tile_threads(tuned_cfg) in Molly.AUTOTUNE_TILE_THREAD_CANDIDATES
            @test length(Molly.TILE_LAUNCH_AUTOTUNE_CACHE) == 1

            # Test environment variable overrides
            ENV["MOLLY_TILE_FORCE_BLOCK_Y"] = "1"
            ENV["MOLLY_TILE_ENERGY_BLOCK_Y"] = "1"
            ENV["MOLLY_TILE_THREADS_X"] = "8"
            ENV["MOLLY_TILE_THREADS_Y"] = "8"
            
            Molly.reset_tile_launch_config!(sys)
            # optimize_tile_launch_config! returns the effective force_block_y
            eff_block_y = optimize_tile_launch_config!(sys)
            @test eff_block_y == 1
            
            # The global config should be updated with what was tuned (if not overridden in config),
            # but env vars are not stored in the config struct.
            # We can verify that the config has the tuned values for others if we didn't override them in config.
            
            delete!(ENV, "MOLLY_TILE_FORCE_BLOCK_Y")
            delete!(ENV, "MOLLY_TILE_ENERGY_BLOCK_Y")
            delete!(ENV, "MOLLY_TILE_THREADS_X")
            delete!(ENV, "MOLLY_TILE_THREADS_Y")

            Molly.reset_tile_launch_config!(sys)
            cached_block_y = optimize_tile_launch_config!(sys)
            cached_cfg = Molly.tile_launch_config(sys)
            @test cached_block_y == Molly.config_force_block_y(tuned_cfg)
            @test cached_cfg == tuned_cfg
            @test length(Molly.TILE_LAUNCH_AUTOTUNE_CACHE) == 1

            Molly.reset_tile_launch_config!(sys)
            Molly.set_tile_launch_config!(sys; force_block_y=8)
            optimize_tile_launch_config!(sys)
            merged_cfg = Molly.tile_launch_config(sys)
            @test Molly.config_force_block_y(merged_cfg) == 8
            @test Molly.config_energy_block_y(merged_cfg) !== nothing
            @test Molly.config_tile_threads(merged_cfg) !== nothing
            @test length(Molly.TILE_LAUNCH_AUTOTUNE_CACHE) == 1

            cfg_before_reset = Molly.tile_launch_config(sys)
            Molly.reset_tile_launch_autotune_cache!()
            @test isempty(Molly.TILE_LAUNCH_AUTOTUNE_CACHE)
            @test Molly.tile_launch_config(sys) == cfg_before_reset

            Molly.reset_tile_launch_config!(sys)
        end

        @testset "Setup-time tile launch autotune" begin

            ff = MolecularForceField(joinpath(ff_dir, "tip3p_standard.xml"); units=true)
            simulator = VelocityVerlet(dt=T(0.001))
            setup_sys(; autotune_launch=true, launch_config=Molly.TileLaunchConfig()) = System(
                joinpath(data_dir, "water_3mol_cubic.pdb"),
                ff;
                array_type=AT,
                float_type=T,
                nonbonded_method=SetupCoulombReactionField(),
                dist_cutoff=0.6u"nm",
                dist_buffer=0.1u"nm",
                launch_config=launch_config,
                autotune_launch=autotune_launch,
            )

            Molly.reset_tile_launch_autotune_cache!()
            auto_sys = setup_sys()
            auto_cfg = Molly.tile_launch_config(auto_sys)
            @test auto_sys.neighbor_finder isa GPUNeighborFinder
            @test auto_sys.neighbor_finder.dist_cutoff ≈ T(0.7)u"nm"
            @test Molly.config_force_block_y(auto_cfg) in Molly.AUTOTUNE_FORCE_BLOCK_Y_CANDIDATES
            @test Molly.config_energy_block_y(auto_cfg) in Molly.AUTOTUNE_ENERGY_BLOCK_Y_CANDIDATES
            @test Molly.config_tile_threads(auto_cfg) in Molly.AUTOTUNE_TILE_THREAD_CANDIDATES
            @test length(Molly.TILE_LAUNCH_AUTOTUNE_CACHE) == 1

            Molly.reset_tile_launch_autotune_cache!()
            opt_out_sys = setup_sys(autotune_launch=false)
            opt_out_cfg = Molly.tile_launch_config(opt_out_sys)
            @test Molly.config_force_block_y(opt_out_cfg) === nothing
            @test Molly.config_force_maxregs(opt_out_cfg) === nothing
            @test Molly.config_tile_threads(opt_out_cfg) === nothing
            @test Molly.config_energy_block_y(opt_out_cfg) === nothing
            @test isempty(Molly.TILE_LAUNCH_AUTOTUNE_CACHE)

            Molly.reset_tile_launch_autotune_cache!()
            merged_sys = setup_sys(launch_config=Molly.TileLaunchConfig(force_block_y=8))
            merged_cfg = Molly.tile_launch_config(merged_sys)
            @test Molly.config_force_block_y(merged_cfg) == 8
            @test Molly.config_energy_block_y(merged_cfg) in Molly.AUTOTUNE_ENERGY_BLOCK_Y_CANDIDATES
            @test Molly.config_tile_threads(merged_cfg) in Molly.AUTOTUNE_TILE_THREAD_CANDIDATES
            @test length(Molly.TILE_LAUNCH_AUTOTUNE_CACHE) == 1

            simulate_sys = System(sys; coords=copy(sys.coords), velocities=copy(sys.velocities))
            optimize_tile_launch_config!(simulate_sys)
            cfg_before = Molly.tile_launch_config(simulate_sys)
            simulate!(simulate_sys, simulator, 1)
            @test Molly.tile_launch_config(simulate_sys) == cfg_before
        end

        @testset "Tile launch autotune triclinic unitless" begin
            n_atoms_tri = 48
            coords_tri = [SVector{D, T}(0.12 * i, 0.07 * i, 0.05 * i) for i in 1:n_atoms_tri]
            boundary_tri = TriclinicBoundary(
                SVector(T(12.0), T(0.0), T(0.0)),
                SVector(T(1.5), T(11.0), T(0.0)),
                SVector(T(0.5), T(1.0), T(10.0)),
            )
            atoms_tri = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.3), ϵ=T(1.0), λ=T(1.0)) for i in 1:n_atoms_tri]

            sys_tri = System(
                atoms=AT(atoms_tri),
                coords=AT(coords_tri),
                boundary=boundary_tri,
                pairwise_inters=(LennardJones(cutoff=DistanceCutoff(T(4.0))),),
                neighbor_finder=GPUNeighborFinder(
                    n_atoms=n_atoms_tri,
                    dist_cutoff=T(4.0),
                    array_type=AT,
                ),
                force_units=NoUnits,
                energy_units=NoUnits,
            )

            Molly.reset_tile_launch_config!(sys_tri)
            Molly.reset_tile_launch_autotune_cache!()
            chosen_block_y = optimize_tile_launch_config!(sys_tri)
            tuned_cfg = Molly.tile_launch_config(sys_tri)

            @test chosen_block_y == Molly.config_force_block_y(tuned_cfg)
            @test Molly.config_energy_block_y(tuned_cfg) in Molly.AUTOTUNE_ENERGY_BLOCK_Y_CANDIDATES
            @test Molly.config_tile_threads(tuned_cfg) in Molly.AUTOTUNE_TILE_THREAD_CANDIDATES
        end

        @testset "Morton Code Granularity (Phase 1)" begin
            Molly.sorted_morton_seq!(buffers, sys.coords, sys.boundary)
            
            morton_codes = Array(buffers.morton_seq_buffer_1)
            @test length(unique(morton_codes)) == n_atoms

            # Each axis has a power of two cells, chosen so that the cells are close to cubic
            w, n_cells_m1 = Molly.morton_grid(sys.boundary, 10)
            @test w == Molly.box_sides(sys.boundary) ./ 1024
            @test n_cells_m1 == SVector{3, UInt32}(1023, 1023, 1023)
            w, n_cells_m1 = Molly.morton_grid(CubicBoundary(T(16.0), T(16.0), T(4.0)), 10)
            @test n_cells_m1 == SVector{3, UInt32}(1023, 1023, 255)
            @test w[1] == w[3]
            w, n_cells_m1 = Molly.morton_grid(CubicBoundary(T(10.0), T(Inf), T(10.0)), 10)
            @test n_cells_m1 == SVector{3, UInt32}(1023, 0, 1023)
            w, n_cells_m1 = Molly.morton_grid(RectangularBoundary(T(4.0), T(9.0)), 10)
            @test n_cells_m1 == SVector{2, UInt32}(511, 1023)
        end
        
        @testset "Physical Data Reordering (Phase 2)" begin
            Molly.sorted_morton_seq!(buffers, sys.coords, sys.boundary)
            
            backend = Molly.get_backend(sys.coords)
            Molly.reorder_kernel!(backend, n_threads)(buffers.coords_reordered, sys.coords,
                                                      buffers.morton_seq; ndrange=n_atoms)

            reordered_coords = Array(buffers.coords_reordered)
            orig_coords = Array(sys.coords)
            morton_seq = Array(buffers.morton_seq)
            
            for i in 1:n_atoms
                @test reordered_coords[i] ≈ orig_coords[morton_seq[i]]
            end
            
            fill!(buffers.fs_mat, 0.0)
            fill!(buffers.fs_mat_reordered, 1.0)
            Molly.reverse_reorder_forces_kernel!(backend, n_threads)(buffers.fs_mat,
                        buffers.fs_mat_reordered, buffers.morton_seq, Val(3); ndrange=n_atoms)

            fs_mat = Array(buffers.fs_mat)
            for i in 1:n_atoms
                orig_idx = morton_seq[i]
                @test fs_mat[1, orig_idx] ≈ 1.0
                @test fs_mat[2, orig_idx] ≈ 1.0
                @test fs_mat[3, orig_idx] ≈ 1.0
            end
        end
    end
end

# General interactions to check the order of the forces on the GPU, see
#   `concurrent_with_pairwise`: one that adds a constant force to every atom and one that
#   records the forces it is given
struct ConstantForceInter{F}
    f::F
    concurrent::Bool
end

Molly.concurrent_with_pairwise(inter::ConstantForceInter) = inter.concurrent

function AtomsCalculators.forces!(fs, sys, inter::ConstantForceInter; kwargs...)
    fs .+= (inter.f,)
    return fs
end

mutable struct RecordForcesInter
    seen::Any
end

function AtomsCalculators.forces!(fs, sys, inter::RecordForcesInter; kwargs...)
    inter.seen = from_device(fs)
    return fs
end

@testset "Order of general interactions on the GPU" begin
    rec = RecordForcesInter(nothing)
    c1 = ConstantForceInter(SVector(1.0, 2.0, 3.0), true)
    c2 = ConstantForceInter(SVector(10.0, 20.0, 30.0), true)
    @test Molly.n_general_alongside((c1, rec, c2)) == 1
    @test Molly.n_general_alongside((c1, c2)) == 2
    @test Molly.n_general_alongside((rec, c1)) == 0
    @test Molly.n_general_alongside(()) == 0

    for AT in array_list_metal[2:end]
        Molly.uses_gpu_neighbor_finder(AT) || continue
        n_atoms = 100
        T = Molly.default_float_type(AT, Float64)
        coords = place_atoms(n_atoms, CubicBoundary(T(3.0)); min_dist=T(0.25),
                             rng=Xoshiro(10))
        atoms = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.3), ϵ=T(1.0), λ=T(1.0))
                 for i in 1:n_atoms]
        c1 = ConstantForceInter(SVector(T(1.0), T(2.0), T(3.0)), true)
        c2 = ConstantForceInter(SVector(T(10.0), T(20.0), T(30.0)), true)
        for grad_safe in (false, true)
            rec = RecordForcesInter(nothing)
            sys = System(
                atoms=AT(atoms),
                coords=AT(coords),
                boundary=CubicBoundary(T(3.0)),
                pairwise_inters=(LennardJones(cutoff=DistanceCutoff(T(1.0))),),
                general_inters=(c1, rec, c2),
                neighbor_finder=GPUNeighborFinder(n_atoms=n_atoms, dist_cutoff=T(1.2),
                                                  array_type=AT),
                force_units=NoUnits,
                energy_units=NoUnits,
                grad_safe=grad_safe,
            )
            fs = from_device(forces(sys))
            fs_pairwise = from_device(forces(System(sys; general_inters=())))
            @test maximum(norm.(fs_pairwise)) > 1
            # The recording interaction sees the forces of the interactions before it, and
            #   the one after it is added afterwards
            @test rec.seen ≈ fs_pairwise .+ (c1.f,)
            @test fs ≈ fs_pairwise .+ (c1.f + c2.f,)
        end
    end
end

# Gives a hydrogen of a water molecule a velocity out of the plane of the molecule after a
#   step, so that the next drift of 0.002 ps moves it 0.3 nm away from the settled molecule
struct DistortWaterAt
    step_n::Int
    oxygen::Int
end

function Molly.shortcut_sim(d::DistortWaterAt, sys, buffers, neighbors, step_n; kwargs...)
    if step_n == d.step_n
        coords, vels = from_device(sys.coords), from_device(sys.velocities)
        o, h1, h2 = coords[d.oxygen], coords[d.oxygen + 1], coords[d.oxygen + 2]
        normal = normalize(cross(ustrip.(vector(o, h1, sys.boundary)),
                                 ustrip.(vector(o, h2, sys.boundary))))
        vels[d.oxygen + 1] += 150 * normal * unit(vels[1][1])
        copyto!(sys.velocities, vels)
    end
    return false
end

# Stands in for a system whose arrays and boundary are replaced between calls of `replay!`
mutable struct FakeSystem{C}
    coords::C
    velocities::C
    atoms::C
    boundary::Any
end

# A backend whose "graphs" run the function when launched, to test which calls of
#   `replay!` capture, without a GPU. A graph keeps the boundary of the system it was
#   captured with, and launching it with another boundary is counted as stale.
mutable struct FakeGraphBackend
    n_captures::Int
    fail_with::Any
    sys::Any
    n_stale::Int
end

FakeGraphBackend(n_captures, fail_with) = FakeGraphBackend(n_captures, fail_with, nothing, 0)

struct FakeCaptureError <: Exception end

Molly.supports_step_graphs(::FakeGraphBackend) = true
Molly.is_capture_error(::FakeGraphBackend, e) = e isa FakeCaptureError
function Molly.launch_step_graph(backend::FakeGraphBackend, (f, boundary))
    boundary === backend.sys.boundary || (backend.n_stale += 1)
    f()
end

function Molly.capture_step_graph(backend::FakeGraphBackend, f, graph)
    isnothing(backend.fail_with) || throw(backend.fail_with)
    backend.n_captures += 1
    return (f, backend.sys.boundary)
end

@testset "GPU step graph bookkeeping" begin
    # The boundary stands for anything of the system that a graph keeps
    sys = FakeSystem([0.0], [0.0], [0.0], 1)
    backend = FakeGraphBackend(0, nothing, sys, 0)
    graphs = Molly.new_step_graphs(backend, sys, false)
    n_calls = Ref(0)
    count_call() = (n_calls[] += 1; nothing)
    function replay_with_boundary(boundary, n)
        sys.boundary = boundary
        for _ in 1:n
            Molly.replay!(count_call, graphs)
        end
        return backend.n_captures
    end
    m = Molly.graph_min_uses
    # Captured on the second call, not the first
    @test replay_with_boundary(1, 1) == 0
    @test replay_with_boundary(1, m + 1) == 1
    # Captured again at once as the last boundary was used often, not when boundaries are
    #   used fewer than `graph_min_uses` times, and then on that use of a boundary kept
    @test replay_with_boundary(2, m - 1) == 2
    @test replay_with_boundary(3, m - 1) == 2
    @test replay_with_boundary(3, 1) == 3
    # After boundaries used too seldom for a graph to pay off, graphs are no longer used
    n_short = Molly.graph_max_short_states
    @test replay_with_boundary(4, m - 1) == 4
    for b in 5:(4 + n_short)
        @test replay_with_boundary(b, m - 1) == 4
    end
    @test graphs.off[]
    @test replay_with_boundary(100, 2 * m) == 4
    @test n_calls[] == 1 + (m + 1) + 2 * (m - 1) + 1 + (n_short + 1) * (m - 1) + 2 * m
    # A graph of an old boundary is never launched
    @test backend.n_stale == 0

    # If the kernels can not be captured they are launched one by one, with a warning
    backend = FakeGraphBackend(0, FakeCaptureError())
    graphs = Molly.new_step_graphs(backend, sys, false)
    n_calls[] = 0
    @test_logs (:warn, r"could not be captured") match_mode=:any for _ in 1:4
        Molly.replay!(count_call, graphs)
    end
    @test n_calls[] == 4
    # Other errors are not hidden
    graphs = Molly.new_step_graphs(FakeGraphBackend(0, ErrorException("bug")), sys, false)
    Molly.replay!(count_call, graphs)
    @test_throws ErrorException Molly.replay!(count_call, graphs)
end

# The graphs of `replay!`, only for backends that have them
function test_replay(AT, T)
    # A graph is kept for each set of arguments, so a scalar argument is not frozen
    x = AT(zeros(SVector{3, T}, 10))
    fake_sys = (coords=x, velocities=x, atoms=x, boundary=CubicBoundary(T(1)))
    backend = Molly.get_backend(x)
    graphs = Molly.new_step_graphs(backend, fake_sys, false)
    add!(x, a) = (x .+= (SVector{3, T}(a, a, a),))
    for _ in 1:4
        Molly.replay!(add!, graphs, x, T(1))
        Molly.replay!(add!, graphs, x, T(10))
    end
    @test all(==(SVector{3, T}(44, 44, 44)), from_device(x))

    # A graph is captured again when an array of the system is replaced, also one that the
    #   graph takes from the system rather than as an argument
    for field in (:coords, :velocities, :atoms)
        fake = FakeSystem(AT(zeros(SVector{3, T}, 10)), AT(zeros(SVector{3, T}, 10)),
                          AT(zeros(SVector{3, T}, 10)), nothing)
        graphs = Molly.new_step_graphs(backend, fake, false)
        add_to!() = (getfield(fake, field) .+= (SVector{3, T}(1, 0, 0),); nothing)
        for _ in 1:4
            Molly.replay!(add_to!, graphs)
        end
        new_array = AT(zeros(SVector{3, T}, 10))
        setfield!(fake, field, new_array)
        for _ in 1:5
            Molly.replay!(add_to!, graphs)
        end
        @test all(==(SVector{3, T}(5, 0, 0)), from_device(new_array))
    end

    # A value that changes on the host but not in the arguments is frozen in the graph,
    #   which the check finds
    graphs = Molly.new_step_graphs(backend, fake_sys, true)
    host_value = Ref(T(0))
    add_host!(x) = (host_value[] += 1; x .+= (SVector{3, T}(host_value[], 0, 0),))
    Molly.replay!(add_host!, graphs, x)
    Molly.replay!(add_host!, graphs, x)
    @test_throws ErrorException Molly.replay!(add_host!, graphs, x)
end

# A removal of the CM motion without graphs between launches of a graph of it, as on the
#   steps that find the constraint virial, does not leave momentum behind
function test_replay_cm_removal(AT, T, atoms, coords, vels, boundary, n_atoms)
    sys = System(atoms=AT(atoms), coords=AT(coords), velocities=AT(vels),
                 boundary=boundary, force_units=NoUnits, energy_units=NoUnits)
    cm_graphs = Molly.new_step_graphs(Molly.get_backend(sys.coords), sys, false)
    remove_cm!() = Molly.remove_CM_motion!(sys)
    add_momentum!() = (sys.velocities .+= (SVector{3, T}(1, 2, 3),))
    Molly.replay!(remove_cm!, cm_graphs)
    Molly.replay!(remove_cm!, cm_graphs)
    add_momentum!()
    Molly.remove_CM_motion!(sys)
    add_momentum!()
    Molly.replay!(remove_cm!, cm_graphs)
    @test norm(sum(from_device(sys.velocities))) < 1e-3 * n_atoms
end

@testset "GPU step graphs" begin
    for AT in array_list_metal[2:end]
        Molly.uses_gpu_neighbor_finder(AT) || continue
        T = Molly.default_float_type(AT, Float64)
        # Only some backends have GPU graphs, on the others `gpu_graphs` does nothing
        has_graphs = Molly.supports_step_graphs(Molly.get_backend(AT(zeros(T, 1))))
        if has_graphs
            test_replay(AT, T)
        end

        # Trajectories with graphs match those without, through rebuilds of the tile list
        n_atoms = 300
        boundary = CubicBoundary(T(3.0))
        coords = place_atoms(n_atoms, boundary; min_dist=T(0.25), rng=Xoshiro(11))
        rng = Xoshiro(12)
        vels = [SVector{3, T}(randn(rng, T, 3)) for _ in 1:n_atoms]
        atoms = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.3), ϵ=T(1.0))
                 for i in 1:n_atoms]
        # Every 2 steps all removals use the same graph, which needs the buffer zeroed, and
        #   every 3 steps the removal changes which graph is needed
        for remove_CM_motion in (1, 2, 3)
            runs = map((false, true)) do use_graphs
                sys = System(atoms=AT(atoms), coords=AT(coords), velocities=AT(vels),
                             boundary=boundary,
                             pairwise_inters=(LennardJones(cutoff=DistanceCutoff(T(1.0))),),
                             # Adds momentum, so that the removal of the CM motion matters
                             general_inters=(ConstantForceInter(SVector{3, T}(1, 2, 3), true),),
                             neighbor_finder=GPUNeighborFinder(n_atoms=n_atoms,
                                                    dist_cutoff=T(1.1), array_type=AT),
                             force_units=NoUnits, energy_units=NoUnits)
                simulate!(sys, VelocityVerlet(dt=T(0.002), remove_CM_motion=remove_CM_motion),
                          300; gpu_graphs=use_graphs)
                return from_device(sys.coords), from_device(sys.velocities)
            end
            (c1, v1), (c2, v2) = runs
            @test maximum(norm.(vector.(c1, c2, (boundary,)))) < 1e-3
            @test maximum(norm.(v1 .- v2)) < 1e-2
            @test norm(sum(v2)) < 1e-3 * n_atoms
        end
        has_graphs && test_replay_cm_removal(AT, T, atoms, coords, vels, boundary, n_atoms)

        # Graphs of the steps with SETTLE (water) and LINCS (bonds to hydrogen) give the same
        #   coordinates and velocities as launching the kernels one by one at every step,
        #   with the pressure, and so the constraint virial, found every 5 steps
        ff = MolecularForceField(joinpath.(ff_dir, ["tip3p_standard.xml", "benzene.xml"])...)
        solvated(; constraints=:hbonds, rigid_water=true, kwargs...) = System(
                    joinpath(data_dir, "benzene_solv.pdb"), ff; array_type=AT, float_type=T,
                    center_coords=false, constraints=constraints, rigid_water=rigid_water,
                    kwargs...)
        # Runs long enough for graphs to be used
        n_steps = Molly.graph_min_steps + 20
        sys = solvated(loggers=(pressure=PressureLogger(5),))
        @test Set(nameof.(typeof.(values(sys.constraints)))) == Set((:SETTLE, :LINCS))
        random_velocities!(sys, 300.0u"K"; rng=Xoshiro(13))
        for remove_CM_motion in (1, 2, 3)
            sim = VelocityVerlet(dt=T(0.002)u"ps", remove_CM_motion=remove_CM_motion)
            simulate!(sys, sim, n_steps; gpu_graphs=:check)
        end

        # The same without `:check`, which redoes host work that a graph leaves out, so
        #   the pressures show whether the virial steps do it. The interval is odd, so that
        #   the virial steps are on both of the two sets of force arrays.
        pressures = map((false, true)) do use_graphs
            sys = solvated(loggers=(pressure=PressureLogger(5),))
            random_velocities!(sys, 300.0u"K"; rng=Xoshiro(13))
            simulate!(sys, VelocityVerlet(dt=T(0.002)u"ps"), n_steps + 10;
                      gpu_graphs=use_graphs)
            return values(sys.loggers.pressure)
        end
        @test length(pressures[2]) == length(pressures[1])
        p_ref = maximum(norm, ustrip.(pressures[1]))
        @test maximum(norm.(ustrip.(pressures[2]) .- ustrip.(pressures[1]))) < 1e-2 * p_ref

        # Langevin, whose noise counter is kept on the device with graphs: the same random
        #   numbers give the same trajectory as without graphs, and a counter that a graph
        #   kept fixed or advanced twice would not. With and without constraints, which
        #   use different kernels, and the CM motion is removed.
        for (constraints, dt) in ((:hbonds, 0.002), (:none, 0.0005))
            langevin = Langevin(dt=T(dt)u"ps", temperature=T(300)u"K",
                                friction=T(10)u"ps^-1")
            runs = map((false, true)) do use_graphs
                sys = solvated(constraints=constraints, rigid_water=(constraints != :none),
                               loggers=(pressure=PressureLogger(5),))
                random_velocities!(sys, 300.0u"K"; rng=Xoshiro(13))
                simulate!(sys, langevin, n_steps; rng=Xoshiro(14), gpu_graphs=use_graphs)
                return from_device(sys.coords), from_device(sys.velocities),
                       values(sys.loggers.pressure), sys.boundary, from_device(masses(sys))
            end
            (c1, v1, p1, box, ms), (c2, v2, p2, _, _) = runs
            @test maximum(norm.(vector.(c1, c2, (box,)))) < 1e-3u"nm"
            @test maximum(norm.(v1 .- v2)) < 1e-2u"nm * ps^-1"
            @test maximum(norm.(ustrip.(p2) .- ustrip.(p1))) <
                                                        1e-2 * maximum(norm, ustrip.(p1))
            @test norm(sum(ms .* v2)) < 1e-4 * sum(norm.(ms .* v2))
        end
        langevin = Langevin(dt=T(0.002)u"ps", temperature=T(300)u"K",
                            friction=T(10)u"ps^-1")
        sys = solvated()
        random_velocities!(sys, 300.0u"K"; rng=Xoshiro(13))
        simulate!(sys, langevin, n_steps; rng=Xoshiro(14), gpu_graphs=:check)

        # A water molecule that SETTLE can not settle is reported with graphs, by the host
        #   part of SETTLE that is run after a graph
        sim = VelocityVerlet(dt=T(0.002)u"ps")
        for sim_distort in (sim, langevin)
            sys = solvated()
            random_velocities!(sys, 300.0u"K"; rng=Xoshiro(13))
            water = findfirst(ad -> ad.res_name == "HOH", sys.atoms_data)
            distort = DistortWaterAt(Molly.graph_min_steps + 5, water)
            @test_logs (:warn, r"too distorted") match_mode=:any simulate!(sys, sim_distort,
                                    n_steps; gpu_graphs=true, shortcut=distort)
        end

        # Virtual sites (TIP4P), which are placed between the graphs
        ff_tip4p = MolecularForceField(joinpath(ff_dir, "tip4pfb.xml"))
        for sim_vs in (sim, langevin)
            runs = map((false, true)) do use_graphs
                sys = System(joinpath(data_dir, "tip4pew.pdb"), ff_tip4p; array_type=AT,
                             float_type=T, center_coords=false, constraints=:hbonds,
                             rigid_water=true, nonbonded_method=SetupCoulombReactionField())
                random_velocities!(sys, 300.0u"K"; rng=Xoshiro(13))
                simulate!(sys, sim_vs, n_steps; rng=Xoshiro(14), gpu_graphs=use_graphs)
                return from_device(sys.coords), sys.boundary
            end
            (c1, box), (c2, _) = runs
            @test maximum(norm.(vector.(c1, c2, (box,)))) < 1e-3u"nm"
        end

        # With a thermostat and a barostat, whose steps change the velocities and the
        #   boundary on the host, so that the graphs are captured again
        sys = solvated()
        random_velocities!(sys, 300.0u"K"; rng=Xoshiro(13))
        boundary_start = sys.boundary
        # The barostat acts seldom enough for the graphs to be captured again after it
        n_baro = 4 * Molly.graph_min_uses
        coupling = (VelocityRescaleThermostat(T(300)u"K", T(0.1)u"ps"; n_steps=5),
                    CRescaleBarostat(T(1)u"bar", T(0.5)u"ps"; n_steps=n_baro))
        sim_coupled = VelocityVerlet(dt=T(0.002)u"ps", coupling=coupling)
        simulate!(sys, sim_coupled, 3 * n_baro + 5; gpu_graphs=:check)
        @test sys.boundary != boundary_start

        # Graphs that can not be used say why
        sys_shake = solvated(constraint_algorithm=SetupSHAKE_RATTLE())
        @test_logs (:warn, r"constraint of type SHAKE_RATTLE") match_mode=:any simulate!(
                                                        sys_shake, sim, 2; gpu_graphs=true)
        @test_logs (:warn, r"grad_safe=true") match_mode=:any simulate!(
                                    solvated(grad_safe=true), sim, 2; gpu_graphs=true)
        @test_logs (:warn, r"check_nans=true") match_mode=:any simulate!(
                                    solvated(), sim, 2; gpu_graphs=true, check_nans=true)
        for invalid in (:yes, 1, 0)
            @test_throws ArgumentError simulate!(solvated(), sim, 2; gpu_graphs=invalid)
        end
    end
end

@testset "GPU step graphs on the CPU" begin
    ff = MolecularForceField(joinpath.(ff_dir, ["tip3p_standard.xml", "benzene.xml"])...)
    sys = System(joinpath(data_dir, "benzene_solv.pdb"), ff; center_coords=false)
    @test_logs (:warn, r"on the backend") match_mode=:any simulate!(sys,
                VelocityVerlet(dt=0.001u"ps"), 2; gpu_graphs=true, check_nans=false)
end
