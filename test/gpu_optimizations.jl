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
            @test cfg_auto.tile_tree_min_blocks == Molly.TILE_LAUNCH_UNSET
            @test Molly.config_force_block_y(cfg_auto) === nothing
            @test Molly.config_force_maxregs(cfg_auto) === nothing
            @test Molly.config_tile_threads(cfg_auto) === nothing
            @test Molly.config_energy_block_y(cfg_auto) === nothing
            @test Molly.config_tile_tree_min_blocks(cfg_auto) === nothing
            @test_throws ArgumentError Molly.TileLaunchConfig(tile_tree_min_blocks=0)

            cfg_explicit = Molly.set_tile_launch_config!(sys;
                force_block_y=T == Float64 ? 8 : 12,
                force_maxregs=56,
                tile_threads=(16, 8),
                energy_block_y=4,
                tile_tree_min_blocks=1_000,
            )
            cfg_current = Molly.tile_launch_config(sys)
            @test Molly.config_force_block_y(cfg_current) == Molly.config_force_block_y(cfg_explicit)
            @test Molly.config_force_maxregs(cfg_current) == Molly.config_force_maxregs(cfg_explicit)
            @test Molly.config_tile_threads(cfg_current) == Molly.config_tile_threads(cfg_explicit)
            @test Molly.config_energy_block_y(cfg_current) == Molly.config_energy_block_y(cfg_explicit)
            @test Molly.config_tile_tree_min_blocks(cfg_current) == 1_000

            fs_api = forces(sys, find_neighbors(sys))
            @test length(fs_api) == n_atoms

            Molly.reset_tile_launch_config!(sys)
            cfg_reset = Molly.tile_launch_config(sys)
            @test Molly.config_force_block_y(cfg_reset) === nothing
            @test Molly.config_force_maxregs(cfg_reset) === nothing
            @test Molly.config_tile_threads(cfg_reset) === nothing
            @test Molly.config_energy_block_y(cfg_reset) === nothing
            @test Molly.config_tile_tree_min_blocks(cfg_reset) === nothing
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

            # A small system is left to the heuristic, which uses the search over all
            #   pairs, and the tree search is not timed. The work-group is not tuned when
            #   the tree search is set with the environment variable.
            @test Molly.config_tile_tree_min_blocks(tuned_cfg) === nothing
            buffers_tune = Molly.init_buffers!(sys, 1)
            Molly.autotune_prepare_common_state!(buffers_tune, sys, n_atoms)
            withenv("MOLLY_TILE_TREE_MIN_BLOCKS" => nothing) do
                threads, tree_min_blocks = Molly.autotune_tile_search!(buffers_tune, sys, n_atoms)
                @test threads in Molly.AUTOTUNE_TILE_THREAD_CANDIDATES
                @test isnothing(tree_min_blocks)
            end
            withenv("MOLLY_TILE_TREE_MIN_BLOCKS" => "1") do
                @test Molly.autotune_tile_search!(buffers_tune, sys, n_atoms) ==
                                                                        (nothing, nothing)
            end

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

            # The two searches are timed against each other for a system with a number of
            #   blocks close to where the heuristic switches to the tree search, here a
            #   sparse fluid with a short cutoff and so few tiles per block
            n_atoms_large = 262_144
            L = T(cbrt(n_atoms_large / 10))
            rng = Xoshiro(3)
            sys_large = System(
                atoms=AT([Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.03), ϵ=T(1.0), λ=T(1.0))
                          for i in 1:n_atoms_large]),
                coords=AT([L .* rand(rng, SVector{D, T}) for _ in 1:n_atoms_large]),
                boundary=CubicBoundary(L),
                pairwise_inters=(LennardJones(cutoff=DistanceCutoff(T(0.1))),),
                neighbor_finder=GPUNeighborFinder(n_atoms=n_atoms_large, dist_cutoff=T(0.1),
                                                  array_type=AT),
                force_units=NoUnits,
                energy_units=NoUnits,
            )
            buffers_large = Molly.init_buffers!(sys_large, 1)
            Molly.autotune_prepare_common_state!(buffers_large, sys_large, n_atoms_large)
            n_blocks_large = cld(n_atoms_large, 32)
            withenv("MOLLY_TILE_TREE_MIN_BLOCKS" => nothing) do
                threads, tree_min_blocks = Molly.autotune_tile_search!(buffers_large,
                                                        sys_large, n_atoms_large)
                min_blocks = Molly.tile_tree_min_blocks_heuristic(sys_large, n_blocks_large,
                                                        buffers_large.num_tile_candidates)
                @test min_blocks / 2 <= n_blocks_large < 2 * min_blocks
                @test threads in Molly.AUTOTUNE_TILE_THREAD_CANDIDATES
                @test tree_min_blocks in (1, typemax(Int))
                # It is stored in the launch config, which sets the search that is used
                optimize_tile_launch_config!(sys_large)
                cfg_large = Molly.tile_launch_config(sys_large)
                @test Molly.config_tile_tree_min_blocks(cfg_large) in (1, typemax(Int))
                @test Molly.use_tile_tree(sys_large, n_blocks_large, 0) ==
                                    (Molly.config_tile_tree_min_blocks(cfg_large) == 1)
            end
            # It is not timed when the number of blocks is set
            withenv("MOLLY_TILE_TREE_MIN_BLOCKS" => "1000000") do
                @test isnothing(Molly.autotune_tile_search!(buffers_large, sys_large,
                                                            n_atoms_large)[2])
            end
            Molly.reset_tile_launch_autotune_cache!()

            Molly.reset_tile_launch_config!(sys)
        end

        @testset "Setup-time tile launch autotune" begin

            ff = MolecularForceField(joinpath(ff_dir, "tip3p.xml"); units=true)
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

        @testset "Hilbert Code Granularity (Phase 1)" begin
            Molly.sort_reorder_seq!(buffers, sys.coords, sys.boundary)
            reorder_codes = Array(buffers.reorder_codes)
            @test length(unique(reorder_codes)) == n_atoms
            # The Int32 codes hold 3 * 10 bits but not 3 * 11
            @test_throws ArgumentError Molly.sort_reorder_seq!(buffers, sys.coords,
                                                               sys.boundary, 11)
        end

        @testset "Physical Data Reordering (Phase 2)" begin
            Molly.sort_reorder_seq!(buffers, sys.coords, sys.boundary)
            
            backend = Molly.get_backend(sys.coords)
            Molly.reorder_kernel!(backend, n_threads)(buffers.coords_reordered, sys.coords,
                                                      buffers.reorder_seq; ndrange=n_atoms)

            reordered_coords = Array(buffers.coords_reordered)
            orig_coords = Array(sys.coords)
            reorder_seq = Array(buffers.reorder_seq)
            
            for i in 1:n_atoms
                @test reordered_coords[i] ≈ orig_coords[reorder_seq[i]]
            end
            
            fill!(buffers.fs_mat, 0.0)
            fill!(buffers.fs_mat_reordered, 1.0)
            Molly.reverse_reorder_forces_kernel!(backend, n_threads)(buffers.fs_mat,
                        buffers.fs_mat_reordered, buffers.reorder_seq, Val(3);
                        ndrange=n_atoms)

            fs_mat = Array(buffers.fs_mat)
            for i in 1:n_atoms
                orig_idx = reorder_seq[i]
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

@testset "Side streams of tasks on the GPU" begin
    # Each task that calculates forces on the GPU uses a side stream, see `run_side_work!`,
    #   and the streams of tasks that have finished are used again rather than piling up
    for (AT, ext_name) in ((CuArray, :MollyCUDAExt), (ROCArray, :MollyAMDGPUExt))
        AT in array_list || continue
        ext = Base.get_extension(Molly, ext_name)
        n_atoms = 100
        T = Float64
        boundary = CubicBoundary(T(3.0))
        atoms = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.3), ϵ=T(1.0), λ=T(1.0))
                 for i in 1:n_atoms]
        coords = place_atoms(n_atoms, boundary; min_dist=T(0.25), rng=Xoshiro(10))
        bonds = InteractionList2Atoms(AT(Int32.(1:2:20)), AT(Int32.(2:2:20)),
                                      AT([HarmonicBond(T(100.0), T(0.2)) for _ in 1:10]))
        make_sys(grad_safe) = System(
            atoms=AT(atoms),
            coords=AT(coords),
            boundary=boundary,
            pairwise_inters=(LennardJones(cutoff=DistanceCutoff(T(1.0))),),
            specific_inter_lists=(bonds,),
            general_inters=(ConstantForceInter(SVector(T(1.0), T(2.0), T(3.0)), true),),
            neighbor_finder=GPUNeighborFinder(n_atoms=n_atoms, dist_cutoff=T(1.2),
                                              array_type=AT),
            force_units=NoUnits,
            energy_units=NoUnits,
            grad_safe=grad_safe,
        )
        fs_serial = from_device(forces(make_sys(true)))
        n_at_once, n_rounds = 4, 16
        systems = [make_sys(false) for _ in 1:n_at_once]
        streams = Base.IdSet{Any}()
        all_match = true
        results_lock = ReentrantLock()
        for _ in 1:n_rounds
            @sync for sys in systems
                Threads.@spawn begin
                    fs = from_device(forces(sys))
                    stream = ext.side_stream().stream
                    @lock results_lock begin
                        push!(streams, stream)
                        all_match &= fs ≈ fs_serial
                    end
                end
            end
        end
        @test all_match
        @test length(streams) <= n_at_once
    end
end

@testset "Hilbert curve" begin
    # The order of the atoms of GPUNeighborFinder along the Hilbert curve, see
    #   `sort_reorder_seq!`.
    # The Hilbert curve through the 2^bits cells along each axis visits every cell once,
    #   starts at the origin, goes from a cell to one that shares a face with it, and each
    #   aligned run of 2^(l * D) cells along it is an aligned cube of 2^l cells along each axis
    for (D, bits) in ((2, 1), (2, 2), (2, 5), (3, 1), (3, 2), (3, 4))
        n = 1 << bits
        cells = vec([ntuple(k -> UInt32(c[k] - 1), D)
                     for c in CartesianIndices(ntuple(_ -> n, D))])
        codes = [Molly.hilbert_code(c, bits, Val(D)) for c in cells]
        @test codes isa Vector{Int32}
        @test sort(codes) == Int32.(0:(n^D - 1))
        order = cells[sortperm(codes)]
        @test order[1] == ntuple(_ -> UInt32(0), D)
        @test all(k -> sum(abs.(Int.(order[k]) .- Int.(order[k - 1]))) == 1, 2:length(order))
        @test all(1:(bits - 1)) do l
            run_length = 1 << (D * l)
            all(1:(length(order) ÷ run_length)) do r
                run = order[((r - 1) * run_length + 1):(r * run_length)]
                allequal(map(c -> c .>> l, run))
            end
        end
    end

    # With the 10 bits used in 3D the codes fit in 30 bits, cells give different codes, and
    #   the cells of an octant of the grid share the top 3 bits of their codes
    rng = Xoshiro(10)
    cells = unique([Tuple(rand(rng, UInt32(0):UInt32(1023), 3)) for _ in 1:20_000])
    codes = [Molly.hilbert_code(c, 10, Val(3)) for c in cells]
    @test all(c -> 0 <= c < 2^30, codes)
    @test allunique(codes)
    @test all(k -> (cells[k] .>> 9 == cells[k + 1] .>> 9) == (codes[k] >> 27 == codes[k + 1] >> 27),
              1:(length(cells) - 1))

    # The cells are cubic, with 2^bits of them along the longest finite side
    T = Float64
    w, finite_sides = Molly.hilbert_grid(CubicBoundary(T(8.0)), 10)
    @test w == T(8.0) / 1024
    @test finite_sides == SVector(true, true, true)
    w, finite_sides = Molly.hilbert_grid(CubicBoundary(T(16.0), T(16.0), T(4.0)), 10)
    @test w == T(16.0) / 1024
    w, finite_sides = Molly.hilbert_grid(CubicBoundary(T(10.0), T(Inf), T(10.0)), 10)
    @test w == T(10.0) / 1024
    @test finite_sides == SVector(true, false, true)
    w, finite_sides = Molly.hilbert_grid(CubicBoundary(T(Inf)), 10)
    @test finite_sides == SVector(false, false, false)
    w, finite_sides = Molly.hilbert_grid(RectangularBoundary(T(4.0), T(9.0)), 10)
    @test w == T(9.0) / 1024
    @test finite_sides == SVector(true, true)
    w, finite_sides = Molly.hilbert_grid(TriclinicBoundary(SVector(T(4.0), T(0.0), T(0.0)),
                            SVector(T(1.0), T(5.0), T(0.0)), SVector(T(-1.0), T(1.0), T(3.0))), 10)
    @test w == T(5.0) / 1024
    w, finite_sides = Molly.hilbert_grid(CubicBoundary(T(8.0)u"nm"), 10)
    @test w == T(8.0)u"nm" / 1024

    # The cell of a coordinate is that of its image in the box, at the edges of the box too
    side, w = T(8.0), T(8.0) / 1024
    cell_index(x) = Molly.hilbert_cell_index(x, side, w, true, 10)
    @test cell_index(T(0.0)) == 0
    @test cell_index(T(4.0)) == 512
    @test cell_index(prevfloat(side)) == 1023
    @test cell_index(side) == 0
    @test cell_index(-eps(side)) == 1023
    @test cell_index(T(4.0) + 3 * side) == 512
    @test cell_index(T(4.0) - 2 * side) == 512
    @test Molly.hilbert_cell_index(T(123.0), T(Inf), w, false, 10) == 0
    @test Molly.hilbert_cell_index(T(4.0)u"nm", side * u"nm", w * u"nm", true, 10) == 512

    # The kernel gives the codes of the cells of the coordinates, in the box or outside it,
    #   and sorts the atoms by them
    tiled_array_types = filter(AT -> Molly.supports_tiled_kernels(Molly.array_type_backend(AT)),
                               array_list)
    boundaries = (
        CubicBoundary(T(6.0), T(5.0), T(3.0)),
        RectangularBoundary(T(6.0), T(2.5)),
        TriclinicBoundary(SVector(T(4.0), T(0.0), T(0.0)), SVector(T(1.0), T(4.0), T(0.0)),
                          SVector(T(-1.5), T(1.0), T(4.0))),
    )
    for AT in tiled_array_types, boundary in boundaries
        D = AtomsBase.n_dimensions(boundary)
        n_atoms = 500
        coords = place_atoms(n_atoms, boundary; min_dist=T(0.05), rng=Xoshiro(D))
        atoms = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.1), ϵ=T(0.1))
                 for i in 1:n_atoms]
        sys = System(atoms=to_device(atoms, AT), coords=to_device(coords, AT),
                     boundary=boundary,
                     pairwise_inters=(LennardJones(cutoff=DistanceCutoff(T(1.0))),),
                     neighbor_finder=GPUNeighborFinder(n_atoms=n_atoms, dist_cutoff=T(1.0), array_type=AT),
                     force_units=NoUnits, energy_units=NoUnits)
        buffers = Molly.init_buffers_gpu(sys, 1)

        Molly.sort_reorder_seq!(buffers, sys.coords, sys.boundary)
        codes = from_device(buffers.reorder_codes)[1:n_atoms]
        w, _ = Molly.hilbert_grid(boundary, 10)
        sides = Molly.box_sides(boundary)
        expected = map(coords) do c
            c_box = Molly.aligned_coord(c, boundary)
            cell = ntuple(k -> UInt32(clamp(floor(Int, mod(c_box[k], sides[k]) / w), 0, 1023)),
                          D)
            Molly.hilbert_code(cell, 10, Val(D))
        end
        @test codes == expected
        seq = from_device(buffers.reorder_seq)[1:n_atoms]
        @test sort(seq) == 1:n_atoms
        @test issorted(codes[seq])

        # Images of the atoms in other cells of the lattice are in the same cells
        # `box_matrix` is 3x3 for a 2D box as well
        B = Molly.box_matrix(boundary)[1:D, 1:D]
        shift_rng = Xoshiro(D + 10)
        coords_shifted = [c + SVector{D, T}(B * rand(shift_rng, -2:2, D)) for c in coords]
        Molly.sort_reorder_seq!(buffers, to_device(coords_shifted, AT), sys.boundary)
        @test from_device(buffers.reorder_codes)[1:n_atoms] == codes

        if D == 3
            # The codes are Int32, which holds 3 * 10 bits but not 3 * 11
            @test_throws ArgumentError Molly.sort_reorder_seq!(buffers, sys.coords,
                                                    sys.boundary, 11)
        end
    end

    # A coordinate that is not finite throws an error
    @test Molly.hilbert_cell_index(1.2f0, 2.0f0, 0.5f0, true, 2) == UInt32(2)
    @test Molly.hilbert_cell_index(-0.1f0, 2.0f0, 0.5f0, true, 2) == UInt32(3)
    @test_throws InexactError Molly.hilbert_cell_index(NaN32, 2.0f0, 0.5f0, true, 2)
end
