# A pairwise force that is not along the vector between the atoms, giving a virial
#   tensor that is not symmetric
struct NonCentralInter{T} <: PairwiseInteraction
    dist_cutoff::T
end

function Molly.force(inter::NonCentralInter, dr, atom_i, atom_j, force_units, special,
                     coord_i, coord_j, boundary, vel_i, vel_j, step_n, args...)
    T = eltype(dr)
    r2 = sum(abs2, dr)
    w = (r2 < inter.dist_cutoff^2 ? (1 - r2 / inter.dist_cutoff^2)^2 : zero(T))
    return w * SVector(T(0.3) * dr[2] + dr[1], T(-0.7) * dr[3] + dr[2], T(0.5) * dr[1] + dr[3])
end

@testset "GPU Consistency" begin
    # Every GPU backend with Float64 that supports the tiled kernels of GPUNeighborFinder
    for AT in array_list[2:end]
        Molly.uses_gpu_neighbor_finder(AT) || continue
        @testset "33-atom (No Cancellation)" begin
            n_atoms = 33
            D = 3
            T = Float64
            coords = [SVector{D, T}(0.5 * i, 0.5 * i, 0.5 * i) for i in 1:n_atoms]
            boundary = CubicBoundary(T(20.0), T(20.0), T(20.0))
            atoms = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.3), ϵ=T(1.0)) for i in 1:n_atoms]
            
            sys = System(
                atoms=AT(atoms),
                coords=AT(coords),
                boundary=boundary,
                pairwise_inters=(LennardJones(cutoff=DistanceCutoff(T(5.0))),),
                neighbor_finder=GPUNeighborFinder(
                    n_atoms=n_atoms,
                    dist_cutoff=T(5.0),
                    array_type=AT,
                ),
                force_units=NoUnits,
                energy_units=NoUnits
            )
            
            cpu_sys = System(
                atoms=atoms,
                coords=coords,
                boundary=boundary,
                pairwise_inters=(LennardJones(cutoff=DistanceCutoff(T(5.0))),),
                neighbor_finder=DistanceNeighborFinder(
                    eligible=trues(n_atoms, n_atoms),
                    dist_cutoff=T(5.0),
                ),
                force_units=NoUnits,
                energy_units=NoUnits
            )
            
            neighbors_cpu = find_neighbors(cpu_sys)
            fs_cpu = forces(cpu_sys, neighbors_cpu)
            fs_gpu = forces(sys, nothing)
            
            fs_gpu_cpu = Array(fs_gpu)
            for i in 1:n_atoms
                @test isapprox(fs_gpu_cpu[i], fs_cpu[i], rtol=1e-8, atol=1e-10)
            end
            
            pe_cpu = potential_energy(cpu_sys, neighbors_cpu)
            pe_gpu = potential_energy(sys, nothing)
            @test isapprox(pe_gpu, pe_cpu, rtol=1e-8, atol=1e-10)
        end

        @testset "Float64 Well-Posed" begin
            n_atoms = 100
            D = 3
            T = Float64
            
            coords = SVector{D, T}[]
            n_side = ceil(Int, n_atoms^(1/3))
            spacing = T(1.5)
            for i in 1:n_side, j in 1:n_side, k in 1:n_side
                if length(coords) < n_atoms
                    push!(coords, SVector{D, T}(i * spacing, j * spacing, k * spacing))
                end
            end
            
            box_size = T((n_side + 2) * spacing)
            boundary = CubicBoundary(box_size, box_size, box_size)
            atoms = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(1.0), ϵ=T(1.0)) for i in 1:n_atoms]
            
            r_cut = T(4.0)
            
            sys = System(
                atoms=AT(atoms),
                coords=AT(coords),
                boundary=boundary,
                pairwise_inters=(LennardJones(cutoff=DistanceCutoff(r_cut)),),
                neighbor_finder=GPUNeighborFinder(
                    n_atoms=n_atoms,
                    dist_cutoff=r_cut,
                    array_type=AT,
                ),
                force_units=NoUnits,
                energy_units=NoUnits
            )
            
            cpu_sys = System(
                atoms=atoms,
                coords=coords,
                boundary=boundary,
                pairwise_inters=(LennardJones(cutoff=DistanceCutoff(r_cut)),),
                neighbor_finder=DistanceNeighborFinder(
                    eligible=trues(n_atoms, n_atoms),
                    dist_cutoff=r_cut,
                ),
                force_units=NoUnits,
                energy_units=NoUnits
            )
            
            neighbors_cpu = find_neighbors(cpu_sys)
            fs_cpu = forces(cpu_sys, neighbors_cpu)
            pe_cpu = potential_energy(cpu_sys, neighbors_cpu)
            
            neighbors_gpu = find_neighbors(sys)
            fs_gpu = forces(sys, neighbors_gpu)
            pe_gpu = potential_energy(sys, neighbors_gpu)
            
            fs_gpu_cpu = Array(fs_gpu)
            
            for i in 1:n_atoms
                @test isapprox(fs_gpu_cpu[i], fs_cpu[i], rtol=1e-8, atol=1e-10)
            end
            
            @test isapprox(pe_gpu, pe_cpu, rtol=1e-8, atol=1e-10)
        end

        @testset "GPU remove_CM_motion!" begin
            n_atoms = 8
            T = Float32
            boundary = CubicBoundary(T(10.0)u"nm")
            coords = [SVector(T(i), T(i + 1), T(i + 2)) * u"nm" for i in 1:n_atoms]
            velocities = [SVector(T(0.1 * i), T(-0.2 * i), T(0.05 * (i - 3))) * u"nm/ps"
                          for i in 1:n_atoms]
            atoms = [Atom(
                index=i,
                mass=T(i + 1)u"g/mol",
                charge=T(0.0),
                σ=T(0.3)u"nm",
                ϵ=T(1.0)u"kJ * mol^-1",
            ) for i in 1:n_atoms]

            cpu_sys = System(
                atoms=atoms,
                coords=coords,
                velocities=velocities,
                boundary=boundary,
                force_units=u"kJ * mol^-1 * nm^-1",
                energy_units=u"kJ * mol^-1",
            )
            gpu_sys = System(
                atoms=AT(atoms),
                coords=AT(coords),
                velocities=AT(velocities),
                boundary=boundary,
                force_units=u"kJ * mol^-1 * nm^-1",
                energy_units=u"kJ * mol^-1",
            )

            remove_CM_motion!(cpu_sys)
            remove_CM_motion!(gpu_sys)
            gpu_velocities = Array(gpu_sys.velocities)

            for i in 1:n_atoms
                @test isapprox(gpu_velocities[i], cpu_sys.velocities[i], atol=T(1e-6)u"nm/ps")
            end
            cm_velocity = mapreduce((v, m) -> v * m, +, gpu_velocities, mass.(atoms)) / sum(mass.(atoms))
            @test isapprox(cm_velocity, zero(cm_velocity), atol=T(1e-6)u"nm/ps")
        end

        @testset "GPU tile lists (Units & Overflow)" begin
            n_atoms = 100
            atom_mass = 10.0u"g/mol"
            σ = 0.3u"nm"
            ϵ = 1.0u"kJ * mol^-1"
            boundary = CubicBoundary(10.0u"nm")
            
            Random.seed!(42)
            coords = [SVector(rand(), rand(), rand()) * 10.0u"nm" for _ in 1:n_atoms]
            velocities = [zero(SVector{3, typeof(1.0u"nm/ps")}) for _ in 1:n_atoms]
            atoms = [Atom(index=i, mass=atom_mass, charge=0.0, σ=σ, ϵ=ϵ) for i in 1:n_atoms]
            
            pairwise_inters_cpu = (LennardJones(
                cutoff=DistanceCutoff(3.0u"nm"),
                use_neighbors=false,
            ),)

            pairwise_inters_gpu = (LennardJones(
                cutoff=DistanceCutoff(3.0u"nm"),
            ),)
            
            sys_cpu = System(
                atoms=atoms,
                coords=coords,
                boundary=boundary,
                pairwise_inters=pairwise_inters_cpu,
                neighbor_finder=nothing,
                force_units=u"kJ * mol^-1 * nm^-1",
                energy_units=u"kJ * mol^-1",
            )
            
            sys_gpu = System(
                atoms=AT(atoms),
                coords=AT(coords),
                velocities=AT(velocities),
                boundary=boundary,
                pairwise_inters=pairwise_inters_gpu,
                neighbor_finder=GPUNeighborFinder(
                    n_atoms=n_atoms,
                    dist_cutoff=3.0u"nm",
                    array_type=AT,
                ),
                force_units=u"kJ * mol^-1 * nm^-1",
                energy_units=u"kJ * mol^-1",
            )
            
            f_cpu = forces(sys_cpu)
            f_gpu = forces(sys_gpu, nothing)
            f_gpu_host = Array(f_gpu)
            
            for i in 1:n_atoms
                @test isapprox(f_cpu[i], f_gpu_host[i], rtol=1e-8, atol=1e-10u"kJ * mol^-1 * nm^-1")
            end

            pe_cpu = potential_energy(sys_cpu)
            pe_gpu = potential_energy(sys_gpu, nothing)
            
            @test isapprox(pe_cpu, pe_gpu, atol=1e-10u"kJ * mol^-1")

            # Overflow test
            pairwise_inters_gpu_overflow = (LennardJones(
                cutoff=DistanceCutoff(20.0u"nm"),
            ),)

            sys_gpu_overflow = System(
                atoms=AT(atoms),
                coords=AT(coords),
                velocities=AT(velocities),
                boundary=boundary,
                pairwise_inters=pairwise_inters_gpu_overflow,
                neighbor_finder=GPUNeighborFinder(
                    n_atoms=n_atoms,
                    dist_cutoff=20.0u"nm",
                    array_type=AT,
                ),
                force_units=u"kJ * mol^-1 * nm^-1",
                energy_units=u"kJ * mol^-1",
                strictness=:nowarn,
            )

            function with_tiny_tile_capacity(buffers)
                tiny_capacity = 1
                return Molly.BuffersGPU(
                    buffers.fs_mat,
                    buffers.pe_vec_nounits,
                    buffers.virial,
                    buffers.virial_nounits,
                    buffers.kin_tensor,
                    buffers.pres_tensor,
                    buffers.box_mins,
                    buffers.box_maxs,
                    buffers.tree_mins,
                    buffers.tree_maxs,
                    buffers.morton_seq,
                    buffers.morton_seq_buffer_1,
                    buffers.morton_seq_inv,
                    buffers.excluded_pos,
                    buffers.special_pos,
                    buffers.block_exc_min,
                    buffers.block_exc_max,
                    AT(zeros(Int32, tiny_capacity)),
                    AT(zeros(Int32, tiny_capacity)),
                    AT(zeros(UInt8, tiny_capacity)),
                    AT(zeros(UInt32, tiny_capacity)),
                    AT(zeros(Int32, 1)),
                    AT(zeros(Int32, 1)),
                    buffers.coords_reordered,
                    buffers.velocities_reordered,
                    buffers.atoms_reordered,
                    buffers.fs_mat_reordered,
                    -1,
                    UInt64(0),
                    0,
                )
            end

            overflow_force_buffers = with_tiny_tile_capacity(Molly.init_buffers!(sys_gpu_overflow, 1))
            overflow_energy_buffers = with_tiny_tile_capacity(Molly.init_buffers!(sys_gpu_overflow, 1, true))

            # The tile list grows to fit rather than overflowing
            fs_tiny, _ = Molly.forces!(
                Molly.zero_forces(sys_gpu_overflow),
                sys_gpu_overflow,
                nothing,
                0,
                overflow_force_buffers,
                Val(false),
            )
            fs_ref = forces(sys_gpu_overflow, nothing)
            @test length(overflow_force_buffers.interacting_tiles_i) >= overflow_force_buffers.num_pairs > 1
            @test isapprox(map(f -> ustrip.(f), Array(fs_tiny)),
                           map(f -> ustrip.(f), Array(fs_ref)); rtol=1e-8)
            pe_tiny = potential_energy(sys_gpu_overflow, nothing, 0, overflow_energy_buffers)
            @test length(overflow_energy_buffers.interacting_tiles_i) >= overflow_energy_buffers.num_pairs > 1
            @test isapprox(pe_tiny, potential_energy(sys_gpu_overflow, nothing); rtol=1e-8)
        end

        @testset "Triclinic Boundary" begin
            n_atoms = 50
            D = 3
            T = Float64
            # Define a triclinic box
            boundary = TriclinicBoundary(SVector(2.0, 0.0, 0.0), SVector(0.1, 2.0, 0.0), SVector(0.2, 0.3, 2.0))
            
            Random.seed!(42)
            coords = [SVector{D, T}(rand()*1.5, rand()*1.5, rand()*1.5) for _ in 1:n_atoms]
            atoms = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.3), ϵ=T(1.0)) for i in 1:n_atoms]
            r_cut = T(0.8)

            sys = System(
                atoms=AT(atoms),
                coords=AT(coords),
                boundary=boundary,
                pairwise_inters=(LennardJones(cutoff=DistanceCutoff(r_cut)),),
                neighbor_finder=GPUNeighborFinder(
                    n_atoms=n_atoms,
                    dist_cutoff=r_cut,
                    array_type=AT,
                ),
                force_units=NoUnits,
                energy_units=NoUnits
            )
            
            cpu_sys = System(
                atoms=atoms,
                coords=coords,
                boundary=boundary,
                pairwise_inters=(LennardJones(cutoff=DistanceCutoff(r_cut)),),
                neighbor_finder=DistanceNeighborFinder(
                    eligible=trues(n_atoms, n_atoms),
                    dist_cutoff=r_cut,
                ),
                force_units=NoUnits,
                energy_units=NoUnits
            )
            
            fs_cpu = forces(cpu_sys, find_neighbors(cpu_sys))
            pe_cpu = potential_energy(cpu_sys, find_neighbors(cpu_sys))
            
            fs_gpu = forces(sys, nothing)
            pe_gpu = potential_energy(sys, nothing)
            
            fs_gpu_cpu = Array(fs_gpu)
            for i in 1:n_atoms
                @test isapprox(fs_gpu_cpu[i], fs_cpu[i], rtol=1e-8, atol=1e-10)
            end
            @test isapprox(pe_gpu, pe_cpu, rtol=1e-8, atol=1e-10)
        end

        @testset "Triclinic Boundary with negative off-diagonal components" begin
            # Wrapped coordinates can be negative in these boxes, which the Morton ordering
            #   and the block bounds of the tile search have to handle
            T = Float64
            d = T(4.0)
            boundaries = (
                # Truncated octahedron
                TriclinicBoundary(
                    SVector(d, zero(T), zero(T)),
                    SVector(d / 3, 2 * sqrt(T(2)) * d / 3, zero(T)),
                    SVector(-d / 3, sqrt(T(2)) * d / 3, sqrt(T(6)) * d / 3),
                ),
                TriclinicBoundary(SVector(d, d, d), deg2rad.(SVector(T(100), T(80), T(120)))),
            )
            for boundary in boundaries
                n_atoms = 1_000
                coords = place_atoms(n_atoms, boundary; min_dist=T(0.1), rng=Xoshiro(1))
                @test minimum(c -> c[1], coords) < zero(T)
                atoms = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.1), ϵ=T(1.0))
                         for i in 1:n_atoms]
                r_cut = T(1.0)
                pairwise_inters = (LennardJones(cutoff=DistanceCutoff(r_cut)),)
                sys = System(
                    atoms=AT(atoms),
                    coords=AT(coords),
                    boundary=boundary,
                    pairwise_inters=pairwise_inters,
                    neighbor_finder=GPUNeighborFinder(
                        n_atoms=n_atoms,
                        dist_cutoff=r_cut,
                        array_type=AT,
                    ),
                    force_units=NoUnits,
                    energy_units=NoUnits,
                )
                cpu_sys = System(
                    atoms=atoms,
                    coords=coords,
                    boundary=boundary,
                    pairwise_inters=pairwise_inters,
                    neighbor_finder=DistanceNeighborFinder(
                        n_atoms=n_atoms,
                        dist_cutoff=r_cut,
                    ),
                    force_units=NoUnits,
                    energy_units=NoUnits,
                )

                fs_cpu = forces(cpu_sys, find_neighbors(cpu_sys))
                fs_gpu = Array(forces(sys, nothing))
                @test maximum(norm.(fs_gpu .- fs_cpu)) < 1e-8 * maximum(norm.(fs_cpu))
                @test isapprox(potential_energy(sys, nothing),
                               potential_energy(cpu_sys, find_neighbors(cpu_sys)); rtol=1e-8)
            end
        end

        @testset "Exclusions and Special Pairs" begin
            n_atoms = 10
            D = 3
            T = Float64
            boundary = CubicBoundary(T(10.0))
            coords = [SVector{D, T}(0.5 * i, 0.5 * i, 0.5 * i) for i in 1:n_atoms]
            atoms = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.3), ϵ=T(1.0)) for i in 1:n_atoms]
            r_cut = T(5.0)

            # Exclude 1-2 and 2-3, Special for 1-3
            excluded_pairs = [(1, 2), (2, 3)]
            special_pairs = [(1, 3)]

            sys = System(
                atoms=AT(atoms),
                coords=AT(coords),
                boundary=boundary,
                pairwise_inters=(LennardJones(cutoff=DistanceCutoff(r_cut)),),
                neighbor_finder=GPUNeighborFinder(
                    n_atoms=n_atoms,
                    dist_cutoff=r_cut,
                    excluded_pairs=excluded_pairs,
                    special_pairs=special_pairs,
                    array_type=AT,
                ),
                force_units=NoUnits,
                energy_units=NoUnits
            )

            cpu_sys = System(
                atoms=atoms,
                coords=coords,
                boundary=boundary,
                pairwise_inters=(LennardJones(cutoff=DistanceCutoff(r_cut)),),
                neighbor_finder=DistanceNeighborFinder(
                    n_atoms=n_atoms,
                    excluded_pairs=excluded_pairs,
                    special_pairs=special_pairs,
                    dist_cutoff=r_cut,
                ),
                force_units=NoUnits,
                energy_units=NoUnits
            )

            fs_cpu = forces(cpu_sys, find_neighbors(cpu_sys))
            pe_cpu = potential_energy(cpu_sys, find_neighbors(cpu_sys))
            
            fs_gpu = forces(sys, nothing)
            pe_gpu = potential_energy(sys, nothing)
            
            fs_gpu_cpu = Array(fs_gpu)
            for i in 1:n_atoms
                @test isapprox(fs_gpu_cpu[i], fs_cpu[i], rtol=1e-8, atol=1e-10)
            end
            @test isapprox(pe_gpu, pe_cpu, rtol=1e-8, atol=1e-10)
        end

        @testset "Tile tree search and sparse exceptions" begin
            n_atoms = 8000
            T = Float64
            # Truncated octahedra of the same volume, given as basis vectors (cx < 0) and
            #   as angles of 109.47 degrees (bx, cx and cy < 0)
            d = cbrt(T(4.5)^3 / (4 * sqrt(T(3)) / 9))
            boundaries = (
                CubicBoundary(T(4.5)),
                TriclinicBoundary(SVector(d, zero(T), zero(T)),
                                  SVector(d / 3, 2 * sqrt(T(2)) * d / 3, zero(T)),
                                  SVector(-d / 3, sqrt(T(2)) * d / 3, sqrt(T(6)) * d / 3)),
                TriclinicBoundary(SVector(d, d, d), SVector(acos(T(-1/3)), acos(T(-1/3)),
                                                            acos(T(-1/3)))),
                # A skewed cell with exact images, for which the tiled kernels use
                #   approximate images as the cutoff is short enough, see `tile_boundary`
                TriclinicBoundary(SVector(T(4.5), zero(T), zero(T)),
                                  SVector(T(4.05), T(4.5), zero(T)),
                                  SVector(T(-3.6), T(3.15), T(4.5)); approx_images=false),
            )
            r_cut = T(1.0)
            for boundary in boundaries
                Random.seed!(7)
                coords = place_atoms(n_atoms, boundary; min_dist=T(0.1))
                atoms = [Atom(index=i, mass=T(10.0), charge=T(0.0), σ=T(0.2), ϵ=T(0.2))
                         for i in 1:n_atoms]
                pairwise_inters = (LennardJones(cutoff=DistanceCutoff(r_cut)),)

                # Random exclusions and special pairs among close atoms, so that they matter
                sys_all = System(atoms=atoms, coords=coords, boundary=boundary,
                                 pairwise_inters=pairwise_inters,
                                 neighbor_finder=DistanceNeighborFinder(
                                     n_atoms=n_atoms, dist_cutoff=r_cut),
                                 force_units=NoUnits, energy_units=NoUnits)
                close_pairs = [(nb[1], nb[2]) for nb in find_neighbors(sys_all).list]
                shuffle!(close_pairs)
                excluded_pairs = close_pairs[1:2000]
                special_pairs = close_pairs[2001:3000]

                cpu_sys = System(atoms=atoms, coords=coords, boundary=boundary,
                                 pairwise_inters=pairwise_inters,
                                 neighbor_finder=DistanceNeighborFinder(
                                     n_atoms=n_atoms, dist_cutoff=r_cut,
                                     excluded_pairs=excluded_pairs, special_pairs=special_pairs),
                                 force_units=NoUnits, energy_units=NoUnits)
                gpu_sys = System(atoms=AT(atoms), coords=AT(coords), boundary=boundary,
                                 pairwise_inters=pairwise_inters,
                                 neighbor_finder=GPUNeighborFinder(
                                     n_atoms=n_atoms, dist_cutoff=r_cut,
                                     excluded_pairs=excluded_pairs, special_pairs=special_pairs,
                                     array_type=AT),
                                 force_units=NoUnits, energy_units=NoUnits)
                @test Molly.n_listed_pairs(gpu_sys.neighbor_finder.eligible) == 2000
                @test Molly.n_listed_pairs(gpu_sys.neighbor_finder.special) == 1000

                fs_cpu = forces(cpu_sys)
                pe_cpu = potential_energy(cpu_sys)

                # The tree search finds the same tiles as the search over all pairs of blocks
                buffers = Molly.init_buffers!(gpu_sys, 1)
                Molly.forces!(Molly.zero_forces(gpu_sys), gpu_sys, nothing, 0, buffers, Val(false))
                n_blocks = cld(n_atoms, 32)
                tile_list(buffers) = sort(collect(zip(
                    Array(buffers.interacting_tiles_i)[1:buffers.num_pairs],
                    Array(buffers.interacting_tiles_j)[1:buffers.num_pairs],
                )))
                function search_tiles!(search!)
                    Molly.reset_interacting_tile_state!(buffers)
                    search!(buffers, gpu_sys, n_blocks)
                    buffers.num_pairs = Int(only(Array(buffers.num_interacting_tiles)))
                    return tile_list(buffers)
                end
                tiles_all_pairs = search_tiles!(Molly.find_interacting_tiles_all_pairs!)
                @test search_tiles!(Molly.find_interacting_tiles_tree!) == tiles_all_pairs
                @test n_blocks < length(tiles_all_pairs) < n_blocks * (n_blocks + 1) ÷ 2

                # After the tree search the tiles, with their types, are sorted by 32x32
                #   groups of blocks, the order in which the all-pairs search finds them
                function found_tiles(tree_min_blocks)
                    withenv("MOLLY_TILE_TREE_MIN_BLOCKS" => tree_min_blocks) do
                        Molly.find_interacting_tiles!(buffers, gpu_sys, n_blocks)
                    end
                    return collect(zip(
                        Array(buffers.interacting_tiles_i)[1:buffers.num_pairs],
                        Array(buffers.interacting_tiles_j)[1:buffers.num_pairs],
                        Array(buffers.interacting_tiles_type)[1:buffers.num_pairs],
                    ))
                end
                found_all_pairs = found_tiles("1000000")
                found_tree = found_tiles("1")
                @test sort(found_tree) == sort(found_all_pairs)
                @test issorted(found_tree; by=t -> ((t[2] - 1) ÷ 32, (t[1] - 1) ÷ 32, t[2], t[1]))
                @test any(t -> t[3] == 0x00, found_tree) && any(t -> t[3] == 0x01, found_tree)

                # Each search is timed with the buffers and the faster one is then used,
                #   which finds the same tiles
                times = Molly.tile_scratch(buffers).tile_search
                for _ in 1:(2 * Molly.TILE_SEARCH_N_TIMED + 2)
                    Molly.find_interacting_tiles!(buffers, gpu_sys, n_blocks)
                    @test tile_list(buffers) == tiles_all_pairs
                end
                @test times.n_timed == [Molly.TILE_SEARCH_N_TIMED, Molly.TILE_SEARCH_N_TIMED]
                @test all(isfinite, times.ms)
                @test Molly.choose_tile_search!(times, gpu_sys, n_blocks,
                            buffers.num_tile_candidates) == (times.ms[2] < times.ms[1], false)

                n_timed = fill(Molly.TILE_SEARCH_N_TIMED, 2)
                times_test = Molly.TileSearchTimes(n_blocks, 1000, copy(n_timed), [2.0, 1.0])
                @test Molly.choose_tile_search!(times_test, gpu_sys, n_blocks, 1000) == (true, false)
                times_test.ms .= [1.0, 2.0]
                @test Molly.choose_tile_search!(times_test, gpu_sys, n_blocks, 1400) == (false, false)
                # They are timed again when the number of tiles or of blocks changes
                @test Molly.choose_tile_search!(times_test, gpu_sys, n_blocks, 2000)[2]
                @test times_test.n_timed == [0, 0]
                times_test = Molly.TileSearchTimes(n_blocks, 1000, copy(n_timed), [2.0, 1.0])
                @test Molly.choose_tile_search!(times_test, gpu_sys, n_blocks + 1, 1000)[2]
                # The search over all pairs is not tried for too many blocks
                n_blocks_large = Molly.TILE_SEARCH_MAX_ALL_PAIRS_BLOCKS + 1
                times_test = Molly.TileSearchTimes(n_blocks_large, 0, [0, n_timed[2]], [Inf, 1.0])
                @test Molly.choose_tile_search!(times_test, gpu_sys, n_blocks_large, 0) == (true, false)
                # A search set with the environment variable is not timed
                withenv("MOLLY_TILE_TREE_MIN_BLOCKS" => "1") do
                    times_test = Molly.TileSearchTimes()
                    @test Molly.choose_tile_search!(times_test, gpu_sys, n_blocks, 0) == (true, false)
                    @test times_test.n_blocks == 0
                end

                # The tree search is used from a number of blocks that grows with the tiles
                #   per block of the previous search, or 0 tiles before the first search
                @test Molly.use_tile_tree(gpu_sys, 20_000, 0)
                @test !Molly.use_tile_tree(gpu_sys, 2_000, 0)
                @test Molly.use_tile_tree(gpu_sys, 6_000, 6_000 * 30)
                @test !Molly.use_tile_tree(gpu_sys, 6_000, 6_000 * 300)

                for tree_min_blocks in ("1", "1000000")
                    withenv("MOLLY_TILE_TREE_MIN_BLOCKS" => tree_min_blocks) do
                        fs_gpu = Array(forces(gpu_sys, nothing))
                        pe_gpu = potential_energy(gpu_sys, nothing)
                        @test maximum(norm.(fs_gpu .- fs_cpu)) < 1e-8 * maximum(norm.(fs_cpu))
                        @test isapprox(pe_gpu, pe_cpu; rtol=1e-10)
                    end
                end

                if boundary isa TriclinicBoundary
                    B = Molly.box_matrix(boundary)
                    rng = Xoshiro(8)

                    # The tiled kernels are given approximate images, unless the cutoff
                    #   is at least half the shortest diagonal element of the box
                    b_tile = Molly.tile_boundary(boundary, r_cut)
                    @test b_tile isa TriclinicBoundary{<:Any, <:Any, <:Any, true}
                    @test b_tile.basis_vectors == boundary.basis_vectors
                    @test b_tile.reciprocal_size == boundary.reciprocal_size
                    half_width = minimum(Molly.box_sides(boundary)) / 2
                    @test Molly.tile_boundary(boundary, half_width) === boundary
                    @test Molly.tile_boundary(boundary, prevfloat(half_width)) isa
                                    TriclinicBoundary{<:Any, <:Any, <:Any, true}
                    # Coordinates moved by lattice vectors give the same forces, since the
                    #   Morton order and the block bounds wrap them into the box
                    coords_shifted = [c + B * SVector{3, T}(rand(rng, -2:2), rand(rng, -2:2),
                                                           rand(rng, -2:2)) for c in coords]
                    gpu_sys_shifted = System(gpu_sys; coords=AT(coords_shifted))
                    fs_gpu = Array(forces(gpu_sys_shifted, nothing))
                    @test maximum(norm.(fs_gpu .- fs_cpu)) < 1e-8 * maximum(norm.(fs_cpu))

                    # The triclinic box test is exact, checked against the distance between
                    #   the boxes over all images up to three lattice vectors away
                    sides = Molly.box_sides(boundary)
                    n_wrong = 0
                    for _ in 1:2000
                        ext_1 = rand(rng, SVector{3, T}) .* sides .* T(0.4)
                        ext_2 = rand(rng, SVector{3, T}) .* sides .* T(0.4)
                        min_1 = rand(rng, SVector{3, T}) .* (sides .- ext_1)
                        min_2 = rand(rng, SVector{3, T}) .* (sides .- ext_2)
                        r_cut_test = rand(rng, T) * minimum(sides) / 2
                        dist2 = minimum(Iterators.product(-3:3, -3:3, -3:3)) do n
                            shift = B * SVector{3, T}(n)
                            gaps = max.(min_2 .+ shift .- (min_1 .+ ext_1),
                                        min_1 .- (min_2 .+ ext_2 .+ shift), zero(T))
                            sum(abs2, gaps)
                        end
                        within = Molly.boxes_within_cutoff(min_1, min_1 + ext_1, min_2,
                                                         min_2 + ext_2, boundary, r_cut_test^2)
                        n_wrong += (within != (dist2 <= r_cut_test^2))
                    end
                    @test n_wrong == 0

                    # The image of atom i closest to a reference point gives the minimum
                    #   image of every pair within the cutoff with the atoms within `d` of
                    #   that point, for `d` plus the cutoff less than half the shortest
                    #   side, and an image beyond the cutoff of the other pairs, see
                    #   `tile_single_image`. Checked over all images up to three lattice
                    #   vectors away, for atoms i that are several boxes from the point.
                    half_side = minimum(sides) / 2
                    n_wrong = 0
                    for _ in 1:2000
                        r_cut_test = rand(rng, T) * half_side
                        d = rand(rng, T) * (half_side - r_cut_test)
                        ref = B * (6 .* rand(rng, SVector{3, T}) .- 3)
                        c_j = ref + normalize(randn(rng, SVector{3, T})) * d
                        dr_min = normalize(randn(rng, SVector{3, T})) * (2 * rand(rng, T) * r_cut_test)
                        c_i = c_j - dr_min + B * SVector{3, T}(rand(rng, -2:2), rand(rng, -2:2),
                                                               rand(rng, -2:2))
                        dist2 = minimum(Iterators.product(-3:3, -3:3, -3:3)) do n
                            sum(abs2, dr_min + B * SVector{3, T}(n))
                        end
                        dr2 = sum(abs2, c_j - Molly.image_closest(c_i, ref, boundary))
                        n_wrong += !(dr2 > dist2 - T(1e-10) &&
                                     (dist2 > r_cut_test^2 || dr2 < dist2 + T(1e-10)))
                    end
                    @test n_wrong == 0
                end
            end
        end

        @testset "Non-Neighborlist GPU Path" begin
            n_atoms = 20
            D = 3
            T = Float64
            boundary = CubicBoundary(T(10.0))
            coords = [SVector{D, T}(0.5 * i, 0.5 * i, 0.5 * i) for i in 1:n_atoms]
            atoms = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.3), ϵ=T(1.0)) for i in 1:n_atoms]
            r_cut = T(5.0)

            # System on GPU with no neighbor finder
            sys = System(
                atoms=AT(atoms),
                coords=AT(coords),
                boundary=boundary,
                pairwise_inters=(LennardJones(use_neighbors=false, cutoff=DistanceCutoff(r_cut)),),
                neighbor_finder=nothing,
                force_units=NoUnits,
                energy_units=NoUnits
            )
            
            # System on CPU
            cpu_sys = System(
                atoms=atoms,
                coords=coords,
                boundary=boundary,
                pairwise_inters=(LennardJones(use_neighbors=false, cutoff=DistanceCutoff(r_cut)),),
                neighbor_finder=nothing,
                force_units=NoUnits,
                energy_units=NoUnits
            )
            
            fs_cpu = forces(cpu_sys)
            pe_cpu = potential_energy(cpu_sys)
            
            fs_gpu = forces(sys)
            pe_gpu = potential_energy(sys)
            
            fs_gpu_cpu = Array(fs_gpu)
            for i in 1:n_atoms
                @test isapprox(fs_gpu_cpu[i], fs_cpu[i], rtol=1e-8, atol=1e-10)
            end
            @test isapprox(pe_gpu, pe_cpu, rtol=1e-8, atol=1e-10)
        end

        @testset "GPU buffers refresh reordered data" begin
            n_atoms = 96
            D = 3
            T = Float64
            coords = [SVector{D, T}(0.12 * i, 0.08 * i, 0.05 * i) for i in 1:n_atoms]
            velocities = [SVector{D, T}(1e-3, -5e-4, 7.5e-4) for _ in 1:n_atoms]
            boundary = CubicBoundary(T(20.0), T(20.0), T(20.0))
            atoms = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.3), ϵ=T(1.0)) for i in 1:n_atoms]
            r_cut = T(5.0)

            sys = System(
                atoms=AT(atoms),
                coords=AT(coords),
                velocities=AT(velocities),
                boundary=boundary,
                pairwise_inters=(LennardJones(cutoff=DistanceCutoff(r_cut)),),
                neighbor_finder=GPUNeighborFinder(
                    n_atoms=n_atoms,
                    dist_cutoff=r_cut,
                    array_type=AT,
                ),
                force_units=NoUnits,
                energy_units=NoUnits,
            )

            neighbors = find_neighbors(sys)
            buffers = Molly.init_buffers!(sys, 256)
            fs_reused = Molly.zero_forces(sys)

            Molly.forces!(fs_reused, sys, neighbors, 0, buffers, Val(false); n_threads=1)
            sys.coords .+= sys.velocities .* T(0.5)
            Molly.forces!(fs_reused, sys, neighbors, 1, buffers, Val(false); n_threads=1)

            fs_fresh = forces(sys, neighbors, 1; n_threads=1)
            fs_reused_host = Array(fs_reused)
            fs_fresh_host = Array(fs_fresh)

            for i in 1:n_atoms
                @test isapprox(fs_reused_host[i], fs_fresh_host[i], rtol=1e-8, atol=1e-10)
            end
        end

        @testset "Sparse-pair updates refresh cached GPU tiles" begin
            n_atoms = 2
            D = 3
            T = Float64
            coords = [SVector{D, T}(0.0, 0.0, 0.0), SVector{D, T}(0.45, 0.0, 0.0)]
            boundary = CubicBoundary(T(5.0), T(5.0), T(5.0))
            atoms = [Atom(index=i, mass=T(1.0), charge=T(0.0), σ=T(0.3), ϵ=T(1.0)) for i in 1:n_atoms]
            r_cut = T(2.0)

            sys = System(
                atoms=AT(atoms),
                coords=AT(coords),
                boundary=boundary,
                pairwise_inters=(LennardJones(cutoff=DistanceCutoff(r_cut)),),
                neighbor_finder=GPUNeighborFinder(
                    n_atoms=n_atoms,
                    dist_cutoff=r_cut,
                    array_type=AT,
                ),
                force_units=NoUnits,
                energy_units=NoUnits,
            )

            buffers = Molly.init_buffers!(sys, 1, true)
            pe_before = potential_energy(sys, nothing, 0, buffers)

            Molly.append_excluded_pairs!(sys.neighbor_finder, ((1, 2),))

            pe_reused = potential_energy(sys, nothing, 0, buffers)
            pe_fresh = potential_energy(sys, nothing, 0, Molly.init_buffers!(sys, 1, true))

            @test pe_before != pe_reused
            @test isapprox(pe_reused, pe_fresh, rtol=1e-8, atol=1e-10)
        end

        @testset "AlchemicalPartition supports GPUNeighborFinder" begin
            n_atoms = 4
            atom_mass = 10.0u"g/mol"
            σ = 0.3u"nm"
            ϵ = 0.5u"kJ * mol^-1"
            temp = 298.0u"K"
            dt = 0.001u"ps"
            boundary = CubicBoundary(4.0u"nm")
            coords = [
                SVector(0.2, 0.2, 0.2),
                SVector(0.7, 0.2, 0.2),
                SVector(0.2, 0.8, 0.2),
                SVector(0.8, 0.8, 0.2),
            ] .* u"nm"
            atoms_ref = [Atom(index=i, mass=atom_mass, charge=0.0, σ=σ, ϵ=ϵ, λ=1.0) for i in 1:n_atoms]
            atoms_pert = copy(atoms_ref)
            atoms_pert[1] = Atom(index=1, mass=atom_mass, charge=0.0, σ=σ, ϵ=ϵ, λ=0.5)

            function gpu_state(atoms_state)
                sys = System(
                    atoms=AT(atoms_state),
                    coords=AT(coords),
                    boundary=boundary,
                    pairwise_inters=(LennardJones(cutoff=DistanceCutoff(1.2u"nm")),),
                    neighbor_finder=GPUNeighborFinder(
                        n_atoms=n_atoms,
                        dist_cutoff=1.2u"nm",
                        array_type=AT,
                    ),
                    force_units=u"kJ * mol^-1 * nm^-1",
                    energy_units=u"kJ * mol^-1",
                )
                return ThermoState(sys, VelocityVerlet(dt=dt); temperature=temp)
            end

            thermo_states = [gpu_state(atoms_ref), gpu_state(atoms_pert)]

            for reuse_neighbors in (true, false)
                partition = Molly.AlchemicalPartition(thermo_states; reuse_neighbors=reuse_neighbors)
                energies = Molly.evaluate_energy_all!(
                    partition,
                    thermo_states[1].system.coords,
                    boundary,
                )
                direct = [potential_energy(ts.system) for ts in thermo_states]

                @test length(energies) == length(thermo_states)
                if reuse_neighbors
                    @test partition.λ_sys.neighbor_finder isa DistanceNeighborFinder
                else
                    @test partition.λ_sys.neighbor_finder isa GPUNeighborFinder
                end
                @test isfinite(ustrip(energies[1])) && isfinite(ustrip(energies[2]))
                @test isapprox(energies[1], direct[1], rtol=1e-8, atol=1e-10u"kJ * mol^-1")
                @test isapprox(energies[2], direct[2], rtol=1e-8, atol=1e-10u"kJ * mol^-1")
            end
        end

        @testset "Langevin random numbers FT=$FT" for FT in (Float32, Float64)
            n_atoms = 50_000
            boundary = CubicBoundary(FT(50.0)u"nm")
            atom_mass = FT(10.0)u"g/mol"
            temp = FT(298.0)u"K"
            # Some atoms are virtual sites, which must have their velocities
            #   actively set to zero by random_velocities!.
            vs_inds = [2, 4, 7]
            virtual_sites = [
                OneParticleSite(2, 1, zero(FT)u"nm^-1"),
                TwoParticleAverageSite(4, 3, 5, FT(0.5), FT(0.5)),
                ThreeParticleAverageSite(7, 6, 8, 9, FT(0.2), FT(0.3), FT(0.5)),
            ]
            atoms = [Atom(mass=(i in vs_inds ? FT(0.0) : FT(10.0))u"g/mol")
                     for i in 1:n_atoms]
            coords = [SVector(FT(1.0)u"nm", FT(1.0)u"nm", FT(1.0)u"nm") for _ in 1:n_atoms]
            vel_unit = unit(random_velocity(atom_mass, temp)[1])
            velocities = [zero(SVector{3, FT}) * vel_unit for _ in 1:n_atoms]

            sys = System(
                atoms=copy(atoms),
                coords=copy(coords),
                boundary=boundary,
                velocities=copy(velocities),
                virtual_sites=copy(virtual_sites),
            )

            sys2 = System(
                atoms=AT(atoms),
                coords=AT(coords),
                boundary=boundary,
                velocities=AT(velocities),
                virtual_sites=AT(virtual_sites),
            )
            # Start the output buffers filled with non-zero velocities so we test
            #   that virtual site velocities are actively set to zero, not just
            #   left as they were.
            ones_vels = fill(SVector(FT(1), FT(1), FT(1)) * vel_unit, n_atoms)
            vels_gpu = AT(ones_vels)

            vels_cpu_inplace = copy(ones_vels)
            random_velocities!(vels_cpu_inplace, sys, temp; rng=Xoshiro(10))
            vels_cpu = random_velocities(sys, temp; rng=Xoshiro(10))
            random_velocities!(sys, temp; rng=Xoshiro(10))
            # These should match exactly
            @test vels_cpu_inplace == vels_cpu
            @test sys.velocities == vels_cpu

            random_velocities!(vels_gpu, sys2, temp; rng=Xoshiro(10))
            vels_gpu_cpu = Array(vels_gpu)

            # With the same rng source the velocities should match down to floating point error.
            vel_scale = sqrt(sys.k * temp / atom_mass)
            @test maximum(norm, vels_gpu_cpu .- vels_cpu) < 16 * eps(FT) * vel_scale

            # Virtual site velocities must be actively set to zero on both CPU and GPU.
            for i in vs_inds
                @test iszero(vels_cpu[i])
                @test iszero(vels_gpu_cpu[i])
            end
        end

        @testset "langevin_o_step! FT=$FT" for FT in (Float32, Float64)
            n_atoms = 50_000

            rng = Xoshiro(15)
            init_vels = [randn(rng, SVector{3, FT}) for _ in 1:n_atoms]

            vel_scales = fill(FT(0.8), n_atoms)
            noise_scales = fill(FT(0.3), n_atoms)

            philox_key = 0x1234567890abcdef
            philox_ctr1 = 0xfedcba0987654321

            vels_cpu = copy(init_vels)
            vels_gpu = AT(init_vels)

            Molly.langevin_o_step!(vels_cpu, vel_scales, noise_scales,
                                   philox_ctr1, philox_key, FT)
            Molly.langevin_o_step!(vels_gpu, AT(vel_scales), AT(noise_scales),
                                   philox_ctr1, philox_key, FT)
            vels_gpu_cpu = Array(vels_gpu)

            @test vels_cpu != init_vels
            @test maximum(norm, vels_gpu_cpu .- vels_cpu) < 16 * eps(FT)
        end

        @testset "Non-central virial T=$T" for T in (Float32, Float64)
            # 300 atoms gives partial tiles, and the exclusions give masked tiles
            # The box is slightly over three cutoffs wide since GPUCellListNeighborFinder
            #   pads the cutoff to guard against rounding
            n_atoms = 300
            boundary = CubicBoundary(T(3.0001))
            dist_cutoff = T(1.0)
            coords = place_atoms(n_atoms, boundary; min_dist=T(0.1), rng=Xoshiro(1))
            atoms = [Atom(index=i, mass=T(1.0)) for i in 1:n_atoms]
            excluded_pairs = [(i, i + 1) for i in 1:3:(n_atoms - 1)]
            inters = (NonCentralInter(dist_cutoff),)
            make_sys(AT, nf) = System(atoms=AT(atoms), coords=AT(coords), boundary=boundary,
                                      pairwise_inters=inters, neighbor_finder=nf,
                                      force_units=NoUnits, energy_units=NoUnits)
            nf_args = (n_atoms=n_atoms, dist_cutoff=dist_cutoff, excluded_pairs=excluded_pairs)
            sys_cpu = make_sys(Array, DistanceNeighborFinder(; nf_args...))

            # W_αβ = Σ dr_α f_β over the pairs, with f the force on the second atom
            W_ref = zeros(T, 3, 3)
            for (i, j, special) in Molly.neighbor_pairs(find_neighbors(sys_cpu))
                dr = vector(coords[i], coords[j], boundary)
                f = Molly.force(inters[1], dr, atoms[i], atoms[j], NoUnits, special, coords[i],
                                coords[j], boundary, nothing, nothing, 0)
                W_ref .+= dr * transpose(f)
            end
            @test norm(W_ref - transpose(W_ref)) > norm(W_ref) / 2

            rtol = (T == Float32 ? 1e-5 : 1e-12)
            @test isapprox(virial(sys_cpu; n_threads=1), W_ref; rtol=rtol)
            @test isapprox(virial(sys_cpu), W_ref; rtol=rtol)
            for nf in (DistanceNeighborFinder(; nf_args..., array_type=AT),
                       GPUCellListNeighborFinder(; nf_args..., array_type=AT),
                       GPUNeighborFinder(; nf_args..., array_type=AT))
                sys_gpu = make_sys(AT, nf)
                @test isapprox(Array(virial(sys_gpu)), W_ref; rtol=rtol)
            end
        end
    end
end
