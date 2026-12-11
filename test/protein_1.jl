# Loading the TYK2 test data from OpenMM from artifact
tyk2_dir = LazyArtifacts.ensure_artifact_installed("tyk2_data",
                normpath(@__DIR__, "..", "Artifacts.toml"))

@testset "Amber OpenMM protein comparison" begin
    ff = MolecularForceField(joinpath.(ff_dir, ["ff99SBildn.xml", "tip3p.xml"])...)
    show(devnull, ff)
    pme_mesh_dims = (46, 46, 51)
    sys = System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
        data="data_string",
    )
    sys_pme = System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        nonbonded_method=SetupPME(mesh_dims=pme_mesh_dims),
        center_coords=false,
    )
    sys_pme_exact = System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        nonbonded_method=SetupPME(approximate_erfc=false, mesh_dims=pme_mesh_dims),
        center_coords=false,
    )
    sys_hmr = System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
        hydrogen_mass=2,
    )
    sys_hbonds = System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
        constraints=:hbonds,
    )
    sys_hmr_hbonds = System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
        constraints=:hbonds,
        hydrogen_mass=2,
    )
    sys_hmr_rigid_water = System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
        constraints=:hbonds,
        rigid_water=true,
        hydrogen_mass=2,
    )
    sys_f32 = System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        float_type=Float32,
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
    )
    sys_f32h = System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        float_type=Float32,
        float_type_high=Float32,
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
    )
    @test_throws ArgumentError System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        float_type=Float64,
        float_type_high=Float32,
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
    )
    @test_throws ArgumentError System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        units=false,
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
    )
    show(devnull, sys)
    show(devnull, first(sys.atoms))
    zero(sys)
    zero(sys_pme)
    deepcopy(sys_pme)
    neighbors = find_neighbors(sys)

    for (sys_float, T, TH) in ((sys, Float64, Float64), (sys_f32, Float32, Float64),
                               (sys_f32h, Float32, Float32))
        @test typeof(ustrip(sys_float.coords[1][1])) == T
        @test typeof(ustrip(sys_float.velocities[1][1])) == T
        @test typeof(ustrip(masses(sys_float)[1])) == T
        @test typeof(ustrip(sys_float.total_mass)) == T
        @test typeof(ustrip(sys_float.k)) == T
        @test typeof(ustrip(forces(sys_float, neighbors)[1][1])) == T
        @test float_type(sys_float) == T
        @test float_type(sys_float.boundary) == T
        @test typeof(ustrip(potential_energy(sys_float))) == TH
        @test typeof(ustrip(total_energy(sys_float))) == TH
        @test typeof(ustrip(Molly.kinetic_energy_tensor(sys_float)[1][1])) == TH
        @test typeof(ustrip(kinetic_energy(sys_float))) == TH
        @test typeof(ustrip(temperature(sys_float))) == TH
        @test typeof(ustrip(pressure(sys_float)[1][1])) == TH
        @test typeof(ustrip(scalar_pressure(sys_float))) == TH
        @test typeof(ustrip(virial(sys_float)[1][1])) == TH
        @test typeof(ustrip(scalar_virial(sys_float))) == TH
        @test Molly.length_type(sys_float) == typeof(T(1.0)u"nm")
        @test Molly.length_type(sys_float.boundary) == typeof(T(1.0)u"nm")
    end

    cs = charges(sys)
    @test charge(sys, 2) == cs[2] == 0.1642
    @test cs isa Vector{Float64}
    @test sum(cs) ≈ 0.0 atol=1e-12
    @test dipole_moment(sys) ≈ SVector(76.9000632, 42.63952727, 58.53451893)u"nm"
    @test Molly.interaction_type(sys.specific_inter_lists[1]) <: HarmonicBond
    @test Molly.interaction_type(sys.specific_inter_lists[2]) <: HarmonicAngle
    @test Molly.interaction_type(sys.specific_inter_lists[3]) <: PeriodicTorsion
    @test Molly.interaction_type(sys.specific_inter_lists[4]) <: PeriodicTorsion
    @test sys.data == "data_string"

    @test length(sys) == length(sys.atoms) == length(sys.coords) == length(sys.velocities) == 15954
    @test count(i -> Molly.is_any_atom(  sys.atoms[i], sys.atoms_data[i]), eachindex(sys)) == 15954
    @test count(i -> Molly.is_heavy_atom(sys.atoms[i], sys.atoms_data[i]), eachindex(sys)) == 5502
    @test length(sys.topology.atom_molecule_inds) == 15954
    @test sys.topology.atom_molecule_inds[10] == 1
    @test length(sys.topology.molecule_atom_counts) == 4929
    @test sys.topology.molecule_atom_counts[1] == 1170
    @test size(sys.neighbor_finder.eligible) == (15954, 15954)
    @test size(sys.neighbor_finder.special) == (15954, 15954)
    @test sum(sys.neighbor_finder.eligible) == 254477970
    @test sum(sys.neighbor_finder.special) == 6208

    bench_result = @benchmark potential_energy($sys, $neighbors; n_threads=1) samples=5 evals=1
    @test bench_result.allocs <= 8
    @test bench_result.memory <= 208
    forces_t = Molly.zero_forces(sys)
    buffers = Molly.init_buffers!(sys, 1)
    bench_result = @benchmark Molly.forces!($forces_t, $sys, $neighbors, 0, $buffers, Val(false);
                                            n_threads=1) samples=5 evals=1
    @test bench_result.allocs <= 4
    @test bench_result.memory <= 144

    scalar_vir = scalar_virial(sys_pme)
    scalar_P = scalar_pressure(sys_pme)
    @test scalar_vir ≈ tr(virial(sys_pme))
    @test scalar_P ≈ tr(pressure(sys_pme)) / 3
    @test scalar_vir ≈ scalar_virial(sys_pme; n_threads=1)
    @test scalar_P ≈ scalar_pressure(sys_pme; n_threads=1)

    # Test that Lennard-Jones 1-4 specific interactions work as expected
    sys_lj14 = System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
        force_separate_lj14=true,
    )
    @test potential_energy(sys) ≈ potential_energy(sys_lj14)
    @test maximum(norm.(forces(sys) .- forces(sys_lj14))) < 1e-10u"kJ * nm^-1 * mol^-1"

    mass_inds = [1, 2, 3, 4, 5, 6, 7, 15952, 15953, 15954]
    expected_hmr_masses = [11.034, 2.0, 2.0, 2.0, 10.026, 2.0, 2.0,
                           14.015324, 2.0, 2.0]u"g/mol"
    # The hydrogens of rigid water keep their mass
    expected_hmr_rigid_water_masses = [11.034, 2.0, 2.0, 2.0, 10.026, 2.0, 2.0,
                                       15.99943, 1.007947, 1.007947]u"g/mol"
    @test masses(sys)[mass_inds] ≈ [14.01, 1.008, 1.008, 1.008, 12.01, 1.008, 1.008,
                                    15.99943, 1.007947, 1.007947]u"g/mol"
    @test masses(sys_hmr)[mass_inds] ≈ expected_hmr_masses
    @test masses(sys_hmr_hbonds)[mass_inds] ≈ expected_hmr_masses
    @test masses(sys_hmr_rigid_water)[mass_inds] ≈ expected_hmr_rigid_water_masses
    water_inds = findall(ad -> ad.res_name in Molly.water_residue_names, sys.atoms_data)
    non_water_inds = setdiff(eachindex(sys.atoms_data), water_inds)
    @test length(water_inds) > 0
    @test masses(sys_hmr_rigid_water)[water_inds] == masses(sys)[water_inds]
    @test masses(sys_hmr_rigid_water)[non_water_inds] == masses(sys_hmr_hbonds)[non_water_inds]
    @test sum(masses(sys)) ≈ sum(masses(sys_hmr))
    @test sum(masses(sys)) ≈ sum(masses(sys_hmr_hbonds))
    @test sum(masses(sys)) ≈ sum(masses(sys_hmr_rigid_water))
    @test potential_energy(sys) ≈ potential_energy(sys_hmr)
    @test maximum(norm.(forces(sys) .- forces(sys_hmr))) < 1e-10u"kJ * nm^-1 * mol^-1"
    @test potential_energy(sys_hbonds) ≈ potential_energy(sys_hmr_hbonds)
    @test maximum(norm.(forces(sys_hbonds) .- forces(sys_hmr_hbonds))) < 1e-10u"kJ * nm^-1 * mol^-1"
    @test first(sys_hmr_hbonds.constraints).lincs_data.invmass[mass_inds] ≈
        inv.(ustrip.(u"g/mol", masses(sys_hmr_hbonds)[mass_inds]))
    @test_throws ErrorException System(joinpath(data_dir, "6mrr_equil.pdb"), ff; hydrogen_mass=6)
    @test_throws ArgumentError System(joinpath(data_dir, "6mrr_equil.pdb"), ff; hydrogen_mass=true)

    inters = (
        "bond_only", "angle_only", "proptor_only", "improptor_only", "lj_only", "coul_only",
        "all_cut", "all_pme", "all_pme_exact",
    )
    for inter in inters
        if inter == "all_cut"
            pin = sys.pairwise_inters
        elseif inter == "all_pme"
            pin = sys_pme.pairwise_inters
        elseif inter == "all_pme_exact"
            pin = sys_pme_exact.pairwise_inters
        elseif inter == "lj_only"
            pin = sys.pairwise_inters[1:1]
        elseif inter == "coul_only"
            pin = sys.pairwise_inters[2:2]
        else
            pin = ()
        end

        if inter == "all_pme"
            sils = sys_pme.specific_inter_lists
        elseif inter == "all_pme_exact"
            sils = sys_pme_exact.specific_inter_lists
        elseif inter == "all_cut"
            sils = sys.specific_inter_lists
        elseif inter == "bond_only"
            sils = sys.specific_inter_lists[1:1]
        elseif inter == "angle_only"
            sils = sys.specific_inter_lists[2:2]
        elseif inter == "proptor_only"
            sils = sys.specific_inter_lists[3:3]
        elseif inter == "improptor_only"
            sils = sys.specific_inter_lists[4:4]
        else
            sils = ()
        end

        if inter == "all_pme"
            gis = sys_pme.general_inters
        elseif inter == "all_pme_exact"
            gis = sys_pme_exact.general_inters
        elseif inter == "lj_only" || inter == "all_cut"
            gis = sys.general_inters
        else
            gis = ()
        end

        sys_part = System(
            atoms=sys.atoms,
            coords=sys.coords,
            boundary=sys.boundary,
            pairwise_inters=pin,
            specific_inter_lists=sils,
            general_inters=gis,
            neighbor_finder=sys.neighbor_finder,
        )

        forces_molly = forces(sys_part, neighbors; n_threads=1)
        openmm_forces_fp = joinpath(openmm_dir, "amber", "forces_$inter.txt")
        forces_openmm = SVector{3}.(eachrow(readdlm(openmm_forces_fp)))u"kJ * mol^-1 * nm^-1"
        # All forces must match at some threshold
        ftol = (inter == "all_pme" ? 1e-3 : 1e-7)u"kJ * mol^-1 * nm^-1"
        @test maximum(norm.(forces_molly .- forces_openmm)) < ftol

        E_molly = potential_energy(sys_part, neighbors)
        openmm_E_fp = joinpath(openmm_dir, "amber", "energy_$inter.txt")
        E_openmm = readdlm(openmm_E_fp)[1] * u"kJ * mol^-1"
        # Energy must match at some threshold
        etol = (inter == "all_pme" ? 0.2 : 1e-5)u"kJ * mol^-1"
        @test abs(E_molly - E_openmm) < etol
    end

    # Run a short simulation with all interactions
    n_steps = 100
    simulator = VelocityVerlet(dt=0.0005u"ps")
    start_vels_fp = joinpath(openmm_dir, "velocities_300K.txt")
    velocities_start = SVector{3}.(eachrow(readdlm(start_vels_fp)))u"nm * ps^-1"
    sys_pme_exact.velocities = copy(velocities_start)
    @test kinetic_energy(sys_pme_exact) ≈ 65521.87288132431u"kJ * mol^-1"
    @test total_energy(sys_pme_exact) ≈ 96522.24858589929u"kJ * mol^-1"
    @test temperature(sys_pme_exact) ≈ 329.3202932884933u"K"

    simulate!(sys_pme_exact, simulator, n_steps; n_threads=Threads.nthreads())

    openmm_coords_fp = joinpath(openmm_dir, "amber", "coordinates_$(n_steps)steps.txt")
    openmm_vels_fp   = joinpath(openmm_dir, "amber", "velocities_$(n_steps)steps.txt" )
    coords_openmm = SVector{3}.(eachrow(readdlm(openmm_coords_fp)))u"nm"
    vels_openmm   = SVector{3}.(eachrow(readdlm(openmm_vels_fp)))u"nm * ps^-1"

    coords_diff = sys_pme_exact.coords .- wrap_coords.(coords_openmm, (sys_pme_exact.boundary,))
    vels_diff = sys_pme_exact.velocities .- vels_openmm
    # Coordinates and velocities at end must match at some threshold
    @test maximum(norm.(coords_diff)) < 1e-10u"nm"
    @test maximum(norm.(vels_diff  )) < 1e-7u"nm * ps^-1"

    sys_ljcut = System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
        lj_cutoff=PolynomialCutoff(0.8u"nm", 1.0u"nm"),
        dispersion_correction=false,
        strictness=:nowarn,
    )
    @test potential_energy(sys_ljcut) ≈ 42906.57411130544u"kJ * mol^-1"

    # The dispersion correction includes the part removed by the switching function
    sys_ljcut_dc = System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff;
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
        lj_cutoff=PolynomialCutoff(0.8u"nm", 1.0u"nm"),
        dispersion_correction=true,
        strictness=:nowarn,
    )
    @test only(gi for gi in sys_ljcut_dc.general_inters if gi isa LJDispersionCorrection).cutoff ==
            PolynomialCutoff(0.8u"nm", 1.0u"nm")
    @test isapprox(potential_energy(sys_ljcut_dc), 41781.805721469114u"kJ * mol^-1";
                   atol=1e-5u"kJ * mol^-1")

    # Test with no units
    ff_nounits = MolecularForceField(
        joinpath.(ff_dir, ["ff99SBildn.xml", "tip3p.xml"])...;
        units=false,
    )
    sys_nounits = System(
        joinpath(data_dir, "6mrr_equil.pdb"),
        ff_nounits;
        velocities=copy(ustrip_vec.(velocities_start)),
        units=false,
        nonbonded_method=SetupPME(approximate_erfc=false, mesh_dims=pme_mesh_dims),
        center_coords=false,
    )
    zero(sys_nounits)
    simulator_nounits = VelocityVerlet(dt=0.0005)
    @test kinetic_energy(sys_nounits)u"kJ * mol^-1" ≈ 65521.87288132431u"kJ * mol^-1"
    @test temperature(sys_nounits)u"K" ≈ 329.3202932884933u"K"
    @test scalar_virial(sys_nounits) ≈ tr(virial(sys_nounits))
    @test scalar_pressure(sys_nounits) ≈ tr(pressure(sys_nounits)) / 3

    E_openmm_pme = readdlm(joinpath(openmm_dir, "amber", "energy_all_pme_exact.txt"))[1] * u"kJ * mol^-1"
    neighbors_nounits = find_neighbors(sys_nounits)
    @test isapprox(potential_energy(sys_nounits, neighbors_nounits) * u"kJ * mol^-1",
                    E_openmm_pme; atol=1e-5u"kJ * mol^-1")

    simulate!(sys_nounits, simulator_nounits, n_steps; n_threads=Threads.nthreads())

    coords_diff = sys_nounits.coords * u"nm" .- wrap_coords.(coords_openmm, (sys.boundary,))
    vels_diff = sys_nounits.velocities * u"nm * ps^-1" .- vels_openmm
    @test maximum(norm.(coords_diff)) < 1e-10u"nm"
    @test maximum(norm.(vels_diff  )) < 1e-7u"nm * ps^-1"

    params_dic = Molly.extract_parameters(sys_nounits, ff_nounits)
    sys_grad = inject_gradients(sys_nounits, params_dic)
    @test sys_grad.atoms == sys_nounits.atoms
    @test sys_grad.pairwise_inters == sys_nounits.pairwise_inters
    @test sys_grad.specific_inter_lists == sys_nounits.specific_inter_lists

    # Test the same simulation on the GPU
    for AT in array_list[2:end]
        sys = System(
            joinpath(data_dir, "6mrr_equil.pdb"),
            ff;
            velocities=to_device(copy(velocities_start), AT),
            array_type=AT,
            float_type=Float64,
            nonbonded_method=SetupCoulombReactionField(),
            center_coords=false,
        )
        sys_f32 = System(
            joinpath(data_dir, "6mrr_equil.pdb"),
            ff;
            array_type=AT,
            float_type=Float32,
            nonbonded_method=SetupCoulombReactionField(),
            center_coords=false,
        )
        sys_f32h = System(
            joinpath(data_dir, "6mrr_equil.pdb"),
            ff;
            array_type=AT,
            float_type=Float32,
            float_type_high=Float32,
            nonbonded_method=SetupCoulombReactionField(),
            center_coords=false,
        )
        show(devnull, sys.neighbor_finder)
        zero(sys)
        deepcopy(sys)
        @test kinetic_energy(sys) ≈ 65521.87288132431u"kJ * mol^-1"
        @test temperature(sys) ≈ 329.3202932884933u"K"

        GPUArrays.allowscalar() do
            for (sys_float, T, TH) in ((sys, Float64, Float64), (sys_f32, Float32, Float64),
                                       (sys_f32h, Float32, Float32))
                @test typeof(ustrip(sys_float.coords[1][1])) == T
                @test typeof(ustrip(sys_float.velocities[1][1])) == T
                @test typeof(ustrip(masses(sys_float)[1])) == T
                @test typeof(ustrip(sys_float.total_mass)) == T
                @test typeof(ustrip(sys_float.k)) == T
                @test typeof(ustrip(forces(sys_float)[1][1])) == T
                @test float_type(sys_float) == T
                @test float_type(sys_float.boundary) == T
                @test typeof(ustrip(potential_energy(sys_float))) == TH
                @test typeof(ustrip(total_energy(sys_float))) == TH
                @test typeof(ustrip(Molly.kinetic_energy_tensor(sys_float)[1][1])) == TH
                @test typeof(ustrip(kinetic_energy(sys_float))) == TH
                @test typeof(ustrip(temperature(sys_float))) == TH
                @test typeof(ustrip(pressure(sys_float)[1][1])) == TH
                @test typeof(ustrip(scalar_pressure(sys_float))) == TH
                @test typeof(ustrip(virial(sys_float)[1][1])) == TH
                @test typeof(ustrip(scalar_virial(sys_float))) == TH
                @test Molly.length_type(sys_float) == typeof(T(1.0)u"nm")
                @test Molly.length_type(sys_float.boundary) == typeof(T(1.0)u"nm")
            end
        end

        neighbors = find_neighbors(sys)
        openmm_forces_fp = joinpath(openmm_dir, "amber", "forces_all_cut.txt")
        forces_openmm = SVector{3}.(eachrow(readdlm(openmm_forces_fp)))u"kJ * mol^-1 * nm^-1"
        @test maximum(norm.(from_device(forces(sys, neighbors)) .- forces_openmm)) < 1e-7u"kJ * mol^-1 * nm^-1"
        E_openmm = readdlm(joinpath(openmm_dir, "amber", "energy_all_cut.txt"))[1] * u"kJ * mol^-1"
        @test isapprox(potential_energy(sys, neighbors), E_openmm; atol=1e-5u"kJ * mol^-1")

        sys_pme = System(
            joinpath(data_dir, "6mrr_equil.pdb"),
            ff;
            velocities=to_device(copy(velocities_start), AT),
            array_type=AT,
            float_type=Float64,
            nonbonded_method=SetupPME(mesh_dims=pme_mesh_dims),
            center_coords=false,
        )
        zero(sys_pme)

        neighbors = find_neighbors(sys_pme)
        openmm_forces_fp = joinpath(openmm_dir, "amber", "forces_all_pme.txt")
        forces_openmm_pme = SVector{3}.(eachrow(readdlm(openmm_forces_fp)))u"kJ * mol^-1 * nm^-1"
        @test maximum(norm.(from_device(forces(sys_pme, neighbors)) .- forces_openmm_pme)) < 1e-3u"kJ * mol^-1 * nm^-1"
        E_openmm_pme = readdlm(joinpath(openmm_dir, "amber", "energy_all_pme.txt"))[1] * u"kJ * mol^-1"
        @test isapprox(potential_energy(sys_pme, neighbors), E_openmm_pme; atol=0.2u"kJ * mol^-1")
        sys_pme.velocities .= (zero(SVector{3, Float64}) * u"nm * ps^-1",)
        @test scalar_virial(sys_pme) ≈ scalar_vir
        @test scalar_pressure(sys_pme) ≈ scalar_P

        sys_pme_exact = System(
            joinpath(data_dir, "6mrr_equil.pdb"),
            ff;
            velocities=to_device(copy(velocities_start), AT),
            array_type=AT,
            float_type=Float64,
            nonbonded_method=SetupPME(approximate_erfc=false, mesh_dims=pme_mesh_dims),
            center_coords=false,
        )

        neighbors = find_neighbors(sys_pme_exact)
        openmm_forces_fp = joinpath(openmm_dir, "amber", "forces_all_pme_exact.txt")
        forces_openmm_pme = SVector{3}.(eachrow(readdlm(openmm_forces_fp)))u"kJ * mol^-1 * nm^-1"
        @test maximum(norm.(from_device(forces(sys_pme_exact, neighbors)) .- forces_openmm_pme)) < 1e-7u"kJ * mol^-1 * nm^-1"
        E_openmm_pme = readdlm(joinpath(openmm_dir, "amber", "energy_all_pme_exact.txt"))[1] * u"kJ * mol^-1"
        @test isapprox(potential_energy(sys_pme_exact, neighbors),
                       E_openmm_pme; atol=1e-5u"kJ * mol^-1")

        simulate!(sys_pme_exact, simulator, n_steps)

        coords_diff = from_device(sys_pme_exact.coords) .-
                                    wrap_coords.(coords_openmm, (sys_pme_exact.boundary,))
        vels_diff = from_device(sys_pme_exact.velocities) .- vels_openmm
        @test maximum(norm.(coords_diff)) < 1e-10u"nm"
        @test maximum(norm.(vels_diff  )) < 1e-7u"nm * ps^-1"

        # Test Andersen thermostat on GPU
        simulator_and = Verlet(
            dt=0.0005u"ps",
            coupling=AndersenThermostat(321.0u"K", 10.0u"ps"),
        )
        simulate!(sys_pme_exact, simulator_and, n_steps)
        @test temperature(sys_pme_exact) > 400.0u"K"

        sys_nounits = System(
            joinpath(data_dir, "6mrr_equil.pdb"),
            ff_nounits;
            velocities=to_device(copy(ustrip_vec.(velocities_start)), AT),
            units=false,
            array_type=AT,
            float_type=Float64,
            nonbonded_method=SetupPME(approximate_erfc=false, mesh_dims=pme_mesh_dims),
            center_coords=false,
        )
        zero(sys_nounits)
        @test kinetic_energy(sys_nounits)u"kJ * mol^-1" ≈ 65521.87288132431u"kJ * mol^-1"
        @test temperature(sys_nounits)u"K" ≈ 329.3202932884933u"K"

        neighbors_nounits = find_neighbors(sys_nounits)
        forces_molly = from_device(forces(sys_nounits, neighbors)u"kJ * mol^-1 * nm^-1")
        @test maximum(norm.(forces_molly .- forces_openmm_pme)) < 1e-7u"kJ * mol^-1 * nm^-1"
        @test isapprox(potential_energy(sys_nounits, neighbors_nounits) * u"kJ * mol^-1",
                       E_openmm_pme; atol=1e-5u"kJ * mol^-1")

        simulate!(sys_nounits, simulator_nounits, n_steps)

        coords_diff = from_device(sys_nounits.coords * u"nm") .-
                                    wrap_coords.(coords_openmm, (sys.boundary,))
        vels_diff = from_device(sys_nounits.velocities * u"nm * ps^-1") .- vels_openmm
        @test maximum(norm.(coords_diff)) < 1e-10u"nm"
        @test maximum(norm.(vels_diff  )) < 1e-7u"nm * ps^-1"

        simulator_and_nounits = Verlet(
            dt=0.0005,
            coupling=AndersenThermostat(321.0, 10.0),
        )
        simulate!(sys_nounits, simulator_and_nounits, n_steps)
        @test temperature(sys_nounits) > 400.0

        params_dic_gpu = Molly.extract_parameters(sys_nounits, ff_nounits)
        @test params_dic == params_dic_gpu
        sys_grad = inject_gradients(sys_nounits, params_dic_gpu)
        @test sys_grad.atoms == sys_nounits.atoms
        @test sys_grad.pairwise_inters == sys_nounits.pairwise_inters
        @test sys_grad.specific_inter_lists == sys_nounits.specific_inter_lists
    end
end

@testset "Charges from atom types and residue templates" begin
    # ff99SBildn.xml takes the charges from the residue templates and tip3p.xml gives them in
    #   its NonbondedForce entry, amber14/tip3p.xml has the same water parameters with the
    #   charges in the residue templates
    build(ff_files) = System(joinpath(data_dir, "6mrr_equil.pdb"),
                             MolecularForceField(joinpath.(ff_dir, ff_files)...))
    sys = build(["ff99SBildn.xml", "tip3p.xml"])
    water_inds = findall(ad -> ad.res_name == "HOH", sys.atoms_data)
    @test length(water_inds) == 14784
    @test sort(unique(charge.(sys.atoms[water_inds]))) == [-0.834, 0.417]
    @test isapprox(sum(charge.(sys.atoms)), 0.0; atol=1e-10)
    for ff_files in (["tip3p.xml", "ff99SBildn.xml"], ["ff99SBildn.xml", "amber14/tip3p.xml"])
        sys_other = build(ff_files)
        @test charge.(sys_other.atoms) == charge.(sys.atoms)
        @test [ad.charge_type for ad in sys_other.atoms_data] ==
                                                    [ad.charge_type for ad in sys.atoms_data]
    end

    # The charges of one NonbondedForce entry come from either its atoms or the residue templates
    ff_dir_tmp = mktempdir()
    tip3p_xml = read(joinpath(ff_dir, "tip3p.xml"), String)
    fp_both = joinpath(ff_dir_tmp, "tip3p_both.xml")
    write(fp_both, replace(tip3p_xml, r"(<NonbondedForce[^>]*>)" =>
                                      s"\1\n  <UseAttributeFromResidue name=\"charge\"/>"))
    @test_throws Molly.ForceFieldXMLError MolecularForceField(fp_both)

    # An atom with a charge from neither its atom type nor its residue template
    h_charge = "type=\"tip3p-H\" charge=\"0.417\" "
    @test occursin(h_charge, tip3p_xml)
    fp_no_h = joinpath(ff_dir_tmp, "tip3p_no_h.xml")
    write(fp_no_h, replace(tip3p_xml, h_charge => "type=\"tip3p-H\" "))
    ff_no_h = MolecularForceField(joinpath(ff_dir, "ff99SBildn.xml"), fp_no_h)
    @test_throws ErrorException System(joinpath(data_dir, "water_3mol_cubic.pdb"), ff_no_h)
end

@testset "Implicit solvent" begin
    ff = MolecularForceField(joinpath.(ff_dir, ["ff99SBildn.xml"])...)
    ff_nounits = MolecularForceField(joinpath(ff_dir, "ff99SBildn.xml"); units=false)

    for AT in array_list
        for solvent_model in (:obc2, :gbn2)
            if solvent_model == :obc2
                implicit_solvent = SetupImplicitSolventOBC(use_OBC2=true, kappa=1.0u"nm^-1")
            else
                implicit_solvent = SetupImplicitSolventGBN2(kappa=1.0u"nm^-1")
            end

            mk_sys(nt) = System(
                joinpath(data_dir, "6mrr_nowater.pdb"),
                ff;
                boundary=CubicBoundary(100.0u"nm"),
                array_type=AT,
                float_type=Float64,
                dist_cutoff=5.0u"nm",
                nonbonded_method=DistanceCutoff(5.0u"nm"),
                dispersion_correction=false,
                implicit_solvent=implicit_solvent,
                strictness=:nowarn,
                n_threads=nt,
            )

            sys_1 = mk_sys(1)
            neighbors = find_neighbors(sys_1)
            openmm_force_fp = joinpath(openmm_dir, "amber", "forces_$solvent_model.txt")
            forces_openmm = SVector{3}.(eachrow(readdlm(openmm_force_fp)))u"kJ * mol^-1 * nm^-1"
            openmm_E_fp = joinpath(openmm_dir, "amber", "energy_$solvent_model.txt")
            E_openmm = readdlm(openmm_E_fp)[1] * u"kJ * mol^-1"

            forces_molly = forces(sys_1; n_threads=1)
            E_molly = potential_energy(sys_1; n_threads=1)

            # The number of threads has to match the number the buffers were set up for
            if Threads.nthreads() > 1 && AT == Array
                nt = Threads.nthreads()
                @test_throws ArgumentError forces(sys_1; n_threads=nt)
                @test_throws ArgumentError potential_energy(sys_1; n_threads=nt)
            end

            for n_threads in n_threads_list
                sys = (n_threads == 1 ? sys_1 : mk_sys(n_threads))
                forces_nt = forces(sys; n_threads=n_threads)
                @test maximum(norm.(forces_nt .- forces_molly)) < 1e-10u"kJ * mol^-1 * nm^-1"
                @test maximum(norm.(from_device(forces_nt) .- forces_openmm)) < 1e-3u"kJ * mol^-1 * nm^-1"
                forces_vir = forces_virial(sys; n_threads=n_threads, strictness=:nowarn)
                @test_throws ErrorException forces_virial(sys; n_threads=n_threads, strictness=:error)
                @test maximum(norm.(forces_nt .- forces_vir[1])) < 1e-10u"kJ * mol^-1 * nm^-1"
                @test maximum(norm.(forces_nt .- forces(sys, neighbors; n_threads=n_threads))) <
                            1e-10u"kJ * mol^-1 * nm^-1"

                E_nt = potential_energy(sys; n_threads=n_threads)
                @test E_nt ≈ E_molly
                @test E_nt ≈ potential_energy(sys, neighbors; n_threads=n_threads)
                @test abs(E_nt - E_openmm) < 1e-2u"kJ * mol^-1"
            end

            if AT == Array
                # Parameters survive extraction and injection, and equal dielectrics with no
                #   salt or surface tension remove the implicit solvent energy
                sys_nu = System(joinpath(data_dir, "6mrr_nowater.pdb"), ff_nounits; units=false,
                                boundary=CubicBoundary(100.0), dist_cutoff=5.0,
                                nonbonded_method=DistanceCutoff(5.0), dispersion_correction=false,
                                implicit_solvent=implicit_solvent, strictness=:nowarn, n_threads=1)
                params = extract_parameters(sys_nu)
                @test potential_energy(inject_gradients(sys_nu, params); n_threads=1) ≈
                        ustrip(E_molly)
                prefix = (solvent_model == :obc2 ? "inter_OBC_" : "inter_GB_")
                params[prefix * "solvent_dielectric"] = params[prefix * "solute_dielectric"]
                params[prefix * "kappa"] = params[prefix * "sa_factor"] = 0.0
                @test potential_energy(inject_gradients(sys_nu, params); n_threads=1) ≈
                        potential_energy(System(sys_nu; general_inters=()); n_threads=1)

                # Implicit solvent uses the Coulomb constant of the non-bonded method unless
                #   it sets its own, and without the surface area term its energy is
                #   proportional to the constant
                c0 = Molly.coulomb_const
                is_c = (solvent_model == :obc2 ?
                    c -> SetupImplicitSolventOBC(use_OBC2=true, kappa=1.0u"nm^-1",
                                                 use_ACE=false, coulomb_const=c) :
                    c -> SetupImplicitSolventGBN2(kappa=1.0u"nm^-1", use_ACE=false,
                                                  coulomb_const=c))
                function gb_energy(nonbonded_method, is)
                    sys_gb = System(joinpath(data_dir, "6mrr_nowater.pdb"), ff;
                                    boundary=CubicBoundary(100.0u"nm"), dist_cutoff=5.0u"nm",
                                    nonbonded_method=nonbonded_method,
                                    dispersion_correction=false, implicit_solvent=is,
                                    strictness=:nowarn, n_threads=1)
                    return potential_energy(sys_gb; pairwise_inters=(), specific_inter_lists=(),
                                            n_threads=1)
                end
                coul_2 = SetupCoulomb(cutoff=DistanceCutoff(5.0u"nm"), coulomb_const=(2 * c0))
                E_gb_1 = gb_energy(DistanceCutoff(5.0u"nm"), is_c(nothing))
                @test gb_energy(coul_2, is_c(nothing)) ≈ 2 * E_gb_1
                @test gb_energy(coul_2, is_c(c0)) ≈ E_gb_1

                bench_result = @benchmark AtomsCalculators.forces!($forces_molly, $sys_1,
                                    $(sys_1.general_inters[1]); n_threads=1) samples=5 evals=1
                if VERSION >= v"1.11-" # On CI this sometimes fails for Julia 1.10
                    @test bench_result.allocs == 0
                end
                bench_result = @benchmark AtomsCalculators.potential_energy($sys_1,
                                    $(sys_1.general_inters[1]); n_threads=1) samples=5 evals=1
                @test bench_result.allocs == 0
                if Threads.nthreads() > 1
                    # Threading only allocates the tasks
                    nt = Threads.nthreads()
                    sys_nt = mk_sys(nt)
                    bench_result = @benchmark AtomsCalculators.forces!($forces_molly, $sys_nt,
                                        $(sys_nt.general_inters[1]); n_threads=$nt) samples=5 evals=1
                    @test bench_result.allocs < 100 * nt
                    bench_result = @benchmark AtomsCalculators.potential_energy($sys_nt,
                                        $(sys_nt.general_inters[1]); n_threads=$nt) samples=5 evals=1
                    @test bench_result.allocs < 100 * nt
                end
            end

            if solvent_model == :gbn2
                # The minimizer runs on the default number of threads
                sys_min = mk_sys(Threads.nthreads())
                sim = SteepestDescentMinimizer(tol=400.0u"kJ * mol^-1 * nm^-1")
                coords_start = copy(sys_min.coords)
                simulate!(sys_min, sim)
                @test potential_energy(sys_min) < E_molly
                @test rmsd(coords_start, sys_min.coords) < 0.1u"nm"
            end
        end
    end
end

@testset "Implicit solvent salt and cutoff forces" begin
    # With salt screening the cutoff shift of the energy depends on the distance, so it
    #   contributes to the forces, which are compared to finite differences of the energy
    ff = MolecularForceField(joinpath(ff_dir, "ff99SBildn.xml"))
    for implicit_solvent in (
                SetupImplicitSolventOBC(use_OBC2=true, kappa=1.0u"nm^-1", dist_cutoff=1.0u"nm"),
                SetupImplicitSolventGBN2(kappa=1.0u"nm^-1", dist_cutoff=1.0u"nm"))
        sys = System(
            joinpath(data_dir, "6mrr_nowater.pdb"),
            ff;
            boundary=CubicBoundary(100.0u"nm"),
            dispersion_correction=false,
            implicit_solvent=implicit_solvent,
            n_threads=1,
            strictness=:nowarn,
        )
        sys_gb = System(sys; pairwise_inters=(), specific_inter_lists=())
        fs = forces(sys_gb; n_threads=1)
        for i in 1:200:length(sys), dim in 1:3
            grad_fd = central_fdm(5, 1; max_range=1e-5)(ustrip(u"nm", sys.coords[i][dim])) do x
                coords_mod = copy(sys.coords)
                coords_mod[i] = setindex(coords_mod[i], x * u"nm", dim)
                E = potential_energy(System(sys_gb; coords=coords_mod); n_threads=1)
                return ustrip(u"kJ * mol^-1", E)
            end
            @test ustrip(u"kJ * mol^-1 * nm^-1", fs[i][dim]) ≈ -grad_fd atol=1e-4
        end
    end
end

@testset "GBn2 carboxylate radii" begin
    # Carboxylate O atoms are found from the bonds, so force fields with different
    #   atom type names give the same radii
    radii = map(["ff99SBildn.xml", "amber19/protein.ff19SB.xml"]) do ff_file
        ff = MolecularForceField(joinpath(ff_dir, ff_file))
        sys = System(
            joinpath(data_dir, "6mrr_nowater.pdb"),
            ff;
            boundary=CubicBoundary(100.0u"nm"),
            implicit_solvent=SetupImplicitSolventGBN2(),
            strictness=:nowarn,
        )
        return Molly.mbondi3_radii(sys.atoms_data, Molly.gb_bonds(sys))
    end
    @test count(==(0.14u"nm"), radii[1]) == 34
    @test radii[1] == radii[2]
end

@testset "Implicit solvent parameter injection" begin
    # Parameters given when setting up the system are kept when they are extracted and
    #   injected again, and a changed value in the dictionary is used
    ff = MolecularForceField(joinpath(ff_dir, "ff99SBildn.xml"); units=false)
    radii = merge(Molly.mbondi2_element_to_radius, Dict("N" => 0.165u"nm"))
    for (implicit_solvent, key) in (
                (SetupImplicitSolventOBC(element_to_radius=radii,
                    element_to_screen=merge(Molly.obc_element_to_screen, Dict("O" => 0.9))),
                 "inter_OBC_radius_O"),
                (SetupImplicitSolventGBN2(element_to_radius=radii,
                    atom_params=merge(Molly.gbn2_atom_params, Dict("C_α" => 0.8))),
                 "inter_GB_radius_O"))
        sys = System(
            joinpath(data_dir, "6mrr_nowater.pdb"),
            ff;
            units=false,
            boundary=CubicBoundary(100.0),
            dispersion_correction=false,
            implicit_solvent=implicit_solvent,
            strictness=:nowarn,
        )
        gb_energy(s) = potential_energy(System(s; pairwise_inters=(), specific_inter_lists=()))
        params_dic = Molly.extract_parameters(sys, ff)
        @test gb_energy(inject_gradients(sys, params_dic)) ≈ gb_energy(sys)
        params_dic[key] += 0.01
        @test !(gb_energy(inject_gradients(sys, params_dic)) ≈ gb_energy(sys))
    end
end

@testset "GBn2 sulfur forces" begin
    # Sulfur has a negative GBn2 screening parameter, so for close pairs only the neck
    #   term contributes, the GB forces on disulfide S atoms are checked against the energy
    ff = MolecularForceField(joinpath(ff_dir, "ff99SBildn.xml"))
    sys = System(
        joinpath(data_dir, "openmm_refs", "hewl.pdb"),
        ff;
        boundary=CubicBoundary(100.0u"nm"),
        dispersion_correction=false,
        implicit_solvent=SetupImplicitSolventGBN2(),
        n_threads=1,
        strictness=:nowarn,
    )
    sys_gb = System(sys; pairwise_inters=(), specific_inter_lists=())
    fs = forces(sys_gb; n_threads=1)
    sg_inds = findall(ad -> ad.res_name == "CYS" && ad.atom_name == "SG", sys.atoms_data)
    for i in sg_inds[1:3], dim in 1:3
        grad_fd = central_fdm(5, 1)(ustrip(u"nm", sys.coords[i][dim])) do x
            coords_mod = copy(sys.coords)
            coords_mod[i] = setindex(coords_mod[i], x * u"nm", dim)
            E = potential_energy(System(sys_gb; coords=coords_mod); n_threads=1)
            return ustrip(u"kJ * mol^-1", E)
        end
        @test ustrip(u"kJ * mol^-1 * nm^-1", fs[i][dim]) ≈ -grad_fd atol=1e-4
    end
end

@testset "Amber improper atom order" begin
    # The CE2 impropers of PHE and TYR have two peripheral atoms of the same type, which are
    #   ordered by their template indices, so every residue should give the same order
    ff = MolecularForceField(joinpath(ff_dir, "ff99SBildn.xml"))
    sys = System(joinpath(data_dir, "openmm_refs", "bpti.pdb"), ff)
    imps = only(filter(il -> il isa InteractionList4Atoms && !first(il.inters).proper,
                       sys.specific_inter_lists))
    names_ce2 = Tuple{String, String, String, String}[]
    for (i, j, k, l) in zip(imps.is, imps.js, imps.ks, imps.ls)
        names = Tuple(sys.atoms_data[n].atom_name for n in (i, j, k, l))
        if sort(collect(names)) == ["CD2", "CE2", "CZ", "HE2"]
            push!(names_ce2, names)
        end
    end
    @test length(names_ce2) == 8
    @test all(==(("CZ", "CD2", "CE2", "HE2")), names_ce2)
end

@testset "a99SB-disp protein comparison" begin
    FT = Float64
    AT = Array

    ff = MolecularForceField(
        joinpath.(ff_dir, ["a99SB-disp.xml", "a99SB-disp_water.xml"])...;
        units=true,
    )

    struc_names = [
        "a-synuclein_1",
        "barn_bar",
        "bpti",
        "cd2_cd58",
        "cole7_im7",
        "drkN_SH3_1",
        "gb3",
        "hewl",
        "NTail_1",
        "PaaA2_1",
        "sgpb_omtky3",
        "ubiquitin",
        "5AWL_A_noHET"
    ]

    for struc_name in struc_names
        dat_file = joinpath(data_dir, "a99SB-disp_refs", "$struc_name.dat")
        pdb_file = joinpath(data_dir, "a99SB-disp_refs", "$struc_name.pdb")

        sys = System(
            pdb_file,
            ff;
            array_type=AT,
            float_type=FT,
            dist_cutoff=1.0u"nm",
            nonbonded_method=SetupPME(approximate_erfc=false),
            disulfide_bonds=true,
        )

        fs_openmm = SVector{3}[]
        open(dat_file, "r") do f
            for line in readlines(f)
                cols = split(line, ",")
                f = SVector{3}([parse(FT, split(val, " ")[1])*u"kJ * mol^-1 * nm^-1"
                                for val in cols])
                push!(fs_openmm, f)
            end
        end

        diff = mean(norm.(forces(sys) .- fs_openmm))
        @test diff < FT(0.15)u"kJ * mol^-1 * nm^-1"
    end
end

@testset "Amber14 OpenMM TYK2 comparison" begin
    ff = MolecularForceField(joinpath.(ff_dir, ["amber14/protein.ff14SB.xml", "amber14/tip3p.xml"])..., 
                                        joinpath(ff_dir, "testing", "ejm31.xml"))
    show(devnull, ff)
    pme_mesh_dims = (65, 65, 65)  # OpenMM's grid for the 8.0382 nm box, 1 nm cutoff, tol 5e-4
    sys = System(
        joinpath(data_dir, "tyk2_ejm31.pdb"),
        ff;
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
    )
    sys_pme = System(
        joinpath(data_dir, "tyk2_ejm31.pdb"),
        ff;
        nonbonded_method=SetupPME(mesh_dims=pme_mesh_dims),
        center_coords=false,
    )
    sys_pme_exact = System(
        joinpath(data_dir, "tyk2_ejm31.pdb"),
        ff;
        nonbonded_method=SetupPME(approximate_erfc=false, mesh_dims=pme_mesh_dims),
        center_coords=false,
    )
    sys_hmr = System(
        joinpath(data_dir, "tyk2_ejm31.pdb"),
        ff;
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
        hydrogen_mass=2,
    )
    zero(sys)
    zero(sys_pme)
    neighbors = find_neighbors(sys)

    cs = charges(sys)
    @test cs isa Vector{Float64}
    @test sum(cs) ≈ 0.0 atol=1e-12
    @test Molly.interaction_type(sys.specific_inter_lists[1]) <: HarmonicBond
    @test Molly.interaction_type(sys.specific_inter_lists[2]) <: HarmonicAngle
    @test Molly.interaction_type(sys.specific_inter_lists[3]) <: PeriodicTorsion
    @test Molly.interaction_type(sys.specific_inter_lists[4]) <: PeriodicTorsion

    bench_result = @benchmark potential_energy($sys, $neighbors; n_threads=1) samples=5 evals=1
    @test bench_result.allocs <= 8
    @test bench_result.memory <= 208
    forces_t = Molly.zero_forces(sys)
    buffers = Molly.init_buffers!(sys, 1)
    bench_result = @benchmark Molly.forces!($forces_t, $sys, $neighbors, 0, $buffers, Val(false);
                                            n_threads=1) samples=5 evals=1
    @test bench_result.allocs <= 4
    @test bench_result.memory <= 144

    scalar_vir = scalar_virial(sys_pme)
    scalar_P = scalar_pressure(sys_pme)
    @test scalar_vir ≈ tr(virial(sys_pme))
    @test scalar_P ≈ tr(pressure(sys_pme)) / 3
    @test scalar_vir ≈ scalar_virial(sys_pme; n_threads=1)
    @test scalar_P ≈ scalar_pressure(sys_pme; n_threads=1)

    # Test that Lennard-Jones 1-4 specific interactions work as expected
    sys_lj14 = System(
        joinpath(data_dir, "tyk2_ejm31.pdb"),
        ff;
        nonbonded_method=SetupCoulombReactionField(),
        center_coords=false,
        force_separate_lj14=true,
    )
    @test potential_energy(sys) ≈ potential_energy(sys_lj14)
    @test maximum(norm.(forces(sys) .- forces(sys_lj14))) < 1e-9u"kJ * nm^-1 * mol^-1"

    @test sum(masses(sys)) ≈ sum(masses(sys_hmr))
    @test potential_energy(sys) ≈ potential_energy(sys_hmr)
    @test maximum(norm.(forces(sys) .- forces(sys_hmr))) < 1e-9u"kJ * nm^-1 * mol^-1"
    @test_throws ErrorException System(joinpath(data_dir, "tyk2_ejm31.pdb"), ff; hydrogen_mass=6)
    @test_throws ArgumentError System(joinpath(data_dir, "tyk2_ejm31.pdb"), ff; hydrogen_mass=true)

    inters = (
        "all_cut", "all_pme", "all_pme_exact",
    )
    for inter in inters
        if inter == "all_cut"
            pin = sys.pairwise_inters
        elseif inter == "all_pme"
            pin = sys_pme.pairwise_inters
        elseif inter == "all_pme_exact"
            pin = sys_pme_exact.pairwise_inters
        else
            pin = ()
        end

        if inter == "all_pme"
            sils = sys_pme.specific_inter_lists
        elseif inter == "all_pme_exact"
            sils = sys_pme_exact.specific_inter_lists
        elseif inter == "all_cut"
            sils = sys.specific_inter_lists
        else
            sils = ()
        end

        if inter == "all_pme"
            gis = sys_pme.general_inters
        elseif inter == "all_pme_exact"
            gis = sys_pme_exact.general_inters
        elseif inter == "all_cut"
            gis = sys.general_inters
        else
            gis = ()
        end

        sys_part = System(
            atoms=sys.atoms,
            coords=sys.coords,
            boundary=sys.boundary,
            pairwise_inters=pin,
            specific_inter_lists=sils,
            general_inters=gis,
            neighbor_finder=sys.neighbor_finder,
        )

        forces_molly = forces(sys_part, neighbors; n_threads=1)
        openmm_forces_fp = joinpath(tyk2_dir, "openmm", "forces_$inter.txt")
        forces_openmm = SVector{3}.(eachrow(readdlm(openmm_forces_fp)))u"kJ * mol^-1 * nm^-1"
        # All forces must match at some threshold
        ftol = (inter == "all_pme" ? 2e-3 : 1e-6)u"kJ * mol^-1 * nm^-1"
        @test maximum(norm.(forces_molly .- forces_openmm)) < ftol

        E_molly = potential_energy(sys_part, neighbors)
        openmm_E_fp = joinpath(tyk2_dir, "openmm", "energy_$inter.txt")
        E_openmm = readdlm(openmm_E_fp)[1] * u"kJ * mol^-1"
        # Energy must match at some threshold
        etol = (inter == "all_pme" ? 0.2 : 1e-4)u"kJ * mol^-1"
        @test abs(E_molly - E_openmm) < etol
    end

    # Run a short simulation with all interactions
    n_steps = 100
    simulator = VelocityVerlet(dt=0.0005u"ps")
    start_vels_fp = joinpath(tyk2_dir, "velocities_300K.txt")
    velocities_start = SVector{3}.(eachrow(readdlm(start_vels_fp)))u"nm * ps^-1"
    sys_pme_exact.velocities = copy(velocities_start)

    simulate!(sys_pme_exact, simulator, n_steps; n_threads=Threads.nthreads())

    openmm_coords_fp = joinpath(tyk2_dir, "openmm", "coordinates_$(n_steps)steps.txt")
    openmm_vels_fp   = joinpath(tyk2_dir, "openmm", "velocities_$(n_steps)steps.txt" )
    coords_openmm = SVector{3}.(eachrow(readdlm(openmm_coords_fp)))u"nm"
    vels_openmm   = SVector{3}.(eachrow(readdlm(openmm_vels_fp)))u"nm * ps^-1"

    coords_diff = sys_pme_exact.coords .- wrap_coords.(coords_openmm, (sys_pme_exact.boundary,))
    vels_diff = sys_pme_exact.velocities .- vels_openmm
    # Coordinates and velocities at end must match at some threshold
    @test maximum(norm.(coords_diff)) < 1e-10u"nm"
    @test maximum(norm.(vels_diff  )) < 1e-7u"nm * ps^-1"

    # Test the same simulation on the GPU
    for AT in array_list[2:end]
        sys = System(
            joinpath(data_dir, "tyk2_ejm31.pdb"),
            ff;
            velocities=to_device(copy(velocities_start), AT),
            array_type=AT,
            float_type=Float64,
            nonbonded_method=SetupCoulombReactionField(),
            center_coords=false,
        )
        show(devnull, sys.neighbor_finder)
        zero(sys)

        neighbors = find_neighbors(sys)
        openmm_forces_fp = joinpath(tyk2_dir, "openmm", "forces_all_cut.txt")
        forces_openmm = SVector{3}.(eachrow(readdlm(openmm_forces_fp)))u"kJ * mol^-1 * nm^-1"
        @test maximum(norm.(from_device(forces(sys, neighbors)) .- forces_openmm)) < 1e-6u"kJ * mol^-1 * nm^-1"
        E_openmm = readdlm(joinpath(tyk2_dir, "openmm", "energy_all_cut.txt"))[1] * u"kJ * mol^-1"
        @test isapprox(potential_energy(sys, neighbors), E_openmm; atol=1e-4u"kJ * mol^-1")

        sys_pme = System(
            joinpath(data_dir, "tyk2_ejm31.pdb"),
            ff;
            velocities=to_device(copy(velocities_start), AT),
            array_type=AT,
            float_type=Float64,
            nonbonded_method=SetupPME(mesh_dims=pme_mesh_dims),
            center_coords=false,
        )
        zero(sys_pme)

        neighbors = find_neighbors(sys_pme)
        openmm_forces_fp = joinpath(tyk2_dir, "openmm", "forces_all_pme.txt")
        forces_openmm_pme = SVector{3}.(eachrow(readdlm(openmm_forces_fp)))u"kJ * mol^-1 * nm^-1"
        @test maximum(norm.(from_device(forces(sys_pme, neighbors)) .- forces_openmm_pme)) < 2e-3u"kJ * mol^-1 * nm^-1"
        E_openmm_pme = readdlm(joinpath(tyk2_dir, "openmm", "energy_all_pme.txt"))[1] * u"kJ * mol^-1"
        @test isapprox(potential_energy(sys_pme, neighbors), E_openmm_pme; atol=0.2u"kJ * mol^-1")
        sys_pme.velocities .= (zero(SVector{3, Float64}) * u"nm * ps^-1",)
        @test scalar_virial(sys_pme) ≈ scalar_vir
        @test scalar_pressure(sys_pme) ≈ scalar_P

        sys_pme_exact = System(
            joinpath(data_dir, "tyk2_ejm31.pdb"),
            ff;
            velocities=to_device(copy(velocities_start), AT),
            array_type=AT,
            float_type=Float64,
            nonbonded_method=SetupPME(approximate_erfc=false, mesh_dims=pme_mesh_dims),
            center_coords=false,
        )

        neighbors = find_neighbors(sys_pme_exact)
        openmm_forces_fp = joinpath(tyk2_dir, "openmm", "forces_all_pme_exact.txt")
        forces_openmm_pme = SVector{3}.(eachrow(readdlm(openmm_forces_fp)))u"kJ * mol^-1 * nm^-1"
        @test maximum(norm.(from_device(forces(sys_pme_exact, neighbors)) .- forces_openmm_pme)) < 1e-6u"kJ * mol^-1 * nm^-1"
        E_openmm_pme = readdlm(joinpath(tyk2_dir, "openmm", "energy_all_pme_exact.txt"))[1] * u"kJ * mol^-1"
        @test isapprox(potential_energy(sys_pme_exact, neighbors),
                       E_openmm_pme; atol=1e-4u"kJ * mol^-1")

        simulate!(sys_pme_exact, simulator, n_steps)

        coords_diff = from_device(sys_pme_exact.coords) .-
                                    wrap_coords.(coords_openmm, (sys_pme_exact.boundary,))
        vels_diff = from_device(sys_pme_exact.velocities) .- vels_openmm
        @test maximum(norm.(coords_diff)) < 1e-10u"nm"
        @test maximum(norm.(vels_diff  )) < 1e-7u"nm * ps^-1"

        # Test Andersen thermostat on GPU
        simulator_and = Verlet(
            dt=0.0005u"ps",
            coupling=AndersenThermostat(321.0u"K", 10.0u"ps"),
        )
        simulate!(sys_pme_exact, simulator_and, n_steps)
        @test temperature(sys_pme_exact) > 400.0u"K"
    end
end
