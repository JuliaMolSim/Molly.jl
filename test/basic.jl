@testset "Spatial" begin
    @test Molly.vector_1D(4.0, 6.0, 10.0) ==  2.0
    @test Molly.vector_1D(1.0, 9.0, 10.0) == -2.0
    @test Molly.vector_1D(6.0, 4.0, 10.0) == -2.0
    @test Molly.vector_1D(9.0, 1.0, 10.0) ==  2.0

    @test Molly.vector_1D(4.0u"nm", 6.0u"nm", 10.0u"nm") ==  2.0u"nm"
    @test Molly.vector_1D(1.0u"m" , 9.0u"m" , 10.0u"m" ) == -2.0u"m"
    @test_throws Unitful.DimensionError Molly.vector_1D(6.0u"nm", 4.0u"nm", 10.0)

    @test vector(
        SVector(4.0, 1.0, 6.0),
        SVector(6.0, 9.0, 4.0),
        CubicBoundary(SVector(10.0, 10.0, 10.0)),
    ) == SVector(2.0, -2.0, -2.0)
    @test vector(
        SVector(4.0, 1.0, 1.0),
        SVector(6.0, 4.0, 3.0),
        CubicBoundary(SVector(10.0, 5.0, 3.5)),
    ) == SVector(2.0, -2.0, -1.5)
    @test vector(
        SVector(4.0, 1.0),
        SVector(6.0, 9.0),
        RectangularBoundary(10.0),
    ) == SVector(2.0, -2.0)
    @test vector(
        SVector(4.0, 1.0, 6.0)u"nm",
        SVector(6.0, 9.0, 4.0)u"nm",
        CubicBoundary(SVector(10.0, 10.0, 10.0)u"nm"),
    ) == SVector(2.0, -2.0, -2.0)u"nm"

    @test Molly.wrap_coord_1D(8.0 , 10.0) == 8.0
    @test Molly.wrap_coord_1D(12.0, 10.0) == 2.0
    @test Molly.wrap_coord_1D(-2.0, 10.0) == 8.0

    @test Molly.wrap_coord_1D(8.0u"nm" , 10.0u"nm") == 8.0u"nm"
    @test Molly.wrap_coord_1D(12.0u"m" , 10.0u"m" ) == 2.0u"m"
    @test_throws ErrorException Molly.wrap_coord_1D(-2.0u"nm", 10.0)

    # Bond and torsion angles
    b_ang = CubicBoundary(10.0u"nm")
    origin = SVector(0.0, 0.0, 0.0)u"nm"
    @test bond_angle(SVector(1.0, 0.0, 0.0)u"nm", origin,
                     SVector(0.0, 1.0, 0.0)u"nm", b_ang) ≈ π / 2
    @test bond_angle(SVector(1.0, 0.0, 0.0)u"nm", origin,
                     SVector(2.0, 0.0, 0.0)u"nm", b_ang) ≈ 0.0 atol=1e-12
    @test bond_angle(SVector(1.0, 0.0, 0.0)u"nm", origin,
                     SVector(-1.0, 0.0, 0.0)u"nm", b_ang) ≈ π
    @test bond_angle(SVector(1.0, 0.0, 0.0), SVector(1.0, 1.0, 0.0)) ≈ π / 4

    # j→k lies along x, the torsion is the angle from i to l about that axis
    tj, tk = origin, SVector(0.1, 0.0, 0.0)u"nm"
    ti = SVector(0.0, 0.1, 0.0)u"nm"
    @test torsion_angle(ti, tj, tk, SVector(0.1,  0.1, 0.0)u"nm", b_ang) ≈ 0.0 atol=1e-12
    @test torsion_angle(ti, tj, tk, SVector(0.1, -0.1, 0.0)u"nm", b_ang) ≈ π
    @test torsion_angle(ti, tj, tk, SVector(0.1,  0.0, 0.1)u"nm", b_ang) ≈  π / 2
    @test torsion_angle(ti, tj, tk, SVector(0.1,  0.0,-0.1)u"nm", b_ang) ≈ -π / 2
    @test torsion_angle(ti, tj, tk,
                        SVector(0.1, 0.1 * cosd(60), 0.1 * sind(60))u"nm", b_ang) ≈ deg2rad(60)

    # Both respect the periodic boundary conditions
    b_small = CubicBoundary(1.0u"nm")
    @test bond_angle(SVector(0.95, 0.1, 0.0)u"nm", SVector(0.95, 0.0, 0.0)u"nm",
                     SVector(0.05, 0.0, 0.0)u"nm", b_small) ≈ π / 2
    @test torsion_angle(SVector(0.95, 0.1, 0.0)u"nm", SVector(0.95, 0.0, 0.0)u"nm",
                        SVector(0.05, 0.0, 0.0)u"nm", SVector(0.05, 0.0, 0.1)u"nm",
                        b_small) ≈ π / 2

    vels_units_1    = [maxwell_boltzmann(12.0u"u", 300.0u"K", uconvert(u"u * nm^2 * ps^-2 * K^-1", Unitful.k)) for _ in 1:1_000]
    vels_units_2    = [maxwell_boltzmann(12.0u"u", 300.0u"K") for _ in 1:1_000]
    vels_molunits_1 = [maxwell_boltzmann(12.0u"g/mol", 300.0u"K", Unitful.k * Unitful.Na) for _ in 1:1_000]
    vels_molunits_2 = [maxwell_boltzmann(12.0u"g/mol", 300.0u"K") for _ in 1:1_000]
    vels_nounits_1  = [maxwell_boltzmann(12.0, 300.0, ustrip(u"u * nm^2 * ps^-2 * K^-1", Unitful.k)) for _ in 1:1_000]
    vels_nounits_2  = [maxwell_boltzmann(12.0, 300.0) for _ in 1:1_000]
    @test 0.35u"nm * ps^-1" < std(vels_units_1)    < 0.55u"nm * ps^-1"
    @test 0.35u"nm * ps^-1" < std(vels_units_2)    < 0.55u"nm * ps^-1"
    @test 0.35u"nm * ps^-1" < std(vels_molunits_1) < 0.55u"nm * ps^-1"
    @test 0.35u"nm * ps^-1" < std(vels_molunits_2) < 0.55u"nm * ps^-1"
    @test 0.35              < std(vels_nounits_1)  < 0.55
    @test 0.35              < std(vels_nounits_2)  < 0.55

    for D in 2:3
        for FT in (Float32, Float64)
            local natoms = UInt64(1_000)
            local vel_flat = collect(Iterators.flatten(SVector{D,FT}[
                [Molly.randn_svec(SVector{D,FT}, i, UInt64(0), UInt64(0), natoms) for i in UInt64(1):natoms];
                [Molly.randn_svec(SVector{D,FT}, i+2natoms, UInt64(0), UInt64(0), natoms) for i in UInt64(1):natoms];
                [Molly.randn_svec(SVector{D,FT}, i, UInt64(1), UInt64(0), natoms) for i in UInt64(1):natoms];
                [Molly.randn_svec(SVector{D,FT}, i, UInt64(0), UInt64(1), natoms) for i in UInt64(1):natoms];
            ]))
            @test 0.9  < std(vel_flat)  < 1.1
            @test abs(mean(vel_flat)) < 0.1
            local n_repeated = length(vel_flat) - length(unique(vel_flat))
            if FT === Float32
                # Birthday paradox means this is not that unlikely
                @test n_repeated < 2
            else
                @test n_repeated == 0
            end
        end
    end

    @testset "random_velocities FT=$FT" for FT in (Float32, Float64)
        local n_atoms = 1_000
        local atom_mass = FT(12.0)u"g/mol"
        local temp = FT(300.0)u"K"
        local boundary = CubicBoundary(FT(10.0)u"nm")
        local atoms = [Atom(mass=atom_mass) for _ in 1:n_atoms]
        local coords = [zero(SVector{3, FT})u"nm" for _ in 1:n_atoms]
        local velocities = [random_velocity(atom_mass, temp) for _ in 1:n_atoms]
        local sys = System(atoms=atoms, coords=coords, boundary=boundary, velocities=velocities)
        local vel_flat = collect(Iterators.flatten([
            random_velocities(sys, temp; rng=Xoshiro(10));
            random_velocities(sys, temp; rng=Xoshiro(1234));
        ]))
        local σ = sqrt(sys.k * temp / atom_mass)
        @test 0.9σ < std(vel_flat) < 1.1σ
        @test abs(mean(vel_flat)) < 0.1σ
        local n_repeated = length(vel_flat) - length(unique(vel_flat))
        if FT === Float32
            @test n_repeated < 2
        else
            @test n_repeated == 0
        end

        local ms = mass.(atoms)
        local mom_scale = n_atoms * atom_mass * σ
        local vels_keep = random_velocities(sys, temp; rng=Xoshiro(10))
        local vels_rm = random_velocities(sys, temp; rng=Xoshiro(10), remove_CM_motion=true)
        @test maximum(abs.(sum(vels_keep .* ms))) > 1e-4 * mom_scale
        @test maximum(abs.(sum(vels_rm   .* ms))) < 1e-4 * mom_scale
        random_velocities!(sys, temp; rng=Xoshiro(10), remove_CM_motion=true)
        @test momentum(sys) == sum(sys.velocities .* ms)
        @test maximum(abs.(momentum(sys))) < 1e-4 * mom_scale
        random_velocities!(sys, temp; rng=Xoshiro(10))
        @test maximum(abs.(momentum(sys))) > 1e-4 * mom_scale
        remove_CM_motion!(sys)
        @test maximum(abs.(momentum(sys))) < 1e-4 * mom_scale
    end

    b = CubicBoundary(4.0u"nm", 5.0u"nm", 6.0u"nm")
    @test float_type(b) == Float64
    @test Molly.length_type(b) == typeof(1.0u"nm")
    @test ustrip(b) == CubicBoundary(4.0, 5.0, 6.0)
    @test ustrip(u"Å", b) == CubicBoundary(40.0, 50.0, 60.0)
    @test !Molly.has_infinite_boundary(b)
    @test volume(b) == 120.0u"nm^3"
    @test volume(CubicBoundary(0.0u"m"; check_positive=false)) == 0.0u"m^3"
    @test Molly.box_center(b) == SVector(2.0, 2.5, 3.0)u"nm"
    sb = scale_boundary(b, 1.1)
    @test sb.side_lengths ≈ SVector(4.4, 5.5, 6.6)u"nm"
    @test Molly.cubic_bounding_box(b) == SVector(4.0, 5.0, 6.0)u"nm"
    @test Molly.axis_limits(CubicBoundary(4.0, 5.0, 6.0), CoordinatesLogger(1), 2) == (0.0, 5.0)
    @test_throws DomainError CubicBoundary(-4.0u"nm", 5.0u"nm", 6.0u"nm")
    @test_throws DomainError CubicBoundary( 4.0u"nm", 0.0u"nm", 6.0u"nm")

    # Density, which divides by the Avogadro constant for molar masses
    n_dens = 100
    boundary_dens = CubicBoundary(2.0u"nm")
    coords_dens = place_atoms(n_dens, boundary_dens; min_dist=0.1u"nm")
    sys_dens = System(
        atoms=[Atom(mass=10.0u"g/mol") for _ in 1:n_dens],
        coords=coords_dens,
        boundary=boundary_dens,
        loggers=(density=DensityLogger(1),),
    )
    @test density(sys_dens) ≈ uconvert(u"kg * m^-3",
                        n_dens * 10.0u"g/mol" / Unitful.Na / volume(boundary_dens))
    @test density(System(atoms=[Atom(mass=10.0u"u") for _ in 1:n_dens], coords=coords_dens,
                         boundary=boundary_dens, energy_units=u"kJ",
                         force_units=u"kJ * nm^-1")) ≈
          uconvert(u"kg * m^-3", n_dens * 10.0u"u" / volume(boundary_dens))
    # No units means no conversion from a molar mass
    @test density(System(atoms=[Atom(mass=10.0) for _ in 1:n_dens],
                         coords=ustrip_vec.(coords_dens), boundary=CubicBoundary(2.0),
                         force_units=NoUnits, energy_units=NoUnits)) ≈ n_dens * 10.0 / 8.0
    @test iszero(density(System(atoms=[Atom(mass=10.0u"g/mol") for _ in 1:n_dens],
                                coords=coords_dens, boundary=CubicBoundary(Inf * u"nm"))))
    # Halving the box lengths gives eight times the density
    sys_dens_scaled = System(sys_dens; boundary=CubicBoundary(1.0u"nm"))
    @test density(sys_dens_scaled) ≈ 8 * density(sys_dens)

    Molly.apply_loggers!(sys_dens)
    @test values(sys_dens.loggers.density) == [density(sys_dens)]
    Molly.apply_loggers!(sys_dens, nothing, 1, nothing, false)
    @test length(values(sys_dens.loggers.density)) == 1
    Molly.apply_loggers!(sys_dens, nothing, 1)
    @test length(values(sys_dens.loggers.density)) == 2
    show(devnull, sys_dens.loggers.density)

    b = RectangularBoundary(4.0u"m", 5.0u"m")
    @test float_type(b) == Float64
    @test Molly.length_type(b) == typeof(1.0u"m")
    @test ustrip(b) == RectangularBoundary(4.0, 5.0)
    @test ustrip(u"km", b) == RectangularBoundary(4e-3, 5e-3)
    @test !Molly.has_infinite_boundary(b)
    @test volume(b) == 20.0u"m^2"
    @test volume(RectangularBoundary(0.0u"m"; check_positive=false)) == 0.0u"m^2"
    @test Molly.box_center(b) == SVector(2.0, 2.5)u"m"
    sb = scale_boundary(b, 0.9)
    @test sb.side_lengths ≈ SVector(3.6, 4.5)u"m"
    @test Molly.cubic_bounding_box(b) == SVector(4.0, 5.0)u"m"
    @test Molly.axis_limits(RectangularBoundary(4.0, 5.0), CoordinatesLogger(1), 2) == (0.0, 5.0)
    @test_throws DomainError RectangularBoundary(-4.0u"nm", 5.0u"nm")
    @test_throws DomainError RectangularBoundary( 4.0u"nm", 0.0u"nm")

    b = TriclinicBoundary(SVector(2.2, 2.0, 1.8)u"nm", deg2rad.(SVector(50.0, 40.0, 60.0)))
    @test float_type(b) == Float64
    @test Molly.length_type(b) == typeof(1.0u"nm")
    @test isapprox(b.basis_vectors[1], SVector(2.2      , 0.0      , 0.0      )u"nm"; atol=1e-6u"nm")
    @test isapprox(b.basis_vectors[2], SVector(1.0      , 1.7320508, 0.0      )u"nm"; atol=1e-6u"nm")
    @test isapprox(b.basis_vectors[3], SVector(1.37888  , 0.5399122, 1.0233204)u"nm"; atol=1e-6u"nm")
    @test TriclinicBoundary(b.basis_vectors) == b
    @test TriclinicBoundary([b.basis_vectors[1], b.basis_vectors[2], b.basis_vectors[3]]) == b
    triclinic_cache(b) = (
        b.cot_bprojyz_cprojyz,
        b.cprojxy_x_over_z,
        b.cprojxy_y_over_z,
        b.cot_a_b,
    )
    @test all(isfinite, triclinic_cache(b))

    for T in (Float32, Float64)
        H = @SMatrix [
            T(5.2)  zero(T)  zero(T)
            zero(T) T(5.1)   zero(T)
            zero(T) zero(T)  T(5.8)
        ]
        b_ortho = TriclinicBoundary(H)

        @test all(isfinite, triclinic_cache(b_ortho))
        @test all(iszero, triclinic_cache(b_ortho))
    end

    lengths = SVector(5.2, 5.1, 5.8)
    b_cubic = CubicBoundary(lengths)
    b_triclinic = TriclinicBoundary(@SMatrix [
        lengths[1] 0.0        0.0
        0.0        lengths[2] 0.0
        0.0        0.0        lengths[3]
    ])
    for coord in (
        SVector(1.0, 2.0, 3.0),
        SVector(6.1, -0.2, 12.0),
        SVector(-5.3, 10.4, -0.1),
    )
        @test wrap_coords(coord, b_triclinic) ≈ wrap_coords(coord, b_cubic)
    end

    H_skewed = @SMatrix [
        4.0 0.8 0.4
        0.0 3.5 0.6
        0.0 0.0 3.0
    ]
    b_skewed = TriclinicBoundary(H_skewed)
    @test all(isfinite, triclinic_cache(b_skewed))
    for coord in (
        SVector(1.0, 2.0, 3.0),
        SVector(5.5, -1.0, 7.2),
        SVector(-3.0, 8.0, -2.0),
    )
        fractional = H_skewed \ coord
        expected = H_skewed * (fractional .- floor.(fractional))
        @test wrap_coords(coord, b_skewed) ≈ expected
    end

    # Negative off-diagonal components, for which wrapped coordinates can be negative
    #   e.g. a truncated octahedron, given as basis vectors and as basis vector angles
    d_to = 5.0
    b_to = TriclinicBoundary(
        SVector(d_to, 0.0, 0.0),
        SVector(d_to / 3, 2 * sqrt(2) * d_to / 3, 0.0),
        SVector(-d_to / 3, sqrt(2) * d_to / 3, sqrt(6) * d_to / 3),
    )
    θ_to = acos(-1 / 3)
    b_to_angles = TriclinicBoundary(SVector(d_to, d_to, d_to), SVector(θ_to, θ_to, θ_to))
    @test b_to_angles.basis_vectors[3][2] < 0
    rng_to = Xoshiro(10)
    for b_neg in (b_to, b_to_angles)
        H_neg = Molly.box_matrix(b_neg)
        @test all(1:1_000) do _
            coord = (rand(rng_to, SVector{3, Float64}) .- 0.5) .* 30
            wrapped = wrap_coords(coord, b_neg)
            fractional = H_neg \ wrapped
            shift = H_neg \ (coord - wrapped)
            return all(f -> 0 <= f < 1, fractional) && isapprox(shift, round.(shift); atol=1e-8)
        end
    end
    @test Molly.cubic_bounding_box_min(b_to) ≈ SVector(-d_to / 3, 0.0, 0.0)
    @test Molly.cubic_bounding_box(b_to) ≈ SVector(4 * d_to / 3, sqrt(2) * d_to, sqrt(6) * d_to / 3)
    lims_to = Molly.axis_limits(Molly.cubic_bounding_box(b_to), CoordinatesLogger(1), 1,
                                Molly.cubic_bounding_box_min(b_to))
    @test lims_to[1] ≈ -d_to / 3
    @test lims_to[2] ≈ 4 * d_to / 3

    # The box given to Chemfiles, which is used to write trajectories, has the same lengths
    #   and angles and gives back the same basis vectors
    for b_cf in (b, b_to_angles) # Units of nm, and no units which are taken as nm
        cell_cf = Chemfiles.UnitCell(b_cf)
        lengths_nm = [norm(ustrip.(bv)) for bv in b_cf.basis_vectors]
        @test Chemfiles.lengths(cell_cf) ≈ 10 .* lengths_nm
        @test Chemfiles.angles(cell_cf) ≈ rad2deg.([b_cf.α, b_cf.β, b_cf.γ])
    end
    b_cf_back = Molly.boundary_from_chemfiles(Chemfiles.UnitCell(b))
    @test all(isapprox.(b_cf_back.basis_vectors, b.basis_vectors; atol=1e-6u"nm"))

    # The minimum image setting is kept when the box is changed
    b_exact_images = TriclinicBoundary(H_skewed; approx_images=false)
    @test typeof(scale_boundary(b_exact_images, 1.1)) == typeof(b_exact_images)
    @test typeof(Molly.rebuild_boundary(b_exact_images, 1.1 * H_skewed)) == typeof(b_exact_images)
    @test typeof(ustrip(b_exact_images)) == typeof(b_exact_images)

    @test AtomsBase.cell_vectors(b) == (b.basis_vectors[1], b.basis_vectors[2], b.basis_vectors[3])
    @test volume(b) ≈ 3.89937463181886u"nm^3"
    @test isapprox(Molly.box_center(b), SVector(2.28944, 1.1359815, 0.5116602)u"nm"; atol=1e-6u"nm")
    sb = scale_boundary(b, 1.2)
    @test [sb.α, sb.β, sb.γ] ≈ [b.α, b.β, b.γ]
    @test volume(sb) ≈ volume(b) * 1.2^3
    @test isapprox(
        Molly.cubic_bounding_box(b),
        SVector(4.5788800, 2.2719630, 1.0233205)u"nm";
        atol=1e-6u"nm",
    )

    @test_throws ArgumentError TriclinicBoundary(
        SVector(2.0, 1.0, 0.0)u"nm",
        SVector(1.0, 2.0, 0.0)u"nm",
        SVector(1.0, 1.0, 2.0)u"nm",
    )
    @test_throws ArgumentError TriclinicBoundary(
        SVector(-2.2, 2.0, 1.8)u"nm",
        deg2rad.(SVector(20.0, 40.0, 60.0)),
    )
    @test_throws ArgumentError TriclinicBoundary(
        SVector(2.2, 2.0, 1.8)u"nm",
        deg2rad.(SVector(190.0, 40.0, 60.0)),
    )

    n_atoms = 1_000
    coords = place_atoms(n_atoms, b; min_dist=0.01u"nm")
    @test wrap_coords.(coords, (b,)) == coords

    # Test approximation for minimum image is correct up to half the minimum height/width
    b_exact = TriclinicBoundary(b.basis_vectors; approx_images=false)
    correct_limit = min(b.basis_vectors[1][1], b.basis_vectors[2][2], b.basis_vectors[3][3]) / 2
    @test all(1:(n_atoms - 1)) do i
        c1 = coords[i]
        c2 = coords[i + 1]
        dr_exact = vector(c1, c2, b_exact)
        if norm(dr_exact) <= correct_limit
            dr_approx = vector(c1, c2, b)
            return dr_exact ≈ dr_approx
        else
            return true
        end
    end

    atoms = fill(Atom(mass=1.0u"g/mol"), n_atoms)
    loggers = (coords=CoordinatesLogger(10),)
    temp = 100.0u"K"
    dt = 0.002u"ps"
    sim = VelocityVerlet(dt=dt, remove_CM_motion=false)
    sys = System(atoms=atoms, coords=coords, boundary=b, loggers=loggers)
    random_velocities!(sys, temp)
    starting_velocities = copy(sys.velocities)
    simulate!(sys, sim, 1_000)
    @test all(sys.velocities .≈ starting_velocities)
    @test wrap_coords.(sys.coords, (b,)) == sys.coords

    # Test that displacements match those expected from the starting velocity,
    #   i.e. that coordinate wrapping hasn't caused any atoms to jump
    logged_coords = values(sys.loggers.coords)
    max_disps = map(1:n_atoms) do ci
        return maximum(1:(length(logged_coords) - 1)) do fi
            return norm(vector(logged_coords[fi][ci], logged_coords[fi + 1][ci], b_exact))
        end
    end
    @test isapprox(
        maximum(max_disps),
        norm(sys.velocities[argmax(max_disps)]) * sys.loggers.coords.n_steps * dt;
        atol=1e-9u"nm",
    )

    coords = [SVector(1.95, 0.0, 0.0), SVector(0.05, 0.0, 0.0), SVector(0.15, 0.0, 0.0),
              SVector(1.0 , 1.0, 1.0)]
    boundary = CubicBoundary(2.0)
    topology = MolecularTopology([1, 1, 1, 2], [3, 1], [(1, 2), (2, 3)])
    mcs = Molly.molecule_centers(coords, boundary, topology)
    @test isapprox(mcs, [SVector(0.05, 0.0, 0.0), SVector(1.0, 1.0, 1.0)]; atol=1e-6)

    coords = [SVector(1.95, 0.0), SVector(0.05, 0.0), SVector(0.15, 0.0),
              SVector(1.0 , 1.0)]
    boundary = RectangularBoundary(2.0)
    mcs = Molly.molecule_centers(coords, boundary, topology)
    @test isapprox(mcs, [SVector(0.05, 0.0), SVector(1.0, 1.0)]; atol=1e-6)

    # GPU vs CPU unwrap_molecules; host topologies, so the GPU path also uploads them
    coords_chain = [SVector(1.95, 0.0, 0.0), SVector(0.05, 0.0, 0.0), SVector(0.15, 0.0, 0.0),
                    SVector(1.0 , 1.0, 1.0)]
    boundary_chain = CubicBoundary(2.0)
    topology_chain = MolecularTopology([1, 1, 1, 2], [3, 1], [(1, 2), (2, 3)])
    uw_cpu = Molly.unwrap_molecules(coords_chain, boundary_chain, topology_chain)
    for AT in array_list
        uw_gpu = Molly.unwrap_molecules(AT(coords_chain), boundary_chain, topology_chain)
        @test uw_gpu isa AT # The GPU method keeps the coordinates on the device
        @test isapprox(from_device(uw_gpu), uw_cpu; atol=1e-9)
    end

    # A ring across the boundary: the bond (3, 4) isn't part of the spanning tree
    coords_ring = [SVector(1.95, 0.0, 0.0), SVector(0.05, 0.0, 0.0),
                   SVector(0.05, 0.1, 0.0), SVector(1.95, 0.1, 0.0)]
    boundary_ring = CubicBoundary(2.0)
    topology_ring = MolecularTopology([1, 1, 1, 1], [4], [(1, 2), (2, 3), (3, 4), (4, 1)])
    uw_ring_cpu = Molly.unwrap_molecules(coords_ring, boundary_ring, topology_ring)
    for AT in array_list
        uw_ring_gpu = Molly.unwrap_molecules(AT(coords_ring), boundary_ring, topology_ring)
        @test uw_ring_gpu isa AT
        @test isapprox(from_device(uw_ring_gpu), uw_ring_cpu; atol=1e-9)
    end

    # A chain longer than the box, which takes several rounds of pointer jumping
    coords_long = [wrap_coords(SVector(0.1 * i, 0.0, 0.0), CubicBoundary(2.0)) for i in 0:60]
    boundary_long = CubicBoundary(2.0)
    topology_long = MolecularTopology(collect(1:60), collect(2:61), 61)
    uw_long_cpu = Molly.unwrap_molecules(coords_long, boundary_long, topology_long)
    for AT in array_list
        uw_long_gpu = Molly.unwrap_molecules(AT(coords_long), boundary_long, topology_long)
        @test uw_long_gpu isa AT
        @test isapprox(from_device(uw_long_gpu), uw_long_cpu; atol=1e-9)
    end

    # Two 3-atom molecules, a 5-atom chain (depth 4, so more than one round of pointer
    # jumping) and two isolated atoms
    coords_mixed = [
        SVector(0.0, 0.0, 0.0), SVector(0.1, 0.0, 0.0), SVector(-0.1, 0.0, 0.0),
        SVector(5.0, 0.0, 0.0), SVector(5.1, 0.0, 0.0), SVector(4.9, 0.0, 0.0),
        SVector(10.0, 0.0, 0.0), SVector(10.1, 0.0, 0.0), SVector(10.2, 0.0, 0.0),
        SVector(10.3, 0.0, 0.0), SVector(10.4, 0.0, 0.0),
        SVector(15.0, 0.0, 0.0), SVector(2.0, 2.0, 2.0),
    ]
    boundary_mixed = CubicBoundary(20.0)
    topology_mixed = MolecularTopology(
        [1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 5],
        [3, 3, 5, 1, 1],
        [(1, 2), (1, 3), (4, 5), (4, 6), (7, 8), (8, 9), (9, 10), (10, 11)],
    )
    uw_mixed_cpu = Molly.unwrap_molecules(coords_mixed, boundary_mixed, topology_mixed)
    for AT in array_list
        uw_mixed_gpu = Molly.unwrap_molecules(AT(coords_mixed), boundary_mixed, topology_mixed)
        @test uw_mixed_gpu isa AT
        @test isapprox(from_device(uw_mixed_gpu), uw_mixed_cpu; atol=1e-9)
    end
    # Bond-free atoms are their own root and pass through unchanged (mod box wrap)
    @test isapprox(uw_mixed_cpu[12], coords_mixed[12]; atol=1e-9)
    @test isapprox(uw_mixed_cpu[13], coords_mixed[13]; atol=1e-9)

    # Infinite boundaries are rejected on GPU
    for AT in filter(AT -> AT <: AbstractGPUArray, array_list)
        @test_throws ArgumentError Molly.unwrap_molecules(AT(coords_chain),
                                       CubicBoundary(2.0, 2.0, Inf), topology_chain)
    end

    # Triclinic box: bonded 4-atom chains placed at random and wrapped
    rng_tri = Xoshiro(1)
    boundary_tri = TriclinicBoundary(SVector(SVector(3.0, 0.0, 0.0), SVector(0.8, 2.5, 0.0),
                                             SVector(0.5, 0.4, 2.2))u"nm")
    coords_tri = typeof(SVector(1.0, 1.0, 1.0)u"nm")[]
    bonds_tri_i, bonds_tri_j = Int[], Int[]
    for _ in 1:50
        c = random_coord(boundary_tri; rng=rng_tri)
        base = length(coords_tri)
        for k in 0:3
            push!(coords_tri, wrap_coords(c .+ SVector(0.12k, 0.05k, 0.0)u"nm", boundary_tri))
            k > 0 && (push!(bonds_tri_i, base + k); push!(bonds_tri_j, base + k + 1))
        end
    end
    topology_tri = MolecularTopology(bonds_tri_i, bonds_tri_j, length(coords_tri))
    uw_tri_cpu = Molly.unwrap_molecules(coords_tri, boundary_tri, topology_tri)
    for AT in array_list
        uw_tri_gpu = Molly.unwrap_molecules(AT(coords_tri), boundary_tri, topology_tri)
        @test uw_tri_gpu isa AT
        @test maximum(norm.(from_device(uw_tri_gpu) .- uw_tri_cpu)) < 1e-9u"nm"
    end

    # 2D
    coords_2d = [SVector(1.95, 0.5), SVector(0.05, 0.5), SVector(0.15, 0.6), SVector(1.0, 1.0)]
    boundary_2d = RectangularBoundary(2.0)
    topology_2d = MolecularTopology([1, 2], [2, 3], 4)
    uw_2d_cpu = Molly.unwrap_molecules(coords_2d, boundary_2d, topology_2d)
    for AT in array_list
        uw_2d_gpu = Molly.unwrap_molecules(AT(coords_2d), boundary_2d, topology_2d)
        @test uw_2d_gpu isa AT
        @test isapprox(from_device(uw_2d_gpu), uw_2d_cpu; atol=1e-9)
    end

    # GPU unwrap of a Float32 system against a Float64 reference: no molecule lands in the
    # wrong periodic image
    for AT in filter(AT -> AT <: AbstractGPUArray, array_list)
        n_mol = 5_000
        rng_f32 = Xoshiro(42)
        box_f32 = 50.0f0u"nm"
        coords_f32 = Vector{SVector{3, Float32}}(undef, n_mol * 3)
        bonds_i, bonds_j = Int[], Int[]
        for m in 1:n_mol
            base = (m - 1) * 3
            c = SVector{3, Float32}(rand(rng_f32, Float32), rand(rng_f32, Float32),
                                    rand(rng_f32, Float32)) .* ustrip(box_f32)
            coords_f32[base + 1] = c
            coords_f32[base + 2] = c .+ SVector(0.1f0, 0f0, 0f0)
            coords_f32[base + 3] = c .+ SVector(0f0, 0.1f0, 0f0)
            push!(bonds_i, base + 1); push!(bonds_j, base + 2)
            push!(bonds_i, base + 1); push!(bonds_j, base + 3)
        end
        boundary_f32 = CubicBoundary(box_f32)
        topology_f32 = MolecularTopology(bonds_i, bonds_j, n_mol * 3)

        coords_f64 = SVector{3, Float64}.(ustrip_vec.(coords_f32)) .* u"nm"
        boundary_f64 = CubicBoundary(Float64(ustrip(box_f32)) * u"nm")
        uw_f32_gpu = Molly.unwrap_molecules(AT(coords_f32 .* u"nm"), boundary_f32, topology_f32)
        @test uw_f32_gpu isa AT
        uw_f32 = from_device(uw_f32_gpu)
        uw_f64_ref = Molly.unwrap_molecules(coords_f64, boundary_f64, topology_f32)

        max_atom_dist = ustrip(maximum(norm.(uw_f32 .- uw_f64_ref)))
        @test max_atom_dist < 0.1 * ustrip(box_f32) # no molecule a full box vector away
    end

    ff = MolecularForceField(joinpath.(ff_dir, ["ff99SBildn.xml", "tip3p.xml"])...)
    for AT in array_list
        sys = System(
            joinpath(data_dir, "6mrr_equil.pdb"),
            ff;
            array_type=AT,
            float_type=Float64,
            nonbonded_method=SetupCoulombReactionField(),
            dispersion_correction=false,
            neighbor_finder_type=(Molly.uses_gpu_neighbor_finder(AT) ? GPUNeighborFinder :
                                    DistanceNeighborFinder),
            strictness=:nowarn,
        )
        mcs = Molly.molecule_centers(sys.coords, sys.boundary, sys.topology)
        @test isapprox(from_device(mcs)[1], mean(sys.coords[1:1170]); atol=0.08u"nm")

        # Mark all pairs as ineligible for pairwise interactions and check that the
        #   potential energy from the specific interactions does not change on scaling
        if Molly.uses_gpu_neighbor_finder(AT)
            sys.neighbor_finder = GPUNeighborFinder(
                n_atoms=length(sys),
                dist_cutoff=0.0u"nm",
                array_type=AT,
            )
        else
            # Systems set up from a file use sparse eligible matrices, so the replacement
            #   has to as well to have the same type
            # With listed=true and no pairs listed, no pair is eligible
            no_nbs = SparsePairMatrix(length(sys), (); listed=true, array_type=AT)
            sys.neighbor_finder = DistanceNeighborFinder(
                eligible=no_nbs,
                dist_cutoff=1.0u"nm",
            )
        end
        coords_start = copy(sys.coords)
        pe_start = potential_energy(sys, find_neighbors(sys))
        scale_factor = SMatrix{3,3}([1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]) * 1.02
        n_scales = 3

        for i in 1:n_scales
            scale_coords!(sys, scale_factor)
            @test potential_energy(sys, find_neighbors(sys)) ≈ pe_start
        end
        for i in 1:n_scales
            scale_coords!(sys, inv(scale_factor))
            @test potential_energy(sys, find_neighbors(sys)) ≈ pe_start
        end
        coords_diff = from_device(sys.coords) .- from_device(coords_start)
        @test maximum(maximum(abs.(v)) for v in coords_diff) < 5e-4u"nm"
    end

    # Changing the box size checks that the interaction cutoff still fits in the box
    let n_atoms = 100
        boundary_sc = CubicBoundary(4.0u"nm")
        sys_sc = System(
            atoms=[Atom(mass=10.0u"g/mol", σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1") for _ in 1:n_atoms],
            coords=place_atoms(n_atoms, boundary_sc; min_dist=0.3u"nm"),
            boundary=boundary_sc,
            pairwise_inters=(LennardJones(cutoff=DistanceCutoff(1.5u"nm"),
                                          use_neighbors=false),),
        )
        μ_ok = SMatrix{3, 3}(Diagonal(fill(0.99, 3))) # 3.96 nm sides, cutoff still fits
        μ_small = SMatrix{3, 3}(Diagonal(fill(0.7, 3))) # 2.8 nm sides, less than 2 * 1.5 nm
        @test_logs scale_coords!(deepcopy(sys_sc), μ_ok)
        @test_logs (:warn, r"Minimum box side") scale_coords!(deepcopy(sys_sc), μ_small)
        # Only warns once even when the box is scaled repeatedly
        sys_sc_rep = deepcopy(sys_sc)
        @test_logs (:warn, r"Minimum box side") begin
            scale_coords!(sys_sc_rep, μ_small)
            scale_coords!(sys_sc_rep, μ_ok)
        end
        @test_logs scale_coords!(deepcopy(sys_sc), μ_small; strictness=:nowarn)
        @test_throws ErrorException scale_coords!(deepcopy(sys_sc), μ_small; strictness=:error)
    end

    for AT in array_list
        a1 = to_device([SVector(1.0, 2.0)u"nm"   , SVector(3.0, 4.0)u"nm"   ], AT)
        a2 = to_device([SVector(5.0, 6.0)u"nm/ps", SVector(7.0, 8.0)u"nm/ps"], AT)
        a3 = to_device([SVector(5.0, 6.0)u"nm/ps", SVector(NaN, 8.0)u"nm/ps"], AT)
        Molly.check_array_nans((a1, a2), ("a1", "a2"), 10)
        @test_throws Molly.NaNSimulationError Molly.check_array_nans((a1, a3), ("a1", "a3"), 10)
    end
end

@testset "Device conversion" begin
    cpu = collect(1:5)
    # to_device on a CPU array with an Array target is a no-op that avoids copying
    @test to_device(cpu, Array) === cpu
    # from_device on a CPU array is a no-op that avoids copying
    @test from_device(cpu) === cpu

    for AT in array_list_metal
        dev = to_device(cpu, AT)
        @test dev isa AT
        @test Array(dev) == cpu
        # A device array already of the target type is returned unchanged, no copy
        @test to_device(dev, AT) === dev
        # from_device round-trips back to a plain Array
        back = from_device(dev)
        @test back isa Array
        @test back == cpu
    end
end

@testset "Trajectory" begin
    trj_path = joinpath(data_dir, "water_frames", "water_trj.dcd")
    ff = MolecularForceField(joinpath(ff_dir, "tip3p.xml"); units=true)
    # The small distance cutoff is required so that the neighbor finder does not
    #   complain about the small unit cell
    sys = System(joinpath(data_dir, "water_3mol_cubic.pdb"), ff; dist_cutoff=0.5u"nm")
    traj_sys = EnsembleSystem(sys, trj_path)
    n_frames = Int(length(traj_sys.trajectory))

    for n in 1:n_frames
        current_frame = read_frame!(traj_sys, n)
        pdb_sys = System(joinpath(data_dir, "water_frames", "frame_$(n).pdb"), ff;
                                  dist_cutoff=0.5u"nm")
        p1 = current_frame.coords[1]
        p2 = pdb_sys.coords[1]
        @test isapprox(p1, p2; rtol=0.001) # isapprox due to rounding errors in PDB file
    end

    # An existing file is appended to with a warning, or deleted with overwrite=true
    tw_path = tempname() * ".dcd"
    write(tw_path, "existing content")
    @test_logs (:warn,) TrajectoryWriter(10, tw_path)
    @test isfile(tw_path)
    tw = @test_logs TrajectoryWriter(10, tw_path; overwrite=true)
    @test !isfile(tw_path)
    @test tw.filepath == tw_path
    # No warning and no error when the file does not exist
    @test_logs TrajectoryWriter(10, tw_path; overwrite=true)

    # Writing structures requires atoms_data, and no file is left behind without it
    sys_no_data = System(atoms=[Atom(mass=1.0u"g/mol")], coords=[SVector(1.0, 1.0, 1.0)u"nm"],
                         boundary=CubicBoundary(2.0u"nm"))
    for ext in ("pdb", "dcd")
        fp = tempname() * ".$ext"
        @test_throws ArgumentError write_structure(fp, sys_no_data)
        @test !isfile(fp)
    end

    # XYZ, CIF and mmCIF files are written with element symbols where the element is known
    sys_el = System(
        atoms=[Atom(mass=12.0u"g/mol"), Atom(mass=1.0u"g/mol")],
        coords=[SVector(1.0, 1.0, 1.0)u"nm", SVector(1.1, 1.0, 1.0)u"nm"],
        boundary=CubicBoundary(3.0u"nm"),
        atoms_data=[
            AtomData(atom_type="CX", atom_name="CA", res_name="GLY", element="C"),
            AtomData(atom_type="XT", atom_name="X1", res_name="GLY"), # Unknown element
        ],
    )
    xyz_symbols(fp) = [first(split(l)) for l in readlines(fp)[3:4]]
    cif_fields(fp) = [split(l)[1:2] for l in readlines(fp) if startswith(l, r"CA |X1 ")]
    mmcif_fields(fp) = [split(l)[3:4] for l in readlines(fp) if startswith(l, "HETATM")]

    fp = tempname() * ".xyz"
    write_structure(fp, sys_el)
    @test xyz_symbols(fp) == ["C", "X1"]
    fp = tempname() * ".cif"
    write_structure(fp, sys_el)
    @test cif_fields(fp) == [["CA", "C"], ["X1", "XT"]]
    fp = tempname() * ".mmcif"
    write_structure(fp, sys_el)
    @test mmcif_fields(fp) == [["C", "CA"], ["XT", "X1"]]
    # The format can be given rather than guessed from the file path
    fp = tempname() * ".txt"
    write_structure(fp, sys_el; format="xyz")
    @test xyz_symbols(fp) == ["C", "X1"]
    fp = tempname() * ".xyz"
    Molly.log_property!(TrajectoryWriter(1, fp), sys_el, nothing, 0)
    @test xyz_symbols(fp) == ["C", "X1"]
    # Other formats keep the atom name and type
    fp = tempname() * ".mol2"
    write_structure(fp, sys_el)
    mol2 = read(fp, String)
    @test occursin("CA", mol2) && occursin("CX", mol2)
end

@testset "Time correlation logger" begin
    n_steps, n_corr = 501, 20
    xs_a = randn(Xoshiro(1), n_steps)
    xs_b = 0.5 .* xs_a .+ randn(Xoshiro(2), n_steps)
    xs_a[1] = 20.0 # An outlying first sample should be weighted like the others
    vs = [rand(Xoshiro(i), SVector{3, Float64}, 5) for i in 1:n_steps]
    vs_store = zero(first(vs))
    obs_a(sys, neighbors, step_n, buffers; kwargs...) = xs_a[step_n + 1]
    obs_b(sys, neighbors, step_n, buffers; kwargs...) = xs_b[step_n + 1]
    # Returns the same array each step, as an observable returning sys.velocities does
    obs_v(sys, neighbors, step_n, buffers; kwargs...) = (vs_store .= vs[step_n + 1])
    sys = System(atoms=[Atom(mass=1.0u"g/mol")], coords=[SVector(1.0, 1.0, 1.0)u"nm"],
                 boundary=CubicBoundary(2.0u"nm"))

    for n_threads in n_threads_list
        auto = AutoCorrelationLogger(obs_a, Float64, 1, n_corr)
        cross = TimeCorrelationLogger(obs_a, obs_b, Float64, Float64, 1, n_corr)
        auto_v = AutoCorrelationLogger(obs_v, SVector{3, Float64}, 5, n_corr)
        for step_n in 0:(n_steps - 1), logger in (auto, cross, auto_v)
            Molly.log_property!(logger, sys, nothing, step_n; n_threads=n_threads)
        end
        for (logger, as, bs) in ((auto, xs_a, xs_a), (cross, xs_a, xs_b), (auto_v, vs, vs))
            # Each pair of samples less than n_corr steps apart is counted once
            C_ref = [sum(dot.(as[(1 + k):end], bs[1:(end - k)])) / (n_steps - k)
                     for k in 0:(n_corr - 1)]
            C_ref .-= dot(mean(as), mean(bs))
            C_ref ./= sqrt(sum(a -> dot(a, a), as) * sum(b -> dot(b, b), bs)) / n_steps
            @test values(logger) ≈ C_ref
        end
    end
end

@testset "Structure file formats" begin
    @test isfile(joinpath(Molly.data_dir(), "6mrr_equil.pdb"))
    @test isfile(joinpath(Molly.force_field_dir(), "tip3p.xml"))

    ff = MolecularForceField(
        joinpath.(ff_dir, ["ff99SBildn.xml", "tip3p.xml", "gaff.xml", "testing/imatinib.xml",
                           "testing/imatinib_frcmod.xml"])...;
    )
    ff_custom = MolecularForceField(
        joinpath.(ff_dir, ["ff99SBildn.xml", "tip3p.xml", "gaff.xml", "testing/imatinib.xml",
                           "testing/imatinib_frcmod.xml"])...;
        custom_residue_templates=joinpath(ff_dir, "testing", "imatinib_topo.xml"),
    )
    boundary = CubicBoundary(Inf*u"nm")
    dist_cutoff = DistanceCutoff(1.0u"nm")

    # Suppress MOL2 invalid sybyl type warning
    @suppress_err begin
        sys_mol2        = System(joinpath(data_dir, "imatinib.mol2"), ff;
                                 boundary=boundary, nonbonded_method=dist_cutoff)
        sys_pdb_connect = System(joinpath(data_dir, "imatinib_conect.pdb"), ff;
                                 boundary=boundary, nonbonded_method=dist_cutoff)
        sys_pdb         = System(joinpath(data_dir, "imatinib.pdb"), ff_custom;
                                 boundary=boundary, nonbonded_method=dist_cutoff)

        @test sys_mol2.topology.bonded_atoms == sys_pdb_connect.topology.bonded_atoms
        @test sys_mol2.topology.bonded_atoms == sys_pdb.topology.bonded_atoms
        @test_throws Molly.MissingResidueTemplateError System(joinpath(data_dir, "imatinib.pdb"),
                                                              ff; boundary=boundary)
    end

    water_pdb  = System(joinpath(data_dir, "water_formats", "water.pdb" ), ff;
                        nonbonded_method=dist_cutoff)
    water_cif  = System(joinpath(data_dir, "water_formats", "water.cif" ), ff;
                        nonbonded_method=dist_cutoff)
    water_mol2 = System(joinpath(data_dir, "water_formats", "water.mol2"), ff;
                        nonbonded_method=dist_cutoff)
    water_sdf  = System(joinpath(data_dir, "water_formats", "water.sdf" ), ff;
                        nonbonded_method=dist_cutoff) # Residue inferred
    @test potential_energy(water_pdb ) ≈ potential_energy(water_cif) ≈
          potential_energy(water_mol2) ≈ potential_energy(water_sdf) ≈ 11.90186520388919u"kJ/mol"
end

@testset "Molecules split over a triclinic boundary" begin
    ff = MolecularForceField(joinpath(ff_dir, "tip3p.xml"))
    sys = System(joinpath(data_dir, "water_3mol_triclinic.pdb"), ff; dist_cutoff=0.5u"nm")
    coords_whole, bonds = copy(sys.coords), sys.topology.bonded_atoms
    # Put the first oxygen in a box corner so that its hydrogens are wrapped away from it
    sys.coords .= wrap_coords.(coords_whole .- (coords_whole[1] - SVector(0.01, 0.01, 0.01)u"nm",),
                               (sys.boundary,))
    @test any(((i, j),) -> norm(sys.coords[j] - sys.coords[i]) > 1.0u"nm", bonds)
    coords_unwrap = Molly.unwrap_molecules(sys)
    @test all(((i, j),) -> coords_unwrap[j] - coords_unwrap[i] ≈ coords_whole[j] - coords_whole[i],
              bonds)
    @test all(wrap_coords.(coords_unwrap, (sys.boundary,)) .≈ sys.coords)

    # Scaling the box moves molecules rigidly, keeping the fractional coordinates of their
    #   centers, as barostats require
    μ = SMatrix{3, 3}([1.05 0.02 0.0; 0.0 0.97 0.0; 0.0 0.0 1.03])
    frac_centers(s) = [ustrip.(Molly.box_matrix(s.boundary)) \
                       ustrip.(sum(Molly.unwrap_molecules(s)[i:(i + 2)]) / 3) for i in 1:3:9]
    for rotate in (true, false)
        sys_scale = deepcopy(sys)
        scale_coords!(sys_scale, μ; rotate=rotate)
        @test Molly.box_matrix(sys_scale.boundary) ≈ μ * Molly.box_matrix(sys.boundary)
        @test frac_centers(sys_scale) ≈ frac_centers(sys)
        @test all(((i, j),) -> norm(vector(sys_scale.coords[i], sys_scale.coords[j],
                    sys_scale.boundary)) ≈ norm(coords_whole[j] - coords_whole[i]), bonds)
    end

    # Written structures keep molecules whole and store the triclinic box
    pdb_fp = tempname() * ".pdb"
    write_structure(pdb_fp, sys)
    sys_read = System(pdb_fp, ff; dist_cutoff=0.5u"nm")
    @test all(b -> isapprox(b[1], b[2]; atol=1e-3u"nm"),
              zip(sys_read.boundary.basis_vectors, sys.boundary.basis_vectors))
    @test all(((i, j),) -> isapprox(norm(sys_read.coords[j] - sys_read.coords[i]),
                                    norm(coords_whole[j] - coords_whole[i]); atol=1e-4u"nm"), bonds)
end

@testset "System setup" begin
    FT = Float64
    AT = Array

    ff = MolecularForceField(
        joinpath.(ff_dir, ["ff99SBildn.xml", "tip3p.xml"])...;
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
    ]

    for struc_name in struc_names
        dat_file = joinpath(data_dir, "openmm_refs", "$struc_name.dat")
        pdb_file = joinpath(data_dir, "openmm_refs", "$struc_name.pdb")

        sys = System(
            pdb_file,
            ff;
            array_type=AT,
            float_type=FT,
            nonbonded_method=SetupPME(approximate_erfc=false),
            disulfide_bonds=true,
        )

        if struc_name == "sgpb_omtky3"
            # Catch if disulfide bonds are not added properly
            @test_throws Molly.MissingResidueTemplateError System(
                pdb_file,
                ff;
                array_type=AT,
                float_type=FT,
                nonbonded_method=SetupPME(approximate_erfc=false),
                disulfide_bonds=false,
            )
        end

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

@testset "Force field XML options" begin
    ff_garnet = MolecularForceField(joinpath(ff_dir, "testing", "ethanol_garnet.xml"); units=false)
    @test ff_garnet.dispersion_correction == false
    @test ff_garnet.custom_nonbonded == true
    @test ff_garnet.global_params == [12.159626, 4.326311]
    # The double exponential gets its own dispersion correction rather than the Lennard-Jones
    #   one
    sys_garnet_dc = System(
        joinpath(data_dir, "ethanol_garnet.pdb"),
        MolecularForceField(
            joinpath(ff_dir, "testing", "ethanol_garnet.xml");
            custom_residue_templates=joinpath(ff_dir, "testing", "ethanol_garnet_residues.xml"),
            units=false,
        );
        units=false,
        dispersion_correction=true,
        strictness=:nowarn,
    )
    dc_garnet = only(gi for gi in sys_garnet_dc.general_inters
                     if gi isa DExpDispersionCorrection)
    @test (dc_garnet.α, dc_garnet.β) == (12.159626, 4.326311)
    @test !any(gi -> gi isa LJDispersionCorrection, sys_garnet_dc.general_inters)
    @test potential_energy(sys_garnet_dc; pairwise_inters=(), specific_inter_lists=()) < 0

    ff_tip3p = MolecularForceField(joinpath(ff_dir, "tip3p.xml"); units=false)
    @test ff_tip3p.custom_nonbonded == false

    ff_fp = joinpath(ff_dir, "tip4pfb.xml")
    @test_throws Molly.ForceFieldXMLError MolecularForceField(ff_fp, ff_fp)
end

@testset "Hydrogen mass repartitioning with virtual sites" begin
    ff = MolecularForceField(joinpath(ff_dir, "tip4pfb.xml"))
    sys_ref = System(joinpath(data_dir, "tip4pew.pdb"), ff;
                     nonbonded_method=SetupCoulombReactionField())
    sys_hmr = System(joinpath(data_dir, "tip4pew.pdb"), ff;
                     nonbonded_method=SetupCoulombReactionField(), hydrogen_mass=3)
    masses_ref, masses_hmr = mass.(sys_ref.atoms), mass.(sys_hmr.atoms)
    vs_inds = [vs.atom_ind for vs in sys_hmr.virtual_sites]
    h_inds = findall(ad -> ad.element == "H", sys_hmr.atoms_data)
    o_inds = findall(ad -> ad.element == "O", sys_hmr.atoms_data)

    @test length(vs_inds) == length(o_inds) > 0
    @test all(iszero, masses_hmr[vs_inds])
    @test all(m -> m ≈ 3.0u"g/mol", masses_hmr[h_inds])
    @test all(masses_hmr[o_inds] .≈ masses_ref[o_inds] .- 2 .* (3.0u"g/mol" .- masses_ref[h_inds[1]]))
    @test sum(masses_hmr) ≈ sum(masses_ref)
    @test potential_energy(sys_hmr) ≈ potential_energy(sys_ref)

    # The hydrogens of rigid water keep their mass
    for (constraints, rigid_water) in ((:none, true), (:hbonds, true), (:hangles, false))
        sys_rigid = System(joinpath(data_dir, "tip4pew.pdb"), ff;
                           nonbonded_method=SetupCoulombReactionField(), constraints=constraints,
                           rigid_water=rigid_water, hydrogen_mass=3)
        @test mass.(sys_rigid.atoms) == masses_ref
        @test length(sys_rigid.constraints) > 0
    end
end

@testset "Double exponential force field setup" begin
    ff = MolecularForceField(
        joinpath(ff_dir, "testing", "ethanol_garnet.xml");
        custom_residue_templates=joinpath(ff_dir, "testing", "ethanol_garnet_residues.xml"),
    )
    sys = System(
        joinpath(data_dir, "ethanol_garnet.pdb"),
        ff;
        nonbonded_method=SetupCoulombReactionField(),
        dist_cutoff=1.0u"nm",
    )

    dexp = only(inter for inter in sys.pairwise_inters if inter isa DoubleExponential)
    coul = only(inter for inter in sys.pairwise_inters if inter isa CoulombReactionField)
    @test dexp.α == 12.159626
    @test dexp.β == 4.326311
    @test iszero(dexp.weight_special)
    @test coul.weight_special == 0.5705855
    @test isapprox(
        potential_energy(sys),
        -62495.02042543085u"kJ * mol^-1";
        atol=1.0u"kJ * mol^-1",
    )
end

@testset "Neighbor lists" begin
    reorder_neighbors(nbs) = map(t -> (min(t[1], t[2]), max(t[1], t[2]), t[3]), nbs)

    # The GPU DistanceNeighborFinder kernels index pairs down the columns of the pair
    #   triangle, which has to be an exact bijection for the neighbor list to be right
    # The Float32 square root used to invert the triangular number is corrected with
    #   integer arithmetic, which should stay exact for large atom counts
    function pair_index_col_correct(n_atoms, pair_is)
        return all(pair_is) do pair_i
            i, j = Molly.pair_index_col(n_atoms, pair_i)
            return 1 <= i < j <= n_atoms && ((j - 1) * (j - 2)) ÷ 2 + i == pair_i
        end
    end

    for n_atoms in (2, 3, 8, 63, 64, 65, 127, 128, 129)
        n_pairs = Molly.n_atoms_to_n_pairs(n_atoms)
        pairs_col = [Molly.pair_index_col(n_atoms, pair_i) for pair_i in 1:n_pairs]
        @test pair_index_col_correct(n_atoms, 1:n_pairs)
        @test length(unique(pairs_col)) == n_pairs
    end
    for n_atoms in (100_000, 10_000_000)
        n_pairs = Molly.n_atoms_to_n_pairs(n_atoms)
        @test pair_index_col_correct(n_atoms, (1, 2, n_pairs ÷ 3, n_pairs - 1, n_pairs))
    end

    for neighbor_finder in (DistanceNeighborFinder, TreeNeighborFinder, CellListMapNeighborFinder)
        eligible_nonsym = [false false false; false true false; true false true]
        boundary=CubicBoundary(10.0u"nm")
        if neighbor_finder == CellListMapNeighborFinder
            nf = neighbor_finder(n_atoms=3, n_steps=10, dist_cutoff=2.0u"nm",
                                 boundary=boundary)
            @test_throws ArgumentError neighbor_finder(eligible=eligible_nonsym,
                                                       dist_cutoff=2.0u"nm", boundary=boundary)
        else
            nf = neighbor_finder(n_atoms=3, n_steps=10, dist_cutoff=2.0u"nm")
            @test_throws ArgumentError neighbor_finder(eligible=eligible_nonsym,
                                                       dist_cutoff=2.0u"nm")
        end
        @test nf.eligible isa SparsePairMatrix && nf.special isa SparsePairMatrix
        s = System(
            atoms=[Atom(), Atom(), Atom()],
            coords=[
                SVector(1.0, 1.0, 1.0)u"nm",
                SVector(2.0, 2.0, 2.0)u"nm",
                SVector(5.0, 5.0, 5.0)u"nm",
            ],
            boundary=boundary,
            neighbor_finder=nf,
        )
        neighbors = find_neighbors(s, s.neighbor_finder; n_threads=1)
        @test reorder_neighbors(neighbors.list) == [(Int32(1), Int32(2), false)]
        neighbors = find_neighbors(s, s.neighbor_finder; n_threads=Threads.nthreads())
        @test reorder_neighbors(neighbors.list) == [(Int32(1), Int32(2), false)]
        nf_show = sprint(show, nf)
        @test occursin("n_atoms = 3", nf_show)
        @test occursin("n_excluded = 0", nf_show)
        @test occursin("n_special = 0", nf_show)
        @test occursin("n_steps = 10", nf_show)
        @test occursin("dist_cutoff = 2.0 nm", nf_show)
    end

    # Test passing the boundary and coordinates as keyword arguments to CellListMapNeighborFinder
    coords = [
        SVector(1.0, 1.0, 1.0)u"nm",
        SVector(2.0, 2.0, 2.0)u"nm",
        SVector(5.0, 5.0, 5.0)u"nm",
    ]
    boundary = CubicBoundary(10.0u"nm")
    neighbor_finder=CellListMapNeighborFinder(
        n_atoms=3, n_steps=10, x0=coords,
        boundary=boundary, dist_cutoff=2.0u"nm",
    )
    sys = System(
        atoms=[Atom(), Atom(), Atom()],
        coords=coords,
        boundary=boundary,
        neighbor_finder=neighbor_finder,
    )
    neighbors = find_neighbors(sys, sys.neighbor_finder; n_threads=1)
    @test reorder_neighbors(neighbors.list) == [(Int32(1), Int32(2), false)]
    neighbors = find_neighbors(sys, sys.neighbor_finder; n_threads=Threads.nthreads())
    @test reorder_neighbors(neighbors.list) == [(Int32(1), Int32(2), false)]
    push!(neighbors, (3, 4, true))
    @test neighbors.n == 2
    @test neighbors.list == [(Int32(1), Int32(2), false), (Int32(3), Int32(4), true)]

    # Test CellListMapNeighborFinder with TriclinicBoundary
    boundary = TriclinicBoundary(
        SVector(2.0, 0.0, 0.0)u"nm",
        SVector(0.7, 1.8, 0.0)u"nm",
        SVector(0.5, 0.3, 1.6)u"nm",
    )
    n_atoms = 1_000
    coords = place_atoms(n_atoms, boundary; min_dist=0.01u"nm")
    atoms = fill(Atom(), n_atoms)
    dist_cutoff = 0.6u"nm"
    nf = CellListMapNeighborFinder(n_atoms=n_atoms,
                                   dist_cutoff=dist_cutoff,
                                   boundary=boundary,
                                  )
    sys = System(atoms=atoms, coords=coords, boundary=boundary, neighbor_finder=nf)
    neighbors = find_neighbors(sys)

    function sort_nbs(nbs_dev)
        nbs = from_device(nbs_dev)
        return sort(
            reorder_neighbors(nbs),
            lt=(t1, t2) -> t1[1] < t2[1] || (t1[1] == t2[1] && t1[2] < t2[2]),
        )
    end

    neighbors_dist = Tuple{Int32, Int32, Bool}[]
    for i in 1:n_atoms
        for j in (i + 1):n_atoms
            if norm(vector(coords[i], coords[j], boundary)) <= dist_cutoff
                push!(neighbors_dist, (Int32(i), Int32(j), false))
            end
        end
    end
    @test neighbors_dist == sort_nbs(neighbors.list)

    # Boxes less than twice the cutoff, where CellListMap.jl can give a pair once for each
    #   image within the cutoff, should still list each pair once
    for boundary_small in (
                CubicBoundary(1.5u"nm"),
                TriclinicBoundary(
                    SVector( 1.5,  0.0, 0.0)u"nm",
                    SVector(-0.4,  1.5, 0.0)u"nm",
                    SVector( 0.3, -0.5, 1.5)u"nm",
                ),
            )
        n_atoms_small = 200
        coords_small = place_atoms(n_atoms_small, boundary_small; min_dist=0.05u"nm")
        dist_cutoff_small = 1.0u"nm"
        nf_small = CellListMapNeighborFinder(n_atoms=n_atoms_small,
                                             dist_cutoff=dist_cutoff_small,
                                             boundary=boundary_small)
        sys_small = System(atoms=fill(Atom(), n_atoms_small), coords=coords_small,
                           boundary=boundary_small, neighbor_finder=nf_small)
        neighbors_small_dist = Tuple{Int32, Int32, Bool}[]
        for i in 1:n_atoms_small, j in (i + 1):n_atoms_small
            if norm(vector(coords_small[i], coords_small[j], boundary_small)) <= dist_cutoff_small
                push!(neighbors_small_dist, (Int32(i), Int32(j), false))
            end
        end
        for n_threads in (1, Threads.nthreads())
            neighbors_small = find_neighbors(sys_small; n_threads=n_threads)
            @test sort_nbs(neighbors_small.list[1:neighbors_small.n]) == neighbors_small_dist
        end
    end

    # Test all neighbor finders agree for a larger system
    ff = MolecularForceField(joinpath.(ff_dir, ["ff99SBildn.xml", "tip3p.xml"])...)
    dist_cutoff = 1.2u"nm"
    sys = System(joinpath(data_dir, "6mrr_equil.pdb"), ff;
                 dist_cutoff=dist_cutoff, dist_buffer=0.0u"nm")
    cpu_launch_config = Molly.TileLaunchConfig(force_block_y=8)
    sys_launch_cpu = System(joinpath(data_dir, "water_3mol_cubic.pdb"), ff;
                            dist_cutoff=0.5u"nm", dist_buffer=0.0u"nm",
                            launch_config=cpu_launch_config, autotune_launch=false)
    @test Molly.tile_launch_config(sys_launch_cpu) == cpu_launch_config
    @test isnothing(optimize_tile_launch_config!(sys_launch_cpu))
    @test Molly.tile_launch_config(sys_launch_cpu) == cpu_launch_config
    neighbors_ref = find_neighbors(sys)
    n_neighbors_ref = 4602420
    @test length(neighbors_ref) == neighbors_ref.n == n_neighbors_ref
    # The pairs of any neighbor list are read the same way
    @test length(neighbor_pairs(neighbors_ref)) == n_neighbors_ref
    @test neighbor_pairs(neighbors_ref)[1] == neighbors_ref[1]
    # Only some neighbor lists store neighbors per atom
    @test !Molly.has_ragged_neighbors(neighbors_ref)
    @test !Molly.has_ragged_neighbors(nothing)
    @test_throws ArgumentError ragged_neighbors(neighbors_ref)
    @test_throws ArgumentError Molly.ragged_counts(neighbors_ref)

    identical_neighbors(nl1, nl2) = (nl1.n == nl2.n && sort_nbs(nl1.list) == sort_nbs(nl2.list))
    sorted_ref = sort_nbs(neighbors_ref.list)
    identical_to_ref(nl) = (nl.n == neighbors_ref.n && sort_nbs(nl.list) == sorted_ref)

    dense_masks(nf) = Molly.neighbor_finder_masks(nf)
    # Everything shown for a neighbor finder apart from the first line, the type, which
    #   differs between dense and sparse eligible and special matrices
    show_counts(nf) = join(split(sprint(show, nf), '\n')[2:end], '\n')

    eligible_cpu, special_cpu = dense_masks(sys.neighbor_finder)

    for neighbor_finder in (DistanceNeighborFinder, TreeNeighborFinder, CellListMapNeighborFinder)
        if neighbor_finder == CellListMapNeighborFinder
            nf = neighbor_finder(
                eligible=eligible_cpu,
                special=special_cpu,
                dist_cutoff=dist_cutoff,
                boundary=sys.boundary,
            )
        else
            nf = neighbor_finder(
                eligible=eligible_cpu,
                special=special_cpu,
                dist_cutoff=dist_cutoff,
            )
        end
        for n_threads in n_threads_list
            neighbors = find_neighbors(sys, nf; n_threads=n_threads)
            @test length(neighbors) == n_neighbors_ref
            @test neighbors[10] isa Tuple{Int32, Int32, Bool}
            @test identical_to_ref(neighbors)
        end
    end

    gpu_ref_sys = System(
        joinpath(data_dir, "water_3mol_cubic.pdb"),
        ff;
        dist_cutoff=dist_cutoff,
        dist_buffer=0.0u"nm",
        neighbor_finder_type=DistanceNeighborFinder,
        strictness=:nowarn,
    )
    gpu_neighbors_ref = find_neighbors(gpu_ref_sys)
    @test_throws ErrorException System(
        joinpath(data_dir, "water_3mol_cubic.pdb"),
        ff;
        dist_cutoff=dist_cutoff,
        dist_buffer=0.0u"nm",
        neighbor_finder_type=DistanceNeighborFinder,
        strictness=:error,
    )

    for AT in array_list[2:end]
        sys_gpu = System(
            joinpath(data_dir, "water_3mol_cubic.pdb"),
            ff;
            array_type=AT,
            float_type=Float64,
            dist_cutoff=dist_cutoff,
            dist_buffer=0.0u"nm",
            strictness=:nowarn,
        )
        eligible_gpu, special_gpu = dense_masks(sys_gpu.neighbor_finder)
        nf_gpu_dense = DistanceNeighborFinder(
            eligible=to_device(eligible_gpu, AT),
            special=to_device(special_gpu, AT),
            dist_cutoff=dist_cutoff,
        )
        nf_gpu_moved = DistanceNeighborFinder(
            eligible=eligible_gpu,
            special=special_gpu,
            dist_cutoff=dist_cutoff,
            array_type=AT,
        )
        nf_gpu_sparse = DistanceNeighborFinder(
            n_atoms=length(sys_gpu),
            excluded_pairs=Molly.ineligible_pairs(eligible_gpu),
            special_pairs=Molly.true_pairs(special_gpu),
            dist_cutoff=dist_cutoff,
            array_type=AT,
        )
        @test nf_gpu_moved.eligible isa AT
        @test Molly.neighbor_matrix_on_gpu(nf_gpu_sparse.eligible)
        @test show_counts(nf_gpu_dense) == show_counts(nf_gpu_sparse)
        @test occursin("n_atoms = $(length(sys_gpu))", show_counts(nf_gpu_dense))
        for nf_gpu in (nf_gpu_dense, nf_gpu_moved, nf_gpu_sparse)
            neighbors_gpu = find_neighbors(sys_gpu, nf_gpu)
            @test length(neighbors_gpu) == gpu_neighbors_ref.n
            GPUArrays.allowscalar() do
                @test neighbors_gpu[10] isa Tuple{Int32, Int32, Bool}
            end
            @test identical_neighbors(neighbors_gpu, gpu_neighbors_ref)
        end
    end

    # Tests specific for the interface of CellListMapNeighborFinder, when
    # infinite boundaries are provided.
    nf = CellListMapNeighborFinder(n_atoms=100,
                                   dist_cutoff=0.6u"nm",
                                   boundary=CubicBoundary(SVector(Inf, Inf, Inf) .* u"nm"),
                                  )
    @test length(nf.clm_particlesystem.positions) == 0
    @test size(nf.clm_particlesystem.unitcell) == (3,3)
    @test first(nf.clm_particlesystem.unitcell) > 2 * 0.6u"nm"
    @test_throws ArgumentError CellListMapNeighborFinder(
        eligible=trues(100,100), 
        dist_cutoff=1.0u"nm",
        boundary=CubicBoundary(SVector(Inf, 100.0, 100.0)),
    )

    for AT in array_list_metal[2:end]
        @testset "GPU cell-list neighbor finder $AT" begin
            function gpu_cell_list_test_system(
                coords_cpu;
                output=:ragged,
                cutoff=1.0f0,
                max_neighbors=nothing,
                boundary=CubicBoundary(10.0f0),
                eligible=nothing,
                special=nothing,
            )
                n_atoms = length(coords_cpu)
                T = eltype(eltype(coords_cpu))

                atoms = to_device([
                    Molly.Atom(index=i, mass=one(T), charge=zero(T), σ=zero(T), ϵ=zero(T), λ=one(T))
                    for i in 1:n_atoms
                ], AT)

                # The lists are reused on the schedule of n_steps, which some of the tests
                #   rely on
                finder = GPUCellListNeighborFinder(
                    dist_cutoff=cutoff,
                    auto_update=false,
                    n_steps=10,
                    max_neighbors=max_neighbors,
                    output=output,
                    eligible=eligible,
                    special=special,
                )

                sys = System(
                    atoms=atoms,
                    coords=to_device(coords_cpu, AT),
                    boundary=boundary,
                    neighbor_finder=finder,
                    force_units=NoUnits,
                    energy_units=NoUnits,
                )

                return sys, finder
            end

            @testset "Ragged output" begin
                coords = [
                    SVector{3,Float32}(1.0, 2.0, 3.0),
                    SVector{3,Float32}(1.5, 2.0, 3.0),
                    SVector{3,Float32}(4.0, 2.0, 3.0),
                ]

                sys, _ = gpu_cell_list_test_system(coords)
                result = find_neighbors(sys)

                counts = Array(Molly.ragged_counts(result))
                matrix = Array(ragged_neighbors(result))

                @test counts == Int32[1, 1, 0]
                @test matrix[1:counts[1], 1] == Int32[2]
                @test matrix[1:counts[2], 2] == Int32[1]
                @test isempty(matrix[1:counts[3], 3])
                @test result.list === nothing
                @test result.state.max_neighbors == Int32(32)

                # Ragged output has no pairs to iterate over
                @test Molly.has_ragged_neighbors(result)
                @test_throws ArgumentError neighbor_pairs(result)
                @test_throws ArgumentError result[1]
            end

            if AT in array_list
                @testset "Float64 ragged output" begin
                    coords = [
                        SVector{3,Float64}(1.0, 2.0, 3.0),
                        SVector{3,Float64}(1.5, 2.0, 3.0),
                        SVector{3,Float64}(4.0, 2.0, 3.0),
                    ]

                    sys, _ = gpu_cell_list_test_system(
                        coords;
                        cutoff=1.0,
                        boundary=CubicBoundary(10.0),
                    )

                    result = find_neighbors(sys)

                    counts = Array(Molly.ragged_counts(result))
                    matrix = Array(ragged_neighbors(result))

                    @test eltype(result.state.x) === Float64
                    @test eltype(result.state.cell_x) === Float64
                    @test counts == Int32[1, 1, 0]
                    @test matrix[1:counts[1], 1] == Int32[2]
                    @test matrix[1:counts[2], 2] == Int32[1]
                    @test isempty(matrix[1:counts[3], 3])
                end
            end

            @testset "Geometric pair output" begin
                coords = [
                    SVector{3,Float32}(1.0, 2.0, 3.0),
                    SVector{3,Float32}(1.5, 2.0, 3.0),
                    SVector{3,Float32}(4.0, 2.0, 3.0),
                ]

                sys, _ = gpu_cell_list_test_system(
                    coords;
                    output=:geometric_pairs,
                )

                result = find_neighbors(sys)

                pairs = Array(neighbor_pairs(result))

                @test result.n == 1
                @test length(neighbor_pairs(result)) == length(result) == 1
                @test pairs == [(Int32(2), Int32(1), false)]
                # The ragged representation is there for every output mode
                @test Molly.has_ragged_neighbors(result)
                @test Array(Molly.ragged_counts(result)) == Int32[1, 1, 0]
            end

            @testset "Molly pair output" begin
                coords = [
                    SVector{3,Float32}(1.0, 2.0, 3.0),
                    SVector{3,Float32}(1.2, 2.0, 3.0),
                    SVector{3,Float32}(1.4, 2.0, 3.0),
                ]

                eligible = trues(3, 3)

                for atom_i in 1:3
                    eligible[atom_i, atom_i] = false
                end

                # Exclude pair 1-2.
                eligible[1, 2] = false
                eligible[2, 1] = false

                special = falses(3, 3)

                # Mark pair 1-3 as special.
                special[1, 3] = true
                special[3, 1] = true

                sys, _ = gpu_cell_list_test_system(
                    coords;
                    output=:molly_pairs,
                    eligible=to_device(eligible, AT),
                    special=to_device(special, AT),
                )

                result = find_neighbors(sys)

                pairs = sort(Array(result.list[1:result.n]))

                @test Array(Molly.ragged_counts(result)) == Int32[2, 2, 2]
                @test result.n == 2
                @test pairs == [
                    (Int32(3), Int32(1), true),
                    (Int32(3), Int32(2), false),
                ]
            end

            @testset "Periodic boundary" begin
                coords = [
                    SVector{3,Float32}(0.1, 2.0, 3.0),
                    SVector{3,Float32}(9.7, 2.0, 3.0),
                    SVector{3,Float32}(5.0, 2.0, 3.0),
                ]

                sys, _ = gpu_cell_list_test_system(
                    coords;
                    output=:geometric_pairs,
                    cutoff=0.5f0,
                )

                result = find_neighbors(sys)

                @test Array(Molly.ragged_counts(result)) == Int32[1, 1, 0]
                @test result.n == 1
                @test Array(result.list[1:1]) ==
                    [(Int32(2), Int32(1), false)]
            end

            @testset "Cell occupancy above warp size" begin
                n_atoms = 40

                coords = [
                    SVector{3,Float32}(
                        1.0f0 + Float32(i) * 0.001f0,
                        2.0f0,
                        3.0f0,
                    )
                    for i in 1:n_atoms
                ]

                sys, _ = gpu_cell_list_test_system(
                    coords;
                    output=:geometric_pairs,
                    cutoff=1.0f0,
                    max_neighbors=64,
                )

                result = find_neighbors(sys)

                @test Array(Molly.ragged_counts(result)) == fill(Int32(39), n_atoms)
                @test result.n == n_atoms * (n_atoms - 1) ÷ 2

                cell_counts = Array(result.state.cell_counts)
                expected_host_tiles = sum(
                    cld(Int(count), 32)
                    for count in cell_counts
                )

                @test result.state.n_host_tiles == expected_host_tiles
                @test result.state.n_host_tiles == 2

                n_host_tiles = result.state.n_host_tiles

                @test Array(
                    result.state.host_tile_starts[1:n_host_tiles],
                ) == Int32[0, 32]

                scheduled_cells = Array(
                    result.state.host_tile_cells[1:n_host_tiles],
                )

                @test length(unique(scheduled_cells)) == 1
            end

            @testset "State reuse" begin
                coords = [
                    SVector{3,Float32}(1.0, 2.0, 3.0),
                    SVector{3,Float32}(1.5, 2.0, 3.0),
                    SVector{3,Float32}(4.0, 2.0, 3.0),
                ]

                sys, finder = gpu_cell_list_test_system(
                    coords;
                    output=:geometric_pairs,
                )

                first_result = find_neighbors(sys)

                sys.coords .= to_device([
                    SVector{3,Float32}(1.0, 2.0, 3.0),
                    SVector{3,Float32}(6.0, 2.0, 3.0),
                    SVector{3,Float32}(4.0, 2.0, 3.0),
                ], AT)

                second_result = find_neighbors(
                    sys,
                    finder,
                    first_result,
                    1,
                    true,
                )

                @test Array(Molly.ragged_counts(second_result)) == Int32[0, 0, 0]
                @test second_result.n == 0
                @test second_result.state.x === first_result.state.x
                @test ragged_neighbors(second_result) === ragged_neighbors(first_result)
                @test Molly.ragged_counts(second_result) === Molly.ragged_counts(first_result)
                @test second_result.list === first_result.list

                cached_result = find_neighbors(
                    sys,
                    finder,
                    second_result,
                    2,
                    false,
                )

                @test cached_result === second_result
            end

            @testset "Neighbor capacity growth" begin
                coords = [
                    SVector{3,Float32}(1.0, 2.0, 3.0),
                    SVector{3,Float32}(1.1, 2.0, 3.0),
                    SVector{3,Float32}(1.2, 2.0, 3.0),
                ]

                # A capacity that is too small is grown rather than being an error
                for output in (:ragged, :geometric_pairs)
                    sys, _ = gpu_cell_list_test_system(
                        coords;
                        output=output,
                        cutoff=1.0f0,
                        max_neighbors=1,
                    )

                    result = find_neighbors(sys)

                    @test Array(Molly.ragged_counts(result)) == Int32[2, 2, 2]
                    @test result.state.max_neighbors >= 2
                    @test size(ragged_neighbors(result), 1) == result.state.max_neighbors

                    if output === :geometric_pairs
                        @test result.n == 3
                    end
                end
            end

            @testset "Matches DistanceNeighborFinder" begin
                Random.seed!(100)

                function canonical_pairs(nl)
                    pairs = Array(nl.list[1:nl.n])
                    return Set(
                        (min(i, j), max(i, j), special)
                        for (i, j, special) in pairs
                    )
                end

                # The third box has exactly three cells along an axis, where the
                #   3x3x3 stencil wraps around to cover every cell exactly once, and
                #   the last two are triclinic, the last one strongly skewed.
                # DistanceNeighborFinder uses the approximate minimum image of a
                #   TriclinicBoundary whereas the cell list finds the true one, so in
                #   principle the cell list can return extra pairs for a skewed box,
                #   which is the safe direction. The boxes here do not differ.
                for (n_atoms, boundary) in (
                            (300, CubicBoundary(4.0f0)),
                            (400, CubicBoundary(SVector(4.5f0, 3.2f0, 6.1f0))),
                            (200, CubicBoundary(3.0001f0)),
                            (300, TriclinicBoundary(SVector(
                                SVector{3,Float32}(4.0, 0.0, 0.0),
                                SVector{3,Float32}(0.4, 4.2, 0.0),
                                SVector{3,Float32}(0.3, 0.5, 4.4),
                            ))),
                            (300, TriclinicBoundary(SVector(
                                SVector{3,Float32}(5.0, 0.0, 0.0),
                                SVector{3,Float32}(2.0, 6.0, 0.0),
                                SVector{3,Float32}(3.0, 4.0, 7.0),
                            ))),
                        )
                    bv = (boundary isa TriclinicBoundary ? boundary.basis_vectors :
                          SVector(SVector{3,Float32}(boundary[1], 0, 0),
                                  SVector{3,Float32}(0, boundary[2], 0),
                                  SVector{3,Float32}(0, 0, boundary[3])))
                    coords = [
                        bv[1] * rand(Float32) + bv[2] * rand(Float32) + bv[3] * rand(Float32)
                        for _ in 1:n_atoms
                    ]

                    eligible = trues(n_atoms, n_atoms)
                    special = falses(n_atoms, n_atoms)
                    for i in 1:n_atoms
                        eligible[i, i] = false
                    end
                    for _ in 1:n_atoms
                        i, j = rand(1:n_atoms), rand(1:n_atoms)
                        k, l = rand(1:n_atoms), rand(1:n_atoms)
                        if i != j
                            eligible[i, j] = false
                            eligible[j, i] = false
                        end
                        if k != l
                            special[k, l] = true
                            special[l, k] = true
                        end
                    end

                    nf_ref = DistanceNeighborFinder(
                        eligible=to_device(eligible, AT),
                        special=to_device(special, AT),
                        dist_cutoff=nextfloat(1.0f0 +
                                             16 * eps(Float32) * opnorm(hcat(bv...), Inf)),
                    )

                    # Coordinates outside the box should give the same neighbors,
                    #   since they are wrapped during the search
                    shifts = (zero(bv[1]), bv[1] + bv[3], -2 .* bv[2])
                    for shift in shifts
                        sys, finder = gpu_cell_list_test_system(
                            [c .+ shift for c in coords];
                            output=:molly_pairs,
                            cutoff=1.0f0,
                            boundary=boundary,
                            eligible=to_device(eligible, AT),
                            special=to_device(special, AT),
                        )

                        result = find_neighbors(sys)
                        reference = find_neighbors(sys, nf_ref)

                        @test result.n == reference.n
                        @test canonical_pairs(result) == canonical_pairs(reference)
                    end
                end
            end

            @testset "Sparse exceptions" begin
                Random.seed!(104)

                # Dense masks are converted to sparse matrices and not kept
                n_small = 4
                eligible_small = trues(n_small, n_small)
                special_small = falses(n_small, n_small)
                for i in 1:n_small
                    eligible_small[i, i] = false
                end
                eligible_small[1, 2] = false
                eligible_small[2, 1] = false
                special_small[1, 3] = true
                special_small[3, 1] = true

                finder = GPUCellListNeighborFinder(
                    dist_cutoff=1.0f0,
                    eligible=to_device(eligible_small, AT),
                    special=to_device(special_small, AT),
                )

                @test finder.n_atoms == n_small
                @test finder.eligible isa SparsePairMatrix
                @test finder.special isa SparsePairMatrix
                @test Molly.neighbor_matrix_on_gpu(finder.eligible)
                @test Molly.n_listed_pairs(finder.eligible) == 1
                @test Molly.n_listed_pairs(finder.special) == 1

                eligible_rt, special_rt = Molly.neighbor_finder_masks(finder, n_small)

                @test eligible_rt == eligible_small
                @test special_rt == special_small

                # Constraint setup adds excluded pairs to an existing finder
                Molly.append_excluded_pairs!(finder, [(2, 4)])
                eligible_app, special_app = Molly.neighbor_finder_masks(finder, n_small)

                @test Molly.n_listed_pairs(finder.eligible) == 2
                @test !eligible_app[2, 4] && !eligible_app[4, 2]
                @test special_app == special_small

                # Atoms with more exceptions than are cached in registers take a
                #   different path in the kernels, so give some atoms many of both
                n_atoms = 200
                boundary = CubicBoundary(4.0f0)
                coords = [
                    SVector{3,Float32}(rand(Float32, 3) .* 4.0f0)
                    for _ in 1:n_atoms
                ]

                eligible = trues(n_atoms, n_atoms)
                special = falses(n_atoms, n_atoms)
                for i in 1:n_atoms
                    eligible[i, i] = false
                end
                for i in 1:n_atoms, j in 1:min(i - 1, 8)
                    eligible[i, j] = false
                    eligible[j, i] = false
                end
                for i in 1:n_atoms, j in 9:min(i - 1, 20)
                    special[i, j] = true
                    special[j, i] = true
                end

                sys, _ = gpu_cell_list_test_system(
                    coords;
                    output=:molly_pairs,
                    cutoff=1.0f0,
                    boundary=boundary,
                    eligible=to_device(eligible, AT),
                    special=to_device(special, AT),
                )

                nf_ref = DistanceNeighborFinder(
                    eligible=to_device(eligible, AT),
                    special=to_device(special, AT),
                    dist_cutoff=1.0f0,
                )

                result = find_neighbors(sys)
                reference = find_neighbors(sys, nf_ref)
                canonical(nl) = Set((min(i, j), max(i, j), sp)
                                    for (i, j, sp) in Array(nl.list[1:nl.n]))

                # The kernels compare against the partners before an atom, so some atoms
                #   need more of those than are cached
                function max_earlier_partners(m)
                    starts, partners = Array(m.starts), Array(m.partners)
                    return maximum(count(<(i), partners[starts[i]:(starts[i + 1] - 1)])
                                   for i in 1:(length(starts) - 1))
                end
                n_cached = Molly.N_CACHED_EXCEPTIONS
                @test max_earlier_partners(sys.neighbor_finder.eligible) > n_cached
                @test max_earlier_partners(sys.neighbor_finder.special) > n_cached
                @test result.n == reference.n
                @test canonical(result) == canonical(reference)

                # Sparse matrices are used as they are, including an eligible matrix that
                #   lists the pairs that can interact rather than the excluded ones
                excluded_pairs = Molly.ineligible_pairs(eligible)
                special_pairs = Molly.true_pairs(special)
                allowed_pairs = [(i, j) for i in 1:n_atoms for j in (i + 1):n_atoms
                                 if eligible[i, j] && rand() < 0.5]
                eligible_allowed = falses(n_atoms, n_atoms)
                for (i, j) in allowed_pairs
                    eligible_allowed[i, j] = true
                    eligible_allowed[j, i] = true
                end
                for (eligible_sparse, eligible_dense) in (
                            (SparsePairMatrix(n_atoms, excluded_pairs; listed=false,
                                              array_type=AT), eligible),
                            (SparsePairMatrix(n_atoms, allowed_pairs; listed=true,
                                              array_type=AT), eligible_allowed))
                    special_sparse = SparsePairMatrix(n_atoms, special_pairs; listed=true,
                                                      array_type=AT)
                    sys_sparse, finder_sparse = gpu_cell_list_test_system(
                        coords;
                        output=:molly_pairs,
                        cutoff=1.0f0,
                        boundary=boundary,
                        eligible=eligible_sparse,
                        special=special_sparse,
                    )
                    @test finder_sparse.eligible.listed == eligible_sparse.listed
                    nf_dense = DistanceNeighborFinder(
                        eligible=to_device(eligible_dense, AT),
                        special=to_device(special, AT),
                        dist_cutoff=1.0f0,
                    )
                    result_sparse = find_neighbors(sys_sparse)
                    reference_dense = find_neighbors(sys_sparse, nf_dense)
                    @test result_sparse.n == reference_dense.n
                    @test canonical(result_sparse) == canonical(reference_dense)
                end

                # The same pairs from the keyword arguments, with no special matrix
                finder_kw = GPUCellListNeighborFinder(
                    dist_cutoff=1.0f0,
                    output=:molly_pairs,
                    n_atoms=n_atoms,
                    excluded_pairs=excluded_pairs,
                    array_type=AT,
                )
                @test Molly.n_listed_pairs(finder_kw.special) == 0
                result_kw = find_neighbors(sys, finder_kw)
                @test result_kw.n == reference.n
                @test all(!sp for (_, _, sp) in Array(result_kw.list[1:result_kw.n]))

                # A large sparse matrix is not made dense on construction
                n_big = 200_000
                eligible_big = SparsePairMatrix(n_big, [(1, 2)]; listed=false, array_type=AT)
                finder_big = GPUCellListNeighborFinder(dist_cutoff=1.0f0,
                                                       eligible=eligible_big)
                @test (@allocated GPUCellListNeighborFinder(dist_cutoff=1.0f0,
                                                            eligible=eligible_big)) < 10^7
                @test size(finder_big.special) == (n_big, n_big)
            end

            @testset "Pairs without the per-atom matrix" begin
                Random.seed!(105)
                n_atoms = 400
                canonical_ragged(nl) = Set((min(i, j), max(i, j), sp)
                                           for (i, j, sp) in Array(nl.list[1:nl.n]))
                excluded = [(i, j) for i in 1:n_atoms for j in (i + 1):min(i + 6, n_atoms)]
                specials = [(i, i + 7) for i in 1:(n_atoms - 7)]
                eligible = SparsePairMatrix(n_atoms, excluded; listed=false, array_type=AT)
                special = SparsePairMatrix(n_atoms, specials; listed=true, array_type=AT)
                atoms = to_device([Molly.Atom(index=i, mass=1.0f0, charge=0.0f0, σ=0.0f0,
                                              ϵ=0.0f0, λ=1.0f0) for i in 1:n_atoms], AT)
                for boundary in (CubicBoundary(4.0f0), TriclinicBoundary(SVector(
                                    SVector{3,Float32}(4.0, 0.0, 0.0),
                                    SVector{3,Float32}(0.4, 4.2, 0.0),
                                    SVector{3,Float32}(0.3, 0.5, 4.4))))
                    bv = (boundary isa TriclinicBoundary ? boundary.basis_vectors :
                          SVector(SVector{3,Float32}(boundary[1], 0, 0),
                                  SVector{3,Float32}(0, boundary[2], 0),
                                  SVector{3,Float32}(0, 0, boundary[3])))
                    coords = to_device([bv[1] * rand(Float32) + bv[2] * rand(Float32) +
                                        bv[3] * rand(Float32) for _ in 1:n_atoms], AT)
                    for output in (:molly_pairs, :geometric_pairs)
                        lists = map((true, false)) do ragged
                            nf = GPUCellListNeighborFinder(dist_cutoff=1.0f0, output=output,
                                        ragged=ragged, eligible=eligible, special=special)
                            sys = System(atoms=atoms, coords=coords, boundary=boundary,
                                         neighbor_finder=nf, force_units=NoUnits,
                                         energy_units=NoUnits)
                            nl = find_neighbors(sys)
                            # A rebuild into the buffers of the previous list
                            nl_reused = find_neighbors(sys, nf, nl, 0, true)
                            return nl, nl_reused
                        end
                        (nl_ragged, _), (nl_pairs, nl_pairs_reused) = lists
                        @test Molly.has_ragged_neighbors(nl_ragged)
                        @test !Molly.has_ragged_neighbors(nl_pairs)
                        @test_throws ArgumentError ragged_neighbors(nl_pairs)
                        @test_throws ArgumentError Molly.ragged_counts(nl_pairs)
                        @test nl_pairs.n == nl_ragged.n > 0
                        @test canonical_ragged(nl_pairs) == canonical_ragged(nl_ragged)
                        @test canonical_ragged(nl_pairs_reused) == canonical_ragged(nl_ragged)
                        @test all(i > j for (i, j, _) in Array(nl_pairs.list[1:nl_pairs.n]))
                        @test any(sp for (_, _, sp) in Array(nl_pairs.list[1:nl_pairs.n])) ==
                                                            (output == :molly_pairs)
                    end
                end
                @test_throws ArgumentError GPUCellListNeighborFinder(dist_cutoff=1.0f0,
                                                        output=:ragged, ragged=false)
                @test occursin("ragged = false", sprint(show, GPUCellListNeighborFinder(
                                        dist_cutoff=1.0f0, output=:geometric_pairs,
                                        ragged=false)))
            end

            @testset "Triclinic boundary" begin
                Random.seed!(103)

                # The true minimum image over every neighboring box image
                function brute_force_pairs(coords, bv, cutoff)
                    pairs = Set{Tuple{Int32, Int32}}()
                    for i in eachindex(coords), j in 1:(i - 1)
                        min_sqdist = typemax(Float32)
                        for ox in -1:1, oy in -1:1, oz in -1:1
                            dr = (coords[j] + ox * bv[1] + oy * bv[2] + oz * bv[3]) -
                                 coords[i]
                            min_sqdist = min(min_sqdist, sum(abs2, dr))
                        end
                        if min_sqdist <= cutoff^2
                            push!(pairs, (Int32(j), Int32(i)))
                        end
                    end
                    return pairs
                end

                boundaries = (
                    TriclinicBoundary(SVector(
                        SVector{3,Float32}(4.0, 0.0, 0.0),
                        SVector{3,Float32}(0.4, 4.2, 0.0),
                        SVector{3,Float32}(0.3, 0.5, 4.4),
                    )),
                    TriclinicBoundary(SVector(
                        SVector{3,Float32}(5.0, 0.0, 0.0),
                        SVector{3,Float32}(2.0, 6.0, 0.0),
                        SVector{3,Float32}(3.0, 4.0, 7.0),
                    )),
                )

                for boundary in boundaries
                    bv = boundary.basis_vectors
                    n_atoms = 300
                    coords = [
                        bv[1] * rand(Float32) + bv[2] * rand(Float32) + bv[3] * rand(Float32)
                        for _ in 1:n_atoms
                    ]

                    # The cell grid is sized by the distance between opposite faces,
                    #   which is smaller than the basis vector length when skewed
                    widths = Molly.cell_list_box_widths(boundary)
                    @test all(widths .<= Molly.box_sides(boundary))

                    reference = brute_force_pairs(coords, bv, 1.0f0)

                    # Coordinates inside and outside the box should agree with it
                    for shift in (zero(bv[1]), 2 .* bv[1] - 3 .* bv[2] + bv[3])
                        sys, _ = gpu_cell_list_test_system(
                            [c .+ shift for c in coords];
                            output=:geometric_pairs,
                            cutoff=1.0f0,
                            boundary=boundary,
                        )

                        result = find_neighbors(sys)
                        pairs = Set(
                            (min(i, j), max(i, j))
                            for (i, j, _) in Array(result.list[1:result.n])
                        )

                        @test result.n == length(reference)
                        @test pairs == reference
                    end
                end
            end

            @testset "Box change" begin
                Random.seed!(101)
                n_atoms = 300
                boundary = CubicBoundary(4.0f0)
                coords = [
                    SVector{3,Float32}(rand(Float32, 3) .* 4.0f0)
                    for _ in 1:n_atoms
                ]

                sys, finder = gpu_cell_list_test_system(
                    coords;
                    output=:geometric_pairs,
                    cutoff=1.0f0,
                    boundary=boundary,
                )

                result = find_neighbors(sys)

                # A changed box only changes the cell grid, so the state and the
                #   buffers behind it are reused
                for scale in (1.05f0, 0.8f0, 1.3f0)
                    sys.boundary = CubicBoundary(4.0f0 * scale)
                    sys.coords .= to_device([c .* scale for c in coords], AT)

                    scaled = find_neighbors(sys, finder, result, 0, true)

                    @test scaled.state === result.state
                    @test Molly.ragged_counts(scaled) === Molly.ragged_counts(result)

                    reference_n = count(
                        norm(vector(c1 .* scale, c2 .* scale, sys.boundary)) <= 1.0f0
                        for (i, c1) in enumerate(coords)
                        for (j, c2) in enumerate(coords) if j < i
                    )

                    @test scaled.n == reference_n
                    result = scaled
                end
            end

            @testset "Automatic capacity estimate" begin
                Random.seed!(102)
                n_atoms = 2000
                boundary = CubicBoundary(4.0f0)
                coords = [
                    SVector{3,Float32}(rand(Float32, 3) .* 4.0f0)
                    for _ in 1:n_atoms
                ]

                sys, _ = gpu_cell_list_test_system(
                    coords;
                    output=:geometric_pairs,
                    cutoff=1.0f0,
                    boundary=boundary,
                )

                result = find_neighbors(sys)

                counts = Array(Molly.ragged_counts(result))

                @test maximum(counts) <= result.state.max_neighbors
                @test result.state.max_neighbors % 32 == 0
                @test result.n == sum(counts) ÷ 2
            end

            @testset "Boundary validation" begin
                coords = [
                    SVector{3,Float32}(0.5, 0.5, 0.5),
                    SVector{3,Float32}(1.0, 0.5, 0.5),
                ]

                small_sys, _ = gpu_cell_list_test_system(
                    coords;
                    cutoff=1.0f0,
                    boundary=CubicBoundary(2.5f0),
                )

                @test_throws ArgumentError find_neighbors(small_sys)

                infinite_sys, _ = gpu_cell_list_test_system(
                    coords;
                    cutoff=1.0f0,
                    boundary=CubicBoundary(Inf32),
                )

                @test_throws ArgumentError find_neighbors(infinite_sys)

                triclinic_sys, _ = gpu_cell_list_test_system(
                    coords;
                    cutoff=1.0f0,
                    boundary=TriclinicBoundary(SVector(
                        SVector{3,Float32}(10.0, 0.0, 0.0),
                        SVector{3,Float32}(0.5, 10.0, 0.0),
                        SVector{3,Float32}(0.0, 0.0, 10.0),
                    )),
                )

                @test Array(Molly.ragged_counts(find_neighbors(triclinic_sys))) == Int32[1, 1]

                # Skewing the box brings the faces closer together than three cells,
                #   even though every basis vector is more than three cutoffs long
                skewed_sys, _ = gpu_cell_list_test_system(
                    coords;
                    cutoff=1.0f0,
                    boundary=TriclinicBoundary(SVector(
                        SVector{3,Float32}(3.6, 0.0, 0.0),
                        SVector{3,Float32}(3.5, 3.6, 0.0),
                        SVector{3,Float32}(0.0, 0.0, 3.6),
                    )),
                )

                @test_throws ArgumentError find_neighbors(skewed_sys)
            end

            @testset "Finder validation" begin
                automatic_finder = GPUCellListNeighborFinder(
                    dist_cutoff=1.0f0,
                    output=:ragged,
                )

                explicit_finder = GPUCellListNeighborFinder(
                    dist_cutoff=1.0f0,
                    max_neighbors=96,
                    output=:ragged,
                )

                @test automatic_finder.max_neighbors === nothing
                @test explicit_finder.max_neighbors == 96

                @test_throws ArgumentError GPUCellListNeighborFinder(
                    dist_cutoff=0.0f0,
                )

                @test_throws ArgumentError GPUCellListNeighborFinder(
                    dist_cutoff=Inf32,
                )

                @test_throws ArgumentError GPUCellListNeighborFinder(
                    dist_cutoff=1.0f0,
                    n_steps=0,
                )

                @test_throws ArgumentError GPUCellListNeighborFinder(
                    dist_cutoff=1.0f0,
                    max_neighbors=0,
                )

                @test_throws ArgumentError GPUCellListNeighborFinder(
                    dist_cutoff=1.0f0,
                    output=:invalid,
                )

                @test_throws ArgumentError GPUCellListNeighborFinder(
                    dist_cutoff=1.0f0,
                    output=:molly_pairs,
                )

                @test_throws ArgumentError GPUCellListNeighborFinder(
                    dist_cutoff=1.0f0,
                    output=:molly_pairs,
                    eligible=trues(3, 3),
                )

                # The pairs have to end up on the device for the search kernels, so
                #   matrices on the CPU need array_type
                @test_throws ArgumentError GPUCellListNeighborFinder(
                    dist_cutoff=1.0f0,
                    output=:molly_pairs,
                    eligible=trues(3, 3),
                    special=falses(3, 3),
                )

                asymmetric = trues(3, 3)
                asymmetric[2, 1] = false
                @test_throws ArgumentError GPUCellListNeighborFinder(
                    dist_cutoff=1.0f0,
                    output=:molly_pairs,
                    eligible=to_device(asymmetric, AT),
                    special=to_device(falses(3, 3), AT),
                )

                @test occursin("output = ragged", sprint(show, automatic_finder))

                eligible_mask, special_mask = Molly.neighbor_finder_masks(
                    automatic_finder,
                    3,
                )

                @test !any(eligible_mask[i, i] for i in 1:3)
                @test !any(special_mask)

                # Ragged output has no pair list for the pairwise interactions
                @test_throws ArgumentError System(
                    atoms=to_device([Molly.Atom(index=i, mass=1.0f0, charge=0.0f0, σ=0.0f0,
                                                ϵ=0.0f0, λ=1.0f0) for i in 1:2], AT),
                    coords=to_device([
                        SVector{3,Float32}(1.0, 1.0, 1.0),
                        SVector{3,Float32}(2.0, 1.0, 1.0),
                    ], AT),
                    boundary=CubicBoundary(10.0f0),
                    pairwise_inters=(LennardJones(),),
                    neighbor_finder=automatic_finder,
                    force_units=NoUnits,
                    energy_units=NoUnits,
                )
            end
        end
    end
end

@testset "Ewald excluded pairs" begin
    # Reference implementation of Molly.find_excluded_pairs, which scans the masks
    #   64 entries at a time
    function ref_excluded_pairs(eligible, special)
        n_atoms = (isnothing(eligible) ? size(special, 1) : size(eligible, 1))
        eligible_ref = (isnothing(eligible) ? trues( n_atoms, n_atoms) : eligible)
        special_ref  = (isnothing(special ) ? falses(n_atoms, n_atoms) : special )
        return [(Int32(i), Int32(j)) for i in 1:n_atoms for j in (i + 1):n_atoms
                if !eligible_ref[i, j] || special_ref[i, j]]
    end

    Random.seed!(1234)
    @test Molly.find_excluded_pairs(nothing, nothing) == Tuple{Int32, Int32}[]
    for n_atoms in (1, 2, 8, 63, 64, 65, 127, 128, 129, 200)
        eligible = trues(n_atoms, n_atoms)
        special = falses(n_atoms, n_atoms)
        for _ in 1:(2 * n_atoms)
            i, j = rand(1:n_atoms), rand(1:n_atoms)
            eligible[i, j] = false
            special[rand(1:n_atoms), rand(1:n_atoms)] = true
        end
        @test Molly.find_excluded_pairs(eligible, special) ==
                    ref_excluded_pairs(eligible, special)
        @test Molly.find_excluded_pairs(eligible, nothing) ==
                    ref_excluded_pairs(eligible, nothing)
        @test Molly.find_excluded_pairs(nothing, special) ==
                    ref_excluded_pairs(nothing, special)
    end
end

@testset "GPUNeighborFinder sparse metadata" begin
    nf = GPUNeighborFinder(
        n_atoms=4,
        dist_cutoff=1.0,
        excluded_pairs=((1, 3), (4, 2)),
        special_pairs=((1, 4),),
        n_steps=5,
        array_type=Array,
    )
    @test nf.n_steps == 5
    @test nf.eligible.starts isa Vector{Int32}
    eligible, special = Molly.neighbor_finder_masks(nf)
    @test size(eligible) == (4, 4)
    @test size(special) == (4, 4)
    @test all(i -> !eligible[i, i], 1:4)
    @test !eligible[1, 3] && !eligible[3, 1]
    @test !eligible[2, 4] && !eligible[4, 2]
    @test special[1, 4] && special[4, 1]
    @test eligible[1, 2]
    nf_show = sprint(show, nf)
    @test occursin("n_atoms = 4", nf_show)
    @test occursin("n_excluded = 2", nf_show)
    @test occursin("n_special = 1", nf_show)
    @test occursin("n_steps = 5", nf_show)

    @test_throws ArgumentError GPUNeighborFinder(
        n_atoms=4,
        dist_cutoff=1.0,
        excluded_pairs=((0, 2),),
        array_type=Array,
    )
    @test_throws ArgumentError GPUNeighborFinder(
        n_atoms=4,
        dist_cutoff=1.0,
        special_pairs=((1, 5),),
        array_type=Array,
    )
    # array_type is required unless eligible is given on the GPU, and has to store Int32s
    @test_throws ArgumentError GPUNeighborFinder(
        n_atoms=4,
        dist_cutoff=1.0,
    )
    @test_throws ArgumentError GPUNeighborFinder(n_atoms=4, dist_cutoff=1.0, array_type=5)
    @test_throws ArgumentError GPUNeighborFinder(n_atoms=4, dist_cutoff=1.0,
                                                 array_type=Vector{Float32})
    @test_throws ArgumentError GPUNeighborFinder(eligible=trues(4, 4), dist_cutoff=1.0)

    @test_throws ArgumentError Molly.update_sparse_pairs!(nf, ((1, 2),), ((2, 5),))
    @test_throws ArgumentError Molly.append_excluded_pairs!(nf, ((3, 6),))
end

@testset "Sparse pair matrices" begin
    n_atoms = 6
    excluded_pairs = [(1, 2), (3, 2), (2, 1), (5, 6)]
    special_pairs = [(1, 3), (6, 4)]
    eligible = SparsePairMatrix(n_atoms, excluded_pairs; listed=false)
    special = SparsePairMatrix(n_atoms, special_pairs; listed=true)
    eligible_dense = trues(n_atoms, n_atoms)
    special_dense = falses(n_atoms, n_atoms)
    for i in 1:n_atoms
        eligible_dense[i, i] = false
    end
    for (i, j) in excluded_pairs
        eligible_dense[i, j] = eligible_dense[j, i] = false
    end
    for (i, j) in special_pairs
        special_dense[i, j] = special_dense[j, i] = true
    end

    @test size(eligible) == (n_atoms, n_atoms)
    @test eligible == eligible_dense
    @test special == special_dense
    @test issymmetric(eligible) && issymmetric(special)
    @test Molly.n_listed_pairs(eligible) == 3
    @test Molly.listed_pairs(eligible) == [(1, 2), (2, 3), (5, 6)]
    @test Molly.n_true_pairs(eligible) == Molly.n_true_pairs(eligible_dense) ==
                Molly.n_atoms_to_n_pairs(n_atoms) - 3
    @test Molly.n_true_pairs(special) == Molly.n_true_pairs(special_dense) == 2
    @test Molly.copy_to_bitmatrix(eligible) == eligible_dense
    @test zero(eligible) == falses(n_atoms, n_atoms)
    @test copy(special) == special_dense
    @test Molly.ineligible_pairs(eligible) == Molly.ineligible_pairs(eligible_dense)
    @test Molly.true_pairs(special) == Molly.true_pairs(special_dense)
    @test Molly.find_excluded_pairs(eligible, special) ==
                Molly.find_excluded_pairs(eligible_dense, special_dense)
    @test_throws ArgumentError SparsePairMatrix(n_atoms, [(1, 7)])

    # Only the listed pairs are eligible
    whitelist = SparsePairMatrix(n_atoms, [(1, 4), (2, 5)]; listed=false)
    whitelist.listed = true
    @test whitelist[1, 4] && whitelist[5, 2] && !whitelist[1, 2] && !whitelist[4, 4]
    @test Molly.ineligible_pairs(whitelist) == Molly.ineligible_pairs(BitMatrix(whitelist))
    @test Molly.n_true_pairs(whitelist) == Molly.n_true_pairs(BitMatrix(whitelist)) == 2
    sparse_el = Molly.sparse_eligible(whitelist, n_atoms, Vector{Int32})
    @test !sparse_el.listed && sparse_el == BitMatrix(whitelist)

    mat_add = copy(eligible)
    Molly.exclude_pairs!(mat_add, [(4, 1)])
    @test !mat_add[1, 4] && !mat_add[4, 1] && Molly.n_listed_pairs(mat_add) == 4
    Molly.exclude_pairs!(whitelist, [(4, 1)])
    @test !whitelist[1, 4] && whitelist[2, 5]

    # Sparse inputs give the same neighbors as dense ones for every neighbor finder
    ff = MolecularForceField(joinpath.(ff_dir, ["ff99SBildn.xml", "tip3p.xml"])...)
    sys = System(joinpath(data_dir, "6mrr_equil.pdb"), ff; dist_cutoff=1.0u"nm",
                 dist_buffer=0.0u"nm")
    @test sys.neighbor_finder.eligible isa SparsePairMatrix
    el_sparse, sp_sparse = sys.neighbor_finder.eligible, sys.neighbor_finder.special
    el_dense, sp_dense = Molly.neighbor_finder_masks(sys.neighbor_finder)

    sort_nbs(nl) = sort([(min(i, j), max(i, j), s) for (i, j, s) in nl.list[1:nl.n]])
    show_counts(nf) = join(split(sprint(show, nf), '\n')[2:end], '\n')

    for nf_type in (DistanceNeighborFinder, TreeNeighborFinder, CellListMapNeighborFinder)
        kwargs = (nf_type == CellListMapNeighborFinder ? (boundary=sys.boundary,) : ())
        nf_dense = nf_type(; eligible=el_dense, special=sp_dense, dist_cutoff=1.0u"nm",
                           kwargs...)
        nf_sparse = nf_type(; eligible=el_sparse, special=sp_sparse, dist_cutoff=1.0u"nm",
                            kwargs...)
        nf_pairs = nf_type(; n_atoms=length(sys), excluded_pairs=Molly.listed_pairs(el_sparse),
                           special_pairs=Molly.listed_pairs(sp_sparse), dist_cutoff=1.0u"nm",
                           kwargs...)
        nbs_dense = sort_nbs(find_neighbors(sys, nf_dense))
        @test count(nb -> nb[3], nbs_dense) > 0
        for nf in (nf_sparse, nf_pairs)
            @test sort_nbs(find_neighbors(sys, nf)) == nbs_dense
        end
        @test show_counts(nf_dense) == show_counts(nf_sparse) == show_counts(nf_pairs)
        @test occursin("n_atoms = $(length(sys))", show_counts(nf_dense))
        @test occursin("n_excluded = $(length(Molly.ineligible_pairs(el_sparse)))",
                       show_counts(nf_dense))
        @test occursin("n_special = $(length(Molly.true_pairs(sp_sparse)))",
                       show_counts(nf_dense))
    end
end

@testset "Dense neighbor matrix warning" begin
    # The threshold is lowered so that small matrices can be used
    check_dense(matrix, strictness) = Molly.check_dense_neighbor_matrix(
                                            matrix, "eligible", strictness; warn_n_atoms=10)
    @test_logs (:warn, r"dense eligible matrix") check_dense(trues(11, 11), :warn)
    @test_logs (:warn, r"dense eligible matrix") check_dense(ones(Bool, 11, 11), :warn)
    @test_throws ArgumentError check_dense(trues(11, 11), :error)
    @test_logs check_dense(trues(11, 11), :nowarn)
    @test_logs check_dense(trues(10, 10), :warn)
    # Sparse and lazy matrices do not take memory proportional to n_atoms^2
    @test_logs check_dense(SparsePairMatrix(11, (); listed=false), :warn)
    @test_logs check_dense(Molly.Fill(true, 11, 11), :warn)
    @test_logs check_dense(nothing, :warn)

    # Each neighbor finder checks the matrices it is given, this errors before the large
    #   matrix is checked for symmetry
    n_large = Molly.dense_matrix_warn_n_atoms + 1
    eligible_large = falses(n_large, n_large)
    @test_throws ArgumentError DistanceNeighborFinder(eligible=eligible_large,
                                                      dist_cutoff=1.0, strictness=:error)
    @test_throws ArgumentError TreeNeighborFinder(eligible=eligible_large,
                                                  dist_cutoff=1.0, strictness=:error)
    @test_throws ArgumentError CellListMapNeighborFinder(eligible=eligible_large,
                    dist_cutoff=1.0, boundary=CubicBoundary(10.0), strictness=:error)
    @test_throws ArgumentError GPUNeighborFinder(eligible=eligible_large, dist_cutoff=1.0,
                                                 array_type=Array, strictness=:error)
    @test_throws ArgumentError DistanceNeighborFinder(n_atoms=n_large,
                    special=eligible_large, dist_cutoff=1.0, strictness=:error)
    @test_throws ArgumentError DistanceNeighborFinder(n_atoms=10, dist_cutoff=1.0,
                                                      strictness=:wrong)
    # The sparse form does not warn however large the system is
    @test_logs DistanceNeighborFinder(n_atoms=n_large, dist_cutoff=1.0)
end

@testset "Replica System" begin
    n_atoms = 100
    boundary = CubicBoundary(2.0u"nm")
    temp = 298.0u"K"
    atom_mass = 10.0u"g/mol"

    atoms = [Atom(mass=atom_mass, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1") for i in 1:n_atoms]
    coords = place_atoms(n_atoms, boundary; min_dist=0.3u"nm")
    pairwise_inters = (LennardJones(),)
    n_replicas = 4

    eligible = trues(n_atoms, n_atoms)
    for i in 1:(n_atoms ÷ 2)
        eligible[i, i + (n_atoms ÷ 2)] = false
        eligible[i + (n_atoms ÷ 2), i] = false
    end

    neighbor_finder = DistanceNeighborFinder(
        eligible=eligible,
        n_steps=10,
        dist_cutoff=1.5u"nm",
    )

    # 1. Define the baseline system
    sys = System(
        atoms=atoms,
        coords=coords,
        boundary=boundary,
        pairwise_inters=pairwise_inters,
        neighbor_finder=neighbor_finder,
    )

    # 2. Build the array of ThermoStates required by the new ReplicaSystem constructor
    # We use a dummy integrator since it's required by ThermoState
    intg = VelocityVerlet(dt=0.002u"ps")
    thermo_states = [ThermoState(sys, intg; temperature=temp) for _ in 1:n_replicas]

    # The ensemble can be inferred from the integrator, with 1 bar nm^3 = 0.0602214 kJ/mol
    intg_npt = VelocityVerlet(dt=0.002u"ps", coupling=(AndersenThermostat(temp, 1.0u"ps"),
                              MonteCarloBarostat(1.0u"bar", temp, boundary)))
    intg_lang = Langevin(dt=0.002u"ps", temperature=temp, friction=1.0u"ps^-1")
    for ts in (ThermoState(sys, intg_npt), ThermoState(sys, intg_lang; pressure=1.0u"bar"))
        @test ts.beta ≈ thermo_states[1].beta ≈ 1 / (0.008314462618 * 298.0)
        @test ts.p ≈ 0.0602214076
    end

    # Initialize repsys via the generalized constructor
    repsys = ReplicaSystem(
        thermo_states,
        [copy(coords) for _ in 1:n_replicas]
    )

    # Test that the core unperturbed components were correctly absorbed by the AlchemicalPartition
    # and the state interaction arrays.
    @test repsys.partition.master_sys.atoms == sys.atoms
    for i in 1:n_replicas
        @test repsys.replica_boundaries[i] == sys.boundary
        @test repsys.state_pairwise_inters[i] == sys.pairwise_inters
    end

    # Test initialization with replica-system-owned loggers and extra data
    replica_loggers = [(temp=TemperatureLogger(10), coords=CoordinatesLogger(10)) for i in 1:n_replicas]

    repsys2 = ReplicaSystem(
        thermo_states,
        [copy(coords) for _ in 1:n_replicas];
        replica_loggers=replica_loggers,
        initial_step=12,
        data="test_data_repsys",
    )
    remd_sim = ReplicaExchangeMD(
        dt=0.002u"ps",
        exchange_time=0.02u"ps",
    )
    @test_throws MethodError ReplicaExchangeMD(
        dt=0.002u"ps",
        exchange_time=0.02u"ps";
        replica_loggers=replica_loggers,
    )
    @test_throws MethodError ReplicaExchangeMD(
        dt=0.002u"ps",
        exchange_time=0.02u"ps";
        exchange_logger=ReplicaExchangeLogger(Float64, n_replicas),
    )
    @test repsys.current_step == 0
    @test repsys2.current_step == 12
    @test_throws ArgumentError ReplicaSystem(
        thermo_states,
        [copy(coords) for _ in 1:n_replicas];
        initial_step=-1,
    )
    shared_writer = TrajectoryWriter(10, tempname() * ".dcd")
    @test_throws ArgumentError ReplicaSystem(
        thermo_states,
        [copy(coords) for _ in 1:n_replicas];
        replica_loggers=[(trj=shared_writer,) for _ in 1:n_replicas],
    )
    shared_path = tempname() * ".dcd"
    @test_throws ArgumentError ReplicaSystem(
        thermo_states,
        [copy(coords) for _ in 1:n_replicas];
        replica_loggers=[(trj=TrajectoryWriter(10, shared_path),) for _ in 1:n_replicas],
    )

    sys2 = System(
        atoms=atoms,
        coords=coords,
        boundary=boundary,
        pairwise_inters=pairwise_inters,
        neighbor_finder=neighbor_finder,
        loggers=(temp=TemperatureLogger(10), coords=CoordinatesLogger(10)),
        data="test_data_sys",
    )

    @test repsys2.data == "test_data_repsys"
    @test sys2.data == "test_data_sys"

    l2 = sys2.loggers
    nf2 = [getproperty(sys2.neighbor_finder, p) for p in propertynames(sys2.neighbor_finder)]
    
    # Loop over the isolated component arrays instead of repsys.replicas[i]
    for i in 1:n_replicas
        l1 = repsys2.replica_loggers[i]
        @test typeof(l1) == typeof(l2)
        @test propertynames(l1) == propertynames(l2)
        
        nf1 = [getproperty(repsys2.replica_neighbor_finders[i], p)
               for p in propertynames(repsys2.replica_neighbor_finders[i])]
        @test all(nf1 .== nf2)
    end
end

@testset "Invalid units" begin
    @test_throws MethodError random_velocity(10.0u"g/mol", 10u"K", Unitful.k)
    @test_throws MethodError random_velocity(10.0u"g", 10u"K", Unitful.k * Unitful.Na)

    # Incorrect units in boundary and coords
    b = CubicBoundary(10.0u"Å")
    atoms = [Atom(mass=1.0u"g/mol", σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1")]
    coords = place_atoms(1, b; min_dist=0.01u"nm")
    @test_throws ArgumentError System(atoms=atoms, coords=coords, boundary=b)

    # Incorrect just in boundary
    b_wrong = CubicBoundary(10.0u"Å")
    b_right = CubicBoundary(10.0u"nm")
    atoms = [Atom(mass=1.0u"g/mol", σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1")]
    coords = place_atoms(1, b_right; min_dist=0.01u"nm")
    @test_throws ArgumentError System(atoms=atoms, coords=coords, boundary=b_wrong)

    # Mixed units or other invalid units
    bad_velo = [random_velocity(1.0u"g/mol", 10u"K", Unitful.k * Unitful.Na) .* 2u"g"]
    @test_throws ArgumentError System(atoms=atoms, coords=coords, boundary=b_right,
                                      velocities=bad_velo)

    bad_coord = place_atoms(1, b_right; min_dist=0.01u"nm") .* u"ps"
    @test_throws ArgumentError System(atoms=atoms, coords=bad_coord, boundary=b_right)

    good_velo = [random_velocity(1.0u"g/mol", 10u"K", Unitful.k * Unitful.Na)]
    @test_throws ArgumentError System(atoms=atoms, coords=coords, boundary=b_right,
        velocities=good_velo, energy_units=NoUnits, force_units=NoUnits)

    # Inconsistent molar and non-molar quantities
    atoms = [Atom(mass=1.0u"g/mol", σ=0.3u"nm", ϵ=0.2u"kJ")]
    @test_throws ArgumentError System(atoms=atoms, coords=coords, boundary=b_right,
        velocities=good_velo, energy_units=u"kJ")
end

@testset "Invalid system setup" begin
    n_atoms = 10
    boundary = CubicBoundary(4.0u"nm")
    atoms = [Atom(mass=10.0u"g/mol", σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1") for _ in 1:n_atoms]
    coords = place_atoms(n_atoms, boundary; min_dist=0.3u"nm")

    # Coordinate dimensions have to match the boundary
    coords_2D = [SVector(c[1], c[2]) for c in coords]
    @test_throws ArgumentError System(atoms=atoms, coords=coords_2D, boundary=boundary)
    @test_throws ArgumentError System(atoms=atoms, coords=coords,
                                      boundary=RectangularBoundary(4.0u"nm"))
    vels_2D = [SVector(0.0, 0.0)u"nm * ps^-1" for _ in 1:n_atoms]
    @test_throws ArgumentError System(atoms=atoms, coords=coords, boundary=boundary,
                                      velocities=vels_2D)

    # Mixing float types is reported
    coords_f32 = [Float32.(ustrip_vec(c)) * u"nm" for c in coords]
    @test_throws ErrorException System(atoms=atoms, coords=coords_f32, boundary=boundary,
                                       strictness=:error)
    @test_throws ErrorException System(atoms=atoms, coords=coords, boundary=boundary,
                                       float_type=Float32, strictness=:error)
    sys_f32 = System(atoms=atoms, coords=coords_f32, boundary=boundary, strictness=:nowarn)
    @test float_type(sys_f32) == Float64 # Read from the boundary

    # Atoms should be concretely typed
    @test_throws ErrorException System(atoms=Any[atoms...], coords=coords, boundary=boundary,
                                       strictness=:error)

    # The eligible/special matrices should match the number of atoms and the device
    nf_wrong_size = DistanceNeighborFinder(eligible=trues(n_atoms + 1, n_atoms + 1),
                                           dist_cutoff=1.0u"nm")
    @test_throws ArgumentError System(atoms=atoms, coords=coords, boundary=boundary,
                    pairwise_inters=(LennardJones(),),
                    neighbor_finder=nf_wrong_size)

    # A neighbor finder cutoff smaller than the interaction cutoff misses pairs
    nf_small = DistanceNeighborFinder(eligible=trues(n_atoms, n_atoms), dist_cutoff=0.5u"nm")
    @test_throws ErrorException System(atoms=atoms, coords=coords, boundary=boundary,
                    pairwise_inters=(LennardJones(cutoff=DistanceCutoff(1.0u"nm")),),
                    neighbor_finder=nf_small, strictness=:error)

    # An interaction cutoff more than half the box breaks the minimum image convention
    @test_throws ErrorException System(atoms=atoms, coords=coords, boundary=boundary,
                    pairwise_inters=(LennardJones(cutoff=DistanceCutoff(2.5u"nm"),
                                                  use_neighbors=false),),
                    strictness=:error)

    # Specific interaction lists should refer to atoms in the system
    bond = HarmonicBond(k=100.0u"kJ * mol^-1 * nm^-2", r0=0.1u"nm")
    il_bad = InteractionList2Atoms([1, n_atoms + 5], [2, 3], [bond, bond])
    @test_throws ArgumentError System(atoms=atoms, coords=coords, boundary=boundary,
                                      specific_inter_lists=(il_bad,))

    # A valid system with all of the above set correctly
    sys = System(atoms=atoms, coords=coords, boundary=boundary,
                 pairwise_inters=(LennardJones(cutoff=DistanceCutoff(1.0u"nm")),),
                 neighbor_finder=DistanceNeighborFinder(eligible=trues(n_atoms, n_atoms),
                                                        dist_cutoff=1.2u"nm"),
                 specific_inter_lists=(InteractionList2Atoms([1], [2], [bond]),),
                 strictness=:error)
    @test length(sys) == n_atoms
end

@testset "Invalid force field files" begin
    ff_dir_tmp = mktempdir()
    function write_ff(name, body)
        fp = joinpath(ff_dir_tmp, name)
        open(fp, "w") do io
            println(io, "<ForceField>")
            println(io, body)
            println(io, "</ForceField>")
        end
        return fp
    end

    types_block = """
     <AtomTypes>
      <Type name="AR" class="Ar" element="Ar" mass="39.948"/>
     </AtomTypes>"""
    nb_block = """
     <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
      <Atom type="AR" charge="0.0" sigma="0.34" epsilon="0.996"/>
     </NonbondedForce>"""

    # Valid file
    fp_ok = write_ff("ok.xml", types_block * """
     <Residues>
      <Residue name="ARG1">
       <Atom name="AR" type="AR" charge="0.0"/>
      </Residue>
     </Residues>""" * nb_block)
    ff = MolecularForceField(fp_ok)
    @test length(ff.atom_types) == 1
    @test length(ff.residues) == 1

    # Missing file
    @test_throws ArgumentError MolecularForceField(joinpath(ff_dir_tmp, "nope.xml"))

    # Missing required attribute
    fp = write_ff("no_mass.xml", """
     <AtomTypes>
      <Type name="AR" class="Ar" element="Ar"/>
     </AtomTypes>""")
    @test_throws Molly.ForceFieldXMLError MolecularForceField(fp)

    # Attribute that cannot be parsed
    fp = write_ff("bad_mass.xml", """
     <AtomTypes>
      <Type name="AR" class="Ar" element="Ar" mass="heavy"/>
     </AtomTypes>""")
    @test_throws Molly.ForceFieldXMLError MolecularForceField(fp)

    # Residue template referring to an unknown atom type
    fp = write_ff("bad_type.xml", types_block * """
     <Residues>
      <Residue name="ARG1">
       <Atom name="AR" type="ARR" charge="0.0"/>
      </Residue>
     </Residues>""" * nb_block)
    @test_throws Molly.ForceFieldXMLError MolecularForceField(fp)

    # Atom types have to come before the residue templates that use them
    fp_types = write_ff("types_only.xml", types_block * nb_block)
    fp_res = write_ff("res_only.xml", """
     <Residues>
      <Residue name="ARG1">
       <Atom name="AR" type="AR" charge="0.0"/>
      </Residue>
     </Residues>""")
    @test length(MolecularForceField(fp_types, fp_res).residues) == 1
    @test_throws Molly.ForceFieldXMLError MolecularForceField(fp_res, fp_types)

    # Duplicate atom names in a residue template
    fp = write_ff("dup_atom.xml", types_block * """
     <Residues>
      <Residue name="ARG1">
       <Atom name="AR" type="AR" charge="0.0"/>
       <Atom name="AR" type="AR" charge="0.0"/>
      </Residue>
     </Residues>""" * nb_block)
    @test_throws Molly.ForceFieldXMLError MolecularForceField(fp)

    # Duplicate residue templates
    fp = write_ff("dup_res.xml", types_block * """
     <Residues>
      <Residue name="ARG1">
       <Atom name="AR" type="AR" charge="0.0"/>
      </Residue>
      <Residue name="ARG1">
       <Atom name="AR2" type="AR" charge="1.0"/>
      </Residue>
     </Residues>""" * nb_block)
    @test_throws Molly.ForceFieldXMLError MolecularForceField(fp)

    # Bond in a residue template referring to an unknown atom name
    fp = write_ff("bad_bond.xml", types_block * """
     <Residues>
      <Residue name="ARG1">
       <Atom name="AR" type="AR" charge="0.0"/>
       <Bond atomName1="AR" atomName2="ZZ"/>
      </Residue>
     </Residues>""" * nb_block)
    @test_throws Molly.ForceFieldXMLError MolecularForceField(fp)

    # Both an atom type and an atom class given for the same atom
    fp = write_ff("type_class.xml", types_block * """
     <HarmonicBondForce>
      <Bond type1="AR" class1="Ar" type2="AR" k="100.0" length="0.1"/>
     </HarmonicBondForce>""" * nb_block)
    @test_throws Molly.ForceFieldXMLError MolecularForceField(fp)

    # Atom type with no non-bonded parameters
    fp = write_ff("no_nb.xml", types_block)
    @test_throws Molly.ForceFieldXMLError MolecularForceField(fp)

    # 1-4 scaling factors given in different files have to agree to within a tolerance,
    #   and the first one read is used
    fp_scale_1 = write_ff("scale_1.xml", types_block * """
     <NonbondedForce coulomb14scale="0.8333333333333334" lj14scale="0.5">
      <Atom type="AR" charge="0.0" sigma="0.34" epsilon="0.996"/>
     </NonbondedForce>""")
    fp_scale_2 = write_ff("scale_2.xml", """
     <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
     </NonbondedForce>""")
    fp_scale_3 = write_ff("scale_3.xml", """
     <NonbondedForce coulomb14scale="0.5" lj14scale="0.5">
     </NonbondedForce>""")
    @test MolecularForceField(fp_scale_1, fp_scale_2).weight_14_coulomb == 0.8333333333333334
    @test_throws Molly.ForceFieldXMLError MolecularForceField(fp_scale_1, fp_scale_3)

    # A residue template with a higher override level replaces one with a lower level
    fp = write_ff("override.xml", """
     <AtomTypes>
      <Type name="AR" class="Ar" element="Ar" mass="39.948"/>
      <Type name="AR2" class="Ar2" element="Ar" mass="39.948"/>
     </AtomTypes>
     <Residues>
      <Residue name="ARG1">
       <Atom name="AR" type="AR" charge="0.0"/>
      </Residue>
      <Residue name="ARG1" override="2">
       <Atom name="AR" type="AR2" charge="1.0"/>
      </Residue>
     </Residues>
     <NonbondedForce coulomb14scale="0.833333" lj14scale="0.5">
      <Atom type="AR" charge="0.0" sigma="0.34" epsilon="0.996"/>
      <Atom type="AR2" charge="1.0" sigma="0.34" epsilon="0.996"/>
     </NonbondedForce>""")
    ff_override = MolecularForceField(fp)
    @test ff_override.residues["ARG1"].types == ["AR2"]
end

@testset "Invalid system setup from file" begin
    ff = MolecularForceField(joinpath.(ff_dir, ["ff99SBildn.xml", "tip3p.xml"])...)
    water_fp = joinpath(data_dir, "water_3mol_cubic.pdb")

    # Neighbor list cutoff has to fit twice in the box for the cell list finder
    @test_throws ArgumentError System(water_fp, ff)
    sys = System(water_fp, ff; dist_cutoff=0.5u"nm")
    @test length(sys) == 9

    @test_throws ArgumentError System(water_fp, ff; dist_cutoff=0.5u"nm",
                                      implicit_solvent=SetupImplicitSolventOBC(dist_cutoff=-0.1u"nm"))
    @test_throws ArgumentError System(water_fp, ff; dist_cutoff=0.5u"nm",
                                      nonbonded_method=SetupPME(mesh_dims=(3, 3, 3)))
    @test_throws MethodError   System(water_fp, ff; dist_cutoff=0.5u"nm",
                                      neighbor_finder_type=Int)

    # Nothing, rather than the default nothing, gives a system with no neighbor finder
    sys_nonf = System(water_fp, ff; dist_cutoff=0.5u"nm", neighbor_finder_type=Nothing,
                      strictness=:nowarn)
    @test isnothing(sys_nonf.neighbor_finder)
    @test isnothing(find_neighbors(sys_nonf))
    @test !any(use_neighbors, sys_nonf.pairwise_inters)
    @test_throws ErrorException System(water_fp, ff; dist_cutoff=0.5u"nm",
                                       neighbor_finder_type=Nothing, strictness=:error)

    # Residues that do not match a template give a diagnostic message
    missing_h_fp = joinpath(mktempdir(), "water_missing_h.pdb")
    open(missing_h_fp, "w") do out
        for line in eachline(water_fp)
            startswith(line, "HETATM  279") || println(out, line)
        end
    end
    @test_throws Molly.MissingResidueTemplateError System(missing_h_fp, ff; dist_cutoff=0.5u"nm")

    # Constraint topologies that the constraint algorithms do not support
    protein_fp = joinpath(data_dir, "6mrr_nowater.pdb")
    @test_throws ArgumentError System(protein_fp, ff; boundary=CubicBoundary(10.0u"nm"),
                                      constraints=:hangles)
    @test_throws ArgumentError System(protein_fp, ff; boundary=CubicBoundary(10.0u"nm"),
                                      constraints=:allbonds,
                                      constraint_algorithm=SetupSHAKE_RATTLE())
    sys = System(water_fp, ff; dist_cutoff=0.5u"nm", constraints=:hangles)
    @test length(sys.constraints) == 1
end

@testset "AtomsBase conversion" begin
    ab_sys_1 = make_test_system().system
    # Update values to be something that works with Molly
    ab_sys_2 = AtomsBase.AbstractSystem(
        ab_sys_1;
        cell_vectors = [[1.54732, 0.0      , 0.0],
                        [0.0    , 1.4654985, 0.0],
                        [0.0    , 0.0      , Inf]]u"Å",
    )
    # Suppress origin warning
    @suppress_err begin
        molly_sys = System(ab_sys_2; energy_units=u"kJ", force_units=u"kJ/Å")
        test_approx_eq(ab_sys_2, molly_sys; common_only=true)
    end
end

@testset "AtomsCalculators" begin
    ab_sys = AtomsBase.AbstractSystem(
        make_test_system().system;
        cell_vectors = [[1.54732, 0.0      , 0.0      ],
                        [0.0    , 1.4654985, 0.0      ],
                        [0.0    , 0.0      , 1.7928950]]u"Å",
    )
    coul = Coulomb(coulomb_const=2.307e-21u"kJ*Å", use_neighbors=false)
    calc = MollyCalculator(pairwise_inters=(coul,), force_units=u"kJ/Å", energy_units=u"kJ")

    # Suppress origin warning
    @suppress_err begin
        pe = AtomsCalculators.potential_energy(ab_sys, calc)
        @test unit(pe) == u"kJ"
        fs = AtomsCalculators.forces(ab_sys, calc)
        @test length(fs) == length(ab_sys)
        @test unit(fs[1][1]) == u"kJ/Å"
        zfs = AtomsCalculators.zero_forces(ab_sys, calc)
        @test zfs == fill(SVector(0.0, 0.0, 0.0)u"kJ/Å", length(ab_sys))

        AtomsCalculators.Testing.test_potential_energy(ab_sys, calc)
        AtomsCalculators.Testing.test_forces(ab_sys, calc)
    end

    # The allocating methods generated for a general interaction give forces like those of
    #   the system, since the interaction has no units of its own
    mb_sys = System(
        atoms=[Atom(mass=1.0u"g/mol") for _ in 1:2],
        coords=[SVector(-0.5, 1.5)u"nm", SVector(0.6, 0.0)u"nm"],
        boundary=RectangularBoundary(Inf*u"nm"),
        general_inters=(MullerBrown(),),
    )
    mb = only(mb_sys.general_inters)
    fs_mb = forces(mb_sys)
    for fs_ac in (AtomsCalculators.forces(mb_sys, mb),
                  AtomsCalculators.calculate(AtomsCalculators.Forces(), mb_sys, mb).forces,
                  AtomsCalculators.energy_forces(mb_sys, mb).forces)
        @test typeof(fs_ac) == typeof(fs_mb)
        @test all(isapprox.(fs_ac, fs_mb))
    end
end

@testset "Virtual sites" begin
    @test_throws ArgumentError TwoParticleAverageSite(3, 1, 2, 0.6, 0.5, 0.0)
    @test_throws ArgumentError ThreeParticleAverageSite(7, 4, 5, 6, 0.3, 0.3, 0.5, 0.0)

    for AT in array_list
        for units in (false, true)
            if units
                LU, MU, EU, FU = u"nm", u"g/mol", u"kJ * mol^-1", u"kJ * mol^-1 * nm^-1"
                TU, AU = u"K", u"nm * ps^-2" 
            else
                LU, MU, EU, FU, TU, AU = NoUnits, NoUnits, NoUnits, NoUnits, NoUnits, NoUnits
            end
            vs_flags_cpu = BitVector([0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1])
            vs_flags = to_device(vs_flags_cpu, AT)
            atom_masses = map(x -> (x ? 0.0 : 10.0), vs_flags) .* MU
            atoms = to_device([Atom(mass=m, σ=(0.1 * LU), ϵ=(0.2 * EU))
                               for m in from_device(atom_masses)], AT)
            coords = to_device([
                SVector(2.0, 2.0, 2.0),
                SVector(2.0, 2.0, 2.2),
                SVector(1.0, 1.0, 1.0),
                SVector(3.0, 3.0, 3.0),
                SVector(3.0, 3.0, 3.2),
                SVector(3.0, 3.2, 3.0),
                SVector(1.0, 1.0, 1.0),
                SVector(4.0, 4.0, 4.0),
                SVector(4.0, 4.0, 4.2),
                SVector(4.0, 4.2, 4.0),
                SVector(1.0, 1.0, 1.0),
                SVector(1.0, 1.0, 1.0),
                SVector(1.0, 1.0, 1.0),
            ] * LU, AT)
            boundary = CubicBoundary(7.0 * LU)
            virtual_sites = to_device([
                TwoParticleAverageSite(3, 1, 2, 0.6, 0.4, 0.0 / LU),
                ThreeParticleAverageSite(7, 4, 5, 6, 0.2, 0.3, 0.5, 0.0 / LU),
                OutOfPlaneSite(11, 8, 9, 10, 0.4, 0.4, 0.2 / LU),
                TwoParticleAverageSite(12, 10, 9, 0.7, 0.3, 0.0 / LU),
                OneParticleSite(13, 1, 0.0 / LU),
            ], AT)
            pis = (LennardJones(),)
            eligible = trues(length(atoms), length(atoms))
            eligible[1, 13] = false # Exclude OneParticleSite interaction
            eligible[13, 1] = false
            neighbor_finder = DistanceNeighborFinder(
                eligible=to_device(eligible, AT),
                dist_cutoff=(Inf * LU),
            )
            sys = System(
                atoms=atoms,
                coords=coords,
                boundary=boundary,
                pairwise_inters=pis,
                virtual_sites=virtual_sites,
                neighbor_finder=neighbor_finder,
                force_units=FU,
                energy_units=EU,
            )

            @test Molly.setup_virtual_sites(virtual_sites, atom_masses, (), AT, 3) == vs_flags
            place_virtual_sites!(sys)
            coords_true = to_device([
                SVector(2.0  , 2.0 , 2.0 ),
                SVector(2.0  , 2.0 , 2.2 ),
                SVector(2.0  , 2.0 , 2.08),
                SVector(3.0  , 3.0 , 3.0 ),
                SVector(3.0  , 3.0 , 3.2 ),
                SVector(3.0  , 3.2 , 3.0 ),
                SVector(3.0  , 3.1 , 3.06),
                SVector(4.0  , 4.0 , 4.0 ),
                SVector(4.0  , 4.0 , 4.2 ),
                SVector(4.0  , 4.2 , 4.0 ),
                SVector(3.992, 4.08, 4.08),
                SVector(4.0  , 4.14, 4.06),
                SVector(2.0  , 2.0 , 2.0 ),
            ] * LU, AT)
            @test maximum(norm, sys.coords .- coords_true) < (1e-10 * LU)

            @test potential_energy(sys) ≈ 185.333147311272 * EU
            fs = forces(sys)
            fs_true = to_device([
                SVector(4.611761937893023e-7, 4.906537782904418e-7, -1210.4977981858422),
                SVector(3.5996188665978023e-7, 3.8229594592330597e-7, 1210.4977989810347),
                SVector(0.0, 0.0, 0.0),
                SVector(-6.445195615508081e-8, 3.123019089071148, 1.5599118330103774),
                SVector(1.979742462338753e-7, 0.4272878566213397, -1.9871993654901958),
                SVector(2.3186678157441692e-7, -3.550306641128726, 0.427287910775211),
                SVector(0.0, 0.0, 0.0),
                SVector(-3.776342791805831e-7, -6239.653288137336, 1866.7884395029387),
                SVector(-3.6302617445471697e-7, -3179.267013548073, 1312.478572952326),
                SVector(-4.4586704461835325e-7, 9418.920300507896, -3179.2670136287525),
                SVector(0.0, 0.0, 0.0),
                SVector(0.0, 0.0, 0.0),
                SVector(0.0, 0.0, 0.0),
            ] * FU, AT)
            @test maximum(norm, fs .- fs_true) < (1e-9 * FU)
            @test norm(sum(fs)) < (1e-10 * FU)

            accels = Molly.calc_accels.(fs, atom_masses)
            accels_true = to_device([
                SVector(4.611761937893023e-8, 4.906537782904419e-8, -121.04977981858443),
                SVector(3.599618866597804e-8, 3.822959459233061e-8, 121.04977989810368),
                SVector(0.0, 0.0, 0.0),
                SVector(-6.445195615508091e-9, 0.3123019089071146, 0.15599118330103764),
                SVector(1.979742462338754e-8, 0.04272878566213397, -0.1987199365490195),
                SVector(2.31866781574417e-8, -0.35503066411287243, 0.0427287910775211),
                SVector(0.0, 0.0, 0.0),
                SVector(-3.776338241001653e-8, -623.9653288137338, 186.67884395029404),
                SVector(-3.6302640182839244e-8, -317.92670135480785, 131.24785729523273),
                SVector(-4.4586704461835323e-8, 941.8920300507904, -317.9267013628754),
                SVector(0.0, 0.0, 0.0),
                SVector(0.0, 0.0, 0.0),
                SVector(0.0, 0.0, 0.0),
            ] * AU, AT)
            @test maximum(norm, accels .- accels_true) < (1e-10 * AU)

            random_velocities!(sys, 300.0 * TU)
            @test all(map((v, f) -> (f ? iszero(v) : !iszero(v)), sys.velocities, vs_flags))

            non_vss = [Molly.pick_non_virtual_site(sys) for _ in 1:10]
            @test all(i -> !vs_flags_cpu[i] || !(i in non_vss), eachindex(sys))
        end
    end
end

@testset "Local coordinates virtual site" begin
    wo, wx, wy = (1.0, 0.0, 0.0), (1.0, -1.0, 0.0), (0.0, -1.0, 1.0)
    p_coli = SVector(0.164, 0.0, 0.0)
    @test_throws ArgumentError LocalCoordinatesSite(4, 1, 2, 3, (1.0, 0.1, 0.0), wx, wy, p_coli)
    @test_throws ArgumentError LocalCoordinatesSite(4, 1, 2, 3, wo, (1.0, -0.5, 0.0), wy, p_coli)
    @test_throws ArgumentError LocalCoordinatesSite(4, 1, 2, 3, wo, wx, (0.0, 0.0, 1.0), p_coli)

    # 1 Cl, 2 C, 3 C (the frame), 4 the site, 5 a charged probe. The frame atoms and the site are
    #   excluded from each other as they would be in a molecule, so the numbers are not dominated by
    #   a clashing Lennard-Jones pair. The reference values are from OpenMM for the same
    #   LocalCoordinatesSite, see claude_fe/scripts/claude_test_localcoords_openmm.py; OpenMM leaves
    #   the force of a site in place after distributing it, where Molly zeroes it, so the reference
    #   force and acceleration of the site are zero here
    site_defs = ((wo, wx, wy, p_coli),                                       # a CHARMM lone pair
                 ((0.5, 0.3, 0.2), (1.0, -0.5, -0.5), wy,                    # all three axes in use
                  SVector(0.05, 0.03, -0.02)))

    for AT in array_list, units in (false, true), (n, (wo_s, wx_s, wy_s, p)) in enumerate(site_defs)
        if units
            LU, MU, EU, FU, CU, AU = u"nm", u"g/mol", u"kJ * mol^-1", u"kJ * mol^-1 * nm^-1",
                                     u"q", u"nm * ps^-2"
        else
            LU, MU, EU, FU, CU, AU = NoUnits, NoUnits, NoUnits, NoUnits, NoUnits, NoUnits
        end
        masses = [35.45, 12.011, 12.011, 0.0, 12.011]
        charges = [-0.187, -0.05, -0.1, 0.05, 0.6]
        atom_masses = to_device(masses * MU, AT)
        atoms = to_device([Atom(mass=(masses[i] * MU), charge=(charges[i] * CU), σ=(0.3 * LU),
                                ϵ=((i == 4 ? 0.0 : 0.5) * EU)) for i in 1:5], AT)
        eligible = trues(5, 5)
        for i in 1:4, j in 1:4 # the frame atoms and the site do not interact
            eligible[i, j] = false
        end
        sys = System(
            atoms=atoms,
            coords=to_device([SVector(1.4387, 1.2, 1.2), SVector(1.27, 1.21, 1.19),
                              SVector(1.21, 1.34, 1.16), SVector(0.0, 0.0, 0.0),
                              SVector(1.8, 1.5, 1.35)] * LU, AT),
            boundary=CubicBoundary(5.0 * LU),
            pairwise_inters=(LennardJones(),
                             Coulomb(coulomb_const=(138.93545764498467 * EU * LU / CU^2))),
            virtual_sites=to_device(
                [LocalCoordinatesSite(4, 1, 2, 3, wo_s, wx_s, wy_s, p * LU)], AT),
            neighbor_finder=DistanceNeighborFinder(eligible=to_device(eligible, AT),
                                                  dist_cutoff=(Inf * LU)),
            force_units=FU,
            energy_units=EU,
        )
        @test only(from_device(sys.virtual_sites)).type == 5
        @test Molly.setup_virtual_sites(sys.virtual_sites, atom_masses, (), AT, 3) ==
              to_device(BitVector([0, 0, 0, 1, 0]), AT)

        place_virtual_sites!(sys)
        if n == 1
        coords_true = to_device([
            SVector(1.4387, 1.2, 1.2),
            SVector(1.27, 1.21, 1.19),
            SVector(1.21, 1.34, 1.16),
            SVector(1.6021267658902019, 1.1903125805637105, 1.2096874194362894),
            SVector(1.8, 1.5, 1.35),
        ] * LU, AT)
        fs_true = to_device([
            SVector(33.51980355091106, -2.771480452196368, 1.673093742693272),
            SVector(9.99643693755027, 26.332535216115925, 11.36398428945213),
            SVector(18.9272823675432, 5.1328223369608645, 6.095226525141035),
            SVector(0.0, 0.0, 0.0),
            SVector(-62.44352285600451, -28.69387710088042, -19.132304557286435),
        ] * FU, AT)
        accels_true = to_device([
            SVector(0.9455515811258407, -0.07817998454714718, 0.047195874264972404),
            SVector(0.8322734940929373, 2.1923682637678734, 0.9461314036676489),
            SVector(1.5758290206929648, 0.42734346323876987, 0.50747036259604),
            SVector(0.0, 0.0, 0.0),
            SVector(-5.19886128182537, -2.3889665390792127, -1.5928985560974471),
        ] * AU, AT)
        E_true = -40.8576806132775 * EU
        else
        coords_true = to_device([
            SVector(1.4387, 1.2, 1.2),
            SVector(1.27, 1.21, 1.19),
            SVector(1.21, 1.34, 1.16),
            SVector(1.4007295987388828, 1.2367910763992112, 1.1700715588273738),
            SVector(1.8, 1.5, 1.35),
        ] * LU, AT)
        fs_true = to_device([
            SVector(41.31536600272594, 33.512688792377425, 12.92309196856777),
            SVector(5.44575709898284, 4.474724236660739, 7.1942570393572245),
            SVector(16.75497551838575, 3.686334129404019, 3.000003433282341),
            SVector(0.0, 0.0, 0.0),
            SVector(-63.51609862009453, -41.67374715844218, -23.117352441207334),
        ] * FU, AT)
        accels_true = to_device([
            SVector(1.1654546122066554, 0.9453508827186861, 0.36454420221629813),
            SVector(0.4533974772277779, 0.37255218022319037, 0.5989723619479831),
            SVector(1.3949692380639205, 0.3069131737077695, 0.2497713290552278),
            SVector(0.0, 0.0, 0.0),
            SVector(-5.288160737665018, -3.469631767416717, -1.924681745167541),
        ] * AU, AT)
        E_true = -43.2957221691371 * EU
        end
        @test maximum(norm, from_device(sys.coords) .- from_device(coords_true)) < (1e-10 * LU)
        @test isapprox(potential_energy(sys), E_true; atol=(1e-9 * EU))

        fs = forces(sys)
        @test maximum(norm, from_device(fs) .- from_device(fs_true)) < (1e-9 * FU)
        @test iszero(from_device(fs)[4]) # distributed onto the frame atoms
        @test norm(sum(from_device(fs))) < (1e-10 * FU)

        accels = Molly.calc_accels.(fs, atom_masses)
        @test maximum(norm, from_device(accels) .- from_device(accels_true)) < (1e-10 * AU)
    end
end

@testset "Virtual site 1-4 pairs" begin
    # A virtual site shares the exclusions and the 1-4 pairs of its first atom
    ff = MolecularForceField(
        joinpath(ff_dir, "gaff.xml"),
        joinpath(ff_dir, "testing", "ethanol_vsite.xml"),
    )
    for AT in array_list
        sys = System(joinpath(data_dir, "ethanol_vsite.pdb"), ff; array_type=AT,
                     float_type=Float64, nonbonded_method=NoCutoff(), strictness=:nowarn)
        if AT == Array
            special, eligible = sys.neighbor_finder.special, sys.neighbor_finder.eligible
            @test [j for j in 1:9 if special[10, j]] == [4, 5, 6]
            @test [j for j in 1:9 if eligible[10, j]] == [4, 5, 6]
        end
        # Match to OpenMM
        @test isapprox(potential_energy(sys), -1.198394851713553u"kJ * mol^-1";
                       atol=1e-8u"kJ * mol^-1")
        @test isapprox(potential_energy(sys; specific_inter_lists=()),
                       -9.680706225998881u"kJ * mol^-1"; atol=1e-8u"kJ * mol^-1")
    end
end

@testset "Virtual sites in parallel" begin
    # Molecules of three atoms that define a virtual site of each type, so that the sites
    #   share atoms and their forces are distributed in groups, see `virtual_site_groups`
    n_mols = 400
    n_per_mol = 8
    n_atoms = n_per_mol * n_mols
    rng = Xoshiro(1)
    boundary = CubicBoundary(6.0u"nm")
    coords = SVector{3, typeof(1.0u"nm")}[]
    virtual_sites = []
    for mi in 1:n_mols
        r1 = SVector{3}(rand(rng, 3) .* 6.0)u"nm"
        r2 = r1 + SVector(0.1, 0.02, 0.0)u"nm"
        r3 = r1 + SVector(-0.01, 0.1, 0.03)u"nm"
        append!(coords, [r1, r2, r3, r1, r1, r1, r1, r1])
        i = n_per_mol * (mi - 1)
        append!(virtual_sites, [
            ThreeParticleAverageSite(i + 4, i + 1, i + 2, i + 3, 0.6, 0.2, 0.2, 0.0u"nm^-1"),
            OutOfPlaneSite(i + 5, i + 1, i + 2, i + 3, 0.3, 0.4, 2.0u"nm^-1"),
            TwoParticleAverageSite(i + 6, i + 1, i + 3, 0.7, 0.3, 0.0u"nm^-1"),
            OneParticleSite(i + 7, i + 2, 0.0u"nm^-1"),
            LocalCoordinatesSite(i + 8, i + 1, i + 2, i + 3, (1.0, 0.0, 0.0), (-1.0, 1.0, 0.0),
                                 (-1.0, 0.0, 1.0), SVector(0.02, 0.03, 0.01)u"nm"),
        ])
    end
    virtual_sites = [virtual_sites...]
    @test isconcretetype(eltype(virtual_sites))
    is_vs = [mod1(i, n_per_mol) > 3 for i in 1:n_atoms]
    atoms = [Atom(mass=(is_vs[i] ? 0.0 : 10.0)u"g/mol") for i in 1:n_atoms]

    # The sites of a molecule share atoms, apart from the two-particle and one-particle sites
    groups = Molly.virtual_site_groups(virtual_sites, n_atoms)
    n_groups = length(groups.group_starts) - 1
    @test n_groups == 4
    @test sort(groups.order) == eachindex(virtual_sites)
    for g in 1:n_groups
        group_inds = groups.order[groups.group_starts[g]:(groups.group_starts[g + 1] - 1)]
        group_atoms = Int[]
        for vs in virtual_sites[group_inds]
            append!(group_atoms, (vs.atom_1, vs.atom_2, vs.atom_3)[1:Molly.n_virtual_site_atoms(vs)])
        end
        @test allunique(group_atoms)
    end

    fs_start = [SVector{3}(randn(rng, 3))u"kJ * mol^-1 * nm^-1" for _ in 1:n_atoms]
    coords_ref, fs_ref = nothing, nothing
    for AT in array_list, n_threads in n_threads_list
        AT != Array && n_threads > 1 && continue
        sys = System(
            atoms=to_device(atoms, AT),
            coords=to_device(coords, AT),
            boundary=boundary,
            virtual_sites=to_device(virtual_sites, AT),
        )
        place_virtual_sites!(sys; n_threads=n_threads)
        buffers = Molly.init_buffers!(sys, n_threads)
        fs = to_device(fs_start, AT)
        Molly.distribute_forces!(fs, sys, buffers; n_threads=n_threads)
        coords_out, fs_out = from_device(sys.coords), from_device(fs)
        if isnothing(coords_ref)
            coords_ref, fs_ref = coords_out, fs_out
            @test all(iszero, fs_out[is_vs])
            # Moving the forces onto the atoms that define the sites keeps the total force
            @test norm(sum(fs_out) - sum(fs_start)) < 1e-9u"kJ * mol^-1 * nm^-1"
        else
            @test maximum(norm.(coords_out .- coords_ref)) < 1e-12u"nm"
            @test maximum(norm.(fs_out .- fs_ref)) < 1e-9u"kJ * mol^-1 * nm^-1"
        end
    end
end
