using Molly: ProlateFunction, prolate_eval, prolate_fourier, prolate_shape, ProlateSplit,
             ProlateFourier, ProlateWindow, split_g, split_h, window_w_dw, fourier_ĉ_dĉ, esp_params,
             esp_aliasing_error, esp_width

@testset "Prolate functions" begin
    # Table 2 of Liang et al. 2026: tolerance, shape and window width
    table_2 = [(1e-3, 9.5392, 5), (5e-4, 10.290, 5), (1e-4, 12.024, 6), (5e-5, 12.762, 7),
               (1e-5, 14.471, 8)]
    for (ε, c, P) in table_2
        @test isapprox(prolate_shape(ε), c; rtol=5e-4)
        # The parameters take the values of the table
        @test Molly.esp_shape(ε) == c
        @test Molly.esp_shape(Float32(ε)) == c
        @test esp_width(ε) == P
    end
    # Below the table, 2 more grid points per decade
    @test esp_width(1e-6) == 10
    @test esp_width(1e-7) == 12
    @test esp_width(1e-8) == 14

    for c in (5.0, 10.29, 20.0)
        ψ = ProlateFunction(c)
        @test ψ(0.0) ≈ 1
        # Eigenfunction of the band-limited Fourier transform
        @test maximum(x -> abs(prolate_fourier(ψ, c * x)[1] - ψ.λ * ψ(x)), 0:0.05:1) < 1e-13
        # λ → √(2π / c) for large c
        @test isapprox(ψ.λ, sqrt(2π / c); rtol=1e-3)
        h = 1e-6
        for x in (0.1, 0.5, 0.9)
            val, der, int = prolate_eval(ψ, x)
            @test isapprox(der, (ψ(x + h) - ψ(x - h)) / 2h; atol=1e-8)
            xs, ws = Molly.gauss_legendre(60)
            @test isapprox(int, sum(w * (x / 2) * ψ(x / 2 * (t + 1)) for (t, w) in zip(xs, ws));
                           atol=1e-14)
            ω = 3.7
            @test isapprox(prolate_fourier(ψ, ω)[2],
                           (prolate_fourier(ψ, ω + h)[1] - prolate_fourier(ψ, ω - h)[1]) / 2h;
                           atol=1e-8)
        end
    end

    for ε in (5e-4, 1e-5), T in (Float32, Float64)
        c = prolate_shape(ε)
        ψ = ProlateFunction(c)
        C0 = prolate_eval(ψ, 1.0)[3]
        s = ProlateSplit(ψ, T)
        f = ProlateFourier(ψ, 2c, T)
        w = ProlateWindow(esp_width(ε), Molly.esp_window_shape(esp_width(ε)), T)
        ψw = ProlateFunction(w.c)
        tol = (T == Float32 ? 2e-6 : 1e-12)
        @test s isa ProlateSplit{T}
        # a(1) = 1, so that the short range part vanishes at the cutoff, and ĉ(0) = 1
        @test split_g(s, one(T)) ≈ 1 atol=tol
        @test fourier_ĉ_dĉ(f, zero(T))[1] ≈ 1 atol=tol
        @test s.χ0 ≈ ψ(0.0) / C0
        @test fourier_ĉ_dĉ(f, zero(T))[2] ≈ -s.m2 / 2 atol=tol
        for t in range(0, 1; length=101)
            g = split_g(s, T(t)^2)
            @test isapprox(t * g, prolate_eval(ψ, t)[3] / C0; atol=tol)
            @test isapprox(split_h(s, T(t)^2) + g, ψ(t) / C0; atol=tol)
            ww, dw = window_w_dw(w, T(2t - 1))
            @test isapprox(ww, ψw(2t - 1); atol=tol)
            # The window is evaluated in powers of y, which loses some digits of w' in Float64
            @test isapprox(dw, prolate_eval(ψw, 2t - 1)[2]; atol=(T == Float32 ? 10 * tol : 1e-9))
        end
        for ω in range(0, 2c; length=101)
            @test isapprox(fourier_ĉ_dĉ(f, T(ω)^2)[1], prolate_fourier(ψ, ω)[1] / (2C0);
                           atol=tol)
        end
    end

    # Mesh for the 6mrr box at the default tolerance
    box_6mrr = CubicBoundary(5.676, 5.663, 6.296)
    p = esp_params(5e-4, 0.9, box_6mrr)
    @test p.width == 5
    @test all(n -> 20 <= n <= 30, p.mesh_dims)
    @test esp_aliasing_error(p.c, p.c_window, p.width, p.mesh_dims, box_6mrr, 0.9) <= 5e-4
    @test_throws ArgumentError esp_params(1e-5, 0.9, box_6mrr; width=4)
    @test_logs (:warn, r"spurious self-forces") esp_params(5e-4, 0.9, box_6mrr;
                                                           mesh_dims=(64, 64, 64))
end

# The exact spectral sum of ESP, with no mesh, against Ewald summation
@testset "Prolate split against Ewald" begin
    ke = 138.935458
    rc = 0.9
    sides = SVector(2.1, 2.2, 2.3)
    boundary = CubicBoundary(sides...)
    V = prod(sides)
    rng = Xoshiro(10)
    n_atoms = 30
    coords = [SVector{3}(rand(rng, 3) .* sides) for _ in 1:n_atoms]

    function esp_reference(qs, ε)
        c = prolate_shape(ε)
        ψ = ProlateFunction(c)
        s = ProlateSplit(ψ, Float64)
        ω_cut = 2c # ĉ is far below ε beyond this
        f = ProlateFourier(ψ, ω_cut, Float64)
        E = 0.0
        Fs = [zero(SVector{3, Float64}) for _ in 1:n_atoms]
        for i in 1:n_atoms, j in (i + 1):n_atoms
            dr = vector(coords[j], coords[i], boundary)
            r = norm(dr)
            r < rc || continue
            t = r / rc
            g = split_g(s, t^2)
            χ = split_h(s, t^2) + g
            E += ke * qs[i] * qs[j] * (1 - t * g) / r
            F = ke * qs[i] * qs[j] * ((1 - t * g) + t * χ) / r^3 * dr
            Fs[i] += F
            Fs[j] -= F
        end
        kmax = ceil.(Int, ω_cut .* sides ./ (2π * rc))
        for kx in -kmax[1]:kmax[1], ky in -kmax[2]:kmax[2], kz in -kmax[3]:kmax[3]
            kx == ky == kz == 0 && continue
            k̃ = SVector(kx, ky, kz) ./ sides
            ω = 2π * rc * norm(k̃)
            ω < ω_cut || continue
            w = ke * fourier_ĉ_dĉ(f, ω^2)[1] / (2π * V * sum(abs2, k̃))
            ξ = 2π * k̃
            ρ = sum(qs[j] * cis(dot(ξ, coords[j])) for j in 1:n_atoms)
            E += w * abs2(ρ)
            for i in 1:n_atoms
                Fs[i] += 2 * w * qs[i] * imag(cis(dot(ξ, coords[i])) * conj(ρ)) * ξ
            end
        end
        E -= ke * s.χ0 / (2 * rc) * sum(abs2, qs)
        E -= π * ke * rc^2 * s.m2 * sum(qs)^2 / V
        return E, Fs
    end

    for charged in (false, true)
        qs = [rand(rng) - 0.5 for _ in 1:n_atoms]
        if !charged
            qs .-= sum(qs) / n_atoms
        end
        atoms = [Atom(charge=q, mass=1.0) for q in qs]
        sys = System(atoms=atoms, coords=coords, boundary=boundary,
                     pairwise_inters=(CoulombEwald(dist_cutoff=rc, error_tol=1e-12,
                                      coulomb_const=ke, use_neighbors=false,
                                      approximate_erfc=false),),
                     general_inters=(Ewald(rc; error_tol=1e-12, coulomb_const=ke),),
                     energy_units=NoUnits, force_units=NoUnits)
        E_ref = potential_energy(sys)
        F_ref = forces(sys)
        F_scale = sqrt(sum(sum(abs2, f) for f in F_ref) / n_atoms)
        for ε in (1e-6, 1e-9)
            E, Fs = esp_reference(qs, ε)
            @test isapprox(E, E_ref; atol=10ε * abs(E_ref))
            @test maximum(norm.(Fs .- F_ref)) < 10ε * F_scale
        end
    end
end

@testset "ESP" begin
    ke = 138.935458
    rc = 0.9
    sides = SVector(2.1, 2.2, 2.3)
    boundary = CubicBoundary(sides...)
    rng = Xoshiro(11)
    n_atoms = 30
    coords = [SVector{3}(rand(rng, 3) .* sides) for _ in 1:n_atoms]
    qs = [rand(rng) - 0.5 for _ in 1:n_atoms]
    atoms = [Atom(charge=q, mass=1.0) for q in qs]
    sys_ref = System(atoms=atoms, coords=coords, boundary=boundary,
                     pairwise_inters=(CoulombEwald(dist_cutoff=rc, error_tol=1e-12,
                                      coulomb_const=ke, use_neighbors=false,
                                      approximate_erfc=false),),
                     general_inters=(Ewald(rc; error_tol=1e-12, coulomb_const=ke),),
                     energy_units=NoUnits, force_units=NoUnits)
    E_ref = potential_energy(sys_ref)
    F_ref = forces(sys_ref)
    F_norm = sqrt(sum(sum(abs2, f) for f in F_ref))

    # Float32 rounding limits the force error to about 5e-6
    atoms32 = [Atom(charge=0.5f0, mass=1.0f0), Atom(charge=-0.5f0, mass=1.0f0)]
    @test_logs (:warn, r"Float32") match_mode=:any ESP(0.9f0, atoms32,
                    CubicBoundary(2.1f0, 2.2f0, 2.3f0); error_tol=1e-6, n_threads=1)

    # Float32 does not reach 1e-7
    for AT in array_list, T in (Float64, Float32), tol in (1e-3, 1e-5, 1e-7)
        T == Float32 && tol < 1e-6 && continue
        sys = System(
            atoms=to_device([Atom(charge=T(q), mass=one(T)) for q in qs], AT),
            coords=to_device([SVector{3, T}(c) for c in coords], AT),
            boundary=CubicBoundary(T.(sides)...),
            pairwise_inters=(CoulombProlate(dist_cutoff=T(rc), error_tol=T(tol),
                                            coulomb_const=T(ke), use_neighbors=false),),
            general_inters=(ESP(T(rc), to_device([Atom(charge=T(q), mass=one(T)) for q in qs], AT),
                                CubicBoundary(T.(sides)...); error_tol=tol,
                                coulomb_const=T(ke), n_threads=1),),
            energy_units=NoUnits,
            force_units=NoUnits,
        )
        esp = sys.general_inters[1]
        @test all(<=(16), esp.mesh_dims)
        E = potential_energy(sys; n_threads=1)
        F = from_device(forces(sys; n_threads=1))
        @test abs(E - E_ref) < tol * abs(E_ref)
        @test sqrt(sum(sum(abs2, Float64.(F[i]) .- F_ref[i]) for i in 1:n_atoms)) < tol * F_norm
        # Another order of the atoms for the tiled spreading on the GPU
        if AT <: AbstractGPUArray
            F_mesh = from_device(AtomsCalculators.forces(sys, esp; n_threads=1))
            rev = (reorder_seq=to_device(Int32.(n_atoms:-1:1), AT), step_n_preprocessed=0)
            F_rev = from_device(AtomsCalculators.forces(sys, esp; n_threads=1, buffers=rev))
            @test sqrt(sum(sum(abs2, F_rev[i] .- F_mesh[i]) for i in 1:n_atoms)) <
                  (T == Float32 ? 1e-5 : 1e-7) * F_norm
            # The tiled spreading relies on the convolution zeroing the charge grid, also in
            #   a call for the energy only
            @test all(iszero, from_device(esp.charge_grid))
            @test potential_energy(sys; n_threads=1) ≈ E rtol=1e-5
            @test all(iszero, from_device(esp.charge_grid))
            F_again = from_device(AtomsCalculators.forces(sys, esp; n_threads=1, buffers=rev))
            @test sqrt(sum(sum(abs2, F_again[i] .- F_rev[i]) for i in 1:n_atoms)) <
                  (T == Float32 ? 1e-6 : 1e-12) * F_norm
        end
    end

    # Pair, exclusion and mesh terms together, set up from a file
    for AT in array_list
        sys_pme = System(joinpath(data_dir, "6mrr_equil.pdb"),
                         MolecularForceField(joinpath.(ff_dir, ["ff99SBildn.xml", "tip3p.xml"])...; units=false);
                         array_type=AT, nonbonded_method=SetupPME(error_tol=1e-5),
                         units=false)
        sys_esp = System(joinpath(data_dir, "6mrr_equil.pdb"),
                         MolecularForceField(joinpath.(ff_dir, ["ff99SBildn.xml", "tip3p.xml"])...; units=false);
                         array_type=AT, nonbonded_method=SetupESP(error_tol=1e-4),
                         units=false)
        @test any(i -> i isa CoulombProlate, sys_esp.pairwise_inters)
        @test any(l -> l isa InteractionList2Atoms && eltype(l.inters) == ProlateExclusion,
                  sys_esp.specific_inter_lists)
        F_pme = from_device(forces(sys_pme))
        F_esp = from_device(forces(sys_esp))
        @test sqrt(sum(sum(abs2, F_esp[i] .- F_pme[i]) for i in eachindex(F_pme)) /
                   sum(sum(abs2, f) for f in F_pme)) < 1e-4
        @test isapprox(potential_energy(sys_esp), potential_energy(sys_pme); rtol=1e-5)

        # ESP spreads in the atom order of the tiled pairwise kernels once there is one
        if AT <: AbstractGPUArray
            esp = only(filter(g -> g isa ESP, collect(values(sys_esp.general_inters))))
            rel_diff(F, G) = sqrt(sum(sum(abs2, F[i] .- G[i]) for i in eachindex(G)) /
                                  sum(sum(abs2, g) for g in G))
            buffers = Molly.init_buffers!(sys_esp, 1)
            @test isnothing(Molly.tiled_atom_order(buffers))
            fs = Molly.zero_forces(sys_esp)
            Molly.forces!(fs, sys_esp, find_neighbors(sys_esp), 0, buffers, Val(false))
            @test rel_diff(from_device(fs), F_esp) < 1e-5
            @test sort(from_device(Molly.tiled_atom_order(buffers))) == 1:length(sys_esp)
            F_order = from_device(AtomsCalculators.forces(sys_esp, esp; buffers=buffers))
            F_identity = from_device(AtomsCalculators.forces(sys_esp, esp))
            @test rel_diff(F_order, F_identity) < 1e-5
            # Rebuilds of the order during a simulation, where ESP runs alongside the pairwise
            #   kernels
            sys_sim, sys_sim_pme = deepcopy(sys_esp), deepcopy(sys_pme)
            simulate!(sys_sim, VelocityVerlet(dt=0.0005), 20)
            simulate!(sys_sim_pme, VelocityVerlet(dt=0.0005), 20)
            @test isapprox(potential_energy(sys_sim), potential_energy(sys_sim_pme); rtol=1e-4)
        end
    end

    # The virial is minus the strain derivative of the energy
    q_vir = qs .- sum(qs) / n_atoms
    atoms_vir = [Atom(charge=q, mass=1.0) for q in q_vir]
    pw_vir = CoulombProlate(dist_cutoff=rc, error_tol=1e-5, coulomb_const=ke, use_neighbors=false)
    esp_vir = ESP(rc, atoms_vir, boundary; error_tol=1e-5, coulomb_const=ke, n_threads=1)
    strained(s) = System(atoms=atoms_vir, coords=[c .* s for c in coords],
                         boundary=CubicBoundary((sides .* s)...), pairwise_inters=(pw_vir,),
                         general_inters=(esp_vir,), energy_units=NoUnits, force_units=NoUnits)
    W = virial(strained(SVector(1.0, 1.0, 1.0)); n_threads=1)
    δ = 1e-6
    for d in 1:3
        e = SVector(ntuple(i -> i == d ? δ : 0.0, 3))
        dE = (potential_energy(strained(1 .+ e); n_threads=1) -
              potential_energy(strained(1 .- e); n_threads=1)) / 2δ
        @test isapprox(W[d, d], -dE; rtol=1e-6)
    end

    # Converting a system to another float type or device gives the system built directly
    #   from the same values, which are those of the Float32 system
    function esp_system(T, AT)
        atoms_T = to_device([Atom(charge=T(Float32(q)), mass=one(T)) for q in qs], AT)
        boundary_T = CubicBoundary(T.(Float32.(sides))...)
        rc_T, ke_T, tol = T(Float32(rc)), T(Float32(ke)), Float64(Float32(1e-4))
        return System(
            atoms=atoms_T,
            coords=to_device([SVector{3, T}(Float32.(c)) for c in coords], AT),
            boundary=boundary_T,
            pairwise_inters=(CoulombProlate(dist_cutoff=rc_T, error_tol=tol, coulomb_const=ke_T,
                                            use_neighbors=false),),
            general_inters=(ESP(rc_T, atoms_T, boundary_T; error_tol=tol, coulomb_const=ke_T,
                                n_threads=1),),
            energy_units=NoUnits,
            force_units=NoUnits,
        )
    end
    sys_32 = esp_system(Float32, Array)
    for AT in array_list, T in (Float64, Float32)
        sys_conv = System(sys_32; float_type=T, array_type=AT)
        sys_native = esp_system(T, AT)
        @test sys_conv.general_inters[1].mesh_dims == sys_native.general_inters[1].mesh_dims
        @test sys_conv.pairwise_inters[1].split == sys_native.pairwise_inters[1].split
        F_conv = from_device(forces(sys_conv; n_threads=1))
        F_native = from_device(forces(sys_native; n_threads=1))
        @test sqrt(sum(sum(abs2, F_conv[i] .- F_native[i]) for i in 1:n_atoms)) <
              (T == Float32 ? 1e-6 : 1e-12) * F_norm
    end
end

@testset "ESP tiled spreading on small meshes" begin
    # On a mesh not much larger than the window, the reference point of a block, the offset
    #   from it and the position in the window can sum to more than one mesh length. The
    #   tiled kernel runs here on the CPU backend of KernelAbstractions, into a grid with room
    #   past the mesh that has to stay empty, and is compared with the general path.
    T = Float32
    for (n, P, L) in ((8, 8, 2.0), (10, 8, 2.4), (12, 10, 2.4))
        boundary = CubicBoundary(T(L))
        rng = Xoshiro(5)
        n_atoms = 400
        coords = [SVector{3}(rand(rng, T, 3) .* T(L)) for _ in 1:n_atoms]
        atoms = [Atom(charge=T(iseven(i) ? 1 : -1), mass=one(T)) for i in 1:n_atoms]
        esp = ESP(T(0.9), atoms, boundary; width=P, mesh_dims=(n, n, n), error_tol=1e-3,
                  n_threads=1)
        recip_box = Molly.invert_box_vectors(boundary)
        grid = zeros(T, n^3 + 4 * n^2)
        Molly.spread_charge_tiled!(grid, nothing, esp.mesh_dims, P, atoms, esp.scheduler,
                                   Val(T), esp.window, coords, recip_box; q_max=1.0,
                                   n_threads=64, n_atoms_block=128)
        @test all(iszero, grid[(n^3 + 1):end])
        ref = zeros(T, n, n, n)
        gi, gf = similar(esp.grid_indices), similar(esp.grid_fractions)
        θ, dθ = similar(esp.weights_θ), similar(esp.weights_dθ)
        Molly.grid_placement!(gi, gf, coords, recip_box, esp.mesh_dims, 1)
        Molly.update_weights!(θ, dθ, gf, esp.window, P, 1)
        Molly.spread_charge!(ref, nothing, gi, θ, esp.mesh_dims, P, atoms, esp.scheduler, 1)
        @test maximum(abs, grid[1:(n^3)] .- vec(ref)) < 1e-4 * maximum(abs, ref)
    end
end

@testset "ESP usage" begin
    ke = 138.935458
    rc = 0.9
    rng = Xoshiro(12)
    n_atoms = 30
    qs = [rand(rng) - 0.5 for _ in 1:n_atoms]
    atoms = [Atom(charge=q, mass=1.0) for q in qs]
    rel(F, F_ref) = sqrt(sum(sum(abs2, F[i] .- F_ref[i]) for i in eachindex(F_ref)) /
                         sum(sum(abs2, f) for f in F_ref))
    function esp_system(boundary, coords, AT=Array; tol=1e-4, k=ke, kwargs...)
        atoms_dev = to_device(atoms, AT)
        return System(atoms=atoms_dev, coords=to_device(coords, AT), boundary=boundary,
                      pairwise_inters=(CoulombProlate(dist_cutoff=rc, error_tol=tol,
                                                      coulomb_const=k, use_neighbors=false),),
                      general_inters=(ESP(rc, atoms_dev, boundary; error_tol=tol,
                                          coulomb_const=k, kwargs...),),
                      energy_units=NoUnits, force_units=NoUnits)
    end

    # Triclinic box against PME converged to far below the tolerance
    boundary_tri = TriclinicBoundary(SVector(2.2, 0.0, 0.0), SVector(0.6, 2.1, 0.0),
                                     SVector(-0.4, 0.5, 2.3))
    coords_tri = [sum(boundary_tri.basis_vectors .* rand(rng, 3)) for _ in 1:n_atoms]
    sys_pme = System(atoms=atoms, coords=coords_tri, boundary=boundary_tri,
                     pairwise_inters=(CoulombEwald(dist_cutoff=rc, error_tol=1e-9,
                                      coulomb_const=ke, use_neighbors=false,
                                      approximate_erfc=false),),
                     general_inters=(PME(rc, atoms, boundary_tri; error_tol=1e-9, order=10,
                                         coulomb_const=ke, n_threads=1),),
                     energy_units=NoUnits, force_units=NoUnits)
    F_ref = forces(sys_pme; n_threads=1)
    E_ref = potential_energy(sys_pme; n_threads=1)
    W_ref = virial(sys_pme; n_threads=1)
    # The virial sums the force errors weighted by the distances, so its bound is wider
    for AT in array_list, tol in (1e-4, 1e-6)
        sys_tri = esp_system(boundary_tri, coords_tri, AT; tol=tol, n_threads=1)
        @test rel(from_device(forces(sys_tri; n_threads=1)), F_ref) < 2 * tol
        @test isapprox(potential_energy(sys_tri; n_threads=1), E_ref; rtol=tol)
        @test isapprox(virial(sys_tri; n_threads=1), W_ref; rtol=10 * tol)
    end

    sides = SVector(2.1, 2.2, 2.3)
    boundary = CubicBoundary(sides...)
    coords = [SVector{3}(rand(rng, 3) .* sides) for _ in 1:n_atoms]
    sys = esp_system(boundary, coords; n_threads=1)
    F = forces(sys; n_threads=1)
    E = potential_energy(sys; n_threads=1)

    # Threads on the CPU, and charges that may change
    if Threads.nthreads() > 1
        sys_thr = esp_system(boundary, coords; n_threads=Threads.nthreads())
        @test rel(forces(sys_thr), F) < 1e-12
    end
    for AT in array_list
        sys_q = esp_system(boundary, coords, AT; fixed_charges=false, n_threads=1)
        @test rel(from_device(forces(sys_q; n_threads=1)), F) < 1e-6
        @test isapprox(potential_energy(sys_q; n_threads=1), E; rtol=1e-6)
    end

    # Units
    atoms_u = [Atom(charge=q, mass=1.0u"g/mol") for q in qs]
    sys_u = System(atoms=atoms_u, coords=coords .* u"nm", boundary=CubicBoundary((sides .* u"nm")...),
                   pairwise_inters=(CoulombProlate(dist_cutoff=rc * u"nm", error_tol=1e-4,
                                                   use_neighbors=false),),
                   general_inters=(ESP(rc * u"nm", atoms_u, CubicBoundary((sides .* u"nm")...);
                                       error_tol=1e-4, n_threads=1),))
    @test unit(potential_energy(sys_u; n_threads=1)) == u"kJ * mol^-1"
    F_u = forces(sys_u; n_threads=1)
    @test unit(F_u[1][1]) == u"kJ * mol^-1 * nm^-1"
    sys_nou = esp_system(boundary, coords; k=ustrip(Molly.coulomb_const), n_threads=1)
    @test rel(ustrip.(F_u), forces(sys_nou; n_threads=1)) < 1e-10

    # Copies are independent and give the same forces
    esp = sys.general_inters[1]
    esp_copy = deepcopy(esp)
    @test esp_copy == esp
    @test hash(esp_copy) == hash(esp)
    @test esp_copy.charge_grid !== esp.charge_grid
    @test rel(forces(deepcopy(sys); n_threads=1), F) < 1e-12

    # One set of parameters shared by the three interactions
    params = Molly.esp_params(1e-4, rc, boundary)
    @test params.split == sys.pairwise_inters[1].split
    pw_p = CoulombProlate(dist_cutoff=rc, coulomb_const=ke, use_neighbors=false, params=params)
    esp_p = ESP(rc, atoms, boundary; coulomb_const=ke, n_threads=1, params=params)
    @test pw_p.split === params.split
    @test esp_p.split.split === params.split
    @test Molly.ProlateExclusionData(rc; coulomb_const=ke, params=params).split === params.split
    @test esp_p == sys.general_inters[1]
    sys_p = System(sys; pairwise_inters=(pw_p,), general_inters=(esp_p,))
    @test rel(forces(sys_p; n_threads=1), F) < 1e-12
    # A Float32 interaction fits the split again in Float32
    @test eltype(CoulombProlate(dist_cutoff=Float32(rc), params=params).split.g) == Float32
    # A setting given alongside `params` that contradicts it is an error: the tolerance and
    #   mesh of the mesh term, the cutoff of the pairwise term, the tolerance of the exclusions
    @test_throws ArgumentError ESP(rc, atoms, boundary; error_tol=1e-3, params=params)
    @test_throws ArgumentError ESP(rc, atoms, boundary; mesh_dims=(32, 32, 32), params=params)
    @test_throws ArgumentError CoulombProlate(dist_cutoff=1.0, params=params)
    @test_throws ArgumentError Molly.ProlateExclusionData(rc; error_tol=1e-3, params=params)

    # Changes of the box after ESP was built. At 0.75 and 0.9 the box has shrunk past the
    #   range of the fit of ĉ, which is fitted again without a message; at 1.05 the box has
    #   grown but the mesh still meets the tolerance. Each gives the forces of an ESP built
    #   for the new box
    for scale in (0.75, 0.9, 1.05)
        boundary_s = CubicBoundary((scale .* sides)...)
        coords_s = [c .* scale for c in coords]
        sys_s = System(sys; boundary=boundary_s, coords=coords_s)
        F_s = forces(sys_s; n_threads=1)
        F_fresh = forces(esp_system(boundary_s, coords_s; n_threads=1); n_threads=1)
        @test rel(F_s, F_fresh) < 5e-4
    end
    sys_r = esp_system(boundary, coords; n_threads=1)
    ω_max = sys_r.general_inters[1].split.fourier[].ω_max
    sys_r = System(sys_r; boundary=CubicBoundary((0.75 .* sides)...),
                   coords=[c .* 0.75 for c in coords])
    forces(sys_r; n_threads=1)
    @test sys_r.general_inters[1].split.fourier[].ω_max > ω_max
    # Grown so much that the mesh is far too coarse
    sys_large = System(sys; boundary=CubicBoundary((1.6 .* sides)...),
                       coords=[c .* 1.6 for c in coords])
    @test_throws ArgumentError forces(sys_large; n_threads=1)
    # A shear of the box that keeps the lengths the box check compares can still take |m| past
    #   the range of the fit, so the fit is checked against the reciprocal box. Swapping the
    #   sign of the tilt keeps every length of the box but changes its reciprocal vectors
    tri_sheared(s) = TriclinicBoundary(SVector(2.2, 0.0, 0.0), SVector(s * 1.1, 2.1, 0.0),
                                       SVector(s * 1.1, s * 1.05, 2.3))
    fracs = [rand(rng, 3) for _ in 1:n_atoms]
    coords_in(b) = [sum(b.basis_vectors .* f) for f in fracs]
    boundary_0, boundary_sh = tri_sheared(1.0), tri_sheared(-1.0)
    R_sh, L_sh = Molly.esp_box(boundary_sh)
    @test Molly.esp_box(boundary_0)[2] == L_sh
    sys_0 = esp_system(boundary_0, coords_in(boundary_0); n_threads=1)
    forces(sys_0; n_threads=1)
    esp_0 = sys_0.general_inters[1]
    ω_max = esp_0.split.fourier[].ω_max
    # The sheared box needs a wider fit, which the forces call makes
    @test Molly.esp_ω_max(rc, R_sh, esp_0.mesh_dims, 1.0) > ω_max
    sys_sh = System(sys_0; boundary=boundary_sh, coords=coords_in(boundary_sh))
    F_sh = forces(sys_sh; n_threads=1)
    @test sys_sh.general_inters[1].split.fourier[].ω_max > ω_max
    F_fresh = forces(esp_system(boundary_sh, coords_in(boundary_sh); n_threads=1); n_threads=1)
    @test rel(F_sh, F_fresh) < 5e-4

    # Unsupported uses
    @test_throws ArgumentError ESP(rc, atoms, boundary; grad_safe=true)
    @test_throws ArgumentError ESP(rc, atoms, boundary; mesh_dims=(4, 4, 4))
    @test_throws ArgumentError ESP(rc, atoms, CubicBoundary(Inf, Inf, Inf))
    @test_throws ArgumentError PME(rc, atoms, CubicBoundary(Inf, Inf, Inf))
    if Threads.nthreads() > 1
        @test_throws ArgumentError forces(sys; n_threads=Threads.nthreads())
    end
end

@testset "ESP in alchemical systems" begin
    # The λ versions of ESP against those of PME, which differ by the accuracy of the methods.
    #   With a soft core the states in between differ more, as the soft core acts on the
    #   short-range part, whose shape is that of the split; the end states do not depend on it.
    ff = MolecularForceField(joinpath.(ff_dir, ["amber14/tip3p.xml", "testing/benzene.xml"])...)
    solute = collect(1:12)
    E(s) = ustrip(potential_energy(s; n_threads=1))
    F(s) = from_device(forces(s; n_threads=1))
    rel(a, b) = sqrt(sum(sum(abs2, x .- y) for (x, y) in zip(a, b)) /
                     sum(sum(abs2, y) for y in b))
    for AT in array_list
        setup(method) = System(joinpath(data_dir, "benzene_solv.pdb"), ff;
                               nonbonded_method=method, dist_cutoff=1.0u"nm",
                               center_coords=false, array_type=AT, float_type=Float64)
        sys_esp, sys_pme = setup(SetupESP(error_tol=1e-5)), setup(SetupPME(error_tol=1e-5))
        # ESP_λ with the GROMACS schedulers, otherwise one mesh with the charges scaled
        for (scheduler, softcore, mesh_type) in (
                    (Molly.GROMACSLambdaABFEScheduler(dual=true), :scaled, Molly.ESP_λ),
                    (Molly.GROMACSLambdaABFEScheduler(dual=true), :beutler, Molly.ESP_λ),
                    (Molly.DefaultLambdaScheduler(dual=true), :gapsys, ESP))
            alch(sys, λ) = AbsoluteFESystem(sys, λ, solute; scheduler=scheduler,
                                            coulomb_softcore=softcore)
            esp_0, pme_0 = alch(sys_esp, 0.0), alch(sys_pme, 0.0)
            @test any(i -> i isa mesh_type, esp_0.general_inters)
            # Fully coupled, the λ versions give ESP, up to the fixed-point spreading of the
            #   GPU, which only one of them may use
            @test isapprox(E(esp_0), E(sys_esp); rtol=(AT <: Array ? 1e-10 : 1e-7))
            @test rel(F(esp_0), F(sys_esp)) < (AT <: Array ? 1e-8 : 1e-6)
            # Fully decoupled
            esp_1, pme_1 = alch(sys_esp, 1.0), alch(sys_pme, 1.0)
            @test isapprox(E(esp_1) - E(esp_0), E(pme_1) - E(pme_0); atol=1e-2)
            @test rel(F(esp_1), F(pme_1)) < 1e-5
            esp_λ = alch(sys_esp, 0.3)
            if softcore == :scaled
                pme_λ = alch(sys_pme, 0.3)
                @test isapprox(E(esp_λ) - E(esp_0), E(pme_λ) - E(pme_0); atol=1e-2)
                @test rel(F(esp_λ), F(pme_λ)) < 1e-5
            end
            @test isapprox(E(Molly.set_lambda!(System(esp_0), 0.3)), E(esp_λ); rtol=1e-12)
            # The forces are the gradient of the energy, with the soft core as well
            if AT == Array
                rng = Xoshiro(3)
                d = [i in solute ? randn(rng, SVector{3, Float64}) : zero(SVector{3, Float64})
                     for i in 1:length(esp_λ)]
                h = 1e-5
                E_shift(x) = E(System(esp_λ; coords=esp_λ.coords .+ (x .* d) .* u"nm"))
                F_d = sum(sum(ustrip.(f) .* di) for (f, di) in zip(F(esp_λ), d))
                @test isapprox(-(E_shift(h) - E_shift(-h)) / 2h, F_d; rtol=1e-5)
            end
        end
    end
end
