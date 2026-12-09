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
