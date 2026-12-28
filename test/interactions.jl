@testset "Interactions" begin
    c1 = SVector(1.0, 1.0, 1.0)u"nm"
    c2 = SVector(1.3, 1.0, 1.0)u"nm"
    c3 = SVector(1.4, 1.0, 1.0)u"nm"
    c4 = SVector(1.1, 1.0, 1.0)u"nm"
    a1 = Atom(atom_type=1, charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=1.0)
    a2 = Atom(atom_type=2, charge=1.0, σ=0.2u"nm", ϵ=0.1u"kJ * mol^-1", λ=1.0)
    a3 = Atom(atom_type=3, charge=1.0, σ=0.4u"nm", ϵ=0.4u"kJ * mol^-1", λ=1.0)
    boundary = CubicBoundary(2.0u"nm")
    dr12 = vector(c1, c2, boundary)
    dr13 = vector(c1, c3, boundary)
    dr14 = vector(c1, c4, boundary)
    dexp_kwargs = (α=12.159626, β=4.326311)

    @test Molly.σ_mixing(Molly.LorentzMixing(), a1, a2)       ≈ 0.25u"nm"
    @test Molly.ϵ_mixing(Molly.LorentzMixing(), a1, a2)       ≈ 0.15u"kJ * mol^-1"
    @test Molly.σ_mixing(Molly.GeometricMixing(), a1, a2)     ≈ 0.2449489742783178u"nm"
    @test Molly.ϵ_mixing(Molly.GeometricMixing(), a1, a2)     ≈ 0.14142135623730953u"kJ * mol^-1"
    @test Molly.σ_mixing(Molly.WaldmanHaglerMixing(), a1, a2) ≈ 0.271044458112581u"nm"
    @test Molly.ϵ_mixing(Molly.WaldmanHaglerMixing(), a1, a2) ≈ 0.07704164677744986u"kJ * mol^-1"
    @test Molly.ϵ_mixing(Molly.FenderHalseyMixing(), a1, a2)  ≈ 0.13333333333333333u"kJ * mol^-1"

    σ_exceptions_dict = Dict((2, 1) => 0.5u"nm", (3, 3) => 0.6u"nm")
    σ_exceptions_static = Molly.ExceptionList(
        SVector{2}([(2, 1), (3, 3)]),
        SVector(0.5u"nm", 0.6u"nm"),
    )
    lorentz_mixing_dict = Molly.MixingException(Molly.LorentzMixing(), σ_exceptions_dict)
    lorentz_mixing_static = Molly.MixingException(Molly.LorentzMixing(), σ_exceptions_static)
    @test Molly.σ_mixing(lorentz_mixing_dict  , a1, a2) ≈ 0.5u"nm"
    @test Molly.σ_mixing(lorentz_mixing_dict  , a1, a3) ≈ 0.35u"nm"
    @test Molly.σ_mixing(lorentz_mixing_dict  , a3, a3) ≈ 0.6u"nm"
    @test Molly.σ_mixing(lorentz_mixing_static, a1, a2) ≈ 0.5u"nm"
    @test Molly.σ_mixing(lorentz_mixing_static, a1, a3) ≈ 0.35u"nm"
    @test Molly.σ_mixing(lorentz_mixing_static, a3, a3) ≈ 0.6u"nm"
    eld = Molly.ExceptionList(σ_exceptions_dict)
    @test (eld.keys == SVector{2}([(2, 1), (3, 3)]) && eld.values == SVector(0.5u"nm", 0.6u"nm")) ||
          (eld.keys == SVector{2}([(3, 3), (2, 1)]) && eld.values == SVector(0.6u"nm", 0.5u"nm"))

    ϵ_exceptions_dict = Dict((2, 1) => 0.5u"kJ * mol^-1", (3, 3) => 0.6u"kJ * mol^-1")
    ϵ_exceptions_static = Molly.ExceptionList(
        SVector{2}([(2, 1), (3, 3)]),
        SVector(0.5u"kJ * mol^-1", 0.6u"kJ * mol^-1"),
    )
    geometric_mixing_dict = Molly.MixingException(Molly.GeometricMixing(), ϵ_exceptions_dict)
    geometric_mixing_static = Molly.MixingException(Molly.GeometricMixing(), ϵ_exceptions_static)
    @test Molly.ϵ_mixing(geometric_mixing_dict  , a1, a2) ≈ 0.5u"kJ * mol^-1"
    @test Molly.ϵ_mixing(geometric_mixing_dict  , a1, a3) ≈ 0.28284271247461906u"kJ * mol^-1"
    @test Molly.ϵ_mixing(geometric_mixing_dict  , a3, a3) ≈ 0.6u"kJ * mol^-1"
    @test Molly.ϵ_mixing(geometric_mixing_static, a1, a2) ≈ 0.5u"kJ * mol^-1"
    @test Molly.ϵ_mixing(geometric_mixing_static, a1, a3) ≈ 0.28284271247461906u"kJ * mol^-1"
    @test Molly.ϵ_mixing(geometric_mixing_static, a3, a3) ≈ 0.6u"kJ * mol^-1"

    # The tiled kernels drop LJZeroShortcut, which gives the same forces and energies
    for σ_mixing in (Molly.LorentzMixing(), Molly.GeometricMixing(),
                     Molly.WaldmanHaglerMixing()),
            lj in (LennardJones(σ_mixing=σ_mixing), SoftSphere(σ_mixing=σ_mixing),
                   Mie(m=6, n=12, σ_mixing=σ_mixing))
        lj_tile = Molly.tile_interaction(lj)
        @test isnothing(lj_tile.shortcut)
        for (σ, ϵ) in ((0.0u"nm", 0.2u"kJ * mol^-1"), (0.3u"nm", 0.0u"kJ * mol^-1"),
                       (0.0u"nm", 0.0u"kJ * mol^-1"), (0.3u"nm", 0.2u"kJ * mol^-1"))
            a0 = Atom(atom_type=1, charge=1.0, σ=σ, ϵ=ϵ, λ=1.0)
            for (atom_i, atom_j) in ((a0, a2), (a2, a0))
                @test force(lj_tile, dr12, atom_i, atom_j) == force(lj, dr12, atom_i, atom_j)
                @test potential_energy(lj_tile, dr12, atom_i, atom_j) ==
                      potential_energy(lj, dr12, atom_i, atom_j)
            end
        end
    end
    lj_custom_σ = LennardJones(σ_mixing=Molly.InverseMixing()) # Could be NaN for σ = 0
    @test Molly.tile_interaction(lj_custom_σ).shortcut isa Molly.LJZeroShortcut
    lj_lorentz_ϵ = LennardJones(ϵ_mixing=Molly.LorentzMixing())
    @test Molly.tile_interaction(lj_lorentz_ϵ) === lj_lorentz_ϵ

    # Atoms that store σ/2 or √σ and √ϵ for the tiled kernels give the same results
    for σ_mix in (Molly.LorentzMixing(), Molly.GeometricMixing()),
            (l_unit, e_unit) in ((1, 1), (u"nm", u"kJ * mol^-1")),
            (lj_type, lj_kwargs) in ((LennardJones, (;)), (SoftSphere, (;)),
                                     (Mie, (m=6, n=12)))
        lj_ta = lj_type(; cutoff=DistanceCutoff(0.35l_unit), σ_mixing=σ_mix, lj_kwargs...)
        atom_type_ta = typeof(Atom(charge=0.1, σ=0.3l_unit, ϵ=0.2e_unit))
        tile_type = Molly.tile_atom_type((lj_ta, CoulombEwald(dist_cutoff=0.35l_unit)),
                                         atom_type_ta)
        @test tile_type <: Molly.TileLJAtom{typeof(σ_mix)}
        lj_ta_tile = Molly.tile_interaction(lj_ta)
        for (σ_a, ϵ_a) in ((0.3, 0.2), (0.0, 0.2), (0.3, 0.0)),
                (σ_b, ϵ_b) in ((0.25, 0.3), (0.0, 0.3))
            atom_a = Atom(charge=0.1, σ=σ_a * l_unit, ϵ=ϵ_a * e_unit)
            atom_b = Atom(charge=-0.2, σ=σ_b * l_unit, ϵ=ϵ_b * e_unit)
            tile_a = Molly.tile_atom(tile_type, atom_a)
            tile_b = Molly.tile_atom(tile_type, atom_b)
            @test tile_a isa tile_type
            # Without atom type, mass and λ, which no interaction reads
            @test all(f -> fieldtype(typeof(tile_a), f) === Nothing, (:index, :atom_type, :mass, :λ, :alch_role))
            @test sizeof(tile_a) < sizeof(atom_a)
            for dr_ab in (SVector(0.3, 0.0, 0.0) * l_unit, SVector(0.1, 0.2, 0.15) * l_unit)
                @test isapprox(ustrip.(force(lj_ta_tile, dr_ab, tile_a, tile_b)),
                               ustrip.(force(lj_ta, dr_ab, atom_a, atom_b));
                               rtol=1e-12, atol=1e-12)
                @test isapprox(ustrip(potential_energy(lj_ta_tile, dr_ab, tile_a, tile_b)),
                               ustrip(potential_energy(lj_ta, dr_ab, atom_a, atom_b));
                               rtol=1e-12, atol=1e-12)
            end
        end
    end
    atom_type_f64 = Atom{Int, Float64, Float64, Float64, Float64, Float64}
    lj_ta_ref = LennardJones(cutoff=DistanceCutoff(0.35))
    # Other interactions that read σ or ϵ, or none that does, keep the original atoms
    for inters in ((lj_ta_ref, DoubleExponential(; dexp_kwargs...)),
                   (lj_ta_ref, LennardJones(σ_mixing=Molly.GeometricMixing())),
                   (LennardJones(shortcut=nothing),), (CoulombEwald(dist_cutoff=0.35),), ())
        @test Molly.tile_atom_type(inters, atom_type_f64) == atom_type_f64
    end
    atom_type_alch = typeof(Atom(σ=(0.3, 0.2), ϵ=(0.2, 0.1)))
    @test Molly.tile_atom_type((lj_ta_ref,), atom_type_alch) == atom_type_alch
    # The tiled atoms have no σ and ϵ, so they can't be mistaken for the original ones
    tile_type_ref = typeof(Molly.tile_atom(Molly.tile_atom_type((lj_ta_ref,), atom_type_f64),
                                           Atom(charge=0.1, σ=0.3, ϵ=0.2)))
    @test !hasfield(tile_type_ref, :σ) && !hasfield(tile_type_ref, :ϵ)
    @test Molly.resolve_atom_fields((:σ, :ϵ, :charge), tile_type_ref) ==
                                                                (:σ_part, :sqrt_ϵ, :charge)
    # Whether interactions given instead of those of the system can read the stored atoms
    for (inter, can_read) in ((lj_ta_ref, true), (CoulombEwald(dist_cutoff=0.35), true),
                              (DoubleExponential(; dexp_kwargs...), false),
                              (LennardJones(σ_mixing=Molly.GeometricMixing()), false))
        @test Molly.reads_tile_atoms(inter, Molly.LorentzMixing) == can_read
    end
    # Fields other than σ, ϵ and charge are stored if an interaction reads them
    for (inter, field) in ((Gravity(), :mass), (Molly.CoulombScaled(), :λ),
                           (Molly.CoulombScaled(), :alch_role), (DPDInteraction(), :index))
        A = Molly.tile_atom_type((lj_ta_ref, inter), atom_type_f64)
        @test Molly.stores_field(A, field) && !Molly.stores_field(A, :atom_type)
        @test !Molly.stores_field(Molly.tile_atom_type((lj_ta_ref,), atom_type_f64), field)
    end

    # An interaction as a tiled kernel with the squared cutoff `r_cut2` evaluates it
    function tile_inter(inter, r_cut2)
        cuts = Molly.kernel_cuts((inter,), Val(r_cut2))
        return only(Molly.tile_interactions((inter,), Val(true), cuts))
    end

    # The tiled kernels leave out the cutoff test of interactions that reach their own cutoff,
    #   with the same results for pairs within the cutoff
    r_cut = 0.35u"nm"
    for cutoff in (DistanceCutoff(r_cut), ShiftedPotentialCutoff(r_cut),
                   ShiftedForceCutoff(r_cut), CubicSplineCutoff(0.25u"nm", r_cut),
                   PolynomialCutoff(0.25u"nm", r_cut))
        lj = LennardJones(cutoff=cutoff)
        lj_tile = tile_inter(lj, r_cut^2)
        @test lj_tile.cutoff isa Molly.KernelCutoff
        @test tile_inter(lj, (0.3u"nm")^2).cutoff isa Molly.KernelCutoff
        @test tile_inter(lj, (0.4u"nm")^2).cutoff === cutoff
        for dr in (SVector(0.2, 0.0, 0.0)u"nm", dr12)
            @test force(lj_tile, dr, a1, a2) == force(lj, dr, a1, a2)
            @test potential_energy(lj_tile, dr, a1, a2) == potential_energy(lj, dr, a1, a2)
        end
    end
    # Testing r² instead of r gives the same force, and other cutoffs get the public call
    for cutoff in (NoCutoff(), DistanceCutoff(0.35), ShiftedForceCutoff(0.35),
                   CubicSplineCutoff(0.25, 0.35)), r in (0.2, 0.3, 0.4)
        params = (0.3^2, 0.2)
        @test Molly.force_cutoff_r2(cutoff, LennardJones(), r, r^2, params) ==
              Molly.force_cutoff(cutoff, LennardJones(), r, params)
    end

    inter_kwargs(I) = (;)
    inter_kwargs(::Type{Mie}) = (m=6, n=12)
    inter_kwargs(::Type{<:Union{DoubleExponential, DoubleExponentialSoftCore}}) = dexp_kwargs
    cutoff_types = (LennardJones, Molly.LennardJonesScaled, LennardJonesSoftCoreBeutler,
                    LennardJonesSoftCoreGapsys, AshbaughHatch, SoftSphere, Mie, Buckingham,
                    DoubleExponential, DoubleExponentialSoftCore, Coulomb,
                    Molly.CoulombScaled, CoulombSoftCoreBeutler, CoulombSoftCoreGapsys,
                    Yukawa, Gravity)
    rf_types = (CoulombReactionField, Molly.CoulombReactionFieldScaled,
                CoulombSoftCoreBeutlerReactionField, CoulombSoftCoreGapsysReactionField)
    ewald_types = (CoulombEwald, Molly.CoulombEwaldScaled, CoulombSoftCoreBeutlerEwald,
                   CoulombSoftCoreGapsysEwald)
    for inter in (
            (I(; inter_kwargs(I)..., cutoff=DistanceCutoff(r_cut)) for I in cutoff_types)...,
            (I(dist_cutoff=r_cut, solute_dielectric=2.0) for I in rf_types)...,
            (I(dist_cutoff=r_cut, approximate_erfc=approx) for approx in (false, true)
                                                           for I in ewald_types)...,
        )
        field = (hasproperty(inter, :cutoff) ? :cutoff : :dist_cutoff)
        inter_tile = tile_inter(inter, r_cut^2)
        @test getproperty(inter_tile, field) isa Molly.KernelCutoff
        @test getproperty(tile_inter(inter, (0.4u"nm")^2), field) ===
                                                                    getproperty(inter, field)
        inter isa Union{Buckingham, Gravity} && continue # Need other atoms or units
        for special in (false, true)
            @test force(inter_tile, dr12, a1, a2, u"kJ * mol^-1 * nm^-1", special) ==
                  force(inter, dr12, a1, a2, u"kJ * mol^-1 * nm^-1", special)
            @test potential_energy(inter_tile, dr12, a1, a2, u"kJ * mol^-1", special) ==
                  potential_energy(inter, dr12, a1, a2, u"kJ * mol^-1", special)
        end
    end

    @test  use_neighbors(LennardJones())
    @test !use_neighbors(LennardJones(use_neighbors=false))
    @test  use_neighbors(DoubleExponential(; dexp_kwargs...))
    @test !use_neighbors(DoubleExponential(; dexp_kwargs..., use_neighbors=false))
    @test  use_neighbors(DoubleExponentialSoftCore(; dexp_kwargs...))
    @test !use_neighbors(DoubleExponentialSoftCore(; dexp_kwargs..., use_neighbors=false))
    for dexp in (DoubleExponential(; dexp_kwargs..., use_neighbors=false),
                 DoubleExponentialSoftCore(; dexp_kwargs..., use_neighbors=false))
        @test !use_neighbors(zero(dexp))
        @test !use_neighbors(dexp + dexp)
    end

    # Every built-in pairwise interaction uses the neighbor list by default and has a zero
    #   of the same type, which gradient shadows use
    rc_default = 1.0u"nm"
    for inter in (LennardJones(), Molly.LennardJonesScaled(), LennardJonesSoftCoreBeutler(),
                  LennardJonesSoftCoreGapsys(), AshbaughHatch(), SoftSphere(), Mie(m=6, n=12),
                  Buckingham(), DoubleExponential(; dexp_kwargs...),
                  DoubleExponentialSoftCore(; dexp_kwargs...), Gravity(), DPDInteraction(),
                  Coulomb(), Molly.CoulombScaled(), CoulombSoftCoreBeutler(),
                  CoulombSoftCoreGapsys(), CoulombReactionField(dist_cutoff=rc_default),
                  Molly.CoulombReactionFieldScaled(dist_cutoff=rc_default),
                  CoulombSoftCoreBeutlerReactionField(dist_cutoff=rc_default),
                  CoulombSoftCoreGapsysReactionField(dist_cutoff=rc_default),
                  CoulombEwald(dist_cutoff=rc_default),
                  Molly.CoulombEwaldScaled(dist_cutoff=rc_default),
                  CoulombSoftCoreBeutlerEwald(dist_cutoff=rc_default),
                  CoulombSoftCoreGapsysEwald(dist_cutoff=rc_default), Yukawa())
        @test use_neighbors(inter)
        @test zero(inter) isa typeof(inter)
    end
    # As do custom pairwise interactions that do not define use_neighbors
    struct NeighborsByDefaultInter <: PairwiseInteraction end
    @test use_neighbors(NeighborsByDefaultInter())

    for inter in (LennardJones(), Mie(m=6, n=12), LennardJonesSoftCoreBeutler(α=1), LennardJonesSoftCoreGapsys(α=1))
        @test isapprox(
            force(inter, dr12, a1, a1),
            SVector(16.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
            atol=1e-9u"kJ * mol^-1 * nm^-1",
        )
        @test isapprox(
            force(inter, dr13, a1, a1),
            SVector(-1.375509739, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
            atol=1e-9u"kJ * mol^-1 * nm^-1",
        )
        @test isapprox(
            potential_energy(inter, dr12, a1, a1),
            0.0u"kJ * mol^-1";
            atol=1e-9u"kJ * mol^-1",
        )
        @test isapprox(
            potential_energy(inter, dr13, a1, a1),
            -0.1170417309u"kJ * mol^-1";
            atol=1e-9u"kJ * mol^-1",
        )
    end

    for inter in (DoubleExponential(; dexp_kwargs...), DoubleExponentialSoftCore(; dexp_kwargs...))
        @test isapprox(
            force(inter, dr12, a1, a1),
            SVector(8.635969842730873, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
            atol=1e-9u"kJ * mol^-1 * nm^-1",
        )
        @test isapprox(
            force(inter, dr13, a1, a1),
            SVector(-1.3633017400293386, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
            atol=1e-9u"kJ * mol^-1 * nm^-1",
        )
        @test isapprox(
            potential_energy(inter, dr12, a1, a1),
            -0.08148402650292114u"kJ * mol^-1";
            atol=1e-9u"kJ * mol^-1",
        )
        @test isapprox(
            potential_energy(inter, dr13, a1, a1),
            -0.12648034169670871u"kJ * mol^-1";
            atol=1e-9u"kJ * mol^-1",
        )
    end

    inter = DoubleExponential(; dexp_kwargs..., weight_special=0.5)
    @test isapprox(
        force(inter, dr13, a1, a1, u"kJ * mol^-1 * nm^-1", true),
        SVector(-0.5 * 1.3633017400293386, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(inter, dr13, a1, a1, u"kJ * mol^-1", true),
        -0.5 * 0.12648034169670871u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    inter = Molly.LennardJones14(0.3u"nm", 0.2u"kJ * mol^-1", 1)
    @test isapprox(
        force(inter, c1, c2, boundary).f2,
        SVector(16.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        force(inter, c1, c3, boundary).f2,
        SVector(-1.375509739, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(inter, c1, c2, boundary),
        0.0u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(inter, c1, c3, boundary),
        -0.1170417309u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    # CoreIRole atoms are scaled by their λ (dual topology); the default CoreRole is not
    a1 = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ = 0.5, alch_role=Molly.CoreIRole)
    a2 = Atom(charge=1.0, σ=0.2u"nm", ϵ=0.1u"kJ * mol^-1", λ = 0.5, alch_role=Molly.CoreIRole)
    inter = LennardJonesSoftCoreBeutler(α=0.3)
    @test isapprox(
        force(inter, dr14, a1, a1),
        SVector(17.546838269368916, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        force(inter, dr13, a1, a1),
        SVector(-0.6618297363923222, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(inter, dr14, a1, a1),
        14.814529458827394u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(inter, dr13, a1, a1),
        -0.05732007116542457u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    inter = LennardJonesSoftCoreGapsys(α=0.85)
    @test isapprox(
        force(inter, dr14, a1, a1),
        SVector(258.42288793054365, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        force(inter, dr13, a1, a1),
        SVector(-0.68775486946106, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(inter, dr14, a1, a1),
        25.90746475905439u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(inter, dr13, a1, a1),
        -0.0585208654403687u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    @testset "Default decoupled LJ sterics" begin
        alch_i = Atom(
            charge=1.0,
            σ=0.3u"nm",
            ϵ=0.2u"kJ * mol^-1",
            λ=0.25,
            alch_role=Molly.InsertRole,
        )
        alch_j = Atom(
            charge=1.0,
            σ=0.3u"nm",
            ϵ=0.2u"kJ * mol^-1",
            λ=0.25,
            alch_role=Molly.InsertRole,
        )
        off_alch = Atom(
            charge=1.0,
            σ=0.3u"nm",
            ϵ=0.2u"kJ * mol^-1",
            λ=0.0,
            alch_role=Molly.InsertRole,
        )
        core = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=1.0)
        ref_inter = LennardJones()
        # intraLJ=true keeps the sterics between alchemical atoms of the same role on
        scheduler = Molly.DefaultLambdaScheduler(intraLJ=true)

        for inter in (LennardJonesSoftCoreBeutler(α=0.3, scheduler=scheduler),
                      LennardJonesSoftCoreGapsys(α=0.85, scheduler=scheduler))
            @test isapprox(
                force(inter, dr13, alch_i, alch_j),
                force(ref_inter, dr13, alch_i, alch_j);
                atol=1e-9u"kJ * mol^-1 * nm^-1",
            )
            @test isapprox(
                potential_energy(inter, dr13, alch_i, alch_j),
                potential_energy(ref_inter, dr13, alch_i, alch_j);
                atol=1e-9u"kJ * mol^-1",
            )
            @test all(iszero, force(inter, dr13, off_alch, core))
            @test iszero(potential_energy(inter, dr13, off_alch, core))
        end
    end

    AH_a1 = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ = 1.0)
    inter = AshbaughHatch(weight_special=0.5)
    @test isapprox(
        force(inter, dr12, AH_a1, AH_a1, boundary),
        SVector(16.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        force(inter, dr13, AH_a1, AH_a1, boundary),
        SVector(-1.375509739, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(inter, dr12, AH_a1, AH_a1, boundary),
        0.0u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(inter, dr13, AH_a1, AH_a1, boundary),
        -0.1170417309u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    AH_a1 = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ = 0.5, alch_role=Molly.CoreIRole)
    @test isapprox(
        potential_energy(inter, dr13, AH_a1, AH_a1),
        -0.058520865u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        force(inter, dr13, AH_a1, AH_a1),
        SVector(-0.68775486946, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )

    inter = DoubleExponentialSoftCore(; dexp_kwargs..., weight_special=0.5)
    @test isapprox(
        force(inter, dr13, AH_a1, AH_a1),
        SVector(-0.4210684342162027, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(inter, dr13, AH_a1, AH_a1),
        -0.08202077553076385u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        force(inter, dr13, AH_a1, AH_a1, u"kJ * mol^-1 * nm^-1", true),
        SVector(-0.5 * 0.4210684342162027, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(inter, dr13, AH_a1, AH_a1, u"kJ * mol^-1", true),
        -0.5 * 0.08202077553076385u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    AH_off = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=0.0, alch_role=Molly.CoreIRole)
    @test all(iszero, force(inter, dr13, AH_off, AH_a1))
    @test iszero(potential_energy(inter, dr13, AH_off, AH_a1))

    inter = AshbaughHatch(weight_special=0.5)
    c5 = SVector(1.28, 1.0, 1.0)u"nm"
    dr15 = vector(c1, c5, boundary)
    @test isapprox(
        potential_energy(inter, dr15, AH_a1, AH_a1),
        0.7205987916u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        force(inter, dr15, AH_a1, AH_a1),
        SVector(52.5306754422, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(inter, dr15,  AH_a1, AH_a1, u"kJ * mol^-1 * nm^-1", true),
        0.5 * 0.7205987916u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        force(inter, dr15,  AH_a1, AH_a1, u"kJ * mol^-1 * nm^-1", true),
        SVector(0.5 * 52.5306754422, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )

    inter = SoftSphere()
    @test isapprox(
        force(inter, dr12, a1, a1),
        SVector(32.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        force(inter, dr13, a1, a1),
        SVector(0.7602324486, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(inter, dr12, a1, a1),
        0.8u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(inter, dr13, a1, a1),
        0.0253410816u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    struct BuckinghamAtom{M, TA, TB, TC}
        mass::M
        A::TA
        B::TB
        C::TC
    end

    buck_c1 = SVector(10.0, 10.0, 10.0)u"Å"
    buck_c2 = SVector(13.0, 10.0, 10.0)u"Å"
    buck_c3 = SVector(14.0, 10.0, 10.0)u"Å"
    buck_a1 = BuckinghamAtom(1.0u"g/mol", 1400.0u"eV", 2.8u"Å^-1", 180.0u"eV * Å^6")
    buck_boundary = CubicBoundary(20.0u"Å")
    buck_dr12 = vector(buck_c1, buck_c2, buck_boundary)
    buck_dr13 = vector(buck_c1, buck_c3, buck_boundary)

    inter = Buckingham()
    @test isapprox(
        force(inter, buck_dr12, buck_a1, buck_a1, u"eV * Å^-1"),
        SVector(0.3876527503, 0.0, 0.0)u"eV * Å^-1";
        atol=1e-9u"eV * Å^-1",
    )
    @test isapprox(
        force(inter, buck_dr13, buck_a1, buck_a1, u"eV * Å^-1"),
        SVector(-0.0123151202, 0.0, 0.0)u"eV * Å^-1";
        atol=1e-9u"eV * Å^-1",
    )
    @test isapprox(
        potential_energy(inter, buck_dr12, buck_a1, buck_a1, u"eV"),
        0.0679006736u"eV";
        atol=1e-9u"eV",
    )
    @test isapprox(
        potential_energy(inter, buck_dr13, buck_a1, buck_a1, u"eV"),
        -0.0248014380u"eV";
        atol=1e-9u"eV",
    )

    a1 = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ = 1.0)
    a2 = Atom(charge=1.0, σ=0.2u"nm", ϵ=0.1u"kJ * mol^-1", λ = 1.0)
    for inter in (Coulomb(), CoulombSoftCoreBeutler(α=1), CoulombSoftCoreGapsys(α=1, σQ=1u"nm"))
        @test isapprox(
            force(inter, dr12, a1, a1),
            SVector(1543.727311, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
            atol=1e-5u"kJ * mol^-1 * nm^-1",
        )
        @test isapprox(
            force(inter, dr13, a1, a1),
            SVector(868.3466125, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
            atol=1e-5u"kJ * mol^-1 * nm^-1",
        )
        @test isapprox(
            potential_energy(inter, dr12, a1, a1),
            463.1181933u"kJ * mol^-1";
            atol=1e-5u"kJ * mol^-1",
        )
        @test isapprox(
            potential_energy(inter, dr13, a1, a1),
            347.338645u"kJ * mol^-1";
            atol=1e-5u"kJ * mol^-1",
        )
    end

    @testset "Scaled Coulomb matches pre-scaled charges" begin
        λ_state = 0.75
        scheduler = Molly.DefaultLambdaScheduler()
        λ_elec = first(Molly.scale_elec_dual(scheduler, λ_state, Molly.InsertRole))
        raw_i = Atom(charge=1.0, λ=λ_state, alch_role=Molly.InsertRole)
        raw_j = Atom(charge=-0.8, λ=λ_state, alch_role=Molly.InsertRole)
        # Dual topology scales the pair energy once in the plain and reaction field forms, and
        # each charge in the Ewald form so that it agrees with the mesh
        pair_i, pair_j = Atom(charge=1.0 * λ_elec), Atom(charge=-0.8)
        charge_i, charge_j = Atom(charge=1.0 * λ_elec), Atom(charge=-0.8 * λ_elec)
        rc_test = 1.0u"nm"

        for (scaled_inter, ref_inter, ref_i, ref_j) in (
            (Molly.CoulombScaled(scheduler=scheduler), Coulomb(), pair_i, pair_j),
            (Molly.CoulombReactionFieldScaled(dist_cutoff=rc_test, scheduler=scheduler),
             CoulombReactionField(dist_cutoff=rc_test), pair_i, pair_j),
            (Molly.CoulombEwaldScaled(dist_cutoff=rc_test, scheduler=scheduler),
             CoulombEwald(dist_cutoff=rc_test), charge_i, charge_j),
        )
            @test isapprox(force(scaled_inter, dr12, raw_i, raw_j),
                           force(ref_inter, dr12, ref_i, ref_j);
                           atol=1e-9u"kJ * mol^-1 * nm^-1")
            @test isapprox(potential_energy(scaled_inter, dr12, raw_i, raw_j),
                           potential_energy(ref_inter, dr12, ref_i, ref_j);
                           atol=1e-9u"kJ * mol^-1")
            @test isapprox(force(scaled_inter, dr12, raw_i, raw_j,
                                 u"kJ * mol^-1 * nm^-1", true),
                           force(ref_inter, dr12, ref_i, ref_j,
                                 u"kJ * mol^-1 * nm^-1", true);
                           atol=1e-9u"kJ * mol^-1 * nm^-1")
            @test isapprox(potential_energy(scaled_inter, dr12, raw_i, raw_j,
                                             u"kJ * mol^-1", true),
                           potential_energy(ref_inter, dr12, ref_i, ref_j,
                                            u"kJ * mol^-1", true);
                           atol=1e-9u"kJ * mol^-1")
        end

        off_i = Atom(charge=1.0, λ=0.25, alch_role=Molly.InsertRole)
        off_j = Atom(charge=-0.8, λ=0.25, alch_role=Molly.InsertRole)
        dr_zero = zero(dr12)
        for scaled_inter in (
            Molly.CoulombScaled(scheduler=scheduler),
            Molly.CoulombReactionFieldScaled(dist_cutoff=rc_test, scheduler=scheduler),
            Molly.CoulombEwaldScaled(dist_cutoff=rc_test, scheduler=scheduler),
        )
            @test all(iszero, force(scaled_inter, dr12, off_i, off_j))
            @test iszero(potential_energy(scaled_inter, dr12, off_i, off_j))
            @test all(iszero, force(scaled_inter, dr_zero, raw_i, raw_j))
            @test iszero(potential_energy(scaled_inter, dr_zero, raw_i, raw_j))
        end

        scheduler = Molly.EleScaledLambdaScheduler()
        λ_elec = first(Molly.scale_elec_dual(scheduler, λ_state, Molly.InsertRole))
        ref_i, ref_j = Atom(charge=1.0 * λ_elec), Atom(charge=-0.8)
        scaled_inter = Molly.CoulombScaled(scheduler=scheduler)

        @test isapprox(force(scaled_inter, dr12, raw_i, raw_j),
                       force(Coulomb(), dr12, ref_i, ref_j);
                       atol=1e-9u"kJ * mol^-1 * nm^-1")
        @test isapprox(potential_energy(scaled_inter, dr12, raw_i, raw_j),
                       potential_energy(Coulomb(), dr12, ref_i, ref_j);
                       atol=1e-9u"kJ * mol^-1")
    end

    a1 = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ = 0.5, alch_role=Molly.CoreIRole)
    a2 = Atom(charge=1.0, σ=0.2u"nm", ϵ=0.1u"kJ * mol^-1", λ = 0.5, alch_role=Molly.CoreIRole)
    inter = CoulombSoftCoreBeutler(α=0.3)
    @test isapprox(
        force(inter, dr13, a1, a1),
        SVector(421.030817792505, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-5u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        force(inter, dr14, a1, a1),
        SVector(28.74409943236674, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-5u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(inter, dr13, a1, a1),
        172.90839351598729u"kJ * mol^-1";
        atol=1e-5u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(inter, dr14, a1, a1),
        317.1911372361652u"kJ * mol^-1";
        atol=1e-5u"kJ * mol^-1",
    )

    inter = CoulombSoftCoreGapsys(α=0.3, σQ=1u"nm")
    @test isapprox(
        force(inter, dr13, a1, a1),
        SVector(365.5054328521848, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-5u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        force(inter, dr14, a1, a1),
        SVector(638.4004446424633, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-5u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(inter, dr13, a1, a1),
        170.90026962853818u"kJ * mol^-1";
        atol=1e-5u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(inter, dr14, a1, a1),
        321.4861512527354u"kJ * mol^-1";
        atol=1e-5u"kJ * mol^-1",
    )

    @testset "Soft-core Reaction Field" begin
        rc_test = 1.0u"nm"
        dr_rc = SVector(rc_test, 0.0u"nm", 0.0u"nm")
        dr_beyond = SVector(1.5u"nm", 0.0u"nm", 0.0u"nm")
        crf_ref = CoulombReactionField(dist_cutoff=rc_test, solvent_dielectric=78.3)
        cscrfb = CoulombSoftCoreBeutlerReactionField(
            dist_cutoff=rc_test,
            solvent_dielectric=78.3,
            α=1.0,
        )
        cscrfg = CoulombSoftCoreGapsysReactionField(
            dist_cutoff=rc_test,
            solvent_dielectric=78.3,
            α=0.3,
            σQ=1.0u"nm",
        )

        a1_rf = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=1.0)
        a1_l0 = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=0.0, alch_role=Molly.CoreIRole)
        a1_l05 = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=0.5, alch_role=Molly.CoreIRole)

        @testset "lambda one matches reaction field" begin
            for dr_test in (dr12, dr13, dr14)
                ref_f = force(crf_ref, dr_test, a1_rf, a1_rf)
                ref_pe = potential_energy(crf_ref, dr_test, a1_rf, a1_rf)
                @test isapprox(force(cscrfb, dr_test, a1_rf, a1_rf), ref_f;
                               atol=1e-9u"kJ * mol^-1 * nm^-1")
                @test isapprox(force(cscrfg, dr_test, a1_rf, a1_rf), ref_f;
                               atol=1e-9u"kJ * mol^-1 * nm^-1")
                @test isapprox(potential_energy(cscrfb, dr_test, a1_rf, a1_rf), ref_pe;
                               atol=1e-9u"kJ * mol^-1")
                @test isapprox(potential_energy(cscrfg, dr_test, a1_rf, a1_rf), ref_pe;
                               atol=1e-9u"kJ * mol^-1")
            end
        end

        @testset "lambda zero vanishes" begin
            for inter_rf in (cscrfb, cscrfg)
                @test all(iszero, force(inter_rf, dr12, a1_l0, a1_l0))
                @test iszero(potential_energy(inter_rf, dr12, a1_l0, a1_l0))
            end
        end

        @testset "lambda half stays finite" begin
            for inter_rf in (cscrfb, cscrfg)
                for dr_test in (dr12, dr13, dr14)
                    f_val = force(inter_rf, dr_test, a1_l05, a1_l05)
                    pe_val = potential_energy(inter_rf, dr_test, a1_l05, a1_l05)
                    @test all(isfinite, f_val)
                    @test isfinite(pe_val)
                    @test !all(iszero, f_val)
                    @test !iszero(pe_val)
                end
            end
        end

        @testset "potential is zero at cutoff" begin
            cscrfb_test = CoulombSoftCoreBeutlerReactionField(dist_cutoff=rc_test, α=0.3)
            cscrfg_test = CoulombSoftCoreGapsysReactionField(
                dist_cutoff=rc_test,
                α=0.3,
                σQ=1.0u"nm",
            )
            @test isapprox(potential_energy(cscrfb_test, dr_rc, a1_l05, a1_l05),
                           0.0u"kJ * mol^-1"; atol=1e-10u"kJ * mol^-1")
            @test isapprox(potential_energy(cscrfg_test, dr_rc, a1_l05, a1_l05),
                           0.0u"kJ * mol^-1"; atol=1e-10u"kJ * mol^-1")
        end

        @testset "values vanish beyond cutoff" begin
            for inter_rf in (cscrfb, cscrfg)
                @test all(iszero, force(inter_rf, dr_beyond, a1_l05, a1_l05))
                @test iszero(potential_energy(inter_rf, dr_beyond, a1_l05, a1_l05))
                @test all(iszero, force(inter_rf, dr_beyond, a1_rf, a1_rf))
                @test iszero(potential_energy(inter_rf, dr_beyond, a1_rf, a1_rf))
            end
        end

        @testset "special pairs use weighted plain coulomb at lambda one" begin
            ws = 0.5
            cscrfb_sp = CoulombSoftCoreBeutlerReactionField(dist_cutoff=rc_test, weight_special=ws)
            cscrfg_sp = CoulombSoftCoreGapsysReactionField(dist_cutoff=rc_test, weight_special=ws)
            coul_plain = Coulomb()

            for dr_test in (dr12, dr13)
                ref_f_sp = force(coul_plain, dr_test, a1_rf, a1_rf) * ws
                ref_pe_sp = potential_energy(coul_plain, dr_test, a1_rf, a1_rf) * ws
                @test isapprox(
                    force(cscrfb_sp, dr_test, a1_rf, a1_rf, u"kJ * mol^-1 * nm^-1", true),
                    ref_f_sp;
                    atol=1e-9u"kJ * mol^-1 * nm^-1",
                )
                @test isapprox(
                    force(cscrfg_sp, dr_test, a1_rf, a1_rf, u"kJ * mol^-1 * nm^-1", true),
                    ref_f_sp;
                    atol=1e-9u"kJ * mol^-1 * nm^-1",
                )
                @test isapprox(
                    potential_energy(cscrfb_sp, dr_test, a1_rf, a1_rf, u"kJ * mol^-1", true),
                    ref_pe_sp;
                    atol=1e-9u"kJ * mol^-1",
                )
                @test isapprox(
                    potential_energy(cscrfg_sp, dr_test, a1_rf, a1_rf, u"kJ * mol^-1", true),
                    ref_pe_sp;
                    atol=1e-9u"kJ * mol^-1",
                )
            end
        end

        @testset "conducting boundary conditions" begin
            crf_ref_inf = CoulombReactionField(dist_cutoff=rc_test, solvent_dielectric=Inf)
            cscrfb_inf = CoulombSoftCoreBeutlerReactionField(
                dist_cutoff=rc_test, solvent_dielectric=Inf, α=1.0,
            )
            cscrfg_inf = CoulombSoftCoreGapsysReactionField(
                dist_cutoff=rc_test, solvent_dielectric=Inf, α=0.3, σQ=1.0u"nm",
            )

            # λ = 1 reduces to base reaction field at Inf, with no NaN
            for dr_test in (dr12, dr13, dr14)
                ref_f = force(crf_ref_inf, dr_test, a1_rf, a1_rf)
                ref_pe = potential_energy(crf_ref_inf, dr_test, a1_rf, a1_rf)
                @test all(isfinite, ref_f)
                @test isfinite(ref_pe)
                @test isapprox(force(cscrfb_inf, dr_test, a1_rf, a1_rf), ref_f;
                               atol=1e-9u"kJ * mol^-1 * nm^-1")
                @test isapprox(force(cscrfg_inf, dr_test, a1_rf, a1_rf), ref_f;
                               atol=1e-9u"kJ * mol^-1 * nm^-1")
                @test isapprox(potential_energy(cscrfb_inf, dr_test, a1_rf, a1_rf), ref_pe;
                               atol=1e-9u"kJ * mol^-1")
                @test isapprox(potential_energy(cscrfg_inf, dr_test, a1_rf, a1_rf), ref_pe;
                               atol=1e-9u"kJ * mol^-1")
            end

            # λ = 0.5 stays finite and nonzero (previously NaN without isinf handling)
            for inter_rf in (cscrfb_inf, cscrfg_inf)
                for dr_test in (dr12, dr13, dr14)
                    f_val = force(inter_rf, dr_test, a1_l05, a1_l05)
                    pe_val = potential_energy(inter_rf, dr_test, a1_l05, a1_l05)
                    @test all(isfinite, f_val)
                    @test isfinite(pe_val)
                    @test !all(iszero, f_val)
                    @test !iszero(pe_val)
                end
            end

            # potential is zero at the cutoff under conducting boundary conditions
            @test isapprox(potential_energy(cscrfb_inf, dr_rc, a1_l05, a1_l05),
                           0.0u"kJ * mol^-1"; atol=1e-10u"kJ * mol^-1")
            @test isapprox(potential_energy(cscrfg_inf, dr_rc, a1_l05, a1_l05),
                           0.0u"kJ * mol^-1"; atol=1e-10u"kJ * mol^-1")

            # values vanish beyond cutoff under conducting boundary conditions
            for inter_rf in (cscrfb_inf, cscrfg_inf)
                @test all(iszero, force(inter_rf, dr_beyond, a1_l05, a1_l05))
                @test iszero(potential_energy(inter_rf, dr_beyond, a1_l05, a1_l05))
            end
        end
    end

    @testset "Reaction field solute dielectric" begin
        @testset "matches GROMACS" begin
            # Three charges in one-atom molecules, so without exclusions, run with GROMACS
            #   2026.0 (coulombtype = reaction-field, rcoulomb = 1.1, epsilon-rf = 0 for Inf)
            # The GROMACS Coulomb (SR) energy includes the self term -epsfac * c_rf * Σq² / 2
            coords_gmx = [SVector(1.0, 1.0, 1.0), SVector(1.47, 1.0, 1.0),
                          SVector(1.3, 1.6, 1.2)]
            charges_gmx = [1.0, -1.0, 0.5]
            atoms_gmx = [Atom(mass=1.0, charge=q, σ=0.0, ϵ=0.0) for q in charges_gmx]
            rc_gmx = 1.1
            # (epsilon-r, epsilon-rf) => (Coulomb (SR), forces)
            gmx_refs = (
                (1.0, 80.0) => (-335.725525, [SVector(5.35412e+02, -9.07861e+01, -3.02620e+01),
                                              SVector(-6.14141e+02, 1.17657e+02, 3.92189e+01),
                                              SVector(7.87291e+01, -2.68706e+01, -8.95688e+00)]),
                (2.5, 30.0) => (-133.567307, [SVector(2.15519e+02, -3.75842e+01, -1.25281e+01),
                                              SVector(-2.48006e+02, 4.83324e+01, 1.61108e+01),
                                              SVector(3.24863e+01, -1.07483e+01, -3.58275e+00)]),
                (15.0, 80.0) => (-22.098209, [SVector(3.62253e+01, -6.55034e+00, -2.18345e+00),
                                              SVector(-4.18639e+01, 8.34172e+00, 2.78057e+00),
                                              SVector(5.63866e+00, -1.79138e+00, -5.97125e-01)]),
                (15.0, Inf) => (-22.403847, [SVector(3.56526e+01, -6.01351e+00, -2.00450e+00),
                                             SVector(-4.08708e+01, 7.80488e+00, 2.60163e+00),
                                             SVector(5.21814e+00, -1.79138e+00, -5.97126e-01)]),
            )
            ke = ustrip(Molly.coulomb_const)
            for ((ϵr, ϵrf), (E_gmx, fs_gmx)) in gmx_refs
                sys_gmx = System(
                    atoms=atoms_gmx,
                    coords=coords_gmx,
                    boundary=CubicBoundary(5.0),
                    pairwise_inters=(CoulombReactionField(dist_cutoff=rc_gmx,
                                        solvent_dielectric=ϵrf, solute_dielectric=ϵr,
                                        use_neighbors=false, coulomb_const=ke),),
                    force_units=NoUnits,
                    energy_units=NoUnits,
                )
                _, crf = Molly.reaction_field_constants(rc_gmx, ϵrf, ϵr)
                E_self = -ke / ϵr * crf * sum(abs2, charges_gmx) / 2
                # GROMACS runs in single precision
                @test isapprox(potential_energy(sys_gmx) + E_self, E_gmx; rtol=1e-6)
                @test all(isapprox.(forces(sys_gmx), fs_gmx; rtol=2e-5))
            end
        end

        ϵr, ϵrf = 2.5, 30.0
        rc_test = 1.0u"nm"
        a_rf = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=1.0)
        a_l05 = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=0.5,
                     alch_role=Molly.CoreIRole)
        crf_ref = CoulombReactionField(dist_cutoff=rc_test, solvent_dielectric=ϵrf,
                                       solute_dielectric=ϵr, weight_special=0.5)
        rf_variants = (
            Molly.CoulombReactionFieldScaled(dist_cutoff=rc_test, solvent_dielectric=ϵrf,
                                             solute_dielectric=ϵr, weight_special=0.5),
            CoulombSoftCoreBeutlerReactionField(dist_cutoff=rc_test, solvent_dielectric=ϵrf,
                                                solute_dielectric=ϵr, α=1.0,
                                                weight_special=0.5),
            CoulombSoftCoreGapsysReactionField(dist_cutoff=rc_test, solvent_dielectric=ϵrf,
                                               solute_dielectric=ϵr, α=0.3, σQ=1.0u"nm",
                                               weight_special=0.5),
        )

        @testset "variants match at lambda one" begin
            for inter_rf in rf_variants, dr_test in (dr12, dr13, dr14), special in (false, true)
                @test isapprox(force(inter_rf, dr_test, a_rf, a_rf, u"kJ * mol^-1 * nm^-1", special),
                               force(crf_ref, dr_test, a_rf, a_rf, u"kJ * mol^-1 * nm^-1", special);
                               atol=1e-9u"kJ * mol^-1 * nm^-1")
                @test isapprox(potential_energy(inter_rf, dr_test, a_rf, a_rf, u"kJ * mol^-1", special),
                               potential_energy(crf_ref, dr_test, a_rf, a_rf, u"kJ * mol^-1", special);
                               atol=1e-9u"kJ * mol^-1")
            end
        end

        @testset "special pairs use plain coulomb scaled by the solute dielectric" begin
            for dr_test in (dr12, dr13)
                @test isapprox(
                    potential_energy(crf_ref, dr_test, a_rf, a_rf, u"kJ * mol^-1", true),
                    potential_energy(Coulomb(), dr_test, a_rf, a_rf) * 0.5 / ϵr;
                    atol=1e-9u"kJ * mol^-1",
                )
            end
        end

        @testset "soft-core potential is zero at cutoff" begin
            dr_rc = SVector(rc_test, 0.0u"nm", 0.0u"nm")
            for inter_rf in rf_variants[2:3]
                @test isapprox(potential_energy(inter_rf, dr_rc, a_l05, a_l05),
                               0.0u"kJ * mol^-1"; atol=1e-10u"kJ * mol^-1")
            end
        end

        @testset "conducting boundary conditions match a scaled coulomb_const" begin
            # Only for ε_rf = Inf do the constants not depend on the solute dielectric, so
            #   dividing coulomb_const by it is then equivalent
            crf_div = CoulombReactionField(dist_cutoff=rc_test, solvent_dielectric=Inf,
                                           solute_dielectric=15)
            crf_cc = CoulombReactionField(dist_cutoff=rc_test, solvent_dielectric=Inf,
                                          coulomb_const=Molly.coulomb_const / 15)
            for dr_test in (dr12, dr13, dr14)
                @test isapprox(force(crf_div, dr_test, a_rf, a_rf), force(crf_cc, dr_test, a_rf, a_rf);
                               atol=1e-9u"kJ * mol^-1 * nm^-1")
                @test isapprox(potential_energy(crf_div, dr_test, a_rf, a_rf),
                               potential_energy(crf_cc, dr_test, a_rf, a_rf);
                               atol=1e-9u"kJ * mol^-1")
            end
        end

        @testset "setup" begin
            scrf = SetupCoulombReactionField(solvent_dielectric=ϵrf, solute_dielectric=ϵr)
            coul = Molly.setup_coulomb_pairwise(scrf, 1.0, 0.5f0, true, false, Float32)
            @test coul.solute_dielectric === 2.5f0
            @test coul.solvent_dielectric === 30.0f0
            @test SetupCoulombReactionField().solute_dielectric === 1.0
        end

        @testset "default dielectrics take the float type of the cutoff" begin
            crf_f32 = CoulombReactionField(dist_cutoff=1.0f0u"nm")
            @test crf_f32.solvent_dielectric === 78.3f0
            @test crf_f32.solute_dielectric === 1.0f0
            @test CoulombReactionField(dist_cutoff=1.0).solute_dielectric === 1.0
            @test CoulombReactionField(dist_cutoff=1.0f0,
                                       solvent_dielectric=78.3).solvent_dielectric === 78.3
            @test Molly.CoulombReactionFieldScaled(dist_cutoff=1.0f0,
                                    solvent_dielectric=Inf32).solute_dielectric === 1.0f0
            @test CoulombSoftCoreBeutlerReactionField(dist_cutoff=1.0f0,
                                    solvent_dielectric=78.3f0).solute_dielectric === 1.0f0
            @test CoulombSoftCoreGapsysReactionField(dist_cutoff=1.0f0,
                                    solvent_dielectric=78.3f0).solute_dielectric === 1.0f0
        end

        @testset "invalid dielectrics" begin
            for (ϵrf_bad, ϵr_bad) in ((10.0, 15.0), (78.3, 0.0), (78.3, -1.0), (78.3, NaN),
                                      (Inf, Inf), (0.0, 1.0), (-78.3, 1.0), (NaN, 1.0))
                @test_throws ArgumentError SetupCoulombReactionField(
                    solvent_dielectric=ϵrf_bad, solute_dielectric=ϵr_bad)
                @test_throws ArgumentError CoulombReactionField(dist_cutoff=rc_test,
                    solvent_dielectric=ϵrf_bad, solute_dielectric=ϵr_bad)
                @test_throws ArgumentError Molly.CoulombReactionFieldScaled(dist_cutoff=rc_test,
                    solvent_dielectric=ϵrf_bad, solute_dielectric=ϵr_bad)
                @test_throws ArgumentError CoulombSoftCoreBeutlerReactionField(
                    dist_cutoff=rc_test, solvent_dielectric=ϵrf_bad, solute_dielectric=ϵr_bad)
                @test_throws ArgumentError CoulombSoftCoreGapsysReactionField(
                    dist_cutoff=rc_test, solvent_dielectric=ϵrf_bad, solute_dielectric=ϵr_bad)
            end

            @test CoulombReactionField(dist_cutoff=rc_test, solvent_dielectric=15.0,
                                       solute_dielectric=15.0).solute_dielectric == 15.0
        end
    end

    @testset "Soft-core Ewald" begin
        c4_ewald = SVector(1.05, 1.0, 1.0)u"nm"
        dr14_ewald = vector(c1, c4_ewald, boundary)
        rc_test = 1.0u"nm"
        dr_beyond = SVector(1.5u"nm", 0.0u"nm", 0.0u"nm")

        ce_ref = CoulombEwald(dist_cutoff=rc_test)
        cscbe = CoulombSoftCoreBeutlerEwald(dist_cutoff=rc_test, α=1.0)
        cscge = CoulombSoftCoreGapsysEwald(
            dist_cutoff=rc_test,
            α=0.3,
            σQ=1.0u"nm",
        )

        a1_l1 = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=1.0)
        a1_l0 = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=0.0, alch_role=Molly.CoreIRole)
        a1_l05 = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=0.5, alch_role=Molly.CoreIRole)

        @testset "lambda one matches CoulombEwald" begin
            for dr_test in (dr12, dr13, dr14_ewald)
                ref_f = force(ce_ref, dr_test, a1_l1, a1_l1)
                ref_pe = potential_energy(ce_ref, dr_test, a1_l1, a1_l1)
                @test isapprox(force(cscbe, dr_test, a1_l1, a1_l1), ref_f;
                               atol=1e-9u"kJ * mol^-1 * nm^-1")
                @test isapprox(force(cscge, dr_test, a1_l1, a1_l1), ref_f;
                               atol=1e-9u"kJ * mol^-1 * nm^-1")
                @test isapprox(potential_energy(cscbe, dr_test, a1_l1, a1_l1), ref_pe;
                               atol=1e-9u"kJ * mol^-1")
                @test isapprox(potential_energy(cscge, dr_test, a1_l1, a1_l1), ref_pe;
                               atol=1e-9u"kJ * mol^-1")
            end
        end

        @testset "lambda zero vanishes" begin
            for inter_ewald in (cscbe, cscge)
                @test all(iszero, force(inter_ewald, dr12, a1_l0, a1_l0))
                @test iszero(potential_energy(inter_ewald, dr12, a1_l0, a1_l0))
            end
        end

        @testset "lambda half stays finite" begin
            for inter_ewald in (cscbe, cscge)
                for dr_test in (dr12, dr13, dr14_ewald)
                    f_val = force(inter_ewald, dr_test, a1_l05, a1_l05)
                    pe_val = potential_energy(inter_ewald, dr_test, a1_l05, a1_l05)
                    @test all(isfinite, f_val)
                    @test isfinite(pe_val)
                    @test !all(iszero, f_val)
                    @test !iszero(pe_val)
                end
            end
        end

        @testset "values vanish beyond cutoff" begin
            for inter_ewald in (cscbe, cscge)
                @test all(iszero, force(inter_ewald, dr_beyond, a1_l05, a1_l05))
                @test iszero(potential_energy(inter_ewald, dr_beyond, a1_l05, a1_l05))
                @test all(iszero, force(inter_ewald, dr_beyond, a1_l1, a1_l1))
                @test iszero(potential_energy(inter_ewald, dr_beyond, a1_l1, a1_l1))
            end
        end

        @testset "special pairs use weighted plain Coulomb at lambda one" begin
            ws = 0.5
            cscbe_sp = CoulombSoftCoreBeutlerEwald(dist_cutoff=rc_test, weight_special=ws)
            cscge_sp = CoulombSoftCoreGapsysEwald(dist_cutoff=rc_test, weight_special=ws)
            coul_plain = Coulomb()

            for dr_test in (dr12, dr13)
                ref_f_sp = force(coul_plain, dr_test, a1_l1, a1_l1) * ws
                ref_pe_sp = potential_energy(coul_plain, dr_test, a1_l1, a1_l1) * ws
                @test isapprox(
                    force(cscbe_sp, dr_test, a1_l1, a1_l1, u"kJ * mol^-1 * nm^-1", true),
                    ref_f_sp;
                    atol=1e-9u"kJ * mol^-1 * nm^-1",
                )
                @test isapprox(
                    force(cscge_sp, dr_test, a1_l1, a1_l1, u"kJ * mol^-1 * nm^-1", true),
                    ref_f_sp;
                    atol=1e-9u"kJ * mol^-1 * nm^-1",
                )
                @test isapprox(
                    potential_energy(cscbe_sp, dr_test, a1_l1, a1_l1, u"kJ * mol^-1", true),
                    ref_pe_sp;
                    atol=1e-9u"kJ * mol^-1",
                )
                @test isapprox(
                    potential_energy(cscge_sp, dr_test, a1_l1, a1_l1, u"kJ * mol^-1", true),
                    ref_pe_sp;
                    atol=1e-9u"kJ * mol^-1",
                )
            end
        end
    end

    @testset "Soft-core Exact Overlap Safeguards" begin
        dr_zero = zero(dr12)
        overlap_atom = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=0.5, alch_role=Molly.CoreIRole)
        overlap_inters = (
            LennardJonesSoftCoreBeutler(α=0.3),
            LennardJonesSoftCoreGapsys(α=0.85),
            CoulombSoftCoreBeutler(α=0.3),
            CoulombSoftCoreGapsys(α=0.3, σQ=1.0u"nm"),
            CoulombSoftCoreBeutlerReactionField(dist_cutoff=1.0u"nm", α=0.3),
            CoulombSoftCoreGapsysReactionField(dist_cutoff=1.0u"nm", α=0.3, σQ=1.0u"nm"),
            CoulombSoftCoreBeutlerEwald(dist_cutoff=1.0u"nm", α=0.3),
            CoulombSoftCoreGapsysEwald(dist_cutoff=1.0u"nm", α=0.3, σQ=1.0u"nm"),
        )

        for inter in overlap_inters
            f_val = force(inter, dr_zero, overlap_atom, overlap_atom)
            pe_val = potential_energy(inter, dr_zero, overlap_atom, overlap_atom)
            @test all(isfinite, f_val)
            @test all(iszero, f_val)
            @test isfinite(pe_val)
        end

        low_λ_atom = Atom(
            charge=1.0,
            σ=0.3u"nm",
            ϵ=0.2u"kJ * mol^-1",
            λ=0.0,
            alch_role=Molly.InsertRole,
        )
        core_atom = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=1.0)

        for inter in (LennardJonesSoftCoreBeutler(α=0.3), LennardJonesSoftCoreGapsys(α=0.85))
            @test all(isfinite, force(inter, dr12, low_λ_atom, low_λ_atom))
            @test isfinite(potential_energy(inter, dr12, low_λ_atom, low_λ_atom))
            @test all(iszero, force(inter, dr12, low_λ_atom, core_atom))
            @test iszero(potential_energy(inter, dr12, low_λ_atom, core_atom))
        end
    end

    @testset "PME Scheduler Charge Scaling" begin
        boundary_pme = CubicBoundary(2.5u"nm")
        coords_pme = [
            SVector(0.2, 0.2, 0.2)u"nm",
            SVector(0.9, 0.7, 0.4)u"nm",
            SVector(1.6, 1.2, 1.1)u"nm",
        ]
        rc = 1.0u"nm"

        @testset "default scheduler matches pre-scaled charges" begin
            λ_state = 0.75
            scheduler = Molly.DefaultLambdaScheduler()
            λ_elec = first(Molly.scale_elec_dual(scheduler, λ_state, Molly.InsertRole))

            atoms_raw = [
                Atom(charge=1.0, λ=λ_state, alch_role=Molly.InsertRole),
                Atom(charge=-0.8, λ=λ_state, alch_role=Molly.InsertRole),
                Atom(charge=0.3),
            ]
            atoms_ref = [
                Atom(charge=1.0 * λ_elec),
                Atom(charge=-0.8 * λ_elec),
                Atom(charge=0.3),
            ]

            pme_raw = PME(rc, atoms_raw, boundary_pme; scheduler=scheduler)
            pme_ref = PME(rc, atoms_ref, boundary_pme)
            sys_raw = System(atoms=atoms_raw, coords=coords_pme, boundary=boundary_pme,
                             pairwise_inters=(), general_inters=(pme_raw,))
            sys_ref = System(atoms=atoms_ref, coords=coords_pme, boundary=boundary_pme,
                             pairwise_inters=(), general_inters=(pme_ref,))

            @test isapprox(potential_energy(sys_raw), potential_energy(sys_ref);
                           atol=1e-9u"kJ * mol^-1")
            @test maximum(norm.(forces(sys_raw) .- forces(sys_ref))) <
                  1e-9u"kJ * mol^-1 * nm^-1"

            sys_raw_full = System(
                atoms=atoms_raw,
                coords=coords_pme,
                boundary=boundary_pme,
                pairwise_inters=(Molly.CoulombEwaldScaled(dist_cutoff=rc, use_neighbors=false,
                                                          scheduler=scheduler),),
                general_inters=(PME(rc, atoms_raw, boundary_pme; scheduler=scheduler),),
            )
            sys_ref_full = System(
                atoms=atoms_ref,
                coords=coords_pme,
                boundary=boundary_pme,
                pairwise_inters=(CoulombEwald(dist_cutoff=rc, use_neighbors=false),),
                general_inters=(PME(rc, atoms_ref, boundary_pme),),
            )

            @test isapprox(potential_energy(sys_raw_full), potential_energy(sys_ref_full);
                           atol=1e-9u"kJ * mol^-1")
            @test maximum(norm.(forces(sys_raw_full) .- forces(sys_ref_full))) <
                  1e-9u"kJ * mol^-1 * nm^-1"
        end

        @testset "non-default scheduler matches pre-scaled charges" begin
            λ_state = 0.75
            scheduler = Molly.EleScaledLambdaScheduler()
            λ_elec = first(Molly.scale_elec_dual(scheduler, λ_state, Molly.InsertRole))

            atoms_raw = [
                Atom(charge=1.2, λ=λ_state, alch_role=Molly.InsertRole),
                Atom(charge=-0.9, λ=λ_state, alch_role=Molly.InsertRole),
                Atom(charge=0.25),
            ]
            atoms_ref = [
                Atom(charge=1.2 * λ_elec),
                Atom(charge=-0.9 * λ_elec),
                Atom(charge=0.25),
            ]

            pme_raw = PME(rc, atoms_raw, boundary_pme; scheduler=scheduler)
            pme_ref = PME(rc, atoms_ref, boundary_pme)
            sys_raw = System(atoms=atoms_raw, coords=coords_pme, boundary=boundary_pme,
                             pairwise_inters=(), general_inters=(pme_raw,))
            sys_ref = System(atoms=atoms_ref, coords=coords_pme, boundary=boundary_pme,
                             pairwise_inters=(), general_inters=(pme_ref,))

            @test isapprox(potential_energy(sys_raw), potential_energy(sys_ref);
                           atol=1e-9u"kJ * mol^-1")
            @test maximum(norm.(forces(sys_raw) .- forces(sys_ref))) <
                  1e-9u"kJ * mol^-1 * nm^-1"
        end
    end

    @testset "Soft-core PME End-to-End" begin
        boundary_pme = CubicBoundary(2.2u"nm")
        coords_pme = [
            SVector(0.2, 0.2, 0.2)u"nm",
            SVector(0.26, 0.2, 0.2)u"nm",
        ]
        rc = 1.0u"nm"

        atoms_l1 = [
            Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=1.0),
            Atom(charge=-1.0, σ=0.25u"nm", ϵ=0.15u"kJ * mol^-1", λ=1.0),
        ]
        atoms_l05 = [
            Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=0.5, alch_role=Molly.CoreIRole),
            Atom(charge=-1.0, σ=0.25u"nm", ϵ=0.15u"kJ * mol^-1", λ=0.5, alch_role=Molly.CoreIRole),
        ]

        sys_ref = System(
            atoms=atoms_l1,
            coords=coords_pme,
            boundary=boundary_pme,
            pairwise_inters=(CoulombEwald(dist_cutoff=rc, use_neighbors=false),),
            general_inters=(PME(rc, atoms_l1, boundary_pme),),
        )
        sys_beutler_l1 = System(
            atoms=atoms_l1,
            coords=coords_pme,
            boundary=boundary_pme,
            pairwise_inters=(CoulombSoftCoreBeutlerEwald(dist_cutoff=rc, α=0.3,
                                                         use_neighbors=false),),
            general_inters=(PME(rc, atoms_l1, boundary_pme),),
        )
        sys_gapsys_l1 = System(
            atoms=atoms_l1,
            coords=coords_pme,
            boundary=boundary_pme,
            pairwise_inters=(CoulombSoftCoreGapsysEwald(dist_cutoff=rc, α=0.3, σQ=1.0u"nm",
                                                        use_neighbors=false),),
            general_inters=(PME(rc, atoms_l1, boundary_pme),),
        )

        @test isapprox(potential_energy(sys_beutler_l1), potential_energy(sys_ref);
                       atol=1e-9u"kJ * mol^-1")
        @test isapprox(potential_energy(sys_gapsys_l1), potential_energy(sys_ref);
                       atol=1e-9u"kJ * mol^-1")
        @test maximum(norm.(forces(sys_beutler_l1) .- forces(sys_ref))) <
              1e-9u"kJ * mol^-1 * nm^-1"
        @test maximum(norm.(forces(sys_gapsys_l1) .- forces(sys_ref))) <
              1e-9u"kJ * mol^-1 * nm^-1"

        for pair_inter in (
            CoulombSoftCoreBeutlerEwald(dist_cutoff=rc, α=0.3, use_neighbors=false),
            CoulombSoftCoreGapsysEwald(dist_cutoff=rc, α=0.3, σQ=1.0u"nm", use_neighbors=false),
        )
            sys_soft = System(
                atoms=atoms_l05,
                coords=coords_pme,
                boundary=boundary_pme,
                pairwise_inters=(pair_inter,),
                general_inters=(PME(rc, atoms_l05, boundary_pme),),
            )
            pe_soft = potential_energy(sys_soft)
            fs_soft = forces(sys_soft)
            @test isfinite(pe_soft)
            @test all(fi -> all(isfinite, fi), fs_soft)
        end
    end

    @testset "AlchemicalPartition charge-dependent Ewald and reaction field terms" begin
        boundary_pme = CubicBoundary(2.4u"nm")
        coords_pme = [
            SVector(0.2, 0.2, 0.2)u"nm",
            SVector(0.8, 0.4, 0.3)u"nm",
            SVector(1.4, 1.2, 0.9)u"nm",
        ]
        rc = 1.0u"nm"
        temp = 298.0u"K"
        dt = 0.001u"ps"
        λs = (1.0, 0.75, 0.6)
        eligible = trues(3, 3)

        atoms_λ(λ) = [
            Atom(charge=1.0,  σ=0.3u"nm",  ϵ=0.2u"kJ * mol^-1",
                 λ=λ, alch_role=Molly.InsertRole),
            Atom(charge=-1.0, σ=0.25u"nm", ϵ=0.15u"kJ * mol^-1",
                 λ=λ, alch_role=Molly.InsertRole),
            Atom(charge=0.3,  σ=0.28u"nm", ϵ=0.12u"kJ * mol^-1"),
        ]

        ewald_exclusions() = InteractionList2Atoms(
            Int32[1],
            Int32[2],
            [EwaldExclusion()],
            [""],
            Molly.EwaldExclusionData(rc),
        )

        function thermo_states(pairwise_inters, general_inter; specific_inter_lists=(),
                               special=falses(3, 3))
            return [
                begin
                    atoms = atoms_λ(λ)
                    sys = System(
                        atoms=atoms,
                        coords=coords_pme,
                        boundary=boundary_pme,
                        pairwise_inters=pairwise_inters,
                        specific_inter_lists=specific_inter_lists,
                        general_inters=(general_inter(atoms),),
                        neighbor_finder=DistanceNeighborFinder(
                            eligible=eligible,
                            special=special,
                            dist_cutoff=rc,
                        ),
                    )
                    ThermoState(sys, VelocityVerlet(dt=dt); temperature=temp)
                end for λ in λs
            ]
        end

        function test_partition_matches_direct(thermo_states, inter_type; has_exclusions=false)
            partition = Molly.AlchemicalPartition(thermo_states)
            partitioned = Molly.evaluate_energy_all!(partition, coords_pme, boundary_pme)
            direct = [potential_energy(ts.system) for ts in thermo_states]

            @test all(isapprox(pe_p, pe_d; rtol=1e-8, atol=1e-8u"kJ * mol^-1")
                      for (pe_p, pe_d) in zip(partitioned, direct))
            @test !any(inter -> inter isa inter_type, partition.master_sys.general_inters)
            @test all(any(inter -> inter isa inter_type, λ_sys.general_inters)
                      for λ_sys in partition.λ_systems)

            if has_exclusions
                is_ewald_exclusion_list(il) = il isa InteractionList2Atoms &&
                                              il.data isa Molly.EwaldExclusionData
                @test !any(is_ewald_exclusion_list, partition.master_sys.specific_inter_lists)
                @test all(any(is_ewald_exclusion_list, λ_sys.specific_inter_lists)
                          for λ_sys in partition.λ_systems)
            end
        end

        pme_states = thermo_states(
            (LennardJonesSoftCoreBeutler(α=0.3),
             CoulombSoftCoreBeutlerEwald(dist_cutoff=rc, α=0.3)),
            atoms -> PME(rc, atoms, boundary_pme),
        )
        test_partition_matches_direct(pme_states, PME)

        ewald_states = thermo_states(
            (LennardJonesSoftCoreGapsys(α=0.85),
             CoulombSoftCoreGapsysEwald(dist_cutoff=rc, α=0.3, σQ=1.0u"nm")),
            atoms -> Ewald(rc),
        )
        test_partition_matches_direct(ewald_states, Ewald)

        special = falses(3, 3)
        special[1, 2] = special[2, 1] = true
        exclusion_states = thermo_states(
            (CoulombSoftCoreBeutlerEwald(dist_cutoff=rc, α=0.3),),
            atoms -> PME(rc, atoms, boundary_pme);
            specific_inter_lists=(ewald_exclusions(),),
            special=special,
        )
        test_partition_matches_direct(exclusion_states, PME; has_exclusions=true)

        # The reaction field exclusions depend on the charges of the λ atoms through the self
        #   terms, so they are moved to the λ systems
        crf_scaled = Molly.CoulombReactionFieldScaled(dist_cutoff=rc, use_neighbors=true)
        rf_states = [
            begin
                sys = System(
                    atoms=atoms_λ(λ),
                    coords=coords_pme,
                    boundary=boundary_pme,
                    pairwise_inters=(crf_scaled,),
                    specific_inter_lists=(
                        Molly.reaction_field_exclusions(crf_scaled, 3, [(1, 2)]),),
                    neighbor_finder=DistanceNeighborFinder(eligible=eligible, dist_cutoff=rc),
                )
                ThermoState(sys, VelocityVerlet(dt=dt); temperature=temp)
            end for λ in λs
        ]
        partition = Molly.AlchemicalPartition(rf_states)
        partitioned = Molly.evaluate_energy_all!(partition, coords_pme, boundary_pme)
        @test all(isapprox(pe_p, potential_energy(ts.system); rtol=1e-8, atol=1e-8u"kJ * mol^-1")
                  for (pe_p, ts) in zip(partitioned, rf_states))
        is_rf_exclusion_list(il) = il.data isa Molly.CoulombReactionFieldExclusionData
        @test !any(is_rf_exclusion_list, partition.master_sys.specific_inter_lists)
        @test all(any(is_rf_exclusion_list, λ_sys.specific_inter_lists)
                  for λ_sys in partition.λ_systems)
    end

    @testset "AlchemicalPartition without a neighbor finder" begin
        boundary_nf = CubicBoundary(3.0u"nm")
        coords_nf = place_atoms(10, boundary_nf; min_dist=0.3u"nm")
        atoms_nf = [Atom(mass=10.0u"g/mol", σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1") for _ in 1:10]
        bonds_nf = InteractionList2Atoms(Int32[1], Int32[2],
                        [HarmonicBond(k=1000.0u"kJ * mol^-1 * nm^-2", r0=0.3u"nm")])
        states_nf(inters_nf) = [
            ThermoState(System(atoms=atoms_nf, coords=coords_nf, boundary=boundary_nf,
                               pairwise_inters=pis, specific_inter_lists=(bonds_nf,)),
                        VelocityVerlet(dt=0.001u"ps"); temperature=temp)
            for (pis, temp) in zip(inters_nf, (300.0u"K", 350.0u"K"))
        ]
        lj_nf = LennardJones(cutoff=DistanceCutoff(1.0u"nm"), use_neighbors=false)

        # Shared pairwise interactions need a neighbor finder to split the pairs, otherwise
        #   their energy would be counted twice
        shared_nf = states_nf(((lj_nf,), (lj_nf,)))
        @test_throws ArgumentError Molly.AlchemicalPartition(shared_nf)
        @test_throws ArgumentError ReplicaSystem(shared_nf, [copy(coords_nf) for _ in 1:2])

        # Without shared pairwise interactions the energy of each state is counted once
        lj_nf_short = LennardJones(cutoff=DistanceCutoff(0.9u"nm"), use_neighbors=false)
        for inters_nf in (((), ()), ((lj_nf,), (lj_nf_short,)))
            unshared_nf = states_nf(inters_nf)
            partition_nf = Molly.AlchemicalPartition(unshared_nf)
            @test isnothing(partition_nf.master_sys.neighbor_finder)
            partitioned_nf = Molly.evaluate_energy_all!(partition_nf, coords_nf, boundary_nf)
            direct_nf = [potential_energy(ts.system) for ts in unshared_nf]
            @test all(isapprox.(partitioned_nf, direct_nf; rtol=1e-10))
        end
    end

    inter = Yukawa(; weight_special=0.5)
    @test isapprox(
        force(inter, dr12, a1, a1),
        SVector(1486.7077156786308, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-5u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        force(inter, dr13, a1, a1),
        SVector(814.8981977722481, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-5u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        force(inter, dr13, a1, a1, u"kJ * mol^-1 * nm^-1", true),
        SVector(0.5 * 814.8981977722481, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-5u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(inter, dr12, a1, a1),
        343.08639592583785u"kJ * mol^-1";
        atol=1e-5u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(inter, dr13, a1, a1),
        232.8280565063u"kJ * mol^-1";
        atol=1e-5u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(inter, dr13, a1, a1, u"kJ * mol^-1 * nm^-1", true),
        0.5 * 232.8280565063u"kJ * mol^-1";
        atol=1e-5u"kJ * mol^-1",
    )
    c1_grav = SVector(1.0, 1.0, 1.0)u"m"
    c2_grav = SVector(6.0, 1.0, 1.0)u"m"
    a1_grav, a2_grav = Atom(mass=1e6u"kg"), Atom(mass=1e5u"kg")
    boundary_grav = CubicBoundary(20.0u"m")
    dr12_grav = vector(c1_grav, c2_grav, boundary_grav)
    inter = Gravity()
    @test isapprox(
        force(inter, dr12_grav, a1_grav, a2_grav),
        SVector(-0.266972, 0.0, 0.0)u"kg * m * s^-2";
        atol=1e-9u"kg * m * s^-2",
    )
    @test isapprox(
        potential_energy(inter, dr12_grav, a1_grav, a2_grav),
        -1.33486u"kg * m^2 * s^-2";
        atol=1e-9u"kg * m^2 * s^-2",
    )

    pr = HarmonicPositionRestraint(k=300_000.0u"kJ * mol^-1 * nm^-2", x0=c1)
    fs = force(pr, c2, boundary)
    @test isapprox(
        fs.f1,
        SVector(-90000.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    fs = force(pr, c1, boundary)
    @test isapprox(
        fs.f1,
        SVector(0.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(pr, c2, boundary),
        13500.0u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(pr, c1, boundary),
        0.0u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    b1 = HarmonicBond(k=300_000.0u"kJ * mol^-1 * nm^-2", r0=0.2u"nm")
    b2 = HarmonicBond(k=100_000.0u"kJ * mol^-1 * nm^-2", r0=0.6u"nm")
    fs = force(b1, c1, c2, boundary)
    @test isapprox(
        fs.f1,
        SVector(30000.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f2,
        SVector(-30000.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    fs = force(b2, c1, c3, boundary)
    @test isapprox(
        fs.f1,
        SVector(-20000.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f2,
        SVector(20000.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(b1, c1, c2, boundary),
        1500.0u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(b2, c1, c3, boundary),
        2000.0u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    # Test HarmonicBond at equilibrium distance
    b_eq = HarmonicBond(k=100_000.0u"kJ * mol^-1 * nm^-2", r0=0.3u"nm")
    fs_eq = force(b_eq, c1, c2, boundary)
    @test isapprox(
        fs_eq.f1,
        SVector(0.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(b_eq, c1, c2, boundary),
        0.0u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    b1 = MorseBond(D=100.0u"kJ * mol^-1", a=10.0u"nm^-1", r0=0.2u"nm")
    b2 = MorseBond(D=200.0u"kJ * mol^-1", a=5.0u"nm^-1" , r0=0.6u"nm")
    fs = force(b1, c1, c2, boundary)
    @test isapprox(
        fs.f1,
        SVector(465.0883158697, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f2,
        SVector(-465.0883158697, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    fs = force(b2, c1, c3, boundary)
    @test isapprox(
        fs.f1,
        SVector(-9341.5485409432, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f2,
        SVector(9341.5485409432, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(b1, c1, c2, boundary),
        39.9576400894u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(b2, c1, c3, boundary),
        590.4984884025u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    boundary_fene = CubicBoundary(20.0u"nm")
    c1_fene = SVector(2.3, 0.0, 0.0)u"nm"
    c2_fene = SVector(1.0, 0.0, 0.0)u"nm"
    kbT = 2.479u"kJ * mol^-1"
    b1 = FENEBond(k=10.0u"nm^-2" * kbT, r0=1.6u"nm", σ=1.0u"nm", ϵ=kbT)
    b2 = FENEBond(k=0.0u"nm^-2"  * kbT, r0=1.6u"nm", σ=1.0u"nm", ϵ=kbT)
    fs = force(b1, c1_fene, c2_fene, boundary_fene)
    @test isapprox(
        fs.f1,
        SVector(-94.8288735632, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f2,
        SVector(94.8288735632, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(b1, c1_fene, c2_fene, boundary_fene),
        34.2465108316u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    fs = force(b2, c1_fene, c2_fene, boundary_fene)
    @test isapprox(
        fs.f1,
        SVector(0.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f2,
        SVector(0.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(b2, c1_fene, c2_fene, boundary_fene),
        0.0u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    c3a = SVector(1.0, 1.2, 1.2)u"nm"
    a1 = HarmonicAngle(k=300.0u"kJ * mol^-1", θ0=0.8)
    fs = force(a1, c1, c2, c3a, boundary)
    @test isapprox(
        fs.f1,
        SVector(0.0, -31.1343284689, -31.1343284689)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f2,
        SVector(-21.9771730369, 14.6514486912, 14.6514486912)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f3,
        SVector(21.9771730369, 16.4828797777, 16.4828797777)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(a1, c1, c2, c3a, boundary),
        0.2908039228u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    # Test HarmonicAngle for collinear atoms (180 degrees)
    c3_colin = SVector(1.6, 1.0, 1.0)u"nm"
    a_colin = HarmonicAngle(k=100.0u"kJ * mol^-1", θ0=π)
    fs_colin = force(a_colin, c1, c2, c3_colin, boundary)
    @test isapprox(
        fs_colin.f1,
        SVector(0.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(a_colin, c1, c2, c3_colin, boundary),
        0.0u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    # Test HarmonicAngle for 90 degree angle
    c3_90 = SVector(1.3, 1.3, 1.0)u"nm"
    a_90 = HarmonicAngle(k=200.0u"kJ * mol^-1", θ0=π/2)
    fs_90 = force(a_90, c1, c2, c3_90, boundary)
    pe_90 = potential_energy(a_90, c1, c2, c3_90, boundary)
    @test isapprox(
        pe_90,
        0.0u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    boundary_cosine = CubicBoundary(10.0u"nm")
    c1_cosine = SVector(1.0, 0.0, 0.0)u"nm"
    c2_cosine = SVector(2.0, 0.0, 0.0)u"nm"
    c3_cosine = SVector(3.0, 0.0, 0.0)u"nm"
    c4_cosine = SVector(2.0, 1.0, 0.0)u"nm"
    ca1 = CosineAngle(k=10.0 * kbT, θ0=0.0)
    ca2 = CosineAngle(k=10.0 * kbT, θ0=π/2)
    fs = force(ca1, c1_cosine, c2_cosine, c3_cosine, boundary_cosine)
    @test isapprox(
        fs.f1,
        SVector(0.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f2,
        SVector(0.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f3,
        SVector(0.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    fs = force(ca2, c1_cosine, c2_cosine, c4_cosine, boundary_cosine)
    @test isapprox(
        fs.f1,
        SVector(0.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f2,
        SVector(0.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f3,
        SVector(0.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(ca1, c1_cosine, c2_cosine, c3_cosine, boundary_cosine),
        0.0u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(ca2, c1_cosine, c2_cosine, c3_cosine, boundary_cosine),
        24.79u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )
    @test isapprox(
        potential_energy(ca2, c1_cosine, c2_cosine, c4_cosine, boundary_cosine),
        49.58u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    a1 = UreyBradley(kangle=300.0u"kJ * mol^-1", θ0=0.8,
                     kbond=10_000.0u"kJ * mol^-1 * nm^-2", r0=0.3u"nm")
    fs = force(a1, c1, c2, c3a, boundary)
    @test isapprox(
        fs.f1,
        SVector(0.0, -152.4546720285, -152.4546720285)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f2,
        SVector(-21.9771730369, 14.6514486912, 14.6514486912)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        fs.f3,
        SVector(21.9771730369, 137.8032233372, 137.8032233372)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )
    @test isapprox(
        potential_energy(a1, c1, c2, c3a, boundary),
        1.7626664989u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    inter = MullerBrown()
    local_min_1 = SVector(  0.6234994049304005, 0.028037758528718367)u"nm"
    local_min_2 = SVector(-0.05001082299878202,  0.46669410487256247)u"nm"

    @test isapprox(
        Molly.force_muller_brown(inter, local_min_1),
        SVector(0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )

    @test isapprox(
        Molly.force_muller_brown(inter, local_min_2),
        SVector(0.0, 0.0)u"kJ * mol^-1 * nm^-1";
        atol=1e-9u"kJ * mol^-1 * nm^-1",
    )

    @test isapprox(
        Molly.potential_muller_brown(inter, local_min_1),
        -108.166724117u"kJ * mol^-1";
        atol=1e-7u"kJ * mol^-1",
    )

    sys_mb = System(
        atoms=[Atom(mass=1.0u"g/mol")],
        coords=[SVector(-0.5, 0.25)u"nm"],
        boundary=RectangularBoundary(Inf * u"nm"),
        general_inters=(MullerBrown(),),
    )
    # match_mode is :all by default, so this asserts exactly one warning is logged
    @test_logs (:warn, r"virial contribution for MullerBrown") begin
        for _ in 1:3
            virial(sys_mb)
        end
    end
    @test_throws ErrorException virial(sys_mb; strictness=:error)

    # RBTorsion tests
    # Use proper non-collinear geometry for torsion - atoms arranged in a dihedral
    c1t = SVector(0.0, 0.0, 0.0)u"nm"
    c2t = SVector(0.1, 0.0, 0.0)u"nm"
    c3t = SVector(0.2, 0.1, 0.0)u"nm"
    c4t = SVector(0.3, 0.1, 0.1)u"nm"
    boundary_rb = CubicBoundary(5.0u"nm")

    rb_coeffs = (1.0, 10.0, 20.0, 30.0, 5.0, 2.0) .* u"kJ * mol^-1"
    rb1 = RBTorsion(c0=rb_coeffs[1], c1=rb_coeffs[2], c2=rb_coeffs[3],
                    c3=rb_coeffs[4], c4=rb_coeffs[5], c5=rb_coeffs[6])

    fs = force(rb1, c1t, c2t, c3t, c4t, boundary_rb)
    @test isapprox(fs.f1, SVector(0.0, 0.0, 785.8213324448034)u"kJ * mol^-1 * nm^-1";
                   atol=1e-9u"kJ * mol^-1 * nm^-1")
    @test isapprox(fs.f2, SVector(-130.9702220741338, 130.9702220741338,
                                  -1047.7617765930711)u"kJ * mol^-1 * nm^-1";
                   atol=1e-9u"kJ * mol^-1 * nm^-1")
    @test isapprox(fs.f3, SVector(392.9106662224017, -392.9106662224017,
                                  0.0)u"kJ * mol^-1 * nm^-1";
                   atol=1e-9u"kJ * mol^-1 * nm^-1")
    @test isapprox(fs.f4, SVector(-261.9404441482678, 261.9404441482678,
                                  261.9404441482678)u"kJ * mol^-1 * nm^-1";
                   atol=1e-9u"kJ * mol^-1 * nm^-1")
    @test isapprox(norm(fs.f1 + fs.f2 + fs.f3 + fs.f4), 0.0u"kJ * mol^-1 * nm^-1";
                   atol=1e-9u"kJ * mol^-1 * nm^-1")

    pe = potential_energy(rb1, c1t, c2t, c3t, c4t, boundary_rb)
    @test isapprox(pe, 19.89752766583465u"kJ * mol^-1"; atol=1e-9u"kJ * mol^-1")

    # ψ = ϕ - 180°, so at ϕ = 180° the energy is the sum of the coefficients and
    #   at ϕ = 0° the odd coefficients change sign
    c1_trans = SVector(0.0, 0.1, 0.0)u"nm"
    c2_trans = SVector(0.0, 0.0, 0.0)u"nm"
    c3_trans = SVector(0.1, 0.0, 0.0)u"nm"
    c4_trans = SVector(0.1, -0.1, 0.0)u"nm"
    c4_cis   = SVector(0.1, 0.1, 0.0)u"nm"
    @test torsion_angle(c1_trans, c2_trans, c3_trans, c4_trans, boundary_rb) ≈ π
    @test potential_energy(rb1, c1_trans, c2_trans, c3_trans, c4_trans, boundary_rb) ≈
          sum(rb_coeffs)
    @test torsion_angle(c1_trans, c2_trans, c3_trans, c4_cis, boundary_rb) ≈ 0.0 atol=1e-12
    @test potential_energy(rb1, c1_trans, c2_trans, c3_trans, c4_cis, boundary_rb) ≈
          sum((-1)^n * rb_coeffs[n + 1] for n in 0:5)

    # The constant term does not contribute to the force
    rb_c0 = RBTorsion(c0=3.0u"kJ * mol^-1", c1=0.0u"kJ * mol^-1", c2=0.0u"kJ * mol^-1",
                      c3=0.0u"kJ * mol^-1", c4=0.0u"kJ * mol^-1", c5=0.0u"kJ * mol^-1")
    @test potential_energy(rb_c0, c1t, c2t, c3t, c4t, boundary_rb) ≈ 3.0u"kJ * mol^-1"
    @test iszero(force(rb_c0, c1t, c2t, c3t, c4t, boundary_rb).f1)

    # PeriodicTorsion tests
    pt1 = PeriodicTorsion(periodicities=(1, 2, 3), phases=(0.0, Float64(π/2), Float64(π)),
                          ks=(10.0u"kJ * mol^-1", 5.0u"kJ * mol^-1", 2.0u"kJ * mol^-1"),
                          proper=true)
    
    # Test with non-collinear atoms - forces should match expected values (regression test)
    fs = force(pt1, c1t, c2t, c3t, c4t, boundary_rb)
    @test isapprox(norm(fs.f1), 139.51649514944324u"kJ * mol^-1 * nm^-1"; atol=1e-9u"kJ * mol^-1 * nm^-1")
    @test isapprox(norm(fs.f2), 188.90622744571394u"kJ * mol^-1 * nm^-1"; atol=1e-9u"kJ * mol^-1 * nm^-1")
    @test isapprox(norm(fs.f3), 98.65305980755139u"kJ * mol^-1 * nm^-1"; atol=1e-9u"kJ * mol^-1 * nm^-1")
    @test isapprox(norm(fs.f4), 80.54988603092418u"kJ * mol^-1 * nm^-1"; atol=1e-9u"kJ * mol^-1 * nm^-1")
    
    # Test potential energy calculation
    pe = potential_energy(pt1, c1t, c2t, c3t, c4t, boundary_rb)
    @test isapprox(pe, 4.587951202894674u"kJ * mol^-1"; atol=1e-9u"kJ * mol^-1")
    
    # Test zero PeriodicTorsion
    pt_zero = zero(pt1)
    @test pt_zero.ks == (0.0u"kJ * mol^-1", 0.0u"kJ * mol^-1", 0.0u"kJ * mol^-1")
    
    # Test addition of PeriodicTorsion (ensure types match)
    pt2 = PeriodicTorsion(periodicities=(1, 2, 3), phases=(0.0, π/4, π/3),
                          ks=(1.0u"kJ * mol^-1", 2.0u"kJ * mol^-1", 3.0u"kJ * mol^-1"),
                          proper=true)
    pt_sum = pt1 + pt2
    @test pt_sum.ks[1] ≈ 11.0u"kJ * mol^-1"
    @test pt_sum.ks[2] ≈ 7.0u"kJ * mol^-1"
    @test pt_sum.ks[3] ≈ 5.0u"kJ * mol^-1"

    # Test improper torsion
    pt_improper = PeriodicTorsion(periodicities=(2,), phases=(Float64(π),),
                                  ks=(15.0u"kJ * mol^-1",), proper=false)
    pe_improper = potential_energy(pt_improper, c1t, c2t, c3t, c4t, boundary_rb)
    @test isapprox(pe_improper, 20.0u"kJ * mol^-1"; atol=1e-9u"kJ * mol^-1")

    htor = HarmonicTorsion(1000.0u"kJ/mol", -1.8)
    c1ht = SVector(27.151, 33.362, 10.650)u"Å"
    c2ht = SVector(28.260, 33.943, 11.096)u"Å"
    c3ht = SVector(28.605, 33.965, 12.503)u"Å"
    c4ht = SVector(28.638, 35.461, 12.900)u"Å"
    boundary_htor = CubicBoundary(Inf * u"Å")
    pe_htor = potential_energy(htor, c1ht, c2ht, c3ht, c4ht, boundary_htor)
    @test pe_htor ≈ 67.60869243622506u"kJ/mol"
    fs_htor = force(htor, c1ht, c2ht, c3ht, c4ht, boundary_htor)
    @test fs_htor.f1 ≈ SVector(-228.63867893470425,  398.16345029859656,  49.837063486781354)u"kJ * mol^-1 * Å^-1"
    @test fs_htor.f2 ≈ SVector( 242.87672193557964, -596.3836043695466 , -50.228876881052855)u"kJ * mol^-1 * Å^-1"
    @test fs_htor.f3 ≈ SVector( 324.1211893467139 ,  212.83417983707614, -82.80324255936942 )u"kJ * mol^-1 * Å^-1"
    @test fs_htor.f4 ≈ SVector(-338.3592323475893 , -14.614025766126122,  83.19505595364092 )u"kJ * mol^-1 * Å^-1"

    ff_cmap = MolecularForceField(
        joinpath.(ff_dir, ["charmm36.xml", "charmm36_water.xml"])...;
        strictness=:nowarn,
    )
    sys_cmap = System(joinpath(data_dir, "6mrr_equil.pdb"), ff_cmap)
    cmap = CMAPTorsion(48384, 24)
    cmap_data = sys_cmap.specific_inter_lists[5].data
    pe_cmap = potential_energy(cmap, sys_cmap.coords[379], sys_cmap.coords[381],
                        sys_cmap.coords[383], sys_cmap.coords[393], sys_cmap.coords[395],
                        sys_cmap.boundary, nothing, nothing, nothing, nothing, nothing, nothing,
                        nothing, nothing, nothing, nothing, nothing, nothing, cmap_data)
    @test pe_cmap ≈ -10.833264876u"kJ * mol^-1"
    fs_cmap = force(cmap, sys_cmap.coords[379], sys_cmap.coords[381], sys_cmap.coords[383],
                    sys_cmap.coords[393], sys_cmap.coords[395], sys_cmap.boundary,
                    nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing,
                    nothing, nothing, nothing, nothing, cmap_data)
    @test fs_cmap.f1 ≈ SVector(-1.033477158 , -1.186639956 ,  0.850729764 )u"kJ * mol^-1 * nm^-1"
    @test fs_cmap.f2 ≈ SVector(-12.152133492,  17.987633158, -38.576945178)u"kJ * mol^-1 * nm^-1"
    @test fs_cmap.f3 ≈ SVector( 25.299640846, -27.965252121,  73.477215636)u"kJ * mol^-1 * nm^-1"
    @test fs_cmap.f4 ≈ SVector(-27.701832125,  22.775084670, -83.963292267)u"kJ * mol^-1 * nm^-1"
    @test fs_cmap.f5 ≈ SVector( 15.587801928, -11.610825751,  48.212292045)u"kJ * mol^-1 * nm^-1"

    struct AlwaysShortcut end

    a1 = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ=1.0)
    a2 = Atom(charge=1.0, σ=0.2u"nm", ϵ=0.1u"kJ * mol^-1", λ=1.0)
    for inter in (
            LennardJones(),
            Mie(m=6, n=12),
            LennardJonesSoftCoreBeutler(α=1),
            LennardJonesSoftCoreGapsys(α=1),
        )
        @test isapprox(
            force(inter, dr12, a1, a1),
            SVector(16.0, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
            atol=1e-9u"kJ * mol^-1 * nm^-1",
        )
        @test isapprox(
            force(inter, dr13, a1, a1),
            SVector(-1.375509739, 0.0, 0.0)u"kJ * mol^-1 * nm^-1";
            atol=1e-9u"kJ * mol^-1 * nm^-1",
        )
        @test isapprox(
            potential_energy(inter, dr12, a1, a1),
            0.0u"kJ * mol^-1";
            atol=1e-9u"kJ * mol^-1",
        )
        @test isapprox(
            potential_energy(inter, dr13, a1, a1),
            -0.1170417309u"kJ * mol^-1";
            atol=1e-9u"kJ * mol^-1",
        )
    end

    # Test Mie potential with different m and n values
    # Redefine atoms for pairwise interactions (a1 was overwritten by UreyBradley above)
    a1_mie = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1", λ = 1.0)
    
    # Test Mie potential with m=4, n=6 (softer than LJ) - regression test
    mie_soft = Mie(m=4, n=6)
    f_soft = force(mie_soft, dr12, a1_mie, a1_mie)
    pe_soft = potential_energy(mie_soft, dr12, a1_mie, a1_mie)
    @test isapprox(norm(f_soft), 9.0u"kJ * mol^-1 * nm^-1"; atol=1e-9u"kJ * mol^-1 * nm^-1")
    @test isapprox(pe_soft, 0.0u"kJ * mol^-1"; atol=1e-9u"kJ * mol^-1")

    # Test Mie potential with m=12, n=24 (harder than LJ) - regression test
    mie_hard = Mie(m=12, n=24)
    f_hard = force(mie_hard, dr12, a1_mie, a1_mie)
    pe_hard = potential_energy(mie_hard, dr12, a1_mie, a1_mie)
    @test isapprox(norm(f_hard), 32.0u"kJ * mol^-1 * nm^-1"; atol=1e-9u"kJ * mol^-1 * nm^-1")
    @test isapprox(pe_hard, 0.0u"kJ * mol^-1"; atol=1e-9u"kJ * mol^-1")

    # Test soft-core with λ=0 (should give zero interaction)
    lj_sc_zero = LennardJonesSoftCoreBeutler(α=0.5)
    @test isapprox(
        potential_energy(lj_sc_zero, dr12, a1_mie, a1_mie),
        0.0u"kJ * mol^-1";
        atol=1e-9u"kJ * mol^-1",
    )

    # Test weight_special parameter
    coulomb_weighted = Coulomb(weight_special=0.5)
    f_full = force(Coulomb(), dr12, a1_mie, a1_mie)
    f_weighted = force(coulomb_weighted, dr12, a1_mie, a1_mie, u"kJ * mol^-1 * nm^-1", true)
    @test isapprox(f_weighted, f_full .* 0.5; atol=1e-9u"kJ * mol^-1 * nm^-1")

    pe_full = potential_energy(Coulomb(), dr12, a1_mie, a1_mie)
    pe_weighted = potential_energy(coulomb_weighted, dr12, a1_mie, a1_mie, u"kJ * mol^-1 * nm^-1", true)
    @test isapprox(pe_weighted, pe_full * 0.5; atol=1e-9u"kJ * mol^-1")

    # Test mixing rules with edge cases (zero values)
    a_zero = Atom(charge=0.0, σ=0.0u"nm", ϵ=0.0u"kJ * mol^-1")
    @test Molly.σ_mixing(Molly.LorentzMixing(), a1_mie, a_zero) ≈ 0.15u"nm"
    @test Molly.ϵ_mixing(Molly.LorentzMixing(), a1_mie, a_zero) ≈ 0.1u"kJ * mol^-1"
    @test Molly.σ_mixing(Molly.GeometricMixing(), a1_mie, a_zero) ≈ 0.0u"nm"
    @test Molly.ϵ_mixing(Molly.GeometricMixing(), a1_mie, a_zero) ≈ 0.0u"kJ * mol^-1"

    ljdc = LJDispersionCorrection([a1, a2], 1.0u"nm")
    @test ljdc.factor_6 + ljdc.factor_12 ≈ -0.00208532857855u"kJ * nm^3 * mol^-1"
    @test ljdc.cutoff == DistanceCutoff(1.0u"nm")
    @test_throws ArgumentError LJDispersionCorrection([a1, a2], ShiftedForceCutoff(1.0u"nm"))

    # The dispersion correction with the cutoffs it supports, compared with OpenMM and GROMACS
    # No pair is within the cutoff, so the energy of each system is the correction alone
    grid_coords = [SVector(2.0i + 0.5, 2.0j + 0.5, 2.0k + 0.5) for i in 0:4 for j in 0:4 for k in 0:3]
    grid_types = vcat(fill((0.3, 0.5), 50), fill((0.25, 0.1), 30), fill((0.35, 0.8), 20))
    grid_atoms = [Atom(index=i, mass=10.0u"g/mol", σ=(σ * u"nm"), ϵ=(ϵ * u"kJ * mol^-1"))
                  for (i, (σ, ϵ)) in enumerate(grid_types)]
    for (cutoff, E_openmm) in ((DistanceCutoff(1.0u"nm")             , -2.9833374390162641e-02),
                               (PolynomialCutoff(0.85u"nm", 1.0u"nm"), -3.7899060815880382e-02),
                               (PolynomialCutoff(0.6u"nm" , 1.0u"nm"), -6.1462753563729197e-02))
        sys_dc = System(atoms=grid_atoms, coords=(grid_coords .* u"nm"),
                        boundary=CubicBoundary(10.0u"nm"),
                        general_inters=(LJDispersionCorrection(grid_atoms, cutoff),))
        # OpenMM loses a few digits for a narrow switch, Molly integrates numerically
        @test potential_energy(sys_dc) ≈ E_openmm * u"kJ * mol^-1" rtol=1e-9
        dc_nounits = ustrip(only(sys_dc.general_inters))
        @test dc_nounits.factor_6 == ustrip(only(sys_dc.general_inters).factor_6)
        @test dc_nounits.cutoff isa typeof(cutoff).name.wrapper
    end

    # One atom type, without units, for the GROMACS comparison and the virial
    σ_dc, ϵ_dc, n_dc, V_dc, rs_dc, rc_dc = 0.3, 0.5, 100, 1000.0, 0.6, 1.0
    grid_atoms_1 = [Atom(index=i, mass=10.0, σ=σ_dc, ϵ=ϵ_dc) for i in 1:n_dc]
    function disp_sys(cutoff)
        return System(atoms=grid_atoms_1, coords=grid_coords, boundary=CubicBoundary(10.0),
                      general_inters=(LJDispersionCorrection(grid_atoms_1, cutoff),),
                      energy_units=NoUnits, force_units=NoUnits)
    end
    sys_cut, sys_shift = disp_sys(DistanceCutoff(rc_dc)), disp_sys(ShiftedPotentialCutoff(rc_dc))
    sys_switch = disp_sys(PolynomialCutoff(rs_dc, rc_dc))
    # GROMACS only corrects the r^-6 term, so the r^-12 term is taken away for the comparison
    E12_cut = 8π * n_dc^2 * ϵ_dc * σ_dc^12 / (9 * rc_dc^9 * V_dc)
    E12_shift = 4 * E12_cut - 2 * n_dc * ϵ_dc * σ_dc^12 / rc_dc^12
    @test potential_energy(sys_cut  ) - E12_cut   ≈ -0.030536288396 rtol=1e-6
    @test potential_energy(sys_shift) - E12_shift ≈  0.011827439070 rtol=1e-6

    # The virial is that of the pairs that the cutoff leaves out, checked against quadrature
    # Beyond the cutoff r ⋅ f = n ⋅ u for a term u ∝ r^-n
    W_tail = 12 * 4ϵ_dc * σ_dc^12 / (9 * rc_dc^9) - 6 * 4ϵ_dc * σ_dc^6 / (3 * rc_dc^3)
    W_factor = 2π * n_dc^2 / (3 * V_dc)
    @test virial(sys_cut)[1, 1] ≈ W_factor * W_tail rtol=1e-12
    # The shift does not change the forces
    @test virial(sys_shift) ≈ virial(sys_cut) rtol=1e-12
    # r^3 times minus the derivative of the part (1 - S)V that the switch leaves out
    V_lj(r) = 4ϵ_dc * ((σ_dc / r)^12 - (σ_dc / r)^6)
    dV_lj(r) = 4ϵ_dc * (-12 * σ_dc^12 / r^13 + 6 * σ_dc^6 / r^7)
    t_sw(r) = (r - rs_dc) / (rc_dc - rs_dc)
    S_sw(r) = 1 - 6 * t_sw(r)^5 + 15 * t_sw(r)^4 - 10 * t_sw(r)^3
    dS_sw(r) = (-30 * t_sw(r)^4 + 60 * t_sw(r)^3 - 30 * t_sw(r)^2) / (rc_dc - rs_dc)
    g_sw(r) = r^3 * -((1 - S_sw(r)) * dV_lj(r) - dS_sw(r) * V_lj(r))
    n_quad = 10_000
    h_quad = (rc_dc - rs_dc) / n_quad
    W_sw = h_quad / 3 * sum((i == 0 || i == n_quad ? 1 : (isodd(i) ? 4 : 2)) *
                            g_sw(rs_dc + i * h_quad) for i in 0:n_quad)
    @test virial(sys_switch)[1, 1] ≈ W_factor * (W_sw + W_tail) rtol=1e-8
    # The switched potential is continuous at the cutoff, so the virial is the energy
    @test virial(sys_switch)[1, 1] ≈ potential_energy(sys_switch) rtol=1e-12
    @test iszero(virial(sys_switch)[1, 2])

    # The double exponential dispersion correction, compared with OpenMM, which integrates the
    #   long-range correction of a CustomNonbondedForce numerically to about 1e-6
    α_dexp, β_dexp = 16.766, 4.427
    for (cutoff, E_openmm) in ((DistanceCutoff(1.0u"nm")             , -1.007956309089448e-03),
                               (PolynomialCutoff(0.85u"nm", 1.0u"nm"), -2.2610114789034285e-03),
                               (PolynomialCutoff(0.6u"nm" , 1.0u"nm"), -1.0006835524368521e-02))
        dc = DExpDispersionCorrection(grid_atoms, cutoff, α_dexp, β_dexp)
        sys_dc = System(atoms=grid_atoms, coords=(grid_coords .* u"nm"),
                        boundary=CubicBoundary(10.0u"nm"), general_inters=(dc,))
        @test potential_energy(sys_dc) ≈ E_openmm * u"kJ * mol^-1" rtol=1e-5
    end
    @test_throws ArgumentError DExpDispersionCorrection(grid_atoms, ShiftedForceCutoff(1.0u"nm"),
                                                        α_dexp, β_dexp)

    # One atom type, without units, against quadrature of the pair potential and its derivative
    dexp_ref = DoubleExponential(α=α_dexp, β=β_dexp)
    V_dexp(r) = potential_energy(dexp_ref, SVector(r, 0.0, 0.0), grid_atoms_1[1],
                                 grid_atoms_1[1], NoUnits)
    dV_dexp(r) = (V_dexp(r + 1e-6) - V_dexp(r - 1e-6)) / 2e-6
    simpson(f, a, b) = (b - a) / 3n_quad * sum((i in (0, n_quad) ? 1 : (isodd(i) ? 4 : 2)) *
                                               f(a + i * (b - a) / n_quad) for i in 0:n_quad)
    function dexp_disp_sys(cutoff)
        dc = DExpDispersionCorrection(grid_atoms_1, cutoff, α_dexp, β_dexp)
        return System(atoms=grid_atoms_1, coords=grid_coords, boundary=CubicBoundary(10.0),
                      general_inters=(dc,), energy_units=NoUnits, force_units=NoUnits)
    end
    sys_cut, sys_shift = dexp_disp_sys(DistanceCutoff(rc_dc)), dexp_disp_sys(ShiftedPotentialCutoff(rc_dc))
    sys_switch = dexp_disp_sys(PolynomialCutoff(rs_dc, rc_dc))
    E_factor = 2π * n_dc^2 / V_dc
    V_rc = V_dexp(rc_dc)
    I_tail = simpson(r -> r^2 * V_dexp(r), rc_dc, rc_dc + 10)
    I_sw = simpson(r -> r^2 * (1 - S_sw(r)) * V_dexp(r), rs_dc, rc_dc)
    @test potential_energy(sys_cut) ≈ E_factor * I_tail rtol=1e-9
    # The shift is left out within the cutoff, with one fewer partner per atom as in GROMACS
    @test potential_energy(sys_shift) ≈ E_factor * (I_tail + rc_dc^3 * V_rc / 3) -
                                        n_dc / 2 * V_rc rtol=1e-9
    @test potential_energy(sys_switch) ≈ E_factor * (I_tail + I_sw) rtol=1e-9
    # The virial of the pairs left out, -r^3 times the derivative of the part left out
    W_tail = simpson(r -> -r^3 * dV_dexp(r), rc_dc, rc_dc + 10) / 3
    W_sw = simpson(r -> -r^3 * ((1 - S_sw(r)) * dV_dexp(r) - dS_sw(r) * V_dexp(r)),
                   rs_dc, rc_dc) / 3
    @test virial(sys_cut)[1, 1] ≈ E_factor * W_tail rtol=1e-7
    @test virial(sys_shift) ≈ virial(sys_cut) rtol=1e-12
    @test virial(sys_switch)[1, 1] ≈ E_factor * (W_sw + W_tail) rtol=1e-7
    @test iszero(virial(sys_switch)[1, 2])

    InteractionList2Atoms([1, 2], [3, 4], [0.0, 0.0])
    @test_throws ArgumentError InteractionList2Atoms([1, 2], [3, 4], [0.0])

    # Indexing and iterating over specific interaction lists
    bond_1 = HarmonicBond(k=100.0u"kJ * mol^-1 * nm^-2", r0=0.1u"nm")
    bond_2 = HarmonicBond(k=200.0u"kJ * mol^-1 * nm^-2", r0=0.2u"nm")
    il2 = InteractionList2Atoms([1, 3], [2, 4], [bond_1, bond_2], ["b1", "b2"])
    @test length(il2) == 2
    @test eachindex(il2) == 1:2
    @test il2[1] == (i=1, j=2, inter=bond_1, type="b1")
    @test il2[end] == (i=3, j=4, inter=bond_2, type="b2")
    @test collect(il2) == [il2[1], il2[2]]
    @test [entry.i for entry in il2] == [1, 3]
    il1 = InteractionList1Atoms([2], [HarmonicPositionRestraint(
                    k=100.0u"kJ * mol^-1 * nm^-2", x0=SVector(1.0, 1.0, 1.0)u"nm")])
    @test il1[1].i == 2
    il3 = InteractionList3Atoms([1], [2], [3],
                                [HarmonicAngle(k=10.0u"kJ * mol^-1", θ0=2.0)])
    @test (il3[1].i, il3[1].j, il3[1].k) == (1, 2, 3)
    il4 = InteractionList4Atoms([1], [2], [3], [4],
                    [PeriodicTorsion(periodicities=[1], phases=[0.0], ks=[10.0u"kJ * mol^-1"])])
    @test (il4[1].i, il4[1].j, il4[1].k, il4[1].l) == (1, 2, 3, 4)
end

@testset "Cutoffs" begin
    c1 = SVector(1.0, 1.0, 1.0)u"nm"
    c2 = SVector(1.7, 1.0, 1.0)u"nm"
    c3 = SVector(2.0, 1.0, 1.0)u"nm"  # Distance of 1.0 nm > dist_cut (0.8 nm)
    c4 = SVector(1.95, 1.0, 1.0)u"nm"  # Distance of 0.95 nm > dist_cut (0.8 nm)
    a1 = Atom(charge=1.0, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1")
    boundary = CubicBoundary(2.0u"nm")
    dr12 = vector(c1, c2, boundary)
    dr13 = vector(c1, c3, boundary)
    dr14 = vector(c1, c4, boundary)
    dist_cut = 0.8u"nm"
    dist_act = 0.6u"nm"
    fu, eu = u"kJ * mol^-1 * nm^-1", u"kJ * mol^-1"

    cutoffs = [
        (NoCutoff()                           , -0.04196301990 * fu, -0.00492640193 * eu),
        (DistanceCutoff(dist_cut)             , -0.04196301990 * fu, -0.00492640193 * eu),
        (ShiftedPotentialCutoff(dist_cut)     , -0.04196301990 * fu, -0.00270785727 * eu),
        (ShiftedForceCutoff(dist_cut)         , -0.02537033587 * fu, -0.00104858887 * eu),
        (CubicSplineCutoff(dist_act, dist_cut), -0.06201171875 * fu, -0.00312500000 * eu),
        (PolynomialCutoff(dist_act, dist_cut) , -0.06716652806 * fu, -0.00246320097 * eu),
    ]

    for (cutoff, force_ref, pe_ref) in cutoffs
        inter = LennardJones(cutoff=cutoff)
        @test isapprox(
            force(inter, dr12, a1, a1)[1],
            force_ref;
            atol=1e-9u"kJ * mol^-1 * nm^-1",
        )
        @test isapprox(
            potential_energy(inter, dr12, a1, a1),
            pe_ref;
            atol=1e-9u"kJ * mol^-1",
        )

        # Test that force and potential energy are zero after the cutoff distance
        if !(cutoff isa NoCutoff)
            @test isapprox(
                force(inter, dr13, a1, a1)[1],
                0.0u"kJ * mol^-1 * nm^-1";
                atol=1e-12u"kJ * mol^-1 * nm^-1",
            )
            @test isapprox(
                potential_energy(inter, dr13, a1, a1),
                0.0u"kJ * mol^-1";
                atol=1e-12u"kJ * mol^-1",
            )
            @test isapprox(
                force(inter, dr14, a1, a1)[1],
                0.0u"kJ * mol^-1 * nm^-1";
                atol=1e-12u"kJ * mol^-1 * nm^-1",
            )
            @test isapprox(
                potential_energy(inter, dr14, a1, a1),
                0.0u"kJ * mol^-1";
                atol=1e-12u"kJ * mol^-1",
            )
        end
    end
end

@testset "Force is minus the energy gradient" begin
    # The reference values above check force and potential_energy separately, so also
    #   check that they are consistent with each other by finite differences
    boundary_fd = CubicBoundary(5.0u"nm")
    atom_i = Atom(index=1, atom_type=1, charge= 0.6, σ=0.25u"nm", ϵ=0.3u"kJ * mol^-1", λ=1.0)
    atom_j = Atom(index=2, atom_type=2, charge=-0.4, σ=0.32u"nm", ϵ=0.2u"kJ * mol^-1", λ=1.0)
    kbT = 2.479u"kJ * mol^-1"

    pairwise_inters_fd = (
        LennardJones(),
        LennardJones(cutoff=ShiftedPotentialCutoff(0.9u"nm")),
        LennardJones(cutoff=ShiftedForceCutoff(0.9u"nm")),
        LennardJones(cutoff=CubicSplineCutoff(0.5u"nm", 0.9u"nm")),
        LennardJonesSoftCoreBeutler(α=0.3),
        LennardJonesSoftCoreGapsys(α=0.85),
        SoftSphere(),
        Mie(m=5, n=10),
        DoubleExponential(α=12.159626, β=4.326311),
        Coulomb(),
        CoulombReactionField(dist_cutoff=0.9u"nm"),
        Yukawa(),
    )
    h_pair = 1e-7u"nm"
    dx = SVector(h_pair, zero(h_pair), zero(h_pair))
    for inter in pairwise_inters_fd
        for r in (0.3u"nm", 0.45u"nm", 0.7u"nm")
            dr = SVector(r, zero(r), zero(r))
            dU_dx = (potential_energy(inter, dr + dx, atom_i, atom_j) -
                     potential_energy(inter, dr - dx, atom_i, atom_j)) / 2h_pair
            @test isapprox(force(inter, dr, atom_i, atom_j)[1], -dU_dx;
                           rtol=1e-4, atol=1e-5u"kJ * mol^-1 * nm^-1")
        end
    end

    # Check every coordinate of a specific interaction against a central difference
    function test_energy_gradient(inter, coords, boundary)
        fs = force(inter, coords..., boundary)
        fs_atoms = [getproperty(fs, p) for p in propertynames(fs)]
        h = 1e-7 * oneunit(eltype(eltype(coords)))
        for ai in eachindex(coords)
            for d in 1:length(coords[ai])
                δ = SVector(ntuple(k -> (k == d ? h : zero(h)), length(coords[ai])))
                cs_p, cs_m = collect(coords), collect(coords)
                cs_p[ai] += δ
                cs_m[ai] -= δ
                dU_dx = (potential_energy(inter, cs_p..., boundary) -
                         potential_energy(inter, cs_m..., boundary)) / 2h
                @test isapprox(fs_atoms[ai][d], -dU_dx;
                               rtol=1e-4, atol=1e-4 * oneunit(dU_dx))
            end
        end
    end

    c1_fd = SVector(1.00, 1.00, 1.00)u"nm"
    c2_fd = SVector(1.23, 1.05, 0.97)u"nm"
    c3_fd = SVector(1.41, 1.22, 1.06)u"nm"
    c4_fd = SVector(1.55, 1.19, 1.28)u"nm"

    test_energy_gradient(HarmonicPositionRestraint(k=300.0u"kJ * mol^-1 * nm^-2", x0=c1_fd),
                         (c2_fd,), boundary_fd)
    test_energy_gradient(HarmonicBond(k=3000.0u"kJ * mol^-1 * nm^-2", r0=0.2u"nm"),
                         (c1_fd, c2_fd), boundary_fd)
    test_energy_gradient(MorseBond(D=100.0u"kJ * mol^-1", a=10.0u"nm^-1", r0=0.2u"nm"),
                         (c1_fd, c2_fd), boundary_fd)
    test_energy_gradient(FENEBond(k=10.0u"nm^-2" * kbT, r0=1.6u"nm", σ=1.0u"nm", ϵ=kbT),
                         (c1_fd, c2_fd), boundary_fd)
    test_energy_gradient(HarmonicAngle(k=300.0u"kJ * mol^-1", θ0=0.8),
                         (c1_fd, c2_fd, c3_fd), boundary_fd)
    test_energy_gradient(CosineAngle(k=10.0 * kbT, θ0=0.9),
                         (c1_fd, c2_fd, c3_fd), boundary_fd)
    test_energy_gradient(UreyBradley(kangle=300.0u"kJ * mol^-1", θ0=0.8,
                                     kbond=10_000.0u"kJ * mol^-1 * nm^-2", r0=0.3u"nm"),
                         (c1_fd, c2_fd, c3_fd), boundary_fd)
    test_energy_gradient(PeriodicTorsion(periodicities=(1, 2, 3),
                                         phases=(0.0, Float64(π / 2), Float64(π)),
                                         ks=(10.0u"kJ * mol^-1", 5.0u"kJ * mol^-1",
                                             2.0u"kJ * mol^-1"), proper=true),
                         (c1_fd, c2_fd, c3_fd, c4_fd), boundary_fd)
    test_energy_gradient(RBTorsion(c0=1.0u"kJ * mol^-1", c1=10.0u"kJ * mol^-1",
                                   c2=20.0u"kJ * mol^-1", c3=30.0u"kJ * mol^-1",
                                   c4=5.0u"kJ * mol^-1", c5=2.0u"kJ * mol^-1"),
                         (c1_fd, c2_fd, c3_fd, c4_fd), boundary_fd)
    test_energy_gradient(HarmonicTorsion(1000.0u"kJ * mol^-1", -1.8),
                         (c1_fd, c2_fd, c3_fd, c4_fd), boundary_fd)
end

@testset "Reaction field exclusion correction" begin
    rc = 1.1u"nm"
    boundary = CubicBoundary(3.0u"nm")
    eu, fu = u"kJ * mol^-1", u"kJ * mol^-1 * nm^-1"
    ke0 = Molly.coulomb_const

    @testset "single pair" begin
        # A ±1 pair 0.404 nm apart through the periodic boundary
        ϵr, ϵrf = 2.5, 80.0
        r = 0.404u"nm"
        atoms = [Atom(charge=1.0, mass=72.0u"g/mol"), Atom(charge=-1.0, mass=72.0u"g/mol")]
        coords = [SVector(0.2, 1.0, 1.0)u"nm", SVector(3.2u"nm" - r, 1.0u"nm", 1.0u"nm")]
        crf = CoulombReactionField(dist_cutoff=rc, solvent_dielectric=ϵrf, solute_dielectric=ϵr)
        ke = ke0 / ϵr
        krf, crf_c = Molly.reaction_field_constants(rc, ϵrf, ϵr)
        E_pair = -ke * (krf * r^2 - crf_c)
        E_self = -ke * crf_c
        excl(; kwargs...) = (Molly.reaction_field_exclusions(crf, 2, [(1, 2)]; kwargs...),)
        sys = System(atoms=atoms, coords=coords, boundary=boundary, specific_inter_lists=excl())
        @test isapprox(potential_energy(sys), E_pair + E_self; rtol=1e-12)
        @test isapprox(forces(sys)[1], SVector(2 * ke * krf * r, 0.0fu, 0.0fu); rtol=1e-12)
        sys_noself = System(sys; specific_inter_lists=excl(self=false))
        @test isapprox(potential_energy(sys_noself), E_pair; rtol=1e-12)

        # An isotropic deformation of the box gives the trace of the virial
        ε = 1e-6
        E_scaled(s) = potential_energy(System(sys; coords=coords .* (1 + s),
                                              boundary=CubicBoundary(3.0u"nm" * (1 + s))))
        dE_dε = (E_scaled(ε) - E_scaled(-ε)) / 2ε
        @test isapprox(tr(virial(sys, nothing; n_threads=1)), -dE_dε; atol=1e-6eu)

        # Beyond the cutoff only the self terms remain
        sys_far = System(sys; coords=[coords[1], coords[1] + SVector(1.2, 0.0, 0.0)u"nm"])
        @test isapprox(potential_energy(sys_far), E_self; rtol=1e-12)
        @test all(iszero, forces(sys_far))
    end

    @testset "matches GROMACS" begin
        # Coulomb (SR) and Coulomb-14 from gmx energy (GROMACS 2026.0, mixed precision) for a
        #   rerun of these coordinates with coulombtype = reaction-field, rcoulomb = 1.1, no
        #   LJ, a bonded ±1 pair (nrexcl = 1), a chain of 4 beads (nrexcl = 3, bonds 1-2, 2-3,
        #   3-4, [ pairs ] 1 4, fudgeQQ = 0.5) and two ions in a 3 nm cubic box
        charges = [1.0, -1.0, 0.5, -0.3, 0.2, -0.4, 1.0, -1.0]
        coords = [SVector(1.0, 1.0, 1.0), SVector(1.404, 1.0, 1.0), SVector(1.2, 1.7, 1.3),
                  SVector(1.5, 1.85, 1.35), SVector(1.75, 1.7, 1.15), SVector(2.05, 1.8, 1.0),
                  SVector(2.2, 0.9, 1.9), SVector(0.6, 2.6, 2.5)]u"nm"
        atoms = [Atom(charge=q, mass=72.0u"g/mol") for q in charges]
        eligible = trues(8, 8)
        for (i, j) in ((1, 2), (3, 4), (4, 5), (5, 6), (3, 5), (4, 6))
            eligible[i, j] = eligible[j, i] = false
        end
        special = falses(8, 8)
        special[3, 6] = special[6, 3] = true
        nf = DistanceNeighborFinder(eligible=eligible, special=special, dist_cutoff=1.2u"nm")

        for (ϵr, ϵrf, E_sr_gmx, E_14_gmx) in ((15.0, Inf, -13.707364, -1.021301),
                                              (2.5, 80.0, -80.766075, -6.127808))
            crf = CoulombReactionField(dist_cutoff=rc, solvent_dielectric=ϵrf,
                                       solute_dielectric=ϵr, weight_special=0.5)
            sys = System(atoms=atoms, coords=coords, boundary=boundary, pairwise_inters=(crf,),
                         specific_inter_lists=(
                                Molly.reaction_field_exclusions(crf, eligible, special),),
                         neighbor_finder=nf)
            dr_14 = vector(coords[3], coords[6], boundary)
            E_14 = potential_energy(crf, dr_14, atoms[3], atoms[6], eu, true)
            @test isapprox(E_14, E_14_gmx * eu; atol=1e-5eu)
            @test isapprox(potential_energy(sys) - E_14, E_sr_gmx * eu; atol=1e-4eu)

            # The exclusions keep the parameters they were built with
            crf_new = CoulombReactionField(dist_cutoff=1.0u"nm", solvent_dielectric=ϵrf,
                                           solute_dielectric=ϵr)
            @test_throws ArgumentError System(sys; pairwise_inters=(crf_new,))
        end
    end

    @testset "Float32 and devices match Float64 on CPU" begin
        function exclusion_system(T, AT)
            crf = CoulombReactionField(dist_cutoff=T(1.1), solvent_dielectric=T(Inf),
                                       solute_dielectric=T(15), coulomb_const=T(ustrip(ke0)))
            return System(
                atoms=to_device([Atom(charge=T(q), mass=T(10.0), σ=T(0.0), ϵ=T(0.0), λ=T(1.0))
                                 for q in (0.8, -0.5)], AT),
                coords=to_device([SVector{3, T}(0.1, 0.2, 0.15), SVector{3, T}(2.9, 2.8, 2.9)],
                                 AT),
                boundary=CubicBoundary(T(3.0)),
                specific_inter_lists=(Molly.reaction_field_exclusions(crf, 2, [(1, 2)];
                                                                      array_type=AT),),
                force_units=NoUnits,
                energy_units=NoUnits,
            )
        end
        sys_ref = exclusion_system(Float64, Array)
        E_ref, fs_ref = potential_energy(sys_ref), forces(sys_ref)
        for AT in array_list_metal, T in (Float32, Float64)
            (T == Float64 && AT <: MtlArray) && continue
            sys = exclusion_system(T, AT)
            @test isapprox(potential_energy(sys), E_ref; rtol=(T == Float32 ? 1e-5 : 1e-12))
            @test maximum(norm.(from_device(forces(sys)) .- fs_ref)) <
                        (T == Float32 ? 1e-4 : 1e-10)
        end
    end

    @testset "λ scaling" begin
        # A ±1 pair being inserted next to an environment ion
        coords = [SVector(1.0, 1.0, 1.0), SVector(1.3, 1.1, 1.0), SVector(1.6, 1.5, 1.2)]u"nm"
        dr12 = norm(vector(coords[1], coords[2], boundary))
        ϵr, ϵrf, λ = 2.5, 30.0, 0.3
        ke = ke0 / ϵr
        krf, crf_c = Molly.reaction_field_constants(rc, ϵrf, ϵr)
        # The correction and self terms of the inserted pair at full coupling
        E_ins = -ke * (krf * dr12^2 - crf_c) - ke * crf_c
        E_env = -ke * crf_c / 2 * 0.6^2
        atoms = [Atom(charge=1.0, mass=10.0u"g/mol", λ=λ, alch_role=Molly.InsertRole),
                 Atom(charge=-1.0, mass=10.0u"g/mol", λ=λ, alch_role=Molly.InsertRole),
                 Atom(charge=0.6, mass=10.0u"g/mol")]
        # The linear scheduler scales the effective charges by λ, so their product by λ^2,
        #   whereas GROMACS mixes the products of the end state charges linearly
        for (scheduler, E_ref) in ((Molly.LinearLambdaScheduler(), E_env + λ^2 * E_ins),
                                   (Molly.GROMACSLambdaRBFEScheduler(), E_env + λ * E_ins))
            crf = Molly.CoulombReactionFieldScaled(dist_cutoff=rc, solvent_dielectric=ϵrf,
                                                   solute_dielectric=ϵr, scheduler=scheduler)
            sys = System(atoms=atoms, coords=coords, boundary=boundary,
                         specific_inter_lists=(Molly.reaction_field_exclusions(crf, 3, [(1, 2)]),))
            @test isapprox(potential_energy(sys), E_ref; rtol=1e-10)
        end
    end

    @testset "invalid input" begin
        @test_throws ArgumentError Molly.reaction_field_exclusions(
                    CoulombReactionField(dist_cutoff=rc), 2, [(1, 3)])
        @test_throws ArgumentError Molly.reaction_field_exclusions(
                    CoulombReactionField(dist_cutoff=rc, use_neighbors=false), trues(2, 2))
        @test_throws ArgumentError Molly.CoulombReactionFieldExclusionData(dist_cutoff=rc,
                            solvent_dielectric=10.0, solute_dielectric=15.0)
    end

    @testset "setup" begin
        ff = MolecularForceField(joinpath(ff_dir, "testing", "ethanol_garnet.xml");
                custom_residue_templates=joinpath(ff_dir, "testing", "ethanol_garnet_residues.xml"))
        build(ec; kwargs...) = System(joinpath(data_dir, "ethanol_garnet.pdb"), ff;
                    nonbonded_method=SetupCoulombReactionField(exclusion_correction=ec),
                    dist_cutoff=1.0u"nm", kwargs...)
        sys_off, sys_on = build(false), build(true)
        excl = only(il for il in sys_on.specific_inter_lists
                    if il.data isa Molly.CoulombReactionFieldExclusionData)
        nf = sys_on.neighbor_finder
        @test length(excl.inters) ==
                length(Molly.find_excluded_pairs(nf.eligible, nf.special)) + length(sys_on)
        @test potential_energy(sys_on) ≈ potential_energy(sys_off) +
                potential_energy(sys_on; pairwise_inters=(), specific_inter_lists=(excl,))
        @test_throws ArgumentError build(true; neighbor_finder_type=Nothing, strictness=:nowarn)
    end
end

@testset "Ewald and PME" begin
    dist_cutoff = 0.9u"nm"
    E_openmm = -5.465127432466375u"kJ/mol"
    Fs_openmm = [
        SVector(-72.48152122617766, 5.6452093242736225 , 101.4156707298087  ),
        SVector(17.520231752234416, 4.071455080698861  , -37.701631053185295),
        SVector(30.858153727989023, -12.062341554089436, -32.14366235405959 ),
        SVector(-7.936279084919704, -14.215671548792962, -8.295642564943837 ),
        SVector(2.4095151618606145, 7.275822557366837  , 4.433671630065675  ),
        SVector(7.141770437453555 , 8.540348761741292  , 5.30999589638612   ),
        SVector(-97.27674352036883, 14.881678867954054 , 63.35431221886955  ),
        SVector(48.485910228223275, 4.532352998517133  , -21.51089738652309 ),
        SVector(71.2789625237053  , -18.668854487669485, -74.8618171164182  ),
    ] * u"kJ * mol^-1 * nm^-1"

    ff = MolecularForceField(joinpath(ff_dir, "tip3p.xml"))

    for AT in array_list_metal
        for T in (Float64, Float32)
            if T == Float64 && AT == MtlArray
                continue
            end
            sys_init = System(
                joinpath(data_dir, "water_3mol_cubic.pdb"),
                ff;
                array_type=AT,
                float_type=T,
                dist_cutoff=T(dist_cutoff),
                dist_buffer=zero(T(dist_cutoff)),
                nonbonded_method=SetupEwald(),
                dispersion_correction=false,
                center_coords=false,
                strictness=:nowarn,
            )
            sys = System(
                sys_init;
                pairwise_inters=(sys_init.pairwise_inters[2],),
                specific_inter_lists=(sys_init.specific_inter_lists[end],),
            )

            for n_threads in n_threads_list
                if n_threads > 1 && AT != Array
                    continue
                end
                @test potential_energy(sys; n_threads=n_threads) ≈ E_openmm atol=2e-4u"kJ/mol"
                fs = from_device(forces(sys; n_threads=n_threads))
                @test maximum(norm.(fs .- Fs_openmm)) < 5e-4u"kJ * mol^-1 * nm^-1"
                E_gi, fs_gi = AtomsCalculators.energy_forces(sys, sys.general_inters[1];
                                                             n_threads=n_threads)
                fs_gi2 = zero(fs_gi)
                E_gi2, fs_gi2 = AtomsCalculators.energy_forces!(fs_gi2, sys,
                                                sys.general_inters[1]; n_threads=n_threads)
                @test E_gi == E_gi2
                # Not guaranteed to be exact on GPU
                @test maximum(norm.(fs_gi .- fs_gi2)) < 1e-4u"kJ * mol^-1 * nm^-1"
            end
        end
    end

    pme_mesh_dims = (18, 19, 20)
    pme_data = (
        (
            "water_3mol_cubic.pdb",
            -5.460124320435284u"kJ/mol",
            [
                SVector(-72.57603365363543, 5.648072796188359  , 101.40821248959712 ),
                SVector(17.558243038254187, 4.075128117683555  , -37.70060863840432 ),
                SVector(30.881405092779705, -12.047169393065978, -32.137723916688024),
                SVector(-7.789998310481266, -14.185855369417702, -8.35080870148926  ),
                SVector(2.3519124244832277, 7.264285806008946  , 4.431212066763443  ),
                SVector(7.085282096874462 , 8.530075688459654  , 5.32165402278671   ),
                SVector(-97.20750157586099, 14.85484666061426  , 63.32187921636768  ),
                SVector(48.50069206640984 , 4.544995194749845  , -21.497171353580004),
                SVector(71.21703702929426 , -18.67010037709364 , -74.8362731945127  ),
            ] * u"kJ * mol^-1 * nm^-1",
        ),
        (
            "water_3mol_triclinic.pdb",
            -5.461196031062514u"kJ/mol",
            [
                SVector(-72.42120264368016 , 5.691981530694477  , 101.42104318240557 ),
                SVector(17.479150437776987 , 4.0540370559245105 , -37.70340648054405 ),
                SVector(30.81579291744146  , -12.071913504082112, -32.146120279797024),
                SVector(-7.9206682279130405, -14.187409961603702, -8.364883441632035 ),
                SVector(2.3887077140251414 , 7.267025286293812  , 4.440580554656442  ),
                SVector(7.142699528225474  , 8.538462949340726  , 5.330171779520562  ),
                SVector(-97.10424848645062 , 14.864897047240834 , 63.32009574641273  ),
                SVector(48.459298786113976 , 4.530578179190741  , -21.4941360532105  ),
                SVector(71.12951420225025  , -18.681760708802052, -74.84152091219767 ),
            ] * u"kJ * mol^-1 * nm^-1",
        ),
    )

    for (pdb_fp, E_openmm, Fs_openmm) in pme_data
        for AT in array_list_metal
            for T in (Float64, Float32)
                if T == Float64 && AT == MtlArray
                    continue
                end
                sys_init = System(
                    joinpath(data_dir, pdb_fp),
                    ff;
                    array_type=AT,
                    float_type=T,
                    dist_cutoff=T(dist_cutoff),
                    dist_buffer=zero(T(dist_cutoff)),
                    nonbonded_method=SetupPME(mesh_dims=pme_mesh_dims),
                    dispersion_correction=false,
                    center_coords=false,
                    strictness=:nowarn,
                )
                sys = System(
                    sys_init;
                    pairwise_inters=(sys_init.pairwise_inters[2],),
                    specific_inter_lists=(sys_init.specific_inter_lists[end],),
                )

                for n_threads in n_threads_list
                    if n_threads > 1 && AT != Array
                        continue
                    end
                    @test potential_energy(sys; n_threads=n_threads) ≈ E_openmm atol=2e-4u"kJ/mol"
                    fs = from_device(forces(sys; n_threads=n_threads))
                    @test maximum(norm.(fs .- Fs_openmm)) < 5e-4u"kJ * mol^-1 * nm^-1"
                    E_gi, fs_gi = AtomsCalculators.energy_forces(sys, sys.general_inters[1];
                                                                 n_threads=n_threads)
                    fs_gi2 = zero(fs_gi)
                    E_gi2, fs_gi2 = AtomsCalculators.energy_forces!(fs_gi2, sys,
                                                    sys.general_inters[1]; n_threads=n_threads)
                    @test abs(E_gi - E_gi2) < 1e-4u"kJ * mol^-1"
                    @test maximum(norm.(fs_gi .- fs_gi2)) < 1e-4u"kJ * mol^-1 * nm^-1"
                end
            end
        end
    end

    # The net charge correction contributes to the virial, so check the long range virial
    #   against a finite difference of the energy under affine box scaling for a system
    #   that is not neutral: tr(W) = -dU/dλ where coords -> λ*coords and boundary -> λ*boundary
    n_atoms = 40
    L = 2.0
    rng = Xoshiro(3)
    qs = randn(rng, n_atoms)
    qs .+= (4.0 - sum(qs)) / n_atoms # Net charge of 4
    atoms = [Atom(index=i, mass=1.0, charge=qs[i], σ=0.3, ϵ=0.2) for i in 1:n_atoms]
    coords_start = [SVector{3}(rand(rng, 3) .* L) for _ in 1:n_atoms]

    function scaled_system(method, λ)
        boundary = CubicBoundary(λ * L)
        inter = (method === :ewald ? Ewald(0.7) :
                    PME(0.7, atoms, boundary; mesh_dims=(16, 16, 16)))
        return System(
            atoms=atoms,
            coords=[λ .* c for c in coords_start],
            boundary=boundary,
            general_inters=(inter,),
            force_units=NoUnits,
            energy_units=NoUnits,
            strictness=:nowarn,
        )
    end

    for method in (:ewald, :pme)
        h = 1e-6
        dU_dλ = (potential_energy(scaled_system(method, 1 + h), nothing) -
                    potential_energy(scaled_system(method, 1 - h), nothing)) / (2h)
        @test tr(virial(scaled_system(method, 1.0), nothing; n_threads=1)) ≈ -dU_dλ rtol=1e-5
    end
end

@testset "Coulomb constant and permittivity" begin
    ff = MolecularForceField(joinpath(ff_dir, "tip3p.xml"))
    c0 = Molly.coulomb_const
    dist_cutoff = 0.9u"nm"

    # The electrostatic terms of a system, everything apart from Lennard-Jones and bonded terms
    function elec_components(sys)
        nb = find_neighbors(sys)
        pis = Tuple(inter for inter in sys.pairwise_inters if !(inter isa LennardJones))
        sils = Tuple(il for il in sys.specific_inter_lists if eltype(il.inters) <: EwaldExclusion)
        gis = Tuple(gi for gi in sys.general_inters if !(gi isa LJDispersionCorrection))
        return [
            potential_energy(sys, nb; pairwise_inters=pis, specific_inter_lists=(),
                             general_inters=()),
            potential_energy(sys, nb; pairwise_inters=(), specific_inter_lists=sils,
                             general_inters=()),
            potential_energy(sys, nb; pairwise_inters=(), specific_inter_lists=(),
                             general_inters=gis),
        ]
    end

    for AT in array_list, T in (Float64, Float32)
        rtol = (T == Float64 ? 1e-12 : 1e-5)
        for (method_1, method_2) in (
                    (SetupPME(), SetupPME(coulomb_const=(2 * c0))),
                    (SetupEwald(), SetupEwald(coulomb_const=(2 * c0))),
                    (SetupCoulombReactionField(), SetupCoulombReactionField(coulomb_const=(2 * c0))),
                    (DistanceCutoff(T(dist_cutoff)),
                     SetupCoulomb(cutoff=DistanceCutoff(T(dist_cutoff)), coulomb_const=(2 * c0))))
            sys_1, sys_2 = (System(joinpath(data_dir, "water_3mol_cubic.pdb"), ff; array_type=AT,
                                   float_type=T, dist_cutoff=T(dist_cutoff),
                                   dist_buffer=zero(T(dist_cutoff)), nonbonded_method=m,
                                   center_coords=false, strictness=:nowarn)
                            for m in (method_1, method_2))
            # Every electrostatic term uses the Coulomb constant of the setup type
            E_1, E_2 = elec_components(sys_1), elec_components(sys_2)
            @test all(isapprox.(E_2, 2 .* E_1; rtol=rtol))
            # The other terms are found by subtraction, so the tolerance is relative to the
            #   larger electrostatic terms
            @test isapprox(potential_energy(sys_2) - sum(E_2), potential_energy(sys_1) - sum(E_1);
                           atol=(rtol * sum(abs, E_2)))
        end

        # ϵr scales every term of Ewald summation by 1 / ϵr
        sys = System(joinpath(data_dir, "water_3mol_cubic.pdb"), ff; array_type=AT, float_type=T,
                     dist_cutoff=T(dist_cutoff), dist_buffer=zero(T(dist_cutoff)),
                     nonbonded_method=SetupPME(), center_coords=false, strictness=:nowarn)
        coul, excl, pme = sys.pairwise_inters[2], sys.specific_inter_lists[end], sys.general_inters[1]
        coul_ϵr = CoulombEwald(dist_cutoff=coul.dist_cutoff, error_tol=coul.error_tol, ϵr=2,
                               weight_special=coul.weight_special,
                               coulomb_const=coul.coulomb_const)
        @test coul_ϵr.ϵr isa T
        excl_ϵr = InteractionList2Atoms(excl.is, excl.js, excl.inters, excl.types,
                        Molly.EwaldExclusionData(coul.dist_cutoff; error_tol=coul.error_tol, ϵr=2))
        pme_ϵr = PME(coul.dist_cutoff, sys.atoms, sys.boundary; error_tol=coul.error_tol, ϵr=2,
                     mesh_dims=pme.mesh_dims)
        E_1 = potential_energy(sys; pairwise_inters=(coul,), specific_inter_lists=(excl,),
                               general_inters=(pme,))
        E_2 = potential_energy(sys; pairwise_inters=(coul_ϵr,), specific_inter_lists=(excl_ϵr,),
                               general_inters=(pme_ϵr,))
        @test E_2 ≈ E_1 / 2 rtol=rtol
        fs_1 = forces(sys; pairwise_inters=(coul,), specific_inter_lists=(excl,),
                      general_inters=(pme,))
        fs_2 = forces(sys; pairwise_inters=(coul_ϵr,), specific_inter_lists=(excl_ϵr,),
                      general_inters=(pme_ϵr,))
        @test maximum(norm.(from_device(fs_2) .- from_device(fs_1) ./ 2)) <
                        (T == Float64 ? 1e-10 : 1e-3)u"kJ * mol^-1 * nm^-1"
        ewald_1 = Ewald(coul.dist_cutoff; error_tol=coul.error_tol)
        ewald_2 = Ewald(coul.dist_cutoff; error_tol=coul.error_tol, ϵr=2)
        @test potential_energy(sys; pairwise_inters=(), specific_inter_lists=(),
                               general_inters=(ewald_2,)) ≈
              potential_energy(sys; pairwise_inters=(), specific_inter_lists=(),
                               general_inters=(ewald_1,)) / 2 rtol=rtol
        # The λ versions of CoulombEwald fold ϵr into the Coulomb constant
        coul_ϵr_λ = Molly.to_lambda_function(coul_ϵr, Molly.ScaledSoftCore(); float_type=T)
        @test coul_ϵr_λ.coulomb_const ≈ coul.coulomb_const / 2
    end
end

@testset "DPD interaction" begin
    r_c = 2.5
    a_param = 25.0
    γ_param = 4.5
    dt = 0.01
    σ_param = 3.0
    boundary = CubicBoundary(10.0)

    inter = DPDInteraction(a=a_param, γ=γ_param, σ=σ_param, r_c=r_c, dt=dt, key=UInt64(1))

    @test use_neighbors(inter)
    @test !use_neighbors(DPDInteraction(use_neighbors=false))

    a1 = Atom(index=1, mass=1.0, charge=0.0, σ=0.0, ϵ=0.0)
    a2 = Atom(index=2, mass=1.0, charge=0.0, σ=0.0, ϵ=0.0)
    c1 = SVector(1.0, 1.0, 1.0)
    c2 = SVector(1.5, 1.0, 1.0)
    v1 = SVector(0.0, 0.0, 0.0)
    v2 = SVector(0.0, 0.0, 0.0)
    dr = vector(c1, c2, boundary)
    r = norm(dr)

    # Conservative force only (zero velocities and σ = 0 so no random force)
    inter_cons = DPDInteraction(a=a_param, γ=γ_param, σ=0.0, r_c=r_c, dt=dt)
    f = force(inter_cons, dr, a1, a2, NoUnits, false, c1, c2, boundary, v1, v2, 0)
    w_R = 1 - r / r_c
    f_C_expected = a_param * w_R / r
    # The force should be in the +x direction (repulsive, pushing j away from i)
    @test isapprox(f, f_C_expected * dr; atol=1e-10)
    @test f[1] > 0.0

    # Conservative potential energy
    pe = potential_energy(inter_cons, dr, a1, a2, NoUnits)
    pe_expected = (a_param / 2) * r_c * w_R^2
    @test isapprox(pe, pe_expected; atol=1e-10)

    # Force is zero at and beyond cutoff
    c3 = SVector(3.5, 1.0, 1.0)
    dr_cutoff = vector(c1, c3, boundary)
    f_cutoff = force(inter, dr_cutoff, a1, a2, NoUnits, false, c1, c3, boundary, v1, v2, 0)
    @test iszero(f_cutoff)
    @test iszero(potential_energy(inter, dr_cutoff, a1, a2, NoUnits))

    c4 = SVector(4.0, 1.0, 1.0)
    dr_beyond = vector(c1, c4, boundary)
    f_beyond = force(inter, dr_beyond, a1, a2, NoUnits, false, c1, c4, boundary, v1, v2, 0)
    @test iszero(f_beyond)
    @test iszero(potential_energy(inter, dr_beyond, a1, a2, NoUnits))

    # Dissipative force: approaching particles should experience damping
    v1_approach = SVector(1.0, 0.0, 0.0)
    v2_still = SVector(0.0, 0.0, 0.0)
    inter_nodiss = DPDInteraction(a=0.0, γ=γ_param, σ=0.0, r_c=r_c, dt=dt)
    f_diss = force(inter_nodiss, dr, a1, a2, NoUnits, false, c1, c2, boundary,
                   v1_approach, v2_still, 0)
    # Dissipative force on j should push j away from i (same direction as approach)
    @test f_diss[1] > 0.0
    # Force should be purely along x axis
    @test isapprox(f_diss[2], 0.0; atol=1e-10)
    @test isapprox(f_diss[3], 0.0; atol=1e-10)

    # Receding particles: dissipative force should pull them back
    v1_recede = SVector(-1.0, 0.0, 0.0)
    f_diss_recede = force(inter_nodiss, dr, a1, a2, NoUnits, false, c1, c2, boundary,
                          v1_recede, v2_still, 0)
    @test f_diss_recede[1] < 0.0

    # With all terms included the pair forces are equal and opposite and act
    # along the line of centers, conserving linear and angular momentum
    c5 = SVector(1.2, 1.3, 1.6)
    v5 = SVector(0.5, -0.2, 0.1)
    v6 = SVector(-0.3, 0.4, 0.2)
    dr_gen = vector(c1, c5, boundary)
    f_ij = force(inter, dr_gen , a1, a2, NoUnits, false, c1, c5, boundary, v5, v6, 7)
    f_ji = force(inter, -dr_gen, a2, a1, NoUnits, false, c5, c1, boundary, v6, v5, 7)
    @test f_ij == -f_ji
    @test !iszero(f_ij)
    @test isapprox(abs(dot(f_ij, dr_gen)), norm(f_ij)*norm(dr_gen); atol=1e-10)

    # Random noise symmetry: dpd_gaussian is symmetric in particle indices
    for step in 1:10
        @test Molly.dpd_gaussian(1, 2, step, 1) == Molly.dpd_gaussian(2, 1, step, 1)
        @test Molly.dpd_gaussian(5, 13, step, 1) == Molly.dpd_gaussian(13, 5, step, 1)
    end

    # Random noise has the correct covariance
    N = 100000
    covar = cov([
        [Molly.dpd_gaussian(1, 2, s, 1) for s in 1:N];;
        [Molly.dpd_gaussian(1, 3, s, 1) for s in 1:N];;
        [Molly.dpd_gaussian(1, 2, s, 2) for s in 1:N];;
        [Molly.dpd_gaussian(s, 1, 1, 2) for s in 5:N+4];;
        [Molly.dpd_gaussian(s, 2, 1, 2) for s in 5:N+4];;
        [Molly.dpd_gaussian(s, 10000000, 1, 2) for s in 1:N];;
        [Molly.dpd_gaussian(s, 10000001, 1, 2) for s in 1:N];;
    ])
    for i in 1:size(covar, 1)
        for j in 1:size(covar, 2)
            if i == j
                @test abs(covar[i, j] - 1.0) < 0.02
            else
                @test abs(covar[i, j]) < 0.02
            end
        end
    end
end
