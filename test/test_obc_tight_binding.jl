@testitem "Open-boundary tight-binding geometry" begin
    using Random
    using LinearAlgebra
    import SmoQyDQMC.LatticeUtilities as lu

    function square_parameters(L; periodic=(false, false), η=nothing, seed=1234)
        unit_cell = lu.UnitCell(
            lattice_vecs=[[1.0, 0.0], [0.0, 1.0]],
            basis_vecs=[[0.0, 0.0]],
        )
        lattice = lu.Lattice(L=[L, L], periodic=collect(periodic))
        geometry = ModelGeometry(unit_cell, lattice)
        bonds = [
            lu.Bond(orbitals=(1, 1), displacement=[1, 0]),
            lu.Bond(orbitals=(1, 1), displacement=[0, 1]),
            lu.Bond(orbitals=(1, 1), displacement=[1, 1]),
            lu.Bond(orbitals=(1, 1), displacement=[1, -1]),
        ]
        kwargs = isnothing(η) ? NamedTuple() : (; η=collect(η))
        model = TightBindingModel(
            model_geometry=geometry,
            t_bonds=bonds,
            t_mean=[1.0, 1.0, 0.25, 0.25],
            t_std=zeros(4),
            ϵ_mean=[0.0],
            ϵ_std=[0.0],
            μ=0.0;
            kwargs...,
        )
        parameters = TightBindingParameters(
            tight_binding_model=model,
            model_geometry=geometry,
            rng=Xoshiro(seed),
        )
        return (; unit_cell, lattice, geometry, bonds, model, parameters)
    end

    for (L, expected) in ((2, [2, 2, 1, 1]), (3, [6, 6, 4, 4]))
        setup = square_parameters(L)
        p = setup.parameters
        @test has_open_boundaries(setup.geometry)
        @test length.(p.bond_slices) == expected
        @test size(p.neighbor_table) == (2, sum(expected))
        @test length(p.t) == sum(expected)
        @test p.periodic == [false, false]

        # Every OBC edge must have exactly the displacement of its physical bond;
        # in particular there can be no periodic wrap edge.
        for (bond_index, slice) in enumerate(p.bond_slices)
            displacement = setup.bonds[bond_index].displacement
            for edge in slice
                i, j = p.neighbor_table[:, edge]
                li = zeros(Int, 2)
                lj = zeros(Int, 2)
                lu.unitcell_to_loc!(li, i, setup.lattice)
                lu.unitcell_to_loc!(lj, j, setup.lattice)
                @test lj - li == collect(displacement)
            end
        end
    end

    # Mixed boundaries retain all translated bonds in the periodic direction and
    # only physical bonds in the open direction.
    mixed = square_parameters(3; periodic=(true, false))
    @test length.(mixed.parameters.bond_slices)[1:2] == [9, 6]
    @test TightBindingModel(
        model_geometry=mixed.geometry,
        t_bonds=mixed.bonds[1:1], t_mean=[1.0], t_std=[0.0],
        ϵ_mean=[0.0], ϵ_std=[0.0], μ=0.0, η=[0.125, 0.0],
    ) isa TightBindingModel
    @test_throws ArgumentError TightBindingModel(
        model_geometry=mixed.geometry,
        t_bonds=mixed.bonds[1:1], t_mean=[1.0], t_std=[0.0],
        ϵ_mean=[0.0], ϵ_std=[0.0], μ=0.0, η=[0.0, 0.125],
    )

    # The original all-PBC path still has exactly one translated edge per cell and
    # remains deterministic for a fixed seed.
    pbc1 = square_parameters(3; periodic=(true, true), seed=777)
    pbc2 = square_parameters(3; periodic=(true, true), seed=777)
    @test !has_open_boundaries(pbc1.geometry)
    @test length.(pbc1.parameters.bond_slices) == fill(9, 4)
    @test pbc1.parameters.neighbor_table == pbc2.parameters.neighbor_table
    @test pbc1.parameters.t == pbc2.parameters.t

    # Unsupported translational and checkerboard paths fail loudly for OBC.
    obc = square_parameters(2)
    @test_throws ArgumentError initialize_correlation_measurements!(
        measurement_container=initialize_measurement_container(obc.geometry, 1.0, 0.1),
        model_geometry=obc.geometry,
        correlation="density",
        pairs=[(1, 1)],
        time_displaced=false,
    )
    fpi = FermionPathIntegral(
        tight_binding_parameters=obc.parameters,
        β=1.0,
        Δτ=0.1,
    )
    @test_throws ArgumentError initialize_propagators(fpi; symmetric=false, checkerboard=true)
    @test length(initialize_propagators(fpi; symmetric=false, checkerboard=false)) == 10
end

@testitem "OBC single-supercell Hamiltonian oracle" begin
    using Random
    using LinearAlgebra
    import SmoQyDQMC.LatticeUtilities as lu

    function hopping_matrix(parameters)
        nsites = length(parameters.ϵ)
        K = zeros(ComplexF64, nsites, nsites)
        for edge in axes(parameters.neighbor_table, 2)
            i, j = parameters.neighbor_table[:, edge]
            tij = parameters.t[edge]
            K[i, j] -= tij
            K[j, i] -= conj(tij)
        end
        return K
    end

    function conventional_obc(L)
        unit_cell = lu.UnitCell(
            lattice_vecs=[[1.0, 0.0], [0.0, 1.0]],
            basis_vecs=[[0.0, 0.0]],
        )
        lattice = lu.Lattice(L=[L, L], periodic=[false, false])
        geometry = ModelGeometry(unit_cell, lattice)
        bonds = [
            lu.Bond(orbitals=(1, 1), displacement=[1, 0]),
            lu.Bond(orbitals=(1, 1), displacement=[0, 1]),
        ]
        model = TightBindingModel(
            model_geometry=geometry, t_bonds=bonds,
            t_mean=[1.0, 1.0], t_std=[0.0, 0.0],
            ϵ_mean=[0.0], ϵ_std=[0.0], μ=0.0,
        )
        return TightBindingParameters(
            tight_binding_model=model, model_geometry=geometry, rng=Xoshiro(1),
        )
    end

    function single_supercell(L)
        super_lattice = lu.Lattice(L=[1, 1], periodic=[true, true])
        basis = Vector{Vector{Float64}}()
        site = Dict{Tuple{Int,Int},Int}()
        for y in 0:L-1, x in 0:L-1
            # LatticeUtilities numbers x first for a one-orbital square lattice.
            push!(basis, [Float64(x), Float64(y)])
            site[(x, y)] = length(basis)
        end
        unit_cell = lu.UnitCell(
            lattice_vecs=[[Float64(L), 0.0], [0.0, Float64(L)]],
            basis_vecs=basis,
        )
        geometry = ModelGeometry(unit_cell, super_lattice)
        bonds = lu.Bond{2}[]
        for y in 0:L-1, x in 0:L-2
            push!(bonds, lu.Bond(orbitals=(site[(x, y)], site[(x + 1, y)]), displacement=[0, 0]))
        end
        for y in 0:L-2, x in 0:L-1
            push!(bonds, lu.Bond(orbitals=(site[(x, y)], site[(x, y + 1)]), displacement=[0, 0]))
        end
        model = TightBindingModel(
            model_geometry=geometry, t_bonds=bonds,
            t_mean=ones(length(bonds)), t_std=zeros(length(bonds)),
            ϵ_mean=zeros(L^2), ϵ_std=zeros(L^2), μ=0.0,
        )
        return TightBindingParameters(
            tight_binding_model=model, model_geometry=geometry, rng=Xoshiro(1),
        )
    end

    for L in (2, 3)
        conventional = conventional_obc(L)
        oracle = single_supercell(L)
        @test hopping_matrix(conventional) == hopping_matrix(oracle)
        @test eigvals(Hermitian(real(hopping_matrix(conventional)))) ≈
              eigvals(Hermitian(real(hopping_matrix(oracle)))) atol=1e-14 rtol=0
    end
end
