@testset verbose=true "CombinedGridNeighborhoodSearch" begin
    f(point, neighbor, pos_diff, distance) = neighbor

    function neighbor_sums(foreach_point_, system_coords, neighbor_coords, nhs)
        results = zeros(Int, size(system_coords, 2))
        foreach_point_(system_coords, neighbor_coords, nhs;
                       parallelization_backend = SerialBackend()) do point, neighbors
            results[point] = mapreduce_neighbor(f, +, neighbors; init = 0)
        end

        return results
    end

    # Reference results with a separate `GridNeighborhoodSearch`.
    function neighbor_sums_expected(system_coords, neighbor_coords, cell_list,
                                    search_radius)
        cell_list_ = PointNeighbors.copy_cell_list(cell_list, search_radius, nothing)
        nhs_reference = GridNeighborhoodSearch{3}(; search_radius,
                                                  n_points = size(neighbor_coords, 2),
                                                  cell_list = cell_list_)
        initialize!(nhs_reference, system_coords, neighbor_coords)

        return neighbor_sums(foreach_point, system_coords, neighbor_coords, nhs_reference)
    end

    search_radius = 2.5

    # Three point sets in the same domain:
    # a perturbed grid, random points, and only a few points.
    coords1 = point_cloud((4, 8, 9), search_radius, shuffle = true)
    coords2 = 1 .+ 11 * rand(Random.Xoshiro(1), 3, 70)
    coords3 = 1 .+ 11 * rand(Random.Xoshiro(2), 3, 5)
    coords = [coords1, coords2, coords3]

    cell_list = FullGridCellList(; min_corner = minimum(reduce(hcat, coords), dims = 2),
                                 max_corner = maximum(reduce(hcat, coords), dims = 2),
                                 search_radius)
    template = GridNeighborhoodSearch{3}(; cell_list)
    nhs = CombinedGridNeighborhoodSearch(template, search_radius, size.(coords, 2))

    for (point_set, coords_) in enumerate(coords)
        initialize!(nhs, point_set, coords_)
    end

    @testset "Point Set Pair ($system_index, $neighbor_index)" for system_index in 1:3,
                                                                   neighbor_index in 1:3
        system_coords = coords[system_index]
        neighbor_coords = coords[neighbor_index]
        pair = grid_nhs_pair(nhs, system_index, neighbor_index)

        results_expected = neighbor_sums_expected(system_coords, neighbor_coords, cell_list,
                                                  search_radius)

        @testset "$(nameof(foreach_point_))" for foreach_point_ in (foreach_point,
                                                  foreach_point_unsafe)
            results = neighbor_sums(foreach_point_, system_coords, neighbor_coords, pair)

            @test results == results_expected
        end
    end

    @testset "Update" begin
        # Move the points of the second point set.
        coords2_new = coords2 .+ 0.3 .* randn(Random.Xoshiro(4), size(coords2))
        update!(nhs, 2, coords2_new)

        results_expected = neighbor_sums_expected(coords1, coords2_new, cell_list,
                                                  search_radius)
        results = neighbor_sums(foreach_point, coords1, coords2_new,
                                grid_nhs_pair(nhs, 1, 2))
        @test results == results_expected

        # The pair is a view of the cell lists of the combined search.
        pair = grid_nhs_pair(nhs, 1, 2)
        @test pair.system_search === nhs.searches[1]
        @test pair.neighbor_search === nhs.searches[2]

        # The cell lists can only be initialized or updated for each point set.
        pair = grid_nhs_pair(nhs, 2, 1)
        @test_throws ArgumentError initialize!(pair, coords2, coords1)
        @test_throws ArgumentError update!(pair, coords2, coords1)
    end

    @testset "Sorting Points" begin
        (; min_corner, max_corner) = cell_list
        template_sorting = SortingGridNeighborhoodSearch{3}(; min_corner, max_corner)
        nhs_sorting = CombinedGridNeighborhoodSearch(template_sorting, search_radius,
                                                     size.(coords, 2))
        initialize!(nhs_sorting, 1, coords1)
        initialize!(nhs_sorting, 2, coords2)

        pair = grid_nhs_pair(nhs_sorting, 1, 2)
        @test sorts_points(pair)
        @test !sorts_points(grid_nhs_pair(nhs, 1, 2))

        # Reorder both point sets with the permutations of their own cell lists
        perm1 = point_permutation(grid_nhs_pair(nhs_sorting, 1, 1))
        perm2 = point_permutation(pair)
        @test perm2 == point_permutation(grid_nhs_pair(nhs_sorting, 2, 2))
        @test sort(perm1) == axes(coords1, 2)
        @test sort(perm2) == axes(coords2, 2)

        # Sums of the original indices of the neighbors
        results_expected = zeros(Int, size(coords1, 2))
        foreach_point_neighbor(coords1, coords2, grid_nhs_pair(nhs, 1, 2),
                               parallelization_backend = SerialBackend()) do point,
                                                                             neighbor,
                                                                             pos_diff,
                                                                             distance
            results_expected[point] += neighbor
        end

        results = zeros(Int, size(coords1, 2))
        foreach_point_neighbor(coords1[:, perm1], coords2[:, perm2],
                               pair,
                               parallelization_backend = SerialBackend()) do point,
                                                                             neighbor,
                                                                             pos_diff,
                                                                             distance
            results[point] += perm2[neighbor]
        end

        # Point `i` of the sorted points is point `perm1[i]` of the original points.
        @test results == results_expected[perm1]
    end

    @testset verbose=true "Mixed Precision" begin
        # All neighbors of all points with `pos_diff` and `distance`.
        function neighbor_pairs(foreach_point_neighbor_, system_coords, neighbor_coords,
                                nhs)
            pairs = Dict{Tuple{Int, Int}, Any}()
            function collect_pair(i, j, pos_diff, distance)
                pairs[(i, j)] = (pos_diff, distance)
            end
            foreach_point_neighbor_(collect_pair, system_coords, neighbor_coords, nhs;
                                    parallelization_backend = SerialBackend())

            return pairs
        end

        # Brute force reference in `Float64`.
        function neighbor_pairs_reference(system_coords, neighbor_coords, search_radius,
                                          periodic_size)
            pairs = Dict{Tuple{Int, Int}, Any}()
            for i in axes(system_coords, 2), j in axes(neighbor_coords, 2)
                pos_diff = system_coords[:, i] - neighbor_coords[:, j]
                if !isnothing(periodic_size)
                    pos_diff -= periodic_size .* round.(pos_diff ./ periodic_size)
                end
                distance = sqrt(sum(abs2, pos_diff))

                if distance <= search_radius
                    pairs[(i, j)] = (pos_diff, distance)
                end
            end

            return pairs
        end

        function test_pairs(pairs, pairs_expected, search_radius)
            @test keys(pairs) == keys(pairs_expected)
            @test all(eltype(pos_diff) == Float32 && distance isa Float32
                      for (pos_diff, distance) in values(pairs))

            # The relative coordinates are rounded to `Float32` once, so the errors are
            # in the order of the machine epsilon relative to the search radius.
            # With `Float32` coordinates, the error would be in the order of
            # `eps(1.0f6) = 0.0625`, which is larger than the search radius.
            atol = 8 * eps(search_radius)
            @test all(isapprox(pairs[key][1], pairs_expected[key][1]; atol) &&
                      isapprox(pairs[key][2], pairs_expected[key][2]; atol)
                      for key in keys(pairs_expected))
        end

        # Points far away from the origin, so that `Float32` coordinates would not be
        # accurate enough.
        offset = 1.0e6
        coords_mixed = [offset .+ 2 * rand(Random.Xoshiro(5), 3, 150),
            offset .+ 2 * rand(Random.Xoshiro(6), 3, 100)]

        @testset "$periodic_name" for periodic_name in ("Non-Periodic", "Periodic")
            if periodic_name == "Periodic"
                # The cell size `2 / 6` is not exactly representable in `Float32`.
                search_radius_ = 0.3f0
                periodic_box = PeriodicBox(min_corner = fill(Float32(offset), 3),
                                           max_corner = fill(Float32(offset + 2), 3))
                periodic_size = 2.0
            else
                search_radius_ = 0.25f0
                periodic_box = nothing
                periodic_size = nothing
            end

            min_corner = fill(offset, 3)
            max_corner = fill(offset + 2, 3)
            template_mixed = SortingGridNeighborhoodSearch{3}(; min_corner, max_corner,
                                                              periodic_box)
            nhs_mixed = CombinedGridNeighborhoodSearch(template_mixed, search_radius_,
                                                       size.(coords_mixed, 2))

            for (point_set, coords_) in enumerate(coords_mixed)
                initialize!(nhs_mixed, point_set, coords_)
            end

            sorted_coords = [coords_[:, point_permutation(grid_nhs_pair(nhs_mixed, i, i))]
                             for (i, coords_) in enumerate(coords_mixed)]

            @testset "Point Set Pair ($i, $j)" for i in 1:2, j in 1:2
                pair = grid_nhs_pair(nhs_mixed, i, j)
                pairs_expected = neighbor_pairs_reference(sorted_coords[i],
                                                          sorted_coords[j],
                                                          search_radius_, periodic_size)

                @testset "$(nameof(loop))" for loop in (foreach_point_neighbor,
                                                foreach_point_neighbor_unsafe)
                    pairs = neighbor_pairs(loop, sorted_coords[i], sorted_coords[j],
                                           pair)
                    test_pairs(pairs, pairs_expected, search_radius_)
                end

                # The coordinates passed to the neighbor loop are not used.
                # Only the relative coordinates stored in the last update are used.
                pairs = neighbor_pairs(foreach_point_neighbor,
                                       fill(NaN, size(sorted_coords[i])),
                                       fill(NaN, size(sorted_coords[j])), pair)
                test_pairs(pairs, pairs_expected, search_radius_)
            end

            @testset "Update" begin
                # Move the (sorted) points of the second point set and sort them again.
                coords_moved = sorted_coords[2] .+
                               0.1 .* randn(Random.Xoshiro(7), size(sorted_coords[2]))
                if periodic_name == "Non-Periodic"
                    coords_moved = clamp.(coords_moved, offset, offset + 2)
                end
                update!(nhs_mixed, 2, coords_moved)
                perm = point_permutation(grid_nhs_pair(nhs_mixed, 2, 2))
                coords_moved = coords_moved[:, perm]

                pair = grid_nhs_pair(nhs_mixed, 1, 2)
                pairs_expected = neighbor_pairs_reference(sorted_coords[1], coords_moved,
                                                          search_radius_, periodic_size)
                pairs = neighbor_pairs(foreach_point_neighbor, sorted_coords[1],
                                       coords_moved, pair)
                test_pairs(pairs, pairs_expected, search_radius_)
            end
        end

        @testset "Same Type" begin
            # With coordinates of the same type as the search radius, the relative
            # coordinates are not used.
            coords32 = Float32.(coords_mixed[1] .- offset)
            template32 = SortingGridNeighborhoodSearch{3}(; min_corner = zeros(Float32, 3),
                                                          max_corner = fill(2.0f0, 3))
            nhs32 = CombinedGridNeighborhoodSearch(template32, 0.25f0, (size(coords32, 2),))
            initialize!(nhs32, 1, coords32)

            @test isempty(nhs32.searches[1].relative_coords)
            @test isempty(nhs32.searches[1].point_cells)

            pair = grid_nhs_pair(nhs32, 1, 1)
            sorted_coords32 = coords32[:, point_permutation(pair)]
            pairs = neighbor_pairs(foreach_point_neighbor, sorted_coords32,
                                   sorted_coords32, pair)
            pairs_expected = neighbor_pairs_reference(sorted_coords32, sorted_coords32,
                                                      0.25f0, nothing)
            @test keys(pairs) == keys(pairs_expected)
        end

        @testset "Less Precise Coordinates" begin
            # With `Float32` coordinates and a `Float64` search radius, the relative
            # coordinates are not used either.
            coords32 = Float32.(coords_mixed[1] .- offset)
            template64 = SortingGridNeighborhoodSearch{3}(; min_corner = zeros(3),
                                                          max_corner = fill(2.0, 3))
            nhs64 = CombinedGridNeighborhoodSearch(template64, 0.25, (size(coords32, 2),))
            initialize!(nhs64, 1, coords32)

            @test isempty(nhs64.searches[1].relative_coords)
            @test isempty(nhs64.searches[1].point_cells)

            pair = grid_nhs_pair(nhs64, 1, 1)
            sorted_coords32 = coords32[:, point_permutation(pair)]
            pairs = neighbor_pairs(foreach_point_neighbor, sorted_coords32,
                                   sorted_coords32, pair)
            pairs_expected = neighbor_pairs_reference(sorted_coords32, sorted_coords32,
                                                      0.25, nothing)
            @test keys(pairs) == keys(pairs_expected)
        end
    end

    # @testset "Copy" begin
    #     pair = grid_nhs_pair(nhs, 1, 2)
    #     @test copy_neighborhood_search(pair, 1.0, 10) isa GridNeighborhoodSearch
    #     @test requires_update(pair) == (false, true)
    #     @test ndims(pair) == 3
    #     @test PointNeighbors.search_radius(pair) == search_radius

    #     pair2 = @trixi_test_nowarn PointNeighbors.Adapt.adapt_structure(Array, pair)
    #     @test pair2 isa PointNeighbors.GridNHSPair
    #     @test pair2.system_search.cell_list.cells == pair.system_search.cell_list.cells
    #     @test pair2.neighbor_search.cell_list.cells == pair.neighbor_search.cell_list.cells

    #     nhs2 = @trixi_test_nowarn PointNeighbors.Adapt.adapt_structure(Array, nhs)
    #     @test length(nhs2.searches) == 3
    # end
end;

@testset verbose=true "SIMD-Vectorized Neighbor Loop" begin
    # `f` returns a nested tuple and the neighbor index to test the `SIMDReal`
    # of all kinds of results.
    function f(point, neighbor, pos_diff, distance)
        return (pos_diff * distance, (neighbor, 1.0f0))
    end
    op(a, b) = (a[1] + b[1], (a[2][1] + b[2][1], a[2][2] + b[2][2]))

    function neighbor_sums(foreach_point_, system_coords, neighbor_coords, nhs, backend,
                           simd; points = axes(system_coords, 2))
        init = (zero(SVector{ndims(nhs), Float64}), (0, 0.0f0))
        results = fill(init, size(system_coords, 2))
        is_blocked = fill(false, size(system_coords, 2))
        foreach_point_(system_coords, neighbor_coords, nhs; simd, points,
                       parallelization_backend = backend) do point, neighbors
            results[point] = mapreduce_neighbor(f, op, neighbors; init)
            # Any other type than the one of the regular loop
            is_blocked[point] = !(neighbors isa
                                  PointNeighbors.NeighborsOfPoint{<:Any, NoSIMDLoop})
        end

        return results, is_blocked
    end

    function test_results(results, results_expected)
        @test [result[1] for result in results] ≈
              [result[1] for result in results_expected]
        @test [result[2] for result in results] ==
              [result[2] for result in results_expected]
    end

    # Combined neighborhood search with sorting cell lists for all point sets
    function sorting_nhs(coords, search_radius; ELTYPE = Float64,
                         simd_loop = AutoSIMDLoop())
        NDIMS = size(first(coords), 1)
        # Leave space for moving the points in the update test
        min_corner = minimum(reduce(hcat, coords), dims = 2) .- search_radius
        max_corner = maximum(reduce(hcat, coords), dims = 2) .+ search_radius
        template = SortingGridNeighborhoodSearch{NDIMS}(; min_corner, max_corner,
                                                        simd_loop)
        # Not `nhs`, which would overwrite the `nhs` of the enclosing testset.
        combined = CombinedGridNeighborhoodSearch(template, search_radius,
                                                  size.(coords, 2))
        for (point_set, coords_) in enumerate(coords)
            initialize!(combined, point_set, coords_)
        end

        return combined
    end

    # The sorted coordinates of point set `i` and the permutation
    function sorted_coords(nhs, coords, i)
        perm = point_permutation(grid_nhs_pair(nhs, i, i))
        return coords[i][:, perm], perm
    end

    # The sorted coordinates in a structure-of-arrays layout, which allows SIMD loads
    soa(x) = PermutedDimsArray(copy(x'), (2, 1))

    # Reference results with the regular loop of a `GridNeighborhoodSearch`
    # on the unsorted points
    function neighbor_sums_expected(system_coords, neighbor_coords, search_radius;
                                    eachindex_y = axes(neighbor_coords, 2))
        NDIMS = size(system_coords, 1)
        nhs_reference = GridNeighborhoodSearch{NDIMS}(; search_radius,
                                                      n_points = size(neighbor_coords, 2))
        initialize!(nhs_reference, system_coords, neighbor_coords; eachindex_y)

        results,
        _ = neighbor_sums(foreach_point, system_coords, neighbor_coords,
                          nhs_reference, SerialBackend(), Val(false))
        return results
    end

    search_radius = 2.5

    # Three point sets in the same domain:
    # a perturbed grid, random points, and fewer points than a SIMD block.
    coords1 = point_cloud((10, 11, 12), search_radius, shuffle = true)
    coords2 = 1 .+ 11 * rand(Random.Xoshiro(1), 3, 1000)
    coords3 = 1 .+ 11 * rand(Random.Xoshiro(2), 3, 5)
    coords = [coords1, coords2, coords3]
    nhs = sorting_nhs(coords, search_radius)

    @testset verbose=true "Point Set Pair ($system_index, $neighbor_index)" for system_index in
                                                                                1:3,
                                                                                neighbor_index in
                                                                                1:3

        system_coords, system_perm = sorted_coords(nhs, coords, system_index)
        neighbor_coords, neighbor_perm = sorted_coords(nhs, coords, neighbor_index)
        pair = grid_nhs_pair(nhs, system_index, neighbor_index)

        # Sums of the sorted neighbor indices
        results_expected = neighbor_sums_expected(system_coords, neighbor_coords,
                                                  search_radius)

        @testset "$layout, $(nameof(foreach_point_)), $(nameof(typeof(backend))), simd = $simd" for layout in
                                                                                                    ("AoS",
                                                                                                     "SoA"),
                                                                                                    foreach_point_ in
                                                                                                    (foreach_point,
                                                                                                     foreach_point_unsafe),
                                                                                                    backend in
                                                                                                    (SerialBackend(),
                                                                                                     PolyesterBackend(),
                                                                                                     ThreadsDynamicBackend()),
                                                                                                    simd in
                                                                                                    (Val(false),
                                                                                                     Val(true))

            layout_ = layout == "AoS" ? identity : soa
            results,
            is_blocked = neighbor_sums(foreach_point_, layout_(system_coords),
                                       layout_(neighbor_coords), pair, backend, simd)
            # The regular loop is used for fewer neighbor points than a SIMD block
            # (in the third point set).
            is_simd = size(neighbor_coords, 2) >= 8
            @test all(is_blocked) == (simd isa Val{true} && is_simd)
            test_results(results, results_expected)
        end
    end

    # The loops that are used with `simd = Val(true)` for each `simd_loop`.
    # `AutoSIMDLoop` selects the `DenseSIMDLoop` with the same block size.
    # Block size 4 is cut differently into blocks and remaining points.
    loops = (AutoSIMDLoop() => DenseSIMDLoop(),
             AutoSIMDLoop(block_size = 4) => DenseSIMDLoop(block_size = 4),
             NaiveSIMDLoop() => NaiveSIMDLoop(),
             NaiveSIMDLoop(block_size = 4) => NaiveSIMDLoop(block_size = 4),
             BlockListSIMDLoop() => BlockListSIMDLoop(),
             BlockListSIMDLoop(block_size = 4) => BlockListSIMDLoop(block_size = 4),
             DenseSIMDLoop() => DenseSIMDLoop(),
             DenseSIMDLoop(block_size = 4) => DenseSIMDLoop(block_size = 4),
             NoSIMDLoop() => NoSIMDLoop())

    # Whether the loop computes the neighbors in a point set with `n` points
    # with SIMD instructions.
    # The SIMD loads of a block need at least as many neighbor points as the block size.
    # For fewer neighbor points, the regular loop is used.
    uses_simd(::NoSIMDLoop, n) = false
    uses_simd(loop, n) = n >= PointNeighbors.block_size(loop)

    @testset "SIMD Loop $(typeof(simd_loop))" for (simd_loop, loop) in loops
        nhs_ = sorting_nhs(coords, search_radius; simd_loop)

        # The third point set has fewer points than a SIMD block of 8 points.
        @testset "Point Set Pair ($i, $j)" for (i, j) in ((1, 2), (3, 3))
            system_coords, _ = sorted_coords(nhs_, coords, i)
            neighbor_coords, _ = sorted_coords(nhs_, coords, j)
            pair = grid_nhs_pair(nhs_, i, j)
            @test PointNeighbors.simd_loop(pair) === simd_loop

            @test PointNeighbors.select_simd_loop(Val(true), pair,
                                                  PolyesterBackend()) === loop
            @test PointNeighbors.select_simd_loop(Val(false), pair,
                                                  PolyesterBackend()) === NoSIMDLoop()

            results_expected = neighbor_sums_expected(system_coords, neighbor_coords,
                                                      search_radius)
            @testset "simd = $simd" for simd in (Val(false), Val(true))
                results,
                is_blocked = neighbor_sums(foreach_point, soa(system_coords),
                                           soa(neighbor_coords), pair,
                                           PolyesterBackend(), simd)
                is_simd = simd isa Val{true} && uses_simd(loop, size(neighbor_coords, 2))
                @test all(is_blocked) == is_simd
                @test any(is_blocked) == is_simd
                test_results(results, results_expected)
            end
        end
    end

    # `init` is used once per SIMD lane, so it must be the identity element of `op`.
    @testset "Check `init`, $simd_loop" for simd_loop in (NaiveSIMDLoop(),
                                             BlockListSIMDLoop(),
                                             DenseSIMDLoop())
        nhs_ = sorting_nhs(coords, search_radius; simd_loop)
        system_coords, _ = sorted_coords(nhs_, coords, 1)
        neighbor_coords, _ = sorted_coords(nhs_, coords, 2)
        pair = grid_nhs_pair(nhs_, 1, 2)
        parallelization_backend = SerialBackend()
        @test PointNeighbors.select_simd_loop(Val(true), pair,
                                              parallelization_backend) === simd_loop

        message = "`init` must be the identity element of `op`"
        @test_throws message foreach_point(system_coords, neighbor_coords, pair;
                                           parallelization_backend,
                                           simd = Val(true)) do point, neighbors
            mapreduce_neighbor((_...) -> 1, +, neighbors; init = 123)
        end

        # The unsafe version skips this check.
        result = foreach_point_unsafe(system_coords, neighbor_coords, pair;
                                      parallelization_backend,
                                      simd = Val(true)) do point, neighbors
            mapreduce_neighbor((_...) -> 1, +, neighbors; init = 123)
        end
        @test isnothing(result)
    end

    @testset "SIMD Loop Block Size" begin
        @testset "$SIMDLoop" for SIMDLoop in (AutoSIMDLoop, NaiveSIMDLoop,
                                  BlockListSIMDLoop, DenseSIMDLoop)
            @test SIMDLoop() === SIMDLoop{8}()
            @test SIMDLoop(block_size = 16) === SIMDLoop{16}()
            @test PointNeighbors.block_size(SIMDLoop(block_size = 4)) == 4

            message = "`block_size` must be a positive `Int`"
            @test_throws message SIMDLoop(block_size = 0)
            @test_throws message SIMDLoop(block_size = 8.0)
            @test_throws message SIMDLoop(block_size = Int32(8))
        end
    end

    @testset "Unsupported SIMD Loops" begin
        @testset "$(nameof(typeof(simd_loop)))" for simd_loop in (NaiveSIMDLoop(),
                                                     BlockListSIMDLoop(),
                                                     DenseSIMDLoop())
            message = "`$(nameof(typeof(simd_loop)))()` requires a " *
                      "`SortingGridNeighborhoodSearch`"
            @test_throws message GridNeighborhoodSearch{3}(; simd_loop)

            # Without sorting.
            cell_list = FullGridCellList(; min_corner = (0.0, 0.0, 0.0),
                                         max_corner = (1.0, 1.0, 1.0))
            @test_throws message GridNeighborhoodSearch{3}(; cell_list, simd_loop)

            # With periodicity.
            periodic_box = PeriodicBox(min_corner = [0.0, 0.0, 0.0],
                                       max_corner = [1.0, 1.0, 1.0])
            kwargs = (; min_corner = (0.0, 0.0, 0.0), max_corner = (1.0, 1.0, 1.0),
                      search_radius = 0.1, periodic_box, simd_loop)
            @test_throws message SortingGridNeighborhoodSearch{3}(; kwargs...)
        end

        # The options without a SIMD loop work with all grid neighborhood searches.
        for simd_loop in (AutoSIMDLoop(), NoSIMDLoop())
            @test GridNeighborhoodSearch{3}(; simd_loop).simd_loop === simd_loop
        end
    end

    @testset "Copy with SIMD Loop" begin
        simd_loop = NaiveSIMDLoop(block_size = 4)
        template = SortingGridNeighborhoodSearch{3}(; min_corner = (0.0, 0.0, 0.0),
                                                    max_corner = (1.0, 1.0, 1.0),
                                                    simd_loop)
        @test copy_neighborhood_search(template, 0.1, 10, 10).simd_loop === simd_loop

        combined = CombinedGridNeighborhoodSearch(template, 0.1, (10, 20))
        @test all(search -> search.simd_loop === simd_loop, combined.searches)
    end

    @testset "Update" begin
        # Move the points of the first two point sets
        coords_new = [coords1 .+ 0.3 .* randn(Random.Xoshiro(3), size(coords1)),
            coords2 .+ 0.3 .* randn(Random.Xoshiro(4), size(coords2)), coords3]
        update!(nhs, 1, coords_new[1])
        update!(nhs, 2, coords_new[2])

        system_coords, _ = sorted_coords(nhs, coords_new, 1)
        neighbor_coords, _ = sorted_coords(nhs, coords_new, 2)
        results_expected = neighbor_sums_expected(system_coords, neighbor_coords,
                                                  search_radius)
        results,
        is_blocked = neighbor_sums(foreach_point, system_coords, neighbor_coords,
                                   grid_nhs_pair(nhs, 1, 2),
                                   PolyesterBackend(), Val(true))
        @test all(is_blocked)
        test_results(results, results_expected)

        # Back to the original points
        update!(nhs, 1, coords1)
        update!(nhs, 2, coords2)
    end

    @testset "Inactive Points" begin
        # Some points of the first point set are inactive, so they are neither in its
        # cell list nor in `points`, like inactive particles of a buffer.
        # They are sorted to the end.
        active = setdiff(axes(coords1, 2), [3, 17, 200, 1000])
        initialize!(nhs, 1, coords1, eachindex = active)
        system_coords, _ = sorted_coords(nhs, coords, 1)
        neighbor_coords, _ = sorted_coords(nhs, coords, 2)
        points = 1:length(active)

        results_expected = neighbor_sums_expected(system_coords, neighbor_coords,
                                                  search_radius)
        results,
        is_blocked = neighbor_sums(foreach_point, system_coords, neighbor_coords,
                                   grid_nhs_pair(nhs, 1, 2),
                                   PolyesterBackend(), Val(true); points)
        @test all(is_blocked[points])
        @test count(is_blocked) == length(points)
        test_results(results[points], results_expected[points])

        # Inactive neighbor points are not neighbors.
        # The neighbor indices are compared with the sorted indices.
        initialize!(nhs, 1, coords1)
        active2 = 1:2:size(coords2, 2)
        initialize!(nhs, 2, coords2, eachindex = active2)
        system_coords, _ = sorted_coords(nhs, coords, 1)
        neighbor_coords, _ = sorted_coords(nhs, coords, 2)
        results_expected = neighbor_sums_expected(system_coords, neighbor_coords,
                                                  search_radius;
                                                  eachindex_y = 1:length(active2))
        results,
        _ = neighbor_sums(foreach_point, system_coords, neighbor_coords,
                          grid_nhs_pair(nhs, 1, 2),
                          PolyesterBackend(), Val(true))
        test_results(results, results_expected)
        initialize!(nhs, 2, coords2)
    end

    @testset "Ranges with Few Points at the Array Bounds" begin
        # The first and the last three points in the sorted order are in isolated clusters,
        # so their ranges have fewer points than a block and are at the array bounds.
        offsets = 0.5 * rand(Random.Xoshiro(5), 2, 16)
        coords_ = offsets .+ [zeros(3); fill(5.0, 10); fill(10.0, 3)]'
        n_points = size(coords_, 2)

        @testset "Block Size $block_size" for block_size in (4, 8, 16)
            nhs_ = sorting_nhs([coords_], 1.0; simd_loop = NaiveSIMDLoop(; block_size))
            system_coords, _ = sorted_coords(nhs_, [coords_], 1)

            # `values[neighbor]` throws a `BoundsError` if any lane is out of bounds.
            values = collect(1.0:n_points)
            f_checked(point, neighbor, pos_diff, distance) = values[neighbor]
            results = zeros(n_points)
            foreach_point(system_coords, system_coords, grid_nhs_pair(nhs_, 1, 1);
                          parallelization_backend = SerialBackend(),
                          simd = Val(true)) do point, neighbors
                results[point] = mapreduce_neighbor(f_checked, +, neighbors; init = 0.0)
            end

            expected = neighbor_sums_expected(system_coords, system_coords, 1.0)
            @test results == [Float64(result[2][1]) for result in expected]
        end
    end

    @testset "Points Not in the Cell List" begin
        # With `simd = Val(true)`, all `points` must be in the cell list of the system
        # point set.
        initialize!(nhs, 1, coords1, eachindex = 1:2:size(coords1, 2))
        system_coords, _ = sorted_coords(nhs, coords, 1)
        neighbor_coords, _ = sorted_coords(nhs, coords, 2)
        pair = grid_nhs_pair(nhs, 1, 2)

        message = "all `points` must be in the cell list"
        @test_throws message neighbor_sums(foreach_point, system_coords, neighbor_coords,
                                           pair, PolyesterBackend(), Val(true))
        initialize!(nhs, 1, coords1)
    end

    @testset "Different Element Types" begin
        # With `simd = Val(true)`, all coordinates must have the same type
        system_coords, _ = sorted_coords(nhs, coords, 1)
        neighbor_coords, _ = sorted_coords(nhs, coords, 2)
        @test_throws "must have the same element type" neighbor_sums(foreach_point,
                                                                     system_coords,
                                                                     Float32.(neighbor_coords),
                                                                     grid_nhs_pair(nhs, 1,
                                                                                   2),
                                                                     SerialBackend(),
                                                                     Val(true))
    end

    @testset "Unsorted Points ($(nameof(backend)))" for backend in
                                                        (DynamicVectorOfVectors{Int32},
                                                         CompactVectorOfVectors{Int32})
        # Without sorting, the regular loop is used
        cell_list = FullGridCellList(; min_corner = minimum(reduce(hcat, coords), dims = 2),
                                     max_corner = maximum(reduce(hcat, coords), dims = 2),
                                     search_radius, backend)
        template = GridNeighborhoodSearch{3}(; cell_list)
        nhs_unsorted = CombinedGridNeighborhoodSearch(template, search_radius,
                                                      size.(coords, 2))
        initialize!(nhs_unsorted, 1, coords1)
        initialize!(nhs_unsorted, 2, coords2)

        results_expected = neighbor_sums_expected(coords1, coords2, search_radius)
        results,
        is_blocked = neighbor_sums(foreach_point, coords1, coords2,
                                   grid_nhs_pair(nhs_unsorted, 1, 2), SerialBackend(),
                                   Val(true))
        @test !any(is_blocked)
        test_results(results, results_expected)
    end

    @testset "Incompatible Neighbor Functions" begin
        system_coords, _ = sorted_coords(nhs, coords, 1)
        pair = grid_nhs_pair(nhs, 1, 1)

        # Errors thrown in a threaded loop can crash the other threads.
        function run_simd(f_)
            foreach_point(system_coords, system_coords, pair;
                          parallelization_backend = SerialBackend(),
                          simd = Val(true)) do point, neighbors
                mapreduce_neighbor(f_, +, neighbors; init = 0.0)
            end
        end

        # Branches on values of the neighbors fail
        f_branch(point, neighbor, pos_diff, distance) = distance < 1 ? 1.0 : 0.0
        @test_throws TypeError run_simd(f_branch)

        # Arrays without a method of `getindex` for `SIMDIndex` fail
        values = collect(1.0:size(system_coords, 2))
        f_range(point, neighbor, pos_diff, distance) = view(values, :)[neighbor]
        @test_throws "can't be indexed with the indices of several neighbors" run_simd(f_range)

        # The same function with an `Array` works
        f_array(point, neighbor, pos_diff, distance) = values[neighbor]
        n_neighbors = zeros(size(system_coords, 2))
        foreach_point(system_coords, system_coords, pair;
                      simd = Val(true)) do point, neighbors
            n_neighbors[point] = mapreduce_neighbor(f_array, +, neighbors; init = 0.0)
        end
        expected = neighbor_sums_expected(system_coords, system_coords, search_radius)
        @test n_neighbors == [Float64(result[2][1]) for result in expected]
    end

    # The last case has up to 125 points per cell, which requires multiple groups of
    # blocks in the filter.
    cases = [((30, 31), 2.5, Float64), ((10, 11, 12), 2.5, Float32),
        ((20, 21, 22), 4.5, Float64)]
    function point_set_testset_name(cloud_size, search_radius, ELTYPE)
        return "Single Point Set, $(length(cloud_size))D, $ELTYPE, " *
               "search radius $search_radius"
    end
    @testset verbose=true "$(point_set_testset_name(case...))" for case in cases
        cloud_size, search_radius_, ELTYPE = case
        coords_ = [convert.(ELTYPE,
                            point_cloud(cloud_size, search_radius_, shuffle = true))]
        nhs_ = sorting_nhs(coords_, search_radius_)
        system_coords, _ = sorted_coords(nhs_, coords_, 1)
        n_points = size(system_coords, 2)
        pair = grid_nhs_pair(nhs_, 1, 1)

        results_expected = neighbor_sums_expected(system_coords, system_coords,
                                                  search_radius_)
        # With the SoA layout, the filter of the dense lists uses SIMD loads.
        system_coords = soa(system_coords)
        (results,
         is_blocked) = neighbor_sums(foreach_point, system_coords, system_coords, pair,
                                     PolyesterBackend(), Val(true))
        @test all(is_blocked)
        test_results(results, results_expected)

        @testset "Subset of the Points ($(nameof(typeof(points))))" for points in
                                                                        (2:(n_points - 3),
                                                                         1:2:n_points,
                                                                         view(Random.randperm(Random.Xoshiro(1),
                                                                                              n_points),
                                                                              1:(n_points - 5)))
            results,
            is_blocked = neighbor_sums(foreach_point, system_coords, system_coords, pair,
                                       PolyesterBackend(), Val(true); points)

            # The other points are not computed
            @test all(is_blocked[points])
            @test count(is_blocked) == length(points)
            test_results(results[points], results_expected[points])
        end
    end

    @testset "Mixed Precision" begin
        # `Float64` coordinates with a `Float32` search radius
        search_radius_ = 2.5f0
        coords_ = [point_cloud((10, 11, 12), search_radius_, shuffle = true)]
        nhs_ = sorting_nhs(coords_, search_radius_)
        system_coords, _ = sorted_coords(nhs_, coords_, 1)
        pair = grid_nhs_pair(nhs_, 1, 1)

        function count_neighbors(simd)
            n_neighbors = zeros(Int, size(system_coords, 2))
            foreach_point(system_coords, system_coords, pair; simd) do point, neighbors
                n_neighbors[point] = mapreduce_neighbor((point, neighbor, pos_diff,
                                                         distance) -> 1, +, neighbors;
                                                        init = 0)
            end
            return n_neighbors
        end

        @test count_neighbors(Val(true)) == count_neighbors(Val(false))
    end
end;
