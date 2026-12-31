@testset verbose=true "Dense Neighbor Lists" begin
    # `f` uses the coordinates, a row of a matrix and a vector of the neighbor point set,
    # which are gathered with the indices of the neighbors.
    function neighbor_sums(system_coords, neighbor_coords, neighbor_values, neighbor_array,
                           nhs, simd; points = axes(system_coords, 2))
        NDIMS = ndims(nhs)
        init = (zero(SVector{NDIMS, Float64}), 0.0, 0)
        results = fill(init, size(system_coords, 2))
        is_dense = fill(false, size(system_coords, 2))
        foreach_point(system_coords, neighbor_coords, nhs; simd, points,
                      parallelization_backend = PolyesterBackend()) do point, neighbors
            results[point] = mapreduce_neighbor(.+, neighbors;
                                                init) do point, neighbor, pos_diff,
                                                         distance
                return (pos_diff * distance,
                        @inbounds(neighbor_values[1, neighbor] * neighbor_array[neighbor]),
                        1)
            end
            is_dense[point] = neighbors isa PointNeighbors.DenseNeighborsOfPoint
        end

        return results, is_dense
    end

    # Structure-of-arrays layout, for which the filter uses SIMD loads
    soa(x) = PermutedDimsArray(copy(x'), (2, 1))

    @testset verbose=true "$(NDIMS)D" for NDIMS in (2, 3)
        search_radius = 2.5
        n_points_per_dimension = NDIMS == 2 ? (40, 41) : (10, 11, 12)
        coords1 = point_cloud(n_points_per_dimension, search_radius, shuffle = true)
        domain_size = maximum(coords1) - 1
        coords2 = 1 .+ domain_size * rand(Random.MersenneTwister(1), NDIMS, 1000)
        coords = [coords1, coords2]

        min_corner = fill(-2.0, NDIMS)
        max_corner = fill(domain_size + 4, NDIMS)
        template = SortingGridNeighborhoodSearch{NDIMS}(; min_corner, max_corner)
        nhs = CombinedGridNeighborhoodSearch(template, search_radius, size.(coords, 2))
        for point_set in 1:2
            initialize!(nhs, point_set, coords[point_set])
        end

        perms = [point_permutation(grid_nhs_pair(nhs, i, i)) for i in 1:2]
        coords_sorted = [soa(coords[i][:, perms[i]]) for i in 1:2]
        values = [rand(Random.MersenneTwister(i + 2), size(coords[i], 2)) for i in 1:2]
        arrays = [rand(Random.MersenneTwister(i + 4), size(coords[i], 2)) for i in 1:2]

        @testset "Point Set Pair (1, $neighbor_index)" for neighbor_index in 1:2
            pair = grid_nhs_pair(nhs, 1, neighbor_index)
            system_coords = coords_sorted[1]
            neighbor_coords = coords_sorted[neighbor_index]
            neighbor_values = reshape(values[neighbor_index], 1, :)

            results_expected,
            _ = neighbor_sums(system_coords, neighbor_coords, neighbor_values,
                              arrays[neighbor_index], pair, Val(false))

            for points in (axes(coords1, 2), 1:2:size(coords1, 2))
                results,
                is_dense = neighbor_sums(system_coords, neighbor_coords, neighbor_values,
                                         arrays[neighbor_index], pair, Val(true); points)
                @test all(is_dense[points])
                @test count(is_dense) == length(points)
                @test [result[1] for result in results[points]] ≈
                      [result[1] for result in results_expected[points]]
                @test [result[2] for result in results[points]] ≈
                      [result[2] for result in results_expected[points]]
                @test [result[3] for result in results[points]] ==
                      [result[3] for result in results_expected[points]]
            end
        end
    end

    # The filter loads blocks of 16 coordinates, which are shifted to the left at the end of
    # the array. For fewer neighbor points than such a block, the dense lists are not used.
    @testset "$n_neighbors Neighbor Points, $T, $layout" for n_neighbors in (5, 8, 12, 16,
                                                              17, 40),
                                                             T in (Float64, Float32),
                                                             layout in ("AoS", "SoA")

        layout_ = layout == "AoS" ? identity : soa
        search_radius = T(2.5)
        coords = [1 .+ 6 * rand(Random.MersenneTwister(i), T, 3, n)
                  for (i, n) in enumerate((100, n_neighbors))]
        min_corner = fill(T(-2), 3)
        max_corner = fill(T(10), 3)
        template = SortingGridNeighborhoodSearch{3}(; min_corner, max_corner)
        nhs = CombinedGridNeighborhoodSearch(template, search_radius, size.(coords, 2))
        for point_set in 1:2
            initialize!(nhs, point_set, coords[point_set])
        end
        pair = grid_nhs_pair(nhs, 1, 2)

        coords_sorted = [layout_(coords[i][:, point_permutation(grid_nhs_pair(nhs, i, i))])
                         for i in 1:2]
        values = rand(Random.MersenneTwister(3), n_neighbors)
        values_matrix = reshape(values, 1, :)

        results_expected,
        _ = neighbor_sums(coords_sorted..., values_matrix, values, pair, Val(false))
        results,
        is_dense = neighbor_sums(coords_sorted..., values_matrix, values, pair, Val(true))

        @test sum(result[3] for result in results) > 0
        @test all(is_dense) == (n_neighbors >= 16)
        @test any(is_dense) == all(is_dense)
        @test isapprox([result[1] for result in results],
                       [result[1] for result in results_expected], rtol = sqrt(eps(T)))
        @test [result[2] for result in results] ≈
              [result[2] for result in results_expected]
        @test [result[3] for result in results] ==
              [result[3] for result in results_expected]
    end

    @testset "Compress-Store" begin
        # Block size 16 has a special implementation with AVX-512.
        @testset "$N Lanes" for N in (8, 16)
            # The SIMD vector ⟨10, 11, 12, …⟩.
            x = PointNeighbors.Vec(ntuple(i -> Int32(10 + i), N))

            # Trivial false and true masks, odd lanes, and a mask that selects
            # the second, third, and last lane.
            for mask in (ntuple(_ -> false, N), ntuple(_ -> true, N), ntuple(isodd, N),
                 ntuple(i -> i in (2, 3, N), N))
                # The list starts with zeros and has enough space for all lanes of `x`.
                list = zeros(Int32, 20 + N)
                PointNeighbors.vstorec_overwrite(x, list, 4, PointNeighbors.Vec(mask))

                # The values to be compressed and stored.
                selected = [10 + i for i in 1:N if mask[i]]

                # We start writing at index 4, so the first three values are unchanged.
                @test list[1:3] == zeros(3)
                @test list[4:(3 + length(selected))] == selected

                # Nothing is written after the last lane.
                @test list[(4 + N):end] == zeros(17)
            end
        end
    end

    # The dense lists are only used with `AutoSIMDLoop()` and `DenseSIMDLoop()`.
    simd_loops = (AutoSIMDLoop(), DenseSIMDLoop(), DenseSIMDLoop(block_size = 4),
                  DenseSIMDLoop(block_size = 16), BlockListSIMDLoop(), NoSIMDLoop())
    @testset "$(typeof(simd_loop))" for simd_loop in simd_loops
        search_radius = 2.5
        coords = point_cloud((10, 11, 12), search_radius, shuffle = true)
        min_corner = fill(-2.0, 3)
        max_corner = fill(maximum(coords) + 3, 3)
        template = SortingGridNeighborhoodSearch{3}(; min_corner, max_corner, simd_loop)
        nhs = CombinedGridNeighborhoodSearch(template, search_radius, (size(coords, 2),))
        initialize!(nhs, 1, coords)
        pair = grid_nhs_pair(nhs, 1, 1)

        coords_sorted = soa(coords[:, point_permutation(pair)])
        values = rand(Random.MersenneTwister(1), size(coords, 2))
        array = rand(Random.MersenneTwister(2), size(coords, 2))
        values_matrix = reshape(values, 1, :)

        loop = PointNeighbors.select_simd_loop(Val(true), pair, PolyesterBackend())
        @test loop === (simd_loop isa AutoSIMDLoop ? DenseSIMDLoop() : simd_loop)

        results_expected,
        _ = neighbor_sums(coords_sorted, coords_sorted, values_matrix, array, pair,
                          Val(false))
        results,
        is_dense = neighbor_sums(coords_sorted, coords_sorted, values_matrix, array, pair,
                                 Val(true))
        @test all(is_dense) == (loop isa DenseSIMDLoop)
        @test any(is_dense) == (loop isa DenseSIMDLoop)
        @test [result[1] for result in results] ≈
              [result[1] for result in results_expected]
        @test [result[2] for result in results] ≈
              [result[2] for result in results_expected]
        @test [result[3] for result in results] ==
              [result[3] for result in results_expected]
    end
end;
