# This file contains tests for the generic functions in `src/neighborhood_search.jl` and
# tests comparing all NHS implementations against the `TrivialNeighborhoodSearch`.
@testset verbose=true "All Neighborhood Searches" begin
    @testset "Copy searches for unequal point-set sizes" begin
        trivial = TrivialNeighborhoodSearch{2}()
        grid = GridNeighborhoodSearch{2}(update_strategy = SerialIncrementalUpdate())
        templates = (trivial, grid,
                     PrecomputedNeighborhoodSearch{2}(update_neighborhood_search = grid),
                     PrecomputedNeighborhoodSearch{2}(update_neighborhood_search = trivial))

        one_point = reshape([1.0, 0.0], 2, 1)
        three_points = [0.0 1.0 2.0; 0.0 0.0 0.0]
        for template in templates
            for (x, y, expected) in ((one_point, three_points, [[2]]),
                 (three_points, one_point, [Int[], [1], Int[]]))
                nhs = copy_neighborhood_search(template, 0.5, size(x, 2), size(y, 2))

                # Move every neighbor to a different cell to exercise the grid's update buffer.
                initialize!(nhs, x, y .+ 10.0)
                update!(nhs, x, y)

                neighbors = [Int[] for _ in axes(x, 2)]
                foreach_point_neighbor(x, y, nhs) do point, neighbor, _, _
                    push!(neighbors[point], neighbor)
                end
                @test neighbors == expected
            end
        end

        nhs = copy_neighborhood_search(trivial, 0.5, 1, 3; eachpoint = 2:2)
        @test nhs.eachpoint == 2:2
    end

    @testset "periodicity rounding errors" begin
        for T in (Float32, Float64)
            box = PeriodicBox(; min_corner = SVector(T(0), T(0)),
                              max_corner = SVector(T(1), T(1)))

            coords = (SVector(prevfloat(T(0)), T(0.5)),
                      SVector(T(0), T(0.5)),
                      SVector(nextfloat(T(0)), T(0.5)),
                      SVector(prevfloat(T(1)), T(0.5)),
                      SVector(T(1), T(0.5)),
                      SVector(nextfloat(T(1)), T(0.5)),
                      SVector(T(0.5), prevfloat(T(0))),
                      SVector(T(0.5), T(0)),
                      SVector(T(0.5), nextfloat(T(0))),
                      SVector(T(0.5), prevfloat(T(1))),
                      SVector(T(0.5), T(1)),
                      SVector(T(0.5), nextfloat(T(1))))

            # Test `periodic_coords`.
            for x in coords
                xp = PointNeighbors.periodic_coords(x, box)

                # Test that the periodic coordinates are within the periodic box.
                @test all(box.min_corner .<= xp)
                @test all(xp .<= box.max_corner)

                # Test that the periodic coordinates are equivalent to
                # the original coordinates up to periodicity.
                @test xp[1] in (x[1], x[1] - box.size[1], x[1] + box.size[1])
                @test xp[2] in (x[2], x[2] - box.size[2], x[2] + box.size[2])
            end

            # Test that `cell_coords`, which is using integer modulo arithmetic instead of
            # `periodic_coords`, handles rounding errors at periodic boundaries.
            search_radius = T(0.1)

            cell_list = FullGridCellList(; min_corner = box.min_corner,
                                         max_corner = box.max_corner,
                                         search_radius)

            nhs = GridNeighborhoodSearch{2}(; search_radius,
                                            n_points = length(coords),
                                            periodic_box = box, cell_list)

            for x in coords
                cell = PointNeighbors.cell_coords(x, nhs)
                periodic_coords_ = PointNeighbors.periodic_coords(x, box)
                periodic_cell = PointNeighbors.cell_coords(periodic_coords_, nhs)

                @test cell == periodic_cell
                @test all(2 <= cell[i] <= nhs.n_cells[i] + 1 for i in eachindex(cell))
            end
        end
    end

    @testset "Mixed precision query `search_radius`" begin
        # This test checks that mixed precision queries don't raise false errors.
        # `0.7f0` is rounded down, so `0.7f0 < 0.7`.
        search_radius = 0.7f0
        query_radius = 0.7

        # This would raise an error if `query_radius` is not converted by the NHS.
        @assert search_radius < query_radius

        coords = zeros(Float32, 2, 1)
        n_points = size(coords, 2)

        neighborhood_searches = [
            GridNeighborhoodSearch{2}(; search_radius, n_points),
            PrecomputedNeighborhoodSearch{2}(; search_radius, n_points)
        ]
        names = ["`GridNeighborhoodSearch`", "`PrecomputedNeighborhoodSearch`"]

        @testset "$(names[i])" for i in eachindex(names)
            nhs = neighborhood_searches[i]
            initialize!(nhs, coords, coords)

            n_neighbors = mapreduce_neighbor((_...) -> 1, +, coords, coords, nhs, 1;
                                             init = 0, search_radius = query_radius)
            n_neighbors_unsafe = mapreduce_neighbor_unsafe((_...) -> 1, +, coords, coords,
                                                           nhs, 1; init = 0,
                                                           search_radius = query_radius)
            @test n_neighbors == 1
            @test n_neighbors_unsafe == 1

            neighbors = Int[]
            foreach_neighbor(coords, coords, nhs, 1,
                             search_radius = query_radius) do point, neighbor, _, _
                push!(neighbors, neighbor)
            end
            @test sort(neighbors) == [1]
        end
    end

    @testset verbose=true "Periodicity" begin
        # These examples are constructed by hand and are therefore a good test for the
        # trivial neighborhood search as well.
        # (As opposed to the tests below that are just comparing against the trivial NHS.)

        # Names, coordinates and corresponding periodic boxes for each test
        names = [
            "Simple Example 2D",
            "Box Not Multiple of Search Radius 2D",
            "Simple Example 3D"
        ]

        coordinates = [
            [-0.08 0.0 0.18 0.1 -0.08
             -0.12 -0.05 -0.09 0.15 0.39],
            [-0.08 0.0 0.18 0.1 -0.08
             -0.12 -0.05 -0.09 0.15 0.42],
            [-0.08 0.0 0.18 0.1 -0.08
             -0.12 -0.05 -0.09 0.15 0.39
             0.14 0.34 0.12 0.06 0.13]
        ]

        periodic_boxes = [
            PeriodicBox(min_corner = [-0.1, -0.2], max_corner = [0.2, 0.4]),
            # The `GridNeighborhoodSearch` is forced to round up the cell sizes in this test
            # to avoid split cells.
            PeriodicBox(min_corner = [-0.1, -0.2], max_corner = [0.205, 0.43]),
            PeriodicBox(min_corner = [-0.1, -0.2, 0.05], max_corner = [0.2, 0.4, 0.35])
        ]

        @testset verbose=true "$(names[i])" for i in eachindex(names)
            coords = coordinates[i]

            NDIMS = size(coords, 1)
            n_points = size(coords, 2)
            search_radius = 0.1

            min_corner = periodic_boxes[i].min_corner
            max_corner = periodic_boxes[i].max_corner

            neighborhood_searches = [
                TrivialNeighborhoodSearch{NDIMS}(; search_radius, eachpoint = 1:n_points,
                                                 periodic_box = periodic_boxes[i]),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              periodic_box = periodic_boxes[i]),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              periodic_box = periodic_boxes[i],
                                              cell_list = FullGridCellList(; min_corner,
                                                                           max_corner,
                                                                           search_radius)),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              periodic_box = periodic_boxes[i],
                                              cell_list = FullGridCellList(; min_corner,
                                                                           max_corner,
                                                                           search_radius,
                                                                           backend = Vector{Vector{Int32}})),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              periodic_box = periodic_boxes[i],
                                              cell_list = FullGridCellList(; min_corner,
                                                                           max_corner,
                                                                           search_radius,
                                                                           backend = CompactVectorOfVectors{Int32})),
                PrecomputedNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                                     periodic_box = periodic_boxes[i]),
                PrecomputedNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                                     periodic_box = periodic_boxes[i],
                                                     backend = Vector{Vector{Int32}}),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              periodic_box = periodic_boxes[i],
                                              cell_list = SpatialHashingCellList{NDIMS}(list_size = 2 *
                                                                                                    n_points)),
                TreeNeighborhoodSearch{NDIMS}(; search_radius,
                                              periodic_box = periodic_boxes[i],
                                              cell_list = TreeCellList(; min_corner,
                                                                       max_corner,
                                                                       root_cell_size = search_radius))
            ]

            names = [
                "`TrivialNeighborhoodSearch`",
                "`GridNeighborhoodSearch`",
                "`GridNeighborhoodSearch` with `FullGridCellList` with `DynamicVectorOfVectors`",
                "`GridNeighborhoodSearch` with `FullGridCellList` with `Vector{Vector}`",
                "`GridNeighborhoodSearch` with `FullGridCellList` with `CompactVectorOfVectors`",
                "`PrecomputedNeighborhoodSearch`",
                "`PrecomputedNeighborhoodSearch` with `Vector{Vector}`",
                "`GridNeighborhoodSearch` with `SpatialHashingCellList`",
                "`TreeNeighborhoodSearch`"
            ]

            # Also test copied templates
            template_nhs = [
                TrivialNeighborhoodSearch{NDIMS}(periodic_box = periodic_boxes[i]),
                GridNeighborhoodSearch{NDIMS}(periodic_box = periodic_boxes[i]),
                GridNeighborhoodSearch{NDIMS}(periodic_box = periodic_boxes[i],
                                              cell_list = FullGridCellList(min_corner = periodic_boxes[i].min_corner,
                                                                           max_corner = periodic_boxes[i].max_corner)),
                GridNeighborhoodSearch{NDIMS}(periodic_box = periodic_boxes[i],
                                              cell_list = FullGridCellList(min_corner = periodic_boxes[i].min_corner,
                                                                           max_corner = periodic_boxes[i].max_corner,
                                                                           backend = Vector{Vector{Int32}})),
                GridNeighborhoodSearch{NDIMS}(periodic_box = periodic_boxes[i],
                                              cell_list = FullGridCellList(min_corner = periodic_boxes[i].min_corner,
                                                                           max_corner = periodic_boxes[i].max_corner,
                                                                           backend = CompactVectorOfVectors{Int32})),
                PrecomputedNeighborhoodSearch{NDIMS}(periodic_box = periodic_boxes[i]),
                PrecomputedNeighborhoodSearch{NDIMS}(periodic_box = periodic_boxes[i],
                                                     backend = Vector{Vector{Int32}}),
                GridNeighborhoodSearch{NDIMS}(periodic_box = periodic_boxes[i],
                                              cell_list = SpatialHashingCellList{NDIMS}(list_size = 2 *
                                                                                                    n_points)),
                TreeNeighborhoodSearch{NDIMS}(periodic_box = periodic_boxes[i],
                                              cell_list = TreeCellList(min_corner = periodic_boxes[i].min_corner,
                                                                       max_corner = periodic_boxes[i].max_corner))
            ]
            copied_nhs = copy_neighborhood_search.(template_nhs, search_radius, n_points,
                                                   n_points)
            append!(neighborhood_searches, copied_nhs)

            names_copied = [name * " copied" for name in names]
            append!(names, names_copied)

            # Run this for every neighborhood search
            @testset "$(names[j])" for j in eachindex(names)
                nhs = neighborhood_searches[j]

                initialize!(nhs, coords, coords)

                neighbors = [Int[] for _ in axes(coords, 2)]

                foreach_point_neighbor(coords, coords, nhs,
                                       points = axes(coords, 2)) do point, neighbor,
                                                                    pos_diff, distance
                    push!(neighbors[point], neighbor)
                end

                # All of these tests are designed to yield the same neighbor lists.
                # Note that we have to sort the neighbor lists because neighborhood searches
                # might produce different orders.
                @test sort(neighbors[1]) == [1, 3, 5]
                @test sort(neighbors[2]) == [2]
                @test sort(neighbors[3]) == [1, 3]
                @test sort(neighbors[4]) == [4]
                @test sort(neighbors[5]) == [1, 5]

                # Query with a smaller search radius of 0.07.
                # Points 1 and 3 have a periodic distance of 0.05 and are still neighbors.
                # Points 1 and 5 have a periodic distance of 0.09 and are no longer neighbors.
                # The `PrecomputedNeighborhoodSearch` does not support a different query radius.
                if !(nhs isa PrecomputedNeighborhoodSearch)
                    neighbors_small = [Int[] for _ in axes(coords, 2)]

                    for point in axes(coords, 2)
                        foreach_neighbor(coords, coords, nhs, point,
                                         search_radius = 0.07) do point, neighbor,
                                                                  pos_diff, distance
                            push!(neighbors_small[point], neighbor)
                        end
                    end

                    @test sort(neighbors_small[1]) == [1, 3]
                    @test sort(neighbors_small[2]) == [2]
                    @test sort(neighbors_small[3]) == [1, 3]
                    @test sort(neighbors_small[4]) == [4]
                    @test sort(neighbors_small[5]) == [5]
                end
            end
        end
    end

    @testset verbose=true "Compare Against `TrivialNeighborhoodSearch`" begin
        cloud_sizes = [
            (10, 11),
            (100, 90),
            (9, 10, 7),
            (39, 10, 41)
        ]

        seeds = [1, 2]
        name(size,
             seed) = "$(length(size))D with $(prod(size)) Particles " *
                     "($(seed == 1 ? "`initialize!`" : "`update!`"))"
        @testset verbose=true "$(name(cloud_size, seed)))" for cloud_size in cloud_sizes,
                                                               seed in seeds
            search_radius = 2.5
            coords = point_cloud(cloud_size, search_radius, seed = seed)
            NDIMS = length(cloud_size)
            n_points = size(coords, 2)

            # Use different coordinates for `initialize!` and then `update!` with the
            # correct coordinates to make sure that `update!` is working as well.
            coords_initialize = point_cloud(cloud_size, search_radius, seed = 1)

            # Compute expected neighbor lists by brute-force looping over all points
            # as potential neighbors (`TrivialNeighborhoodSearch`).
            trivial_nhs = TrivialNeighborhoodSearch{NDIMS}(; search_radius,
                                                           eachpoint = axes(coords, 2))

            neighbors_expected = [Int[] for _ in axes(coords, 2)]

            foreach_point_neighbor(coords, coords, trivial_nhs,
                                   parallelization_backend = SerialBackend()) do point,
                                                                                 neighbor,
                                                                                 pos_diff,
                                                                                 distance
                push!(neighbors_expected[point], neighbor)
            end

            # Expected neighbor lists when querying with a smaller search radius.
            # This radius is chosen to not be a "nice" fraction of the cell size.
            small_radius = 0.73 * search_radius
            trivial_nhs_small = TrivialNeighborhoodSearch{NDIMS}(;
                                                                 search_radius = small_radius,
                                                                 eachpoint = axes(coords,
                                                                                  2))

            neighbors_expected_small = [Int[] for _ in axes(coords, 2)]

            foreach_point_neighbor(coords, coords, trivial_nhs_small,
                                   parallelization_backend = SerialBackend()) do point,
                                                                                 neighbor,
                                                                                 pos_diff,
                                                                                 distance
                # Make sure that the reported distance is the actual distance
                @assert distance <= small_radius
                push!(neighbors_expected_small[point], neighbor)
            end

            # Expand the domain by `search_radius`, as we need the neighboring cells of
            # the minimum and maximum coordinates as well.
            min_corner = minimum(coords, dims = 2) .- search_radius
            max_corner = maximum(coords, dims = 2) .+ search_radius

            neighborhood_searches = [
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              update_strategy = SemiParallelUpdate()),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              update_strategy = SerialIncrementalUpdate()),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              update_strategy = SerialUpdate()),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              cell_list = FullGridCellList(; min_corner,
                                                                           max_corner,
                                                                           search_radius),
                                              update_strategy = ParallelUpdate()),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              cell_list = FullGridCellList(; min_corner,
                                                                           max_corner,
                                                                           search_radius),
                                              update_strategy = ParallelIncrementalUpdate()),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              cell_list = FullGridCellList(; min_corner,
                                                                           max_corner,
                                                                           search_radius),
                                              update_strategy = SemiParallelUpdate()),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              cell_list = FullGridCellList(; min_corner,
                                                                           max_corner,
                                                                           search_radius,
                                                                           backend = Vector{Vector{Int}})),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              cell_list = FullGridCellList(; min_corner,
                                                                           max_corner,
                                                                           search_radius,
                                                                           backend = CompactVectorOfVectors{Int32})),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              cell_list = FullGridCellList(; min_corner,
                                                                           max_corner,
                                                                           search_radius,
                                                                           backend = CompactVectorOfVectors{Int32}),
                                              update_strategy = SerialUpdate()),
                PrecomputedNeighborhoodSearch{NDIMS}(; search_radius, n_points),
                PrecomputedNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                                     backend = Vector{Vector{Int}}),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              cell_list = SpatialHashingCellList{NDIMS}(list_size = 2 *
                                                                                                    n_points)),
                GridNeighborhoodSearch{NDIMS}(; search_radius, n_points,
                                              cell_list = SpatialHashingCellList{NDIMS}(list_size = 2 *
                                                                                                    n_points,
                                                                                        backend = Vector{Vector{Int32}})),
                TreeNeighborhoodSearch{NDIMS}(; search_radius,
                                              cell_list = TreeCellList(; min_corner,
                                                                       max_corner,
                                                                       root_cell_size = search_radius)),
                # Larger root cells with multiple leaves in each root cell
                TreeNeighborhoodSearch{NDIMS}(; search_radius,
                                              cell_list = TreeCellList(; min_corner,
                                                                       max_corner,
                                                                       root_cell_size = 4 *
                                                                                        search_radius,
                                                                       backend = Vector{Vector{Int32}}))
            ]

            names = [
                "`GridNeighborhoodSearch` with `SemiParallelUpdate`",
                "`GridNeighborhoodSearch` with `SerialIncrementalUpdate`",
                "`GridNeighborhoodSearch` with `SerialUpdate`",
                "`GridNeighborhoodSearch` with `FullGridCellList` with `DynamicVectorOfVectors` and `ParallelUpdate`",
                "`GridNeighborhoodSearch` with `FullGridCellList` with `DynamicVectorOfVectors` and `ParallelIncrementalUpdate`",
                "`GridNeighborhoodSearch` with `FullGridCellList` with `DynamicVectorOfVectors` and `SemiParallelUpdate`",
                "`GridNeighborhoodSearch` with `FullGridCellList` with `Vector{Vector}`",
                "`GridNeighborhoodSearch` with `FullGridCellList` with `CompactVectorOfVectors`",
                "`GridNeighborhoodSearch` with `FullGridCellList` with `CompactVectorOfVectors` and `SerialUpdate`",
                "`PrecomputedNeighborhoodSearch`",
                "`PrecomputedNeighborhoodSearch` with `Vector{Vector}`",
                "`GridNeighborhoodSearch` with `SpatialHashingCellList` with `DynamicVectorOfVectors`",
                "`GridNeighborhoodSearch` with `SpatialHashingCellList` with `Vector{Vector}`",
                "`TreeNeighborhoodSearch` with `DynamicVectorOfVectors`",
                "`TreeNeighborhoodSearch` with `Vector{Vector}` and larger root cells"
            ]

            # Also test copied templates
            template_nhs = [
                GridNeighborhoodSearch{NDIMS}(),
                GridNeighborhoodSearch{NDIMS}(update_strategy = SerialIncrementalUpdate()),
                GridNeighborhoodSearch{NDIMS}(update_strategy = SerialUpdate()),
                GridNeighborhoodSearch{NDIMS}(cell_list = FullGridCellList(; min_corner,
                                                                           max_corner)),
                GridNeighborhoodSearch{NDIMS}(cell_list = FullGridCellList(; min_corner,
                                                                           max_corner),
                                              update_strategy = ParallelIncrementalUpdate()),
                GridNeighborhoodSearch{NDIMS}(cell_list = FullGridCellList(; min_corner,
                                                                           max_corner),
                                              update_strategy = SemiParallelUpdate()),
                GridNeighborhoodSearch{NDIMS}(cell_list = FullGridCellList(; min_corner,
                                                                           max_corner,
                                                                           backend = Vector{Vector{Int32}})),
                GridNeighborhoodSearch{NDIMS}(cell_list = FullGridCellList(; min_corner,
                                                                           max_corner,
                                                                           backend = CompactVectorOfVectors{Int32})),
                GridNeighborhoodSearch{NDIMS}(cell_list = FullGridCellList(; min_corner,
                                                                           max_corner,
                                                                           backend = CompactVectorOfVectors{Int32}),
                                              update_strategy = SerialUpdate()),
                PrecomputedNeighborhoodSearch{NDIMS}(),
                PrecomputedNeighborhoodSearch{NDIMS}(backend = Vector{Vector{Int32}}),
                GridNeighborhoodSearch{NDIMS}(cell_list = SpatialHashingCellList{NDIMS}(list_size = 2 *
                                                                                                    n_points)),
                GridNeighborhoodSearch{NDIMS}(cell_list = SpatialHashingCellList{NDIMS}(list_size = 2 *
                                                                                                    n_points,
                                                                                        backend = Vector{Vector{Int32}})),
                TreeNeighborhoodSearch{NDIMS}(cell_list = TreeCellList(; min_corner,
                                                                       max_corner)),
                TreeNeighborhoodSearch{NDIMS}(cell_list = TreeCellList(; min_corner,
                                                                       max_corner,
                                                                       backend = Vector{Vector{Int32}}))
            ]
            copied_nhs = copy_neighborhood_search.(template_nhs, search_radius, n_points,
                                                   n_points)
            append!(neighborhood_searches, copied_nhs)

            names_copied = [name * " copied" for name in names]
            append!(names, names_copied)

            @testset verbose=true "$(names[i])" for i in eachindex(names)
                nhs = neighborhood_searches[i]

                # Initialize with `seed = 1`
                initialize!(nhs, coords_initialize, coords_initialize)

                # For other seeds, update with the correct coordinates.
                # This way, we test only `initialize!` when `seed == 1`,
                # and `initialize!` plus `update!` else.
                if seed != 1
                    update!(nhs, coords, coords)
                end

                # Test the regular `foreach_point_neighbor`
                @testset "`foreach_point_neighbor`" begin
                    neighbors = [Int[] for _ in axes(coords, 2)]
                    foreach_point_neighbor(coords, coords, nhs,
                                           parallelization_backend = SerialBackend()) do point,
                                                                                         neighbor,
                                                                                         pos_diff,
                                                                                         distance
                        push!(neighbors[point], neighbor)
                    end

                    @test sort.(neighbors) == neighbors_expected
                end

                # Test manual loop with `foreach_neighbor`
                @testset "Manual Loop with `foreach_neighbor`" begin
                    neighbors_manual = [Int[] for _ in axes(coords, 2)]
                    for point in axes(coords, 2)
                        foreach_neighbor(coords, coords, nhs,
                                         point) do point, neighbor, pos_diff, distance
                            push!(neighbors_manual[point], neighbor)
                        end
                    end

                    @test sort.(neighbors_manual) == neighbors_expected

                    # Test that `foreach_neighbor` does not allocate.
                    point = first(axes(coords, 2))
                    function allocations_empty_foreach_neighbor(coords, nhs, point)
                        @allocated(foreach_neighbor((point, neighbor, pos_diff,
                                                     distance) -> nothing,
                                                    coords, coords, nhs, point))
                    end
                    @test allocations_empty_foreach_neighbor(coords, nhs, point) == 0
                end

                # Repeat with foreach_point_neighbor_unsafe
                @testset "`foreach_point_neighbor_unsafe`" begin
                    neighbors_unsafe = [Int[] for _ in axes(coords, 2)]
                    foreach_point_neighbor_unsafe(coords, coords, nhs,
                                                  parallelization_backend = SerialBackend()) do point,
                                                                                                neighbor,
                                                                                                pos_diff,
                                                                                                distance
                        push!(neighbors_unsafe[point], neighbor)
                    end

                    @test sort.(neighbors_unsafe) == neighbors_expected
                end

                # Repeat with manual loop with `foreach_neighbor_unsafe`
                @testset "Manual Loop with `foreach_neighbor_unsafe`" begin
                    neighbors_manual_unsafe = [Int[] for _ in axes(coords, 2)]
                    for point in axes(coords, 2)
                        foreach_neighbor_unsafe(coords, coords, nhs,
                                                point) do point, neighbor,
                                                          pos_diff, distance
                            push!(neighbors_manual_unsafe[point], neighbor)
                        end
                    end

                    @test sort.(neighbors_manual_unsafe) == neighbors_expected
                end

                @testset "`mapreduce_neighbor`" begin
                    neighbor_sums = map(axes(coords, 2)) do point
                        mapreduce_neighbor(+, coords, coords, nhs, point;
                                           init = 0) do point_, neighbor,
                                                        pos_diff, distance
                            point_ == point || error("incorrect point index")
                            neighbor
                        end
                    end

                    @test neighbor_sums == sum.(neighbors_expected)

                    # Test that `mapreduce_neighbor` does not allocate.
                    point = first(axes(coords, 2))
                    function allocations_count_neighbors(coords, nhs, point)
                        @allocated(mapreduce_neighbor((point, neighbor, pos_diff,
                                                       distance) -> neighbor,
                                                      +, coords, coords, nhs, point;
                                                      init = 0))
                    end
                    @test allocations_count_neighbors(coords, nhs, point) == 0

                    @test_throws UndefKeywordError mapreduce_neighbor(+, coords, coords,
                                                                      nhs,
                                                                      first(axes(coords,
                                                                                 2))) do point_,
                                                                                         neighbor,
                                                                                         pos_diff,
                                                                                         distance
                        neighbor
                    end
                end

                @testset "`mapreduce_neighbor_unsafe`" begin
                    neighbor_sums = map(axes(coords, 2)) do point
                        mapreduce_neighbor_unsafe(+, coords, coords, nhs, point;
                                                  init = 0) do point_, neighbor,
                                                               pos_diff, distance
                            point_ == point || error("incorrect point index")
                            neighbor
                        end
                    end

                    @test neighbor_sums == sum.(neighbors_expected)

                    @test_throws UndefKeywordError mapreduce_neighbor_unsafe(+,
                                                                             coords, coords,
                                                                             nhs,
                                                                             first(axes(coords,
                                                                                        2))) do point_,
                                                                                                neighbor,
                                                                                                pos_diff,
                                                                                                distance
                        neighbor
                    end

                    # Test the reduction over an empty neighborhood.
                    empty_nhs = copy_neighborhood_search(nhs, search_radius,
                                                         size(coords, 2), 0)

                    # Initialize the NHS with an empty set of neighbors.
                    empty_coords = similar(coords, size(coords, 1), 0)
                    initialize!(empty_nhs, coords, empty_coords)
                    point = first(axes(coords, 2))

                    function f(point, neighbor, pos_diff, distance)
                        error("`f` must not be called for an empty neighborhood")
                    end
                    function op(a, b)
                        error("`op` must not be called for an empty neighborhood")
                    end

                    # Using a non-neutral `init` here is intentional: for an empty
                    # neighborhood, `init` must be returned unchanged.
                    result = mapreduce_neighbor_unsafe(f, op, coords, empty_coords,
                                                       empty_nhs, point; init = 123)
                    @test result == 123
                end

                @testset "`$(nameof(foreach_point_))`" for foreach_point_ in
                                                           (foreach_point,
                                                            foreach_point_unsafe)
                    # Compute the sum of the neighbor indices for each point.
                    neighbor_sums = zeros(Int, size(coords, 2))
                    foreach_point_(coords, coords, nhs,
                                   parallelization_backend = SerialBackend()) do point,
                                                                                 neighbors
                        neighbor_sum = mapreduce_neighbor(+, neighbors;
                                                          init = 0) do point_, neighbor,
                                                                       pos_diff, distance
                            point_ == point || error("incorrect point index")
                            neighbor
                        end
                        neighbor_sums[point] = neighbor_sum
                    end

                    @test neighbor_sums == sum.(neighbors_expected)

                    # Loop only over a subset of the points to count each point's neighbors.
                    # Use the default backend here to not only test the `SerialBackend`.
                    points = 2:2:size(coords, 2)
                    neighbor_counts = zeros(Int, size(coords, 2))
                    foreach_point_(coords, coords, nhs; points) do point, neighbors
                        neighbor_count = mapreduce_neighbor(+, neighbors;
                                                            init = 0) do point_, neighbor,
                                                                         pos_diff, distance
                            point_ == point || error("incorrect point index")
                            1
                        end
                        neighbor_counts[point] = neighbor_count
                    end

                    @test neighbor_counts[points] == length.(neighbors_expected[points])
                    @test all(iszero, neighbor_counts[1:2:end])

                    # Test that the loop does not allocate.
                    function allocations_foreach_point(foreach_point_, coords, nhs,
                                                       neighbor_sums)
                        @allocated foreach_point_(coords, coords, nhs,
                                                  parallelization_backend = SerialBackend()) do point,
                                                                                                neighbors
                            neighbor_sum = mapreduce_neighbor((point, neighbor, pos_diff,
                                                               distance) -> neighbor,
                                                              +, neighbors; init = 0)
                            neighbor_sums[point] = neighbor_sum
                        end
                    end
                    # Call the function once to compile it before measuring allocations.
                    allocations_foreach_point(foreach_point_, coords, nhs, neighbor_sums)
                    @test allocations_foreach_point(foreach_point_, coords, nhs,
                                                    neighbor_sums) == 0

                    # Test that both the safe and the unsafe version check the bounds
                    # of `points` before entering the hot loop (or GPU kernel).
                    points_out_of_bounds = 1:(size(coords, 2) + 1)
                    @test_throws BoundsError foreach_point_(coords, coords, nhs;
                                                            points = points_out_of_bounds) do point,
                                                                                              neighbors
                        nothing
                    end

                    # Test that `init` is required.
                    @test_throws UndefKeywordError foreach_point_(coords, coords, nhs,
                                                                  parallelization_backend = SerialBackend()) do point,
                                                                                                                neighbors
                        mapreduce_neighbor((_...) -> 1, +, neighbors)
                    end

                    # Test the reduction over empty neighborhoods.
                    empty_nhs = copy_neighborhood_search(nhs, search_radius,
                                                         size(coords, 2), 0)
                    empty_coords = similar(coords, size(coords, 1), 0)
                    initialize!(empty_nhs, coords, empty_coords)

                    results = ones(Int, size(coords, 2))
                    foreach_point_(coords, empty_coords, empty_nhs,
                                   parallelization_backend = SerialBackend()) do point,
                                                                                 neighbors
                        f(_...) = error("`f` must not be called for an empty neighborhood")
                        results[point] = mapreduce_neighbor(f, +, neighbors; init = 0)
                    end
                    @test all(iszero, results)
                end

                # Pass fewer neighbors than the neighborhood search was initialized with.
                # The last point is its own neighbor, which is now out of bounds.
                # This must be caught by the safe version, even with `@inbounds`.
                # Don't test this with the unsafe version, which reads out of bounds here.
                @testset "`foreach_point` Neighbor Bounds Checks" begin
                    fewer_coords = coords[:, 1:(end - 1)]
                    @test_throws BoundsError foreach_point(coords, fewer_coords, nhs,
                                                           parallelization_backend = SerialBackend()) do point,
                                                                                                         neighbors
                        @inbounds mapreduce_neighbor((_...) -> 1, +, neighbors; init = 0)
                    end
                end

                # Only the safe version checks that `init` is the identity element of `op`.
                @testset "`foreach_point` Check `init`" begin
                    error_str = "`init` must be the identity element of `op`"
                    @test_throws error_str foreach_point(coords, coords, nhs,
                                                         parallelization_backend = SerialBackend()) do point,
                                                                                                       neighbors
                        mapreduce_neighbor((_...) -> 1, +, neighbors; init = 123)
                    end
                end

                # Query neighbors within a smaller radius than the search radius
                # that the neighborhood search was constructed with.
                @testset "Different query `search_radius`" begin
                    large_radius = search_radius + 1e-3
                    if nhs isa PrecomputedNeighborhoodSearch
                        # The precomputed NHS skips the distance check.
                        error_str = "requires the query `search_radius` to equal its search radius"
                        @test_throws error_str foreach_neighbor((_...) -> nothing, coords,
                                                                coords, nhs, 1,
                                                                search_radius = small_radius)
                        @test_throws error_str mapreduce_neighbor((_...) -> 0, +, coords,
                                                                  coords, nhs, 1; init = 0,
                                                                  search_radius = small_radius)

                        # Larger radius
                        @test_throws error_str foreach_neighbor((_...) -> nothing, coords,
                                                                coords, nhs, 1,
                                                                search_radius = large_radius)
                    else
                        # Collect the neighbors with both the safe and the unsafe version.
                        neighbors = [Int[] for _ in axes(coords, 2)]
                        neighbors_unsafe = [Int[] for _ in axes(coords, 2)]

                        for point in axes(coords, 2)
                            foreach_neighbor(coords, coords, nhs, point,
                                             search_radius = small_radius) do point,
                                                                              neighbor,
                                                                              pos_diff,
                                                                              distance
                                push!(neighbors[point], neighbor)
                            end

                            foreach_neighbor_unsafe(coords, coords, nhs, point,
                                                    search_radius = small_radius) do point,
                                                                                     neighbor,
                                                                                     pos_diff,
                                                                                     distance
                                push!(neighbors_unsafe[point], neighbor)
                            end
                        end

                        @test sort.(neighbors) == neighbors_expected_small
                        @test sort.(neighbors_unsafe) == neighbors_expected_small

                        # Sum up the neighbor indices with both versions of `mapreduce_neighbor`.
                        neighbor_sums = map(axes(coords, 2)) do point
                            mapreduce_neighbor(+, coords, coords, nhs, point; init = 0,
                                               search_radius = small_radius) do point,
                                                                                neighbor,
                                                                                pos_diff,
                                                                                distance
                                neighbor
                            end
                        end
                        neighbor_sums_unsafe = map(axes(coords, 2)) do point
                            mapreduce_neighbor_unsafe(+, coords, coords, nhs, point;
                                                      init = 0,
                                                      search_radius = small_radius) do point,
                                                                                       neighbor,
                                                                                       pos_diff,
                                                                                       distance
                                neighbor
                            end
                        end

                        @test neighbor_sums == sum.(neighbors_expected_small)
                        @test neighbor_sums_unsafe == sum.(neighbors_expected_small)

                        # Querying with a larger radius than the search radius of the neighborhood
                        # search might miss neighbors in cells that are not considered.
                        # The safe versions must throw an error in this case.
                        @test_throws "must not exceed" foreach_neighbor((_...) -> nothing,
                                                                        coords, coords, nhs,
                                                                        1,
                                                                        search_radius = large_radius)
                        @test_throws "must not exceed" mapreduce_neighbor((_...) -> 0, +,
                                                                          coords, coords,
                                                                          nhs, 1;
                                                                          init = 0,
                                                                          search_radius = large_radius)
                    end
                end
            end
        end
    end
end;
