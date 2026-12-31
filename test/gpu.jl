using Adapt: Adapt

const POINTNEIGHBORS_TEST_ = lowercase(get(ENV, "POINTNEIGHBORS_TEST", "all"))

if POINTNEIGHBORS_TEST_ == "cuda"
    using CUDA
    CUDA.versioninfo()
    parallelization_backend = CUDABackend()
    supports_double_precision = true
    fp64_fastdiv = true
elseif POINTNEIGHBORS_TEST_ == "amdgpu"
    using AMDGPU
    AMDGPU.versioninfo()
    parallelization_backend = ROCBackend()
    supports_double_precision = true
    fp64_fastdiv = false
elseif POINTNEIGHBORS_TEST_ == "metal"
    using Metal
    Metal.versioninfo()
    parallelization_backend = MetalBackend()
    supports_double_precision = false
elseif POINTNEIGHBORS_TEST_ == "oneapi"
    using oneAPI
    oneAPI.versioninfo()
    parallelization_backend = oneAPIBackend()
    # The runners are using an iGPU, which does not support double precision
    supports_double_precision = false
else
    error("Unknown GPU backend: $POINTNEIGHBORS_TEST_")
end

@testset verbose=true "GPU tutorial" begin
    @trixi_test_nowarn trixi_include(joinpath(@__DIR__, "..", "docs", "literate", "src",
                                              "tut_gpu_usage.jl"),
                                     backend = parallelization_backend)
    @test n_neighbors_gpu isa PointNeighbors.AbstractGPUArray
    @test extrema(n_neighbors_gpu) == (11, 29)
end

@testset verbose=true "`$(nameof(foreach_point_))`" for foreach_point_ in
                                                        (foreach_point,
                                                         foreach_point_unsafe)
    to_gpu(x) = PointNeighbors.Adapt.adapt(parallelization_backend, x)

    cell_list = FullGridCellList(; search_radius = 1.0f0, min_corner = (0.0f0, 0.0f0),
                                 max_corner = (10.0f0, 10.0f0))
    nhs = GridNeighborhoodSearch{2}(; cell_list, search_radius = 1.0f0, n_points = 10)

    # Spread points evenly on a horizontal line with a distance of 0.75,
    # so that each point has itself and the adjacent points as neighbors.
    coords = [i == 1 ? 0.75f0 * j : 5.0f0 for i in 1:2, j in 1:10]
    initialize!(nhs, coords, coords)

    nhs_gpu = to_gpu(nhs)
    coords_gpu = to_gpu(coords)
    neighbor_sums = to_gpu(zeros(Int32, 10))
    foreach_point_(coords_gpu, coords_gpu, nhs_gpu) do point, neighbors
        neighbor_sum = mapreduce_neighbor(+, neighbors;
                                          init = Int32(0)) do point_, neighbor,
                                                              pos_diff, distance
            neighbor % Int32
        end
        @inbounds neighbor_sums[point] = neighbor_sum
    end

    @test Array(neighbor_sums) == [3, 6, 9, 12, 15, 18, 21, 24, 27, 19]
end

@testset verbose=true "`update!` cell overflow" begin
    to_gpu(x) = PointNeighbors.Adapt.adapt(parallelization_backend, x)

    cell_list = FullGridCellList(; search_radius = 1.0f0, min_corner = (0.0f0, 0.0f0),
                                 max_corner = (10.0f0, 10.0f0), max_points_per_cell = 9)
    nhs = GridNeighborhoodSearch{2}(; cell_list, search_radius = 1.0f0, n_points = 10)
    nhs_gpu = to_gpu(nhs)

    # Spread points evenly on a line from (0.5, 0.5) to (9.5, 9.5).
    y = to_gpu([0.5f0 + i for _ in 1:2, i in 0:9])
    @trixi_test_nowarn initialize!(nhs_gpu, y, y)

    # Move all points into the same cell.
    # The error message is not propagated from GPU kernels.
    y2 = to_gpu(fill(5.5f0, 2, 10))
    @test_throws Exception update!(nhs_gpu, y, y2)
end

@testset verbose=true "Initialize on the GPU" begin
    ELTYPE = supports_double_precision ? Float64 : Float32
    search_radius = convert(ELTYPE, 2.5)
    coords = convert.(ELTYPE, point_cloud((7, 6), search_radius, shuffle = true))
    n_points = size(coords, 2)
    coords_gpu = Adapt.adapt(parallelization_backend, coords)

    min_corner = minimum(coords, dims = 2)
    max_corner = maximum(coords, dims = 2)

    n_neighbors_expected = [count(j -> sum(abs2, coords[:, i] - coords[:, j]) <=
                                       search_radius^2, axes(coords, 2))
                            for i in axes(coords, 2)]

    function count_neighbors(nhs)
        n_neighbors_gpu = Adapt.adapt(parallelization_backend, zeros(Int, n_points))
        foreach_point(coords_gpu, coords_gpu, nhs) do point, neighbors
            n_neighbors = mapreduce_neighbor((point, neighbor, pos_diff, distance) -> 1,
                                             +, neighbors; init = 0)
            @inbounds n_neighbors_gpu[point] = n_neighbors
        end

        return Array(n_neighbors_gpu)
    end

    # All update strategies that work on GPUs.
    cell_list = FullGridCellList(; min_corner, max_corner, search_radius)
    update_strategies = (ParallelUpdate(), ParallelIncrementalUpdate())
    @testset "$(nameof(typeof(update_strategy)))" for update_strategy in update_strategies
        nhs = GridNeighborhoodSearch{2}(; search_radius, n_points, cell_list,
                                        update_strategy)
        nhs_gpu = Adapt.adapt(parallelization_backend, nhs)

        initialize!(nhs_gpu, coords_gpu, coords_gpu; parallelization_backend)
        @test count_neighbors(nhs_gpu) == n_neighbors_expected
    end

    # Copying a neighborhood search on the GPU creates a neighborhood search without data
    # on the CPU, which can then be moved to the GPU and initialized there.
    nhs = GridNeighborhoodSearch{2}(; search_radius, n_points, cell_list)
    nhs_gpu = Adapt.adapt(parallelization_backend, nhs)
    initialize!(nhs_gpu, coords_gpu, coords_gpu; parallelization_backend)

    nhs_copy = copy_neighborhood_search(nhs_gpu, search_radius, n_points, n_points)
    @test nhs_copy.cell_list.cells.backend isa Array
    nhs_copy_gpu = Adapt.adapt(parallelization_backend, nhs_copy)
    initialize!(nhs_copy_gpu, coords_gpu, coords_gpu; parallelization_backend)
    @test count_neighbors(nhs_copy_gpu) == n_neighbors_expected
end

@testset verbose=true "`SortingGridNeighborhoodSearch`" begin
    ELTYPE = supports_double_precision ? Float64 : Float32
    search_radius = convert(ELTYPE, 2.5)
    coords = convert.(ELTYPE, point_cloud((7, 6), search_radius, shuffle = true))
    n_points = size(coords, 2)

    min_corner = minimum(coords, dims = 2)
    max_corner = maximum(coords, dims = 2)
    nhs = SortingGridNeighborhoodSearch{2}(; min_corner, max_corner, search_radius,
                                           n_points)

    coords_gpu = Adapt.adapt(parallelization_backend, coords)
    nhs_gpu = Adapt.adapt(parallelization_backend, nhs)

    # Every other point is inactive.
    eachindex_y = 1:2:n_points
    eachindex_y_gpu = Adapt.adapt(parallelization_backend, collect(eachindex_y))

    # Now initialize and compare the cell lists on CPU and GPU.
    initialize!(nhs, coords, coords; eachindex_y)
    initialize!(nhs_gpu, coords_gpu, coords_gpu; eachindex_y = eachindex_y_gpu,
                parallelization_backend)

    @test point_permutation(nhs_gpu) isa PointNeighbors.AbstractGPUArray

    # The order inside each cell is not deterministic, so we compare sorted cells.
    cells = nhs.cell_list.cells
    cells_gpu = Adapt.adapt(Array, nhs_gpu.cell_list.cells)
    perm = point_permutation(nhs)
    perm_gpu = cells_gpu.permutation
    @test cells_gpu.first_bin_index == cells.first_bin_index
    @test all(sort(perm_gpu[cells_gpu[cell]]) == sort(perm[cells[cell]])
              for cell in eachindex(cells))

    # The inactive points are stored in increasing order after all cells.
    n_active = length(eachindex_y)
    @test perm_gpu[(n_active + 1):end] == perm[(n_active + 1):end]

    # Count the neighbors on the GPU with the points sorted by the GPU permutation.
    sorted_coords_gpu = Adapt.adapt(parallelization_backend, coords[:, perm_gpu])

    n_neighbors_gpu = Adapt.adapt(parallelization_backend, zeros(Int, n_points))
    foreach_point(coords_gpu, sorted_coords_gpu, nhs_gpu) do point, neighbors
        n_neighbors = mapreduce_neighbor((point, neighbor, pos_diff, distance) -> 1,
                                         +, neighbors; init = 0)
        @inbounds n_neighbors_gpu[point] = n_neighbors
    end

    n_neighbors_expected = [count(j -> sum(abs2, coords[:, i] - coords[:, j]) <=
                                       search_radius^2, eachindex_y)
                            for i in axes(coords, 2)]
    @test Array(n_neighbors_gpu) == n_neighbors_expected
end

@testset verbose=true "SIMD Loop after Moving Back to the CPU" begin
    ELTYPE = supports_double_precision ? Float64 : Float32
    search_radius = convert(ELTYPE, 2.5)
    coords = convert.(ELTYPE, point_cloud((7, 6), search_radius, shuffle = true))
    n_points = size(coords, 2)

    min_corner = minimum(coords, dims = 2)
    max_corner = maximum(coords, dims = 2)
    template = SortingGridNeighborhoodSearch{2}(; min_corner, max_corner, search_radius,
                                                n_points,
                                                simd_loop = BlockListSIMDLoop())
    nhs = CombinedGridNeighborhoodSearch(template, search_radius, (n_points,))

    initialize!(nhs, 1, coords)
    coords = coords[:, point_permutation(nhs.searches[1])]
    initialize!(nhs, 1, coords)

    # The buffers of the SIMD loop are removed when the search is moved to the GPU
    # and must be created again when it is moved back to the CPU.
    nhs_gpu = Adapt.adapt(parallelization_backend, nhs)
    nhs_cpu = Adapt.adapt(Array, nhs_gpu)

    n_neighbors = zeros(Int, n_points)
    foreach_point(coords, coords, grid_nhs_pair(nhs_cpu, 1, 1);
                  simd = Val(true)) do point, neighbors
        n_neighbors[point] = mapreduce_neighbor((point, neighbor, pos_diff, distance) -> 1,
                                                +, neighbors; init = 0)
    end

    n_neighbors_expected = [count(j -> sum(abs2, coords[:, i] - coords[:, j]) <=
                                       search_radius^2, axes(coords, 2))
                            for i in axes(coords, 2)]
    @test n_neighbors == n_neighbors_expected
end

# Smoke test for the GPU benchmarks.
@testset verbose=true "Benchmarks" begin
    include("../benchmarks/benchmarks.jl")

    search_radius_factor = supports_double_precision ? 3.0 : 3.0f0

    # Only test the workloads of this package. The SPH workloads are TrixiParticles.jl code.
    benchmarks = (benchmark_count_neighbors, benchmark_n_body, benchmark_update_alternating)

    # Reduce the time budget of `@belapsed`, since we only test that the benchmarks run.
    seconds = BenchmarkTools.DEFAULT_PARAMETERS.seconds
    BenchmarkTools.DEFAULT_PARAMETERS.seconds = 0.1

    try
        @testset verbose=true "$(length(size))D" for size in [(10, 10), (5, 5, 5)]
            @testset "$(nameof(benchmark))" for benchmark in benchmarks
                @trixi_test_nowarn run_benchmark_gpu(benchmark, size, 1;
                                                     parallelization_backend,
                                                     search_radius_factor)
            end
        end
    finally
        BenchmarkTools.DEFAULT_PARAMETERS.seconds = seconds
    end

    # The incremental update strategies are not available on GPUs.
    @test_throws ArgumentError run_benchmark_updates((10, 10), 1; parallelization_backend)
end
