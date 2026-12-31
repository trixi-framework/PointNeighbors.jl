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
