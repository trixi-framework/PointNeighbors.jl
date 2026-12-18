using BenchmarkTools

# Generate a rectangular point cloud
include("../test/point_cloud.jl")

"""
    run_benchmark(benchmark, n_points_per_dimension, iterations, neighborhood_searches;
                  search_radius_factor = 3.0,
                  parallelization_backend = PolyesterBackend(),
                  names = ["Neighborhood search 1" "Neighborhood search 2" ...],
                  seed = 1, perturbation_factor_position = 1.0,
                  sort_displacement = 0.01, shuffle = false)

Run a benchmark with several neighborhood searches multiple times for increasing numbers
of points and return the results as `(n_particles_vec, times)`, where `n_particles_vec`
is a vector containing the number of particles for each iteration and `times` is a matrix
containing the runtimes for each neighborhood search and iteration.

See also
- [`plot_benchmark`](@ref) to plot the results,
- [`run_benchmark_default`](@ref) to run the benchmark with the most commonly used
  neighborhood search implementations,
- [`run_benchmark_gpu`](@ref) to run the benchmark with all GPU-compatible neighborhood
  search implementations.

# Arguments
- `benchmark`:              The benchmark function. See [`benchmark_count_neighbors`](@ref),
                            [`benchmark_n_body`](@ref), [`benchmark_wcsph`](@ref),
                            [`benchmark_tlsph`](@ref), and
                            [`benchmark_tlsph_deformation_grad`](@ref).
- `n_points_per_dimension`: Initial resolution as tuple. The product is the initial number
                            of points. For example, use `(100, 100)` for a 2D benchmark or
                            `(10, 10, 10)` for a 3D benchmark.
- `iterations`:             Number of refinement iterations

# Keywords
- `search_radius_factor = 3.0`: Search radius as a multiple of the point spacing.
                            If supported by the benchmark, the type
                            of `search_radius_factor` determines if the benchmark
                            is run in single or double precision.
- `parallelization_backend = PolyesterBackend()`: Parallelization strategy to use. See
                            [`PointNeighbors.@threaded`](@ref) for a list of available
                            backends.
- `names = ["Neighborhood search 1" ...]`: Names of the neighborhood searches used in the
                            benchmark output.
- `seed = 1`:               Seed to perturb the point positions. Different seeds yield
                            slightly different point positions.
- `perturbation_factor_position = 1.0`: Scale the point position perturbation by this factor.
                            A factor of `1.0` corresponds to a standard deviation
                            similar to that of a realistic simulation.
- `sort_displacement = 0.01`: Sort the points by the cells of the first neighborhood
                            search, but apply a uniform displacement
                            `sort_displacement * search_radius` to the point positions
                            before sorting to obtain an almost sorted configuration.
                            This models a real simulation, where points are sorted only
                            every few time steps and are therefore almost, but never
                            perfectly sorted. Use `0` for a perfect sorting.
- `shuffle = false`:        Randomly shuffle the point ordering instead of sorting points by
                            cell index.

# Examples
```julia
using PointNeighbors
include(joinpath(pkgdir(PointNeighbors), "benchmarks", "benchmarks.jl"));

run_benchmark(benchmark_count_neighbors, (10, 10), 3,
              [TrivialNeighborhoodSearch{2}(), GridNeighborhoodSearch{2}()])
```
"""
function run_benchmark(benchmark, n_points_per_dimension, iterations, neighborhood_searches;
                       search_radius_factor = 3.0,
                       parallelization_backend = PolyesterBackend(),
                       names = permutedims(["Neighborhood search $i"
                                            for i in 1:length(neighborhood_searches)]),
                       seed = 1, perturbation_factor_position = 1.0,
                       sort_displacement = 0.01, shuffle = false)
    if !(search_radius_factor isa AbstractFloat && isfinite(search_radius_factor) &&
         search_radius_factor > 0)
        throw(ArgumentError("`search_radius_factor` must be a finite, positive float"))
    end

    sizes = refinement_sizes(n_points_per_dimension, iterations)

    n_particles_vec = prod.(sizes)
    times = zeros(iterations, length(neighborhood_searches))

    for iter in 1:iterations
        # Rotate the point cloud by 10 degrees, so that the lattice is not
        # aligned with the cell grid of the neighborhood search.
        # A lattice that is aligned with the grid might be beneficial for performance,
        # which would make this synthetic benchmark unrepresentative of a real simulation.
        # In 3D, the point cloud is rotated around two axes, so that no axis is aligned.
        coordinates = point_cloud(sizes[iter], search_radius_factor;
                                  seed, perturbation_factor_position,
                                  rotation_angle = 10)
        domain_size_ = maximum(point_cloud_size(sizes[iter]; rotation_angle = 10)) + 1
        domain_size = convert(typeof(search_radius_factor), domain_size_)

        # Normalize domain size to 1
        coordinates ./= domain_size

        search_radius = search_radius_factor / domain_size
        n_particles = size(coordinates, 2)

        neighborhood_searches_copy = copy_neighborhood_search.(neighborhood_searches,
                                                               search_radius, n_particles,
                                                               n_particles)

        if shuffle
            permutation = Random.shuffle(Random.Xoshiro(seed), axes(coordinates, 2))
        else
            permutation = almost_sorted_permutation(coordinates,
                                                    neighborhood_searches_copy[1],
                                                    sort_displacement)
        end
        coordinates = coordinates[:, permutation]

        for i in eachindex(neighborhood_searches_copy)
            neighborhood_search_ = neighborhood_searches_copy[i]
            neighborhood_search = PointNeighbors.Adapt.adapt(parallelization_backend,
                                                             neighborhood_search_)
            coords = PointNeighbors.Adapt.adapt(parallelization_backend, coordinates)
            PointNeighbors.initialize!(neighborhood_search, coords, coords)

            time = benchmark(neighborhood_search, coords; parallelization_backend)
            times[iter, i] = time
            time_string = BenchmarkTools.prettytime(time * 1e9)
            time_string_per_particle = BenchmarkTools.prettytime(time * 1e9 / n_particles)
            println("$(names[i])")
            println("with $(join(sizes[iter], "x")) = $(prod(sizes[iter])) particles " *
                    "finished in $time_string ($time_string_per_particle per particle)\n")
        end
    end

    return n_particles_vec, times
end

"""
    run_benchmark_default(benchmark, n_points_per_dimension, iterations;
                          max_neighbors = 128, kwargs...)

Shortcut to call [`run_benchmark`](@ref) with the most commonly used neighborhood search
implementations:
- `GridNeighborhoodSearch`
- `GridNeighborhoodSearch` with `FullGridCellList`
- `PrecomputedNeighborhoodSearch`

# Arguments
- `benchmark`:              The benchmark function. See [`benchmark_count_neighbors`](@ref),
                            [`benchmark_n_body`](@ref), [`benchmark_wcsph`](@ref),
                            [`benchmark_tlsph`](@ref), and
                            [`benchmark_tlsph_deformation_grad`](@ref).
- `n_points_per_dimension`: Initial resolution as tuple. The product is the initial number
                            of points. For example, use `(100, 100)` for a 2D benchmark or
                            `(10, 10, 10)` for a 3D benchmark.
- `iterations`:             Number of refinement iterations

# Keywords
- `max_neighbors = 128`: Maximum neighbor-list capacity for the precomputed neighborhood
                         search. This needs to be increased for a larger
                         `search_radius_factor` and can be decreased if the benchmark runs
                         out of memory.

See [`run_benchmark`](@ref) for a list of additional available keywords.

# Examples
```julia
using PointNeighbors
include(joinpath(pkgdir(PointNeighbors), "benchmarks", "benchmarks.jl"));

run_benchmark_default(benchmark_n_body, (10, 10), 3)
```
"""
function run_benchmark_default(benchmark, n_points_per_dimension, iterations;
                               max_neighbors = 128, kwargs...)
    NDIMS = length(n_points_per_dimension)
    max_corner = refinement_max_corner(n_points_per_dimension, iterations)
    min_corner = zero(max_corner)

    neighborhood_searches = [
        GridNeighborhoodSearch{NDIMS}(),
        GridNeighborhoodSearch{NDIMS}(search_radius = 0.0f0,
                                      cell_list = FullGridCellList(; search_radius = 0.0f0,
                                                                   min_corner, max_corner)),
        PrecomputedNeighborhoodSearch{NDIMS}(; max_neighbors, sort_neighbor_lists = true)
    ]

    names = ["GridNeighborhoodSearch";;
             "GridNeighborhoodSearch with FullGridCellList";;
             "PrecomputedNeighborhoodSearch"]

    run_benchmark(benchmark, n_points_per_dimension, iterations,
                  neighborhood_searches; names, kwargs...)
end

"""
    run_benchmark_gpu(benchmark, n_points_per_dimension, iterations;
                      max_neighbors = 128, kwargs...)

Shortcut to call [`run_benchmark`](@ref) with all GPU-compatible neighborhood search
implementations:
- `GridNeighborhoodSearch` with `FullGridCellList`
- `PrecomputedNeighborhoodSearch`

# Arguments
- `benchmark`:              The benchmark function. See [`benchmark_count_neighbors`](@ref),
                            [`benchmark_n_body`](@ref), [`benchmark_wcsph`](@ref),
                            [`benchmark_tlsph`](@ref), and
                            [`benchmark_tlsph_deformation_grad`](@ref).
- `n_points_per_dimension`: Initial resolution as tuple. The product is the initial number
                            of points. For example, use `(100, 100)` for a 2D benchmark or
                            `(10, 10, 10)` for a 3D benchmark.
- `iterations`:             Number of refinement iterations

Note that the default `parallelization_backend = PolyesterBackend()` runs the benchmark
on the CPU. Pass a GPU backend like `CUDABackend()` to run it on the GPU.
Use a `search_radius_factor` of type `Float32` (`search_radius_factor = 3.0f0` to match
the default) to run in single precision.

# Keywords
- `max_neighbors = 128`: Maximum neighbor-list capacity for the precomputed neighborhood
                         search. This needs to be increased for a larger
                         `search_radius_factor` and can be decreased if the benchmark runs
                         out of memory.

See [`run_benchmark`](@ref) for a list of additional available keywords.

# Examples
```julia
using PointNeighbors, CUDA
include(joinpath(pkgdir(PointNeighbors), "benchmarks", "benchmarks.jl"));

run_benchmark_gpu(benchmark_n_body, (10, 10), 3; parallelization_backend = CUDABackend(),
                  search_radius_factor = 3.0f0)
```
"""
function run_benchmark_gpu(benchmark, n_points_per_dimension, iterations;
                           parallelization_backend = PolyesterBackend(),
                           max_neighbors = 128, kwargs...)
    grid_nhs = create_full_grid_neighborhood_search(n_points_per_dimension, iterations)
    precomputed_nhs = create_precomputed_neighborhood_search(grid_nhs,
                                                             parallelization_backend;
                                                             max_neighbors)
    neighborhood_searches = (grid_nhs, precomputed_nhs)

    names = ["GridNeighborhoodSearch with FullGridCellList";;
             "PrecomputedNeighborhoodSearch"]

    run_benchmark(benchmark, n_points_per_dimension, iterations,
                  neighborhood_searches; names, parallelization_backend, kwargs...)
end

"""
    run_benchmark_full_grid(benchmark, n_points_per_dimension, iterations; kwargs...)

Shortcut to call [`run_benchmark`](@ref) with a `GridNeighborhoodSearch` with a
`FullGridCellList`. This is the neighborhood search implementation that is used
in TrixiParticles.jl when performance is important.
Use this function to benchmark and profile TrixiParticles.jl kernels.

# Arguments
- `benchmark`:              The benchmark function. See [`benchmark_count_neighbors`](@ref),
                            [`benchmark_n_body`](@ref), [`benchmark_wcsph`](@ref),
                            [`benchmark_tlsph`](@ref), and
                            [`benchmark_tlsph_deformation_grad`](@ref).
- `n_points_per_dimension`: Initial resolution as tuple. The product is the initial number
                            of points. For example, use `(100, 100)` for a 2D benchmark or
                            `(10, 10, 10)` for a 3D benchmark.
- `iterations`:             Number of refinement iterations

# Keywords
See [`run_benchmark`](@ref) for a list of available keywords.

# Examples
```julia
using PointNeighbors
include(joinpath(pkgdir(PointNeighbors), "benchmarks", "benchmarks.jl"));

run_benchmark_full_grid(benchmark_n_body, (10, 10), 3)
```
"""
function run_benchmark_full_grid(benchmark, n_points_per_dimension, iterations;
                                 parallelization_backend = PolyesterBackend(), kwargs...)
    grid_nhs = create_full_grid_neighborhood_search(n_points_per_dimension, iterations)
    neighborhood_searches = (grid_nhs,)

    names = ["GridNeighborhoodSearch with FullGridCellList";;]

    run_benchmark(benchmark, n_points_per_dimension, iterations,
                  neighborhood_searches; names, parallelization_backend, kwargs...)
end

"""
    run_benchmark_sorting_grid(benchmark, n_points_per_dimension, iterations;
                               simd_loops = (AutoSIMDLoop(),), kwargs...)

Shortcut to call [`run_benchmark`](@ref) with a `SortingGridNeighborhoodSearch`,
which sorts the points by cell in every update.
Use this function with [`benchmark_wcsph`](@ref), [`benchmark_wcsph_rhs`](@ref) or
[`benchmark_update_alternating`](@ref).

The neighborhood search is wrapped in a `CombinedGridNeighborhoodSearch` with a single
point set (see `CombinedNHSWrapper`), like TrixiParticles.jl uses for a simulation with
a single system. This enables all optimizations of TrixiParticles.jl, like the
SIMD-vectorized neighbor loops on CPUs.

# Arguments
See [`run_benchmark_full_grid`](@ref).

# Keywords
- `simd_loops = (AutoSIMDLoop(),)`: Benchmark one neighborhood search for each of these
                            SIMD loops (see [`AbstractSIMDLoop`](@ref)).
                            For example, pass
                            `(NoSIMDLoop(), NaiveSIMDLoop(), BlockListSIMDLoop())` to compare
                            the regular neighbor loop with the SIMD loops.

See [`run_benchmark`](@ref) for a list of additional available keywords.

# Examples
```julia
using PointNeighbors
include(joinpath(pkgdir(PointNeighbors), "benchmarks", "benchmarks.jl"));

run_benchmark_sorting_grid(benchmark_wcsph_rhs, (10, 10), 3)
run_benchmark_sorting_grid(benchmark_wcsph_rhs, (10, 10), 3,
                           simd_loops = (NoSIMDLoop(), NaiveSIMDLoop(), BlockListSIMDLoop()))
```
"""
function run_benchmark_sorting_grid(benchmark, n_points_per_dimension, iterations;
                                    simd_loops = (AutoSIMDLoop(),),
                                    parallelization_backend = PolyesterBackend(),
                                    kwargs...)
    NDIMS = length(n_points_per_dimension)
    max_corner = refinement_max_corner(n_points_per_dimension, iterations)
    min_corner = zero(max_corner)

    neighborhood_searches = map(simd_loops) do simd_loop
        sorting_nhs = SortingGridNeighborhoodSearch{NDIMS}(; search_radius = 0.0f0,
                                                           min_corner, max_corner,
                                                           simd_loop)
        return CombinedNHSWrapper(CombinedGridNeighborhoodSearch([sorting_nhs]))
    end

    name = "CombinedGridNeighborhoodSearch of SortingGridNeighborhoodSearch"
    names = permutedims(["$name ($(nameof(typeof(simd_loop))))"
                         for simd_loop in simd_loops])

    run_benchmark(benchmark, n_points_per_dimension, iterations, neighborhood_searches;
                  names, parallelization_backend, kwargs...)
end

"""
    run_benchmark_precomputed(benchmark, n_points_per_dimension, iterations;
                              max_neighbors = 128, kwargs...)

Shortcut to call [`run_benchmark`](@ref) with a `PrecomputedNeighborhoodSearch`.
This is the neighborhood search implementation that is used in TrixiParticles.jl for
Total Lagrangian SPH, where the neighborhood is computed in initial coordinates.
Use this function to benchmark and profile TrixiParticles.jl kernels.

# Arguments
- `benchmark`:              The benchmark function. See [`benchmark_count_neighbors`](@ref),
                            [`benchmark_n_body`](@ref), [`benchmark_wcsph`](@ref),
                            [`benchmark_tlsph`](@ref), and
                            [`benchmark_tlsph_deformation_grad`](@ref).
- `n_points_per_dimension`: Initial resolution as tuple. The product is the initial number
                            of points. For example, use `(100, 100)` for a 2D benchmark or
                            `(10, 10, 10)` for a 3D benchmark.
- `iterations`:             Number of refinement iterations

# Keywords
- `max_neighbors = 128`: Maximum neighbor-list capacity for the precomputed neighborhood
                         search. This needs to be increased for a larger
                         `search_radius_factor` and can be decreased if the benchmark runs
                         out of memory.

See [`run_benchmark`](@ref) for a list of additional available keywords.

# Examples
```julia
using PointNeighbors
include(joinpath(pkgdir(PointNeighbors), "benchmarks", "benchmarks.jl"));

run_benchmark_precomputed(benchmark_n_body, (10, 10), 3)
```
"""
function run_benchmark_precomputed(benchmark, n_points_per_dimension, iterations;
                                   parallelization_backend = PolyesterBackend(),
                                   max_neighbors = 128, kwargs...)
    grid_nhs = create_full_grid_neighborhood_search(n_points_per_dimension, iterations)
    precomputed_nhs = create_precomputed_neighborhood_search(grid_nhs,
                                                             parallelization_backend;
                                                             max_neighbors)
    neighborhood_searches = (precomputed_nhs,)

    names = ["PrecomputedNeighborhoodSearch";;]

    run_benchmark(benchmark, n_points_per_dimension, iterations,
                  neighborhood_searches; names, parallelization_backend, kwargs...)
end

"""
    run_benchmark_updates(n_points_per_dimension, iterations;
                          max_neighbors = 128, kwargs...)

Benchmark [`benchmark_update_alternating`](@ref) with the update strategies
[`ParallelUpdate`](@ref), [`ParallelIncrementalUpdate`](@ref), and
[`SemiParallelUpdate`](@ref), as well as with a [`PrecomputedNeighborhoodSearch`](@ref)
using [`ParallelUpdate`](@ref) internally.

The benchmark alternates between two perturbed point clouds. In 2D and 3D with the
default `search_radius_factor = 3.0`, approximately 0.4% of the particles change cells
between them, representative of an SPH update (see
[`benchmark_update_alternating`](@ref)). This fraction is not relevant for
[`ParallelUpdate`](@ref), which reinitializes all particles on every update.

This runner is CPU-only, since [`ParallelIncrementalUpdate`](@ref) and
[`SemiParallelUpdate`](@ref) are not available on GPUs. Use [`run_benchmark_gpu`](@ref)
with [`benchmark_update_alternating`](@ref) to benchmark updates on GPUs.

Returns `(n_particles_vec, times)` as described for [`run_benchmark`](@ref).

# Arguments
- `n_points_per_dimension`: Initial resolution as tuple. The product is the initial number
                            of points. For example, use `(100, 100)` for a 2D benchmark or
                            `(10, 10, 10)` for a 3D benchmark.
- `iterations`:             Number of refinement iterations

# Keywords
- `max_neighbors = 128`: Maximum neighbor-list capacity for the precomputed neighborhood
                         search. This needs to be increased for a larger
                         `search_radius_factor` and can be decreased if the benchmark runs
                         out of memory.

See [`run_benchmark`](@ref) for a list of additional available keywords.

# Examples
```julia
using PointNeighbors
include(joinpath(pkgdir(PointNeighbors), "benchmarks", "benchmarks.jl"));

run_benchmark_updates((10, 10, 10), 3)
```
"""
function run_benchmark_updates(n_points_per_dimension, iterations;
                               parallelization_backend = PolyesterBackend(),
                               max_neighbors = 128, kwargs...)
    if parallelization_backend isa PointNeighbors.KernelAbstractions.GPU
        throw(ArgumentError("`ParallelIncrementalUpdate` and `SemiParallelUpdate` are " *
                            "not available on GPUs"))
    end

    parallel = create_full_grid_neighborhood_search(n_points_per_dimension, iterations;
                                                    update_strategy = ParallelUpdate())
    parallel_incremental = create_full_grid_neighborhood_search(n_points_per_dimension,
                                                                iterations;
                                                                update_strategy = ParallelIncrementalUpdate())
    semi_parallel = create_full_grid_neighborhood_search(n_points_per_dimension, iterations;
                                                         update_strategy = SemiParallelUpdate())
    precomputed_nhs = create_precomputed_neighborhood_search(parallel,
                                                             parallelization_backend;
                                                             max_neighbors)
    neighborhood_searches = (parallel, parallel_incremental, semi_parallel, precomputed_nhs)

    names = ["GNHS with ParallelUpdate";;
             "GNHS with ParallelIncrementalUpdate";;
             "GNHS with SemiParallelUpdate";;
             "PrecomputedNeighborhoodSearch";;]

    run_benchmark(benchmark_update_alternating, n_points_per_dimension, iterations,
                  neighborhood_searches; names, parallelization_backend, kwargs...)
end

function create_full_grid_neighborhood_search(n_points_per_dimension, iterations;
                                              update_strategy = ParallelUpdate())
    NDIMS = length(n_points_per_dimension)

    max_corner = refinement_max_corner(n_points_per_dimension, iterations)
    min_corner = zero(max_corner)
    cell_list = FullGridCellList(; search_radius = 0.0f0, min_corner, max_corner)
    return GridNeighborhoodSearch{NDIMS}(; search_radius = 0.0f0, cell_list,
                                         update_strategy)
end

# Number of points per dimension in each refinement iteration of `run_benchmark`.
function refinement_sizes(n_points_per_dimension, iterations)
    # Multiply number of points in each iteration (roughly) by this factor.
    scaling_factor = 4
    per_dimension_factor = scaling_factor^(1 / length(n_points_per_dimension))

    return [round.(Int, n_points_per_dimension .* per_dimension_factor^(iter - 1))
            for iter in 1:iterations]
end

# Bounding box of all normalized point clouds of `run_benchmark` with a margin of one
# point spacing for the perturbation.
function refinement_max_corner(n_points_per_dimension, iterations)
    corners = map(refinement_sizes(n_points_per_dimension, iterations)) do size
        extent = point_cloud_size(size; rotation_angle = 10)

        # Apply the same normalization as in `run_benchmark`.
        return (extent .+ 1) ./ (maximum(extent) + 1)
    end

    return Float32.(reduce((a, b) -> max.(a, b), corners))
end

function create_precomputed_neighborhood_search(grid_nhs, parallelization_backend;
                                                max_neighbors = 128)
    NDIMS = ndims(grid_nhs)
    transpose_backend = parallelization_backend isa PointNeighbors.KernelAbstractions.GPU
    return PrecomputedNeighborhoodSearch{NDIMS}(; search_radius = 0.0f0,
                                                max_neighbors,
                                                update_neighborhood_search = grid_nhs,
                                                sort_neighbor_lists = true,
                                                transpose_backend)
end

# Permutation that sorts the points by cell like the `SortingCallback` of TrixiParticles.jl,
# using the cells of the neighborhood search `nhs`.
# In a real simulation, points are sorted only every few time steps and move in between,
# so they are almost, but never perfectly sorted.
# We model this by applying a uniform displacement `sort_displacement * search_radius`
# in diagonal direction to the point positions before sorting.
# This corresponds to a simulation where all points are moving at a uniform velocity,
# but it produces a similar noticeable slowdown on GPUs as measured in a dam break simulation.
function almost_sorted_permutation(coordinates, nhs, sort_displacement)
    NDIMS = size(coordinates, 1)
    grid_nhs = sorting_grid(nhs)
    # [`displacement`, `displacement`, `displacement`] has the desired length.
    displacement = sort_displacement * PointNeighbors.search_radius(nhs) / sqrt(NDIMS)
    # Convert to the element type of `coordinates`, so that the cells are computed
    # in the same precision as in the neighborhood search.
    displacement = convert(eltype(coordinates), displacement)

    cell_coords = map(axes(coordinates, 2)) do point
        point_coords = PointNeighbors.extract_svector(coordinates, Val(NDIMS), point)
        return PointNeighbors.cell_coords(point_coords .- displacement, grid_nhs)
    end

    # Like the `SortingCallback`, sort the cells in column-major order (the first coordinate
    # varies fastest), which is the order of the cell indices of a `FullGridCellList`.
    # Note that `reverse` reverses the order of the coordinates, not the sorting order.
    return sortperm(cell_coords, by = reverse)
end

sorting_grid(nhs::GridNeighborhoodSearch) = nhs
sorting_grid(nhs::PrecomputedNeighborhoodSearch) = sorting_grid(nhs.neighborhood_search)

function sorting_grid(nhs)
    # For other NHS implementations (currently only `TrivialNeighborhoodSearch`),
    # we create a temporary `GridNeighborhoodSearch` to obtain a grid for sorting.
    search_radius = PointNeighbors.search_radius(nhs)

    return GridNeighborhoodSearch{ndims(nhs)}(; search_radius)
end

# A wrapper for a `CombinedGridNeighborhoodSearch` with a single point set, so that it
# can be used with `run_benchmark` like a regular neighborhood search.
#
# A `CombinedGridNeighborhoodSearch` is initialized and updated per point set and finds
# neighbors only through the `grid_nhs_pair` of two point sets.
# The SPH benchmarks pass this `grid_nhs_pair` to TrixiParticles.jl
# (see `DummySemidiscretization` below), so that neighbor loops specialized for it are
# benchmarked, like the SIMD-vectorized neighbor loop on CPUs.
# Benchmarks that call the neighbor loops of PointNeighbors.jl directly
# (`benchmark_count_neighbors` and `benchmark_n_body`) don't support this wrapper.
struct CombinedNHSWrapper{C} <: PointNeighbors.AbstractNeighborhoodSearch
    combined::C
end

self_pair(nhs::CombinedNHSWrapper) = grid_nhs_pair(nhs.combined, 1, 1)
sorting_grid(nhs::CombinedNHSWrapper) = sorting_grid(first(nhs.combined.searches))

Base.ndims(nhs::CombinedNHSWrapper) = ndims(self_pair(nhs))

function PointNeighbors.search_radius(nhs::CombinedNHSWrapper)
    return PointNeighbors.search_radius(nhs.combined)
end

PointNeighbors.sorts_points(nhs::CombinedNHSWrapper) = sorts_points(self_pair(nhs))

function PointNeighbors.point_permutation(nhs::CombinedNHSWrapper)
    return point_permutation(self_pair(nhs))
end

function PointNeighbors.initialize!(nhs::CombinedNHSWrapper, x::AbstractMatrix,
                                    y::AbstractMatrix; kwargs...)
    initialize!(nhs.combined, 1, y; kwargs...)

    return nhs
end

function PointNeighbors.update!(nhs::CombinedNHSWrapper, x::AbstractMatrix,
                                y::AbstractMatrix; kwargs...)
    update!(nhs.combined, 1, y; kwargs...)

    return nhs
end

function PointNeighbors.copy_neighborhood_search(nhs::CombinedNHSWrapper,
                                                 search_radius, n_points_system,
                                                 n_points_neighbor; kwargs...)
    # The constructor of `CombinedGridNeighborhoodSearch` already calls
    # `copy_neighborhood_search` on the passed NHS, so all we have to do is to pass
    # the NHS of the combined NHS to its constructor.
    combined = CombinedGridNeighborhoodSearch(first(nhs.combined.searches),
                                              search_radius, (n_points_neighbor,))
    return CombinedNHSWrapper(combined)
end

# TrixiParticles.jl finds the neighbors with the `grid_nhs_pair` of the point set
# with itself.
function DummySemidiscretization(nhs::CombinedNHSWrapper, parallelization_backend,
                                 integrate_tlsph)
    return DummySemidiscretization(self_pair(nhs), parallelization_backend,
                                   integrate_tlsph)
end

# In `benchmark_wcsph_rhs`, TrixiParticles.jl creates its own
# `CombinedGridNeighborhoodSearch` from the template of the single point set.
function semidiscretization_nhs_kwargs(nhs::CombinedNHSWrapper)
    return (; neighborhood_search = first(nhs.combined.searches),
            neighborhood_search_handler = TrixiParticles.CombinedNHSHandler)
end

function Adapt.adapt_structure(to, nhs::CombinedNHSWrapper)
    return CombinedNHSWrapper(Adapt.adapt(to, nhs.combined))
end
