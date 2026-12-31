using PointNeighbors
using BenchmarkTools
using Random

"""
    benchmark_n_body(neighborhood_search, coordinates;
                     parallelization_backend = default_backend(coordinates))

A simple neighborhood search benchmark, computing the right-hand side of an n-body
simulation with a cutoff (corresponding to the search radius of `neighborhood_search`).

This is a more realistic benchmark for particle-based simulations than
[`benchmark_count_neighbors`](@ref).
However, due to the higher computational cost, differences between neighborhood search
implementations are less pronounced.
"""
function benchmark_n_body(neighborhood_search, coordinates_;
                          parallelization_backend = default_backend(coordinates_))
    # Passing a different backend like `CUDA.CUDABackend`
    # allows us to change the type of the array to run the benchmark on the GPU.
    coordinates = PointNeighbors.Adapt.adapt(parallelization_backend, coordinates_)

    # Remove unnecessary data structures that are only used for initialization
    neighborhood_search_ = PointNeighbors.freeze_neighborhood_search(neighborhood_search)

    nhs = PointNeighbors.Adapt.adapt(parallelization_backend, neighborhood_search_)

    # Preserve the data type of `coordinates`.
    ELTYPE = eltype(coordinates)
    # Use the same masses every time to make comparisons fair and reproducible.
    # Generate them on the CPU, since seeded RNGs are not portable to GPU arrays.
    rng = Random.Xoshiro(1)
    mass_cpu = 10^10 * (rand(rng, ELTYPE, size(coordinates, 2)) .+ 1)
    mass = PointNeighbors.Adapt.adapt(parallelization_backend, mass_cpu)
    G = convert(ELTYPE, 6.6743e-11)

    dv = similar(coordinates)

    function compute_acceleration!(dv, coordinates, mass, G, neighborhood_search,
                                   parallelization_backend)
        dv .= 0

        # The neighborhood search computes the squared distance first.
        # Use the squared cutoff as the scale for the tolerance to skip (almost)
        # coincident points, so that the tolerance is relative to the search radius.
        search_radius = PointNeighbors.search_radius(neighborhood_search)
        almostzero = sqrt(eps(search_radius^2))

        foreach_point_neighbor(coordinates, coordinates, neighborhood_search;
                               parallelization_backend) do i, j, pos_diff, distance
            # Only consider particles with a distance > 0.
            distance < almostzero && return

            dv_ = -G * mass[j] * pos_diff / distance^3

            for dim in axes(dv, 1)
                @inbounds dv[dim, i] += dv_[dim]
            end
        end

        return dv
    end

    return @belapsed $compute_acceleration!($dv, $coordinates, $mass, $G, $nhs,
                                            $parallelization_backend)
end
