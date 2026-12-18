@doc raw"""
    PrecomputedNeighborhoodSearch{NDIMS}(; search_radius = 0.0, n_points = 0,
                                         periodic_box = nothing, update_strategy = nothing,
                                         update_neighborhood_search = GridNeighborhoodSearch{NDIMS}(),
                                         backend = DynamicVectorOfVectors{Int32},
                                         transpose_backend = false,
                                         max_neighbors = max_neighbors(NDIMS))
                                         sort_neighbor_lists = true)

Neighborhood search with precomputed neighbor lists. A list of all neighbors is computed
for each point during initialization and update.
This neighborhood search maximizes the performance of neighbor loops at the cost of a much
slower [`update!`](@ref).

Since the neighbor lists are precomputed, the neighbor loop skips the distance check.
Therefore, querying with a smaller `search_radius` in [`foreach_neighbor`](@ref)
or [`mapreduce_neighbor`](@ref) is not supported.

A [`GridNeighborhoodSearch`](@ref) is used internally to compute the neighbor lists during
initialization and update.

When used on the GPU, use `freeze_neighborhood_search` after the initialization
to strip the internal neighborhood search, which is not needed anymore.

# Arguments
- `NDIMS`: Number of dimensions.

# Keywords
- `search_radius = 0.0`:    The fixed search radius. The default of `0.0` is useful together
                            with [`copy_neighborhood_search`](@ref).
                            Note that the type of `search_radius` determines the type used
                            for the distance computations.
- `n_points = 0`:           Number of points in the query coordinate array (the first array
                            passed to [`initialize!`](@ref)), with one neighbor list per
                            query point. The default of `0` is useful together with
                            [`copy_neighborhood_search`](@ref).
- `periodic_box = nothing`: In order to use a (rectangular) periodic domain, pass a
                            [`PeriodicBox`](@ref).
- `update_strategy`:        Strategy to parallelize `update!` of the internally used
                            `GridNeighborhoodSearch`. See [`GridNeighborhoodSearch`](@ref)
                            for available options. This is only used for the default value
                            of `update_neighborhood_search` below.
- `update_neighborhood_search`:
                            The neighborhood search used to compute the neighbor lists.
                            By default, a [`GridNeighborhoodSearch`](@ref) is sized with
                            `n_points` as well. If the two point sets differ in size, pass an
                            internal search sized for the neighbor set or use
                            [`copy_neighborhood_search`](@ref) with both sizes.
                            If the precomputed NHS is to be used on the GPU, make sure to
                            either freeze it after initialization and never update it again,
                            or pass a GPU-compatible neighborhood search here.
- `backend = DynamicVectorOfVectors{Int32}`: Type of the data structure to store
    the neighbor lists. Can be
    - `Vector{Vector{Int32}}`: Scattered memory, but very memory-efficient.
    - `DynamicVectorOfVectors{Int32}`: Contiguous memory, optimizing cache-hits
                                       and GPU-compatible.
- `transpose_backend = false`: Whether to transpose the backend data structure storing the
                            neighbor lists. This is only supported for the
                            `DynamicVectorOfVectors` backend.
                            By default, the neighbors of each point are stored contiguously
                            in memory. This layout optimizes cache hits when looping
                            over all neighbors of a point on CPUs.
                            On GPUs, however, storing all first neighbors of all points
                            contiguously in memory, then all second neighbors, etc.,
                            (`transpose_backend = true`) allows for coalesced
                            memory accesses when all threads process the n-th neighbor
                            of their respective point in parallel.
                            This can lead to a speedup of ~3x in many cases.
- `max_neighbors`: Maximum number of neighbors per particle. This will be used to
                   allocate the `DynamicVectorOfVectors`. It is not used with
                   other backends. The default is 64 in 2D and 324 in 3D.
- `sort_neighbor_lists = true`: Whether to sort the neighbor lists after construction.
                            This can improve cache hits on CPUs and improve coalesced
                            memory access on GPUs.
"""
struct PrecomputedNeighborhoodSearch{NDIMS, NL, ELTYPE, PB, NHS} <:
       AbstractNeighborhoodSearch
    neighbor_lists      :: NL
    search_radius       :: ELTYPE
    periodic_box        :: PB
    neighborhood_search :: NHS
    sort_neighbor_lists :: Bool

    function PrecomputedNeighborhoodSearch{NDIMS}(neighbor_lists, search_radius,
                                                  periodic_box,
                                                  update_neighborhood_search,
                                                  sort_neighbor_lists) where {NDIMS}
        return new{NDIMS, typeof(neighbor_lists),
                   typeof(search_radius),
                   typeof(periodic_box),
                   typeof(update_neighborhood_search)}(neighbor_lists, search_radius,
                                                       periodic_box,
                                                       update_neighborhood_search,
                                                       sort_neighbor_lists)
    end
end

function PrecomputedNeighborhoodSearch{NDIMS}(; search_radius = 0.0, n_points = 0,
                                              periodic_box = nothing,
                                              update_strategy = nothing,
                                              update_neighborhood_search = GridNeighborhoodSearch{NDIMS}(;
                                                                                                         search_radius,
                                                                                                         n_points,
                                                                                                         periodic_box,
                                                                                                         update_strategy),
                                              backend = DynamicVectorOfVectors{Int32},
                                              transpose_backend = false,
                                              max_neighbors = max_neighbors(NDIMS),
                                              sort_neighbor_lists = true) where {NDIMS}
    if search_radius isa Integer
        throw(ArgumentError("`search_radius` cannot be an integer type, since computed " *
                            "distances will be converted to this type"))
    end

    neighbor_lists = construct_backend(backend, n_points, max_neighbors; transpose_backend)

    PrecomputedNeighborhoodSearch{NDIMS}(neighbor_lists, search_radius,
                                         periodic_box, update_neighborhood_search,
                                         sort_neighbor_lists)
end

# Default values for maximum neighbor count
function max_neighbors(NDIMS)
    if NDIMS == 1
        return 32
    elseif NDIMS == 2
        return 64
    elseif NDIMS == 3
        return 320
    end

    throw(ArgumentError("`NDIMS` must be 1, 2, or 3"))
end

@inline Base.ndims(::PrecomputedNeighborhoodSearch{NDIMS}) where {NDIMS} = NDIMS

@inline requires_update(::PrecomputedNeighborhoodSearch) = (true, true)

# TODO Theoretically, inactive points can be supported, but the NHS would need to know
# about inactive points in both point sets, which is not supported by the current API.
@inline supports_inactive_points(::PrecomputedNeighborhoodSearch) = false
@inline function supports_infinite_domain(search::PrecomputedNeighborhoodSearch)
    return supports_infinite_domain(search.neighborhood_search)
end

function initialize!(search::PrecomputedNeighborhoodSearch,
                     x::AbstractMatrix, y::AbstractMatrix;
                     parallelization_backend = default_backend(x),
                     eachindex_y = axes(y, 2))
    (; neighborhood_search, neighbor_lists) = search

    check_inactive_points(search, y, eachindex_y)

    # Initialize grid NHS
    initialize!(neighborhood_search, x, y; parallelization_backend)

    initialize_neighbor_lists!(neighbor_lists, neighborhood_search, x, y,
                               parallelization_backend, search.sort_neighbor_lists)

    return search
end

function update!(search::PrecomputedNeighborhoodSearch,
                 x::AbstractMatrix, y::AbstractMatrix;
                 points_moving = (true, true), parallelization_backend = default_backend(x),
                 eachindex_y = axes(y, 2))
    (; neighborhood_search, neighbor_lists) = search

    check_inactive_points(search, y, eachindex_y)

    # Update the internal neighborhood search
    update!(neighborhood_search, x, y; points_moving, parallelization_backend)

    # Skip update if both point sets are static
    if any(points_moving)
        initialize_neighbor_lists!(neighbor_lists, neighborhood_search, x, y,
                                   parallelization_backend, search.sort_neighbor_lists)
    end

    return search
end

function initialize_neighbor_lists!(neighbor_lists, neighborhood_search, x, y,
                                    parallelization_backend, sort_neighbor_lists)
    # Initialize neighbor lists
    empty!(neighbor_lists)
    resize!(neighbor_lists, size(x, 2))
    for i in eachindex(neighbor_lists)
        neighbor_lists[i] = Int[]
    end

    # Fill neighbor lists
    foreach_point_neighbor(x, y, neighborhood_search;
                           parallelization_backend) do point, neighbor, _, _
        push!(neighbor_lists[point], neighbor)
    end
end

function initialize_neighbor_lists!(neighbor_lists::DynamicVectorOfVectors,
                                    neighborhood_search, x, y, parallelization_backend,
                                    sort_neighbor_lists)
    resize!(neighbor_lists, size(x, 2))

    # `Base.empty!.(neighbor_lists)`, but for all backends
    @threaded parallelization_backend for i in eachindex(neighbor_lists)
        emptyat!(neighbor_lists, i)
    end

    # Fill neighbor lists
    foreach_point_neighbor(x, y, neighborhood_search;
                           parallelization_backend) do point, neighbor, _, _
        pushat!(neighbor_lists, point, neighbor)
    end

    if sort_neighbor_lists
        sorteach!(neighbor_lists)
    end
end

@inline function check_search_radius(neighborhood_search::PrecomputedNeighborhoodSearch,
                                     query_radius)
    # The neighbor loop below skips the distance check for performance reasons,
    # so a different query radius would silently be ignored.
    search_radius_ = search_radius(neighborhood_search)
    if !isapprox(query_radius, search_radius_, atol = eps(search_radius_))
        error("this neighborhood search requires the query `search_radius` to equal its search radius")
    end

    return nothing
end

# Note that calling this function with `@inbounds` is not safe.
# See the comments in `foreach_neighbor_unsafe`.
@propagate_inbounds function mapreduce_neighbor_inner(f, op, neighbor_coords,
                                                      neighborhood_search::PrecomputedNeighborhoodSearch,
                                                      point, point_coords,
                                                      search_radius, init)
    (; periodic_box, neighbor_lists) = neighborhood_search

    # Making the following `@inbounds` is not safe because the neighbor list
    # might not contain `point` if the NHS was not initialized correctly.
    neighbors = neighbor_lists[point]
    reduced = init

    for neighbor_ in eachindex(neighbors)
        neighbor = @inbounds neighbors[neighbor_]

        # Making this `@inbounds` is not safe because
        # `neighbor` (extracted from the neighbor list) is only guaranteed to be in bounds
        # if the neighbor lists were constructed correctly and have not been corrupted.
        neighbor_point_coords = extract_svector(neighbor_coords,
                                                Val(ndims(neighborhood_search)), neighbor)

        pos_diff = convert.(eltype(neighborhood_search),
                            point_coords - neighbor_point_coords)
        distance2 = dot(pos_diff, pos_diff)

        (pos_diff,
         distance2) = compute_periodic_distance(pos_diff, distance2, search_radius,
                                                periodic_box)

        distance = sqrt(distance2)

        # Inline to avoid loss of performance compared to not using this function
        # and unrolling everything.
        value = @inline f(point, neighbor, pos_diff, distance)
        reduced = @inline op(reduced, value)
    end

    return reduced
end

function copy_neighborhood_search(nhs::PrecomputedNeighborhoodSearch,
                                  search_radius, n_points_system, n_points_neighbor;
                                  eachpoint = 1:n_points_neighbor)
    update_neighborhood_search = copy_neighborhood_search(nhs.neighborhood_search,
                                                          search_radius, n_points_system,
                                                          n_points_neighbor;
                                                          eachpoint)

    # For `Vector{Vector}` backend use `max_neighbors(NDIMS)` as fallback.
    # This should never be used because this backend doesn't require a `max_neighbors`.
    max_neighbors_ = max_inner_length(nhs.neighbor_lists, max_neighbors(ndims(nhs)))
    transpose_backend = transposed_backend(nhs.neighbor_lists)
    return PrecomputedNeighborhoodSearch{ndims(nhs)}(; search_radius,
                                                     n_points = n_points_system,
                                                     periodic_box = nhs.periodic_box,
                                                     update_neighborhood_search,
                                                     backend = typeof(nhs.neighbor_lists),
                                                     transpose_backend,
                                                     max_neighbors = max_neighbors_,
                                                     sort_neighbor_lists = nhs.sort_neighbor_lists)
end

@inline function freeze_neighborhood_search(search::PrecomputedNeighborhoodSearch)
    # Indicate that the neighborhood search is static and will not be updated anymore.
    # For the `PrecomputedNeighborhoodSearch`, strip the inner neighborhood search,
    # which is used only for initialization and updating.
    return PrecomputedNeighborhoodSearch{ndims(search)}(search.neighbor_lists,
                                                        search.search_radius,
                                                        search.periodic_box,
                                                        nothing,
                                                        search.sort_neighbor_lists)
end
