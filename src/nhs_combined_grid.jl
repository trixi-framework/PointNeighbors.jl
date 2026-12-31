"""
    CombinedGridNeighborhoodSearch(neighborhood_search::GridNeighborhoodSearch,
                                   search_radius, n_points)

Neighborhood search for multiple point sets that all use the same search radius.
Each point set has its own cell list, but all cell lists use the same grid.
`n_points` is a tuple with the number of points of each point set.
`neighborhood_search` is used as a template to create individual neighborhood searches
for each point set with [`copy_neighborhood_search`](@ref).

The cell lists are managed per point set.
Use [`initialize!`](@ref) and [`update!`](@ref) with the index of a point set to
initialize or update the cell list of this point set.
Therefore, the cell list of a point set only has to be updated once when its points move,
no matter with how many other point sets it is used.

To find neighbors, use [`grid_nhs_pair`](@ref) to obtain a neighborhood search for a pair
of point sets, which can be passed to [`foreach_point_neighbor`](@ref),
[`foreach_point`](@ref) and the other neighbor loops.
"""
struct CombinedGridNeighborhoodSearch{NHS <: GridNeighborhoodSearch}
    # One neighborhood search per point set. These are all created from the same template
    # with the same search radius, so they all use the same grid and are of the same type.
    searches::Vector{NHS}
end

function CombinedGridNeighborhoodSearch(neighborhood_search::GridNeighborhoodSearch,
                                        search_radius, n_points)
    searches = [copy_neighborhood_search(neighborhood_search, search_radius, n, n)
                for n in n_points]

    return CombinedGridNeighborhoodSearch(searches)
end

function Adapt.adapt_structure(to, nhs::CombinedGridNeighborhoodSearch)
    return CombinedGridNeighborhoodSearch(map(search -> Adapt.adapt(to, search),
                                              nhs.searches))
end

@inline function search_radius(nhs::CombinedGridNeighborhoodSearch)
    # All searches have the same search radius.
    return search_radius(first(nhs.searches))
end

"""
    initialize!(nhs::CombinedGridNeighborhoodSearch, point_set::Integer, coords;
                parallelization_backend = default_backend(coords),
                eachindex = axes(coords, 2))

Initialize the cell list of the point set with index `point_set` with the coordinates
`coords`. Optionally, only the points in `eachindex` are added to the cell list.
"""
function initialize!(nhs::CombinedGridNeighborhoodSearch, point_set::Integer, coords;
                     parallelization_backend = default_backend(coords),
                     eachindex = axes(coords, 2))
    initialize_grid!(nhs.searches[point_set], coords; parallelization_backend,
                     eachindex_y = eachindex)

    return nhs
end

"""
    update!(nhs::CombinedGridNeighborhoodSearch, point_set::Integer, coords;
            parallelization_backend = default_backend(coords),
            eachindex = axes(coords, 2))

Update the cell list of the point set with index `point_set` with the coordinates
`coords`. Optionally, only the points in `eachindex` are added to the cell list.
"""
function update!(nhs::CombinedGridNeighborhoodSearch, point_set::Integer, coords;
                 parallelization_backend = default_backend(coords),
                 eachindex = axes(coords, 2))
    update_grid!(nhs.searches[point_set], coords; parallelization_backend,
                 eachindex_y = eachindex)

    return nhs
end

"""
    grid_nhs_pair(nhs::CombinedGridNeighborhoodSearch,
                  point_set::Integer, neighbor_set::Integer)

Neighborhood search to find the neighbors of the points of the point set `point_set`
in the point set `neighbor_set` of `nhs`.
This can be passed to all neighbor loops, e.g., [`foreach_point_neighbor`](@ref) and
[`foreach_point`](@ref).

The returned neighborhood search is a cheap view of the cell lists of `nhs`.
It can only be used to find neighbors and cannot be initialized or updated.
Instead, initialize or update the cell lists of the point sets of `nhs`.

Note that this neighborhood search cannot be used to find neighbors of arbitrary points.
The `point_coords` array passed to the neighbor loops must be identical to the
coordinates of the point set `point_set` that were used in `initialize!` or `update!`.

When the cell lists sort the points (see [`sorts_points`](@ref)),
[`point_permutation`](@ref) of the returned neighborhood search is the permutation of the
point set `neighbor_set`.
The returned neighborhood search can then only be used when the points of both point sets
are reordered with the permutations of their own cell lists, that is,
with `point_permutation(grid_nhs_pair(nhs, i, i))` for point set `i`.
See [`point_permutation`](@ref) for more details.
"""
@inline function grid_nhs_pair(nhs::CombinedGridNeighborhoodSearch, point_set,
                               neighbor_set)
    (; searches) = nhs

    return GridNHSPair(searches[point_set], searches[neighbor_set])
end

# View of the NHSs of two point sets of a `CombinedGridNeighborhoodSearch`.
# The regular neighbor loop only uses `neighbor_search`.
# Because both cell lists use the same grid, optimized NHS implementations can also
# traverse the system points cell by cell with `system_search`.
struct GridNHSPair{NHS} <: AbstractNeighborhoodSearch
    system_search   :: NHS
    neighbor_search :: NHS
end

@inline Base.ndims(nhs::GridNHSPair) = ndims(nhs.neighbor_search)
@inline search_radius(nhs::GridNHSPair) = search_radius(nhs.neighbor_search)
@inline simd_loop(nhs::GridNHSPair) = simd_loop(nhs.neighbor_search)

# Since the `system_search` can be used to traverse the system points cell by cell,
# we have to update it if the system points move.
@inline requires_update(::GridNHSPair) = (true, true)

function initialize!(nhs::GridNHSPair, x::AbstractMatrix, y::AbstractMatrix; kwargs...)
    throw(ArgumentError("a `GridNHSPair` cannot be initialized. " *
                        "Initialize the `CombinedGridNeighborhoodSearch` instead."))
end

function update!(nhs::GridNHSPair, x::AbstractMatrix, y::AbstractMatrix; kwargs...)
    throw(ArgumentError("a `GridNHSPair` cannot be updated. " *
                        "Update the `CombinedGridNeighborhoodSearch` instead."))
end

# The permutation sorts the points of the neighbor point set.
@inline sorts_points(nhs::GridNHSPair) = sorts_points(nhs.neighbor_search)

@inline point_permutation(nhs::GridNHSPair) = point_permutation(nhs.neighbor_search)

# # Create a standalone neighborhood search like the one of the neighbor point set.
# function copy_neighborhood_search(nhs::GridNHSPair, search_radius, n_points;
#                                   eachpoint = 1:n_points)
#     return copy_neighborhood_search(nhs.neighbor_search, search_radius, n_points;
#                                     eachpoint)
# end

# The regular neighbor loop only uses the cell list of the neighbor point set.
@propagate_inbounds function mapreduce_neighbor_inner(f, op, neighbor_coords,
                                                      neighborhood_search::GridNHSPair,
                                                      point, point_coords,
                                                      search_radius, init)
    return mapreduce_neighbor_inner(f, op, neighbor_coords,
                                    neighborhood_search.neighbor_search, point,
                                    point_coords, search_radius, init)
end

# With sorted points and coordinates of a more precise type than the search radius
# (mixed precision), use the cell-relative coordinates of both point sets
# (see `update_relative_coords!`).
# Neither the coordinates of the point nor of its neighbors are loaded and no
# operations are performed in the type of the coordinates.
@propagate_inbounds function mapreduce_neighbor_inner(f, op, neighbor_coords,
                                                      neighborhood_search::GridNHSPair{<:SortingGridNeighborhoodSearch},
                                                      point, point_coords,
                                                      search_radius, init)
    (; system_search, neighbor_search) = neighborhood_search

    # The relative coordinates are only computed in `update!` when the coordinates
    # have a more precise type than the search radius.
    if !uses_relative_coords(point_coords, system_search) ||
       !uses_relative_coords(neighbor_coords, neighbor_search)
        return mapreduce_neighbor_inner(f, op, neighbor_coords, neighbor_search, point,
                                        point_coords, search_radius, init)
    end

    # Making the following `@inbounds` is not safe because we don't know if `point`
    # is in bounds of the relative coordinates of the system point set.
    point_relative_coords = system_search.relative_coords[point]
    cell = Tuple(system_search.point_cells[point])
    reduced = init

    for neighbor_cell_ in neighboring_cells(cell, neighbor_search)
        neighbor_cell = Tuple(neighbor_cell_)

        # Making the following `@inbounds` is not safe because we don't know if
        # `neighbor_cell` is in bounds of the grid.
        neighbors = points_in_cell(neighbor_cell, neighbor_search)

        # The relative coordinates are relative to the corners of the cells, so we have
        # to add the vector from the corner of the neighbor cell to the corner of the
        # point's cell. This is exact because `cell .- neighbor_cell` is -1, 0 or 1.
        # With periodicity, `neighbor_cell` can be outside of the periodic box,
        # and the neighbors are then treated as their periodic images in this cell.
        # Therefore, `compute_periodic_distance` is not needed.
        cell_offset = SVector((cell .- neighbor_cell) .* neighbor_search.cell_size)

        for neighbor in neighbors
            # Making the following `@inbounds` is not safe because we don't know
            # if `neighbor` (extracted from the cell list) is in bounds.
            neighbor_relative_coords = neighbor_search.relative_coords[neighbor]
            pos_diff = point_relative_coords - neighbor_relative_coords + cell_offset
            distance2 = dot(pos_diff, pos_diff)

            if distance2 <= search_radius^2
                distance = sqrt(distance2)

                # Inline to avoid loss of performance compared to not using this function
                # and unrolling everything.
                value = @inline f(point, neighbor, pos_diff, distance)
                reduced = @inline op(reduced, value)
            end
        end
    end

    return reduced
end
