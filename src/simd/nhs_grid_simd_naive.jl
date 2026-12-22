# SIMD-vectorized version of `foreach_point` for the `SortingGridNeighborhoodSearch` on CPUs.
# This is used when `foreach_point` is called with `simd = Val(true)` and the
# `simd_loop` of the neighborhood search is `NaiveSIMDLoop()` (see `select_simd_loop`).
#
# This is the straightforward vectorization of the neighbor loop of one point:
# - Since the points are sorted by cell, the three cells next to each other in the first
#   dimension are one contiguous range of points. Every point loops over the 3^(NDIMS - 1)
#   ranges of its neighboring cells.
# - Each range is cut into blocks of `N` consecutive points for a `NaiveSIMDLoop{N}`),
#   whose values are loaded with SIMD loads. For each block, the distances
#   of all points are computed at once, and the neighbor function is only called when at
#   least one point of the block is a neighbor.
#   It is then called once for all points of the block with `SIMDReal`
#   (see `simd_wrapper.jl`). The results of the points that are not neighbors are discarded.
# - Each SIMD lane keeps its own partial result across all blocks, and the lanes are only
#   reduced once per point.
# - The remaining points of each range (fewer than `BLOCK_SIZE`) are computed with one
#   more block, whose lanes of points outside the range are discarded.
#   This block is only shifted to the left if it would exceed the end of the arrays.
#
# TODO references

# A `SortingGridNeighborhoodSearch` on CPUs without periodicity.
const SortedGridNHS = GridNeighborhoodSearch{<:Any, <:Any,
                                             <:FullGridCellList{<:CompactVectorOfVectors{<:Any,
                                                                                         Nothing,
                                                                                         <:Array}},
                                             <:Any, Nothing}

# Points that are not assigned to a cell (inactive points) are stored at the end.
n_points_in_cells(cells::CompactVectorOfVectors) = last(cells.first_bin_index) - 1

# Use the naive SIMD loop for sorted points on CPUs and keep the block size
# of the `AutoSIMDLoop`.
@inline function select_simd_loop(simd_loop::AutoSIMDLoop, ::GridNHSPair{<:SortedGridNHS},
                                  ::AbstractThreadingBackend)
    return NaiveSIMDLoop{block_size(simd_loop)}()
end

@inline function select_simd_loop(simd_loop::NaiveSIMDLoop, ::GridNHSPair{<:SortedGridNHS},
                                  ::AbstractThreadingBackend)
    return simd_loop
end

function check_simd_loop(::NaiveSIMDLoop, neighborhood_search::GridNeighborhoodSearch)
    if !(neighborhood_search.cell_list isa SortingCellList) ||
       !isnothing(neighborhood_search.periodic_box)
        throw(ArgumentError("`NaiveSIMDLoop()` requires a " *
                            "`SortingGridNeighborhoodSearch` without periodicity"))
    end
end

@inline function foreach_point_inner(f, system_coords, neighbor_coords,
                                     neighborhood_search::GridNHSPair{<:SortedGridNHS},
                                     parallelization_backend::AbstractThreadingBackend,
                                     points, safe::Val{SAFE},
                                     ::LOOP) where {SAFE, BLOCK_SIZE,
                                                    LOOP <: NaiveSIMDLoop{BLOCK_SIZE}}
    (; neighbor_search) = neighborhood_search

    if eltype(system_coords) != eltype(neighbor_coords)
        throw(ArgumentError("with `simd = Val(true)`, `system_coords` and " *
                            "`neighbor_coords` must have the same element type"))
    end

    # The SIMD loads load `BLOCK_SIZE` consecutive neighbor points, even for the remaining
    # points of a range (see `mapreduce_neighbor`).
    if size(neighbor_coords, 2) < BLOCK_SIZE
        return foreach_point_inner(f, system_coords, neighbor_coords, neighbor_search,
                                   parallelization_backend, points, safe, NoSIMDLoop())
    end

    # The points of the cell list are simply `1:n` for sorted points.
    # After this check, we can skip all bounds checks for loading coordinates,
    # assuming the cell list is correct and does not store a different number of points.
    # The SIMD loads load at least `BLOCK_SIZE` neighbor points.
    checkbounds(neighbor_coords, ndims(neighbor_search),
                Base.OneTo(max(n_points_in_cells(neighbor_search.cell_list.cells),
                               BLOCK_SIZE)))

    @threaded parallelization_backend for point in points
        point_coords = @inbounds extract_svector(system_coords, Val(ndims(neighbor_search)),
                                                 point)

        # No preparation necessary for the naive SIMD loop. Just set the flag of
        # `NeighborsOfPoint` to use the SIMD loop in `mapreduce_neighbor`.
        neighbors = NeighborsOfPoint{SAFE, LOOP}(neighbor_coords, neighbor_search,
                                                 point, point_coords)
        @inline f(point, neighbors)
    end

    return nothing
end

@inline function mapreduce_neighbor(f, op,
                                    neighbors::NeighborsOfPoint{SAFE,
                                                                NaiveSIMDLoop{BLOCK_SIZE}};
                                    init) where {SAFE, BLOCK_SIZE}
    (; neighborhood_search, point_coords, neighbor_coords) = neighbors
    (; cell_list) = neighborhood_search
    (; first_bin_index) = cell_list.cells

    SAFE && check_init(op, init)

    # The cell of the point in the grid of the neighbor point set.
    cell = cell_coords(point_coords, neighborhood_search)

    # All rows of neighboring cells exist only if the cell is not in the padding layer.
    # This also throws the usual error for coordinates that are NaN or outside the grid.
    SAFE && check_cell_bounds(cell_list, cell)

    # Keep one partial result per SIMD lane across all blocks.
    # The lanes are only reduced once per point.
    result = to_simdreal(Val(BLOCK_SIZE), init)

    # Loop over rows of three neighboring cells in the first dimension.
    for row in neighboring_rows(cell)
        # The rows have been bounds checked with `check_cell_bounds` above.
        first_cell = @inbounds cell_index(cell_list, Tuple(row))

        # The points of the row are contiguous because the points are sorted by cell.
        first_point = Int(@inbounds first_bin_index[first_cell])
        last_point = Int(@inbounds first_bin_index[first_cell + 3]) - 1

        # Blocks of `BLOCK_SIZE` consecutive points.
        while first_point + BLOCK_SIZE - 1 <= last_point
            result = mapreduce_full_block(f, op, result, neighbors, first_point,
                                          Val(BLOCK_SIZE))
            first_point += BLOCK_SIZE
        end

        # The remaining points of the range (fewer than `BLOCK_SIZE`).
        if first_point <= last_point
            result = mapreduce_remaining_block(f, op, result, neighbors, first_point,
                                               last_point, Val(BLOCK_SIZE))
        end
    end

    return reduce_simdreal(op, result, Val(BLOCK_SIZE))
end

@inline function neighboring_rows(cell::NTuple{NDIMS}) where {NDIMS}
    # For `cell = (x, y, z)`, this returns the Cartesian indices of the first cells
    # of the rows of three neighboring cells in the first dimension,
    # {x-1} × {y-1, y, y+1} × {z-1, z, z+1}.
    # In 2D, it correspondingly returns {x-1} × {y-1, y, y+1}.
    # The three cells of a row are contiguous in the sorted points.
    range_x = (cell[1] - 1):(cell[1] - 1)
    range_yz = @inline(i -> (cell[i + 1] - 1):(cell[i + 1] + 1))
    return CartesianIndices((range_x, ntuple(range_yz, Val(NDIMS - 1))...))
end

# Compute all `BLOCK_SIZE` neighbors starting at `first_point` at once with SIMD instructions.
# Blocks that don't contain any neighbors (within the search radius) are skipped.
@inline function mapreduce_full_block(f, op, result, neighbors, first_point,
                                      ::Val{BLOCK_SIZE}) where {BLOCK_SIZE}
    (; neighbor_coords, neighborhood_search, point, point_coords) = neighbors
    search_radius2 = search_radius(neighborhood_search)^2

    # Neighbor becomes a `SIMDIndex`, so everything below is computed for all
    # `BLOCK_SIZE` neighbors at once with SIMD instructions.
    neighbor = SIMDRange{BLOCK_SIZE}(first_point)
    pos_diff = position_difference(point_coords, neighbor_coords, neighbor,
                                   neighborhood_search)
    distance2 = dot(pos_diff, pos_diff)
    is_neighbor = distance2 <= search_radius2

    # Skip the block if no point is a neighbor.
    any(is_neighbor.data) || return result

    return process_block(f, op, result, point, neighbor, pos_diff, distance2,
                         is_neighbor, search_radius2)
end

# Compute the remaining neighbors `first_point:last_point` of a range, which are fewer than
# `BLOCK_SIZE`, with one block of `BLOCK_SIZE` points that contains all of them.
# The lanes of the points outside of `first_point:last_point` are discarded
# like the lanes of points that are not neighbors.
@inline function mapreduce_remaining_block(f, op, result, neighbors, first_point,
                                           last_point,
                                           ::Val{BLOCK_SIZE}) where {BLOCK_SIZE}
    (; neighbor_coords, neighborhood_search, point, point_coords) = neighbors
    search_radius2 = search_radius(neighborhood_search)^2

    # Start the block at `first_point`, but shift it to the left if it would exceed the end
    # of the arrays. `last_load_point` is >= 1 because `foreach_point_inner` uses
    # the scalar loop if there are fewer than `BLOCK_SIZE` neighbor points.
    last_load_point = size(neighbor_coords, 2) - BLOCK_SIZE + 1
    load_point = min(first_point, last_load_point)
    neighbor = SIMDRange{BLOCK_SIZE}(load_point)
    pos_diff = position_difference(point_coords, neighbor_coords, neighbor,
                                   neighborhood_search)
    distance2 = dot(pos_diff, pos_diff)
    is_neighbor = (neighbor >= first_point) & (neighbor <= last_point) &
                  (distance2 <= search_radius2)

    # Skip the block if no point is a neighbor.
    any(is_neighbor.data) || return result

    return process_block(f, op, result, point, neighbor, pos_diff, distance2,
                         is_neighbor, search_radius2)
end

# Position differences of the point with coordinates `point_coords` to all neighbors
# of the `SIMDIndex` `neighbor`.
@inline function position_difference(point_coords, neighbor_coords,
                                     neighbor::SIMDIndex{BLOCK_SIZE},
                                     neighborhood_search) where {BLOCK_SIZE}
    NDIMS = ndims(neighborhood_search)
    ELTYPE = eltype(neighborhood_search)

    # All neighbors have been bounds checked in `foreach_point_inner`.
    neighbor_point_coords = @inbounds extract_svector(neighbor_coords, Val(NDIMS),
                                                      neighbor)

    # Convert to the type of the search radius after computing the difference.
    return SIMDReal{BLOCK_SIZE, ELTYPE}.(point_coords - neighbor_point_coords)
end

# Call the neighbor function once for all points of the block of `neighbor` and combine the
# results of the points with `is_neighbor` with `result`.
@inline function process_block(f, op, result, point, neighbor, pos_diff, distance2,
                               is_neighbor, search_radius2)
    # Use a valid dummy distance (`search_radius`) for points that are not neighbors.
    # Their results are discarded below.
    distance = sqrt(ifelse(is_neighbor, distance2, search_radius2))

    value = @inline f(point, neighbor, pos_diff, distance)

    # Don't update the results of the points that are not neighbors.
    # Masking (`ifelse`) after `op` compiles to masked operations (for example, one masked
    # addition per component with AVX-512). Replacing the values of these points
    # by `init` before `op` would need an extra select per component.
    return ifelse(is_neighbor, @inline(op(result, value)), result)
end
