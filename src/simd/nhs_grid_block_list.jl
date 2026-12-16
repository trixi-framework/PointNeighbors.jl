# SIMD-vectorized version of `foreach_point` for the `SortingGridNeighborhoodSearch` on CPUs
# with lists of neighbor blocks.
# This is used when `foreach_point` is called with `simd = Val(true)` and the
# `simd_loop` of the neighborhood search is a `BlockListSIMDLoop` or an `AutoSIMDLoop`
# (see `select_simd_loop`).
#
# To understand the SIMD implementations, start with the `NaiveSIMDLoop`, which is the
# simplest SIMD-vectorized neighbor loop.
#
# The main ideas are:
# - The points of each cell are split into blocks of `BLOCK_SIZE` consecutive points.
#   Since the points are sorted by cell, the points of a block are contiguous in memory,
#   so the values of all points of a block are loaded with SIMD loads.
# - For each cell, the points of each row of three neighboring cells in the first dimension,
#   which are contiguous in memory (see `neighboring_rows`), are split into blocks of
#   `BLOCK_SIZE` consecutive points (which we call the "candidates").
#   These are collected once per cell.
#   Splitting whole rows instead of each cell gives fewer partially filled candidate blocks.
# - For each block of the cell, a cheap first pass (the filter) finds out which candidates
#   contain at least one neighbor of each point of the block. For every point of the block,
#   these candidates (the true neighbor blocks of the point) are stored in a list.
# - For each point, `mapreduce_neighbor` then only visits the neighbor blocks in its list
#   and computes all `BLOCK_SIZE` points of a neighbor block at once with SIMD
#   instructions by calling the neighbor function with `SIMDReal` (see `simd_wrapper.jl`).
#   The results of points that are not neighbors are discarded.
# - Each SIMD lane keeps its own partial result across all neighbor blocks,
#   and the lanes are only reduced once per point.
#
# The points of the outer loop are taken from a cell list of the system points on the same
# grid as the cell list of the neighbor points. Therefore, this is only implemented for the
# point set pairs of a `CombinedGridNeighborhoodSearch`, where each point set has its own
# cell list on the same grid.

@propagate_inbounds function first_point_in_cell(cells::CompactVectorOfVectors, cell)
    return cells.first_bin_index[cell]
end

# For sorted points, the points of a cell are the `n_points_in_cell(cells, cell)`
# consecutive points starting at `first_point_in_cell(cells, cell)`.
@propagate_inbounds function n_points_in_cell(cells::CompactVectorOfVectors, cell)
    return cells.first_bin_index[cell + 1] - cells.first_bin_index[cell]
end

function max_points_in_cells(cells)
    return maximum(cell -> Int(@inbounds n_points_in_cell(cells, cell)), eachindex(cells),
                   init = 0)
end

# A block of at most `BLOCK_SIZE` consecutive neighbor points. `n_points` is necessary
# because a partially filled block has `n_points < BLOCK_SIZE` points.
struct NeighborBlock
    # TODO why are these Int and not Int32? Wouldn't less memory traffic help here with performance?
    first_point :: Int
    n_points    :: Int
end

# Filter for one block.
# These are scratch arrays of one task/thread that are reused for each block of that task.
struct BlockFilter
    # First point and number of points of each candidate (block) of the current cell.
    candidate_first_point :: Vector{Int}
    candidate_n_points    :: Vector{Int}
    # One column for each point of the current block with the list of its neighbor blocks,
    # which are the candidates that contain at least one neighbor of this point.
    neighbor_blocks       :: Matrix{NeighborBlock}
    # Number of neighbor blocks of each point of the current block.
    n_neighbor_blocks     :: Vector{Int}
end

function BlockFilter(max_points_neighbor_cell::Integer, ndims::Integer,
                     ::Val{BLOCK_SIZE}) where {BLOCK_SIZE}
    # Each of the 3^(ndims - 1) rows of three cells has at most
    # `cld(3 * max_points_neighbor_cell, BLOCK_SIZE) <= 3 * cld(max_points_neighbor_cell,
    # BLOCK_SIZE)` candidates.
    max_candidates = 3^ndims * cld(max_points_neighbor_cell, BLOCK_SIZE)

    return BlockFilter(Vector{Int}(undef, max_candidates),
                       Vector{Int}(undef, max_candidates),
                       Matrix{NeighborBlock}(undef, max_candidates, BLOCK_SIZE),
                       Vector{Int}(undef, BLOCK_SIZE))
end

# Buffers of the block-list SIMD loop, which are stored in the `GridNeighborhoodSearch`
# of the system points, so that they don't have to be allocated in every call.
# They only hold intermediate values of a single call and grow when needed.
# Therefore, the same neighborhood search must not be used in multiple concurrent calls
# of `foreach_point`.
struct BlockListBuffers
    filters       :: Vector{BlockFilter} # One filter per task/thread.
    point_mask    :: Vector{Bool}        # See `create_point_mask!`.
    n_points_task :: Vector{Int}         # Number of computed points of each task.
    next_chunk    :: Threads.Atomic{Int} # See `foreach_cell_chunk`.
end

function BlockListBuffers()
    return BlockListBuffers(BlockFilter[], Bool[], Int[], Threads.Atomic{Int}(1))
end

# Make sure that there is a filter for each task that is large enough for
# `max_points_neighbor_cell` points per neighbor cell.
function resize_filters!(filters, max_points_neighbor_cell, ndims, n_tasks,
                         val_block_size::Val{BLOCK_SIZE}) where {BLOCK_SIZE}
    max_candidates = 3^ndims * cld(max_points_neighbor_cell, BLOCK_SIZE)

    # All filters have the same size, so it is enough to check the first one.
    if length(filters) < n_tasks ||
       size(first(filters).neighbor_blocks, 1) < max_candidates ||
       size(first(filters).neighbor_blocks, 2) != BLOCK_SIZE
        # Resize the list of filters and create new filters of the right size.
        resize!(filters, n_tasks)
        for i in eachindex(filters)
            filters[i] = BlockFilter(max_points_neighbor_cell, ndims, val_block_size)
        end
    end

    return filters
end

# The neighbors of a single point.
struct NeighborBlocksOfPoint{BLOCK_SIZE, NC, NHS, P, PC}
    # Generic NHS fields.
    neighbor_coords     :: NC
    neighborhood_search :: NHS
    point               :: P
    point_coords        :: PC
    # The filter of this point's block.
    filter              :: BlockFilter
    # The lane of this point in its block.
    lane                :: Int

    function NeighborBlocksOfPoint{BLOCK_SIZE}(neighbor_coords, neighborhood_search, point,
                                               point_coords, filter,
                                               lane) where {BLOCK_SIZE}
        return new{BLOCK_SIZE, typeof(neighbor_coords), typeof(neighborhood_search),
                   typeof(point), typeof(point_coords)}(neighbor_coords,
                                                        neighborhood_search, point,
                                                        point_coords, filter, lane)
    end
end

# Use the block-list SIMD loop for sorted points on CPUs by default
# and keep the block size of the `AutoSIMDLoop`.
@inline function select_simd_loop(simd_loop::AutoSIMDLoop, ::GridNHSPair{<:SortedGridNHS},
                                  ::AbstractThreadingBackend)
    return BlockListSIMDLoop{block_size(simd_loop)}()
end

@inline function select_simd_loop(simd_loop::BlockListSIMDLoop,
                                  ::GridNHSPair{<:SortedGridNHS},
                                  ::AbstractThreadingBackend)
    return simd_loop
end

# The points of the outer loop are taken from the cell list of the system point set,
# so that we loop over the points cell by cell.
# Points of this cell list that are not in `points` are skipped. All points in `points`
# must be in this cell list.
@inline function foreach_point_inner(f, system_coords, neighbor_coords,
                                     neighborhood_search::GridNHSPair{<:SortedGridNHS},
                                     parallelization_backend::AbstractThreadingBackend,
                                     points, safe::Val,
                                     ::BlockListSIMDLoop{BLOCK_SIZE}) where {BLOCK_SIZE}
    (; system_search, neighbor_search) = neighborhood_search

    if eltype(system_coords) != eltype(neighbor_coords)
        throw(ArgumentError("with `simd = Val(true)`, `system_coords` and " *
                            "`neighbor_coords` must have the same element type"))
    end

    # The SIMD loads in `mapreduce_neighbor` load `BLOCK_SIZE` consecutive neighbor points.
    # Fall back to a scalar loop for fewer than `BLOCK_SIZE` neighbor points.
    # TODO what about NDIMS > 3?
    if ndims(neighbor_search) > 3 || size(neighbor_coords, 2) < BLOCK_SIZE
        return foreach_point_inner(f, system_coords, neighbor_coords, neighbor_search,
                                   parallelization_backend, points, safe, NoSIMDLoop())
    end

    buffers = system_search.simd_buffers
    # Create a mask to efficiently check if a point is in `points`.
    point_mask = create_point_mask!(buffers, points, size(system_coords, 2),
                                    parallelization_backend)
    n_points_computed = foreach_point_block_list_inner(f, system_coords, neighbor_coords,
                                                       system_search, neighbor_search,
                                                       parallelization_backend, buffers,
                                                       point_mask, safe, Val(BLOCK_SIZE))

    # The cell list contains every point only once, so if fewer points than in `points`
    # have been computed, some points in `points` are not in the cell list and have been
    # incorrectly skipped.
    if n_points_computed != length(points)
        throw(ArgumentError("with `simd = Val(true)`, all `points` must be in the cell " *
                            "list of the system points"))
    end

    return nothing
end

# Returns the number of points for which `f` has been called.
function foreach_point_block_list_inner(f::T, system_coords, neighbor_coords,
                                        system_search::SortedGridNHS,
                                        neighbor_search::SortedGridNHS,
                                        parallelization_backend, buffers,
                                        point_mask, safe::Val{SAFE},
                                        val_block_size::Val{BLOCK_SIZE}) where {T, SAFE,
                                                                                BLOCK_SIZE}
    system_cells = system_search.cell_list.cells
    neighbor_cells = neighbor_search.cell_list.cells
    NDIMS = ndims(neighbor_search)

    # The points of the cell lists are simply `1:n` for sorted points.
    # With these checks, we can skip all bounds checks for loading coordinates.
    # The SIMD loads in `mapreduce_neighbor` load at least `BLOCK_SIZE` neighbor points.
    if SAFE
        checkbounds(system_coords, NDIMS, Base.OneTo(n_points_in_cells(system_cells)))
        checkbounds(neighbor_coords, NDIMS,
                    Base.OneTo(max(n_points_in_cells(neighbor_cells), BLOCK_SIZE)))
    end

    n_tasks_ = n_tasks(parallelization_backend)
    max_points_neighbor = max_points_in_cells(neighbor_cells)
    filters = resize_filters!(buffers.filters, max_points_neighbor, NDIMS, n_tasks_,
                              val_block_size)
    # Initialize the number of computed points of each task to zero.
    n_points_task = fill!(resize!(buffers.n_points_task, n_tasks_), 0)

    # Each cell only writes to its own points, so all cells can be processed in parallel.
    # This is a load-balanced threaded loop over chunks of whole rows of cells
    # (whose points are contiguous in memory).
    foreach_cell_chunk(system_search, parallelization_backend,
                       buffers.next_chunk) do task, cell_range
        n_points = foreach_point_in_cells(f, system_coords, neighbor_coords,
                                          system_search, neighbor_search, cell_range,
                                          @inbounds(filters[task]), point_mask, safe,
                                          val_block_size)
        @inbounds n_points_task[task] += n_points
    end

    return sum(n_points_task)
end

# Mask to check if a point is in `points`.
# A range can be used directly, so that no mask has to be created.
@inline create_point_mask!(buffers, points::AbstractUnitRange, n_points,
                           parallelization_backend) = points

function create_point_mask!(buffers, points, n_points, parallelization_backend)
    mask = fill!(resize!(buffers.point_mask, n_points), false)

    @boundscheck checkbounds(mask, Base.OneTo(n_points))

    @threaded parallelization_backend for point in points
        @inbounds mask[point] = true
    end

    return mask
end

# `point` must be in bounds of the mask.
@inline is_in_points(mask::Vector{Bool}, point) = @inbounds mask[point]
@inline is_in_points(points::AbstractUnitRange, point) = point in points

@inline n_tasks(::SerialBackend) = 1
@inline n_tasks(_) = Threads.nthreads()

# Call `f(task, cell_range)` for chunks of whole rows of cells in parallel.
# The tasks take the chunks one after another, so that a task with more points in its
# chunks takes fewer chunks, and all tasks work on neighboring rows at the same time,
# which share their neighbor cells in the cache.
@inline function foreach_cell_chunk(f::F, neighborhood_search, parallelization_backend,
                                    next_chunk) where {F}
    (; cells, linear_indices) = neighborhood_search.cell_list

    n_cells = length(cells)
    row_length = size(linear_indices, 1)

    # A chunk is one whole row of cells if a row is at least 100 cells,
    # or multiple whole rows spanning at least 100 cells if the rows are shorter.
    cells_per_chunk = row_length * cld(100, row_length)
    n_chunks = cld(n_cells, cells_per_chunk)

    next_chunk[] = 1

    @threaded parallelization_backend for task in 1:n_tasks(parallelization_backend)
        # As long as there are chunks left, take the next chunk and process it.
        while (chunk = Threads.atomic_add!(next_chunk, 1)) <= n_chunks
            start = (chunk - 1) * cells_per_chunk + 1
            end_ = min(chunk * cells_per_chunk, n_cells)

            @inline f(task, start:end_)
        end
    end
end

# Returns the number of points for which `f` has been called.
@inline function foreach_point_in_cells(f, system_coords, neighbor_coords, system_search,
                                        neighbor_search, cell_range, filter, point_mask,
                                        safe,
                                        val_block_size::Val{BLOCK_SIZE}) where {BLOCK_SIZE}
    system_cells = system_search.cell_list.cells
    NDIMS = ndims(neighbor_search)
    n_points_computed = 0

    for cell in cell_range
        # TODO why is this converted to Int? What's the problem with Int32?
        n_points_cell = Int(@inbounds n_points_in_cell(system_cells, cell))
        n_points_cell > 0 || continue
        first_point_cell = Int(@inbounds first_point_in_cell(system_cells, cell))
        last_point_cell = first_point_cell + n_points_cell - 1

        # Collect the candidates (potential neighbor blocks) in `filter`.
        n_candidates = collect_candidates!(filter, neighbor_search, cell, safe,
                                           val_block_size)

        # Loop over blocks of `BLOCK_SIZE` consecutive points of the cell.
        for first_point in first_point_cell:BLOCK_SIZE:last_point_cell
            n_points_block = min(BLOCK_SIZE, last_point_cell - first_point + 1)

            # Call the filter to find the true neighbor blocks of each point of this block.
            # This allows `mapreduce_neighbor` to remove the branch that checks
            # if a candidate contains a neighbor of the point.
            find_neighbor_blocks!(filter, system_coords, neighbor_coords, neighbor_search,
                                  first_point, n_points_block, n_candidates,
                                  val_block_size)

            # This is a scalar loop: we don't vectorize over the points of this block
            # but over the points of the neighbor blocks.
            # We only loop over blocks of this cell because `find_neighbor_blocks!`
            # vectorizes over these blocks.
            for lane in 1:n_points_block
                point = first_point + lane - 1

                # Skip points of the cell list that are not in `points`.
                is_in_points(point_mask, point) || continue
                n_points_computed += 1

                # `point` has been bounds checked in `foreach_point_block_list_inner`.
                point_coords = @inbounds extract_svector(system_coords, Val(NDIMS), point)

                neighbors = NeighborBlocksOfPoint{BLOCK_SIZE}(neighbor_coords,
                                                              neighbor_search, point,
                                                              point_coords, filter, lane)
                @inline f(point, neighbors)
            end
        end
    end

    return n_points_computed
end

# Collect a list of candidates (potential neighbor blocks) for the points of `cell`
# in `filter`. Returns the number of candidates.
# TODO is there not an easier way to get the candidates?
@inline function collect_candidates!(filter, neighbor_search, cell_index, ::Val{SAFE},
                                     ::Val{BLOCK_SIZE}) where {SAFE, BLOCK_SIZE}
    (; cell_list) = neighbor_search
    (; cells, linear_indices) = cell_list
    (; candidate_first_point, candidate_n_points) = filter

    # Convert the linear cell index to a Cartesian index.
    # TODO is there not an easier way? Did we never have to do this reverse linear_indices before?
    cell = Tuple(CartesianIndices(linear_indices)[cell_index])

    # The candidates are the blocks of `BLOCK_SIZE` consecutive points of the neighboring
    # rows of three neighboring cells in the first dimension.
    n_candidates = 0
    for row in neighboring_rows(cell)
        # The three cells of the row are consecutive in the cell list,
        # so their points are contiguous because the points are sorted by cell.
        # `row` is the Cartesian index of the first cell of the row.
        first_cell = @inbounds cell_index(cell_list, Tuple(row))

        SAFE && checkbounds(cells, first_cell:(first_cell + 2))
        first_point_row = Int(@inbounds first_point_in_cell(cells, first_cell))
        last_point_row = Int(@inbounds first_point_in_cell(cells, first_cell + 3)) - 1

        # Split the row into blocks of `BLOCK_SIZE` consecutive points
        # and add them to the list.
        for first_point in first_point_row:BLOCK_SIZE:last_point_row
            n_candidates += 1
            @inbounds candidate_first_point[n_candidates] = first_point
            @inbounds candidate_n_points[n_candidates] = min(BLOCK_SIZE,
                                                             last_point_row -
                                                             first_point + 1)
        end
    end

    return n_candidates
end

# For all lanes of the block of `n_points_block` points starting at `first_point`,
# write the list of the candidates that contain at least one neighbor of the lane.
# This simple filter checks all points of each candidate.
@inline function find_neighbor_blocks!(filter, system_coords, neighbor_coords,
                                       neighborhood_search, first_point, n_points_block,
                                       n_candidates,
                                       val_block_size::Val{BLOCK_SIZE}) where {BLOCK_SIZE}
    (; candidate_first_point, candidate_n_points, neighbor_blocks,
     n_neighbor_blocks) = filter

    NDIMS = ndims(neighborhood_search)
    # TODO This was `filter_radius2` before. I changed this because I don't see how the
    #      filter is using different rounding. I think this is not necessary here and
    #      only will become relevant in the next branch with improved filter.
    #      Check that this is correct and doesn't regress performance.
    radius2 = search_radius(neighborhood_search)^2

    # Load the coordinates of all points of the block into an `SVector` of `SIMDReal`.
    # That means the following will compute `BLOCK_SIZE` points at once with SIMD instructions.
    block_coords = block_coords_simd(system_coords, first_point, n_points_block,
                                     Val(NDIMS), val_block_size)

    # Number of neighbor blocks of each lane.
    counts = zero(Vec{BLOCK_SIZE, Int})
    for candidate in 1:n_candidates
        first_point = @inbounds candidate_first_point[candidate]
        n_points = @inbounds candidate_n_points[candidate]

        # Check each point of the candidate for all lanes at once.
        # Unlike in `mapreduce_neighbor`, we vectorize over the points of the block
        # and not over the points of the (neighbor) candidate to avoid a reduction.
        # Therefore, the lanes are the points of the block and the neighbor is a single point.
        has_neighbor = SIMDBool(Vec{BLOCK_SIZE, Bool}(false))
        for neighbor in first_point:(first_point + n_points - 1)
            # All points have been bounds checked in `foreach_point_block_list_inner`.
            neighbor_point_coords = @inbounds extract_svector(neighbor_coords, Val(NDIMS),
                                                              neighbor)
            pos_diff = block_coords - neighbor_point_coords
            distance2 = dot(pos_diff, pos_diff)

            # Update `has_neighbor` for a lane if the corresponding point
            # has a neighbor point in this candidate.
            has_neighbor |= distance2 <= radius2
        end

        neighbor_block = NeighborBlock(first_point, n_points)
        counts = append_neighbor_block!(neighbor_blocks, counts, neighbor_block,
                                        has_neighbor)
    end

    # TODO can this be done with a SIMD store instead of a scalar loop?
    for lane in 1:BLOCK_SIZE
        @inbounds n_neighbor_blocks[lane] = counts[lane]
    end

    return filter
end

# Coordinates of the block of `n_points_block` points starting at `first_point`
# as an `SVector` of `SIMDReal`. Lanes after the last point of the block repeat the last point.
# TODO why do the lanes after the last point repeat the last point?
#      Why not shift the block to end at the last point like it's done for the remainder loop?
#      Then this could be a vload, no?
# TODO I modified this function to use `map` instead of one unreadable `ntuple`. Check performance!
@inline function block_coords_simd(coords, first_point, n_points_block, ::Val{NDIMS},
                                   ::Val{BLOCK_SIZE}) where {NDIMS, BLOCK_SIZE}
    # `BLOCK_SIZE` points starting at `first_point`, but repeating the last point
    # if there are fewer than `BLOCK_SIZE` points left.
    points = ntuple(@inline(lane -> first_point + min(lane, n_points_block) - 1),
                    Val(BLOCK_SIZE))

    # Each component of the returned `SVector` is a `SIMDReal`.
    @inline function coords_component(dim)
        values = map(@inline(point -> @inbounds coords[dim, point]), points)
        return SIMDReal(Vec{BLOCK_SIZE, eltype(coords)}(values))
    end

    return SVector(ntuple(coords_component, Val(NDIMS)))
end

# Append `neighbor_block` to the lists of the lanes that have a neighbor point inside
# this candidate, where `counts` stores the numbers of neighbor blocks of each lane so far.
# Returns the new `counts`.
@inline function append_neighbor_block!(neighbor_blocks, counts::Vec{BLOCK_SIZE},
                                        neighbor_block, has_neighbor) where {BLOCK_SIZE}
    # Write the neighbor block to the lists of all lanes, but only increase `counts`
    # for lanes that have a neighbor point in this candidate.
    # This avoids a branch that is hard to predict.
    # TODO can this be done with a SIMD store instead of a scalar loop?
    for lane in 1:BLOCK_SIZE
        @inbounds neighbor_blocks[counts[lane] + 1, lane] = neighbor_block
    end

    return counts + vifelse(has_neighbor.data, one(counts), zero(counts))
end

# TODO why does this process all neighbor blocks at once, but the naive loop distinguishes
#      between full and remaining blocks?
@inline function mapreduce_neighbor(f, op,
                                    neighbors::NeighborBlocksOfPoint{BLOCK_SIZE};
                                    init) where {BLOCK_SIZE}
    (; neighbor_coords, filter, lane) = neighbors
    (; neighbor_blocks, n_neighbor_blocks) = filter

    # Partial blocks are computed as full blocks with dummy neighbors whose results
    # are discarded. For a partial block at the end of the neighbor points, this would
    # cause out-of-bounds accesses for the dummy neighbors.
    # Therefore, we shift the SIMD loads of the final block to the left to be in bounds.
    last_first_point = size(neighbor_coords, 2) - BLOCK_SIZE + 1

    # Keep one partial result per SIMD lane across the complete neighbor traversal.
    # The lanes are only reduced once per point.
    result = to_simdreal(Val(BLOCK_SIZE), init)

    for i in 1:@inbounds(n_neighbor_blocks[lane])
        neighbor_block = @inbounds neighbor_blocks[i, lane]
        result = block_neighbors(f, op, result, neighbors, neighbor_block.first_point,
                                 neighbor_block.n_points, last_first_point)
    end

    return reduce_simdreal(op, result, Val(BLOCK_SIZE))
end

# Compute all points of the block of `n_points` consecutive points starting at
# `first_point` at once with SIMD instructions.
# `position_difference` and `process_block` are defined in `nhs_grid_simd_naive.jl`.
# TODO find a better name for `block_neighbors` since it doesn't return a block or neighbors or so.
@inline function block_neighbors(f, op, result,
                                 neighbors::NeighborBlocksOfPoint{BLOCK_SIZE}, first_point,
                                 n_points, last_first_point) where {BLOCK_SIZE}
    (; neighbor_coords, neighborhood_search, point, point_coords) = neighbors
    search_radius2 = search_radius(neighborhood_search)^2

    # Shift the lanes to the left if they would go beyond the last point.
    # Then, the lanes are always contiguous in memory, which allows SIMD loads.
    # All points have been bounds checked in `foreach_point_block_list_inner`.
    load_point = min(first_point, last_first_point)
    neighbor = SIMDRange{BLOCK_SIZE}(load_point)
    pos_diff = position_difference(point_coords, neighbor_coords, neighbor,
                                   neighborhood_search)
    distance2 = dot(pos_diff, pos_diff)

    # Lanes outside of the block are discarded.
    # Unlike in the naive SIMD loop, blocks without neighbors have already been skipped.
    last_point = first_point + n_points - 1
    is_neighbor = (neighbor >= first_point) & (neighbor <= last_point) &
                  (distance2 <= search_radius2)

    return process_block(f, op, result, point, neighbor, pos_diff, distance2,
                         is_neighbor, search_radius2)
end
