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
#   The ranges of points of these rows are computed once per cell.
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

# A neighbor block of at most `BLOCK_SIZE` consecutive neighbor points is described by
# its first point and its number of points. The latter is necessary because a partially
# filled block has `n_points < BLOCK_SIZE` points.
# Both values are packed into a single `Int` as
# `first_point << n_bits(BLOCK_SIZE) | n_points`, so that the filter can  write it
# to the lists of all lanes of a block with a single scatter instruction.
@inline function pack_neighbor_block(first_point, n_points,
                                     ::Val{BLOCK_SIZE}) where {BLOCK_SIZE}
    bits = n_bits(BLOCK_SIZE)

    # Shift `first_point` up by `bits` bits and store `n_points` in the freed lower bits.
    return (first_point << bits) | n_points
end

# Returns `first_point, n_points` of a packed neighbor block.
@inline function unpack_neighbor_block(packed, ::Val{BLOCK_SIZE}) where {BLOCK_SIZE}
    bits = n_bits(BLOCK_SIZE)

    # Shifting down by `bits` drops `n_points` and leaves `first_point`.
    # `(1 << bits) - 1` has the lower `bits` bits set, so `&` keeps only `n_points`.
    return packed >> bits, packed & ((1 << bits) - 1)
end

# Number of bits that are needed to store the numbers `0:n`.
@inline n_bits(n) = 8 * sizeof(n) - leading_zeros(n)

# Filter for one block.
# These are scratch arrays of one task/thread that are reused for each block of that task.
struct BlockFilter
    # One column for each point of the current block with the list of its packed neighbor
    # blocks (see `pack_neighbor_block`), which are the candidates that contain at least
    # one neighbor of this point.
    neighbor_blocks     :: Matrix{Int}
    # The same memory as a vector for the scatter instructions.
    neighbor_blocks_vec :: Vector{Int}
    # Number of neighbor blocks of each point of the current block.
    n_neighbor_blocks   :: Vector{Int}
end

function BlockFilter(max_points_neighbor_cell::Integer, ndims::Integer,
                     ::Val{BLOCK_SIZE}) where {BLOCK_SIZE}
    # Each of the 3^(ndims - 1) rows of three cells has at most
    # `cld(3 * max_points_neighbor_cell, BLOCK_SIZE) <= 3 * cld(max_points_neighbor_cell,
    # BLOCK_SIZE)` candidates.
    max_candidates = 3^ndims * cld(max_points_neighbor_cell, BLOCK_SIZE)
    neighbor_blocks = Matrix{Int}(undef, max_candidates, BLOCK_SIZE)

    return BlockFilter(neighbor_blocks, vec(neighbor_blocks),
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
# `SAFE` determines whether `mapreduce_neighbor` checks `init`.
struct NeighborBlocksOfPoint{SAFE, BLOCK_SIZE, NC, NHS, P, PC}
    # Generic NHS fields.
    neighbor_coords     :: NC
    neighborhood_search :: NHS
    point               :: P
    point_coords        :: PC
    # The filter of this point's block.
    filter::BlockFilter
    # The lane of this point in its block.
    lane::Int

    function NeighborBlocksOfPoint{SAFE, BLOCK_SIZE}(neighbor_coords, neighborhood_search,
                                                     point, point_coords, filter,
                                                     lane) where {SAFE, BLOCK_SIZE}
        return new{SAFE, BLOCK_SIZE, typeof(neighbor_coords), typeof(neighborhood_search),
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
    if size(neighbor_coords, 2) < BLOCK_SIZE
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
    checkbounds(system_coords, NDIMS, Base.OneTo(n_points_in_cells(system_cells)))
    checkbounds(neighbor_coords, NDIMS,
                Base.OneTo(max(n_points_in_cells(neighbor_cells), BLOCK_SIZE)))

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
                                        safe::Val{SAFE},
                                        val_block_size::Val{BLOCK_SIZE}) where {SAFE,
                                                                                BLOCK_SIZE}
    system_cells = system_search.cell_list.cells
    NDIMS = ndims(neighbor_search)
    n_points_computed = 0

    for cell in cell_range
        # Convert once per cell, so that the points below are `Int` like in the other loops.
        n_points_cell = Int(@inbounds n_points_in_cell(system_cells, cell))
        n_points_cell > 0 || continue
        first_point_cell = Int(@inbounds first_point_in_cell(system_cells, cell))
        last_point_cell = first_point_cell + n_points_cell - 1

        # The ranges of points to be split into the candidates (potential neighbor blocks).
        row_ranges = neighboring_row_ranges(neighbor_search, cell, safe)

        # Loop over blocks of `BLOCK_SIZE` consecutive points of the cell.
        for first_point in first_point_cell:BLOCK_SIZE:last_point_cell
            n_points_block = min(BLOCK_SIZE, last_point_cell - first_point + 1)

            # Call the filter to find the true neighbor blocks of each point of this block.
            # This allows `mapreduce_neighbor` to remove the branch that checks
            # if a candidate contains a neighbor of the point.
            find_neighbor_blocks!(filter, system_coords, neighbor_coords, neighbor_search,
                                  first_point, n_points_block, row_ranges,
                                  val_block_size)

            # This is a scalar loop: we don't vectorize over the points of this block
            # but over the points of the neighbor blocks.
            # We loop over blocks of this cell because `find_neighbor_blocks!`
            # vectorizes over the points of a block.
            for lane in 1:n_points_block
                point = first_point + lane - 1

                # Skip points of the cell list that are not in `points`.
                is_in_points(point_mask, point) || continue
                n_points_computed += 1

                # `point` has been bounds checked in `foreach_point_block_list_inner`.
                point_coords = @inbounds extract_svector(system_coords, Val(NDIMS), point)

                neighbors = NeighborBlocksOfPoint{SAFE, BLOCK_SIZE}(neighbor_coords,
                                                                    neighbor_search, point,
                                                                    point_coords, filter,
                                                                    lane)
                @inline f(point, neighbors)
            end
        end
    end

    return n_points_computed
end

# First and last point of each row of three neighboring cells in the first dimension
# around the cell with the linear index `linear_cell_index`.
# The `3^(NDIMS - 1)` ranges are returned as a tuple, so that no array is needed.
@inline function neighboring_row_ranges(neighbor_search, linear_cell_index,
                                        ::Val{SAFE}) where {SAFE}
    (; cell_list) = neighbor_search
    (; cells, linear_indices) = cell_list

    NDIMS = ndims(neighbor_search)

    # Convert the linear cell index to a Cartesian index.
    cell = Tuple(CartesianIndices(linear_indices)[linear_cell_index])
    rows = neighboring_rows(cell)

    return ntuple(Val(3^(NDIMS - 1))) do i
        @inline

        # The three cells of the row are consecutive in the cell list,
        # so their points are contiguous because the points are sorted by cell.
        # `rows[i]` is the Cartesian index of the first cell of the row.
        first_cell = @inbounds cell_index(cell_list, Tuple(rows[i]))

        SAFE && checkbounds(cells, first_cell:(first_cell + 2))
        first_point_row = Int(@inbounds first_point_in_cell(cells, first_cell))
        last_point_row = Int(@inbounds first_point_in_cell(cells, first_cell + 3)) - 1

        return (first_point_row, last_point_row)
    end
end

# For all points of the block of `n_points_block` points starting at `first_point`,
# write the list of the candidates that contain at least one neighbor of the point.
@inline function find_neighbor_blocks!(filter, system_coords, neighbor_coords,
                                       neighborhood_search, first_point, n_points_block,
                                       row_ranges,
                                       val_block_size::Val{BLOCK_SIZE}) where {BLOCK_SIZE}
    (; neighbor_blocks, neighbor_blocks_vec, n_neighbor_blocks) = filter

    NDIMS = ndims(neighborhood_search)
    radius2 = search_radius(neighborhood_search)^2

    # Load the coordinates of all points of the block into an `SVector` of `SIMDReal`.
    # That means the following will compute `BLOCK_SIZE` points at once
    # with SIMD instructions.
    block_coords = block_coords_simd(system_coords, first_point, n_points_block,
                                     Val(NDIMS), val_block_size)

    # Linear index of the first row of the list of each lane.
    lanes = Vec{BLOCK_SIZE, Int}(ntuple(identity, Val(BLOCK_SIZE)))
    column_offsets = (lanes - 1) * size(neighbor_blocks, 1) + 1

    # Number of neighbor blocks of each lane.
    counts = zero(Vec{BLOCK_SIZE, Int})

    # Loop over the rows to be split into candidates (potential neighbor blocks).
    for (first_point_row, last_point_row) in row_ranges
        # Split the row into candidates of `BLOCK_SIZE` consecutive points.
        for candidate_first_point in first_point_row:BLOCK_SIZE:last_point_row
            candidate_n_points = min(BLOCK_SIZE,
                                     last_point_row - candidate_first_point + 1)
            candidate_last_point = candidate_first_point + candidate_n_points - 1

            min_distance2 = candidate_min_distance2(block_coords, neighbor_coords,
                                                    neighborhood_search,
                                                    candidate_first_point,
                                                    candidate_last_point, val_block_size)

            packed_block = pack_neighbor_block(candidate_first_point, candidate_n_points,
                                               val_block_size)

            # Compare the minimum squared distance only once per candidate.
            counts = append_neighbor_block!(neighbor_blocks_vec, column_offsets, counts,
                                            packed_block, min_distance2 <= radius2)
        end
    end

    # `n_neighbor_blocks` has exactly `BLOCK_SIZE` entries.
    @inbounds vstore(counts, n_neighbor_blocks, 1)

    return filter
end

# Minimum squared distance of each point of the block (`block_coords`) to the points
# of the candidate.
# Unlike in `mapreduce_neighbor`, we vectorize over the points of the block
# and not over the points of the (neighbor) candidate to avoid a reduction.
# Therefore, the lanes are the points of the block and the neighbor is a single point.
@inline function candidate_min_distance2(block_coords, neighbor_coords, neighborhood_search,
                                         candidate_first_point, candidate_last_point,
                                         ::Val{BLOCK_SIZE}) where {BLOCK_SIZE}
    NDIMS = ndims(neighborhood_search)
    ELTYPE = eltype(neighborhood_search)

    min_distance2 = SIMDReal{BLOCK_SIZE, ELTYPE}(Inf)
    for neighbor in candidate_first_point:candidate_last_point
        # All points have been bounds checked in `foreach_point_block_list_inner`.
        neighbor_point_coords = @inbounds extract_svector(neighbor_coords, Val(NDIMS),
                                                          neighbor)

        # Compute the distances exactly like `mapreduce_block` (including the conversion
        # to the type of the search radius after computing the difference), so that the
        # filter finds the same neighbors as `mapreduce_neighbor`. With mixed precision,
        # the rounding would differ otherwise.
        pos_diff = SIMDReal{BLOCK_SIZE, ELTYPE}.(block_coords - neighbor_point_coords)
        distance2 = dot(pos_diff, pos_diff)

        # An `ifelse` instead of `min`, which would handle NaNs with extra instructions.
        min_distance2 = ifelse(distance2 < min_distance2, distance2, min_distance2)
    end

    return min_distance2
end

# Coordinates of the block of `n_points_block` points starting at `first_point`
# as an `SVector` of `SIMDReal`.
# Lanes after the last point of the block repeat the last point.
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

# Append `packed_block` to the lists of the lanes of a block that have a neighbor point
# inside this candidate, where `counts` stores the numbers of neighbor blocks of each lane
# so far and `column_offsets` are the linear indices of the first rows of their lists.
# Returns the new `counts`.
@inline function append_neighbor_block!(neighbor_blocks_vec, column_offsets,
                                        counts::Vec{BLOCK_SIZE}, packed_block,
                                        has_neighbor) where {BLOCK_SIZE}
    # Write the neighbor block to the lists of all lanes with a single scatter instruction,
    # but only increase `counts` for lanes that have a neighbor point in this candidate.
    # This avoids a branch that is hard to predict.
    # The lists have been allocated for the maximum number of candidates.
    @inbounds vscatter(Vec{BLOCK_SIZE, Int}(packed_block), neighbor_blocks_vec,
                       column_offsets + counts)

    return counts + vifelse(has_neighbor.data, one(counts), zero(counts))
end

@inline function mapreduce_neighbor(f, op,
                                    neighbors::NeighborBlocksOfPoint{SAFE, BLOCK_SIZE};
                                    init) where {SAFE, BLOCK_SIZE}
    (; neighbor_coords, filter, lane) = neighbors
    (; neighbor_blocks, n_neighbor_blocks) = filter

    SAFE && check_init(op, init)

    # Partial blocks are computed as full blocks with dummy neighbors whose results
    # are discarded. For a partial block at the end of the neighbor points, this would
    # cause out-of-bounds accesses for the dummy neighbors.
    # Therefore, we shift the SIMD loads of the final block to the left to be in bounds.
    last_first_point = size(neighbor_coords, 2) - BLOCK_SIZE + 1

    # Keep one partial result per SIMD lane across the complete neighbor traversal.
    # The lanes are only reduced once per point.
    result = to_simdreal(Val(BLOCK_SIZE), init)

    for i in 1:@inbounds(n_neighbor_blocks[lane])
        packed_block = @inbounds neighbor_blocks[i, lane]
        first_point, n_points = unpack_neighbor_block(packed_block, Val(BLOCK_SIZE))
        result = mapreduce_block(f, op, result, neighbors, first_point, n_points,
                                 last_first_point)
    end

    return reduce_simdreal(op, result, Val(BLOCK_SIZE))
end

# Compute all points of the block of `n_points` consecutive points starting at
# `first_point` at once with SIMD instructions.
# `position_difference` and `process_block` are defined in `nhs_grid_simd_naive.jl`.
@inline function mapreduce_block(f, op, result,
                                 neighbors::NeighborBlocksOfPoint{<:Any, BLOCK_SIZE},
                                 first_point, n_points,
                                 last_first_point) where {BLOCK_SIZE}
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
