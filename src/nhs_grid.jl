@doc raw"""
    GridNeighborhoodSearch{NDIMS}(; search_radius = 0.0, n_points = 0,
                                  periodic_box = nothing,
                                  cell_list = DictionaryCellList{NDIMS}(),
                                  update_strategy = nothing)

Simple grid-based neighborhood search with uniform search radius.
The domain is divided into a regular grid.
For each (non-empty) grid cell, a list of points in this cell is stored.
Instead of representing a finite domain by an array of cells, a potentially infinite domain
is represented by storing cell lists in a hash table (using Julia's `Dict` data structure),
indexed by the cell index tuple
```math
\left( \left\lfloor \frac{x}{d} \right\rfloor, \left\lfloor \frac{y}{d} \right\rfloor \right) \quad \text{or} \quad
\left( \left\lfloor \frac{x}{d} \right\rfloor, \left\lfloor \frac{y}{d} \right\rfloor, \left\lfloor \frac{z}{d} \right\rfloor \right),
```
where ``x, y, z`` are the space coordinates and ``d`` is the search radius.

To find points within the search radius around a position, only points in the neighboring
cells are considered.

See also (Chalela et al., 2021), (Ihmsen et al. 2011, Section 4.4).

As opposed to (Ihmsen et al. 2011), we do not sort the points in any way,
since not sorting makes our implementation a lot faster (although less parallelizable).

# Arguments
- `NDIMS`: Number of dimensions.

# Keywords
- `search_radius = 0.0`:    The fixed search radius. The default of `0.0` is useful together
                            with [`copy_neighborhood_search`](@ref).
                            Note that the type of `search_radius` determines the type used
                            for the distance computations.
- `n_points = 0`:           Maximum total number of points in the neighbor coordinates array.
                            The default of `0` is useful together with
                            [`copy_neighborhood_search`](@ref).
- `periodic_box = nothing`: In order to use a (rectangular) periodic domain, pass a
                            [`PeriodicBox`](@ref).
- `cell_list`:              The cell list that maps a cell index to a list of points inside
                            the cell. By default, a [`DictionaryCellList`](@ref) is used.
- `update_strategy = nothing`: Strategy to parallelize `update!`. Available options are:
    - `nothing`: Automatically choose the best available option.
    - [`ParallelUpdate()`](@ref): This is not available for all cell list implementations.
    - [`SemiParallelUpdate()`](@ref): This is available for all cell list implementations
        and is the default when available.
    - [`SerialIncrementalUpdate()`](@ref)
    - [`SerialUpdate()`](@ref)

## References
- M. Chalela, E. Sillero, L. Pereyra, M.A. Garcia, J.B. Cabral, M. Lares, M. Merchán.
  "GriSPy: A Python package for fixed-radius nearest neighbors search".
  In: Astronomy and Computing 34 (2021).
  [doi: 10.1016/j.ascom.2020.100443](https://doi.org/10.1016/j.ascom.2020.100443)
- Markus Ihmsen, Nadir Akinci, Markus Becker, Matthias Teschner.
  "A Parallel SPH Implementation on Multi-Core CPUs".
  In: Computer Graphics Forum 30.1 (2011), pages 99–112.
  [doi: 10.1111/J.1467-8659.2010.01832.X](https://doi.org/10.1111/J.1467-8659.2010.01832.X)

!!! note "Note"
    The type of `search_radius` determines the type used for the internals of the
    neighborhood search.
    When working with single precision, the `search_radius` must be `Float32` in order
    to avoid the use of double precision values (for example when working with GPUs).
    When using a `periodic_box`, its type must match the type of the `search_radius`.
"""
struct GridNeighborhoodSearch{NDIMS, US, CL, ELTYPE, PB, UB} <: AbstractNeighborhoodSearch
    cell_list       :: CL
    search_radius   :: ELTYPE
    periodic_box    :: PB
    n_cells         :: NTuple{NDIMS, Int}    # Required to calculate periodic cell index
    cell_size       :: NTuple{NDIMS, ELTYPE} # Required to calculate cell index
    update_buffer   :: UB                    # Multithreaded buffer for `update!`
    update_strategy :: US
end

function GridNeighborhoodSearch{NDIMS}(; search_radius = 0.0, n_points = 0,
                                       periodic_box = nothing,
                                       cell_list = DictionaryCellList{NDIMS}(),
                                       update_strategy = nothing) where {NDIMS}
    if ndims(cell_list) != NDIMS
        throw(ArgumentError("a $(NDIMS)D cell list is required for " *
                            "a GridNeighborhoodSearch{$(NDIMS)}"))
    end

    if isnothing(update_strategy)
        # Automatically choose best available update option for this cell list
        update_strategy = first(supported_update_strategies(cell_list))()
    elseif !(typeof(update_strategy) in supported_update_strategies(cell_list))
        throw(ArgumentError("$update_strategy is not a valid update strategy for " *
                            "this cell list. Available options are " *
                            "$(supported_update_strategies(cell_list))"))
    end

    if search_radius isa Integer
        throw(ArgumentError("`search_radius` cannot be an integer type, since computed " *
                            "distances will be converted to this type"))
    end

    update_buffer = create_update_buffer(update_strategy, cell_list, n_points)

    if search_radius < eps() || isnothing(periodic_box)
        # No periodicity
        n_cells = ntuple(_ -> -1, Val(NDIMS))
        cell_size = ntuple(_ -> search_radius, Val(NDIMS))
    else
        if typeof(search_radius) != eltype(periodic_box)
            throw(ArgumentError("the `search_radius` and the `PeriodicBox` must have " *
                                "the same element type"))
        end

        # Round up search radius so that the grid fits exactly into the domain without
        # splitting any cells. This might impact performance slightly, since larger
        # cells mean that more potential neighbors are considered than necessary.
        # Allow small tolerance to avoid inefficient larger cells due to machine
        # rounding errors.
        n_cells = Tuple(floor.(Int, (periodic_box.size .+ 10eps()) / search_radius))
        cell_size = Tuple(periodic_box.size ./ n_cells)

        if any(i -> i < 3, n_cells)
            throw(ArgumentError("the `GridNeighborhoodSearch` needs at least 3 cells " *
                                "in each dimension when used with periodicity. " *
                                "For very small problems, use the " *
                                "`TrivialNeighborhoodSearch` instead."))
        end
    end

    return GridNeighborhoodSearch(cell_list, search_radius, periodic_box, n_cells,
                                  cell_size, update_buffer, update_strategy)
end

@inline Base.ndims(::GridNeighborhoodSearch{NDIMS}) where {NDIMS} = NDIMS

@inline requires_update(::GridNeighborhoodSearch) = (false, true)

"""
    ParallelUpdate()

Fully parallel initialization and update by using atomic operations to avoid race conditions
when adding points into the same cell.
This is not available for all cell list implementations.

See [`GridNeighborhoodSearch`](@ref) for usage information.
"""
struct ParallelUpdate end

"""
    ParallelIncrementalUpdate()

Like [`ParallelUpdate`](@ref), but only updates the cells that have changed.
This is generally slower than a full reinitialization with [`ParallelUpdate`](@ref),
but is included for benchmarking purposes.
This is not available for all cell list implementations, but is the default when available.

See [`GridNeighborhoodSearch`](@ref) for usage information.
"""
struct ParallelIncrementalUpdate end

"""
    SemiParallelUpdate()

Loop over all cells in parallel to mark cells with points that now belong to a different
cell. Then, move points of affected cells serially to avoid race conditions.
This is available for all cell list implementations and is the default when
[`ParallelUpdate`](@ref) is not available.

See [`GridNeighborhoodSearch`](@ref) for usage information.
"""
struct SemiParallelUpdate end

"""
    SerialIncrementalUpdate()

Deactivate parallelization in the neighborhood search update.
Parallel neighborhood search update can be one of the largest sources of error variations
between simulations with different thread numbers due to neighbor ordering changes.
This strategy incrementally updates the cell lists in every update.

See [`GridNeighborhoodSearch`](@ref) for usage information.
"""
struct SerialIncrementalUpdate end

"""
    SerialUpdate()

Deactivate parallelization in the neighborhood search update.
Parallel neighborhood search update can be one of the largest sources of error variations
between simulations with different thread numbers due to neighbor ordering changes.
This strategy reinitializes the cell lists in every update.

See [`GridNeighborhoodSearch`](@ref) for usage information.
"""
struct SerialUpdate end

# No update buffer needed for non-incremental update/initialize
@inline function create_update_buffer(::Union{SerialUpdate, ParallelUpdate}, _, _)
    return nothing
end

@inline function create_update_buffer(::ParallelIncrementalUpdate, cell_list, _)
    # Create empty `lengths` vector to read from while writing to `cell_list.cells.lengths`
    n_cells = length(each_cell_index(cell_list))
    return Vector{Int32}(undef, n_cells)
end

@inline function create_update_buffer(::SemiParallelUpdate, cell_list, n_points)
    # Create update buffer and initialize it with empty vectors
    update_buffer = DynamicVectorOfVectors{index_type(cell_list)}(max_outer_length = Threads.nthreads(),
                                                                  max_inner_length = n_points)
    push!(update_buffer, (index_type(cell_list)[] for _ in 1:Threads.nthreads())...)
end

@inline function create_update_buffer(::SerialIncrementalUpdate, cell_list, n_points)
    # Create update buffer and initialize it with empty vectors.
    # Only one thread is used here, so we only need one element in the buffer.
    update_buffer = DynamicVectorOfVectors{index_type(cell_list)}(max_outer_length = 1,
                                                                  max_inner_length = n_points)
    push!(update_buffer, index_type(cell_list)[])
end

function initialize!(neighborhood_search::GridNeighborhoodSearch,
                     x::AbstractMatrix, y::AbstractMatrix;
                     parallelization_backend = default_backend(x),
                     eachindex_y = axes(y, 2))
    initialize_grid!(neighborhood_search, y; parallelization_backend, eachindex_y)
end

function initialize_grid!(neighborhood_search::GridNeighborhoodSearch, y::AbstractMatrix;
                          parallelization_backend = default_backend(y),
                          eachindex_y = axes(y, 2))
    (; cell_list) = neighborhood_search

    empty!(cell_list)

    if neighborhood_search.search_radius < eps()
        # Cannot initialize with zero search radius.
        # This is used in TrixiParticles when a neighborhood search is not used.
        return neighborhood_search
    end

    @boundscheck checkbounds(y, ndims(neighborhood_search), eachindex_y)

    # Ignore the parallelization backend here. This cannot be parallelized.
    for point in eachindex_y
        # Get cell index of the point's cell
        point_coords = @inbounds extract_svector(y, Val(ndims(neighborhood_search)), point)
        cell = cell_coords(point_coords, neighborhood_search)

        # Add point to corresponding cell
        push_cell!(cell_list, cell, point)
    end

    return neighborhood_search
end

function initialize_grid!(neighborhood_search::GridNeighborhoodSearch{<:Any,
                                                                      ParallelUpdate},
                          y::AbstractMatrix; parallelization_backend = default_backend(y),
                          eachindex_y = axes(y, 2))
    (; cell_list) = neighborhood_search

    empty!(cell_list)

    if neighborhood_search.search_radius < eps()
        # Cannot initialize with zero search radius.
        # This is used in TrixiParticles when a neighborhood search is not used.
        return neighborhood_search
    end

    @boundscheck checkbounds(y, eachindex_y)

    @threaded parallelization_backend for point in eachindex_y
        # Get cell index of the point's cell
        point_coords = @inbounds extract_svector(y, Val(ndims(neighborhood_search)), point)
        cell = cell_coords(point_coords, neighborhood_search)

        # Add point to corresponding cell
        push_cell_atomic!(cell_list, cell, point)
    end

    return neighborhood_search
end

function update!(neighborhood_search::GridNeighborhoodSearch,
                 x::AbstractMatrix, y::AbstractMatrix;
                 points_moving = (true, true), parallelization_backend = default_backend(x),
                 eachindex_y = axes(y, 2))
    # The NHS stores only the points in `y`, so only rebuild it when `y` moves.
    points_moving[2] || return neighborhood_search

    update_grid!(neighborhood_search, y; eachindex_y, parallelization_backend)
end

# Update only with neighbor coordinates
function update_grid!(neighborhood_search::Union{GridNeighborhoodSearch{<:Any,
                                                                        SerialIncrementalUpdate},
                                                 GridNeighborhoodSearch{<:Any,
                                                                        SemiParallelUpdate}},
                      y::AbstractMatrix;
                      parallelization_backend = default_backend(y),
                      eachindex_y = axes(y, 2))
    (; cell_list, update_buffer) = neighborhood_search

    if eachindex_y != axes(y, 2)
        # Incremental update doesn't support inactive points
        error("this neighborhood search/update strategy does not support inactive points")
    end

    # Empty each thread's list
    @threaded parallelization_backend for i in eachindex(update_buffer)
        emptyat!(update_buffer, i)
    end

    # Find all cells containing points that now belong to another cell.
    # This loop is threaded for `update_strategy == SemiParallelUpdate()`.
    mark_changed_cells!(neighborhood_search, y, parallelization_backend)

    # Iterate over all marked cells and move the points into their new cells.
    # This is always a serial loop (hence "semi-parallel").
    for j in eachindex(update_buffer)
        for cell_index in update_buffer[j]
            points = cell_list[cell_index]

            # Find all points whose coordinates do not match this cell.
            #
            # WARNING!!!
            # The `DynamicVectorOfVectors` requires this loop to be **in descending order**.
            # `deleteat_cell!(..., i)` will change the order of points that come after `i`.
            for i in reverse(eachindex(points))
                point = points[i]
                point_coords = extract_svector(y, Val(ndims(neighborhood_search)), point)
                new_cell_coords = cell_coords(point_coords, neighborhood_search)

                if !is_correct_cell(cell_list, new_cell_coords, cell_index)
                    # Add point to new cell or create cell if it does not exist
                    push_cell!(cell_list, new_cell_coords, point)

                    # Remove moved point from this cell
                    deleteat_cell!(cell_list, cell_index, i)
                end
            end
        end
    end

    return neighborhood_search
end

@inline function mark_changed_cells!(neighborhood_search::GridNeighborhoodSearch{<:Any,
                                                                                 SemiParallelUpdate},
                                     y, parallelization_backend)
    (; cell_list, update_buffer) = neighborhood_search

    # `each_cell_index(cell_list)` might return a `KeySet`, which has to be `collect`ed
    # first to support indexing.
    eachcell = each_cell_index_threadable(cell_list)

    # Use chunks (usually one per thread) to index into the update buffer.
    # We cannot use `Iterators.partition` here, since the resulting iterator does not
    # support indexing and therefore cannot be used in a threaded loop.
    chunk_length = div(length(eachcell), length(update_buffer), RoundUp)

    @threaded parallelization_backend for chunk_id in 1:length(update_buffer)
        # Manual partitioning of `eachcell`
        start = (chunk_length * (chunk_id - 1)) + 1
        end_ = min(chunk_length * chunk_id, length(eachcell))

        for i in start:end_
            cell_index = eachcell[i]

            mark_changed_cell!(neighborhood_search, cell_index, y, chunk_id)
        end
    end
end

@inline function mark_changed_cells!(neighborhood_search::GridNeighborhoodSearch{<:Any,
                                                                                 SerialIncrementalUpdate},
                                     y, _)
    (; cell_list) = neighborhood_search

    # Ignore the parallelization backend here for `SerialIncrementalUpdate`.
    for cell_index in each_cell_index(cell_list)
        # `chunk_id` is always `1` for `SerialIncrementalUpdate`
        mark_changed_cell!(neighborhood_search, cell_index, y, 1)
    end
end

@inline function mark_changed_cell!(neighborhood_search, cell_index, y, chunk_id)
    (; cell_list, update_buffer) = neighborhood_search

    for point in cell_list[cell_index]
        point_coords = extract_svector(y, Val(ndims(neighborhood_search)), point)
        cell = cell_coords(point_coords, neighborhood_search)

        # `cell` is a tuple, `cell_index` is the linear index used internally by the
        # cell list to store cells inside `cell`.
        # These can be identical (see `DictionaryCellList`).
        if !is_correct_cell(cell_list, cell, cell_index)
            # Mark this cell and continue with the next one
            pushat!(update_buffer, chunk_id, cell_index)
            break
        end
    end
end

# Fully parallel incremental update with atomic push.
# TODO `cell_list.cells.lengths` and `cell_list.cells.backend` are hardcoded
# for `FullGridCellList`, which is currently the only implementation
function update_grid!(neighborhood_search::GridNeighborhoodSearch{<:Any,
                                                                  ParallelIncrementalUpdate},
                      y::AbstractMatrix; parallelization_backend = default_backend(y),
                      eachindex_y = axes(y, 2))
    (; cell_list, update_buffer) = neighborhood_search

    if eachindex_y != axes(y, 2)
        # Incremental update doesn't support inactive points
        error("this neighborhood search/update strategy does not support inactive points")
    end

    # Note that we need two separate loops for adding and removing points.
    # `push_cell_atomic!` only guarantees thread-safety when different threads push
    # simultaneously, but it does not work when `deleteat_cell!` is called at the same time.

    # While pushing to the cell list, iterating over the cell lists is not safe.
    # We can work around this by using the old lengths.
    # TODO this is hardcoded for the `FullGridCellList`
    @threaded parallelization_backend for i in eachindex(update_buffer,
                                                    cell_list.cells.lengths)
        update_buffer[i] = cell_list.cells.lengths[i]
    end

    # Add points to new cells
    @threaded parallelization_backend for cell_index in
                                          each_cell_index_threadable(cell_list)
        for i in 1:update_buffer[cell_index]
            point = cell_list.cells.backend[i, cell_index]
            point_coords = extract_svector(y, Val(ndims(neighborhood_search)), point)
            new_cell_coords = cell_coords(point_coords, neighborhood_search)

            if !is_correct_cell(cell_list, new_cell_coords, cell_index)
                # Add point to new cell or create cell if it does not exist
                push_cell_atomic!(cell_list, new_cell_coords, point)
            end
        end
    end

    # Remove points from old cells
    @threaded parallelization_backend for cell_index in
                                          each_cell_index_threadable(cell_list)
        points = cell_list[cell_index]

        # WARNING!!!
        # The `DynamicVectorOfVectors` requires this loop to be **in descending order**.
        # `deleteat_cell!(..., i)` will change the order of points that come after `i`.
        for i in reverse(eachindex(points))
            point = points[i]
            point_coords = extract_svector(y, Val(ndims(neighborhood_search)), point)
            new_cell_coords = cell_coords(point_coords, neighborhood_search)

            if !is_correct_cell(cell_list, new_cell_coords, cell_index)
                # Remove moved point from this cell
                deleteat_cell!(cell_list, cell_index, i)
            end
        end
    end

    return neighborhood_search
end

# Non-incremental update strategies just forward to `initialize_grid!`
function update_grid!(neighborhood_search::Union{GridNeighborhoodSearch{<:Any,
                                                                        ParallelUpdate},
                                                 GridNeighborhoodSearch{<:Any,
                                                                        SerialUpdate}},
                      y::AbstractMatrix; parallelization_backend = default_backend(y),
                      eachindex_y = axes(y, 2))
    initialize_grid!(neighborhood_search, y; parallelization_backend, eachindex_y)
end

function check_collision(neighbor_cell_, neighbor_coords, cell_list, nhs)
    # This is only relevant for the `SpatialHashingCellList`
    return false
end

# Check if `neighbor_coords` belong to `neighbor_cell`, which might not be the case
# with the `SpatialHashingCellList` if this cell has a collision.
function check_collision(neighbor_cell_::CartesianIndex, neighbor_coords,
                         cell_list::SpatialHashingCellList, nhs)
    neighbor_cell = periodic_cell_index(Tuple(neighbor_cell_), nhs)

    return neighbor_cell != cell_coords(neighbor_coords, nhs)
end

function check_cell_collision(neighbor_cell_::CartesianIndex,
                              cell_list, nhs)
    # This is only relevant for the `SpatialHashingCellList`
    return false
end

# Check if there is a collision in this cell, meaning there is at least one point
# in this list that doesn't actually belong in this cell.
function check_cell_collision(neighbor_cell_::CartesianIndex,
                              cell_list::SpatialHashingCellList, nhs)
    (; list_size, collisions, coords) = cell_list
    neighbor_cell = periodic_cell_index(Tuple(neighbor_cell_), nhs)
    hash = spatial_hash(neighbor_cell, list_size)

    # `collisions[hash] == true` means points from multiple cells are in this list.
    # `collisions[hash] == false` means points from only one cells are in this list.
    # We could still have a collision though, if this one cell is not `neighbor_cell`,
    # which is possible when `neighbor_cell` is empty.
    return collisions[hash] ||
           coords[hash] != PointNeighbors.coordinates_flattened(neighbor_cell)
end

# Specialized version of the function in `neighborhood_search.jl`, which is faster
# than looping over `eachneighbor`.
# Note that calling this function with `@inbounds` is not safe.
# See the comments in `foreach_neighbor_unsafe`.
@propagate_inbounds function mapreduce_neighbor_inner(f, op, neighbor_coords,
                                                      neighborhood_search::GridNeighborhoodSearch,
                                                      point, point_coords,
                                                      search_radius, init)
    (; cell_list, periodic_box) = neighborhood_search
    cell = cell_coords(point_coords, neighborhood_search)
    reduced = init

    for neighbor_cell_ in neighboring_cells(cell, neighborhood_search)
        neighbor_cell = Tuple(neighbor_cell_)

        # Making the following `@inbounds` is not safe because we don't know if
        # `neighbor_cell` is in bounds of the grid.
        neighbors = points_in_cell(neighbor_cell, neighborhood_search)

        # Boolean to indicate if this cell has a collision (only with `SpatialHashingCellList`)
        cell_collision = check_cell_collision(neighbor_cell_,
                                              cell_list, neighborhood_search)

        for neighbor_ in eachindex(neighbors)
            neighbor = @inbounds neighbors[neighbor_]

            # Making the following `@inbounds` is not safe because we don't know
            # if `neighbor` (extracted from the cell list) is in bounds.
            neighbor_point_coords = extract_svector(neighbor_coords,
                                                    Val(ndims(neighborhood_search)),
                                                    neighbor)

            pos_diff = convert.(eltype(neighborhood_search),
                                point_coords - neighbor_point_coords)
            distance2 = dot(pos_diff, pos_diff)

            (pos_diff,
             distance2) = compute_periodic_distance(pos_diff, distance2,
                                                    search_radius, periodic_box)

            if distance2 <= search_radius^2
                # If this cell has a collision, check if this point belongs to this cell
                # (only with `SpatialHashingCellList`).
                if cell_collision &&
                   check_collision(neighbor_cell_, neighbor_point_coords, cell_list,
                                   neighborhood_search)
                    continue
                end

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

# for cell in cells
#     for point in cell
#         for neighbor_cell in neighbor_cells

#             for neighbor in neighbor_cell
@inline function foreach_point_neighbor_localmem(f, system_coords, neighbor_coords,
                                             neighborhood_search; search_radius = search_radius(neighborhood_search))
    backend = KernelAbstractions.get_backend(system_coords)
    max_particles_per_cell = 64
    nhs_size = size(neighborhood_search.cell_list.linear_indices)
    # cells = CartesianIndices(ntuple(i -> 2:(nhs_size[i] - 1), ndims(neighborhood_search)))
    linear_indices = neighborhood_search.cell_list.linear_indices
    cartesian_indices = CartesianIndices(size(linear_indices))
    lengths = Array(neighborhood_search.cell_list.cells.lengths)
    # max_particles_per_cell = maximum(lengths)
    nonempty_cells = Adapt.adapt(backend, filter(index -> lengths[linear_indices[index]] > 0, cartesian_indices))
    ndrange = max_particles_per_cell * length(nonempty_cells)
    kernel = foreach_neighbor_localmem(backend, (max_particles_per_cell,))
    kernel(f, system_coords, neighbor_coords, neighborhood_search, nonempty_cells, Val(max_particles_per_cell), search_radius; ndrange)

    KernelAbstractions.synchronize(backend)

    return nothing
end

@inline function copy_to_localmem!(local_points, local_neighbor_coords,
                                   neighbor_cell, neighbor_system_coords,
                                   neighborhood_search, particleidx)
    points_view = points_in_cell(neighbor_cell, neighborhood_search)
    n_particles_in_neighbor_cell = length(points_view)

    # First use all threads to load the neighbors into local memory in parallel
    if particleidx <= n_particles_in_neighbor_cell
        @inbounds p = local_points[particleidx] = points_view[particleidx]
        for d in 1:ndims(neighborhood_search)
            @inbounds local_neighbor_coords[d, particleidx] = neighbor_system_coords[d, p]
        end
    end
    return n_particles_in_neighbor_cell
end

# @parallel(block) for cell in cells
#     for neighbor_cell in neighboring_cells
#         @parallel(thread) for neighbor in neighbor_cell
#             copy_coordinates_to_localmem(neighbor)
#
#         # Make sure all threads finished the copying
#         @synchronize
#
#         @parallel(thread) for particle in cell
#             for neighbor in neighbor_cell
#                 # This uses the neighbor coordinates from the local memory
#                 compute(point, neighbor)
#
#         # Make sure all threads finished computing before we continue with copying
#         @synchronize
@kernel cpu=false function foreach_neighbor_localmem(f::F, system_coords, neighbor_system_coords,
                               neighborhood_search, cells, ::Val{MAX}, search_radius) where {F, MAX}
    cell_ = @index(Group)
    cell = @inbounds Tuple(cells[cell_])
    particleidx = @index(Local)
    @assert 1 <= particleidx <= MAX

    # Coordinate buffer in local memory
    local_points = @localmem Int32 MAX
    local_neighbor_coords = @localmem eltype(system_coords) (ndims(neighborhood_search), MAX)

    points = points_in_cell(cell, neighborhood_search)
    n_particles_in_current_cell = length(points)

    # Extract point coordinates if a point lies on this thread
    if particleidx <= n_particles_in_current_cell
        point = @inbounds points[particleidx]
        point_coords = @inbounds extract_svector(system_coords, Val(ndims(neighborhood_search)),
                                                 point)
    else
        point = zero(Int32)
        point_coords = zero(SVector{ndims(neighborhood_search), eltype(system_coords)})
    end

    for neighbor_cell_ in neighboring_cells(cell, neighborhood_search)
        neighbor_cell = Tuple(neighbor_cell_)

        n_particles_in_neighbor_cell = copy_to_localmem!(local_points, local_neighbor_coords,
                                                         neighbor_cell, neighbor_system_coords,
                                                         neighborhood_search, particleidx)

        # Make sure all threads finished the copying
        @synchronize

        # Now each thread works on one point again
        if particleidx <= n_particles_in_current_cell
            for local_neighbor in 1:n_particles_in_neighbor_cell
                @inbounds neighbor = local_points[local_neighbor]
                @inbounds neighbor_coords = extract_svector(local_neighbor_coords,
                                                            Val(ndims(neighborhood_search)),
                                                            local_neighbor)

                pos_diff = point_coords - neighbor_coords
                distance2 = dot(pos_diff, pos_diff)

                # TODO periodic

                if distance2 <= search_radius^2
                    distance = sqrt(distance2) # TODO: eventuell fastmath

                    # Inline to avoid loss of performance
                    # compared to not using `foreach_point_neighbor`.
                    @inline f(point, neighbor, pos_diff, distance)
                end
            end
        end

        # Make sure all threads finished computing before we continue with copying
        @synchronize()
    end
end

# @parallel(block) for cell in cells
#     @parallel(thread) for neighbor in first_neighbor_cell
#         copy_coordinates_to_localmem!(local_coords, neighbor)
#
#     for neighbor_cell in neighboring_cells
#         @parallel(thread) for neighbor in neighbor_cell + 1
#             copy_coordinates_to_localmem!(next_local_coords, neighbor)
#
#         # No synchronize needed. The following loop works on `local_coords`.
#
#         @parallel(thread) for particle in cell
#             for neighbor in neighbor_cell
#                 # This uses the neighbor coordinates from the local memory
#                 compute(point, neighbor)
#
#         # Make sure all threads finished computing before we switch variables
#         @synchronize
#         local_coords, next_local_coords = next_local_coords, local_coords
@kernel cpu=false function foreach_neighbor_double_buffer(f::F, system_coords, neighbor_system_coords,
                               neighborhood_search, cells, ::Val{MAX}, search_radius) where {F, MAX}
    cell_ = @index(Group)
    cell = @inbounds Tuple(cells[cell_])
    particleidx = @index(Local)
    @assert 1 <= particleidx <= MAX

    # Coordinate buffer in local memory
    local_points = @localmem Int32 MAX
    local_neighbor_coords = @localmem eltype(system_coords) (ndims(neighborhood_search), MAX)

    # Next coordinate buffer in local memory
    next_local_points = @localmem Int32 MAX
    next_local_neighbor_coords = @localmem eltype(system_coords) (ndims(neighborhood_search), MAX)

    points = points_in_cell(cell, neighborhood_search)
    n_particles_in_current_cell = length(points)

    # Extract point coordinates if a point lies on this thread
    if particleidx <= n_particles_in_current_cell
        point = @inbounds points[particleidx]
        point_coords = @inbounds extract_svector(system_coords, Val(ndims(neighborhood_search)),
                                                 point)
    else
        point = zero(Int32)
        point_coords = zero(SVector{ndims(neighborhood_search), eltype(system_coords)})
    end

    neighborhood = neighboring_cells(cell, neighborhood_search)
    # (neighbor_cell, state) = iterate(neighborhood)
    neighbor_cell = Tuple(first(neighborhood))

    n_particles_in_neighbor_cell = copy_to_localmem!(local_points, local_neighbor_coords,
                                                     neighbor_cell, neighbor_system_coords,
                                                     neighborhood_search, particleidx)

    @synchronize()

    for neighbor_ in 1:length(neighborhood)
        neighbor_cell = @inbounds Tuple(neighborhood[neighbor_])

    # while true
    #     next = iterate(neighborhood, state)
    #     if next !== nothing

        if neighbor_ < length(neighborhood)
            next_neighbor_cell = @inbounds Tuple(neighborhood[neighbor_ + 1])
            # (next_neighbor_cell, state) = next
            next_n_particles_in_neighbor_cell = copy_to_localmem!(next_local_points, next_local_neighbor_coords,
                                                             next_neighbor_cell, neighbor_system_coords,
                                                             neighborhood_search, particleidx)
        end

        # Now each thread works on one point again
        if particleidx <= n_particles_in_current_cell
            for local_neighbor in 1:n_particles_in_neighbor_cell
                @inbounds neighbor = local_points[local_neighbor]
                @inbounds neighbor_coords = extract_svector(local_neighbor_coords,
                                                            Val(ndims(neighborhood_search)),
                                                            local_neighbor)

                pos_diff = point_coords - neighbor_coords
                distance2 = dot(pos_diff, pos_diff)

                # TODO periodic

                if distance2 <= search_radius^2
                    distance = sqrt(distance2) # TODO: eventuell fastmath

                    # Inline to avoid loss of performance
                    # compared to not using `foreach_point_neighbor`.
                    @inline f(point, neighbor, pos_diff, distance)
                end
            end
        end

        # next === nothing && break
        neighbor_ >= length(neighborhood) && break
        @synchronize()

        # swap variables
        n_particles_in_neighbor_cell = next_n_particles_in_neighbor_cell
        local_points, next_local_points = next_local_points, local_points
        local_neighbor_coords, next_local_neighbor_coords = next_local_neighbor_coords, local_neighbor_coords
    end
end

@inline function foreach_point_neighbor_cell_blocks(f, system_coords, neighbor_coords,
                                             neighborhood_search)
    backend = KernelAbstractions.get_backend(system_coords)
    max_particles_per_cell = 64
    nhs_size = size(neighborhood_search.cell_list.linear_indices)
    cells = CartesianIndices(ntuple(i -> 2:(nhs_size[i] - 1), ndims(neighborhood_search)))
    ndrange = max_particles_per_cell * length(cells)
    kernel = foreach_neighbor_cell_blocks(backend, (max_particles_per_cell,))
    kernel(f, system_coords, neighbor_coords, neighborhood_search, Val(max_particles_per_cell); ndrange)

    KernelAbstractions.synchronize(backend)

    return nothing
end

@kernel cpu=false function foreach_neighbor_cell_blocks(f::F, system_coords, neighbor_coords,
                               neighborhood_search, ::Val{MAX}) where {F, MAX}
    cell_ = @index(Group)
    nhs_size = size(neighborhood_search.cell_list.linear_indices)
    @inbounds cells = CartesianIndices(ntuple(i -> 2:(nhs_size[i] - 1), ndims(neighborhood_search)))
    cell = @inbounds Tuple(cells[cell_])
    particleidx = @index(Local)
    @assert 1 <= particleidx <= MAX

    pv = points_in_cell(cell, neighborhood_search)
    n_particles_in_current_cell = length(pv)
    if particleidx <= n_particles_in_current_cell
        point = @inbounds pv[particleidx]
        point_coords = @inbounds extract_svector(system_coords, Val(ndims(neighborhood_search)),
                                                 point)
        # KernelAbstractions.@print("Point $point with coords ($(point_coords[1]), $(point_coords[2]))\n")

        for neighbor_cell_ in neighboring_cells(cell, neighborhood_search)
            neighbor_cell = Tuple(neighbor_cell_)
            points_view = points_in_cell(neighbor_cell, neighborhood_search)

            for neighbor in points_view
                @inbounds neighbor_coords = extract_svector(neighbor_system_coords,
                                                Val(ndims(neighborhood_search)), neighbor)

                pos_diff = point_coords - neighbor_coords
                distance2 = dot(pos_diff, pos_diff)

                # TODO periodic

                if distance2 <= search_radius^2
                    # KernelAbstractions.@print("Point $point, neighbor $neighbor with distance2 $distance2\n")
                    distance = sqrt(distance2) # TODO: eventuell fastmath

                    # Inline to avoid loss of performance
                    # compared to not using `foreach_point_neighbor`.
                    @inline f(point, neighbor, pos_diff, distance)
                end
            end
        end
    end
end

# Another version of the above that allows for groups smaller than cells
# # for cell in cells
# #     for point in cell
# #         for neighbor_cell in neighbor_cells

# #             for neighbor in neighbor_cell
# function foreach_point_neighbor(f::T, system_coords, neighbor_coords, neighborhood_search::GridNeighborhoodSearch;
#                                 parallelization_backend::ParallelizationBackend = default_backend(system_coords),
#                                 points = axes(system_coords, 2)) where {T}
#     # The type annotation above is to make Julia specialize on the type of the function.
#     # Otherwise, unspecialized code will cause a lot of allocations
#     # and heavily impact performance.
#     # See https://docs.julialang.org/en/v1/manual/performance-tips/#Be-aware-of-when-Julia-avoids-specializing

#     if system_coords !== neighbor_coords
#         foreach_point_neighbor_fallback(f, system_coords, neighbor_coords,
#                                         neighborhood_search;
#                                         parallelization_backend,
#                                         points)
#         return nothing
#     end

#     # Explicit bounds check before the GPU kernel
#     @boundscheck checkbounds(system_coords, ndims(neighborhood_search), points)

#     linear_indices = neighborhood_search.cell_list.linear_indices
#     cartesian_indices = CartesianIndices(size(linear_indices))
#     lengths = Array(neighborhood_search.cell_list.cells.lengths)
#     # max_particles_per_cell = maximum(lengths)
#     nonempty_cells = Adapt.adapt(parallelization_backend,
#                                  filter(index -> lengths[linear_indices[index]] > 0,
#                                         cartesian_indices))

#     # Launch: one workgroup per non-empty cell
#     workgroupsize = 16
#     n_groups = length(nonempty_cells)
#     ndrange  = n_groups * workgroupsize

#     kernel = foreach_neighbor_gpu(parallelization_backend, workgroupsize)
#     kernel(f, system_coords, neighbor_coords, neighborhood_search, points, nonempty_cells, Val(workgroupsize); ndrange)

#     KernelAbstractions.synchronize(parallelization_backend)

#     return nothing
# end

# function foreach_point_neighbor_fallback(f::T, system_coords, neighbor_coords, neighborhood_search;
#                                 parallelization_backend::ParallelizationBackend = default_backend(system_coords),
#                                 points = axes(system_coords, 2)) where {T}
#     # The type annotation above is to make Julia specialize on the type of the function.
#     # Otherwise, unspecialized code will cause a lot of allocations
#     # and heavily impact performance.
#     # See https://docs.julialang.org/en/v1/manual/performance-tips/#Be-aware-of-when-Julia-avoids-specializing

#     # Explicit bounds check before the hot loop (or GPU kernel)
#     @boundscheck checkbounds(system_coords, ndims(neighborhood_search), points)

#     @threaded parallelization_backend for point in points
#         # Now we can safely assume that `point` is inbounds
#         @inbounds foreach_neighbor(f, system_coords, neighbor_coords,
#                                    neighborhood_search, point)
#     end

#     return nothing
# end

# @kernel function foreach_neighbor_gpu(f, system_coords, neighbor_system_coords,
#                                       neighborhood_search::GridNeighborhoodSearch, points,
#                                       cells, ::Val{workgroupsize}) where {workgroupsize}
#     gid = @index(Group)
#     lid = @index(Local)

#     ELTYPE = eltype(neighborhood_search)

#     # Shared (local) memory to stage one tile of neighbor attributes
#     # 2D shown here. For 3D, add z buffer likewise.
#     sh_x = @localmem eltype(neighbor_system_coords) (workgroupsize,)
#     sh_y = @localmem eltype(neighbor_system_coords) (workgroupsize,)
#     # neighbor particle indices (use Int32 if your indices are 32-bit)
#     sh_id = @localmem Int32 (workgroupsize,)

#     # Each group processes exactly one cell
#     @assert gid <= length(cells)
#     this_cell = @inbounds Tuple(cells[gid])

#     points_in_cell_ = @inbounds points_in_cell(this_cell, neighborhood_search)
#     @assert length(points_in_cell_) != 0

#     neighboring_cells_ = neighboring_cells(this_cell, neighborhood_search)
#     search_radius2 = search_radius(neighborhood_search)^2

#     # Tile particles in cell by workgroup size
#     n_tiles = ceil(Int, length(points_in_cell_) / workgroupsize)

#     for tile_i in 1:n_tiles
#         cell_i = (tile_i - 1) * workgroupsize + lid

#         if cell_i <= length(points_in_cell_)
#             # Load one point from this cell
#             point = @inbounds points_in_cell_[cell_i]
#             point_coords = @inbounds extract_svector(system_coords,
#                                                         Val(ndims(neighborhood_search)),
#                                                         point)
#         else
#             point = zero(Int32)
#             point_coords = zero(SVector{ndims(neighborhood_search), eltype(system_coords)})
#         end

#         # Loop over neighboring cells
#         for neighbor_cell_ in neighboring_cells_
#             neighbor_cell = Tuple(neighbor_cell_)

#             # We can use `@inbounds` here, assuming that the initialize/update steps verified
#             # that all cells have valid neighbors.
#             neighbors = @inbounds points_in_cell(neighbor_cell, neighborhood_search)
#             n_neighbors = length(neighbors)

#             # Tile neighbors by WG and stage to local memory
#             j = 1
#             # This loop should only have one iteration if workgroupsize is larger than cell size
#             while j <= n_neighbors
#                 # Cooperative load: each thread brings one neighbor into shared memory
#                 lane_idx = j + (lid - 1)
#                 if lane_idx <= n_neighbors
#                     nb = @inbounds neighbors[lane_idx]
#                     @inbounds sh_id[lid] = Int32(nb)
#                     nb_coords = @inbounds extract_svector(neighbor_system_coords,
#                                                         Val(ndims(neighborhood_search)), nb)
#                     @inbounds sh_x[lid] = nb_coords[1]
#                     @inbounds sh_y[lid] = nb_coords[2]
#                 end

#                 @synchronize

#                 if cell_i <= length(points_in_cell_)
#                     # Reuse the staged tile for all threads' i
#                     # Determine how many valid neighbors were staged in this tile
#                     tile_count = min(workgroupsize, n_neighbors - j + 1)

#                     @inbounds for t in 1:tile_count
#                         neighbor = @inbounds sh_id[t]
#                         # Compute pairwise interaction
#                         pos_diff1 = @inbounds convert(ELTYPE, point_coords[1] - sh_x[t])
#                         pos_diff2 = @inbounds convert(ELTYPE, point_coords[2] - sh_y[t])
#                         distance2 = pos_diff1 * pos_diff1 + pos_diff2 * pos_diff2
#                         if distance2 <= search_radius2
#                             distance = sqrt(distance2)

#                             # Call the user-supplied functor
#                             @inline f(point, neighbor, SVector(pos_diff1, pos_diff2), distance)
#                         end
#                     end
#                 end

#                 @synchronize
#                 j += workgroupsize
#             end
#         end
#     end
# end

@inline function neighboring_cells(cell, neighborhood_search)
    NDIMS = ndims(neighborhood_search)

    # For `cell = (x, y, z)`, this returns Cartesian indices
    # {x-1, x, x+1} × {y-1, y, y+1} × {z-1, z, z+1}.
    return CartesianIndices(ntuple(i -> (cell[i] - 1):(cell[i] + 1), NDIMS))
end

@inline function eachneighbor(coords, neighborhood_search::GridNeighborhoodSearch)
    cell = cell_coords(coords, neighborhood_search)

    # Merge all lists of points in the neighboring cells into one iterator
    Iterators.flatten(points_in_cell(Tuple(cell), neighborhood_search)
                      for cell in neighboring_cells(cell, neighborhood_search))
end

@propagate_inbounds function points_in_cell(cell_index, neighborhood_search)
    (; cell_list) = neighborhood_search

    return cell_list[periodic_cell_index(cell_index, neighborhood_search)]
end

@inline function periodic_cell_index(cell_index, neighborhood_search)
    (; n_cells, periodic_box) = neighborhood_search

    periodic_cell_index(cell_index, periodic_box, n_cells)
end

@inline periodic_cell_index(cell_index, ::Nothing, n_cells) = cell_index

@inline function periodic_cell_index(cell_index, ::PeriodicBox, n_cells)
    # With the `FullGridCellList`, nonperiodic cell coords are in the range 2:n_cells+1,
    # so we need an offset of 2 to preserve this, so that the min corner will still
    # be the (2, 2, 2)-cell.
    # With this, we still have one padding layer in each direction around the periodic box,
    # just like without using a periodic box.
    # This padding is not needed for finding neighbor cells, but to make the bounds check
    # work the same way as without a periodic box (cells in bounds are 2:end-1).
    #
    # With the `DictionaryCellList`, the grid is conceptually infinite,
    # so we can use any offset for the modulo operation.
    # The offset only determines to which part of R^n the periodic box is mapped.
    return mod.(cell_index .- 2, n_cells) .+ 2
end

@inline function cell_coords(coords, neighborhood_search)
    # Compute cell coordinates ignoring periodicity at first
    nonperiodic_cell_coords_ = nonperiodic_cell_coords(coords, neighborhood_search)

    # Now return (without periodicity) or convert to periodic cell index (with periodicity)
    return periodic_cell_index(nonperiodic_cell_coords_, neighborhood_search)
end

@inline function nonperiodic_cell_coords(coords, neighborhood_search)
    (; cell_list, cell_size) = neighborhood_search

    return nonperiodic_cell_coords(coords, cell_list, cell_size)
end

@inline function nonperiodic_cell_coords(coords, cell_list, cell_size)
    return Tuple(floor_to_int.(coords ./ cell_size))
end

function copy_neighborhood_search(nhs::GridNeighborhoodSearch, search_radius,
                                  n_points_system, n_points_neighbor;
                                  eachpoint = 1:n_points_neighbor)
    (; periodic_box) = nhs

    cell_list = copy_cell_list(nhs.cell_list, search_radius, periodic_box)

    return GridNeighborhoodSearch{ndims(nhs)}(; search_radius, n_points = n_points_neighbor,
                                              periodic_box, cell_list,
                                              update_strategy = nhs.update_strategy)
end
