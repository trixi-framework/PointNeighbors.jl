# Dense neighbor lists for the SIMD-vectorized neighbor loop with sorted points on CPUs.
# This is used when `foreach_point` is called with `simd = Val(true)` and the
# `simd_loop` of the neighborhood search is a `DenseSIMDLoop` or an `AutoSIMDLoop`
# (see `select_simd_loop`).
#
# To understand the SIMD implementations, start with the `NaiveSIMDLoop`, which is the
# simplest SIMD-vectorized neighbor loop, then read the `BlockListSIMDLoop`
# before reading this file.
#
# The main ideas are:
# - The neighbor loop is vectorized as described in the `BlockListSIMDLoop` version
#   and a prefilter checks distances before the neighbor loop.
# - As opposed to the block-list version, the filter writes a list of the neighbor points
#   for every outer point and then (almost) all neighbors in the neighbor loop are real
#   neighbors.
# - The neighbor loop consequently computes about 2x fewer neighbors than the block-list
#   version, but the neighbor quantities have to be gathered. The block-list version
#   used `SIMDRange`s to load the neighbor quantities with `vload`, whereas the dense lists
#   use `SIMDInt`s to gather the neighbor quantities with `vgather`.
# - The lists are local to each task and recomputed for every block of points of the outer
#   loop, so they stay in the L1 cache and don't use massive amounts of memory
#   like the `PrecomputedNeighborhoodSearch`.

@inline function select_simd_loop(simd_loop::DenseSIMDLoop, ::GridNHSPair{<:SortedGridNHS},
                                  ::AbstractThreadingBackend)
    return simd_loop
end

# Use the dense lists for sorted points on CPUs by default and keep the block size
# of the `AutoSIMDLoop`.
@inline function select_simd_loop(simd_loop::AutoSIMDLoop, ::GridNHSPair{<:SortedGridNHS},
                                  ::AbstractThreadingBackend)
    return DenseSIMDLoop{block_size(simd_loop)}()
end

# The block size of the filter (see `find_neighbor_lists_cells!`).
# The filter writes 32-bit indices, and 16 of these fill one AVX-512 register.
# This doesn't depend on the `BLOCK_SIZE` of the neighbor loop, since the lists contain
# single points and not blocks of points.
const FILTER_BLOCK_SIZE = 16

# Scratch arrays of one task for the dense neighbor lists of one block of system points.
# They are stored in the `BlockListBuffers`.
struct DenseNeighborLists
    # Column `lane` contains the neighbors of point `lane` of the system block.
    lists::Matrix{Int32}
    # The number of neighbors in each list (column) is `counts[1, lane]`.
    # The other rows are unused. They keep the counts two cache lines apart, which is
    # crucial for the performance of the filter (see `append_neighbors!`).
    counts::Matrix{Int}

    function DenseNeighborLists(n_rows, n_lanes)
        # These arrays can be adjacent in memory and share a cache line.
        # The unused rows of `counts` and the ends of the lists, which are practically never
        # written, make sure that no two tasks write into the same cache line.
        return new(Matrix{Int32}(undef, n_rows, n_lanes),
                   Matrix{Int}(undef, 16, n_lanes))
    end
end

# Make sure that there are lists for each task that are large enough for
# `max_points_neighbor_cell` points per neighbor cell.
function resize_dense_lists!(dense_lists, max_points_neighbor_cell, ndims, n_tasks,
                             ::Val{BLOCK_SIZE}) where {BLOCK_SIZE}
    # A list can contain all points of the `3^ndims` neighbor cells.
    # After the last neighbor, the filter writes up to `FILTER_BLOCK_SIZE` more values,
    # which are not neighbors (see `vstorec_overwrite`). Later, `BLOCK_SIZE` values are
    # written there to pad the list.
    n_rows_min = 3^ndims * max_points_neighbor_cell + max(FILTER_BLOCK_SIZE, BLOCK_SIZE)

    # Round up to full cache lines (16 `Int32`s), so that no two tasks share a cache line.
    n_rows = 16 * cld(n_rows_min, 16)

    # All tasks have lists of the same size, so it is enough to check the first one.
    if length(dense_lists) < n_tasks || size(first(dense_lists).lists, 1) < n_rows
        resize!(dense_lists, n_tasks)
        for i in eachindex(dense_lists)
            dense_lists[i] = DenseNeighborLists(n_rows, FILTER_BLOCK_SIZE)
        end
    end

    return dense_lists
end

# The neighbors of a single point, which are stored as a dense list.
# `SAFE` determines whether `mapreduce_neighbor` checks `init`.
struct DenseNeighborsOfPoint{SAFE, BLOCK_SIZE, NC, NHS, P, PC}
    # Generic NHS fields.
    neighbor_coords     :: NC
    neighborhood_search :: NHS
    point               :: P
    point_coords        :: PC
    # The lists of this point's block.
    lists::DenseNeighborLists
    # The lane of this point in its block.
    lane::Int

    function DenseNeighborsOfPoint{SAFE, BLOCK_SIZE}(neighbor_coords, neighborhood_search,
                                                     point, point_coords, lists,
                                                     lane) where {SAFE, BLOCK_SIZE}
        return new{SAFE, BLOCK_SIZE, typeof(neighbor_coords), typeof(neighborhood_search),
                   typeof(point), typeof(point_coords)}(neighbor_coords,
                                                        neighborhood_search, point,
                                                        point_coords, lists, lane)
    end
end

# The points of the outer loop are taken from the cell list of the system point set
# like in the block-list SIMD loop (see `nhs_grid_block_list.jl`).
@inline function foreach_point_inner(f, system_coords, neighbor_coords,
                                     neighborhood_search::GridNHSPair{<:SortedGridNHS},
                                     parallelization_backend::AbstractThreadingBackend,
                                     points, safe::Val,
                                     ::DenseSIMDLoop{BLOCK_SIZE}) where {BLOCK_SIZE}
    # The filter loads the coordinates of `N` consecutive neighbor points at once.
    # Fall back to the block-list SIMD loop for fewer than `N` neighbor points.
    N = FILTER_BLOCK_SIZE
    if size(neighbor_coords, 2) < N
        return foreach_point_inner(f, system_coords, neighbor_coords, neighborhood_search,
                                   parallelization_backend, points, safe,
                                   BlockListSIMDLoop{BLOCK_SIZE}())
    end

    (; system_search, neighbor_search) = neighborhood_search

    if eltype(system_coords) != eltype(neighbor_coords)
        throw(ArgumentError("with `simd = Val(true)`, `system_coords` and " *
                            "`neighbor_coords` must have the same element type"))
    end

    buffers = system_search.simd_buffers
    # Create a mask to efficiently check if a point is in `points`.
    point_mask = create_point_mask!(buffers, points, size(system_coords, 2),
                                    parallelization_backend)
    n_points_computed = foreach_point_dense_inner(f, system_coords, neighbor_coords,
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
function foreach_point_dense_inner(f::T, system_coords, neighbor_coords,
                                   system_search::SortedGridNHS,
                                   neighbor_search::SortedGridNHS,
                                   parallelization_backend, buffers, point_mask,
                                   safe::Val{SAFE}, val_block_size) where {T, SAFE}
    system_cells = system_search.cell_list.cells
    neighbor_cells = neighbor_search.cell_list.cells
    NDIMS = ndims(neighbor_search)
    n_system_points = n_points_in_cells(system_cells)
    n_neighbor_points = n_points_in_cells(neighbor_cells)

    # The points of the cell lists are simply `1:n` for sorted points.
    # With these checks, we can skip all bounds checks for loading coordinates.
    # The filter loads at least `N` neighbor points.
    checkbounds(system_coords, NDIMS, Base.OneTo(n_system_points))
    N = FILTER_BLOCK_SIZE
    checkbounds(neighbor_coords, NDIMS, Base.OneTo(max(n_neighbor_points, N)))

    radius2_filter = filter_radius2(neighbor_search, eltype(neighbor_coords))

    n_tasks_ = n_tasks(parallelization_backend)
    dense_lists = resize_dense_lists!(buffers.dense_lists,
                                      max_points_in_cells(neighbor_cells), NDIMS, n_tasks_,
                                      val_block_size)
    # Initialize the number of computed points of each task to zero.
    n_points_task = fill!(resize!(buffers.n_points_task, n_tasks_), 0)

    # Each cell only writes to its own points, so all cells can be processed in parallel.
    foreach_cell_chunk(system_search, parallelization_backend,
                       buffers.next_chunk) do task, cell_range
        n_points = foreach_point_in_cells_dense(f, system_coords, neighbor_coords,
                                                system_search, neighbor_search, cell_range,
                                                @inbounds(dense_lists[task]),
                                                radius2_filter, point_mask, safe,
                                                val_block_size)
        @inbounds n_points_task[task] += n_points
    end

    return sum(n_points_task)
end

# Squared search radius for the filter.
# The filter must never reject a point that `mapreduce_neighbor` accepts as a neighbor.
# Additional candidates are fine, since `mapreduce_neighbor` discards them.
# Since filter and `mapreduce_neighbor` use different operations and therefore produce
# different rounding errors, we enlarge the filter radius to make sure that it never
# incorrectly rejects a neighbor.
@inline function filter_radius2(neighborhood_search, ::Type{T}) where {T}
    NDIMS = ndims(neighborhood_search)
    radius2 = convert(Float64, search_radius(neighborhood_search))^2

    # The rounding error of each of the two squared distances is at most
    # `(NDIMS + 2) * eps` relative to the squared distance.
    # The factor `4` accounts for both errors and an additional safety factor of 2.
    # We always use `eps(Float32)` because `mapreduce_neighbor` might use `Float32`,
    # even when the filter uses `Float64`.
    return convert(T, radius2 * (1 + 4 * (NDIMS + 2) * eps(Float32)))
end

# Returns the number of points for which `f` has been called.
@inline function foreach_point_in_cells_dense(f, system_coords, neighbor_coords,
                                              system_search, neighbor_search, cell_range,
                                              lists, radius2_filter, point_mask,
                                              safe::Val{SAFE},
                                              val_block_size::Val{BLOCK_SIZE}) where {SAFE,
                                                                                      BLOCK_SIZE}
    system_cells = system_search.cell_list.cells
    NDIMS = ndims(neighbor_search)
    N = FILTER_BLOCK_SIZE
    n_points_computed = 0

    for cell in cell_range
        # Convert once per cell, so that the points below are `Int` like in the other loops.
        n_points_cell = Int(@inbounds n_points_in_cell(system_cells, cell))
        n_points_cell > 0 || continue
        first_point_cell = Int(@inbounds first_point_in_cell(system_cells, cell))
        last_point_cell = first_point_cell + n_points_cell - 1

        # The ranges of points to be split into blocks.
        row_ranges = neighboring_row_ranges(neighbor_search, cell, safe)

        # Loop over blocks of `N` consecutive points of the cell.
        for first_point in first_point_cell:N:last_point_cell
            n_points_block = min(N, last_point_cell - first_point + 1)

            # Call the filter to write the lists of true neighbor particles for each
            # point of the block. This allows `mapreduce_neighbor` to loop (almost) only
            # over true neighbors and not over all potential neighbors,
            # reducing the number of computed neighbors by about a factor of 2.
            find_neighbor_lists_cells!(lists, system_coords, neighbor_coords,
                                       first_point, n_points_block, row_ranges,
                                       radius2_filter, Val(NDIMS), val_block_size)

            # This is a scalar loop: we don't vectorize over the points of this block
            # but over the points of the neighbor blocks.
            # We loop over blocks of this cell because `find_neighbor_lists_cells!` loads
            # each block of potential neighbors only once for all points of a block.
            for lane in 1:n_points_block
                point = first_point + lane - 1

                # Skip points of the cell list that are not in `points`.
                is_in_points(point_mask, point) || continue
                n_points_computed += 1

                # `point` has been bounds checked in `foreach_point_dense_inner`.
                point_coords = @inbounds extract_svector(system_coords, Val(NDIMS), point)

                neighbors = DenseNeighborsOfPoint{SAFE, BLOCK_SIZE}(neighbor_coords,
                                                                    neighbor_search, point,
                                                                    point_coords, lists,
                                                                    lane)
                @inline f(point, neighbors)
            end
        end
    end

    return n_points_computed
end

# Write the dense lists of the block of `n_points_block` points starting at `first_point`.
# All points of the rows of three neighbor cells are cut into candidate blocks
# of `N` points (see `FILTER_BLOCK_SIZE`). Every comparison checks one point of the system
# block against all points of a candidate block, and its mask appends the candidates right
# away to the list of this point with a compress store (see `filter_radius2` for the
# rounding errors).
@inline function find_neighbor_lists_cells!(lists, system_coords, neighbor_coords,
                                            first_point, n_points_block, row_ranges,
                                            radius2_filter, ::Val{NDIMS},
                                            val_block_size::Val{BLOCK_SIZE}) where {NDIMS,
                                                                                    BLOCK_SIZE}
    (; counts) = lists
    N = FILTER_BLOCK_SIZE

    # This is >= 1 because `size(neighbor_coords, 2) < N` is checked in `foreach_point_inner`.
    last_load_point = size(neighbor_coords, 2) - N + 1

    # Reset the number of neighbors of every point of the block to zero.
    for lane in 1:N
        @inbounds counts[1, lane] = 0
    end

    # Loop over blocks of `N` points in the rows of three neighbor cells.
    for (first_point_row, last_point_row) in row_ranges
        for candidate in first_point_row:N:last_point_row
            last_candidate = min(candidate + N - 1, last_point_row)

            # Shift the block to the left if it would go beyond the last point,
            # like in `mapreduce_block`. The coordinates are then always contiguous, so
            # they are loaded with SIMD loads for a structure-of-arrays layout.
            # All points have been bounds checked in `foreach_point_dense_inner`.
            load_point = min(candidate, last_load_point)
            neighbors = SIMDRange{N}(load_point)
            neighbor_block_coords = @inbounds extract_svector(neighbor_coords, Val(NDIMS),
                                                              neighbors)

            # Lanes outside of the candidate block never pass the filter.
            indices = convert(Vec{N, Int32}, index_vec(neighbors))
            in_block = (indices >= candidate % Int32) &
                       (indices <= last_candidate % Int32)

            # Append all potential neighbors of the candidate block that pass the filter
            # to the lists.
            append_neighbors!(lists.lists, counts, system_coords,
                              first_point, neighbor_block_coords, in_block, indices,
                              n_points_block, radius2_filter)
        end
    end

    # Pad every list to a multiple of `BLOCK_SIZE` with its first neighbor,
    # so that all lanes of `mapreduce_neighbor` load valid points.
    # The padding of empty lists is never used.
    for lane in 1:n_points_block
        list = @inbounds view(lists.lists, :, lane)
        first_neighbor = @inbounds list[1]
        @inbounds vstore(Vec{BLOCK_SIZE, Int32}(first_neighbor), list, counts[1, lane] + 1)
    end

    return lists
end

# Append the potential neighbors `indices` that pass the filter to the lists of the first
# `n_points_block` lanes (see `find_neighbor_lists_cells!`).
@inline function append_neighbors!(lists, counts, system_coords,
                                   first_point, neighbor_block_coords::SVector{NDIMS},
                                   in_block, indices,
                                   n_points_block, radius2_filter) where {NDIMS}
    # Every iteration loads the `count` that the same lane stored for the last candidate
    # block. The CPU speculatively executes loads before earlier stores are finished.
    # When it loads a `count` before the last store to it, it has the old value and must
    # discard and repeat all work since then ("memory ordering machine clear").
    # In our measurements, this happened often with all counts next to each other in a vector.
    # On an Intel Xeon w9-3475X (200^3 particles, 36 threads), this made the WCSPH
    # interaction about 25% slower than with the counts two cache lines apart.
    # With only one cache line, it was still about 7% slower.
    for lane in 1:n_points_block
        # `point` is a single point, while `neighbor_block_coords` contains the coordinates
        # of all potential neighbors in a block.
        # All points have been bounds checked in `foreach_point_dense_inner`.
        point = first_point + lane - 1
        point_coords = @inbounds extract_svector(system_coords, Val(NDIMS), point)

        # The sign doesn't matter here. With `neighbor_block_coords - point_coords`,
        # the broadcast load of `point_coords` can be part of the subtraction instruction
        # (at least for `Float32`).
        pos_diff = neighbor_block_coords - point_coords
        distance2 = dot(pos_diff, pos_diff)
        is_neighbor = in_block & (distance2 <= radius2_filter).data

        # `vstorec` is a compress-store: it takes the `indices` of the potential neighbors
        # whose mask `is_neighbor` is true and writes them next to each other in the list
        # of this lane without gaps.
        # The values after the new neighbors are not used yet, so we can overwrite them,
        # which is much faster on some CPUs.
        count = @inbounds counts[1, lane]
        @inbounds vstorec_overwrite(indices, view(lists, :, lane), count + 1, is_neighbor)

        # Increment the number of neighbors of this lane by the number of new neighbors
        # that have been appended to the list.
        @inbounds counts[1, lane] = count + count_ones(bitmask(is_neighbor))
    end

    return lists
end

# Whether AVX-512 instructions can be used in `vstorec_overwrite`.
# This is evaluated when precompiling, so we have to make sure that the code is compiled for
# the CPU that we are running on (the CPU target `native`, which is the default).
# LLVM crashes when it compiles an AVX-512 intrinsic for a target without AVX-512,
# for example with `julia --cpu-target=generic`.
const USE_AVX512 = let CPUID = Base.BinaryPlatforms.CPUID
    Sys.ARCH === :x86_64 && unsafe_string(Base.JLOptions().cpu_target) == "native" &&
        CPUID.test_cpu_feature(CPUID.JL_X86_avx512f)
end

# `vstorec` is a compress-store: it takes the values of `x` whose `mask` is true
# and writes them next to each other in `list` without gaps, starting at index `i`.
# This is the same as `vstorec` (with the same arguments), but it may also overwrite
# the values after the selected lanes, so there must be space for all lanes of `x`.
@propagate_inbounds vstorec_overwrite(x, list, i, mask) = vstorec(x, list, i, mask)

# `vstorec` compiles to the AVX-512 instruction `vpcompressd` that writes directly to memory.
# This instruction is microcoded and very slow on AMD Zen 4 (about 30 ns on an EPYC 9654).
# Compressing in a register and then storing the whole register only takes about 4 ns.
# This is hardcoded for vector width 16 because we only need this here.
# TODO remove this once LLVM does this for Zen 4
#      (https://github.com/llvm/llvm-project/issues/72530).
@propagate_inbounds function vstorec_overwrite(x::Vec{16, Int32}, list, i,
                                               mask::Vec{16, Bool})
    # Fall back to a regular `vstorec` if AVX-512 is not available.
    USE_AVX512 || return vstorec(x, list, i, mask)

    @boundscheck checkbounds(list, i:(i + 15))

    # Compress the values of `x` that are selected by `mask` first in a register.
    compressed = compress_avx512(x, mask)

    # This is the same as `vstore(compressed, list, i)`, but `unsafe_store!` tells LLVM that
    # only array elements are written.
    # Context: A Julia array is a small header (data pointer and size) plus the elements.
    # `vstore` of SIMD.jl is a raw llvmcall store without any aliasing information.
    # LLVM has to assume that it could write anywhere, including into an array header.
    # It therefore reloads the pointers and sizes after every store, so in every iteration
    # of `append_neighbors!`.
    # Julia's `unsafe_store!` attaches type-based alias information (TBAA) to it, which says
    # that this is a write to ordinary data, not to an array header. LLVM can then keep
    # the headers in registers.
    # `vstore` made the WCSPH interaction about 6% slower on an Intel Xeon w9-3475X
    # (200^3 particles, 36 threads).
    GC.@preserve list begin
        unsafe_store!(Ptr{typeof(compressed.data)}(pointer(list, i)), compressed.data)
    end

    return list
end

# Move the lanes of `x` that are selected by `mask` to the front and set the other lanes
# to zero (`vpcompressd` with a register operand). SIMD.jl only provides the version that
# writes to memory (`vstorec`). This requires AVX-512 (see `USE_AVX512`).
@inline function compress_avx512(x::Vec{16, Int32}, mask::Vec{16, Bool})
    data = Base.llvmcall(("""
                          declare <16 x i32> @llvm.x86.avx512.mask.compress.v16i32(<16 x i32>, <16 x i32>, <16 x i1>)

                          define <16 x i32> @entry(<16 x i32> %x, <16 x i8> %m) #0 {
                              %mask = trunc <16 x i8> %m to <16 x i1>
                              %r = call <16 x i32> @llvm.x86.avx512.mask.compress.v16i32(<16 x i32> %x, <16 x i32> zeroinitializer, <16 x i1> %mask)
                              ret <16 x i32> %r
                          }

                          attributes #0 = { alwaysinline }
                          """, "entry"),
                         NTuple{16, VecElement{Int32}},
                         Tuple{NTuple{16, VecElement{Int32}}, NTuple{16, VecElement{Bool}}},
                         x.data, mask.data)

    return Vec(data)
end

# `position_difference` and `process_block` are defined in `nhs_grid_simd_naive.jl`.
@inline function mapreduce_neighbor(f, op,
                                    neighbors::DenseNeighborsOfPoint{SAFE, BLOCK_SIZE};
                                    init) where {SAFE, BLOCK_SIZE}
    (; neighbor_coords, neighborhood_search, point, point_coords, lists, lane) = neighbors

    SAFE && check_init(op, init)

    search_radius2 = search_radius(neighborhood_search)^2
    n_neighbors = @inbounds lists.counts[1, lane]

    # The neighbor function is called once for `BLOCK_SIZE` neighbors of the list with
    # `SIMDReal` instead of real numbers (see `simd_wrapper.jl`). The partial results of the
    # lanes are reduced only once at the end.
    result = to_simdreal(Val(BLOCK_SIZE), init)
    for first_list_idx in 1:BLOCK_SIZE:n_neighbors
        list_idx = SIMDRange{BLOCK_SIZE}(first_list_idx)

        # The lists have been padded with valid points to a multiple of `BLOCK_SIZE`.
        neighbor = @inbounds SIMDInt(lists.lists[list_idx, lane])
        pos_diff = position_difference(point_coords, neighbor_coords, neighbor,
                                       neighborhood_search)
        distance2 = dot(pos_diff, pos_diff)

        # The results of the pads and of the additional candidates of the filter
        # (see `filter_radius2`) are discarded.
        is_neighbor = (list_idx <= n_neighbors) & (distance2 <= search_radius2)

        result = process_block(f, op, result, point, neighbor, pos_diff, distance2,
                               is_neighbor, search_radius2)
    end

    return reduce_simdreal(op, result, Val(BLOCK_SIZE))
end
