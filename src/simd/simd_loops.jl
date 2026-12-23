"""
    AbstractSIMDLoop

Abstract supertype of the options for the `simd_loop` keyword of the neighborhood searches,
which selects the neighbor loop of [`foreach_point`](@ref) with `simd = Val(true)`:
- [`AutoSIMDLoop()`](@ref AutoSIMDLoop): Automatically choose the fastest available loop.
- [`NoSIMDLoop()`](@ref NoSIMDLoop): Always use the regular scalar neighbor loop.
- [`NaiveSIMDLoop()`](@ref NaiveSIMDLoop): A straightforward SIMD-vectorized neighbor loop.
- [`BlockListSIMDLoop()`](@ref BlockListSIMDLoop): A SIMD-vectorized neighbor loop over
  temporary lists of neighbor blocks, which are found with a filter.
- [`DenseSIMDLoop()`](@ref DenseSIMDLoop): A SIMD-vectorized neighbor loop over lists
  of true neighbor particles, which are found with a filter.

The choice only matters for neighborhood searches that implement SIMD-vectorized loops
(see [`foreach_point`](@ref)). All other neighborhood searches always use the regular
neighbor loop.
"""
abstract type AbstractSIMDLoop end

"""
    AutoSIMDLoop(; block_size = 8)

Option for the `simd_loop` keyword of the neighborhood searches.
[`foreach_point`](@ref) with `simd = Val(true)` uses the fastest SIMD-vectorized neighbor
loop that is available for the neighborhood search implementation.
If no SIMD-vectorized loop is available, the regular scalar neighbor loop is used.
This is the default.

# Keywords
- `block_size = 8`: The block size of the selected SIMD-vectorized loop
                    (see [`BlockListSIMDLoop`](@ref)).

See also [`AbstractSIMDLoop`](@ref).
"""
struct AutoSIMDLoop{BLOCK_SIZE} <: AbstractSIMDLoop
    function AutoSIMDLoop{BLOCK_SIZE}() where {BLOCK_SIZE}
        check_block_size(BLOCK_SIZE)

        return new{BLOCK_SIZE}()
    end
end

AutoSIMDLoop(; block_size = 8) = AutoSIMDLoop{block_size}()

"""
    NoSIMDLoop()

Option for the `simd_loop` keyword of the neighborhood searches.
[`foreach_point`](@ref) always uses the regular scalar neighbor loop, even with
`simd = Val(true)`.

See also [`AbstractSIMDLoop`](@ref).
"""
struct NoSIMDLoop <: AbstractSIMDLoop end

"""
    NaiveSIMDLoop(; block_size = 8)

Option for the `simd_loop` keyword of a [`SortingGridNeighborhoodSearch`](@ref) without
periodicity.
[`foreach_point`](@ref) with `simd = Val(true)` uses the straightforward SIMD-vectorized
neighbor loop on CPUs for a pair of point sets of a [`CombinedGridNeighborhoodSearch`](@ref)
(see [`grid_nhs_pair`](@ref)).
For each point, the candidate neighbors in the neighboring cells are loaded in blocks of
consecutive points with SIMD loads, and the function passed to
[`mapreduce_neighbor`](@ref) is called once for all neighbors of a block.
On GPUs, the regular neighbor loop is used.

# Keywords
- `block_size = 8`: The number of consecutive candidate points of each block, which is the
                    number of SIMD lanes of the values passed to the function of
                    [`mapreduce_neighbor`](@ref).
                    If the neighbor point set has fewer than `block_size` points,
                    the regular neighbor loop is used.

See also [`AbstractSIMDLoop`](@ref).
"""
struct NaiveSIMDLoop{BLOCK_SIZE} <: AbstractSIMDLoop
    function NaiveSIMDLoop{BLOCK_SIZE}() where {BLOCK_SIZE}
        check_block_size(BLOCK_SIZE)

        return new{BLOCK_SIZE}()
    end
end

NaiveSIMDLoop(; block_size = 8) = NaiveSIMDLoop{block_size}()

function check_block_size(block_size)
    if !(block_size isa Int && block_size > 0)
        throw(ArgumentError("`block_size` must be a positive `Int`"))
    end
end

"""
    BlockListSIMDLoop(; block_size = 8)

Option for the `simd_loop` keyword of a [`SortingGridNeighborhoodSearch`](@ref) without
periodicity.
[`foreach_point`](@ref) with `simd = Val(true)` uses a SIMD-vectorized neighbor loop with
temporary lists of neighbor blocks on CPUs for a pair of point sets of a
[`CombinedGridNeighborhoodSearch`](@ref) (see [`grid_nhs_pair`](@ref)).
The points of the outer loop are taken cell by cell in blocks of consecutive points from the
cell list of the system point set.
A filter finds the blocks that contain at least one neighbor of each point (the neighbor
blocks), and each point only visits the blocks in its list of neighbor blocks.
To reduce partially filled blocks, the points of each row of three neighboring cells
in the first dimension, which are contiguous in memory, are split into blocks,
instead of splitting each individual cell.
The last block of each row of cells is computed with masked lanes to avoid a scalar loop
over the remaining points.

All `points` passed to [`foreach_point`](@ref) must be in the cell list of the system
point set.
With fewer neighbor points than a block, the regular neighbor loop is used.
For a [`SortingGridNeighborhoodSearch`](@ref) on CPUs, the default is
[`DenseSIMDLoop`](@ref), which uses this loop for very few neighbor points.

# Keywords
- `block_size = 8`: The number of consecutive points of each block, which is the number of
                    SIMD lanes of the values passed to the function of
                    [`mapreduce_neighbor`](@ref).

See also [`AbstractSIMDLoop`](@ref).
"""
struct BlockListSIMDLoop{BLOCK_SIZE} <: AbstractSIMDLoop
    function BlockListSIMDLoop{BLOCK_SIZE}() where {BLOCK_SIZE}
        check_block_size(BLOCK_SIZE)

        return new{BLOCK_SIZE}()
    end
end

BlockListSIMDLoop(; block_size = 8) = BlockListSIMDLoop{block_size}()

"""
    DenseSIMDLoop(; block_size = 8)

Option for the `simd_loop` keyword of a [`SortingGridNeighborhoodSearch`](@ref) without
periodicity.
[`foreach_point`](@ref) with `simd = Val(true)` uses a SIMD-vectorized neighbor loop with
temporary lists of true neighbor points on CPUs for a pair of point sets of a
[`CombinedGridNeighborhoodSearch`](@ref) (see [`grid_nhs_pair`](@ref)).
The points of the outer loop are taken cell by cell in blocks of consecutive points from the
cell list of the system point set.
A filter finds the true neighbor points of each point, and `mapreduce_neighbor` only
visits the true neighbor points (instead of discarding potential neighbors).
The values of the neighbors are gathered with their indices.

`DenseSIMDLoop()` is the default for a [`SortingGridNeighborhoodSearch`](@ref) on CPUs.
With fewer neighbor points than a block of the filter, it falls back to
`BlockListSIMDLoop(; block_size)`.

# Keywords
- `block_size = 8`: The number of neighbors of a dense list that are computed at once,
                    which is the number of SIMD lanes of the values passed to the function
                    of [`mapreduce_neighbor`](@ref). The filter uses blocks of twice as
                    many points for `Float64` coordinates.

See also [`AbstractSIMDLoop`](@ref).
"""
struct DenseSIMDLoop{BLOCK_SIZE} <: AbstractSIMDLoop
    function DenseSIMDLoop{BLOCK_SIZE}() where {BLOCK_SIZE}
        check_block_size(BLOCK_SIZE)

        return new{BLOCK_SIZE}()
    end
end

DenseSIMDLoop(; block_size = 8) = DenseSIMDLoop{block_size}()

@inline block_size(::AutoSIMDLoop{BLOCK_SIZE}) where {BLOCK_SIZE} = BLOCK_SIZE
@inline block_size(::NaiveSIMDLoop{BLOCK_SIZE}) where {BLOCK_SIZE} = BLOCK_SIZE
@inline block_size(::BlockListSIMDLoop{BLOCK_SIZE}) where {BLOCK_SIZE} = BLOCK_SIZE
@inline block_size(::DenseSIMDLoop{BLOCK_SIZE}) where {BLOCK_SIZE} = BLOCK_SIZE

# The `simd_loop` of a neighborhood search (see `AbstractSIMDLoop`).
# Neighborhood searches without this option always use the regular neighbor loop.
@inline simd_loop(neighborhood_search) = NoSIMDLoop()

# The neighbor loop that `foreach_point` uses. The result is known at compile time.
# With `simd = Val(false)`, the regular loop is always used.
@inline function select_simd_loop(::Val{false}, neighborhood_search,
                                  parallelization_backend)
    return NoSIMDLoop()
end

# With `simd = Val(true)`, use the `simd_loop` of the neighborhood search.
@inline function select_simd_loop(::Val{true}, neighborhood_search,
                                  parallelization_backend)
    return select_simd_loop(simd_loop(neighborhood_search), neighborhood_search,
                            parallelization_backend)
end

# Neighborhood searches specialize this function for the SIMD loops that they implement.
# All other combinations use the regular loop.
@inline function select_simd_loop(::AbstractSIMDLoop, neighborhood_search,
                                  parallelization_backend)
    return NoSIMDLoop()
end

# Explicitly selected SIMD loops that can never be used with a neighborhood search
# throw an error when the neighborhood search is created.
check_simd_loop(::Union{AutoSIMDLoop, NoSIMDLoop}, neighborhood_search) = nothing

function check_simd_loop(simd_loop, neighborhood_search)
    throw(ArgumentError("`$(nameof(typeof(simd_loop)))()` is not supported by " *
                        "this neighborhood search"))
end
