# Adapt.jl provides a function `adapt(to, x)`, which adapts a value `x` to `to`.
# In practice, this means that we can use `adapt(CuArray, system)` to adapt a system to
# the `CuArray` type.
# What this does is that it converts all `Array`s inside this system to `CuArray`s,
# therefore copying them to the GPU.
# In order to run a simulation on a GPU, we want to call `adapt(T, nhs)` to adapt the
# neighborhood search `nhs` to the GPU array type `T` (e.g. `CuArray`).
#
# `Adapt.@adapt_structure` automatically generates the `adapt` function for our custom types.
Adapt.@adapt_structure FullGridCellList
Adapt.@adapt_structure DynamicVectorOfVectors
Adapt.@adapt_structure GridNeighborhoodSearch
Adapt.@adapt_structure GridNHSPair

# Replaces the `BlockListBuffers` on the GPU. The buffers of the block-list SIMD loop
# are only used on CPUs and cannot be passed to GPU kernels.
struct NoBuffers end

Adapt.adapt_structure(to, ::BlockListBuffers) = NoBuffers()

# Create new (empty) buffers when the neighborhood search is moved (back) to the CPU.
# When it is already on the CPU, this makes sure that the adapted neighborhood search
# does not share its buffers with the original one.
Adapt.adapt_structure(::Type{<:Array}, ::BlockListBuffers) = BlockListBuffers()
Adapt.adapt_structure(::Type{<:Array}, ::NoBuffers) = BlockListBuffers()

# `values` is either `nothing` or a reference to `permutation`.
# Adapting both fields separately would create two copies, so that `values` would
# not be a reference of `permutation` anymore.
function Adapt.adapt_structure(to, vov::CompactVectorOfVectors)
    permutation = Adapt.adapt_structure(to, vov.permutation)
    values = isnothing(vov.values) ? nothing : permutation
    first_bin_index = Adapt.adapt_structure(to, vov.first_bin_index)
    bin_counts = Adapt.adapt_structure(to, vov.bin_counts)
    value_bins = Adapt.adapt_structure(to, vov.value_bins)
    tail_index = Adapt.adapt_structure(to, vov.tail_index)

    return CompactVectorOfVectors(values, permutation, first_bin_index, bin_counts,
                                  value_bins, tail_index)
end

# `adapt(CuArray, ::SVector)::SVector`, but `adapt(Array, ::SVector)::Vector`.
# We don't want to change the type of the `SVector` here.
function Adapt.adapt_structure(to::typeof(Array), svector::SVector)
    return svector
end

# `adapt(CuArray, ::UnitRange)::UnitRange`, but `adapt(Array, ::UnitRange)::Vector`.
# We don't want to change the type of the `UnitRange` here.
function Adapt.adapt_structure(to::typeof(Array), range::UnitRange)
    return range
end

function Adapt.adapt_structure(to, nhs::PrecomputedNeighborhoodSearch)
    neighbor_lists = Adapt.adapt_structure(to, nhs.neighbor_lists)
    search_radius = Adapt.adapt_structure(to, nhs.search_radius)
    periodic_box = Adapt.adapt_structure(to, nhs.periodic_box)
    neighborhood_search = Adapt.adapt_structure(to, nhs.neighborhood_search)

    return PrecomputedNeighborhoodSearch{ndims(nhs)}(neighbor_lists, search_radius,
                                                     periodic_box, neighborhood_search,
                                                     nhs.sort_neighbor_lists)
end

function Adapt.adapt_structure(to, cell_list::SpatialHashingCellList{NDIMS}) where {NDIMS}
    (; list_size) = cell_list
    cells = Adapt.adapt_structure(to, cell_list.cells)
    coords = Adapt.adapt_structure(to, cell_list.coords)
    collisions = Adapt.adapt_structure(to, cell_list.collisions)

    return SpatialHashingCellList(NDIMS, cells, coords, collisions, list_size)
end
