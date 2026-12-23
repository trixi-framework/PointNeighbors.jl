module PointNeighbors

using Reexport: @reexport

using Adapt: Adapt
using Atomix: Atomix
using Base: @propagate_inbounds
using GPUArraysCore: AbstractGPUArray
using KernelAbstractions: KernelAbstractions, @kernel, @index
using LinearAlgebra: dot
using Polyester: Polyester
@reexport using StaticArrays: SVector
using SIMD: SIMD, Vec, vload, vstore, vifelse, vgather, bitmask, shufflevector, vstorec

include("util.jl")
include("simd/simd_loops.jl")
include("vector_of_vectors.jl")
include("neighborhood_search.jl")
include("nhs_trivial.jl")
include("cell_lists/cell_lists.jl")
include("nhs_grid.jl")
include("nhs_combined_grid.jl")
include("simd/simd_wrapper.jl")
include("simd/nhs_grid_simd_naive.jl")
include("simd/dense_neighbor_lists.jl")
include("simd/nhs_grid_block_list.jl")
include("nhs_precomputed.jl")
include("nhs_tree.jl")
include("gpu.jl")

export foreach_point, foreach_point_unsafe,
       foreach_point_neighbor, foreach_point_neighbor_unsafe,
       foreach_neighbor, foreach_neighbor_unsafe,
       mapreduce_neighbor, mapreduce_neighbor_unsafe
export TrivialNeighborhoodSearch, GridNeighborhoodSearch, PrecomputedNeighborhoodSearch,
       TreeNeighborhoodSearch, CombinedGridNeighborhoodSearch, grid_nhs_pair,
       SortingGridNeighborhoodSearch
export DictionaryCellList, FullGridCellList, SpatialHashingCellList, TreeCellList
export DynamicVectorOfVectors, CompactVectorOfVectors
export sorts_points, point_permutation
export ParallelUpdate, SemiParallelUpdate, SerialIncrementalUpdate, SerialUpdate,
       ParallelIncrementalUpdate
export requires_update, supports_inactive_points, supports_infinite_domain
export initialize!, update!, initialize_grid!, update_grid!
export SerialBackend, PolyesterBackend, ThreadsDynamicBackend, ThreadsStaticBackend,
       default_backend
export PeriodicBox, copy_neighborhood_search
export AbstractSIMDLoop, AutoSIMDLoop, NoSIMDLoop, NaiveSIMDLoop, BlockListSIMDLoop,
       DenseSIMDLoop

end # module PointNeighbors
