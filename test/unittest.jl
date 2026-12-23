# Separate file that can be executed to only run unit tests.
# Include `test_util.jl` first.
@testset verbose=true "Unit Tests" begin
    include("vector_of_vectors.jl")
    include("nhs_trivial.jl")
    include("nhs_grid.jl")
    include("simd_wrapper.jl")
    include("nhs_combined_grid.jl")
    include("dense_neighbor_lists.jl")
    include("nhs_precomputed.jl")
    include("nhs_tree.jl")
    include("neighborhood_search.jl")
    include("cell_lists/full_grid.jl")
    include("cell_lists/spatial_hashing.jl")
end;
