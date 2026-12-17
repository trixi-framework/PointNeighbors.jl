@testset verbose=true "Neighbor Block Lists" begin
    @testset "Pack and Unpack, Block Size $block_size" for block_size in (4, 8, 16)
        val_block_size = Val(block_size)

        # A partially filled block, a full block (which needs all bits of `n_points`),
        # and a large first point.
        for (first_point, n_points) in ((1, 1), (17, block_size - 1), (5, block_size),
                                        (10^9, block_size))
            packed = PointNeighbors.pack_neighbor_block(first_point, n_points,
                                                        val_block_size)
            @test PointNeighbors.unpack_neighbor_block(packed, val_block_size) ==
                  (first_point, n_points)
        end
    end

    @testset "Append, Block Size $block_size" for block_size in (4, 8)
        Vec = PointNeighbors.Vec
        SIMDBool = PointNeighbors.SIMDBool
        val_block_size = Val(block_size)

        filter = PointNeighbors.BlockFilter(8, 3, val_block_size)
        (; neighbor_blocks, neighbor_blocks_vec) = filter

        # Linear index of the first row of the list of each lane,
        # like in `find_neighbor_blocks!`.
        lanes = Vec{block_size, Int}(ntuple(identity, val_block_size))
        column_offsets = (lanes - 1) * size(neighbor_blocks, 1) + 1

        # Append three neighbor blocks to the lists of lanes with different patterns.
        appended = [(1, block_size), (9, 3), (12, 1)]
        has_neighbor = [isodd.(1:block_size), trues(block_size), (1:block_size) .> 2]

        counts = zero(Vec{block_size, Int})
        for ((first_point, n_points), mask) in zip(appended, has_neighbor)
            packed = PointNeighbors.pack_neighbor_block(first_point, n_points,
                                                        val_block_size)
            lane_mask = SIMDBool(Vec{block_size, Bool}(Tuple(mask)))
            counts = PointNeighbors.append_neighbor_block!(neighbor_blocks_vec,
                                                           column_offsets, counts, packed,
                                                           lane_mask)
        end

        # Each lane must have exactly the neighbor blocks where it has a neighbor,
        # in the order in which they were appended.
        for lane in 1:block_size
            expected = [appended[i] for i in eachindex(appended) if has_neighbor[i][lane]]
            @test counts[lane] == length(expected)

            blocks = [PointNeighbors.unpack_neighbor_block(neighbor_blocks[i, lane],
                                                           val_block_size)
                      for i in 1:counts[lane]]
            @test blocks == expected
        end
    end
end;
