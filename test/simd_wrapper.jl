# A `DenseMatrix` of every `step`-th row of `parent`, so its columns are not contiguous
# in memory, like the columns of a strided `PtrArray` of StrideArraysCore.jl.
struct StridedColumns{T} <: DenseMatrix{T}
    parent :: Matrix{T}
    step   :: Int
end

Base.size(A::StridedColumns) = (cld(size(A.parent, 1), A.step), size(A.parent, 2))
Base.getindex(A::StridedColumns, i::Int, j::Int) = A.parent[(i - 1) * A.step + 1, j]
Base.strides(A::StridedColumns) = (A.step, size(A.parent, 1))
Base.unsafe_convert(::Type{Ptr{T}}, A::StridedColumns{T}) where {T} = pointer(A.parent)
Base.elsize(::Type{StridedColumns{T}}) where {T} = sizeof(T)

@testset verbose=true "SIMDReal" begin
    # "Import" the not-exported types to avoid typing `PointNeighbors.` everywhere.
    (; SIMDReal, SIMDBool, SIMDRange, Vec) = PointNeighbors

    x_tuple = (1.0, 2.0, 3.0, 4.0)
    y_tuple = (5.0, 6.0, 7.0, 8.0)
    x = SIMDReal(Vec(1.0, 2.0, 3.0, 4.0))
    y = SIMDReal(Vec(5.0, 6.0, 7.0, 8.0))
    values(z) = Tuple(z.data)

    @testset "Arithmetic" begin
        @test values(x + y) === x_tuple .+ y_tuple
        @test values(2 * x - 1) === 2 .* x_tuple .- 1
        @test values(x / 2.0f0) === x_tuple ./ 2.0f0
        @test values(x * y) === x_tuple .* y_tuple
        @test values(sqrt(x)) === sqrt.(x_tuple)
        @test values(x^2) === x_tuple .^ 2
        @test values(x^0.5) === x_tuple .^ 0.5
        @test values(muladd(x, y, x)) === muladd.(x_tuple, y_tuple, x_tuple)
        @test x + 1 isa SIMDReal{4, Float64}
        @test Float32(1) * SIMDReal(Vec(1.0f0, 2.0f0, 3.0f0, 4.0f0)) isa
              SIMDReal{4, Float32}
        @test values(-x) === .-x_tuple
        @test values(abs(-x)) === x_tuple
        @test values(inv(x)) === inv.(x_tuple)
        @test values(min(x^2, y)) === min.(x_tuple .^ 2, y_tuple)
        @test values(max(x^2, y)) === max.(x_tuple .^ 2, y_tuple)
        @test values(fma(x, y, x)) === fma.(x_tuple, y_tuple, x_tuple)
        @test values(exp(-x)) === exp.(.-x_tuple)
        @test all(values(@fastmath exp(-x)) .≈ exp.(.-x_tuple))

        # Small literal powers (<= 3) are products, others use the powers of SIMD.jl.
        @test values(x^0) === x_tuple .^ 0
        @test values(x^1) === x_tuple
        @test values(x^3) === x_tuple .^ 3
        @test values(x^4) === x_tuple .^ 4
        @test values(x^y) === x_tuple .^ y_tuple

        # Fast math.
        @test values(@fastmath x * y + x - y / x) ===
              x_tuple .* y_tuple .+ x_tuple .- y_tuple ./ x_tuple
        @test values(@fastmath sqrt(x)) === sqrt.(x_tuple)

        # `zero`, `one` and `float`.
        @test values(zero(x)) === zero.(x_tuple)
        @test values(one(x)) === one.(x_tuple)
        @test zero(SIMDReal{4, Float32}) isa SIMDReal{4, Float32}
        @test one(SIMDReal{4, Int32}) isa SIMDReal{4, Int32}
        @test float(x) === x
    end

    @testset "Element types and promotion" begin
        x32 = SIMDReal(Vec(1.0f0, 2.0f0, 3.0f0, 4.0f0))
        @test x32 + x isa SIMDReal{4, Float64}
        @test values(x32 + x) === 2 .* x_tuple
        @test promote_type(SIMDReal{4, Int32}, SIMDReal{4, Float32}) ===
              SIMDReal{4, Float32}
        @test convert(SIMDReal{4, Float64}, 1) isa SIMDReal{4, Float64}
        @test values(convert(SIMDReal{4, Float64}, 1)) === (1.0, 1.0, 1.0, 1.0)
        @test convert(SIMDReal{4, Float32}, x) isa SIMDReal{4, Float32}
        @test values(convert(SIMDReal{4, Float32}, 1.0f0)) === (1.0f0, 1.0f0, 1.0f0, 1.0f0)

        # `SIMDIndex` behave like `SIMDReal` of their indices.
        neighbor = SIMDRange{4}(3)
        neighbor_tuple = Tuple(3:6)
        @test neighbor + 1.0 isa SIMDReal{4, Float64}
        @test values(neighbor + 1.0) === neighbor_tuple .+ 1.0
        @test values(2 * neighbor) === 2 .* neighbor_tuple
        @test values(neighbor + 1) === neighbor_tuple .+ 1
        @test values(neighbor - Int32(1)) === neighbor_tuple .- 1
        @test values(x32 * neighbor) === Float32.(x_tuple .* neighbor_tuple)
        @test x32 * neighbor isa SIMDReal{4, Float32}

        # Only types with efficient SIMD instructions are supported.
        @test_throws TypeError SIMDReal(Vec{4, Float16}(1))
        @test_throws TypeError PointNeighbors.to_simdreal(Val(4), Float16(1))
        @test_throws TypeError x32 * BigFloat(1)
    end

    @testset "Comparisons and `ifelse`" begin
        mask = x^2 < y
        @test mask isa SIMDBool{4}
        @test values(ifelse(mask, x, y)) === (1.0, 2.0, 7.0, 8.0)
        @test values(ifelse(mask, x, 0)) === (1.0, 2.0, 0.0, 0.0)
        @test values.(ifelse(mask, (x, 1), (y, 2))) === ((1.0, 2.0, 7.0, 8.0), (1, 1, 2, 2))
        @test values.(ifelse(!mask & (x > 3), SVector(x, y), SVector(y, x))) ===
              SVector((5.0, 6.0, 7.0, 4.0), (1.0, 2.0, 3.0, 8.0))

        @test values(x^2 <= y) === (x_tuple .^ 2 .<= y_tuple)
        @test values(x^2 >= y) === (x_tuple .^ 2 .>= y_tuple)
        @test values(x + 4 == y) === (x_tuple .+ 4 .== y_tuple)
        @test values(x^2 != y) === (x_tuple .^ 2 .!= y_tuple)
        @test values(mask | (x > 3)) === (true, true, false, true)
        @test values(xor(mask, x > 1)) === (true, false, true, true)
        @test values(~mask) === (false, false, true, true)
        @test values(mask * y) === (5.0, 6.0, 0.0, 0.0)
        @test values(2 * mask * y) === (10.0, 12.0, 0.0, 0.0)
        @test values(true & mask) === values(mask)
        @test values(mask | false) === values(mask)

        # Branches on lanes fail.
        @test_throws TypeError (x < y ? 1 : 2)
        @test_throws TypeError (x < y && true)
        @test_throws ArgumentError isless(x, y)
    end

    @testset "`to_simdreal` and `show`" begin
        (; to_simdreal) = PointNeighbors
        neighbor = SIMDRange{4}(3)
        neighbor_range = 3:6
        @test to_simdreal(Val(4), x) === x
        @test values(to_simdreal(Val(4), neighbor)) === Tuple(neighbor_range)
        @test values(to_simdreal(Val(4), 2.0f0)) === (2.0f0, 2.0f0, 2.0f0, 2.0f0)
        @test values.(to_simdreal(Val(4), SVector(1.0, 2.0))) ===
              SVector((1.0, 1.0, 1.0, 1.0), (2.0, 2.0, 2.0, 2.0))
        @test values.(to_simdreal(Val(4), (1.0, (2, x)))[2]) === ((2, 2, 2, 2), x_tuple)

        @test repr(x) === "SIMDReal(1.0, 2.0, 3.0, 4.0)"
        @test repr(x^2 < y) === "SIMDBool(true, true, false, false)"
        @test repr(neighbor) === "SIMDRange(3, 4, 5, 6)"
    end

    @testset "Reduction" begin
        @test PointNeighbors.reduce_simdreal(+, x, Val(4)) === sum(x_tuple)
        @test PointNeighbors.reduce_simdreal(((a1, a2), (b1, b2)) -> (a1 + b1, max(a2, b2)),
                                             (x, y), Val(4)) ===
              (sum(x_tuple), maximum(y_tuple))
    end

    @testset "Indexing" begin
        # A contiguous range of indices, 4 lanes long, starting at 3.
        neighbor = SIMDRange{4}(3)
        neighbor_range = 3:6
        @test Tuple(PointNeighbors.index_vec(neighbor)) === (3, 4, 5, 6)
        @test values(neighbor + x) === Tuple(neighbor_range) .+ x_tuple

        A = collect(1.0:10.0)
        @test values(A[neighbor]) === Tuple(A[neighbor_range])

        B = reshape(collect(1.0:36.0), 3, 12)
        @test values(B[2, neighbor]) === Tuple(B[2, neighbor_range])
        @test values(PermutedDimsArray(copy(B'), (2, 1))[2, neighbor]) ===
              Tuple(B[2, neighbor_range])
        @test values(copy(B')[neighbor, 2]) === Tuple(B[2, neighbor_range])
        # Parents without a method of `getindex` for `SIMDIndex` fail,
        # like a `PermutedDimsArray` of a `view` of a matrix.
        B_strided = PermutedDimsArray(view(B', 1:2:12, :), (2, 1))
        @test_throws ArgumentError B_strided[2, neighbor]

        # Columns of a `DenseMatrix` that are not contiguous are gathered,
        # also when bounds checks are disabled.
        B_columns = StridedColumns(collect(B'), 2)
        B_columns_soa = PermutedDimsArray(B_columns, (2, 1))
        strided_range = 2 .* (1:4) .- 1
        load_inbounds(A, i, j) = @inbounds A[i, j]
        @test values(B_columns[SIMDRange{4}(1), 2]) === Tuple(B[2, strided_range])
        @test values(B_columns_soa[2, SIMDRange{4}(1)]) === Tuple(B[2, strided_range])
        @test values(load_inbounds(B_columns_soa, 2, SIMDRange{4}(1))) ===
              Tuple(B[2, strided_range])
        @test_throws BoundsError B_columns[SIMDRange{4}(4), 2]

        C = reshape(collect(1.0:60.0), 3, 2, 10)
        @test values(C[2, 2, neighbor]) === Tuple(C[2, 2, neighbor_range])
        # Linear indexing is only supported for vectors.
        @test_throws ArgumentError B[neighbor]

        # Other element types.
        @test values(Float32.(A)[neighbor]) === Tuple(Float32.(A[neighbor_range]))
        @test values(Int32.(B)[2, neighbor]) === Tuple(Int32.(B[2, neighbor_range]))
        @test values(UInt64.(B')[neighbor, 2]) === Tuple(UInt64.(B[2, neighbor_range]))
        @test Int32.(B)[2, neighbor] isa SIMDReal{4, Int32}

        # Arbitrary neighbors.
        indices = (7, 2, 10, 3)
        neighbors = PointNeighbors.SIMDInt(Vec{4, Int32}(indices))
        @test repr(neighbors) === "SIMDInt(7, 2, 10, 3)"
        for T in (Float32, Float64, Int32, Int64, UInt32, UInt64)
            @test values(T.(A)[neighbors]) === Tuple(T.(A[collect(indices)]))
            @test values(T.(B)[2, neighbors]) === Tuple(T.(B[2, collect(indices)]))
            @test values(T.(B')[neighbors, 2]) === Tuple(T.(B[2, collect(indices)]))
        end
        @test_throws BoundsError A[PointNeighbors.SIMDInt(Vec{4, Int32}((1, 2, 11, 3)))]

        # Views of rows.
        @test values(view(B, 2:3, :)[2, neighbor]) === Tuple(B[3, neighbor_range])
        @test values(view(B, 3, :)[neighbor]) === Tuple(B[3, neighbor_range])
        @test values(view(PermutedDimsArray(copy(B'), (2, 1)), 2:3, :)[2, neighbor]) ===
              Tuple(B[3, neighbor_range])

        # Bounds checks.
        @test_throws BoundsError A[SIMDRange{4}(8)]
        @test_throws BoundsError B[1, SIMDRange{4}(0)]
        @test_throws BoundsError copy(B')[SIMDRange{4}(10), 1]
        B_soa = PermutedDimsArray(copy(B'), (2, 1))
        @test_throws BoundsError B_soa[1, SIMDRange{4}(10)]
        # Test the additional method that was added to avoid ambiguity.
        @test checkbounds(Bool, Base.IdentityUnitRange(neighbor_range), neighbor)
        @test !checkbounds(Bool, Base.IdentityUnitRange(neighbor_range[2:end]), neighbor)

        # Arrays without a method fail, like a `view` that is not selecting certain
        # rows of a matrix (see above).
        @test_throws ArgumentError view(A, :)[neighbor]
        @test_throws Exception (1:10)[neighbor]
    end
end;
