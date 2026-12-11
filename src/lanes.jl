# Element types of `Lanes`, for which SIMD loads, gathers and arithmetic are efficient.
const SIMDScalar = Union{Float32, Float64, Int32, Int64, UInt32, UInt64}

# TODO does this work with `foreach_point_neighbor`?
"""
    Lanes{N, T} <: Real

Type wrapper for making a `SIMD.Vec` (of SIMD.jl) of `N` values of type `T`
behave like a `Real`.
`T` must be one of `Float32`, `Float64`, `Int32`, `Int64`, `UInt32` and `UInt64`.

When `simd` is activated for [`foreach_point`](@ref) and a SIMD-compatible neighborhood
search implementation is used (see the docs of `foreach_point` for details),
[`mapreduce_neighbor`](@ref) and [`foreach_neighbor`](@ref) pass particle values as `Lanes`
instead of real numbers and particle indices as [`LaneIndices`](@ref) instead of Integers
to the neighbor function, which is then called once for each block of neighbors.

These types behave like a single real number, in the same way as a `ForwardDiff.Dual`
flows through generic code. Indexing arrays with `LaneIndices` returns `Lanes`
with the values of all neighbors in the block.
Therefore, any neighbor function that is generic over `Real` can be used with `Lanes`,
with the exception of branching.

The vectorization is explicit, so it doesn't depend on the loop vectorizer of LLVM
(as opposed to using LLVMLoopinfo.jl's `@loopinfo vectorize`). Code that can't be
vectorized fails loudly instead of silently running with scalar instructions:
- Comparisons of `Lanes` return a [`LaneMask`](@ref), which is deliberately not a `Bool`.
  Branches on a `LaneMask` (`if`, `&&`, `||` on the left side) throw a `TypeError`
  ("non-boolean (`LaneMask`) used in boolean context").
  Use `ifelse` instead to write branchless code and replace `&&` and `||` with `&` and `|`.
- The neighbor index is a `LaneIndices`, which can only index arrays with a method of
  `getindex` for it. All other arrays throw an `ArgumentError`.
  Custom array types need to define a method of `getindex` for `LaneIndices`.
- Values of other types than the ones listed above (for example, an `init` of
  `mapreduce_neighbor` of type `Float16`) throw a `TypeError` when converted to `Lanes`.
"""
struct Lanes{N, T <: SIMDScalar} <: Real
    data::Vec{N, T}

    # Only accept a `Vec` to avoid ambiguities with the constructors for `Real`s below.
    @inline Lanes{N, T}(data::Vec{N, T}) where {N, T} = new{N, T}(data)
end

@inline Lanes(data::Vec{N, T}) where {N, T} = Lanes{N, T}(data)

"""
    LaneMask{N}

Result of a comparison of [`Lanes`](@ref) with one `Bool` per lane.
This is deliberately not a `Bool`, so that it can't be used in branches.
Use `ifelse` instead of `if` to write branchless code.
"""
struct LaneMask{N}
    data::Vec{N, Bool}
end

"""
    LaneIndices{N} <: Real

The indices of `N` neighbors, which the SIMD-vectorized neighbor loops pass to the neighbor
function instead of a single neighbor index.
Indexing an array of the neighbor point set with `LaneIndices` returns [`Lanes`](@ref)
with the values of all `N` neighbors.

TODO (do we need this?): This is implemented for `Array`s of SIMD-compatible numbers and for the
`PermutedDimsArray` of a matrix (structure-of-arrays layout).
All other arrays throw an `ArgumentError`. They need a method of `getindex` for
`LaneIndices`, which can use [`unsafe_load_lanes`](@ref).
"""
abstract type LaneIndices{N} <: Real end

"""
    ContiguousLanes{N} <: LaneIndices{N}

The indices `first:(first + N - 1)` of `N` consecutive neighbors.
Values of consecutive neighbors that are contiguous in memory are loaded with a single
SIMD load.
"""
struct ContiguousLanes{N} <: LaneIndices{N}
    first::Int

    @inline ContiguousLanes{N}(first::Int) where {N} = new{N}(first)
end

# The indices of all lanes as a SIMD vector.
@inline function lane_indices(x::ContiguousLanes{N}) where {N}
    return x.first + Vec(ntuple(@inline(i -> i - 1), Val(N)))
end

Base.show(io::IO, x::LaneIndices) = print(io, nameof(typeof(x)), Tuple(lane_indices(x)))

@inline Lanes{N, T}(x::Real) where {N, T} = Lanes(Vec{N, T}(convert(T, x)))
@inline Lanes{N, T}(x::Lanes{N}) where {N, T} = Lanes(convert(Vec{N, T}, x.data))
@inline Lanes{N, T}(x::LaneIndices{N}) where {N, T} = Lanes(convert(Vec{N, T},
                                                            lane_indices(x)))

# Arithmetic mixing `Lanes` with `Real`.
@inline function Base.promote_rule(::Type{Lanes{N, T}}, ::Type{S}) where {N, T, S <: Real}
    return Lanes{N, promote_type(T, S)}
end

@inline function Base.promote_rule(::Type{Lanes{N, T}}, ::Type{Lanes{N, S}}) where {N, T, S}
    return Lanes{N, promote_type(T, S)}
end

# Arithmetic mixing `Lanes` with `LaneIndices`.
@inline function Base.promote_rule(::Type{Lanes{N, T}},
                                   ::Type{<:LaneIndices{N}}) where {N, T}
    return Lanes{N, promote_type(T, Int)}
end

@inline function Base.promote_rule(::Type{<:LaneIndices{N}},
                                   ::Type{S}) where {N, S <: Real}
    return Lanes{N, promote_type(Int, S)}
end

@inline function Base.promote_rule(::Type{<:LaneIndices{N}},
                                   ::Type{Lanes{N, T}}) where {N, T}
    return Lanes{N, promote_type(T, Int)}
end

@inline Base.zero(::Type{Lanes{N, T}}) where {N, T} = Lanes(zero(Vec{N, T}))
@inline Base.one(::Type{Lanes{N, T}}) where {N, T} = Lanes(one(Vec{N, T}))
@inline Base.zero(x::Lanes) = zero(typeof(x))
@inline Base.one(x::Lanes) = one(typeof(x))
@inline Base.float(x::Lanes{<:Any, <:AbstractFloat}) = x

Base.show(io::IO, x::Lanes) = print(io, "Lanes", Tuple(x.data))
Base.show(io::IO, x::LaneMask) = print(io, "LaneMask", Tuple(x.data))

# Arithmetic. Mixed arguments are promoted by the generic methods of `Base`
# and the `promote_rule`s above.
# For floating-point numbers, `+`, `-`, `*`, `/` are implemented with fastmath flags below.
for op in (:+, :-, :*, :/, :min, :max)
    @eval @inline function Base.$op(a::Lanes{N, T}, b::Lanes{N, T}) where {N, T}
        return Lanes($op(a.data, b.data))
    end
end

# Call the LLVM intrinsics for floating-point arithmetic with fastmath flags
# to automatically use fastmath for vector operations.
for (op, intrinsic) in ((:+, :fadd), (:-, :fsub), (:*, :fmul), (:/, :fdiv))
    @eval @inline function Base.$op(a::Lanes{N, T},
                                    b::Lanes{N, T}) where {N, T <: AbstractFloat}
        # `contract` + `reassoc` + `arcp` + `nsz` allows the compiler to rearrange and combine
        # operations, which only produces different rounding errors in the same order.
        # `@fastmath` additionally sets `nnan`, `ninf` and `afn`, which does not improve
        # performance here and can produce incorrect results for `NaN` and `Inf` values.
        fastmath_flags = SIMD.Intrinsics.FastMathFlags(SIMD.Intrinsics.FastMath.contract |
                                                       SIMD.Intrinsics.FastMath.reassoc |
                                                       SIMD.Intrinsics.FastMath.arcp |
                                                       SIMD.Intrinsics.FastMath.nsz)

        data = SIMD.Intrinsics.$intrinsic(a.data.data, b.data.data, fastmath_flags)
        return Lanes(Vec(data))
    end
end

# Fast math versions.
for op in (:add_fast, :sub_fast, :mul_fast, :div_fast)
    @eval @inline function Base.FastMath.$op(a::Lanes{N, T}, b::Lanes{N, T}) where {N, T}
        return Lanes(Base.FastMath.$op(a.data, b.data))
    end
end

for op in (:-, :sqrt, :abs, :inv)
    @eval @inline Base.$op(a::Lanes) = Lanes($op(a.data))
end

@inline Base.FastMath.sqrt_fast(a::Lanes) = sqrt(a)

for op in (:muladd, :fma)
    @eval @inline function Base.$op(a::Lanes{N, T}, b::Lanes{N, T},
                                    c::Lanes{N, T}) where {N, T}
        return Lanes($op(a.data, b.data, c.data))
    end
end

# Small powers like `x^2` and `x^3` are products like for `Float64`.
@inline Base.literal_pow(::typeof(^), x::Lanes, ::Val{0}) = one(x)
@inline Base.literal_pow(::typeof(^), x::Lanes, ::Val{1}) = x
@inline Base.literal_pow(::typeof(^), x::Lanes, ::Val{2}) = x * x
@inline Base.literal_pow(::typeof(^), x::Lanes, ::Val{3}) = x * x * x

# SIMD.jl only implements `Vec^Int32` (LLVM's `powi` takes an `i32` exponent),
# so no `Int64` exponents like `x^4` are truncated to `Int32`.
# and the overflow case is negligible for exponents in practice.
# WARNING: This silently produces wrong results for exponents with `abs(p) >= 2^31`.
@inline Base.:^(x::Lanes, p::Integer) = Lanes(x.data^(p % Int32))

@inline function Base.:^(x::Lanes{N, T}, y::AbstractFloat) where {N, T <: AbstractFloat}
    return Lanes(x.data^y)
end

@inline function Base.:^(x::Lanes{N, T}, y::Lanes{N, T}) where {N, T <: AbstractFloat}
    return Lanes(x.data^y.data)
end

# Comparisons return a `LaneMask`. `>`, `>=`, `!=` fall back to `<`, `<=`, `==` in Base.
for op in (:<, :<=, :(==))
    @eval @inline function Base.$op(a::Lanes{N, T}, b::Lanes{N, T}) where {N, T}
        return LaneMask($op(a.data, b.data))
    end
end

# `isless` must return a `Bool`, which is not possible for lanes.
# This forces the user to write branchless code, which can cleanly be vectorized.
function Base.isless(::Lanes, ::Lanes)
    throw(ArgumentError("`isless` is not defined for `Lanes`, use `<` and `ifelse`"))
end

@inline Base.:!(a::LaneMask) = LaneMask(!a.data)
@inline Base.:~(a::LaneMask) = !a

for op in (:&, :|, :xor)
    @eval begin
        @inline Base.$op(a::LaneMask{N}, b::LaneMask{N}) where {N} = LaneMask($op(a.data,
                                                                                  b.data))
        @inline Base.$op(a::Bool, b::LaneMask{N}) where {N} = $op(LaneMask(Vec{N, Bool}(a)),
                                                                  b)
        @inline Base.$op(a::LaneMask{N}, b::Bool) where {N} = $op(a,
                                                                  LaneMask(Vec{N, Bool}(b)))
    end
end

# `ifelse` can be vectorized with `vifelse` (LLVM's `select`).
# This method covers all combinations of `Lanes` and scalars, e.g.:
# - `ifelse(mask::LaneMask, a::Lanes, b::Lanes)`
# - `ifelse(mask::LaneMask, a::Lanes, b::Float64)`
# - `ifelse(mask::LaneMask, a::Float64, b::Float64)`
@inline function Base.ifelse(mask::LaneMask{N}, a::Number, b::Number) where {N}
    # First make both `a` and `b` `Lanes` (where scalar values get the same value in all
    # lanes), then use `vifelse` on the SIMD vectors.
    a_, b_ = promote(to_lanes(Val(N), a), to_lanes(Val(N), b))
    return Lanes(vifelse(mask.data, a_.data, b_.data))
end

# To make generic code work, it is important to support `SVector`s and tuples.
@inline function Base.ifelse(mask::LaneMask, a::SVector{L}, b::SVector{L}) where {L}
    return SVector(ifelse(mask, Tuple(a), Tuple(b)))
end

@inline function Base.ifelse(mask::LaneMask, a::Tuple, b::Tuple)
    # Apply `ifelse` to each element of the tuple individually.
    return map(@inline((x, y) -> ifelse(mask, x, y)), a, b)
end

# Convert to `Lanes`: scalars are broadcast to all lanes, `Lanes` are passed through,
# and `LaneIndices` become `Lanes` of their indices.
@inline to_lanes(::Val{N}, x::Lanes{N}) where {N} = x
@inline to_lanes(::Val{N}, x::LaneIndices{N}) where {N} = Lanes(lane_indices(x))
@inline to_lanes(::Val{N}, x::Real) where {N} = Lanes{N, typeof(x)}(x)
@inline to_lanes(n::Val, x::SVector) = SVector(to_lanes(n, Tuple(x)))
@inline to_lanes(n::Val, x::Tuple) = map(@inline(y -> to_lanes(n, y)), x)

# Reduce all lanes with `op` by halving the number of lanes in every step.
@inline function reduce_lanes(op, x, ::Val{N}) where {N}
    y = @inline op(map_lanes(lower_half, x), map_lanes(upper_half, x))
    return reduce_lanes(op, y, Val(N ÷ 2))
end

@inline reduce_lanes(op, x, ::Val{1}) = map_lanes(@inline(y -> y.data[1]), x)

# Apply `f` to all `Lanes` of numbers, `SVector`s and tuples.
@inline map_lanes(f, x::Lanes) = f(x)
@inline map_lanes(f, x::SVector) = SVector(map_lanes(f, Tuple(x)))
@inline map_lanes(f, x::Tuple) = map(@inline(y -> map_lanes(f, y)), x)

@inline function lower_half(x::Lanes{N}) where {N}
    return Lanes(shufflevector(x.data, Val(lower_half(Val(N)))))
end

@inline function upper_half(x::Lanes{N}) where {N}
    return Lanes(shufflevector(x.data, Val(upper_half(Val(N)))))
end

# `1:(N ÷ 2)` and `(N ÷ 2 + 1):N` as tuples.
lower_half(::Val{N}) where {N} = ntuple(@inline(i -> i - 1), Val(N ÷ 2))
upper_half(::Val{N}) where {N} = ntuple(@inline(i -> N ÷ 2 + i - 1), Val(N ÷ 2))

# ==========================================================================================
# Indexing arrays with `LaneIndices`
# ==========================================================================================

# Require manual definitions of `getindex` for `LaneIndices` for custom array types.
function Base.to_index(A, ::LaneIndices)
    throw(ArgumentError("arrays of type $(typeof(A)) can't be indexed with the indices of " *
                        "several neighbors (`LaneIndices`). " *
                        "Define a method of `getindex` for `LaneIndices`."))
end

# Make `checkbounds` work with `LaneIndices` as index.
@inline function Base.checkindex(::Type{Bool}, inds::AbstractUnitRange,
                                 neighbor::LaneIndices)
    return checkindex_lanes(inds, neighbor)
end

# Resolve ambiguity with `checkindex(::Type{Bool}, ::IdentityUnitRange, ::Real)` in Base.
@inline function Base.checkindex(::Type{Bool}, inds::Base.IdentityUnitRange,
                                 neighbor::LaneIndices)
    return checkindex_lanes(inds.indices, neighbor)
end

@inline function checkindex_lanes(inds, neighbor::ContiguousLanes{N}) where {N}
    return first(inds) <= neighbor.first && neighbor.first + N - 1 <= last(inds)
end

"""
    unsafe_load_lanes(ptr::Ptr{T}, neighbor::LaneIndices)

Load the values at `ptr + sizeof(T) * (i - 1)` for all indices `i` of `neighbor`
as [`Lanes`](@ref) without bounds checks.
"""
@inline function unsafe_load_lanes(ptr::Ptr{T}, neighbor::ContiguousLanes{N}) where {N, T}
    return Lanes(vload(Vec{N, T}, ptr + sizeof(T) * (neighbor.first - 1)))
end

"""
    unsafe_gather_lanes(ptr::Ptr{T}, stride, neighbor::LaneIndices)

Load the values at `ptr + sizeof(T) * stride * (i - 1)` for all indices `i` of `neighbor`
as [`Lanes`](@ref) with a SIMD gather and without bounds checks.
"""
@inline function unsafe_gather_lanes(ptr::Ptr{T}, stride, neighbor) where {T}
    offsets = (lane_indices(neighbor) - 1) * (sizeof(T) * stride)
    return Lanes(vgather(ptr + offsets))
end

# ==========================================================================================
# `getindex` for `LaneIndices`
# ==========================================================================================
# Arrays that are stored in memory (`DenseArray`s), like `Array`s and the `PtrArray`s
# of StrideArraysCore.jl. For `Array`s, all strides of 1 are known at compile time.
# Linear indexing is only supported for vectors.
@propagate_inbounds function Base.getindex(A::DenseVector{<:SIMDScalar},
                                           neighbor::LaneIndices)
    @boundscheck checkbounds(A, neighbor)

    # Rows of `PtrArray`s are `PtrArray`s with a stride.
    if stride(A, 1) != 1
        return GC.@preserve A unsafe_gather_lanes(pointer(A), Int(stride(A, 1)), neighbor)
    end

    return GC.@preserve A unsafe_load_lanes(pointer(A), neighbor)
end

@propagate_inbounds function Base.getindex(A::DenseMatrix{<:SIMDScalar}, i::Int,
                                           neighbor::LaneIndices)
    @boundscheck checkbounds(A, i, neighbor)
    ptr = pointer(A) + sizeof(eltype(A)) * stride(A, 1) * (i - 1)

    return GC.@preserve A unsafe_gather_lanes(ptr, Int(stride(A, 2)), neighbor)
end

# Columns are loaded with a SIMD load, so they must be contiguous in memory.
# Note: we could also gather in the strided case, but this is currently not needed.
@propagate_inbounds function Base.getindex(A::DenseMatrix{<:SIMDScalar},
                                           neighbor::LaneIndices, j::Int)
    @boundscheck begin
        checkbounds(A, neighbor, j)
        stride(A, 1) == 1 || throw(ArgumentError("columns must be contiguous in memory"))
    end
    ptr = pointer(A) + sizeof(eltype(A)) * stride(A, 2) * (j - 1)

    return GC.@preserve A unsafe_load_lanes(ptr, neighbor)
end

@propagate_inbounds function Base.getindex(A::DenseArray{<:SIMDScalar, 3}, i::Int, j::Int,
                                           neighbor::LaneIndices)
    @boundscheck checkbounds(A, i, j, neighbor)
    offset = stride(A, 1) * (i - 1) + stride(A, 2) * (j - 1)
    ptr = pointer(A) + sizeof(eltype(A)) * offset

    return GC.@preserve A unsafe_gather_lanes(ptr, Int(stride(A, 3)), neighbor)
end

# Structure-of-arrays layout: the transpose of an `n × K` matrix.
# `A[i, neighbor]` becomes `parent(A)[neighbor, i]`.
@propagate_inbounds function Base.getindex(A::PermutedDimsArray{<:SIMDScalar, 2, (2, 1)},
                                           i::Int, neighbor::LaneIndices)
    @boundscheck checkbounds(A, i, neighbor)
    return @inbounds parent(A)[neighbor, i]
end

# Views of a range of rows of a matrix, like `view(v, 1:n, :)`.
@propagate_inbounds function Base.getindex(A::SubArray{<:Any, 2, <:AbstractMatrix,
                                                       <:Tuple{AbstractUnitRange{Int},
                                                               Base.Slice}},
                                           i::Int, neighbor::LaneIndices)
    @boundscheck checkbounds(A, i, neighbor)
    return @inbounds parent(A)[A.indices[1][i], neighbor]
end

# Views of one row of a matrix, like `view(v, size(v, 1), :)`.
@propagate_inbounds function Base.getindex(A::SubArray{<:Any, 1, <:AbstractMatrix,
                                                       <:Tuple{Int, Base.Slice}},
                                           neighbor::LaneIndices)
    @boundscheck checkbounds(A, neighbor)
    return @inbounds parent(A)[A.indices[1], neighbor]
end
