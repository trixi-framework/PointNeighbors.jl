# Element types of `SIMDReal`, for which SIMD loads, gathers and arithmetic are efficient.
const SIMDScalar = Union{Float32, Float64, Int32, Int64, UInt32, UInt64}

# TODO does this work with `foreach_point_neighbor`?
"""
    SIMDReal{N, T} <: Real

Type wrapper for making a `SIMD.Vec` (of SIMD.jl) of `N` values of type `T`
behave like a `Real`.
`T` must be one of `Float32`, `Float64`, `Int32`, `Int64`, `UInt32` and `UInt64`.

When `simd` is activated for [`foreach_point`](@ref) and a SIMD-compatible neighborhood
search implementation is used (see the docs of `foreach_point` for details),
[`mapreduce_neighbor`](@ref) and [`foreach_neighbor`](@ref) pass particle values as
`SIMDReal` instead of real numbers and particle indices as [`SIMDIndex`](@ref) instead of
Integers to the neighbor function, which is then called once for each block of neighbors.

These types behave like a single real number, in the same way as a `ForwardDiff.Dual`
flows through generic code. Indexing arrays with `SIMDIndex` returns `SIMDReal`
with the values of all neighbors in the block.
Therefore, any neighbor function that is generic over `Real` can be used with `SIMDReal`,
with the exception of branching.

The vectorization is explicit, so it doesn't depend on the loop vectorizer of LLVM
(as opposed to using LLVMLoopinfo.jl's `@loopinfo vectorize`). Code that can't be
vectorized fails loudly instead of silently running with scalar instructions:
- Comparisons of `SIMDReal` return a [`SIMDBool`](@ref), which is deliberately not a `Bool`.
  Branches on a `SIMDBool` (`if`, `&&`, `||` on the left side) throw a `TypeError`
  ("non-boolean (`SIMDBool`) used in boolean context").
  Use `ifelse` instead to write branchless code and replace `&&` and `||` with `&` and `|`.
- The neighbor index is a `SIMDIndex`, which can only index arrays with a method of
  `getindex` for it. All other arrays throw an `ArgumentError`.
  Custom array types need to define a method of `getindex` for `SIMDIndex`.
- Values of other types than the ones listed above (for example, an `init` of
  `mapreduce_neighbor` of type `Float16`) throw a `TypeError` when converted to `SIMDReal`.
"""
struct SIMDReal{N, T <: SIMDScalar} <: Real
    data::Vec{N, T}

    # Only accept a `Vec` to avoid ambiguities with the constructors for `Real`s below.
    @inline SIMDReal{N, T}(data::Vec{N, T}) where {N, T} = new{N, T}(data)
end

@inline SIMDReal(data::Vec{N, T}) where {N, T} = SIMDReal{N, T}(data)

"""
    SIMDBool{N}

Result of a comparison of [`SIMDReal`](@ref) with one `Bool` per lane.
This is deliberately not a `Bool`, so that it can't be used in branches.
Use `ifelse` instead of `if` to write branchless code.
"""
struct SIMDBool{N}
    data::Vec{N, Bool}
end

"""
    SIMDIndex{N} <: Real

The indices of `N` neighbors, which the SIMD-vectorized neighbor loops pass to the neighbor
function instead of a single neighbor index.
Indexing an array of the neighbor point set with `SIMDIndex` returns [`SIMDReal`](@ref)
with the values of all `N` neighbors.

TODO (do we need this?): This is implemented for `Array`s of SIMD-compatible numbers and for the
`PermutedDimsArray` of a matrix (structure-of-arrays layout).
All other arrays throw an `ArgumentError`. They need a method of `getindex` for
`SIMDIndex`, which can use [`unsafe_load_simdreal`](@ref).
"""
abstract type SIMDIndex{N} <: Real end

"""
    SIMDRange{N} <: SIMDIndex{N}

The indices `first:(first + N - 1)` of `N` consecutive neighbors.
Values of consecutive neighbors that are contiguous in memory are loaded with a single
SIMD load.
"""
struct SIMDRange{N} <: SIMDIndex{N}
    first::Int

    @inline SIMDRange{N}(first::Int) where {N} = new{N}(first)
end

# The point indices of all neighbors as a `Vec`.
@inline function index_vec(x::SIMDRange{N}) where {N}
    return x.first + Vec(ntuple(@inline(i -> i - 1), Val(N)))
end

"""
    SIMDInt{N} <: SIMDIndex{N}

The indices of `N` arbitrary neighbors.
Indexing an array with a `SIMDInt` gathers the values of the neighbors.
"""
struct SIMDInt{N} <: SIMDIndex{N}
    data::Vec{N, Int32}
end

# Use loaded values as indices.
@inline SIMDInt(x::SIMDReal{N, Int32}) where {N} = SIMDInt(x.data)

# The indices are converted to `Int`, so that computing with them doesn't overflow.
@inline index_vec(x::SIMDInt{N}) where {N} = convert(Vec{N, Int}, x.data)

Base.show(io::IO, x::SIMDIndex) = print(io, nameof(typeof(x)), Tuple(index_vec(x)))

@inline SIMDReal{N, T}(x::Real) where {N, T} = SIMDReal(Vec{N, T}(convert(T, x)))
@inline SIMDReal{N, T}(x::SIMDReal{N}) where {N, T} = SIMDReal(convert(Vec{N, T}, x.data))
@inline function SIMDReal{N, T}(x::SIMDIndex{N}) where {N, T}
    return SIMDReal(convert(Vec{N, T}, index_vec(x)))
end

# Arithmetic mixing `SIMDReal` with `Real`.
@inline function Base.promote_rule(::Type{SIMDReal{N, T}},
                                   ::Type{S}) where {N, T, S <: Real}
    return SIMDReal{N, promote_type(T, S)}
end

@inline function Base.promote_rule(::Type{SIMDReal{N, T}},
                                   ::Type{SIMDReal{N, S}}) where {N, T, S}
    return SIMDReal{N, promote_type(T, S)}
end

# Arithmetic mixing `SIMDReal` with `SIMDIndex`.
@inline function Base.promote_rule(::Type{SIMDReal{N, T}},
                                   ::Type{<:SIMDIndex{N}}) where {N, T}
    return SIMDReal{N, promote_type(T, Int)}
end

@inline function Base.promote_rule(::Type{<:SIMDIndex{N}},
                                   ::Type{S}) where {N, S <: Real}
    return SIMDReal{N, promote_type(Int, S)}
end

@inline function Base.promote_rule(::Type{<:SIMDIndex{N}},
                                   ::Type{SIMDReal{N, T}}) where {N, T}
    return SIMDReal{N, promote_type(T, Int)}
end

@inline Base.zero(::Type{SIMDReal{N, T}}) where {N, T} = SIMDReal(zero(Vec{N, T}))
@inline Base.one(::Type{SIMDReal{N, T}}) where {N, T} = SIMDReal(one(Vec{N, T}))
@inline Base.zero(x::SIMDReal) = zero(typeof(x))
@inline Base.one(x::SIMDReal) = one(typeof(x))
@inline Base.float(x::SIMDReal{<:Any, <:AbstractFloat}) = x

Base.show(io::IO, x::SIMDReal) = print(io, "SIMDReal", Tuple(x.data))
Base.show(io::IO, x::SIMDBool) = print(io, "SIMDBool", Tuple(x.data))

# Arithmetic. Mixed arguments are promoted by the generic methods of `Base`
# and the `promote_rule`s above.
# For floating-point numbers, `+`, `-`, `*`, `/` are implemented with fastmath flags below.
for op in (:+, :-, :*, :/, :min, :max)
    @eval @inline function Base.$op(a::SIMDReal{N, T}, b::SIMDReal{N, T}) where {N, T}
        return SIMDReal($op(a.data, b.data))
    end
end

# Call the LLVM intrinsics for floating-point arithmetic with fastmath flags
# to automatically use fastmath for vector operations.
for (op, intrinsic) in ((:+, :fadd), (:-, :fsub), (:*, :fmul), (:/, :fdiv))
    @eval @inline function Base.$op(a::SIMDReal{N, T},
                                    b::SIMDReal{N, T}) where {N, T <: AbstractFloat}
        # `contract` + `reassoc` + `arcp` + `nsz` allows the compiler to rearrange and combine
        # operations, which only produces different rounding errors in the same order.
        # `@fastmath` additionally sets `nnan`, `ninf` and `afn`, which does not improve
        # performance here and can produce incorrect results for `NaN` and `Inf` values.
        fastmath_flags = SIMD.Intrinsics.FastMathFlags(SIMD.Intrinsics.FastMath.contract |
                                                       SIMD.Intrinsics.FastMath.reassoc |
                                                       SIMD.Intrinsics.FastMath.arcp |
                                                       SIMD.Intrinsics.FastMath.nsz)

        # SIMD.jl only offers no flags (`+` on `Vec`) or all flags (`@fastmath`).
        # To pass custom flags, we have to call the intrinsics directly.
        # They operate on the raw LLVM vector `Vec.data`, so we unwrap `a.data.data`
        # and wrap the result in a `Vec` again.
        # This is exactly how SIMD.jl implements the operators on `Vec`.
        data = SIMD.Intrinsics.$intrinsic(a.data.data, b.data.data, fastmath_flags)
        return SIMDReal(Vec(data))
    end
end

# Fast math versions.
for op in (:add_fast, :sub_fast, :mul_fast, :div_fast)
    @eval @inline function Base.FastMath.$op(a::SIMDReal{N, T},
                                             b::SIMDReal{N, T}) where {N, T}
        return SIMDReal(Base.FastMath.$op(a.data, b.data))
    end
end

for op in (:-, :sqrt, :abs, :inv)
    @eval @inline Base.$op(a::SIMDReal) = SIMDReal($op(a.data))
end

@inline Base.FastMath.sqrt_fast(a::SIMDReal) = sqrt(a)

for op in (:muladd, :fma)
    @eval @inline function Base.$op(a::SIMDReal{N, T}, b::SIMDReal{N, T},
                                    c::SIMDReal{N, T}) where {N, T}
        return SIMDReal($op(a.data, b.data, c.data))
    end
end

# There is no SIMD instruction for `exp`, so compute the lanes one by one.
@inline Base.exp(a::SIMDReal) = SIMDReal(Vec(map(exp, Tuple(a.data))))
@inline function Base.FastMath.exp_fast(a::SIMDReal)
    return SIMDReal(Vec(map(Base.FastMath.exp_fast, Tuple(a.data))))
end

# Small powers like `x^2` and `x^3` are products like for `Float64`.
@inline Base.literal_pow(::typeof(^), x::SIMDReal, ::Val{0}) = one(x)
@inline Base.literal_pow(::typeof(^), x::SIMDReal, ::Val{1}) = x
@inline Base.literal_pow(::typeof(^), x::SIMDReal, ::Val{2}) = x * x
@inline Base.literal_pow(::typeof(^), x::SIMDReal, ::Val{3}) = x * x * x

# SIMD.jl only implements `Vec^Int32` (LLVM's `powi` takes an `i32` exponent),
# so no `Int64` exponents like `x^4` are truncated to `Int32`.
# and the overflow case is negligible for exponents in practice.
# WARNING: This silently produces wrong results for exponents with `abs(p) >= 2^31`.
@inline Base.:^(x::SIMDReal, p::Integer) = SIMDReal(x.data^(p % Int32))

@inline function Base.:^(x::SIMDReal{N, T}, y::AbstractFloat) where {N, T <: AbstractFloat}
    return SIMDReal(x.data^y)
end

@inline function Base.:^(x::SIMDReal{N, T}, y::SIMDReal{N, T}) where {N, T <: AbstractFloat}
    return SIMDReal(x.data^y.data)
end

# Comparisons return a `SIMDBool`. `>`, `>=`, `!=` fall back to `<`, `<=`, `==` in Base.
for op in (:<, :<=, :(==))
    @eval @inline function Base.$op(a::SIMDReal{N, T}, b::SIMDReal{N, T}) where {N, T}
        return SIMDBool($op(a.data, b.data))
    end
end

# `isless` must return a `Bool`, which is not possible for lanes.
# This forces the user to write branchless code, which can cleanly be vectorized.
function Base.isless(::SIMDReal, ::SIMDReal)
    throw(ArgumentError("`isless` is not defined for `SIMDReal`, use `<` and `ifelse`"))
end

@inline Base.:!(a::SIMDBool) = SIMDBool(!a.data)
@inline Base.:~(a::SIMDBool) = !a

for op in (:&, :|, :xor)
    @eval begin
        @inline function Base.$op(a::SIMDBool{N}, b::SIMDBool{N}) where {N}
            return SIMDBool($op(a.data, b.data))
        end

        @inline function Base.$op(a::Bool, b::SIMDBool{N}) where {N}
            return $op(SIMDBool(Vec{N, Bool}(a)), b)
        end

        @inline function Base.$op(a::SIMDBool{N}, b::Bool) where {N}
            return $op(a, SIMDBool(Vec{N, Bool}(b)))
        end
    end
end

# Like for `Bool`, `mask * x` is `x` where `mask` is `true` and zero otherwise.
@inline Base.:*(mask::SIMDBool, x::Number) = ifelse(mask, x, zero(x))
@inline Base.:*(x::Number, mask::SIMDBool) = mask * x

# `ifelse` can be vectorized with `vifelse` (LLVM's `select`).
# This method covers all combinations of `SIMDReal` and scalars, e.g.:
# - `ifelse(mask::SIMDBool, a::SIMDReal, b::SIMDReal)`
# - `ifelse(mask::SIMDBool, a::SIMDReal, b::Float64)`
# - `ifelse(mask::SIMDBool, a::Float64, b::Float64)`
@inline function Base.ifelse(mask::SIMDBool{N}, a::Number, b::Number) where {N}
    # First make both `a` and `b` `SIMDReal` (where scalar values get the same value in all
    # lanes), then use `vifelse` on the SIMD vectors.
    a_, b_ = promote(to_simdreal(Val(N), a), to_simdreal(Val(N), b))
    return SIMDReal(vifelse(mask.data, a_.data, b_.data))
end

# To make generic code work, it is important to support `SVector`s and tuples.
@inline function Base.ifelse(mask::SIMDBool, a::SVector{L}, b::SVector{L}) where {L}
    return SVector(ifelse(mask, Tuple(a), Tuple(b)))
end

@inline function Base.ifelse(mask::SIMDBool, a::Tuple, b::Tuple)
    # Apply `ifelse` to each element of the tuple individually.
    return map(@inline((x, y) -> ifelse(mask, x, y)), a, b)
end

# Convert to `SIMDReal`: scalars are broadcast to all lanes, `SIMDReal` are passed through,
# and `SIMDIndex` become `SIMDReal` of their indices.
@inline to_simdreal(::Val{N}, x::SIMDReal{N}) where {N} = x
@inline to_simdreal(::Val{N}, x::SIMDIndex{N}) where {N} = SIMDReal(index_vec(x))
@inline to_simdreal(::Val{N}, x::Real) where {N} = SIMDReal{N, typeof(x)}(x)
@inline to_simdreal(n::Val, x::SVector) = SVector(to_simdreal(n, Tuple(x)))
@inline to_simdreal(n::Val, x::Tuple) = map(@inline(y -> to_simdreal(n, y)), x)

# Reduce all lanes with `op` by halving the number of lanes in every step.
@inline function reduce_simdreal(op, x, ::Val{N}) where {N}
    y = @inline op(map_simdreal(lower_half, x), map_simdreal(upper_half, x))
    return reduce_simdreal(op, y, Val(N ÷ 2))
end

@inline reduce_simdreal(op, x, ::Val{1}) = map_simdreal(@inline(y -> y.data[1]), x)

# Apply `f` to all `SIMDReal` of numbers, `SVector`s and tuples.
@inline map_simdreal(f, x::SIMDReal) = f(x)
@inline map_simdreal(f, x::SVector) = SVector(map_simdreal(f, Tuple(x)))
@inline map_simdreal(f, x::Tuple) = map(@inline(y -> map_simdreal(f, y)), x)

@inline function lower_half(x::SIMDReal{N}) where {N}
    return SIMDReal(shufflevector(x.data, Val(lower_half(Val(N)))))
end

@inline function upper_half(x::SIMDReal{N}) where {N}
    return SIMDReal(shufflevector(x.data, Val(upper_half(Val(N)))))
end

# `1:(N ÷ 2)` and `(N ÷ 2 + 1):N` as tuples.
lower_half(::Val{N}) where {N} = ntuple(@inline(i -> i - 1), Val(N ÷ 2))
upper_half(::Val{N}) where {N} = ntuple(@inline(i -> N ÷ 2 + i - 1), Val(N ÷ 2))

# ==========================================================================================
# Indexing arrays with `SIMDIndex`
# ==========================================================================================

# Require manual definitions of `getindex` for `SIMDIndex` for custom array types.
function Base.to_index(A, ::SIMDIndex)
    throw(ArgumentError("arrays of type $(typeof(A)) can't be indexed with the indices of " *
                        "several neighbors (`SIMDIndex`). " *
                        "Define a method of `getindex` for `SIMDIndex`."))
end

# Make `checkbounds` work with `SIMDIndex` as index.
@inline function Base.checkindex(::Type{Bool}, inds::AbstractUnitRange,
                                 neighbor::SIMDIndex)
    return checkindex_simdindex(inds, neighbor)
end

# Resolve ambiguity with `checkindex(::Type{Bool}, ::IdentityUnitRange, ::Real)` in Base.
@inline function Base.checkindex(::Type{Bool}, inds::Base.IdentityUnitRange,
                                 neighbor::SIMDIndex)
    return checkindex_simdindex(inds.indices, neighbor)
end

@inline function checkindex_simdindex(inds, neighbor::SIMDRange{N}) where {N}
    return first(inds) <= neighbor.first && neighbor.first + N - 1 <= last(inds)
end

@inline function checkindex_simdindex(inds, neighbor::SIMDIndex)
    i = index_vec(neighbor)
    return all((i >= first(inds)) & (i <= last(inds)))
end

"""
    unsafe_load_simdreal(ptr::Ptr{T}, neighbor::SIMDIndex)

Load the values at `ptr + sizeof(T) * (i - 1)` for all indices `i` of `neighbor`
as [`SIMDReal`](@ref) without bounds checks.
"""
@inline function unsafe_load_simdreal(ptr::Ptr{T}, neighbor::SIMDRange{N}) where {N, T}
    return SIMDReal(vload(Vec{N, T}, ptr + sizeof(T) * (neighbor.first - 1)))
end

# Neighbors that are not contiguous are gathered.
@inline function unsafe_load_simdreal(ptr, neighbor::SIMDIndex)
    return unsafe_gather_simdreal(ptr, 1, neighbor)
end

@inline function unsafe_load_simdreal(a::AbstractVector, neighbor::SIMDIndex)
    return GC.@preserve a unsafe_load_simdreal(pointer(a), neighbor)
end

@inline function unsafe_load_simdreal(a::AbstractVector, neighbor::SIMDInt)
    return SIMDReal(@inbounds gather_int32(a, neighbor.data))
end

# TODO remove once https://github.com/eschnett/SIMD.jl/pull/192 is merged
# and use `vgather` instead, which has the same arguments.
#
# `vgather(a, indices)` without bounds checks, but with gather instructions with 32-bit
# indices (e.g. `vgatherdpd` on x86). With 64-bit indices, the WCSPH interaction with dense
# lists is about 11% slower on an Intel Xeon w9-3475X (200^3 particles, 36 threads).
@inline function gather_int32(a, indices::Vec{N, Int32}) where {N}
    # The indices start at one
    offsets = convert(Vec{N, Int}, indices) - 1
    return GC.@preserve a vgather(Vec(getelementptr(pointer(a), offsets.data)))
end

# Pointers to the elements `i` (starting at 0) of an array of `T` starting at `ptr`.
# Only the size of the element type is relevant here, so we can always use integers.
# The conversions in the first and third line are only needed for Julia <=1.11, where `Ptr`
# is passed as an integer. For Julia >=1.12, they do nothing.
@generated function getelementptr(ptr::Ptr{T}, i::NTuple{N, VecElement{Int}}) where {T, N}
    type = "i$(8 * sizeof(T))"
    if VERSION >= v"1.12-DEV"
        arg, argtoptr, ptrtoarg = "ptr", "bitcast", "bitcast"
    else
        arg, argtoptr, ptrtoarg = "i$(Sys.WORD_SIZE)", "inttoptr", "ptrtoint"
    end
    ir = """
        %ptr = $argtoptr $arg %0 to $type*
        %ptrs = getelementptr $type, $type* %ptr, <$N x i$(Sys.WORD_SIZE)> %1
        %res = $ptrtoarg <$N x $type*> %ptrs to <$N x $arg>
        ret <$N x $arg> %res
        """

    return quote
        $(Expr(:meta, :inline))
        Base.llvmcall($ir, NTuple{$N, VecElement{Ptr{$T}}},
                      Tuple{Ptr{$T}, NTuple{$N, VecElement{Int}}}, ptr, i)
    end
end

"""
    unsafe_gather_simdreal(ptr::Ptr{T}, stride, neighbor::SIMDIndex)

Load the values at `ptr + sizeof(T) * stride * (i - 1)` for all indices `i` of `neighbor`
as [`SIMDReal`](@ref) with a SIMD gather and without bounds checks.
"""
@inline function unsafe_gather_simdreal(ptr::Ptr{T}, stride, neighbor) where {T}
    offsets = (index_vec(neighbor) - 1) * (sizeof(T) * stride)
    return SIMDReal(vgather(ptr + offsets))
end

# ==========================================================================================
# `getindex` for `SIMDIndex`
# ==========================================================================================
# Arrays that are stored in memory (`DenseArray`s), like `Array`s and the `PtrArray`s
# of StrideArraysCore.jl. For `Array`s, all strides of 1 are known at compile time.
# Linear indexing is only supported for vectors.
@propagate_inbounds function Base.getindex(A::DenseVector{<:SIMDScalar},
                                           neighbor::SIMDIndex)
    @boundscheck checkbounds(A, neighbor)

    # Rows of `PtrArray`s are `PtrArray`s with a stride.
    if stride(A, 1) != 1
        return GC.@preserve A unsafe_gather_simdreal(pointer(A), Int(stride(A, 1)),
                                                     neighbor)
    end

    return unsafe_load_simdreal(A, neighbor)
end

@propagate_inbounds function Base.getindex(A::DenseMatrix{<:SIMDScalar}, i::Int,
                                           neighbor::SIMDIndex)
    @boundscheck checkbounds(A, i, neighbor)
    ptr = pointer(A) + sizeof(eltype(A)) * stride(A, 1) * (i - 1)

    return GC.@preserve A unsafe_gather_simdreal(ptr, Int(stride(A, 2)), neighbor)
end

@propagate_inbounds function Base.getindex(A::DenseMatrix{<:SIMDScalar},
                                           neighbor::SIMDIndex, j::Int)
    @boundscheck checkbounds(A, neighbor, j)

    # Columns of `PtrArray`s can have a stride.
    if stride(A, 1) != 1
        ptr = pointer(A) + sizeof(eltype(A)) * stride(A, 2) * (j - 1)
        return GC.@preserve A unsafe_gather_simdreal(ptr, Int(stride(A, 1)), neighbor)
    end

    return unsafe_load_simdreal(@inbounds(view(A, :, j)), neighbor)
end

@propagate_inbounds function Base.getindex(A::DenseArray{<:SIMDScalar, 3}, i::Int, j::Int,
                                           neighbor::SIMDIndex)
    @boundscheck checkbounds(A, i, j, neighbor)
    offset = stride(A, 1) * (i - 1) + stride(A, 2) * (j - 1)
    ptr = pointer(A) + sizeof(eltype(A)) * offset

    return GC.@preserve A unsafe_gather_simdreal(ptr, Int(stride(A, 3)), neighbor)
end

# Structure-of-arrays layout: the transpose of an `n × K` matrix.
# `A[i, neighbor]` becomes `parent(A)[neighbor, i]`.
@propagate_inbounds function Base.getindex(A::PermutedDimsArray{<:SIMDScalar, 2, (2, 1)},
                                           i::Int, neighbor::SIMDIndex)
    @boundscheck checkbounds(A, i, neighbor)
    return @inbounds parent(A)[neighbor, i]
end

# Views of a range of rows of a matrix, like `view(v, 1:n, :)`.
@propagate_inbounds function Base.getindex(A::SubArray{<:Any, 2, <:AbstractMatrix,
                                                       <:Tuple{AbstractUnitRange{Int},
                                                               Base.Slice}},
                                           i::Int, neighbor::SIMDIndex)
    @boundscheck checkbounds(A, i, neighbor)
    return @inbounds parent(A)[A.indices[1][i], neighbor]
end

# Views of one row of a matrix, like `view(v, size(v, 1), :)`.
@propagate_inbounds function Base.getindex(A::SubArray{<:Any, 1, <:AbstractMatrix,
                                                       <:Tuple{Int, Base.Slice}},
                                           neighbor::SIMDIndex)
    @boundscheck checkbounds(A, neighbor)
    return @inbounds parent(A)[A.indices[1], neighbor]
end
