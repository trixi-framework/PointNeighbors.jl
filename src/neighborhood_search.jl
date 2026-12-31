abstract type AbstractNeighborhoodSearch end

@inline search_radius(search::AbstractNeighborhoodSearch) = search.search_radius
@inline Base.eltype(search::AbstractNeighborhoodSearch) = eltype(search_radius(search))

"""
    supports_inactive_points(search::AbstractNeighborhoodSearch)

Returns `true` if this neighborhood search (including its configuration, such as the
update strategy) supports ignoring points in `y` via the keyword argument `eachindex_y`
of [`initialize!`](@ref) and [`update!`](@ref).
Otherwise, passing an `eachindex_y` that is not `axes(y, 2)` throws an error.
"""
function supports_inactive_points(::AbstractNeighborhoodSearch)
    error("`supports_inactive_points` not implemented for this neighborhood search.")
end

# Throw an error if `eachindex_y` excludes points, but the NHS doesn't support this.
@inline function check_inactive_points(search, y, eachindex_y)
    if !supports_inactive_points(search) && eachindex_y != axes(y, 2)
        error("this neighborhood search/update strategy does not support inactive points")
    end
end

"""
    supports_infinite_domain(search::AbstractNeighborhoodSearch)

Returns `true` if this neighborhood search works for points anywhere in space, without
the need to specify a bounded domain (as opposed to, for example,
a [`GridNeighborhoodSearch`](@ref) with a [`FullGridCellList`](@ref),
which requires all points to be inside a bounding box).
This is the case for example for the [`GridNeighborhoodSearch`](@ref)
with a [`DictionaryCellList`](@ref) or [`SpatialHashingCellList`](@ref).
"""
function supports_infinite_domain(::AbstractNeighborhoodSearch)
    error("`supports_infinite_domain` not implemented for this neighborhood search.")
end

"""
    requires_update(search::AbstractNeighborhoodSearch)

Returns a tuple `(x_changed, y_changed)` indicating if this type of neighborhood search
requires an update when the coordinates of the points in `x` or `y` change.
"""
function requires_update(::AbstractNeighborhoodSearch)
    error("`requires_update` not implemented for this neighborhood search.")
end

"""
    sorts_points(search::AbstractNeighborhoodSearch)

Returns `true` if this neighborhood search sorts the points in `y` in every
[`initialize!`](@ref) and [`update!`](@ref), so that the points have to be reordered
with [`point_permutation`](@ref) before the neighborhood search can be used.
Currently, this is only the case for a [`SortingGridNeighborhoodSearch`](@ref).
"""
sorts_points(::AbstractNeighborhoodSearch) = false

"""
    point_permutation(search::AbstractNeighborhoodSearch)

Return a permutation `perm` of the points in `y` (the second coordinate array passed to
[`initialize!`](@ref) and [`update!`](@ref)) with which `y` has to be reordered before the
neighborhood search can be used, that is, the neighbor coordinates must be `y[:, perm]`
when passed to functions like [`foreach_point_neighbor`](@ref) or [`foreach_point`](@ref).
`perm[i]` is the index in `y` (as passed to the last `initialize!` or `update!`)
of the point at position `i` after sorting.
The neighbor indices passed to the neighbor loops are positions in the sorted order,
so neighbor data must be reordered with `perm` as well, or accessed with `perm[neighbor]`.
The inactive points, which are not in `eachindex_y`, are sorted to the end
in increasing order.

This is only supported when [`sorts_points`](@ref) returns `true`.
The permutation is overwritten in the next `update!` and has to be applied again
after every `update!`.
"""
function point_permutation(::AbstractNeighborhoodSearch)
    error("`point_permutation` is not supported for this neighborhood search")
end

"""
    initialize!(search::AbstractNeighborhoodSearch, x, y;
                parallelization_backend = default_backend(x),
                eachindex_y = axes(y, 2))

Initialize a neighborhood search with the two coordinate arrays `x` and `y`.

In general, the purpose of a neighborhood search is to find for one point in `x`
all points in `y` whose distances to that point are smaller than the search radius.
`x` and `y` are expected to be matrices, where the `i`-th column contains the coordinates
of point `i`. Note that `x` and `y` can be identical.

If the neighborhood search type supports parallelization, the keyword argument
`parallelization_backend` can be used to specify a parallelization backend.
See [`@threaded`](@ref) for a list of available backends.

Optionally, when points in `y` are to be ignored, the keyword argument `eachindex_y` can be
passed to specify the indices of the points in `y` that are to be used.

See also [`update!`](@ref).
"""
@inline function initialize!(search::AbstractNeighborhoodSearch, x, y;
                             parallelization_backend = default_backend(x),
                             eachindex_y = axes(y, 2))
    return search
end

"""
    update!(search::AbstractNeighborhoodSearch, x, y; points_moving = (true, true),
            parallelization_backend = default_backend(x),
            eachindex_y = axes(y, 2))

Update an already initialized neighborhood search with the two coordinate arrays `x` and `y`.

Like [`initialize!`](@ref), but potentially reusing the existing data structures
of the already initialized neighborhood search.
When the points only moved a small distance since the last `update!` or `initialize!`,
this can be significantly faster than `initialize!`.

Not all implementations support incremental updates.
If incremental updates are not possible for an implementation, `update!` will fall back
to a regular `initialize!`.

Some neighborhood searches might not need to update when only `x` changed since the last
`update!` or `initialize!` and `y` did not change. Pass `points_moving = (true, false)`
in this case to avoid unnecessary updates.
The first flag in `points_moving` indicates if points in `x` are moving.
The second flag indicates if points in `y` are moving.

If the neighborhood search type supports parallelization, the keyword argument
`parallelization_backend` can be used to specify a parallelization backend.
See [`@threaded`](@ref) for a list of available backends.

Optionally, when points in `y` are to be ignored, the keyword argument `eachindex_y` can be
passed to specify the indices of the points in `y` that are to be used.

See also [`initialize!`](@ref).
"""
@inline function update!(search::AbstractNeighborhoodSearch, x, y;
                         points_moving = (true, true),
                         parallelization_backend = default_backend(x),
                         eachindex_y = axes(y, 2))
    return search
end

"""
    copy_neighborhood_search(search::AbstractNeighborhoodSearch, search_radius,
                             n_points_system, n_points_neighbor;
                             eachpoint = 1:n_points_neighbor)

Create a new **uninitialized** neighborhood search of the same type and with the same
configuration options as `search`, but with a different search radius and point-set sizes.

`n_points_system` and `n_points_neighbor` are the numbers of points in the first (query)
and second (neighbor) coordinate arrays passed to [`initialize!`](@ref), respectively.

For [`TrivialNeighborhoodSearch`](@ref), `eachpoint` is an iterator over the indices of
the neighbor coordinate array to visit. It defaults to `1:n_points_neighbor`.

This is useful when a simulation code requires multiple neighborhood searches of the same
kind. One can then just pass an empty neighborhood search as a template and use
this function inside the simulation code to generate similar neighborhood searches with
different search radii and different numbers of points.
```jldoctest; filter = r"GridNeighborhoodSearch{2,.*"
# Template
nhs = GridNeighborhoodSearch{2}()

# Inside the simulation code, generate similar neighborhood searches
nhs1 = copy_neighborhood_search(nhs, 1.0, 100, 200)

# output
GridNeighborhoodSearch{2, Float64, ...}(...)
```
"""
@inline function copy_neighborhood_search(search::AbstractNeighborhoodSearch,
                                          search_radius, n_points_system, n_points_neighbor;
                                          eachpoint = 1:n_points_neighbor)
    return nothing
end

# TODO deprecated, remove in a future release
@inline function copy_neighborhood_search(search::AbstractNeighborhoodSearch,
                                          search_radius, n_points; eachpoint = 1:n_points)
    Base.depwarn("`copy_neighborhood_search(search, search_radius, n_points)` is deprecated. " *
                 "Pass the query and neighbor point counts as separate arguments.",
                 :copy_neighborhood_search)
    return copy_neighborhood_search(search, search_radius, n_points, n_points; eachpoint)
end

@inline function freeze_neighborhood_search(search::AbstractNeighborhoodSearch)
    # Indicate that the neighborhood search is static and will not be updated anymore.
    # Some implementations might use this to strip unnecessary data structures for updating.
    # Notably, this is used for the `PrecomputedNeighborhoodSearch` to strip a potentially
    # not GPU-compatible inner neighborhood search that is used only for initialization.
    return search
end

"""
    PeriodicBox(; min_corner, max_corner)

Define a rectangular (axis-aligned) periodic domain.

# Keywords
- `min_corner`: Coordinates of the domain corner in negative coordinate directions.
- `max_corner`: Coordinates of the domain corner in positive coordinate directions.
"""
struct PeriodicBox{NDIMS, ELTYPE}
    min_corner :: SVector{NDIMS, ELTYPE}
    max_corner :: SVector{NDIMS, ELTYPE}
    size       :: SVector{NDIMS, ELTYPE}

    function PeriodicBox(; min_corner, max_corner)
        min_corner_ = SVector(Tuple(min_corner))
        max_corner_ = SVector(Tuple(max_corner))

        new{length(min_corner), eltype(min_corner)}(min_corner_, max_corner_,
                                                    max_corner_ - min_corner_)
    end
end

@inline Base.eltype(::PeriodicBox{<:Any, ELTYPE}) where {ELTYPE} = ELTYPE

"""
    foreach_point_neighbor(f, system_coords, neighbor_coords, neighborhood_search;
                           parallelization_backend = default_backend(system_coords),
                           points = axes(system_coords, 2))

Loop for each point in `system_coords` over all points in `neighbor_coords` whose distances
to that point are smaller than the search radius and execute the function `f(i, j, pos_diff, d)`,
where
- `i` is the column index of the point in `system_coords`,
- `j` the column index of the neighbor in `neighbor_coords`,
- `pos_diff` the vector ``x - y`` where ``x`` denotes the coordinates of the point
  (`system_coords[:, i]`) and ``y`` the coordinates of the neighbor (`neighbor_coords[:, j]`),
- `d` the distance between `x` and `y`.

Note that `system_coords` and `neighbor_coords` can be identical.

!!! warning
    The `neighborhood_search` must have been initialized or updated with `system_coords`
    as first coordinate array and `neighbor_coords` as second coordinate array.
    For some implementations, this requirement can be relaxed; see [`requires_update`](@ref).

# Arguments
- `f`: The function explained above.
- `system_coords`: A matrix where the `i`-th column contains the coordinates of point `i`.
- `neighbor_coords`: A matrix where the `j`-th column contains the coordinates of point `j`.
- `neighborhood_search`: A neighborhood search initialized or updated with `system_coords`
                         as first coordinate array and `neighbor_coords` as second
                         coordinate array.

# Keywords
- `points`: Loop over these point indices. By default all columns of `system_coords`.
- `parallelization_backend`: Run the outer loop over `points` in parallel with the
                             specified backend. By default, the backend is selected
                             automatically based on the type of `system_coords`.
                             See [`@threaded`](@ref) for a list of available backends.

See also [`foreach_point_neighbor_unsafe`](@ref), [`initialize!`](@ref), [`update!`](@ref).
"""
function foreach_point_neighbor(f::T, system_coords, neighbor_coords, neighborhood_search;
                                parallelization_backend::ParallelizationBackend = default_backend(system_coords),
                                points = axes(system_coords, 2)) where {T}
    # The type annotation above is to make Julia specialize on the type of the function.
    # Otherwise, unspecialized code will cause a lot of allocations
    # and heavily impact performance.
    # See https://docs.julialang.org/en/v1/manual/performance-tips/#Be-aware-of-when-Julia-avoids-specializing

    # Explicit bounds check before the hot loop (or GPU kernel)
    @boundscheck checkbounds(system_coords, ndims(neighborhood_search), points)

    @threaded parallelization_backend for point in points
        # Now we can safely assume that `point` is inbounds
        @inbounds foreach_neighbor(f, system_coords, neighbor_coords,
                                   neighborhood_search, point)
    end

    return nothing
end

"""
    foreach_point_neighbor_unsafe(f, system_coords, neighbor_coords, neighborhood_search;
                                  parallelization_backend = default_backend(system_coords),
                                  points = axes(system_coords, 2))

Like [`foreach_point_neighbor`](@ref), but skips **all** bounds checks inside the
threaded loop or GPU kernel.
See [`foreach_neighbor_unsafe`](@ref) for more details on which bounds checks are skipped.

!!! warning
    The `neighborhood_search` must have been initialized or updated with `system_coords`
    as first coordinate array and `neighbor_coords` as second coordinate array.
    For some implementations, this requirement can be relaxed; see [`requires_update`](@ref).

!!! warning
    Use this only when `neighborhood_search` is known to be initialized correctly for
    `system_coords` and `neighbor_coords`.
"""
function foreach_point_neighbor_unsafe(f::T, system_coords, neighbor_coords,
                                       neighborhood_search;
                                       parallelization_backend::ParallelizationBackend = default_backend(system_coords),
                                       points = axes(system_coords, 2)) where {T}
    # Explicit bounds check before the hot loop (or GPU kernel)
    @boundscheck checkbounds(system_coords, ndims(neighborhood_search), points)

    @threaded parallelization_backend for point in points
        foreach_neighbor_unsafe(f, system_coords, neighbor_coords,
                                neighborhood_search, point)
    end

    return nothing
end

"""
    foreach_point(f, system_coords, neighbor_coords, neighborhood_search;
                  parallelization_backend = default_backend(system_coords),
                  points = axes(system_coords, 2), simd = Val(false))

Loop over all `points` and execute `f(i, neighbors)` for each point `i`, where `neighbors`
is an object that can be passed to [`mapreduce_neighbor`](@ref) to loop over all neighbors
of `i` in `neighbor_coords`.
The type of `neighbors` is an implementation detail, and `neighbors` is only valid
inside of `f`.

This is a more flexible version of [`foreach_point_neighbor`](@ref), which allows loading
the data of point `i` only once and writing the result of the neighbor loop only once
per point:
```jldoctest; output = false, setup = :(system_coords = neighbor_coords = rand(2, 10); data = rand(10); result = zeros(10); nhs = GridNeighborhoodSearch{2}(search_radius = 0.1, n_points = 10); initialize!(nhs, system_coords, neighbor_coords))
foreach_point(system_coords, neighbor_coords, nhs) do i, neighbors
    data_i = data[i]
    result_i = mapreduce_neighbor(+, neighbors; init = 0.0) do i, j, pos_diff, distance
        return data_i * data[j] * distance
    end
    result[i] = result_i
end

# output
```

!!! warning
    The `neighborhood_search` must have been initialized or updated with `system_coords`
    as first coordinate array and `neighbor_coords` as second coordinate array.
    For some implementations, this requirement can be relaxed; see [`requires_update`](@ref).

# Arguments
- `f`: The function explained above.
- `system_coords`: A matrix where the `i`-th column contains the coordinates of point `i`.
- `neighbor_coords`: A matrix where the `j`-th column contains the coordinates of point `j`.
- `neighborhood_search`: A neighborhood search initialized or updated with `system_coords`
                         as first coordinate array and `neighbor_coords` as second
                         coordinate array.

# Keywords
- `points`: Loop over these point indices. By default all columns of `system_coords`.
- `parallelization_backend`: Run the outer loop over `points` in parallel with the
                             specified backend. By default, the backend is selected
                             automatically based on the type of `system_coords`.
                             See [`@threaded`](@ref) for a list of available backends.
- `simd = Val(false)`: Pass `Val(true)` to allow a SIMD-vectorized neighbor loop.
                       The loop is selected with the `simd_loop` keyword of the
                       neighborhood search (see [`AbstractSIMDLoop`](@ref)).
                       SIMD-vectorized loops are only available on CPUs for a
                       pair of point sets of a [`CombinedGridNeighborhoodSearch`](@ref)
                       (see [`grid_nhs_pair`](@ref)) of
                       [`SortingGridNeighborhoodSearch`](@ref)es without periodicity.
                       Otherwise, the regular scalar neighbor loop is used.
                       When the SIMD-vectorized loop is used, all points in `points`
                       must be stored in the cell list of the system points, i.e.,
                       `eachindex_y` of the last [`initialize!`](@ref) or
                       [`update!`](@ref) of this cell list must contain all points in
                       `points`. Otherwise, an error is thrown.
                       With SIMD vectorization, the function passed to
                       [`mapreduce_neighbor`](@ref) is then called
                       once for several neighbors, with `PointNeighbors.SIMDReal` instead of
                       real numbers and `PointNeighbors.SIMDIndex` instead of the
                       neighbor index. Therefore, it must be generic over `Real` and
                       must not contain branches that depend on the neighbor.
                       See [`PointNeighbors.SIMDReal`](@ref) and
                       [`PointNeighbors.SIMDIndex`](@ref) for more information.
                       This function is also evaluated for points that are not
                       neighbors, and the results are discarded.
                       Therefore, it must not have side effects and must not
                       throw for any pair of points.
                       `init` must be the identity element of `op`.

See also [`foreach_point_unsafe`](@ref), [`initialize!`](@ref), [`update!`](@ref).
"""
function foreach_point(f::T, system_coords, neighbor_coords, neighborhood_search;
                       parallelization_backend::ParallelizationBackend = default_backend(system_coords),
                       points = axes(system_coords, 2), simd = Val(false)) where {T}
    # See the comment in `foreach_point_neighbor` for why `f::T` is needed.

    # Explicit bounds check before the hot loop (or GPU kernel).
    @boundscheck checkbounds(system_coords, ndims(neighborhood_search), points)

    loop = select_simd_loop(simd, neighborhood_search, parallelization_backend)
    foreach_point_inner(f, system_coords, neighbor_coords, neighborhood_search,
                        parallelization_backend, points, Val(true), loop)
end

"""
    foreach_point_unsafe(f, system_coords, neighbor_coords, neighborhood_search;
                         parallelization_backend = default_backend(system_coords),
                         points = axes(system_coords, 2), simd = Val(false))

Like [`foreach_point`](@ref), but the neighbor loops of [`mapreduce_neighbor`](@ref)
skip **all** bounds checks.
See [`foreach_neighbor_unsafe`](@ref) for more details on which bounds checks are skipped.

!!! warning
    The `neighborhood_search` must have been initialized or updated with `system_coords`
    as first coordinate array and `neighbor_coords` as second coordinate array.
    For some implementations, this requirement can be relaxed; see [`requires_update`](@ref).

!!! warning
    Use this only when `neighborhood_search` is known to be initialized correctly for
    `system_coords` and `neighbor_coords`.
"""
function foreach_point_unsafe(f::T, system_coords, neighbor_coords, neighborhood_search;
                              parallelization_backend::ParallelizationBackend = default_backend(system_coords),
                              points = axes(system_coords, 2), simd = Val(false)) where {T}
    # See the comment in `foreach_point_neighbor` for why `f::T` is needed.

    # Explicit bounds check before the hot loop (or GPU kernel).
    @boundscheck checkbounds(system_coords, ndims(neighborhood_search), points)

    loop = select_simd_loop(simd, neighborhood_search, parallelization_backend)
    foreach_point_inner(f, system_coords, neighbor_coords, neighborhood_search,
                        parallelization_backend, points, Val(false), loop)
end

# Handle to query the neighbors of a single point, as passed to the function `f`
# in `foreach_point`. This does not store the neighbors, so it is only valid inside of `f`.
# `SAFE` determines whether the neighbor loop in `mapreduce_neighbor` performs bounds checks.
# `LOOP` is the type of the loop (see `AbstractSIMDLoop`) that `mapreduce_neighbor` uses:
# `NoSIMDLoop` for the regular scalar neighbor loop or `NaiveSIMDLoop`.
struct NeighborsOfPoint{SAFE, LOOP, NC, NHS, P, PC}
    neighbor_coords     :: NC
    neighborhood_search :: NHS
    point               :: P
    point_coords        :: PC

    function NeighborsOfPoint{SAFE, LOOP}(neighbor_coords, neighborhood_search,
                                          point, point_coords) where {SAFE, LOOP}
        new{SAFE, LOOP, typeof(neighbor_coords), typeof(neighborhood_search),
            typeof(point), typeof(point_coords)}(neighbor_coords, neighborhood_search,
                                                 point, point_coords)
    end
end

# Generic version, which loops over all points and calls `f(point, neighbors)`.
# Neighborhood searches specialize this function for the SIMD loops that they implement
# (see `select_simd_loop`).
# Specializations must call `f(point, neighbors)` exactly once for each point in `points`,
# with an object `neighbors` that supports `mapreduce_neighbor(f, op, neighbors; init)`.
# If `SAFE` is `true`, all accesses except for the coordinates of `points` (which have
# already been bounds checked) must be bounds checked.
@inline function foreach_point_inner(f, system_coords, neighbor_coords,
                                     neighborhood_search, parallelization_backend,
                                     points, ::Val{SAFE}, simd_loop) where {SAFE}
    @threaded parallelization_backend for point in points
        # `points` has been bounds checked in `foreach_point`.
        point_coords = @inbounds extract_svector(system_coords,
                                                 Val(ndims(neighborhood_search)), point)
        neighbors = NeighborsOfPoint{SAFE, NoSIMDLoop}(neighbor_coords, neighborhood_search,
                                                       point, point_coords)

        @inline f(point, neighbors)
    end

    return nothing
end

"""
    mapreduce_neighbor(f, op, neighbors; init)

Apply `f(i, j, pos_diff, d)` to every neighbor `j` of point `i` and reduce the results with
the binary operator `op`, analogous to `mapreduce(f, op, collection)`, where
`pos_diff` is the vector from neighbor to point and `d` is the distance.
`neighbors` is the object passed to the function in [`foreach_point`](@ref)
or [`foreach_point_unsafe`](@ref) and must not be used outside of this function.
The neighbors are always determined with the search radius of the neighborhood search.

The keyword argument `init` is required and must be the identity element of `op`,
since it might be used multiple times in the reduction.

This function checks that `op(init, init) == init` and performs bounds checks, even when
called with `@inbounds`, if `neighbors` was provided by [`foreach_point`](@ref).
It skips the check of `init` and **all** bounds checks if `neighbors` was provided by
[`foreach_point_unsafe`](@ref).
See [`foreach_neighbor_unsafe`](@ref) for more details on which bounds checks are skipped.
"""
@inline function mapreduce_neighbor(f, op, neighbors::NeighborsOfPoint{true, NoSIMDLoop};
                                    init)
    (; neighbor_coords, neighborhood_search, point, point_coords) = neighbors

    check_init(op, init)

    # No `@inbounds` here, so all bounds checks in the neighbor loop are performed.
    mapreduce_neighbor_inner(f, op, neighbor_coords, neighborhood_search, point,
                             point_coords, search_radius(neighborhood_search), init)
end

@inline function mapreduce_neighbor(f, op, neighbors::NeighborsOfPoint{false, NoSIMDLoop};
                                    init)
    (; neighbor_coords, neighborhood_search, point, point_coords) = neighbors

    @inbounds mapreduce_neighbor_inner(f, op, neighbor_coords, neighborhood_search, point,
                                       point_coords, search_radius(neighborhood_search),
                                       init)
end

# Check that using `init` multiple times in the reduction (for example, once per SIMD lane)
# gives the same result as using it only once.
@inline function check_init(op, init)
    if !(op(init, init) == init)
        # Note that we cannot interpolate values into the error message or concatenate
        # strings because this might be called from within a GPU kernel.
        error("`init` must be the identity element of `op`")
    end
end

"""
    foreach_neighbor(f, system_coords, neighbor_coords,
                     neighborhood_search::AbstractNeighborhoodSearch, point;
                     search_radius = search_radius(neighborhood_search))

Loop over all neighbors of `point` and execute `f(i, j, pos_diff, d)` for every
neighbor within `search_radius`, where `i` is `point`, `j` is the neighbor index,
`pos_diff` is the vector from neighbor to point, and `d` is the distance.

The keyword argument `search_radius` selects the search radius for this query.
It defaults to the radius stored in the neighborhood search.
The query radius must not exceed the stored radius of the neighborhood search, except with
[`TrivialNeighborhoodSearch`](@ref), which searches all points.
[`PrecomputedNeighborhoodSearch`](@ref) requires a matching radius, since its neighbor lists
are used without filtering by the query radius for performance reasons.

This method performs bounds checks, even when called with `@inbounds`.
`@inbounds` only skips the bounds check for loading the coordinates of `point`
from `system_coords` and the check that `search_radius` does not exceed the search radius
of the neighborhood search.
See [`foreach_neighbor_unsafe`](@ref) for a version that skips all bounds checks.
"""
@propagate_inbounds function foreach_neighbor(f, system_coords, neighbor_coords,
                                              neighborhood_search::AbstractNeighborhoodSearch,
                                              point;
                                              search_radius = search_radius(neighborhood_search))
    # Due to https://github.com/JuliaLang/julia/issues/30411, we cannot just remove
    # a `@boundscheck` by calling this function with `@inbounds` because it has a kwarg.
    # We have to use `@propagate_inbounds`, which will also remove boundschecks
    # in the neighbor loop, which is not safe (that's what `foreach_neighbor_unsafe` is for).
    # To avoid this, we have to use a function barrier to disable the `@inbounds` again.
    search_radius_ = convert(eltype(neighborhood_search), search_radius)
    point_coords = extract_svector(system_coords, Val(ndims(neighborhood_search)), point)
    @boundscheck check_search_radius(neighborhood_search, search_radius_)

    foreach_neighbor(f, neighbor_coords, neighborhood_search,
                     point, point_coords, search_radius_)
end

# Check that the query radius passed to `foreach_neighbor` or `mapreduce_neighbor`
# is supported by this neighborhood search.
@inline function check_search_radius(neighborhood_search::AbstractNeighborhoodSearch,
                                     query_radius)
    # Neighbors outside of the search radius of the neighborhood search
    # (and therefore outside of the neighboring cells) might be missed.
    # This check also fails for negative query radii and NaN.
    if !(zero(query_radius) <= query_radius <= search_radius(neighborhood_search))
        # Note that we cannot interpolate values into the error message or concatenate
        # strings because this might be called from within a GPU kernel.
        error("query `search_radius` must not exceed the search radius of the neighborhood search")
    end

    return nothing
end

@inline foreach_neighbor_op(::Any, ::Any) = nothing

# This is a function barrier to prevent the `@inbounds` in `foreach_neighbor`
# from propagating into the neighbor loop, which is not safe.
@inline function foreach_neighbor(f, neighbor_coords,
                                  neighborhood_search::AbstractNeighborhoodSearch,
                                  point, point_coords, search_radius)
    mapreduce_neighbor_inner(f, foreach_neighbor_op,
                             neighbor_coords, neighborhood_search,
                             point, point_coords, search_radius, nothing)
    return nothing
end

"""
    foreach_neighbor_unsafe(f, system_coords, neighbor_coords,
                            neighborhood_search::AbstractNeighborhoodSearch, point;
                            search_radius = search_radius(neighborhood_search))

Like [`foreach_neighbor`](@ref), but skips **all** bounds checks.

`foreach_neighbor` performs the following bounds checks that are skipped here:
- Check that the query radius satisfies the restrictions in [`foreach_neighbor`](@ref).
  An unsupported radius can silently produce incorrect neighbors here.
- Check if `point` is in bounds of `system_coords`. This check and query-radius validation
  are the only checks skipped when calling `foreach_neighbor` with `@inbounds`.
  This check is safe to skip when `point` is guaranteed to be in bounds of `system_coords`.
- Check if the neighbors of `point` are in bounds of `neighbor_coords`.
  This is not safe to skip when the neighborhood search was not initialized correctly;
  for example when initialized with coordinate arrays of different sizes than the ones
  passed to this function or when the internal data structures have been tampered with.
  In this case, the cell lists (for [`GridNeighborhoodSearch`](@ref)) or neighbor lists
  (for [`PrecomputedNeighborhoodSearch`](@ref)) might contain indices that are out of
  bounds for `neighbor_coords`.
- With `GridNeighborhoodSearch` and [`FullGridCellList`](@ref), check if the neighboring
  cells are in bounds of the grid. Again, this is not safe to skip when the neighborhood
  search might not have been initialized correctly.
- With `PrecomputedNeighborhoodSearch`, verify that `point` is in bounds of the neighbor lists.
  Skipping this is unsafe if the neighborhood search was not initialized correctly.

Note that all these bounds checks are safe to skip if
- `point` is guaranteed to be in bounds of `system_coords`,
- the query `search_radius` does not exceed the search radius of the neighborhood search
  (and equals it for `PrecomputedNeighborhoodSearch`),
- the neighborhood search was initialized correctly with `system_coords`
  and `neighbor_coords` and has not been tampered with since then.

!!! warning
    Use this only when `point` is known to be in bounds of `system_coords`,
    when the query `search_radius` does not exceed the search radius of the neighborhood
    search (and equals it for [`PrecomputedNeighborhoodSearch`](@ref)),
    and when `neighborhood_search` is known to be initialized correctly for
    `system_coords` and `neighbor_coords`.
"""
@inline function foreach_neighbor_unsafe(f, system_coords, neighbor_coords,
                                         neighborhood_search::AbstractNeighborhoodSearch,
                                         point;
                                         search_radius = search_radius(neighborhood_search))
    search_radius_ = convert(eltype(neighborhood_search), search_radius)
    point_coords = @inbounds extract_svector(system_coords, Val(ndims(neighborhood_search)),
                                             point)

    @inbounds mapreduce_neighbor_inner(f, foreach_neighbor_op,
                                       neighbor_coords, neighborhood_search,
                                       point, point_coords, search_radius_, nothing)
    return nothing
end

"""
    mapreduce_neighbor(f, op, system_coords, neighbor_coords,
                       neighborhood_search::AbstractNeighborhoodSearch, point;
                       init, search_radius = search_radius(neighborhood_search))

Apply `f(i, j, pos_diff, d)` to every neighbor of `point` and reduce the results with
the binary operator `op`, analogous to `mapreduce(f, op, collection)`.
Here, `i` is `point`, `j` is the neighbor index, `pos_diff` is the vector from neighbor
to point, and `d` is the distance.

The keyword argument `init` is required. It provides the starting value for
the reduction. Choose `init` so that combining it with the first mapped neighbor value
using `op` gives the desired result, typically the identity element of `op`.

The keyword argument `search_radius` selects the search radius for this query.
It defaults to the radius stored in the neighborhood search.
See [`foreach_neighbor`](@ref) for restrictions on the `search_radius`.

This method performs the same bounds checks as [`foreach_neighbor`](@ref).
See [`mapreduce_neighbor_unsafe`](@ref) for a version that skips all bounds checks.
"""
@propagate_inbounds function mapreduce_neighbor(f, op, system_coords, neighbor_coords,
                                                neighborhood_search::AbstractNeighborhoodSearch,
                                                point; init,
                                                search_radius = search_radius(neighborhood_search))
    search_radius_ = convert(eltype(neighborhood_search), search_radius)
    point_coords = extract_svector(system_coords, Val(ndims(neighborhood_search)), point)
    @boundscheck check_search_radius(neighborhood_search, search_radius_)

    mapreduce_neighbor(f, op, neighbor_coords, neighborhood_search,
                       point, point_coords, search_radius_, init)
end

# This is a function barrier to prevent the `@inbounds` in `mapreduce_neighbor`
# from propagating into the neighbor loop, which is not safe.
@inline function mapreduce_neighbor(f, op, neighbor_coords,
                                    neighborhood_search::AbstractNeighborhoodSearch,
                                    point, point_coords, search_radius, init)
    mapreduce_neighbor_inner(f, op, neighbor_coords, neighborhood_search,
                             point, point_coords, search_radius, init)
end

"""
    mapreduce_neighbor_unsafe(f, op, system_coords, neighbor_coords,
                              neighborhood_search::AbstractNeighborhoodSearch, point;
                              init, search_radius = search_radius(neighborhood_search))

Like [`mapreduce_neighbor`](@ref), but skips **all** bounds checks.

See [`foreach_neighbor_unsafe`](@ref) for details on which bounds checks are skipped
and when it is safe to skip them.

!!! warning
    Use this only when `point` is known to be in bounds of `system_coords`,
    when the query `search_radius` does not exceed the search radius of the neighborhood
    search (and equals it for [`PrecomputedNeighborhoodSearch`](@ref)),
    and when `neighborhood_search` is known to be initialized correctly for
    `system_coords` and `neighbor_coords`.
"""
@inline function mapreduce_neighbor_unsafe(f, op, system_coords, neighbor_coords,
                                           neighborhood_search::AbstractNeighborhoodSearch,
                                           point; init,
                                           search_radius = search_radius(neighborhood_search))
    search_radius_ = convert(eltype(neighborhood_search), search_radius)
    point_coords = @inbounds extract_svector(system_coords, Val(ndims(neighborhood_search)),
                                             point)

    @inbounds mapreduce_neighbor_inner(f, op, neighbor_coords, neighborhood_search,
                                       point, point_coords, search_radius_, init)
end

# This is the generic function that is called for `TrivialNeighborhoodSearch`.
# For `GridNeighborhoodSearch`, a specialized function is used for slightly better
# performance. `PrecomputedNeighborhoodSearch` can skip the distance check altogether.
# Note that calling this function with `@inbounds` is not safe.
# See the comments in `foreach_neighbor_unsafe`.
@propagate_inbounds function mapreduce_neighbor_inner(f, op, neighbor_coords,
                                                      neighborhood_search::AbstractNeighborhoodSearch,
                                                      point, point_coords,
                                                      search_radius, init)
    (; periodic_box) = neighborhood_search

    reduced = init

    for neighbor in eachneighbor(point_coords, neighborhood_search)
        neighbor_point_coords = extract_svector(neighbor_coords,
                                                Val(ndims(neighborhood_search)), neighbor)

        pos_diff = convert.(eltype(neighborhood_search),
                            point_coords - neighbor_point_coords)
        distance2 = dot(pos_diff, pos_diff)

        (pos_diff,
         distance2) = compute_periodic_distance(pos_diff, distance2, search_radius,
                                                periodic_box)

        if distance2 <= search_radius^2
            distance = sqrt(distance2)

            # Inline to avoid loss of performance compared to not using this function
            # and unrolling everything.
            value = @inline f(point, neighbor, pos_diff, distance)
            reduced = @inline op(reduced, value)
        end
    end

    return reduced
end

@inline function compute_periodic_distance(pos_diff, distance2, search_radius,
                                           periodic_box::Nothing)
    return pos_diff, distance2
end

@inline function compute_periodic_distance(pos_diff, distance2, search_radius, periodic_box)
    if distance2 > search_radius^2
        # Use periodic `pos_diff`
        pos_diff -= periodic_box.size .* round.(pos_diff ./ periodic_box.size)
        distance2 = dot(pos_diff, pos_diff)
    end

    return pos_diff, distance2
end

# TODO export?
@inline function periodic_coords(coords, periodic_box)
    (; min_corner, max_corner, size) = periodic_box

    # Move coordinates into the periodic box
    box_offset = floor.((coords .- min_corner) ./ size)
    coords_periodic = coords - box_offset .* size

    # Secure against floating point rounding errors that can lead to coordinates
    # being slightly outside the periodic box.
    return min.(max.(coords_periodic, min_corner), max_corner)
end

@inline function periodic_coords(coords, periodic_box::Nothing)
    return coords
end
