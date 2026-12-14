@doc raw"""
    TrivialNeighborhoodSearch{NDIMS}(; search_radius = 0.0, eachpoint = 1:0,
                                     periodic_box = nothing)

Trivial neighborhood search that simply loops over all points.

# Arguments
- `NDIMS`: Number of dimensions.

# Keywords
- `search_radius = 0.0`:    The fixed search radius. The default of `0.0` is useful together
                            with [`copy_neighborhood_search`](@ref).
                            Note that the type of `search_radius` determines the type used
                            for the distance computations.
- `eachpoint = 1:0`:        Iterator over the indices in the neighbor coordinate array.
                            Usually `1:n_points_neighbor`.
                            The default of `1:0` is useful together with
                            [`copy_neighborhood_search`](@ref).
                            The indices are stored in a `Vector`, which is overwritten
                            by the keyword `eachindex_y` of [`initialize!`](@ref) and
                            [`update!`](@ref).
- `periodic_box = nothing`: In order to use a (rectangular) periodic domain, pass a
                            [`PeriodicBox`](@ref).
"""
struct TrivialNeighborhoodSearch{NDIMS, ELTYPE, EP, PB} <: AbstractNeighborhoodSearch
    search_radius :: ELTYPE
    eachpoint     :: EP # Vector of point indices
    periodic_box  :: PB

    function TrivialNeighborhoodSearch{NDIMS}(; search_radius = 0.0, eachpoint = 1:0,
                                              periodic_box = nothing) where {NDIMS}
        if search_radius isa Integer
            throw(ArgumentError("`search_radius` cannot be an integer type, since computed " *
                                "distances will be converted to this type"))
        end

        return TrivialNeighborhoodSearch{NDIMS}(search_radius, collect(eachpoint),
                                                periodic_box)
    end

    function TrivialNeighborhoodSearch{NDIMS}(search_radius, eachpoint::AbstractVector,
                                              periodic_box) where {NDIMS}
        new{NDIMS, typeof(search_radius),
            typeof(eachpoint), typeof(periodic_box)}(search_radius, eachpoint, periodic_box)
    end
end

@inline Base.ndims(::TrivialNeighborhoodSearch{NDIMS}) where {NDIMS} = NDIMS

@inline requires_update(::TrivialNeighborhoodSearch) = (false, false)

@inline function initialize!(search::TrivialNeighborhoodSearch, x, y;
                             parallelization_backend = default_backend(x),
                             eachindex_y = axes(y, 2))
    resize!(search.eachpoint, length(eachindex_y))
    search.eachpoint .= eachindex_y

    return search
end

@inline function update!(search::TrivialNeighborhoodSearch, x, y;
                         points_moving = (true, true),
                         parallelization_backend = default_backend(x),
                         eachindex_y = axes(y, 2))
    resize!(search.eachpoint, length(eachindex_y))
    search.eachpoint .= eachindex_y

    return search
end

@inline eachneighbor(coords, search::TrivialNeighborhoodSearch) = search.eachpoint

# All points are considered, so the query radius may exceed the stored radius.
@inline function check_search_radius(neighborhood_search::TrivialNeighborhoodSearch,
                                     query_radius)
    return nothing
end

# Create a copy of a neighborhood search but with a different search radius and different
# number of points.
function copy_neighborhood_search(nhs::TrivialNeighborhoodSearch,
                                  search_radius, n_points_system, n_points_neighbor;
                                  eachpoint = 1:n_points_neighbor)
    return TrivialNeighborhoodSearch{ndims(nhs)}(; search_radius, eachpoint,
                                                 periodic_box = nhs.periodic_box)
end
