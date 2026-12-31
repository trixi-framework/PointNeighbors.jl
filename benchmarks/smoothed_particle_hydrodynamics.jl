using PointNeighbors
using PointNeighbors.Adapt
using TrixiParticles
using BenchmarkTools
using Random

# Create a dummy semidiscretization type to be able to use a specific neighborhood search
struct DummySemidiscretization{N, P, IT}
    neighborhood_search     :: N
    parallelization_backend :: P
    integrate_tlsph         :: IT
end

@inline function PointNeighbors.parallel_foreach(f, iterator, semi::DummySemidiscretization)
    PointNeighbors.parallel_foreach(f, iterator, semi.parallelization_backend)
end

@inline function TrixiParticles.get_neighborhood_search(_, _, semi::DummySemidiscretization)
    return semi.neighborhood_search
end

@inline function TrixiParticles.get_neighborhood_search(_, semi::DummySemidiscretization)
    return semi.neighborhood_search
end

# Newer TrixiParticles versions define TLSPH-specific neighborhood-search lookups.
@inline function TrixiParticles.get_neighborhood_search(::TotalLagrangianSPHSystem,
                                                        semi::DummySemidiscretization)
    return semi.neighborhood_search
end

@inline function TrixiParticles.get_neighborhood_search(::TotalLagrangianSPHSystem,
                                                        ::TotalLagrangianSPHSystem,
                                                        semi::DummySemidiscretization)
    return semi.neighborhood_search
end

# Wrap an integration array (`v`, `u` or `dv`) like `wrap_v` and `wrap_u` of
# TrixiParticles.jl do. On CPUs, this is a `PtrArray` with the number of variables as
# a static size, so the benchmark measures the same code as a simulation.
# With a plain `Matrix`, the interaction is about 8% slower and varies by up to 17%
# between Julia processes for unknown reasons.
# The `PtrArray` does not keep `array` alive, so the caller has to preserve `array`
# with `GC.@preserve`. On GPUs, `wrap_array` returns a reshaped array.
function wrap_integration_array(array)
    n_variables = TrixiParticles.StaticInt(size(array, 1))
    return TrixiParticles.wrap_array(array, 1:length(array), (n_variables, size(array, 2)))
end

"""
    benchmark_wcsph(neighborhood_search, coordinates;
                    parallelization_backend = default_backend(coordinates))

A benchmark of the fluid-fluid interaction of a synthetic Weakly Compressible
Smoothed Particle Hydrodynamics (WCSPH) setup with TrixiParticles.jl.

Only the fluid-fluid force computation kernel is timed, after the pressure is computed.
The full right-hand side of a simulation additionally resets the derivatives, updates
the systems and the neighborhood search, and adds source terms.

When the neighborhood search sorts the points (see `PointNeighbors.sorts_points`),
the interaction is computed on the particles sorted by this neighborhood search.
Neither the update of the neighborhood search nor the sorting is included.
See [`benchmark_wcsph_rhs`](@ref) for a benchmark including both.
"""
function benchmark_wcsph(neighborhood_search, coordinates;
                         parallelization_backend = default_backend(coordinates))
    if PointNeighbors.sorts_points(neighborhood_search)
        # The neighbors are found in the points reordered with this permutation.
        permutation = PointNeighbors.point_permutation(neighborhood_search)
        coordinates = coordinates[:, permutation]
    end

    fluid_system, fluid = setup_wcsph(neighborhood_search, coordinates)
    system = Adapt.adapt(parallelization_backend, fluid_system)

    v_array = Adapt.adapt(parallelization_backend,
                          vcat(fluid.velocity, fluid.density'))
    u_array = Adapt.adapt(parallelization_backend, fluid.coordinates)
    dv_array = zero(v_array)

    # Remove unnecessary data structures that are only used for initialization.
    nhs = PointNeighbors.freeze_neighborhood_search(neighborhood_search)

    semi = DummySemidiscretization(nhs, parallelization_backend, true)

    GC.@preserve v_array u_array dv_array begin
        v = wrap_integration_array(v_array)
        u = wrap_integration_array(u_array)
        dv = wrap_integration_array(dv_array)

        # Initialize the system.
        TrixiParticles.initialize!(system, semi)
        TrixiParticles.compute_pressure!(system, v, semi)

        runtime = @belapsed TrixiParticles.interact!($dv, $v, $u, $v, $u, $system, $system,
                                                     $semi)
    end

    return runtime
end

"""
    benchmark_wcsph_rhs(neighborhood_search, coordinates;
                        parallelization_backend = default_backend(coordinates))

A benchmark of the full right-hand side (`kick!` and `drift!`) of a WCSPH simulation with
TrixiParticles.jl, including all work that TrixiParticles.jl does in every stage of
the time integration in addition to the interaction of [`benchmark_wcsph`](@ref),
most importantly:
- Update the neighborhood search with coordinates that alternate between two differently
  perturbed point clouds like in [`benchmark_update_alternating`](@ref).
  This emulates the how particles move between two evaluations of the right-hand side
  in a real simulation.
- If the neighborhood search sorts the points (see `PointNeighbors.sorts_points`),
  sort the particles and copy the integration arrays to and from the sorted order.

TrixiParticles.jl creates its own neighborhood search with `neighborhood_search` as
template and chooses the neighborhood search handler, except for a
[`CombinedNHSWrapper`](@ref), which uses the `CombinedNHSHandler`.

The runtime of this benchmark minus the runtimes of [`benchmark_update_alternating`](@ref)
and [`benchmark_wcsph`](@ref) is the overhead of the sorting (if any) and of the remaining
work of the right-hand side, like computing the pressure.
"""
function benchmark_wcsph_rhs(neighborhood_search, coordinates;
                             parallelization_backend = default_backend(coordinates))
    # TODO Remove this check once a TrixiParticles.jl version with particle sorting is
    # released and the compat bounds are adjusted accordingly.
    if PointNeighbors.sorts_points(neighborhood_search) &&
       !isdefined(TrixiParticles, :ParticleSorting)
        throw(ArgumentError("this version of TrixiParticles.jl doesn't support " *
                            "neighborhood searches that sort the points"))
    end

    fluid_system, _ = setup_wcsph(neighborhood_search, coordinates)
    semi = Semidiscretization(fluid_system; parallelization_backend,
                              semidiscretization_nhs_kwargs(neighborhood_search)...)
    ode = semidiscretize(semi, (0.0, 1.0))
    v_ode, u_ode = ode.u0.x
    dv_ode = similar(v_ode)
    du_ode = similar(u_ode)

    # The coordinates of the integration array `u_ode`, perturbed like in
    # `benchmark_update_alternating`.
    u_matrix = reshape(Array(u_ode), ndims(neighborhood_search), :)
    u2_ode = similar(u_ode)
    # Perturb on the CPU and copy directly into `u2_ode` to avoid a temporary copy
    # on the device.
    copyto!(u2_ode,
            vec(perturbed_coordinates(u_matrix, neighborhood_search,
                                      default_backend(u_matrix))))

    (; f1, f2) = ode.f
    function rhs!(dv_ode, du_ode, v_ode, u_ode, p)
        f1(dv_ode, v_ode, u_ode, p, 0.0) # `kick!`
        f2(du_ode, v_ode, u_ode, p, 0.0) # `drift!`
    end

    function rhs_alternating!(dv_ode, du_ode, v_ode, u_ode, u2_ode, p)
        # Compute the right-hand side twice with two slightly different point clouds,
        # which emulates how particles move between two RHS evaluations
        # in a real simulation.
        rhs!(dv_ode, du_ode, v_ode, u_ode, p)
        rhs!(dv_ode, du_ode, v_ode, u2_ode, p)
    end

    runtime = @belapsed $rhs_alternating!($dv_ode, $du_ode, $v_ode, $u_ode, $u2_ode,
                                          $(ode.p))

    # Return the average runtime of one right-hand side.
    return 0.5 * runtime
end

# Create and initialize the coordinates and the neighborhood search of `benchmark_wcsph_rhs`
# on the CPU. This benchmark only uses the coordinates on the CPU and the NHS as template,
# which TrixiParticles.jl moves to the device itself.
# Running `run_benchmark` on the CPU avoids wasting GPU memory in `run_benchmark`
# and makes a 400^3 mixed-precision benchmark fit on a 20 GB GPU.
function run_benchmark(benchmark::typeof(benchmark_wcsph_rhs), n_points_per_dimension,
                       iterations, neighborhood_searches;
                       parallelization_backend = PolyesterBackend(), kwargs...)
    # Run the benchmark with `parallelization_backend`, but let `run_benchmark` create
    # the inputs on the CPU.
    function benchmark_(neighborhood_search, coordinates; _...)
        return benchmark(neighborhood_search, coordinates; parallelization_backend)
    end
    return run_benchmark(benchmark_, n_points_per_dimension, iterations,
                         neighborhood_searches;
                         parallelization_backend = PolyesterBackend(), kwargs...)
end

# Keyword arguments for the `Semidiscretization` to use `neighborhood_search` as template.
semidiscretization_nhs_kwargs(neighborhood_search) = (; neighborhood_search)

# Create the WCSPH system on the CPU.
function setup_wcsph(neighborhood_search, coordinates)
    # System initialization has to happen on the CPU
    coordinates_cpu = PointNeighbors.Adapt.adapt(Array, coordinates)

    search_radius = PointNeighbors.search_radius(neighborhood_search)
    ELTYPE = typeof(search_radius)
    density = convert(ELTYPE, 1000.0)
    particle_spacing = search_radius / 3
    fluid = InitialCondition(; coordinates = coordinates_cpu, density,
                             mass = convert(ELTYPE, 0.1) * particle_spacing,
                             particle_spacing)

    # Use the same perturbation every time to make comparisons fair and reproducible.
    rng = Random.Xoshiro(1)

    # Perturb the initial velocity so that approaching particle pairs exercise the
    # `vr < 0` branch of ArtificialViscosityMonaghan.
    fluid.velocity .+= convert(ELTYPE, 1.0e-3) .* randn(rng, ELTYPE, size(fluid.velocity))

    # Make sure that the computed forces are not all zero
    for i in eachindex(fluid.density)
        fluid.density[i] += randn(rng, eltype(fluid.density))
    end

    sound_speed = convert(ELTYPE, 10.0)
    state_equation = StateEquationCole(; sound_speed, reference_density = density,
                                       exponent = 1)

    viscosity = ArtificialViscosityMonaghan(alpha = convert(ELTYPE, 0.02),
                                            beta = convert(ELTYPE, 0.0))
    density_diffusion = DensityDiffusionMolteniColagrossi(delta = convert(ELTYPE, 0.1))

    # Compact support == 2 * smoothing length for these kernels
    smoothing_length = search_radius / 2
    if ndims(neighborhood_search) == 1
        smoothing_kernel = SchoenbergCubicSplineKernel{1}()
    else
        smoothing_kernel = WendlandC2Kernel{ndims(neighborhood_search)}()
    end

    fluid_system = WeaklyCompressibleSPHSystem(fluid;
                                               density_calculator = ContinuityDensity(),
                                               state_equation, smoothing_kernel,
                                               smoothing_length, viscosity,
                                               density_diffusion)

    return fluid_system, fluid
end

"""
    benchmark_tlsph(neighborhood_search, coordinates;
                    parallelization_backend = default_backend(coordinates))

A benchmark of the internal forces of a synthetic Total Lagrangian
Smoothed Particle Hydrodynamics (TLSPH) structure with TrixiParticles.jl.
TLSPH is used to simulate elastic structures.

The right-hand side of the TLSPH equations consists of two main parts:
- The deformation gradient ([`benchmark_tlsph_deformation_grad`](@ref)).
- The internal forces ([`benchmark_tlsph`](@ref)).
"""
function benchmark_tlsph(neighborhood_search, coordinates;
                         parallelization_backend = default_backend(coordinates))
    (dv_array, v_array, system,
     semi) = setup_tlsph(neighborhood_search, coordinates, parallelization_backend)

    GC.@preserve v_array dv_array begin
        v = wrap_integration_array(v_array)
        dv = wrap_integration_array(dv_array)

        runtime = @belapsed TrixiParticles.interact_structure_structure!($dv, $v, $system,
                                                                         $semi)
    end

    return runtime
end

"""
    benchmark_tlsph_deformation_grad(neighborhood_search, coordinates;
                                     parallelization_backend = default_backend(coordinates))

A benchmark of the deformation gradient computation of a synthetic Total Lagrangian
Smoothed Particle Hydrodynamics (TLSPH) structure with TrixiParticles.jl.
TLSPH is used to simulate elastic structures.

The right-hand side of the TLSPH equations consists of two main parts:
- The deformation gradient ([`benchmark_tlsph_deformation_grad`](@ref)).
- The internal forces ([`benchmark_tlsph`](@ref)).
"""
function benchmark_tlsph_deformation_grad(neighborhood_search, coordinates;
                                          parallelization_backend = default_backend(coordinates))
    (dv, v, system,
     semi) = setup_tlsph(neighborhood_search, coordinates, parallelization_backend)
    deformation_grad = system.deformation_grad

    return @belapsed TrixiParticles.calc_deformation_grad!($deformation_grad, $system,
                                                           $semi)
end

function setup_tlsph(neighborhood_search, coordinates, parallelization_backend)
    # System initialization has to happen on the CPU
    coordinates_cpu = PointNeighbors.Adapt.adapt(Array, coordinates)

    search_radius = PointNeighbors.search_radius(neighborhood_search)
    ELTYPE = typeof(search_radius)
    material = (density = convert(ELTYPE, 1000.0), E = convert(ELTYPE, 1.4e6),
                nu = convert(ELTYPE, 0.4))

    # The `particle_spacing` is only required for setting the type of the initial condition
    solid = InitialCondition(; coordinates = coordinates_cpu,
                             density = material.density, mass = convert(ELTYPE, 0.1),
                             particle_spacing = search_radius)

    # Compact support == 2 * smoothing length for these kernels
    smoothing_length_ = PointNeighbors.search_radius(neighborhood_search) / 2
    smoothing_length = convert(typeof(material.E), smoothing_length_)
    if ndims(neighborhood_search) == 1
        smoothing_kernel = SchoenbergCubicSplineKernel{1}()
    else
        smoothing_kernel = WendlandC2Kernel{ndims(neighborhood_search)}()
    end

    penalty_force = PenaltyForceGanzenmueller(alpha = convert(ELTYPE, 0.1))
    solid_system = TotalLagrangianSPHSystem(solid; smoothing_kernel, smoothing_length,
                                            young_modulus = material.E,
                                            poisson_ratio = material.nu, penalty_force)
    system_ = Adapt.adapt(parallelization_backend, solid_system)

    # Remove unnecessary data structures that are only used for initialization
    nhs = PointNeighbors.freeze_neighborhood_search(neighborhood_search)
    system = TrixiParticles.@set system_.self_interaction_nhs = nhs

    semi = DummySemidiscretization(nhs, parallelization_backend, true)

    v = Adapt.adapt(parallelization_backend, copy(solid.velocity))
    dv = zero(v)

    # Initialize the system
    TrixiParticles.initialize!(system, semi)
    TrixiParticles.compute_pk1_corrected!(system, semi)

    return dv, v, system, semi
end
