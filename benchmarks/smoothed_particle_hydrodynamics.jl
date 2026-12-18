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
"""
function benchmark_wcsph(neighborhood_search, coordinates;
                         parallelization_backend = default_backend(coordinates))
    # System initialization has to happen on the CPU
    coordinates_cpu = PointNeighbors.Adapt.adapt(Array, coordinates)

    search_radius = PointNeighbors.search_radius(neighborhood_search)
    ELTYPE = typeof(search_radius)
    density = convert(ELTYPE, 1000.0)
    particle_spacing = PointNeighbors.search_radius(neighborhood_search) / 3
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
    smoothing_length = PointNeighbors.search_radius(neighborhood_search) / 2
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

    system = Adapt.adapt(parallelization_backend, fluid_system)

    # Remove unnecessary data structures that are only used for initialization
    nhs = PointNeighbors.freeze_neighborhood_search(neighborhood_search)

    semi = DummySemidiscretization(nhs, parallelization_backend, true)

    v_array = Adapt.adapt(parallelization_backend,
                          vcat(fluid.velocity, fluid.density'))
    u_array = Adapt.adapt(parallelization_backend, fluid.coordinates)
    dv_array = zero(v_array)

    GC.@preserve v_array u_array dv_array begin
        v = wrap_integration_array(v_array)
        u = wrap_integration_array(u_array)
        dv = wrap_integration_array(dv_array)

        # Initialize the system
        TrixiParticles.initialize!(system, semi)
        TrixiParticles.compute_pressure!(system, v, semi)

        runtime = @belapsed TrixiParticles.interact!($dv, $v, $u, $v, $u, $system, $system,
                                                     $semi)
    end

    return runtime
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
