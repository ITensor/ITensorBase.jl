using ITensorBase: ITensorBase, Name, NamedTensor, NamedUnitRange, align, inds, name,
    nameperm, names_setdiff, to_inds, uniquename, unnamed
using LinearAlgebra: dot, mul!, norm
using MatrixAlgebraKit: qr_compact, svd_compact, svd_vals
using Mooncake: Mooncake
using Random: Random
using Test: @test, @testset

# `test_data` also runs inference and allocation checks through JET and AllocCheck, which can't
# be test dependencies: JET needs a newer JuliaSyntax than the formatter in the docs environment
# of this workspace. Mooncake's `test_hook` lets a test suite skip those checks.
for f in (
        Mooncake.TestUtils.test_opt, Mooncake.TestUtils.report_opt,
        Mooncake.TestUtils.check_allocs,
    )
    @eval Mooncake.TestUtils.test_hook(_, ::typeof($f), args...; kws...) = nothing
end

# Mooncake can't differentiate through GPU array types such as `JLArray`, so these tests
# only use CPU `Array`s.
@testset "MooncakeExt" begin
    mode = Mooncake.ReverseMode
    rng = Random.default_rng()
    is_primitive = false
    @testset "zero derivatives" begin
        elt = Float64
        @test Mooncake.tangent_type(NamedUnitRange) ≡ Mooncake.NoTangent

        i, j, k = Name.((:i, :j, :k))
        a1 = randn(elt, (2, 2))[i, j]

        Mooncake.TestUtils.test_rule(
            rng, nameperm, a1, (i,), (j,); mode, is_primitive
        )
        Mooncake.TestUtils.test_rule(rng, ITensorBase.names, a1; mode, is_primitive)
        Mooncake.TestUtils.test_rule(rng, ITensorBase.names, a1, 1; mode, is_primitive)
        Mooncake.TestUtils.test_rule(rng, inds, a1; mode, is_primitive)
        Mooncake.TestUtils.test_rule(rng, inds, a1, 1; mode, is_primitive)
        Mooncake.TestUtils.test_rule(
            rng,
            names_setdiff,
            (i, j),
            (j, k);
            mode,
            is_primitive
        )
        Mooncake.TestUtils.test_rule(rng, name, i; mode, is_primitive)
        # `uniquename` mints a fresh name on every call, so its primal is not
        # reproducible across the reruns Mooncake's value checks rely on. Only its
        # AD interface (zero derivatives) is meaningful here.
        Mooncake.TestUtils.test_rule(
            rng,
            uniquename,
            i;
            mode,
            is_primitive,
            interface_only = true
        )
        Mooncake.TestUtils.test_rule(
            rng, uniquename, rng, i; mode, is_primitive, interface_only = true
        )
        Mooncake.TestUtils.test_rule(rng, to_inds, a1, (i, j); mode, is_primitive)
    end
    @testset "tangent type" begin
        @test Mooncake.tangent_type(NamedTensor{Symbol}) ≡ NamedTensor{Symbol}
        @test Mooncake.fdata_type(NamedTensor{Symbol}) ≡ NamedTensor{Symbol}
        @test Mooncake.rdata_type(NamedTensor{Symbol}) ≡ Mooncake.NoRData
        i, j = Name.((:i, :j))
        a = randn(2, 3)[j, i]
        da = Mooncake.zero_tangent(a)
        @test da isa NamedTensor{Symbol}
        @test ITensorBase.names(da) == ITensorBase.names(a)
        @test unnamed(da) == zeros(2, 3)
        Mooncake.TestUtils.test_rule(rng, unnamed, a; mode, is_primitive)
        Mooncake.TestUtils.test_rule(
            rng, ITensorBase._NamedTensor, randn(2, 3), [:j, :i]; mode, is_primitive
        )
    end
    @testset "tangent interface ($elt)" for elt in (Float64, ComplexF64)
        i, j = Name.((:i, :j))
        Mooncake.TestUtils.test_data(rng, randn(elt, (2, 3))[j, i])
    end
    @testset "$elt" for elt in (Float64, ComplexF64)
        atol = √eps(real(elt))
        rtol = √eps(real(elt))
        i, j, k, l, m = Name.((:i, :j, :k, :l, :m))
        a1 = randn(elt, (2, 3, 4))[i, j, k]
        a2 = randn(elt, (4, 2, 3, 5))[k, l, j, m]
        @testset "contract" begin
            Mooncake.TestUtils.test_rule(
                rng, *, a1, a2; atol, rtol, mode, is_primitive
            )
            dest = randn(elt, (5, 2, 2))[m, i, l]
            Mooncake.TestUtils.test_rule(
                rng, mul!, dest, a1, a2; atol, rtol, mode, is_primitive
            )
            Mooncake.TestUtils.test_rule(
                rng, mul!, dest, a1, a2, elt(2), elt(3); atol, rtol, mode, is_primitive
            )
        end
        @testset "permute, add and inner product" begin
            Mooncake.TestUtils.test_rule(
                rng, align, a1, (k, i, j); atol, rtol, mode, is_primitive
            )
            b = randn(elt, (4, 2, 3))[k, i, j]
            Mooncake.TestUtils.test_rule(rng, +, a1, b; atol, rtol, mode, is_primitive)
            Mooncake.TestUtils.test_rule(rng, dot, a1, b; atol, rtol, mode, is_primitive)
        end
        # Gauge-invariant losses, so the finite differences are well defined. The default
        # tolerances are used since the finite differences go through a factorization.
        @testset "factorizations" begin
            c = randn(elt, (3, 2))[j, l]
            svd_spectrum_loss(a) = sum(svd_vals(a, (i, k)))
            Mooncake.TestUtils.test_rule(rng, svd_spectrum_loss, a1; mode, is_primitive)
            function svd_polar_loss(a, c)
                u, _, v = svd_compact(
                    a, (i, k); leftname = Returns(:u), rightname = Returns(:v)
                )
                return norm(u * v * c)^2
            end
            Mooncake.TestUtils.test_rule(rng, svd_polar_loss, a1, c; mode, is_primitive)
            function svd_reconstruction_loss(a, c)
                u, s, vᴴ = svd_compact(
                    a, (i, k); leftname = Returns(:u), rightname = Returns(:v)
                )
                return norm(u * s * vᴴ * c)^2
            end
            Mooncake.TestUtils.test_rule(
                rng, svd_reconstruction_loss, a1, c; mode, is_primitive
            )
            function qr_reconstruction_loss(a, c)
                q, r = qr_compact(a, (i, k); name = Returns(:q))
                return norm(q * r * c)^2
            end
            Mooncake.TestUtils.test_rule(
                rng, qr_reconstruction_loss, a1, c; mode, is_primitive
            )
        end
        @testset "value_and_gradient!!" begin
            loss(a1, a2) = norm(a1 * a2)^2
            cache = Mooncake.prepare_gradient_cache(loss, a1, a2)
            val, (_, da1, da2) = Mooncake.value_and_gradient!!(cache, loss, a1, a2)
            @test val ≈ loss(a1, a2)
            @test da1 isa NamedTensor{Symbol}
            @test da2 isa NamedTensor{Symbol}
            @test ITensorBase.names(da1) == ITensorBase.names(a1)
            @test ITensorBase.names(da2) == ITensorBase.names(a2)
            # The gradient of `norm(x)^2` is `2x`, contracted back against the other input.
            a12 = a1 * a2
            @test unnamed(da1) ≈ unnamed(align(2 * a12 * conj(a2), ITensorBase.names(a1)))
            @test unnamed(da2) ≈ unnamed(align(2 * conj(a1) * a12, ITensorBase.names(a2)))
        end
    end
end
