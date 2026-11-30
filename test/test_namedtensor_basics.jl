using Combinatorics: Combinatorics
using ITensorBase: @names, AbstractNamedTensor, Name, NameMismatch, Named,
    NamedCartesianIndex, NamedCartesianIndices, NamedOneTo, NamedTensor, NamedUnitRange,
    align, aligned, apply, findname, findnames, inds, isnamed, name, names, nametype,
    product, rename, setnames, unname, unnamed, unnamedtype
using LinearAlgebra: LinearAlgebra
using Random: default_rng
using TensorAlgebra: TensorAlgebra, ConjArray, datatype
using Test: @test, @test_throws, @testset
using VectorInterface: scalartype

module TestBasicsUtils
    elts = (Float32, Float64, Complex{Float32}, Complex{Float64})
end

@testset "ITensorBase.jl" begin
    @testset "Basic functionality (eltype=$elt)" for elt in TestBasicsUtils.elts
        a = randn(elt, 3, 4)
        @test !isnamed(a)
        na = NamedTensor(a, ("i", "j"))
        @test na isa NamedTensor{String}
        @test na isa AbstractNamedTensor{String}
        @test eltype(na) === elt
        @test ndims(na) == 2
        @test_throws MethodError unnamed(a)
        @test_throws MethodError unname(a, ("i", "j"))
        @test_throws MethodError unnamed(a, ("i", "j"))
        @test unnamed(na) == a
        si, sj = size(na)
        ai, aj = axes(na)
        i = NamedOneTo(3, "i")
        j = NamedOneTo(4, "j")
        @test si == 3
        @test sj == 4
        @test name(ai) == "i"
        @test name(aj) == "j"
        @test isnamed(na)
        @test inds(na) == [i, j]
        @test inds(na) isa Vector
        @test axes(na) == (i, j)
        @test axes(na) isa Tuple
        @test inds(na, 1) == i
        @test inds(na, 2) == j
        @test names(na) == ["i", "j"]
        @test names(na, 1) == "i"
        @test names(na, 2) == "j"
        # `Base.names` is an alternative spelling that forwards to `ITensorBase.names`.
        @test Base.names(na) == names(na)
        @test Base.names(na, 1) == names(na, 1)
        @test findname(na, "i") == 1
        @test findname(na, "j") == 2
        @test findnames(na, ("j", "i")) == (2, 1)
        @test na[1, 1] == a[1, 1]
        # The parent array's concrete type is erased from the type but is still
        # recoverable from an instance.
        @test unnamedtype(na) === typeof(a)
        @test unnamedtype(typeof(na)) === AbstractArray
        @test nametype(typeof(na)) === String
        @test nametype(na) === String

        # equals (==)/isequal
        a = randn(elt, 3, 4)
        na = NamedTensor(a, ("i", "j"))
        @test na == na
        @test na == align(na, ("j", "i"))
        @test isequal(na, na)
        @test isequal(na, align(na, ("j", "i")))
        @test hash(na) == hash(align(na, ("j", "i")))
        # Regression test that ITensorBase
        # with different names are not equal (as opposed to
        # erroring).
        @test na ≠ NamedTensor(a, ("j", "k"))
        @test !isequal(na, NamedTensor(a, ("j", "k")))
        @test hash(na) ≠ hash(NamedTensor(a, ("j", "k")))

        a = randn(elt, 2, 2)
        na = NamedTensor(a, ("i", "j"))
        @test CartesianIndices(na) == CartesianIndices(a)
        @test collect(pairs(na)) == (CartesianIndices(a) .=> a)

        @test_throws ArgumentError NamedTensor(
            randn(4),
            NamedOneTo.((2, 2), ("i", "j"))
        )
        ## @test_throws ErrorException NamedTensor(randn(2, 2), NamedOneTo.((2, 3), ("i", "j")))

        a = randn(elt, 3, 4)
        na = NamedTensor(a, ("i", "j"))
        @test eltype(na) ≡ elt
        @test scalartype(na) ≡ elt
        @test datatype(na) ≡ typeof(a)
        a′ = Array(na)
        @test eltype(a′) ≡ elt
        @test a′ isa Matrix{elt}
        @test a′ == a
        # `Matrix`/`Vector` densify when the rank matches the leg count.
        m = Matrix(na)
        @test m isa Matrix{elt}
        @test m == a
        @test_throws Exception Vector(na)                 # two legs, not a vector
        v = NamedTensor(randn(elt, 4), ("i",))
        @test Vector(v) isa Vector{elt}
        @test Vector(v) == unnamed(v)
        @test_throws Exception Matrix(v)                  # one leg, not a matrix

        if elt <: Real
            a = randn(elt, 3, 4)
            na = NamedTensor(a, ("i", "j"))
            for a′ in (Array{Float32}(na), Matrix{Float32}(na))
                @test eltype(a′) ≡ Float32
                @test a′ isa Matrix{Float32}
                @test a′ == Float32.(a)
            end
        end

        a = randn(elt, 2, 2, 2)
        na = NamedTensor(a, ("i", "j", "k"))
        b = randn(elt, 2, 2, 2)
        nb = NamedTensor(b, ("k", "i", "j"))
        copyto!(na, nb)
        @test na == nb
        @test unnamed(na) == unname(nb, ("i", "j", "k"))
        @test unnamed(na) == permutedims(unnamed(nb), (2, 3, 1))

        a = randn(elt, 3, 4)
        na = NamedTensor(a, ("i", "j"))
        i = NamedOneTo(3, "i")
        j = NamedOneTo(4, "j")
        for na′ in (
                similar(na, Float32, (j, i)),
                similar(a, Float32, (j, i)),
            )
            @test eltype(na′) ≡ Float32
            @test all(inds(na′) .== (j, i))
            @test na′ ≠ na
        end

        a = randn(elt, 3, 4)
        na = NamedTensor(a, ("i", "j"))
        i = NamedOneTo(3, "i")
        j = NamedOneTo(4, "j")
        for na′ in (
                similar(na, (j, i)),
                similar(a, (j, i)),
            )
            @test eltype(na′) ≡ eltype(na)
            @test all(inds(na′) .== (j, i))
            @test na′ ≠ na
        end

        # getindex syntax
        i = Name("i")
        j = Name("j")
        @test a[i, j] == na
        @test @view(a[i, j]) == na
        @test na[j[1], i[2]] == a[2, 1]
        @test inds(na[j, i]) == [NamedUnitRange(1:3, "i"), NamedUnitRange(1:4, "j")]
        @test na[j, i] == na
        @test @view(na[j, i]) == na
        @test i[axes(a, 1)] == NamedUnitRange(1:3, "i")
        @test j[axes(a, 2)] == NamedUnitRange(1:4, "j")
        @test axes(na, i) == ai
        @test axes(na, j) == aj
        @test size(na, i) == si
        @test size(na, j) == sj

        # Regression test for ambiguity error with
        # `Base.getindex(A::Array, I::AbstractUnitRange{<:Integer})`.
        i = NamedOneTo(2, "i")
        a = randn(elt, 2)
        na = a[i]
        @test na isa NamedTensor{String}
        @test names(na) == ["i"]
        @test unnamed(na) == a

        # slicing
        a = randn(elt, 3, 3)
        na = NamedTensor(a, ("i", "j"))
        for na′ in (
                na[NamedUnitRange(2:3, "i"), NamedUnitRange(2:3, "j")],
                na["i" => 2:3, "j" => 2:3],
            )
            @test inds(na′) == [NamedUnitRange(1:2, "i"), NamedUnitRange(1:2, "j")]
            @test unnamed(na′) == a[2:3, 2:3]
            @test unnamed(na′) isa typeof(a)
        end

        # view slicing
        a = randn(elt, 3, 3)
        na = NamedTensor(a, ("i", "j"))
        for na′ in
            (
                @view(na[NamedUnitRange(2:3, "i"), NamedUnitRange(2:3, "j")]),
                @view(na["i" => 2:3, "j" => 2:3]),
            )
            @test inds(na′) == [NamedUnitRange(1:2, "i"), NamedUnitRange(1:2, "j")]
            @test copy(unnamed(na′)) == a[2:3, 2:3]
            @test unnamed(na′) ≡ @view(a[2:3, 2:3])
            @test unnamed(na′) isa SubArray{elt, 2}
        end

        # aliasing
        a′ = randn(elt, 2, 2)
        i = Name("i")
        j = Name("j")
        a′ij = @view a′[i, j]
        a′ij[i[1], j[2]] = 12
        @test a′ij[i[1], j[2]] == 12
        @test a′[1, 2] == 12
        a′ji = @view a′ij[j, i]
        a′ji[i[2], j[1]] = 21
        @test a′ji[i[2], j[1]] == 21
        @test a′ij[i[2], j[1]] == 21
        @test a′[2, 1] == 21

        a′ = randn(elt, 2, 2)
        i = Name("i")
        j = Name("j")
        a′ij = a′[i, j]
        a′ij[i[1], j[2]] = 12
        @test a′ij[i[1], j[2]] == 12
        @test a′[1, 2] ≠ 12
        a′ji = a′ij[j, i]
        a′ji[i[2], j[1]] = 21
        @test a′ji[i[2], j[1]] == 21
        @test a′ij[i[2], j[1]] ≠ 21
        @test a′[2, 1] ≠ 21

        a = randn(elt, 3, 4)
        na = NamedTensor(a, ("i", "j"))
        a′ = unnamed(na)
        @test a′ isa Matrix{elt}
        @test a′ == a
        a′ = unname(na, ("j", "i"))
        @test a′ isa Matrix{elt}
        @test a′ == transpose(a)
        a′ = unnamed(na, ("j", "i"))
        @test a′ isa TensorAlgebra.PermutedDimsArray{elt}
        @test a′ == transpose(a)
        nb = setnames(na, ("k", "j"))
        @test inds(nb) == [NamedUnitRange(1:3, "k"), NamedUnitRange(1:4, "j")]
        @test unnamed(nb) == a
        nb = rename(na, "i" => "k")
        @test inds(nb) == [NamedUnitRange(1:3, "k"), NamedUnitRange(1:4, "j")]
        @test unnamed(nb) == a
        # An index-keyed pair relabels by the index's name.
        nb = rename(na, NamedUnitRange(1:3, "i") => NamedUnitRange(1:3, "k"))
        @test inds(nb) == [NamedUnitRange(1:3, "k"), NamedUnitRange(1:4, "j")]
        @test unnamed(nb) == a
        # The function form maps over the names.
        nb = rename(n -> n == "i" ? "k" : n, na)
        @test inds(nb) == [NamedUnitRange(1:3, "k"), NamedUnitRange(1:4, "j")]
        @test unnamed(nb) == a
        # An empty replacement set relabels nothing.
        nb = rename(na)
        @test inds(nb) == inds(na)
        @test unnamed(nb) == a
        na[1, 1] = 11
        @test na[1, 1] == 11
        @test size(na) == (3, 4)
        # An NamedTensor's `length` is the plain element count (product of its size).
        @test length(na) == 12
        @test Tuple(axes(na)) == (NamedUnitRange(1:3, "i"), NamedUnitRange(1:4, "j"))
        @test randn(Named.((3, 4), ("i", "j"))) isa NamedTensor
        @test na["i" => 1, "j" => 2] == a[1, 2]
        @test na["j" => 2, "i" => 1] == a[1, 2]
        na["j" => 2, "i" => 1] = 12
        @test na[1, 2] == 12
        @test na[j => 1, i => 2] == a[2, 1]
        na[j => 1, i => 2] = 21
        @test na[2, 1] == 21
        na′ = align(na, ("j", "i"))
        @test unnamed(na′) isa Matrix{elt}
        @test a == permutedims(unnamed(na′), (2, 1))
        na′ = aligned(na, ("j", "i"))
        @test unnamed(na′) isa TensorAlgebra.PermutedDimsArray{elt}
        @test a == permutedims(unnamed(na′), (2, 1))
        na′ = align(na, (j, i))
        @test unnamed(na′) isa Matrix{elt}
        @test a == permutedims(unnamed(na′), (2, 1))
        na′ = aligned(na, (j, i))
        @test unnamed(na′) isa TensorAlgebra.PermutedDimsArray{elt}
        @test a == permutedims(unnamed(na′), (2, 1))
        # The map form of `align` takes a codomain and a domain tuple. A dense backend
        # ignores the split and stores the reordered result flat, matching the flat form.
        na′ = align(na, (j,), (i,))
        @test unnamed(na′) isa Matrix{elt}
        @test a == permutedims(unnamed(na′), (2, 1))
        # Two-tuple `randn`/`zeros` take a codomain and a domain index tuple; a dense backend
        # ignores the split and stores flat, named by the codomain then the domain.
        ci, cj = NamedOneTo(3, "i"), NamedOneTo(4, "j")
        nab = randn(elt, (ci,), (cj,))
        @test unnamed(nab) isa Matrix{elt}
        @test names(nab) == [name(ci), name(cj)]
        @test unnamed(zeros(elt, (ci,), (cj,))) == zeros(elt, 3, 4)
        # The rng-first forms (mirroring `Base.randn(rng, dims...)`, default eltype) accept flat
        # axes as varargs or a tuple, and the split codomain/domain.
        rng = default_rng()
        @test names(randn(rng, ci, cj)) == [name(ci), name(cj)]
        @test names(randn(rng, (ci, cj))) == [name(ci), name(cj)]
        @test names(randn(rng, (ci,), (cj,))) == [name(ci), name(cj)]
        # An empty codomain lands every index in the domain, the mirror of an empty domain. A
        # dense backend ignores the split, so these match the flat forms.
        na′ = align(na, (), (j, i))
        @test unnamed(na′) isa Matrix{elt}
        @test a == permutedims(unnamed(na′), (2, 1))
        nbra = randn(elt, (), (cj,))
        @test unnamed(nbra) isa Vector{elt}
        @test names(nbra) == [name(cj)]
        @test unnamed(zeros(elt, (), (cj,))) == zeros(elt, 4)
        # An all-empty split has no map meaning, so it errors rather than recursing or
        # silently building a scalar.
        @test_throws MethodError randn(elt, (), ())
        @test_throws MethodError zeros(elt, (), ())

        na = NamedTensor(randn(elt, 2, 3), (:i, :j))
        nb = NamedTensor(randn(elt, 3, 2), (:j, :i))
        nc = zeros(elt, Named.((2, 3), (:i, :j)))
        Is = eachindex(na, nb)
        @test Is isa NamedCartesianIndices{2}
        @test issetequal(Is.indices, (NamedUnitRange(1:2, :i), NamedUnitRange(1:3, :j)))
        for I in Is
            @test I isa NamedCartesianIndex{2}
            @test issetequal(name.(Tuple(I)), (:i, :j))
            nc[I] = na[I] + nb[I]
        end
        @test unname(nc, (:i, :j)) ≈ unname(na, (:i, :j)) + unname(nb, (:i, :j))

        a = NamedTensor(randn(elt, 2, 3), (:i, :j))
        b = NamedTensor(randn(elt, 3, 2), (:j, :i))
        c = a + b
        @test unname(c, (:i, :j)) ≈ unname(a, (:i, :j)) + unname(b, (:i, :j))
        c = a .+ b
        @test unname(c, (:i, :j)) ≈ unname(a, (:i, :j)) + unname(b, (:i, :j))
        c = map(+, a, b)
        @test unname(c, (:i, :j)) ≈ unname(a, (:i, :j)) + unname(b, (:i, :j))
        c = NamedTensor(Array{elt}(undef, 2, 3), (:i, :j))
        c = map!(+, c, a, b)
        @test unname(c, (:i, :j)) ≈ unname(a, (:i, :j)) + unname(b, (:i, :j))
        c = a .+ 2 .* b
        @test unname(c, (:i, :j)) ≈ unname(a, (:i, :j)) + 2 * unname(b, (:i, :j))
        c = NamedTensor(Array{elt}(undef, 2, 3), (:i, :j))
        c .= a .+ 2 .* b
        @test unname(c, (:i, :j)) ≈ unname(a, (:i, :j)) + 2 * unname(b, (:i, :j))
        # `identity.(a)` folds to the operand itself, which the out-of-place path also handles.
        @test unname(identity.(a), (:i, :j)) ≈ unname(a, (:i, :j))

        # Broadcasting is linear-only: a sum, a scalar multiple and `conj` fold, and everything
        # else is rejected rather than falling back to a generic element-wise broadcast. `map`
        # broadcasts, so it is rejected on the same expressions.
        @test_throws ArgumentError a .* b
        @test_throws ArgumentError a ./ b
        @test_throws ArgumentError sqrt.(abs.(a))
        # A scalar shift is affine rather than linear, so it goes too.
        @test_throws ArgumentError a .+ 1
        @test_throws ArgumentError map(sqrt, a)
        @test_throws ArgumentError map(*, a, b)
        c = NamedTensor(Array{elt}(undef, 2, 3), (:i, :j))
        @test_throws ArgumentError c .= a .* b

        # Regression test for proper permutations.
        a = NamedTensor(randn(elt, 2, 3, 4), (:i, :j, :k))
        I = (:i => 2, :j => 3, :k => 4)
        for I′ in Combinatorics.permutations(I)
            @test a[I′...] == a[2, 3, 4]
            a′ = copy(a)
            a′[I′...] = zero(Bool)
            @test iszero(a′[2, 3, 4])
        end
        I = (:i => 2, :j => 2:3, :k => 4)
        for I′ in Combinatorics.permutations(I)
            @test a[I′...] == a[2, 2:3, 4]
            ## TODO: This is broken, investigate.
            ## a′[I′...] = zeros(Bool, 2)
            ## @test iszero(a′[2, 2:3, 4])
        end
    end
    @testset "conj/fill! (eltype=$elt)" for elt in TestBasicsUtils.elts
        i, j = NamedOneTo.((2, 3), ("i", "j"))
        a = randn(elt, i, j)

        # `conj` forwards to the underlying so that, on graded backends, sector
        # arrows on the axes flip. For plain ranges the axis-level `conj` is a
        # no-op and the test reduces to element-wise conjugation.
        ca = conj(a)
        @test unnamed(ca) == conj(unnamed(a))
        @test names(ca) == names(a)

        # `conj` is lazy, and contracting the lazy conjugate matches the eager one.
        @test unnamed(ca) isa ConjArray
        @test unnamed(conj(ca)) === unnamed(a)
        b = randn(elt, j, NamedOneTo(4, "k"))
        @test ca * b == conj.(a) * b
        # Named `dot` goes through `dotperm`, so the names may come in a different order.
        y = randn(elt, j, i)
        @test LinearAlgebra.dot(ca, y) ≈ LinearAlgebra.dot(conj.(a), y)
        @test LinearAlgebra.dot(y, ca) ≈ LinearAlgebra.dot(y, conj.(a))

        # The lazy conjugate is a view, so writing into it writes the conjugate into `a`.
        x = randn(elt, i, j)
        @test fill!(conj(x), zero(elt)) isa AbstractNamedTensor
        @test iszero(unnamed(x))

        # `fill!` forwards to the underlying storage.
        b = randn(elt, i, j)
        @test fill!(b, zero(elt)) === b
        @test all(iszero, unnamed(b))
    end
    @testset "promote_leaf_eltypes (eltype=$elt)" for elt in TestBasicsUtils.elts
        # `LinearAlgebra.promote_leaf_eltypes` is called from `isapprox`; the
        # generic fallback iterates elements, which is expensive (or unsupported)
        # on block-structured backends. The named-array override delegates to
        # the underlying storage.
        i, j = NamedOneTo.((2, 3), ("i", "j"))
        a = randn(elt, i, j)
        @test LinearAlgebra.promote_leaf_eltypes(a) ===
            LinearAlgebra.promote_leaf_eltypes(unnamed(a))
    end
    @testset "sum/mapreduce (eltype=$elt)" for elt in TestBasicsUtils.elts
        # Reductions delegate to the underlying storage. `sum` is routed directly
        # rather than left to the generic `mapreduce` fallback because some backends
        # (such as graded arrays) define `Base.sum` without the general `mapreduce`,
        # so summing the unnamed data is the path that works for them.
        i, j = NamedOneTo.((2, 3), ("i", "j"))
        a = randn(elt, i, j)
        @test sum(a) == sum(unnamed(a))
        @test mapreduce(identity, +, a) == mapreduce(identity, +, unnamed(a))
    end
    @testset "begin/end (eltype=$elt)" for elt in TestBasicsUtils.elts
        i, j = NamedOneTo.((2, 3), ("i", "j"))
        a = randn(elt, i, j)
        @test a[begin, begin] == a[1, 1]
        @test a[2, begin] == a[2, 1]
        @test a[begin, 2] == a[1, 2]
        @test a[begin, end] == a[1, 3]
        @test a[end, begin] == a[2, 1]
        @test a[end, end] == a[2, 3]

        @test a[j => begin, i => begin] == a[1, 1]
        @test a[j => 2, i => begin] == a[1, 2]
        @test a[j => begin, i => 2] == a[2, 1]
        @test a[j => begin, i => end] == a[2, 1]
        @test a[j => end, i => begin] == a[1, 3]
        @test a[j => end, i => end] == a[2, 3]

        @test a[j[begin], i[begin]] == a[1, 1]
        @test a[j[2], i[begin]] == a[1, 2]
        @test a[j[begin], i[2]] == a[2, 1]
        @test a[j[begin], i[end]] == a[2, 1]
        @test a[j[end], i[begin]] == a[1, 3]
        @test a[j[end], i[end]] == a[2, 3]
    end
    @testset "Shorthand constructors (eltype=$elt)" for elt in TestBasicsUtils.elts
        i, j = Named.((2, 2), ("i", "j"))
        value = rand(elt)
        for na in (zeros(elt, i, j), zeros(elt, (i, j)))
            @test eltype(na) ≡ elt
            @test na isa NamedTensor
            @test inds(na) == Base.oneto.([i, j])
            @test iszero(na)
        end
        for na in (fill(value, i, j), fill(value, (i, j)))
            @test eltype(na) ≡ elt
            @test na isa NamedTensor
            @test inds(na) == Base.oneto.([i, j])
            @test all(isequal(value), na)
        end
        for na in (rand(elt, i, j), rand(elt, (i, j)))
            @test eltype(na) ≡ elt
            @test na isa NamedTensor
            @test inds(na) == Base.oneto.([i, j])
            @test !iszero(na)
            @test all(x -> real(x) > 0, na)
        end
        for na in (randn(elt, i, j), randn(elt, (i, j)))
            @test eltype(na) ≡ elt
            @test na isa NamedTensor
            @test inds(na) == Base.oneto.([i, j])
            @test !iszero(na)
        end
    end
    @testset "Shorthand constructors (eltype=unspecified)" begin
        i, j = Named.((2, 2), ("i", "j"))
        default_elt = Float64
        for na in (zeros(i, j), zeros((i, j)))
            @test eltype(na) ≡ default_elt
            @test na isa NamedTensor
            @test inds(na) == Base.oneto.([i, j])
            @test iszero(na)
        end
        for na in (rand(i, j), rand((i, j)))
            @test eltype(na) ≡ default_elt
            @test na isa NamedTensor
            @test inds(na) == Base.oneto.([i, j])
            @test !iszero(na)
            @test all(x -> real(x) > 0, na)
        end
        for na in (randn(i, j), randn((i, j)))
            @test eltype(na) ≡ default_elt
            @test na isa NamedTensor
            @test inds(na) == Base.oneto.([i, j])
            @test !iszero(na)
        end
    end
    @testset "show" begin
        a = NamedTensor([1 2; 3 4], ("i", "j"))
        @test sprint(show, "text/plain", a) ==
            "NamedOneTo(2, \"i\")×NamedOneTo(2, \"j\") " *
            "$NamedTensor{String}:\n" *
            "2×2 Matrix{Int64}:\n 1  2\n 3  4"

        a = NamedTensor([1 2; 3 4], ("i", "j"))
        @test sprint(show, a) ==
            "[1 2; 3 4][NamedOneTo(2, \"i\"), NamedOneTo(2, \"j\")]"
    end

    @testset "@names" begin
        x = @names x
        y, z = @names y z
        a, b, c = @names a[1:2] b[1:2, 1:2] c[2:3, [1, 2]]
        @test x == Name(:x)
        @test y == Name(:y)
        @test z == Name(:z)
        @test size(a) == (2,)
        @test a == [Name(:a_1), Name(:a_2)]
        @test size(b) == (2, 2)
        @test b == [
            Name(:b_1_1) Name(:b_1_2)
            Name(:b_2_1) Name(:b_2_2)
        ]
        @test size(c) == (2, 2)
        @test c == [
            Name(:c_2_1) Name(:c_2_2)
            Name(:c_3_1) Name(:c_3_2)
        ]
    end

    @testset "view with a subset of named indices" begin
        i, j, k = NamedOneTo(2, "i"), NamedOneTo(3, "j"), NamedOneTo(4, "k")
        a = randn(i, j, k)
        v = view(a, j[2:3])
        @test names(v) == names(a)
        @test unnamed(v) == unnamed(a)[:, 2:3, :]
        @test unnamed(v) === view(unnamed(a), :, (2:3), :)
        @test unnamed(view(a, k[1:2], i[2:2])) == unnamed(a)[2:2, :, 1:2]
        @test unnamed(a[j => 2:3]) == unnamed(a)[:, 2:3, :]
        @test unnamed(view(a, j => 2:3)) == unnamed(a)[:, 2:3, :]
        s = view(a, j[2])
        @test collect(names(s)) == collect(names(a))[[1, 3]]
        @test unnamed(s) == unnamed(a)[:, 2, :]
        @test unnamed(view(a, k[1:4], i[1:2], j[1:3])) == unnamed(a)
        l = NamedOneTo(2, "l")
        @test_throws NameMismatch view(a, l[1:2])
        @test_throws NameMismatch view(a, j[1:1], j[2:2])
    end
end
