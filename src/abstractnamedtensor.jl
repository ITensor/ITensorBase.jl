using LinearAlgebra: LinearAlgebra
using Random: Random
using TensorAlgebra: TensorAlgebra, parenttype, permuteddims, zero!

# Some of the interface is inspired by:
# https://github.com/NamedTensor/ITensors.jl
# https://github.com/invenia/NamedDims.jl
# https://github.com/mcabbott/NamedPlus.jl
# https://pytorch.org/docs/stable/named_tensor.html

"""
    AbstractNamedTensor{DimName}

Supertype for tensors whose dimensions are labeled by names of type `DimName` rather
than ordered by position. Subtypes such as [`NamedTensor`](@ref) line their dimensions up
by name under contraction, addition, and indexing. Unlike an `AbstractArray`, the rank
and element type live in the data rather than the type, so `ndims` and `eltype` are not
fixed at the type level.

See also [`NamedTensor`](@ref), [`names`](@ref), [`inds`](@ref).
"""
abstract type AbstractNamedTensor{DimName} end

# Rank and element type live in the data, not the type, so the type-level `ndims`
# is `Any` (like `eltype(Array)`). `AbstractNamedTensor` is not an `AbstractArray`: the
# array-like surface it needs (indexing, broadcasting, arithmetic, iteration) is
# supplied directly below rather than inherited.
Base.ndims(::Type{<:AbstractNamedTensor}) = Any

"""
    names(a::AbstractNamedTensor)
    names(a::AbstractNamedTensor, dim::Int)

The dimension names of `a`, as a collection in dimension order. The second form returns
the name of dimension `dim`. `Base.names` is an equivalent spelling that forwards here,
so either can be called; a new tensor type overloads `ITensorBase.names`.

# Examples

```jldoctest
julia> a = NamedTensor(zeros(2, 3), (:i, :j));

julia> names(a)
2-element Vector{Symbol}:
 :i
 :j

julia> names(a, 2)
:j
```

See also [`inds`](@ref), [`NamedTensor`](@ref).
"""
function names end

names(a::AbstractNamedTensor) = throw(MethodError(names, a))
function names(a::AbstractNamedTensor, dim::Int)
    return names(a)[dim]
end

Base.names(a::AbstractNamedTensor) = names(a)
Base.names(a::AbstractNamedTensor, dim::Int) = names(a, dim)

# `nametype` (documented with the named-array methods in `named.jl`) reports the type of an
# individual dimension name. `AbstractNamedTensor` is a separate hierarchy from
# `AbstractNamedArray`, so it needs its own methods.
nametype(a::AbstractNamedTensor) = nametype(typeof(a))
nametype(::Type{<:AbstractNamedTensor{DimName}}) where {DimName} = DimName
nametype(::Type{<:AbstractNamedTensor}) = Any

# Unwrapping the names (named-array interface).
# TODO: Use `IsNamed` trait?
unnamed(a::AbstractNamedTensor) = throw(MethodError(unnamed, a))
function unnamed(a::AbstractNamedTensor, nms)
    return _permuteddims_to(unnamed(a), getperm(names(a), nms))
end
# Function barrier: `unnamed(a)` is abstractly typed, so dispatching on the concrete array here
# makes `ndims` a compile-time constant. Building the permutation as an `ntuple(…, Val(ndims))`
# (an `NTuple{N,Int}`) rather than `Tuple(perm)` (a length-non-inferrable `Tuple{Vararg{Int}}`)
# lets `permuteddims` build a concretely-typed wrapper, roughly halving the permute cost. Using
# `TensorAlgebra.ndims` and leaving `array` unrestricted covers non-`AbstractArray` backends such
# as a `TensorMap`, whose permuted view is a `TensorAlgebra.PermutedDims` rather than a
# `Base.PermutedDimsArray`.
@noinline function _permuteddims_to(array, perm)
    return permuteddims(array, ntuple(i -> perm[i], Val(TensorAlgebra.ndims(array))))
end
unname(a::AbstractNamedTensor, inds) = unnamed(align(a, inds))

"""
    inds(a::AbstractNamedTensor)
    inds(a::AbstractNamedTensor, dim::Int)

The named axes (indices) of `a`, as a `Vector` with one entry per dimension. Each entry
pairs a dimension's axis with its name. The second form returns the index of dimension
`dim`. Compare with [`names`](@ref), which returns just the names without the axes. The
`axes` function returns the same indices as a `Tuple`, which the `AbstractArray` interface
relies on; `inds` returns a `Vector` because the indices are most often manipulated as a
collection (`filter`, `setdiff`, `union`).

# Examples

```jldoctest
julia> a = NamedTensor(zeros(2, 3), (:i, :j));

julia> inds(a)
2-element Vector{NamedUnitRange{Symbol, Int64, Base.OneTo{Int64}}}:
 NamedOneTo(2, :i)
 NamedOneTo(3, :j)

julia> inds(a, 1)
NamedOneTo(2, :i)
```
"""
function inds end
inds(a::AbstractNamedTensor) = collect(axes(a))
inds(a::AbstractNamedTensor, dim::Int) = axes(a)[dim]

isnamed(::Type{<:AbstractNamedTensor}) = true

function findname(a::AbstractNamedTensor, n)
    return findfirst(==(name(n)), names(a))
end
findnames(a::AbstractNamedTensor, ns) = Base.Fix1(findname, a).(ns)

dimname_isequal(x) = Base.Fix1(dimname_isequal, x)
dimname_isequal(x, y) = isequal(x, y)

dimname_isequal(r1::AbstractNamedArray, r2::AbstractNamedArray) = isequal(r1, r2)
dimname_isequal(r1::AbstractNamedArray, r2) = name(r1) == r2
dimname_isequal(r1, r2::AbstractNamedArray) = r1 == name(r2)

dimname_isequal(r1::AbstractNamedArray, r2::Name) = name(r1) == name(r2)
dimname_isequal(r1::Name, r2::AbstractNamedArray) = name(r1) == name(r2)

dimname_isequal(r1::NamedUnitRange, r2::NamedUnitRange) = isequal(r1, r2)
dimname_isequal(r1::NamedUnitRange, r2) = name(r1) == r2
dimname_isequal(r1, r2::NamedUnitRange) = r1 == name(r2)

dimname_isequal(r1::NamedUnitRange, r2::Name) = name(r1) == name(r2)
dimname_isequal(r1::Name, r2::NamedUnitRange) = name(r1) == name(r2)

function to_inds(a::AbstractNamedTensor, dims)
    is = Base.Fix1(findname, a).(name.(dims))
    return Base.Fix1(inds, a).(is)
end

#=
    namedtensorof(a::AbstractNamedTensor, b)

Construct a named tensor with the dimension names of `a`
and with the data from `b`. The parent `b` is usually an `AbstractArray` but may be any
object a `NamedTensor` can wrap (e.g. a TensorKit `TensorMap`), so `copy`/`zero` of a
named tensor round-trip through whatever backend `unnamed(a)` uses.
=#
function namedtensorof(a::AbstractNamedTensor, b)
    return NamedTensor(b, names(a))
end

# TODO: Move to `utils.jl` file.
# TODO: Use `Base.indexin`?
function getperm(x, y; isequal = isequal)
    return map(yᵢ -> findfirst(isequal(yᵢ), x), y)
end

# TODO: Move to `utils.jl` file.
function checked_indexin(x, y)
    I = indexin(x, y)
    return something.(I)
end

function checked_indexin(x::Number, y)
    return findfirst(==(x), y)
end

function checked_indexin(x::AbstractUnitRange, y::AbstractUnitRange)
    return findfirst(==(first(x)), y):findfirst(==(last(x)), y)
end

Base.copy(a::AbstractNamedTensor) = namedtensorof(a, copy(unnamed(a)))
Base.zero(a::AbstractNamedTensor) = namedtensorof(a, zero(unnamed(a)))

# `CartesianIndices` of a named tensor is the parent's, via the named axes (as the
# `AbstractArray` fallback did through `axes`).
Base.CartesianIndices(a::AbstractNamedTensor) = CartesianIndices(axes(a))

# Eager conjugation reuses the linear-combination broadcast machinery: `conj.(a)` lowers to a
# `ConjBroadcasted` leaf that the op primitives absorb (folding `conj` into their `op` flag) and
# materializes into an all-codomain destination with dualized axes. This keeps one conjugation
# mechanism shared by the lazy `conj.` path and eager `conj`, so a non-`AbstractArray` backend
# (a `TensorMap`) needs no separate eager hook. The default `AbstractArray` `conj` would instead
# map over elements without dualizing the axes, silently changing the contraction convention for
# graded tensors.
Base.conj(a::AbstractNamedTensor) = conj.(a)

function TensorAlgebra.conjed(a::AbstractNamedTensor)
    return namedtensorof(a, TensorAlgebra.conjed(unnamed(a)))
end

# `LinearAlgebra.normalize` infers result eltype via `typeof(first(a)/nrm)`, which
# scalar-indexes block-structured storage. `a / norm(a, p)` already preserves names.
function LinearAlgebra.normalize(a::AbstractNamedTensor, p::Real = 2)
    return a / LinearAlgebra.norm(a, p)
end
function LinearAlgebra.normalize!(a::AbstractNamedTensor, p::Real = 2)
    LinearAlgebra.normalize!(unnamed(a), p)
    return a
end

# Elementwise and scalar arithmetic. `AbstractArray` routes these through
# broadcasting; supply them directly now that the supertype is gone.
Base.:+(a1::AbstractNamedTensor, a2::AbstractNamedTensor) = a1 .+ a2
Base.:-(a1::AbstractNamedTensor, a2::AbstractNamedTensor) = a1 .- a2
Base.:-(a::AbstractNamedTensor) = broadcast(-, a)
Base.:*(a::AbstractNamedTensor, x::Number) = a .* x
Base.:*(x::Number, a::AbstractNamedTensor) = x .* a
Base.:/(a::AbstractNamedTensor, x::Number) = a ./ x

# Forward `Random.randn!` / `Random.rand!` to the concrete storage so they
# see the runtime eltype.
function Random.randn!(rng::Random.AbstractRNG, a::AbstractNamedTensor)
    Random.randn!(rng, unnamed(a))
    return a
end
function Random.rand!(rng::Random.AbstractRNG, a::AbstractNamedTensor)
    Random.rand!(rng, unnamed(a))
    return a
end

function Base.copyto!(a_dest::AbstractNamedTensor, a_src::AbstractNamedTensor)
    a′_dest = unnamed(a_dest)
    # TODO: Use `unnamed` to do the permutations lazily.
    a′_src = unname(a_src, axes(a_dest))
    copyto!(a′_dest, a′_src)
    return a_dest
end

# Conversion

# These are defined since the Base versions assume the eltype and ndims are known
# at compile time, which isn't true for ITensors.
# Workaround: `Array(::TensorKit.AbstractTensorMap)` is not defined yet (it should be), so a
# TensorKit-backed ITensor cannot densify through the plain `Array(unnamed(a))`. Go through
# `convert(Array, ...)`, which TensorKit does support, and restore the copy the `Array` constructor
# would have made (`convert` returns the storage unchanged when it is already an `Array`). Once
# TensorKit defines `Array(::AbstractTensorMap)`, simplify this back to `Array(unnamed(a))`.
function Base.Array(a::AbstractNamedTensor)
    array = convert(Array, unnamed(a))
    return array === unnamed(a) ? copy(array) : array
end
Base.Array{T}(a::AbstractNamedTensor) where {T} = Array{T}(unnamed(a))
Base.Array{T, N}(a::AbstractNamedTensor) where {T, N} = Array{T, N}(unnamed(a))
# Catches the bare `Matrix`/`Vector` (`Array{T, N} where T`, ndims fixed), defaulting the eltype.
Base.Array{<:Any, N}(a::AbstractNamedTensor) where {N} = Array{eltype(a), N}(a)

# Read the parent's axes through TensorAlgebra's interface (not `Base.axes`) so a non-array
# backend like a TensorMap, whose axes are its native spaces, is supported.
function Base.axes(a::AbstractNamedTensor)
    return namedaxes(TensorAlgebra.axes(unnamed(a)), names(a))
end
# A function barrier: an `ITensor`'s parent is untyped, so its axes are only known at runtime.
# The names are indexed by position rather than converted with `Tuple`, since they may be stored
# in a `Vector` whose length is unknown to the compiler.
namedaxes(axs::Tuple, ns) = ntuple(i -> NamedUnitRange(axs[i], ns[i]), Val(length(axs)))
function Base.size(a::AbstractNamedTensor)
    return length.(axes(a))
end

# An NamedTensor has no single name, so `length` is the plain element count. It is the
# product of the (now plain `Int`) per-dimension sizes.
Base.length(a::AbstractNamedTensor) = prod(size(a))

# Circumvent issue when ndims isn't known at compile time.
Base.axes(a::AbstractNamedTensor, d) = axes(a)[d]

# Circumvent issue when ndims isn't known at compile time.
Base.size(a::AbstractNamedTensor, d) = size(a)[d]

# Circumvent issue when ndims isn't known at compile time. Read through TensorAlgebra's
# interface (not `Base.ndims`) so a non-array backend like a TensorMap is supported.
Base.ndims(a::AbstractNamedTensor) = TensorAlgebra.ndims(unnamed(a))

# Circumvent issue when eltype isn't known at compile time.
Base.eltype(a::AbstractNamedTensor) = eltype(unnamed(a))

# In-place `zero!`/`scale!`/`scaleadd!`/`twist!` of a named tensor, delegating to the unnamed
# parent array. `scaleadd!` aligns `x` to `y`'s dimension order by name (the named analogue of the
# identity-permutation `scaleadd!` on plain arrays) and does the block-wise permute-add on the
# parents, so it never routes through a broadcast that aliases the destination with an operand.
# `twist!` takes the dimensions to twist as names or indices rather than as positions, so a caller
# does not have to know the parent's dimension order.
TensorAlgebra.zero!(a::AbstractNamedTensor) = (zero!(unnamed(a)); a)
function TensorAlgebra.scale!(a::AbstractNamedTensor, α::Number)
    TensorAlgebra.scale!(unnamed(a), α)
    return a
end
function TensorAlgebra.scaleadd!(
        y::AbstractNamedTensor, x::AbstractNamedTensor, α::Number, β::Number
    )
    TensorAlgebra.scaleadd!(unnamed(y), unnamed(x, names(y)), α, β)
    return y
end
function TensorAlgebra.twist!(a::AbstractNamedTensor, inds)
    TensorAlgebra.twist!(unnamed(a), findnames(a, inds))
    return a
end

# Name-aware `VectorInterface` methods so ITensors can drive iterative solvers such as
# `KrylovKit.eigsolve`, which push their Krylov vectors through `VectorInterface`. The generic
# `AbstractArray` fallbacks are not name-aware, and the in-place methods forward to the name-aware
# `TensorAlgebra` methods above rather than an aliasing in-place broadcast.
using VectorInterface: VectorInterface as VI
VI.scalartype(a::AbstractNamedTensor) = VI.scalartype(unnamed(a))
function VI.scalartype(a::AbstractArray{<:AbstractNamedTensor})
    return mapreduce(VI.scalartype, promote_type, a; init = Bool)
end

function VI.zerovector(a::AbstractNamedTensor, ::Type{S}) where {S <: Number}
    return VI.zerovector!(similar(a, S))
end
VI.zerovector!(a::AbstractNamedTensor) = zero!(a)
VI.zerovector!!(a::AbstractNamedTensor) = VI.zerovector!(a)
# `VectorInterface` derives the rest: `zerovector(a)` defaults `S` to `scalartype(a)`, and
# `zerovector!!(a, S)` recycles via `zerovector!!(a)` or widens via `zerovector(a, S)`.

# Out-of-place `scale`/`add` allocate a destination of the promoted scalar type (via the public
# `Base.promote_op`, since `VectorInterface`'s `promote_scale`/`promote_add` are internal), so
# scaling a real tensor by a complex coefficient widens to a complex result.
function VI.scale(a::AbstractNamedTensor, α::Number)
    T = Base.promote_op(VI.scale, VI.scalartype(a), typeof(α))
    return VI.scale!(similar(a, T), a, α)
end
VI.scale!(a::AbstractNamedTensor, α::Number) = TensorAlgebra.scale!(a, α)
function VI.scale!(b::AbstractNamedTensor, a::AbstractNamedTensor, α::Number)
    return TensorAlgebra.scaleadd!(b, a, α, false)
end
# The `!!` methods fall back to out-of-place allocation when the destination can't hold the result.
function VI.scale!!(a::AbstractNamedTensor, α::Number)
    T = Base.promote_op(VI.scale, VI.scalartype(a), typeof(α))
    T <: VI.scalartype(a) || return VI.scale(a, α)
    return VI.scale!(a, α)
end
function VI.scale!!(b::AbstractNamedTensor, a::AbstractNamedTensor, α::Number)
    T = Base.promote_op(VI.scale, VI.scalartype(a), typeof(α))
    T <: VI.scalartype(b) || return VI.scale(a, α)
    return VI.scale!(b, a, α)
end

function VI.add(y::AbstractNamedTensor, x::AbstractNamedTensor, α::Number, β::Number)
    T = Base.promote_op(VI.add, VI.scalartype(y), VI.scalartype(x), typeof(α), typeof(β))
    return VI.add!(VI.scale!(similar(y, T), y, β), x, α, true)
end
function VI.add!(y::AbstractNamedTensor, x::AbstractNamedTensor, α::Number, β::Number)
    return TensorAlgebra.scaleadd!(y, x, α, β)
end
function VI.add!!(y::AbstractNamedTensor, x::AbstractNamedTensor, α::Number, β::Number)
    T = Base.promote_op(VI.add, VI.scalartype(y), VI.scalartype(x), typeof(α), typeof(β))
    T <: VI.scalartype(y) || return VI.add(y, x, α, β)
    return VI.add!(y, x, α, β)
end
# `VectorInterface` derives the two- and three-argument `add`/`add!`/`add!!` from these, defaulting
# the omitted coefficients to `One()`.

VI.inner(x::AbstractNamedTensor, y::AbstractNamedTensor) = LinearAlgebra.dot(x, y)

Base.axes(a::AbstractNamedTensor, dimname::Name) = axes(a, findname(a, dimname))
Base.size(a::AbstractNamedTensor, dimname::Name) = size(a, findname(a, dimname))

# Lowered through `TensorAlgebra.similar_map` (all-codomain, so identical to
# `similar(parent, elt, axes)` for dense) so non-`AbstractArray` backends whose `similar`
# wants a map-shaped space (e.g. a `TensorMap`) allocate through their own overload.
function similar_namedtensor(a::AbstractNamedTensor, elt::Type, ax)
    return NamedTensor(
        TensorAlgebra.similar_map(unnamed(a), elt, unnamed.(Tuple(ax)), ()),
        name.(ax)
    )
end
function similar_namedtensor(a::AbstractArray, elt::Type, ax)
    return NamedTensor(
        TensorAlgebra.similar_map(a, elt, unnamed.(Tuple(ax)), ()),
        name.(ax)
    )
end

# Base.similar gets the eltype at compile time.
Base.similar(a::AbstractNamedTensor) = similar(a, eltype(a))
function Base.similar(a::AbstractNamedTensor, elt::Type)
    return similar_namedtensor(a, elt)
end
function similar_namedtensor(a::AbstractNamedTensor, elt::Type)
    return namedtensorof(a, similar(unnamed(a), elt))
end

# This is defined explicitly since the Base version expects the eltype
# to be known at compile time, which isn't true for ITensors.
function Base.similar(
        a::AbstractArray, inds::Tuple{NamedUnitRange, Vararg{NamedUnitRange}}
    )
    return similar(a, eltype(a), inds)
end

function Base.similar(
        a::AbstractArray, elt::Type,
        inds::Tuple{NamedUnitRange, Vararg{NamedUnitRange}}
    )
    return similar_namedtensor(a, elt, inds)
end

# Same entry points with a named-tensor prototype. An `AbstractNamedTensor` is no longer
# an `AbstractArray`, so the methods above (which build a named tensor from a plain
# array prototype) no longer cover it.
function Base.similar(
        a::AbstractNamedTensor,
        inds::Tuple{NamedUnitRange, Vararg{NamedUnitRange}}
    )
    return similar(a, eltype(a), inds)
end
function Base.similar(
        a::AbstractNamedTensor, elt::Type,
        inds::Tuple{NamedUnitRange, Vararg{NamedUnitRange}}
    )
    return similar_namedtensor(a, elt, inds)
end

# Rank-0 (empty named axes): a scalar tensor on `a`'s backend, e.g. a backend-matched unit
# for a product accumulator. Spelled out separately because the tuple forms above require at
# least one `NamedUnitRange`.
Base.similar(a::AbstractNamedTensor, inds::Tuple{}) = similar(a, eltype(a), inds)
function Base.similar(a::AbstractNamedTensor, elt::Type, inds::Tuple{})
    return similar_namedtensor(a, elt, inds)
end

# Map-shaped allocator: a shell over the `codomain`/`domain` named axes following `a`'s
# backend, with the domain axes dualized in storage (as `TensorAlgebra.similar_map` does).
# Unlike the single-axis-tuple forms above (all-codomain), this carries a nontrivial domain,
# so a graded / `TensorMap` backend allocates the correct `codomain ← domain` block structure.
#
# `codomain`/`domain` are any iterable of named axes (tuple or vector); the body is generic
# over the collection, so no conversion is needed.
function Base.similar(a::AbstractNamedTensor, codomain, domain)
    return similar(a, eltype(a), codomain, domain)
end
function Base.similar(a::AbstractNamedTensor, elt::Type, codomain, domain)
    raw = TensorAlgebra.similar_map(unnamed(a), elt, unnamed.(codomain), unnamed.(domain))
    return NamedTensor(raw, name.(codomain), name.(domain))
end

function setnames(a::AbstractNamedTensor, names)
    return NamedTensor(unnamed(a), names)
end

"""
    rename(a::AbstractNamedTensor, replacements::Pair...)
    rename(f, a::AbstractNamedTensor)

Return a tensor with the same data as `a` but with its dimension names replaced. The
first form takes `old => new` pairs, replacing matching names and leaving the rest
unchanged. The second form replaces each name with `f(name)`.

# Examples

```jldoctest
julia> a = NamedTensor(zeros(2, 3), (:i, :j));

julia> names(rename(a, :i => :k))
2-element Vector{Symbol}:
 :k
 :j
```

See also [`names`](@ref).
"""
function rename end
# `name` strips an `Index`/`NamedUnitRange` to its dimension name and passes a bare name
# through unchanged, so an index-keyed pair (`i => j`) relabels like the name-keyed pair
# (`name(i) => name(j)`). `names(a)` holds names, so a raw-index key would never match and
# silently no-op.
function rename(a::AbstractNamedTensor, replacements::Pair...)
    # Base's `replace(::AbstractArray)` with no pairs throws (unlike `replace(::AbstractString)`),
    # so short-circuit the empty case: with no replacements there is nothing to relabel.
    isempty(replacements) && return a
    replacements = map(p -> name(first(p)) => name(last(p)), replacements)
    new_names = replace(names(a), replacements...)
    return NamedTensor(unnamed(a), new_names)
end
function rename(f, a::AbstractNamedTensor)
    new_names = replace(f, names(a))
    return NamedTensor(unnamed(a), new_names)
end

# Name-based index-set algebra (the `commoninds`/etc. surface). Layered in three:
# small order-preserving set ops on arbitrary collections, the same ops keyed by index
# name, and the tensor-family functions built on top.

# Small-collection set operations keyed by a transform `by` (elements compare equal when
# `by(x) == by(y)`). These scan linearly rather than building `Set`s: Base's `Set`-based ops
# hash, and hashing a whole `Index` can be expensive or fall back to iterating a graded axis.
# The intersect/setdiff/union/symdiff forms return elements of the first argument as `Vector`s.
function smallintersect(a, b; by = identity)
    return (kb = Iterators.map(by, b); [x for x in a if by(x) ∈ kb])
end
function smallsetdiff(a, b; by = identity)
    return (kb = Iterators.map(by, b); [x for x in a if by(x) ∉ kb])
end
smallunion(a, b; by = identity) = vcat(collect(a), smallsetdiff(b, a; by))
smallsymdiff(a, b; by = identity) = vcat(smallsetdiff(a, b; by), smallsetdiff(b, a; by))
smallisdisjoint(a, b; by = identity) = (kb = Iterators.map(by, b); !any(x -> by(x) ∈ kb, a))
smallissubset(a, b; by = identity) = (kb = Iterators.map(by, b); all(x -> by(x) ∈ kb, a))
smallissetequal(a, b; by = identity) = smallissubset(a, b; by) && smallissubset(b, a; by)

# The small ops keyed by index name (`by = name`) rather than full `Index` equality. On a
# graded axis a shared bond appears as an index on one tensor and its dual (`conj`) on the
# other (same name, opposite arrow), so full-`Index` `==` misses it while the names match.
# On the dense backend the two coincide.
nameintersect(a, b) = smallintersect(a, b; by = name)
namesetdiff(a, b) = smallsetdiff(a, b; by = name)
nameunion(a, b) = smallunion(a, b; by = name)
namesymdiff(a, b) = smallsymdiff(a, b; by = name)
nameisdisjoint(a, b) = smallisdisjoint(a, b; by = name)
nameissubset(a, b) = smallissubset(a, b; by = name)
nameissetequal(a, b) = smallissetequal(a, b; by = name)

"""
    commoninds(a::AbstractNamedTensor, b::AbstractNamedTensor)

The indices shared by name between `a` and `b`, as a `Vector` in the order they appear in `a`.

# Examples

```jldoctest
julia> i, j, k = Index.((2, 3, 2));

julia> a, b = randn(i, j), randn(j, k);

julia> commoninds(a, b) == [j]
true
```

See also [`commonind`](@ref), [`uniqueinds`](@ref), [`hascommoninds`](@ref).
"""
commoninds(a::AbstractNamedTensor, b::AbstractNamedTensor) = nameintersect(inds(a), inds(b))

"""
    uniqueinds(a::AbstractNamedTensor, b::AbstractNamedTensor)

The indices of `a` that do not appear by name in `b`, as a `Vector` in the order they appear
in `a`.

# Examples

```jldoctest
julia> i, j, k = Index.((2, 3, 2));

julia> a, b = randn(i, j), randn(j, k);

julia> uniqueinds(a, b) == [i]
true
```

See also [`uniqueind`](@ref), [`commoninds`](@ref), [`noncommoninds`](@ref).
"""
uniqueinds(a::AbstractNamedTensor, b::AbstractNamedTensor) = namesetdiff(inds(a), inds(b))

"""
    unioninds(a::AbstractNamedTensor, b::AbstractNamedTensor)

The union by name of the indices of `a` and `b`, as a `Vector`: the indices of `a` followed
by the indices of `b` not already present in `a`.

# Examples

```jldoctest
julia> i, j, k = Index.((2, 3, 2));

julia> a, b = randn(i, j), randn(j, k);

julia> unioninds(a, b) == [i, j, k]
true
```

See also [`commoninds`](@ref), [`noncommoninds`](@ref).
"""
unioninds(a::AbstractNamedTensor, b::AbstractNamedTensor) = nameunion(inds(a), inds(b))

"""
    noncommoninds(a::AbstractNamedTensor, b::AbstractNamedTensor)

The indices not shared by name between `a` and `b` (the symmetric difference), as a `Vector`:
the indices unique to `a` followed by those unique to `b`.

# Examples

```jldoctest
julia> i, j, k = Index.((2, 3, 2));

julia> a, b = randn(i, j), randn(j, k);

julia> noncommoninds(a, b) == [i, k]
true
```

See also [`uniqueinds`](@ref), [`commoninds`](@ref).
"""
function noncommoninds(a::AbstractNamedTensor, b::AbstractNamedTensor)
    return namesymdiff(inds(a), inds(b))
end

"""
    hascommoninds(a::AbstractNamedTensor, b::AbstractNamedTensor)

Whether `a` and `b` share any index by name.

# Examples

```jldoctest
julia> i, j, k = Index.((2, 3, 2));

julia> a, b = randn(i, j), randn(j, k);

julia> hascommoninds(a, b)
true
```

See also [`commoninds`](@ref).
"""
function hascommoninds(a::AbstractNamedTensor, b::AbstractNamedTensor)
    return !nameisdisjoint(inds(a), inds(b))
end

"""
    commonind(a::AbstractNamedTensor, b::AbstractNamedTensor)

The single index shared by name between `a` and `b`. Errors unless there is exactly one
shared index. Use [`trycommonind`](@ref) to get `nothing` instead of an error.

# Examples

```jldoctest
julia> i, j, k = Index.((2, 3, 2));

julia> a, b = randn(i, j), randn(j, k);

julia> commonind(a, b) == j
true
```

See also [`commoninds`](@ref), [`uniqueind`](@ref).
"""
commonind(a::AbstractNamedTensor, b::AbstractNamedTensor) = only(commoninds(a, b))

"""
    uniqueind(a::AbstractNamedTensor, b::AbstractNamedTensor)

The single index of `a` that does not appear by name in `b`. Errors unless there is exactly
one such index. Use [`tryuniqueind`](@ref) to get `nothing` instead of an error.

# Examples

```jldoctest
julia> i, j, k = Index.((2, 3, 2));

julia> a, b = randn(i, j), randn(j, k);

julia> uniqueind(a, b) == i
true
```

See also [`uniqueinds`](@ref), [`commonind`](@ref).
"""
uniqueind(a::AbstractNamedTensor, b::AbstractNamedTensor) = only(uniqueinds(a, b))

"""
    noncommonind(a::AbstractNamedTensor, b::AbstractNamedTensor)

The single index not shared by name between `a` and `b` (the symmetric difference). Errors
unless there is exactly one such index. Use [`trynoncommonind`](@ref) to get `nothing` instead
of an error.

# Examples

```jldoctest
julia> i, j, k = Index.((2, 3, 2));

julia> a, b = randn(i, j), randn(i, j, k);

julia> noncommonind(a, b) == k
true
```

See also [`noncommoninds`](@ref), [`uniqueind`](@ref).
"""
noncommonind(a::AbstractNamedTensor, b::AbstractNamedTensor) = only(noncommoninds(a, b))

"""
    trycommonind(a::AbstractNamedTensor, b::AbstractNamedTensor)

The single index shared by name between `a` and `b`, or `nothing` if they share no index or
more than one. The non-erroring counterpart of [`commonind`](@ref).

# Examples

```jldoctest
julia> i, j, k = Index.((2, 3, 2));

julia> a, b = randn(i, j), randn(j, k);

julia> trycommonind(a, b) == j
true

julia> isnothing(trycommonind(a, randn(k)))
true
```
"""
function trycommonind(a::AbstractNamedTensor, b::AbstractNamedTensor)
    cs = commoninds(a, b)
    return length(cs) == 1 ? only(cs) : nothing
end

"""
    tryuniqueind(a::AbstractNamedTensor, b::AbstractNamedTensor)

The single index of `a` that does not appear by name in `b`, or `nothing` if there is no such
index or more than one. The non-erroring counterpart of [`uniqueind`](@ref).

# Examples

```jldoctest
julia> i, j, k = Index.((2, 3, 2));

julia> a, b = randn(i, j), randn(j, k);

julia> tryuniqueind(a, b) == i
true
```
"""
function tryuniqueind(a::AbstractNamedTensor, b::AbstractNamedTensor)
    us = uniqueinds(a, b)
    return length(us) == 1 ? only(us) : nothing
end

"""
    trynoncommonind(a::AbstractNamedTensor, b::AbstractNamedTensor)

The single index not shared by name between `a` and `b` (the symmetric difference), or
`nothing` if there is no such index or more than one. The non-erroring counterpart of
[`noncommonind`](@ref).

# Examples

```jldoctest
julia> i, j, k = Index.((2, 3, 2));

julia> a, b = randn(i, j), randn(i, j, k);

julia> trynoncommonind(a, b) == k
true

julia> isnothing(trynoncommonind(randn(i, j), randn(j, k)))
true
```
"""
function trynoncommonind(a::AbstractNamedTensor, b::AbstractNamedTensor)
    ncs = noncommoninds(a, b)
    return length(ncs) == 1 ? only(ncs) : nothing
end

# `Base.isempty(a::AbstractArray)` is defined as `length(a) == 0`,
# which involves comparing a named integer to an unnamed integer
# which isn't well defined.
Base.isempty(a::AbstractNamedTensor) = isempty(unnamed(a))

# Define this on objects rather than types in case the wrapper type
# isn't known at compile time, like for the NamedTensor type.
Base.IndexStyle(a::AbstractNamedTensor) = IndexStyle(unnamed(a))
Base.eachindex(a::AbstractNamedTensor) = eachindex(unnamed(a))

# Iteration, keys, and pairs forward to the parent (these were previously inherited
# from `AbstractArray`).
Base.iterate(a::AbstractNamedTensor, state...) = iterate(unnamed(a), state...)
Base.keys(a::AbstractNamedTensor) = keys(unnamed(a))
Base.pairs(a::AbstractNamedTensor) = pairs(unnamed(a))

# Multi-argument `eachindex` dispatches on the named index style, as the
# `AbstractArray` version did.
function Base.eachindex(a1::AbstractNamedTensor, a_rest::AbstractNamedTensor...)
    return eachindex(IndexStyle(a1, a_rest...), a1, a_rest...)
end

# Cartesian indices with names attached.
struct NamedIndexCartesian <: IndexStyle end

# When multiple named dims arrays are involved, use the named
# dimensions.
function Base.IndexStyle(a1::AbstractNamedTensor, a2::AbstractNamedTensor)
    return NamedIndexCartesian()
end
# Define promotion of index styles.
Base.IndexStyle(s1::NamedIndexCartesian, s2::NamedIndexCartesian) = NamedIndexCartesian()
Base.IndexStyle(s1::IndexStyle, s2::NamedIndexCartesian) = NamedIndexCartesian()
Base.IndexStyle(s1::NamedIndexCartesian, s2::IndexStyle) = NamedIndexCartesian()

# Like CartesianIndex but with named dimensions.
struct NamedCartesianIndex{N, Index <: Tuple{Vararg{NamedInteger, N}}} <:
    Base.AbstractCartesianIndex{N}
    I::Index
end
NamedCartesianIndex(I::NamedInteger...) = NamedCartesianIndex(I)
Base.Tuple(I::NamedCartesianIndex) = I.I
function Base.show(io::IO, I::NamedCartesianIndex)
    print(io, "NamedCartesianIndex")
    show(io, Tuple(I))
    return nothing
end

# Like CartesianIndices but with named dimensions.
struct NamedCartesianIndices{
        N,
        DimName,
        Indices <: Tuple{Vararg{NamedUnitRange, N}},
        Index <: Tuple{Vararg{NamedInteger, N}},
    } <: AbstractNamedTensor{DimName}
    indices::Indices
    function NamedCartesianIndices(indices::Tuple{Vararg{NamedUnitRange}})
        dimname = eltype(name.(indices))
        return new{length(indices), dimname, typeof(indices), Tuple{eltype.(indices)...}}(
            indices
        )
    end
end
# The element type is no longer carried by the (rank-erased) supertype, so recover
# it from the stored index-tuple parameter.
function Base.eltype(
        ::Type{<:NamedCartesianIndices{N, <:Any, <:Any, Index}}
    ) where {N, Index}
    return NamedCartesianIndex{N, Index}
end
Base.eltype(I::NamedCartesianIndices) = eltype(typeof(I))
Base.axes(I::NamedCartesianIndices) = (only ∘ axes).(I.indices)
Base.size(I::NamedCartesianIndices) = length.(I.indices)

function Base.getindex(a::NamedCartesianIndices{N}, I::Vararg{Int, N}) where {N}
    index = map(a.indices, I) do r, i
        return r[i]
    end
    return NamedCartesianIndex(index)
end

function unnamed(I::NamedCartesianIndices)
    return CartesianIndices(unnamed.(I.indices))
end

# Iterating yields `NamedCartesianIndex`es. The generic `AbstractNamedTensor`
# iteration forwards to `unnamed`, which here is a plain `CartesianIndices`, so
# convert each parent index back through `getindex`.
function Base.iterate(I::NamedCartesianIndices, state...)
    y = iterate(unnamed(I), state...)
    isnothing(y) && return nothing
    cartesian, next_state = y
    return I[Tuple(cartesian)...], next_state
end

function Base.eachindex(
        ::NamedIndexCartesian,
        a1::AbstractNamedTensor,
        a_rest::AbstractNamedTensor...
    )
    all(a -> issetequal(names(a1), names(a)), a_rest) ||
        throw(NameMismatch("Dimension name mismatch $(names.((a1, a_rest...)))."))
    # TODO: Check the shapes match.
    return NamedCartesianIndices(axes(a1))
end

# `unname` (eager), not `unnamed` (lazy view): reducing over a lazy permuted view
# scalar-indexes, which graded arrays forbid.

# Base version ignores dimension names.
# TODO: Use `mapreduce(isequal, &&, a1, a2)`?
function Base.isequal(a1::AbstractNamedTensor, a2::AbstractNamedTensor)
    issetequal(names(a1), names(a2)) || return false
    return isequal(unnamed(a1), unname(a2, names(a1)))
end

# Base version ignores dimension names. When the names are already in the same order the
# storage is compared as is, without a permute, which some storage types (such as the diagonal
# from a graded SVD) can't do in place.
# TODO: Use `mapreduce(==, &&, a1, a2)`?
# TODO: Handle `missing` values properly.
function Base.:(==)(a1::AbstractNamedTensor, a2::AbstractNamedTensor)
    issetequal(names(a1), names(a2)) || return false
    names(a1) == names(a2) && return unnamed(a1) == unnamed(a2)
    return unnamed(a1) == unname(a2, names(a1))
end

# Base version ignores dimension names.
function Base.isapprox(a1::AbstractNamedTensor, a2::AbstractNamedTensor; kwargs...)
    issetequal(names(a1), names(a2)) || return false
    names(a1) == names(a2) && return isapprox(unnamed(a1), unnamed(a2); kwargs...)
    return isapprox(unnamed(a1), unname(a2, names(a1)); kwargs...)
end

Base.iszero(a::AbstractNamedTensor) = iszero(unnamed(a))

# Generalization of `Base.sort` to Tuples for Julia v1.10 compatibility.
# TODO: Remove when we drop support for Julia v1.10.
_sort(x; kwargs...) = sort(x; kwargs...)
_sort(x::NTuple{N}; kwargs...) where {N} = NTuple{N}(sort(collect(x); kwargs...))

function Base.hash(a::AbstractNamedTensor, h::UInt64)
    h = hash(:NamedTensor, h)
    a′ = aligned(a, _sort(names(a)))
    h = hash(unnamed(a′), h)
    for i in axes(a′)
        h = hash(i, h)
    end
    return h
end

# Indexing.

# Scalar indexing

Base.firstindex(a::AbstractNamedTensor) = firstindex(unnamed(a))
Base.lastindex(a::AbstractNamedTensor) = lastindex(unnamed(a))

function Base.firstindex(a::AbstractNamedTensor, d)
    return FirstIndex(a, d)
end

function Base.lastindex(a::AbstractNamedTensor, d)
    return LastIndex(a, d)
end

# Redefine generic definition which expects `axes(a)` to
# return a Tuple.
function Base.to_indices(a::AbstractNamedTensor, I::Tuple)
    return to_indices(a, Tuple(axes(a)), I)
end
# Fix ambiguity error with Base.
function Base.to_indices(
        a::AbstractNamedTensor,
        I::Tuple{Union{Integer, CartesianIndex}}
    )
    return to_indices(a, Tuple(axes(a)), I)
end
function Base.checkbounds(::Type{Bool}, a::AbstractNamedTensor, I::Int...)
    return checkbounds(Bool, unnamed(a), I...)
end

function Base.to_indices(
        a::AbstractNamedTensor, I::Tuple{NamedInteger, Vararg{NamedInteger}}
    )
    perm = getperm(name.(I), names(a))
    # TODO: Throw a `NameMismatch` error.
    @assert isperm(perm)
    I = map(p -> I[p], perm)
    return map(axes(a), I) do dimname, i
        return checked_indexin(unnamed(i), unnamed(dimname))
    end
end
function Base.to_indices(
        a::AbstractNamedTensor, I::Tuple{Pair{<:Any, Int}, Vararg{Pair{<:Any, Int}}}
    )
    inds = to_inds(a, first.(I))
    return to_indices(a, map((i, name) -> name[i], last.(I), inds))
end
function Base.to_indices(a::AbstractNamedTensor, I::Tuple{Pair, Vararg{Pair}})
    inds = to_inds(a, first.(I))
    return map((i, name) -> name[i], last.(I), inds)
end

function Base.to_indices(a::AbstractNamedTensor, I::Tuple{NamedCartesianIndex})
    return to_indices(a, Tuple(only(I)))
end

function Base.getindex(a::AbstractNamedTensor, I...)
    return getindex(a, to_indices(a, I)...)
end

function Base.getindex(a::AbstractNamedTensor, I1::Int, Irest::Int...)
    return getindex(unnamed(a), I1, Irest...)
end
function Base.getindex(
        a::AbstractNamedTensor, I1::NamedInteger, Irest::NamedInteger...
    )
    return getindex(a, to_indices(a, (I1, Irest...))...)
end
# Routed through `TensorAlgebra.scalar` (default `a[]`) so non-`AbstractArray` backends
# without trivial-sector scalar indexing (e.g. a `TensorMap`) can overload it.
function Base.getindex(a::AbstractNamedTensor)
    return TensorAlgebra.scalar(unnamed(a))
end
# Linear indexing.
function Base.getindex(a::AbstractNamedTensor, I::Int)
    return getindex(unnamed(a), I)
end

function Base.setindex!(a::AbstractNamedTensor, value, I1::Int, Irest::Int...)
    setindex!(unnamed(a), value, I1, Irest...)
    return a
end
function Base.setindex!(a::AbstractNamedTensor, value, I::CartesianIndex)
    setindex!(a, value, to_indices(a, (I,))...)
    return a
end

function Base.setindex!(
        a::AbstractNamedTensor, value, I1::NamedInteger,
        Irest::NamedInteger...
    )
    setindex!(a, value, to_indices(a, (I1, Irest...))...)
    return a
end
function Base.setindex!(a::AbstractNamedTensor, value, I::NamedCartesianIndex)
    setindex!(a, value, to_indices(a, (I,))...)
    return a
end
function Base.setindex!(a::AbstractNamedTensor, value, I1::Pair, Irest::Pair...)
    setindex!(a, value, to_indices(a, (I1, Irest...))...)
    return a
end
function Base.setindex!(a::AbstractNamedTensor, value)
    setindex!(unnamed(a), value)
    return a
end
# Linear indexing.
function Base.setindex!(a::AbstractNamedTensor, value, I::Int)
    setindex!(unnamed(a), value, I)
    return a
end

function Base.isassigned(a::AbstractNamedTensor, I::Int...)
    return isassigned(unnamed(a), I...)
end

# Slicing

# Like `const ViewIndex = Union{Real,AbstractArray}`.
const NamedViewIndex =
    Union{NamedInteger, NamedUnitRange, AbstractNamedArray}

using ArrayLayouts: ArrayLayouts, MemoryLayout

abstract type AbstractNamedTensorLayout <: MemoryLayout end
struct NamedTensorLayout{ParentLayout} <: AbstractNamedTensorLayout end

function ArrayLayouts.MemoryLayout(arrtype::Type{<:AbstractNamedTensor})
    return NamedTensorLayout{typeof(MemoryLayout(parenttype(arrtype)))}()
end

function ArrayLayouts.sub_materialize(::NamedTensorLayout, a, ax)
    return copy(a)
end

# Attaching names to a bare parent is not slicing, so this accepts any parent a `NamedTensor`
# can wrap (an `AbstractArray`, or a non-array backend like a TensorKit `TensorMap`). `Name` is
# an ITensorBase-owned index type, so the generic parent is not type piracy. The `AbstractArray`
# methods carry the identical body and exist only to disambiguate against
# `Base.getindex`/`view(::AbstractArray, I...)`, which would otherwise tie with the generic ones.
# TODO: Should this be a view?
Base.getindex(a, I1::Name, Irest::Name...) = copy(view(a, I1, Irest...))
Base.getindex(a::AbstractArray, I1::Name, Irest::Name...) = copy(view(a, I1, Irest...))
Base.view(a, I1::Name, Irest::Name...) = NamedTensor(a, name.((I1, Irest...)))
function Base.view(a::AbstractArray, I1::Name, Irest::Name...)
    return NamedTensor(a, name.((I1, Irest...)))
end

function Base.getindex(a::AbstractArray, I1::NamedViewIndex, Irest::NamedViewIndex...)
    return copy(view(a, I1, Irest...))
end
# A named unit range is an `AbstractArray`, so for a concrete `Array` the Base
# `getindex(::Array, ::AbstractVector)` method would otherwise win over the generic
# named `getindex` above. This restores the named behavior for `Array`.
function Base.getindex(a::Array, I1::NamedUnitRange)
    return copy(view(a, I1))
end
function Base.view(a::AbstractArray, I1::NamedViewIndex, Irest::NamedViewIndex...)
    I = (I1, Irest...)
    return NamedTensor(view(a, unnamed.(I)...), name.(I))
end

# TODO: Should this be a view?
function Base.getindex(a::AbstractNamedTensor, I1::Name, Irest::Name...)
    return copy(view(a, I1, Irest...))
end
function Base.view(a::AbstractNamedTensor, I1::Name, Irest::Name...)
    issetequal(names(a), name.((I1, Irest...))) ||
        throw(
        NameMismatch(
            "Dimension name mismatch $(names(a)), $(name.((I1, Irest...)))."
        )
    )
    return a
end

function Base.getindex(a::AbstractNamedTensor, I1::Pair, Irest::Pair...)
    return getindex(a, to_indices(a, (I1, Irest...))...)
end
function Base.view(a::AbstractNamedTensor, I1::Pair, Irest::Pair...)
    I = (I1, Irest...)
    inds = to_inds(a, first.(I))
    return view(a, map((i, name) -> name[i], last.(I), inds)...)
end

function Base.getindex(
        a::AbstractNamedTensor, I1::NamedViewIndex, Irest::NamedViewIndex...
    )
    return copy(view(a, I1, Irest...))
end
function Base.view(a::AbstractNamedTensor, I1::NamedViewIndex, Irest::NamedViewIndex...)
    I = (I1, Irest...)

    # Check and throw if any index is a) not in `a` or b) repeated in `a`.
    if !issubset(name.(I), names(a)) || !allunique(name.(I))
        throw(NameMismatch("Dimension name mismatch $(names(a)), $(name.(I))."))
    end

    Ip = map(getperm(name.(I), names(a))) do k
        return isnothing(k) ? Colon() : unnamed(I[k])
    end
    return view_namedtensor(a, Ip...)
end

# Repeated definition of `Base.ViewIndex`.
const ViewIndex = Union{Real, AbstractArray}

# Like `Base.ScalarIndex` but as a trait function.
# This catches cases like `Colon`, `BlockArrays.Block`, etc. which are not AbstractArray
# indices but also aren't scalar indices.
isscalarindex(I) = false
isscalarindex(I::Real) = true

# Slicing with unnamed indices, such as:
# a = NamedTensor(rand(3,4), (:x, :y))
# b = view(a, 1:2, 2)
function view_namedtensor(a::AbstractNamedTensor, I...)
    nonscalar_dims = filter(dim -> !isscalarindex(I[dim]), ntuple(identity, ndims(a)))
    nonscalar_names = map(dim -> names(a, dim), nonscalar_dims)
    return NamedTensor(view(unnamed(a), I...), nonscalar_names)
end

function Base.view(a::AbstractNamedTensor, I::ViewIndex...)
    return view_namedtensor(a, I...)
end

function getindex_namedtensor(a::AbstractNamedTensor, I...)
    return copy(view(a, I...))
end

function Base.getindex(a::AbstractNamedTensor, I::ViewIndex...)
    return getindex_namedtensor(a, I...)
end

function Base.setindex!(
        a::AbstractNamedTensor,
        value::AbstractNamedTensor,
        I1::NamedViewIndex,
        Irest::NamedViewIndex...
    )
    view(a, I1, Irest...) .= value
    return a
end
function Base.setindex!(
        a::AbstractNamedTensor,
        value::AbstractArray,
        I1::NamedViewIndex,
        Irest::NamedViewIndex...
    )
    I = (I1, Irest...)
    a[I...] = NamedTensor(value, name.(I))
    return a
end
function Base.setindex!(
        a::AbstractNamedTensor,
        value::AbstractNamedTensor,
        I1::ViewIndex,
        Irest::ViewIndex...
    )
    view(a, I1, Irest...) .= value
    return a
end
function Base.setindex!(
        a::AbstractNamedTensor, value::AbstractArray, I1::ViewIndex, Irest::ViewIndex...
    )
    setindex!(unnamed(a), value, I1, Irest...)
    return a
end

# Permute/align dimensions

"""
    align(a::AbstractNamedTensor, dims)

Reorder the dimensions of `a` into the order given by `dims`, matched by name. Returns a
tensor with the same data and dimension names as `a` but with the dimensions permuted, and
throws a `NameMismatch` if `dims` is not a permutation of `a`'s dimension names.

# Examples

```jldoctest
julia> a = NamedTensor(zeros(2, 3), (:i, :j));

julia> align(a, (:j, :i))
NamedOneTo(3, :j)×NamedOneTo(2, :i) NamedTensor{Symbol}:
3×2 Matrix{Float64}:
 0.0  0.0
 0.0  0.0
 0.0  0.0
```
"""
function align(a::AbstractNamedTensor, dims)
    new_names = name.(dims)
    perm = Tuple(getperm(names(a), new_names))
    isperm(perm) || throw(
        NameMismatch(
            "Dimension name mismatch $(names(a)), $(new_names)."
        )
    )
    return NamedTensor(TensorAlgebra.permutedims(unnamed(a), perm), new_names)
end

"""
    align(a::AbstractNamedTensor, codomain, domain)

Reorder the dimensions of `a` into `(codomain..., domain...)`, matched by name, and forward
the codomain/domain split to the underlying storage. Like the two-argument form, the result
has the same data and dimension names as `a`, and a `NameMismatch` is thrown if
`(codomain..., domain...)` is not a permutation of `a`'s dimension names. A storage backend
that supports a bipartition (such as a TensorKit `TensorMap`) uses it, while a dense backend
stores the result flat.
"""
function align(a::AbstractNamedTensor, codomain, domain)
    new_names = (name.(codomain)..., name.(domain)...)
    perm = Tuple(getperm(names(a), new_names))
    isperm(perm) || throw(
        NameMismatch(
            "Dimension name mismatch $(names(a)), $(new_names)."
        )
    )
    perm_codomain = perm[1:length(codomain)]
    perm_domain = perm[(length(codomain) + 1):end]
    return NamedTensor(
        TensorAlgebra.permutedims(unnamed(a), perm_codomain, perm_domain), new_names
    )
end

"""
    aligned(a::AbstractNamedTensor, dims)

Like [`align`](@ref), but returns a lazily-permuted view that shares data with `a`
instead of copying. Reorders the dimensions of `a` into the order given by `dims`, matched by
name, and throws a `NameMismatch` if `dims` is not a permutation of `a`'s dimension names.

# Examples

```jldoctest
julia> a = NamedTensor(reshape(1:6, 2, 3), (:i, :j));

julia> names(aligned(a, (:j, :i)))
2-element Vector{Symbol}:
 :j
 :i
```

See also [`align`](@ref).
"""
function aligned(a::AbstractNamedTensor, dims)
    new_names = name.(dims)
    perm = getperm(names(a), new_names)
    isperm(perm) || throw(
        NameMismatch(
            "Dimension name mismatch $(names(a)), $(new_names)."
        )
    )
    return NamedTensor(
        permuteddims(unnamed(a), perm), new_names
    )
end

# Convenient constructors

using Random: Random, AbstractRNG

# Cold-start `rand`/`randn`/`zeros` over axes build an all-codomain map (trivial domain) with
# `TensorAlgebra`'s map constructors. They dispatch on the axis type, so dense `Base.OneTo`
# axes build an `Array`, graded axes a block-sparse array, and TensorKit spaces a `TensorMap`,
# without ITensorBase choosing a backend or pirating `Base.rand`/`randn`/`zeros`.
default_eltype() = Float64
for f in [:rand, :randn]
    f_map = Symbol(f, :_map)
    @eval begin
        function Base.$f(
                rng::AbstractRNG,
                elt::Type{<:Number},
                ax::Tuple{NamedUnitRange, Vararg{NamedUnitRange}}
            )
            a = TensorAlgebra.$f_map(rng, elt, unnamed.(ax), ())
            return a[Name.(name.(ax))...]
        end
        function Base.$f(
                rng::AbstractRNG,
                elt::Type{<:Number},
                dims::Tuple{NamedInteger, Vararg{NamedInteger}}
            )
            return $f(rng, elt, Base.oneto.(dims))
        end
    end
    for dimtype in [:NamedInteger, :NamedUnitRange]
        @eval begin
            function Base.$f(
                    rng::AbstractRNG, elt::Type{<:Number}, dim1::$dimtype,
                    dims::Vararg{$dimtype}
                )
                return $f(rng, elt, (dim1, dims...))
            end
            Base.$f(rng::AbstractRNG, dims::Tuple{$dimtype, Vararg{$dimtype}}) = $f(
                rng, default_eltype(), dims
            )
            Base.$f(rng::AbstractRNG, dim1::$dimtype, dims::Vararg{$dimtype}) = $f(
                rng, (dim1, dims...)
            )
            Base.$f(elt::Type{<:Number}, dims::Tuple{$dimtype, Vararg{$dimtype}}) = $f(
                Random.default_rng(), elt, dims
            )
            Base.$f(elt::Type{<:Number}, dim1::$dimtype, dims::Vararg{$dimtype}) = $f(
                elt, (dim1, dims...)
            )
            Base.$f(dims::Tuple{$dimtype, Vararg{$dimtype}}) = $f(default_eltype(), dims)
            Base.$f(dim1::$dimtype, dims::Vararg{$dimtype}) = $f((dim1, dims...))
        end
    end
end
# `zeros`/`ones` route through `TensorAlgebra.zeros_map`/`ones_map` (all-codomain map, trivial
# domain), which dispatch on the axis type to build a dense `Array`, a block-sparse array, or a
# TensorKit `TensorMap`.
for (f, f_map) in [(:zeros, :zeros_map), (:ones, :ones_map)],
        dimtype in [:NamedInteger, :NamedUnitRange]

    @eval begin
        function Base.$f(
                elt::Type{<:Number}, ax::Tuple{$dimtype, Vararg{$dimtype}}
            )
            a = TensorAlgebra.$f_map(elt, unnamed.(ax), ())
            return a[Name.(name.(ax))...]
        end
        function Base.$f(elt::Type{<:Number}, dim1::$dimtype, dims::Vararg{$dimtype})
            return $f(elt, (dim1, dims...))
        end
        Base.$f(dims::Tuple{$dimtype, Vararg{$dimtype}}) = $f(default_eltype(), dims)
        Base.$f(dim1::$dimtype, dims::Vararg{$dimtype}) = $f((dim1, dims...))
    end
end
# Map-shaped construction takes a codomain and a domain index tuple and forwards the split
# down to `TensorAlgebra`'s map constructors: a `TensorMap` backend stores it as a
# `codomain ← domain` map, a dense backend stores flat. Following the `similar_map`
# convention, the domain is conjugated in the flattened/outward view (a `TensorMap` stores
# its domain dual, the dense fallback conjugates it), so a domain index appears as its dual,
# and the result is named with the codomain names followed by the domain names. The
# `rand`/`randn`/`zeros` two-tuple forms (`randn((i,), (j,))`) forward to these.
#
# Each constructor is a shared `*_namedtensor` builder (strip the names, call the map hook on the
# raw axes, reattach the names) plus two forwarding methods: one for a nonempty codomain and one
# for an empty codomain with a nonempty domain. The two-way split (rather than a single
# `Tuple{Vararg{NamedUnitRange}}` on both sides) reads the index type from whichever side is
# nonempty and keeps the empty-codomain case from re-dispatching to the same named overload once
# `unnamed` has stripped the names. An all-empty `((), ())` has no map meaning and is left to
# error rather than recurse.
for f in [:rand, :randn]
    f_map = Symbol(f, :_map)
    f_namedtensor = Symbol(f, :_namedtensor)
    @eval function $f_namedtensor(rng::AbstractRNG, elt::Type{<:Number}, codomain, domain)
        a = TensorAlgebra.$f_map(rng, elt, unnamed.(codomain), unnamed.(domain))
        return a[Name.(name.((codomain..., domain...)))...]
    end
    for (codomain_type, domain_type) in [
            (
                :(Tuple{NamedUnitRange, Vararg{NamedUnitRange}}),
                :(Tuple{Vararg{NamedUnitRange}}),
            ),
            (:(Tuple{}), :(Tuple{NamedUnitRange, Vararg{NamedUnitRange}})),
        ]
        @eval begin
            function TensorAlgebra.$f_map(
                    rng::AbstractRNG, elt::Type{<:Number},
                    codomain::$codomain_type, domain::$domain_type
                )
                return $f_namedtensor(rng, elt, codomain, domain)
            end
            function Base.$f(
                    rng::AbstractRNG, elt::Type{<:Number},
                    codomain::$codomain_type, domain::$domain_type
                )
                return TensorAlgebra.$f_map(rng, elt, codomain, domain)
            end
            function Base.$f(
                    rng::AbstractRNG, codomain::$codomain_type, domain::$domain_type
                )
                return Base.$f(rng, default_eltype(), codomain, domain)
            end
            function Base.$f(
                    elt::Type{<:Number}, codomain::$codomain_type, domain::$domain_type
                )
                return Base.$f(Random.default_rng(), elt, codomain, domain)
            end
            function Base.$f(codomain::$codomain_type, domain::$domain_type)
                return Base.$f(default_eltype(), codomain, domain)
            end
        end
    end
end
for (f, f_map) in [(:zeros, :zeros_map), (:ones, :ones_map)]
    f_namedtensor = Symbol(f, :_namedtensor)
    @eval function $f_namedtensor(elt::Type{<:Number}, codomain, domain)
        a = TensorAlgebra.$f_map(elt, unnamed.(codomain), unnamed.(domain))
        return a[Name.(name.((codomain..., domain...)))...]
    end
    for (codomain_type, domain_type) in [
            (
                :(Tuple{NamedUnitRange, Vararg{NamedUnitRange}}),
                :(Tuple{Vararg{NamedUnitRange}}),
            ),
            (:(Tuple{}), :(Tuple{NamedUnitRange, Vararg{NamedUnitRange}})),
        ]
        @eval begin
            function TensorAlgebra.$f_map(
                    elt::Type{<:Number}, codomain::$codomain_type, domain::$domain_type
                )
                return $f_namedtensor(elt, codomain, domain)
            end
            function Base.$f(
                    elt::Type{<:Number}, codomain::$codomain_type, domain::$domain_type
                )
                return TensorAlgebra.$f_map(elt, codomain, domain)
            end
            function Base.$f(codomain::$codomain_type, domain::$domain_type)
                return Base.$f(default_eltype(), codomain, domain)
            end
        end
    end
end
# `fill` takes the fill value first, so it does not fit the eltype-leading forms above; it gets
# the same map-shaped split via `fill_map`.
function fill_namedtensor(value, codomain, domain)
    a = TensorAlgebra.fill_map(value, unnamed.(codomain), unnamed.(domain))
    return a[Name.(name.((codomain..., domain...)))...]
end
for (codomain_type, domain_type) in [
        (:(Tuple{NamedUnitRange, Vararg{NamedUnitRange}}), :(Tuple{Vararg{NamedUnitRange}})),
        (:(Tuple{}), :(Tuple{NamedUnitRange, Vararg{NamedUnitRange}})),
    ]
    @eval begin
        function TensorAlgebra.fill_map(
                value,
                codomain::$codomain_type,
                domain::$domain_type
            )
            return fill_namedtensor(value, codomain, domain)
        end
        function Base.fill(value, codomain::$codomain_type, domain::$domain_type)
            return TensorAlgebra.fill_map(value, codomain, domain)
        end
    end
end
for dimtype in [:NamedInteger, :NamedUnitRange]
    @eval begin
        function Base.fill(value, ax::Tuple{$dimtype, Vararg{$dimtype}})
            a = fill(value, unnamed.(ax))
            return a[Name.(name.(ax))...]
        end
        function Base.fill(value, dim1::$dimtype, dims::Vararg{$dimtype})
            return fill(value, (dim1, dims...))
        end
    end
end

function Base.fill!(a::AbstractNamedTensor, v)
    fill!(unnamed(a), v)
    return a
end

function Base.map!(f, a_dest::AbstractNamedTensor, a_srcs::AbstractNamedTensor...)
    a′_dest = unnamed(a_dest)
    # TODO: Use `unnamed` to do the permutations lazily.
    # TODO: Define `unname[d](names) = Base.Fix1(unname[d], names)` and use it here?
    a′_srcs = Base.Fix2(unname, names(a_dest)).(a_srcs)
    map!(f, a′_dest, a′_srcs...)
    return a_dest
end

function Base.map(f, a_srcs::AbstractNamedTensor...)
    # copy(mapped(f, a_srcs...))
    return f.(a_srcs...)
end

function Base.mapreduce(f, op, a::AbstractNamedTensor; kwargs...)
    return mapreduce(f, op, unnamed(a); kwargs...)
end

# `sum` is routed to the underlying data rather than left to fall back on the
# `mapreduce` method above because some array types (such as graded arrays) define
# `Base.sum` directly but not the general `mapreduce`, so the unnamed `sum` is the
# path that works for them. Routed through `TensorAlgebra.sum` so non-iterable
# backends (e.g. a `TensorMap`) can overload it.
function Base.sum(a::AbstractNamedTensor; kwargs...)
    return TensorAlgebra.sum(unnamed(a); kwargs...)
end

function LinearAlgebra.promote_leaf_eltypes(a::AbstractNamedTensor)
    return LinearAlgebra.promote_leaf_eltypes(unnamed(a))
end

# Printing

# Copy of `Base.dims2string` defined in `show.jl`.
function dims_to_string(d)
    isempty(d) && return "0-dimensional"
    strs = map(x -> sprint(show, x; context = :compact => true), d)
    length(d) == 1 && return "$(only(strs))-element"
    return join(strs, '×')
end

function concretetype_to_string_truncated(
        type::Type;
        param_truncation_length = typemax(Int)
    )
    isconcretetype(type) || throw(ArgumentError("Type must be concrete."))
    alias = Base.make_typealias(type)
    base_type, params = if isnothing(alias)
        Base.typename(type).wrapper, type.parameters
    else
        base_type_globalref, params_svec = alias
        base_type_globalref.name, params_svec
    end
    str = string(base_type)
    if isempty(params)
        return str
    end
    str *= '{'
    param_strings = map(params) do param
        param_string = string(param)
        if length(param_string) > param_truncation_length
            return "…"
        end
        return param_string
    end
    str *= join(param_strings, ", ")
    str *= '}'
    return str
end

function Base.summary(io::IO, a::AbstractNamedTensor)
    print(io, dims_to_string(inds(a)))
    print(io, ' ')
    print(io, concretetype_to_string_truncated(typeof(a); param_truncation_length = 40))
    return nothing
end

function Base.show(io::IO, mime::MIME"text/plain", a::AbstractNamedTensor)
    summary(io, a)
    println(io, ":")
    show(io, mime, unnamed(a))
    return nothing
end

function Base.show(io::IO, a::AbstractNamedTensor)
    show(io, unnamed(a))
    print(io, "[", join(inds(a), ", "), "]")
    return nothing
end
