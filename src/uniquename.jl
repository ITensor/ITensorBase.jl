using Random: Random, AbstractRNG, Xoshiro

const UNIQUENAME_RNG_KEY = :ITensorBase_uniquename_rng

"""
    uniquename_rng() -> Random.Xoshiro

The task-local random number generator [`uniquename`](@ref) draws from by default.

Each task seeds it from OS entropy the first time it is used, so names minted in different
tasks and different sessions stay distinct. It is kept separate from `Random.default_rng()`
so that `Random.seed!(1234)` fixes the numbers in a tensor without also fixing the
identifiers of its indices.

Seed it to make minted names reproducible:

```jldoctest
julia> using Random: Random

julia> Random.seed!(ITensorBase.uniquename_rng(), 1234);

julia> a = uniquename(Symbol);

julia> Random.seed!(ITensorBase.uniquename_rng(), 1234);

julia> a == uniquename(Symbol)
true
```

Seeding only affects the current task. A task started afterwards gets its own generator,
seeded from entropy.

Seeded names are not unique across runs: two runs with the same seed mint the same names.
That is what makes a test or an example reproducible, but it also means indices from two
such runs wrongly compare equal if their tensors are saved and later loaded together.
"""
uniquename_rng() = get!(() -> Xoshiro(), task_local_storage(), UNIQUENAME_RNG_KEY)::Xoshiro

"""
    uniquename([rng,] name)
    uniquename([rng,] type::Type)

Mint a fresh, unique name. Given an existing `name`, produce a new name of the same flavor
that is distinct from any other, for example to label a freshly generated dimension in a
matrix factorization. Decoration carried by the seed is kept: `uniquename` on an `IndexName`
keeps its tags and prime level, minting only a fresh id. Pass the name `type` instead of an
instance to mint a bare name (for `IndexName`, no tags and prime level zero), for a fresh
dimension that should not inherit any seed's decoration. Randomness comes from
[`uniquename_rng`](@ref), which is kept separate from the numerical RNG so that minting a
name neither perturbs nor is perturbed by it. Pass an explicit `rng` for a reproducible name.

# Examples

```jldoctest
julia> i = Index(2);

julia> uniquename(i) != i
true
```
"""
function uniquename end

uniquename(type::Type; kwargs...) = uniquename(uniquename_rng(), type; kwargs...)
uniquename(rng::AbstractRNG, type::Type) = rand(rng, type)

uniquename(name; kwargs...) = uniquename(uniquename_rng(), name; kwargs...)
uniquename(rng::AbstractRNG, name; kwargs...) = uniquename(rng, typeof(name); kwargs...)

function uniquename(rng::AbstractRNG, ::Type{T}) where {T <: AbstractString}
    # Base 62 (`[0-9A-Za-z]`) is the largest radix `string` supports, giving the
    # most compact identifier-safe name: 22 characters for 128 random bits.
    return convert(T, string(rand(rng, UInt128); base = 62))
end
uniquename(rng::AbstractRNG, ::Type{Symbol}) = Symbol(uniquename(rng, String))
