module ITensorBaseMooncakeExt

using ITensorBase: ITensorBase, NamedTensor, NamedUnitRange, _NamedTensor, inds, name,
    nameperm, names, names_setdiff, to_inds, uniquename, unnamed
using Mooncake: Mooncake, @is_primitive, @zero_derivative, CoDual, DefaultCtx, Dual,
    MinimalCtx, NoRData, NoTangent, primal, tangent
using Random: AbstractRNG

Mooncake.tangent_type(::Type{<:NamedUnitRange}) = NoTangent

@zero_derivative DefaultCtx Tuple{typeof(nameperm), Any, Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(names), Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(names_setdiff), Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(inds), Any}
@zero_derivative DefaultCtx Tuple{typeof(inds), Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(name), Any}
@zero_derivative DefaultCtx Tuple{typeof(uniquename), Any}
@zero_derivative DefaultCtx Tuple{typeof(uniquename), Any, Any}
@zero_derivative DefaultCtx Tuple{typeof(to_inds), Any, Any}

# The tangent of a `NamedTensor` is a `NamedTensor` with the same names, in the same order,
# wrapping the tangent of the parent. The parent type is not a type parameter, so the
# tangent's parent type is only known at run time: it is whatever the parent's own tangent
# is (an `Array` for an `Array` parent). That parent tangent has to be pure forward data
# (no reverse data), which holds for mutable arrays, so the whole tangent is forward data.
# The methods below are the interface listed in Mooncake's guide to custom tangent types
# (`docs/src/developer_documentation/custom_tangent_type.md` in Mooncake.jl).
Mooncake.@foldable Mooncake.tangent_type(::Type{T}) where {T <: NamedTensor} = T
Mooncake.@foldable function Mooncake.tangent_type(
        ::Type{T}, ::Type{NoRData}
    ) where {T <: NamedTensor}
    return T
end
Mooncake.@foldable Mooncake.fdata_type(::Type{T}) where {T <: NamedTensor} = T
Mooncake.@foldable Mooncake.rdata_type(::Type{<:NamedTensor}) = NoRData
Mooncake.tangent(t::NamedTensor, ::NoRData) = t

# Rebuild `t` around a new parent, reusing `t` when the parent was updated in place.
rewrap(t::NamedTensor, parent) = parent === unnamed(t) ? t : _NamedTensor(parent, names(t))

function Mooncake.zero_tangent_internal(t::NamedTensor, c::Mooncake.MaybeCache)
    return _NamedTensor(Mooncake.zero_tangent_internal(unnamed(t), c), copy(names(t)))
end
function Mooncake.randn_tangent_internal(
        rng::AbstractRNG, t::NamedTensor, c::Mooncake.MaybeCache
    )
    return _NamedTensor(
        Mooncake.randn_tangent_internal(rng, unnamed(t), c), copy(names(t))
    )
end
function Mooncake.set_to_zero_internal!!(c::Mooncake.SetToZeroCache, t::NamedTensor)
    return rewrap(t, Mooncake.set_to_zero_internal!!(c, unnamed(t)))
end

# Tangents of the same primal always share its dimension order, so the parents line up.
function check_names_match(x::NamedTensor, y::NamedTensor)
    names(x) == names(y) || throw(
        ArgumentError(
            "Tangents have mismatched names $(names(x)) and $(names(y))."
        )
    )
    return nothing
end
function Mooncake.increment!!(x::NamedTensor, y::NamedTensor)
    check_names_match(x, y)
    return rewrap(x, Mooncake.increment!!(unnamed(x), unnamed(y)))
end
function Mooncake.increment_internal!!(
        c::Mooncake.IncCache, x::NamedTensor, y::NamedTensor
    )
    check_names_match(x, y)
    return rewrap(x, Mooncake.increment_internal!!(c, unnamed(x), unnamed(y)))
end

function Mooncake._add_to_primal_internal(
        c::Mooncake.MaybeCache, p::NamedTensor, t::NamedTensor, unsafe::Bool
    )
    return _NamedTensor(
        Mooncake._add_to_primal_internal(c, unnamed(p), unnamed(t), unsafe), names(p)
    )
end
function Mooncake.tangent_to_primal_internal!!(
        p::NamedTensor, t::NamedTensor, c::Mooncake.MaybeCache
    )
    return rewrap(p, Mooncake.tangent_to_primal_internal!!(unnamed(p), unnamed(t), c))
end
function Mooncake.primal_to_tangent_internal!!(
        t::NamedTensor, p::NamedTensor, c::Mooncake.MaybeCache
    )
    return rewrap(t, Mooncake.primal_to_tangent_internal!!(unnamed(t), unnamed(p), c))
end

function Mooncake._dot_internal(c::Mooncake.MaybeCache, t::NamedTensor, s::NamedTensor)
    return Mooncake._dot_internal(c, unnamed(t), unnamed(s))
end
function Mooncake._scale_internal(c::Mooncake.MaybeCache, a::Float64, t::NamedTensor)
    return _NamedTensor(Mooncake._scale_internal(c, a, unnamed(t)), names(t))
end

function Mooncake.TestUtils.populate_address_map_internal(
        m::Mooncake.TestUtils.AddressMap, p::NamedTensor, t::NamedTensor
    )
    return Mooncake.TestUtils.populate_address_map_internal(m, unnamed(p), unnamed(t))
end
function Mooncake.__verify_fdata_value(
        c::IdDict{Any, Nothing}, p::NamedTensor, t::NamedTensor
    )
    names(p) == names(t) || throw(
        Mooncake.InvalidFDataException(
            "p has names $(names(p)) but t has names $(names(t))"
        )
    )
    return Mooncake.__verify_fdata_value(c, unnamed(p), unnamed(t))
end

# Field access. The struct is immutable, so there is no `setfield!` to cover. Both
# `getfield` and `lgetfield` are needed, depending on whether the field name is constant
# propagated.
@is_primitive MinimalCtx Tuple{typeof(Mooncake.lgetfield), NamedTensor, Val}
@is_primitive MinimalCtx Tuple{typeof(Mooncake.lgetfield), NamedTensor, Val, Val}
@is_primitive MinimalCtx Tuple{typeof(getfield), NamedTensor, Symbol}
@is_primitive MinimalCtx Tuple{typeof(getfield), NamedTensor, Symbol, Symbol}
@is_primitive MinimalCtx Tuple{typeof(getfield), NamedTensor, Int}
@is_primitive MinimalCtx Tuple{typeof(getfield), NamedTensor, Int, Symbol}

field_symbol(f::Symbol) = f
field_symbol(i::Int) = fieldname(NamedTensor, i)
field_symbol(::Val{F}) where {F} = field_symbol(F)
field_symbol(::Type{Val{F}}) where {F} = field_symbol(F)

function frule_getfield(a_da::Dual{<:NamedTensor}, field)
    a, da = primal(a_da), tangent(a_da)
    f = field_symbol(field)
    value = getfield(a, f)
    return Dual(value, f === :unnamed ? unnamed(da) : Mooncake.zero_tangent(value))
end
function Mooncake.frule!!(
        ::Dual{typeof(Mooncake.lgetfield)}, a_da::Dual{<:NamedTensor}, f::Dual
    )
    return frule_getfield(a_da, primal(f))
end
function Mooncake.frule!!(
        ::Dual{typeof(Mooncake.lgetfield)}, a_da::Dual{<:NamedTensor}, f::Dual, ::Dual
    )
    return frule_getfield(a_da, primal(f))
end
function Mooncake.frule!!(::Dual{typeof(getfield)}, a_da::Dual{<:NamedTensor}, f::Dual)
    return frule_getfield(a_da, primal(f))
end
function Mooncake.frule!!(
        ::Dual{typeof(getfield)}, a_da::Dual{<:NamedTensor}, f::Dual, ::Dual
    )
    return frule_getfield(a_da, primal(f))
end

function rrule_getfield(a_da::CoDual{<:NamedTensor}, field, nargs::Int)
    a, da = primal(a_da), tangent(a_da)
    f = field_symbol(field)
    value = getfield(a, f)
    dvalue = f === :unnamed ? unnamed(da) : Mooncake.zero_tangent(value)
    function getfield_pullback(Δvalue)
        if f === :unnamed && !(Δvalue isa NoRData)
            dvalue′ = Mooncake.increment_rdata!!(dvalue, Δvalue)
            dvalue′ === dvalue || throw(
                ArgumentError(
                    "A `NamedTensor` parent of type $(typeof(value)) has a tangent \
                    that can't be updated in place, which is not supported."
                )
            )
        end
        return ntuple(Returns(NoRData()), nargs)
    end
    return CoDual(value, Mooncake.fdata(dvalue)), getfield_pullback
end
function Mooncake.rrule!!(
        ::CoDual{typeof(Mooncake.lgetfield)}, a_da::CoDual{<:NamedTensor}, f::CoDual
    )
    return rrule_getfield(a_da, primal(f), 3)
end
function Mooncake.rrule!!(
        ::CoDual{typeof(Mooncake.lgetfield)}, a_da::CoDual{<:NamedTensor}, f::CoDual,
        ::CoDual
    )
    return rrule_getfield(a_da, primal(f), 4)
end
function Mooncake.rrule!!(
        ::CoDual{typeof(getfield)}, a_da::CoDual{<:NamedTensor}, f::CoDual
    )
    return rrule_getfield(a_da, primal(f), 3)
end
function Mooncake.rrule!!(
        ::CoDual{typeof(getfield)}, a_da::CoDual{<:NamedTensor}, f::CoDual, ::CoDual
    )
    return rrule_getfield(a_da, primal(f), 4)
end

# Construction, reached through `_NamedTensor`. The tangent wraps the parent's tangent, so
# gradients written into the output's tangent land in the parent's tangent and there is
# nothing left to do in the pullback.
@is_primitive MinimalCtx Tuple{
    typeof(Mooncake._new_), Type{NamedTensor{N}}, Any, Vector{N},
} where {N}
function Mooncake.frule!!(
        ::Dual{typeof(Mooncake._new_)}, ::Dual{Type{NamedTensor{N}}},
        unnamed_dunnamed::Dual, names_dnames::Dual{Vector{N}}
    ) where {N}
    a_names = primal(names_dnames)
    a = _NamedTensor(primal(unnamed_dunnamed), a_names)
    da = _NamedTensor(tangent(unnamed_dunnamed), copy(a_names))
    return Dual(a, da)
end
function Mooncake.rrule!!(
        ::CoDual{typeof(Mooncake._new_)}, ::CoDual{Type{NamedTensor{N}}},
        unnamed_dunnamed::CoDual, names_dnames::CoDual{Vector{N}}
    ) where {N}
    a_unnamed = primal(unnamed_dunnamed)
    a_names = primal(names_dnames)
    dunnamed = tangent(tangent(unnamed_dunnamed), Mooncake.zero_rdata(a_unnamed))
    a = _NamedTensor(a_unnamed, a_names)
    da = _NamedTensor(dunnamed, copy(a_names))
    function NamedTensor_pullback(::NoRData)
        return NoRData(), NoRData(), Mooncake.zero_rdata(a_unnamed), NoRData()
    end
    return CoDual(a, da), NamedTensor_pullback
end

end
