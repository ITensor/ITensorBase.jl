module ITensorBaseMooncakeExt

using ITensorBase: NamedTensor, NamedUnitRange, _NamedTensor, inds, name, nameperm, names,
    names_setdiff, to_inds, uniquename
using Mooncake: Mooncake, @zero_derivative, AsCustomised, DefaultCtx, FriendlyTangentCache,
    NoTangent, friendly_tangent_cache, tangent_to_friendly!!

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

# With `friendly_tangents = true`, the gradient of a `NamedTensor` is a `NamedTensor` with the
# same names, wrapping the gradient of the parent.
function Mooncake.friendly_tangent_cache(a::NamedTensor)
    return FriendlyTangentCache{AsCustomised}(friendly_tangent_cache(a.unnamed))
end
function Mooncake.tangent_to_friendly_internal!!(
        dest::FriendlyTangentCache, a::NamedTensor, da
    )
    dunnamed = Mooncake.val(da.fields.unnamed)
    return _NamedTensor(
        tangent_to_friendly!!(dest, a.unnamed, dunnamed, Mooncake.NoCache()), names(a)
    )
end

end
