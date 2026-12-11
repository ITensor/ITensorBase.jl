using ITensorBase: ITensorBase
using Test: @test, @testset
@testset "Test exports" begin
    exports = [
        :ITensorBase, :AbstractNamedTensor, :NamedTensor, :AbstractITensor, :ITensor,
        :Index, :NamedUnitRange,
        :align, :aligned, :apply, :commonind, :commoninds,
        :hascommoninds, :id,
        :inds, :inputaxes, :inputinds, :inputnames,
        :nametype, :noncommonind, :noncommoninds,
        :noprime, :operator, :outputaxes, :outputinds, :outputnames,
        :prime, :rename,
        :sim, :similar_operator, :state, :trycommonind, :trynoncommonind,
        :tryuniqueind, :uniqueind, :uniqueinds, :unioninds, :uniquename,
    ]
    publics = [
        :IndexName, :mulopadd!, :name, :names, :setname, :space, :unnamed,
        :unnamedtype, :uniquename_rng,
        :decoration, :emptytags, :gettag, :gettags, :hastag, :plev, :settags, :tags,
        :unsettags,
        Symbol("@names"),
    ]
    if VERSION ≥ v"1.11-"
        exports = [exports; publics]
    end
    @test issetequal(names(ITensorBase), exports)
end
