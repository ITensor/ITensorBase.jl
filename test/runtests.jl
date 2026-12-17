using ITensorBase: ITensorBase
using ParallelTestRunner: find_tests, parse_args, runtests

testsuite = filter(find_tests(@__DIR__)) do (name, _)
    return startswith(name, "test_") && !contains(name, "setup")
end
examplesdir = joinpath(@__DIR__, "..", "examples")
for file in readdir(examplesdir)
    (endswith(file, ".jl") && !endswith(file, "_notest.jl")) || continue
    testsuite["examples/$(chopsuffix(file, ".jl"))"] =
        :(include($(joinpath(examplesdir, file))))
end

runtests(ITensorBase, parse_args(ARGS); testsuite)
