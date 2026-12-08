# Molly API

The API reference can be found here.

Molly re-exports [StaticArrays.jl](https://github.com/JuliaArrays/StaticArrays.jl) and [Unitful.jl](https://github.com/PainterQubits/Unitful.jl), making the likes of `SVector` and `1.0u"nm"` available when you call `using Molly`.

Package extensions are used in order to reduce the number of dependencies:
- To use [`visualize`](@ref), call `using GLMakie`.
- To use [`ASECalculator`](@ref), call `using PythonCall`.
- To use [`rdf`](@ref), call `using KernelDensity`.
- To use [`ANIPotential`](@ref), call `using Lux, HDF5`.

## Index

```@index
Order = [:module, :type, :constant, :function, :macro]
```

## Exported

These names are available after calling `using Molly`.

```@autodocs
Modules = [Molly]
Private = false
Order = [:module, :type, :constant, :function, :macro]
Filter = t -> any(n -> Base.isexported(Molly, n) && getfield(Molly, n) === t, names(Molly))
```

## Public

These names are part of the public API but are not exported.
Access them as `Molly.x`, for example `Molly.data_dir()`.

```@autodocs
Modules = [Molly]
Private = false
Order = [:module, :type, :constant, :function, :macro]
Filter = t -> !any(n -> Base.isexported(Molly, n) && getfield(Molly, n) === t, names(Molly))
```
