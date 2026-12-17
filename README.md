![Molly logo](https://raw.githubusercontent.com/JuliaMolSim/Molly.jl/master/docs/src/images/logo_molly.svg)

[![Build status](https://github.com/JuliaMolSim/Molly.jl/workflows/CI/badge.svg)](https://github.com/JuliaMolSim/Molly.jl/actions)
[![Coverage status](https://codecov.io/gh/JuliaMolSim/Molly.jl/branch/master/graph/badge.svg?token=RD9XF0W90L)](https://codecov.io/gh/JuliaMolSim/Molly.jl)
[![Latest release](https://img.shields.io/github/release/JuliaMolSim/Molly.jl.svg)](https://github.com/JuliaMolSim/Molly.jl/releases/latest)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/JuliaMolSim/Molly.jl/blob/master/LICENSE.md)
[![Documentation stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://JuliaMolSim.github.io/Molly.jl/stable)
[![Documentation dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://JuliaMolSim.github.io/Molly.jl/dev)

Much of science can be explained by the movement and interaction of molecules.
Molecular dynamics (MD) is a computational technique used to explore these phenomena, from noble gases to biological macromolecules.
Molly.jl is a pure Julia package for MD, and for the simulation of physical systems more broadly.

The package is described in [a talk](https://www.youtube.com/watch?v=XTE5HSo-jx8) at JuliaCon 2024, [an earlier talk](https://www.youtube.com/watch?v=6G97jDVPlYc) at Enzyme Conference 2023 and [a tutorial](https://www.youtube.com/watch?v=rVRWIxLyjgE) at the MolSSI JuliaMolSim Workshop 2024.
[Slides](https://docs.google.com/presentation/d/1CvGwFn0XjiIfAQ562RlIPGjXRKnsNXLYjmPRDFS7SQs/edit?usp=sharing) are also available for a tutorial in 2025.

Implemented features include:
- Non-bonded interactions - Lennard-Jones van der Waals/repulsion force, electrostatic Coulomb potential and reaction field, gravitational potential, soft sphere potential, Mie potential, Buckingham potential, double exponential potential.
- Gapsys and Beutler soft core variants for alchemical simulation.
- Bonded interactions - harmonic and Morse bonds, bond angles, various torsion angles, harmonic position restraints, FENE bonds and CMAP torsions.
- Ewald and particle mesh Ewald (PME) electrostatic summation.
- ReaxFF simulation and charge equilibration methods.
- Interfaces to allow the definition of new interactions, simulators, thermostats, loggers and bias potentials.
- Read in OpenMM XML force field files and coordinate files supported by [Chemfiles.jl](https://github.com/chemfiles/Chemfiles.jl). Support for graph-based residue template matching, residue patches and NBFIX terms.
- Write out trajectory files in formats supported by Chemfiles.jl, including DCD and XTC.
- Verlet, velocity Verlet, Störmer-Verlet, flexible Langevin, Nosé-Hoover, multiple time step and dissipative particle dynamics integrators.
- Andersen, Berendsen and velocity rescaling thermostats.
- C-rescale, Monte Carlo and Berendsen barostats with flexible virial calculation.
- Steepest descent, FIRE and L-BFGS energy minimization.
- Enhanced sampling methods including replica exchange MD, metadynamics, Times Square sampling and accelerated weight histogram.
- Monte Carlo simulation.
- Periodic, triclinic and infinite boundary conditions. Run simulations in 2D or 3D.
- Constraints with SHAKE, RATTLE, LINCS and SETTLE.
- Virtual sites defined in various ways.
- Flexible loggers to track arbitrary properties throughout simulations, including arbitrary time correlations.
- Cutoff and mixing algorithms for non-bonded interactions.
- Various neighbor list implementations to speed up the calculation of non-bonded forces, including the use of [CellListMap.jl](https://github.com/m3g/CellListMap.jl). Automatic displacement tracking to keep neighbor lists up to date.
- Implicit solvent Generalized Born and Surface Area (GBSA) methods.
- [Unitful.jl](https://github.com/PainterQubits/Unitful.jl) compatibility so numbers have physical meaning.
- Set up crystal systems using [SimpleCrystals.jl](https://github.com/ejmeitz/SimpleCrystals.jl).
- Flexible bias potentials and collective variables (CVs) with automated gradient calculation for CVs.
- Native support for the [ANI](https://github.com/aiqm/torchani) machine learning interatomic potential.
- Automatic multithreading on CPU.
- GPU acceleration on all backends supported by [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl), including NVIDIA, AMD, Intel and Apple GPUs.
- Run with single or double floating point precision.
- Hydrogen mass repartitioning.
- Some analysis functions, e.g. the radial distribution function.
- Visualise simulations as animations with [Makie.jl](https://makie.juliaplots.org/stable).
- Compatibility with [AtomsBase.jl](https://github.com/JuliaMolSim/AtomsBase.jl) and [AtomsCalculators.jl](https://github.com/JuliaMolSim/AtomsCalculators.jl), allowing integration with the wider Julia package ecosystem.
- Interface to use Python [ASE](https://ase-lib.org) calculators. Molly can be used with [i-PI](https://ipi-code.org) and as an ASE calculator via [IPICalculator.jl](https://github.com/JuliaMolSim/IPICalculator.jl).
- Control of random numbers during simulation, allowing reproducible stochastic simulations.
- Differentiable functions, including energies, forces, simulations and the λ gradients required for thermodynamic integration. Gradients pass through loggers, analysis functions, PME, implicit solvent, constraints and integrators.

Features not implemented include:
- System preparation such as adding hydrogens, solvent and ions. Other software like [Packmol.jl](https://github.com/m3g/Packmol.jl) is able to do this.
- Some popular enhanced sampling methods.
- Quantum mechanical methods such as density functional theory and multi-scale modelling.
- Domain decomposition to allow scaling across many threads and GPUs.

## Installation

[Julia](https://julialang.org/downloads) is required, with Julia v1.10 or later required to get the latest version of Molly.
It is recommended to run on the current stable Julia release for the best performance.
Install Molly from the Julia REPL.
Enter the package mode by pressing `]` and run `add Molly`.
If you want to run on a GPU you will also need to install the appropriate package for your system, e.g. `add CUDA`.

## Usage

Some examples are given here, see [the documentation](https://juliamolsim.github.io/Molly.jl/stable/documentation) for more on how to use the package.

Simulation of a Lennard-Jones fluid:
```julia
using Molly

n_atoms = 100
boundary = CubicBoundary(2.0u"nm")
temp = 298.0u"K"
atom_mass = 10.0u"g/mol"

atoms = [Atom(mass=atom_mass, σ=0.3u"nm", ϵ=0.2u"kJ * mol^-1") for i in 1:n_atoms]
coords = place_atoms(n_atoms, boundary; min_dist=0.3u"nm")
velocities = [random_velocity(atom_mass, temp) for i in 1:n_atoms]
pairwise_inters = (LennardJones(use_neighbors=false),)

simulator = VelocityVerlet(
    dt=0.002u"ps",
    coupling=AndersenThermostat(temp, 1.0u"ps"),
)

sys = System(
    atoms=atoms,
    coords=coords,
    boundary=boundary,
    velocities=velocities,
    pairwise_inters=pairwise_inters,
    loggers=(temp=TemperatureLogger(100),),
)

simulate!(sys, simulator, 10_000)
```

Simulation of a protein on GPU:
```julia
using Molly, CUDA

T = Float32
ff = MolecularForceField(
    joinpath(Molly.force_field_dir(), "amber14", "protein.ff14SB.xml"),
    joinpath(Molly.force_field_dir(), "amber14", "tip3p.xml"),
)

sys = System(
    joinpath(Molly.data_dir(), "6mrr_equil.pdb"),
    ff;
    array_type=CuArray,
    float_type=T,
    constraints=:hbonds,
    rigid_water=true,
    nonbonded_method=SetupPME(),
    hydrogen_mass=2,
    loggers=(
        energy=TotalEnergyLogger(10),
        writer=TrajectoryWriter(10, "traj_6mrr_20ps.dcd"),
    ),
)

minimizer = SteepestDescentMinimizer()
simulate!(sys, minimizer)

temp = T(298.0)u"K"
random_velocities!(sys, temp)
simulator = Langevin(
    dt=T(0.004)u"ps",
    temperature=temp,
    friction=T(1.0)u"ps^-1",
    coupling=MonteCarloBarostat(T(1.0)u"bar", temp, sys.boundary),
)

simulate!(sys, simulator, 5_000)
```
The above 20 ps simulation looks something like this when you view it in PyMOL:
![MD simulation](https://github.com/JuliaMolSim/Molly.jl/raw/master/docs/src/images/sim_6mrr.gif)

Performance is similar to existing software like [OpenMM](https://openmm.org), with benchmarks available in [the paper](http://arxiv.org/abs/2612.18790).

## Contributing

Contributions are very welcome including reporting bugs, fixing bugs, adding new features, improving performance, adding tests and improving documentation.
Feel free to open an issue or use the channels below to discuss your contribution.
New features will generally require tests to be added as well.
As described in the documentation, potentials implementing the [AtomsCalculators](https://github.com/JuliaMolSim/AtomsCalculators.jl) interface can be used with Molly.
If you have an interesting example of such a potential in your package, do contribute an example to the Molly documentation.
See the [roadmap issue](https://github.com/JuliaMolSim/Molly.jl/issues/2) for some discussion of recent progress and future plans.

Join the #molly channel on the [JuliaMolSim Zulip](https://juliamolsim.zulipchat.com/join/j5sqhiajbma5hw55hy6wtzv7), the #juliamolsim channel on the [Julia Slack](https://join.slack.com/t/julialang/shared_invite/zt-26arhonkh-WYNI2rI2X85jcbkn6pRAjA) or post on the [Julia Discourse](https://discourse.julialang.org) to discuss the usage and development of Molly.jl.

Molly.jl follows the Contributor Covenant [code of conduct](https://github.com/JuliaMolSim/Molly.jl/blob/master/CODE_OF_CONDUCT.md).

## Citation

If you use Molly, please cite the following paper ([bib entry here](https://github.com/JuliaMolSim/Molly.jl/blob/master/CITATION.bib)):

- Greener JG, Blanco-González A, Meitz EJ, Geng RY, Rovers E, Gambini G, Schulze TK, Gummow MJ, Guo M, Rao JS, Venkatesh P, D N SS, Micluța-Câmpeanu S, Järvinen T, Blassel N, Zimmerberg N, Sulzer I, Witzky Y, Crucitti D, La Torre DU, Martínez L, Schloss J, Besard T, Moses WS, Churavy V, [arXiv](http://arxiv.org/abs/2612.18790) (2026)
