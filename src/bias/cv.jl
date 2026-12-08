# Calculate collective variables

export
    CalcMinDist,
    CalcMaxDist,
    CalcCMDist,
    CalcSingleDist,
    CalcDist,
    calculate_cv,
    CalcAngle,
    CalcRg,
    CalcRMSD,
    CalcTorsion

@public cv_gradient,
    cv_period

# Defined in Enzyme extension, but available here for use in testing
function cv_gradient_enzyme end

# Does not account for periodic boundary conditions, assumes appropriate unwrapping
function center_of_mass(coords, atoms)
    masses = mass.(atoms)
    com = sum(masses .* coords; dims=1) ./ sum(masses)
    return only(com)
end

function pairwise_distance_matrix(coords_1::AbstractArray{SVector{D, C}},
                                  coords_2::AbstractArray{SVector{D, C}},
                                  calc_type,
                                  boundary) where {D, C}
    dist_matrix = zeros(C, length(coords_1), length(coords_2))
    if calc_type == :closest
        for i in eachindex(coords_1), j in eachindex(coords_2)
            dist_matrix[i, j] = norm(vector(coords_1[i], coords_2[j], boundary))
        end
    else
        for i in eachindex(coords_1), j in eachindex(coords_2)
            dist_matrix[i, j] = norm(coords_2[j] - coords_1[i])
        end
    end
    return dist_matrix
end

function check_calc_type(calc_type)
    if !(calc_type in (:closest, :raw))
        throw(ArgumentError("calc_type argument must be :closest or :raw, found $calc_type"))
    end
end

"""
    CalcMinDist(calc_type=:closest)

Bias the minimum distance between two groups of atoms.

Given as an argument to [`CalcDist`](@ref).
By default, distances are calculated between the closest periodic images.
Setting `calc_type=:raw` means that distances are calculated ignoring PBCs.

If distances are evaluated using the minimum image convention on an unwrapped system,
raw coordinates must be within a distance of 1.5x the box length of each other to
ensure correct results.
"""
struct CalcMinDist
    calc_type::Symbol

    function CalcMinDist(calc_type=:closest)
        check_calc_type(calc_type)
        new(calc_type)
    end
end

function dist_between_groups(md::CalcMinDist, coords_1, coords_2, boundary, args...; kwargs...)
    dist_matrix = pairwise_distance_matrix(coords_1, coords_2, md.calc_type, boundary)
    return minimum(dist_matrix)
end

"""
    CalcMaxDist(calc_type=:closest)

Bias the maximum distance between two groups of atoms.

Given as an argument to [`CalcDist`](@ref).
By default, distances are calculated between the closest periodic images.
Setting `calc_type=:raw` means that distances are calculated ignoring PBCs.

If distances are evaluated using the minimum image convention on an unwrapped system,
raw coordinates must be within a distance of 1.5x the box length of each other to
ensure correct results.
"""
struct CalcMaxDist
    calc_type::Symbol

    function CalcMaxDist(calc_type=:closest)
        check_calc_type(calc_type)
        new(calc_type)
    end
end

function dist_between_groups(md::CalcMaxDist, coords_1, coords_2, boundary, args...; kwargs...)
    dist_matrix = pairwise_distance_matrix(coords_1, coords_2, md.calc_type, boundary)
    return maximum(dist_matrix)
end

"""
    CalcCMDist(calc_type=:closest)

Bias the distance between the centers of mass of two groups of atoms.

Given as an argument to [`CalcDist`](@ref).
By default, distances are calculated between the closest periodic images.
Setting `calc_type=:raw` means that distances are calculated ignoring PBCs.

Should generally be used with molecule unwrapping since it assumes that the atoms
within each group are in the same periodic box.
If distances are evaluated using the minimum image convention on an unwrapped system,
raw coordinates must be within a distance of 1.5x the box length of each other to
ensure correct results.
"""
struct CalcCMDist
    calc_type::Symbol

    function CalcCMDist(calc_type=:closest)
        check_calc_type(calc_type)
        new(calc_type)
    end
end

function dist_between_groups(cd::CalcCMDist, coords_1, coords_2, boundary,
                             atoms_1, atoms_2, args...; kwargs...)
    com_1 = center_of_mass(coords_1, atoms_1)
    com_2 = center_of_mass(coords_2, atoms_2)
    if cd.calc_type == :closest
        com_dist_val = norm(vector(com_1, com_2, boundary))
    else
        com_dist_val = norm(com_2 - com_1)
    end
    return com_dist_val
end

"""
    CalcSingleDist(calc_type=:closest)

Bias the distance between two atoms.

Given as an argument to [`CalcDist`](@ref).
By default, distances are calculated between the closest periodic images.
Setting `calc_type=:raw` means that distances are calculated ignoring PBCs.

If distances are evaluated using the minimum image convention on an unwrapped system,
raw coordinates must be within a distance of 1.5x the box length of each other to
ensure correct results.
"""
struct CalcSingleDist
    calc_type::Symbol

    function CalcSingleDist(calc_type=:closest)
        check_calc_type(calc_type)
        new(calc_type)
    end
end

function dist_between_groups(sd::CalcSingleDist, coords_1, coords_2, boundary, args...; kwargs...)
    if length(coords_1) > 1 || length(coords_2) > 1
        throw(ArgumentError("CalcSingleDist can only be used with atom groups containing one atom"))
    end
    c1, c2 = only(coords_1), only(coords_2)
    if sd.calc_type == :closest
        dist_val = norm(vector(c1, c2, boundary))
    else
        dist_val = norm(c2 - c1)
    end
    return dist_val
end

"""
    CalcDist(atom_inds_1, atom_inds_2, dist_type=CalcMinDist(), correction=:pbc,
             has_virial=true)

Bias the distance between two atoms or groups of atoms.

Given as an argument to [`BiasPotential`](@ref).

# Arguments
- `atom_inds_1`: indices of the atom(s) in the first group.
- `atom_inds_2`: indices of the atom(s) in the second group.
- `dist_type=CalcMinDist()`: type of distance to calculate, one of [`CalcMinDist`](@ref),
    [`CalcMaxDist`](@ref), [`CalcCMDist`](@ref) or [`CalcSingleDist`](@ref).
- `correction=:pbc`: the correction to be applied to the molecules. `:pbc` keeps molecules
    whole, `:wrap` wraps all atoms inside the simulation box. If using multiple atoms in
    a group, they should generally be in the same molecule and `:pbc` should be used.
- `has_virial=true`: whether the virial contribution should be calculated for this
    collective variable.
"""
struct CalcDist{DT}
    atom_inds_1::Vector{Int}
    atom_inds_2::Vector{Int}
    dist_type::DT
    correction::Symbol
    has_virial::Bool

    function CalcDist(atom_inds_1, atom_inds_2, dist_type::DT=CalcMinDist(),
                      correction=:pbc, has_virial = true) where DT
        check_correction_arg(correction)
        return new{DT}(atom_inds_1, atom_inds_2, dist_type, correction, has_virial)
    end
end

"""
    calculate_cv(cv, coords, atoms, boundary, velocities; kwargs...)

Calculate the value of a collective variable (CV) with the current system state.

New CV types should implement this function.
This function does not apply the molecule correction over the boundaries;
[`BiasPotential`](@ref) makes the molecules whole beforehand when the `correction`
field of the CV is `:pbc`.
The gradient of this function with respect to coordinates, used to calculate forces,
is by default calculated with automatic differentiation when Enzyme is imported.
Alternatively, the [`Molly.cv_gradient`](@ref) function can be defined for a new CV type.
"""
function calculate_cv(cv::CalcDist, coords, atoms, boundary, args...; kwargs...)
    coords_1 = @view coords[cv.atom_inds_1]
    coords_2 = @view coords[cv.atom_inds_2]
    atoms_1 = @view atoms[cv.atom_inds_1]
    atoms_2 = @view atoms[cv.atom_inds_2]
    dist_val = dist_between_groups(cv.dist_type, coords_1, coords_2, boundary, atoms_1, atoms_2)
    return dist_val
end

# Computes the analytical gradient of the distance between two atoms.
#
# Mathematics:
# Let the coordinates of the two atoms be r_i and r_j.
# The minimum image vector from atom i to atom j is r_{ij} = r_j - r_i.
# The distance is given by d = |r_{ij}|.
# The gradients with respect to the atomic coordinates are:
# ∇_{r_i} d = -r_{ij}/d,    ∇_{r_j} d = r_{ij}/d

@doc raw"""
    cv_gradient(cv, coords, atoms, boundary, velocities; kwargs...)

Calculate the analytical gradient of a collective variable (CV) with respect to the
system coordinates.

Returns a tuple containing the gradient (as an array of vectors) and the current
value of the CV.
When Enzyme is imported this defaults to using AD, but an explicit method
can be provided for a given CV type and is defined for built-in CVs.
The AD approach should work with and without units.

Explicit methods are defined for:
- [`CalcDist`](@ref): distance between two atoms or groups (minimum, maximum, center of
    mass or single).
- [`CalcAngle`](@ref): angle defined by three atoms.
- [`CalcRg`](@ref): radius of gyration of a group of atoms.
- [`CalcRMSD`](@ref): root-mean-square deviation from a reference structure using Kabsch
    alignment.
- [`CalcTorsion`](@ref): torsion (dihedral) angle defined by four atoms.
"""
function cv_gradient(cv::CalcDist{CalcSingleDist}, coords, atoms, boundary, args...; kwargs...)
    i, j = cv.atom_inds_1[1], cv.atom_inds_2[1]
    c1, c2 = coords[i], coords[j]

    if cv.dist_type.calc_type == :closest
        r_ij = vector(c1, c2, boundary)
    else
        r_ij = c2 - c1
    end

    d = norm(r_ij)
    grad = ustrip_vec.(zero(coords))

    if d > zero(d)
        dir = r_ij / d
        grad[i] = -dir
        grad[j] = dir
    end

    return grad, d
end

# Computes the analytical gradient of the minimum distance between two groups of atoms.
#
# Mathematics:
# Let A and B be two sets of atoms.
# The minimum distance is defined by the specific pair (i*, j*) ∈ A x B that 
# minimizes d_{i,j} = |r_{i,j}|.
# The gradient evaluates to zero for all atoms except i* and j*, for which it reduces 
# to the single distance gradient:
# ∇_{r_{i*}} d = -r_{i*j*}/d,    ∇_{r_{j*}} d = r_{i*j*}/d
function cv_gradient(cv::CalcDist{CalcMinDist}, coords, atoms, boundary, args...; kwargs...)
    c1 = @view coords[cv.atom_inds_1]
    c2 = @view coords[cv.atom_inds_2]

    # Correctly initialize min_d2 by using the numeric typemax of the coordinate's float type
    T = eltype(eltype(coords))
    sample_d2 = oneunit(T)^2
    min_d2 = typemax(typeof(ustrip(sample_d2))) * oneunit(sample_d2)
    min_idx = (1, 1)

    if cv.dist_type.calc_type == :closest
        for (i, p1) in enumerate(c1), (j, p2) in enumerate(c2)
            d2 = sum(abs2, vector(p1, p2, boundary))
            if d2 < min_d2
                min_d2 = d2
                min_idx = (i, j)
            end
        end
        r_ij = vector(c1[min_idx[1]], c2[min_idx[2]], boundary)
    else
        for (i, p1) in enumerate(c1), (j, p2) in enumerate(c2)
            d2 = sum(abs2, p2 - p1)
            if d2 < min_d2
                min_d2 = d2
                min_idx = (i, j)
            end
        end
        r_ij = c2[min_idx[2]] - c1[min_idx[1]]
    end

    d = sqrt(min_d2)
    grad = ustrip_vec.(zero(coords))

    if d > zero(d)
        dir = r_ij / d
        grad[cv.atom_inds_1[min_idx[1]]] = -dir
        grad[cv.atom_inds_2[min_idx[2]]] = dir
    end

    return grad, d
end

# Computes the analytical gradient of the maximum distance between two groups of atoms.
#
# Mathematics:
# Let A and B be two sets of atoms.
# The maximum distance is defined by the specific pair (i*, j*) ∈ A x B that 
# maximizes d_{i,j} = |r_{i,j}|.
# The gradient is equivalent to the single distance gradient applied exclusively 
# to this maximizing pair.
function cv_gradient(cv::CalcDist{CalcMaxDist}, coords, atoms, boundary, args...; kwargs...)
    c1 = @view coords[cv.atom_inds_1]
    c2 = @view coords[cv.atom_inds_2]

    T = eltype(eltype(coords))
    sample_d2 = oneunit(T)^2
    max_d2 = typemin(typeof(ustrip(sample_d2))) * oneunit(sample_d2)
    max_idx = (1, 1)

    if cv.dist_type.calc_type == :closest
        for (i, p1) in enumerate(c1), (j, p2) in enumerate(c2)
            d2 = sum(abs2, vector(p1, p2, boundary))
            if d2 > max_d2
                max_d2 = d2
                max_idx = (i, j)
            end
        end
        r_ij = vector(c1[max_idx[1]], c2[max_idx[2]], boundary)
    else
        for (i, p1) in enumerate(c1), (j, p2) in enumerate(c2)
            d2 = sum(abs2, p2 - p1)
            if d2 > max_d2
                max_d2 = d2
                max_idx = (i, j)
            end
        end
        r_ij = c2[max_idx[2]] - c1[max_idx[1]]
    end

    d = sqrt(max_d2)
    grad = ustrip_vec.(zero(coords))

    if d > zero(d)
        dir = r_ij / d
        grad[cv.atom_inds_1[max_idx[1]]] = -dir
        grad[cv.atom_inds_2[max_idx[2]]] = dir
    end

    return grad, d
end

# Computes the analytical gradient of the center-of-mass distance between two groups of atoms.
#
# Mathematics:
# Let M_A and M_B be the total masses of groups A and B.
# Let R_A and R_B be their respective centers of mass, and D = |R_B - R_A|.
# Applying the chain rule through the center of mass definition, the gradients 
# for individual atoms are proportional to their fractional mass:
# ∇_{r_i} D = -(m_i/M_A) * (R_{AB}/D)    ∀ i ∈ A
# ∇_{r_j} D =  (m_j/M_B) * (R_{AB}/D)    ∀ j ∈ B
function cv_gradient(cv::CalcDist{CalcCMDist}, coords, atoms, boundary, args...; kwargs...)
    c1 = @view coords[cv.atom_inds_1]
    c2 = @view coords[cv.atom_inds_2]
    a1 = @view atoms[cv.atom_inds_1]
    a2 = @view atoms[cv.atom_inds_2]

    com1 = center_of_mass(c1, a1)
    com2 = center_of_mass(c2, a2)

    if cv.dist_type.calc_type == :closest
        r_12 = vector(com1, com2, boundary)
    else
        r_12 = com2 - com1
    end

    d = norm(r_12)
    grad = ustrip_vec.(zero(coords))

    if d > zero(d)
        dir = r_12 / d
        
        m1 = mass.(a1)
        m2 = mass.(a2)
        M1 = sum(m1)
        M2 = sum(m2)
        
        for (idx, i) in enumerate(cv.atom_inds_1)
            grad[i] += -dir * (m1[idx] / M1)
        end
        for (idx, j) in enumerate(cv.atom_inds_2)
            grad[j] += dir * (m2[idx] / M2)
        end
    end

    return grad, d
end

function calculate_virial!(virial_buff, cv::CalcDist, coords, forces, atoms, boundary)
    calculate_virial_dist!(virial_buff, cv.dist_type, cv, coords, forces, atoms, boundary)
end

function calculate_virial_dist!(virial_buff, dt::CalcSingleDist, cv, coords, forces, atoms, boundary)
    i = cv.atom_inds_1[1]
    j = cv.atom_inds_2[1]
    f_i = forces[i]

    if dt.calc_type == :closest
        r_ji = vector(coords[j], coords[i], boundary)
    else
        r_ji = coords[i] - coords[j]
    end

    virial_buff .+= r_ji * transpose(f_i)
end

function calculate_virial_dist!(virial_buff, dt::CalcMinDist, cv, coords, forces, atoms, boundary)
    c1 = @view coords[cv.atom_inds_1]
    c2 = @view coords[cv.atom_inds_2]
    
    T = eltype(eltype(coords))
    sample_d2 = oneunit(T)^2
    min_d2 = typemax(typeof(ustrip(sample_d2))) * oneunit(sample_d2)
    min_idx = (1, 1)
    
    if dt.calc_type == :closest
        for (i, p1) in enumerate(c1), (j, p2) in enumerate(c2)
            d2 = sum(abs2, vector(p1, p2, boundary))
            if d2 < min_d2
                min_d2 = d2
                min_idx = (i, j)
            end
        end
        r_ji = vector(c2[min_idx[2]], c1[min_idx[1]], boundary)
    else
        for (i, p1) in enumerate(c1), (j, p2) in enumerate(c2)
            d2 = sum(abs2, p2 - p1)
            if d2 < min_d2
                min_d2 = d2
                min_idx = (i, j)
            end
        end
        r_ji = c1[min_idx[1]] - c2[min_idx[2]]
    end
    
    # Only the selected pair feels the bias force, and summing over group 1 would cancel
    #   that force if both atoms of the pair are in group 1, as when the groups overlap
    f_i = forces[cv.atom_inds_1[min_idx[1]]]
    virial_buff .+= r_ji * transpose(f_i)
end

function calculate_virial_dist!(virial_buff, dt::CalcMaxDist, cv, coords, forces, atoms, boundary)
    c1 = @view coords[cv.atom_inds_1]
    c2 = @view coords[cv.atom_inds_2]
    
    T = eltype(eltype(coords))
    sample_d2 = oneunit(T)^2
    max_d2 = typemin(typeof(ustrip(sample_d2))) * oneunit(sample_d2)
    max_idx = (1, 1)
    
    if dt.calc_type == :closest
        for (i, p1) in enumerate(c1), (j, p2) in enumerate(c2)
            d2 = sum(abs2, vector(p1, p2, boundary))
            if d2 > max_d2
                max_d2 = d2
                max_idx = (i, j)
            end
        end
        r_ji = vector(c2[max_idx[2]], c1[max_idx[1]], boundary)
    else
        for (i, p1) in enumerate(c1), (j, p2) in enumerate(c2)
            d2 = sum(abs2, p2 - p1)
            if d2 > max_d2
                max_d2 = d2
                max_idx = (i, j)
            end
        end
        r_ji = c1[max_idx[1]] - c2[max_idx[2]]
    end
    
    # Only the selected pair feels the bias force, and summing over group 1 would cancel
    #   that force if both atoms of the pair are in group 1, as when the groups overlap
    f_i = forces[cv.atom_inds_1[max_idx[1]]]
    virial_buff .+= r_ji * transpose(f_i)
end

function calculate_virial_dist!(virial_buff, dt::CalcCMDist, cv, coords, forces, atoms, boundary)
    c1 = @view coords[cv.atom_inds_1]
    c2 = @view coords[cv.atom_inds_2]
    a1 = @view atoms[cv.atom_inds_1]
    a2 = @view atoms[cv.atom_inds_2]

    com1 = center_of_mass(c1, a1)
    com2 = center_of_mass(c2, a2)

    if dt.calc_type == :closest
        r_12 = vector(com2, com1, boundary)
    else
        r_12 = com1 - com2
    end

    # The bias force on atom k is c_k * f_12, where f_12 is the force between the centers
    #   of mass and c_k sums m_k / M_1 over group 1 and -m_k / M_2 over group 2, so recover
    #   f_12 by least squares since the sum over group 1 misses part of it when the groups
    #   overlap
    m1, m2 = mass.(a1), mass.(a2)
    M1, M2 = sum(m1), sum(m2)
    c = zeros(typeof(first(m1) / M1), length(coords))
    for (idx, i) in enumerate(cv.atom_inds_1)
        c[i] += m1[idx] / M1
    end
    for (idx, j) in enumerate(cv.atom_inds_2)
        c[j] -= m2[idx] / M2
    end
    c_norm2 = sum(abs2, c)
    # Zero when the groups are the same, in which case there is no bias force
    if !iszero(c_norm2)
        f_12 = sum(c .* forces) / c_norm2
        virial_buff .+= r_12 * transpose(f_12)
    end
    return virial_buff
end

"""
    CalcAngle(atom_inds::AbstractVector{Int}=[], correction=:pbc, has_virial::Bool=true)

A collective variable that calculates the angle defined by three atoms.

Given as an argument to [`BiasPotential`](@ref).
The angle is defined by the angle between the vectors (j -> i) and (j -> k), where the indices are given by `atom_inds`.

# Fields
- `atom_inds::AbstractVector{Int}`: The indices of the three atoms (i, j, k) defining the angle.
- `correction::Symbol`: The method used to handle periodic boundary conditions. Defaults to `:pbc`.
- `has_virial::Bool`: Whether the virial contribution should be calculated for this collective variable. Defaults to `true`.
"""
struct CalcAngle
    atom_inds::Vector{Int}
    correction::Symbol
    has_virial::Bool

    function CalcAngle(atom_inds=[], correction=:pbc, has_virial = true)
        check_correction_arg(correction)
        return new(atom_inds, correction, has_virial)
    end
end

function calculate_cv(cv::CalcAngle, coords, atoms, boundary, args...; kwargs...)
    c = @view coords[collect(cv.atom_inds)]
    return  bond_angle(c[1], c[2], c[3], boundary)
end

function cv_gradient(cv::CalcAngle, coords, atoms, boundary, args...; kwargs...)
    i, j, k = cv.atom_inds
    ri, rj, rk = coords[i], coords[j], coords[k]
    
    ba = vector_pad3D(rj, ri, boundary)
    bc = vector_pad3D(rj, rk, boundary)
    cross_ba_bc = ba × bc
    theta = bond_angle(ri, rj, rk, boundary)

    grad = ustrip_vec.(zero(coords)) / oneunit(eltype(eltype(coords)))
    if iszero_value(cross_ba_bc)
        return -grad, theta
    end
    pa = normalize(trim3D( ba × cross_ba_bc, boundary))
    pc = normalize(trim3D(-bc × cross_ba_bc, boundary))

    grad_i = pa / norm(ba)
    grad_k = pc / norm(bc)
    grad[i] = -grad_i
    grad[k] = -grad_k
    grad[j] = grad_i + grad_k

    return -grad, theta 
end

function calculate_virial!(virial_buff, cv::CalcAngle, coords, forces, atoms, boundary)
    ids = collect(cv.atom_inds)
    c = @view coords[ids]
    f = @view forces[ids]
    r_ji = vector(c[2], c[1], boundary) 
    r_jk = vector(c[2], c[3], boundary)
    
    virial_buff .+= r_ji * transpose(f[1]) + 
                    r_jk * transpose(f[3])
end

"""
    CalcRg(atom_inds=[], correction=:pbc, has_virial=true)

Bias the radius of gyration of a group of atoms.

Given as an argument to [`BiasPotential`](@ref).
The radius of gyration is calculated as for [`radius_gyration`](@ref).

# Arguments
- `atom_inds=[]`: indices of the atoms in the group, `[]` uses all atoms.
- `correction=:pbc`: the correction to be applied to the molecules. `:pbc` keeps molecules
    whole, `:wrap` wraps all atoms inside the simulation box. Generally atoms in a group
    should be in the same molecule and `:pbc` should be used.
- `has_virial=true`: whether the virial contribution should be calculated for this
    collective variable.
"""
struct CalcRg
    atom_inds::Vector{Int}
    correction::Symbol
    has_virial::Bool

    function CalcRg(atom_inds=[], correction=:pbc, has_virial = true)
        check_correction_arg(correction)
        return new(atom_inds, correction, has_virial)
    end
end

function calculate_cv(cv::CalcRg, coords, atoms, args...; kwargs...)
    atom_inds_used = (iszero(length(cv.atom_inds)) ? eachindex(coords) : cv.atom_inds)
    coords_used = @view coords[atom_inds_used]
    atoms_used = @view atoms[atom_inds_used]
    rg_val = radius_gyration(coords_used, atoms_used)
    return rg_val
end

# Computes the analytical gradient of the radius of gyration.
#
# Mathematics:
# The mass-weighted radius of gyration is:
# R_g = sqrt( (1/M) * Σ_k m_k |r_k - R_COM|^2 )
# 
# Differentiating with respect to the coordinates of atom k yields:
# ∇_{r_k} R_g = [m_k / (M * R_g)] * (r_k - R_COM)
#
# Note: The derivative of the center of mass R_COM with respect to r_k cancels out
# in the summation due to the definition of the center of mass.
function cv_gradient(cv::CalcRg, coords, atoms, boundary, args...; kwargs...)
    atom_inds_used = iszero(length(cv.atom_inds)) ? eachindex(coords) : cv.atom_inds
    c_used = @view coords[atom_inds_used]
    a_used = @view atoms[atom_inds_used]

    com = center_of_mass(c_used, a_used)
    m_used = mass.(a_used)
    M_total = sum(m_used)

    sample_r2 = sum(abs2, vector(com, c_used[1], boundary))
    rg_sq = zero(eltype(m_used)) * sample_r2

    for (idx, c) in enumerate(c_used)
        r_ic = vector(com, c, boundary)
        rg_sq += m_used[idx] * sum(abs2, r_ic)
    end
    
    rg_sq /= M_total
    rg = sqrt(rg_sq)

    grad = ustrip_vec.(zero(coords))

    if rg > zero(rg)
        factor = 1 / (M_total * rg)
        for (idx, i) in enumerate(atom_inds_used)
            r_ic = vector(com, c_used[idx], boundary)
            grad[i] += factor * m_used[idx] * r_ic
        end
    end

    return grad, rg
end

# For Rg and also for the RMSD the forces applied to the atoms 
# are dependent only on the relative configuration of said
# atoms, making them translationally invariant. Therefore:
#
# Σ F_i = 0
#
# We can exploit this fact to obtain the virial by computing 
#
# Ξ = Σ (r_i - r_COM) ⊗ F_i; 
#
# rearranging:
#
# Ξ = Σ ( r_i ⊗ F_i ) - r_COM ⊗ Σ F_i = Σ r_i ⊗ F_i
#
# which is equivalent to the standard definition of the virial!
# Note: we cannot just compute Σ r_i ⊗ F_i as this will give 
# different results depending on the choice of origin of coordinates.

function calculate_virial!(virial_buff, cv::CalcRg, coords, forces, atoms, boundary)
    # Select the relevant atoms/coordinates
    ids = (iszero(length(cv.atom_inds)) ? eachindex(coords) : cv.atom_inds)
    c_used = @view coords[ids]
    f_used = @view forces[ids]
    a_used = @view atoms[ids]
    
    # Calculate Center of Mass of the group to define relative coordinates
    com = center_of_mass(c_used, a_used)

    # Accumulate sum( (r_i - r_com) * F_i^T )
    for (c, f) in zip(c_used, f_used)
        # Vector from COM to atom i (r_i - r_com), handling PBC
        r_ic = vector(com, c, boundary) 
        virial_buff .+= r_ic * transpose(f)
    end
end

"""
    CalcRMSD(ref_coords, atom_inds=[], ref_atom_inds=[], correction=:pbc, has_virial=true)

Bias the root-mean-square deviation (RMSD) between the coordinates of a group of atoms
and a set of reference coordinates.

Given as an argument to [`BiasPotential`](@ref).
The two sets of coordinates are superimposed using the Kabsch algorithm, as for
[`rmsd`](@ref).

# Arguments
- `ref_coords`: reference coordinates.
- `atom_inds=[]`: indices of the atoms in the group, `[]` uses all atoms.
- `ref_atom_inds=[]`: indices of the reference coordinates to use, `[]` uses all coordinates.
- `correction=:pbc`: the correction to be applied to the molecules. `:pbc` keeps molecules
    whole, `:wrap` wraps all atoms inside the simulation box. Generally atoms in a group
    should be in the same molecule and `:pbc` should be used.
"""
struct CalcRMSD{RC}
    ref_coords::RC
    atom_inds::Vector{Int}
    ref_atom_inds::Vector{Int}
    correction::Symbol
    has_virial::Bool

    function CalcRMSD(ref_coords, atom_inds=[], ref_atom_inds=[], correction=:pbc, has_virial = true)
        check_correction_arg(correction)
        ref_coords_cpu = from_device(ref_coords)
        RC = typeof(ref_coords_cpu)
        new{RC}(ref_coords_cpu, atom_inds, ref_atom_inds, correction, has_virial)
    end
end

function calculate_cv(cv::CalcRMSD, coords, args...; kwargs...)
    coords_used, ref_coords_used = rmsd_coords(cv, coords)
    return rmsd(ref_coords_used, coords_used)
end

# Select the atoms of the system and of the reference used by a CalcRMSD collective variable
function rmsd_coords(cv::CalcRMSD, coords)
    atom_inds_used = (iszero(length(cv.atom_inds)) ? eachindex(coords) : cv.atom_inds)
    ref_atom_inds_used = (iszero(length(cv.ref_atom_inds)) ? eachindex(cv.ref_coords)
                                                           : cv.ref_atom_inds)
    return coords[atom_inds_used], cv.ref_coords[ref_atom_inds_used]
end

function calculate_cv_ustrip!(unit_arr, args...)
    cv = calculate_cv(args...)
    # Enzyme requires a unitless value to be returned
    # We strip the unit, store it and add it back on later
    unit_arr[1] = unit(cv)
    return ustrip(cv)
end

# Computes the analytical gradient of the optimal Root-Mean-Square Deviation (RMSD)
# using Kabsch alignment.
#
# Mathematics:
# Let r_k^{sys} be the current system coordinates and R_COM^{sys} be their centroid. 
# Let r_k^{ref} be the centered reference coordinates.
# The optimally aligned RMSD distance is:
# d_{RMSD} = sqrt( (1/N) * Σ_{k=1}^N |(r_k^{sys} - R_COM^{sys}) - Q r_k^{ref}|^2 )
#
# Because the rotation matrix Q optimally minimizes the distance, the derivative of Q 
# with respect to coordinates vanishes.
# The exact analytical gradient for an evaluated atom k simplifies to:
# ∇_{r_k} d_{RMSD} = [1 / (N * d_{RMSD})] * ((r_k^{sys} - R_COM^{sys}) - Q r_k^{ref})
function cv_gradient(cv::CalcRMSD, coords, args...; kwargs...)
    atom_inds_used = (iszero(length(cv.atom_inds)) ? eachindex(coords) : cv.atom_inds)
    c_used, ref_c_used = rmsd_coords(cv, coords)
    N = length(c_used)

    # Deviations of the rotated reference from the current coordinates
    diffs = kabsch_deviations(ref_c_used, c_used)
    rmsd_val = sqrt(mean(sum_abs2, diffs))

    grad = ustrip_vec.(zero(coords))

    if rmsd_val > zero(rmsd_val)
        factor = 1 / (N * rmsd_val)
        for (idx, i) in enumerate(atom_inds_used)
            grad[i] += factor * -diffs[idx]
        end
    end

    return grad, rmsd_val
end

function calculate_virial!(virial_buff, cv::CalcRMSD, coords, forces, atoms, boundary)
    # Select the relevant atoms/coordinates
    ids = (iszero(length(cv.atom_inds)) ? eachindex(coords) : cv.atom_inds)
    c_used = @view coords[ids]
    f_used = @view forces[ids]
    
    # RMSD with centering is translationally invariant.
    # We use the centroid of the current configuration as the reference point.
    com = mean(c_used)

    # Accumulate sum( (r_i - r_centroid) * F_i^T )
    for (c, f) in zip(c_used, f_used)
        # Vector from centroid to atom i
        r_ic = vector(com, c, boundary)
        virial_buff .+= r_ic * transpose(f)
    end
end

"""
    CalcTorsion(atom_inds::AbstractVector{Int}=[], correction=:pbc, has_virial::Bool=true;
                gradient_singularity_tol=1e-6)

A collective variable that calculates the torsion angle (dihedral) defined by four atoms.

Given as an argument to [`BiasPotential`](@ref).
The angle is the angle between the planes formed by atoms (i, j, k) and (j, k, l), where the indices are given by `atom_inds`, as for [`torsion_angle`](@ref).
The torsion gradient is regularized near collinear geometries using
`gradient_singularity_tol`, a dimensionless relative tolerance applied to the
bond-vector norms.

# Fields
- `atom_inds::AbstractVector{Int}`: The indices of the four atoms (i, j, k, l) defining the torsion.
- `correction::Symbol`: The method used to handle periodic boundary conditions. Defaults to `:pbc`.
- `has_virial::Bool`: Whether the virial contribution should be calculated for this collective variable. Defaults to `true`.
- `gradient_singularity_tol::Float64`: Relative tolerance used to cap torsion gradients near collinear geometries.
"""
struct CalcTorsion
    atom_inds::Vector{Int}
    correction::Symbol
    has_virial::Bool
    gradient_singularity_tol::Float64

    function CalcTorsion(atom_inds=[], correction=:pbc, has_virial=true;
                         gradient_singularity_tol=1e-6)
        check_correction_arg(correction)
        tol = Float64(gradient_singularity_tol)
        if !isfinite(tol) || tol <= 0
            throw(ArgumentError("gradient_singularity_tol must be finite and positive, " *
                                "got $gradient_singularity_tol"))
        end
        return new(atom_inds, correction, has_virial, tol)
    end
end

function calculate_cv(cv::CalcTorsion, coords, atoms, boundary, args...; kwargs...)
    c = @view coords[collect(cv.atom_inds)]
    return  torsion_angle(c[1], c[2], c[3], c[4], boundary)
end

# Computes the analytical gradient of the torsion (dihedral) angle defined by four atoms.
#
# Mathematics:
# Let the four atoms be i, j, k, l. Define bond vectors: 
# b_1 = r_j - r_i,  b_2 = r_k - r_j,  b_3 = r_l - r_k.
# Define normal vectors to the planes: 
# m = b_1 x b_2,    n = b_2 x b_3. 
# 
# The gradients are evaluated via the chain rule on:
# ϕ = atan2( |b_2|(b_1 · n), m · n )
#
# This yields:
# ∇_{r_i} ϕ =   (|b_2| / |m|^2) * m
# ∇_{r_l} ϕ = - (|b_2| / |n|^2) * n
# ∇_{r_j} ϕ = - (1 + (b_1 · b_2)/|b_2|^2) * ∇_{r_i} ϕ + ((b_2 · b_3)/|b_2|^2) * ∇_{r_l} ϕ
# ∇_{r_k} ϕ =   ((b_1 · b_2)/|b_2|^2) * ∇_{r_i} ϕ - (1 + (b_2 · b_3)/|b_2|^2) * ∇_{r_l} ϕ
function check_torsion_bond_norm(norm_value, label::AbstractString)
    if !isfinite(ustrip(norm_value)) || norm_value <= zero(norm_value)
        throw(ArgumentError("CalcTorsion cannot compute a finite gradient because $(label) " *
                            "has non-positive or non-finite length ($(norm_value))"))
    end
    return norm_value
end

function cv_gradient(cv::CalcTorsion, coords, atoms, boundary, args...; kwargs...)
    i, j, k, l = cv.atom_inds
    ri, rj, rk, rl = coords[i], coords[j], coords[k], coords[l]
    
    b1 = vector(ri, rj, boundary)
    b2 = vector(rj, rk, boundary)
    b3 = vector(rk, rl, boundary)
    
    m = cross(b1, b2)
    n = cross(b2, b3)
    
    b1_norm = check_torsion_bond_norm(norm(b1), "bond i-j")
    b2_norm = check_torsion_bond_norm(norm(b2), "bond j-k")
    b3_norm = check_torsion_bond_norm(norm(b3), "bond k-l")
    FT = typeof(float(ustrip(b2_norm)))
    tol = FT(cv.gradient_singularity_tol)
    length_scale = max(b1_norm, b2_norm, b3_norm)
    norm_floor = tol * length_scale
    b1_norm_eff = max(b1_norm, norm_floor)
    b2_norm_eff = max(b2_norm, norm_floor)
    b3_norm_eff = max(b3_norm, norm_floor)

    m_sq = sum(abs2, m)
    n_sq = sum(abs2, n)
    b2_sq = b2_norm^2
    m_sq_eff = max(m_sq, (tol * b1_norm_eff * b2_norm_eff)^2)
    n_sq_eff = max(n_sq, (tol * b2_norm_eff * b3_norm_eff)^2)
    b2_sq_eff = max(b2_sq, b2_norm_eff^2)

    grad = ustrip_vec.(zero(coords)) / oneunit(eltype(eltype(coords)))
    phi = torsion_angle(ri, rj, rk, rl, boundary)

    grad_i =  (b2_norm_eff / m_sq_eff) * m
    grad_l = -(b2_norm_eff / n_sq_eff) * n

    b1_dot_b2 = dot(b1, b2)
    b3_dot_b2 = dot(b3, b2)

    grad_j = -(1 + b1_dot_b2 / b2_sq_eff) * grad_i + (b3_dot_b2 / b2_sq_eff) * grad_l
    grad_k = (b1_dot_b2 / b2_sq_eff) * grad_i - (1 + b3_dot_b2 / b2_sq_eff) * grad_l

    grad[i] = grad_i
    grad[j] = grad_j
    grad[k] = grad_k
    grad[l] = grad_l
 
    return -grad, phi
end

function calculate_virial!(virial_buff, cv::CalcTorsion, coords, forces, atoms, boundary)
    ids = collect(cv.atom_inds)
    c = @view coords[ids]
    f = @view forces[ids]
    r_ji = vector(c[2], c[1], boundary) # r_i - r_j
    r_jk = vector(c[2], c[3], boundary) # r_k - r_j
    r_jl = vector(c[2], c[4], boundary) # r_l - r_j

    virial_buff .+= r_ji * transpose(f[1]) +
                    r_jk * transpose(f[3]) +
                    r_jl * transpose(f[4])
end

"""
    cv_period(cv)

Period of a periodic collective variable, or zero for a non-periodic one.

[`CalcTorsion`](@ref) is periodic with period 2π. All other built-in CVs are not periodic,
including [`CalcAngle`](@ref), whose values lie in [0, π]. Custom CV types that are
periodic define a method, which may depend on the instance, e.g.
`Molly.cv_period(cv::MyCV) = cv.period`.
"""
cv_period(cv) = 0
cv_period(::CalcTorsion) = 2π
