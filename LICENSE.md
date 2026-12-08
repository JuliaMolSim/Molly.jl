The Molly.jl package is licensed under the MIT "Expat" License:

> Copyright (c) 2018-2026: Joe Greener and other contributors
> (https://github.com/JuliaMolSim/Molly.jl/graphs/contributors).
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
>

# Third-party material

Molly.jl contains code and data that come from, or are derived from, other projects.
They are listed below, with the copyright notices and licenses under which Molly.jl uses
them.
Each of these licenses is permissive and allows the material to be redistributed as part
of Molly.jl under the MIT license above, provided that the notices below are kept with it.

## OpenMM

Parts of the source code and data files of Molly.jl are derived from, or closely
follow, [OpenMM](https://openmm.org).
These parts of OpenMM are used under the following license:

> Portions copyright (c) 2008-2025 Stanford University and the Authors.
> Portions copyright (c) 2012-2026 University of Virginia and the Authors.
>
> Permission is hereby granted, free of charge, to any person obtaining
> a copy of this software and associated documentation files (the
> "Software"), to deal in the Software without restriction, including
> without limitation the rights to use, copy, modify, merge, publish,
> distribute, sublicense, and/or sell copies of the Software, and to
> permit persons to whom the Software is furnished to do so, subject
> to the following conditions:
>
> The above copyright notice and this permission notice shall be included
> in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
> OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
> MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
> IN NO EVENT SHALL THE AUTHORS, CONTRIBUTORS OR COPYRIGHT HOLDERS BE
> LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
> OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
> WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## OpenMMForceFields

Some data files are from [OpenMMForceFields](https://github.com/openmm/openmmforcefields).

> Copyright (c) 2016-2019 by
>     Chodera lab // Memorial Sloan Kettering Cancer Center
>     Pande group // Stanford University

## OpenFE

Some code and data files are derived from
[OpenFE](https://github.com/OpenFreeEnergy/openfe).

> Copyright (c) 2022 OpenFreeEnergy

## TorchANI

Some code and data files are derived from [TorchANI](https://github.com/aiqm/torchani)
and the [ANI model zoo](https://github.com/aiqm/ani-model-zoo).

> Copyright 2018- Xiang Gao and other ANI developers
>
> Copyright (c) 2020 AIQM

## a99SB-disp force field

The a99SB-disp force field files are converted from the GROMACS files at
https://github.com/paulrobustelli/Force-Fields, which take their parameters from the
[VIPARR-FF public force field repository](https://github.com/DEShawResearch/viparr-ffpublic).
These parameters are used under the following license:

> VIPARR-FF LICENSE AGREEMENT
>
> Copyright 2018, D. E. Shaw Research. All rights reserved.
>
> Redistribution and use of the VIPARR-FF chemical system data, with or without
> modification, is permitted provided that the following conditions are met:
>
> * Redistributions of the chemical system data must retain the
>   above copyright notice, this list of conditions, and the following
>   disclaimer.
>
> * Redistributions in binary form must reproduce the above copyright
>   notice, this list of conditions, and the following disclaimer in the
>   documentation and/or other materials provided with the distribution.
>
> Neither the name of D. E. Shaw Research nor the names of its contributors may
> be used to endorse or promote products derived from this software without
> specific prior written permission.
>
> THIS SOFTWARE AND DATA ARE PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
> "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
> THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
> ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE
> FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
> DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
> SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
> CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
> OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
> OF THIS SOFTWARE AND/OR DATA, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## Force field parameters from the literature

The force field files give the publications that the parameters come from.
For example:
- The AMBER, GAFF and GLYCAM parameters were converted from AmberTools, whose force fields
  are in the public domain ([Case et al. 2023](https://doi.org/10.1021/acs.jcim.3c01153)).
- The CHARMM36 parameters were converted from the CHARMM force field files of the MacKerell
  laboratory (https://mackerell.umaryland.edu/charmm_ff.shtml).
- The ReaxFF parameter files reproduce the parameter sets published in the supporting
  information of the cited articles.
