# Twisted Bilayer Cuprates

Numerical framework for studying superconductivity in twisted bilayer
cuprates using a microscopic tight-binding model and self-consistent
Bogoliubov-de Gennes (BdG) calculations.

## Overview

This repository implements a microscopic model for twisted bilayer
square-lattice superconductors at commensurate twist angles. The code
constructs the twisted bilayer lattice, intralayer hopping, interlayer
tunneling, and nearest-neighbor pairing interactions, and solves the
resulting superconducting problem self-consistently using the
Bogoliubov-de Gennes formalism.

The workflow includes:

- construction of commensurate twisted bilayer geometries;
- intralayer nearest- and next-nearest-neighbor hopping;
- distance-dependent interlayer tunneling;
- construction of the normal-state Hamiltonian on a momentum grid;
- nearest-neighbor superconducting pairing interactions;
- self-consistent solution of the BdG equations with simultaneous
  chemical-potential adjustment;
- convergence monitoring and checkpointing;
- visualization of the real and imaginary parts of the superconducting
  order parameter in momentum and real space;
- global gauge fixing for visualization;
- projection of the real-space relative-bond order parameter onto
  irreducible-representation basis functions for symmetry analysis.

A complete example calculation is provided in
`examples/full_workflow.ipynb`.

## Related Publication

The model and computational framework implemented in this repository
were developed in connection with the following work:

**Siddhant Panda, Andreas Kreisel, Laura Fanfarillo, and P. J. Hirschfeld,  
"Gap structure and phase diagram of twisted bilayer cuprates from a
microscopic perspective,"  
Physical Review B 113, 224523 (2026).**

This work investigates the superconducting phase diagram of twisted
bilayer cuprates as a function of twist angle, interlayer tunneling,
filling, and temperature, including superconducting states that break
time-reversal symmetry.
[Physical Review B article](https://doi.org/10.1103/85jn-qp4t)
## Model

The system consists of two square-lattice layers rotated relative to one
another by a commensurate twist angle $\theta/2$. The commensurate geometry is
specified by the integers $m$ and $n$, with

$$
\theta = 2\arctan\left(\frac{m}{n}\right).
$$

Since square lattices are $C_4$ symmetric we can denote $\theta>45\degree$ as $90\degree-\theta$.
We explain the convention in more detail in the manuscript.

The normal-state Hamiltonian contains nearest- and next-nearest-neighbor
intralayer hopping together with distance-dependent interlayer
tunneling. The code can be modified to allow for longer range hoppings and different forms of tunneling as well.

The interlayer tunneling amplitude is modeled as

$$
g_{ij}=g_0\exp\left[-\frac{r_{ij}-c}{\rho}\right],$$


where $r_{ij}$ is the distance between sites in opposite layers,
$g_0$ controls the tunneling strength, $c$ is the interlayer
separation, and $\rho$ controls the spatial decay.

Superconductivity is introduced through nearest-neighbor pairing
interactions within each layer. The resulting Bogoliubov-de Gennes
Hamiltonian is solved self-consistently for the momentum-dependent
matrix order parameter

$$
\Delta_{ij}(\mathbf{k}).
$$


The chemical potential is updated during the self-consistency loop to
approach the requested filling.


## Repository Structure

```text
twisted-bilayer-cuprates/
├── src/
│   ├── lattice.py
│   ├── normal_state.py
│   ├── pairing.py
│   ├── self_consistency.py
│   ├── plotting.py
│   └── irrep.py
│
├── examples/
│   ├── full_workflow.ipynb
│   └── reference_case/
│       ├── figures/
│       └── results/
│
├── requirements.txt
├── .gitignore
└── README.md
```

The modules have the following roles:

- `lattice.py` — commensurate geometry, Moire\' site indexing, momentum grids,
  and lattice-coordinate utilities.
- `normal_state.py` — intralayer hopping, interlayer tunneling, and
  normal-state Hamiltonians.
- `pairing.py` — pairing interactions, BdG Hamiltonian construction,
  and pairing-kernel utilities.
- `self_consistency.py` — gap initialization and self-consistent BdG
  iteration.
- `plotting.py` — convergence plots, gauge fixing for visualization,
  and momentum- and real-space gap plots.
- `irrep.py` — relative-bond construction and irreducible-representation
  projections.
  
  
  ## Installation and Requirements

The code is written in Python and requires the following packages:

- NumPy
- SciPy
- Matplotlib
- Numba
- Jupyter

The core numerical dependencies are listed in `requirements.txt`.

Clone the repository using

```bash
git clone <repository-url>
cd twisted-bilayer-cuprates
```

and install the required packages with

```bash
pip install -r requirements.txt
```

The example calculation is provided as a Jupyter notebook  and can be
run using any compatible Jupyter environment containing the required
packages.


## Running the Complete Example

The complete calculation workflow is contained in

```text
examples/full_workflow.ipynb
```

The notebook is designed to run the calculation from beginning to end,
including lattice construction, Hamiltonian generation, self-consistent
BdG calculation, convergence analysis, visualization, and symmetry
projection.

Launch Jupyter from the repository and open the example notebook:

```bash
jupyter notebook
```

The notebook adds the repository root to the Python path and imports
the numerical routines from `src/`.

The main model and numerical parameters are specified near the beginning
of the notebook. These include the commensurate twist integers \(m,n\),
hopping parameters, interlayer tunneling parameters, pairing strength,
filling, temperature, momentum-grid size, and convergence tolerance.

Running the notebook creates

```text
examples/results/
```

for generated numerical output and

```text
examples/results/figures/
```

for generated figures.

These directories contain calculation output and are excluded from
version control.


## Self-Consistent BdG Calculation
The details of the BdG Hamiltonian and the calculation in the Moire\' setup is explained in detail in our manuscript mentioned above.

For each momentum point, the normal-state Hamiltonians
$H(\mathbf{k})$ and $H(-\mathbf{k})$  and the full interaction matrices $V_{ij}(\bf k-\bf k')$ are precomputed before entering the self-consistency loop. Rather than performing a loop over the momentum points in our self consistency we construct large matrices which contains all the $V_{ij}(\bf k-\bf k')$ and later during the self consistency creates matrices of the eigenvalues and eigenvectors such that the sum over kpoints can be reduced to effective matrix operations.

Starting from an initial superconducting order parameter, each self-consistency iteration:

1. constructs and diagonalizes the BdG Hamiltonian at every momentum;
2. evaluates the filling from the BdG eigenvectors and eigenvalues;
3. updates the chemical potential toward the requested filling;
4. calculates the updated superconducting order parameter;
5. mixes the new and previous order parameters;
6. imposes Pauli principle explicitely; and
8. evaluates the relative convergence of the order parameter.
9. Performs a global phase change after every 1000 iteration to get rid of 
   convergence issues due to fluctuation global phase.

The calculation terminates when the convergence reaches the specified
tolerance or when the maximum requested number of iterations is
reached.

During the calculation, checkpoints can be written to the `results/`
directory. The final converged gap, chemical potential, convergence
history, and converged iteration are retained for subsequent analysis.


## Visualization of the Superconducting Order Parameter

The superconducting order parameter is a complex matrix

$$
\Delta_{ij}(\mathbf{k}),
$$


where $i$ and $j$ label sites within the moiré unit cell.

The example workflow can visualize the real and imaginary parts of the
complete order-parameter matrix in both momentum and real space.

Before visualization, a single global gauge transformation is applied,

$$
\tilde{\Delta}=\Delta e^{-i\phi},
$$
where the phase $\phi$ is determined from a dominant real-space
component of the order parameter.

This transformation changes only the arbitrary global superconducting
phase and allows the relative real and imaginary structure of the order
parameter to be displayed consistently.

For each plotted quantity, the color scale is symmetric about zero,

$$
[-\Delta_{\max},+\Delta_{\max}],
$$

where $\Delta_{\max}$ is the maximum absolute value of the real or
imaginary component being displayed. Components below the numerical
plotting threshold are displayed as zero.

Individual matrix elements $\Delta_{ij}$ can also be plotted
separately in momentum or real space.


## Irreducible-Representation Analysis

The symmetry of the superconducting state can be analyzed by projecting
the converged order parameter onto irreducible-representation basis
functions. The point group for the twisted square lattice system is $D_4$.
### $D_4$ Character Table

| Irrep | In-plane order parameter | $E$ | $2C_4(z)$ | $C_2(z)$ | $2C'_2$ | $2C''_2$ | Basis functions (irrep notation) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| $A_1$ | $s$ wave | +1 | +1 | +1 | +1 | +1 | $x^2+y^2$ $(A_1^1)$, $z^2$ $(A_1^2)$ |
| $A_2$ | $g$ wave | +1 | +1 | +1 | -1 | -1 | $z$ $(A_2^1)$, $z^3$ $(A_2^2)$, $z(x^2+y^2)$ $(A_2^3)$ |
| $B_1$ | $d_{x^2-y^2}$ | +1 | -1 | +1 | +1 | -1 | $x^2-y^2$ $(B_1^1)$, $xyz$ $(B_1^2)$ |
| $B_2$ | $d_{xy}$ | +1 | -1 | +1 | -1 | +1 | $xy$ $(B_2^1)$, $z(x^2-y^2)$ $(B_2^2)$ |
| $E$ | $p$ wave | +2 | 0 | -2 | 0 | 0 | $(x,y)$, $(xz,yz)$, $(xz^2,yz^2)$, $(xy^2,x^2y)$, $(x^3+y^3)$ |


Since we dont project on all possible basis functions of an irreducible representation
the magnitudes of the projection dont contain the full information of the dominant irrep
and hence to make our calculations easier we work with relative coordinates between 
sites rather then the absolute coordinates.

First, each momentum-space matrix element $\Delta_{ij}(\mathbf{k})$ is Fourier transformed to obtain a
real-space relative-bond representation. Equivalent translated bonds are mapped to the 
representative bond closest to the origin.

The relative bonds are then projected onto few basis functions belonging to
the irreducible representations
$$
A_1,A_2,B_1, B_2,E.
$$


Several polynomial basis functions are evaluated for each
representation. The resulting complex projections are intended to
identify the **symmetry content** of the superconducting order
parameter.


### Gauge Convention for the Projections

Because the superconducting order parameter has an arbitrary global
phase, the raw irrep projections are also gauge dependent.

The projection with the largest absolute magnitude is used to define a
global phase, and the rest of the projections are gauge transformed to determine 
the exact symmetry of the order parameter


The example notebook prints the resulting gauge-fixed projections.
Numerically negligible projections below the specified threshold are
reported as zero.





### Interpreting the Symmetry Content

The printed gauge-fixed projections show which irreducible
representations are present in the converged superconducting state.

The symmetry classification should be determined from the collection of
nonzero projections rather than solely from the largest projection.
In particular, the relative complex phases between nonzero symmetry
components can be used to diagnose states that break time-reversal
symmetry.

The current implementation therefore reports the symmetry projections
rather than assigning an automatic superconducting-state or
time-reversal-symmetry-breaking label.


## Reference Case

There are two completed reference calculation is included in

```text
examples/reference_case/0_twist
examples/reference_case/53.13_twist
```

The directories contains the final numerical results and representative
figures from a fully converged run for $0\degree$ and $36.87\degree$ twist angle case for same filling 
and tunneling strength. Both reference cases have a figures folder and results 
folder which contains all the relevant data generated from the calculations.

For example-


```text
reference_case/0_twist
├──README.md
├── figures/
└── results/
    ├── Gap_final.npy
    ├── Gap_0.npy
    ├── chempot_final.npy
    ├── chempot_0.npy
    ├── conv_final.npy
    ├── conv_0.npy
    ├── convergence.npy
    └── converged_iteration.txt
```
Here final refers to the iteration which satisfies the convergence criterion.
We also store the relevant data for the first iteration and subsequently every 1000 iterations.
The reference cases provides an example of a pure d-wave state for $0\degree$ twist angle 
and TRSB d+id state for $53.13\degree$ twist.

The `figures/` directory contains the convergence history, the real and
imaginary parts of the gauge-fixed order parameter in momentum and real
space, and examples of selected individual order-parameter components.

## SLURM Script

An example SLURM submission script, `run_full_workflow.pbs`, is included
in the `slurm/` directory.

The provided script reflects the environment and scheduler settings used
for calculations on the University of Florida HiPerGator cluster.
Users running the code on other high-performance computing systems should
modify the account, QOS, module/environment setup, resource requests, and
other cluster-specific SLURM options as needed.

The code itself is not specific to HiPerGator or to the TensorFlow module
used in the example script; that module simply provides the Python,
Jupyter, and Numba environment used for the reference calculations.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{Panda2026TwistedBilayerCuprates,
    title   = {Gap structure and phase diagram of twisted bilayer cuprates from a microscopic perspective},
    author  = {Panda, Siddhant and Kreisel, Andreas and Fanfarillo, Laura and Hirschfeld, P. J.},
    journal = {Physical Review B},
    volume  = {113},
    pages   = {224523},
    year    = {2026},
    doi     = {10.1103/85jn-qp4t}
}

### Author and acknowledgments

And finish with:

```markdown
## Author

Siddhant Panda  
Department of Physics  
University of Florida


## Acknowledgments

The development of the model and computational framework benefited from
collaboration and discussions with Andreas Kreisel, Laura Fanfarillo,
and Peter J. Hirschfeld.
