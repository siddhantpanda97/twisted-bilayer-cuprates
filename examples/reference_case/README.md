# The reference_cases.

We have shown the results for two different twist angles for the same filling $\nu=0.4*$number_of_sites and tunnleing strength $g_0=0.03$.
The $0\degree$ twist angle for those paramaters is a pure $d$-wave state whereas for the $36.87\degree$ twist angle is a d+id state.
The calculations for the $0\degree$ cross the convergence threshold of $10^(-7)$ in 499 iterations wheras the $36.87\degree$ case cross es
the convergence threshsold after 5266 iterations.

## Convergence

<p align="center">
  <img src="0_twist/figures/convergence.png" width="48%">
  <img src="36.87_twist/figures/convergence.png" width="48%">
</p>

<p align="center">
  <b>0° twist</b>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <b>36.87° twist</b>
</p>


# The order parameter matrix

The Moire\' unit cell for the $0\degree$ twist angle case has 2 elements per unit cell whereas the $36.87\degree$ case 10 sites and thus a $10*10$ matrix as shown below.
The $0\degree$ case shows a nodal d-wave gap in momentum space but the gap struture for $36.87\degree$ case can also be understood by looking at the fourier transforms 
corresponding to each matrix element. We has discussed this in detail in our manuscript mentioned the main README file for the repository.

## 0° twist

### Real part of the order parameter

<p align="center">
  <img src="0_twist/figures/gap_real_momentum.png" width="48%">
  <img src="36.87_twist/figures/gap_real_realspace.png" width="48%">
</p>

<p align="center">
  <b>2*2 matrix for $0\degree$ twist</b>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <b>10*10 matrix for $36.87\degree$ twist</b>
</p>


We have also plotted the $\Delta_11(\bf k)$ for both the twist angles to show that it is non-zero for the $0\degree$ but not so for $36.87\degree$.
These files are in the respective figures folders. It can be explained by keeping in mind the nearest neighbiur indices in the Moire\' setup. 
Please refer to manuscript for more details.

# Irreps

The projection analysis clearly shows that the $0\degree$ gap is indeed a pure $d$-wave gap but the order paramater for $36.87\degree$ case is time reversal symmetry breaking d+id.

## Gauge-fixed irrep projections for $0\degree$ twist.
--------------------------------

A1
  x2_plus_y2: 0j
  z2: 0j

A2
  z: 0j
  z3: 0j
  z_x2_plus_y2: 0j

B1
  x2_minus_y2: (0.038573540677188586+0j)
  xyz: 0j

B2
  xy: 0j
  z_x2_minus_y2: 0j

E
  x_y: [0.+0.j 0.+0.j]
  xz_yz: [0.+0.j 0.+0.j]
  xz2_yz2: [0.+0.j 0.+0.j]
  xy2_yx2: [0.+0.j 0.+0.j]
  x3_y3: [0.+0.j 0.+0.j]


## Gauge-fixed irrep projections for $36.87/degree$
--------------------------------

A1
  x2_plus_y2: 0j
  z2: 0j

A2
  z: 0j
  z3: 0j
  z_x2_plus_y2: 0j

B1
  x2_minus_y2: (3.469446951953614e-18-0.00785107037158063j)
  xyz: (-6.505213034913027e-19+0.0026170234571935447j)

B2
  xy: (0.013762824666399175+8.673617379884035e-19j)
  z_x2_minus_y2: (-0.01032211849979938-3.0357660829594124e-18j)

E
  x_y: [0.+0.j 0.+0.j]
  xz_yz: [0.+0.j 0.+0.j]
  xz2_yz2: [0.+0.j 0.+0.j]
  xy2_yx2: [0.+0.j 0.+0.j]
  x3_y3: [0.+0.j 0.+0.j]
  
  