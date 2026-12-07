# SDC Library for FEniCSx

An automated Spectral Deferred Correction (SDC) time-integration library for [FEniCSx](https://fenicsproject.org/), supporting arbitrary Differential-Algebraic Equations (DAEs).

The library was implemented to evaluate the theoretical findings from my Master's thesis *"Solving the Cahn-Hilliard Equation with the Spectral Deferred Correction Method Using Physics-Inspired Preconditioners"* (link to it will be added in the future).
The repository includes all simulation scripts to reproduce the numerical experiments conducted within the thesis.

## Key Features
- **Automated Weak-Form Assembly:** The library automatically constructs the SDC/IMEX-SDC weak formulations after the weak spatial differential and algebraic UFL expressions are provided by users.
- **Arbitrary DAE Support:** Solve mixed finite-element formulations (differential equations coupled with algebraic constraints) via the `DifferentialEquation` and `Dirichlet_BC` wrappers.
- **Physics-Inspired Preconditioners:** Includes standard preconditioners ($Q_\Delta^{LU}$, $Q_\Delta^{IE}$) as well as custom preconditioners ($Q_\Delta^f$, $Q_\Delta^{\delta t}$) derived to support energy dissipation in gradient systems.
- **Multi-Level SDC (Proof of Concept):** Includes an experimental `MLSDC_Solver` extension using $p$-coarsening.


## Installing the library with pip
1. Clone the repository via
```bash
git clone git@github.com:NiklasVin/sdc-library.git
```
or
```bash
git clone https://github.com/NiklasVin/sdc-library.git
```
2. Navigate into the root directory of the repository and run
```bash
pip install .
```

## Running the SDC library in a Docker container
1. Build the Docker image in your terminal (from the directory containing the `Dockerfile`):
   ```bash
   docker build -t sdc-fenicsx .
   ```

2. Start an interactive Docker session:
   ```bash
   docker run -it --rm sdc-fenicsx
   ```

3. Simulation files are located in the `cahn-hilliard` and `_toy-problems/biharmonic` directories.

## Usage of the library

We recommend looking at the provided scripts for the [Cahn-Hilliard](cahn-hilliard/ch_sdc.py) and [biharmonic diffusion equation](_toy-problems/biharmonic/biharmonic_sdc.py) to understand how the library can be applied to problems.

For completeness, the core time-stepping API of `SDC_Solver` is summarized below:
- The prediction step is computed with the function:
```python
predict(self, dt:float, x_0:fem.Function, t:float,  dirichlet_bcs:Dirichlet_BC = None)
```
- One correction sweep is computed when calling the function
```python
correct(self, u_0 : fem.Function, u_k:list[fem.Function], dt:float, t:float, dirichlet_bcs:Dirichlet_BC)
```

For further theoretical and implementation details, please refer to the Master's thesis.