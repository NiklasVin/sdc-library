
## Installing the library with pip
1. Clone the repository via
```bash
git@github.com:NiklasVin/sdc-library.git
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

3. Simulation files are located in the `cahn-hilliard` directory and `_toy-problems/biharmonic` directories.
