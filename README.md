## Running the SDC library in a Docker container
1. Build the Docker image in your terminal (from the directory containing the `Dockerfile`):
   ```bash
   docker build -t sdc-fenicsx .
   ```

2. Start an interactive Docker session:
   ```bash
   docker run -it --rm sdc-fenicsx
   ```
