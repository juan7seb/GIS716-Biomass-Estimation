
#Open an interactive HPC session, the below is sufficient:
#bsub -Is -n 16 -W 120 -R "rusage[mem=72GB]" bash

#Activate Conda environment and open R:
#conda activate /path/to/conda/environment/myPythonEnvironment
#R

library(terra)

dem <- rast("/path/to/output/folder/dem_mosaic_4326.tif")

#Each of the below take about 10 minutes to run.
t <- terrain(dem, v = c("slope", "aspect", "TPI", "TRI", "roughness", "flowdir"),  unit = "degrees")
writeRaster(t, "/path/to/output/folder/terrain_mosaic_4326.tif", overwrite = TRUE)

quit()

#Deactivate Conda environment:
#conda deactivate
