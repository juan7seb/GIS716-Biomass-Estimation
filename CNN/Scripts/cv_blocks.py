
#Basic packages.
import pandas as pd
import numpy as np 
import os
from pathlib import Path

#Spatial packages
import geopandas as gpd
import rasterio
from rasterio.merge import merge

#Path to rasters.
out_folder = "/path/to/output/folder/"
rastr = rasterio.open(out_folder + "s1_s2_mosaic_4326.tif")

#Path to shapefile.
shp_folder = "/path/to/GEDI/points/"
shp = gpd.read_file(shp_folder + "gedi_l4a_v3_biomass_2019.shp")
shp = shp.to_crs(rastr.crs)
blocks = gpd.read_file("/path/to/CV/blocks/cv_blocks.shp")
blocks = blocks.to_crs(shp.crs)

#Joining the train-test block names.
shp = gpd.sjoin(shp, blocks[["role_f0", "geometry"]], how = "left", predicate = "within")
print("Blocks in intersection:")
print(shp["role_f0"][:10])

shp.to_file(out_folder + "gedi_l4a_v3_biomass_2019_cv.shp")
