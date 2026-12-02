
#Basic packages.
import pandas as pd
import numpy as np
import os
from pathlib import Path

#Spatial packages
import geopandas as gpd
import rasterio
from rasterio.plot import show
from rasterio.merge import merge

#Plotting packages.
import matplotlib.pyplot as plt

print("Mosaic-ing Sentinel1...")

#Path to rasters.
rastr_folder1 = "/path/to/GEDI/batches/GEDI_AGB_S1_2019_summer_batch01"
rastr_folder2 = "/path/to/GEDI/batches/GEDI_AGB_S1_2019_summer_batch02"
tifs = list(Path(rastr_folder1).glob("*.tif")) + list(Path(rastr_folder2).glob("*.tif"))

print("Opening all rasters...")
datasets = [rasterio.open(tif) for tif in tifs]
print(datasets[0].descriptions)
print(datasets[0].tags())

print("Mosaic-ing...")

#Mosaicing while excluding the n_obs band.
mosaic, transform = merge(datasets, indexes = [1, 2])

print("Mosaic created successfully!")
print(f"Number of input rasters: {len(tifs)}")
print(f"Mosaic dimensions: {mosaic.shape}")

#Saving mosaic as a GeoTIFF.
output_path = "/path/to/output/folder/s1_mosaic.tif"

meta = datasets[0].meta.copy()
meta.update({
    "driver": "GTiff",
    "height": mosaic.shape[1],
    "width": mosaic.shape[2],
    "transform": transform,
    "count": mosaic.shape[0],
    "dtype": mosaic.dtype
})

print("Saving mosaic...")

with rasterio.open(output_path, "w", **meta) as tif:
    tif.write(mosaic)

    #Preserve band descriptions
    for i in [1, 2]:
        tif.set_band_description(i, datasets[0].descriptions[i - 1])

    #Preserve band tags
    for i in [1, 2]:
        tif.update_tags(i, **datasets[0].tags(i))

print(f"Mosaic saved successfully: {output_path}")

for ds in datasets:
    ds.close()

print("Mosaic-ing Sentinel2...")

#Path to rasters.
rastr_folder1 = "/path/to/GEDI/batches/GEDI_AGB_S2_2019_summer_batch01"
rastr_folder2 = "/path/to/GEDI/batches/GEDI_AGB_S2_2019_summer_batch02"
rastr_folder3 = "/path/to/GEDI/batches/GEDI_AGB_S2_2019_summer_batch03"
rastr_folder4 = "/path/to/GEDI/batches/GEDI_AGB_S2_2019_summer_batch04"
rastr_folder5 = "/path/to/GEDI/batches/GEDI_AGB_S2_2019_summer_batch05"
tifs = list(Path(rastr_folder1).glob("*.tif")) + list(Path(rastr_folder2).glob("*.tif")) + list(Path(rastr_folder3).glob("*.tif")) + list(Path(rastr_folder4).glob("*.tif")) + list(Path(rastr_folder5).glob("*.tif"))

print("Opening all rasters...")
datasets = [rasterio.open(tif) for tif in tifs]
print(datasets[0].descriptions)
print(datasets[0].tags())

print("Mosaic-ing...")

#Mosaicing while excluding the clear_obs band.
mosaic, transform = merge(datasets, indexes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

print("Mosaic created successfully!")
print(f"Number of input rasters: {len(tifs)}")
print(f"Mosaic dimensions: {mosaic.shape}")

#Saving mosaic as a GeoTIFF.
output_path = "/path/to/output/folder/s2_mosaic.tif"

meta = datasets[0].meta.copy()
meta.update({
    "driver": "GTiff",
    "height": mosaic.shape[1],
    "width": mosaic.shape[2],
    "transform": transform,
    "count": mosaic.shape[0],
    "dtype": mosaic.dtype
})

print("Saving mosaic...")

with rasterio.open(output_path, "w", **meta) as tif:
    tif.write(mosaic)

    #Preserve band descriptions
    for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
        tif.set_band_description(i, datasets[0].descriptions[i - 1])

    #Preserve band tags
    for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
        tif.update_tags(i, **datasets[0].tags(i))

print(f"Mosaic saved successfully: {output_path}")

for ds in datasets:
    ds.close()

print("Mosaic-ing Digital Elevation Model...")

#Path to rasters.
rastr_folder = "/path/to/DEM/batches/GEDI_AGB_TOPO_3DEP_batch01"
tifs = list(Path(rastr_folder).glob("*.tif"))

print("Opening all rasters...")
datasets = [rasterio.open(tif) for tif in tifs]
print(datasets[0].descriptions)
print(datasets[0].tags())

print("Mosaic-ing...")
mosaic, transform = merge(datasets)

print("Mosaic created successfully!")
print(f"Number of input rasters: {len(tifs)}")
print(f"Mosaic dimensions: {mosaic.shape}")

#Saving mosaic as a GeoTIFF.
output_path = "/path/to/output/folder/dem_mosaic.tif"

meta = datasets[0].meta.copy()
meta.update({
    "driver": "GTiff",
    "height": mosaic.shape[1],
    "width": mosaic.shape[2],
    "transform": transform,
    "count": mosaic.shape[0],
    "dtype": mosaic.dtype
})

print("Saving mosaic...")

with rasterio.open(output_path, "w", **meta) as tif:
    tif.write(mosaic)

    #Preserve band descriptions
    for i, name in enumerate(datasets[0].descriptions, 1):
        tif.set_band_description(i, name)

    #Preserve band tags
    for i in range(1, datasets[0].count + 1):
        tif.update_tags(i, **datasets[0].tags(i))

print(f"Mosaic saved successfully: {output_path}")

for ds in datasets:
    ds.close()
