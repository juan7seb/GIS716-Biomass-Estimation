
#Basic packages.
import pandas as pd
import numpy as np
import os
from pathlib import Path

#Spatial packages
import geopandas as gpd
import rasterio
from rasterio.merge import merge

print("Reading in the raster...")

#Path to rasters.
out_folder = "/path/to/output/folder/"
rastr = rasterio.open(out_folder + "s1_s2_mosaic_4326.tif")
clim_rastr = rasterio.open("/path/to/climate/folder/climate_merged.tif")

#shp_21x21 = gpd.read_file(out_folder + "5x5_pts.shp")
shp_21x21 = gpd.read_file(out_folder + "21x21_pts.shp")

print("Writing each raster as its own .tif file...")

#Saving each window raster as its own .tif file.
#rastr_folder = out_folder + "5x5_tifs_12/"
rastr_folder = out_folder + "21x21_tifs_12/"
os.makedirs(rastr_folder, exist_ok = True)

#How many bands?
bands = 12

#CHANGE BELOW AS NEEDED
#size = 5
size = 21

climate_data = []
for i in range(0, len(shp_21x21), int(size*size)):

    profile = rastr.profile.copy()
    group = shp_21x21.iloc[i:i+int(size*size)]
    value = group["Y"].iloc[0]
    cv = group["T"].iloc[0]

    #Upper-left pixel coordinates
    row_min = group["row_id"].min()
    col_min = group["col_id"].min()

    #Read window pixels in the window.
    window = rasterio.windows.Window(col_min, row_min, size, size)

    #Is the entire window inside the raster?
    valid = (window.row_off >= 0 and window.col_off >= 0 and
             window.row_off + window.height <= rastr.height and
             window.col_off + window.width <= rastr.width)

    if not valid:
        continue

    rastr_21x21 = rastr.read(window = window)

    #Are there any zero values?
    if (rastr_21x21 == 0).any():
        continue

    profile.update({"height": size, "width": size, "count": bands,
                    "transform": rasterio.windows.transform(window, rastr.transform)})

    output_path = rastr_folder + f"Biomass_{value}_window_{i//(size*size)}_{cv}.tif"

    #Sampling climate at the central coordinates.
    center = group.iloc[int(((size*size)-1)/2)]
    xs, ys = center.geometry.x, center.geometry.y
    data = list(clim_rastr.sample([(xs, ys)]))[0]

    climate_data.append({
        "name": f"Biomass_{value}_window_{i//(size*size)}_{cv}.tif",
        "Y": value,
        "T": cv,
        "ppt": data[0],
        "solslope": data[1],
        "soltotal": data[2],
        "tdmean": data[3],
        "tmax": data[4],
        "tmin": data[5],
        "vpdmax": data[6],
        "vpdmin": data[7]
    })

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(rastr_21x21)

climate_df = pd.DataFrame(climate_data)
#climate_df.to_csv(out_folder + "climate_5.csv", index = False)
climate_df.to_csv(out_folder + "climate_21.csv", index = False)

