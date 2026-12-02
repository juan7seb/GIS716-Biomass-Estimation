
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

print("Raster dimensions:", rastr.shape)
print("Raster bounds:", rastr.bounds)
print("Raster bands:", rastr.count)
print("CRS:", rastr.crs)
print("Transform:", rastr.transform)

print("Reading in the shapefile...")

#Path to shapefile.
shp_folder = "/path/to/output/folder/"
shp = gpd.read_file(shp_folder + "gedi_l4a_v3_biomass_2019_cv.shp")
shp = shp.to_crs(rastr.crs)

print("Shapefile CRS:", shp.crs)
print("Geometry types:\n", shp.geometry.geom_type.value_counts())
print("Missing geometries:", shp.geometry.isna().sum())
print("Empty geometries:", shp.geometry.is_empty.sum())
print("Valid geometries:", shp.geometry.is_valid.sum())
print("First points:", shp.geometry.head())

print("Raster bounds:", rastr.bounds)
print("Shapefile bounds:", shp.total_bounds)

from shapely.geometry import Point
shp = shp[shp["agbd"] <= 500]
shp = shp.sort_values(by = "shot_num")

#Averaging every 5 consecutive points.
shp5ave = []
for i in range(0, len(shp), 5):

    group = shp.iloc[i:i+5]

    if len(group) < 5:
        continue

    x, y = group.geometry.x.mean(), group.geometry.y.mean()
    holdr = [(group['agbd'].mean(), group["role_f0"].unique()[0], Point(x, y))]
    shp5ave.extend(holdr)

shp5ave = gpd.GeoDataFrame({"Y": [x[0] for x in shp5ave], "T": [x[1] for x in shp5ave]},
                           geometry = [y[2] for y in shp5ave], crs = rastr.crs)

shp5ave.to_file(out_folder + "pts5ave.shp")

x = shp5ave.geometry.x.iloc[0]
y = shp5ave.geometry.y.iloc[0]

print("Point:", x, y)
print("Pixel:", rastr.index(x, y))

pts_coords = []
x, y, label, cv = shp5ave.geometry.x, shp5ave.geometry.y, round(shp5ave['Y'], 4), shp5ave['T']

#CHANGE BELOW AS NEEDED
#window = 5
window = 21
half = window//2

print("Generating window...")

#Creating a window around the centre of the pixel each GEDI point is in.
#This is done while also maintaining the class label for each point.
for i in range(0, len(shp5ave)):
    row, col = rastr.index(x[i], y[i])
    holder_coords = []

    for r in range(half, -half-1, -1):
        for c in range(-half, half+1):
            holder_coords.append((row + r, col + c, label[i], cv[i]))

    #Must use .extend() instead of .append() or it builds a list of lists.
    pts_coords.extend(holder_coords)

#Changing pixel coordinates to projection coordinates.
coords = list(zip(*rastr.xy([x[0] for x in pts_coords], [x[1] for x in pts_coords])))
coords = [(float(x), float(y)) for x, y in coords]
labels = [x[2] for x in pts_coords]
cvs = [x[3] for x in pts_coords]

print("First 10 coordinates:", coords[:10])
print("Unique coordinates:", len(set(coords[:1000])))

print("First 100 original point coordinates:")
print(shp5ave.geometry.head(100).apply(lambda geom: geom.coords[0]))

print("First 100 pixel indices:")
print([rastr.index(x, y) for x, y in zip(shp5ave.geometry.x.head(100), shp5ave.geometry.y.head(100))])

print("Sampling the raster...")

#Sampling at each of the generated coordinates.
xs, ys = zip(*coords)
data = list(rastr.sample(coords))
data = pd.DataFrame(data)
data.columns = ["VV", "VH", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
data["Y"] = labels
data["T"] = cvs
data["LON"] = xs
data["LAT"] = ys

print("Saving the result as a .csv file...")

#Removing empty cells (zeroes).
data = data[(data["VV"] != 0) & (data["VH"] != 0)]
#data.to_csv(out_folder + "5x5_12.csv", index = False)
data.to_csv(out_folder + "21x21_12.csv", index = False)

print("Writing the new window point shapefile...")

#Converting to Point objects.
coords = [Point(x, y) for x, y in coords]

#Creating a new shapefile with all the window points.
shp_21x21 = gpd.GeoDataFrame({"Y": labels, "T": cvs}, geometry = coords, crs = rastr.crs)

#Getting the pixel coordinates (in the raster) of each point.
xys = [rastr.index(point.x, point.y) for point in shp_21x21.geometry]
shp_21x21["row_id"] = [x[0] for x in xys]
shp_21x21["col_id"] = [y[1] for y in xys]

#Saving the window point shapefile.
#shp_21x21.to_file(out_folder + "5x5_pts.shp")
shp_21x21.to_file(out_folder + "21x21_pts.shp")



