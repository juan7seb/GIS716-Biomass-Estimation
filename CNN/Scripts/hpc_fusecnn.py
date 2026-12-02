
#Basic packages.
import pandas as pd
import numpy as np
import re
import os

#Spatial packages
import geopandas as gpd
import rasterio

#Modelling packages.
import sklearn
import tensorflow as tf
import keras

out_folder = "/path/to/output/folder/"
#folder = out_folder + "5x5_tifs_12/"
folder = out_folder + "21x21_tifs_12/"
files = os.listdir(folder)

print("Reading in testing and training rasters...")

#Reading in names of test and train images.
train_names = [file for file in files if "train" in file]
test_names = [file for file in files if "test" in file or "val" in file]
print("Number of training images;", len(train_names))
print("Number of testing images:", len(test_names))

#clim_df = pd.read_csv(out_folder + "climate_5.csv")
clim_df = pd.read_csv(out_folder + "climate_21.csv")
train_climate = clim_df.set_index("name").loc[train_names]
train_climate = train_climate.reset_index(drop = True).drop(columns = ["Y", "T"])
test_climate = clim_df.set_index("name").loc[test_names]
test_climate = test_climate.reset_index(drop = True).drop(columns = ["Y", "T"])

from pathlib import Path
root = Path(folder)
tifs = list(root.rglob("*.tif"))
dictionary = {tif.name: tif for tif in tifs}

#Getting paths of all tifs in each split dataset.
train_tifs = [dictionary[name] for name in train_names]
test_tifs = [dictionary[name] for name in test_names]

#Need to .read() after rasterio.open() to get all the bands.

print("Adding all rasters to a list...")

train_rastr = []
for tif in train_tifs:
    #Adding each tif to a list.
    train_rastr.append(rasterio.open(tif).read())

test_rastr = []
for tif in test_tifs:
    #Adding each tif to a list.
    test_rastr.append(rasterio.open(tif).read())

print("RegEx for relabeling...")

#RegEx to remove the numbers and file name to just leave the label.
train_labels = [re.sub(r'^Biomass_|_window_.*$', '', name) for name in train_names]
print(train_labels[0])
print(train_tifs[0])
print(len(train_labels))
print(len(train_tifs))

#RegEx to remove the numbers and file name to just leave the label.
test_labels = [re.sub(r'^Biomass_|_window_.*$', '', name) for name in test_names]
print(test_labels[0])
print(test_tifs[0])
print(len(test_labels))
print(len(test_tifs))

train_labels = [float(label) for label in train_labels]
test_labels = [float(label) for label in test_labels]

#.shape gives ( bands, height(rows), width(columns) )
print("Shape of each raster: ", train_rastr[0].shape)
bands = 12

#CHANGE AS NEEDED.
#size = 5
size = 21

print("Cleaning up datasets...")

#Removing any training rasters whose dimensions are not (bands, 21, 21).
keep = [rastr.shape == (bands, size, size) for rastr in train_rastr]
train_rastr = [rastr for rastr in train_rastr if rastr.shape == (bands, size, size)]
train_labels = np.array(train_labels)[keep]

#Removing any testing rasters whose dimensions are not (bands, 21, 21).
keep = [rastr.shape == (bands, size, size) for rastr in test_rastr]
test_rastr = [rastr for rastr in test_rastr if rastr.shape == (bands, size, size)]
test_labels = np.array(test_labels)[keep]

#Reordering to height, width, bands for keras.
train_rastr = [rastr.transpose(1, 2, 0) for rastr in train_rastr]
test_rastr = [rastr.transpose(1, 2, 0) for rastr in test_rastr]

#Converting to numpy array for keras.
train_rastr = np.stack(train_rastr)
test_rastr = np.stack(test_rastr)

train_rastr = train_rastr.astype(np.float64)
test_rastr = test_rastr.astype(np.float64)

tf.keras.utils.set_random_seed(1956)

print("Training the CNN...")

#Defining the CNN architecture.
from keras import layers, models

if size == 21:
    image_input = layers.Input(shape=(size, size, bands))
    x = layers.Conv2D(32, (3, 3), activation = 'relu', padding = 'same')(image_input)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, (3, 3), activation = 'relu', padding = 'same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(128, (3, 3), activation = 'relu', padding = 'same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(256, (3, 3), activation = 'relu', padding = 'same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Flatten()(x)

    clim_input = layers.Input(shape = (8,))
    y = layers.Dense(64, activation = 'relu')(clim_input)

    combnd_input = layers.Concatenate()([x, y])
    z = layers.Dense(64, activation = 'relu')(combnd_input)

if size == 5:
    image_input = layers.Input(shape=(size, size, bands))
    x = layers.Conv2D(16, (3, 3), activation = 'relu', padding = 'same')(image_input)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, (3, 3), activation = 'relu', padding = 'same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Flatten()(x)

    clim_input = layers.Input(shape = (8,))
    y = layers.Dense(32, activation = 'relu')(clim_input)

    combnd_input = layers.Concatenate()([x, y])
    z = layers.Dense(32, activation = 'relu')(combnd_input)

output = layers.Dense(1, activation = 'linear')(z)
model = models.Model(inputs = [image_input, clim_input], outputs = output)

print(model.summary())

#Compiling the model.
model.compile(optimizer = 'adam',
              loss = "mse",
              metrics = ['mae'])

#Training the model over several epochs.
history = model.fit([train_rastr, train_climate], train_labels,
                    epochs = 50, batch_size = 64,
                    validation_data = ([test_rastr, test_climate], test_labels))

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
train_pred = model.predict([train_rastr, train_climate]).flatten()
test_pred = model.predict([test_rastr, test_climate]).flatten()

print("Training R²:", r2_score(train_labels, train_pred))
print("Testing R²:", r2_score(test_labels, test_pred))

print("MAE:", mean_absolute_error(test_labels, test_pred))
print("RMSE:", np.sqrt(mean_squared_error(test_labels, test_pred)))

model.save(out_folder + "fcnn.keras")
