
#'[Traditional Methods.]

#Loading packages and preferences----

#Data management.
library(tidyverse)
library(magrittr)
library(readxl)
library(RColorBrewer)
library(patchwork)

#Model management.
library(corrplot)
library(caret)

#Special models.
library(lme4)
library(ranger)

options(scipen = 999)
set.seed(1972)

folder <- "/path/to/output/folder//"

#Reading in data----

df_all <- read.csv(paste0(folder, "5x5_12.csv"))
df_all <- df_all[seq(12, nrow(df_all), by = 25), ]

#Modeling data----

#Choose the dataset
df <- df_all %>% select(-c(LON, LAT))

#Establishing training and testing dataframes 
train_df <- df[which(df$T == "train"), ] %>% select(-T)
test_df  <- df[which(df$T == "test"), ] %>% select(-T)
val_df <- df[which(df$T == "val"), ] %>% select(-T)
rm(df)

#Setting up some model training conditions.
folds <- createFolds(train_df$Y, k = 5, returnTrain = TRUE)
ctrl <- trainControl(method = "cv", index = folds)

#'[Linear Regression.]

#Linear model with all variables. 
lr_model <- lm(Y ~ ., train_df)
summary(lr_model)
lr_r2 <- summary(lr_model)$adj.r.squared
lr_rmse <- summary(lr_model)$sigma

#Predicting on the testing set to find accuracy on unseen data.
test_df$LM <- predict(lr_model, newdata = test_df)
plot(test_df$Y, test_df$LM)
abline(a = 0, b = 1)

#Calculating an out-of-bag R-squared value.
1 - sum((test_df$Y - test_df$LM)^2) / sum((test_df$Y - mean(test_df$Y))^2)

#'[Random Forest.]

set.seed(1972)

rf_model <- ranger(Y ~ ., data = train_df,
                   num.trees = 500, importance = "permutation")

#Predicting on the testing set to find accuracy on unseen data.
test_df$RF <- predict(rf_model, data = test_df)$predictions
plot(test_df$Y, test_df$RF)
abline(a = 0, b = 1)

#Calculating an out-of-bag R-squared value.
rf_r2 <- 1 - sum((test_df$Y - test_df$RF)^2) / sum((test_df$Y - mean(test_df$Y))^2)
rf_rmse <- sqrt(mean((test_df$Y - test_df$RF)^2))


#'[Partial Least Squares.]

#PLS with all variables.
pls_model <- train(Y ~ ., data = train_df,
                   method = "pls", trControl = ctrl,
                   metric = "RMSE", tuneLength = 20,
                   preProcess = c("center", "scale"))

#Extracting model R-squared value.
pls_r2 <- max(pls_model$results$Rsquared, na.rm = TRUE)
pls_rmse <- min(pls_model$results$RMSE, na.rm = TRUE)

sort(abs(pls_model$finalModel$loadings[,1]), decreasing = TRUE)
sort(abs(pls_model$finalModel$loadings[,2]), decreasing = TRUE)
sort(abs(pls_model$finalModel$loadings[,3]), decreasing = TRUE)

#Predicting on the testing set to find accuracy on unseen data.
test_df$PLS <- predict(pls_model, newdata = test_df)
plot(test_df$Y, test_df$PLS)
abline(a = 0, b = 1)

#Calculating an out-of-bag R-squared value.
1 - sum((test_df$Y - test_df$PLS)^2) / sum((test_df$Y - mean(test_df$Y))^2)

lr_r2_5x5 <- lr_r2
rf_r2_5x5 <- rf_r2
pls_r2_5x5 <- pls_r2

lr_rmse_5x5 <- lr_rmse
rf_rmse_5x5 <- rf_rmse
pls_rmse_5x5 <- pls_rmse

#Reading in data----

df_all <- read.csv(paste0(folder, "21x21_12.csv"))
df_all <- df_all[seq(220, nrow(df_all), by = 441), ]

#Modeling data----

#Choose the dataset
df <- df_all %>% select(-c(LON, LAT))

#Establishing training and testing dataframes 
train_df <- df[which(df$T == "train"), ] %>% select(-T)
test_df  <- df[which(df$T == "test"), ] %>% select(-T)
val_df <- df[which(df$T == "val"), ] %>% select(-T)
rm(df)

#Setting up some model training conditions.
folds <- createFolds(train_df$Y, k = 5, returnTrain = TRUE)
ctrl <- trainControl(method = "cv", index = folds)

#'[Linear Regression.]

#Linear model with all variables. 
lr_model <- lm(Y ~ ., train_df)
summary(lr_model)
lr_r2 <- summary(lr_model)$adj.r.squared
lr_rmse <- summary(lr_model)$sigma

#Predicting on the testing set to find accuracy on unseen data.
test_df$LM <- predict(lr_model, newdata = test_df)
plot(test_df$Y, test_df$LM)
abline(a = 0, b = 1)

#Calculating an out-of-bag R-squared value.
1 - sum((test_df$Y - test_df$LM)^2) / sum((test_df$Y - mean(test_df$Y))^2)

#'[Random Forest.]

set.seed(1972)

rf_model <- ranger(Y ~ ., data = train_df,
                   num.trees = 500, importance = "permutation")

#Predicting on the testing set to find accuracy on unseen data.
test_df$RF <- predict(rf_model, data = test_df)$predictions
plot(test_df$Y, test_df$RF)
abline(a = 0, b = 1)

#Calculating an out-of-bag R-squared value.
rf_r2 <- 1 - sum((test_df$Y - test_df$RF)^2) / sum((test_df$Y - mean(test_df$Y))^2)
rf_rmse <- sqrt(mean((test_df$Y - test_df$RF)^2))


#'[Partial Least Squares.]

#PLS with all variables.
pls_model <- train(Y ~ ., data = train_df,
                   method = "pls", trControl = ctrl,
                   metric = "RMSE", tuneLength = 20,
                   preProcess = c("center", "scale"))

#Extracting model R-squared value.
pls_r2 <- max(pls_model$results$Rsquared, na.rm = TRUE)
pls_rmse <- min(pls_model$results$RMSE, na.rm = TRUE)

sort(abs(pls_model$finalModel$loadings[,1]), decreasing = TRUE)
sort(abs(pls_model$finalModel$loadings[,2]), decreasing = TRUE)
sort(abs(pls_model$finalModel$loadings[,3]), decreasing = TRUE)

#Predicting on the testing set to find accuracy on unseen data.
test_df$PLS <- predict(pls_model, newdata = test_df)
plot(test_df$Y, test_df$PLS)
abline(a = 0, b = 1)

#Calculating an out-of-bag R-squared value.
1 - sum((test_df$Y - test_df$PLS)^2) / sum((test_df$Y - mean(test_df$Y))^2)

#Graphing----

#CNN results were manually put in, extracted from bcnn_out.

df <- data.frame(
  Model = rep(c("MLR", "RF",
                "PLS", "CNN"), 2),
  Sensor = rep(c("Window Size: 5×5", "Window Size: 21×21"), each = 4),
  R2 = c(lr_r2_5x5, rf_r2_5x5, pls_r2_5x5, 0.459,
         lr_r2, rf_r2, pls_r2, 0.573),
  RMSE = c(lr_rmse_5x5, rf_rmse_5x5, pls_rmse_5x5, 49.505,
           lr_rmse, rf_rmse, pls_rmse, 43.875)
)

# Long format for plotting
plot_df <- df %>%
  pivot_longer(cols = c(R2, RMSE),
               names_to = "Metric",
               values_to = "Value")

plot_df$Sensor %<>% factor(., levels = c("Window Size: 5×5", "Window Size: 21×21"))

ggplot(plot_df, aes(x = Model, y = Value, fill = Model)) +
  geom_col(width = 0.7, show.legend = FALSE) +
  geom_text(aes(label = ifelse(Metric == "R2", sprintf("%.3f", Value), sprintf("%.1f", Value))),
            vjust = 1, size = 12) +
  facet_grid(Metric ~ Sensor, scales = "free_y", switch = "y", 
             labeller = labeller(Metric = c("R2" = "R²", "RMSE" = "RMSE (Mg/ha)"))) +
  scale_fill_brewer(palette = "Set2") +
  labs(x = NULL, y = NULL) +
  theme_classic(base_size = 40) +
  theme(plot.title = element_text(size = 25),
        axis.text.x = element_text(angle = 25, hjust = 1),
        strip.placement = "outside",
        strip.position = "left",
        strip.background = element_blank())


