# SPEC: Abalone Age Classification

## Problem
Classify abalone into 3 age classes (Young, Mature, Old) based on physical measurements.

## Data
- Synthetic: 4177 samples, 7 features + sex
- Rings: 0-28 → Young(0-5), Mature(6-10), Old(11+)
- Features: Sex(M/F/I), Length, Diameter, Height, Whole_weight, Shucked_weight, Viscera_weight, Shell_weight
- Real data: UCI Abalone dataset

## Model
- Algorithm: RandomForestClassifier (n_estimators=100)
- Preprocessing: StandardScaler

## Output
- Class label: 0=Young, 1=Mature, 2=Old

## Port
- 6003
