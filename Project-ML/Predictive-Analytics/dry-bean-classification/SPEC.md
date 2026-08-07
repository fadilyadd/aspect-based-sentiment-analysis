# SPEC: Dry Bean Classification

## Problem
Classify dry beans into 3 types: Sekeli, Bombay, CA.

## Data
- Synthetic: 498 samples, 8 features
- Features: Area, Perimeter, MajorAxisLength, MinorAxisLength, AspectRation, Eccentricity, ConvexArea, EquivDiameter

## Model
- Algorithm: SVM (SVC with RBF kernel)
- Preprocessing: StandardScaler

## Output
- Class: 0=Sekeli, 1=Bombay, 2=CA

## Port
- 6005
