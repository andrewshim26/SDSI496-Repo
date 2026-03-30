# Machine Learning Model Selection with Complex Sample Survey Data
## Details
This repository includes the following files:
- [`original_data_generation`]: Synthetic data generation using census summary file 1
- [`additional_data_generation`]: Synthetic data generation using places dataset
- [`dataset_merger`]: Merging various datasets for model evaluation

## Getting Started
1. We use [Gurobi Optimizer] as our optimization solver in this implementation. Gurobi provides free, unlimited-use acedemic licenses at <https://www.gurobi.com/features/academic-named-user-license/>. Please follow the instructions to install a Gurobi Optimizer license on your device.
2. Clone repo and install [`requirements.txt`] in a Python>=3.8.0 environment.
3. Download input data for modeling and validation. Place files into data folder.
* [usa_microdata_all.csv](https://figshare.com/articles/dataset/SASM/22056893) Individual level: Synthesized by original research
* [places_dataset.csv](https://data.cdc.gov/500-Cities-Places/PLACES-Local-Data-for-Better-Health-Census-Tract-D/cwsq-ngmh/about_data) - Individual levle: Synthesized by CDC