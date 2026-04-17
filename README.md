# Machine Learning Model Selection with Complex Sample Survey Data
## Details
This repository includes the following files:
- **research_data_generation.ipynb**: Synthetic data generation using census summary file 1
- **places_data_generation.ipynb**: Synthetic data generation using places dataset
- **train.ipynb**: In progress
- **test.ipynb**: In progress

## Data Generation
1. Download input data for modeling and validation 
   1. [usa_microdata_all.csv](https://figshare.com/articles/dataset/SASM/22056893) - Individual level: Synthesized by research paper (code in `research_data_generation.ipynb`)
   2. [places_dataset.csv](https://data.cdc.gov/500-Cities-Places/PLACES-Local-Data-for-Better-Health-Census-Tract-D/cwsq-ngmh/about_data) - Tract level: Synthesized by CDC
2. Place files into data folder
3. Run bash command `pip install -r requirements.txt`
4. Run **places_data_generation.ipynb**
5. Load **places_dataset.csv** into **synthetic_dataset.db** using bash
   1.  `sqlite3 ./data/synthetic_dataset.db`
   2.  `.mode csv`
   3.  `.import ./data/usa_microdata_all.csv census`
6. Add target label by running `label_generation.ipynb`
7. Run bash command `sqlite3 ./data/synthetic_dataset.db < ./data_processing.sql`
8. Export synthetic_full in `./data/synthetic_dataset.db` into a csv labeled `synthetic_full.csv`

## Model Training
1. Run `python classifer.py --init`
2. Run `python classifier.py --sweep`
3. Results will output in directory `./log/sweep_{TIMESTAMP}`