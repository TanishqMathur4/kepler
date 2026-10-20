"""Load the KOI CSV, drop leaky columns, select features, clean."""
import pandas as pd

# path is relative to src/, so run scripts from inside src/
kepler_file_path =  '../data/cumulative.csv'
# comment='#' skips the 146 header lines the NASA export starts with
kepler_data = pd.read_csv(kepler_file_path, comment='#')

kepler_data.head()

kepler_data.columns

# physical measurements only; leaky columns (koi_pdisposition, koi_score, koi_fpflag_*) and ids are left out
features = ['koi_period', 'koi_duration', 'koi_depth', 'koi_impact', 'koi_prad', 'koi_teq', 
            'koi_insol', 'koi_model_snr', 'koi_steff', 'koi_slogg', 'koi_srad', 'koi_kepmag']

# drop rows missing any feature or the label
kepler_data = kepler_data.dropna(subset=features + ['koi_disposition'])

# X = inputs the model looks at, y = the answer it predicts
X = kepler_data[features]
y = kepler_data.koi_disposition
