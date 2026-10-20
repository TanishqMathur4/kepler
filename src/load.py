"""Load the KOI CSV, drop leaky columns, select features, clean."""
import pandas as pd

kepler_file_path =  '../data/cumulative.csv'
kepler_data = pd.read_csv(kepler_file_path, comment='#')

kepler_data.head()

kepler_data.columns

features = ['koi_period', 'koi_duration', 'koi_depth', 'koi_impact', 'koi_prad', 'koi_teq', 
            'koi_insol', 'koi_model_snr', 'koi_steff', 'koi_slogg', 'koi_srad', 'koi_kepmag']

kepler_data = kepler_data.dropna(subset=features + ['koi_disposition'])

X = kepler_data[features]
y = kepler_data.koi_disposition
