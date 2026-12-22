# House Price Prediction
A historical unit-area valuation demonstration using linear regression and three features: house age, distance to MRT and nearby convenience-store count. Target units are NT$10,000 per ping (approximately 3.3 square metres), not total property price.

## Run
Install Python 3.12 and dependencies: `python -m pip install -r requirements.txt`.
If dataset.csv is absent, run `python prepare_dataset.py` to retrieve the original UCI dataset, select and rename four columns.
Run `python app.py --check` for model verification and `python -m streamlit run app.py` for the interface.

The 414 records are split 80/20 using seed 42. MAE, RMSE and R-squared are calculated on the test split. This is a historical educational demonstration, not a present-day appraisal.

Dataset: Yeh, I. (2018). Real Estate Valuation [Dataset]. UCI ML Repository. https://doi.org/10.24432/C5J30W. CC BY 4.0. Four selected columns retained and renamed. 
