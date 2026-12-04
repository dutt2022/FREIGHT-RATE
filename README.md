PROJECT DESCRIPTION:-
Load train-test.csv and validation.csv. .
Train and validate your model using `data/train_test.csv`.
1. . Predict every load in `data/validation.csv`. Each load has a unique `load_id`.
2. 2. . Fill the matching `predicted_rate` values in `data/validation_predictions_template.csv` and save it as `validation_predictions.csv`.
   3. 3. . Predict every row in `data/december_chart_inputs.csv` by fi lling its `predicted_rate` column.
      4.  4. . Install the requirements.txt followed ```bash
          5. 5. python -m pip install -r requirements.txt
             6.  6. by running python train_model.py and run:
                 7. 7. 8. python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv summary:OUTOUT
                       9.  9. Hold out October 2025 and Evaluation metrics were calculated across (prints MAE / RMSE / MAPE).
                           10.  10. Retrain on the full labeled dataset.
                                11. 11. Predict all 12,000 validation loads → validation_predictions.csv.
                                    12. 12. Predict all 31 December scenarios → updates december-chart-inputs.csv 

DESCRIPTION ●

Validation strategy: Chronological split (train on Jan–Sep 2025, hold out Oct 2025) rather than a random split, 
since the actual validation/December data occurs after the training period — a random split would leak future information and overstate performance.

● Data quality: Training and validation data each contain missing values (674 and 414 cells respectively).

Numeric columns are median-imputed; categorical columns are most-frequent-imputed. All preprocessing is fi t only on 
training data via a Pipeline + ColumnTransformer, so validation/prediction data never infl uences the imputation or encoding statistics.


● Model: HistGradientBoostingRegressor excels at capturing complex, non-linear interactions across tabular features while staying 
fast and well-regularized on medium-sized datasets (roughly 5,000 to 500,000 rows).
● 

● December scenarios:plots candidate_december.png,
reviewers can immediately see whether your model learned real temporal/seasonal freight patterns (such as day-of-week eff ects and mid-to-late
December holiday rate spikes : 

Your predictions strictly for that one fi xed shipment repeated across 2025-12-01 through 2025-12-31
File score.py Actually Does the following:

1. Validates Your Main Test Predictions across 12000 rows. 
(validate_predictions):

 ○ Checks that your main output CSV has exact columns load_id,predicted_rate, contains all 12,000 IDs 
(TE-000001 to TE-012000) without duplicates or NaNs, and ensures every predicted rate is a positive fi nite number.

3. Validates Your Fixed-Route December Predictions (validate_december):
4. 
5.  ○ Checks that your completed december_chart_inputs.csv covers all 31 days 
of December 2025 (2025-12-01 to 2025-12-31) while holding all other shipment attributes constant (Lexington → Fort Wayne, 360 miles, Dry Van, 32,000 lb)

. 3. Plots December Seasonality Behavior (save_december_chart):

○ Generates scorer_results/candidate_december.png, plotting how your model's predicted 
rate fl uctuates across the 31 days of December 2025 when only the date changes (allowing reviewers/Spotter to visually check whether your model captures 
holiday/year-end freight spikes without comparing it to full-year averages).
