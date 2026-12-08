# Hotel Booking Last-Minute Cancellation Prediction

Predicting which hotel bookings will be cancelled within 14 days of arrival, using Python and Scikit-learn.

## Problem
Late cancellations are the costly ones, because the room is hard to resell. Only a small share of bookings fall in this group, so a model that always predicts "no cancellation" looks accurate but catches nothing. The goal was to find these bookings, not to maximise accuracy.

## Dataset
Hotel Booking Demand dataset (City Hotel and Resort Hotel), 119,390 booking records. The CSV is not included in this repo. Download it from Kaggle (search "Hotel Booking Demand") and place it as `hotel_bookings.csv` next to the notebook.

## Approach
1. Removed 31,994 exact duplicate rows.
2. Defined the target: a booking cancelled 14 or fewer days before arrival (8.35% of bookings).
3. Removed data-leakage columns (is_canceled, reservation_status, reservation_status_date, assigned_room_type, booking_changes, required_car_parking_spaces, total_of_special_requests).
4. Filled missing values and one-hot encoded categorical features.
5. Split 70/30 with stratification and a fixed random seed (42).
6. Compared against a baseline that predicts no cancellations.
7. Trained a Random Forest (200 trees, balanced class weights).
8. Tuned the decision threshold and compared precision against recall at different cut-offs.

## Results
- Recall on late cancellations rose from 3.1% to 41.2% after class weighting and threshold tuning.
- At that setting, precision was [fill from notebook] at a cut-off of [fill from notebook].
- Accuracy is misleading here, since the baseline that never predicts a cancellation scores high accuracy but catches 0% of late cancels.

## Key takeaway
Checking for duplicates and data leakage mattered more than the choice of model. Lowering the cut-off catches more late cancels but flags more guests who would have stayed, so the right setting depends on what a missed cancellation costs the hotel.

## Tools
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## Files
- `Airbnd project.ipynb`: full analysis with outputs saved
- # hotel-booking-last-minute-cancellation-prediction
