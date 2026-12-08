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
- With balanced class weights, the Random Forest catches 41.2% of last-minute cancellations at the default 0.5 cut-off (precision 23.2%, flagging 14.8% of bookings).
- Lowering the cut-off raises recall but flags far more guests: at 0.30 it catches 79.8% of late cancels with 12.7% precision, flagging 52.5% of bookings.
- Accuracy is misleading here. The model's accuracy at 0.5 is 83.7%, lower than a baseline that never predicts a cancellation (about 91.7%), yet that baseline catches 0% of late cancels.

## Key takeaway
Checking for duplicates and data leakage mattered more than the choice of model. Lowering the cut-off catches more late cancels but flags more guests who would have stayed, so the right setting depends on what a missed cancellation costs the hotel.

## Tools
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## Files
- `hotel_booking_cancellation_prediction.ipynb`: full analysis with outputs saved
- # hotel-booking-last-minute-cancellation-prediction
