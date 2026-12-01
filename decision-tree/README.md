# Clinic no-show decision tree

## Reproduce the analysis

Use Python 3.11 or newer.

```sh
python -m pip install -r requirements.txt
python clinic_no_show.py
python clinic_no_show.py --plot tree.png
```

The first script invocation reproduces `analysis.txt`. The optional second
invocation also renders the fitted tree.

## Data and model

The source is the course-provided `clinic_appointments.csv`, with one row per
appointment. The outcome is `no_show` (1 for no-show, 0 for checked-in).
The stratified 70/30 split uses seed 42. The classifier uses all seven
pre-appointment fields, Gini impurity, maximum depth 3, and at least 10
training rows per leaf. Depth and leaf size limit how narrowly the model
can split the data. No-shows receive twice the weight of checked-in
appointments because a held no-show costs $120, versus $60 for overbooking
an appointment whose patient arrives. The test set is used only for evaluation.

The fitted tree starts with SMS reminder status, then splits on prior
no-shows in both branches. At the third level, it uses booking lead time
when no reminder was sent and age when a reminder was sent. These splits
describe patterns in the recorded appointments. The model does not estimate
the causal effect of sending a reminder.

## Policy evaluation

The baseline holds every appointment. Version 1 overbooks when the tree
predicts a no-show and holds otherwise. No-show is the positive class.
Precision is undefined for the baseline because it makes no positive
predictions, and the script displays 0% by convention.

Total monetary value is `-60 × FP - 120 × FN`. Divide by 120 to obtain
test-set value per appointment. Annual estimates apply the test-set value
per appointment to an illustrative 5,000 appointments per year. The clinic's
actual volume is unspecified, and the projection assumes comparable
appointment patterns and costs.
