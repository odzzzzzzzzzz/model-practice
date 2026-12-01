# Gym member clustering and extras credit

## Reproduce the results

From this directory, use Python 3.11 or newer.

```sh
python -m pip install -r requirements.txt
python gym_clustering.py --plot elbow.png --assignments member_assignments.csv
```

The command prints the numbers recorded in `analysis.txt`, renders the training
and test elbow curves, and writes the segment assignment and policy value for
each member.

## Data, features and evaluation

The course CSV provides one row per member, with averages for the past three
months. The 70/30 split uses random seed 42. All six descriptive fields are
included. Member ID is retained in the output for lookup and excluded from
clustering. Extras spend represents how members use paid gym services.
A standard scaler fitted on the training set puts the six inputs on comparable
scales. Eight k-means fits use the same features and scaling, with 50
initializations per fit and k from 1 to 8.

The elbow is the k with the largest drop in the improvement from adding another
cluster. The training curve selects four clusters. Test spread is calculated
with the frozen training centers by summing the squared distance from each
test member to the nearest center. The test elbow is also at four. The test
sum of squares falls from 600.73 for k=1 to 149.98 for k=4. Raw train and test
totals have different scales because the sets contain different numbers of
members.

## Segment profiles

The segment names summarize the training centers in the original units.

- New light users visit about 3 times a month, joined about 6 months ago, and
  spend about $9 on extras.
- Long-tenured regulars have been members about 58 months and visit about
  12 times a month.
- Frequent long-session users visit about 16 times a month, averaging
  64 minutes per visit and about one class a month.
- Group-class regulars take about 7 classes a month and spend about $47 on
  extras.

## Offer policy and financial assumptions

Baseline sends the $10 credit to every member. The segment offer is fixed using
training data. Give a segment the credit only if the sum of its training
members' credit values is positive. A member who spends under $20 contributes
+$5 if credited. A member who spends $20 or more contributes -$10 if credited.
Withholding credit contributes $0 in incremental value under these assumptions.
A segment needs more than two-thirds of its members below $20 to have positive
credit value under these assumptions. The long-tenured segment's training
centroid is below $20, but just 27 of 45 training members are below $20
individually.

The four-segment policy credits New light users, including the example member.
The monthly net calculations use individual members' spend and the same policy
for the training set, the test set, and the full membership. The estimates use
the assignment's response and margin assumptions.
