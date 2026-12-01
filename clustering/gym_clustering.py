"""Fit gym member segments, evaluate the elbow and compare credit policies."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

DATA = Path(__file__).with_name("gym_members.csv")
FEATURES = [
    "age", "visits_per_month", "avg_visit_minutes", "classes_per_month",
    "months_member", "monthly_extras_spend",
]
SEGMENT_NAMES = [
    "New light users", "Long-tenured regulars", "Frequent long-session users",
    "Group-class regulars",
]
SEED = 42
GROUP_COUNTS = np.arange(1, 9)
EXAMPLE = dict(zip(FEATURES, [30, 4, 42, 1, 5, 10]))


def credit_net(spend):
    """Monthly net contribution from the credit for each recipient."""
    return np.where(spend < 20, 25 * 0.60 - 10, -10)


def elbow(spread):
    """Return the k with the largest decrease in the marginal SSE reduction."""
    return int(GROUP_COUNTS[1:-1][np.argmax(np.diff(spread, n=2))])


def make_offer_rule(scaler, model, names, credited_clusters):
    def offer_for_member(member):
        row = pd.DataFrame([member], columns=FEATURES)
        cluster = model.predict(scaler.transform(row))[0]
        return names[cluster], cluster in credited_clusters

    return offer_for_member


def plot_elbow(path, train_spread, test_spread, chosen_k):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(GROUP_COUNTS, train_spread, "o-", label="Train (231 members)")
    ax.plot(GROUP_COUNTS, test_spread, "s-", label="Test (99 members)")
    ax.axvline(chosen_k, color="0.5", linestyle="--", linewidth=1)
    ax.set(
        xlabel="Number of segments (k)",
        ylabel="Within-cluster sum of squares",
        xticks=GROUP_COUNTS,
    )
    ax.legend(frameon=False)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(plot_path, assignments_path):
    data = pd.read_csv(DATA)
    train, test = train_test_split(data, test_size=0.30, random_state=SEED)
    scaler = StandardScaler().fit(train[FEATURES])
    train_x = scaler.transform(train[FEATURES])
    test_x = scaler.transform(test[FEATURES])
    all_x = scaler.transform(data[FEATURES])

    with threadpool_limits(limits=1):
        models = {
            k: KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(train_x)
            for k in GROUP_COUNTS
        }
        train_spread = [model.inertia_ for model in models.values()]
        test_spread = [-model.score(test_x) for model in models.values()]

    chosen_k = elbow(train_spread)
    test_elbow = elbow(test_spread)
    model = models[chosen_k]
    centers = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)
    # Number and name the fitted profiles from lowest to highest centroid spend.
    ordered_clusters = centers["monthly_extras_spend"].sort_values().index
    names = dict(zip(ordered_clusters, SEGMENT_NAMES, strict=True))
    ids = {cluster: rank for rank, cluster in enumerate(ordered_clusters, start=1)}
    train_net = pd.Series(credit_net(train["monthly_extras_spend"]))
    credited_clusters = set(train_net.groupby(model.labels_).sum().loc[lambda net: net > 0].index)

    cluster = pd.Series(model.predict(all_x), index=data.index)
    scores = data[["member_id", "monthly_extras_spend"]].assign(
        split=np.where(data.index.isin(train.index), "train", "test"),
        segment_id=cluster.map(ids),
        segment=cluster.map(names),
        gets_credit=cluster.isin(credited_clusters),
        baseline_monthly_net=credit_net(data["monthly_extras_spend"]).astype(int),
    )
    scores["v1_monthly_net"] = scores["baseline_monthly_net"].where(scores["gets_credit"], 0)

    print("DATA")
    print(f"Course CSV: {len(data)} members, {data.shape[1]} columns, 3-month averages")
    print(f"Train: {len(train)} members; test: {len(test)} members; random seed: {SEED}")
    print(f"Overall mean monthly extras spend: ${data['monthly_extras_spend'].mean():.2f}")
    print("Features: " + ", ".join(FEATURES))
    print("Excluded: member_id")
    print("Scaling: standardization fitted on training members only")
    print("\nWITHIN-CLUSTER SUM OF SQUARES")
    print(pd.DataFrame({"train": train_spread, "test": test_spread}, index=GROUP_COUNTS)
          .rename_axis("k").round(2).to_string())
    print(f"Training elbow: k={chosen_k}; test elbow: k={test_elbow}")
    reduction = 1 - test_spread[chosen_k - 1] / test_spread[0]
    print(f"Test spread reduction vs k=1: {reduction:.2%}")

    centers.index = centers.index.map(ids)
    centers = centers.rename_axis("segment_id").sort_index()
    print("\nTRAINING CENTROIDS (ORIGINAL UNITS)")
    print(centers.round(2).to_string())

    profiles = scores.groupby(["segment_id", "segment"], sort=True).agg(
        members=("member_id", "size"),
        spend_under_20=("monthly_extras_spend", lambda spend: spend.lt(20).sum()),
        all_member_avg_spend=("monthly_extras_spend", "mean"),
        gets_credit=("gets_credit", "first"),
        v1_net=("v1_monthly_net", "sum"),
    )
    profiles["train_members"] = pd.Series(model.labels_).map(ids).value_counts().reindex(
        profiles.index.get_level_values("segment_id")
    ).to_numpy()
    print("\nMEMBER ASSIGNMENTS AND OFFERS")
    print(profiles.round(2).to_string())
    offer_for_member = make_offer_rule(scaler, model, names, credited_clusters)
    segment, gets_credit = offer_for_member(EXAMPLE)
    print(f"New member: {segment}; credit: {'yes' if gets_credit else 'no'}")

    print("\nMONTHLY NET FROM THE CREDIT")
    for label, members in [("Train", scores[scores["split"].eq("train")]),
                           ("Test", scores[scores["split"].eq("test")]),
                           ("All", scores)]:
        baseline = members["baseline_monthly_net"].sum()
        targeted = members["v1_monthly_net"].sum()
        print(f"{label}: baseline {baseline:+,} USD, v1 {targeted:+,} USD, "
              f"change {targeted - baseline:+,} USD")

    if assignments_path is not None:
        scores.to_csv(assignments_path, index=False)
    if plot_path is not None:
        plot_elbow(plot_path, train_spread, test_spread, chosen_k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Output path for the optional elbow plot")
    parser.add_argument("--assignments", type=Path, help="Output path for member-level results")
    args = parser.parse_args()
    main(args.plot, args.assignments)
