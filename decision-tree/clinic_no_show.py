"""Reproduce the decision-tree analysis for the clinic no-show assignment."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

FEATURES = [
    "lead_time_days", "prior_no_shows", "age", "distance_miles",
    "sms_reminder", "new_patient", "appointment_hour",
]
DATA_PATH = Path(__file__).with_name("clinic_appointments.csv")
SEED = 42
ASSUMED_ANNUAL_VOLUME = 5_000
OVERBOOK_SHOW_COST = 60
HOLD_NO_SHOW_COST = 120
EXAMPLES = {
    "D": dict(zip(FEATURES, [21, 1, 27, 9.5, 0, 1, 15])),
    "E": dict(zip(FEATURES, [3, 0, 61, 2.0, 1, 0, 9])),
}


def make_booking_decision(model):
    """Bind the fitted tree to a rule that takes one appointment."""
    def booking_decision(appointment):
        row = pd.DataFrame([appointment], columns=FEATURES)
        return "overbook" if model.predict(row)[0] == 1 else "hold"

    return booking_decision


def describe_tree(model, node=0, indent=""):
    """Print splits and leaf IDs from the root down."""
    tree = model.tree_
    left, right = tree.children_left[node], tree.children_right[node]
    if left == right:
        prediction = model.classes_[tree.value[node, 0].argmax()]
        label = "no-show" if prediction == 1 else "checked-in"
        print(f"{indent}Leaf {node}: predicts {label}")
        return

    feature = FEATURES[tree.feature[node]]
    threshold = tree.threshold[node]
    print(f"{indent}Node {node}: {feature} <= {threshold:.4g}")
    print(f"{indent}  Yes")
    describe_tree(model, left, indent + "    ")
    print(f"{indent}  No")
    describe_tree(model, right, indent + "    ")


def describe_appointment(model, appointment, train_x, train_y):
    row = pd.DataFrame([appointment], columns=FEATURES)
    leaf = model.apply(row)[0]
    path = model.decision_path(row).indices
    steps = []
    for node in path[:-1]:
        feature = FEATURES[model.tree_.feature[node]]
        threshold = model.tree_.threshold[node]
        value = appointment[feature]
        comparison = "<=" if value <= threshold else ">"
        steps.append(f"{feature}: {value:g} {comparison} {threshold:.4g}")

    in_leaf = model.apply(train_x) == leaf
    training_no_shows = train_y[in_leaf].sum()
    print("  Path: " + " -> ".join(steps))
    print(f"  Leaf {leaf}: {training_no_shows}/{in_leaf.sum()} training no-shows")


def evaluate(name, labels, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    total = -OVERBOOK_SHOW_COST * fp - HOLD_NO_SHOW_COST * fn
    per_appointment = total / len(labels)
    precision = precision_score(labels, predictions, zero_division=0)
    precision_note = " (undefined, reported as 0)" if tp + fp == 0 else ""
    print(f"{name}: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"  Accuracy: {accuracy_score(labels, predictions):.2%}")
    print(f"  No-show precision: {precision:.2%}{precision_note}")
    print(f"  No-show recall: {recall_score(labels, predictions):.2%}")
    print(f"  Total value: {money(total)}")
    print(f"  Value per appointment: {money(per_appointment)}")
    return total


def money(value):
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


def main(plot_path=None):
    data = pd.read_csv(DATA_PATH)
    if data.isna().any().any():
        raise ValueError("The assignment data must have no missing values.")
    if set(data["no_show"]) != {"checked-in", "no-show"}:
        raise ValueError("Unexpected no_show labels.")

    x = data[FEATURES]
    y = data["no_show"].eq("no-show").astype(int)
    train_x, test_x, train_y, test_y = train_test_split(
        x, y, test_size=0.30, stratify=y, random_state=SEED
    )

    # The loss of a missed opportunity is twice the loss of an unnecessary
    # overbooking. Give no-shows twice the weight of checked-in appointments.
    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=3,
        min_samples_leaf=10,
        class_weight={0: 1, 1: 2},
        random_state=SEED,
    )
    model.fit(train_x, train_y)

    print("DATA")
    print(f"All appointments: {len(data)} rows, {data.shape[1]} columns")
    for name, labels in [("All", y), ("Train", train_y), ("Test", test_y)]:
        print(f"{name}: {len(labels)} appointments, {labels.sum()} no-shows ({labels.mean():.2%})")

    print("\nMODEL")
    print(f"Inputs: {', '.join(FEATURES)}")
    print(f"Actual tree depth: {model.get_depth()}")
    describe_tree(model)

    print("\nHELD-OUT TEST PERFORMANCE AND VALUE")
    baseline_total = evaluate("Baseline", test_y, np.zeros(len(test_y), dtype=int))
    test_predictions = model.predict(test_x)
    tree_total = evaluate("v1", test_y, test_predictions)
    print(f"v1 training accuracy: {model.score(train_x, train_y):.2%}")
    print(f"v1 test accuracy: {model.score(test_x, test_y):.2%}")
    improvement = tree_total - baseline_total
    print(f"v1 minus baseline on test set: {money(improvement)}")
    print(f"v1 minus baseline per appointment: {money(improvement / len(test_y))}")

    print(f"\nANNUAL PROJECTION ({ASSUMED_ANNUAL_VOLUME:,} appointments assumed)")
    for name, total in [("Baseline", baseline_total), ("v1", tree_total), ("v1 minus baseline", improvement)]:
        print(f"{name}: {money(total * ASSUMED_ANNUAL_VOLUME / len(test_y))}")

    booking_decision = make_booking_decision(model)
    print("\nUPCOMING APPOINTMENTS")
    for name, appointment in EXAMPLES.items():
        print(name)
        describe_appointment(model, appointment, train_x, train_y)
        print(f"  Decision: {booking_decision(appointment)}")

    if plot_path:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(17, 8), layout="constrained")
        plot_tree(
            model,
            feature_names=FEATURES,
            class_names=["checked-in", "no-show"],
            filled=True,
            rounded=True,
            node_ids=True,
            fontsize=9,
            ax=ax,
        )
        fig.savefig(plot_path, dpi=200, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Optional output path for the tree image")
    main(parser.parse_args().plot)
