import csv
import sys

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) != 2:
        sys.exit("Usage: python shopping.py data")

    # Load data from spreadsheet and split into train and test sets
    evidence, labels = load_data(sys.argv[1])
    X_train, X_test, y_train, y_test = train_test_split(
        evidence, labels, test_size=TEST_SIZE
    )

    # Train model and make predictions
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    sensitivity, specificity = evaluate(y_test, predictions)

    # Print results
    print(f"Correct: {(y_test == predictions).sum()}")
    print(f"Incorrect: {(y_test != predictions).sum()}")
    print(f"True Positive Rate: {100 * sensitivity:.2f}%")
    print(f"True Negative Rate: {100 * specificity:.2f}%")


def visitor(visitor_type):
    if visitor_type == "Returning_Visitor":
        return 1
    return 0


def month(month):
    month_dict = {
        "Jan": 0,
        "Feb": 1,
        "Mar": 2,
        "Apr": 3,
        "May": 4,
        "June": 5,
        "Jul": 6,
        "Aug": 7,
        "Sep": 8,
        "Oct": 9,
        "Nov": 10,
        "Dec": 11,
    }
    return month_dict.get(month)


def load_data(filename):
    with open(filename) as file:
        reader = csv.reader(file)
        next(reader)

        evidence = []
        labels = []
        for row in reader:
            evidence.append([
                int(row[0]),
                float(row[1]),
                int(row[2]),
                float(row[3]),
                int(row[4]),
                float(row[5]),
                float(row[6]),
                float(row[7]),
                float(row[8]),
                float(row[9]),
                int(month(row[10])),
                int(row[11]),
                int(row[12]),
                int(row[13]),
                int(row[14]),
                int(visitor(row[15])),
                int(1 if row[16] == "TRUE" else 0)
            ])

            labels.append(1 if row[17] == "TRUE" else 0)
    return (evidence, labels)


def train_model(evidence, labels):
    model = KNeighborsClassifier(n_neighbors=1)
    model.fit(evidence, labels)
    return model


def evaluate(labels, predictions):
    tr_pos = 0
    to_pos = 0
    tr_neg = 0
    to_neg = 0

    for actual, predicted in zip(labels, predictions):
        if actual == 1 and predicted == 1:
            tr_pos += 1
        if actual == 1:
            to_pos += 1

        if actual == 0 and predicted == 0:
            tr_neg += 1
        if actual == 0:
            to_neg += 1

    sensitivity = tr_pos / to_pos
    specificity = tr_neg / to_neg

    return (sensitivity, specificity)


if __name__ == "__main__":
    main()
