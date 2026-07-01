import csv
import math


# ----------------------------- Data handling -----------------------------

def read_data(file_name):
    # Read a tab-separated file and convert every row to a dictionary.
    with open(file_name, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, delimiter="\t")
        rows = [row for row in reader if any(cell.strip() for cell in row)]

    if not rows:
        raise ValueError(file_name + " is empty")

    header = [column.strip() for column in rows[0]]

    if len(header) < 2:
        raise ValueError(file_name + " must contain a feature and a class column")

    if len(set(header)) != len(header):
        raise ValueError(file_name + " contains duplicate column names")

    examples = []

    for line_number, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            raise ValueError(
                file_name
                + ", line "
                + str(line_number)
                + ": incorrect number of values"
            )

        cleaned_row = [value.strip() for value in row]
        example = {}

        for column_name, value in zip(header, cleaned_row):
            example[column_name] = value

        examples.append(example)

    if not examples:
        raise ValueError(file_name + " contains no examples")

    features = header[:-1]
    class_name = header[-1]

    return features, class_name, examples


def validate_datasets(train_features, train_class, test_features, test_class):
    # Verify that the training and test files use the same columns.
    if train_features != test_features or train_class != test_class:
        raise ValueError("train.txt and test.txt must contain the same columns")


def count_classes(examples, class_name):
    # Count how many examples belong to each class value.
    counts = {}

    for example in examples:
        class_value = example[class_name]

        if class_value not in counts:
            counts[class_value] = 0

        counts[class_value] += 1

    return counts


def calculate_accuracy(predictions, examples, class_name):
    # Return the fraction of predictions that match the actual classes.
    if len(predictions) != len(examples):
        raise ValueError("The number of predictions does not match the test set")

    correct_predictions = 0

    for prediction, example in zip(predictions, examples):
        if prediction == example[class_name]:
            correct_predictions += 1

    return correct_predictions / len(examples)


# --------------------------- ID3 decision tree ---------------------------

def calculate_entropy(examples, class_name):
    # Calculate the entropy of the class values in a group of examples.
    if len(examples) == 0:
        return 0

    counts = count_classes(examples, class_name)
    total = len(examples)
    entropy = 0

    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log2(probability)

    return entropy


def split_by_attribute(examples, attribute):
    # Group examples according to their value for the given attribute.
    groups = {}

    for example in examples:
        attribute_value = example[attribute]

        if attribute_value not in groups:
            groups[attribute_value] = []

        groups[attribute_value].append(example)

    return groups


def calculate_information_gain(examples, attribute, class_name):
    # Calculate the information gain produced by an attribute split.
    entropy_before_split = calculate_entropy(examples, class_name)
    groups = split_by_attribute(examples, attribute)
    weighted_entropy = 0

    for group in groups.values():
        group_weight = len(group) / len(examples)
        weighted_entropy += group_weight * calculate_entropy(group, class_name)

    return entropy_before_split - weighted_entropy


def get_majority_class(examples, class_name):
    # Return the most common class and use first appearance to break a tie.
    counts = count_classes(examples, class_name)
    majority = None
    largest_count = -1

    for class_value, count in counts.items():
        if count > largest_count:
            majority = class_value
            largest_count = count

    return majority


def all_same_class(examples, class_name):
    # Return True when every example has the same class value.
    first_class = examples[0][class_name]

    for example in examples:
        if example[class_name] != first_class:
            return False

    return True


def choose_best_attribute(examples, features, class_name):
    # Select the feature with the highest information gain.
    best_attribute = features[0]
    best_gain = calculate_information_gain(
        examples,
        best_attribute,
        class_name
    )

    for feature in features[1:]:
        gain = calculate_information_gain(examples, feature, class_name)

        if gain > best_gain:
            best_attribute = feature
            best_gain = gain

    return best_attribute


def build_tree(examples, features, class_name):
    # Build and return an ID3 decision tree recursively.
    if all_same_class(examples, class_name):
        return {"class": examples[0][class_name]}

    if len(features) == 0:
        return {"class": get_majority_class(examples, class_name)}

    best_attribute = choose_best_attribute(examples, features, class_name)

    tree = {
        "attribute": best_attribute,
        "majority": get_majority_class(examples, class_name),
        "children": {}
    }

    groups = split_by_attribute(examples, best_attribute)
    remaining_features = []

    for feature in features:
        if feature != best_attribute:
            remaining_features.append(feature)

    for attribute_value, group in groups.items():
        tree["children"][attribute_value] = build_tree(
            group,
            remaining_features,
            class_name
        )

    return tree


def predict_with_tree(tree, example):
    # Predict one example by following the matching branches of the tree.
    current_node = tree

    while "class" not in current_node:
        attribute = current_node["attribute"]
        attribute_value = example[attribute]
        children = current_node["children"]

        # Use the local majority when a combination was not seen in training.
        if attribute_value not in children:
            return current_node["majority"]

        current_node = children[attribute_value]

    return current_node["class"]


def tree_to_lines(tree, depth=0):
    # Convert a decision tree to the required output_tree.txt format.
    if "class" in tree:
        return [tree["class"]]

    lines = []
    attribute = tree["attribute"]

    for attribute_value, child in tree["children"].items():
        if depth == 0:
            prefix = ""
        else:
            prefix = "\t" * depth + "|"

        line = prefix + attribute + "=" + attribute_value

        if "class" in child:
            lines.append(line + ":" + child["class"])
        else:
            lines.append(line)
            lines.extend(tree_to_lines(child, depth + 1))

    return lines


def write_tree_file(tree, file_name):
    # Write the formatted decision tree to a text file.
    lines = tree_to_lines(tree)

    with open(file_name, "w", encoding="utf-8", newline="") as file:
        for line in lines:
            file.write(line + "\n")


# ------------------------- Categorical Naive Bayes -----------------------

def calculate_class_probabilities(examples, class_name):
    # Calculate the prior probability of each class.
    counts = count_classes(examples, class_name)
    probabilities = {}
    total = len(examples)

    for class_value, count in counts.items():
        probabilities[class_value] = count / total

    return probabilities


def calculate_conditional_probability(
    examples,
    attribute,
    attribute_value,
    class_name,
    class_value
):
    # Calculate P(attribute=value | class=value).
    class_count = 0
    matching_count = 0

    for example in examples:
        if example[class_name] == class_value:
            class_count += 1

            if example[attribute] == attribute_value:
                matching_count += 1

    return matching_count / class_count


def calculate_naive_bayes_score(
    train_examples,
    example,
    features,
    class_name,
    class_value,
    class_probabilities
):
    # Calculate the Naive Bayes score for one possible class.
    score = class_probabilities[class_value]

    for feature in features:
        conditional_probability = calculate_conditional_probability(
            train_examples,
            feature,
            example[feature],
            class_name,
            class_value
        )

        score *= conditional_probability

    return score


def predict_with_naive_bayes(
    train_examples,
    example,
    features,
    class_name,
    class_probabilities
):
    # Predict one example using the highest Naive Bayes score.
    best_class = None
    best_score = -1

    for class_value in class_probabilities:
        score = calculate_naive_bayes_score(
            train_examples,
            example,
            features,
            class_name,
            class_value,
            class_probabilities
        )

        if score > best_score:
            best_class = class_value
            best_score = score

    return best_class


# ------------------------------- Output ---------------------------------

def format_accuracy(accuracy):
    # Keep up to five decimal places and remove unnecessary trailing zeros.
    return f"{accuracy:.5f}".rstrip("0").rstrip(".")


def write_predictions_file(
    tree_predictions,
    naive_bayes_predictions,
    tree_accuracy,
    naive_bayes_accuracy,
    file_name
):
    # Write both predictions and both accuracy values in tab-separated format.
    with open(file_name, "w", encoding="utf-8", newline="") as file:
        for tree_prediction, naive_bayes_prediction in zip(
            tree_predictions,
            naive_bayes_predictions
        ):
            file.write(tree_prediction + "\t" + naive_bayes_prediction + "\n")

        file.write(
            format_accuracy(tree_accuracy)
            + "\t"
            + format_accuracy(naive_bayes_accuracy)
            + "\n"
        )


def main():
    # Read and validate the two input files.
    features, class_name, train_examples = read_data("train.txt")
    test_features, test_class_name, test_examples = read_data("test.txt")

    validate_datasets(
        features,
        class_name,
        test_features,
        test_class_name
    )

    # Train ID3, write its tree, and predict the test examples.
    decision_tree = build_tree(train_examples, features, class_name)
    write_tree_file(decision_tree, "output_tree.txt")

    tree_predictions = []

    for example in test_examples:
        tree_predictions.append(predict_with_tree(decision_tree, example))

    # Train Naive Bayes and predict the test examples.
    class_probabilities = calculate_class_probabilities(
        train_examples,
        class_name
    )

    naive_bayes_predictions = []

    for example in test_examples:
        naive_bayes_predictions.append(
            predict_with_naive_bayes(
                train_examples,
                example,
                features,
                class_name,
                class_probabilities
            )
        )

    # Calculate both accuracies and write the required output file.
    tree_accuracy = calculate_accuracy(
        tree_predictions,
        test_examples,
        class_name
    )

    naive_bayes_accuracy = calculate_accuracy(
        naive_bayes_predictions,
        test_examples,
        class_name
    )

    write_predictions_file(
        tree_predictions,
        naive_bayes_predictions,
        tree_accuracy,
        naive_bayes_accuracy,
        "output.txt"
    )

    print("output_tree.txt and output.txt were created successfully.")


if __name__ == "__main__":
    main()
