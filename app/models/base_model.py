from abc import ABC, abstractmethod

import pandas as pd
from sklearn.metrics import multilabel_confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import MultiLabelBinarizer


class BaseModel(ABC):
    """
    The list of things every model must be able to do, whatever the model is.

    Think of it as a form that each model fills in. The main program only
    uses the actions below, so a new model can be added without changing it.
      - train:    the model learns from examples
      - predict:  the model gives its answers for a new text
      - save:     keep what the model learned
      - evaluate: check how good the answers are (already written here)
    """

    @abstractmethod
    def train(self, train_examples, validation_examples):
        """Lets the model learn from the training examples, and checks it on the validation examples."""

    @abstractmethod
    def predict(self, text):
        """Returns the list of answers the model gives for a text."""

    @abstractmethod
    def save(self):
        """Keeps what the model learned, so it can be used again later."""

    def evaluate(self, test_examples, allowed=None):
        """
        Checks the model on examples it has never seen.

        Each example is a text and the list of its correct answers. The model
        answers each text, and its answers are compared with the correct ones
        using the scikit-learn library. It prints two tables and returns the
        numbers in them:
          precision - of the answers the model gave, how many were correct
          recall    - of the correct answers, how many the model gave
          f1        - one number that combines the two (1 is perfect)
          made up   - the share of answers that are not in `allowed`
                      (only counted if the list `allowed` is given)
          and a confusion matrix: how many answers were right and wrong
        The first three are averages over all examples.
        """
        correct = [list(answers) for _, answers in test_examples]
        given = [list(self.predict(text)) for text, _ in test_examples]

        # The library compares numbers, not words, so every possible answer gets
        # its own column: 1 = this answer is there, 0 = it is not (called one-hot
        # encoding). A text can have several answers, so a row can hold several 1s.
        binarizer = MultiLabelBinarizer()
        binarizer.fit(correct + given)
        wanted = binarizer.transform(correct)
        written = binarizer.transform(given)

        precision, recall, f1, _ = precision_recall_fscore_support(
            wanted, written, average="samples", zero_division=0)
        matrix = multilabel_confusion_matrix(wanted, written).sum(axis=0)

        results = {
            "examples": len(correct),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
        if allowed is not None:
            given_total = sum(len(answers) for answers in given)
            made_up = sum(1 for answers in given
                          for answer in answers if answer not in set(allowed))
            results["made up"] = made_up / given_total if given_total else 0.0

        self.print_results(results, matrix)
        results["confusion_matrix"] = matrix.tolist()
        return results

    def print_results(self, results, matrix):
        """Shows the numbers as two tables."""
        scores = pd.DataFrame([results])
        for column in scores.columns:
            if column != "examples":
                scores[column] = scores[column].round(3)

        # Every answer of every example counts once here: the model either
        # wrote it or not, and it either belonged there or not.
        (true_no, false_yes), (false_no, true_yes) = matrix
        confusion = pd.DataFrame(
            [[true_no, false_yes], [false_no, true_yes]],
            index=["should not be there", "should be there"],
            columns=["model left it out", "model wrote it"],
        )

        print("\nTest results")
        print(scores.to_string(index=False))

        print("\nAnswers one by one")
        print(confusion.to_string())
        print(f"\n  right: {true_yes:,} of the {true_yes + false_no:,} answers that should be there")
        print(f"  wrong: {false_yes:,} answers the model wrote that do not belong")