import argparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from dataset import load_emails
from features import HybridEmailFeatureExtractor


def build_model() -> Pipeline:
    return Pipeline([
        ("features", HybridEmailFeatureExtractor(max_features=800)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])


def evaluate_and_train(csv_path: str | None = None) -> Pipeline:
    texts, labels = load_emails(csv_path=csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )

    model = build_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=["Phishing", "Safe"])

    print("\n" + "=" * 56)
    print("       PHISHING EMAIL DETECTION MODEL RESULTS")
    print("=" * 56)
    print(f"Training Samples : {len(X_train)}")
    print(f"Testing Samples  : {len(X_test)}")
    print(f"Accuracy         : {acc * 100:.2f}%")

    print("\nConfusion Matrix (Rows = Actual, Cols = Predicted)")
    print("Labels: ['Phishing', 'Safe']")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, labels=["Phishing", "Safe"], zero_division=0))
    print("=" * 56 + "\n")

    return model


def interactive_classifier(model: Pipeline) -> None:
    print("Enter an email subject/body to classify (or type 'quit' to exit):")
    while True:
        sample = input("\nEmail text> ").strip()
        if not sample or sample.lower() in ("quit", "exit", "q"):
            break

        prediction = model.predict([sample])[0]
        probs = model.predict_proba([sample])[0]
        classes = list(model.classes_)
        prob_map = {cls: float(p) for cls, p in zip(classes, probs)}

        print(f"Prediction       : {prediction}")
        print(
            f"Confidence       : Phishing={prob_map.get('Phishing', 0.0)*100:.1f}% | "
            f"Safe={prob_map.get('Safe', 0.0)*100:.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phishing Email Detection Model using Scikit-learn")
    parser.add_argument("--csv", help="Optional path to CSV file with 'text' and 'label' columns")
    parser.add_argument("--no-interactive", action="store_true", help="Skip interactive prompt after evaluation")
    args = parser.parse_args()

    model = evaluate_and_train(csv_path=args.csv)
    if not args.no_interactive:
        interactive_classifier(model)


if __name__ == "__main__":
    main()