"""Train on DATA_DIR/train.csv, score on DATA_DIR/test.csv, write app/model.joblib and metrics.json."""
import json
import sys
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder
from app.schemas import FEATURES

ROOT = Path(__file__).parent
CATEGORICAL = ['gender', 'customer_type', 'type_of_travel', 'class']


def load(path):
    data = pd.read_csv(path)
    data.columns = data.columns.str.lower().str.replace(r'\W+', '_', regex=True)
    return data[FEATURES], data['satisfaction']


def main(data_dir):
    X, y = load(data_dir / 'train.csv')
    X_test, y_test = load(data_dir / 'test.csv')
    model = make_pipeline(
        make_column_transformer((OrdinalEncoder(), CATEGORICAL), remainder='passthrough'),
        HistGradientBoostingClassifier(random_state=0),
    ).fit(X, y)

    predicted = model.predict(X_test)
    correct = predicted == y_test
    age_band = pd.cut(X_test['age'], [0, 24, 44, 64, 120], labels=['0-24', '25-44', '45-64', '65+'])
    metrics = {
        'scikit_learn': sklearn.__version__,
        'train_rows': len(X),
        'test_rows': len(X_test),
        'majority_class_accuracy': round((y_test == y.mode()[0]).mean(), 4),
        'accuracy': round(accuracy_score(y_test, predicted), 4),
        'f1_satisfied': round(f1_score(y_test, predicted, pos_label='satisfied'), 4),
        'roc_auc': round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 4),
        'accuracy_by_gender': correct.groupby(X_test['gender']).mean().round(4).to_dict(),
        'accuracy_by_age': correct.groupby(age_band, observed=True).mean().round(4).to_dict(),
    }
    joblib.dump(model, ROOT / 'app' / 'model.joblib')
    report = json.dumps(metrics, indent=2)
    (ROOT / 'metrics.json').write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('Usage: python train.py DATA_DIR')
    main(Path(sys.argv[1]))
