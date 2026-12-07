from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / 'dataset' / 'set1_used_car_price.csv')
df = df.drop_duplicates().dropna(subset=['price_band'])
X, y = df.drop(columns=['price_band']), df['price_band'].astype(str)
num = X.select_dtypes(include='number').columns.tolist()
cat = X.select_dtypes(exclude='number').columns.tolist()
prep = ColumnTransformer([
    ('num', SimpleImputer(strategy='median'), num),
    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                      ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat)
])
strat = y if y.value_counts().min() >= 2 else None
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=strat
)
model = Pipeline([('preprocessor', prep),
                  ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))])
model.fit(Xtr, ytr)
score = f1_score(yte, model.predict(Xte), average='macro', zero_division=0)
print('Macro F1:', score)
if score < 0.30:
    raise SystemExit('Macro-F1 below configured threshold 0.30')
out = ROOT / 'models' / 'best_model.joblib'
out.parent.mkdir(exist_ok=True)
joblib.dump(model, out)
