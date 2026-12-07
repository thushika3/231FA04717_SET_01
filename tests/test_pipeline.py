import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier

def test_preprocessing_handles_missing_values():
    frame = pd.DataFrame({'age': [2.0, np.nan, 8.0]})
    result = SimpleImputer(strategy='median').fit_transform(frame)
    assert result.shape == (3, 1)
    assert not np.isnan(result).any()

def test_model_training_and_prediction():
    model = DecisionTreeClassifier(random_state=42)
    model.fit([[1], [2], [8], [9]], ['budget', 'budget', 'premium', 'premium'])
    assert model.predict([[1]])[0] == 'budget'
