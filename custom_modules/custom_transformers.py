from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures
import numpy as np
import pandas as pd

"""
Custom transformers for preprocessing:
- RatioTransformer: Calculates the ratio of two features, handling binary features and missing values.
- CompositeRiskFeaturesTransformer: Creates a composite feature based on metabolic syndrome criteria.
- BinAgeTransformer: Bins the 'age' feature into age groups.
- BinBmiTransformer: Bins the 'bmi' feature into categories.
- BinAvgGlucoseLevelTransformer: Bins the 'avg_glucose_level' into glucose categories.
- AddMissingColumnsTransformer: Ensures that specified columns are present in the DataFrame, filling missing ones with a default value.
"""
 
def label_encoding(df, columns):
    """
    Function to encode columns with 'Yes'/'No' values to 1/0.
    """
    df[columns] = df[columns].replace({'Yes': 1, 'No': 0}).infer_objects(copy=False)
    return df

def label_encoding_function(df, columns):
    return label_encoding(df, columns)

def label_encoding_wrapper(columns):
    return FunctionTransformer(label_encoding_function, validate=False, kw_args={'columns': columns})



class RatioTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.feature1 = None
        self.feature2 = None
        self.feature_name = None

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature1, self.feature2 = X.columns
        else:
            raise ValueError("Input must be a DataFrame with exactly two columns")
        self.feature_name = f"{self.feature1}/{self.feature2}"
        return self

    def transform(self, X):
        X_copy = X.copy()
        f1, f2 = self.feature1, self.feature2

        for feature in [f1, f2]:
            if X_copy[feature].dtype == 'object' and X_copy[feature].isin(['Yes', 'No']).all():
                X_copy[feature] = X_copy[feature].map({'Yes': 1, 'No': 0})

        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = X_copy[f1] / X_copy[f2]
            ratio.replace([np.inf, -np.inf], np.nan, inplace=True)

        return ratio.to_frame(name=self.feature_name)

    def get_feature_names_out(self, input_features=None):
        return [f"{self.feature1}/{self.feature2}"]


 
class CompositeRiskFeaturesTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_copy = X.copy()
        X_copy['metabolic_syndrome'] = (
            (X_copy['bmi'] >= 30) & 
            (X_copy['hypertension'] == "Yes") & 
            (X_copy['avg_glucose_level'] >= 126)
        ).astype(int)
        X_copy.drop(columns=['bmi', 'hypertension', 'avg_glucose_level'], inplace=True)
        return X_copy

    def get_feature_names_out(self, input_features=None): 
        return ['metabolic_syndrome']


class BinAgeTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_copy = X.copy()
        bins = [0, 40, 60, float('inf')]
        labels = ['up to 40', '40-60', '61+']
        X_copy['age_group'] = pd.cut(X_copy['age'], bins=bins, labels=labels, right=False)
        return X_copy

    def get_feature_names_out(self, input_features=None):
        return ['age_group']

class BinBmiTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_copy = X.copy()
        bins = [0, 18.5, 24.9, 29.9, float('inf')]
        labels = ['Underweight', 'Normal weight', 'Overweight', 'Obese']
        X_copy['bmi_group'] = pd.cut(X_copy['bmi'], bins=bins, labels=labels, right=False)
        return X_copy

    def get_feature_names_out(self, input_features=None):
        return ['bmi_group']

class BinAvgGlucoseLevelTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_copy = X.copy()
        bins = [0, 100, 126, float('inf')]
        labels = ['Normal', 'Prediabetes', 'Diabetes']
        X_copy['glucose_group'] = pd.cut(X_copy['avg_glucose_level'], bins=bins, labels=labels, right=False)
        return X_copy

    def get_feature_names_out(self, input_features=None):
        return ['glucose_group']


class AddMissingColumnsTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, expected_columns=None, default_value=0):
        self.expected_columns = expected_columns if expected_columns is not None else []
        self.default_value = default_value

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_copy = X.copy()
        missing_cols = [col for col in self.expected_columns if col not in X_copy.columns]
        for col in missing_cols:
            X_copy[col] = self.default_value
        return X_copy[self.expected_columns]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.expected_columns)
