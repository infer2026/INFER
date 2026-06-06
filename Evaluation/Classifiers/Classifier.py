from abc import ABC, abstractmethod
from typing import Union, Optional, Literal, Dict, List

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import xgboost as xgb

from Data import Dataset
from Evaluation.EvaluationInfo import EvaluationInfo
from Properties import Properties


def calculate_score(dataset: Dataset) -> float:
    
    classifier = ClassifierFactory.create()
    classifier.buildClassifier(dataset.df.iloc[dataset.getIndicesOfTrainingInstances(), :])

    test_set = dataset.df.iloc[dataset.getIndicesOfTestInstances(), :]
    evaluation_info = classifier.evaluateClassifier(test_set)

    return evaluation_info.get_roc_auc_score()


class IClassifier(ABC):
    @abstractmethod
    def buildClassifier(self, trainingSet: pd.DataFrame):
        pass

    @abstractmethod
    def evaluateClassifier(self, testSet: pd.DataFrame) -> EvaluationInfo:
        pass

    @abstractmethod
    def get_name(self) -> str:
        pass

class ClassifierFactory:
    @staticmethod
    def create(cls_name: Literal['RandomForest', 'DecisionTree', 'XGBoost'] = None, n_jobs: Optional[int] = None) -> IClassifier:
        # Resolution order: explicit arg -> global Properties.classifierNJobs -> -1 (all cores).
        if n_jobs is None:
            n_jobs = Properties.classifierNJobs
        jobs = n_jobs if n_jobs is not None else -1
        if cls_name is None:
            cls_name = Properties.classifier
        if cls_name == 'RandomForest':
            return ClassifierWrapper(RandomForestClassifier(n_jobs=jobs, random_state=42))
        elif cls_name == 'DecisionTree':
            return ClassifierWrapper(DecisionTreeClassifier(random_state=42))
        elif cls_name == 'XGBoost':
            return XGBoostClassifier(n_jobs=jobs)
        else:
            msg = f'Unknown classifier: {cls_name}'
            raise Exception(msg)

class ClassifierWrapper(IClassifier):
    def __init__(self, classifier: Union[DecisionTreeClassifier, RandomForestClassifier]):
        self.cls = classifier
        self.name = type(classifier).__name__
        self.column_transformer: Optional[ColumnTransformer] = None
        # self.classes: np.array = []

    def get_name(self) -> str:
        return self.name

    def buildClassifier(self, trainingSet: pd.DataFrame):
        self.classLabel = 'class' if 'class' in trainingSet.columns else trainingSet.columns[-1]
        X = trainingSet.drop(labels=[self.classLabel], axis=1)

        y = trainingSet[self.classLabel]

        # Include object/string/bool: raw CSV categoricals (e.g. Adult "Private") are often
        # object dtype; remainder="passthrough" would leave them as strings and break sparse hstack.
        discreteColumns = X.select_dtypes(
            include=["object", "string", "category", "bool", "int"]
        ).columns
        self.column_transformer = make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), discreteColumns),
            remainder="passthrough"
        )
        transformed_df = self.column_transformer.fit_transform(X)
        self.cls.fit(transformed_df, y)

    def evaluateClassifier(self, testSet: pd.DataFrame) -> EvaluationInfo:
        y = testSet[self.classLabel]
        X = testSet.drop(labels=[self.classLabel], axis=1)

        # Returns ndarray of shape (n_samples, n_classes)
        transform_df = self.column_transformer.transform(X)
        scoresDist = self.cls.predict_proba(transform_df)

        return EvaluationInfo(self.cls, scoresDist, y)

class XGBoostClassifier(IClassifier):

    def __init__(self, n_jobs: Optional[int] = None):
        n_jobs = n_jobs if n_jobs is not None else -1
        # self.cls = RandomForestClassifier(n_estimators=2000, random_state=Properties.randomSeed)
        self.cls = xgb.XGBClassifier(tree_method='hist', enable_categorical=True, n_jobs=n_jobs, max_cat_to_onehot=1, random_state=42)
        self.classLabel = ''
        self.name = 'XGBoost'
        self._xgb_cat_cols: List[str] = []
        self._xgb_cat_categories: Dict[str, pd.Index] = {}

    def get_name(self) -> str:
        return self.name

    def _xgb_prepare_X(self, X: pd.DataFrame, *, fit: bool) -> pd.DataFrame:
        """XGBoost with enable_categorical=True expects pandas ``category``, not ``object``."""
        out = X.copy()
        if fit:
            self._xgb_cat_cols = []
            self._xgb_cat_categories = {}
        for col in out.columns:
            if pd.api.types.is_object_dtype(out[col]) or pd.api.types.is_string_dtype(out[col]):
                if fit:
                    self._xgb_cat_cols.append(col)
                    c = out[col].astype("category")
                    self._xgb_cat_categories[col] = c.cat.categories
                    out[col] = c
                else:
                    out[col] = pd.Categorical(
                        out[col], categories=self._xgb_cat_categories[col]
                    )
        return out

    def buildClassifier(self, trainingSet: pd.DataFrame):
        self.classLabel = 'class' if 'class' in trainingSet.columns else trainingSet.columns[-1]
        X = trainingSet.drop(labels=[self.classLabel], axis=1)
        y = trainingSet[self.classLabel]
        le = LabelEncoder()
        y = le.fit_transform(y)

        # X = self._xgb_prepare_X(X, fit=True)
        self.cls.fit(X, y)

    def evaluateClassifier(self, testSet: pd.DataFrame) -> EvaluationInfo:
        y = testSet[self.classLabel]
        X = testSet.drop(labels=[self.classLabel], axis=1)
        # X = self._xgb_prepare_X(X, fit=False)

        # Returns ndarray of shape (n_samples, n_classes)
        scoresDist = self.cls.predict_proba(X)

        return EvaluationInfo(self.cls, scoresDist, y)
