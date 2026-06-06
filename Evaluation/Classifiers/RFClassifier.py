from typing import Optional

import numpy as np
from sklearn.compose import make_column_transformer, ColumnTransformer
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import OneHotEncoder

from Evaluation.EvaluationInfo import EvaluationInfo
from Utils.Logger import Logger
from Properties import Properties

from sklearn.ensemble import RandomForestClassifier
import pandas as pd

# class RFClassifier:
#
#     def __init__(self, classifier: str):
#         if classifier == 'RandomForest':
#             # self.cls = RandomForestClassifier(n_estimators=2000, random_state=Properties.randomSeed)
#             self.cls = RandomForestClassifier(n_jobs=-1, random_state=42)
#             self.classLabel = ''
#         else:
#             msg = f'Unknown classifier: {classifier}'
#             Logger.Error(msg)
#             raise Exception(msg)
#
#         # self.pipe: Optional[Pipeline] = None
#         self.column_transformer: Optional[ColumnTransformer] = None
#         self.classes: np.array = []
#
#     def buildClassifier(self, trainingSet: pd.DataFrame):
#         self.classLabel = 'class' if 'class' in trainingSet.columns else trainingSet.columns[-1]
#         X = trainingSet.drop(labels=[self.classLabel], axis=1)
#
#         y = trainingSet[self.classLabel]
#
#         discreteColumns = X.select_dtypes(include=['int', 'category']).columns
#         self.column_transformer = make_column_transformer(
#             (OneHotEncoder(handle_unknown='error'), discreteColumns),
#             remainder="passthrough"
#         )
#         transformed_df = self.column_transformer.fit_transform(X)
#         self.cls.fit(transformed_df, y)
#
#     def evaluateClassifier(self, testSet: pd.DataFrame) -> EvaluationInfo:
#         y = testSet[self.classLabel]
#         X = testSet.drop(labels=[self.classLabel], axis=1)
#
#         # Returns ndarray of shape (n_samples, n_classes)
#         transform_df = self.column_transformer.transform(X)
#         scoresDist = self.cls.predict_proba(transform_df)
#
#         return EvaluationInfo(self.cls, scoresDist, y)

