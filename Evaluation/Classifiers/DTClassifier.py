from typing import Union, Optional

from sklearn.compose import ColumnTransformer, make_column_transformer
from sklearn.ensemble import RandomForestClassifier

from Evaluation.Classifiers.Classifier import ClassifierWrapper
from Evaluation.EvaluationInfo import EvaluationInfo
from Utils.Logger import Logger
from Properties import Properties

from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder
import pandas as pd
from pandas.api.types import CategoricalDtype


# class DTClassifier:
#
#     def __init__(self, classifier: str):
#         if classifier == 'RandomForest':
#             self.cls = ClassifierWrapper(DecisionTreeClassifier(random_state=Properties.randomSeed))
#
#         else:
#             msg = f'Unknown classifier: {classifier}'
#             Logger.Error(msg)
#             raise Exception(msg)
#
#     def buildClassifier(self, trainingSet: pd.DataFrame):
#         self.cls.buildClassifier(trainingSet)
#
#     def evaluateClassifier(self, testSet: pd.DataFrame) -> EvaluationInfo:
#         return self.cls.evaluateClassifier(testSet)

    # Returns 2 lists, first is the the true/actual values and the second one is the predictions

    # Save categorical columns for one-hot encoding in test
    # def _saveValuesOfCategoricalColumns(self, df: pd.DataFrame) -> pd.DataFrame:
    #     discreteColumns = df.select_dtypes(include='int').columns
    #     self.categoricalColumnsMap = {col: df[col].unique() for col in discreteColumns}
    #     convertIntToCategoryMap = {colName: 'category' for colName in discreteColumns}
    #     df = df.astype(convertIntToCategoryMap)
    #     return df

    # Set df's categorical columns to Categorical type to remember missing categories in test
    # def _getDataframeWithCategoricalColumns(self, df: pd.DataFrame):
    #     for columnsName, categories in self.categoricalColumnsMap.items():
    #         df[columnsName] = df[columnsName].astype(CategoricalDtype(categories))
    #     return df
