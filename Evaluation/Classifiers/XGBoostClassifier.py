import pandas as pd
import xgboost as xgb

from Evaluation.Classifiers.Classifier import IClassifier
from Evaluation.EvaluationInfo import EvaluationInfo


# class XGBoostClassifier(BaseClassifier):
#
#     def __init__(self):
#         # self.cls = RandomForestClassifier(n_estimators=2000, random_state=Properties.randomSeed)
#         self.cls = xgb.XGBClassifier(tree_method='hist', enable_categorical=True, n_jobs=-1,max_cat_to_onehot=1, random_state=42)
#         self.classLabel = ''
#
#         # self.pipe: Optional[Pipeline] = None
#
#     def buildClassifier(self, trainingSet: pd.DataFrame):
#         self.classLabel = 'class' if 'class' in trainingSet.columns else trainingSet.columns[-1]
#         X = trainingSet.drop(labels=[self.classLabel], axis=1)
#         y = trainingSet[self.classLabel]
#
#         self.cls.fit(X, y)
#
#     def evaluateClassifier(self, testSet: pd.DataFrame) -> EvaluationInfo:
#         y = testSet[self.classLabel]
#         X = testSet.drop(labels=[self.classLabel], axis=1)
#
#         # Returns ndarray of shape (n_samples, n_classes)
#         scoresDist = self.cls.predict_proba(X)
#
#         return EvaluationInfo(self.cls, scoresDist, y)
