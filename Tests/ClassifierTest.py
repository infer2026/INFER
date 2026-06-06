import os.path
from typing import Dict

from sklearn.model_selection import StratifiedKFold

from Evaluation.Classifiers.Classifier import ClassifierFactory
# from Evaluation.Classifiers.DTClassifier import DTClassifier
# from Evaluation.Classifiers.RFClassifier import RFClassifier
# from Evaluation.Classifiers.XGBoostClassifier import XGBoostClassifier
from Evaluation.EvaluationInfo import EvaluationInfo
from Properties import Properties
from Utils.Loader import Loader

import pandas as pd
import xgboost as xgb


def main3(data: pd.DataFrame):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import make_column_transformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import accuracy_score, roc_auc_score

    y = data.pop('21')
    X = data  # .drop('id', axis=1)

    # size = X.shape[0]
    # indicesOfTrainingFolds = random.sample(list(range(size)), int(size * 0.666))
    # indicesOfTestFolds = list(set(list(range(size))) - set(indicesOfTrainingFolds))
    # X_train, X_test, y_train, y_test = X.iloc[indicesOfTrainingFolds, :], X.iloc[indicesOfTestFolds],y.iloc[indicesOfTrainingFolds], y.iloc[indicesOfTestFolds]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.333, random_state=50)
    X_train = X_train.fillna('na')
    X_test = X_test.fillna('na')
    print(f'{X_train.shape}, {X_test.shape}')
    features_to_encode = X_train.columns[X_train.dtypes == int].tolist()

    col_trans = make_column_transformer(
        (OneHotEncoder(), features_to_encode),
        remainder="passthrough"
    )

    rf_classifier = RandomForestClassifier(min_samples_leaf=50, n_estimators=150, bootstrap=True, oob_score=True,
                                           n_jobs=-1, random_state=42)
    pipe = make_pipeline(col_trans, rf_classifier)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    print(f"The accuracy of the model is {round(accuracy_score(y_test, y_pred), 3) * 100} %")
    probs = pipe.predict_proba(X_test)[:, 1]
    print(f'Test ROC AUC  Score: {roc_auc_score(y_test, probs)}')


def test_classifier(train_set: pd.DataFrame, test_set: pd.DataFrame, classifier):
    classifier.buildClassifier(train_set)
    evaluation_info = classifier.evaluateClassifier(test_set)
    acc = evaluation_info.get_accuracy_score()
    auc = evaluation_info.get_roc_auc_score()

    return (acc, auc)


if __name__ == '__main__':
    base_folder = '/home/name/ML_Background/Datasets/'
    file_path = "german_credit.arff"
    # file_path = 'electricity-normalized.arff'
    # file_path = 'eye_movement.arff'
    dataset_path = os.path.join(base_folder, file_path)
    dataset = Loader().readArff(dataset_path, 42, None, None, 0.66)
    df = dataset.df
    X = df.iloc[:, :-1]
    discreteColumns = X.select_dtypes(include=['int', 'category']).columns
    X = X.astype({col_name: 'category' for col_name in discreteColumns})
    y = df.iloc[:, -1]

    n_splits = 5

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    df = X.copy()
    df[y.name] = y

    acc_auc: Dict[str, list] = {'DTClassifier': [], 'RFClassifier': [], 'XGBoostClassifier': []}
    for i, (train_index, test_index) in enumerate(skf.split(X, y)):
        train_set = df.iloc[train_index, :]
        test_set = df.iloc[test_index, :]
        acc_auc['DTClassifier'].append(test_classifier(train_set, test_set, ClassifierFactory.create('DecisionTree')))
        acc_auc['RFClassifier'].append(test_classifier(train_set, test_set, ClassifierFactory.create('RandomForest')))
        acc_auc['XGBoostClassifier'].append(test_classifier(train_set, test_set, ClassifierFactory.create('XGBoost')))

    for classifier in acc_auc:
        print(f'cls: {classifier}')
        acc = list(map(lambda x: x[0], acc_auc[classifier]))
        auc = list(map(lambda x: x[1], acc_auc[classifier]))
        print(f'acc: {acc}')
        print(f'auc: {auc}')
        print(f'avg Accuracy: {sum(acc) / len(acc)}')
        print(f'avg AUC: {sum(auc) / len(auc)}')
