from typing import List

import numpy as np
import pandas as pd

from Data.Dataset import Dataset
from Evaluation.OperationAssignmentAncestorsSingleton import OperationAssignmentAncestorsSingleton
from Operators.Operator import outputType, operatorType, Operator


class GroupByThen(Operator):

    def __init__(self):
        super().__init__()
        self.valuePerKey = {}
        self.missingValuesVal = 0
        self.aggValuePerKeyDf: pd.DataFrame = None

    def processTrainingSet(self, dataset: Dataset, sourceColumns: List[pd.Series], targetColumns: List[pd.Series]):
        df = pd.concat(sourceColumns, axis=1)
        for indice in dataset.getIndicesOfTrainingInstances():
            targetValue = targetColumns[0].iloc[indice]
            if np.isinf(targetValue) or np.isnan(targetValue):
                continue
            key = tuple(df.iloc[indice,:].values)
            self.valuePerKey.setdefault(key, []).append(targetValue)

    def groupedByTrainingSet(self, dataset: Dataset, sourceColumns: List[pd.Series], targetColumns: List[pd.Series]):
        df = pd.concat(sourceColumns + [targetColumns[0]], axis=1)
        col_names = df.columns.tolist()
        df = df.iloc[dataset.getIndicesOfTrainingInstances(), :]
        df = df[~(df[col_names[-1]].isna() | np.isinf(df[col_names[-1]]))]
        return df.groupby(col_names[:-1])

    def generate(self, dataset: Dataset, sourceColumns: List[pd.Series], targetColumns: List[pd.Series]) -> pd.Series:
        df = pd.concat(sourceColumns, axis=1)
        df = pd.merge(left=df, right=self.aggValuePerKeyDf, how='left', left_on=df.columns.tolist(),
                      right_on=df.columns.tolist()) \
            .fillna(self.missingValuesVal)

        # now we generate the name of the new attribute
        attString = self.generateName(sourceColumns, targetColumns)
        finalString = self.getName() + attString + ")"

        oaas = OperationAssignmentAncestorsSingleton()
        oaas.addAssignment(finalString, sourceColumns, targetColumns)
        return df[targetColumns[0].name].rename(finalString)

    def isApplicable(self, dataset: Dataset, sourceColumns: List[pd.Series], targetColumns: List[pd.Series]) -> bool:
        if (targetColumns is None) or len(targetColumns) != 1:
            return False
        for column in sourceColumns:
            if Operator.getSeriesType(column) != outputType.Discrete:
                return False
        return True

    def getType(self) -> operatorType:
        return operatorType.GroupByThen

    def getOutputType(self) -> outputType:
        return outputType.Numeric

    def generateName(self, sourceColumns: List[pd.Series], targetColumns: List[pd.Series]):
        sourceAtts = "({0})".format(';'.join([col.name for col in sourceColumns]))

        targetAtts = "{0}".format(';'.join([col.name for col in targetColumns]))

        finalString = f"{sourceAtts}_{targetAtts}"
        return finalString

