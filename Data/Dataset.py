from typing import List

import pandas as pd
from Data.Fold import Fold

class Dataset:

    def __init__(self, df: pd.DataFrame, folds: List[Fold], targetClass: str, name: str, seed: int, maxNumOfValsPerDiscreteAttribtue: int):
        self.randomSeed = seed
        self.df = df
        self.folds = folds
        self.targetClass = targetClass
        self.name = name
        self.indicesOfTrainingFolds = []
        self.indicesOfTestFolds = []
        self.classes = df[targetClass].unique()
        self.numOfTrainingInstancesPerClass = dict.fromkeys(self.classes, 0)
        self.numOfTestInstancesPerClass = dict.fromkeys(self.classes, 0)
        self.maxNumOfDiscreteValuesForInstancesObject = maxNumOfValsPerDiscreteAttribtue
        self.additional_features: list[str] = []

        for fold in folds:
            if not fold.isTestFold:
                self.indicesOfTrainingFolds.extend(fold.getIndices())
                for cls in self.classes:
                    self.numOfTrainingInstancesPerClass[cls] += fold.getNumOfInstancesPerClass(cls)
            else:
                self.indicesOfTestFolds.extend(fold.getIndices())
                for cls in self.classes:
                    self.numOfTestInstancesPerClass[cls] += fold.getNumOfInstancesPerClass(cls)


    def getNumOfInstancesPerColumn(self):
        return self.df.shape[0]

    def getNumOfClasses(self):
        return self.df[self.targetClass].unique().shape[0]

    # Return number of features not including target column
    def getNumOfFeatures(self):
        return self.df.shape[1] - 1

    def getAllColumns(self, includeTargetColumn: bool) -> pd.DataFrame:
        if includeTargetColumn:
            columns = self.df.columns
        else:
            columns = self.df.columns.drop(self.targetClass)
        return self.df[columns]

    def getAllColumnsName(self, includeTargetColumn: bool) -> list[str]:
        if includeTargetColumn:
            columns = self.df.columns
        else:
            columns = self.df.columns.drop(self.targetClass)
        return list(columns)

    # Returns all the columns of a specified type
    def getAllColumnsOfType(self, columnTypePredicate, includeTargetColumn: bool) -> List[pd.Series]:
        columnsToReturn = []
        for _, ci in self.df.items():
            if columnTypePredicate(ci):
                if ci.name == self.getTargetClassColumn().name:
                    if includeTargetColumn:
                        columnsToReturn.append(ci)
                else:
                    columnsToReturn.append(ci)
        return columnsToReturn

    def getAllDiscreteColumns(self, includeTargetColumn: bool) -> List[pd.Series]:
        return self.getAllColumnsOfType(pd.api.types.is_integer_dtype, includeTargetColumn)
    
    def getAllDiscreteColumnsName(self, includeTargetColumn: bool) -> list[str]:
        return [col.name for col in self.getAllDiscreteColumns(includeTargetColumn)]
    
    def getAllNumericColumns(self, includeTargetColumn: bool) -> List[pd.Series]:
        return self.getAllColumnsOfType(pd.api.types.is_float_dtype, includeTargetColumn)
    
    def getAllNumericColumnsName(self, includeTargetColumn: bool) -> list[str]:
        return [col.name for col in self.getAllNumericColumns(includeTargetColumn)]

    # return list of types('columnName', dtype)
    def getColumnsDtypes(self, includeTargetColumn: bool):
        if includeTargetColumn:
            columns = self.df.dtypes
        else:
            columns = self.df.dtypes.drop(self.targetClass)
        return columns.items()

    def getNumOfTrainingDatasetRows(self):
        return len(self.indicesOfTrainingFolds)

    def getNumOfRowsPerClassInTrainingSet(self) -> dict:
        return self.numOfTrainingInstancesPerClass

    def getNumOfRowsPerClassInTestSet(self) -> dict:
        return self.numOfTestInstancesPerClass

    def getMinorityClassIndex(self) -> str:
        return min(self.numOfTrainingInstancesPerClass.keys(),
                   key=(lambda key: self.numOfTrainingInstancesPerClass[key]))

    def getFolds(self):
        return self.folds

    def getTargetClassColumn(self):
        return self.df[self.targetClass]

    # Partitions the training folds into a set of LOO folds. One of the training folds is designated as "test",
    # while the remaining folds are used for training. All possible combinations are returned.
    # return list of Dataset
    def GenerateTrainingSetSubFolds(self):
        trainingFolds = []
        for fold in self.folds:
            if not fold.isTestFold:
                trainingFolds.append(fold)

        trainingDatasets = []
        for i in range(len(trainingFolds)):
            newFoldsList = []
            for j in range(len(trainingFolds)):
                currentFold = trainingFolds[j]
                # if i==j, then this is the test fold
                newFold = Fold(self.classes,(i==j))
                newFold.setIndices(currentFold.getIndices())
                # newFold.setNumOfInstancesInFold(currentFold.getNumOfInstancesInFold())
                newFold.setInstancesClassDistribution(currentFold.getInstancesClassDistribution())
                newFold.setIndicesPerClass(currentFold.getIndicesPerClass())
                # newFold.setDistinctValMappings(currentFold.getDistinctValMappings())
                newFoldsList.append(newFold)

            # now that we have the folds, we can generate the Dataset object
            subDataset = Dataset(self.df, newFoldsList, self.targetClass, self.name,self.randomSeed, self.maxNumOfDiscreteValuesForInstancesObject)
            trainingDatasets.append(subDataset)
        return trainingDatasets

    def getIndicesOfTrainingInstances(self):
        return self.indicesOfTrainingFolds

    def getIndicesOfTestInstances(self):
        return self.indicesOfTestFolds

    def getNumberOfRows(self):
        pass

    def getIndices(self):
        pass

    def getDistinctValueCompliantColumns(self):
        pass

    # Creates a replica of the given Dataset object, but without any columns except for the target column and the
    # distinct value columns (if they exist)
    def emptyReplica(self):
        emptyDataset = self.df.copy(deep=True)
        emptyDataset = emptyDataset.loc[:, [self.targetClass]]
        return Dataset(emptyDataset, [], self.targetClass, self.name,
                       self.randomSeed, self.maxNumOfDiscreteValuesForInstancesObject)

    # add column to the dataset
    def addColumn(self, column: pd.Series):
        if column.name in self.df.columns:
            column.rename(column.name + '*', inplace=True)
            self.addColumn(column)
            return
        self.df.insert(self.df.shape[1] - 1, column.name, column)
        self.additional_features.append(str(column.name))

    # Used to obtain either the training or test set of the dataset
    def generateSet(self, getTrainingSet: bool) -> pd.DataFrame:
        # ArrayList<Attribute> attributes = new ArrayList<>();

        # get all the attributes that need to be included in the set
        # Todo: takes only discrete and numeric columns
        # getAttributesListForClassifier(attributes)
        dfCopy = self.df.copy(deep=True)
        dfCopy.rename({})
        if getTrainingSet:
            finalSet = dfCopy.iloc[self.indicesOfTrainingFolds,:]
            finalSet.name = f'{self.name}_trainSet'
        else:
            finalSet = dfCopy.iloc[self.indicesOfTestFolds, :]
            finalSet.name = f'{self.name}_testSet'

        return finalSet

    def replicateDatasetByColumnIndices(self, indices: list):
        if self.targetClass not in indices:
            indices.append(self.targetClass)
        newDataset = Dataset(self.df[indices].copy(), self.folds, self.targetClass, self.name,
                             self.randomSeed, self.maxNumOfDiscreteValuesForInstancesObject)
        # newDataset.randomSeed = self.randomSeed
        # newDataset.df = self.df
        # newDataset.folds = self.folds
        # newDataset.targetClass = self.targetClass
        # newDataset.name = self.name
        newDataset.indicesOfTrainingFolds = self.indicesOfTrainingFolds
        newDataset.indicesOfTestFolds = self.indicesOfTestFolds
        # newDataset.classes = self.classes
        newDataset.numOfTrainingInstancesPerClass = self.numOfTrainingInstancesPerClass
        newDataset.numOfTestInstancesPerClass = self.numOfTestInstancesPerClass
        newDataset.maxNumOfDiscreteValuesForInstancesObject = self.numOfTestInstancesPerClass
        newDataset.additional_features = self.additional_features.copy()

        # for fold in folds:
        #     if not fold.isTestFold:
        #         self.indicesOfTrainingFolds.extend(fold.getIndices())
        #         for cls in self.classes:
        #             self.numOfTrainingInstancesPerClass[cls] += fold.getNumOfInstancesPerClass(cls)
        #     else:
        #         self.indicesOfTestFolds.extend(fold.getIndices())
        #         for cls in self.classes:
        #             self.numOfTestInstancesPerClass[cls] += fold.getNumOfInstancesPerClass(cls)
        return newDataset

    def replicateDataset(self):
        return self.replicateDatasetByColumnIndices(self.df.columns)

    def getAdditionalFeatures(self) -> list[str]:
        return self.additional_features

    def __repr__(self):
        return f'Name={self.name}, Rows={self.df.shape[0]}, Cols={self.df.shape[1]}'
