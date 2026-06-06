from random import Random
from typing import Optional

import arff as arff_lib
from pandas.api.types import CategoricalDtype
from scipy.io import arff
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder

from Operators.Operator import Operator, outputType
# from Utils.ArffManager import ArffManager
from Utils.Logger import Logger
from Data.Dataset import Dataset
from Properties import Properties
from Data.Fold import Fold


class Loader:

    def readArffAsDataframe(self, filePath: str) -> pd.DataFrame:
        # data = arff.loadarff(filePath)
        # df = pd.DataFrame(data[0])
        # df = ArffManager.LoadArff(filePath)
        raise Exception("Not supported anymore")
        # return df

    def _get_dataframe_by_attrs(self, ds_name, data, attributes):
        df = pd.DataFrame(data, columns=[attr_name for attr_name, _ in attributes])
        for attr_name, attr_type in attributes:
            if type(attr_type) is str:
                if attr_type.upper() in ['INTEGER']:
                    df[attr_name] = df[attr_name].astype(int)
                elif attr_type.upper() in ['NUMERIC', 'REAL']:
                    df[attr_name] = df[attr_name].astype(float)
                elif attr_type.upper() in ['STRING']:
                    num_distinct_values = df[attr_name].nunique()
                    if num_distinct_values >= df.shape[0] * 0.1:
                        df.drop(columns=[attr_name], inplace=True)
                        Logger.Warn(f"Dataset {ds_name} with column {attr_name} has too much categories, which is not supported - removing")
                    else:
                        if df[attr_name].isnull().any():
                            df.drop(columns=[attr_name], inplace=True)
                            Logger.Warn(f"Dataset {ds_name} with column {attr_name} contains NaN values - removing")
                            continue
                        df[attr_name] = df[attr_name].astype(CategoricalDtype(df[attr_name].unique().astype(str).tolist()))
                else:
                    raise Exception(f'Unknown attribute type while loading arff: "{attr_type}"')
            elif type(attr_type) is list:
                df[attr_name] = df[attr_name].astype(CategoricalDtype(attr_type))
            else:
                raise Exception(f'Unknown attribute type while loading arff: "{attr_type}"')
        return df

    def _process_string_columns(self, ds_name: str, df: pd.DataFrame) -> pd.DataFrame:
        for attr_name in df.select_dtypes(include=['object', 'string']).columns.tolist():
            num_distinct_values = df[attr_name].nunique()
            if num_distinct_values >= df.shape[0] * 0.1:
                df.drop(columns=[attr_name], inplace=True)
                Logger.Warn(f"Dataset {ds_name} with column {attr_name} has too much categories, which is not supported - removing")
            else:
                if df[attr_name].isnull().any():
                    df.drop(columns=[attr_name], inplace=True)
                    Logger.Warn(f"Dataset {ds_name} with column {attr_name} contains NaN values - removing")
                else:
                    df[attr_name] = df[attr_name].astype(CategoricalDtype(df[attr_name].unique().astype(str).tolist()))
        return df

    def _infer_target_class(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        targetClassName = df.keys()[-1]
        if df[targetClassName].nunique() == 2:
            return df
        
        categorical_cols = df.select_dtypes(include=['category']).columns.tolist()
        # if len(categorical_cols) == 1:
        #     targetClassName = categorical_cols[0]
        #     df = df.reindex(columns=(df.columns.drop(targetClassName).tolist() + [targetClassName])) # move target column to the end
        #     return df
        
        binary_cols = [col for col in categorical_cols if df[col].nunique() == 2]
        if len(binary_cols) == 1:
            targetClassName = binary_cols[0]
            df = df.reindex(columns=(df.columns.drop(targetClassName).tolist() + [targetClassName])) # move target column to the end
            return df
        
        return None

    def read_arff2(self, filePath: str) -> Optional[Dataset]:
        with open(filePath, 'r') as f:
            data = arff_lib.load(f)
        ds_name = filePath.split('/')[-1].split('.')[0]
        df = self._get_dataframe_by_attrs(ds_name, data['data'], data['attributes'])
                
        n_rows = df.shape[0]
        df.dropna(axis=1, inplace=True, thresh=0.1*n_rows)
        df = df.dropna(axis=0).reset_index(drop=True)
        if df.shape[0] != n_rows:
            Logger.Warn(f"Dataset {data['relation']} has {n_rows - df.shape[0]} rows with NaN values - removing them.")

        df = self._infer_target_class(df)
        if df is None:
            return None

        # Convert categorical columns to numerical values
        # categorical_cols = df.select_dtypes(include=['category']).columns.tolist()
        # if categorical_cols:
        #     encoder = OrdinalEncoder()
        #     df[categorical_cols] = encoder.fit_transform(df[categorical_cols]).astype(int)
        
        dataset = self._postprocess_df_after_read(df, 42, 0.66, filePath)
        # col_types = Operator.get_dataframe_list_types(df)
        # numeric_cols = len([col_type for col_type in col_types if col_type == outputType.Numeric])
        # discrete_cols = len([col_type for col_type in col_types if col_type == outputType.Discrete])
        # Logger.Info(f'Dataset: {data[1].name}, num of attributes: {len(df.keys())}, num of instances: {df.shape[0]}, '
        #             f'num of numeric cols: {numeric_cols}, num of discrete cols: {discrete_cols}')
        return dataset

    def save_arff2(self, filePath: str, df: pd.DataFrame, dataset_name: str):
        attributes = []
        for j in df.columns:
            if pd.api.types.is_float_dtype(df[j].dtype):
                attributes.append((str(j), 'NUMERIC'))
            elif pd.api.types.is_integer_dtype(df[j].dtype):
                attributes.append((str(j), 'INTEGER'))
            elif pd.api.types.is_categorical_dtype(df[j].dtype):
                attributes.append((str(j), df[j].unique().astype(str).tolist()))
            else:
                raise Exception(f'Unknown column type while saving arff: "{df[j].dtype}"')
        arff_dic = {
            'attributes': attributes,
            'data': df.values,
            'relation': dataset_name,
            'description': ''
        }
        with open(filePath, 'w') as f:
            arff_lib.dump(arff_dic, f)

    def readArff(self, filePath: str, randomSeed: int, distinctValIndices: list, classAttIndex: str,
                 trainingSetPercentageOfDataset: float) -> Optional[Dataset]:
        try:
            data = arff.loadarff(filePath)
            df = pd.DataFrame(data[0])
            df = self._setDataframeStringsToDiscrete(df)
            col_types = Operator.get_dataframe_list_types(df)
            numeric_cols = len([col_type for col_type in col_types if col_type == outputType.Numeric])
            discrete_cols = len([col_type for col_type in col_types if col_type == outputType.Discrete])
            Logger.Info(f'Dataset: {data[1].name}, num of attributes: {len(df.keys())}, num of instances: {df.shape[0]}, '
                        f'num of numeric cols: {numeric_cols}, num of discrete cols: {discrete_cols}')

            if (classAttIndex == None) or (classAttIndex == ''):
                # Check if 'class' or 'clase' columns exist
                if 'class' in df.columns:
                    targetClassName = 'class'
                elif 'clase' in df.columns:
                    targetClassName = 'clase'
                else:
                    targetClassName = df.keys()[-1]
            else:
                targetClassName = classAttIndex
            if df[targetClassName].nunique() != 2:
                Logger.Warn(f'Dataset ({data[1].name}) has non-binary class column ({df[targetClassName].nunique()})')
                return None
            df = df.reindex(columns=(df.columns.drop(targetClassName).tolist() + [targetClassName])) # move target column to the end

            if distinctValIndices is None:
                folds = self.GenerateSKLearnFolds(df[targetClassName], randomSeed, trainingSetPercentageOfDataset)
            else:
                raise Exception("No support for distinct values")

            # Fially, we can create the Dataset object
            return Dataset(df, folds, targetClassName, data[1].name, randomSeed, Properties.maxNumberOfDiscreteValuesForInclusionInSet)

        except Exception as ex:
            Logger.Error(f'Exception in readArff file: {filePath}. message: {ex}')
            return None

    def readCsv(self, filePath: str, randomSeed: int, trainingSetPercentageOfDataset: float) -> Optional[Dataset]:
        # try:
        df = pd.read_csv(filePath, skip_blank_lines=True)

        ds_name = filePath.split('/')[-1].split('.')[0]
        n_rows = df.shape[0]
        if df.dropna(axis=1, thresh=0.1*n_rows).dropna(axis=0).shape[0] >= 500:
            df.dropna(axis=1, inplace=True, thresh=0.1*n_rows)
            df = df.dropna(axis=0).reset_index(drop=True)
        elif df.dropna(axis=1).dropna(axis=0).shape[0] >= 500:
            df.dropna(axis=1, inplace=True)
            df = df.dropna(axis=0).reset_index(drop=True)
        else:
            Logger.Warn(f"Dataset {ds_name} has less than 500 rows (> {df.shape[0]}) - skipping.")
            return None
        if df.shape[0] != n_rows:
            Logger.Warn(f"Dataset {ds_name} has {n_rows - df.shape[0]} rows with NaN values - removing them.")

        df = self._process_string_columns(ds_name, df)
        df = self._infer_target_class(df)
        if df is None:
            Logger.Warn(f"Dataset {ds_name} has no binary class column (or more than one) - skipping")
            return None

        dataset = self._postprocess_df_after_read(df, randomSeed, trainingSetPercentageOfDataset, filePath)
        return dataset

        # except Exception as ex:
        #     Logger.Error(f'Exception in readCsv.', ex)
        #     return None

    def readDat(self, filePath: str, randomSeed: int, trainingSetPercentageOfDataset: float) -> Optional[Dataset]:
        try:
            df = pd.read_csv(filePath, sep='\t', skip_blank_lines=True)

            unnamed_cols = [col for col in df.columns if 'Unnamed:' in col]
            if unnamed_cols:
                df.drop(unnamed_cols, axis=1, inplace=True)

            dataset = self._postprocess_df_after_read(df, randomSeed, trainingSetPercentageOfDataset, filePath)
            return dataset

        except Exception as ex:
            Logger.Error(f'Exception in readDat.', ex)
            return None

    def _postprocess_df_after_read(self, df: pd.DataFrame, randomSeed: int, trainingSetPercentageOfDataset: float, filePath: str) -> Optional[Dataset]:
        ds_name = filePath.split('/')[-1].split('.')[0]
        targetClassName = df.keys()[-1]
        if df[targetClassName].nunique() != 2:
            Logger.Warn(f'Dataset ({ds_name}) has non-binary class column ({df[targetClassName].nunique()})')
            return None
        # categoryToIntMap = {cat: i for i, cat in enumerate(self._try_sorted(df[targetClassName].unique()))}
        # df[targetClassName] = df[targetClassName].replace(categoryToIntMap)

        # df[targetClassName] = pd.Categorical(df[targetClassName])

        df = self._setDataframeStringsToDiscreteAndIntToFloat(df, ds_name)
        if df is None:
            return None
        col_types = Operator.get_dataframe_list_types(df)
        numeric_cols = len([col_type for col_type in col_types if col_type == outputType.Numeric])
        discrete_cols = len([col_type for col_type in col_types if col_type == outputType.Discrete])

        folds = self.GenerateSKLearnFolds(df[targetClassName], randomSeed, trainingSetPercentageOfDataset)

        Logger.Info(f'Dataset: {ds_name}, num of attributes: {len(df.keys())}, num of instances: {df.shape[0]}, '
                    f'num of numeric cols: {numeric_cols}, num of discrete cols: {discrete_cols}')

        return Dataset(df, folds, targetClassName, ds_name, randomSeed,
                       Properties.maxNumberOfDiscreteValuesForInclusionInSet)

    def GenerateSKLearnFolds(self, targetColumnInfo: pd.Series, random_state, trainingSetPercentage: float):
        """
        Custom stratified folding: splits dataset into k folds where the last fold
        contains (1 - train_ratio) of total rows, and the rest are split into k-1 folds.
        """
        if not (0 < trainingSetPercentage < 1):
            raise ValueError("train_ratio must be between 0 and 1.")

        # stratify_vals = df[label_col]
        df_train, df_test = train_test_split(targetColumnInfo, train_size=trainingSetPercentage,
                                             stratify=targetColumnInfo, random_state=random_state)

        test_class_to_indices = df_test.to_frame().groupby(targetColumnInfo.name, observed=False).groups
        test_fold = Fold.get_fold(test_class_to_indices)
        test_fold.setIsTestFold(True)

        # Step 2: Split train portion into k-1 folds
        folds: list[Fold] = []
        skf = StratifiedKFold(n_splits=Properties.numOfFolds - 1, shuffle=True, random_state=random_state)
        for _, test_idx in skf.split(X=df_train.index.values, y=df_train):
            class_to_indices = df_train.iloc[test_idx].to_frame().groupby(targetColumnInfo.name, observed=False).groups
            folds.append(Fold.get_fold(class_to_indices))

        folds.append(test_fold)
        return folds

    def GenerateFolds(self, targetColumnInfo: pd.Series, randomSeed: int, trainingSetPercentage: float) -> list[Fold]:

        # Next, we need to get the number of classes (we assume the target class is discrete)
        numOfClasses = targetColumnInfo.unique().shape[0]

        # Store the indices of the instances, partitioned by their class
        # itemIndicesByClass = [[] for i in range(numOfClasses)]
        itemIndicesByClass = {key:[] for key in targetColumnInfo.unique()}

        for i in range(targetColumnInfo.shape[0]):
            instanceClass = targetColumnInfo[i]
            itemIndicesByClass[instanceClass].append(i)

        # Now we calculate the number of instances from each class we want  to assign to fold
        numOfFolds = Properties.numOfFolds
        maxNumOfInstancesPerTrainingClassPerFold = {} # np.arr numOfClasses];
        maxNumOfInstancesPerTestClassPerFold = {} # new double[numOfClasses];
        for key in itemIndicesByClass.keys():
            # If the training set overall size (in percentages) is predefined, use it. Otherwise, just create equal folds
            if trainingSetPercentage == -1:
                maxNumOfInstancesPerTrainingClassPerFold[key] = len(itemIndicesByClass[key])/numOfFolds
                maxNumOfInstancesPerTestClassPerFold[key] = len(itemIndicesByClass[key])/numOfFolds

            else:
                # The total number of instances, multipllied by the training percentage and then divided by the number of the TRAINING folds
                maxNumOfInstancesPerTrainingClassPerFold[key] = (len(itemIndicesByClass[key]) * trainingSetPercentage /(numOfFolds-1))
                maxNumOfInstancesPerTestClassPerFold[key] = (len(itemIndicesByClass[key]) - maxNumOfInstancesPerTrainingClassPerFold[key])

        # We're using a fixed seed so we can reproduce our results
        # int randomSeed = Integer.parseInt(properties.getProperty("randomSeed"))
        rnd = Random(randomSeed)

        # Now create the Fold objects and start filling them
        folds = [] #new ArrayList<>(numOfClasses);
        for i in range(numOfFolds):
            isTestFold = self.designateFoldAsTestSet(numOfFolds, i, Properties.testFoldDesignation)
            fold = Fold(targetColumnInfo.unique(), isTestFold)
            folds.append(fold)


        for i in range(targetColumnInfo.shape[0]):
            instanceClass = targetColumnInfo[i]

            foundAssignment = False
            exploredIndices = []
            while not foundAssignment:
                # We now randomly sample a fold and see whether the instance can be assigned to it. If not, sample again
                foldIdx = rnd.randrange(numOfFolds)
                if str(foldIdx) not in exploredIndices:
                    exploredIndices.append(str(foldIdx))

                # Now see if the instance can be assigned to the fold
                fold = folds[foldIdx]
                if not fold.isTestFold:
                    if fold.getNumOfInstancesPerClass(instanceClass) < maxNumOfInstancesPerTrainingClassPerFold[instanceClass] or len(exploredIndices) == numOfFolds:
                        fold.addInstance(i, instanceClass)
                        foundAssignment = True

                else:
                    if fold.getNumOfInstancesPerClass(instanceClass) < maxNumOfInstancesPerTestClassPerFold[instanceClass] or len(exploredIndices) == numOfFolds:
                        fold.addInstance(i, instanceClass)
                        foundAssignment = True

        return folds

    def getFolds(df: pd.DataFrame, targetClassname: str, k: int) -> list:
        numOfClasses = df[targetClassname].nunique()
        return [Fold(numOfClasses, False) for i in range(k)]

    def designateFoldAsTestSet(self, numOfFolds: int, currentFoldIdx: int, designationMethod: str):
         if designationMethod == 'last':
             if currentFoldIdx == (numOfFolds - 1):
                return True
             else:
                return False
         else:
             raise Exception("unknown test fold selection method")

    def _setDataframeStringsToDiscrete(self, df: pd.DataFrame) -> pd.DataFrame:
        first_col = df.columns[0]
        if df[first_col].nunique() == df.shape[0]:
            df.drop(columns=[first_col], inplace=True)

        categoricalColumns = df.select_dtypes(include='object').columns
        if not df.select_dtypes(include='string').empty:
            raise Exception("TODO handle string columns")
        for colName in categoricalColumns:
            categoryToIntMap = {cat: i for i, cat in enumerate(sorted(df[colName].unique()))}
            df[colName] = df[colName].replace(categoryToIntMap).infer_objects(copy=False).astype(int)
        return df

    # Convert string columns to to categorical columns
    # If table contains both integer and float columns, convert integer columns to categorical columns
    # If table contains only integer columns, convert integer columns to float columns
    def _setDataframeStringsToDiscreteAndIntToFloat(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        dtypes_to_categorical = ['object','category','bool', 'string']
        categorical_cols = df.select_dtypes(include=dtypes_to_categorical).columns

        cols_to_remove = []
        for col_name in df.columns:
            if col_name in categorical_cols: # handle categorical columns
                if df[col_name].nunique() > df.shape[0] * 0.1:
                    Logger.Warn(f"Dataset {dataset_name} with column {col_name} has too much categories, which is not supported - removing")
                    cols_to_remove.append(col_name)
            else: # handle numeric columns
                if df[col_name].astype(int).nunique() > df.shape[0] * 0.99:
                    # The "Density" Strategy: (Count of Unique Values​)/(Max Value − Min Value + 1)
                    n_unique = df[col_name].astype(int).nunique()
                    val_range = df[col_name].max() - df[col_name].min() + 1
                    if n_unique > val_range * 0.9:
                        Logger.Warn(f"Dataset {dataset_name} with column {col_name} suspected to be unique id- removing")
                        cols_to_remove.append(col_name)            
        df.drop(columns=cols_to_remove, inplace=True)


        # has_float_columns = df.select_dtypes(include=['float']).shape[1] > 0
        has_categorical_cols = categorical_cols.shape[0] > 1   # remember target col
        # if has categorical columns, convert integer columns to float columns
        if has_categorical_cols:
            intColumns = df.select_dtypes(include=['int']).columns
            for col_name in intColumns:
                df[col_name] = df[col_name].astype('float')
        else:
            integer_cols = df.select_dtypes(include=['int']).columns
            for int_col_name in integer_cols:
                if df[int_col_name].nunique() > df.shape[0] * 0.1:
                    df[int_col_name] = df[int_col_name].astype(float)
        
        dtypes_to_categorical += ['int']
        
        # Convert object/string columns to categorical (represented as integers in EKpy)
        categorical_cols = df.select_dtypes(include=dtypes_to_categorical).columns
        encoder = OrdinalEncoder()
        df[categorical_cols] = encoder.fit_transform(df[categorical_cols]).astype(int)
        
        return df

    def _try_sorted(self, seq):
        try:
            return sorted(seq)
        except TypeError:
            return seq
        except Exception:
            raise