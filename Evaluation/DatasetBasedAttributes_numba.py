from typing import Dict, Tuple, List as TypedList

import numpy as np
import pandas as pd
import scipy
from scipy.stats import ttest_ind, chi2_contingency
from numba import njit, prange, float32, float64, vectorize
from numba.typed import List

from Evaluation.AttributeInfo import AttributeInfo
from Evaluation.AucWrapperEvaluator import AucWrapperEvaluator
from Data.Dataset import Dataset
from Evaluation.StatisticOperations import StatisticOperations
from Operators import Operator
from Operators.UnaryOperators.EqualRangeDiscretizerUnaryOperator import EqualRangeDiscretizerUnaryOperator
# from FilterWrapperHeuristicSearch import FilterWrapperHeuristicSearch
from Evaluation.InformationGainFilterEvaluator import InformationGainFilterEvaluator
from Utils.Logger import Logger
from Properties import Properties
from Utils.Parallel import parallel_foreach

import warnings

warnings.filterwarnings('ignore', category=RuntimeWarning)


# Numba-optimized helper functions
@njit
def compute_statistics(values: np.array):
    """Compute min, max, avg, std for an array of values using Numba"""
    if len(values) == 0:
        return 0.0, 0.0, 0.0, 0.0

    # values_array = np.array(values, dtype=np.float64)
    return (
        np.max(values),
        np.min(values),
        np.mean(values),
        np.std(values)
    )

def perform_ttest(*args):
    """Helper function to perform t-test in parallel"""
    dataset, attr_i, attr_j = args
    try:
        tstat, pval = ttest_ind(dataset.df[attr_i].values,
                                dataset.df[attr_j].values,
                                equal_var=False, nan_policy='omit')
        tTestVal = abs(tstat)
        if not np.isnan(tTestVal) and not np.isinf(tTestVal):
            if tTestVal < 1e-14:
                tTestVal = 0
            return tTestVal
    except Exception:
        pass
    return None

def perform_chi_square(*args):
    """Helper function to perform chi-square test in parallel"""
    dataset, attr_i, attr_j = args
    try:
        counts = StatisticOperations.generateDiscreteAttributesCategoryIntersection(
            dataset.name, dataset.df[attr_i], dataset.df[attr_j])
        chiSquareTestVal, p, dof, expected = chi2_contingency(counts)
        if not np.isnan(chiSquareTestVal) and not np.isinf(chiSquareTestVal):
            return chiSquareTestVal
    except Exception:
        pass
    return None

def perform_chi_square_discretized(*args):
    """Helper function to perform chi-square test on discretized attributes in parallel"""
    dataset, attr_i, attr_j = args
    try:
        counts = StatisticOperations.generateDiscreteAttributesCategoryIntersection(
            dataset.name, attr_i, attr_j)
        chiSquareTestVal, p, dof, expected = chi2_contingency(counts)
        if not np.isnan(chiSquareTestVal) and not np.isinf(chiSquareTestVal):
            return chiSquareTestVal
    except Exception:
        pass
    return None

def calculate_information_gain(*args):
    """Helper function to calculate information gain for a column in parallel"""
    dataset, idx, ci, ige = args
    try:
        # Create a temporary dataset with just this column
        indicedList = [idx]
        replicatedDataset = dataset.replicateDatasetByColumnIndices(indicedList)
        
        # Initialize evaluator and get score
        tempList = [ci]
        ige.initFilterEvaluator(tempList)
        score = ige.produceScore2(replicatedDataset, None, dataset, None, None)
        
        # Return score and column type
        is_discrete = pd.api.types.is_integer_dtype(ci)
        return (score, is_discrete)
    except Exception:
        pass
    return None


class DatasetBasedAttributes:

    def __init__(self):
        # Basic information on the dataset
        self.numOfInstances: float
        self.numOfClasses: float
        self.numOfFeatures: float
        self.numOfNumericAtributes: float
        self.numOfDiscreteAttributes: float
        self.ratioOfNumericAttributes: float
        self.ratioOfDiscreteAttributes: float
        self.minorityClassPercentage: float

        # discrete features-specific attributes (must not include the target class)
        self.maxNumberOfDiscreteValuesPerAttribute: float
        self.minNumberOfDiscreteValuesPerAttribtue: float
        self.avgNumOfDiscreteValuesPerAttribute: float
        self.stdevNumOfDiscreteValuesPerAttribute: float

        # Statistics on the initial performance of the dataset
        self.numOfFoldsInEvaluation: float
        self.maxAUC: float
        self.minAUC: float
        self.avgAUC: float
        self.stdevAUC: float

        self.maxLogLoss: float
        self.minLogLoss: float
        self.avgLogLoss: float
        self.stdevLogLoss: float

        self.maxPrecisionAtFixedRecallValues: dict
        self.minPrecisionAtFixedRecallValues: dict
        self.avgPrecisionAtFixedRecallValues: dict
        self.stdevPrecisionAtFixedRecallValues: dict

        # Statistics on the initial attributes' entropy with regards to the target class and their interactions
        self.maxIGVal: float
        self.minIGVal: float
        self.avgIGVal: float
        self.stdevIGVal: float

        self.discreteAttsMaxIGVal: float
        self.discreteAttsMinIGVal: float
        self.discreteAttsAvgIGVal: float
        self.discreteAttsStdevIGVal: float

        self.numericAttsMaxIGVal: float
        self.numericAttsMinIGVal: float
        self.numericAttsAvgIGVal: float
        self.numericAttsStdevIGVal: float

        # Statistics on the correlation of the dataset's features
        self.maxPairedTTestValueForNumericAttributes: float
        self.minPairedTTestValueForNumericAttributes: float
        self.avgPairedTTestValueForNumericAttributes: float
        self.stdevPairedTTestValueForNumericAttributes: float

        self.maxChiSquareValueforDiscreteAttributes: float
        self.minChiSquareValueforDiscreteAttributes: float
        self.avgChiSquareValueforDiscreteAttributes: float
        self.stdevChiSquareValueforDiscreteAttributes: float

        self.maxChiSquareValueforDiscreteAndDiscretizedAttributes: float
        self.minChiSquareValueforDiscreteAndDiscretizedAttributes: float
        self.avgChiSquareValueforDiscreteAndDiscretizedAttributes: float
        self.stdevChiSquareValueforDiscreteAndDiscretizedAttributes: float

        # support parameters - not to be included in the output of the class
        self.discreteAttributesList: list
        self.numericAttributesList: list

        # Cache for discretized attributes
        self._discretized_attributes_cache = {}

    def getDatasetBasedFeatures(self, dataset: Dataset, classifier: str) -> Dict[int, AttributeInfo]:
        # try:
        self.processGeneralDatasetInfo(dataset)

        self.processInitialEvaluationInformation(dataset, classifier)

        self.processEntropyBasedMeasures(dataset)

        self.processAttributesStatisticalTests(dataset)

        return self.generateDatasetAttributesMap()

        # except Exception as ex:
        #     Logger.Error(f'Failed in func "getDatasetBasedFeatures" with exception: {repr(ex)}')

        # return None

    # Extracts general information regarding the analyzed dataset
    def processGeneralDatasetInfo(self, dataset: Dataset):
        self.numOfInstances = dataset.getNumOfInstancesPerColumn()

        # If an index to the target class was not provided, it's the last attirbute.
        self.numOfClasses = dataset.getNumOfClasses()
        self.numOfFeatures = dataset.getNumOfFeatures()  # dataset.getAllColumns(False).size() # the target class is not included
        self.numOfNumericAtributes = 0
        self.numOfDiscreteAttributes = 0
        self.numericAttributesList = []
        self.discreteAttributesList = []

        for columnName, columnType in dataset.getColumnsDtypes(False):
            if pd.api.types.is_float_dtype(columnType):
                self.numOfNumericAtributes += 1
                self.numericAttributesList.append(columnName)

            elif pd.api.types.is_integer_dtype(columnType):
                self.numOfDiscreteAttributes += 1
                self.discreteAttributesList.append(columnName)


        self.ratioOfNumericAttributes = self.numOfNumericAtributes / (self.numOfNumericAtributes + self.numOfDiscreteAttributes)
        self.ratioOfDiscreteAttributes = self.numOfDiscreteAttributes / (self.numOfNumericAtributes + self.numOfDiscreteAttributes)

        # TODO check minority
        numOfAllClassItems = dataset.getNumOfTrainingDatasetRows()
        numOfMinorityClassItems = dataset.getNumOfRowsPerClassInTrainingSet()[dataset.getMinorityClassIndex()]

        self.minorityClassPercentage = ((numOfMinorityClassItems / numOfAllClassItems) * 100)

        # Replace the loop with vectorized operations
        # Replace the loop with vectorized numpy array creation
        numOfValuesperDiscreteAttribute = np.array([
            dataset.df[columnInfo].nunique() for columnInfo in self.discreteAttributesList
        ])
        # numOfValuesperDiscreteAttribute = []
        # for columnInfo in self.discreteAttributesList:
        #     numOfValuesperDiscreteAttribute.append(dataset.df[columnInfo].unique().shape[0])
            # numOfValuesperDiscreteAttribute.append((float)((DiscreteColumn)columnInfo.getColumn()).getNumOfPossibleValues())

        if len(numOfValuesperDiscreteAttribute) > 0:
            # Use Numba-optimized function for statistics
            self.maxNumberOfDiscreteValuesPerAttribute, self.minNumberOfDiscreteValuesPerAttribtue, \
                self.avgNumOfDiscreteValuesPerAttribute, self.stdevNumOfDiscreteValuesPerAttribute = \
                compute_statistics(numOfValuesperDiscreteAttribute)
        else:
            self.maxNumberOfDiscreteValuesPerAttribute = 0
            self.minNumberOfDiscreteValuesPerAttribtue = 0
            self.avgNumOfDiscreteValuesPerAttribute = 0
            self.stdevNumOfDiscreteValuesPerAttribute = 0

    # Used to obtain information about the performance of the classifier on the initial dataset. For training
    # datasets the entire dataset needs to be provided. For test datasets - only the training folds.
    def processInitialEvaluationInformation(self, dataset: Dataset, classifier: str):
        # We now need to test all folds combinations (the original train/test allocation is disregarded, which is
        # not a problem for the offline training. The test set dataset MUST submit a new dataset object containing
        # only the training folds
        for fold in dataset.getFolds():
            fold.setIsTestFold(False)

        wrapperName = 'AucWrapperEvaluator'
        if wrapperName == 'AucWrapperEvaluator':
            wrapperEvaluator = AucWrapperEvaluator()
        else:
            raise Exception('Unidentified wrapper')

        leaveOneFoldOutDatasets = dataset.GenerateTrainingSetSubFolds()
        classificationResults = wrapperEvaluator.produceClassificationResults_optimized(leaveOneFoldOutDatasets)

        aucVals = []
        logLossVals = []
        recallPrecisionValues = [] # list of dicts
        for classificationResult in classificationResults:
            aucVals.append(classificationResult.getAuc())
            logLossVals.append(classificationResult.getLogLoss())
            recallPrecisionValues.append(classificationResult.getRecallPrecisionValues())

        self.numOfFoldsInEvaluation = len(dataset.getFolds())

        # Use Numba-optimized function for statistics
        aucVals = np.asarray(aucVals, dtype=np.float32)
        self.maxAUC, self.minAUC, self.avgAUC, self.stdevAUC = compute_statistics(aucVals)

        # Use Numba-optimized function for statistics
        logLossVals = np.asarray(logLossVals, dtype=np.float32)
        self.maxLogLoss, self.minLogLoss, self.avgLogLoss, self.stdevLogLoss = compute_statistics(logLossVals)

        self.maxPrecisionAtFixedRecallValues = {}
        self.minPrecisionAtFixedRecallValues = {}
        self.avgPrecisionAtFixedRecallValues = {}
        self.stdevPrecisionAtFixedRecallValues = {}

        for recallVal in recallPrecisionValues[0].keys():
            # Extract all precision values for this recall value into a numpy array for vectorized operations
            precision_values = np.array([pr_vals[recallVal] for pr_vals in recallPrecisionValues])

            # Use Numba-optimized function for statistics
            max_val, min_val, avg_val, std_val = compute_statistics(precision_values)

            # Store the results
            self.maxPrecisionAtFixedRecallValues[recallVal] = max_val
            self.minPrecisionAtFixedRecallValues[recallVal] = min_val
            self.avgPrecisionAtFixedRecallValues[recallVal] = avg_val
            self.stdevPrecisionAtFixedRecallValues[recallVal] = std_val

    def processEntropyBasedMeasures(self, dataset: Dataset):
        # Initialize arrays to store IG scores
        all_scores = []
        discrete_scores = []
        numeric_scores = []

        # Create InformationGainFilterEvaluator once
        ige = InformationGainFilterEvaluator()

        # Get all columns at once
        trainSet = dataset.getAllColumns(False)
        target_class_name = dataset.getTargetClassColumn().name

        # Create argument tuples for parallel processing
        ig_args = []
        for idx in trainSet.columns:
            ci = trainSet[idx]
            if target_class_name == ci.name:
                continue

            # Skip non-numeric and non-discrete columns
            if (not pd.api.types.is_integer_dtype(ci)) and (not pd.api.types.is_float_dtype(ci)):
                continue
                
            ig_args.append((dataset, idx, ci, ige))
        
        # Process columns in parallel
        if ig_args:
            results = parallel_foreach(calculate_information_gain, ig_args)
            
            for result, _ in results:
                if result is not None:
                    score, is_discrete = result
                    all_scores.append(score)
                    
                    # Categorize score based on column type
                    if is_discrete:
                        discrete_scores.append(score)
                    else:
                        numeric_scores.append(score)

        # Convert to numpy arrays for vectorized operations
        all_scores = np.array(all_scores) if all_scores else np.array([])
        discrete_scores = np.array(discrete_scores) if discrete_scores else np.array([])
        numeric_scores = np.array(numeric_scores) if numeric_scores else np.array([])

        # Calculate statistics for all scores using Numba-optimized function
        if len(all_scores) > 0:
            self.maxIGVal, self.minIGVal, self.avgIGVal, self.stdevIGVal = compute_statistics(all_scores)
        else:
            self.maxIGVal = 0
            self.minIGVal = 0
            self.avgIGVal = 0
            self.stdevIGVal = 0

        # Calculate statistics for discrete scores using Numba-optimized function
        if len(discrete_scores) > 0:
            self.discreteAttsMaxIGVal, self.discreteAttsMinIGVal, self.discreteAttsAvgIGVal, self.discreteAttsStdevIGVal = compute_statistics(
                discrete_scores)
        else:
            self.discreteAttsMaxIGVal = 0
            self.discreteAttsMinIGVal = 0
            self.discreteAttsAvgIGVal = 0
            self.discreteAttsStdevIGVal = 0

        # Calculate statistics for numeric scores using Numba-optimized function
        if len(numeric_scores) > 0:
            self.numericAttsMaxIGVal, self.numericAttsMinIGVal, self.numericAttsAvgIGVal, self.numericAttsStdevIGVal = compute_statistics(
                numeric_scores)
        else:
            self.numericAttsMaxIGVal = 0
            self.numericAttsMinIGVal = 0
            self.numericAttsAvgIGVal = 0
            self.numericAttsStdevIGVal = 0

    # Used to calculate the dependency of the different attributes in the dataset. For the numeric attributes we conduct a paired T-Test
    # between every pair. For the discrete attributes we conduct a Chi-Square test. Finally, we discretize the numeric attributes and
    # conduct an additional Chi-Suqare test on all attributes.
    def processAttributesStatisticalTests(self, dataset: Dataset):
        # Process t-tests for numeric attributes in parallel
        pairedTTestValuesList = []
        
        # Create argument tuples for parallel processing
        ttest_args = []
        for i in range(len(self.numericAttributesList)-1):
            for j in range(i+1, len(self.numericAttributesList)):
                if i != j:
                    ttest_args.append((dataset, self.numericAttributesList[i], self.numericAttributesList[j]))
        
        # Run t-tests in parallel
        if ttest_args:
            results = parallel_foreach(perform_ttest, ttest_args)
            for result, _ in results:
                if result is not None:
                    pairedTTestValuesList.append(result)

        # Calculate t-test statistics using Numba-optimized function
        if len(pairedTTestValuesList) > 0:
            pairedTTestValuesList = np.array(pairedTTestValuesList)
            self.maxPairedTTestValueForNumericAttributes, self.minPairedTTestValueForNumericAttributes, \
                self.avgPairedTTestValueForNumericAttributes, self.stdevPairedTTestValueForNumericAttributes = \
                compute_statistics(pairedTTestValuesList)
        else:
            self.maxPairedTTestValueForNumericAttributes = 0
            self.minPairedTTestValueForNumericAttributes = 0
            self.avgPairedTTestValueForNumericAttributes = 0
            self.stdevPairedTTestValueForNumericAttributes = 0

        # Process chi-square tests for discrete attributes in parallel
        chiSquaredTestValuesList = []
        
        # Create argument tuples for parallel processing
        chi_square_args = []
        for i in range(len(self.discreteAttributesList)-1):
            for j in range(i+1, len(self.discreteAttributesList)):
                if i != j:
                    chi_square_args.append((dataset, self.discreteAttributesList[i], self.discreteAttributesList[j]))
        
        # Run chi-square tests in parallel
        if chi_square_args:
            results = parallel_foreach(perform_chi_square, chi_square_args)
            for result, _ in results:
                if result is not None:
                    chiSquaredTestValuesList.append(result)

        # Calculate chi-square statistics for discrete attributes using Numba-optimized function
        if len(chiSquaredTestValuesList) > 0:
            chiSquaredTestValuesList = np.array(chiSquaredTestValuesList)
            self.maxChiSquareValueforDiscreteAttributes, self.minChiSquareValueforDiscreteAttributes, \
                self.avgChiSquareValueforDiscreteAttributes, self.stdevChiSquareValueforDiscreteAttributes = \
                compute_statistics(chiSquaredTestValuesList)
        else:
            self.maxChiSquareValueforDiscreteAttributes = 0
            self.minChiSquareValueforDiscreteAttributes = 0
            self.avgChiSquareValueforDiscreteAttributes = 0
            self.stdevChiSquareValueforDiscreteAttributes = 0

        # Process chi-square tests for discretized numeric attributes and discrete attributes

        # Create discretizer
        bins = [0] * Properties.equalRangeDiscretizerBinsNumber
        erduo = EqualRangeDiscretizerUnaryOperator(bins)

        # Discretize numeric attributes with caching
        discretized_columns = []
        
        # Use the cache if available
        for ci in self.numericAttributesList:
            # Check if we already have this column discretized in cache
            cache_key = f"{dataset.name}_{ci}"
            if cache_key in self._discretized_attributes_cache:
                discretized_attribute = self._discretized_attributes_cache[cache_key]
            else:
                # Discretize and cache the result
                tempColumnsList = [dataset.df[ci]]
                erduo.processTrainingSet(dataset, tempColumnsList, None)
                discretized_attribute = erduo.generate(dataset, tempColumnsList, None)
                self._discretized_attributes_cache[cache_key] = discretized_attribute

            discretized_columns.append(discretized_attribute)

        # Add discrete attributes
        for discreteAttrribute in self.discreteAttributesList:
            discretized_columns.append(dataset.df[discreteAttrribute])

        # Perform chi-square tests for all pairs in parallel
        chiSquaredTestValuesList = []
        
        # Create argument tuples for parallel processing
        chi_square_discretized_args = []
        for i in range(len(discretized_columns) - 1):
            for j in range(i + 1, len(discretized_columns)):
                chi_square_discretized_args.append((dataset, discretized_columns[i], discretized_columns[j]))
        
        # Run chi-square tests in parallel
        if chi_square_discretized_args:
            results = parallel_foreach(perform_chi_square_discretized, chi_square_discretized_args)
            for result, _ in results:
                if result is not None:
                    chiSquaredTestValuesList.append(result)

        # Calculate chi-square statistics for all attributes using Numba-optimized function
        if len(chiSquaredTestValuesList) > 0:
            chiSquaredTestValuesList = np.array(chiSquaredTestValuesList)
            self.maxChiSquareValueforDiscreteAndDiscretizedAttributes, self.minChiSquareValueforDiscreteAndDiscretizedAttributes, \
                self.avgChiSquareValueforDiscreteAndDiscretizedAttributes, self.stdevChiSquareValueforDiscreteAndDiscretizedAttributes = \
                compute_statistics(chiSquaredTestValuesList)
        else:
            self.maxChiSquareValueforDiscreteAndDiscretizedAttributes = 0
            self.minChiSquareValueforDiscreteAndDiscretizedAttributes = 0
            self.avgChiSquareValueforDiscreteAndDiscretizedAttributes = 0
            self.stdevChiSquareValueforDiscreteAndDiscretizedAttributes = 0

    # Returns a HashMap with all the attributes. For each attribute, in addition to the value we also record the
    # type and name of each attribute.
    def generateDatasetAttributesMap(self) -> Dict[int, AttributeInfo]:
        attributes = {}

        att1 = AttributeInfo("numOfInstances", Operator.outputType.Numeric, self.numOfInstances, -1)
        att2 = AttributeInfo("numOfClasses", Operator.outputType.Numeric, self.numOfClasses, -1)
        att3 = AttributeInfo("numOfFeatures", Operator.outputType.Numeric, self.numOfFeatures, -1)
        att4 = AttributeInfo("numOfNumericAtributes", Operator.outputType.Numeric, self.numOfNumericAtributes, -1)
        att5 = AttributeInfo("numOfDiscreteAttributes", Operator.outputType.Numeric, self.numOfDiscreteAttributes, -1)
        att6 = AttributeInfo("ratioOfNumericAttributes", Operator.outputType.Numeric, self.ratioOfNumericAttributes, -1)
        att7 = AttributeInfo("ratioOfDiscreteAttributes", Operator.outputType.Numeric, self.ratioOfDiscreteAttributes,
                             -1)
        att8 = AttributeInfo("maxNumberOfDiscreteValuesPerAttribute", Operator.outputType.Numeric,
                             self.maxNumberOfDiscreteValuesPerAttribute, -1)
        att9 = AttributeInfo("minNumberOfDiscreteValuesPerAttribtue", Operator.outputType.Numeric,
                             self.minNumberOfDiscreteValuesPerAttribtue, -1)
        att10 = AttributeInfo("avgNumOfDiscreteValuesPerAttribute", Operator.outputType.Numeric,
                              self.avgNumOfDiscreteValuesPerAttribute, -1)
        att11 = AttributeInfo("stdevNumOfDiscreteValuesPerAttribute", Operator.outputType.Numeric,
                              self.stdevNumOfDiscreteValuesPerAttribute, -1)
        att12 = AttributeInfo("numOfFoldsInEvaluation", Operator.outputType.Numeric, self.numOfFoldsInEvaluation, -1)
        att13 = AttributeInfo("maxAUC", Operator.outputType.Numeric, self.maxAUC, -1)
        att14 = AttributeInfo("minAUC", Operator.outputType.Numeric, self.minAUC, -1)
        att15 = AttributeInfo("avgAUC", Operator.outputType.Numeric, self.avgAUC, -1)
        att16 = AttributeInfo("stdevAUC", Operator.outputType.Numeric, self.stdevAUC, -1)
        att17 = AttributeInfo("maxLogLoss", Operator.outputType.Numeric, self.maxLogLoss, -1)
        att18 = AttributeInfo("minLogLoss", Operator.outputType.Numeric, self.minLogLoss, -1)
        att19 = AttributeInfo("avgLogLoss", Operator.outputType.Numeric, self.avgLogLoss, -1)
        att20 = AttributeInfo("stdevLogLoss", Operator.outputType.Numeric, self.stdevLogLoss, -1)
        att21 = AttributeInfo("maxIGVal", Operator.outputType.Numeric, self.maxIGVal, -1)
        att22 = AttributeInfo("minIGVal", Operator.outputType.Numeric, self.minIGVal, -1)
        att23 = AttributeInfo("avgIGVal", Operator.outputType.Numeric, self.avgIGVal, -1)
        att24 = AttributeInfo("stdevIGVal", Operator.outputType.Numeric, self.stdevIGVal, -1)
        att25 = AttributeInfo("discreteAttsMaxIGVal", Operator.outputType.Numeric, self.discreteAttsMaxIGVal, -1)
        att26 = AttributeInfo("discreteAttsMinIGVal", Operator.outputType.Numeric, self.discreteAttsMinIGVal, -1)
        att27 = AttributeInfo("discreteAttsAvgIGVal", Operator.outputType.Numeric, self.discreteAttsAvgIGVal, -1)
        att28 = AttributeInfo("discreteAttsStdevIGVal", Operator.outputType.Numeric, self.discreteAttsStdevIGVal, -1)
        att29 = AttributeInfo("numericAttsMaxIGVal", Operator.outputType.Numeric, self.numericAttsMaxIGVal, -1)
        att30 = AttributeInfo("numericAttsMinIGVal", Operator.outputType.Numeric, self.numericAttsMinIGVal, -1)
        att31 = AttributeInfo("numericAttsAvgIGVal", Operator.outputType.Numeric, self.numericAttsAvgIGVal, -1)
        att32 = AttributeInfo("numericAttsStdevIGVal", Operator.outputType.Numeric, self.numericAttsStdevIGVal, -1)
        att33 = AttributeInfo("maxPairedTTestValueForNumericAttributes", Operator.outputType.Numeric,
                              self.maxPairedTTestValueForNumericAttributes, -1)
        att34 = AttributeInfo("minPairedTTestValueForNumericAttributes", Operator.outputType.Numeric,
                              self.minPairedTTestValueForNumericAttributes, -1)
        att35 = AttributeInfo("avgPairedTTestValueForNumericAttributes", Operator.outputType.Numeric,
                              self.avgPairedTTestValueForNumericAttributes, -1)
        att36 = AttributeInfo("stdevPairedTTestValueForNumericAttributes", Operator.outputType.Numeric,
                              self.stdevPairedTTestValueForNumericAttributes, -1)
        att37 = AttributeInfo("maxChiSquareValueforDiscreteAttributes", Operator.outputType.Numeric,
                              self.maxChiSquareValueforDiscreteAttributes, -1)
        att38 = AttributeInfo("minChiSquareValueforDiscreteAttributes", Operator.outputType.Numeric,
                              self.minChiSquareValueforDiscreteAttributes, -1)
        att39 = AttributeInfo("avgChiSquareValueforDiscreteAttributes", Operator.outputType.Numeric,
                              self.avgChiSquareValueforDiscreteAttributes, -1)
        att40 = AttributeInfo("stdevChiSquareValueforDiscreteAttributes", Operator.outputType.Numeric,
                              self.stdevChiSquareValueforDiscreteAttributes, -1)
        att41 = AttributeInfo("maxChiSquareValueforDiscreteAndDiscretizedAttributes", Operator.outputType.Numeric,
                              self.maxChiSquareValueforDiscreteAndDiscretizedAttributes, -1)
        att42 = AttributeInfo("minChiSquareValueforDiscreteAndDiscretizedAttributes", Operator.outputType.Numeric,
                              self.minChiSquareValueforDiscreteAndDiscretizedAttributes, -1)
        att43 = AttributeInfo("avgChiSquareValueforDiscreteAndDiscretizedAttributes", Operator.outputType.Numeric,
                              self.avgChiSquareValueforDiscreteAndDiscretizedAttributes, -1)
        att44 = AttributeInfo("stdevChiSquareValueforDiscreteAndDiscretizedAttributes", Operator.outputType.Numeric,
                              self.stdevChiSquareValueforDiscreteAndDiscretizedAttributes, -1)
        att45 = AttributeInfo("minorityClassPercentage", Operator.outputType.Numeric, self.minorityClassPercentage, -1)

        attributes[len(attributes)] = att1
        attributes[len(attributes)] = att2
        attributes[len(attributes)] = att3
        attributes[len(attributes)] = att4
        attributes[len(attributes)] = att5
        attributes[len(attributes)] = att6
        attributes[len(attributes)] = att7
        attributes[len(attributes)] = att8
        attributes[len(attributes)] = att9
        attributes[len(attributes)] = att10
        attributes[len(attributes)] = att11
        attributes[len(attributes)] = att12
        attributes[len(attributes)] = att13
        attributes[len(attributes)] = att14
        attributes[len(attributes)] = att15
        attributes[len(attributes)] = att16
        attributes[len(attributes)] = att17
        attributes[len(attributes)] = att18
        attributes[len(attributes)] = att19
        attributes[len(attributes)] = att20
        attributes[len(attributes)] = att21
        attributes[len(attributes)] = att22
        attributes[len(attributes)] = att23
        attributes[len(attributes)] = att24
        attributes[len(attributes)] = att25
        attributes[len(attributes)] = att26
        attributes[len(attributes)] = att27
        attributes[len(attributes)] = att28
        attributes[len(attributes)] = att29
        attributes[len(attributes)] = att30
        attributes[len(attributes)] = att31
        attributes[len(attributes)] = att32
        attributes[len(attributes)] = att33
        attributes[len(attributes)] = att34
        attributes[len(attributes)] = att35
        attributes[len(attributes)] = att36
        attributes[len(attributes)] = att37
        attributes[len(attributes)] = att38
        attributes[len(attributes)] = att39
        attributes[len(attributes)] = att40
        attributes[len(attributes)] = att41
        attributes[len(attributes)] = att42
        attributes[len(attributes)] = att43
        attributes[len(attributes)] = att44
        attributes[len(attributes)] = att45

        # now we need to process the multiple values of the precision/recall analysis.
        for key in self.maxPrecisionAtFixedRecallValues.keys():
            maxPrecisionAtt = AttributeInfo("maxPrecisionAtFixedRecallValues_" + str(key), Operator.outputType.Numeric,
                                            self.maxPrecisionAtFixedRecallValues[key], -1)
            minPrecisionAtt = AttributeInfo("minPrecisionAtFixedRecallValues_" + str(key), Operator.outputType.Numeric,
                                            self.minPrecisionAtFixedRecallValues[key], -1)
            avgPrecisionAtt = AttributeInfo("avgPrecisionAtFixedRecallValues_" + str(key), Operator.outputType.Numeric,
                                            self.avgPrecisionAtFixedRecallValues[key], -1)
            stdevPrecisionAtt = AttributeInfo("stdevPrecisionAtFixedRecallValues_" + str(key),
                                              Operator.outputType.Numeric, self.stdevPrecisionAtFixedRecallValues[key],
                                              -1)
            attributes[len(attributes)] = maxPrecisionAtt
            attributes[len(attributes)] = minPrecisionAtt
            attributes[len(attributes)] = avgPrecisionAtt
            attributes[len(attributes)] = stdevPrecisionAtt

        return attributes