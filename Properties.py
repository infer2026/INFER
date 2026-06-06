
class Properties:
    numOfFolds=4
    randomSeed=10
    testFoldDesignation='last'
    equalRangeDiscretizerBinsNumber=10
    precisionRecallIntervals=0.05
    FMeausrePoints=[0.3,0.4,0.5,0.6]
    filterApproach='MLFilterEvaluator'
    wrapperApproach='AucWrapperEvaluator'
    rankerApproach='FilterScoreWithExclusionsRanker'
    classifier='' # RandomForest, DecisionTree, XGBoost
    # Default number of cores each classifier may use. None preserves the legacy
    # behaviour (n_jobs=-1, all cores). Set to 1 when running many classifier
    # evaluations concurrently to avoid CPU oversubscription.
    classifierNJobs=None
    unaryOperators='StandardScoreUnaryOperator,EqualRangeDiscretizerUnaryOperator'
    binaryOperators= 'AddBinaryOperator,DivisionBinaryOperator,MultiplyBinaryOperator,SubtractBinaryOperator'
    groupByOperators= 'GroupByThenAvg,GroupByThenStdev,GroupByThenCount,GroupByThenMax,GroupByThenMin'
    resultsFilePath='C:/workspace/data/results/'
    maxNumOfAttsInOperatorSource=2
    writeAttributesToFile=False
    numOfThreads=2
    maxNumOfWrapperEvaluationsPerIteration=15000
    maxNumberOfDiscreteValuesForInclusionInSet=1000
    classifiersForMLAttributesGeneration='RandomForest'
    DatasetInstancesFilesLocation='ML_Background/Candidate_attributes/'
    backgroundClassifierLocation='ML_Background/Background_classifiers_and_arffs/'
    originalBackgroundDatasetsLocation='/home/name/ML_Background/DatasetsForMetaModel/'
    preRankedAttributesToGenerate=50000
    usePreRanker=False