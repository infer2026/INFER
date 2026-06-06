import sys

import numpy as np

from Evaluation.OperatorAssignmentBasedAttributes import OperatorAssignmentBasedAttributes
from Operators.GroupByThenOperators.GroupByThen import GroupByThen
from Operators.GroupByThenOperators.GroupByThenAvg import GroupByThenAvg
from Operators.GroupByThenOperators.GroupByThenCount import GroupByThenCount
from Operators.GroupByThenOperators.GroupByThenMax import GroupByThenMax
from Operators.GroupByThenOperators.GroupByThenMin import GroupByThenMin
from Operators.GroupByThenOperators.GroupByThenStdev import GroupByThenStdev
from Evaluation.OperatorsAssignmentsManager import OperatorsAssignmentsManager
from Utils.Loader import Loader

if __name__ == '__main__':
    baseFolder = '/home/name/ML_Background/Datasets/'
    german_credit_dataset_path = baseFolder + "german_credit.arff"

    loader = Loader()
    randomSeed = 42
    dataset = loader.readArff(german_credit_dataset_path, randomSeed, None, None, 0.66)

    # nonUnaryOperators = OperatorsAssignmentsManager.getNonUnaryOperatorsList()
    nonUnaryOperators = [GroupByThenStdev(), GroupByThenAvg(), GroupByThenCount(), GroupByThenMax(), GroupByThenMin()]

    for nonUnaryOperator in nonUnaryOperators:
        nonUnaryOperatorsAssignments = OperatorsAssignmentsManager.getOperatorAssignments(dataset, None,
                                                                                          [nonUnaryOperator], 2)
        for i, oa in enumerate(nonUnaryOperatorsAssignments):
            operator = OperatorsAssignmentsManager.getOperator(oa.getOperator())
            operator.processTrainingSet(dataset, oa.getSources(), oa.getTargets())
            col = operator.generate(dataset, oa.getSources(), oa.getTargets())

            operator = OperatorsAssignmentsManager.getOperator(oa.getOperator())
            operator.processTrainingSetOld(dataset, oa.getSources(), oa.getTargets())
            col2 = operator.generateOld(dataset, oa.getSources(), oa.getTargets())

            print(f'Operator {type(operator)}: ',)
            if np.mean(np.abs(col - col2)) < 0.5:
                print('Fast method brings same results an old method\n')
            else:
                print("Fast method doesn't bring same results an old method\n", file=sys.stderr)
            break

    print('Done')