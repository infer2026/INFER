import pandas as pd

from Data.Dataset import Dataset
from Evaluation.InformationGainFilterEvaluator import InformationGainFilterEvaluator
from Operators.Operator import Operator
from Properties import Properties
from RL.AgentUtils import get_dataset
from RL.logs.ExploreKitEnvLogger import EKLazyLogger, BaseLogger
from Utils.Loader import Loader


def main():

    logger = EKLazyLogger('temp_folder')
    logger.write_to_line(['a', 'b', 'c', 'd'])
    logger.write_to_line(['e', 'f', 'g', 'h'])
    logger.end_line()
    assert len(logger.lines[0]) > 0

    logger2 = EKLazyLogger('temp_folder')
    @logger2.logger_eval_mode_context
    def write_to_logger():
        logger2.write_to_line(['a', 'b', 'c', 'd'])
        logger2.write_to_line(['e', 'f', 'g', 'h'])
        logger2.end_line()
    write_to_logger()
    assert len(logger2.lines) == 0
    # df = pd.DataFrame({
    #     'col1': [1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3],
    #     # 'col2': [0, 1, 0, 1, 0],
    #     'last': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    # })
    # folds = Loader().GenerateFolds(df['last'], 42, 0.66)
    # dataset = Dataset(df, folds, 'last', 'test', 42, Properties.maxNumberOfDiscreteValuesForInclusionInSet)
    #
    # igfe = InformationGainFilterEvaluator()
    # igfe.initFilterEvaluator([dataset.df.iloc[:,0]])
    #
    # v1 = igfe.produceScore(dataset, None, None, None, None)
    # v2 = igfe.produceScore2(dataset, None, None, None, None)
    #
    # print(f'{v1=}, {v2=}')
    # if v1 - v2 < 0.1:
    #     print('the new method (no loop) brings close enough results')
if __name__ == '__main__':
    main()