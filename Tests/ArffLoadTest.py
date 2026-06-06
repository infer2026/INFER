
import os
import pandas as pd
from pandas.api.types import CategoricalDtype

import arff

from Data.Fold import Fold
from Properties import Properties
from RL.scripts.ScriptUtils import get_baseline_AUC_score
from Utils.Loader import Loader


def get_dataframe_by_attrs(data, attributes):
    df = pd.DataFrame(data, columns=[attr_name for attr_name, _ in attributes])
    for attr_name, attr_type in attributes:
        if type(attr_type) is str:
            if attr_type.upper() in ['INTEGER', 'NUMERIC', 'REAL']:
                df[attr_name] = df[attr_name].astype(float)
            elif attr_type.upper() in ['STRING']:
                num_distinct_values = df[attr_name].nunique()
                if num_distinct_values >= df.shape[0] * 0.1:
                    df.drop(columns=[attr_name], inplace=True)
                else:
                    df[attr_name] = df[attr_name].astype(CategoricalDtype(df[attr_name].unique().astype(str).tolist()))
            else:
                raise Exception(f'Unknown attribute type while loading arff: "{attr_type}"')
        elif type(attr_type) is list:
            df[attr_name] = df[attr_name].astype(CategoricalDtype(attr_type))
        else:
            raise Exception(f'Unknown attribute type while loading arff: "{attr_type}"')
    return df

def test_load(filepath: str = None):
    if filepath is None:
        filepath = '../ML_Background/Datasets/german_credit.arff'
    # raw_data = loadarff('../ML_Background/Datasets/diabetes_old.arff')
    # raw_data = loadarff('../ML_Background/Datasets/german_credit.arff')

    data = arff.load(open(filepath,'r'))
    df = get_dataframe_by_attrs(data['data'], data['attributes'])
    print(df)
    return df

def test_save(df: pd.DataFrame):
    attributes = [
        (j, 'NUMERIC') if df[j].dtypes in ['int64', 'float64'] else (j, df[j].unique().astype(str).tolist()) for j in df]

    arff_dic = {
        'attributes': attributes,
        'data': df.values,
        'relation': 'myRel',
        'description': ''
    }
    with open("myfile.arff", "w", encoding="utf8") as f:
        arff.dump(arff_dic, f)

def _get_df() -> pd.DataFrame:
    arff_filepath = '../ML_Background/Datasets/openml/Run_or_walk_information.arff'
    with open(arff_filepath, 'r') as f:
        data = arff.load(f)
    df = get_dataframe_by_attrs(data['data'], data['attributes'])
    return df

def _validate_folds(folds: list[Fold]):
    unique_indices = [set(fold.indices) for fold in folds]

    for i in range(len(unique_indices)):
        for j in range(i + 1, len(unique_indices)):
            assert len(unique_indices[i].intersection(unique_indices[j])) == 0, f"Sets {i} and {j} have common elements"

def test_vectorized_folds():
    df = _get_df()
    folds = Loader().GenerateFolds(df[df.columns[-1]], 42, 0.66)
    folds_vectorized = Loader().GenerateSKLearnFolds(df[df.columns[-1]], 42, 0.66)
    # fold_sl = Loader().GenerateSKLearnFolds(df[df.columns[-1]], 42, 0.66)

    _validate_folds(folds)
    _validate_folds(folds_vectorized)

def test_compare_generate_folds():
    import time

    def benchmark(func, *args):
        total_time = 0
        for i in range(10):
            start = time.time()
            func(*args)  # This is the task which I have done
            end = time.time()
            total_time += end - start
        total_time /= 10
        return total_time

    df = _get_df()
    df1 = df.copy()
    folds = benchmark(Loader().GenerateFolds, df1[df1.columns[-1]], 42, 0.66)
    # folds_vectorized = benchmark(Loader().GenerateFoldsVectorized, df[df.columns[-1]], 42, 0.66)
    df2 = df.copy()
    fold_sl = benchmark(Loader().GenerateSKLearnFolds, df2[df2.columns[-1]], 42, 0.66)

    print(f'original folds func: {folds}')
    print(f'sklearn folds func: {fold_sl}')
    print(f'improve by {folds / fold_sl:.2f}x')

def test_loader_readArff(filepath: str):
    df2 = Loader().readArff(filepath, 42, None, None, 0.66)
    df = Loader().read_arff2(filepath)
    base_folder = os.path.dirname(filepath)

    Properties.classifier = 'RandomForest'

    scores_dict = get_baseline_AUC_score([base_folder], [df.name])
    print(scores_dict)
    # print(df)

def main():
    # test_save(df)
    # test_vectorized_folds()
    # test_compare_generate_folds()
    arff_filepath = '../ML_Background/Datasets/german_credit.arff'
    arff_with_nan_filepath = '../ML_Background/Datasets/openml_filtered/Fitness_Club.arff'
    # arff_with_string_columns = '../ML_Background/Datasets/openml/adult-test.arff'
    # df = test_load(arff_with_string_columns)
    test_loader_readArff(arff_with_nan_filepath)
    # test_loader_readArff()

if __name__ == '__main__':
    main()
    print('Done')