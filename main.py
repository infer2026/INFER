
from sklearn.model_selection import KFold
import  pandas as pd
# from scipy.io import arff
from Search.FilterWrapperHeuristicSearch import FilterWrapperHeuristicSearch
from Utils.Loader import Loader

def getFolds(df: pd.DataFrame, k: int) -> list:
    #TODO: make it Stratified-KFold
    cv = KFold(n_splits=k, shuffle=True, random_state=20)
    cv.get_n_splits()
    folds = []
    for train_index, test_index in cv.split(df):
        folds.append(test_index)
    return folds

def main():
    datasets = []
    classAttributeIndices = {}
    baseFolder = '/home/name/ML_Background/Datasets/'
    
    datasets.append("german_credit.arff")

    loader = Loader()
    randomSeed = 42
    for i in range(1):
        for datasetPath in datasets:
            if datasetPath not in classAttributeIndices.keys():
                dataset = loader.readArff(baseFolder+datasetPath, randomSeed, None, None, 0.66)
            else:
                dataset = loader.readArff(baseFolder+datasetPath, randomSeed, None, classAttributeIndices[datasetPath], 0.66)

            exp = FilterWrapperHeuristicSearch(15)
            exp.run(dataset, "_" + str(i))

# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    main()

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
