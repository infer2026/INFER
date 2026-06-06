from pathlib import Path
from RL.DatasetUtils import get_dataset
from Utils.Loader import Loader
from Evaluation.DatasetBasedAttributes import DatasetBasedAttributes
from Properties import Properties
from RL.config import dataset_folders

if __name__=='__main__':
    Properties.classifier = 'XGBoost'
    all_datasets_paths = []
    for dataset_folder in [ds_folder for ds_folder in dataset_folders if 'openml' in ds_folder]:
        dataset_folder = Path(dataset_folder)
        for filepath in dataset_folder.glob('*'):
            if filepath.suffix.lower() in ['.arff', '.csv', '.dat']:
                all_datasets_paths.append(filepath.as_posix())

    print(len(all_datasets_paths))
    for path in all_datasets_paths[:10]:
        ds = get_dataset(path)
        dba = DatasetBasedAttributes()
        result = dba.getDatasetBasedFeatures(ds, Properties.classifier)
        print(result)
