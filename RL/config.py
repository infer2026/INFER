dataset_folders = [
    '../ML_Background/Datasets/EK_filtered',
    '../ML_Background/Datasets/NotFromEK2_filtered', 
    '../ML_Background/Datasets/openml_filtered', 
    '../ML_Background/Datasets/openml_more_filtered'
]

dataset_based_features_folder_path = 'runs/FeaturesCache/DatasetBased/'

# Max enriched cache entries per dataset (score, attrs, value-based, parentbase, inbetween).
RL_CACHE_MAX_ENTRIES_PER_DATASET = 1_000