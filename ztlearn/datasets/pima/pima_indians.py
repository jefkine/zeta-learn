import os
import pandas as pd

from ztlearn.utils import maybe_download
from ztlearn.utils import train_test_split
from ztlearn.datasets.data_set import DataSet

# OpenML dataset 37 (diabetes, version 1): the original UCI data in ARFF format
URL = 'https://openml.org/data/v1/download/37/diabetes.arff'

def fetch_pima_indians(data_target = True, custom_path = os.getcwd()):
    file_path = maybe_download(custom_path + '/../../ztlearn/datasets/pima/', URL)
    describe  = [
        'Pregnancies',
        'Glucose',
        'BloodPressure',
        'SkinThickness',
        'Insulin',
        'BMI',
        'DiabetesPedigreeFunction',
        'Age',
        'Outcome (0 or 1)'
    ]

    # the data rows follow the ARFF header, which ends with the @data line
    with open(file_path) as arff_file:
        header_rows = next(i for i, line in enumerate(arff_file) if line.strip().lower() == '@data') + 1

    dataframe = pd.read_csv(file_path, names = describe, skiprows = header_rows, quotechar = "'")
    dataframe[describe[-1]] = (dataframe[describe[-1]].str.strip() == 'tested_positive').astype(int)

    data, target = dataframe.values[:,0:8], dataframe.values[:,8]

    if data_target:
        return DataSet(data, target, describe)
    else:
        return train_test_split(data, target, test_size = 0.2, random_seed = 2)
