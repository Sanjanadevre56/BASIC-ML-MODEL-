import numpy as np
import pandas as pd


df = pd.read_csv("housing.csv")

# Ther eis the problem with this approach

def shuffle_and_split(data , test_ratio):
    np.random.seed(42)
    shuffled_indices = np.random.permutation(len(data))
    test_set_size = int(len(data)*test_ratio)
    test_indices = shuffled_indices[:test_set_size]
    train_indices = shuffled_indices[test_set_size:]
    return data.iloc[train_indices] , data.iloc[test_indices]

train , test = shuffle_and_split(df , 0.4)

print(train)