import numpy as np
from sklearn.model_selection import train_test_split
import pandas as pd 
from collections import defaultdict
 
feature_importance = defaultdict(float)
 
def get_dataset():

    dataset = pd.read_csv("adult_income.csv")
    
    train_X, test_X, train_y, test_y = train_test_split(dataset.drop(columns=["class"]), 
                                                        dataset[["class"]], 
                                                        test_size=0.2, 
                                                        random_state=0,
                                                        stratify=dataset["class"])

   
    return train_X, test_X, train_y, test_y
 

class Random_forest:
    def __init__(self, train_X, train_y, test_X, test_y, n_estimators=10, max_depth=None):
        self.train_X = train_X
        self.train_y = train_y
        self.test_X = test_X
        self.test_y = test_y
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.trees = []
        self.accuracy_transition = []
        self.predictions = np.zeros((n_estimators, test_X.shape[0]))

    def get_subset(self):
        n_samples = self.train_X.shape[0]
        indices = np.random.choice(n_samples, n_samples, replace=True)
        subset_X = self.train_X.iloc[indices]
        subset_y = self.train_y.iloc[indices]
        return subset_X, subset_y
    
    def make_forest(self):
        for i in range(self.n_estimators):
            subset_X, subset_y = self.get_subset()
            tree = Tree(subset_X, subset_y, max_depth = self.max_depth)
            tree.train()
            self.trees.append(tree)
            print (f"Tree {i + 1} trained.")
            accuracy, _ = self.test(i)
            self.accuracy_transition.append(accuracy)
    
    def train(self):
        self.make_forest()
        return self.trees


    def test(self,j): 
        n_test_samples = self.test_X.shape[0]
        correct_predictions= 0
        final_predictions = np.zeros(n_test_samples) 

        tree = self.trees[j]
        self.predictions[j,:] = tree.predict(self.test_X)


        for i in range(n_test_samples):
            prediction = self.predictions[:j+1, i]
            final_predictions[i] = np.bincount(prediction.astype(int)).argmax() 
            prediction_label = int(final_predictions[i])
            correct_label = int(self.test_y.iloc[i]["class"])

            if prediction_label == correct_label:
                correct_predictions += 1
   
        accuracy = correct_predictions / n_test_samples
        print(f"Accuracy: {accuracy * 100:.2f}%")
        return accuracy, final_predictions
                
class Node:
    def __init__(self, train_X, train_y, depth=0):

        self.train_X = train_X
        self.train_y = train_y
        self.left = None
        self.right = None
        self.feature_index = None
        self.threshold = None
        self.value = None
        self.leaf = False
        self.value = np.bincount(train_y["class"].astype(int)).argmax()

        self.depth = depth
        
    def entropy(self, y):  
        n_samples = len(y)
        entropy = 0.0
        for i in y["class"].unique():
            p = len(y[y["class"] == i]) / n_samples
            if p == 0:
                continue
            entropy -= p * np.log2(p)
            
        return entropy 
   
    def best_split(self):
        best_gain = -1
        best_feature_index = None
        best_threshold = None
       
        feature_indices = np.random.choice(self.train_X.columns, size=int(np.sqrt(len(self.train_X.columns))), replace=False)
        for feature_index in feature_indices:
            thresholds = self.train_X[feature_index].unique()
            for threshold in thresholds:
                left_y = self.train_y[self.train_X[feature_index] <= threshold]
                right_y = self.train_y[self.train_X[feature_index] > threshold]
                
                if len(left_y) == 0 or len(right_y) == 0:
                    continue
                
                left_entropy = self.entropy(left_y)
                right_entropy = self.entropy(right_y)
                
                gain = self.entropy(self.train_y) - (len(left_y) / len(self.train_y)) * left_entropy - (len(right_y) / len(self.train_y)) * right_entropy
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature_index = feature_index
                    best_threshold = threshold
        
        self.feature_index = best_feature_index
        self.threshold = best_threshold
        feature_importance[self.feature_index] += best_gain


    def split(self):
        self.best_split()
        if self.feature_index is None or self.threshold is None:
            self.leaf = True
            return
        left_X = self.train_X[self.train_X[self.feature_index] <= self.threshold]
        left_y = self.train_y[self.train_X[self.feature_index] <= self.threshold]
        right_X = self.train_X[self.train_X[self.feature_index] > self.threshold]
        right_y = self.train_y[self.train_X[self.feature_index] > self.threshold]

        self.left = Node(left_X, left_y)
        self.right = Node(right_X, right_y)
     
class Tree:
    def __init__(self, train_X, train_y, max_depth=None):
        self.root = Node(train_X, train_y)
        self.max_depth = max_depth
    
    def stop_condition(self, node):
        if len(node.train_y["class"].unique()) == 1:
            return True
        if self.max_depth is not None and node.depth >= self.max_depth:
            return True

    def train(self):

        queue = [self.root]
        while len(queue) > 0:
            current_node = queue[0]
            queue = queue[1:]
            if self.stop_condition(current_node):
                continue
            current_node.split()
            left_node = current_node.left
            right_node = current_node.right
            if left_node is None or right_node is None:
                current_node.leaf = True
                continue
            left_node.depth = current_node.depth + 1
            right_node.depth = current_node.depth + 1
            queue.append(left_node)
            queue.append(right_node)
        return self.root

    def predict(self,test_X):
        max_index = test_X.shape[0]
        predictions = np.zeros(max_index)
        
        for i in range(max_index):
            current_node = self.root
            while(current_node.left is not None and current_node.right is not None):
                if test_X.iloc[i][current_node.feature_index] <= current_node.threshold:
                    current_node = current_node.left
                else:
                    current_node = current_node.right
            predictions[i] = current_node.value
        return predictions

parameter_table = {}
def main(max_depth=None, n_estimators=20):
    feature_importance.clear()
 
    print (f"Training Random Forest with max_depth={max_depth} and n_estimators={n_estimators}")
    train_X, test_X, train_y, test_y = get_dataset()
    Random_forest_model = Random_forest(train_X, train_y, test_X, test_y, n_estimators=n_estimators, max_depth=max_depth)
    Random_forest_model.train()
    accuracy_transition = Random_forest_model.accuracy_transition
    parameter_table[max_depth] = accuracy_transition
    top_k = 5
    sorted_items = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:top_k]

 

 

