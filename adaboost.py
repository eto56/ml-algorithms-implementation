import numpy as np
from sklearn.model_selection import train_test_split
import pandas as pd
import matplotlib.pyplot as plt
import os 
import wandb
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
 

class Adaboost:
    def __init__(self, train_X, train_y, test_X, test_y, n_estimators=10, max_depth=None):
        self.train_X = train_X
        self.train_y = train_y
        self.test_X = test_X
        self.test_y = test_y
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.trees = []
        self.accuracy_transition = []
        self.weight = np.ones(train_y.shape[0]) / train_y.shape[0]
        self.tree_confidences = []
        self.lr = 1

        self.predictions = np.zeros((n_estimators, test_y.shape[0]))

    def get_subset(self):
        n_samples = self.train_X.shape[0]
        indices = np.random.choice(n_samples, n_samples, replace=True)
        subset_X = self.train_X.iloc[indices]
        subset_y = self.train_y.iloc[indices]
        return subset_X, subset_y
    
    def make_forest(self):
        for i in range(self.n_estimators):
            subset_X, subset_y = self.get_subset()
            tree = Tree(subset_X, subset_y, weight=self.weight, max_depth=self.max_depth)
            tree.train()
            self.trees.append(tree)
            print (f"Tree {i + 1} trained.")
            self.update_weights()
            accuracy, _ = self.test(i)
            self.accuracy_transition.append(accuracy)
            wandb.log({"Tree": i + 1, "Accuracy": accuracy, "Confidence": self.tree_confidences[-1]})
    
    def train(self):
        self.make_forest()
        return self.trees


    def update_weights(self):
        tree = self.trees[-1]
        error = 0
        predictions = tree.predict(self.train_X)
        for i in range(len(predictions)):
            if predictions[i] != self.train_y.iloc[i]["class"]:
                error += self.weight[i]
        error /= np.sum(self.weight)
        if error == 0:
            error = 1e-10

        confidence = np.log((1 - error) / error) * self.lr
        self.tree_confidences.append(confidence)
        for i in range(len(predictions)):
            if predictions[i] == self.train_y.iloc[i]["class"]:
                continue
            else:
                self.weight[i] *= np.exp(confidence)
    
    def test(self,i):

        n_test_samples = self.test_X.shape[0]
        tree = self.trees[i]
        prediction = tree.predict(self.test_X) * self.tree_confidences[i]
        correct_predictions = 0
        final_predictions = np.zeros(n_test_samples) 
        self.predictions[i, :] = prediction
        for j in range(n_test_samples):
            final_predictions[j] = np.sum(self.predictions[:, j]) / np.sum(self.tree_confidences)
            final_predictions[j] = np.round(final_predictions[j])
            prediction_label = int(final_predictions[j])
            correct_label = int(self.test_y.iloc[j]["class"])
            if prediction_label == correct_label:
                correct_predictions += 1
        accuracy = correct_predictions / n_test_samples
        print(f"Accuracy: {accuracy * 100:.2f}%")
        return accuracy, final_predictions

    def test__(self): 
        n_test_samples = self.test_X.shape[0]
        prediction_matrix = np.zeros((n_test_samples, n_test_samples))
        predictions = np.zeros((len(self.trees), n_test_samples))
        correct_predictions= 0
        final_predictions = np.zeros(n_test_samples) 
        for i in range(len(self.trees)):
            tree = self.trees[i]
            prediction = tree.predict(self.test_X) 
            predictions[i,:] = prediction * self.tree_confidences[i]

        for i in range(n_test_samples):
            prediction = predictions[:, i]
            final_predictions[i] = np.sum(prediction) / np.sum(self.tree_confidences)
            final_predictions[i] = np.round(final_predictions[i])
            prediction_label = int(final_predictions[i])
            correct_label = int(self.test_y.iloc[i]["class"])
            if len(self.trees) == self.n_estimators: 
                prediction_matrix[prediction_label, correct_label] += 1
            if prediction_label == correct_label:
                correct_predictions += 1
            
        accuracy = correct_predictions / n_test_samples
        print(f"Accuracy: {accuracy * 100:.2f}%")
        return accuracy, final_predictions
                
class Node:
    def __init__(self, train_X, train_y, weight, depth=0):

        self.train_X = train_X
        self.train_y = train_y
        self.left = None
        self.right = None
        self.feature_index = None
        self.threshold = None
        self.leaf = False
        self.weight = weight if weight is not None else np.ones(train_y.shape[0])
        self.depth = depth
        self.value = np.bincount(train_y["class"].astype(int), weights=self.weight).argmax()
        
    def error(self, y, weight):  
        error = 0 
        n_samples = len(y)
        if n_samples == 0:
            return 0

        error = np.sum(weight[y["class"] != self.value])/ np.sum(weight)        
        return error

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
                
                left_weight = self.weight[self.train_X[feature_index] <= threshold]
                right_weight = self.weight[self.train_X[feature_index] > threshold]

                if len(left_y) == 0 or len(right_y) == 0:
                    continue
                
                left_error = self.error(left_y, left_weight)
                right_error = self.error(right_y, right_weight)
                
                gain = self.error(self.train_y, self.weight) - (len(left_y) / len(self.train_y)) * left_error - (len(right_y) / len(self.train_y)) * right_error
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature_index = feature_index
                    best_threshold = threshold
        
        self.feature_index = best_feature_index
        self.threshold = best_threshold
        
        feature_importance[self.feature_index] += best_gain


    def split(self):
        self.best_split()
        if (self.feature_index is None or self.threshold is None) and self.depth > 0:
            self.leaf = True
            return
        left_X = self.train_X[self.train_X[self.feature_index] <= self.threshold]
        left_y = self.train_y[self.train_X[self.feature_index] <= self.threshold]
        right_X = self.train_X[self.train_X[self.feature_index] > self.threshold]
        right_y = self.train_y[self.train_X[self.feature_index] > self.threshold]

        self.left = Node(left_X, left_y, weight=self.weight[self.train_X[self.feature_index] <= self.threshold], depth=self.depth + 1)
        self.right = Node(right_X, right_y, weight=self.weight[self.train_X[self.feature_index] > self.threshold] , depth=self.depth + 1)
     
class Tree:
    def __init__(self, train_X, train_y, weight, max_depth=None):
        self.root = Node(train_X, train_y, weight = weight)
        self.max_depth = max_depth
    
    def stop_condition(self, node):
        if len(node.train_y["class"].unique()) == 1:
            return True
        if self.max_depth is not None and node.depth >= self.max_depth:
            return True
        return False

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



 
