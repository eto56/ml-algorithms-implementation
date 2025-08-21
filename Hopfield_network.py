import numpy as np
import matplotlib.pyplot as plt
import random
import os
import datetime
 

class Network:
    def __init__(self,dataSize, noiseRate, imageSize =5,save = False,log = False):
        self.noiseRate = noiseRate
        self.dataSize = dataSize
        self.imageSize = imageSize
        self.log = log
 
    def dataGenerate(self,dataNum)->np.array:
        inputData =[]
        for i in range(dataNum):
            binary_array = 2*np.random.randint(0, 2, size=self.imageSize*self.imageSize)-1
            image = binary_array.reshape((self.imageSize,self.imageSize))
            inputData.append(binary_array)

        inputData = np.array(inputData)
        if self.log:
            print ("[INFO] Data generated")
            print ("input Data shape: ",inputData.shape)
        return inputData

    def recall(self,index,recall_num=1000):
        
        x = self.train_data[index][:]
  
        original = x.copy()
 

        x = self.add_noise(x,self.noiseRate)

        self.distanceList =[]
        
        for episodes in range(recall_num):
            
            y = np.dot(self.weight,x)

            x = self.sign_function(y)
          
            self.distanceList.append(self.distance(original,x))
            if self.distance(original,x) == 0:
                break

    
        return self.distance(original,x)
       
    
    def recallSample(self):
        self.train_data = self.dataGenerate(self.dataSize)
          
        self.weight = np.dot(self.train_data.T,self.train_data)/self.dataSize
        for i in range(len(self.weight)):
            self.weight[i][i]=0
        rnd = random.randint(0, self.train_data.shape[0]-1)
        x = self.train_data[rnd][:]
        original = x.copy()

        x = self.add_noise(x,self.noiseRate)
        inputData = x.copy()
        for episodes in range(1000):
            y = np.dot(self.weight,inputData)

            inputData = self.sign_function(y)
          
         
            if self.distance(original,inputData) == 0:
                break
        original.reshape((self.imageSize,self.imageSize))
        x.reshape((self.imageSize,self.imageSize))
        inputData.reshape((self.imageSize,self.imageSize))
      

      
    def test(self,testNum):
        distanceList = []
        correct = 0
        for _ in range (testNum):
            self.train_data = self.dataGenerate(self.dataSize)
          
            self.weight = np.dot(self.train_data.T,self.train_data)/self.dataSize
            for i in range(len(self.weight)):
                self.weight[i][i]=0
            if self.log:
                print ("[INFO] Network initialized")
                
            if self.log:
                print ("[INFO] Start Testing")

            for j in range(self.train_data.shape[0]):
                distance = self.recall(j)
                distanceList.append(distance)
                correct += 1 if distance == 0 else 0

        if self.log:    
            print ("[INFO] Testing Finished")
            print (f"[INFO] Correct: {correct}/{testNum*self.train_data.shape[0]} ({correct/(testNum*self.train_data.shape[0])*100:.2f}%)")
        average_distance = np.mean(distanceList)/self.imageSize**2
        return  average_distance, correct/(testNum*self.train_data.shape[0])*100

    def distance(self, x, y):
        return np.sum(np.abs(x - y)) / 2


    def add_noise (self,input_data, noise_rate):
 
        data_with_noise = input_data.copy()

        for x in range (len(data_with_noise)):
            rnd = random.random()
            if rnd < self.noiseRate:
                data_with_noise[x] *=-1
    
        return data_with_noise

    def sign_function(self, input:np.array) ->np.array:

        output = input.copy()

        for i in range(len(input)):
           output[i] = 1 if input[i]>=0 else -1

        return output

        
    


