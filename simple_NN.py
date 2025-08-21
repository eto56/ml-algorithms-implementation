import numpy as np
import random
 

class neural_network():
    def __init__(self, *layers,lr=0.01,n=784):
        self.layers =layers
        self.lr=lr
        self.n=n
    
    def fp(self,x):
        for layer in self.layers:
            x=layer.fp(x)
        return x
     
    def train(self,x_train,y_train,x_test,y_test,batch_size,epochs):

        print ("train start !!")

        entropy_list=[]
        train_num=len(x_train)
        n=self.n
        assert (n == x_train.shape[1])
        overall = epochs*train_num
        counter = 0
        for epoch in range(epochs):
            shuffle_list=[i for i in range(train_num)]
            random.shuffle(shuffle_list)
            temp_entropy=0
            error_list=[]
            cnt=0
            for index in shuffle_list:
                counter+=1
                cnt+=1
                          
                input_data=x_train[index]
                
                input_data=input_data.reshape(1,n)

                res=self.fp(input_data)
                score=self.cross_entropy(res,y_train[index])
                
                error_list.append(res-y_train[index])
                temp_entropy+=score

                if cnt % batch_size == 0:
                    error = np.mean(error_list,axis=0)
                    self.bp(error)
                    error_list = []
                
            temp_entropy/=train_num
            entropy_list.append(temp_entropy)
            correct=self.test(x_test, y_test)
            print(f"epochs {epoch+1}/{epochs}, Loss: {temp_entropy:.4f}, Accuracy: {correct*100:.2f}%")

            temp_entropy=0
  
        print("training finished !!")
    

    def test(self,x_test,y_test):
        
        correct=0
        test_num=len(x_test)
        n=self.n
        assert (len(x_test)==test_num)
        assert (len(y_test)==test_num)
        for i in range(test_num):
            input_data=x_test[i]
            input_data=input_data.reshape(1,n)
            res=self.fp(input_data).T
            res=res.reshape(-1)

            ans=np.argmax(res)
            correct_ans=np.argmax(y_test[i])
   
            if ans==correct_ans:
                correct+=1
        print("-----------------",correct,"/",test_num)
        return float(correct/test_num)
        
    
    def cross_entropy(self,res,ans):
        
        ep=1e-15
        res = np.clip(res,ep,1-ep)
        loss=-np.sum(ans*np.log(res))/ans.shape[0]
         
        return loss


    def bp (self,error):

        now=error
        for layer in self.layers[::-1]:
            now=layer.bp(now)
 


class linear_layer():
    
    def __init__(self,n,m,lr):
        
        self.n=n
        self.m=m
        self.lr=lr
        self.HE_init(n,m)

    def HE_init(self,n,m):

        self.w=np.random.randn(n,m)*np.sqrt(2/n)
        self.bias = np.zeros((1, m))
    
    def fp(self,input_data):

        self.input_data=input_data
        self.output_data=self.bias+np.dot(input_data,self.w)
        
        return self.output_data
    
    def bp(self,output_error):
        
        input_error = np.dot(output_error, self.w.T)
        w_error = np.dot(self.input_data.T, output_error)
        self.w-=w_error*self.lr 
        self.bias-=np.mean(output_error,axis=0,keepdims=True)*self.lr

        return input_error
    

class softmax():
    def __init__(self,lr):
        self.lr=lr
        
    def fp(self,x):
        sum=0
        x=x-np.max(x,axis=1,keepdims=True)
        exp_x=np.exp(x)
        sum=np.sum(exp_x,axis=1,keepdims=True)
        #print(sum)
        self.output=exp_x/sum
        
        return exp_x/sum

    def bp(self,error):
        return error/self.output.shape[0]


class RELU():
    
    
    def fp(self,x):
        self.input=x
        return np.maximum(0,x)
    
    def bp(self,error):
        res=error.copy()
        res[self.input<=0]=0
    
        return res
        
    