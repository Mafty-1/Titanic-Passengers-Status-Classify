import torch
import torchvision.datasets as datasets
import pandas as pd
import torchvision.transforms as transforms
from d2l import torch as d2l
import numpy as np
import matplotlib.pyplot as plt
from torch import nn
from sklearn.preprocessing import StandardScaler as S
train_epoch=1
device="cuda"
weight_decays=1
batch_size=100
lr=0.01
s=S()
#读取处理原始数据(改成你自己的地址）
train_data=pd.read_csv(r"E:\Titanic\source\train.csv")
test_data=pd.read_csv(r"E:\Titanic\source\test.csv")
true_results=pd.read_csv(r"E:\Titanic\source\gender_submission.csv")
#处理原始数据并进行统一编码
new_train_data=train_data.drop(labels="Survived",axis=1)
all_features=pd.concat([new_train_data,test_data],axis=0)
all_features=np.array(pd.get_dummies(all_features,dummy_na=True))
all_features=np.nan_to_num(all_features)
train_results=np.array(train_data.iloc[:,1])
all_features,train_results=all_features.astype(float),train_results.astype(float)
train_features=all_features[:891,:]
test_features=all_features[891:,:]

true_results=np.array(true_results.iloc[:,1:])
true_results=true_results.astype(float)


#标准化数据
def Z_score(data):
    mean=np.mean(data, axis=0)
    std_dev=np.std(data, axis=0)
    # 防止除0
    std_dev[std_dev == 0] = 1
    return (data-mean)/std_dev
#防止出现NaN
z = Z_score(train_features)
z = np.nan_to_num(z)

test_z = Z_score(test_features)
test_z = np.nan_to_num(test_z)

#张量化+转移至GPU计算
train_features_tensor=torch.from_numpy(z)
train_features_tensor=train_features_tensor.to(device)
test_features_tensor=torch.from_numpy(test_z)
test_features_tensor=test_features_tensor.to(device)
train_results_tensor=torch.from_numpy(train_results)
train_results_tensor=train_results_tensor.to(device)
train_results_tensor=train_results_tensor.reshape(-1,1)
true_results=torch.from_numpy(true_results)
true_results=true_results.to(device)

print(train_features_tensor.type())

#转换浮点数格式
train_features_tensor,test_features_tensor,true_results,train_results_tensor=train_features_tensor.to(torch.float32),test_features_tensor.to(torch.float32),true_results.to(torch.float32),train_results_tensor.to(torch.float32)
print(train_features_tensor.shape)
print(test_features_tensor.shape)
print(true_results.shape)

#定义损失函数
loss=nn.MSELoss()

#规定网络
net=nn.Sequential(
    nn.Linear(2438,50),
    nn.ReLU(),
    nn.Dropout(p=0.1),
    nn.Linear(50,30),
    nn.Dropout(p=0.1),
    nn.Linear(30,1),
    nn.Sigmoid(),
)

net.to(device)
train_loss = []
print(torch.isnan(train_features_tensor).sum())
print(torch.isinf(train_features_tensor).sum())
#定义训练函数
def train(net,train_feature,batch_size,lr,epochs,lable):

    train_iter=d2l.load_array(data_arrays=(train_feature,lable),batch_size=batch_size)
    optimizer=torch.optim.Adam(net.parameters(),lr)
    for epoch in range(epochs):
        epoch_loss=0
        for X,y in train_iter:
            optimizer.zero_grad()
            l=loss(net(X),y)
            l.backward()
            optimizer.step()
            epoch_loss+=l.item()
        train_loss.append(epoch_loss)
    return net

train(net,train_features_tensor,batch_size,lr,epochs=10,lable=train_results_tensor)
plt.plot(train_loss)
plt.xlabel("epoch")
plt.ylabel("loss")
#之所以注释plt.show()是因为该函数在窗口关闭前会一直运行
# plt.show()
# torch.save(net,"E:\Titanic\model.pth")

#测试模型
net=torch.load("E:\Titanic\model.pth")
net.eval()
with torch.no_grad():
    Y=net(test_features_tensor)
Y_binary = (Y >= 0.5).float()
print(Y)
print("预测完成")
mispredict=0
for i in range(len(Y_binary)):
    if Y_binary[i]!=true_results[i]:
        mispredict+=1
print(mispredict/len(Y))

