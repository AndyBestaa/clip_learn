import torch
from data import MNIST   
from clip import CLIP
import torch.nn.functional as F
from torch.utils.data import DataLoader
import os

DEVICE='cuda' if torch.cuda.is_available()else 'cpu'
print(f'[设备] 使用设备: {DEVICE}')

dataset = MNIST()
print(f'[数据] 数据集大小: {len(dataset)}')

model = CLIP().to(DEVICE)
print(f'[模型] CLIP模型已初始化')

try:
    model.load_state_dict(torch.load('model.pth'))
    print(f'[加载] 成功加载模型: model.pth')
except Exception as e:
    print(f'[加载] 未找到已有模型，从头开始训练: {e}')

optimizer = torch.optim.Adam(model.parameters(),lr=0.001)

ITER_BATCH_COUNT=100000
BATCH_SIZE=64
TARGET_COUNT=10
dataloader=DataLoader(dataset,batch_size=BATCH_SIZE,shuffle=True,num_workers=10,persistent_workers=True)

for i in range(ITER_BATCH_COUNT):
    while True:
        imgs,labels=next(iter(dataloader))
        if torch.unique(labels).shape[0]<TARGET_COUNT:
            continue
        target=set()
        indexes=[]
        for j in range(BATCH_SIZE):
            if labels[j].item() in target:
                continue
            target.add(labels[j].item())
            indexes.append(j)
            if len(target)==TARGET_COUNT:
                break
        imgs=imgs[indexes]
        labels=labels[indexes]
        break
    logits=model(imgs.to(DEVICE),labels.to(DEVICE))
    targets = torch.arange(0,TARGET_COUNT).to(DEVICE)
    loss_i=F.cross_entropy(logits,targets)
    loss_t=F.cross_entropy(logits.permute(1,0),targets)
    loss=(loss_i+loss_t)/2
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # 打印训练进度
    if i%1000==0:
        print(f'Iteration {i}/{ITER_BATCH_COUNT}, Loss: {loss.item():.4f}, Loss_i: {loss_i.item():.4f}, Loss_t: {loss_t.item():.4f}')
    
    # 保存模型
    if i%1000==0:
        model_path = f'model_{i}.pth'
        torch.save(model.state_dict(), model_path)
        print(f'[保存模型] 已保存到: {model_path}')
        
        # 同时保存为最新模型
        torch.save(model.state_dict(), 'model.pth')
        print(f'[保存模型] 已更新最新模型: model.pth')