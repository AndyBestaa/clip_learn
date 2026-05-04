from data import MNIST
import matplotlib.pyplot as plt
import torch
from clip import CLIP
import torch.nn.functional as F

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

dataset = MNIST()

model =CLIP().to(DEVICE)
model.load_state_dict(torch.load('model.pth'))

model.eval()

image,label=dataset[0]
print("正确分类：",label)
plt.imshow(image.permute(1,2,0))
plt.show()

targets = torch.arange(0,10)
logits=model(image.unsqueeze(0).to(DEVICE),targets.to(DEVICE))

print(logits)
print('CLIP分类:',logits.argmax(-1).item())


other_images=[]
other_labels= []
for i in range(1,101):
    other_image,other_label=dataset[i]
    other_images.append(other_image)
    other_labels.append(other_label)

other_img_embs=model.img_enc(torch.stack(other_images,dim=0).to(DEVICE))

img_emb=model.img_enc(image.unsqueeze(0).to(DEVICE))
logits=img_emb@other_img_embs.T
values,indexs=logits[0].topk(5)

plt.figure(figsize=(15,15))
for i,img_idx in enumerate(indexs):
    plt.subplot(1,5,i+1)
    plt.imshow(other_images[img_idx].permute(1,2,0))
    plt.title(other_labels[img_idx])
    plt.axis('off')

plt.show()