

from dataset import dataset, idx_class_list
import pandas as pd
from sklearn.model_selection import train_test_split
from model import ResNet34, BasicBlock
import torch
import torch.nn as nn
from transforms import train_transform, test_transform
from torch.utils.data import DataLoader


root_path = r'D:\AIProject\TorchVisionProject\classify-leaves\data'
data_path = r'data\data.csv'



if __name__ == '__main__':

    #参数区
    epochs = 3
    learn_rate = 1e-3
    batch_size = 64
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_workers = 0



    data_df = pd.read_csv(data_path)

    train_data, test_data = train_test_split(
        data_df, 
        test_size = 0.2, 
        stratify = data_df['label'], 
        random_state = 42
    )

    # 模型、残差块、优化器、损失函数、数据块
    model = ResNet34(block = BasicBlock, block_num = [3, 4, 6, 3], num_classes = 176).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr = learn_rate, weight_decay = 1e-3)

    loss = nn.CrossEntropyLoss(label_smoothing = 0.1).to(device)

    train_dataset = dataset(train_data, root_path, idx_class_list, train_transform)

    test_dataset = dataset(test_data, root_path, idx_class_list, test_transform)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)

    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    for epoch in range(epochs):

        model.train()
        train_loss_sum = 0.0
        train_batches = 0

        for feature, true_label in train_dataloader:
            feature = feature.to(device)
            true_label = true_label.to(device)

            predict_label = model(feature)
            l = loss(predict_label, true_label)

            optimizer.zero_grad()
            l.backward()
            optimizer.step()

            train_loss_sum += l.item()
            train_batches += 1

        model.eval()
        test_loss_sum = 0.0
        test_batches = 0

        with torch.no_grad():
            for feature, true_label in test_dataloader:
                feature = feature.to(device)
                true_label = true_label.to(device)

                predict_label = model(feature)
                l = loss(predict_label, true_label)

                test_loss_sum += l.item()
                test_batches += 1

        train_loss = train_loss_sum / train_batches
        test_loss = test_loss_sum / test_batches
        print(f'epoch {epoch+1}/{epochs}  train_loss: {train_loss:.4f}  test_loss: {test_loss:.4f}')

print('-' * 20, 'end', '-' * 20)






