from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
import pandas as pd
import argparse
from torch.utils.data import DataLoader, random_split, TensorDataset
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.optim.lr_scheduler import StepLR
import matplotlib.pyplot as plt
import numpy as np
from torch.nn import init

def deal_with_features(df:pd.DataFrame):
    categorical_features = ['Chest pain type', 'Slope of ST', 'EKG results', 'Thallium']
    num_features = ['Age', 'BP', 'Cholesterol', 'Max HR', 'ST depression']
    other_features = ['Sex', 'FBS over 120', 'Exercise angina', 'Number of vessels fluro']
    
    columnTransformer = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_features),
            ('cat', OneHotEncoder(drop='first'), categorical_features),
            ('other', 'passthrough', other_features)
        ]
    )
    
    df = columnTransformer.fit_transform(df)
    return df

def train_val_test_loader(train_datas, train_labels, test_datas, val_split=0.2, batch_size=128):
    val_size = int(len(train_datas)*val_split)
    train_size = len(train_datas) - val_size
    
    train_datasets ,val_datasets = random_split(TensorDataset(train_datas, train_labels),[train_size, val_size])
    
    train_loader = DataLoader(dataset=train_datasets, batch_size=batch_size,shuffle=True)
    
    val_loader = DataLoader(dataset=val_datasets, batch_size=batch_size)
    
    test_loader = DataLoader(dataset=TensorDataset(test_datas), batch_size=batch_size)
    
    return train_loader, val_loader, test_loader

class Net(nn.Module):
    def __init__(self, input_size, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        self.init_weights()
        
    def forward(self, x):
        return self.net(x)
        
    def init_weights(self):
        """专业级参数初始化策略"""
        for module in self.net:
            if isinstance(module, nn.Linear):
                # 1. 权重初始化：He/Kaiming正态分布（适配LeakyReLU）
                init.kaiming_normal_(
                    module.weight, 
                    mode='fan_in', 
                    nonlinearity='leaky_relu',
                    a=0.1  # 匹配LeakyReLU的负斜率
                )
                
                # 2. 偏置初始化：零初始化
                if module.bias is not None:
                    init.zeros_(module.bias)
                    
            elif isinstance(module, nn.BatchNorm1d):
                # 3. 批归一化层初始化
                init.ones_(module.weight)  # gamma初始化为1
                init.zeros_(module.bias)   # beta初始化为0
                

def train(input_size: int, dropout: float, num_epochs: int, patience: int,
          train_loader: DataLoader, val_loader: DataLoader):
    # 初始化模型和设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(input_size=input_size, dropout=dropout).to(device)
    
    # 初始化跟踪变量
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_acc = 0.0
    best_val_loss = float('inf')
    epochs_no_improve = 0  # 早停计数器
    
    # 训练配置
    criterion = nn.BCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, betas=(0.9, 0.999), weight_decay=1e-5)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)
    
    for epoch in range(num_epochs):
        # ========== 训练阶段 ==========
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        train_progress = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]', leave=False)
        for x, y in train_progress:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # 更新统计
            running_loss += loss.item() * x.size(0)
            predicted = (outputs > 0.5).float()
            correct_train += (predicted == y).sum().item()
            total_train += y.size(0)
            
            # 更新进度条
            train_progress.set_postfix({
                'loss': loss.item(),
                'acc': (predicted == y).float().mean().item()
            })
        
        # 计算训练指标
        epoch_train_loss = running_loss / total_train
        epoch_train_acc = correct_train / total_train
        train_losses.append(epoch_train_loss)
        train_accs.append(epoch_train_acc)
        
        # ========== 验证阶段 ==========
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            val_progress = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]', leave=False)
            for x, y in val_progress:
                x, y = x.to(device), y.to(device)
                
                outputs = model(x)
                loss = criterion(outputs, y)
                
                # 更新统计
                running_val_loss += loss.item() * x.size(0)
                predicted = (outputs > 0.5).float()
                correct_val += (predicted == y).sum().item()
                total_val += y.size(0)
                
                # 更新进度条
                val_progress.set_postfix(loss=loss.item())
        
        # 计算验证指标
        epoch_val_loss = running_val_loss / total_val
        epoch_val_acc = correct_val / total_val
        val_losses.append(epoch_val_loss)
        val_accs.append(epoch_val_acc)
        
        # ========== 日志和模型保存 ==========
        print(f"\nEpoch {epoch+1}/{num_epochs}: "
              f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f}")
        
        # 保存最佳准确率模型
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), 'best_acc_model.pth')
            print(f"✅ 新最佳准确率模型: {best_val_acc:.4f}")
        
        # 保存最佳损失模型 & 早停判断
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), 'best_loss_model.pth')
            print(f"✅ 新最佳损失模型: {best_val_loss:.4f}")
        else:
            epochs_no_improve += 1
            print(f"⏳ 无改进: {epochs_no_improve}/{patience}")
        
        # 学习率调整
        scheduler.step()
        
        # 早停检查
        if epochs_no_improve >= patience:
            print(f"🛑 早停! 连续 {patience} 轮无改进")
            break
    
    print(f"训练完成! 最佳验证准确率: {best_val_acc:.4f}, 最佳验证损失: {best_val_loss:.4f}")
    return (model, {
        'train_loss': train_losses,
        'val_loss': val_losses,
        'train_acc': train_accs,
        'val_acc': val_accs,
        'best_acc': best_val_acc,
        'best_loss': best_val_loss
    })
    
def plot_training_metrics(history):
    """
    绘制训练过程中的损失和准确率曲线，并标记最佳点
    
    参数:
        history: 包含训练历史的字典，应有以下键:
            'train_loss': 训练损失列表
            'val_loss': 验证损失列表
            'train_acc': 训练准确率列表
            'val_acc': 验证准确率列表
            'best_acc': 最佳验证准确率
            'best_loss': 最佳验证损失
    """
    # 创建图表布局
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 6))
    fig.suptitle('Training Metrics Analysis', fontsize=16, fontweight='bold')

    # ---------------------- 处理训练轮次 ----------------------
    epochs = range(1, len(history['train_loss']) + 1)

    # ---------------------- 1. 损失曲线（Loss Curve） ----------------------
    # 绘制训练/验证损失曲线
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)

    # 标记最佳验证损失点（优化样式）
    best_loss_epoch = np.argmin(history['val_loss']) + 1  # epoch从1开始
    best_loss_value = min(history['val_loss'])
    ax1.scatter(
        best_loss_epoch, best_loss_value, 
        s=120, c='gold', marker='*', edgecolor='black', zorder=10, 
        label=f'Epoch {best_loss_epoch}'  # 图例仅显示轮次，数值由annotate补充
    )

    # 绘制垂直虚线（浅灰色，降低视觉权重）
    ax1.axvline(
        x=best_loss_epoch, 
        color='#666', linestyle='--', alpha=0.7
    )

    # 优化标注（箭头+文字排版）
    ax1.annotate(
        f'Epoch: {best_loss_epoch}\nLoss: {best_loss_value:.4f}',
        xy=(best_loss_epoch, best_loss_value),  # 箭头指向星标中心
        xytext=(best_loss_epoch + 0.5, best_loss_value + 0.02),  # 文字位置（紧凑偏移）
        arrowprops=dict(
            facecolor='#444',  # 深灰色箭头，与整体风格统一
            shrink=0.1,        # 箭头两端收缩，避免“顶”在点上
            width=0.8,         # 箭杆宽度（纤细）
            headwidth=10,      # 箭头头部宽度（适中）
            headlength=6       # 箭头头部长度（自然）
        ),
        fontsize=9,            # 文字缩小，更精致
        va='bottom', ha='left',# 文字底部左对齐，与箭头方向一致
        color='#444'           # 文字颜色与箭头统一
    )

    # 子图美化
    ax1.set_title('Loss Curve', fontsize=14)
    ax1.set_xlabel('Epochs', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend(loc='upper right')

    # ---------------------- 2. 准确率曲线（Accuracy Curve） ----------------------
    # 绘制训练/验证准确率曲线
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)

    # 标记最佳验证准确率点（优化样式）
    best_acc_epoch = np.argmax(history['val_acc']) + 1  # epoch从1开始
    best_acc_value = max(history['val_acc'])
    ax2.scatter(
        best_acc_epoch, best_acc_value, 
        s=120, c='limegreen', marker='*', edgecolor='black', zorder=10, 
        label=f'Epoch {best_acc_epoch}'
    )

    # 绘制垂直虚线（浅灰色）
    ax2.axvline(
        x=best_acc_epoch, 
        color='#666', linestyle='--', alpha=0.7
    )

    # 优化标注（箭头+文字排版）
    ax2.annotate(
        f'Epoch: {best_acc_epoch}\nAcc: {best_acc_value:.4f}',
        xy=(best_acc_epoch, best_acc_value),  # 箭头指向星标中心
        xytext=(best_acc_epoch + 0.5, best_acc_value - 0.1),  # 文字位置（适配准确率轴）
        arrowprops=dict(
            facecolor='#444',
            shrink=0.1,
            width=0.8,
            headwidth=10,
            headlength=6
        ),
        fontsize=9,
        va='top', ha='left',  # 文字顶部左对齐（因准确率值在上方）
        color='#444'
    )

    # 子图美化
    ax2.set_title('Accuracy Curve', fontsize=14)
    ax2.set_xlabel('Epochs', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_ylim(0, 1.05)  # 限制准确率轴范围（0-1）
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend(loc='lower right')

# ---------------------- 全局底部注释 ----------------------
    plt.figtext(
        0.5, 0.01, 
        f"Best Validation Accuracy: {best_acc_value:.4f} at Epoch {best_acc_epoch} | "
        f"Best Validation Loss: {best_loss_value:.4f} at Epoch {best_loss_epoch}",
        ha="center", fontsize=12, 
        bbox={"facecolor": "orange", "alpha": 0.3, "pad": 5}
    )

    # ---------------------- 调整布局与保存 ----------------------
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])  # 给suptitle预留空间
    plt.savefig('training_metrics.png', dpi=300, bbox_inches='tight')  # 高分辨率保存
    plt.show()

    # ---------------------- 打印最佳点信息 ----------------------
    print("\n" + "="*50)
    print(f"最佳验证准确率: {best_acc_value:.4f} (在第 {best_acc_epoch} 轮)")
    print(f"最佳验证损失: {best_loss_value:.4f} (在第 {best_loss_epoch} 轮)")
    print("="*50 + "\n")
    
def prediction(model:nn.Module, test_loader:torch.utils.data.DataLoader, model_save_path):
    model.load_state_dict(torch.load(model_save_path))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()  # 设置为评估模式
    model.to(device)
    all_probs = []
    
    with torch.no_grad():  # 禁用梯度计算
        for inputs in test_loader:
            inputs = inputs[0].to(device)
            
            # 前向传播获取原始输出
            outputs = model(inputs)
            
            
            # 处理不同形状的输出
            if outputs.dim() == 2 and outputs.shape[1] == 1:  # (batch_size, 1)
                probs = outputs.squeeze(-1).cpu().numpy()  # 压缩最后一个维度
            elif outputs.dim() == 1:  # (batch_size,)
                probs = outputs.cpu().numpy()
                
            all_probs.extend(probs)
    
    return all_probs

def main():
    parser = argparse.ArgumentParser(description='Predicting Heart Disease for Machine Translation')
    
    # 数据集路径
    parser.add_argument('--train_path', default='data/train.csv', help='训练集路径')
    parser.add_argument('--test_path', default='data/test.csv', help='测试集路径')
    
    # 数据加载器参数
    parser.add_argument('--batch_size', type=int, default=256, help='加载器的批量大小')
    parser.add_argument('--val_split', type=float, default=0.2, help='验证集的占比')
    
    # model参数
    parser.add_argument('--dropout', type=float, default=0.5)
    
    # 训练参数
    parser.add_argument('--num_epochs', type=int, default=15)
    parser.add_argument('--patience', type=int, default=5, help='早停阈值')
    
    args = parser.parse_args()
    
    train_path = args.train_path
    test_path = args.test_path
    
    batch_size = args.batch_size
    val_split = args.val_split
    dropout = args.dropout
    num_epochs = args.num_epochs
    patience = args.patience

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    train_labels = train_df['Heart Disease'].map({'Absence':0, 'Presence':1})
    test_id = test_df['id']
    train_size = train_labels.size
    
    train_df = train_df.drop(columns=['Heart Disease'])
    all_df = pd.concat([train_df, test_df], axis=0).reindex()
    all_df = all_df.drop(columns=['id'])
    
    all_df = deal_with_features(all_df)
    
    train_datas = torch.tensor(all_df[:train_size], dtype=torch.float32)
    test_datas = torch.tensor(all_df[train_size:], dtype=torch.float32)
    train_labels = torch.tensor(train_labels, dtype=torch.float32).reshape(-1, 1) 
    
    input_size = train_datas.shape[1]
    
    train_loader, val_loader, test_loader = train_val_test_loader(
        train_datas=train_datas,
        train_labels=train_labels,
        test_datas=test_datas,
        val_split=val_split,
        batch_size=batch_size
    )
    
    model, histroy = train(
        input_size=input_size,
        dropout=dropout,
        num_epochs=num_epochs,
        train_loader=train_loader,
        val_loader=val_loader,
        patience=patience
    )
    
    plot_training_metrics(history=histroy, )

    prob = prediction(model, test_loader, 'best_loss_model.pth')
    
    submission_df = pd.DataFrame({
        'id': test_id,
        'Heart Disease': prob
    })
    submission_df.to_csv('submission_nn.csv', index=False)
    print("预测结果已保存到 submission_nn.csv")
    

if __name__ == '__main__':
    
    main()