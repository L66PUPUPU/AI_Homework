# 1. 导入必要库
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml  # 加载波士顿房价数据集
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler  # 特征标准化（梯度下降必需）
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error  # 计算MSE
import time  # 统计训练耗时
import sys
import io
import warnings
warnings.filterwarnings('ignore')
# 解决控制台输出中文乱码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 设置中文显示
#plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 2. 加载并预处理波士顿房价数据集
def load_boston_data():
    """加载波士顿房价数据集，处理为特征X和标签y"""
    # 加载数据集（替代旧版sklearn.datasets.load_boston()）
    boston = fetch_openml(name='boston', version=1, as_frame=True)
    X = boston.data.values  # 特征（共13个，如犯罪率、平均房间数等）
    y = boston.target.values.reshape(-1, 1)  # 标签（房价中位数，转为列向量）
    
    # 特征标准化（梯度下降对特征尺度敏感，消除量纲影响）
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 划分训练集（80%）和测试集（20%），固定random_state=42确保可复现；再后续实验中修改rs比较mes
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=100
    )
    print(f"训练集大小: {X_train.shape[0]}, 测试集大小: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test, scaler

# 3. 手动实现线性回归（基于梯度下降）
class ManualLinearRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        """
        初始化参数
        :param learning_rate: 学习率（步长），控制梯度下降更新幅度
        :param n_iterations: 迭代次数，控制训练轮数
        """
        self.lr = learning_rate
        self.n_iters = n_iterations
        self.w = None  # 权重（13个特征对应13个权重）
        self.b = None  # 偏置项（截距）
    
    def fit(self, X, y):
        """训练模型：通过梯度下降优化权重w和偏置b"""
        n_samples, n_features = X.shape  # n_samples=404（训练集样本数），n_features=13
        # 初始化权重（全0）和偏置（0）
        self.w = np.zeros((n_features, 1))
        self.b = 0
        
        # 梯度下降迭代
        for _ in range(self.n_iters):
            # 1. 计算预测值：y_pred = X*w + b
            y_pred = np.dot(X, self.w) + self.b
            
            # 2. 计算梯度（均方误差损失函数的梯度）
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))  # 权重梯度（13,1）
            db = (1 / n_samples) * np.sum(y_pred - y)  # 偏置梯度（标量）
            
            # 3. 更新参数（沿梯度负方向）
            self.w -= self.lr * dw
            self.b -= self.lr * db
    
    def predict(self, X):
        """预测：输入特征X，返回预测值y_pred"""
        return np.dot(X, self.w) + self.b

# 4. 计算MSE（均方误差）
def calculate_mse(y_true, y_pred):
    """
    手动计算MSE：MSE = (1/n) * Σ(y_true - y_pred)²
    :param y_true: 真实值
    :param y_pred: 预测值
    :return: MSE值
    """
    return np.mean((y_true - y_pred) ** 2)

# 5. 可视化：预测值与真实值对比图
def plot_pred_vs_true(y_test, y_pred_manual, y_pred_sklearn):
    """
    绘制测试集上的预测值与真实值对比（子图形式）
    :param y_test: 测试集真实值
    :param y_pred_manual: 手动实现模型的预测值
    :param y_pred_sklearn: sklearn模型的预测值
    """
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文显示问题
    plt.figure(figsize=(12, 5))
    
    # 子图1：手动实现模型
    plt.subplot(1, 2, 1)
    #plt.scatter(range(len(y_test)), y_test, color='blue', label='真实房价', alpha=0.6)#散点图可视化结果
    #plt.scatter(range(len(y_test)), y_pred_manual, color='red', label='预测房价', alpha=0.6)
    plt.plot(range(len(y_test)), y_test, color='blue', label="真实房价", alpha=0.6, marker='o', markersize=4)
    plt.plot(range(len(y_test)), y_pred_manual, color='red', label="预测房价", alpha=0.6, marker='o', markersize=4)
    plt.xlabel('测试集样本序号')
    plt.ylabel('房价（千美元）')
    plt.title('手动实现线性回归：预测值vs真实值')
    plt.legend()
    plt.grid(alpha=0.3)
    
    # 子图2：sklearn模型
    plt.subplot(1, 2, 2)
    #plt.scatter(range(len(y_test)), y_test, color='blue', label='真实房价', alpha=0.6)#散点图可视化结果
    #plt.scatter(range(len(y_test)), y_pred_sklearn, color='green', label='预测房价', alpha=0.6)
    plt.plot(range(len(y_test)), y_test, color='blue', label="真实房价", alpha=0.6, marker='o', markersize=4)
    plt.plot(range(len(y_test)), y_pred_sklearn, color='green', label="预测房价", alpha=0.6, marker='o', markersize=4)
    plt.xlabel('测试集样本序号')
    plt.ylabel('房价（千美元）')
    plt.title('sklearn线性回归：预测值vs真实值')
    plt.legend()
    plt.grid(alpha=0.3)
    
    plt.tight_layout()  # 调整子图间距
    plt.show()

# 6. 主函数：执行完整流程（加载数据→训练模型→评估→可视化）
if __name__ == "__main__":
    # 步骤1：加载并预处理数据
    X_train, X_test, y_train, y_test, scaler = load_boston_data()
    print(f"数据划分完成：")
    print(f"训练集：X_train.shape={X_train.shape}, y_train.shape={y_train.shape}")
    print(f"测试集：X_test.shape={X_test.shape}, y_test.shape={y_test.shape}\n")
    
    # 步骤2：手动实现线性回归训练与评估
    print("="*50)
    print("手动实现线性回归模型")
    print("="*50)
    manual_lr = ManualLinearRegression(learning_rate=0.01, n_iterations=1000)
    
    # 记录训练耗时
    start_time_manual = time.time()
    manual_lr.fit(X_train, y_train)  # 训练
    train_time_manual = time.time() - start_time_manual
    
    # 预测与评估
    y_pred_manual = manual_lr.predict(X_test)
    mse_manual = calculate_mse(y_test, y_pred_manual)  # 手动计算MSE
    # 也可使用sklearn的mean_squared_error验证：mse_manual = mean_squared_error(y_test, y_pred_manual)
    
    print(f"训练耗时：{train_time_manual:.4f} 秒")
    print(f"测试集MSE（均方误差）：{mse_manual:.4f}")
    print(f"最终模型参数：偏置b={manual_lr.b:.4f}，权重w前5个值={manual_lr.w[:5].T[0]}（共13个）\n")
    
    # 步骤3：sklearn库函数实现线性回归训练与评估
    print("="*50)
    print("sklearn线性回归模型")
    print("="*50)
    sklearn_lr = LinearRegression()
    
    # 记录训练耗时
    start_time_sklearn = time.time()
    sklearn_lr.fit(X_train, y_train)  # 训练
    train_time_sklearn = time.time() - start_time_sklearn
    
    # 预测与评估
    y_pred_sklearn = sklearn_lr.predict(X_test)
    mse_sklearn = mean_squared_error(y_test, y_pred_sklearn)  # sklearn计算MSE
    
    print(f"训练耗时：{train_time_sklearn:.4f} 秒")
    print(f"测试集MSE（均方误差）：{mse_sklearn:.4f}")
    print(f"最终模型参数：偏置b={sklearn_lr.intercept_[0]:.4f}，权重w前5个值={sklearn_lr.coef_[0][:5]}（共13个）\n")
    
    # 步骤4：可视化对比
    print("="*50)
    print("预测值与真实值对比图（见下方）")
    print("="*50)
    plot_pred_vs_true(y_test, y_pred_manual, y_pred_sklearn)