import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import sys
import io
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from urllib.request import urlopen
import warnings
warnings.filterwarnings('ignore')

# 解决控制台输出中文乱码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# 设置中文显示
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 加载波士顿房价数据集
def load_boston():
    """从官方网站加载波士顿房价数据集"""
    url = "http://lib.stat.cmu.edu/datasets/boston"
    # 关键：指定编码为latin-1，避免特殊字符解析错误
    raw_df = pd.read_csv(url, sep="\s+", skiprows=22, header=None, encoding='latin-1')
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]
    feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 
                     'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']
    return pd.DataFrame(data, columns=feature_names), pd.Series(target, name='PRICE')

# 加载数据
X, y = load_boston()
print("数据集形状:", X.shape)
print("特征名称:", X.columns.tolist())
print("前5行数据:\n", X.head())
print("目标值描述统计:\n", y.describe())

# 2. 数据划分：训练集80%，测试集20%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"训练集大小: {X_train.shape[0]}, 测试集大小: {X_test.shape[0]}")

# 3. 模型训练与评估
def train_and_evaluate(random_state=0):
    """训练线性回归模型并评估性能"""
    # 划分数据
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    
    # 初始化模型
    model = LinearRegression()
    
    # 训练模型并记录时间
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    # 预测
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # 计算评价指标
    metrics = {
        'train_mse': mean_squared_error(y_train, y_pred_train),
        'test_mse': mean_squared_error(y_test, y_pred_test),
        'train_mae': mean_absolute_error(y_train, y_pred_train),
        'test_mae': mean_absolute_error(y_test, y_pred_test),
        'train_r2': r2_score(y_train, y_pred_train),
        'test_r2': r2_score(y_test, y_pred_test),
        'train_time': train_time
    }
    
    return model, X_test, y_test, y_pred_test, metrics

# 使用默认random_state=42训练模型
model, X_test, y_test, y_pred, base_metrics = train_and_evaluate(42)

# 4. 输出评价指标
print("\n===== 模型评价指标 =====")
print(f"训练时间: {base_metrics['train_time']:.6f} 秒")
print(f"训练集均方误差(MSE): {base_metrics['train_mse']:.4f}")
print(f"测试集均方误差(MSE): {base_metrics['test_mse']:.4f}")
print(f"训练集平均绝对误差(MAE): {base_metrics['train_mae']:.4f}")
print(f"测试集平均绝对误差(MAE): {base_metrics['test_mae']:.4f}")
print(f"训练集R²分数: {base_metrics['train_r2']:.4f}")
print(f"测试集R²分数: {base_metrics['test_r2']:.4f}")

# 5. 对比不同random_state的影响
random_states = [10, 20, 30, 42, 50, 60, 70]
results = []

for rs in random_states:
    _, _, _, _, metrics = train_and_evaluate(rs)
    results.append({
        'random_state': rs,
        'test_mse': metrics['test_mse'],
        'test_r2': metrics['test_r2']
    })

# 显示不同random_state的结果对比
print("\n===== 不同random_state对结果的影响 =====")
rs_df = pd.DataFrame(results)
print(rs_df)

# 6. 绘制房价预测值与真实值的对比图
plt.figure(figsize=(12, 6))

# 散点图对比
plt.subplot(1, 2, 1)
plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.xlabel('真实房价')
plt.ylabel('预测房价')
plt.title('真实值 vs 预测值')

# 残差图
plt.subplot(1, 2, 2)
residuals = y_test - y_pred
plt.scatter(y_pred, residuals, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('预测房价')
plt.ylabel('残差')
plt.title('残差图')

plt.tight_layout()
plt.show()

# 7. 绘制不同random_state下的MSE对比图
plt.figure(figsize=(10, 6))
plt.bar(rs_df['random_state'].astype(str), rs_df['test_mse'])
plt.xlabel('random_state')
plt.ylabel('测试集均方误差(MSE)')
plt.title('不同random_state对测试集MSE的影响')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# 8. 输出特征重要性
coefficients = pd.DataFrame({
    '特征': X.columns,
    '系数': model.coef_
})
coefficients = coefficients.sort_values(by='系数', ascending=False)
print("\n===== 特征重要性（系数） =====")
print(coefficients)

# 绘制特征重要性条形图
plt.figure(figsize=(12, 6))
plt.bar(coefficients['特征'], coefficients['系数'])
plt.xticks(rotation=45)
plt.xlabel('特征')
plt.ylabel('系数值')
plt.title('各特征对房价的影响（系数）')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()