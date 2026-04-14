import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

# ========== ФИЗИЧЕСКИЕ ПАРАМЕТРЫ ==========
E = 2.1e5        # МПа (модуль упругости стали)
alpha = 1.18e-5  # 1/°C (коэффициент линейного расширения)
F = 7745         # мм² (площадь сечения рельса Р65)
K = E * F * alpha / 1000  # кН/°C (коэффициент жесткости)

# ========== ГЕНЕРАЦИЯ СИНТЕТИЧЕСКИХ ДАННЫХ ==========
np.random.seed(42)
n_samples = 10000

# Температура закрепления (фактическая, неизвестная)
t_z_true = np.random.uniform(-30, 30, n_samples)

# Текущая температура рельса
t_p = np.random.uniform(-40, 50, n_samples)

# Истинные напряжения по формуле термоупругости
P_true = K * (t_p - t_z_true)

# ========== НЕЛИНЕЙНЫЙ ШУМ ==========
# 1. Гистерезис балласта
hysteresis = 0.08 * np.sign(t_p - t_z_true) * np.abs(t_p - t_z_true)**0.5

# 2. Инструментальная погрешность
sensor_noise = np.random.normal(0, 2.5, n_samples)

# 3. Выбросы (2% данных)
outliers = np.random.choice([0, 1], size=n_samples, p=[0.98, 0.02])
outlier_noise = outliers * np.random.normal(0, 25, n_samples)

# Итоговые "измеренные" напряжения
P_measured = P_true + hysteresis + sensor_noise + outlier_noise

# ========== ПОДГОТОВКА ДАННЫХ ==========
df = pd.DataFrame({
    't_p': t_p,
    'P_measured': P_measured,
    'dt_p_grad': np.gradient(t_p) * 100,  # Градиент температуры
    'hour': np.random.randint(0, 24, n_samples)  # Время суток
})

X = df[['t_p', 'P_measured', 'dt_p_grad', 'hour']]
y = t_z_true  # Целевая переменная

# Разделение на train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ========== ОБУЧЕНИЕ CATBOOST ==========
print("🚀 Обучение модели CatBoost...")
model = CatBoostRegressor(
    iterations=500,
    learning_rate=0.05,
    depth=6,
    l2_leaf_reg=3.0,
    loss_function='MAE',
    random_seed=42,
    verbose=100
)

model.fit(X_train, y_train, eval_set=(X_test, y_test))

# ========== ОЦЕНКА КАЧЕСТВА ==========
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
std_error = np.std(y_test - y_pred)
conf_interval = 1.96 * std_error  # 95% доверительный интервал

print("\n" + "="*50)
print("📊 РЕЗУЛЬТАТЫ МОДЕЛИ:")
print("="*50)
print(f"✅ MAE: {mae:.2f} °C")
print(f"✅ R²: {r2:.3f}")
print(f"✅ Точность (95% ДИ): ±{conf_interval:.2f} °C")
print("="*50)

# ========== ГРАФИК ==========
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5, s=10, c='#1f77b4', label='Тестовая выборка')

# Линия идеального совпадения
lims = [min(y_test.min(), y_pred.min()) - 2, 
        max(y_test.max(), y_pred.max()) + 2]
plt.plot(lims, lims, 'r--', lw=2, label='Идеальное совпадение')

plt.xlabel('Фактическая температура закрепления, °C', fontsize=12)
plt.ylabel('Предсказанная температура закрепления, °C', fontsize=12)
plt.title(f'CatBoost: восстановление $t_z$\nMAE = {mae:.2f}°C | R² = {r2:.3f}', 
          fontsize=13, pad=20)
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(lims)
plt.ylim(lims)
plt.tight_layout()

# Сохранение графика
plt.savefig('tz_prediction_result.png', dpi=300)
print("\n📊 График сохранён: tz_prediction_result.png")
plt.show()

# ========== СОХРАНЕНИЕ МОДЕЛИ ==========
model.save_model('tz_verification_model.cbm')
print("💾 Модель сохранена: tz_verification_model.cbm")

# ========== СТАТИСТИКА ==========
print("\n📈 СТАТИСТИКА ДАННЫХ:")
print(f"   Всего измерений: {n_samples}")
print(f"   Обучающая выборка: {len(X_train)}")
print(f"   Тестовая выборка: {len(X_test)}")
print(f"   Диапазон t_z: [{t_z_true.min():.1f}, {t_z_true.max():.1f}] °C")
print(f"   Диапазон t_p: [{t_p.min():.1f}, {t_p.max():.1f}] °C")