import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Data hasil training
characters = ['ba', 'ca', 'da', 'dha', 'ga', 'ha', 'ja', 'ka', 'la', 'ma', 
              'na', 'nga', 'nya', 'pa', 'ra', 'sa', 'ta', 'tha', 'wa', 'ya']

precision = [0.880, 0.852, 0.895, 0.903, 0.954, 0.960, 0.964, 0.902, 0.851, 0.980,
             0.820, 0.816, 0.916, 0.983, 0.959, 0.897, 0.858, 0.845, 0.958, 0.917]

recall = [0.825, 0.792, 0.843, 0.799, 0.967, 0.845, 0.912, 0.903, 0.690, 0.858,
          0.879, 0.816, 0.895, 0.892, 0.932, 0.887, 0.905, 0.885, 0.849, 0.895]

map50 = [0.918, 0.933, 0.940, 0.919, 0.987, 0.952, 0.981, 0.957, 0.886, 0.979,
         0.924, 0.910, 0.944, 0.979, 0.977, 0.956, 0.940, 0.933, 0.964, 0.962]

map50_95 = [0.697, 0.686, 0.693, 0.706, 0.726, 0.691, 0.745, 0.697, 0.642, 0.722,
            0.645, 0.654, 0.684, 0.670, 0.669, 0.709, 0.722, 0.664, 0.738, 0.746]

# Data rata-rata keseluruhan
overall_metrics = {
    'Precision': 0.905,
    'Recall': 0.863,
    'mAP50': 0.947,
    'mAP50-95': 0.695
}

# Set style
sns.set(style="whitegrid")
plt.figure(figsize=(15, 10))

# Grafik 1: Precision dan Recall untuk setiap karakter
plt.subplot(2, 1, 1)
x = np.arange(len(characters))
width = 0.35

plt.bar(x - width/2, precision, width, label='Precision', color='#3498db')
plt.bar(x + width/2, recall, width, label='Recall', color='#e74c3c')

plt.xlabel('Karakter Aksara Jawa')
plt.ylabel('Skor')
plt.title('Precision dan Recall untuk Setiap Karakter Aksara Jawa')
plt.xticks(x, characters, rotation=45)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)

# Garis rata-rata
plt.axhline(y=overall_metrics['Precision'], color='#3498db', linestyle='--', alpha=0.7)
plt.axhline(y=overall_metrics['Recall'], color='#e74c3c', linestyle='--', alpha=0.7)

# Grafik 2: mAP50 dan mAP50-95 untuk setiap karakter
plt.subplot(2, 1, 2)
plt.bar(x - width/2, map50, width, label='mAP50', color='#2ecc71')
plt.bar(x + width/2, map50_95, width, label='mAP50-95', color='#9b59b6')

plt.xlabel('Karakter Aksara Jawa')
plt.ylabel('Skor mAP')
plt.title('mAP50 dan mAP50-95 untuk Setiap Karakter Aksara Jawa')
plt.xticks(x, characters, rotation=45)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)

# Garis rata-rata
plt.axhline(y=overall_metrics['mAP50'], color='#2ecc71', linestyle='--', alpha=0.7)
plt.axhline(y=overall_metrics['mAP50-95'], color='#9b59b6', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig('aksara_jawa_model_metrics.png', dpi=300, bbox_inches='tight')

# Grafik 3: Heatmap untuk semua metrik
plt.figure(figsize=(15, 10))
metrics_data = np.array([precision, recall, map50, map50_95])
sns.heatmap(metrics_data, annot=True, fmt='.3f', cmap='YlGnBu',
            xticklabels=characters, yticklabels=['Precision', 'Recall', 'mAP50', 'mAP50-95'])
plt.title('Heatmap Performa Model YOLOv8 untuk Deteksi Aksara Jawa')
plt.tight_layout()
plt.savefig('aksara_jawa_metrics_heatmap.png', dpi=300, bbox_inches='tight')

# Grafik 4: Radar chart untuk melihat performa keseluruhan model
plt.figure(figsize=(10, 10))
categories = ['Precision', 'Recall', 'mAP50', 'mAP50-95']
values = [overall_metrics[cat] for cat in categories]

angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False).tolist()
values = values + [values[0]]  # Close the loop
angles = angles + [angles[0]]  # Close the loop
categories = categories + [categories[0]]  # Close the loop

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
ax.plot(angles, values, 'o-', linewidth=2, label='Overall Model Performance')
ax.fill(angles, values, alpha=0.25)
ax.set_thetagrids(np.degrees(angles[:-1]), categories[:-1])
ax.set_ylim(0, 1)
ax.grid(True)
plt.title('Overall Model Performance Metrics')
plt.savefig('aksara_jawa_radar_chart.png', dpi=300, bbox_inches='tight')

print("Grafik berhasil disimpan sebagai 'aksara_jawa_model_metrics.png', 'aksara_jawa_metrics_heatmap.png', dan 'aksara_jawa_radar_chart.png'")