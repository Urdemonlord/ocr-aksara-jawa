import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon
import seaborn as sns
from matplotlib.patches import ConnectionPatch

# Set style
plt.style.use('ggplot')
sns.set_style("whitegrid")

# 1. Visualisasi Arsitektur Model YOLOv8
def visualize_model_architecture():
    fig, ax = plt.subplots(figsize=(12, 16))
    
    # Background
    ax.add_patch(Rectangle((0, 0), 10, 24, facecolor='#f8f9fa', edgecolor='black', alpha=0.3))
    
    # Input layer
    ax.add_patch(Rectangle((3.5, 22), 3, 1, facecolor='#fd7e14', edgecolor='black'))
    ax.text(5, 22.5, 'INPUT IMAGE', ha='center', va='center', fontweight='bold')
    ax.text(5, 21.8, '[640×640×3]', ha='center', va='center', fontsize=8)
    
    # Arrow
    ax.add_patch(FancyArrowPatch((5, 22), (5, 21), arrowstyle='->', mutation_scale=20, linewidth=1, color='black'))
    
    # Fork into two paths
    ax.add_patch(FancyArrowPatch((5, 21), (2.5, 20), arrowstyle='->', mutation_scale=20, linewidth=1, color='black'))
    ax.add_patch(FancyArrowPatch((5, 21), (7.5, 20), arrowstyle='->', mutation_scale=20, linewidth=1, color='black'))
    
    # Backbone Network
    ax.add_patch(Rectangle((1, 19), 3, 1, facecolor='#4dabf7', edgecolor='black'))
    ax.text(2.5, 19.5, 'BACKBONE NETWORK', ha='center', va='center', fontweight='bold')
    ax.text(2.5, 19.2, '(Feature Extraction)', ha='center', va='center', fontsize=8)
    
    # Detection Head
    ax.add_patch(Rectangle((6, 19), 3, 1, facecolor='#4dabf7', edgecolor='black'))
    ax.text(7.5, 19.5, 'DETECTION HEAD', ha='center', va='center', fontweight='bold')
    ax.text(7.5, 19.2, '(Object Detection)', ha='center', va='center', fontsize=8)
    
    # Arrows
    ax.add_patch(FancyArrowPatch((2.5, 19), (2.5, 18), arrowstyle='->', mutation_scale=20, linewidth=1, color='black'))
    ax.add_patch(FancyArrowPatch((7.5, 19), (7.5, 18), arrowstyle='->', mutation_scale=20, linewidth=1, color='black'))
    
    # Backbone Details Box
    ax.add_patch(Rectangle((0.5, 7), 4, 11, facecolor='#e9ecef', edgecolor='black', alpha=0.7))
    
    # Backbone Components
    backbone_components = [
        "1. Conv Block\n[3×3, 32]",
        "2. Conv Block\n[3×3, 64]",
        "3. C2f Block\n[64 channels]",
        "4. Conv Block\n[3×3, 128]",
        "5. C2f Block (2)\n[128 channels]",
        "6. Conv Block\n[3×3, 256]",
        "7. C2f Block (2)\n[256 channels]",
        "8. Conv Block\n[3×3, 512]",
        "9. C2f Block\n[512 channels]",
        "10. SPPF Block\n[5×5, 512]"
    ]
    
    y_pos = 17
    for component in backbone_components:
        ax.add_patch(Rectangle((0.8, y_pos), 3.4, 0.8, facecolor='#a5d8ff', edgecolor='black', alpha=0.8))
        ax.text(2.5, y_pos + 0.4, component, ha='center', va='center', fontsize=8)
        y_pos -= 1
    
    # Detection Head Details Box
    ax.add_patch(Rectangle((5.5, 13), 4, 5, facecolor='#e9ecef', edgecolor='black', alpha=0.7))
    
    # Detection Head Components
    head_components = [
        "1. Feature Pyramid\n   Network (FPN)",
        "2. Path Aggregation\n   Network (PAN)",
        "3. Prediction\n   Layer:\n   - Box Regression\n   - Classification\n   - Object\n     Confidence"
    ]
    
    y_pos = 17
    for i, component in enumerate(head_components):
        ax.add_patch(Rectangle((5.8, y_pos), 3.4, 1 if i < 2 else 2, facecolor='#a5d8ff', edgecolor='black', alpha=0.8))
        ax.text(7.5, y_pos + 0.5, component, ha='center', va='center', fontsize=8)
        y_pos -= 1.2 if i < 2 else 2.2
    
    # Connection from Backbone to Head
    ax.add_patch(FancyArrowPatch((4, 14.5), (5.8, 14.5), arrowstyle='->', mutation_scale=20, linewidth=1, color='black', linestyle='--'))
    
    # Output Arrow
    ax.add_patch(FancyArrowPatch((7.5, 13), (7.5, 12), arrowstyle='->', mutation_scale=20, linewidth=1, color='black'))
    
    # Output Box
    ax.add_patch(Rectangle((6, 10.5), 3, 1.5, facecolor='#20c997', edgecolor='black'))
    ax.text(7.5, 11.5, 'OUTPUT DETECTION', ha='center', va='center', fontweight='bold')
    ax.text(7.5, 11, '- Bounding Boxes', ha='center', va='center', fontsize=8)
    ax.text(7.5, 10.7, '- Class Probabilities (20 classes)', ha='center', va='center', fontsize=8)
    ax.text(7.5, 10.4, '- Confidence Scores', ha='center', va='center', fontsize=8)
    
    # Set plot properties
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 24)
    ax.set_aspect('equal')
    ax.axis('off')
    plt.title('YOLOv8 Architecture for Javanese Character OCR', fontsize=14, pad=20)
    
    plt.tight_layout()
    plt.savefig('yolov8_architecture.png', dpi=300, bbox_inches='tight')
    plt.close()

# 2. Visualisasi Arsitektur Aplikasi OCR
def visualize_app_architecture():
    fig, ax = plt.subplots(figsize=(14, 16))
    
    # Client Side Box
    client_box = Rectangle((1, 10), 12, 8, facecolor='#e3fafc', edgecolor='#1098ad', linewidth=2, alpha=0.8)
    ax.add_patch(client_box)
    ax.text(7, 17.5, 'CLIENT SIDE', fontsize=14, fontweight='bold', ha='center')
    
    # Server Side Box
    server_box = Rectangle((1, 1), 12, 8, facecolor='#e7f5ff', edgecolor='#1c7ed6', linewidth=2, alpha=0.8)
    ax.add_patch(server_box)
    ax.text(7, 8.5, 'SERVER SIDE', fontsize=14, fontweight='bold', ha='center')
    
    # Client components
    client_components = [
        {"name": "GRADIO WEB UI", "x": 4, "y": 15, "color": "#f8a5c2"},
        {"name": "IMAGE PROCESSING", "x": 10, "y": 15, "color": "#f8a5c2"},
        {"name": "USER INPUT\n(Image Upload)", "x": 4, "y": 12, "color": "#c5f6fa"},
        {"name": "RESULT DISPLAY\n(Annotated Image)", "x": 10, "y": 12, "color": "#c5f6fa"}
    ]
    
    # Server components
    server_components = [
        {"name": "YOLO DETECTION\nMODEL (best.pt)", "x": 4, "y": 6, "color": "#ffd8a8"},
        {"name": "CLASSIFICATION", "x": 10, "y": 6, "color": "#ffd8a8"},
        {"name": "TRANSLITERATION\n(Jawa to Latin)", "x": 4, "y": 3, "color": "#d8f5a2"},
        {"name": "POST-PROCESSING", "x": 10, "y": 3, "color": "#d8f5a2"}
    ]
    
    # Draw client components
    for comp in client_components:
        ax.add_patch(Rectangle((comp["x"]-2, comp["y"]-0.75), 4, 1.5, facecolor=comp["color"], edgecolor='black', alpha=0.8))
        ax.text(comp["x"], comp["y"], comp["name"], ha='center', va='center', fontweight='bold')
    
    # Draw server components
    for comp in server_components:
        ax.add_patch(Rectangle((comp["x"]-2, comp["y"]-0.75), 4, 1.5, facecolor=comp["color"], edgecolor='black', alpha=0.8))
        ax.text(comp["x"], comp["y"], comp["name"], ha='center', va='center', fontweight='bold')
    
    # Client side arrows
    ax.add_patch(FancyArrowPatch((4, 14.25), (4, 12.75), arrowstyle='<->', mutation_scale=15, linewidth=1.5))
    ax.add_patch(FancyArrowPatch((10, 14.25), (10, 12.75), arrowstyle='<->', mutation_scale=15, linewidth=1.5))
    ax.add_patch(FancyArrowPatch((5.5, 15), (8.5, 15), arrowstyle='<->', mutation_scale=15, linewidth=1.5))
    
    # Server side arrows
    ax.add_patch(FancyArrowPatch((6, 6), (8, 6), arrowstyle='->', mutation_scale=15, linewidth=1.5))
    ax.add_patch(FancyArrowPatch((10, 5.25), (10, 3.75), arrowstyle='->', mutation_scale=15, linewidth=1.5))
    ax.add_patch(FancyArrowPatch((8, 3), (6, 3), arrowstyle='<-', mutation_scale=15, linewidth=1.5))
    
    # Connection between client and server
    ax.add_patch(FancyArrowPatch((7, 10), (7, 9), arrowstyle='->', mutation_scale=20, linewidth=2))
    
    # Set plot properties
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 19)
    ax.set_aspect('equal')
    ax.axis('off')
    plt.title('OCR Aksara Jawa Application Architecture', fontsize=16, pad=20)
    
    plt.tight_layout()
    plt.savefig('ocr_app_architecture.png', dpi=300, bbox_inches='tight')
    plt.close()

# 3. Visualisasi Alur Kerja OCR
def visualize_ocr_workflow():
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Define steps
    steps = [
        "Input Image",
        "Character Detection",
        "Character Recognition",
        "Transliteration",
        "Annotated Output"
    ]
    
    # Define example images for each step (would be placeholder rectangles)
    for i, step in enumerate(steps):
        x = 2 + i * 2.5
        # Image placeholder
        ax.add_patch(Rectangle((x-1, 4), 2, 2, facecolor='#f1f3f5', edgecolor='black'))
        
        # Add icon or symbol representation
        if i == 0:
            ax.text(x, 5, "🖼️", fontsize=24, ha='center', va='center')
        elif i == 1:
            ax.text(x, 5, "🔍", fontsize=24, ha='center', va='center')
        elif i == 2:
            ax.text(x, 5, "🔠", fontsize=24, ha='center', va='center')
        elif i == 3:
            ax.text(x, 5, "🔄", fontsize=24, ha='center', va='center')
        elif i == 4:
            ax.text(x, 5, "📝", fontsize=24, ha='center', va='center')
        
        # Step label
        ax.text(x, 3.5, step, fontsize=12, ha='center', va='center', fontweight='bold')
        
        # Description
        descriptions = [
            "Upload image with\nJavanese script",
            "Detect characters with\nYOLOv8 model",
            "Classify each\ndetected character",
            "Convert to Latin\nscript",
            "Display annotated\nimage and text"
        ]
        ax.text(x, 2.5, descriptions[i], fontsize=10, ha='center', va='center')
        
        # Connect with arrows
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x+1, 5), (x+1.5, 5), arrowstyle='->', mutation_scale=15, linewidth=1.5))
    
    # Set plot properties
    ax.set_xlim(0, 14)
    ax.set_ylim(1, 7)
    ax.set_aspect('auto')
    ax.axis('off')
    plt.title('OCR Aksara Jawa Workflow', fontsize=16, pad=20)
    
    plt.tight_layout()
    plt.savefig('ocr_workflow.png', dpi=300, bbox_inches='tight')
    plt.close()

# 4. Visualisasi Performa Model
def visualize_model_performance():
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
    plt.close()

    # Heatmap untuk performa per karakter
    plt.figure(figsize=(15, 10))
    metrics_data = np.array([precision, recall, map50, map50_95])
    sns.heatmap(metrics_data, annot=True, fmt='.3f', cmap='YlGnBu',
                xticklabels=characters, yticklabels=['Precision', 'Recall', 'mAP50', 'mAP50-95'])
    plt.title('Heatmap Performa Model YOLOv8 untuk Deteksi Aksara Jawa')
    plt.tight_layout()
    plt.savefig('aksara_jawa_metrics_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Radar chart untuk performa keseluruhan model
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
    plt.close()

# Run all visualizations
if __name__ == "__main__":
    print("Creating visualizations...")
    visualize_model_architecture()
    visualize_app_architecture()
    visualize_ocr_workflow()
    visualize_model_performance()
    print("Done! All visualizations saved as PNG files.")