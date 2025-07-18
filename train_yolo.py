from ultralytics import YOLO
import os
import yaml
import shutil
import logging
from datetime import datetime
import argparse

# ===== SETUP LOGGING =====
def setup_logging():
    """Setup logging configuration"""
    os.makedirs('logs', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(f'logs/yolo_training_{timestamp}.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging()

def prepare_dataset(dataset_path="javanese_dataset"):
    """
    Memastikan dataset dalam format yang benar untuk training YOLO
    """
    logger.info(f"Menyiapkan dataset dari {dataset_path}")
    
    # Cek keberadaan file YAML konfigurasi dataset
    yaml_path = os.path.join(dataset_path, "hanacaraka.yaml")
    if not os.path.exists(yaml_path):
        logger.error(f"File konfigurasi YAML tidak ditemukan di {yaml_path}")
        return False
    
    # Baca file YAML
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    
    # Cek struktur file YAML
    required_keys = ['names', 'nc', 'train', 'val']
    for key in required_keys:
        if key not in data:
            logger.warning(f"Kunci '{key}' tidak ditemukan dalam file YAML")
            
            # Tambahkan kunci yang diperlukan jika tidak ada
            if key == 'names':
                # Coba cari dari classes.txt
                classes_path = os.path.join(dataset_path, 'classes.txt')
                if os.path.exists(classes_path):
                    with open(classes_path, 'r') as f:
                        class_names = [line.strip() for line in f.readlines()]
                    data['names'] = class_names
                    logger.info(f"Menambahkan {len(class_names)} kelas dari classes.txt")
                else:
                    logger.error("File classes.txt tidak ditemukan")
                    return False
            
            elif key == 'nc':
                if 'names' in data:
                    data['nc'] = len(data['names'])
                    logger.info(f"Setting nc = {data['nc']}")
            
            elif key == 'train':
                # Cari path untuk training set
                train_path = os.path.join(dataset_path, 'images', 'train')
                if os.path.exists(train_path):
                    data['train'] = train_path
                    logger.info(f"Setting train path = {train_path}")
                else:
                    logger.error(f"Folder training images tidak ditemukan di {train_path}")
                    return False
            
            elif key == 'val':
                # Cari path untuk validation set
                val_path = os.path.join(dataset_path, 'images', 'val')
                if os.path.exists(val_path):
                    data['val'] = val_path
                    logger.info(f"Setting val path = {val_path}")
                else:
                    # Jika tidak ada folder val, gunakan folder train
                    data['val'] = data.get('train', '')
                    logger.warning("Folder validation tidak ditemukan, menggunakan folder train")
    
    # Update file YAML
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f)
    
    logger.info(f"Dataset berhasil disiapkan. YAML file tersimpan di {yaml_path}")
    return True

def train_yolo(config):
    """
    Melatih model YOLOv8 dengan dataset aksara Jawa
    """
    # Menyiapkan dataset
    if not prepare_dataset(config.dataset_path):
        logger.error("Gagal menyiapkan dataset. Training dihentikan.")
        return
    
    # Path ke file YAML dataset
    yaml_path = os.path.join(config.dataset_path, "hanacaraka.yaml")
    
    try:
        # Pilih model berdasarkan ukuran yang dipilih
        if config.model_size == 'nano':
            model = YOLO('yolov8n.pt')
        elif config.model_size == 'small':
            model = YOLO('yolov8s.pt')
        elif config.model_size == 'medium':
            model = YOLO('yolov8m.pt')
        elif config.model_size == 'large':
            model = YOLO('yolov8l.pt')
        elif config.model_size == 'xlarge':
            model = YOLO('yolov8x.pt')
        else:
            logger.warning(f"Ukuran model '{config.model_size}' tidak valid. Menggunakan yolov8n.pt")
            model = YOLO('yolov8n.pt')
        
        logger.info(f"Model dasar dipilih: {config.model_size}")
        
        # Latih model
        logger.info("Memulai training model...")
        model.train(
            data=yaml_path,
            epochs=config.epochs,
            imgsz=config.img_size,
            batch=config.batch_size,
            project=config.project_name,
            name=config.run_name,
            device=config.device,
            patience=config.patience,  # Early stopping patience
            pretrained=True,
            optimizer=config.optimizer,
            lr0=config.learning_rate,
            plots=True,
            save=True
        )
        
        # Path ke model hasil training
        run_dir = os.path.join(config.project_name, config.run_name)
        weights_dir = os.path.join(run_dir, 'weights')
        best_model_path = os.path.join(weights_dir, 'best.pt')
        
        # Cek hasil training
        if os.path.exists(best_model_path):
            # Salin model terbaik ke root directory untuk kemudahan akses
            shutil.copy(best_model_path, 'best_model.pt')
            logger.info(f"Model terbaik disimpan di best_model.pt")
            
            # Validasi model
            logger.info("Mengevaluasi model terhadap validation set...")
            results = model.val(data=yaml_path)
            
            metrics = results.results_dict
            logger.info(f"Precision: {metrics.get('metrics/precision(B)', 0):.4f}")
            logger.info(f"Recall: {metrics.get('metrics/recall(B)', 0):.4f}")
            logger.info(f"mAP50: {metrics.get('metrics/mAP50(B)', 0):.4f}")
            logger.info(f"mAP50-95: {metrics.get('metrics/mAP50-95(B)', 0):.4f}")
            
            return True
        else:
            logger.error(f"Model hasil training tidak ditemukan di {best_model_path}")
            return False
        
    except Exception as e:
        logger.error(f"Error saat training: {e}")
        return False

def main():
    """
    Fungsi utama untuk melatih model YOLOv8 untuk OCR aksara Jawa
    """
    parser = argparse.ArgumentParser(description='Latih model YOLOv8 untuk OCR aksara Jawa')
    
    # Hyperparameter training
    parser.add_argument('--dataset', type=str, default='javanese_dataset', help='Path ke dataset')
    parser.add_argument('--epochs', type=int, default=100, help='Jumlah epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Ukuran batch')
    parser.add_argument('--img-size', type=int, default=640, help='Ukuran gambar input')
    parser.add_argument('--model-size', type=str, default='small', choices=['nano', 'small', 'medium', 'large', 'xlarge'], 
                        help='Ukuran model YOLOv8 (nano, small, medium, large, xlarge)')
    parser.add_argument('--device', type=str, default='', help='Device untuk training (kosong untuk auto)')
    parser.add_argument('--patience', type=int, default=30, help='Early stopping patience')
    parser.add_argument('--project', type=str, default='runs/detect', help='Nama project')
    parser.add_argument('--name', type=str, default='aksara_jawa', help='Nama run')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--optimizer', type=str, default='SGD', choices=['SGD', 'Adam', 'AdamW', 'RMSProp'], 
                        help='Optimizer (SGD, Adam, AdamW, RMSProp)')
    
    args = parser.parse_args()
    
    # Konfigurasi training
    class Config:
        dataset_path = args.dataset
        epochs = args.epochs
        batch_size = args.batch_size
        img_size = args.img_size
        model_size = args.model_size
        device = args.device
        patience = args.patience
        project_name = args.project
        run_name = args.name
        learning_rate = args.lr
        optimizer = args.optimizer
    
    config = Config()
    
    # Tampilkan informasi konfigurasi
    logger.info("Konfigurasi Training YOLOv8:")
    logger.info(f"- Dataset: {config.dataset_path}")
    logger.info(f"- Epochs: {config.epochs}")
    logger.info(f"- Batch Size: {config.batch_size}")
    logger.info(f"- Image Size: {config.img_size}")
    logger.info(f"- Model Size: {config.model_size}")
    logger.info(f"- Device: {config.device if config.device else 'auto'}")
    logger.info(f"- Learning Rate: {config.learning_rate}")
    logger.info(f"- Optimizer: {config.optimizer}")
    
    # Mulai training
    result = train_yolo(config)
    if result:
        logger.info("Training berhasil diselesaikan!")
    else:
        logger.error("Training gagal!")

if __name__ == "__main__":
    main()
