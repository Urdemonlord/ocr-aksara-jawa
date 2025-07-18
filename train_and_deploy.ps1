#!/bin/bash
# train_and_deploy.ps1
# Script for training and deploying YOLO v8 model for Javanese OCR

# Define colors for output
$Green = @{ForegroundColor = 'Green'}
$Yellow = @{ForegroundColor = 'Yellow'}
$Red = @{ForegroundColor = 'Red'}
$Cyan = @{ForegroundColor = 'Cyan'}

# Print banner
Write-Host @Cyan "=================================================================="
Write-Host @Cyan "         YOLO v8 TRAINING FOR JAVANESE OCR - SETUP SCRIPT        "
Write-Host @Cyan "=================================================================="

# Check Python installation
Write-Host "Checking Python installation..." -NoNewline
$pythonVersion = python --version 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host @Red " FAILED"
    Write-Host @Red "Python is not installed or not in PATH. Please install Python 3.8 or newer."
    exit 1
}
Write-Host @Green " OK"
Write-Host "  - $pythonVersion"

# Install required packages
Write-Host "Installing required packages..." -NoNewline
pip install -q -r requirements_yolo.txt

if ($LASTEXITCODE -ne 0) {
    Write-Host @Red " FAILED"
    Write-Host @Red "Failed to install required packages. Check errors above."
    exit 1
}
Write-Host @Green " OK"

# Check for GPU support
Write-Host "Checking for GPU support..." -NoNewline
$cudaAvailable = python -c "import torch; print(torch.cuda.is_available())" 2>$null
if ($cudaAvailable -eq "True") {
    Write-Host @Green " CUDA AVAILABLE"
    Write-Host "  - Using GPU for training (faster)"
    $device = "0"  # Use first GPU
} else {
    Write-Host @Yellow " CPU ONLY"
    Write-Host "  - Using CPU for training (slower)"
    $device = "cpu"
}

# Check dataset
Write-Host "Checking dataset..." -NoNewline
if (-not (Test-Path -Path "javanese_dataset/images/train")) {
    Write-Host @Red " FAILED"
    Write-Host @Red "Training dataset not found. Make sure 'javanese_dataset/images/train' exists."
    exit 1
}
$trainingImages = (Get-ChildItem -Path "javanese_dataset/images/train" -File | Measure-Object).Count
$validationImages = (Get-ChildItem -Path "javanese_dataset/images/val" -File | Measure-Object).Count
Write-Host @Green " OK"
Write-Host "  - Found $trainingImages training images"
Write-Host "  - Found $validationImages validation images"

# Configure training parameters
Write-Host @Cyan "`nCONFIGURING TRAINING PARAMETERS:"
Write-Host "1. Standard (faster, lower accuracy)"
Write-Host "2. High Quality (slower, higher accuracy)"
Write-Host "3. Custom configuration"

$trainingChoice = Read-Host "Choose training configuration [1-3]"

switch ($trainingChoice) {
    "1" {
        $modelSize = "small"
        $epochs = 100
        $batchSize = 16
        $imgSize = 640
        $patience = 20
    }
    "2" {
        $modelSize = "medium"
        $epochs = 300
        $batchSize = 8
        $imgSize = 640
        $patience = 50
    }
    "3" {
        # Custom configuration
        $modelSizeOptions = @("nano", "small", "medium", "large", "xlarge")
        Write-Host "Select model size:"
        for ($i=0; $i -lt $modelSizeOptions.Count; $i++) {
            Write-Host "$($i+1). $($modelSizeOptions[$i])"
        }
        $modelSizeIndex = [int](Read-Host "Choose model size [1-5]") - 1
        $modelSize = $modelSizeOptions[$modelSizeIndex]
        
        $epochs = Read-Host "Enter number of epochs [50-500]"
        $batchSize = Read-Host "Enter batch size [4-32]"
        $imgSize = Read-Host "Enter image size [416, 640, 1024]"
        $patience = Read-Host "Enter early stopping patience [10-100]"
    }
    default {
        # Default to standard configuration
        $modelSize = "small"
        $epochs = 100
        $batchSize = 16
        $imgSize = 640
        $patience = 20
    }
}

# Display selected configuration
Write-Host @Cyan "`nSELECTED TRAINING CONFIGURATION:"
Write-Host "  - Model size: $modelSize"
Write-Host "  - Epochs: $epochs"
Write-Host "  - Batch size: $batchSize"
Write-Host "  - Image size: $imgSize"
Write-Host "  - Early stopping patience: $patience"
Write-Host "  - Device: $device"

$confirmation = Read-Host "`nStart training with these parameters? [y/n]"
if ($confirmation -ne "y") {
    Write-Host @Yellow "Training cancelled."
    exit 0
}

# Start training
Write-Host @Cyan "`nSTARTING YOLO v8 TRAINING"
Write-Host "=================================================================="

$startTime = Get-Date

# Run training
python train_yolo.py --model-size $modelSize --epochs $epochs --batch-size $batchSize --img-size $imgSize --patience $patience --device $device

if ($LASTEXITCODE -ne 0) {
    Write-Host @Red "`nTraining failed. Check errors above."
    exit 1
}

$endTime = Get-Date
$duration = $endTime - $startTime

Write-Host @Green "`nTraining completed in $($duration.Hours)h $($duration.Minutes)m $($duration.Seconds)s"

# Check for trained model
if (Test-Path -Path "best_model.pt") {
    Write-Host @Green "Model successfully saved to best_model.pt"
    
    # Test model on an example image
    if (Test-Path -Path "example_images") {
        $exampleImages = Get-ChildItem -Path "example_images" -Filter "*.jpg" | Select-Object -First 1
        if ($exampleImages) {
            $exampleImage = $exampleImages.FullName
            Write-Host "Testing model on example image: $exampleImage"
            python detect_yolo.py --model best_model.pt --image $exampleImage
        }
    }
    
    # Launch the Gradio app
    $launchApp = Read-Host "Launch Gradio web interface? [y/n]"
    if ($launchApp -eq "y") {
        Write-Host @Cyan "`nLAUNCHING GRADIO WEB INTERFACE"
        python app_yolo.py
    }
} else {
    Write-Host @Red "Model file 'best_model.pt' not found. Training may have failed."
}

Write-Host @Cyan "`nDONE!"
