# Caffe Conv2FC

A Python script to convert convolutional layers of a Caffe model into fully connected layers.  
Useful for transferring pre-trained convolutional weights to fully connected layers.

## Features
- GPU support
- Automatic copying of conv weights to FC layers
- Compatible with standard Caffe `.prototxt` and `.caffemodel` files

## Requirements
```bash
pip install -r requirements.txt
