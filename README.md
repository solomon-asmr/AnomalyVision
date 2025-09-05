 Computer Vision Anomaly Detection System - Setup Instructions
----------------------------------------------------------------

 Project Overview
---------------------------
This is an intelligent video surveillance system that detects spatial and speed anomalies using YOLO object detection, ByteTrack tracking, and statistical anomaly detection methods. The system works with multiple datasets (UCSD Ped2, Avenue, and custom project videos) and provides comprehensive evaluation metrics.

 Prerequisites
-----------------------------
 System Requirements
- Python 3.8+ (tested with Python 3.11)
- Git for cloning the repository
- Internet connection for downloading datasets and models
- At least 4GB RAM and 2GB free disk space

 Required Python Packages
--------------------------------------
The system will automatically install required packages, but here's what it uses:
- `ultralytics` (YOLOv8)
- `opencv-python`
- `pandas`
- `numpy`
- `scikit-learn`
- `gdown` (for Google Drive downloads)
- `lap` (for tracking)
- `pytest` (for testing)

 Quick Start Guide
--------------------------

 1. Clone the Repository

        git clone https://github.com/IntroToPracticalComputerVision/labs-3-6-project-preparation-ofek-and-solomon.git
        cd labs-3-6-project-preparation-ofek-and-solomon

    and create virtual environment and activate it 

 2. Install Dependencies

         pip install -r requirements.txt


 3. Run Basic Tests (Recommended First Step)

        python main.py --mode tests

   This will:
   - Download basic test videos automatically
   - Run object detection and tracking
   - Create anomaly detection outputs
   - Generate `tracked_objects.csv`, `routine_map.pkl`, `anomaly_detection.mp4`

 Main Operating Modes
 --------------------------

 Mode 1: Basic Tests (Same as Original Assignments)

    python main.py --mode tests

   Expected outputs:
   - `background.png` - First frame of routine video
   - `object_detection.mp4` - Video with bounding boxes
   - `anomaly_detection.mp4` - Video highlighting anomalies
   - `tracked_objects.csv` - Object tracking data
   - `routine_map.pkl` - Learned normal behavior patterns

 Mode 2: Full Project Analysis (All Scenes)

    python main.py --mode project

  What this does:
  - Processes grass, concrete, and hall scenes
  - Adds speed anomaly detection
  - Creates separate outputs for each scene
  - Generates comprehensive tracking data with speed metrics

Expected outputs per scene (grass/concrete/hall):
- `{scene}_background.png`
- `{scene}_object_detection.mp4`
- `{scene}_anomaly_detection.mp4`
- `{scene}_tracked_objects.csv` (with speed columns)
- `{scene}_routine_map.pkl`
- `{scene}_speed_model.pkl`
- `{scene}_speed_events.csv`
- `bbox_images_{scene}/` directory with cropped objects

 Mode 3: Single Scene Analysis (Faster Testing)

     python main.py --mode project-one --scene grass
     python main.py --mode project-one --scene concrete
     python main.py --mode project-one --scene hall


 Mode 4: Avenue Dataset Evaluation

 Train speed model + run test evaluation
 
      python main.py --mode avenue --split both

 Or run separately:
 
      python main.py --mode avenue --split train   Build speed model
      python main.py --mode avenue --split test    Run anomaly detection

   Expected outputs:
   - `avenue_speed_model.pkl` - Trained speed model
   - `avenue_outputs/` directory with 21 test video results
   - Each test video produces: `_tracked.csv`, `_events.csv`, `_anomaly.mp4`

 Mode 5: UCSD Ped2 Academic Evaluation

 Full evaluation with metrics
 
       python main.py --mode ucsd-ped2 --split both

 Or run separately:
 
       python main.py --mode ucsd-ped2 --split train   Build speed model  
       python main.py --mode ucsd-ped2 --split test    Run evaluation

   Expected outputs:
   - `ucsd_ped2_speed_model.pkl` - Trained speed model
   - `ucsd_ped2_outputs/` directory with:
     - Per-clip tracking: `ucsd_ped2_Test001_tracked.csv`, etc.
     - Per-clip events: `ucsd_ped2_Test001_events.csv`, etc.
     - Per-clip videos: `ucsd_ped2_Test001_anomaly.mp4`, etc.
     - `ucsd_ped2_metrics.csv` - Performance metrics (precision, recall, F1)

 Understanding the Results
--------------------------------
 Key Output Files
 -------------------------

1. Tracking CSVs contain:
   
   bbox, track_id, object_name, time_date, bbox_image_path, confidence, 
   score, tag, centroid_x, centroid_y, speed_pxps, speed_smooth_pxps, 
   speed_anomaly, speed_z
   

2. Speed Events CSVs contain:
   
   frame_start, frame_end, track_id, object_name, max_speed, mean_speed
   

3. UCSD Metrics CSV contains:
   
   clip, frames_eval, tp, fp, fn, precision, recall, f1
   

 Performance Metrics (Your Current Results)
Based on the UCSD Ped2 evaluation:
- Best F1-Score: 0.885 (Test011)
- Average F1-Score: 0.68 across 12 test clips
- Average Precision: 0.84
- Average Recall: 0.61

 Interactive Tools
 ------------------

 Manual Annotation Tool

    python tagging.py

Controls:
- `f` - Next frame
- `b` - Previous frame  
- `y` - Mark as anomaly
- `n` - Mark as normal
- `space` - Next track
- `backspace` - Previous track
- `p` - Toggle continuous play
- `ESC` - Exit

 Evaluation Metrics

      python precision_recall_roc.py

Generates precision-recall and ROC curves.

 Troubleshooting
----------------------
 Common Issues

1. Missing YOLO model: The system automatically downloads `yolov8n.pt`
2. Network timeouts: Dataset downloads may take time; be patient
3. Memory issues: Close other applications if running out of RAM
4. Permission errors: Ensure write permissions in the project directory

 Expected Download Sizes
- Basic test videos: ~50MB
- Avenue dataset: ~300MB  
- UCSD Ped2 dataset: ~1GB
- YOLO model: ~6MB

 Verification Steps
 --------------------

1. Check basic functionality:
   
   python -c "from main import hello_world; hello_world()"
   
   Should output: `Hello World!`

2. Run automated tests:
   
   pytest test_1_hello_world.py -v
   

3. Verify key files exist after running:
   - `yolov8n.pt` (YOLO model)
   - `routine_map.pkl` (after tests mode)
   - `tracked_objects.csv` (after any mode)

 Directory Structure After Running
 ---------------------------------


    project/
    ├── main.py                           Main execution script
    ├── tagging.py                        Interactive annotation tool
    ├── precision_recall_roc.py           Evaluation metrics
    ├── requirements.txt                  Dependencies
    ├── yolov8n.pt                       YOLO model (auto-downloaded)
    ├── *_tracked_objects.csv            Tracking results
    ├── *_speed_events.csv               Speed anomaly events
    ├── *.mp4                            Input/output videos
    ├── *.pkl                            Models and routine maps
    ├── bbox_images*/                    Cropped object images
    ├── avenue_outputs/                  Avenue dataset results
    ├── ucsd_ped2_outputs/              UCSD evaluation results
    ├── avenue_train/                    Avenue training data
    ├── avenue_test/                     Avenue test data
    ├── ucsd_ped2_train/                UCSD training data
    └── ucsd_ped2_test/                 UCSD test data


 System Capabilities
 ---------------------

 What the System Detects
1. Spatial Anomalies: People in unusual locations
2. Speed Anomalies: People moving too fast/slow
3. Sustained Events: Anomalous behavior lasting 5+ frames
4. Multi-object Tracking: Maintains identity across frames

 Supported Datasets
 ---------------------
- Custom Project Videos: Grass, concrete, hall scenes
- Avenue Dataset: 21 training + 21 test surveillance videos
- UCSD Ped2: Academic benchmark with ground truth masks

 Technical Features
 -------------------
- Real-time processing (30 FPS capability)
- Robust statistical modeling (median + MAD)
- Exponential smoothing for noise reduction
- Automatic dataset management
- Comprehensive evaluation metrics

 Expected Runtime
----------------------
- Tests mode: ~5-10 minutes
- Project mode: ~30-45 minutes (all scenes)
- Avenue mode: ~2-3 hours (full dataset)
- UCSD Ped2 mode: ~4-6 hours (full evaluation)

Times depend on your hardware and internet speed for downloads.

 Contact & Support
----------------------
If you encounter issues:
1. Check that all dependencies are installed: `pip list`
2. Verify internet connection for downloads
3. Ensure sufficient disk space
4. Check Python version: `python --version`

The system is designed to be robust and handle most edge cases automatically. All datasets and models are downloaded automatically on first run.

 Academic Validation
------------------------
This system has been tested on standard computer vision benchmarks:
- UCSD Ped2: Achieves competitive F1-scores (up to 0.885)
- Avenue Dataset: Successfully detects speed anomalies
- 15 automated test cases: Ensure reproducibility and correctness

The code is well-documented and follows academic standards for reproducible research.
