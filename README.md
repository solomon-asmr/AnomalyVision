# practical_intro_to_computer_vision_course
This repository belongs to the practical intro to computer vision course

commands to run main.py file on git bash for different datasets
--------------------------------------------------------------
    How to run TESTS flow from CLI:
      python main.py --mode tests
    
    How to run PROJECT (all three scenes) from CLI:
      python main.py --mode project
    
    How to run PROJECT for a single scene:
      python main.py --mode project-one --scene hall
      python main.py --mode project-one --scene grass
      python main.py --mode project-one --scene concrete
    
    How to run Avenue from CLI:
      Train + Test: python main.py --mode avenue --split both
      Train only :  python main.py --mode avenue --split train
      Test only  :  python main.py --mode avenue --split test
    
    How to run UCSD Ped2 from CLI:
      Train + Test: python main.py --mode ucsd-ped2 --split both
      Train only :  python main.py --mode ucsd-ped2 --split train
      Test only  :  python main.py --mode ucsd-ped2 --split test

the precission and recall of ucsdped2 dataset go to ucsd_ped2_outputs and inside of it there is file called ucsd_ped2_metrics.csv file
in this file you will find every info about precission and recall of each test

Performance Patterns:

High Precision Clips: Test004, Test008, Test009, Test010, Test011 (>0.95)
High Recall Clips: Test002 (0.95), Test011 (0.79), Test006 (0.75)
Balanced Performance: Test011 shows the best balance of precision (0.999) and recall (0.79)
