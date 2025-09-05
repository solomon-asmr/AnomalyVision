# practical_intro_to_computer_vision_course
This repository belongs to the practical intro to computer vision course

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
