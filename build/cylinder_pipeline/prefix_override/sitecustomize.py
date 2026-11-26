import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/eva/ros2_ws/src/cylinder_pipeline/install/cylinder_pipeline'
