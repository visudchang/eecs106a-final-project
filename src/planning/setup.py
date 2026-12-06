from glob import glob
from setuptools import find_packages, setup

package_name = 'planning'

data_files = [
    ('share/ament_index/resource_index/packages',
        ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
    ('share/' + package_name + '/config', glob('config/*.yaml')),
]

launch_files = glob('launch/*.launch.py')
if launch_files:
    data_files.append(('share/' + package_name + '/launch', launch_files))

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=data_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ee106a-tah',
    maintainer_email='danielmunicio360@gmail.com',
    description='Planning and pick-and-place nodes for cup stacking pipeline',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'main = planning.main:main',
            'tf = planning.static_tf_transform:main',
            'ik = planning.ik:main',
            'aruco_detector = planning.aruco_detector:main',
            'planning_scene_obstacles = planning.planning_scene_obstacles:main',
        ],
    },
)